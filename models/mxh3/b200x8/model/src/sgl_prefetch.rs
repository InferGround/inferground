//! R4 S1b-1: one job's rank-0 work done ahead, while the job before it runs.
//!
//! A single slot shared by a prefetch thread and the job loop, both taking job ids in the same FIFO order (the
//! order the HTTP front door queues them). The prefetch thread fills the slot for the next job; the job loop takes
//! it when that job runs (waiting if it is still being filled) and releases every job it has dequeued. At most one
//! job is held ahead, so the memory held ahead is bounded by one job's decodes.
//!
//! The slot never decides what a job computes: the job loop uses a taken value exactly as it would use its own
//! decode, and decodes in place when there is nothing to take. English-only code.

use std::collections::HashSet;
use std::sync::{Condvar, Mutex};
use std::time::Instant;

/// `IG_MXH3_PREFETCH_SHARES`: rank 0 decodes the next queued ref2va job's reference videos and soundtracks while the
/// job before it runs (the bytes are the same; only when they are decoded changes). On by default on the Ref2VA
/// server (bitwise identical and faster in the 4-against-4 check on ref2va); off by default on the combined server,
/// where it has not been timed.
pub const ENV_PREFETCH_SHARES: &str = "IG_MXH3_PREFETCH_SHARES";

/// `IG_MXH3_PREFETCH_SHARES`: unset or empty = `default_on`, otherwise exactly 0 or 1.
pub fn on_from_env(default_on: bool) -> Result<bool, String> {
    switch(std::env::var(ENV_PREFETCH_SHARES).ok().as_deref(), default_on)
}

fn switch(v: Option<&str>, default_on: bool) -> Result<bool, String> {
    match v {
        None | Some("") => Ok(default_on),
        Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(v) => Err(format!("{ENV_PREFETCH_SHARES}={v}: want 0 or 1")),
    }
}

enum State<T> {
    Empty,
    Busy(String),
    Ready(String, T),
}

struct Inner<T> {
    state: State<T>,
    /// Jobs the loop has released before the prefetch thread got to them: never filled.
    released: HashSet<String>,
    /// The job the prefetch thread is filling was released meanwhile: drop the value when it is finished.
    drop_on_finish: bool,
    /// The last job whose value was taken (its later release is a no-op, not a new released id).
    last_taken: Option<String>,
}

pub struct Prefetch<T> {
    inner: Mutex<Inner<T>>,
    cv: Condvar,
}

impl<T> Default for Prefetch<T> {
    fn default() -> Self {
        Prefetch {
            inner: Mutex::new(Inner { state: State::Empty, released: HashSet::new(), drop_on_finish: false,
                                      last_taken: None }),
            cv: Condvar::new(),
        }
    }
}

impl<T> Prefetch<T> {
    /// Prefetch thread: wait until the slot is free, then claim it for `job`. False when the loop has already
    /// released `job` (it ran without a prefetch, or was skipped): nothing to fill.
    pub fn begin(&self, job: &str) -> bool {
        let mut g = self.inner.lock().unwrap();
        loop {
            if g.released.remove(job) {
                return false;
            }
            if matches!(g.state, State::Empty) {
                g.state = State::Busy(job.to_string());
                g.drop_on_finish = false;
                return true;
            }
            g = self.cv.wait(g).unwrap();
        }
    }

    /// Prefetch thread: the value for the job claimed by `begin`.
    pub fn finish(&self, job: &str, value: T) {
        let mut g = self.inner.lock().unwrap();
        match &g.state {
            State::Busy(j) if j == job => {
                g.state = if g.drop_on_finish { State::Empty } else { State::Ready(job.to_string(), value) };
                g.drop_on_finish = false;
            }
            _ => {}
        }
        self.cv.notify_all();
    }

    /// Job loop, when `job` runs: its value (waiting while it is being filled) and the wait in ms; None when the
    /// slot holds nothing for `job`. Either way `job` is released.
    pub fn take(&self, job: &str) -> Option<(T, f64)> {
        let t = Instant::now();
        let mut g = self.inner.lock().unwrap();
        loop {
            match &g.state {
                State::Busy(j) if j == job => {
                    g = self.cv.wait(g).unwrap();
                }
                State::Ready(j, _) if j == job => {
                    let State::Ready(_, v) = std::mem::replace(&mut g.state, State::Empty) else { unreachable!() };
                    g.last_taken = Some(job.to_string());
                    self.cv.notify_all();
                    return Some((v, t.elapsed().as_secs_f64() * 1e3));
                }
                _ => {
                    g.released.insert(job.to_string());
                    g.last_taken = Some(job.to_string());
                    return None;
                }
            }
        }
    }

    /// Job loop: `job` will not take its value (deleted, failed before its first output, not a prefetched kind, or
    /// already taken). Frees the slot if it holds `job`; a job still being filled is dropped when finished; a job
    /// not reached yet is never filled. Idempotent.
    pub fn release(&self, job: &str) {
        let mut g = self.inner.lock().unwrap();
        match &g.state {
            State::Ready(j, _) if j == job => {
                g.state = State::Empty;
                self.cv.notify_all();
            }
            State::Busy(j) if j == job => g.drop_on_finish = true,
            _ if g.last_taken.as_deref() == Some(job) => {}
            _ => {
                g.released.insert(job.to_string());
            }
        }
    }

    /// Prefetch thread: forget a released id it has passed (bounded bookkeeping).
    pub fn forget(&self, job: &str) {
        self.inner.lock().unwrap().released.remove(job);
    }

    /// Diagnostics: whether the slot holds a finished value.
    pub fn ready(&self) -> bool {
        matches!(self.inner.lock().unwrap().state, State::Ready(..))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::time::Duration;

    #[test]
    fn a_finished_value_is_taken_once_and_frees_the_slot() {
        let p = Prefetch::default();
        assert!(p.begin("a"));
        p.finish("a", 7);
        assert!(p.ready());
        assert_eq!(p.take("a").map(|(v, _)| v), Some(7));
        assert!(!p.ready());
        // taken: a second take finds nothing
        assert!(p.take("a").is_none());
        assert!(p.begin("b"));
    }

    #[test]
    fn take_waits_while_the_value_is_being_filled() {
        let p = Arc::new(Prefetch::default());
        assert!(p.begin("a"));
        let q = p.clone();
        let h = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(120));
            q.finish("a", 3);
        });
        let (v, waited) = p.take("a").unwrap();
        h.join().unwrap();
        assert_eq!(v, 3);
        assert!(waited >= 100.0, "waited {waited} ms");
    }

    #[test]
    fn a_job_the_loop_ran_without_a_prefetch_is_never_filled() {
        let p: Prefetch<u32> = Prefetch::default();
        // the loop reached "a" before the prefetch thread did
        assert!(p.take("a").is_none());
        assert!(!p.begin("a"));
        // the next job still prefetches
        assert!(p.begin("b"));
        p.finish("b", 1);
        assert_eq!(p.take("b").map(|(v, _)| v), Some(1));
    }

    #[test]
    fn begin_waits_until_the_held_value_is_taken_or_released() {
        let p = Arc::new(Prefetch::default());
        assert!(p.begin("a"));
        p.finish("a", 1);
        let q = p.clone();
        let h = std::thread::spawn(move || q.begin("b"));
        std::thread::sleep(Duration::from_millis(80));
        assert!(!h.is_finished(), "one job ahead at most");
        p.release("a");
        assert!(h.join().unwrap());
    }

    #[test]
    fn a_job_released_while_filling_is_dropped_when_finished() {
        let p = Prefetch::default();
        assert!(p.begin("a"));
        p.release("a");
        p.finish("a", 5);
        assert!(!p.ready());
        assert!(p.take("a").is_none());
        assert!(p.begin("b"));
    }

    #[test]
    fn release_is_idempotent_and_forget_clears_the_bookkeeping() {
        let p: Prefetch<u32> = Prefetch::default();
        p.release("x");
        p.release("x");
        p.forget("x");
        assert!(p.begin("x"), "a forgotten id may be filled again");
    }

    #[test]
    fn releasing_a_taken_job_leaves_no_bookkeeping() {
        let p = Prefetch::default();
        assert!(p.begin("a"));
        p.finish("a", 1);
        assert!(p.take("a").is_some());
        p.release("a");
        assert!(p.inner.lock().unwrap().released.is_empty());
        // a job the loop ran without a value: take records it once, the release after it adds nothing
        assert!(p.take("b").is_none());
        p.release("b");
        assert_eq!(p.inner.lock().unwrap().released.len(), 1);
        assert!(!p.begin("b"));
        assert!(p.inner.lock().unwrap().released.is_empty());
    }

    #[test]
    fn the_switch_takes_only_0_and_1() {
        for default_on in [false, true] {
            assert_eq!(switch(None, default_on), Ok(default_on));
            assert_eq!(switch(Some(""), default_on), Ok(default_on));
            assert_eq!(switch(Some("0"), default_on), Ok(false));
            assert_eq!(switch(Some("1"), default_on), Ok(true));
            assert!(switch(Some("yes"), default_on).is_err());
            assert!(switch(Some("2"), default_on).is_err());
        }
    }

    #[test]
    fn a_value_for_another_job_is_not_taken() {
        let p = Prefetch::default();
        assert!(p.begin("b"));
        p.finish("b", 2);
        assert!(p.take("a").is_none());
        assert_eq!(p.take("b").map(|(v, _)| v), Some(2));
    }
}
