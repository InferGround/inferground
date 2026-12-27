//! A first-come, first-served counting semaphore: at most `limit` holders at a time, the
//! others wait on their own (blocking) thread and are let in in the order they arrived.
//!
//! The hook takes one permit per image for its decode and resize, the step whose memory
//! grows with the source (a 64 Mi-pixel source decodes to 192 MiB of RGB). The front runs
//! the hook on its blocking pool, so a burst of image requests queues here instead of
//! decoding all at once; the wait has no timeout of its own and counts against the
//! request's timeout (the first release only queues).

use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

/// The counting semaphore (see the module docs).
pub struct FifoSemaphore {
    limit: u64,
    state: Mutex<State>,
    turn: Condvar,
}

#[derive(Default)]
struct State {
    /// The ticket the next arrival takes.
    next_ticket: u64,
    /// Permits handed back so far.
    released: u64,
}

/// One holder's permit; handing it back (dropping it, on unwind too) lets the next
/// waiter in.
pub struct Permit<'a> {
    semaphore: &'a FifoSemaphore,
}

impl FifoSemaphore {
    /// At most `limit` holders at a time (at least one).
    pub fn new(limit: usize) -> Self {
        Self { limit: limit.max(1) as u64, state: Mutex::new(State::default()), turn: Condvar::new() }
    }

    /// The default for this host: a quarter of the cores this process may run on, at
    /// least one.
    pub fn default_limit() -> usize {
        std::thread::available_parallelism().map_or(1, |n| (n.get() / 4).max(1))
    }

    /// The number of holders at a time.
    pub fn limit(&self) -> usize {
        self.limit as usize
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        // The critical sections only count; a panic elsewhere leaves the counts whole.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Wait for a permit. Ticket `t` is let in once `t` < released + limit, so the
    /// arrivals are let in in order and at most `limit` tickets are in at a time.
    pub fn acquire(&self) -> Permit<'_> {
        let mut state = self.lock();
        let ticket = state.next_ticket;
        state.next_ticket += 1;
        while ticket >= state.released + self.limit {
            state = self.turn.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        Permit { semaphore: self }
    }

    /// `(holding, waiting)` right now.
    pub fn counts(&self) -> (usize, usize) {
        let state = self.lock();
        let admitted = state.next_ticket.min(state.released + self.limit);
        ((admitted - state.released) as usize, (state.next_ticket - admitted) as usize)
    }
}

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        let mut state = self.semaphore.lock();
        state.released += 1;
        drop(state);
        self.semaphore.turn.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
        let start = Instant::now();
        while !done() {
            assert!(start.elapsed() < Duration::from_secs(20), "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// 24 threads through a limit of 3: never more than 3 inside, and 3 inside at once
    /// at some point.
    #[test]
    fn the_limit_bounds_the_holders() {
        let semaphore = Arc::new(FifoSemaphore::new(3));
        let (inside, most) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let threads: Vec<_> = (0..24)
            .map(|_| {
                let (semaphore, inside, most) = (semaphore.clone(), inside.clone(), most.clone());
                std::thread::spawn(move || {
                    let _permit = semaphore.acquire();
                    let now = inside.fetch_add(1, Ordering::SeqCst) + 1;
                    most.fetch_max(now, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(5));
                    inside.fetch_sub(1, Ordering::SeqCst);
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(most.load(Ordering::SeqCst), 3);
        assert_eq!(semaphore.counts(), (0, 0));
    }

    /// With the one permit held, waiters that arrive one after another are let in in
    /// their order of arrival, one at a time.
    #[test]
    fn waiters_proceed_in_turn() {
        let semaphore = Arc::new(FifoSemaphore::new(1));
        let first = semaphore.acquire();
        let order = Arc::new(Mutex::new(Vec::new()));
        let mut threads = Vec::new();
        for i in 0..8 {
            let (s, order) = (semaphore.clone(), order.clone());
            threads.push(std::thread::spawn(move || {
                let _permit = s.acquire();
                order.lock().unwrap().push(i);
                std::thread::sleep(Duration::from_millis(2));
            }));
            // The next thread starts only once this one is queued.
            wait_until("a waiter to queue", || semaphore.counts() == (1, i + 1));
        }
        assert!(order.lock().unwrap().is_empty(), "a waiter ran while the permit was held");
        drop(first);
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(*order.lock().unwrap(), (0..8).collect::<Vec<_>>());
    }

    /// A holder that panics hands its permit back on unwind.
    #[test]
    fn a_panicking_holder_releases_its_permit() {
        let semaphore = Arc::new(FifoSemaphore::new(1));
        let s = semaphore.clone();
        let result = std::thread::spawn(move || {
            let _permit = s.acquire();
            panic!("decoder failure");
        })
        .join();
        assert!(result.is_err());
        assert_eq!(semaphore.counts(), (0, 0));
        drop(semaphore.acquire());
    }

    #[test]
    fn the_default_is_a_quarter_of_the_cores_and_at_least_one() {
        let cores = std::thread::available_parallelism().unwrap().get();
        assert_eq!(FifoSemaphore::default_limit(), (cores / 4).max(1));
        assert_eq!(FifoSemaphore::new(0).limit(), 1);
    }
}
