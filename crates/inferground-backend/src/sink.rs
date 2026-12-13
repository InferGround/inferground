//! Bounded, coalescing event channel between a backend and the frontend.
//!
//! The frontend creates the channel (capacity >= 256 events);
//! the backend writes from a publisher thread outside its step loop. When the
//! channel is full the frontend is consuming too slowly: the backend must
//! neither drop data nor block its step loop, so a full channel merges a new
//! `Tokens` event into the last queued `Tokens` event. `End` is always
//! accepted.
//!
//! The producer side is synchronous; the consumer side offers both an async
//! `recv` (for the HTTP runtime) and a blocking `recv_blocking` (for tests and
//! plain threads). No async runtime dependency.

use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll, Waker};
use std::time::Duration;

use crate::types::{Event, TokenLogprob};

/// Minimum event channel capacity a backend can rely on.
pub const DEFAULT_EVENT_CAPACITY: usize = 256;

struct State {
    queue: VecDeque<Event>,
    /// An `End` was pushed; later pushes are ignored.
    ended: bool,
    /// The consumer was dropped (client gone).
    rx_dropped: bool,
    /// Number of times a push was merged because the queue was full.
    coalesced: u64,
    /// The DP rank that runs the request, when the backend moved it ([`EventSink::set_rank`]).
    rank: Option<u16>,
    /// The stop token's logprob entry ([`EventSink::set_stop_logprob`]).
    stop_logprob: Option<TokenLogprob>,
    waker: Option<Waker>,
}

struct Shared {
    cap: usize,
    state: Mutex<State>,
    cond: Condvar,
}

/// Create a channel with the given capacity (clamped to at least
/// [`DEFAULT_EVENT_CAPACITY`]).
pub fn event_channel(capacity: usize) -> (EventSink, EventStream) {
    let shared = Arc::new(Shared {
        cap: capacity.max(DEFAULT_EVENT_CAPACITY),
        state: Mutex::new(State {
            queue: VecDeque::new(),
            ended: false,
            rx_dropped: false,
            coalesced: 0,
            rank: None,
            stop_logprob: None,
            waker: None,
        }),
        cond: Condvar::new(),
    });
    (EventSink { shared: shared.clone() }, EventStream { shared })
}

/// Producer half, owned by the backend after `submit`.
pub struct EventSink {
    shared: Arc<Shared>,
}

impl std::fmt::Debug for EventSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EventSink").finish_non_exhaustive()
    }
}

impl EventSink {
    /// Push one event. Never blocks; never drops token data.
    ///
    /// Returns `false` when the event was ignored because the request already
    /// ended or the consumer is gone (the backend should still finish the
    /// request normally; the frontend cancels it separately).
    pub fn push(&self, ev: Event) -> bool {
        let waker;
        {
            let mut st = self.shared.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.ended {
                return false;
            }
            if matches!(ev, Event::End { .. }) {
                st.ended = true;
            }
            if st.rx_dropped {
                return false;
            }
            let full = st.queue.len() >= self.shared.cap;
            let ev = if full { try_merge(st.queue.back_mut(), ev) } else { Some(ev) };
            match ev {
                Some(ev) => st.queue.push_back(ev),
                None => st.coalesced += 1,
            }
            waker = st.waker.take();
        }
        self.shared.cond.notify_one();
        if let Some(w) = waker {
            w.wake();
        }
        true
    }

    /// Record the DP rank that runs the request when it is not the one in
    /// `GenRequest::routed_rank` (a backend that moves requests between ranks,
    /// late binding). Call it before the request's first `Tokens` event: the
    /// frontend reads it once, at that event, and moves the request's count and
    /// prefix in the DP router to this rank. A backend that runs every request on
    /// its routed rank never calls it.
    pub fn set_rank(&self, rank: u16) {
        if let Ok(mut st) = self.shared.state.lock() {
            st.rank = Some(rank);
        }
    }

    /// Record the logprob entry of the stop token that ends the request. Call it
    /// before `Event::End`, for a request with logprobs, when
    /// [`ModelBackend::counts_stop_token`](crate::ModelBackend::counts_stop_token)
    /// is on; otherwise the frontend ignores it.
    pub fn set_stop_logprob(&self, entry: TokenLogprob) {
        if let Ok(mut st) = self.shared.state.lock() {
            st.stop_logprob = Some(entry);
        }
    }

    /// True once the consumer was dropped (e.g. the client disconnected).
    pub fn is_closed(&self) -> bool {
        self.shared.state.lock().map(|s| s.rx_dropped).unwrap_or(true)
    }

    /// True once an `End` was pushed.
    pub fn is_ended(&self) -> bool {
        self.shared.state.lock().map(|s| s.ended).unwrap_or(true)
    }
}

impl Drop for EventSink {
    fn drop(&mut self) {
        // A backend that drops a sink without `End` breaks the trait; surface it as
        // an error instead of leaving the client hanging.
        let ended = self.is_ended();
        if !ended {
            self.push(Event::End {
                finish: crate::types::Finish::Error("backend dropped the request without End".into()),
                usage: Default::default(),
            });
        }
    }
}

/// Merge `ev` into `last` when both are `Tokens`. Returns the event back when
/// it could not be merged (it must then be queued beyond capacity).
fn try_merge(last: Option<&mut Event>, ev: Event) -> Option<Event> {
    match (last, ev) {
        (
            Some(Event::Tokens { ids, logprobs, cached_tokens }),
            Event::Tokens { ids: new_ids, logprobs: new_lp, cached_tokens: new_cached },
        ) => {
            ids.extend_from_slice(&new_ids);
            match (logprobs.as_mut(), new_lp) {
                (Some(a), Some(b)) => a.extend(b),
                (None, None) => {}
                (a, b) => {
                    // Mixed presence cannot happen for one request; keep data.
                    let mut merged = a.map(std::mem::take).unwrap_or_default();
                    merged.extend(b.unwrap_or_default());
                    *logprobs = Some(merged);
                }
            }
            if cached_tokens.is_none() {
                *cached_tokens = new_cached;
            }
            None
        }
        (_, ev) => Some(ev),
    }
}

/// Result of a non-blocking receive.
#[derive(Debug, PartialEq)]
pub enum TryRecv {
    /// An event.
    Event(Event),
    /// Nothing queued yet.
    Empty,
    /// The `End` event was already received; nothing more will arrive.
    Finished,
}

/// Consumer half, owned by the frontend. Dropping it marks the sink closed.
pub struct EventStream {
    shared: Arc<Shared>,
}

impl std::fmt::Debug for EventStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EventStream").finish_non_exhaustive()
    }
}

impl EventStream {
    /// Non-blocking receive.
    pub fn try_recv(&self) -> TryRecv {
        let mut st = self.shared.state.lock().unwrap_or_else(|p| p.into_inner());
        match st.queue.pop_front() {
            Some(ev) => TryRecv::Event(ev),
            None if st.ended => TryRecv::Finished,
            None => TryRecv::Empty,
        }
    }

    /// Blocking receive with a timeout. `None` on timeout or after `End`.
    pub fn recv_timeout(&self, timeout: Duration) -> Option<Event> {
        let deadline = std::time::Instant::now() + timeout;
        let mut st = self.shared.state.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if let Some(ev) = st.queue.pop_front() {
                return Some(ev);
            }
            if st.ended {
                return None;
            }
            let now = std::time::Instant::now();
            if now >= deadline {
                return None;
            }
            st = self.shared.cond.wait_timeout(st, deadline - now).unwrap_or_else(|p| p.into_inner()).0;
        }
    }

    /// Blocking receive. `None` after `End` was received.
    pub fn recv_blocking(&self) -> Option<Event> {
        let mut st = self.shared.state.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if let Some(ev) = st.queue.pop_front() {
                return Some(ev);
            }
            if st.ended {
                return None;
            }
            st = self.shared.cond.wait(st).unwrap_or_else(|p| p.into_inner());
        }
    }

    /// Async receive. `None` after `End` was received.
    pub fn recv(&mut self) -> Recv<'_> {
        Recv { stream: self }
    }

    /// The rank the backend recorded with [`EventSink::set_rank`], if any.
    pub fn rank(&self) -> Option<u16> {
        self.shared.state.lock().map(|s| s.rank).unwrap_or(None)
    }

    /// The entry the backend recorded with [`EventSink::set_stop_logprob`], if
    /// any; complete once `End` was received.
    pub fn take_stop_logprob(&self) -> Option<TokenLogprob> {
        self.shared.state.lock().ok().and_then(|mut s| s.stop_logprob.take())
    }

    /// Number of pushes merged because the channel was full.
    pub fn coalesced(&self) -> u64 {
        self.shared.state.lock().map(|s| s.coalesced).unwrap_or(0)
    }

    fn poll_recv(&self, cx: &mut Context<'_>) -> Poll<Option<Event>> {
        let mut st = self.shared.state.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(ev) = st.queue.pop_front() {
            return Poll::Ready(Some(ev));
        }
        if st.ended {
            return Poll::Ready(None);
        }
        match &st.waker {
            Some(w) if w.will_wake(cx.waker()) => {}
            _ => st.waker = Some(cx.waker().clone()),
        }
        Poll::Pending
    }
}

impl Drop for EventStream {
    fn drop(&mut self) {
        if let Ok(mut st) = self.shared.state.lock() {
            st.rx_dropped = true;
            st.queue.clear();
        }
    }
}

/// Future returned by [`EventStream::recv`].
pub struct Recv<'a> {
    stream: &'a mut EventStream,
}

impl Future for Recv<'_> {
    type Output = Option<Event>;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        self.stream.poll_recv(cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Finish, Usage};
    use smallvec::smallvec;

    fn toks(ids: &[u32]) -> Event {
        Event::Tokens { ids: ids.iter().copied().collect(), logprobs: None, cached_tokens: None }
    }

    #[test]
    fn full_channel_coalesces_tokens_and_keeps_end() {
        let (tx, rx) = event_channel(0);
        for i in 0..(DEFAULT_EVENT_CAPACITY as u32 + 10) {
            assert!(tx.push(toks(&[i])));
        }
        assert!(tx.push(Event::End { finish: Finish::Length, usage: Usage::default() }));
        assert!(!tx.push(toks(&[9999])), "push after End must be ignored");
        let mut all = Vec::new();
        let mut n_events = 0;
        let mut ended = false;
        while let Some(ev) = rx.recv_blocking() {
            n_events += 1;
            match ev {
                Event::Tokens { ids, .. } => all.extend(ids),
                Event::End { .. } => ended = true,
            }
        }
        assert!(ended);
        assert_eq!(n_events, DEFAULT_EVENT_CAPACITY + 1);
        assert_eq!(all, (0..(DEFAULT_EVENT_CAPACITY as u32 + 10)).collect::<Vec<_>>());
        assert_eq!(rx.coalesced(), 10);
        assert_eq!(rx.try_recv(), TryRecv::Finished);
    }

    #[test]
    fn dropped_sink_yields_error_end() {
        let (tx, rx) = event_channel(1);
        tx.push(Event::Tokens { ids: smallvec![1], logprobs: None, cached_tokens: Some(0) });
        drop(tx);
        assert!(matches!(rx.recv_blocking(), Some(Event::Tokens { .. })));
        assert!(matches!(rx.recv_blocking(), Some(Event::End { finish: Finish::Error(_), .. })));
        assert_eq!(rx.recv_blocking(), None);
    }

    #[test]
    fn dropped_stream_closes_sink() {
        let (tx, rx) = event_channel(1);
        drop(rx);
        assert!(tx.is_closed());
        assert!(!tx.push(toks(&[1])));
    }
}
