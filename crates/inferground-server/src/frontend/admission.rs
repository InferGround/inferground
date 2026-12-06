//! Cheap admission ahead of parsing and tokenization.
//!
//! Once the backend is full, every further request ends in 503. Clients that
//! retry at once would otherwise make the frontend parse and tokenize each of
//! them (tens of thousands of characters for a long document) only for the
//! backend to refuse it, and the CPU goes to refused work. So a request is
//! refused before its body is even parsed when the live count already
//! reaches the backend's in-flight limit ([`ModelBackend::max_in_flight_requests`]),
//! or, for a backend that does not state one, the count at which the backend
//! last answered `Busy` (held for [`BUSY_HOLD`]). Checks that need the token
//! count (context length, the backend's own admission) stay after
//! tokenization, as before.
//!
//! Every 503 carries `Retry-After` (seconds, from the queue depth), as the
//! OpenAI API does for overload.
//!
//! [`ModelBackend::max_in_flight_requests`]: inferground_backend::ModelBackend::max_in_flight_requests

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use axum::http::{HeaderValue, StatusCode};
use axum::response::Response;

/// How long a `Busy` from a backend without a stated limit keeps refusing at
/// the same live count without tokenizing. Short: a backend can also be busy
/// for a reason the count does not show (one DP owner full, others not).
pub(crate) const BUSY_HOLD: Duration = Duration::from_millis(250);

/// Upper bound of the `Retry-After` value, in seconds.
pub(crate) const MAX_RETRY_AFTER_S: u64 = 10;

const NO_MARK: usize = usize::MAX;

/// The learned limit of a backend that states none.
pub(crate) struct Admission {
    /// Live requests when the backend last answered `Busy` ([`NO_MARK`]: none).
    mark: AtomicUsize,
    /// When that was, in ms since `epoch`.
    mark_at_ms: AtomicU64,
    epoch: Instant,
}

impl Default for Admission {
    fn default() -> Self {
        Self { mark: AtomicUsize::new(NO_MARK), mark_at_ms: AtomicU64::new(0), epoch: Instant::now() }
    }
}

impl Admission {
    fn now_ms(&self) -> u64 {
        self.epoch.elapsed().as_millis() as u64
    }

    /// The backend answered `Busy` with `active` requests live.
    pub(crate) fn busy(&self, active: usize) {
        self.mark_at_ms.store(self.now_ms(), Ordering::SeqCst);
        self.mark.store(active, Ordering::SeqCst);
    }

    /// The backend took a request with `active` others live: it has room
    /// there, so a mark at or below that count is stale.
    pub(crate) fn admitted(&self, active: usize) {
        if self.mark.load(Ordering::SeqCst) <= active {
            self.mark.store(NO_MARK, Ordering::SeqCst);
        }
    }

    /// Whether a new request is refused without tokenizing, given the live
    /// count and the backend's stated in-flight limit.
    pub(crate) fn full(&self, active: usize, limit: Option<u32>) -> bool {
        if let Some(limit) = limit {
            // The backend counts at least the requests the frontend holds,
            // so this never refuses a request the backend would take.
            return active >= limit as usize;
        }
        let mark = self.mark.load(Ordering::SeqCst);
        mark != NO_MARK
            && active >= mark
            && self.now_ms().saturating_sub(self.mark_at_ms.load(Ordering::SeqCst)) < BUSY_HOLD.as_millis() as u64
    }
}

/// `Retry-After` seconds: one, plus one for each full round of waiting
/// requests ahead (live requests beyond the running capacity), capped at
/// [`MAX_RETRY_AFTER_S`].
pub(crate) fn retry_after_secs(active: usize, running_capacity: usize) -> u64 {
    let waiting = active.saturating_sub(running_capacity);
    (1 + (waiting / running_capacity.max(1)) as u64).min(MAX_RETRY_AFTER_S)
}

/// Add `Retry-After` to a 503.
pub(crate) fn with_retry_after(mut res: Response, secs: u64) -> Response {
    if res.status() == StatusCode::SERVICE_UNAVAILABLE {
        res.headers_mut().insert(axum::http::header::RETRY_AFTER, HeaderValue::from(secs));
    }
    res
}
