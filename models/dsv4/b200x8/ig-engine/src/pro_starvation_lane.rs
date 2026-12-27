//! The starvation lane of shortest prefill first (`[scheduler] starvation_lane_wait_s`,
//! `starvation_lane_share`). Shortest prefill first passes a request over for as long as shorter
//! prompts keep coming; the lane bounds that wait. At a pass that may admit, an owner with no
//! promoted request left and a positive balance promotes the request that has waited longest once
//! it has waited `wait` (wall clock since it entered the queue) and it fits now: a slot is vacant
//! and the long region holds its pages. The promoted request goes to the front of its owner's
//! queue and its prompt rows hold no other admission up; a waiter that does not fit holds nothing
//! up and keeps waiting as before. In each prefill step it takes up to the balance in rows ahead
//! of the owner's other prompts, then what they leave. The balance gains `share` of every prefill
//! step's prompt rows on that owner and pays the rows taken ahead, capped at one step's variable
//! rows, so over any stretch of steps the rows taken ahead stay within `share` of the owner's
//! prompt rows plus that cap.
//!
//! A whole 8192-token prompt has the full prefill's own admission rule (it runs alone on its
//! owner): it is promoted when no resident of its owner has prompt rows left, to the queue's front
//! only.
use crate::pro_schedule::RequestId;
use serde::Serialize;

/// `[scheduler] starvation_lane_share` unless set.
pub const DEFAULT_SHARE: f64 = 0.125;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StarvationLane {
    wait_ns: u64,
    share: f64,
}

impl StarvationLane {
    /// `None` for a wait of 0 (the lane is off); an error for a negative or non-finite wait or a
    /// share outside (0, 1].
    pub fn new(wait_s: f64, share: f64) -> Result<Option<Self>, &'static str> {
        if !wait_s.is_finite() || wait_s < 0.0 {
            return Err("the starvation lane's wait must be a number of seconds of at least 0");
        }
        if !share.is_finite() || share <= 0.0 || share > 1.0 {
            return Err("the starvation lane's share must be above 0 and at most 1");
        }
        Ok((wait_s > 0.0).then(|| Self { wait_ns: (wait_s * 1e9).round() as u64, share }))
    }

    pub(crate) fn wait_ns(self) -> u64 {
        self.wait_ns
    }
}

/// One owner's lane.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct OwnerLane {
    balance: f64,
    /// The promoted request while it waits for its admission or its prompt runs.
    pub promoted: Option<RequestId>,
}

impl OwnerLane {
    /// The rows the promoted request may take ahead of the others now.
    pub fn rows_ahead(&self) -> usize {
        self.balance.max(0.0) as usize
    }

    /// A prefill step of `rows` prompt rows on this owner, `promoted` of them the promoted
    /// request's: the rows it took ahead of the others.
    pub fn account(&mut self, lane: StarvationLane, rows: usize, promoted: usize, cap: usize) -> usize {
        let ahead = promoted.min(self.rows_ahead());
        self.balance = (self.balance - ahead as f64 + lane.share * rows as f64).min(cap as f64);
        ahead
    }
}

/// A request a pass admitted (step traces): how long it waited in its queue, the prompt rows it
/// still had to compute, and whether the starvation lane promoted it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Admission {
    pub owner: usize,
    pub request: RequestId,
    pub wait_ms: u64,
    pub uncached_rows: usize,
    pub lane: bool,
}

/// One prefill step's prompt rows by owner, and those of them the promoted request took ahead of
/// the others (step traces).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct PrefillRows {
    pub prefill_rows: [usize; crate::pro_schedule::DP_OWNERS],
    pub lane_rows: [usize; crate::pro_schedule::DP_OWNERS],
}
