//! SGLang's prefill delayer (`--enable-prefill-delayer`, `srt/managers/prefill_delayer.py`) for the serving
//! scheduler, host side only.
//!
//! The ranks run in lockstep: while one rank prefills, a rank with nothing to prefill decodes one token in the time
//! of the prefill step, or idles. With the delayer a rank that could take a new prompt holds it back until every
//! rank could, so that the ranks prefill in the same steps. Before each plan that may prefill, every rank tells the
//! others whether it could take a prompt ([`Ask`]); every rank then takes the same decision from the same eight
//! asks ([`PrefillDelayer::decide`]):
//!
//! - no rank could: nothing to hold back.
//! - some could, some not: held back, at most `max_delay_passes` - 1 passes in a row, then released.
//! - all could: released, unless the fullest rank has fewer free request slots than the largest recent prefill had
//!   requests; then held back by the same bound (the first such pass is let through).
//! - a rank that could take a prompt and uses less of its KV pools than the low watermark releases everyone (off
//!   unless set).
//!
//! A chunked prompt's next piece is never held back, and counts as a prompt its rank could take. Not ported: the
//! trigger on the queue length (`prefill_delayer_queue_min_ratio`), which SGLang leaves off by default.

use std::collections::VecDeque;

/// SGLang's default of `--prefill-delayer-max-delay-passes`.
pub const DEFAULT_MAX_DELAY_PASSES: usize = 30;
/// The largest number of passes the configuration takes.
pub const MAX_DELAY_PASSES: usize = 1000;
/// The prefill attempts whose largest request count is remembered (`RecentPrefillBatchSizeTracker`).
const RECENT_ATTEMPTS: usize = 16;

/// What a rank tells the others before a plan that may prefill.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ask {
    /// It has a chunked prompt, or the first request of its queue has a free slot and room.
    pub prefillable: bool,
    /// It is prefillable and uses less of its pools than the low watermark.
    pub below_watermark: bool,
    /// Requests it decodes.
    pub running: usize,
    /// The most requests one of its recent prefills had.
    pub max_prefill: usize,
}

/// Why a pass was let through, or not (`output_reason`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    /// No rank could take a prompt.
    Nothing,
    NoWait,
    WaitSuccess,
    WaitTimeout,
    LowWatermark,
    Delay,
}

/// How often each decision was taken (the worker's report; equal on every rank but for `held`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DelayStats {
    pub no_wait: usize,
    pub wait_success: usize,
    pub wait_timeout: usize,
    pub low_watermark: usize,
    /// Passes held back, and those of them in which this rank could have taken a prompt.
    pub delay: usize,
    pub held: usize,
}

impl DelayStats {
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({"no_wait": self.no_wait, "wait_success": self.wait_success, "wait_timeout": self.wait_timeout,
                           "low_watermark": self.low_watermark, "delay": self.delay, "held": self.held})
    }
}

/// The delayer of one rank. Fed the same asks, every rank's copy takes the same decisions.
#[derive(Clone, Debug)]
pub struct PrefillDelayer {
    max_delay_passes: usize,
    low_watermark: Option<f64>,
    /// Passes held back in a row; `None` when the last pass was not.
    delayed: Option<usize>,
    /// The first pass held back for want of request slots alone is let through (`skip_first_delayer`).
    skip_first: bool,
    /// Request counts of this rank's last prefill attempts.
    recent: VecDeque<usize>,
    pub stats: DelayStats,
}

impl PrefillDelayer {
    pub fn new(max_delay_passes: usize, low_watermark: Option<f64>) -> PrefillDelayer {
        PrefillDelayer { max_delay_passes, low_watermark, delayed: None, skip_first: true, recent: VecDeque::new(), stats: DelayStats::default() }
    }

    /// This rank's ask: whether it could take a prompt, the share of its fuller KV pool that no eviction could
    /// free, and the requests it decodes.
    pub fn ask(&self, prefillable: bool, usage: f64, running: usize) -> Ask {
        Ask {
            prefillable,
            below_watermark: prefillable && self.low_watermark.is_some_and(|w| usage < w),
            running,
            max_prefill: self.recent.iter().copied().max().unwrap_or(0),
        }
    }

    /// Records this pass's prefill attempt: the requests it took, or, when it was held back, those it could have
    /// taken at most (the waiting requests, up to the free slots). A pass without a prompt records nothing.
    pub fn observe(&mut self, prefillable: bool, taken: usize, waiting: usize, free_slots: usize) {
        let n = match taken {
            0 if prefillable => waiting.max(1).min(free_slots.max(1)),
            n => n,
        };
        if n > 0 {
            if self.recent.len() == RECENT_ATTEMPTS {
                self.recent.pop_front();
            }
            self.recent.push_back(n);
        }
    }

    /// `_negotiate_should_allow_prefill_pure`: whether the ranks may take new prompts in this pass, from every
    /// rank's ask; `rank` is this one, `max_running` the requests a rank runs at most.
    pub fn decide(&mut self, asks: &[Ask], rank: usize, max_running: usize) -> bool {
        let reason = self.reason(asks, max_running);
        let s = &mut self.stats;
        match reason {
            Reason::Nothing => {}
            Reason::NoWait => s.no_wait += 1,
            Reason::WaitSuccess => s.wait_success += 1,
            Reason::WaitTimeout => s.wait_timeout += 1,
            Reason::LowWatermark => s.low_watermark += 1,
            Reason::Delay => {
                s.delay += 1;
                s.held += usize::from(asks[rank].prefillable);
            }
        }
        self.delayed = match reason {
            Reason::Delay => Some(self.delayed.unwrap_or(0) + 1),
            _ => None,
        };
        reason != Reason::Delay
    }

    fn reason(&mut self, asks: &[Ask], max_running: usize) -> Reason {
        let able = asks.iter().filter(|a| a.prefillable).count();
        if able == 0 {
            return Reason::Nothing;
        }
        if asks.iter().any(|a| a.below_watermark) {
            return Reason::LowWatermark;
        }
        let bounded = if self.delayed.unwrap_or(0) + 1 < self.max_delay_passes { Reason::Delay } else { Reason::WaitTimeout };
        if able < asks.len() {
            return bounded;
        }
        let running = asks.iter().map(|a| a.running).max().unwrap_or(0);
        let prefill = asks.iter().map(|a| a.max_prefill).max().unwrap_or(0);
        if max_running.saturating_sub(running) < prefill && !std::mem::take(&mut self.skip_first) {
            return bounded;
        }
        if self.delayed.is_some() {
            Reason::WaitSuccess
        } else {
            Reason::NoWait
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RUN: usize = 32;

    fn asks(able: &[bool]) -> Vec<Ask> {
        able.iter().map(|&prefillable| Ask { prefillable, ..Ask::default() }).collect()
    }

    /// Some ranks able, some not: held back `max_delay_passes` - 1 passes, then let through, then counted anew.
    #[test]
    fn a_mixed_pass_waits_up_to_the_bound() {
        let mut d = PrefillDelayer::new(4, None);
        let mixed = asks(&[true, false, true]);
        let got: Vec<bool> = (0..9).map(|_| d.decide(&mixed, 0, RUN)).collect();
        assert_eq!(got, [false, false, false, true, false, false, false, true, false]);
        assert_eq!(d.stats, DelayStats { wait_timeout: 2, delay: 7, held: 7, ..DelayStats::default() });
        // The rank with nothing to prefill holds nothing back itself.
        let mut other = PrefillDelayer::new(4, None);
        other.decide(&mixed, 1, RUN);
        assert_eq!((other.stats.delay, other.stats.held), (1, 0));
        // A bound of 1 never waits.
        assert!(PrefillDelayer::new(1, None).decide(&mixed, 0, RUN));
    }

    /// All able: at once, whether or not they waited; none able: the wait is forgotten.
    #[test]
    fn a_pass_with_every_rank_able_goes() {
        let mut d = PrefillDelayer::new(4, None);
        assert!(d.decide(&asks(&[true, true]), 0, RUN));
        assert!(!d.decide(&asks(&[true, false]), 0, RUN));
        assert!(d.decide(&asks(&[true, true]), 0, RUN));
        assert_eq!((d.stats.no_wait, d.stats.wait_success), (1, 1));
        for _ in 0..2 {
            assert!(!d.decide(&asks(&[true, false]), 0, RUN));
        }
        assert!(d.decide(&asks(&[false, false]), 0, RUN));
        let left: Vec<bool> = (0..4).map(|_| d.decide(&asks(&[true, false]), 0, RUN)).collect();
        assert_eq!(left, [false, false, false, true]);
    }

    /// All able, but the fullest rank has fewer free slots than a recent prefill had requests: the first such
    /// pass goes, the next ones wait up to the bound, or until the slots are there.
    #[test]
    fn full_ranks_wait_for_slots() {
        let mut full = asks(&[true, true]);
        full[1].running = 30;
        full[0].max_prefill = 3;
        let mut d = PrefillDelayer::new(3, None);
        let got: Vec<bool> = (0..4).map(|_| d.decide(&full, 0, RUN)).collect();
        assert_eq!(got, [true, false, false, true]);
        assert!(!d.decide(&full, 0, RUN));
        full[1].running = 29;
        assert!(d.decide(&full, 0, RUN));
        assert_eq!(d.stats.wait_success, 1);
    }

    /// A prefillable rank below the watermark lets every rank go; without a watermark none is below it.
    #[test]
    fn an_empty_rank_lets_everyone_go() {
        let d = PrefillDelayer::new(30, Some(0.5));
        assert!(d.ask(true, 0.4, 0).below_watermark);
        assert!(!d.ask(true, 0.5, 0).below_watermark && !d.ask(false, 0.1, 0).below_watermark);
        assert!(!PrefillDelayer::new(30, None).ask(true, 0.0, 0).below_watermark);
        let mut d = d;
        assert!(d.decide(&[d.ask(true, 0.4, 0), Ask::default()], 0, RUN));
        assert!(!d.decide(&[d.ask(true, 0.6, 0), Ask::default()], 0, RUN));
        assert_eq!((d.stats.low_watermark, d.stats.delay), (1, 1));
    }

    /// The attempts remembered: the requests taken, or an estimate for a pass held back; the last 16.
    #[test]
    fn recent_attempts_keep_the_largest_of_sixteen() {
        let mut d = PrefillDelayer::new(30, None);
        d.observe(false, 0, 9, 9);
        assert_eq!(d.ask(true, 0.0, 0).max_prefill, 0);
        d.observe(true, 0, 9, 5);
        assert_eq!(d.ask(true, 0.0, 0).max_prefill, 5);
        // A chunked prompt alone (nothing waiting), and a full rank, count one.
        d.observe(true, 0, 0, 5);
        d.observe(true, 0, 7, 0);
        d.observe(true, 8, 0, 0);
        assert_eq!(d.ask(true, 0.0, 0).max_prefill, 8);
        for _ in 0..RECENT_ATTEMPTS {
            d.observe(true, 2, 0, 0);
        }
        assert_eq!(d.ask(true, 0.0, 0).max_prefill, 2);
    }
}
