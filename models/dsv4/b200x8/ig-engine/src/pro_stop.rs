//! Stop-token sets and the per-request finish rule.
//!
//! A set of stop ids (profile EOS ids merged with `stop_token_ids`),
//! `min_new_tokens`, and stop ids that never reach the client. The live planner
//! (`ProScheduler::complete_step`) applies this rule to every request, and
//! `dsv4pro-serve` uses the same module; `commit` is that token loop (accepted
//! drafts first, then the bonus token, stop at the first finish). A stop id
//! ends the request before `max_new_tokens` does when both fall on one token,
//! as the C2 mock backend orders them.

/// How the rule ended a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopFinish {
    /// `max_new_tokens` reached.
    Length,
    /// This stop id was sampled (not delivered).
    Stop(u32),
}

/// Sorted, deduplicated stop ids of one request.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StopSet {
    ids: Vec<u32>,
}

impl StopSet {
    pub fn new(ids: impl IntoIterator<Item = u32>) -> Self {
        let mut ids: Vec<u32> = ids.into_iter().collect();
        ids.sort_unstable();
        ids.dedup();
        Self { ids }
    }

    pub fn contains(&self, token: u32) -> bool {
        self.ids.binary_search(&token).is_ok()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn ids(&self) -> &[u32] {
        &self.ids
    }
}

/// Generation limits and progress of one live request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Progress {
    pub max_new_tokens: u32,
    pub min_new_tokens: u32,
    pub generated: u32,
}

/// Result of committing one step's tokens for one request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Committed {
    /// Tokens to deliver to the client (a stop token is not delivered).
    pub deliver: Vec<u32>,
    /// Tokens the request consumed (delivered ones plus a stop token).
    pub consumed: u32,
    pub finish: Option<StopFinish>,
}

impl Progress {
    /// Whether a stop id may end the request at the next generated token.
    /// While this is false the device sampler masks every stop id.
    pub fn stop_allowed(&self) -> bool {
        self.generated >= self.min_new_tokens
    }

    /// Commit `tokens` (accepted drafts, then the bonus token) in order and
    /// stop at the first finish. Tokens after a finish are dropped: with a
    /// decode future or a verify continuation the device may already have run
    /// one more step for this request, and its rows are discarded here, as
    /// SGLang's overlap scheduler discards the step after a finish.
    pub fn commit(&mut self, stops: &StopSet, tokens: &[u32]) -> Committed {
        let mut out = Committed { deliver: Vec::with_capacity(tokens.len()), consumed: 0, finish: None };
        for &token in tokens {
            if self.generated >= self.max_new_tokens {
                break;
            }
            let stop = self.stop_allowed() && stops.contains(token);
            self.generated += 1;
            out.consumed += 1;
            if stop {
                out.finish = Some(StopFinish::Stop(token));
                break;
            }
            out.deliver.push(token);
            if self.generated == self.max_new_tokens {
                out.finish = Some(StopFinish::Length);
                break;
            }
        }
        out
    }

    /// Room the planner may still assume for a request that has not finished:
    /// the decode future and the verify continuation need `rows` more tokens
    /// without reaching `max_new_tokens`. A stop id does not limit this; a stop
    /// only discards the speculative rows (see `commit`).
    pub fn has_room(&self, rows: u32) -> bool {
        self.generated + rows < self.max_new_tokens
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn progress(max: u32, min: u32) -> Progress {
        Progress { max_new_tokens: max, min_new_tokens: min, generated: 0 }
    }

    #[test]
    fn set_is_sorted_and_deduplicated() {
        let stops = StopSet::new([7, 1, 7, 3]);
        assert_eq!(stops.ids(), &[1, 3, 7]);
        assert!(stops.contains(3) && !stops.contains(2));
    }

    #[test]
    fn any_stop_id_finishes_and_is_not_delivered() {
        let stops = StopSet::new([1, 128_803]);
        let mut p = progress(16, 0);
        let c = p.commit(&stops, &[5, 128_803, 9]);
        assert_eq!(c.deliver, vec![5]);
        assert_eq!(c.consumed, 2);
        assert_eq!(c.finish, Some(StopFinish::Stop(128_803)));
        assert_eq!(p.generated, 2);
    }

    #[test]
    fn min_new_tokens_keeps_stop_ids_as_text() {
        let stops = StopSet::new([1]);
        let mut p = progress(16, 2);
        let c = p.commit(&stops, &[1, 1]);
        assert_eq!(c.deliver, vec![1, 1]);
        assert_eq!(c.finish, None);
        let c = p.commit(&stops, &[1]);
        assert_eq!(c.finish, Some(StopFinish::Stop(1)));
        assert!(c.deliver.is_empty());
    }

    #[test]
    fn length_finish_drops_speculative_tail() {
        let stops = StopSet::default();
        let mut p = progress(3, 0);
        assert_eq!(p.commit(&stops, &[4, 5]).finish, None);
        let c = p.commit(&stops, &[6, 7]);
        assert_eq!(c.deliver, vec![6]);
        assert_eq!(c.finish, Some(StopFinish::Length));
        assert_eq!(p.generated, 3);
        assert_eq!(p.commit(&stops, &[8]).consumed, 0);
    }

    #[test]
    fn stop_on_the_last_allowed_token_reports_stop() {
        let stops = StopSet::new([1]);
        let mut p = progress(2, 0);
        p.commit(&stops, &[4]);
        assert_eq!(p.commit(&stops, &[1]).finish, Some(StopFinish::Stop(1)));
    }

    #[test]
    fn room_ignores_stop_ids() {
        let mut p = progress(6, 0);
        p.commit(&StopSet::new([1]), &[4, 4]);
        assert!(p.has_room(3));
        assert!(!p.has_room(4));
    }
}
