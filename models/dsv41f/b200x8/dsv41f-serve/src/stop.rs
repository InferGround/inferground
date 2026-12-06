//! Per-request finish rule: stop ids, `min_new_tokens`, `max_new_tokens`.
//!
//! One DSpark verify step emits up to `nextn + 1` tokens for a request (the
//! accepted drafts, then the bonus token). The rule walks them in order and
//! stops at the first finish, so tokens after a stop token are never shown
//! (the backend contract's stop semantics). Stop ids are masked on device while fewer than
//! `min_new_tokens` tokens exist; the host check below honours the same bound
//! so a stop id that still arrives early is treated as an ordinary token.

use inferground_backend::Finish;

/// The finish rule of one request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StopRule {
    ids: Vec<u32>,
    min_new: u32,
    max_new: u32,
}

/// What to do with one batch of tokens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Accepted {
    /// Leading tokens to forward to the client.
    pub emit: usize,
    /// Tokens counted as generated (`emit`, plus one for a stop token).
    pub consumed: usize,
    /// Set when the request is finished.
    pub finish: Option<Finish>,
}

impl StopRule {
    pub fn new(stop_ids: impl IntoIterator<Item = u32>, min_new: u32, max_new: u32) -> Self {
        let mut ids: Vec<u32> = stop_ids.into_iter().collect();
        ids.sort_unstable();
        ids.dedup();
        Self { ids, min_new: min_new.min(max_new), max_new }
    }

    pub fn max_new(&self) -> u32 {
        self.max_new
    }

    /// Apply the rule to `tokens` produced after `generated` earlier tokens.
    pub fn accept(&self, generated: u32, tokens: &[u32]) -> Accepted {
        let mut count = generated;
        for (index, &token) in tokens.iter().enumerate() {
            if count >= self.max_new {
                return Accepted { emit: index, consumed: index, finish: Some(Finish::Length) };
            }
            count += 1;
            if count > self.min_new && self.ids.binary_search(&token).is_ok() {
                return Accepted { emit: index, consumed: index + 1, finish: Some(Finish::Stop(token)) };
            }
        }
        let finish = (count >= self.max_new).then_some(Finish::Length);
        Accepted { emit: tokens.len(), consumed: tokens.len(), finish }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_token_ends_the_step_and_is_not_emitted() {
        let rule = StopRule::new([1, 7, 1], 0, 100);
        let out = rule.accept(3, &[5, 6, 7, 8, 9]);
        assert_eq!(out, Accepted { emit: 2, consumed: 3, finish: Some(Finish::Stop(7)) });
    }

    #[test]
    fn length_cuts_a_multi_token_step() {
        let rule = StopRule::new([1], 0, 10);
        assert_eq!(rule.accept(8, &[4, 4, 4]), Accepted { emit: 2, consumed: 2, finish: Some(Finish::Length) });
        assert_eq!(rule.accept(7, &[4, 4, 4]), Accepted { emit: 3, consumed: 3, finish: Some(Finish::Length) });
        assert_eq!(rule.accept(0, &[4]).finish, None);
    }

    #[test]
    fn stop_ids_before_min_new_are_ordinary_tokens() {
        let rule = StopRule::new([1], 2, 10);
        assert_eq!(rule.accept(0, &[1, 1, 1]), Accepted { emit: 2, consumed: 3, finish: Some(Finish::Stop(1)) });
        // min_new above max_new is clamped: the stop id is never honoured and
        // the request ends on length.
        let rule = StopRule::new([1], 50, 3);
        assert_eq!(rule.accept(2, &[1, 1]), Accepted { emit: 1, consumed: 1, finish: Some(Finish::Length) });
    }
}
