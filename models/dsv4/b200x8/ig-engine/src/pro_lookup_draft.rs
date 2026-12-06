//! R3 9.36: lookup drafts for the MTP verify span.
//!
//! The NextN layer drafts one token. Further drafts are copied from the
//! request's own text: the tokens that followed the most recent earlier
//! occurrence of the current ending (prompt, committed output and the
//! uncommitted NextN draft). The ending is matched at the longest of a few
//! fixed lengths that has an occurrence. Drafts are guesses the main model
//! verifies greedily, so a wrong one costs a row and never an output token.
use std::collections::HashMap;

/// Ending lengths tried, longest first.
pub const LOOKUP_NGRAMS: [usize; 4] = [16, 8, 4, 2];

fn fnv(tokens: &[i32]) -> u64 {
    tokens.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, &token| {
        (hash ^ u64::from(token as u32)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// One request's committed text with, per ending length, the position that
/// followed the most recent occurrence of every n-gram.
#[derive(Clone, Debug, Default)]
pub struct LookupHistory {
    text: Vec<i32>,
    /// `index[tier][hash of text[end - n..end]] = end`, the latest such `end`
    /// with `end < text.len()` (the following token is committed).
    index: [HashMap<u64, u32>; LOOKUP_NGRAMS.len()],
}

impl LookupHistory {
    pub fn new(prompt: &[i32]) -> Self {
        let mut history = Self { text: Vec::with_capacity(prompt.len() + 1024), index: Default::default() };
        for &token in prompt {
            history.push(token);
        }
        history
    }

    pub fn len(&self) -> usize {
        self.text.len()
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    /// Commit one token.
    pub fn push(&mut self, token: i32) {
        self.text.push(token);
        let end = self.text.len() - 1;
        for (tier, &n) in LOOKUP_NGRAMS.iter().enumerate() {
            if end >= n {
                self.index[tier].insert(fnv(&self.text[end - n..end]), end as u32);
            }
        }
    }

    /// Up to `count` drafts after `extra` (the uncommitted tokens that end the
    /// text, here the NextN draft): the tokens after the most recent earlier
    /// occurrence of the longest matching ending. The copy may run into
    /// `extra` and the drafts themselves (short periods).
    pub fn drafts(&self, extra: &[i32], count: usize) -> Vec<i32> {
        let total = self.text.len() + extra.len();
        let at = |position: usize, found: &[i32]| -> i32 {
            if position < self.text.len() {
                self.text[position]
            } else if position < total {
                extra[position - self.text.len()]
            } else {
                found[position - total]
            }
        };
        let mut ending = [0_i32; 16];
        for (tier, &n) in LOOKUP_NGRAMS.iter().enumerate() {
            if count == 0 || total < n {
                continue;
            }
            for (offset, slot) in ending[..n].iter_mut().enumerate() {
                *slot = at(total - n + offset, &[]);
            }
            let Some(&end) = self.index[tier].get(&fnv(&ending[..n])) else { continue };
            let end = end as usize;
            // The index is keyed by hash: keep the tier only for a true match.
            if end < n || self.text[end - n..end] != ending[..n] {
                continue;
            }
            let mut found = Vec::with_capacity(count);
            for k in 0..count {
                if end + k >= total + found.len() {
                    break;
                }
                found.push(at(end + k, &found));
            }
            return found;
        }
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_the_continuation_of_the_latest_occurrence() {
        let history = LookupHistory::new(&[1, 2, 3, 4, 5, 9, 1, 2, 3, 7, 8, 6, 1, 2]);
        // Ending (2, 3) with the draft 3: the latest "2 3" is followed by 7, 8.
        assert_eq!(history.drafts(&[3], 2), [7, 8]);
        assert_eq!(history.drafts(&[3], 3), [7, 8, 6]);
        // No earlier "2 5".
        assert!(history.drafts(&[5], 2).is_empty());
        assert!(history.drafts(&[3], 0).is_empty());
    }

    #[test]
    fn prefers_the_longest_matching_ending() {
        // "5 6 7 8" occurs once followed by 40; the shorter "7 8" occurs later followed by 50.
        let mut text = vec![5, 6, 7, 8, 40, 41, 0, 7, 8, 50, 51, 0, 5, 6, 7];
        let history = LookupHistory::new(&text);
        assert_eq!(history.drafts(&[8], 2), [40, 41]);
        text.truncate(12);
        text.extend([9, 6, 7]);
        // Now only "7 8" (and "6 7 8" which is not a tier) matches: the latest "7 8".
        assert_eq!(LookupHistory::new(&text).drafts(&[8], 2), [50, 51]);
    }

    #[test]
    fn a_short_period_copies_through_the_drafts() {
        // Period 2: the latest "1 2" before the ending is followed by tokens that run
        // into the uncommitted draft and the drafts themselves.
        let history = LookupHistory::new(&[1, 2, 1, 2, 1]);
        assert_eq!(history.drafts(&[2], 3), [1, 2, 1]);
        // Period 1.
        let history = LookupHistory::new(&[7, 7, 7, 7]);
        assert_eq!(history.drafts(&[7], 3), [7, 7, 7]);
    }

    #[test]
    fn committed_tokens_extend_the_index() {
        let mut history = LookupHistory::new(&[1, 2, 3]);
        assert!(history.drafts(&[4], 2).is_empty());
        for token in [4, 5, 6, 3] {
            history.push(token);
        }
        // "3 4" was followed by 5, 6.
        assert_eq!(history.drafts(&[4], 2), [5, 6]);
        assert_eq!(history.len(), 7);
    }

    #[test]
    fn a_looping_text_is_drafted_exactly() {
        // The official wave's shape: a prompt that repeats a block, an output that continues it.
        let block: Vec<i32> = (100..230).collect();
        let prompt: Vec<i32> = block.iter().cycle().take(8192).copied().collect();
        let mut history = LookupHistory::new(&prompt);
        let truth = |position: usize| block[position % block.len()];
        let mut position = prompt.len();
        for _ in 0..40 {
            // bonus = truth(position) is committed; the NextN draft is truth(position + 1).
            history.push(truth(position));
            let drafts = history.drafts(&[truth(position + 1)], 2);
            assert_eq!(drafts, [truth(position + 2), truth(position + 3)]);
            for step in 1..4 {
                history.push(truth(position + step));
            }
            position += 4;
        }
    }
}
