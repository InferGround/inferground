//! Prompt-lookup drafts for DSpark verification (host only).
//!
//! A verify step feeds each request's last token and up to five draft tokens; the accepted
//! prefix plus one bonus token is emitted. The drafts are only guesses: every emitted token is
//! the main model's own, so where the drafts come from does not change the output. DSpark's draft
//! model is one source. This module is a second one: the longest suffix (8 down to 2 tokens) of
//! the request's own history (prompt and generated tokens) that occurred earlier, continued with
//! the tokens that followed its latest earlier occurrence. Text that restates its context
//! (retrieval, edits, summaries, repetition) is predicted almost perfectly this way; other text
//! is not, and [`DraftChoice`] then keeps the model's drafts.
//!
//! The choice per request and step uses hindsight: after a step the emitted tokens are known, so
//! the source that was not verified is scored against them at no cost in verify rows, and the
//! source with the better score over the last four steps drafts the next one.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Draft tokens per step (the DSpark block).
pub(in crate::decode40) const BLOCK: usize = super::DSPARK_BLOCK;
const MAX_GRAM: usize = 8;
const MIN_GRAM: usize = 2;
const HISTORY: usize = 4;

/// `DS41F_R12_LOOKUP_DRAFT=1` (default off): add the lookup source to DSpark verification.
pub(in crate::decode40) fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_R12_LOOKUP_DRAFT").as_deref() == Ok("1"))
}

/// The keys are already mixed 64-bit hashes.
#[derive(Default)]
struct Passthrough(u64);

impl Hasher for Passthrough {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0100_0000_01B3);
        }
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }
}

fn gram(ids: &[usize]) -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325 ^ ids.len() as u64;
    for &id in ids {
        hash = (hash ^ id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        hash ^= hash >> 32;
    }
    hash
}

/// The latest end position of every 2..=8-gram of one request's history.
#[derive(Default)]
pub(in crate::decode40) struct LookupIndex {
    last: HashMap<u64, u32, BuildHasherDefault<Passthrough>>,
    /// n-grams ending at positions below this are registered.
    indexed: usize,
}

impl LookupIndex {
    /// Register every n-gram that ends before the history's last token (the suffix that ends at
    /// the last token is what the next lookup searches for, so it must not match itself).
    fn advance(&mut self, ids: &[usize]) {
        let stop = ids.len().saturating_sub(1);
        while self.indexed < stop {
            let end = self.indexed;
            for n in MIN_GRAM..=MAX_GRAM.min(end + 1) {
                self.last.insert(gram(&ids[end + 1 - n..=end]), end as u32);
            }
            self.indexed += 1;
        }
    }

    /// Drafts for the positions after `ids`, or `None` when no suffix of at least two tokens
    /// occurred before. A continuation that runs past the end of the history continues into
    /// the drafts themselves, which is what makes a periodic text draft a whole block.
    pub(in crate::decode40) fn draft(&mut self, ids: &[usize]) -> Option<[usize; BLOCK]> {
        self.advance(ids);
        let len = ids.len();
        for n in (MIN_GRAM..=MAX_GRAM).rev() {
            if len <= n {
                continue;
            }
            let suffix = &ids[len - n..];
            let Some(&end) = self.last.get(&gram(suffix)) else { continue };
            let end = end as usize;
            if ids[end + 1 - n..=end] != *suffix {
                continue; // hash collision
            }
            let mut drafts = [0; BLOCK];
            for j in 0..BLOCK {
                let source = end + 1 + j;
                drafts[j] = if source < len { ids[source] } else { drafts[source - len] };
            }
            return Some(drafts);
        }
        None
    }
}

/// Which source drafted a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::decode40) enum Source {
    Model,
    Lookup,
    /// Neither source had drafts (the first step after a prefill without a lookup match).
    Placeholder,
}

/// One request's draft-source state.
#[derive(Default)]
pub(in crate::decode40) struct DraftChoice {
    index: LookupIndex,
    model_scores: [u8; HISTORY],
    lookup_scores: [u8; HISTORY],
    steps: usize,
    pending: Option<(Option<[usize; BLOCK]>, Option<[usize; BLOCK]>, Source)>,
}

impl DraftChoice {
    /// Choose this step's drafts for the history `ids` given the model's latest drafts.
    pub(in crate::decode40) fn choose(
        &mut self,
        ids: &[usize],
        model: Option<[usize; BLOCK]>,
    ) -> (Option<[usize; BLOCK]>, Source) {
        let lookup = self.index.draft(ids);
        let lookup_score: u32 = self.lookup_scores.iter().map(|&s| u32::from(s)).sum();
        let model_score: u32 = self.model_scores.iter().map(|&s| u32::from(s)).sum();
        let source = match (lookup, model) {
            (Some(_), None) => Source::Lookup,
            (Some(_), Some(_)) if lookup_score > model_score => Source::Lookup,
            (_, Some(_)) => Source::Model,
            (None, None) => Source::Placeholder,
        };
        self.pending = Some((model, lookup, source));
        match source {
            Source::Lookup => (lookup, source),
            Source::Model => (model, source),
            Source::Placeholder => (None, source),
        }
    }

    /// Score both sources against the tokens the step emitted. The verified source emitted
    /// `emitted.len()` tokens. The other one would have emitted at least its matching prefix
    /// plus one: exactly that when it mismatches inside the known tokens, and more than the
    /// verified source when it matches all of them.
    pub(in crate::decode40) fn observe(&mut self, emitted: &[usize]) {
        let Some((model, lookup, source)) = self.pending.take() else { return };
        let estimate = |drafts: Option<[usize; BLOCK]>, verified: bool| -> u8 {
            if verified {
                return emitted.len() as u8;
            }
            match drafts {
                None => 1,
                Some(drafts) => {
                    let matched = drafts.iter().zip(emitted).take_while(|(draft, token)| draft == token).count();
                    (matched + 1).min(BLOCK + 1) as u8
                }
            }
        };
        let slot = self.steps % HISTORY;
        self.model_scores[slot] = estimate(model, source == Source::Model);
        self.lookup_scores[slot] = estimate(lookup, source == Source::Lookup);
        self.steps += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_periodic_history_drafts_a_whole_block() {
        // Period 7 over 40 tokens: the next five tokens continue the period.
        let ids: Vec<usize> = (0..40).map(|i| 100 + i % 7).collect();
        let mut index = LookupIndex::default();
        let drafts = index.draft(&ids).expect("periodic history has a match");
        let expected: Vec<usize> = (40..45).map(|i| 100 + i % 7).collect();
        assert_eq!(drafts.to_vec(), expected);
    }

    #[test]
    fn a_constant_history_continues_into_its_own_drafts() {
        // The latest earlier occurrence of the suffix ends one token before the end, so only
        // the first draft comes from the history; the rest continue through the drafts.
        let ids = vec![7usize; 12];
        let mut index = LookupIndex::default();
        assert_eq!(index.draft(&ids), Some([7; BLOCK]));
    }

    #[test]
    fn a_history_without_a_repeated_pair_has_no_drafts() {
        let ids: Vec<usize> = (0..64).collect();
        let mut index = LookupIndex::default();
        assert_eq!(index.draft(&ids), None);
    }

    #[test]
    fn the_longest_and_latest_occurrence_wins_and_the_index_is_incremental() {
        // "1 2 3 9" early, "2 3 5" later: the suffix "1 2 3" (longer) continues with 9; after
        // more tokens the same index keeps answering from the extended history.
        let mut ids = vec![1usize, 2, 3, 9, 40, 2, 3, 5, 41, 1, 2, 3];
        let mut index = LookupIndex::default();
        assert_eq!(index.draft(&ids).map(|d| d[0]), Some(9));
        ids.extend([9, 40, 2, 3]);
        // Suffix "9 40 2 3" occurred at positions 3..=6 and is followed by 5.
        assert_eq!(index.draft(&ids).map(|d| d[0]), Some(5));
    }

    #[test]
    fn the_choice_follows_hindsight_and_starts_with_lookup_when_the_model_has_no_drafts() {
        let ids: Vec<usize> = (0..40).map(|i| 100 + i % 7).collect();
        let truth: Vec<usize> = (40..46).map(|i| 100 + i % 7).collect();
        let mut choice = DraftChoice::default();
        // First step after a prefill: no model drafts, lookup has a match.
        let (drafts, source) = choice.choose(&ids, None);
        assert_eq!(source, Source::Lookup);
        assert_eq!(drafts.unwrap().to_vec(), truth[..BLOCK]);
        choice.observe(&truth);
        // A model whose drafts are wrong keeps losing to lookup.
        let (_, source) = choice.choose(&ids, Some([1; BLOCK]));
        assert_eq!(source, Source::Lookup);
        choice.observe(&truth);
        // On a history lookup cannot predict, the model's drafts are used.
        let fresh: Vec<usize> = (0..64).collect();
        let mut other = DraftChoice::default();
        let (drafts, source) = other.choose(&fresh, Some([3; BLOCK]));
        assert_eq!((drafts, source), (Some([3; BLOCK]), Source::Model));
        assert_eq!(other.choose(&fresh, None).1, Source::Placeholder);
    }

    #[test]
    fn hindsight_credits_the_unverified_source_with_its_matching_prefix() {
        let ids: Vec<usize> = (0..40).map(|i| 100 + i % 7).collect();
        let truth: Vec<usize> = (40..46).map(|i| 100 + i % 7).collect();
        let mut choice = DraftChoice::default();
        // The model is verified and gets two tokens (one accepted draft plus the bonus); the
        // lookup drafts match both known tokens, so lookup is credited with three.
        let mut model = [0; BLOCK];
        model[0] = truth[0];
        let (_, source) = choice.choose(&ids, Some(model));
        assert_eq!(source, Source::Model);
        choice.observe(&truth[..2]);
        assert_eq!((choice.model_scores[0], choice.lookup_scores[0]), (2, 3));
        assert_eq!(choice.choose(&ids, Some(model)).1, Source::Lookup);
    }
}
