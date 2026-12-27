//! Structured-output matcher handle.
//!
//! The frontend compiles the constraint (JSON schema, regex, ...) into one
//! matcher per request and moves it into [`crate::GenRequest::grammar`]. The
//! backend drives it from its own threads: before a step it asks for the
//! allowed-token bitmap of each constrained row, uploads it and applies it to
//! the logits on device; after the step it feeds back the accepted tokens.
//! The bitmap for step `n + 1` may be computed while step `n` runs on the GPU
//! (SGLang / xgrammar overlap).
//!
//! The concrete matcher (llguidance) lives in the frontend; backends only see
//! this object-safe trait.

use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// Per-request constrained-decoding state machine.
///
/// `Send` is the only thread requirement: a backend may move a matcher to, or
/// lend `&mut` access to, whichever thread fills its masks (a per-step scoped
/// thread, a resident mask worker, or its own step thread). Calls on one
/// matcher never overlap, since every state-changing method takes `&mut self`,
/// so implementations need no internal locking and need not be `Sync`.
pub trait GrammarMatcher: Send {
    /// Write the allowed-token bitmap for the next position into `bitmap`
    /// (bit `t` of word `t / 32` set = token `t` allowed). `bitmap.len()` must
    /// be `vocab_words()`.
    fn fill_mask(&mut self, bitmap: &mut [u32]);

    /// Advance by tokens that were committed for this request. Returns `false`
    /// if a token was rejected (the request should then end with an error).
    fn accept(&mut self, tokens: &[u32]) -> bool;

    /// Length of the longest prefix of `draft` the matcher would accept from
    /// the current state, without changing the state. Used to cut speculative
    /// drafts at the first illegal token (SGLang EAGLE grammar handling).
    fn valid_prefix(&mut self, draft: &[u32]) -> usize;

    /// Undo the last `n` accepted tokens (speculative rollback).
    fn rollback(&mut self, n: usize);

    /// Masks along a speculative draft chain, for the verify step (SGLang
    /// EAGLE grammar handling, `fill_next_token_bitmask_par_with_draft_tokens`).
    /// `rows` holds `draft.len() + 1` rows of `vocab_words()` words; row `i`
    /// gets the mask after the first `i` draft tokens, for as long as each
    /// draft token is allowed. Rows after the first illegal draft token are
    /// left as the caller set them (set them all-allow beforehand). Returns
    /// how many draft tokens the grammar accepts; the state is the same on
    /// return as on entry.
    ///
    /// The default goes through `valid_prefix`, `fill_mask`, `accept` and
    /// `rollback`; implementations may override it with a single pass.
    fn fill_draft_masks(&mut self, draft: &[u32], rows: &mut [u32]) -> usize {
        let words = self.vocab_words();
        if words == 0 {
            return 0;
        }
        let legal = self.valid_prefix(draft);
        let mut advanced = 0;
        for (i, row) in rows.chunks_exact_mut(words).take(legal + 1).enumerate() {
            self.fill_mask(row);
            if i == legal || !self.accept(&draft[i..=i]) {
                break;
            }
            advanced += 1;
        }
        if advanced > 0 {
            self.rollback(advanced);
        }
        advanced
    }

    /// True when the grammar reached an accepting state that allows no
    /// further tokens except stop tokens.
    fn is_terminated(&self) -> bool;

    /// Number of `u32` words of the bitmap (`ceil(vocab / 32)`).
    fn vocab_words(&self) -> usize;

    /// For a constraint that waits for the end of the reasoning: a flag that
    /// turns true once an accepted token has started it. The frontend reads it
    /// after the request, to report a constraint that never started. `None`:
    /// the constraint covers the output from its first token.
    fn started(&self) -> Option<Arc<AtomicBool>> {
        None
    }
}

/// Owned matcher moved into a request.
pub struct GrammarHandle(pub Box<dyn GrammarMatcher>);

impl GrammarHandle {
    /// Wrap a matcher.
    pub fn new(m: impl GrammarMatcher + 'static) -> Self {
        Self(Box::new(m))
    }
}

impl std::ops::Deref for GrammarHandle {
    type Target = dyn GrammarMatcher;
    fn deref(&self) -> &Self::Target {
        &*self.0
    }
}

impl std::ops::DerefMut for GrammarHandle {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut *self.0
    }
}

impl std::fmt::Debug for GrammarHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GrammarHandle").field("vocab_words", &self.0.vocab_words()).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Accepts exactly the token sequence 0, 1, 2 (then nothing); 64 tokens.
    struct Seq {
        pos: usize,
    }

    impl GrammarMatcher for Seq {
        fn fill_mask(&mut self, bitmap: &mut [u32]) {
            bitmap.fill(0);
            if self.pos < 3 {
                bitmap[0] = 1 << self.pos;
            }
        }
        fn accept(&mut self, tokens: &[u32]) -> bool {
            for &t in tokens {
                if t as usize != self.pos || self.pos >= 3 {
                    return false;
                }
                self.pos += 1;
            }
            true
        }
        fn valid_prefix(&mut self, draft: &[u32]) -> usize {
            draft.iter().enumerate().take_while(|&(i, &t)| t as usize == self.pos + i && self.pos + i < 3).count()
        }
        fn rollback(&mut self, n: usize) {
            self.pos -= n;
        }
        fn is_terminated(&self) -> bool {
            self.pos == 3
        }
        fn vocab_words(&self) -> usize {
            2
        }
    }

    #[test]
    fn default_draft_masks_stop_at_the_first_illegal_token() {
        let mut m = Seq { pos: 0 };
        let mut rows = vec![u32::MAX; 4 * 2];
        // Draft 0, 1, 3: the third token is illegal.
        assert_eq!(m.fill_draft_masks(&[0, 1, 3], &mut rows), 2);
        assert_eq!(&rows[..6], &[1, 0, 2, 0, 4, 0]);
        assert_eq!(&rows[6..], &[u32::MAX, u32::MAX], "rows past the illegal token stay as set");
        assert_eq!(m.pos, 0, "state restored");

        let mut rows = vec![u32::MAX; 3 * 2];
        assert_eq!(m.fill_draft_masks(&[0, 1], &mut rows), 2);
        assert_eq!(rows, vec![1, 0, 2, 0, 4, 0]);
        assert_eq!(m.pos, 0);
    }
}
