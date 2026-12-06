//! Constraints that start after the reasoning block: SGLang 0.5.22's
//! `ReasonerGrammarObject` (`python/sglang/srt/constrained/reasoner_grammar_backend.py`,
//! Apache-2.0) without strict thinking (no token filter while reasoning).
//!
//! With a `--reasoning-parser` configured, SGLang defers json_schema, regex,
//! ebnf and structural-tag constraints until the reasoning end sequence
//! (`</think>` encoded) has been generated: while reasoning every token is
//! allowed and the inner grammar sees nothing; the end sequence itself is not
//! fed to it either. GLM's whole-turn tool-call grammar owns the reasoning
//! block and is not gated.
//!
//! Draft handling (not in SGLang's object): draft tokens inside the reasoning
//! block are all valid and their mask rows all-allow; from the token that
//! completes the end sequence on, the inner grammar takes over.

use anyhow::Result;

use crate::handle::GrammarHandle;

/// `TokenSequenceMatcher`: KMP matching of the reasoning end sequence.
#[derive(Debug, Clone)]
struct SequenceMatcher {
    pattern: Vec<u32>,
    prefix: Vec<usize>,
}

impl SequenceMatcher {
    fn new(pattern: Vec<u32>) -> Self {
        let mut prefix = vec![0; pattern.len()];
        let mut matched = 0;
        for index in 1..pattern.len() {
            while matched > 0 && pattern[index] != pattern[matched] {
                matched = prefix[matched - 1];
            }
            if pattern[index] == pattern[matched] {
                matched += 1;
            }
            prefix[index] = matched;
        }
        Self { pattern, prefix }
    }

    fn advance(&self, mut matched: usize, token: u32) -> usize {
        while matched > 0 && token != self.pattern[matched] {
            matched = self.prefix[matched - 1];
        }
        if token == self.pattern[matched] {
            matched += 1;
        }
        matched
    }
}

/// The reasoning phase bookkeeping of `ReasonerGrammarObject`.
#[derive(Debug, Clone)]
struct Phase {
    tokens_in_think: i64,
    tokens_after_end: i64,
    matched: usize,
    history: Vec<usize>,
}

impl Phase {
    fn thinking(&self) -> bool {
        self.tokens_in_think >= 0 && self.tokens_after_end == -1
    }

    fn generation(&self) -> bool {
        self.tokens_after_end >= 0
    }

    /// `transfer_state`.
    fn transfer(&mut self, end: &SequenceMatcher, token: u32) {
        if self.thinking() {
            let previous = self.matched;
            self.history.push(previous);
            let matched = end.advance(previous, token);
            if matched == end.pattern.len() {
                self.matched = 0;
                self.tokens_after_end = 0;
            } else {
                self.tokens_in_think += previous as i64 + 1 - matched as i64;
                self.matched = matched;
            }
        } else if self.generation() {
            self.tokens_after_end += 1;
        }
    }

    /// `rollback_state`.
    fn rollback(&mut self) {
        if self.thinking() {
            if let Some(previous) = self.history.pop() {
                self.tokens_in_think -= previous as i64 + 1 - self.matched as i64;
                self.matched = previous;
            }
        } else if self.generation() {
            if self.tokens_after_end == 0 {
                if let Some(previous) = self.history.pop() {
                    self.tokens_after_end = -1;
                    self.matched = previous;
                }
            } else if self.tokens_after_end > 0 {
                self.tokens_after_end -= 1;
            }
        }
    }
}

/// A grammar that applies once the reasoning end sequence has been generated.
pub struct ReasoningGate {
    inner: GrammarHandle,
    end: SequenceMatcher,
    phase: Phase,
    /// EOS ids refused while reasoning (empty: everything is allowed, as in
    /// SGLang); see [`ReasoningGate::block_eos_while_reasoning`].
    blocked_eos: Vec<u32>,
}

impl ReasoningGate {
    /// `think_end_ids` is the reasoning end token encoded (`</think>`);
    /// `reasoning` says whether the request starts inside the reasoning block
    /// (SGLang's `require_reasoning`, the chat formatter's `force_reasoning`).
    /// An empty end sequence never closes the reasoning block.
    pub fn new(inner: GrammarHandle, think_end_ids: Vec<u32>, reasoning: bool) -> Self {
        let reasoning = reasoning && !think_end_ids.is_empty();
        Self {
            inner,
            end: SequenceMatcher::new(think_end_ids),
            phase: Phase {
                tokens_in_think: if reasoning { 0 } else { -1 },
                tokens_after_end: if reasoning { -1 } else { 0 },
                matched: 0,
                history: Vec::new(),
            },
            blocked_eos: Vec::new(),
        }
    }

    /// Refuse the grammar's EOS ids while reasoning, so that the answer cannot
    /// end before the reasoning block closes; every other token stays allowed.
    /// A deliberate departure from SGLang and vLLM (both allow EOS while
    /// reasoning), meant for a forced tool_choice, where an answer that stops
    /// inside the reasoning block carries no tool call. Off unless asked for.
    pub fn block_eos_while_reasoning(mut self, on: bool) -> Self {
        self.blocked_eos = if on { self.inner.eos_tokens().to_vec() } else { Vec::new() };
        self
    }

    /// A mask row while reasoning: everything, minus the blocked EOS ids.
    fn reasoning_row(&self, out: &mut [u32]) {
        out.fill(u32::MAX);
        for &eos in &self.blocked_eos {
            if let Some(word) = out.get_mut(eos as usize / 32) {
                *word &= !(1 << (eos % 32));
            }
        }
    }

    /// The first draft token among `draft[..end]` that is a blocked EOS.
    fn first_blocked(&self, draft: &[u32], end: usize) -> Option<usize> {
        draft[..end].iter().position(|t| self.blocked_eos.contains(t))
    }

    /// The grammar is in force (the reasoning block has ended).
    pub fn in_generation(&self) -> bool {
        self.phase.generation()
    }

    /// `u32` words per mask row.
    pub fn words(&self) -> usize {
        self.inner.words()
    }

    /// Row `row` of `bitmap`: all-allow while reasoning (minus the blocked EOS
    /// ids, if any), else the grammar's mask.
    pub fn fill_mask(&self, row: usize, bitmap: &mut [u32]) -> Result<()> {
        if self.phase.generation() {
            return self.inner.fill_mask(row, bitmap);
        }
        let words = self.inner.words();
        if let Some(out) = bitmap.get_mut(row * words..(row + 1) * words) {
            self.reasoning_row(out);
        }
        Ok(())
    }

    /// `ReasonerGrammarObject.accept_token`.
    pub fn accept_token(&mut self, token: u32) -> Result<()> {
        if self.phase.generation() {
            self.inner.accept_token(token)?;
        }
        self.phase.transfer(&self.end, token);
        Ok(())
    }

    pub fn accept_tokens(&mut self, tokens: &[u32]) -> Result<()> {
        tokens.iter().try_for_each(|&t| self.accept_token(t))
    }

    /// `ReasonerGrammarObject.rollback`.
    pub fn rollback(&mut self, n: usize) -> Result<()> {
        let after = self.phase.tokens_after_end.max(0) as usize;
        let inner_steps = n.min(after);
        if inner_steps > 0 {
            self.inner.rollback(inner_steps)?;
        }
        for _ in 0..n {
            self.phase.rollback();
        }
        Ok(())
    }

    /// Draft tokens up to the end of the reasoning block are all valid; the
    /// rest are validated by the grammar. Returns the end of the reasoning
    /// block in `draft`, as an index, when it ends there.
    fn split_draft(&self, draft: &[u32]) -> Option<usize> {
        if self.phase.generation() {
            return Some(0);
        }
        let mut phase = self.phase.clone();
        for (i, &t) in draft.iter().enumerate() {
            phase.transfer(&self.end, t);
            if phase.generation() {
                return Some(i + 1);
            }
        }
        None
    }

    /// How many leading draft tokens are allowed, without advancing.
    pub fn validate_draft(&self, draft: &[u32]) -> Result<usize> {
        let split = self.split_draft(draft);
        if let Some(k) = self.first_blocked(draft, split.unwrap_or(draft.len())) {
            return Ok(k);
        }
        match split {
            None => Ok(draft.len()),
            Some(start) => Ok(start + self.inner.validate_draft(&draft[start..])?),
        }
    }

    /// Masks for a draft chain (see [`GrammarHandle::fill_draft_masks`]); rows
    /// inside the reasoning block are all-allow (minus blocked EOS ids).
    pub fn fill_draft_masks(&self, base_row: usize, draft: &[u32], bitmap: &mut [u32]) -> Result<usize> {
        let words = self.inner.words();
        let allow_row = |bitmap: &mut [u32], row: usize| {
            if let Some(out) = bitmap.get_mut(row * words..(row + 1) * words) {
                self.reasoning_row(out);
            }
        };
        let split = self.split_draft(draft);
        // A blocked EOS inside the reasoning block: rows up to it, then stop.
        if let Some(k) = self.first_blocked(draft, split.unwrap_or(draft.len())) {
            for row in 0..=k {
                allow_row(bitmap, base_row + row);
            }
            return Ok(k);
        }
        match split {
            Some(0) => self.inner.fill_draft_masks(base_row, draft, bitmap),
            Some(start) => {
                for row in 0..start {
                    allow_row(bitmap, base_row + row);
                }
                Ok(start + self.inner.fill_draft_masks(base_row + start, &draft[start..], bitmap)?)
            }
            None => {
                for row in 0..=draft.len() {
                    allow_row(bitmap, base_row + row);
                }
                Ok(draft.len())
            }
        }
    }

    /// The grammar ended (only stop tokens remain) after the reasoning block.
    pub fn is_terminated(&self) -> bool {
        self.phase.generation() && (self.inner.is_terminated() || self.inner.is_stopped())
    }
}

impl inferground_backend::GrammarMatcher for ReasoningGate {
    fn fill_mask(&mut self, bitmap: &mut [u32]) {
        let _ = ReasoningGate::fill_mask(self, 0, bitmap);
    }

    fn accept(&mut self, tokens: &[u32]) -> bool {
        self.accept_tokens(tokens).is_ok()
    }

    fn valid_prefix(&mut self, draft: &[u32]) -> usize {
        self.validate_draft(draft).unwrap_or(0)
    }

    fn rollback(&mut self, n: usize) {
        let _ = ReasoningGate::rollback(self, n);
    }

    fn fill_draft_masks(&mut self, draft: &[u32], rows: &mut [u32]) -> usize {
        ReasoningGate::fill_draft_masks(self, 0, draft, rows).unwrap_or(0)
    }

    fn is_terminated(&self) -> bool {
        ReasoningGate::is_terminated(self)
    }

    fn vocab_words(&self) -> usize {
        self.words()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GrammarCompiler, GrammarSpec, VocabTokenEnv};

    /// Tokens: 0 "a", 1 "x", 2 "</", 3 "think>", 4 "y", 5 eos.
    fn compiler() -> GrammarCompiler {
        let vocab: Vec<Vec<u8>> = ["a", "x", "</", "think>", "y", "\u{0}eos"]
            .iter()
            .map(|t| t.as_bytes().to_vec())
            .collect();
        let env = VocabTokenEnv::from_vocab(vocab, 5).unwrap();
        GrammarCompiler::from_tok_env(env, vec![5]).unwrap()
    }

    fn allowed(gate: &ReasoningGate, t: u32) -> bool {
        let mut row = vec![0u32; gate.words()];
        gate.fill_mask(0, &mut row).unwrap();
        row[t as usize / 32] >> (t % 32) & 1 == 1
    }

    #[test]
    fn grammar_starts_after_the_end_sequence() {
        let c = compiler();
        let inner = c.compile(&GrammarSpec::Regex("x+".into())).unwrap();
        let mut gate = ReasoningGate::new(inner, vec![2, 3], true);
        assert!(allowed(&gate, 0) && allowed(&gate, 4));
        gate.accept_tokens(&[0, 2, 0, 2]).unwrap(); // "</" then not "think>": still reasoning
        assert!(allowed(&gate, 4));
        gate.accept_token(3).unwrap(); // "think>" completes the end sequence
        assert!(gate.in_generation());
        assert!(allowed(&gate, 1) && !allowed(&gate, 4));
        gate.accept_token(1).unwrap();
        gate.rollback(2).unwrap(); // back before "think>"
        assert!(!gate.in_generation() && allowed(&gate, 4));
    }

    #[test]
    fn drafts_cross_the_end_of_reasoning() {
        let c = compiler();
        let inner = c.compile(&GrammarSpec::Regex("x+".into())).unwrap();
        let gate = ReasoningGate::new(inner, vec![2, 3], true);
        // a, </, think>, x, y: everything up to and including x is valid.
        assert_eq!(gate.validate_draft(&[0, 2, 3, 1, 4]).unwrap(), 4);
        let mut bitmap = vec![0u32; 6 * gate.words()];
        assert_eq!(gate.fill_draft_masks(0, &[0, 2, 3, 1, 4], &mut bitmap).unwrap(), 4);
        assert_eq!(bitmap[0], u32::MAX);
        assert_eq!(bitmap[3] >> 4 & 1, 0, "row after think> follows the grammar");
    }

    #[test]
    fn eos_while_reasoning_is_allowed_unless_blocked() {
        let c = compiler();
        let regex = || c.compile(&GrammarSpec::Regex("x+".into())).unwrap();
        // Default (SGLang, vLLM): EOS may end the answer inside the reasoning block.
        let gate = ReasoningGate::new(regex(), vec![2, 3], true);
        assert!(allowed(&gate, 5) && allowed(&gate, 0));
        assert_eq!(gate.validate_draft(&[0, 5]).unwrap(), 2);
        let gate = ReasoningGate::new(regex(), vec![2, 3], true).block_eos_while_reasoning(false);
        assert!(allowed(&gate, 5), "off is the default behaviour");

        let mut gate = ReasoningGate::new(regex(), vec![2, 3], true).block_eos_while_reasoning(true);
        assert!(!allowed(&gate, 5), "EOS refused while reasoning");
        assert!((0..5).all(|t| allowed(&gate, t)), "every other token stays allowed");
        // Drafts: an EOS inside the reasoning block is the first illegal token.
        assert_eq!(gate.validate_draft(&[0, 5, 0]).unwrap(), 1);
        let mut bitmap = vec![7u32; 4 * gate.words()];
        assert_eq!(gate.fill_draft_masks(0, &[0, 5, 0], &mut bitmap).unwrap(), 1);
        assert_eq!(bitmap[0], !(1u32 << 5));
        assert_eq!(bitmap[1], !(1u32 << 5), "the row that refuses the EOS");
        assert_eq!(&bitmap[2..], &[7, 7], "rows past it stay as set");
        // After </think> the grammar decides alone: x+ then EOS.
        assert_eq!(gate.validate_draft(&[2, 3, 1, 5]).unwrap(), 4);
        gate.accept_tokens(&[0, 2, 3]).unwrap();
        assert!(gate.in_generation() && !allowed(&gate, 5) && allowed(&gate, 1));
        gate.accept_token(1).unwrap();
        assert!(allowed(&gate, 5), "the grammar allows EOS once satisfied");
    }

    #[test]
    fn without_reasoning_the_grammar_applies_at_once() {
        let c = compiler();
        let inner = c.compile(&GrammarSpec::Regex("x+".into())).unwrap();
        let gate = ReasoningGate::new(inner, vec![2, 3], false);
        assert!(gate.in_generation() && !allowed(&gate, 0));
    }
}
