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
//! Unlike SGLang, which matches the end tag by its token ids, the gate matches
//! its text ([`ReasoningMarkers`]), as the reasoning parser does. A model can
//! spell the tag with ordinary tokens; by ids the constraint would then never
//! start, while the parser already hands the text out as the answer. A token
//! that ends the tag and carries more text (`>` and a newline) is allowed only
//! if the grammar takes the rest as the start of the answer, and the grammar
//! is advanced over it.
//!
//! A tool-call start inside the reasoning block also ends it, as SGLang 1.0.1's
//! object does (0.5.22's does not): the grammar takes over from the marker, and
//! where it cannot start with one, the token that would complete the marker is
//! refused. SGLang leaves out a marker that counts only at the start of a
//! line, since token ids do not show one; the text does.
//!
//! Draft handling (not in SGLang's object): draft tokens inside the reasoning
//! block are valid and their mask rows allow them; from the token that
//! completes the end tag on, the inner grammar takes over.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::{anyhow, Result};

use crate::handle::GrammarHandle;
use crate::reasoning_markers::{Hit, Progress, ReasoningMarkers};

/// Where the output is relative to the reasoning block.
#[derive(Debug, Clone)]
struct Phase {
    /// How much of each marker the output ends with, while reasoning.
    at: Progress,
    /// `at` before each token of the reasoning block, for rollback.
    history: Vec<Progress>,
    /// Tokens after the one that ended the reasoning; `None` while reasoning.
    after_end: Option<usize>,
    /// Tokens the grammar took for the text that ended the reasoning.
    opening: usize,
}

/// The tokens the grammar takes for the text that ends the reasoning, from
/// which it goes on; `None` if it refuses that text.
type Opening = Option<Arc<[u32]>>;

/// What a draft token does to a gate that is still reasoning.
enum Next {
    /// Still reasoning.
    Reasoning(Progress),
    /// The token ends the reasoning; the grammar takes these tokens for it.
    Opens(Arc<[u32]>),
    /// The token is not allowed.
    Refused,
}

/// A grammar that applies once the reasoning has ended.
pub struct ReasoningGate {
    inner: GrammarHandle,
    markers: Arc<ReasoningMarkers>,
    phase: Phase,
    /// EOS ids refused while reasoning (empty: everything is allowed, as in
    /// SGLang); see [`ReasoningGate::block_eos_while_reasoning`].
    blocked_eos: Vec<u32>,
    /// The grammar does not move while reasoning, so each answer holds until
    /// the reasoning ends.
    openings: RefCell<HashMap<(u32, Hit), Opening>>,
    /// An accepted token has started the grammar (`GrammarMatcher::started`).
    started: Arc<AtomicBool>,
}

impl ReasoningGate {
    /// `markers` end the reasoning block
    /// ([`GrammarCompiler::reasoning_markers`](crate::GrammarCompiler::reasoning_markers));
    /// `reasoning` says whether the request starts inside it (SGLang's
    /// `require_reasoning`, the chat formatter's `force_reasoning`).
    pub fn new(inner: GrammarHandle, markers: Arc<ReasoningMarkers>, reasoning: bool) -> Self {
        Self {
            inner,
            phase: Phase {
                at: markers.start(),
                history: Vec::new(),
                after_end: if reasoning { None } else { Some(0) },
                opening: 0,
            },
            markers,
            blocked_eos: Vec::new(),
            openings: RefCell::default(),
            started: Arc::new(AtomicBool::new(!reasoning)),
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

    /// The tokens the grammar takes when `token` ends the reasoning at `hit`.
    fn opening(&self, token: u32, hit: Hit) -> Opening {
        self.openings
            .borrow_mut()
            .entry((token, hit))
            .or_insert_with(|| {
                self.markers
                    .openings(token, hit)
                    .into_iter()
                    .find(|ids| ids.is_empty() || self.inner.validate_draft(ids).is_ok_and(|n| n == ids.len()))
                    .map(Arc::from)
            })
            .clone()
    }

    /// `token` after `at`, while reasoning.
    fn next(&self, at: Progress, token: u32) -> Next {
        match self.markers.advance(at, token) {
            Ok(at) => Next::Reasoning(at),
            Err(hit) => self.opening(token, hit).map_or(Next::Refused, Next::Opens),
        }
    }

    /// A mask row while reasoning: everything, minus the blocked EOS ids and
    /// the tokens that would end the reasoning with text the grammar refuses.
    fn reasoning_row(&self, at: Progress, out: &mut [u32]) {
        out.fill(u32::MAX);
        let mut refuse = |token: u32| {
            if let Some(word) = out.get_mut(token as usize / 32) {
                *word &= !(1 << (token % 32));
            }
        };
        self.blocked_eos.iter().for_each(|&eos| refuse(eos));
        for token in self.markers.closing_tokens(at) {
            if matches!(self.next(at, token), Next::Refused) {
                refuse(token);
            }
        }
    }

    /// The grammar is in force (the reasoning block has ended).
    pub fn in_generation(&self) -> bool {
        self.phase.after_end.is_some()
    }

    /// `u32` words per mask row.
    pub fn words(&self) -> usize {
        self.inner.words()
    }

    /// Row `row` of `bitmap`: while reasoning, everything but the tokens the
    /// gate refuses there; else the grammar's mask.
    pub fn fill_mask(&self, row: usize, bitmap: &mut [u32]) -> Result<()> {
        if self.in_generation() {
            return self.inner.fill_mask(row, bitmap);
        }
        let words = self.inner.words();
        if let Some(out) = bitmap.get_mut(row * words..(row + 1) * words) {
            self.reasoning_row(self.phase.at, out);
        }
        Ok(())
    }

    /// `ReasonerGrammarObject.accept_token`.
    pub fn accept_token(&mut self, token: u32) -> Result<()> {
        if let Some(after) = &mut self.phase.after_end {
            self.inner.accept_token(token)?;
            *after += 1;
            return Ok(());
        }
        let before = self.phase.at;
        match self.next(before, token) {
            Next::Reasoning(at) => self.phase.at = at,
            Next::Opens(ids) => {
                self.inner.accept_tokens(&ids)?;
                self.phase.opening = ids.len();
                self.phase.after_end = Some(0);
                self.started.store(true, Ordering::Relaxed);
            }
            Next::Refused => return Err(anyhow!("token {token} ends the reasoning with text the grammar refuses")),
        }
        self.phase.history.push(before);
        Ok(())
    }

    pub fn accept_tokens(&mut self, tokens: &[u32]) -> Result<()> {
        tokens.iter().try_for_each(|&t| self.accept_token(t))
    }

    /// `ReasonerGrammarObject.rollback`.
    pub fn rollback(&mut self, n: usize) -> Result<()> {
        let mut left = n;
        if let Some(after) = self.phase.after_end {
            let back_to_reasoning = n > after && !self.phase.history.is_empty();
            let answer = n.min(after);
            self.inner.rollback(answer + if back_to_reasoning { self.phase.opening } else { 0 })?;
            left -= answer;
            self.phase.after_end = if back_to_reasoning { None } else { Some(after - answer) };
        }
        for _ in 0..left {
            let Some(at) = self.phase.history.pop() else { break };
            self.phase.at = at;
        }
        Ok(())
    }

    /// How many leading draft tokens are allowed, without advancing: inside
    /// the reasoning block all but the refused ones, then the grammar's.
    pub fn validate_draft(&self, draft: &[u32]) -> Result<usize> {
        if self.in_generation() {
            return self.inner.validate_draft(draft);
        }
        let mut at = self.phase.at;
        for (i, &token) in draft.iter().enumerate() {
            if self.blocked_eos.contains(&token) {
                return Ok(i);
            }
            match self.next(at, token) {
                Next::Reasoning(next) => at = next,
                Next::Refused => return Ok(i),
                Next::Opens(ids) => {
                    let rest = &draft[i + 1..];
                    if ids.is_empty() {
                        return Ok(i + 1 + self.inner.validate_draft(rest)?);
                    }
                    let legal = self.inner.validate_draft(&[&ids, rest].concat())?;
                    return Ok(i + 1 + legal.saturating_sub(ids.len()));
                }
            }
        }
        Ok(draft.len())
    }

    /// Masks for a draft chain (see [`GrammarHandle::fill_draft_masks`]); rows
    /// inside the reasoning block are as in [`ReasoningGate::fill_mask`].
    pub fn fill_draft_masks(&self, base_row: usize, draft: &[u32], bitmap: &mut [u32]) -> Result<usize> {
        if self.in_generation() {
            return self.inner.fill_draft_masks(base_row, draft, bitmap);
        }
        let words = self.inner.words();
        let mut at = self.phase.at;
        for i in 0..=draft.len() {
            let row = base_row + i;
            if let Some(out) = bitmap.get_mut(row * words..(row + 1) * words) {
                self.reasoning_row(at, out);
            }
            let Some(&token) = draft.get(i) else { break };
            if self.blocked_eos.contains(&token) {
                return Ok(i);
            }
            match self.next(at, token) {
                Next::Reasoning(next) => at = next,
                Next::Refused => return Ok(i),
                Next::Opens(ids) => {
                    self.inner.accept_tokens(&ids)?;
                    let legal = self.inner.fill_draft_masks(row + 1, &draft[i + 1..], bitmap);
                    self.inner.rollback(ids.len())?;
                    return Ok(i + 1 + legal?);
                }
            }
        }
        Ok(draft.len())
    }

    /// The grammar ended (only stop tokens remain) after the reasoning block.
    pub fn is_terminated(&self) -> bool {
        self.in_generation() && (self.inner.is_terminated() || self.inner.is_stopped())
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

    fn started(&self) -> Option<Arc<AtomicBool>> {
        Some(Arc::clone(&self.started))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GrammarCompiler, GrammarSpec, ToolStart, VocabTokenEnv};

    /// Tokens: 0 "a", 1 "x", 2 "</", 3 "think>", 4 "y", 5 eos.
    fn compiler() -> GrammarCompiler {
        let vocab: Vec<Vec<u8>> = ["a", "x", "</", "think>", "y", "\u{0}eos"]
            .iter()
            .map(|t| t.as_bytes().to_vec())
            .collect();
        let env = VocabTokenEnv::from_vocab(vocab, 5).unwrap();
        GrammarCompiler::from_tok_env(env, vec![5]).unwrap()
    }

    fn think_end(c: &GrammarCompiler) -> Arc<ReasoningMarkers> {
        Arc::new(c.reasoning_markers("</think>", None))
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
        let mut gate = ReasoningGate::new(inner, think_end(&c), true);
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
        let gate = ReasoningGate::new(inner, think_end(&c), true);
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
        let gate = ReasoningGate::new(regex(), think_end(&c), true);
        assert!(allowed(&gate, 5) && allowed(&gate, 0));
        assert_eq!(gate.validate_draft(&[0, 5]).unwrap(), 2);
        let gate = ReasoningGate::new(regex(), think_end(&c), true).block_eos_while_reasoning(false);
        assert!(allowed(&gate, 5), "off is the default behaviour");

        let mut gate = ReasoningGate::new(regex(), think_end(&c), true).block_eos_while_reasoning(true);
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
        let gate = ReasoningGate::new(inner, think_end(&c), false);
        assert!(gate.in_generation() && !allowed(&gate, 0));
    }

    /// Tokens: the bytes, then "</think>" as an added token, "</", "think",
    /// ">", ">\n", ">x", ">y", "</thi", "nk", ".</", "xx", eos.
    const ADDED: u32 = 256;
    const OPEN: u32 = 257;
    const THINK: u32 = 258;
    const CLOSE: u32 = 259;
    const CLOSE_NEWLINE: u32 = 260;
    const CLOSE_X: u32 = 261;
    const CLOSE_Y: u32 = 262;
    const HALF: u32 = 263;
    const NK: u32 = 264;
    const DOT_OPEN: u32 = 265;
    const XX: u32 = 266;
    const EOS: u32 = 267;

    fn byte_compiler() -> GrammarCompiler {
        let mut vocab: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        vocab.push([&[0xff], &b"</think>"[..]].concat());
        for t in ["</", "think", ">", ">\n", ">x", ">y", "</thi", "nk", ".</", "xx"] {
            vocab.push(t.as_bytes().to_vec());
        }
        vocab.push([&[0xff], &b"eos"[..]].concat());
        GrammarCompiler::from_tok_env(VocabTokenEnv::from_vocab(vocab, EOS).unwrap(), vec![EOS]).unwrap()
    }

    fn x_gate(c: &GrammarCompiler) -> ReasoningGate {
        ReasoningGate::new(c.compile(&GrammarSpec::Regex("x+".into())).unwrap(), think_end(c), true)
    }

    const X: u32 = b'x' as u32;
    const Y: u32 = b'y' as u32;

    #[test]
    fn a_spelled_end_tag_starts_the_grammar() {
        let c = byte_compiler();
        let bytes: Vec<u32> = b"</think>".iter().map(|&b| u32::from(b)).collect();
        for tag in [vec![ADDED], vec![OPEN, THINK, CLOSE], vec![HALF, NK, CLOSE], vec![DOT_OPEN, THINK, CLOSE], bytes] {
            let mut gate = x_gate(&c);
            gate.accept_tokens(&[Y, u32::from(b'<')]).unwrap(); // "<" then the tag: "<</think>"
            for &t in &tag {
                assert!(!gate.in_generation() && allowed(&gate, t), "{tag:?}");
                gate.accept_token(t).unwrap();
            }
            assert!(gate.in_generation(), "{tag:?}");
            assert!(allowed(&gate, X) && !allowed(&gate, Y) && !allowed(&gate, u32::from(b'\n')), "{tag:?}");
        }
    }

    #[test]
    fn part_of_the_end_tag_changes_nothing() {
        let c = byte_compiler();
        for text in ["</thi", "</thinking>", "</ think>", "< /think>", "<think>", "</think", "</thi</thin>"] {
            let mut gate = x_gate(&c);
            for b in text.bytes() {
                gate.accept_token(u32::from(b)).unwrap();
            }
            assert!(!gate.in_generation(), "{text:?}");
            assert!(allowed(&gate, Y) && allowed(&gate, X) && allowed(&gate, EOS), "{text:?}");
        }
    }

    #[test]
    fn text_after_the_end_tag_in_its_token_is_the_answers() {
        let c = byte_compiler();
        let mut gate = x_gate(&c);
        let started = inferground_backend::GrammarMatcher::started(&gate).unwrap();
        assert!([CLOSE, CLOSE_X, CLOSE_Y, CLOSE_NEWLINE].iter().all(|&t| allowed(&gate, t)), "an ordinary > before the tag");
        gate.accept_tokens(&[OPEN, THINK]).unwrap();
        // Only the rest the grammar can start with.
        assert!(allowed(&gate, CLOSE) && allowed(&gate, CLOSE_X));
        assert!(!allowed(&gate, CLOSE_Y) && !allowed(&gate, CLOSE_NEWLINE));
        assert!(allowed(&gate, Y) && allowed(&gate, X), "not the tag after all: still reasoning");
        assert!(gate.accept_token(CLOSE_Y).is_err());
        assert_eq!(gate.validate_draft(&[CLOSE_X]).unwrap(), 1);
        assert!(!gate.in_generation() && !started.load(Ordering::Relaxed), "a draft starts nothing");
        gate.accept_token(CLOSE_X).unwrap();
        assert!(started.load(Ordering::Relaxed));
        assert!(gate.in_generation() && allowed(&gate, EOS), "the x of the token already satisfies x+");

        // The same through drafts, and rolled back to before the token.
        let mut gate = x_gate(&c);
        assert_eq!(gate.validate_draft(&[OPEN, THINK, CLOSE_X, XX, Y]).unwrap(), 4);
        assert_eq!(gate.validate_draft(&[OPEN, THINK, CLOSE_NEWLINE, X]).unwrap(), 2);
        gate.accept_tokens(&[OPEN, THINK, CLOSE_X, XX]).unwrap();
        gate.rollback(1).unwrap();
        assert!(gate.in_generation() && allowed(&gate, EOS));
        gate.rollback(1).unwrap();
        assert!(!gate.in_generation() && allowed(&gate, Y) && !allowed(&gate, CLOSE_Y));
        gate.accept_token(CLOSE).unwrap();
        assert!(gate.in_generation() && !allowed(&gate, EOS), "the grammar is back at its start");
    }

    /// Every way to cut a sequence into committed tokens and drafts gives the
    /// masks and verdicts of walking it one token at a time, and leaves the
    /// state as it was.
    #[test]
    fn drafts_and_rollbacks_match_a_token_by_token_walk() {
        let c = byte_compiler();
        let words = c.words();
        for seq in [
            vec![Y, OPEN, THINK, CLOSE, X, XX, EOS],
            vec![Y, HALF, NK, CLOSE_X, X, XX, EOS],
            vec![DOT_OPEN, HALF, NK, ADDED, X, Y, X],
            vec![Y, OPEN, THINK, CLOSE_NEWLINE, X, X, X],
            vec![OPEN, OPEN, THINK, THINK, ADDED, XX, X],
        ] {
            let mut walk = x_gate(&c);
            let mut masks = Vec::new();
            let mut legal = 0;
            loop {
                let mut row = vec![0u32; words];
                walk.fill_mask(0, &mut row).unwrap();
                masks.push(row);
                let Some(&t) = seq.get(legal) else { break };
                if !allowed(&walk, t) {
                    break;
                }
                walk.accept_token(t).unwrap();
                legal += 1;
            }
            for from in 0..=legal {
                let mut gate = x_gate(&c);
                gate.accept_tokens(&seq[..from]).unwrap();
                for to in from..=seq.len() {
                    let draft = &seq[from..to];
                    let want = legal.min(to) - from;
                    assert_eq!(gate.validate_draft(draft).unwrap(), want, "{seq:?} {from}..{to}");
                    let mut rows = vec![u32::MAX; (draft.len() + 1) * words];
                    assert_eq!(gate.fill_draft_masks(0, draft, &mut rows).unwrap(), want, "{seq:?} {from}..{to}");
                    for i in 0..=want {
                        assert_eq!(rows[i * words..(i + 1) * words], masks[from + i], "{seq:?} {from}..{to} row {i}");
                    }
                }
                for back in 0..=from {
                    let mut gate = x_gate(&c);
                    gate.accept_tokens(&seq[..from]).unwrap();
                    gate.rollback(back).unwrap();
                    for (i, &t) in seq[from - back..legal].iter().enumerate() {
                        let mut row = vec![0u32; words];
                        gate.fill_mask(0, &mut row).unwrap();
                        assert_eq!(row, masks[from - back + i], "{seq:?} back {back} from {from}");
                        gate.accept_token(t).unwrap();
                    }
                }
            }
        }
    }

    fn tool_markers(c: &GrammarCompiler, at_line_start: bool, lead: &str) -> Arc<ReasoningMarkers> {
        Arc::new(c.reasoning_markers("</think>", Some(ToolStart { text: "<t>", at_line_start, lead })))
    }

    fn ids(text: &str) -> Vec<u32> {
        text.bytes().map(u32::from).collect()
    }

    #[test]
    fn a_tool_start_opens_a_grammar_that_takes_it() {
        let c = byte_compiler();
        let gate = || {
            let inner = c.compile(&GrammarSpec::Regex("<t>x+".into())).unwrap();
            ReasoningGate::new(inner, tool_markers(&c, false, ""), true)
        };
        let mut g = gate();
        g.accept_tokens(&ids("y<t")).unwrap();
        assert!(allowed(&g, CLOSE) && allowed(&g, CLOSE_X) && !allowed(&g, CLOSE_Y) && !allowed(&g, CLOSE_NEWLINE));
        g.accept_token(CLOSE).unwrap();
        assert!(g.in_generation() && allowed(&g, X) && !allowed(&g, Y) && !allowed(&g, u32::from(b'<')));
        g.accept_token(X).unwrap();
        // Back before the marker's last token: the grammar gives the marker back.
        g.rollback(2).unwrap();
        assert!(!g.in_generation() && allowed(&g, Y));
        g.accept_token(CLOSE_X).unwrap();
        assert!(allowed(&g, EOS));
        // The end tag still opens the grammar at its start.
        let mut g = gate();
        g.accept_tokens(&[Y, ADDED]).unwrap();
        assert!(allowed(&g, u32::from(b'<')) && !allowed(&g, X));
        // Drafts across the marker.
        let g = gate();
        let draft = [&ids("y<t>xx")[..], &[Y]].concat();
        assert_eq!(g.validate_draft(&draft).unwrap(), 6);
        let mut rows = vec![0u32; (draft.len() + 1) * g.words()];
        assert_eq!(g.fill_draft_masks(0, &draft, &mut rows).unwrap(), 6);
        assert!(!g.in_generation() && allowed(&g, Y));
        assert_eq!(g.validate_draft(&draft).unwrap(), 6, "the grammar is back at its start");
    }

    #[test]
    fn a_tool_start_the_grammar_cannot_take_is_refused() {
        let c = byte_compiler();
        let mut g = ReasoningGate::new(c.compile(&GrammarSpec::Regex("x+".into())).unwrap(), tool_markers(&c, false, ""), true);
        g.accept_tokens(&ids("<t")).unwrap();
        assert!(!allowed(&g, CLOSE) && !allowed(&g, CLOSE_X) && allowed(&g, Y) && allowed(&g, ADDED));
        assert_eq!(g.validate_draft(&[CLOSE, X]).unwrap(), 0);
        g.accept_tokens(&[Y, ADDED]).unwrap();
        assert!(g.in_generation() && allowed(&g, X) && !allowed(&g, Y));
    }

    #[test]
    fn a_line_start_marker_counts_only_there() {
        let c = byte_compiler();
        // The grammar wants a blank line before the marker.
        let gate = |before: &str| {
            let inner = c.compile(&GrammarSpec::Regex("\n\n<t>x+".into())).unwrap();
            let mut g = ReasoningGate::new(inner, tool_markers(&c, true, "\n\n"), true);
            g.accept_tokens(&ids(before)).unwrap();
            g.accept_tokens(&ids("<t>")).unwrap();
            g
        };
        for before in ["", "\n", "y\n", "y\n\n"] {
            let g = gate(before);
            assert!(g.in_generation() && allowed(&g, X) && !allowed(&g, Y), "{before:?}");
        }
        for before in ["y", " ", "\n "] {
            assert!(!gate(before).in_generation(), "{before:?}");
        }
    }
}
