//! Per-request grammar state for constrained decoding, with
//! the semantics of SGLang's llguidance backend
//! (`python/sglang/srt/constrained/llguidance_backend.py`, SGLang 0.5.22):
//! a packed `u32` bitmap per row (`ceil(vocab / 32)` words, bit `t` of word
//! `t / 32` allows token `t`), token-by-token acceptance, rollback, and
//! speculative-draft masks that stop at the first illegal draft token.
//!
//! A [`GrammarHandle`] is cheap to clone and thread-safe: the backend fills
//! masks from its step loop while the front end advances the matcher.

use std::sync::{Arc, Mutex, MutexGuard};

use anyhow::{anyhow, bail, Result};
use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{TokEnv, TokenId};
use llguidance::{Matcher, ParserFactory};
use serde_json::Value;

use crate::hf_env::ByteTokenizer;
use crate::reasoning_markers::{ReasoningMarkers, ToolStart};

/// A structured-output constraint from the request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GrammarSpec {
    /// `response_format: {"type": "json_schema"}`: the schema text.
    JsonSchema(String),
    /// `response_format: {"type": "json_object"}` (SGLang: `{"type": "object"}`).
    JsonObject,
    /// A regular expression (`regex` sampling parameter).
    Regex(String),
    /// An llguidance Lark grammar.
    Lark(String),
    /// A GBNF / EBNF grammar (`ebnf` sampling parameter, and the GLM
    /// whole-turn tool-call grammar); converted with `gbnf_to_lark` as
    /// SGLang's llguidance backend does.
    Ebnf(String),
}

/// Compiles constraints for one tokenizer; one per model.
pub struct GrammarCompiler {
    factory: Arc<ParserFactory>,
    /// For the regex and EBNF of a request: the non-special added tokens match
    /// as their text.
    text_factory: Arc<ParserFactory>,
    /// The added tokens `text_factory` matches as text.
    text_tokens: Vec<TokenId>,
    eos_tokens: Vec<TokenId>,
    vocab_size: usize,
    whitespace_flexible: bool,
}

impl GrammarCompiler {
    /// From the checkpoint's `tokenizer.json` text. `n_vocab` is the model's
    /// (padded) vocabulary size, `eos_tokens` its EOS ids; SGLang passes the
    /// same to `LLTokenizer`.
    pub fn from_tokenizer_json(json: &str, n_vocab: Option<usize>, eos_tokens: &[u32]) -> Result<Self> {
        let mut byte_tokenizer = ByteTokenizer::from_json_bytes(json.as_bytes())?;
        if !eos_tokens.is_empty() {
            byte_tokenizer.set_eos_tokens(eos_tokens);
        }
        let eos_tokens = byte_tokenizer.eos_tokens();
        let mut text_tokenizer = byte_tokenizer.clone();
        let text_tokens = text_tokenizer.added_tokens_as_text();
        let mut compiler = Self::from_tok_env(byte_tokenizer.into_tok_env(n_vocab)?, eos_tokens)?;
        if !text_tokens.is_empty() {
            let env: TokEnv = text_tokenizer.into_tok_env(n_vocab)?;
            let mut factory = ParserFactory::new_simple(&env)?;
            factory.quiet();
            compiler.text_factory = Arc::new(factory);
            compiler.text_tokens = text_tokens;
        }
        Ok(compiler)
    }

    pub fn from_tok_env(env: TokEnv, eos_tokens: Vec<TokenId>) -> Result<Self> {
        let vocab_size = env.tok_trie().vocab_size();
        // The EOS-only mask (a stopped grammar, a matcher in error) must allow
        // at least one token of the vocabulary.
        if eos_tokens.is_empty() {
            bail!("the grammar compiler needs at least one EOS token");
        }
        if let Some(&eos) = eos_tokens.iter().find(|&&eos| eos as usize >= vocab_size) {
            bail!("EOS token {eos} is outside the vocabulary of {vocab_size} tokens");
        }
        let mut factory = ParserFactory::new_simple(&env)?;
        factory.quiet();
        let factory = Arc::new(factory);
        Ok(Self {
            text_factory: Arc::clone(&factory),
            text_tokens: Vec::new(),
            factory,
            eos_tokens,
            vocab_size,
            whitespace_flexible: true,
        })
    }

    /// `--constrained-json-disable-any-whitespace` turns this off.
    pub fn set_whitespace_flexible(&mut self, flexible: bool) {
        self.whitespace_flexible = flexible;
    }

    /// Vocabulary size the masks cover.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// `u32` words per mask row.
    pub fn words(&self) -> usize {
        self.vocab_size.div_ceil(32)
    }

    pub fn eos_tokens(&self) -> &[TokenId] {
        &self.eos_tokens
    }

    /// The markers of a [`ReasoningGate`](crate::ReasoningGate): `end` is the
    /// reasoning end tag (`</think>`), `tool_start` a tool-call start that ends
    /// the reasoning too. Build it once per model.
    pub fn reasoning_markers(&self, end: &str, tool_start: Option<ToolStart<'_>>) -> ReasoningMarkers {
        ReasoningMarkers::new(self.factory.tok_env().clone(), end, tool_start)
    }

    /// The id of a special token (`<|...|>`, `<...>` added tokens and the
    /// like) by its text, which a Lark grammar can reference as `<text>`.
    pub fn special_token(&self, text: &str) -> Option<TokenId> {
        self.factory.tok_env().tok_trie().get_special_token(text)
    }

    /// The added tokens that a regex or EBNF constraint matches by their text,
    /// as xgrammar does (SGLang's default backend, and vLLM's); the other
    /// constraints refer to them as special tokens.
    pub fn text_tokens(&self) -> &[TokenId] {
        &self.text_tokens
    }

    /// The id of the ordinary (non-special) token whose bytes are exactly
    /// `text`, for tests and tools that walk a grammar by hand.
    pub fn text_token(&self, text: &str) -> Option<TokenId> {
        self.factory.tok_env().tok_trie().token_id(text.as_bytes())
    }

    /// The llguidance grammar SGLang serializes for a spec.
    pub fn grammar(&self, spec: &GrammarSpec) -> Result<TopLevelGrammar> {
        Ok(match spec {
            GrammarSpec::JsonSchema(schema) => {
                let schema: Value = serde_json::from_str(schema)
                    .map_err(|e| anyhow!("invalid JSON schema: {e}"))?;
                TopLevelGrammar::from_json_schema(self.with_json_defaults(schema))
            }
            GrammarSpec::JsonObject => {
                TopLevelGrammar::from_json_schema(self.with_json_defaults(serde_json::json!({"type": "object"})))
            }
            GrammarSpec::Regex(regex) => TopLevelGrammar::from_regex(regex),
            GrammarSpec::Lark(lark) => TopLevelGrammar::from_lark(lark.clone()),
            GrammarSpec::Ebnf(ebnf) => {
                let lark = crate::gbnf::any_to_lark(ebnf).map_err(|e| anyhow!("Failed to convert the grammar from GBNF to Lark: {e}"))?;
                TopLevelGrammar::from_lark(lark)
            }
        })
    }

    /// `LLMatcher.grammar_from_json_schema(schema, defaults={...})`: the
    /// whitespace options go into `x-guidance` unless the schema sets them.
    fn with_json_defaults(&self, mut schema: Value) -> Value {
        if let Value::Object(fields) = &mut schema {
            let options = fields
                .entry("x-guidance")
                .or_insert_with(|| Value::Object(Default::default()));
            if let Value::Object(options) = options {
                options
                    .entry("whitespace_flexible")
                    .or_insert(Value::Bool(self.whitespace_flexible));
                options.entry("whitespace_pattern").or_insert(Value::Null);
            }
        }
        schema
    }

    /// Compile a constraint into a fresh per-request handle.
    pub fn compile(&self, spec: &GrammarSpec) -> Result<GrammarHandle> {
        let grammar = self.grammar(spec)?;
        let factory = match spec {
            GrammarSpec::Regex(_) | GrammarSpec::Ebnf(_) => &self.text_factory,
            GrammarSpec::JsonSchema(_) | GrammarSpec::JsonObject | GrammarSpec::Lark(_) => &self.factory,
        };
        let matcher = Matcher::new(factory.create_parser(grammar));
        if let Some(error) = matcher.get_error() {
            bail!("invalid grammar: {error}");
        }
        Ok(GrammarHandle {
            inner: Arc::new(Mutex::new(State {
                matcher,
                finished: false,
                dead_end: false,
            })),
            eos_tokens: Arc::new(self.eos_tokens.clone()),
            words: self.words(),
        })
    }
}

struct State {
    matcher: Matcher,
    /// EOS accepted after the grammar stopped (not tracked by the matcher).
    finished: bool,
    /// The last mask allowed no token and was replaced by the EOS-only mask:
    /// EOS is accepted from here, as from a stopped grammar.
    dead_end: bool,
}

/// One request's grammar state.
#[derive(Clone)]
pub struct GrammarHandle {
    inner: Arc<Mutex<State>>,
    eos_tokens: Arc<Vec<TokenId>>,
    words: usize,
}

impl std::fmt::Debug for GrammarHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GrammarHandle").field("words", &self.words).finish()
    }
}

impl GrammarHandle {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.inner.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// `u32` words per mask row.
    pub fn words(&self) -> usize {
        self.words
    }

    fn row<'a>(&self, row: usize, bitmap: &'a mut [u32]) -> Result<&'a mut [u32]> {
        let start = row * self.words;
        bitmap
            .get_mut(start..start + self.words)
            .ok_or_else(|| anyhow!("bitmap has no row {row} of {} words", self.words))
    }

    /// The EOS ids a stopped grammar allows.
    pub fn eos_tokens(&self) -> &[u32] {
        &self.eos_tokens
    }

    /// Write the next-token mask into row `row` of `bitmap` (rows of
    /// [`words`](Self::words) words). A stopped grammar allows only EOS; a
    /// matcher in error also writes the EOS-only mask and returns the error.
    /// A mask without any allowed token is never written: the row gets the
    /// EOS-only mask and the call returns an error saying the grammar allows
    /// no next token.
    pub fn fill_mask(&self, row: usize, bitmap: &mut [u32]) -> Result<()> {
        let out = self.row(row, bitmap)?;
        let mut state = self.lock();
        fill_from(&mut state, &self.eos_tokens, out)
    }

    /// `GuidanceGrammar.accept_token`.
    pub fn accept_token(&self, token: u32) -> Result<()> {
        let mut state = self.lock();
        if state.finished {
            return Ok(());
        }
        if (state.matcher.is_stopped() || state.dead_end) && self.eos_tokens.contains(&token) {
            state.finished = true;
            return Ok(());
        }
        state.matcher.consume_token(token)?;
        check(&state.matcher)
    }

    /// Accept several tokens in order (the accepted part of a verify step).
    pub fn accept_tokens(&self, tokens: &[u32]) -> Result<()> {
        tokens.iter().try_for_each(|&token| self.accept_token(token))
    }

    /// `GuidanceGrammar.rollback`: undo the last `num_tokens` accepted tokens.
    pub fn rollback(&self, num_tokens: usize) -> Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        let mut state = self.lock();
        let mut num_tokens = num_tokens;
        if state.finished {
            state.finished = false;
            num_tokens -= 1;
        }
        state.matcher.rollback(num_tokens)?;
        drop_cached_mask(&mut state.matcher);
        check(&state.matcher)
    }

    /// How many leading draft tokens the grammar allows, without advancing.
    pub fn validate_draft(&self, draft: &[u32]) -> Result<usize> {
        let mut state = self.lock();
        if state.finished {
            return Ok(0);
        }
        state.matcher.validate_tokens(draft)
    }

    /// Masks for a draft chain, as SGLang's
    /// `fill_next_token_bitmask_par_with_draft_tokens`: row `base_row + i` gets
    /// the mask after the first `i` draft tokens, for as long as each draft
    /// token is allowed; rows after the first illegal token are left as the
    /// caller set them (all-allow). The matcher is rolled back afterwards.
    /// Returns the number of draft tokens the grammar accepts.
    pub fn fill_draft_masks(&self, base_row: usize, draft: &[u32], bitmap: &mut [u32]) -> Result<usize> {
        let mut state = self.lock();
        let mut consumed = 0usize;
        let result = (|| -> Result<usize> {
            for i in 0..=draft.len() {
                let out = self.row(base_row + i, bitmap)?;
                fill_from(&mut state, &self.eos_tokens, out)?;
                let Some(&token) = draft.get(i) else {
                    break;
                };
                let allowed = out[token as usize / 32] >> (token % 32) & 1 == 1;
                if !allowed || state.matcher.is_stopped() {
                    return Ok(i);
                }
                state.matcher.consume_token(token)?;
                consumed += 1;
            }
            Ok(consumed)
        })();
        if consumed > 0 {
            state.matcher.rollback(consumed)?;
            drop_cached_mask(&mut state.matcher);
        }
        result
    }

    /// The grammar accepted EOS after stopping.
    pub fn is_terminated(&self) -> bool {
        self.lock().finished
    }

    /// The grammar cannot advance further (only EOS is allowed).
    pub fn is_stopped(&self) -> bool {
        self.lock().matcher.is_stopped()
    }

    /// The grammar may end here.
    pub fn is_accepting(&self) -> Result<bool> {
        self.lock().matcher.is_accepting()
    }

    /// Tokens the grammar forces next (jump-forward), if any.
    pub fn ff_tokens(&self) -> Vec<u32> {
        self.lock().matcher.compute_ff_tokens()
    }

    pub fn error(&self) -> Option<String> {
        self.lock().matcher.get_error()
    }

    /// An independent copy of the current state.
    pub fn deep_clone(&self) -> Self {
        let state = self.lock();
        Self {
            inner: Arc::new(Mutex::new(State {
                matcher: state.matcher.deep_clone(),
                finished: state.finished,
                dead_end: state.dead_end,
            })),
            eos_tokens: Arc::clone(&self.eos_tokens),
            words: self.words,
        }
    }
}

fn check(matcher: &Matcher) -> Result<()> {
    match matcher.get_error() {
        Some(error) => Err(anyhow!(error)),
        None => Ok(()),
    }
}

/// After a rollback: drop the mask llguidance cached for its last computed row. llguidance
/// 1.9.1 keys that cache by lexer state and Earley row index and keeps it across a rollback,
/// so a later row that reuses the index with the same lexer state in another context (inside
/// an object key rather than a string value, say) would get the old row's mask. Upstream
/// clears it on rollback since v1.10.0 (llguidance #390, "Invalidate the token mask cache
/// after rollback"); this is the same clearing, done from here.
fn drop_cached_mask(matcher: &mut Matcher) {
    matcher.invalidate_bias_cache();
}

fn fill_from(state: &mut State, eos_tokens: &[TokenId], out: &mut [u32]) -> Result<()> {
    match state.matcher.compute_mask_or_eos() {
        Ok(mask) => {
            let words = mask.as_slice();
            let n = words.len().min(out.len());
            out[..n].copy_from_slice(&words[..n]);
            out[n..].fill(0);
            state.dead_end = !guard_empty(out, eos_tokens);
            if state.dead_end {
                bail!("the grammar allows no next token");
            }
            Ok(())
        }
        Err(error) => {
            eos_only(out, eos_tokens);
            Err(error)
        }
    }
}

/// The EOS-only mask.
fn eos_only(out: &mut [u32], eos_tokens: &[TokenId]) {
    out.fill(0);
    for &eos in eos_tokens {
        if let Some(word) = out.get_mut(eos as usize / 32) {
            *word |= 1 << (eos % 32);
        }
    }
}

/// Whether `out` allows a token; an empty mask becomes the EOS-only mask, so
/// that no caller samples from a row without any allowed token.
fn guard_empty(out: &mut [u32], eos_tokens: &[TokenId]) -> bool {
    if out.iter().any(|&word| word != 0) {
        return true;
    }
    eos_only(out, eos_tokens);
    false
}

/// Fill many rows in parallel (`fill_next_token_bitmask_par`): `entries` are
/// `(handle, row)` pairs over one bitmap of `words`-word rows, on
/// [`crate::batch::DEFAULT_MASK_THREADS`] threads (see [`crate::batch`] for
/// draft chains, reasoning gates and an explicit thread count). Returns the
/// first error; every row is written either way.
pub fn fill_masks_par(entries: &[(&GrammarHandle, usize)], bitmap: &mut [u32], words: usize) -> Result<()> {
    // Handles share their state behind an Arc, so these clones are the same matchers.
    let mut handles: Vec<(GrammarHandle, usize)> = entries.iter().map(|&(h, row)| (h.clone(), row)).collect();
    let mut entries: Vec<(&mut dyn crate::batch::MaskSource, usize)> = handles
        .iter_mut()
        .map(|(h, row)| (h as &mut dyn crate::batch::MaskSource, *row))
        .collect();
    crate::batch::fill_rows_par(&mut entries, bitmap, words, crate::batch::DEFAULT_MASK_THREADS)
}

/// The backend-facing matcher (`inferground_backend::GrammarMatcher`), the
/// trait every backend drives for masks, acceptance and rollback. Wrap a
/// handle with `inferground_backend::GrammarHandle::new(handle)` to put it in a
/// request.
impl inferground_backend::GrammarMatcher for GrammarHandle {
    /// A matcher in error writes the EOS-only mask, as SGLang's backend does;
    /// so does a grammar that allows no next token. The row is never empty.
    fn fill_mask(&mut self, bitmap: &mut [u32]) {
        let _ = GrammarHandle::fill_mask(self, 0, bitmap);
    }

    fn accept(&mut self, tokens: &[u32]) -> bool {
        self.accept_tokens(tokens).is_ok()
    }

    fn valid_prefix(&mut self, draft: &[u32]) -> usize {
        self.validate_draft(draft).unwrap_or(0)
    }

    fn rollback(&mut self, n: usize) {
        let _ = GrammarHandle::rollback(self, n);
    }

    /// One pass under one lock; an error counts as no accepted draft token.
    fn fill_draft_masks(&mut self, draft: &[u32], rows: &mut [u32]) -> usize {
        GrammarHandle::fill_draft_masks(self, 0, draft, rows).unwrap_or(0)
    }

    /// EOS was accepted after the grammar stopped, or only EOS is left.
    fn is_terminated(&self) -> bool {
        GrammarHandle::is_terminated(self) || self.is_stopped()
    }

    fn vocab_words(&self) -> usize {
        self.words()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VocabTokenEnv;

    /// Tokens: 0 "a", 1 "b", 2 eos.
    fn env() -> TokEnv {
        let vocab: Vec<Vec<u8>> = ["a", "b", "\u{0}eos"].iter().map(|t| t.as_bytes().to_vec()).collect();
        VocabTokenEnv::from_vocab(vocab, 2).unwrap()
    }

    #[test]
    fn an_empty_mask_becomes_the_eos_only_mask() {
        let mut row = vec![0u32; 2];
        assert!(!guard_empty(&mut row, &[2, 33]));
        assert_eq!(row, [1 << 2, 1 << 1]);
        let mut row = vec![1u32 << 5, 0];
        assert!(guard_empty(&mut row, &[2]));
        assert_eq!(row, [1 << 5, 0]);
    }

    #[test]
    fn the_compiler_needs_eos_tokens_inside_the_vocabulary() {
        assert!(GrammarCompiler::from_tok_env(env(), vec![]).is_err());
        assert!(GrammarCompiler::from_tok_env(env(), vec![3]).is_err());
        assert!(GrammarCompiler::from_tok_env(env(), vec![2]).is_ok());
    }

    #[test]
    fn after_a_dead_end_eos_ends_the_grammar() {
        let compiler = GrammarCompiler::from_tok_env(env(), vec![2]).unwrap();
        // As if the matcher had allowed nothing after "a".
        let handle = compiler.compile(&GrammarSpec::Regex("ab".into())).unwrap();
        handle.accept_token(0).unwrap();
        handle.lock().dead_end = true;
        handle.accept_token(2).unwrap();
        assert!(handle.is_terminated());
    }

    #[test]
    fn a_stopped_grammar_writes_the_eos_only_mask() {
        let compiler = GrammarCompiler::from_tok_env(env(), vec![2]).unwrap();
        let handle = compiler.compile(&GrammarSpec::Regex("a".into())).unwrap();
        handle.accept_token(0).unwrap();
        let mut row = vec![0u32; handle.words()];
        handle.fill_mask(0, &mut row).unwrap();
        assert_eq!(row, [1 << 2]);
        let mut m: Box<dyn inferground_backend::GrammarMatcher> = Box::new(handle.clone());
        let mut row = vec![0u32; m.vocab_words()];
        m.fill_mask(&mut row);
        assert_eq!(row, [1 << 2]);
    }

    /// Tokens: 0 `{`, 1 `"`, 2 `k`, 3 `v`, 4 `":`, 5 `[`, 6 `",`, 7 eos.
    fn json_env() -> TokEnv {
        let vocab: Vec<Vec<u8>> =
            ["{", "\"", "k", "v", "\":", "[", "\",", "\u{0}eos"].iter().map(|t| t.as_bytes().to_vec()).collect();
        VocabTokenEnv::from_vocab(vocab, 7).unwrap()
    }

    /// A rollback drops llguidance's cached mask. llguidance 1.9.1 caches the last mask by
    /// lexer state and Earley row and kept it across a rollback (cleared on rollback upstream
    /// since v1.10.0, llguidance #390): drafts that end inside a string in an array leave that
    /// row's mask behind, and a string at the same depth in an object key, with the same lexer
    /// state and row index, then got the array's mask, which allows `",`. Draft-chain masks
    /// consumed that token and the matcher stopped with a parse error, so the request's next
    /// (legal) token was rejected.
    #[test]
    fn a_rollback_drops_the_cached_mask() {
        let compiler = GrammarCompiler::from_tok_env(json_env(), vec![7]).unwrap();
        let (open, quote, k, v, key_end, array, string_end) = (0, 1, 2, 3, 4, 5, 6);
        let allows = |h: &GrammarHandle, t: u32| {
            let mut row = vec![0u32; h.words()];
            h.fill_mask(0, &mut row).unwrap();
            row[t as usize / 32] >> (t % 32) & 1 == 1
        };

        // Draft-chain masks (consume, then roll back).
        let h = compiler.compile(&GrammarSpec::JsonObject).unwrap();
        h.accept_tokens(&[open, quote, k]).unwrap();
        let mut rows = vec![0u32; 5 * h.words()];
        assert_eq!(h.fill_draft_masks(0, &[key_end, array, quote, v], &mut rows).unwrap(), 4);
        h.accept_tokens(&[key_end, open, quote]).unwrap();
        let mut rows = vec![0u32; 3 * h.words()];
        assert_eq!(h.fill_draft_masks(0, &[v, string_end], &mut rows).unwrap(), 1, "a key cannot end with `\",`");
        assert_eq!(h.error(), None);
        h.accept_tokens(&[v, key_end]).unwrap();

        // An explicit rollback.
        let h = compiler.compile(&GrammarSpec::JsonObject).unwrap();
        h.accept_tokens(&[open, quote, k, key_end, array, quote, v]).unwrap();
        assert!(allows(&h, string_end), "`\",` ends a string in an array");
        h.rollback(4).unwrap();
        h.accept_tokens(&[key_end, open, quote, v]).unwrap();
        assert!(!allows(&h, string_end), "`\",` cannot end a key");
        h.accept_tokens(&[key_end]).unwrap();
    }
}
