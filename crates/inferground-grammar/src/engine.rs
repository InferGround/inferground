//! Grammar compilation and the per-sequence constraint state machine.
//!
//! Compilation (`compile_*`) only produces a reusable CompiledGrammar (llguidance's
//! GrammarInit plus a factory handle). The grammar is bound to the tokenizer when a
//! SeqConstraint is created for a sequence (llguidance joins grammar and token trie there).

use std::sync::Arc;

use anyhow::Result;
use llguidance::api::{GrammarInit, TopLevelGrammar};
use llguidance::toktrie::{SimpleVob, TokEnv, TokenId};
use llguidance::{Constraint, ParserFactory};

use crate::token_env::VocabTokenEnv;

/// Grammar engine: one per model/tokenizer, holding the shared ParserFactory.
///
/// The field is an `Arc<ParserFactory>` so that CompiledGrammar can carry the same
/// factory handle (llguidance's ParserFactory does not implement Clone).
pub struct GrammarEngine {
    factory: Arc<ParserFactory>,
}

impl GrammarEngine {
    /// Builds the engine from an existing llguidance TokEnv.
    pub fn new(env: TokEnv) -> Result<Self> {
        let factory = ParserFactory::new_simple(&env)?;
        Ok(Self {
            factory: Arc::new(factory),
        })
    }

    /// Builds the engine from per-token decoded bytes and eos (via VocabTokenEnv).
    pub fn from_vocab(decoded: Vec<Vec<u8>>, eos: u32) -> Result<Self> {
        let env: TokEnv = VocabTokenEnv::from_vocab(decoded, eos)?;
        Self::new(env)
    }

    /// The shared factory (read-only).
    pub fn factory(&self) -> &ParserFactory {
        &self.factory
    }

    /// Compiles a JSON Schema given as a string. JSON syntax errors return Err here;
    /// errors binding the grammar to the tokenizer come from SeqConstraint::new.
    pub fn compile_json_schema(&self, schema: &str) -> Result<CompiledGrammar> {
        let value: serde_json::Value = serde_json::from_str(schema)?;
        Ok(self.wrap(TopLevelGrammar::from_json_schema(value)))
    }

    /// Compiles an llguidance Lark grammar.
    pub fn compile_lark(&self, lark: &str) -> Result<CompiledGrammar> {
        Ok(self.wrap(TopLevelGrammar::from_lark(lark.to_string())))
    }

    /// Compiles a regex (Rust regex syntax, through llguidance's regex_to_lark).
    pub fn compile_regex(&self, re: &str) -> Result<CompiledGrammar> {
        Ok(self.wrap(TopLevelGrammar::from_regex(re)))
    }

    /// Shorthand for SeqConstraint::new(grammar).
    pub fn start(&self, grammar: &CompiledGrammar) -> Result<SeqConstraint> {
        SeqConstraint::new(grammar)
    }

    fn wrap(&self, grammar: TopLevelGrammar) -> CompiledGrammar {
        CompiledGrammar {
            inner: GrammarInit::Serialized(grammar),
            factory: Arc::clone(&self.factory),
        }
    }
}

/// A compiled grammar: llguidance's GrammarInit plus a factory that creates parsers.
#[derive(Clone)]
pub struct CompiledGrammar {
    inner: GrammarInit,
    factory: Arc<ParserFactory>,
}

impl CompiledGrammar {
    /// The underlying GrammarInit (read-only).
    pub fn init(&self) -> &GrammarInit {
        &self.inner
    }
}

/// Result of compute_mask.
#[derive(Debug)]
pub enum MaskOutcome {
    /// The grammar accepted and cannot or need not advance: end the sequence.
    Stop,
    /// The set of tokens that may be sampled.
    Mask(SimpleVob),
    /// Tokens the grammar forces next (llguidance's unconditional splice; new_simple
    /// disables ff_tokens by default, so the normal path never returns this).
    Splice(Vec<u32>),
}

/// Result of commit.
#[derive(Debug, Clone, Default)]
pub struct CommitOut {
    /// The sequence should end.
    pub stop: bool,
    /// Number of tokens to roll back.
    pub backtrack: u32,
    /// Tokens to append unconditionally.
    pub ff_tokens: Vec<u32>,
}

/// The constraint state machine, one per sequence (one per generation).
pub struct SeqConstraint {
    c: Constraint,
}

impl SeqConstraint {
    /// Creates it from a compiled grammar (binds the grammar to the tokenizer here).
    pub fn new(grammar: &CompiledGrammar) -> Result<Self> {
        let parser = grammar
            .factory
            .create_parser_from_init_default(grammar.inner.clone())?;
        Ok(Self {
            c: Constraint::new(parser),
        })
    }

    /// Starts from an empty prompt.
    pub fn start(&mut self) {
        self.c.start_without_prompt();
    }

    /// Starts with prompt tokens; returns the prompt llguidance may adjust (token healing).
    pub fn start_with_prompt(&mut self, prompt: &[u32]) -> Vec<u32> {
        self.c.process_prompt(prompt.to_vec())
    }

    /// Computes the next mask. Call before commit; do not call again after Stop.
    pub fn compute_mask(&mut self) -> Result<MaskOutcome> {
        let res = self.c.compute_mask()?;
        if res.is_stop() {
            return Ok(MaskOutcome::Stop);
        }
        if let Some(splice) = res.unconditional_splice() {
            return Ok(MaskOutcome::Splice(splice.ff_tokens.clone()));
        }
        match res.sample_mask.as_ref() {
            Some(mask) => Ok(MaskOutcome::Mask(mask.clone())),
            None => Ok(MaskOutcome::Stop),
        }
    }

    /// Commits the last sampled token (pass None after Stop or Splice).
    pub fn commit(&mut self, sampled: Option<u32>) -> Result<CommitOut> {
        let r = self.c.commit_token(sampled)?;
        Ok(CommitOut {
            stop: r.stop,
            backtrack: r.backtrack,
            ff_tokens: r.ff_tokens,
        })
    }

    /// Applies the current mask to logits: disallowed positions become -inf (host-side sampling).
    ///
    /// Note: toktrie's SimpleVob::apply_to does the opposite (sets allowed positions to 0.0)
    /// and relies on the caller pre-filling -inf; this follows InferGround's explicit contract.
    pub fn apply_mask(&self, logits: &mut [f32]) {
        if let Some(mask) = self.c.step_result().sample_mask.as_ref() {
            for (i, logit) in logits.iter_mut().enumerate() {
                if !mask.is_allowed(i as TokenId) {
                    *logit = f32::NEG_INFINITY;
                }
            }
        }
    }

    /// Whether the last compute_mask returned Stop.
    pub fn is_stop(&self) -> bool {
        self.c.step_result().is_stop()
    }

    /// eos was committed; the next compute_mask returns Stop.
    pub fn has_pending_stop(&self) -> bool {
        self.c.has_pending_stop()
    }

    /// The latest mask (for callers that need the bitmap outside apply_mask).
    pub fn last_mask(&self) -> Option<&SimpleVob> {
        self.c.step_result().sample_mask.as_ref()
    }

    /// Forces history tokens through the grammar (speculation or resume).
    pub fn force_tokens(&mut self, tokens: &[u32]) -> Result<()> {
        self.c.force_tokens(tokens)
    }
}
