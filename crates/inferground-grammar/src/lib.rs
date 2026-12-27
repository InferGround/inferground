//! InferGround host-side constrained decoding (structured output).
//!
//! # Engine choice
//! The grammar engine is llguidance (MIT, Microsoft; the same library vLLM,
//! SGLang and llama.cpp use). This crate writes no Earley parser and no
//! JSON-schema converter; it adapts token vocabularies to llguidance and
//! batches mask computation for the sampler.
//!
//! # Layout
//! - [`hf_env`]: HF `tokenizer.json` -> llguidance token environment.
//! - [`token_env::VocabTokenEnv`]: a token environment from per-token decoded
//!   bytes plus an eos id.
//! - [`handle`]: [`GrammarCompiler`] and [`GrammarHandle`], the per-request
//!   matcher (bitmap rows, accept, rollback, draft validation and draft masks).
//! - [`gate::ReasoningGate`]: defers a constraint until the reasoning section ends.
//! - [`batch`]: multi-row mask filling on an explicit thread count.
//! - [`pool::MaskWorkerPool`]: resident mask workers that own each request's
//!   matcher for its whole life (the backend step loop's entry point).
//! - [`glm_tool_grammar`], [`dsml_tool_grammar`], [`dsml`]: tool-call grammars;
//!   [`tool_tags`]: the ones for requests with a `strict` tool;
//!   [`json_tool_schema`]: the JSON-array constraint of forced tool calls.
//! - [`engine`]: the earlier per-sequence engine ([`GrammarEngine`],
//!   [`SeqConstraint`]: compute_mask -> sample -> commit).

// Unsafe code is denied everywhere except `pool`, whose workers write rows
// of the caller's bitmap through checked, disjoint raw views.
#![deny(unsafe_code)]

pub mod batch;
pub mod dsml;
pub mod dsml_tool_grammar;
pub mod gate;
pub mod engine;
pub mod gbnf;
pub mod glm_tool_grammar;
pub mod handle;
pub mod hy4_tool_grammar;
pub mod json_tool_schema;
pub mod hf_env;
pub mod pool;
pub mod reasoning_markers;
pub mod token_env;
pub mod tool_tags;

pub use dsml::dsml_tools_lark;
pub use engine::{CommitOut, CompiledGrammar, GrammarEngine, MaskOutcome, SeqConstraint};
pub use batch::{fill_draft_rows_par, fill_rows_par, DraftRows, MaskSource, DEFAULT_MASK_THREADS};
pub use gate::ReasoningGate;
pub use handle::{fill_masks_par, GrammarCompiler, GrammarHandle, GrammarSpec};
pub use hf_env::ByteTokenizer;
pub use pool::{MaskSlot, MaskWorkerPool, StepOutcome, StepRow};
pub use reasoning_markers::{ReasoningMarkers, ToolStart};
pub use token_env::VocabTokenEnv;
