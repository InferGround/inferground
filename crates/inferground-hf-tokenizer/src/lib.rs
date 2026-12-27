//! The OSS serving front end's text layer: the checkpoint's HF
//! tokenizer, incremental detokenization, chat-template rendering and the
//! tool-call / reasoning output parsers, each matching SGLang's behavior.
//!
//! Parsers and chat formats are named by format family, as SGLang names its
//! `--tool-call-parser` and `--reasoning-parser` options.

pub mod chat;
pub mod detok;
pub mod jinja;
pub mod parse;
pub(crate) mod py;
pub(crate) mod py_html;
pub mod tokenizer;

pub use chat::{ChatFormat, ChatFormatter, PromptEncoder, RenderedPrompt};
pub use detok::{find_printable_text, IncrementalDetokenizer};
pub use tokenizer::{HfError, HfResult, HfTokenizer, TokenizerConfig};
