//! Output parsing: reasoning-content splitting and tool-call detection, with
//! SGLang's behavior (`python/sglang/srt/parser/reasoning_parser.py` and
//! `python/sglang/srt/function_call/`).

pub mod reasoning;
pub mod tool;

pub use reasoning::{
    reasoning_config, ReasoningDefault, ReasoningOptions, ReasoningParser, TagConfig,
};
pub use tool::{tool_call_id, ToolCallItem, ToolCallParser, ToolDetector};
