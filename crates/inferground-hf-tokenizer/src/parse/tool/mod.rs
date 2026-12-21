//! Tool-call detection, as SGLang's `FunctionCallParser` drives its
//! `BaseFormatDetector` subclasses (`python/sglang/srt/function_call/`).
//!
//! The trait and the `FunctionCallParser` wrapping follow sgl-project/sglang
//! `rust/sglang-processor/src/tool_call/mod.rs` at commit
//! 297e54fd105e974cdf401e5b4d20253a22c16f90 (Apache-2.0).

mod dsml;
mod glm47;
mod hunyuan;
mod json_array;
mod mimo;
mod partial_json;
pub(crate) mod pyliteral;
pub(crate) mod schema_types;

use serde_json::Value;

pub use json_array::{parse_forced_output, JsonArrayDetector};

/// One parsed call: SGLang's `ToolCallItem`. In a streamed argument delta the
/// name is empty (`None` in Python).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallItem {
    /// Index into the request's tools (`-1` for an unknown tool), or the
    /// position of the call in the output when streaming.
    pub tool_index: i64,
    pub name: String,
    /// The arguments JSON, or a fragment of it when streaming.
    pub parameters: String,
}

/// `(normal_text, calls)`: SGLang's `StreamingParseResult`.
pub type Parsed = (String, Vec<ToolCallItem>);

/// SGLang's `BaseFormatDetector`, as `FunctionCallParser` drives it.
pub trait ToolDetector: Send {
    fn has_tool_call(&self, text: &str) -> bool;
    /// `detect_and_parse` of a whole output.
    fn detect_and_parse(&self, text: &str) -> Parsed;
    /// `parse_streaming_increment` of one chunk.
    fn parse_streaming_increment(&mut self, text: &str) -> Parsed;
    /// `finish`: flush what the stream still holds when it ends.
    fn finish(&mut self) -> Parsed {
        Default::default()
    }
    /// The arguments still unsent at the end of a stream, as
    /// `serving_chat._check_for_unstreamed_tool_args` computes them:
    /// `(tool_index, remaining_arguments)`.
    fn unstreamed_arguments(&self) -> Option<(i64, String)> {
        None
    }
}

/// The SGLang `--tool-call-parser` names this module implements.
/// `hunyuan` is the Hy4 dialect of SGLang's (what `--tool-call-parser auto`
/// resolves to on Hy4). `mimo` is SGLang 0.5.23's `MiMoDetector`.
pub const TOOL_PARSER_NAMES: &[&str] = &["glm45", "glm47", "deepseekv4", "deepseekv41", "hunyuan", "mimo"];

/// The detector a SGLang `--tool-call-parser` name selects, over the request's
/// OpenAI `tools` array.
pub fn tool_detector(name: &str, tools: &[Value]) -> Option<Box<dyn ToolDetector>> {
    Some(match name {
        // SGLang 0.5.22 registers both names; GLM-5.x checkpoints use glm47.
        "glm47" => Box::new(glm47::Glm47Detector::new(tools.to_vec())),
        "deepseekv4" => Box::new(dsml::DsmlDetector::new(dsml::DSML_TAGS, tool_names(tools))),
        "hunyuan" => Box::new(hunyuan::HunyuanDetector::new(
            tools.to_vec(),
            crate::parse::reasoning::HY4_TOKEN_SUFFIX,
        )),
        "mimo" => Box::new(mimo::MimoDetector::new(tools.to_vec())),
        "deepseekv41" => Box::new(dsml::DsmlDetector::new(
            dsml::DSML_TAGS_V41,
            tool_names(tools),
        )),
        _ => return None,
    })
}

fn tool_names(tools: &[Value]) -> Vec<String> {
    tools
        .iter()
        .filter_map(|tool| tool["function"]["name"].as_str().map(str::to_owned))
        .collect()
}

/// SGLang's `FunctionCallParser` over one detector: a request without tools
/// passes all text through.
pub struct ToolCallParser {
    detector: Option<Box<dyn ToolDetector>>,
}

impl ToolCallParser {
    /// `None` when `name` is not a parser this crate implements.
    pub fn new(name: &str, tools: &[Value]) -> Option<Self> {
        let detector = if tools.is_empty() {
            None
        } else {
            Some(tool_detector(name, tools)?)
        };
        Some(Self { detector })
    }

    /// `has_tool_call`.
    pub fn has_tool_call(&self, text: &str) -> bool {
        self.detector
            .as_ref()
            .is_some_and(|detector| detector.has_tool_call(text))
    }

    /// `parse_non_stream`: the text left for content, and the calls.
    pub fn parse_non_stream(&self, text: &str) -> Parsed {
        let Some(detector) = self.detector.as_ref() else {
            return (text.to_owned(), Vec::new());
        };
        let has_tool_call = detector.has_tool_call(text);
        let (normal, calls) = detector.detect_and_parse(text);
        if !calls.is_empty() || has_tool_call {
            (normal, calls)
        } else {
            (text.to_owned(), Vec::new())
        }
    }

    /// `parse_stream_chunk`.
    pub fn parse_stream_chunk(&mut self, text: &str) -> Parsed {
        match self.detector.as_mut() {
            None => (text.to_owned(), Vec::new()),
            Some(detector) => detector.parse_streaming_increment(text),
        }
    }

    /// `parse_stream_end`.
    pub fn parse_stream_end(&mut self) -> Parsed {
        match self.detector.as_mut() {
            None => Default::default(),
            Some(detector) => detector.finish(),
        }
    }

    /// `_check_for_unstreamed_tool_args`, called once the stream has finished.
    pub fn unstreamed_arguments(&self) -> Option<(i64, String)> {
        self.detector.as_ref()?.unstreamed_arguments()
    }
}

/// Python's `call_` id: 24 hex digits of a random UUID4.
pub fn tool_call_id() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    let mut out = String::with_capacity(29);
    out.push_str("call_");
    while out.len() < 29 {
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_usize(out.len());
        let bits = hasher.finish();
        out.push_str(&format!("{bits:016x}"));
    }
    out.truncate(29);
    out
}
