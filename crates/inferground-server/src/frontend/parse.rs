//! Output parser seam: reasoning-content splitting and tool-call extraction.
//!
//! The model-specific detectors (SGLang `glm47`, `deepseekv4`, ...) are
//! provided by the format layer (session oss-format) through [`Parsers`];
//! the frontend runs them on the detokenized stream. Two generic detectors
//! are built in: `<think>` tags and Hermes-style `<tool_call>` JSON, the
//! simplest SGLang formats, used by the mock build.

use std::sync::Arc;

/// Per-request parser context.
#[derive(Debug, Clone, Default)]
pub struct ParseCtx {
    /// Tools offered in the request (OpenAI function format).
    pub tools: Vec<serde_json::Value>,
    /// Thinking enabled for this request (`chat_template_kwargs`).
    pub thinking: bool,
    /// The rendered prompt opened a reasoning block (`force_reasoning`).
    pub force_reasoning: bool,
    /// tool_choice is `required` or names a tool (and tools are offered).
    pub forced: bool,
    /// The response streams; a parser may treat a whole output differently.
    pub stream: bool,
}

/// Reasoning split of a text delta.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Split {
    /// Reasoning text.
    pub reasoning: String,
    /// Answer text.
    pub content: String,
}

/// Streaming reasoning detector.
pub trait ReasoningParser: Send {
    /// Feed a text delta.
    fn feed(&mut self, text: &str) -> Split;
    /// End of stream: flush held-back text.
    fn finish(&mut self) -> Split;
}

/// One streamed tool-call fragment.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolCallChunk {
    /// Tool call index within the response.
    pub index: u32,
    /// Call id, on the first fragment.
    pub id: Option<String>,
    /// Function name, on the first fragment.
    pub name: Option<String>,
    /// JSON arguments fragment.
    pub arguments: String,
}

/// Tool detector output for one delta.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolOut {
    /// Normal (non tool-call) text.
    pub text: String,
    /// Tool-call fragments.
    pub calls: Vec<ToolCallChunk>,
}

/// Streaming tool-call detector.
pub trait ToolParser: Send {
    /// Feed a text delta.
    fn feed(&mut self, text: &str) -> ToolOut;
    /// End of stream: flush held-back text and incomplete calls.
    fn finish(&mut self) -> ToolOut;
}

/// Reasoning parser factory (returns `None` when not applicable).
pub type ReasoningFactory = Arc<dyn Fn(&ParseCtx) -> Option<Box<dyn ReasoningParser>> + Send + Sync>;
/// Tool parser factory (called only when the request offers tools).
pub type ToolFactory = Arc<dyn Fn(&ParseCtx) -> Option<Box<dyn ToolParser>> + Send + Sync>;

/// Parser set of the served model.
#[derive(Clone, Default)]
pub struct Parsers {
    /// Reasoning splitting.
    pub reasoning: Option<ReasoningFactory>,
    /// Tool-call extraction.
    pub tools: Option<ToolFactory>,
}

impl Parsers {
    /// The built-in generic detectors.
    pub fn builtin(reasoning: Option<&str>, tools: Option<&str>) -> Self {
        let reasoning: Option<ReasoningFactory> = match reasoning {
            Some("think-tags") => Some(Arc::new(|cx: &ParseCtx| {
                cx.thinking.then(|| Box::new(ThinkTags::new()) as Box<dyn ReasoningParser>)
            })),
            _ => None,
        };
        let tools: Option<ToolFactory> = match tools {
            Some("hermes") => Some(Arc::new(|_cx: &ParseCtx| Some(Box::new(Hermes::default()) as Box<dyn ToolParser>))),
            _ => None,
        };
        Self { reasoning, tools }
    }
}

/// Length of the longest suffix of `s` that is a proper prefix of `pat`.
fn partial_suffix(s: &str, pat: &str) -> usize {
    let max = pat.len().saturating_sub(1).min(s.len());
    (1..=max).rev().find(|&k| s.is_char_boundary(s.len() - k) && pat.starts_with(&s[s.len() - k..])).unwrap_or(0)
}

/// `<think>...</think>` detector (SGLang BaseReasoningFormatDetector).
pub struct ThinkTags {
    buf: String,
    in_think: bool,
    seen_start: bool,
}

impl ThinkTags {
    const START: &'static str = "<think>";
    const END: &'static str = "</think>";

    /// New detector expecting an optional leading `<think>`.
    pub fn new() -> Self {
        Self { buf: String::new(), in_think: false, seen_start: false }
    }
}

impl Default for ThinkTags {
    fn default() -> Self {
        Self::new()
    }
}

impl ReasoningParser for ThinkTags {
    fn feed(&mut self, text: &str) -> Split {
        self.buf.push_str(text);
        let mut out = Split::default();
        loop {
            if !self.in_think {
                if !self.seen_start {
                    let trimmed = self.buf.trim_start();
                    if trimmed.starts_with(Self::START) {
                        let skip = self.buf.len() - trimmed.len() + Self::START.len();
                        self.buf.drain(..skip);
                        self.in_think = true;
                        self.seen_start = true;
                        continue;
                    }
                    if Self::START.starts_with(trimmed) && !trimmed.is_empty() {
                        return out; // might still become <think>
                    }
                    if trimmed.is_empty() {
                        return out;
                    }
                    self.seen_start = true;
                }
                out.content.push_str(&std::mem::take(&mut self.buf));
                return out;
            }
            match self.buf.find(Self::END) {
                Some(p) => {
                    out.reasoning.push_str(&self.buf[..p]);
                    self.buf.drain(..p + Self::END.len());
                    self.in_think = false;
                }
                None => {
                    let hold = partial_suffix(&self.buf, Self::END);
                    let emit = self.buf.len() - hold;
                    out.reasoning.push_str(&self.buf[..emit]);
                    self.buf.drain(..emit);
                    return out;
                }
            }
        }
    }

    fn finish(&mut self) -> Split {
        let rest = std::mem::take(&mut self.buf);
        if self.in_think {
            Split { reasoning: rest, content: String::new() }
        } else {
            Split { reasoning: String::new(), content: rest }
        }
    }
}

/// Hermes `<tool_call>{"name":..,"arguments":..}</tool_call>` detector.
/// Each call is emitted as one fragment once its closing tag arrived.
#[derive(Default)]
pub struct Hermes {
    buf: String,
    next_index: u32,
}

impl Hermes {
    const START: &'static str = "<tool_call>";
    const END: &'static str = "</tool_call>";

    fn call(&mut self, body: &str) -> Option<ToolCallChunk> {
        let v: serde_json::Value = serde_json::from_str(body.trim()).ok()?;
        let name = v.get("name")?.as_str()?.to_string();
        let args = v.get("arguments").cloned().unwrap_or(serde_json::json!({}));
        let index = self.next_index;
        self.next_index += 1;
        Some(ToolCallChunk {
            index,
            id: Some(format!("call_{index}_{:08x}", fnv(body))),
            name: Some(name),
            arguments: if args.is_string() { args.as_str().unwrap_or_default().to_string() } else { args.to_string() },
        })
    }
}

fn fnv(s: &str) -> u32 {
    s.bytes().fold(0x811c_9dc5u32, |h, b| (h ^ b as u32).wrapping_mul(0x0100_0193))
}

impl ToolParser for Hermes {
    fn feed(&mut self, text: &str) -> ToolOut {
        self.buf.push_str(text);
        let mut out = ToolOut::default();
        loop {
            match self.buf.find(Self::START) {
                Some(s) => {
                    out.text.push_str(&self.buf[..s]);
                    match self.buf[s..].find(Self::END) {
                        Some(e) => {
                            let body = self.buf[s + Self::START.len()..s + e].to_string();
                            self.buf.drain(..s + e + Self::END.len());
                            match self.call(&body) {
                                Some(c) => out.calls.push(c),
                                None => out.text.push_str(&format!("{}{}{}", Self::START, body, Self::END)),
                            }
                        }
                        None => {
                            self.buf.drain(..s);
                            return out;
                        }
                    }
                }
                None => {
                    let hold = partial_suffix(&self.buf, Self::START);
                    let emit = self.buf.len() - hold;
                    out.text.push_str(&self.buf[..emit]);
                    self.buf.drain(..emit);
                    return out;
                }
            }
        }
    }

    fn finish(&mut self) -> ToolOut {
        ToolOut { text: std::mem::take(&mut self.buf), calls: Vec::new() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn think_tags_split_across_deltas() {
        let mut p = ThinkTags::new();
        let mut r = String::new();
        let mut c = String::new();
        for d in ["<th", "ink>abc</th", "ink>answer"] {
            let s = p.feed(d);
            r.push_str(&s.reasoning);
            c.push_str(&s.content);
        }
        let s = p.finish();
        r.push_str(&s.reasoning);
        c.push_str(&s.content);
        assert_eq!((r.as_str(), c.as_str()), ("abc", "answer"));
    }

    #[test]
    fn hermes_extracts_calls() {
        let mut p = Hermes::default();
        let a = p.feed("hi <tool_ca");
        let b = p.feed("ll>{\"name\":\"f\",\"arguments\":{\"x\":1}}</tool_call> bye");
        assert_eq!(a.text, "hi ");
        assert_eq!(b.calls.len(), 1);
        assert_eq!(b.calls[0].name.as_deref(), Some("f"));
        assert_eq!(b.calls[0].arguments, "{\"x\":1}");
        assert_eq!(b.text, " bye");
    }
}
