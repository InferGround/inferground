//! Reasoning-content splitting, as SGLang's `BaseReasoningFormatDetector`
//! (`python/sglang/srt/parser/reasoning_parser.py`) does it.
//!
//! Ported from sgl-project/sglang `rust/sglang-processor/src/think/mod.rs` and
//! `think/models/{glm45,deepseek_v4}.rs` at commit
//! 297e54fd105e974cdf401e5b4d20253a22c16f90 (Apache-2.0). Changes: edition-2021
//! syntax, Kimi detectors dropped, the parser is selected by its SGLang name.

/// The request settings SGLang passes its reasoning parser.
#[derive(Debug, Clone)]
pub struct ReasoningOptions {
    /// `force_reasoning`: the output starts inside the reasoning block, as when
    /// the prompt already opened it. `None` keeps the parser's default.
    pub force_reasoning: Option<bool>,
    /// `stream_reasoning`: stream reasoning deltas instead of holding them.
    pub stream_reasoning: bool,
    /// The final assistant message continued under `continue_final_message`.
    pub previous_content: Option<String>,
    /// Move reasoning to content when the content would otherwise be empty.
    pub force_nonempty_content: bool,
}

impl Default for ReasoningOptions {
    fn default() -> Self {
        Self {
            force_reasoning: None,
            stream_reasoning: true,
            previous_content: None,
            force_nonempty_content: false,
        }
    }
}

/// A detector's `reasoning_default`: reasoning is `on` unless the chat template
/// kwarg `kwarg` says otherwise, or off unless it does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReasoningDefault {
    pub kwarg: &'static str,
    pub on: bool,
}

impl ReasoningDefault {
    pub const fn on_unless(kwarg: &'static str) -> Self {
        Self { kwarg, on: true }
    }

    pub const fn off_unless(kwarg: &'static str) -> Self {
        Self { kwarg, on: false }
    }

    /// Whether a request with these chat template kwargs reasons.
    pub fn resolve(&self, kwargs: Option<&serde_json::Map<String, serde_json::Value>>) -> bool {
        match kwargs.and_then(|kwargs| kwargs.get(self.kwarg)) {
            Some(serde_json::Value::Bool(enabled)) => *enabled,
            _ => self.on,
        }
    }
}

/// The tokens one `--reasoning-parser` name configures the base detector with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TagConfig {
    pub start: &'static str,
    pub end: &'static str,
    /// A tool-call start that also ends the reasoning block.
    pub tool_start: Option<&'static str>,
    /// The tool-call start only counts at the start of a line.
    pub tool_start_at_line_start: bool,
    pub reasoning_default: ReasoningDefault,
}

/// `Glm45Detector`: GLM-4.5 through GLM-5.x; a `<tool_call>` anywhere also ends
/// the reasoning.
pub const GLM45: TagConfig = TagConfig {
    start: "<think>",
    end: "</think>",
    tool_start: Some("<tool_call>"),
    reasoning_default: ReasoningDefault::on_unless("enable_thinking"),
    tool_start_at_line_start: false,
};

/// `DeepSeekV4Detector`.
pub const DEEPSEEK_V4: TagConfig = TagConfig {
    start: "<think>",
    end: "</think>",
    tool_start: Some("<\u{ff5c}DSML\u{ff5c}tool_calls>"),
    reasoning_default: ReasoningDefault::off_unless("thinking"),
    tool_start_at_line_start: true,
};

/// `DeepSeekV41ReasoningDetector`: the tool-call anchor is the spaced calls
/// tag (`<`, fullwidth bar, `DSML`, fullwidth bar, ` calls>`).
pub const DEEPSEEK_V41: TagConfig = TagConfig {
    tool_start: Some("<\u{ff5c}DSML\u{ff5c} calls>"),
    ..DEEPSEEK_V4
};

/// SGLang 74c6c8e `HunyuanDetector` (the parser `--reasoning-parser auto`
/// resolves to on Hy4) over the Hy4 checkpoint's tokens: its
/// `resolve_hunyuan_tokens` reads the `:opensource` suffix from the vocabulary,
/// and `<tool_calls>` also ends the reasoning. Whether a request reasons
/// follows its normalized `reasoning_effort` (`chat::hunyuan_effort`), not a
/// template kwarg; the default below is not consulted for Hy4.
pub const HY4: TagConfig = TagConfig {
    start: "<think:opensource>",
    end: "</think:opensource>",
    tool_start: Some("<tool_calls:opensource>"),
    reasoning_default: ReasoningDefault::on_unless("reasoning_effort"),
    tool_start_at_line_start: false,
};

/// SGLang 0.5.23 `_MimoDetector`: `Qwen3Detector`'s tags, where a
/// `<tool_call>` also ends the reasoning, and reasoning is forced only when the
/// request sets `chat_template_kwargs.enable_thinking` to true
/// (`explicit_enable_thinking`). The MiMo template thinks by default, so the
/// model opens `<think>` itself, which the parser still separates.
pub const MIMO: TagConfig = TagConfig {
    start: "<think>",
    end: "</think>",
    tool_start: Some("<tool_call>"),
    reasoning_default: ReasoningDefault::off_unless("enable_thinking"),
    tool_start_at_line_start: false,
};

/// The Hy4 token suffix the `hunyuan` parsers are built for.
pub const HY4_TOKEN_SUFFIX: &str = ":opensource";

/// The detector a SGLang `--reasoning-parser` name selects (`hunyuan` on Hy4).
pub fn reasoning_config(name: &str) -> Option<TagConfig> {
    match name {
        "glm45" => Some(GLM45),
        "deepseek-v4" => Some(DEEPSEEK_V4),
        "deepseek-v41" => Some(DEEPSEEK_V41),
        "hunyuan" => Some(HY4),
        "mimo" => Some(MIMO),
        _ => None,
    }
}

/// Streaming and one-shot `<think>` splitting for one choice.
#[derive(Debug, Clone)]
pub struct ReasoningParser {
    start: &'static str,
    end: &'static str,
    tool_start: Option<&'static str>,
    tool_start_at_line_start: bool,
    in_reasoning: bool,
    stream_reasoning: bool,
    force_nonempty_content: bool,
    previous_content: String,
    buffer: String,
    streamed_reasoning_tail: String,
    stripped_think_start: bool,
    accumulated_reasoning: String,
}

impl ReasoningParser {
    pub fn new(config: TagConfig, options: &ReasoningOptions) -> Self {
        let previous_content = options.previous_content.clone().unwrap_or_default();
        let mut in_reasoning = options.force_reasoning.unwrap_or(false);
        if previous_content.contains(config.start) {
            in_reasoning = true;
        }
        if previous_content.contains(config.end) {
            in_reasoning = false;
        }
        Self {
            start: config.start,
            end: config.end,
            tool_start: config.tool_start,
            tool_start_at_line_start: config.tool_start_at_line_start,
            in_reasoning,
            stream_reasoning: options.stream_reasoning,
            force_nonempty_content: options.force_nonempty_content,
            previous_content,
            buffer: String::new(),
            streamed_reasoning_tail: String::new(),
            stripped_think_start: false,
            accumulated_reasoning: String::new(),
        }
    }

    /// `detect_and_parse`: `(reasoning_text, normal_text)` of a whole output.
    pub fn parse(&mut self, text: &str) -> (String, String) {
        let split = self.parse_impl(text);
        self.nonempty_content(split)
    }

    fn parse_impl(&mut self, text: &str) -> (String, String) {
        let in_reasoning = self.in_reasoning || text.contains(self.start);
        if !in_reasoning {
            return (String::new(), text.to_owned());
        }
        let mut processed = text;
        while let Some(rest) = processed.strip_prefix(self.start) {
            processed = rest;
        }
        if !processed.contains(self.end) && !self.previous_content.contains(self.end) {
            if let Some(idx) = self.find_tool_start(processed, "") {
                return (processed[..idx].to_owned(), processed[idx..].to_owned());
            }
            return (
                self.strip_partial_tool_start(processed, "").to_owned(),
                String::new(),
            );
        }
        match processed.split_once(self.end) {
            Some((reasoning, normal)) => (reasoning.to_owned(), normal.to_owned()),
            None => (String::new(), processed.to_owned()),
        }
    }

    /// `parse_streaming_increment`: the `(reasoning, normal)` delta of one chunk.
    pub fn push(&mut self, text: &str) -> (String, String) {
        let split = self.push_impl(text);
        if self.force_nonempty_content {
            if self.in_reasoning {
                self.accumulated_reasoning.push_str(&split.0);
            } else {
                self.accumulated_reasoning.clear();
            }
        }
        split
    }

    fn push_impl(&mut self, text: &str) -> (String, String) {
        self.buffer.push_str(text);
        let mut current = self.buffer.clone();
        let partial = [Some(self.start), Some(self.end), self.tool_start]
            .into_iter()
            .flatten()
            .any(|token| token.starts_with(current.as_str()) && token != current);
        if partial {
            return Default::default();
        }
        if !self.stripped_think_start && current.contains(self.start) {
            current = current.replacen(self.start, "", 1);
            self.buffer = current.clone();
            self.stripped_think_start = true;
            self.in_reasoning = true;
        }
        if self.in_reasoning {
            if let Some(end_idx) = current.find(self.end) {
                self.buffer.clear();
                self.in_reasoning = false;
                let normal = current[end_idx + self.end.len()..].to_owned();
                return (current[..end_idx].to_owned(), normal);
            }
        }
        if self.in_reasoning {
            if let Some(idx) = self.find_tool_start(&current, &self.streamed_reasoning_tail) {
                self.buffer.clear();
                self.in_reasoning = false;
                return (current[..idx].to_owned(), current[idx..].to_owned());
            }
            if !self.stream_reasoning {
                return Default::default();
            }
            let mut holdback_tokens = vec![self.end];
            holdback_tokens.extend(self.tool_start);
            if !self.stripped_think_start {
                holdback_tokens.push(self.start);
            }
            let holdback = holdback_tokens
                .into_iter()
                .map(|token| ends_with_partial_token(&current, token))
                .max()
                .unwrap_or(0);
            let (reasoning, held) = current.split_at(current.len() - holdback);
            self.buffer = held.to_owned();
            if let Some(last) = reasoning.chars().last() {
                self.streamed_reasoning_tail = last.to_string();
            }
            return (reasoning.to_owned(), String::new());
        }
        self.buffer.clear();
        (String::new(), current)
    }

    /// `finish`: flush what the stream still holds when it ends.
    pub fn finish(&mut self) -> (String, String) {
        if !self.in_reasoning {
            return (String::new(), std::mem::take(&mut self.buffer));
        }
        let buffer = std::mem::take(&mut self.buffer);
        let buffer = buffer
            .strip_prefix(self.start)
            .unwrap_or(&buffer)
            .to_owned();
        let tail = self.streamed_reasoning_tail.clone();
        let buffer = self.strip_partial_tool_start(&buffer, &tail).to_owned();
        if self.force_nonempty_content {
            let normal = std::mem::take(&mut self.accumulated_reasoning) + &buffer;
            return (String::new(), normal);
        }
        (buffer, String::new())
    }

    /// Whether the parser is inside the reasoning block.
    pub fn in_reasoning(&self) -> bool {
        self.in_reasoning
    }

    fn nonempty_content(&self, (reasoning, normal): (String, String)) -> (String, String) {
        match self.force_nonempty_content && normal.is_empty() {
            true => (normal, reasoning),
            false => (reasoning, normal),
        }
    }

    /// The first tool-start token that interrupts reasoning; `preceded_by` is
    /// the character before `text`.
    fn find_tool_start(&self, text: &str, preceded_by: &str) -> Option<usize> {
        let token = self.tool_start?;
        let mut from = 0;
        while let Some(found) = text[from..].find(token) {
            let idx = from + found;
            let prev = text[..idx].chars().last().map(String::from);
            let prev = prev.as_deref().unwrap_or(preceded_by);
            if !self.tool_start_at_line_start || prev.is_empty() || prev == "\n" {
                return Some(idx);
            }
            from = idx + token.chars().next().map_or(1, char::len_utf8);
        }
        None
    }

    /// Drop a trailing partial tool-start token that begins a line.
    fn strip_partial_tool_start<'a>(&self, text: &'a str, preceded_by: &str) -> &'a str {
        let Some(token) = self.tool_start.filter(|_| self.tool_start_at_line_start) else {
            return text;
        };
        let n = ends_with_partial_token(text, token);
        if n == 0 {
            return text;
        }
        let start = text.len() - n;
        let prev = text[..start].chars().last().map(String::from);
        match prev.as_deref().unwrap_or(preceded_by) {
            "" | "\n" => &text[..start],
            _ => text,
        }
    }
}

/// Byte length of the longest suffix of `buffer` that is a strict prefix of `token`.
pub(crate) fn ends_with_partial_token(buffer: &str, token: &str) -> usize {
    let max = buffer
        .chars()
        .count()
        .min(token.chars().count().saturating_sub(1));
    let starts: Vec<usize> = buffer.char_indices().map(|(i, _)| i).collect();
    (1..=max)
        .rev()
        .map(|n| starts[starts.len() - n])
        .find(|&start| token.starts_with(&buffer[start..]))
        .map_or(0, |start| buffer.len() - start)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_split_keeps_markers_out_of_both_columns() {
        let mut parser = ReasoningParser::new(GLM45, &ReasoningOptions::default());
        let mut columns = (String::new(), String::new());
        for chunk in ["<think>rea", "son</think>an", "swer"] {
            let (reasoning, normal) = parser.push(chunk);
            columns.0 += &reasoning;
            columns.1 += &normal;
        }
        let (reasoning, normal) = parser.finish();
        assert_eq!(
            (columns.0 + &reasoning, columns.1 + &normal),
            ("reason".into(), "answer".into())
        );
    }

    #[test]
    fn glm_tool_call_ends_reasoning() {
        let options = ReasoningOptions {
            force_reasoning: Some(true),
            ..ReasoningOptions::default()
        };
        let mut parser = ReasoningParser::new(GLM45, &options);
        assert_eq!(
            parser.parse("plan<tool_call>f<arg_key>a</arg_key>"),
            ("plan".into(), "<tool_call>f<arg_key>a</arg_key>".into())
        );
    }
}
