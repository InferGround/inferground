//! Forced tool calls written as a JSON array: what SGLang 0.5.23 parses when
//! tool_choice is `required` or names a tool and the tool parser has no
//! model-native format, so the grammar forced `[{"name": ..., "parameters":
//! {...}}, ...]`.
//!
//! - Streaming: `JsonArrayParser` (`python/sglang/srt/function_call/
//!   json_array_parser.py`), that is `BaseFormatDetector.
//!   parse_streaming_increment` with `[`, `]` and `,` as its markers, and its
//!   `finish`, which drains the calls a last chunk completed.
//! - Whole output: the `is_required` branch of `serving_chat.
//!   _process_tool_calls`, which decodes the text as one JSON value and does
//!   not check the names against the request's tools.
//!
//! Both Apache-2.0. Unlike the streaming path, a whole output that does not
//! decode keeps its text as content and gets no calls.

use serde_json::{Map, Value};

use super::partial_json::{common_prefix, is_complete_json, partial_json_loads, python_ints, LoadError};
use super::{Parsed, ToolCallItem, ToolDetector};
use crate::py::python_json;

const BOT: &str = "[";
const EOT: &str = "]";
const SEPARATOR: &str = ",";

/// Python truthiness of a JSON value.
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn char_len(s: &str) -> usize {
    s.chars().count()
}

/// `s[from:]` in characters.
fn chars_from(s: &str, from: usize) -> &str {
    s.char_indices().nth(from).map_or("", |(b, _)| &s[b..])
}

/// `s[from:to]` in characters.
fn chars_between(s: &str, from: usize, to: usize) -> &str {
    let start = s.char_indices().nth(from).map_or(s.len(), |(b, _)| b);
    let end = s.char_indices().nth(to).map_or(s.len(), |(b, _)| b);
    if start >= end {
        ""
    } else {
        &s[start..end]
    }
}

/// The calls of a whole forced output (`_process_tool_calls`, `is_required`):
/// `None` when the text is not a JSON object or array of objects that all
/// have a string `name`. Each call's `tool_index` is its position.
pub fn parse_forced_output(text: &str) -> Option<Vec<ToolCallItem>> {
    let calls = match serde_json::from_str::<Value>(&python_ints(text).0).ok()? {
        Value::Object(call) => vec![Value::Object(call)],
        Value::Array(calls) => calls,
        _ => return None,
    };
    calls
        .iter()
        .enumerate()
        .map(|(i, call)| {
            let call = call.as_object()?;
            let name = call.get("name")?.as_str()?;
            let parameters = match call.get("parameters") {
                None => "{}".to_owned(),
                Some(p) => python_json(p, false),
            };
            Some(ToolCallItem { tool_index: i as i64, name: name.to_owned(), parameters })
        })
        .collect()
}

/// `JsonArrayParser`: the streaming state of `BaseFormatDetector`.
pub struct JsonArrayDetector {
    tool_names: Vec<String>,
    buffer: String,
    prev_tool_call_arr: Vec<Map<String, Value>>,
    current_tool_id: i64,
    current_tool_name_sent: bool,
    streamed_args_for_tool: Vec<String>,
}

impl JsonArrayDetector {
    /// Over the request's OpenAI `tools` array.
    pub fn new(tools: &[Value]) -> Self {
        Self {
            tool_names: super::tool_names(tools),
            buffer: String::new(),
            prev_tool_call_arr: Vec::new(),
            current_tool_id: -1,
            current_tool_name_sent: false,
            streamed_args_for_tool: Vec::new(),
        }
    }

    fn known(&self, name: &str) -> bool {
        !name.is_empty() && self.tool_names.iter().any(|n| n == name)
    }

    /// The parse of the buffer from character `start`, retried after the
    /// first `[` when a separator-led parse fails as SGLang does.
    fn load(&self, current: &str, start: usize, separator_branch: bool, allow_str: bool) -> Option<(usize, Value, usize)> {
        match partial_json_loads(chars_from(current, start), allow_str) {
            Ok((value, end)) => Some((start, value, end)),
            Err(LoadError::Malformed) if separator_branch && current.contains(BOT) => {
                let start = char_len(&current[..current.find(BOT)?]) + 1;
                if start >= char_len(current) {
                    return None;
                }
                let (value, end) = partial_json_loads(chars_from(current, start), allow_str).ok()?;
                Some((start, value, end))
            }
            Err(_) => None,
        }
    }

    fn increment(&mut self, new_text: &str) -> Parsed {
        self.buffer.push_str(new_text);
        let current = self.buffer.clone();
        let separator_led = self.current_tool_id > 0 && current.starts_with(SEPARATOR);
        if !(self.has_tool_call(&current) || separator_led) {
            // `_ends_with_partial_token` is always 0 for a one-character marker.
            let normal = std::mem::take(&mut self.buffer).replace(EOT, "");
            return (normal, Vec::new());
        }
        let allow_str = self.current_tool_name_sent;
        let start = if separator_led {
            SEPARATOR.len()
        } else {
            match current.find(BOT) {
                Some(p) => char_len(&current[..p]) + 1,
                None => 0,
            }
        };
        if start >= char_len(&current) {
            return Default::default();
        }
        let Some((start, value, end)) = self.load(&current, start, separator_led, allow_str) else {
            return Default::default();
        };
        let is_current_complete = is_complete_json(chars_between(&current, start, start + end));
        // A value other than an object raises in SGLang, which then returns nothing.
        let Value::Object(mut call) = value else {
            return Default::default();
        };
        match call.get("name") {
            Some(Value::Array(_) | Value::Object(_)) => return Default::default(),
            Some(name) if !name.as_str().is_some_and(|n| self.tool_names.iter().any(|t| t == n)) => {
                self.buffer.clear();
                self.current_tool_id = -1;
                self.current_tool_name_sent = false;
                self.streamed_args_for_tool.pop();
                return Default::default();
            }
            _ => {}
        }
        if let Some(parameters) = call.get("parameters").cloned() {
            if call.contains_key("arguments") {
                return Default::default();
            }
            call.insert("arguments".into(), parameters);
        }
        if call.is_empty() {
            return Default::default();
        }
        if !self.current_tool_name_sent {
            let name = call.get("name").and_then(Value::as_str).unwrap_or_default().to_owned();
            if !self.known(&name) {
                return Default::default();
            }
            if self.current_tool_id == -1 {
                self.current_tool_id = 0;
                self.streamed_args_for_tool.push(String::new());
            } else {
                while self.streamed_args_for_tool.len() as i64 <= self.current_tool_id {
                    self.streamed_args_for_tool.push(String::new());
                }
            }
            self.current_tool_name_sent = true;
            return (String::new(), vec![ToolCallItem { tool_index: self.current_tool_id, name, parameters: String::new() }]);
        }
        let Some(cur_arguments) = call.get("arguments").filter(|a| !a.is_null()).cloned() else {
            return Default::default();
        };
        let Some(id) = usize::try_from(self.current_tool_id).ok().filter(|&id| id < self.streamed_args_for_tool.len()) else {
            return Default::default();
        };
        let sent = char_len(&self.streamed_args_for_tool[id]);
        let cur_args_json = python_json(&cur_arguments, false);
        let prev_arguments = self.prev_tool_call_arr.get(id).and_then(|prev| prev.get("arguments")).cloned();
        let mut argument_diff = None;
        if is_current_complete {
            argument_diff = Some(chars_from(&cur_args_json, sent).to_owned());
            self.buffer = chars_from(&current, start + end).to_owned();
        } else if let Some(prev) = prev_arguments.filter(truthy) {
            let prev_args_json = python_json(&prev, false);
            if cur_args_json != prev_args_json {
                let prefix = common_prefix(&prev_args_json, &cur_args_json);
                argument_diff = Some(chars_from(&prefix, sent).to_owned());
            }
        }
        while self.prev_tool_call_arr.len() <= id {
            self.prev_tool_call_arr.push(Map::new());
        }
        self.prev_tool_call_arr[id] = call;
        if is_current_complete {
            self.current_tool_name_sent = false;
            self.current_tool_id += 1;
        }
        match argument_diff {
            None => Default::default(),
            Some(diff) => {
                self.streamed_args_for_tool[id].push_str(&diff);
                (String::new(), vec![ToolCallItem { tool_index: id as i64, name: String::new(), parameters: diff }])
            }
        }
    }
}

impl ToolDetector for JsonArrayDetector {
    fn has_tool_call(&self, text: &str) -> bool {
        text.contains('[') || text.contains('{')
    }

    /// The whole-output rules of `_process_tool_calls`.
    fn detect_and_parse(&self, text: &str) -> Parsed {
        match parse_forced_output(text) {
            Some(calls) => (String::new(), calls),
            None => (text.to_owned(), Vec::new()),
        }
    }

    fn parse_streaming_increment(&mut self, text: &str) -> Parsed {
        self.increment(text)
    }

    fn finish(&mut self) -> Parsed {
        let mut out: Parsed = Default::default();
        loop {
            let (normal, calls) = self.increment("");
            out.0.push_str(&normal);
            let progress: Vec<ToolCallItem> = calls.into_iter().filter(|c| !c.name.is_empty() || !c.parameters.is_empty()).collect();
            if progress.is_empty() {
                return out;
            }
            out.1.extend(progress);
        }
    }

    fn unstreamed_arguments(&self) -> Option<(i64, String)> {
        if self.prev_tool_call_arr.is_empty() || self.streamed_args_for_tool.is_empty() {
            return None;
        }
        let index = self.prev_tool_call_arr.len() - 1;
        let actual = self.streamed_args_for_tool.get(index)?;
        let expected = match self.prev_tool_call_arr[index].get("arguments") {
            None => "{}".to_owned(),
            Some(Value::String(s)) => s.clone(),
            Some(v) => python_json(v, false),
        };
        let remaining = expected.strip_prefix(actual.as_str()).unwrap_or_default();
        Some((index as i64, remaining.to_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tools() -> Vec<Value> {
        vec![
            json!({"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}),
            json!({"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}),
        ]
    }

    fn stream(chunks: &[&str]) -> (String, Vec<ToolCallItem>) {
        let mut d = JsonArrayDetector::new(&tools());
        let mut text = String::new();
        let mut calls = Vec::new();
        for c in chunks {
            let (t, cs) = d.parse_streaming_increment(c);
            text.push_str(&t);
            calls.extend(cs);
        }
        let (t, cs) = d.finish();
        text.push_str(&t);
        calls.extend(cs);
        (text, calls)
    }

    fn joined(calls: &[ToolCallItem]) -> Vec<(i64, String, String)> {
        let mut out: Vec<(i64, String, String)> = Vec::new();
        for c in calls {
            match out.iter_mut().find(|o| o.0 == c.tool_index) {
                Some(o) => o.2.push_str(&c.parameters),
                None => out.push((c.tool_index, c.name.clone(), c.parameters.clone())),
            }
        }
        out
    }

    #[test]
    fn whole_output() {
        let calls = parse_forced_output(r#"[{"name": "f", "parameters": {"city": "\u5317"}}, {"name": "zzz"}]"#).unwrap();
        assert_eq!(calls[0].parameters, "{\"city\": \"\u{5317}\"}");
        assert_eq!((calls[1].tool_index, calls[1].name.as_str(), calls[1].parameters.as_str()), (1, "zzz", "{}"));
        assert_eq!(parse_forced_output(r#"{"name": "f", "parameters": null}"#).unwrap()[0].parameters, "null");
        assert!(parse_forced_output(r#"[{"name": "f"}, 1]"#).is_none());
        assert!(parse_forced_output(r#"[{"name": "f"}] x"#).is_none());
        assert!(parse_forced_output("\"x\"").is_none());
    }

    #[test]
    fn streamed_by_character_and_whole() {
        let text = r#"[{"name": "get_weather", "parameters": {"city": "Ber lin", "n": 12}}, {"name": "f", "parameters": {}}]"#;
        let chars: Vec<String> = text.chars().map(String::from).collect();
        let by_char: Vec<&str> = chars.iter().map(String::as_str).collect();
        for chunks in [by_char, vec![text]] {
            let (normal, calls) = stream(&chunks);
            assert_eq!(normal, "");
            assert_eq!(
                joined(&calls),
                vec![
                    (0, "get_weather".into(), "{\"city\": \"Ber lin\", \"n\": 12}".into()),
                    (1, "f".into(), "{}".into()),
                ]
            );
        }
    }

    #[test]
    fn unknown_names_are_dropped() {
        let (_, calls) = stream(&[r#"[{"name": "nope", "parameters": {}}]"#]);
        assert!(calls.is_empty());
    }
}
