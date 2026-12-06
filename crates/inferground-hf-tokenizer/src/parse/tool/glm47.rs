//! GLM-4.7 / GLM-5.x tool calls (`glm47`): SGLang's `Glm47MoeDetector`
//! (`python/sglang/srt/function_call/glm47_moe_detector.py`, SGLang 0.5.22,
//! Apache-2.0), ported to Rust.
//!
//! Format: `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>`.
//! Streaming converts the XML to JSON one character at a time, as Python does.
//! Python counts string positions in code points and this port in bytes; both
//! only ever slice a string at the end of an earlier prefix of it, so the
//! results agree.

use std::collections::HashMap;

use regex::Regex;
use serde_json::{Map, Value};

use super::pyliteral::{json_loads, literal_eval, py_float, py_int};
use super::schema_types::{
    get_argument_type, get_argument_types, json_type, needs_argument_context,
};
use super::{Parsed, ToolCallItem, ToolDetector};
use crate::py::{py_strip, python_json};

const BOT: &str = "<tool_call>";
const EOT: &str = "</tool_call>";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamState {
    Init,
    Between,
    InKey,
    WaitingValue,
    InValue,
}

pub(super) struct Glm47Detector {
    tools: Vec<Value>,
    tool_indices: HashMap<String, i64>,
    func_call_regex: Regex,
    func_detail_regex: Regex,
    func_arg_regex: Regex,
    partial_regex: Regex,
    buffer: String,
    current_tool_id: i64,
    current_tool_name_sent: bool,
    /// `prev_tool_call_arr`: `None` is Python's placeholder `{}`.
    prev_tool_call_arr: Vec<Option<(String, Map<String, Value>)>>,
    streamed_args_for_tool: Vec<String>,
    last_arguments: String,
    streamed_raw_length: usize,
    tool_call_completed: bool,
    sent_empty_object: bool,
    stream_state: StreamState,
    current_key: String,
    current_value: String,
    xml_tag_buffer: String,
    is_first_param: bool,
    value_started: bool,
    cached_value_type: Option<String>,
    buffer_arguments: Option<bool>,
}

/// Python's `re` `\s`, which also matches U+001C..U+001F.
const S: &str = r"[\s\x1c-\x1f]";

impl Glm47Detector {
    pub(super) fn new(tools: Vec<Value>) -> Self {
        // `_get_tool_indices`: a later duplicate name wins.
        let tool_indices = tools
            .iter()
            .enumerate()
            .filter_map(|(i, tool)| {
                let name = tool["function"]["name"].as_str()?;
                (!name.is_empty()).then(|| (name.to_owned(), i as i64))
            })
            .collect();
        let regex = |pattern: &str| Regex::new(pattern).expect("valid GLM-4.7 regex");
        Self {
            tools,
            tool_indices,
            func_call_regex: regex(r"(?s)<tool_call>.*?</tool_call>"),
            func_detail_regex: regex(r"(?s)<tool_call>(.*?)(<arg_key>.*?)?</tool_call>"),
            func_arg_regex: regex(&format!(
                r"(?s)<arg_key>(.*?)</arg_key>(?:\\n|{S})*<arg_value>(.*?)</arg_value>"
            )),
            partial_regex: regex(r"(?s)<tool_call>(.*?)(?:(<arg_key.*?))?(?:(</tool_call>)|$)"),
            buffer: String::new(),
            current_tool_id: -1,
            current_tool_name_sent: false,
            prev_tool_call_arr: Vec::new(),
            streamed_args_for_tool: Vec::new(),
            last_arguments: String::new(),
            streamed_raw_length: 0,
            tool_call_completed: false,
            sent_empty_object: false,
            stream_state: StreamState::Init,
            current_key: String::new(),
            current_value: String::new(),
            xml_tag_buffer: String::new(),
            is_first_param: true,
            value_started: false,
            cached_value_type: None,
            buffer_arguments: None,
        }
    }

    fn reset_streaming_state(&mut self) {
        self.stream_state = StreamState::Init;
        self.current_key.clear();
        self.current_value.clear();
        self.xml_tag_buffer.clear();
        self.is_first_param = true;
        self.value_started = false;
        self.cached_value_type = None;
        self.tool_call_completed = false;
        self.sent_empty_object = false;
        self.buffer_arguments = None;
    }

    fn arg_pairs(&self, text: &str) -> Vec<(String, String)> {
        self.func_arg_regex
            .captures_iter(text)
            .map(|c| (c[1].to_owned(), c[2].to_owned()))
            .collect()
    }

    fn needs_context(&self, func_name: &str) -> bool {
        self.tools.iter().any(|tool| {
            tool["function"]["name"].as_str() == Some(func_name)
                && needs_argument_context(&tool["function"]["parameters"])
        })
    }

    /// `_parse_argument_pairs`: arguments with schema-driven type coercion.
    fn parse_argument_pairs(&self, pairs: &[(String, String)], func_name: &str) -> Map<String, Value> {
        let tools = self.tools.as_slice();
        let mut arguments = Map::new();
        let mut known = Map::new();
        if pairs.len() > 1 && self.needs_context(func_name) {
            for (key, raw) in pairs {
                let key = py_strip(key).to_owned();
                let parsed = self
                    .parse_argument_pairs(&[(key.clone(), raw.clone())], func_name)
                    .remove(&key)
                    .unwrap_or(Value::Null);
                let native = get_argument_types(
                    func_name,
                    &key,
                    tools,
                    None,
                    Some(&Value::String(raw.clone())),
                );
                if parsed.is_string() || native.as_ref().is_none_or(|types| !types.contains("string")) {
                    known.insert(key, parsed);
                }
            }
        }
        for (key, raw) in pairs {
            let key = py_strip(key).to_owned();
            let arg_type = get_argument_type(func_name, &key, tools, Some(&known));
            let (parsed, good) = parse_arguments(raw, arg_type.as_deref().unwrap_or("string"));
            let value = match arg_type.as_deref() {
                Some("string") => match parsed {
                    Value::String(_) => parsed,
                    _ => Value::String(raw.clone()),
                },
                None => {
                    let raw_value = Value::String(raw.clone());
                    let allowed = get_argument_types(func_name, &key, tools, Some(&known), Some(&parsed));
                    let native = get_argument_types(func_name, &key, tools, Some(&known), Some(&raw_value));
                    let parsed = if allowed
                        .as_ref()
                        .is_some_and(|allowed| !allowed.contains(json_type(&parsed)))
                        && native.as_ref().is_some_and(|native| native.contains("string"))
                    {
                        raw_value.clone()
                    } else {
                        parsed
                    };
                    if good {
                        parsed
                    } else {
                        raw_value
                    }
                }
                Some(_) => {
                    if good {
                        parsed
                    } else {
                        Value::String(raw.clone())
                    }
                }
            };
            arguments.insert(key.clone(), value.clone());
            known.insert(key, value);
        }
        arguments
    }

    fn value_type(&self, func_name: &str, key: &str) -> String {
        get_argument_type(func_name, key, &self.tools, None).unwrap_or_else(|| "auto".into())
    }

    /// `parse_base_json`: unknown tools are dropped.
    fn parse_base_json(&self, name: &str, arguments: &Map<String, Value>) -> Option<ToolCallItem> {
        if name.is_empty() {
            return None;
        }
        let tool_index = *self.tool_indices.get(name)?;
        Some(ToolCallItem {
            tool_index,
            name: name.to_owned(),
            parameters: python_json(&Value::Object(arguments.clone()), false),
        })
    }

    /// `_process_xml_to_json_streaming`.
    fn xml_to_json_streaming(&mut self, raw_increment: &str, func_name: &str) -> String {
        let mut out = String::new();
        for c in raw_increment.chars() {
            self.xml_tag_buffer.push(c);
            match self.stream_state {
                StreamState::Init | StreamState::Between => {
                    if self.xml_tag_buffer.ends_with("<arg_key>") {
                        self.stream_state = StreamState::InKey;
                        self.current_key.clear();
                        self.xml_tag_buffer.clear();
                        out.push_str(if self.is_first_param { "{" } else { ", " });
                        self.is_first_param = false;
                    }
                }
                StreamState::InKey => {
                    if let Some(key) = self.xml_tag_buffer.strip_suffix("</arg_key>") {
                        self.current_key = py_strip(key).to_owned();
                        self.xml_tag_buffer.clear();
                        self.stream_state = StreamState::WaitingValue;
                        out.push_str(&python_json(&Value::String(self.current_key.clone()), false));
                        out.push_str(": ");
                    }
                }
                StreamState::WaitingValue => {
                    if self.xml_tag_buffer.ends_with("<arg_value>") {
                        self.stream_state = StreamState::InValue;
                        self.current_value.clear();
                        self.xml_tag_buffer.clear();
                        self.value_started = false;
                        self.cached_value_type = Some(self.value_type(func_name, &self.current_key.clone()));
                    }
                }
                StreamState::InValue => self.stream_value_char(&mut out, func_name),
            }
        }
        out
    }

    fn stream_value_char(&mut self, out: &mut String, func_name: &str) {
        const CLOSE: &str = "</arg_value>";
        let value_type = self.cached_value_type.clone().unwrap_or_else(|| "string".into());
        if let Some(final_value) = self.xml_tag_buffer.strip_suffix(CLOSE) {
            let final_value = final_value.to_owned();
            self.current_value.push_str(&final_value);
            if matches!(value_type.as_str(), "auto" | "number" | "integer") {
                let key = self.current_key.clone();
                let parsed = self
                    .parse_argument_pairs(&[(key.clone(), self.current_value.clone())], func_name)
                    .remove(&key)
                    .unwrap_or(Value::Null);
                out.push_str(&python_json(&parsed, false));
            } else if self.value_started {
                if !final_value.is_empty() {
                    if value_type == "string" {
                        out.push_str(json_inner(&final_value).as_str());
                    } else {
                        out.push_str(&final_value);
                    }
                }
                if value_type == "string" {
                    out.push('"');
                }
            } else if value_type == "string" {
                out.push_str(&python_json(&Value::String(self.current_value.clone()), false));
            } else {
                out.push_str(&self.current_value);
            }
            self.xml_tag_buffer.clear();
            self.stream_state = StreamState::Between;
            self.current_value.clear();
            self.value_started = false;
            self.cached_value_type = None;
            return;
        }
        let potential_close =
            self.xml_tag_buffer.len() <= CLOSE.len() && CLOSE.starts_with(self.xml_tag_buffer.as_str());
        if potential_close {
            return;
        }
        let content = std::mem::take(&mut self.xml_tag_buffer);
        match value_type.as_str() {
            "auto" | "number" | "integer" => self.current_value.push_str(&content),
            "string" => {
                if !self.value_started {
                    out.push('"');
                    self.value_started = true;
                }
                if !content.is_empty() {
                    out.push_str(&json_inner(&content));
                    self.current_value.push_str(&content);
                }
            }
            _ => {
                if !content.is_empty() {
                    self.value_started = true;
                    out.push_str(&content);
                    self.current_value.push_str(&content);
                }
            }
        }
    }

    fn ensure_arrays(&mut self) {
        let id = self.current_tool_id.max(0) as usize;
        while self.prev_tool_call_arr.len() <= id {
            self.prev_tool_call_arr.push(None);
        }
        while self.streamed_args_for_tool.len() <= id {
            self.streamed_args_for_tool.push(String::new());
        }
    }

    fn push_args(&mut self, text: &str) {
        self.last_arguments.push_str(text);
        let id = self.current_tool_id as usize;
        self.streamed_args_for_tool[id].push_str(text);
    }

    /// `_send_tool_name_if_needed`.
    fn send_tool_name(&mut self, func_name: &str, has_arg_key: bool, is_tool_end: bool) -> Option<ToolCallItem> {
        if self.current_tool_name_sent || !(has_arg_key || is_tool_end) || func_name.is_empty() {
            return None;
        }
        self.current_tool_name_sent = true;
        self.streamed_raw_length = 0;
        self.reset_streaming_state();
        let id = self.current_tool_id as usize;
        self.prev_tool_call_arr[id] = Some((func_name.to_owned(), Map::new()));
        Some(ToolCallItem {
            tool_index: self.current_tool_id,
            name: func_name.to_owned(),
            parameters: String::new(),
        })
    }

    /// `_process_arguments_streaming`.
    fn stream_arguments(&mut self, func_name: &str, func_args_raw: &str) -> Option<ToolCallItem> {
        if self.buffer_arguments.is_none() {
            self.buffer_arguments = Some(self.needs_context(func_name));
        }
        if self.buffer_arguments == Some(true) || func_args_raw.len() <= self.streamed_raw_length {
            return None;
        }
        let increment = func_args_raw[self.streamed_raw_length..].to_owned();
        let json_increment = self.xml_to_json_streaming(&increment, func_name);
        self.streamed_raw_length = func_args_raw.len();
        if json_increment.is_empty() {
            return None;
        }
        self.push_args(&json_increment);
        Some(ToolCallItem {
            tool_index: self.current_tool_id,
            name: String::new(),
            parameters: json_increment,
        })
    }

    /// `_finalize_tool_call`.
    fn finalize(&mut self, func_name: &str, func_args_raw: &str, rest: String) -> Vec<ToolCallItem> {
        let mut calls = Vec::new();
        let mut delta = |this: &mut Self, text: String| {
            this.push_args(&text);
            this.sent_empty_object = true;
            calls.push(ToolCallItem {
                tool_index: this.current_tool_id,
                name: String::new(),
                parameters: text,
            });
        };
        if self.buffer_arguments == Some(true) {
            let arguments = self.parse_argument_pairs(&self.arg_pairs(func_args_raw), func_name);
            delta(self, python_json(&Value::Object(arguments), false));
        }
        if self.is_first_param && !self.sent_empty_object {
            delta(self, "{}".into());
        } else if !self.is_first_param && !self.sent_empty_object {
            delta(self, "}".into());
        }
        if !func_args_raw.is_empty() {
            let pairs = self.arg_pairs(func_args_raw);
            if !pairs.is_empty() {
                let arguments = self.parse_argument_pairs(&pairs, func_name);
                let id = self.current_tool_id as usize;
                match self.prev_tool_call_arr[id].as_mut() {
                    Some(entry) => entry.1 = arguments,
                    // Python sets "arguments" on the placeholder dict.
                    None => self.prev_tool_call_arr[id] = Some((String::new(), arguments)),
                }
            }
        }
        self.buffer = rest;
        self.tool_call_completed = true;
        self.current_tool_id += 1;
        self.last_arguments.clear();
        self.current_tool_name_sent = false;
        self.streamed_raw_length = 0;
        self.reset_streaming_state();
        calls
    }
}

/// `json.dumps(text, ensure_ascii=False)[1:-1]`.
fn json_inner(text: &str) -> String {
    let quoted = python_json(&Value::String(text.to_owned()), false);
    quoted[1..quoted.len() - 1].to_owned()
}

/// `_coerce_numeric_string`.
fn coerce_numeric_string(value: Value, arg_type: &str) -> Value {
    let Value::String(text) = &value else {
        return value;
    };
    match arg_type {
        "integer" => py_int(text).unwrap_or(value),
        "number" => {
            let converted = if text.contains('.') || text.to_lowercase().contains('e') {
                py_float(text)
            } else {
                py_int(text)
            };
            converted.unwrap_or(value)
        }
        _ => value,
    }
}

/// `parse_arguments`: `(value, is_valid_json)` after SGLang's fallback chain.
fn parse_arguments(json_value: &str, arg_type: &str) -> (Value, bool) {
    if let Some(value) = json_loads(json_value) {
        return (coerce_numeric_string(value, arg_type), true);
    }
    let wrapped = format!("{{\"tmp\": \"{json_value}\"}}");
    if let Some(Value::String(inner)) = json_loads(&wrapped).and_then(|mut w| w.get_mut("tmp").map(Value::take)) {
        if let Some(value) = json_loads(&inner) {
            return (coerce_numeric_string(value, arg_type), true);
        }
    }
    if arg_type == "string" {
        let chars: Vec<char> = json_value.chars().collect();
        if chars.len() >= 2 && chars[0] == chars[chars.len() - 1] && matches!(chars[0], '"' | '\'') {
            return (Value::String(chars[1..chars.len() - 1].iter().collect()), true);
        }
        return (Value::String(json_value.to_owned()), true);
    }
    if let Some(value) = literal_eval(json_value) {
        return (value, true);
    }
    (Value::String(json_value.to_owned()), true)
}

impl ToolDetector for Glm47Detector {
    fn has_tool_call(&self, text: &str) -> bool {
        text.contains(BOT)
    }

    fn detect_and_parse(&self, text: &str) -> Parsed {
        if !text.contains(BOT) {
            return (text.to_owned(), Vec::new());
        }
        let mut normal = String::new();
        let mut last_end = 0;
        let mut calls = Vec::new();
        for found in self.func_call_regex.find_iter(text) {
            normal.push_str(&text[last_end..found.start()]);
            last_end = found.end();
            let Some(detail) = self.func_detail_regex.captures(found.as_str()) else {
                continue;
            };
            let func_name = detail.get(1).map_or("", |m| m.as_str());
            let func_args = detail.get(2).map_or("", |m| m.as_str());
            let arguments = if func_args.is_empty() {
                Map::new()
            } else {
                self.parse_argument_pairs(&self.arg_pairs(func_args), func_name)
            };
            calls.extend(self.parse_base_json(func_name, &arguments));
        }
        normal.push_str(&text[last_end..]);
        (py_strip(&normal).to_owned(), calls)
    }

    fn parse_streaming_increment(&mut self, text: &str) -> Parsed {
        self.buffer.push_str(text);
        let mut current = self.buffer.clone();
        if !current.contains(BOT) {
            let chars: Vec<char> = current.chars().collect();
            let potential_start = (1..=chars.len().min(BOT.chars().count())).any(|i| {
                let tail: String = chars[chars.len() - i..].iter().collect();
                BOT.starts_with(&tail)
            });
            if potential_start {
                return Default::default();
            }
            self.buffer.clear();
            return (current.replace(EOT, ""), Vec::new());
        }
        let mut normal = String::new();
        let first = current.find(BOT).expect("contains the start token");
        if first > 0 {
            normal = current[..first].to_owned();
            current = current[first..].to_owned();
            self.buffer = current.clone();
        }
        let Some(partial) = self.partial_regex.captures(&current) else {
            return (normal, Vec::new());
        };
        let func_name = py_strip(partial.get(1).map_or("", |m| m.as_str())).to_owned();
        let func_args_raw = partial.get(2).map_or("", |m| py_strip(m.as_str())).to_owned();
        let is_tool_end = partial.get(3).is_some();
        let match_end = partial.get(0).expect("match").end();

        if self.current_tool_id == -1 {
            self.current_tool_id = 0;
            self.prev_tool_call_arr.clear();
            self.streamed_args_for_tool = vec![String::new()];
            self.streamed_raw_length = 0;
            self.current_tool_name_sent = false;
            self.reset_streaming_state();
        }
        self.ensure_arrays();
        let has_arg_key = current.contains("<arg_key");
        let mut calls = Vec::new();
        calls.extend(self.send_tool_name(&func_name, has_arg_key, is_tool_end));
        if self.current_tool_name_sent {
            calls.extend(self.stream_arguments(&func_name, &func_args_raw));
            if is_tool_end && !self.tool_call_completed {
                let rest = current[match_end..].to_owned();
                calls.extend(self.finalize(&func_name, &func_args_raw, rest));
            }
        }
        (normal, calls)
    }

    fn unstreamed_arguments(&self) -> Option<(i64, String)> {
        if self.prev_tool_call_arr.is_empty() || self.streamed_args_for_tool.is_empty() {
            return None;
        }
        let index = self.prev_tool_call_arr.len() - 1;
        let actual = self.streamed_args_for_tool.get(index)?;
        let expected = match &self.prev_tool_call_arr[index] {
            Some((_, arguments)) => python_json(&Value::Object(arguments.clone()), false),
            None => "{}".to_owned(),
        };
        let remaining = expected.strip_prefix(actual.as_str()).unwrap_or("");
        (!remaining.is_empty()).then(|| (index as i64, remaining.to_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tools() -> Vec<Value> {
        vec![json!({"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}
        }}})]
    }

    #[test]
    fn non_stream_parses_typed_arguments() {
        let detector = Glm47Detector::new(tools());
        let text = "Sure.<tool_call>get_weather<arg_key>city</arg_key><arg_value>\u{5317}\u{4eac}</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>";
        let (normal, calls) = detector.detect_and_parse(text);
        assert_eq!(normal, "Sure.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].parameters, "{\"city\": \"\u{5317}\u{4eac}\", \"days\": 3}");
    }

    #[test]
    fn stream_concatenates_to_the_same_arguments() {
        let mut detector = Glm47Detector::new(tools());
        let text = "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value><arg_key>days</arg_key><arg_value>2</arg_value></tool_call>";
        let mut args = String::new();
        let mut name = String::new();
        for c in text.chars() {
            let (_, calls) = detector.parse_streaming_increment(&c.to_string());
            for call in calls {
                name.push_str(&call.name);
                args.push_str(&call.parameters);
            }
        }
        assert_eq!(name, "get_weather");
        assert_eq!(args, r#"{"city": "Paris", "days": 2}"#);
    }
}
