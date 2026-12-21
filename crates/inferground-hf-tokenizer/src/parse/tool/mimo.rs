//! SGLang 0.5.23's `MiMoDetector` (`python/sglang/srt/function_call/mimo_detector.py`,
//! Apache-2.0), which `--tool-call-parser mimo` selects:
//!
//! ```text
//! <tool_call><function=NAME><parameter=KEY>VALUE</parameter>...</function></tool_call>
//! ```
//!
//! Each value is `html.unescape`d and typed by the parameter's schema `type`
//! (`_convert_param_value`, itself adapted from vLLM's qwen3coder parser);
//! values are not whitespace-stripped. Streaming holds a call until its
//! `</tool_call>` arrives and then emits it whole. The detector has no
//! structural tag.
//!
//! Where Python keeps a value JSON cannot hold here (integers beyond 64 bits,
//! non-finite floats, sets, bytes), the value stays the unescaped string; and
//! where SGLang's conversion raises (a parameter schema that is not an object,
//! or whose `type` is not a string), the call is dropped and its text kept, as
//! `serving_chat` does when the parser raises.

use regex::Regex;
use serde_json::{Map, Number, Value};

use super::pyliteral::{json_loads, literal_eval, py_float, py_int};
use super::{Parsed, ToolCallItem, ToolDetector};
use crate::py::{py_strip, python_json};
use crate::py_html::html_unescape;

const BOT: &str = "<tool_call>";
const EOT: &str = "</tool_call>";

pub(crate) struct MimoDetector {
    tools: Vec<Value>,
    tool_call: Regex,
    function: Regex,
    parameter: Regex,
    buffer: String,
    current_tool_id: i64,
}

/// SGLang raised while converting a call.
struct Raised;

/// A parsed call: the function name and its arguments.
type Call = (String, Map<String, Value>);

impl MimoDetector {
    pub(crate) fn new(tools: Vec<Value>) -> Self {
        Self {
            tools,
            tool_call: Regex::new(r"(?s)<tool_call>(.*?)</tool_call>").expect("regex"),
            function: Regex::new(r"(?s)<function=([^>]+)>(.*?)</function>").expect("regex"),
            parameter: Regex::new(r"(?s)<parameter=([^>]+)>(.*?)</parameter>").expect("regex"),
            buffer: String::new(),
            current_tool_id: -1,
        }
    }

    fn tool_index(&self, name: &str) -> Option<usize> {
        // `_get_tool_indices`: a later tool of the same name wins.
        self.tools.iter().rposition(|t| t["function"]["name"].as_str() == Some(name))
    }

    /// `_get_param_type`: the first tool of that name whose properties hold
    /// the parameter decides; otherwise "string".
    fn param_type(&self, func: &str, param: &str) -> Result<String, Raised> {
        for tool in &self.tools {
            if tool["function"]["name"].as_str() != Some(func) {
                continue;
            }
            let props = schema_properties(&tool["function"]["parameters"]);
            if let Some(schema) = props.get(param) {
                let Some(schema) = schema.as_object() else { return Err(Raised) };
                return match schema.get("type") {
                    None => Ok("string".into()),
                    Some(Value::String(t)) => Ok(t.clone()),
                    // A list: `in [...]` is false and `.startswith` raises.
                    Some(_) => Err(Raised),
                };
            }
        }
        Ok("string".into())
    }

    /// `_convert_param_value`.
    fn convert(&self, raw: &str, param: &str, func: &str) -> Result<Value, Raised> {
        let value = html_unescape(raw);
        if value.to_lowercase() == "null" {
            return Ok(Value::Null);
        }
        let t = self.param_type(func, param)?;
        let starts = |prefixes: &[&str]| prefixes.iter().any(|p| t.starts_with(p));
        if ["string", "str", "text", "varchar", "char", "enum"].contains(&t.as_str()) {
            return Ok(Value::String(value));
        }
        if starts(&["int", "integer", "uint", "long", "short", "unsigned"]) {
            return Ok(py_int(&value).unwrap_or(Value::String(value)));
        }
        if starts(&["num", "float"]) {
            // `float(v)`, then `int(f)` when it has no fraction.
            return Ok(match py_float(&value).and_then(|n| n.as_f64()) {
                Some(f) if f.fract() == 0.0 && f.abs() < 9.2e18 => Value::Number(Number::from(f as i64)),
                Some(f) if f.fract() == 0.0 => Value::String(value),
                Some(f) => Number::from_f64(f).map_or(Value::String(value), Value::Number),
                None => Value::String(value),
            });
        }
        if ["boolean", "bool", "binary"].contains(&t.as_str()) {
            return Ok(Value::Bool(value.to_lowercase() == "true"));
        }
        if ["object", "array", "arr"].contains(&t.as_str()) || starts(&["dict", "list"]) {
            if let Some(parsed) = json_loads(&value) {
                return Ok(parsed);
            }
        }
        Ok(literal_eval(&value).unwrap_or(Value::String(value)))
    }

    /// `_parse_tool_call`: `None` when the body holds no complete function.
    fn parse_call(&self, body: &str) -> Result<Option<Call>, Raised> {
        let Some(m) = self.function.captures(body) else { return Ok(None) };
        let func = py_strip(&m[1]).to_owned();
        let mut params = Map::new();
        for p in self.parameter.captures_iter(&m[2]) {
            let name = py_strip(&p[1]).to_owned();
            let value = self.convert(&p[2], &name, &func)?;
            params.insert(name, value);
        }
        Ok(Some((func, params)))
    }

    fn parse(&self, text: &str) -> Result<Parsed, Raised> {
        let Some(idx) = text.find(BOT) else { return Ok((text.to_owned(), Vec::new())) };
        let mut normal = text[..idx].to_owned();
        let mut calls = Vec::new();
        let mut last_end = idx;
        for m in self.tool_call.captures_iter(text) {
            let whole = m.get(0).expect("match");
            if let Some((name, params)) = self.parse_call(&m[1])? {
                match self.tool_index(&name) {
                    None => {
                        // Unknown function: the block stays text.
                        normal.push_str(&text[last_end..whole.end()]);
                    }
                    Some(index) => calls.push(ToolCallItem {
                        tool_index: index as i64,
                        name,
                        parameters: python_json(&Value::Object(params), false),
                    }),
                }
            }
            last_end = whole.end();
        }
        Ok((normal, calls))
    }
}

/// `get_schema_properties`: the top-level properties, or the merged ones of
/// the `anyOf` / `oneOf` / `allOf` branches when there are none.
fn schema_properties(schema: &Value) -> Map<String, Value> {
    let Some(schema) = schema.as_object() else { return Map::new() };
    if let Some(Value::Object(props)) = schema.get("properties") {
        return props.clone();
    }
    let mut merged = Map::new();
    for keyword in ["anyOf", "oneOf", "allOf"] {
        if let Some(Value::Array(branches)) = schema.get(keyword) {
            for branch in branches {
                for (k, v) in schema_properties(branch) {
                    merged.entry(k).or_insert(v);
                }
            }
        }
    }
    merged
}

impl ToolDetector for MimoDetector {
    fn has_tool_call(&self, text: &str) -> bool {
        text.contains(BOT)
    }

    fn detect_and_parse(&self, text: &str) -> Parsed {
        // `serving_chat` keeps the text when the parser raises.
        self.parse(text).unwrap_or_else(|Raised| (text.to_owned(), Vec::new()))
    }

    fn parse_streaming_increment(&mut self, text: &str) -> Parsed {
        self.buffer.push_str(text);
        let current = std::mem::take(&mut self.buffer);
        let Some(start) = current.find(BOT) else {
            if self.current_tool_id > 0 {
                // Calls were seen: hold the text.
                self.buffer = current;
                return Default::default();
            }
            return (current, Vec::new());
        };
        let Some(end) = current[start..].find(EOT).map(|e| start + e) else {
            self.buffer = current[start..].to_owned();
            return (current[..start].to_owned(), Vec::new());
        };
        let block_end = end + EOT.len();
        let (normal, mut calls) = match self.parse(&current[..block_end]) {
            Ok(parsed) => parsed,
            Err(Raised) => {
                // The exception ends the stream's tool parsing in SGLang; the
                // buffer stays as it was.
                self.buffer = current;
                return Default::default();
            }
        };
        if let Some(call) = calls.first_mut() {
            if self.current_tool_id == -1 {
                self.current_tool_id = 0;
            }
            call.tool_index = self.current_tool_id;
            self.current_tool_id += 1;
        }
        self.buffer = current[block_end..].to_owned();
        (normal, calls)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tools() -> Vec<Value> {
        vec![json!({"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {
            "s": {"type": "string"}, "n": {"type": "integer"}, "x": {"type": "number"},
            "b": {"type": "boolean"}, "o": {"type": "object"}, "u": {"type": ["string", "null"]}
        }}}})]
    }

    #[test]
    fn typed_values_and_unescape() {
        let d = MimoDetector::new(tools());
        let (normal, calls) = d.detect_and_parse(
            "hi <tool_call><function=f><parameter=s> a &amp; b </parameter><parameter=n>7</parameter>\
             <parameter=x>2.0</parameter><parameter=b>True</parameter><parameter=o>{\"k\": [1]}</parameter>\
             </function></tool_call>",
        );
        assert_eq!(normal, "hi ");
        assert_eq!(calls[0].parameters, r#"{"s": " a & b ", "n": 7, "x": 2, "b": true, "o": {"k": [1]}}"#);
    }

    #[test]
    fn a_type_list_raises_and_keeps_the_text() {
        let d = MimoDetector::new(tools());
        let text = "<tool_call><function=f><parameter=u>v</parameter></function></tool_call>";
        assert_eq!(d.detect_and_parse(text), (text.to_owned(), Vec::new()));
    }

    #[test]
    fn streaming_holds_a_call_until_it_closes() {
        let mut d = MimoDetector::new(tools());
        assert_eq!(d.parse_streaming_increment("a<tool_call><function=f>"), ("a".into(), vec![]));
        let (normal, calls) = d.parse_streaming_increment("</function></tool_call>b");
        assert_eq!((normal.as_str(), calls.len(), calls[0].tool_index), ("", 1, 0));
        assert_eq!(d.parse_streaming_increment("c"), (String::new(), vec![]));
    }
}
