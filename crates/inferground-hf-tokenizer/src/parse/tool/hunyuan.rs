//! Hy4 tool calls (`hunyuan`): SGLang's `HunyuanDetector`
//! (`python/sglang/srt/function_call/hunyuan_detector.py`, sgl-project/sglang
//! commit 74c6c8e, Apache-2.0), the parser `--tool-call-parser auto` resolves
//! to on Hy4, ported to Rust for its Hy4 dialect.
//!
//! Format: `<tool_calls:S><tool_call:S>NAME<arg_key:S>K</arg_key:S><arg_value:S>V</arg_value:S>...</tool_call:S></tool_calls:S>`
//! with the checkpoint's token suffix `S` (`:opensource`) and no `<tool_sep>`
//! (Hy4 dropped it from its vocabulary, so the Hy3 separator is only ever the
//! bare literal SGLang falls back to). Names are emitted once their boundary
//! is seen; argument JSON streams as closed pairs are parsed, pure-string
//! values character by character, and the closing `}` waits for the call end.
//! Lengths of streamed JSON count code points, as Python does.

use std::collections::{HashMap, HashSet};

use regex::Regex;
use serde_json::{Map, Value};

use super::pyliteral::{json_loads, py_float, py_int};
use super::{Parsed, ToolCallItem, ToolDetector};
use crate::py::{py_strip, python_json};

/// The Hy4 tool tokens for one token suffix (`resolve_hunyuan_tokens`).
struct Tokens {
    bot: String,
    eot: String,
    call_start: String,
    call_end: String,
    /// `<tool_sep>`: absent from the Hy4 vocabulary, so the bare literal.
    sep: String,
    key_start: String,
    key_end: String,
    value_start: String,
    value_end: String,
}

impl Tokens {
    fn new(suffix: &str) -> Self {
        let open = |name: &str| format!("<{name}{suffix}>");
        let close = |name: &str| format!("</{name}{suffix}>");
        Self {
            bot: open("tool_calls"),
            eot: close("tool_calls"),
            call_start: open("tool_call"),
            call_end: close("tool_call"),
            sep: "<tool_sep>".to_owned(),
            key_start: open("arg_key"),
            key_end: close("arg_key"),
            value_start: open("arg_value"),
            value_end: close("arg_value"),
        }
    }
}

/// Python's `re` `\s`, which also matches U+001C..U+001F.
const S: &str = r"[\s\x1c-\x1f]";

pub(super) struct HunyuanDetector {
    t: Tokens,
    tools: Vec<Value>,
    tool_indices: HashMap<String, i64>,
    func_args_regex: Regex,
    buffer: String,
    in_tool_calls: bool,
    bare_tool_call: bool,
    streaming_tool_name: Option<String>,
    completed_args: Map<String, Value>,
    completed_arg_pairs: Vec<(String, Value)>,
    /// Code points of the current call's argument JSON already sent.
    streamed_json_len: usize,
    current_tool_id: i64,
    streamed_args_for_tool: Vec<String>,
    /// `prev_tool_call_arr`: `None` is Python's placeholder `{}`.
    prev_tool_call_arr: Vec<Option<(String, Map<String, Value>)>>,
}

impl HunyuanDetector {
    pub(super) fn new(tools: Vec<Value>, suffix: &str) -> Self {
        let t = Tokens::new(suffix);
        // `_get_tool_indices`: a later duplicate name wins.
        let tool_indices = tools
            .iter()
            .enumerate()
            .filter_map(|(i, tool)| {
                let name = tool["function"]["name"].as_str()?;
                (!name.is_empty()).then(|| (name.to_owned(), i as i64))
            })
            .collect();
        let e = regex::escape;
        let func_args_regex = Regex::new(&format!(
            "(?s){}(.*?){}{S}*{}(.*?){}",
            e(&t.key_start),
            e(&t.key_end),
            e(&t.value_start),
            e(&t.value_end)
        ))
        .expect("valid Hy4 argument regex");
        Self {
            t,
            tools,
            tool_indices,
            func_args_regex,
            buffer: String::new(),
            in_tool_calls: false,
            bare_tool_call: false,
            streaming_tool_name: None,
            completed_args: Map::new(),
            completed_arg_pairs: Vec::new(),
            streamed_json_len: 0,
            current_tool_id: -1,
            streamed_args_for_tool: Vec::new(),
            prev_tool_call_arr: Vec::new(),
        }
    }

    /// `tool_call_regex.findall`: `<tool_call>(.*?)(?:<tool_sep>|(?=<arg_key>|</tool_call>))(.*?)</tool_call>`.
    fn tool_calls<'a>(&self, text: &'a str) -> Vec<(&'a str, &'a str)> {
        let t = &self.t;
        let mut out = Vec::new();
        let mut from = 0;
        while let Some(found) = text[from..].find(&t.call_start) {
            let start = from + found;
            let name_start = start + t.call_start.len();
            // The lazy name ends at the earliest boundary; a separator is consumed.
            let boundary = [&t.sep, &t.key_start, &t.call_end]
                .iter()
                .filter_map(|token| text[name_start..].find(token.as_str()).map(|pos| (name_start + pos, *token)))
                .min_by_key(|(pos, _)| *pos);
            let Some((at, token)) = boundary else { break };
            let args_start = if token == &t.sep { at + t.sep.len() } else { at };
            let Some(end) = text[args_start..].find(&t.call_end) else {
                from = start + t.call_start.len();
                continue;
            };
            let args_end = args_start + end;
            out.push((&text[name_start..at], &text[args_start..args_end]));
            from = args_end + t.call_end.len();
        }
        out
    }

    fn arg_pairs<'a>(&self, text: &'a str) -> Vec<(usize, &'a str, &'a str)> {
        self.func_args_regex
            .captures_iter(text)
            .map(|c| {
                (
                    c.get(0).expect("match").end(),
                    c.get(1).map_or("", |m| m.as_str()),
                    c.get(2).map_or("", |m| m.as_str()),
                )
            })
            .collect()
    }

    fn reset_streaming_tool_state(&mut self) {
        self.streaming_tool_name = None;
        self.completed_args = Map::new();
        self.completed_arg_pairs.clear();
        self.streamed_json_len = 0;
    }

    fn continue_streaming(&mut self, mut leading_normal: String) -> Parsed {
        let mut calls = Vec::new();
        loop {
            if self.streaming_tool_name.is_none() {
                // Phase 1: wait for <tool_call>NAME and its boundary.
                let tc_start = self.buffer.find(&self.t.call_start);
                if self.bare_tool_call {
                    let outer = self.buffer.find(&self.t.bot);
                    let eot = self.buffer.find(&self.t.eot);
                    if let Some(eot_pos) = eot {
                        if outer.is_none_or(|o| eot_pos < o) && tc_start.is_none_or(|c| eot_pos < c) {
                            let trailing = self.buffer[eot_pos + self.t.eot.len()..].to_owned();
                            let next = [trailing.find(&self.t.bot), trailing.find(&self.t.call_start)]
                                .into_iter()
                                .flatten()
                                .min();
                            if let Some(next_pos) = next {
                                leading_normal.push_str(&trailing[..next_pos]);
                                let next_is_outer = trailing[next_pos..].starts_with(&self.t.bot);
                                let skip = if next_is_outer { self.t.bot.len() } else { 0 };
                                self.buffer = trailing[next_pos + skip..].to_owned();
                                self.in_tool_calls = true;
                                self.bare_tool_call = !next_is_outer;
                                continue;
                            }
                            let partial = partial_suffix(&trailing, &self.t.bot)
                                .max(partial_suffix(&trailing, &self.t.call_start));
                            let safe_end = trailing.len() - partial;
                            leading_normal.push_str(&trailing[..safe_end]);
                            self.buffer = trailing[safe_end..].to_owned();
                            self.in_tool_calls = false;
                            self.bare_tool_call = false;
                            break;
                        }
                    }
                    if let Some(outer_pos) = outer {
                        if tc_start.is_none_or(|c| outer_pos < c) {
                            leading_normal.push_str(&self.buffer[..outer_pos]);
                            self.buffer = self.buffer[outer_pos + self.t.bot.len()..].to_owned();
                            self.bare_tool_call = false;
                            continue;
                        }
                    }
                }
                let Some(tc_start) = tc_start else {
                    if self.bare_tool_call {
                        let partial = partial_suffix(&self.buffer, &self.t.bot)
                            .max(partial_suffix(&self.buffer, &self.t.eot))
                            .max(partial_suffix(&self.buffer, &self.t.call_start));
                        let safe_end = self.buffer.len() - partial;
                        leading_normal.push_str(&self.buffer[..safe_end]);
                        self.buffer = self.buffer[safe_end..].to_owned();
                        break;
                    }
                    if let Some(eot_pos) = self.buffer.find(&self.t.eot) {
                        self.buffer = self.buffer[eot_pos + self.t.eot.len()..].to_owned();
                        self.in_tool_calls = false;
                    }
                    break;
                };
                let name_start = tc_start + self.t.call_start.len();
                let boundary = [&self.t.sep, &self.t.key_start, &self.t.call_end]
                    .iter()
                    .filter_map(|token| {
                        self.buffer[name_start..].find(token.as_str()).map(|pos| (name_start + pos, (*token).clone()))
                    })
                    .min_by_key(|(pos, _)| *pos);
                let Some((mut boundary_pos, boundary_token)) = boundary else {
                    self.buffer = self.buffer[tc_start..].to_owned();
                    break;
                };
                let tool_name = py_strip(&self.buffer[name_start..boundary_pos]).to_owned();
                self.streaming_tool_name = Some(tool_name.clone());
                self.current_tool_id += 1;
                while self.streamed_args_for_tool.len() as i64 <= self.current_tool_id {
                    self.streamed_args_for_tool.push(String::new());
                }
                calls.push(ToolCallItem { tool_index: self.current_tool_id, name: tool_name, parameters: String::new() });
                if boundary_token == self.t.sep {
                    boundary_pos += boundary_token.len();
                }
                self.buffer = self.buffer[boundary_pos..].to_owned();
            }
            // Phase 2: stream the argument JSON of the open call.
            let before = self.streaming_tool_name.clone();
            calls.extend(self.stream_args());
            if self.streaming_tool_name.is_some() || self.streaming_tool_name == before {
                break;
            }
        }
        (leading_normal, calls)
    }

    fn stream_args(&mut self) -> Vec<ToolCallItem> {
        let name = self.streaming_tool_name.clone().unwrap_or_default();
        let end_idx = self.buffer.find(&self.t.call_end);
        let is_complete = end_idx.is_some();
        let args_text = match end_idx {
            Some(end) => self.buffer[..end].to_owned(),
            None => self.buffer.clone(),
        };
        // 1. Absorb closed pairs, including duplicates.
        let pairs = self.arg_pairs(&args_text);
        for &(_, key, value) in &pairs[self.completed_arg_pairs.len().min(pairs.len())..] {
            let key = py_strip(key).to_owned();
            let parsed = parse_value(value, &name, &key, &self.tools);
            self.completed_arg_pairs.push((key.clone(), parsed.clone()));
            self.completed_args.insert(key, parsed);
        }
        let last_closed_end = pairs.last().map_or(0, |p| p.0);
        // 2. A partial (unclosed) pair at the tail.
        let tail = &args_text[last_closed_end..];
        let mut partial: Option<(String, String)> = None;
        if let Some(ak_start) = tail.find(&self.t.key_start) {
            let key_from = ak_start + self.t.key_start.len();
            if let Some(ak_end) = tail[key_from..].find(&self.t.key_end).map(|p| key_from + p) {
                let partial_key = py_strip(&tail[key_from..ak_end]).to_owned();
                if let Some(av_start) = tail[ak_end..].find(&self.t.value_start).map(|p| ak_end + p) {
                    if is_only_string_type(&name, &partial_key, &self.tools) {
                        partial = Some((partial_key, tail[av_start + self.t.value_start.len()..].to_owned()));
                    }
                }
            }
        }
        // No lone "{" before any argument content is knowable.
        if !is_complete && self.completed_args.is_empty() && partial.is_none() {
            return Vec::new();
        }
        // 3. The JSON snapshot.
        let mut parts: Vec<String> = self
            .completed_arg_pairs
            .iter()
            .map(|(k, v)| format!("{}: {}", json_str(k), python_json(v, false)))
            .collect();
        let mut safe_value = String::new();
        if let Some((key, value)) = &partial {
            // Hold back a suffix that can become either closer.
            let hold = partial_suffix(value, &self.t.value_end).max(partial_suffix(value, &self.t.call_end));
            safe_value = value[..value.len() - hold].to_owned();
            let escaped = safe_value
                .replace('\\', "\\\\")
                .replace('"', "\\\"")
                .replace('\n', "\\n")
                .replace('\r', "\\r")
                .replace('\t', "\\t");
            parts.push(format!("{}: \"{escaped}", json_str(key)));
        }
        let snapshot = format!("{{{}}}", parts.join(", "));
        let mut diff = None;
        if is_complete {
            if let Some((key, _)) = partial {
                let value = Value::String(safe_value);
                self.completed_arg_pairs.push((key.clone(), value.clone()));
                self.completed_args.insert(key, value);
            }
            let final_json = format!(
                "{{{}}}",
                self.completed_arg_pairs
                    .iter()
                    .map(|(k, v)| format!("{}: {}", json_str(k), python_json(v, false)))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            let final_len = final_json.chars().count();
            if self.streamed_json_len < final_len {
                diff = Some(final_json.chars().skip(self.streamed_json_len).collect::<String>());
            }
            self.streamed_json_len = final_len;
            while self.prev_tool_call_arr.len() as i64 <= self.current_tool_id {
                self.prev_tool_call_arr.push(None);
            }
            self.prev_tool_call_arr[self.current_tool_id as usize] = Some((name, self.completed_args.clone()));
            let end = self.buffer.find(&self.t.call_end).expect("complete call");
            self.buffer = self.buffer[end + self.t.call_end.len()..].to_owned();
            self.reset_streaming_tool_state();
        } else {
            // Withhold the trailing "}" while the call is open.
            let end = snapshot.chars().count() - 1;
            if end > self.streamed_json_len {
                diff = Some(snapshot.chars().skip(self.streamed_json_len).take(end - self.streamed_json_len).collect());
                self.streamed_json_len = end;
            }
        }
        match diff.filter(|d: &String| !d.is_empty()) {
            Some(diff) => {
                self.streamed_args_for_tool[self.current_tool_id as usize].push_str(&diff);
                vec![ToolCallItem { tool_index: self.current_tool_id, name: String::new(), parameters: diff }]
            }
            None => Vec::new(),
        }
    }
}

impl ToolDetector for HunyuanDetector {
    fn has_tool_call(&self, text: &str) -> bool {
        text.contains(&self.t.bot) || text.contains(&self.t.call_start)
    }

    fn detect_and_parse(&self, text: &str) -> Parsed {
        let idx = [text.find(&self.t.bot), text.find(&self.t.call_start)].into_iter().flatten().min();
        let Some(idx) = idx else {
            return (text.to_owned(), Vec::new());
        };
        let normal = if idx > 0 { py_strip(&text[..idx]).to_owned() } else { String::new() };
        let mut calls = Vec::new();
        for (name, args) in self.tool_calls(text) {
            let name = py_strip(name);
            let Some(&index) = self.tool_indices.get(name) else { continue };
            let mut arguments = Map::new();
            for (_, key, value) in self.arg_pairs(args) {
                let key = py_strip(key);
                arguments.insert(key.to_owned(), parse_value(value, name, key, &self.tools));
            }
            calls.push(ToolCallItem {
                tool_index: index,
                name: name.to_owned(),
                parameters: python_json(&Value::Object(arguments), false),
            });
        }
        (normal, calls)
    }

    fn parse_streaming_increment(&mut self, text: &str) -> Parsed {
        if self.in_tool_calls {
            self.buffer.push_str(text);
            return self.continue_streaming(String::new());
        }
        let combined = format!("{}{text}", self.buffer);
        let candidates = [(combined.find(&self.t.bot), false), (combined.find(&self.t.call_start), true)];
        if let Some((pos, bare)) =
            candidates.iter().filter_map(|(pos, bare)| pos.map(|p| (p, *bare))).min_by_key(|(p, _)| *p)
        {
            self.bare_tool_call = bare;
            let normal = combined[..pos].to_owned();
            self.buffer = if bare { combined[pos..].to_owned() } else { combined[pos + self.t.bot.len()..].to_owned() };
            self.in_tool_calls = true;
            return self.continue_streaming(normal);
        }
        let partial = partial_suffix(&combined, &self.t.bot).max(partial_suffix(&combined, &self.t.call_start));
        if partial > 0 {
            self.buffer = combined[combined.len() - partial..].to_owned();
            return (combined[..combined.len() - partial].to_owned(), Vec::new());
        }
        self.buffer.clear();
        (combined, Vec::new())
    }

    fn finish(&mut self) -> Parsed {
        let (mut normal, calls) = self.continue_streaming(String::new());
        if !self.buffer.is_empty() && self.streaming_tool_name.is_none() {
            normal.push_str(&std::mem::take(&mut self.buffer));
            self.in_tool_calls = false;
            self.bare_tool_call = false;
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

/// `_ends_with_partial_token`, in bytes: the longest proper prefix of `token`
/// (counted in code points, shorter than the token) that `buffer` ends with.
fn partial_suffix(buffer: &str, token: &str) -> usize {
    let token_chars = token.chars().count();
    let starts: Vec<usize> = buffer.char_indices().map(|(i, _)| i).collect();
    for i in 1..(starts.len() + 1).min(token_chars) {
        let from = starts[starts.len() - i];
        if token.starts_with(&buffer[from..]) {
            return buffer.len() - from;
        }
    }
    0
}

/// `json.dumps(s, ensure_ascii=False)` of a string.
fn json_str(s: &str) -> String {
    python_json(&Value::String(s.to_owned()), false)
}

/// `_TYPE_ALIASES`, then the integer and number prefixes.
fn normalize_type(raw: &Value) -> String {
    let Some(raw) = raw.as_str() else {
        // A non-string `type` never names one of the handled types.
        return format!("{raw}");
    };
    let alias = match raw {
        "str" | "text" | "varchar" | "char" | "enum" => Some("string"),
        "bool" | "binary" => Some("boolean"),
        "int" => Some("integer"),
        "float" | "double" => Some("number"),
        "list" => Some("array"),
        "dict" | "map" => Some("object"),
        _ => None,
    };
    if let Some(alias) = alias {
        return alias.to_owned();
    }
    let lower = raw.to_lowercase();
    if ["int", "uint", "long", "short", "unsigned"].iter().any(|p| lower.starts_with(p)) {
        return "integer".to_owned();
    }
    if ["num", "float"].iter().any(|p| lower.starts_with(p)) {
        return "number".to_owned();
    }
    raw.to_owned()
}

/// `get_schema_properties`: top-level properties, else merged from the
/// `anyOf` / `oneOf` / `allOf` branches (the first definition wins).
fn schema_properties(schema: &Value) -> Map<String, Value> {
    let Some(fields) = schema.as_object() else { return Map::new() };
    if let Some(Value::Object(properties)) = fields.get("properties") {
        return properties.clone();
    }
    let mut merged = Map::new();
    for keyword in ["anyOf", "oneOf", "allOf"] {
        if let Some(Value::Array(branches)) = fields.get(keyword) {
            for branch in branches {
                for (key, value) in schema_properties(branch) {
                    merged.entry(key).or_insert(value);
                }
            }
        }
    }
    merged
}

const SCHEMA_TYPE_KEYS: [&str; 3] = ["type", "anyOf", "oneOf"];
const MAX_REF_HOPS: usize = 3;
const MAX_ANCHOR_DEPTH: usize = 8;

/// Python truthiness of a JSON value.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn is_ref_type(schema: &Value) -> bool {
    schema.get("$ref").is_some_and(Value::is_string)
        && !SCHEMA_TYPE_KEYS.iter().any(|key| schema.get(*key).is_some_and(truthy))
}

fn resolve_json_pointer<'a>(root: &'a Value, pointer: &str) -> Option<&'a Value> {
    if pointer.is_empty() {
        return Some(root);
    }
    let rest = pointer.strip_prefix('/')?;
    let mut target = root;
    for raw in rest.split('/') {
        let token = percent_decode(raw).replace("~1", "/").replace("~0", "~");
        target = match target {
            Value::Object(fields) => fields.get(&token)?,
            Value::Array(items) => {
                if !token.bytes().all(|b| b.is_ascii_digit()) || token.is_empty() {
                    return None;
                }
                items.get(token.parse::<usize>().ok()?)?
            }
            _ => return None,
        };
    }
    Some(target)
}

/// `urllib.parse.unquote` for the `%XX` escapes.
fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 3 <= bytes.len() && bytes[i + 1].is_ascii_hexdigit() && bytes[i + 2].is_ascii_hexdigit() {
            let hex = |b: u8| (b as char).to_digit(16).expect("hex digit") as u8;
            out.push(hex(bytes[i + 1]) * 16 + hex(bytes[i + 2]));
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn find_schema_anchor<'a>(root: &'a Value, anchor: &str) -> Option<&'a Value> {
    let mut stack = vec![(root, 0usize)];
    let mut visited = HashSet::new();
    while let Some((node, depth)) = stack.pop() {
        if depth > MAX_ANCHOR_DEPTH || !visited.insert(node as *const Value) {
            continue;
        }
        let children: Vec<&Value> = match node {
            Value::Object(fields) => {
                if fields.get("$anchor").and_then(Value::as_str) == Some(anchor) {
                    return Some(node);
                }
                fields.values().collect()
            }
            Value::Array(items) => items.iter().collect(),
            _ => continue,
        };
        stack.extend(children.into_iter().map(|child| (child, depth + 1)));
    }
    None
}

fn resolve_local_schema_ref<'a>(root: &'a Value, reference: &str) -> Option<&'a Value> {
    let (base, fragment) = reference.split_once('#')?;
    // Never fetch an external document.
    if !base.is_empty() {
        return None;
    }
    let target = if fragment.is_empty() || fragment.starts_with('/') {
        resolve_json_pointer(root, fragment)
    } else {
        find_schema_anchor(root, &percent_decode(fragment))
    };
    target.filter(|t| t.is_object())
}

fn resolve_ref_type(schema: &Value, root: &Value, seen: &[String], hops: usize) -> Map<String, Value> {
    let Some(reference) = schema.get("$ref").and_then(Value::as_str) else { return Map::new() };
    if seen.iter().any(|s| s == reference) || hops >= MAX_REF_HOPS {
        return Map::new();
    }
    let Some(target) = resolve_local_schema_ref(root, reference) else { return Map::new() };
    let mut seen = seen.to_vec();
    seen.push(reference.to_owned());
    let type_schema: Map<String, Value> = SCHEMA_TYPE_KEYS
        .iter()
        .filter_map(|key| target.get(*key).filter(|v| truthy(v)).map(|v| ((*key).to_owned(), v.clone())))
        .collect();
    if !type_schema.is_empty() {
        let as_value = Value::Object(type_schema.clone());
        return resolve_union_ref_types(&as_value, root, &seen, hops + 1)
            .and_then(|v| v.as_object().cloned())
            .unwrap_or(type_schema);
    }
    if is_ref_type(target) {
        return resolve_ref_type(target, root, &seen, hops + 1);
    }
    Map::new()
}

fn resolve_union_ref_types(schema: &Value, root: &Value, seen: &[String], hops: usize) -> Option<Value> {
    if hops >= MAX_REF_HOPS {
        return None;
    }
    let mut resolved: Option<Value> = None;
    for key in ["anyOf", "oneOf"] {
        let Some(Value::Array(branches)) = schema.get(key) else { continue };
        for (index, branch) in branches.iter().enumerate() {
            let replacement = if is_ref_type(branch) {
                let r = resolve_ref_type(branch, root, seen, hops);
                (!r.is_empty()).then_some(Value::Object(r))
            } else if branch.is_object() && (branch.get("anyOf").is_some() || branch.get("oneOf").is_some()) {
                resolve_union_ref_types(branch, root, seen, hops + 1).filter(truthy)
            } else {
                continue;
            };
            if let Some(replacement) = replacement {
                let out = resolved.get_or_insert_with(|| schema.clone());
                out[key][index] = replacement;
            }
        }
    }
    resolved
}

/// `_get_arg_schema`: the first tool of that name decides.
fn arg_schema(function_name: &str, key: &str, tools: &[Value]) -> Value {
    for tool in tools {
        if tool["function"]["name"].as_str() != Some(function_name) {
            continue;
        }
        let parameters = &tool["function"]["parameters"];
        if !parameters.is_object() {
            return Value::Object(Map::new());
        }
        let schema = schema_properties(parameters).get(key).cloned().unwrap_or_else(|| Value::Object(Map::new()));
        if !schema.is_object() {
            return Value::Object(Map::new());
        }
        if is_ref_type(&schema) {
            let resolved = resolve_ref_type(&schema, parameters, &[], 0);
            return if resolved.is_empty() { schema } else { Value::Object(resolved) };
        }
        return resolve_union_ref_types(&schema, parameters, &[], 0).filter(truthy).unwrap_or(schema);
    }
    Value::Object(Map::new())
}

/// `_get_schema_options`: a type list, a single `type`, then `anyOf`, then
/// `oneOf`; a string otherwise.
fn schema_options(schema: &Value) -> Vec<Value> {
    if let Some(Value::Array(types)) = schema.get("type") {
        return types.iter().map(|t| serde_json::json!({"type": t})).collect();
    }
    if schema.get("type").is_some() {
        return vec![schema.clone()];
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(branches) = schema.get(key) {
            return branches.as_array().into_iter().flatten().flat_map(schema_options).collect();
        }
    }
    vec![serde_json::json!({"type": "string"})]
}

fn option_type(option: &Value) -> String {
    normalize_type(option.get("type").unwrap_or(&Value::String("string".into())))
}

fn types_of(schema: &Value) -> HashSet<String> {
    schema_options(schema).iter().map(option_type).filter(|t| t != "null").collect()
}

fn allows_null(schema: &Value) -> bool {
    schema_options(schema).iter().any(|o| option_type(o) == "null")
}

/// `_is_only_string_type`: partial values stream only for non-nullable pure strings.
fn is_only_string_type(function_name: &str, key: &str, tools: &[Value]) -> bool {
    let schema = arg_schema(function_name, key, tools);
    let types = types_of(&schema);
    types.len() == 1 && types.contains("string") && !allows_null(&schema)
}

/// `_parse_value`: null, bool, int, number, JSON, then string.
fn parse_value(value: &str, function_name: &str, key: &str, tools: &[Value]) -> Value {
    let schema = arg_schema(function_name, key, tools);
    let types = types_of(&schema);
    if value == "null" && allows_null(&schema) {
        return Value::Null;
    }
    if types.contains("boolean") {
        match value.to_lowercase().as_str() {
            "true" => return Value::Bool(true),
            "false" => return Value::Bool(false),
            _ => {}
        }
    }
    if types.contains("integer") {
        if let Some(v) = py_int(value) {
            return v;
        }
    }
    if types.contains("number") {
        let parsed = if value.contains(['.', 'e', 'E']) { py_float(value) } else { py_int(value) };
        if let Some(v) = parsed {
            return v;
        }
    }
    if types.iter().any(|t| !matches!(t.as_str(), "string" | "boolean" | "integer" | "number")) {
        if let Some(v) = json_loads(value) {
            return v;
        }
    }
    if types.contains("string") {
        return Value::String(value.to_owned());
    }
    json_loads(value).unwrap_or_else(|| Value::String(value.to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const SUFFIX: &str = ":opensource";

    fn tools() -> Vec<Value> {
        vec![
            json!({"type": "function", "function": {"name": "get_weather", "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "date": {"type": "string"}, "days": {"type": "integer"}}
            }}}),
            json!({"type": "function", "function": {"name": "get_current_date", "parameters": {"type": "object", "properties": {}}}}),
        ]
    }

    fn hy(text: &str) -> String {
        text.replace("<tool_calls>", "<tool_calls:opensource>")
            .replace("</tool_calls>", "</tool_calls:opensource>")
            .replace("<tool_call>", "<tool_call:opensource>")
            .replace("</tool_call>", "</tool_call:opensource>")
            .replace("<arg_key>", "<arg_key:opensource>")
            .replace("</arg_key>", "</arg_key:opensource>")
            .replace("<arg_value>", "<arg_value:opensource>")
            .replace("</arg_value>", "</arg_value:opensource>")
    }

    /// vLLM 5790aa8 `hy_v4_parse_complete_extracts_compact_calls_with_and_without_arguments`.
    #[test]
    fn compact_calls_with_and_without_arguments() {
        let detector = HunyuanDetector::new(tools(), SUFFIX);
        let text = hy("<tool_calls><tool_call>get_weather<arg_key>city</arg_key><arg_value>Beijing</arg_value><arg_key>date</arg_key><arg_value>2026-03-30</arg_value></tool_call><tool_call>get_current_date</tool_call></tool_calls>");
        let (normal, calls) = detector.detect_and_parse(&text);
        assert_eq!(normal, "");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].parameters, r#"{"city": "Beijing", "date": "2026-03-30"}"#);
        assert_eq!(calls[1].name, "get_current_date");
        assert_eq!(calls[1].parameters, "{}");
    }

    /// vLLM 5790aa8 `hy_v4_streaming_handles_markers_split_across_chunks`.
    #[test]
    fn markers_split_across_chunks() {
        let mut detector = HunyuanDetector::new(tools(), SUFFIX);
        let text = hy("prefix<tool_calls><tool_call>get_weather<arg_key>city</arg_key><arg_value>\u{4e0a}\u{6d77}</arg_value></tool_call><tool_call>get_current_date</tool_call></tool_calls>");
        let chars: Vec<char> = text.chars().collect();
        let (mut normal, mut names, mut args) = (String::new(), Vec::new(), HashMap::<i64, String>::new());
        for chunk in chars.chunks(7) {
            let (n, calls) = detector.parse_streaming_increment(&chunk.iter().collect::<String>());
            normal.push_str(&n);
            for call in calls {
                if !call.name.is_empty() {
                    names.push(call.name.clone());
                }
                args.entry(call.tool_index).or_default().push_str(&call.parameters);
            }
        }
        let (n, _) = detector.finish();
        normal.push_str(&n);
        assert_eq!(normal, "prefix");
        assert_eq!(names, ["get_weather", "get_current_date"]);
        assert_eq!(args[&0], "{\"city\": \"\u{4e0a}\u{6d77}\"}");
        assert_eq!(args[&1], "{}");
    }

    #[test]
    fn partial_suffix_counts_code_points() {
        assert_eq!(partial_suffix("ab<tool_ca", "<tool_calls:opensource>"), "<tool_ca".len());
        assert_eq!(partial_suffix("x\u{4e2d}", "\u{4e2d}\u{6587}"), "\u{4e2d}".len());
        assert_eq!(partial_suffix("abc", "<t"), 0);
    }
}
