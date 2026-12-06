//! The whole-assistant-turn grammar SGLang 0.5.22 constrains GLM-4.7 / GLM-5.x
//! tool-calling requests with (`tool_choice` auto, required or named, when no
//! tool is `strict`): `generate_glm_grammar` with `chat_template_version="glm47"`
//! and `accommodate_chat_template=True`, from
//! `python/sglang/srt/function_call/glm4_moe_detector.py` (Apache-2.0).
//!
//! The output is the same GBNF text, byte for byte; `gbnf_to_lark` turns it
//! into the llguidance grammar SGLang's llguidance backend builds from it.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

/// `GlmSpecialTokenConfig`, in field order.
const BEGIN_OF_THINKING: &str = "<think>";
const END_OF_THINKING: &str = "</think>";
const BEGIN_OF_TOOL_CALL: &str = "<tool_call>";
const END_OF_TOOL_CALL: &str = "</tool_call>";
const BEGIN_OF_KEY: &str = "<arg_key>";
const END_OF_KEY: &str = "</arg_key>";
const BEGIN_OF_VALUE: &str = "<arg_value>";
const END_OF_VALUE: &str = "</arg_value>";
const ASSISTANT_TOKEN: &str = "<|assistant|>";
/// Every GLM marker (`GlmSpecialTokenConfig`); SGLang's whole-turn grammar
/// keeps them all out of free text and parameter values.
pub(crate) const ALL_SPECIAL_TOKENS: [&str; 9] = [
    BEGIN_OF_THINKING,
    END_OF_THINKING,
    BEGIN_OF_TOOL_CALL,
    END_OF_TOOL_CALL,
    BEGIN_OF_KEY,
    END_OF_KEY,
    BEGIN_OF_VALUE,
    END_OF_VALUE,
    ASSISTANT_TOKEN,
];

fn sha16(text: &str) -> String {
    Sha256::digest(text.as_bytes())
        .iter()
        .take(8)
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// `json.dumps(s, ensure_ascii=False)[1:-1]`.
fn escape_ebnf_string(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// `json.dumps(value, ensure_ascii=False)` for enum values: Python's separators
/// and float repr.
fn python_json(value: &Value) -> String {
    match value {
        Value::Null => "null".into(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => match n.as_f64() {
            Some(f) if n.is_f64() && f.is_finite() && f.fract() == 0.0 && f.abs() < 1e16 => format!("{f:.1}"),
            _ => n.to_string(),
        },
        Value::String(s) => format!("\"{}\"", escape_ebnf_string(s)),
        Value::Array(items) => format!("[{}]", items.iter().map(python_json).collect::<Vec<_>>().join(", ")),
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(k, v)| format!("\"{}\": {}", escape_ebnf_string(k), python_json(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// `_glm_escape_char_class`.
fn escape_char_class(chars: &str) -> String {
    let mut out = String::new();
    for c in chars.chars() {
        match c {
            '\\' | ']' | '^' | '-' => {
                out.push('\\');
                out.push(c);
            }
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c if (c as u32) < 32 || (c as u32) > 126 => out.push_str(&format!("\\x{:02X}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// `_glm_escape_string` of one character.
fn escape_string_char(c: char) -> String {
    match c {
        '"' => "\\\"".into(),
        '\\' => "\\\\".into(),
        '\n' => "\\n".into(),
        '\t' => "\\t".into(),
        '\r' => "\\r".into(),
        c if (c as u32) < 32 || (c as u32) > 126 => format!("\\x{:02X}", c as u32),
        c => c.to_string(),
    }
}

/// An Aho-Corasick trie node; children keep insertion order, as Python dicts do.
struct Node {
    children: Vec<(char, usize)>,
    is_end: bool,
    fail: usize,
}

impl Node {
    fn child(&self, c: char) -> Option<usize> {
        self.children.iter().find(|(k, _)| *k == c).map(|(_, id)| *id)
    }
}

fn build_trie(patterns: &[String]) -> Vec<Node> {
    let mut nodes = vec![Node {
        children: Vec::new(),
        is_end: false,
        fail: 0,
    }];
    for pattern in patterns {
        let mut node = 0;
        for c in pattern.chars() {
            node = match nodes[node].child(c) {
                Some(next) => next,
                None => {
                    let id = nodes.len();
                    nodes.push(Node {
                        children: Vec::new(),
                        is_end: false,
                        fail: 0,
                    });
                    nodes[node].children.push((c, id));
                    id
                }
            };
        }
        nodes[node].is_end = true;
    }
    let mut queue: VecDeque<usize> = VecDeque::new();
    for &(_, child) in &nodes[0].children.clone() {
        nodes[child].fail = 0;
        queue.push_back(child);
    }
    while let Some(node) = queue.pop_front() {
        for (c, child) in nodes[node].children.clone() {
            queue.push_back(child);
            let mut fail = nodes[node].fail;
            while fail != 0 && nodes[fail].child(c).is_none() {
                fail = nodes[fail].fail;
            }
            nodes[child].fail = match nodes[fail].child(c) {
                Some(target) if target != child => target,
                _ => 0,
            };
            if nodes[nodes[child].fail].is_end {
                nodes[child].is_end = true;
            }
        }
    }
    nodes
}

fn transition(nodes: &[Node], node: usize, c: char) -> usize {
    let mut current = node;
    loop {
        if let Some(next) = nodes[current].child(c) {
            return next;
        }
        if current == 0 {
            return 0;
        }
        current = nodes[current].fail;
    }
}

/// `_glm_cached_string_exclude`: any text that contains none of `negative`.
fn any_string_exclude(rule_name: &str, negative: &[&str]) -> Vec<String> {
    let sorted: BTreeSet<String> = negative.iter().filter(|s| !s.is_empty()).map(|s| (*s).to_owned()).collect();
    if sorted.is_empty() {
        return vec![format!("{rule_name} ::= [^]*")];
    }
    let sorted: Vec<String> = sorted.into_iter().collect();
    let prefix = sha16(&sorted.join("\u{0}"));
    let nodes = build_trie(&sorted);
    let pattern_chars: BTreeSet<char> = sorted.iter().flat_map(|s| s.chars()).collect();
    let state = |id: usize| format!("s_{prefix}_{id}");
    let mut rules = vec![format!("{rule_name} ::= {}", state(0))];
    for (id, node) in nodes.iter().enumerate() {
        if node.is_end {
            continue;
        }
        let mut explicit: BTreeSet<char> = BTreeSet::new();
        let mut by_target: BTreeMap<usize, Vec<char>> = BTreeMap::new();
        for &c in &pattern_chars {
            let target = transition(&nodes, id, c);
            explicit.insert(c);
            if !nodes[target].is_end {
                by_target.entry(target).or_default().push(c);
            }
        }
        let mut alternatives = Vec::new();
        if explicit.is_empty() {
            alternatives.push(format!("[^] {}", state(0)));
        } else {
            let chars: String = explicit.iter().collect();
            alternatives.push(format!("[^{}] {}", escape_char_class(&chars), state(0)));
        }
        for (target, mut chars) in by_target {
            chars.sort_unstable();
            for c in chars {
                alternatives.push(format!("\"{}\" {}", escape_string_char(c), state(target)));
            }
        }
        alternatives.push("\"\"".into());
        rules.push(format!("{} ::= {}", state(id), alternatives.join(" | ")));
    }
    rules
}

const XML_GRAMMAR_RULES: [&str; 11] = [
    r#"basic_string ::= (([\"] basic_string_1 [\"]))"#,
    r#"basic_string_1 ::= "" | [^"\\\x00-\x1F] basic_string_1 | "\\" escape basic_string_1"#,
    r#"escape ::= ["\\//bfnrt] | "u" [A-Fa-f0-9]{4}"#,
    r#"basic_integer ::= "-"? ("0" | [1-9] [0-9]*) ".0"?"#,
    r#"basic_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?"#,
    r#"basic_array ::= "[" ("" | ws basic_any (ws "," ws basic_any)*) ws "]""#,
    r#"basic_object ::= "{" ("" | ws basic_string ws ":" ws basic_any ( ws "," ws basic_string ws ":" ws basic_any)*) ws "}""#,
    r#"ws ::= [ \n\t]*"#,
    "basic_any ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object",
    r#"basic_boolean ::= "true" | "false""#,
    r#"basic_null ::= "null""#,
];

fn type_rule(kind: &str) -> &'static str {
    match kind {
        "number" | "integer" => "basic_number",
        "boolean" => "basic_boolean",
        "null" => "basic_null",
        "array" => "basic_array",
        "object" => "basic_object",
        _ => "text_without_special_tokens",
    }
}

/// `_glm_get_value_rule`.
fn value_rule(prop: &Value) -> String {
    let Value::Object(prop) = prop else {
        return "text_without_special_tokens".into();
    };
    if let Some(values) = prop.get("enum") {
        let values: Vec<String> = values
            .as_array()
            .map(|values| {
                values
                    .iter()
                    .map(|v| {
                        let text = match v {
                            Value::String(s) => s.clone(),
                            other => python_json(other),
                        };
                        format!("\"{}\"", escape_ebnf_string(&text))
                    })
                    .collect()
            })
            .unwrap_or_default();
        return match values.len() {
            0 => "text_without_special_tokens".into(),
            1 => values[0].clone(),
            _ => format!("({})", values.join(" | ")),
        };
    }
    match prop.get("type") {
        Some(Value::Array(kinds)) if !kinds.is_empty() => kinds
            .iter()
            .map(|k| type_rule(k.as_str().unwrap_or("")))
            .collect::<Vec<_>>()
            .join(" | "),
        Some(Value::Array(_)) => "text_without_special_tokens".into(),
        Some(Value::String(kind)) => type_rule(kind).into(),
        Some(_) => "text_without_special_tokens".into(),
        None => "text_without_special_tokens".into(),
    }
}

/// `get_schema_properties`.
fn schema_properties(schema: &Value) -> Map<String, Value> {
    let Value::Object(fields) = schema else {
        return Map::new();
    };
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

/// `_glm_has_complete_properties`.
fn has_complete_properties(schema: &Value) -> bool {
    let Value::Object(fields) = schema else {
        return *schema == Value::Bool(false);
    };
    let open = ["$ref", "$dynamicRef", "patternProperties", "dependentSchemas", "if", "then", "else"]
        .iter()
        .any(|k| fields.contains_key(*k))
        || ["additionalProperties", "unevaluatedProperties"]
            .iter()
            .any(|k| fields.get(*k).is_some_and(|v| *v != Value::Bool(false)));
    if open {
        return false;
    }
    let branches: Vec<&Value> = ["allOf", "anyOf", "oneOf"]
        .iter()
        .filter_map(|k| fields.get(*k).and_then(Value::as_array))
        .flatten()
        .collect();
    let closed = fields.get("additionalProperties") == Some(&Value::Bool(false));
    if let Some(Value::Object(properties)) = fields.get("properties") {
        return branches.is_empty() && (!properties.is_empty() || closed);
    }
    if !branches.is_empty() {
        return branches.into_iter().all(has_complete_properties);
    }
    closed
}

/// `_glm_build_tool_call_rules` for glm47 (no extra separator).
fn tool_call_rules(functions: &[(String, Value)], required: bool, parallel: bool) -> Vec<String> {
    let repetition = match (parallel, required) {
        (true, true) => "+",
        (true, false) => "*",
        (false, true) => "",
        (false, false) => "?",
    };
    let mut rules = vec![
        format!("tool_call_blocks ::= (  tool_call_unit ){repetition}"),
        format!("tool_call_unit ::= \"{BEGIN_OF_TOOL_CALL}\" single_tool_call \"{END_OF_TOOL_CALL}\""),
    ];
    let hash = |i: usize, name: &str| sha16(&format!("{name}{i}"));
    let alternatives: Vec<String> = functions
        .iter()
        .enumerate()
        .map(|(i, (name, _))| format!("call_{}", hash(i, name)))
        .collect();
    rules.push(format!("single_tool_call ::= {}", alternatives.join(" | ")));
    for (i, (name, params)) in functions.iter().enumerate() {
        let tool_name = escape_ebnf_string(name);
        let namehash = hash(i, name);
        let mut properties = schema_properties(params);
        if !has_complete_properties(params) {
            properties = Map::new();
        }
        let composed = params
            .as_object()
            .is_some_and(|p| ["allOf", "anyOf", "oneOf"].iter().any(|k| p.contains_key(*k)));
        let pairs: Vec<String> = properties
            .iter()
            .map(|(key, schema)| {
                let rule = if composed {
                    "text_without_special_tokens".to_owned()
                } else {
                    value_rule(schema)
                };
                format!(
                    "\"{BEGIN_OF_KEY}{}{END_OF_KEY}\"  \"{BEGIN_OF_VALUE}\" ({rule}) \"{END_OF_VALUE}\"",
                    escape_ebnf_string(key)
                )
            })
            .collect();
        let arguments_rule = if pairs.is_empty() {
            format!(
                "( \"{BEGIN_OF_KEY}\" text_without_special_tokens \"{END_OF_KEY}\"  \"{BEGIN_OF_VALUE}\" text_without_special_tokens \"{END_OF_VALUE}\"  )*"
            )
        } else {
            let choices = pairs.join(" | ");
            format!("( ( {choices} ) (  ( {choices} ) )* )?")
        };
        rules.push(format!("call_{namehash} ::= \"{tool_name}\"  ( arguments_{namehash}  )?"));
        rules.push(format!("arguments_{namehash} ::= {arguments_rule}"));
    }
    rules.extend(XML_GRAMMAR_RULES.iter().map(|r| (*r).to_owned()));
    rules
}

/// `generate_glm_grammar(enable_thinking, functions, GlmSpecialTokenConfig(),
/// "glm47", accommodate_chat_template=True, allow_multiple_assistant_turns=False,
/// required, parallel_tool_calls)`. `functions` are `(name, parameters)` of the
/// request tools (only the named one for a named `tool_choice`), or empty for none.
pub fn glm47_assistant_grammar(
    enable_thinking: bool,
    functions: &[(String, Value)],
    required: bool,
    parallel_tool_calls: bool,
) -> Result<String, String> {
    let mut lines = vec![
        "root ::= assistant_turn".to_owned(),
        "assistant_turn ::= thinking_block text_block tool_call_blocks".to_owned(),
    ];
    let thinking_exclusions = [
        BEGIN_OF_TOOL_CALL,
        END_OF_TOOL_CALL,
        BEGIN_OF_KEY,
        END_OF_KEY,
        BEGIN_OF_VALUE,
        END_OF_VALUE,
        END_OF_THINKING,
    ];
    if enable_thinking {
        lines.push(format!("thinking_block ::= thinking_block_content \"{END_OF_THINKING}\""));
        lines.extend(any_string_exclude("thinking_block_content", &thinking_exclusions));
    } else {
        lines.push("thinking_block ::= \"\"".to_owned());
    }
    lines.extend(any_string_exclude("text_without_special_tokens", &ALL_SPECIAL_TOKENS));
    lines.push("text_block ::= (  text_without_special_tokens )?".to_owned());
    if functions.is_empty() {
        lines.push("tool_call_blocks ::= \"\"".to_owned());
    } else {
        lines.extend(tool_call_rules(functions, required, parallel_tool_calls));
    }
    let mut seen: BTreeMap<String, String> = BTreeMap::new();
    let mut deduped = Vec::new();
    for line in lines {
        let lhs = line.split("::=").next().unwrap_or("").trim().to_owned();
        match seen.get(&lhs) {
            Some(existing) if *existing == line => continue,
            Some(_) => return Err(format!("Duplicate non-terminal found: {lhs}")),
            None => {
                seen.insert(lhs, line.clone());
                deduped.push(line);
            }
        }
    }
    Ok(deduped.join("\n"))
}

/// The markers the whole-turn grammar spells as literals.
const MARKERS: [&str; 9] = ALL_SPECIAL_TOKENS;

/// A regex alternation of literal strings, escaped for an llguidance `/.../`.
fn regex_alternation(strings: &[&str]) -> String {
    strings
        .iter()
        .map(|s| {
            let mut out = String::new();
            for c in s.chars() {
                if "\\/|.()[]{}*+?^$".contains(c) {
                    out.push('\\');
                }
                out.push(c);
            }
            out
        })
        .collect::<Vec<_>>()
        .join("|")
}

/// A non-empty lexeme of any text that contains none of `excluded`.
fn exclusion_lexeme(excluded: &[&str]) -> String {
    format!("/(?s:.+)/ & ~/(?s:.*)({})(?s:.*)/", regex_alternation(excluded))
}

/// Split every GBNF string literal of `line` so that each marker is a rule
/// reference `mk_<i>` of its own (`"<arg_key>city</arg_key>"` becomes
/// `mk_4 "city" mk_5`, the same language). Character classes are skipped.
fn split_marker_literals(line: &str, used: &mut BTreeSet<usize>) -> String {
    let chars: Vec<char> = line.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '[' => {
                let start = i;
                i += 1;
                while i < chars.len() && chars[i] != ']' {
                    i += if chars[i] == '\\' { 2 } else { 1 };
                }
                i += 1;
                out.extend(&chars[start..i.min(chars.len())]);
            }
            '"' => {
                let start = i + 1;
                i += 1;
                while i < chars.len() && chars[i] != '"' {
                    i += if chars[i] == '\\' { 2 } else { 1 };
                }
                let content: String = chars[start..i.min(chars.len())].iter().collect();
                i += 1;
                out.push_str(&split_literal(&content, used));
            }
            c => {
                out.push(c);
                i += 1;
            }
        }
    }
    out
}

fn split_literal(content: &str, used: &mut BTreeSet<usize>) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut rest = content;
    while !rest.is_empty() {
        let next = MARKERS
            .iter()
            .enumerate()
            .filter_map(|(i, m)| rest.find(m).map(|at| (at, i, *m)))
            .min_by_key(|(at, i, _)| (*at, *i));
        match next {
            Some((at, i, marker)) => {
                if at > 0 {
                    parts.push(format!("\"{}\"", &rest[..at]));
                }
                parts.push(format!("mk_{i}"));
                used.insert(i);
                rest = &rest[at + marker.len()..];
            }
            None => {
                parts.push(format!("\"{rest}\""));
                rest = "";
            }
        }
    }
    if parts.is_empty() {
        "\"\"".into()
    } else {
        parts.join(" ")
    }
}

/// The JSON string lexeme equal to SGLang's `basic_string` / `basic_string_1`
/// / `escape` rules.
const JSON_STRING_LEXEME: &str = r#"/"([^"\\\x00-\x1F]|\\(["\\\/bfnrt]|u[A-Fa-f0-9]{4}))*"/"#;

/// The same whole-turn grammar as [`glm47_assistant_grammar`], written for
/// llguidance: SGLang's GBNF spells "any text without these markers" as a
/// character-level automaton, which llguidance's Earley parser cannot run
/// (it exceeds the item limit on the first token), and its markers as text.
/// This version keeps every other rule as SGLang emits it and changes three
/// things, none of which changes the language:
///
/// - the exclusion automata become one lexeme each, `/(?s:.+)/ & ~/...markers.../`;
/// - the JSON string rules become one lexeme;
/// - each marker is `"text" | <token>`: its text, or its single special token
///   when `is_special_token(marker)` (llguidance never matches a special token
///   against text, so SGLang's text-only literal would forbid it).
///
/// A marker right after free text may also be spelled with text tokens
/// (`</` `think` `>`), as xgrammar allows: see `Closings`.
pub fn glm47_assistant_lark(
    enable_thinking: bool,
    functions: &[(String, Value)],
    required: bool,
    parallel_tool_calls: bool,
    is_special_token: impl Fn(&str) -> bool,
) -> Result<String, String> {
    let gbnf = glm47_assistant_grammar(enable_thinking, functions, required, parallel_tool_calls)?;
    let thinking_exclusions = [
        BEGIN_OF_TOOL_CALL,
        END_OF_TOOL_CALL,
        BEGIN_OF_KEY,
        END_OF_KEY,
        BEGIN_OF_VALUE,
        END_OF_VALUE,
        END_OF_THINKING,
    ];
    let mut used = BTreeSet::new();
    let mut lines = Vec::new();
    let mut raw: Vec<(String, String, bool)> = Vec::new();
    // `(  tool_call_unit )*` / `+` / single: what may follow a first call.
    let more_calls = gbnf
        .lines()
        .find(|l| l.starts_with("tool_call_blocks ::="))
        .is_some_and(|l| l.trim_end().ends_with(")*") || l.trim_end().ends_with(")+"));
    let mut closings = Closings::default();
    for line in gbnf.lines() {
        let lhs = line.split("::=").next().unwrap_or("").trim();
        let is_state = lhs.starts_with("s_")
            && lhs.split('_').count() == 3
            && lhs.split('_').nth(1).is_some_and(|h| h.len() == 16 && h.chars().all(|c| c.is_ascii_hexdigit()));
        if is_state || matches!(lhs, "basic_string_1" | "escape") {
            continue;
        }
        match lhs {
            "thinking_block_content" | "text_without_special_tokens" => {
                let excluded: &[&str] = if lhs == "thinking_block_content" {
                    &thinking_exclusions
                } else {
                    &ALL_SPECIAL_TOKENS
                };
                lines.push(format!("{lhs} ::= \"\" | {lhs}_lexeme"));
                lines.push(format!("{lhs}_lexeme ::= \"@\""));
                raw.push((format!("{lhs}_lexeme"), exclusion_lexeme(excluded), true));
            }
            "basic_string" => {
                lines.push("basic_string ::= \"@\"".to_owned());
                raw.push(("basic_string".into(), JSON_STRING_LEXEME.into(), true));
            }
            _ => {
                let line = closings.rewrite(line, more_calls);
                lines.push(split_marker_literals(&line, &mut used));
            }
        }
    }
    let mut nonterminal = Vec::new();
    let lazy_rules = closings.rules(&mut lines, &mut raw, &mut nonterminal, &is_special_token, &thinking_exclusions);
    for i in used {
        let marker = MARKERS[i];
        lines.push(format!("mk_{i} ::= \"@\""));
        let body = if is_special_token(marker) {
            nonterminal.push(format!("mk_{i}"));
            format!("\"{marker}\" | {marker}")
        } else {
            format!("\"{marker}\"")
        };
        raw.push((format!("mk_{i}"), body, !is_special_token(marker)));
    }
    let lark = crate::gbnf::gbnf_to_lark_with(&lines.join("\n"), &crate::gbnf::LarkOptions { nonterminal, raw })?;
    // Let the model pick the tokenization of forced text, as xgrammar does:
    // llguidance's canonical forcing would allow only the canonical split of a
    // forced literal (`get` then `_weather`, never `_w`).
    Ok(lark.replacen("%llguidance {}", "%llguidance {\"no_forcing\": true}", 1) + &lazy_rules)
}

/// Free text followed by a marker the model may spell with text tokens
/// (`</` `arg` `_value` `>`) instead of its added token. xgrammar matches the
/// spelling as text; with a greedy text lexeme the spelling's first pieces
/// become text and its final `>` is unreachable. Each such pair becomes the
/// text and the spelled marker as one lazy lexeme (it ends at the first
/// marker), or, for the added token, the text lexeme then the token.
#[derive(Default)]
struct Closings {
    think: bool,
    value: bool,
    key: bool,
    trigger: bool,
}

impl Closings {
    /// Replace the text-then-marker pairs of one GBNF rule line.
    fn rewrite(&mut self, line: &str, more_calls: bool) -> String {
        let mut out = line.to_owned();
        let mut sub = |from: &str, to: &str, flag: &mut bool| {
            if out.contains(from) {
                out = out.replace(from, to);
                *flag = true;
            }
        };
        sub(&format!("thinking_block_content \"{END_OF_THINKING}\""), "tc_think", &mut self.think);
        sub(&format!("(text_without_special_tokens) \"{END_OF_VALUE}\""), "tc_value", &mut self.value);
        sub(&format!("text_without_special_tokens \"{END_OF_VALUE}\""), "tc_value", &mut self.value);
        sub(&format!("text_without_special_tokens \"{END_OF_KEY}\""), "tc_key", &mut self.key);
        // The first call after the answer text (another rule): an extra
        // alternative that starts with the text and the spelled trigger.
        if out.starts_with("assistant_turn ::=") && out.contains("text_block tool_call_blocks") {
            let rest = if more_calls { "( tool_call_unit )*" } else { "" };
            let first = format!("tc_trigger single_tool_call \"{END_OF_TOOL_CALL}\" {rest}");
            out = out.replace("text_block tool_call_blocks", &format!("( text_block tool_call_blocks | {first} )"));
            self.trigger = true;
        }
        out
    }

    /// The GBNF placeholders and Lark bodies of the pairs used; returns the
    /// lazy lexeme rules to append to the converted grammar.
    fn rules(
        &self,
        lines: &mut Vec<String>,
        raw: &mut Vec<(String, String, bool)>,
        nonterminal: &mut Vec<String>,
        is_special_token: &impl Fn(&str) -> bool,
        thinking_exclusions: &[&str],
    ) -> String {
        let mut lazy = String::new();
        // (placeholder, used, text terminal, marker, strings the text excludes)
        let pairs: [(&str, bool, &str, &str, &[&str]); 4] = [
            ("tc_think", self.think, "THINKING_BLOCK_CONTENT", END_OF_THINKING, thinking_exclusions),
            ("tc_value", self.value, "TEXT_WITHOUT_SPECIAL_TOKENS", END_OF_VALUE, &ALL_SPECIAL_TOKENS),
            ("tc_key", self.key, "TEXT_WITHOUT_SPECIAL_TOKENS", END_OF_KEY, &ALL_SPECIAL_TOKENS),
            ("tc_trigger", self.trigger, "TEXT_WITHOUT_SPECIAL_TOKENS", BEGIN_OF_TOOL_CALL, &ALL_SPECIAL_TOKENS),
        ];
        for (name, used, text, marker, excluded) in pairs {
            if !used {
                continue;
            }
            let others: Vec<&str> = excluded.iter().copied().filter(|e| *e != marker).collect();
            let lexeme = format!("glm_{}_spelled", &name[3..]);
            lazy.push_str(&format!(
                "{lexeme}[lazy]: /(?s:.*){}/ & ~/(?s:.*)({})(?s:.*)/\n",
                regex_alternation(&[marker]),
                regex_alternation(&others)
            ));
            let body = if is_special_token(marker) { format!("{lexeme} | {text} {marker}") } else { lexeme };
            lines.push(format!("{name} ::= \"@\""));
            raw.push((name.to_owned(), body, false));
            nonterminal.push(name.to_owned());
        }
        lazy
    }
}
