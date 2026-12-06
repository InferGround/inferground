//! The Hy4 tool-call constraint: SGLang 74c6c8e's
//! `HunyuanDetector.get_structural_tag` (`function_call/hunyuan_detector.py`,
//! Apache-2.0) in its Hy4 dialect, written as an llguidance Lark grammar.
//!
//! SGLang builds it (`FunctionCallParser.get_structure_constraint`) for
//! tool_choice required and named, and for auto once an offered tool is
//! strict; with a reasoning parser it starts after the reasoning block
//! ([`crate::gate::ReasoningGate`]), and the think tokens stay excluded from
//! free text (`hunyuan` is exempt from `strip_structural_tag_excludes`).
//!
//! Every tool's argument keys are constrained, strict or not: the required
//! keys in `properties` order, then the other required ones, then any number
//! of the optional ones in any order (a tool without properties or required
//! keys takes any keys). Values are free text, as the dialect writes them
//! unquoted. Free text never holds a Hy4 structural token. Tags follow each
//! other directly (Hy4 has no separators). With tool_choice auto, text before
//! `<tool_calls>` is free and the block may repeat (`parallel_tool_calls`
//! false: one block, then the end).

use serde_json::Value;

/// One offered tool: its name and `parameters` schema.
#[derive(Debug, Clone, PartialEq)]
pub struct Hy4Tool {
    pub name: String,
    pub parameters: Value,
}

/// The request's tool_choice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Hy4Choice {
    Auto,
    Required,
    Named(String),
}

/// The constraint over `tools` with the checkpoint's token `suffix`
/// (`:opensource`). `is_special_token` says whether a marker is a special
/// token of the tokenizer to llguidance (the Hy4 markers are added tokens):
/// llguidance never matches one against text, so each marker is its text or
/// its token, and free text before a closer ends either at the closer's text
/// or at its token.
pub fn hy4_tool_lark(
    suffix: &str,
    tools: &[Hy4Tool],
    choice: &Hy4Choice,
    parallel_tool_calls: bool,
    is_special_token: impl Fn(&str) -> bool,
) -> Result<String, String> {
    let picked: Vec<&Hy4Tool> = match choice {
        Hy4Choice::Named(name) => tools.iter().filter(|t| &t.name == name).collect(),
        _ => tools.iter().collect(),
    };
    if picked.is_empty() {
        return Err(match choice {
            Hy4Choice::Named(name) => format!("tool_choice names `{name}`, which is not among the tools"),
            _ => "a tool-call constraint needs at least one tool".into(),
        });
    }
    let open = |name: &str| format!("<{name}{suffix}>");
    let close = |name: &str| format!("</{name}{suffix}>");
    let (bot, eot) = (open("tool_calls"), close("tool_calls"));
    let (call_start, call_end) = (open("tool_call"), close("tool_call"));
    let (key_start, key_end) = (open("arg_key"), close("arg_key"));
    let (value_start, value_end) = (open("arg_value"), close("arg_value"));
    // `_structural_tokens` (Hy4: no `<tool_sep>`).
    let structural = [
        open("think"),
        close("think"),
        bot.clone(),
        eot.clone(),
        call_start.clone(),
        call_end.clone(),
        key_start.clone(),
        key_end.clone(),
        value_start.clone(),
        value_end.clone(),
    ];
    let token = |marker: &str| is_special_token(marker).then(|| marker.to_owned());
    let mk = |marker: &str| match token(marker) {
        Some(token) => format!("({} | {token})", lit(marker)),
        None => lit(marker),
    };
    let all = structural.iter().map(|t| rx(t)).collect::<Vec<_>>().join("|");
    let mut lines = vec![
        // Let the model pick the tokenization of forced text, as xgrammar does.
        "%llguidance {\"no_forcing\": true}".to_owned(),
        String::new(),
    ];
    // AnyText(excludes=structural), then its closer: the text and a closer
    // spelled with text tokens as one lazy lexeme (a greedy text lexeme would
    // take the spelling's first bytes and leave the closer unreachable), or
    // the text and then the closer's own token.
    lines.push(format!("ANY_TEXT: /(?s:.+)/ & ~/(?s:.*)({all})(?s:.*)/"));
    for (rule, closer) in [("value_closed", &value_end), ("key_closed", &key_end)] {
        let others = structural.iter().filter(|t| *t != closer).map(|t| rx(t)).collect::<Vec<_>>().join("|");
        lines.push(format!("{rule}_text[lazy]: /(?s:.*){}/ & ~/(?s:.*)({others})(?s:.*)/", rx(closer)));
        let body = match token(closer) {
            Some(token) => format!("{rule}_text | (\"\" | ANY_TEXT) {token}"),
            None => format!("{rule}_text"),
        };
        lines.push(format!("{rule}: {body}"));
    }
    lines.push(format!("free_pair: {} key_closed {} value_closed", mk(&key_start), mk(&value_start)));
    let mut calls = Vec::new();
    for (i, tool) in picked.iter().enumerate() {
        let pairs = pairs(&tool.parameters, &mk(&key_start), &mk(&key_end), &mk(&value_start));
        let rule = format!("call_{i}");
        lines.push(format!("{rule}: {} {} {pairs} {}", mk(&call_start), lit(&tool.name), mk(&call_end)));
        calls.push(rule);
    }
    lines.push(format!("call: {}", calls.join(" | ")));
    let single = matches!(choice, Hy4Choice::Named(_)) || !parallel_tool_calls;
    lines.push(format!("calls: {}", if single { "call" } else { "call+" }));
    match choice {
        Hy4Choice::Auto => {
            // TriggeredTagsFormat(triggers=[<tool_calls>]): free text up to the
            // trigger, the block, and free text again.
            let after_text = match token(&bot) {
                Some(token) => format!("(text_trigger | t {token})"),
                None => "text_trigger".to_owned(),
            };
            lines.push(format!("block: {after_text} calls {}", mk(&eot)));
            lines.push("t: \"\" | TEXT_END".to_owned());
            lines.push(format!("start: {}", if parallel_tool_calls { "block* t" } else { "t | block" }));
            lines.push(format!("text_trigger[lazy]: /(?s:.*){}/", rx(&bot)));
            lines.push(format!("TEXT_END: /(?s:.+)/ & ~/(?s:.*){}(?s:.*)/", rx(&bot)));
        }
        _ => lines.push(format!("start: {} calls {}", mk(&bot), mk(&eot))),
    }
    Ok(lines.join("\n") + "\n")
}

/// `_tool_call_tag`'s argument pairs for one tool's parameters.
fn pairs(parameters: &Value, key_start: &str, key_end: &str, value_start: &str) -> String {
    // The markers arrive as grammar expressions (text or token).
    let properties: Vec<&str> = parameters["properties"]
        .as_object()
        .map(|p| p.keys().map(String::as_str).collect())
        .unwrap_or_default();
    let required: Vec<&str> = parameters["required"]
        .as_array()
        .map(|r| r.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    if properties.is_empty() && required.is_empty() {
        return "free_pair*".to_owned();
    }
    let pair = |key: &str| format!("{key_start} {} {key_end} {value_start} value_closed", lit(key));
    let mut out: Vec<String> = properties
        .iter()
        .filter(|k| required.contains(k))
        .chain(required.iter().filter(|k| !properties.contains(k)))
        .map(|k| pair(k))
        .collect();
    let optional: Vec<String> = properties.iter().filter(|k| !required.contains(k)).map(|k| pair(k)).collect();
    if !optional.is_empty() {
        out.push(format!("({})*", optional.join(" | ")));
    }
    if out.is_empty() {
        "\"\"".to_owned()
    } else {
        out.join(" ")
    }
}

/// A Lark string literal (llguidance un-escapes them as JSON strings).
fn lit(text: &str) -> String {
    serde_json::to_string(text).expect("strings serialize")
}

/// Escape a literal for an llguidance `/.../` regex.
fn rx(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        if "\\/|.()[]{}*+?^$&~-".contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}
