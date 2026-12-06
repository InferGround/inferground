//! The DSML tool-call constraint SGLang 0.5.22 puts on DeepSeek-V4 / V4.1
//! requests with `tool_choice` required or named: xgrammar's builtin
//! `deepseek_v4` / `deepseek_v4_1` structural tags (`get_model_structural_tag`,
//! xgrammar 0.2.7, Apache-2.0), written as an llguidance Lark grammar with
//! the language of xgrammar's expansion of the tag:
//!
//! - `"\n\n<DSML tool_calls>\n"`, then one invoke per call, then the closing tag;
//!   one or more invokes for `required` (exactly one when
//!   `parallel_tool_calls` is false), exactly one of the named tool otherwise;
//! - an invoke is `<DSML invoke name="NAME">\n`, parameters, `</DSML invoke>\n`;
//! - V4 (`deepseek_xml` style): `string="true|false"`, then any parameter text,
//!   a JSON array or a JSON object, with optional whitespace around it;
//! - V4.1 (`deepseek_v4_1_xml` style): `string="true"` takes raw text,
//!   `string="false"` a JSON value (number, boolean, null, array, object).
//!
//! `DSML` above stands for the fullwidth-bar marker (U+FF5C, `DSML`, U+FF5C).
//! SGLang passes no parameter schema (`json_schema: true`), so parameter
//! names and values are not tied to the tool. With a reasoning parser
//! configured the constraint starts after the reasoning block
//! ([`crate::gate::ReasoningGate`]).

const DSML: &str = "\u{ff5c}DSML\u{ff5c}";

/// Which DeepSeek DSML dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DsmlDialect {
    /// DeepSeek-V4 (`deepseekv4` tool parser).
    V4,
    /// DeepSeek-V4.1 (`deepseekv41`): spaced tag names, typed values.
    V41,
}

impl DsmlDialect {
    /// The closing tags a parameter value must not hold as text: the
    /// tool-call parser drops the whole call when one shows up inside a
    /// value. A deliberate departure from xgrammar's tags, which only refuse
    /// the parameter's own closing tag there.
    pub(crate) fn value_forbidden(self) -> [String; 2] {
        let (block, invoke, _) = self.tags();
        [format!("</{DSML}{invoke}>"), format!("</{DSML}{block}>")]
    }

    /// `/(?s:.*)(A|B)(?s:.*)/`: text holding one of the forbidden closing tags.
    pub(crate) fn value_forbidden_regex(self) -> String {
        let alts: Vec<String> = self.value_forbidden().iter().map(|t| regex_escape(t)).collect();
        format!("/(?s:.*)({})(?s:.*)/", alts.join("|"))
    }

    fn tags(self) -> (&'static str, &'static str, &'static str) {
        match self {
            DsmlDialect::V4 => ("tool_calls", "invoke", "parameter"),
            DsmlDialect::V41 => (" calls", " invoke", " parameter"),
        }
    }
}

/// A Lark string literal (llguidance un-escapes them as JSON strings).
fn lit(text: &str) -> String {
    serde_json::to_string(text).expect("strings serialize")
}

/// A regex alternation-safe escape of a literal for an llguidance `/.../`.
fn regex_escape(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        if "\\/|.()[]{}*+?^$".contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// The constraint for `tool_choice` required (`tools` = every request tool;
/// `parallel_tool_calls` false allows one call) or named (`tools` = the
/// named one, `named` true: exactly one call).
pub fn dsml_tool_lark(dialect: DsmlDialect, tools: &[String], named: bool, parallel_tool_calls: bool) -> String {
    let (block, invoke, parameter) = dialect.tags();
    let param_open = format!("<{DSML}{parameter} name=\"");
    let param_close = format!("</{DSML}{parameter}>");
    let mut lines = vec![
        // Let the model pick the tokenization of forced text, as xgrammar does:
        // llguidance's canonical forcing would split `</DSML parameter>` from
        // the `\n` the canonical tokenization joins it with (`>\n`).
        "%llguidance {\"no_forcing\": true}".to_owned(),
        String::new(),
        format!(
            "start: {} calls {}",
            lit(&format!("\n\n<{DSML}{block}>\n")),
            lit(&format!("</{DSML}{block}>"))
        ),
        if named || !parallel_tool_calls {
            "calls: tag".to_owned()
        } else {
            "calls: tag+".to_owned()
        },
    ];
    let tag_names: Vec<String> = (0..tools.len()).map(|i| format!("tag_{i}")).collect();
    lines.push(format!("tag: {}", tag_names.join(" | ")));
    for (name, tool) in tag_names.iter().zip(tools) {
        lines.push(format!(
            "{name}: {} xml_object {}",
            lit(&format!("<{DSML}{invoke} name=\"{tool}\">\n")),
            lit(&format!("</{DSML}{invoke}>\n"))
        ));
    }
    lines.push("xml_object: ws param (ws param)* ws | ws".to_owned());
    match dialect {
        // `ws xml_any ws` then the closing tag: any text up to the first closing
        // tag covers it (xml_any is text, a JSON array or a JSON object; only a
        // JSON string spelling the closing tag inside the array or object is
        // lost).
        DsmlDialect::V4 => lines.push(format!(
            "param: {} VAR {} (\"true\" | \"false\") {} value_closed",
            lit(&param_open),
            lit("\" string=\""),
            lit("\">")
        )),
        DsmlDialect::V41 => {
            lines.push(format!(
                "param: {} VAR ({} value_closed | {} ws json_value ws {})",
                lit(&param_open),
                lit("\" string=\"true\">"),
                lit("\" string=\"false\">"),
                lit(&param_close)
            ));
            lines.push(
                "json_value: BASIC_NUMBER | \"true\" | \"false\" | \"null\" | basic_array | basic_object".to_owned(),
            );
        }
    }
    lines.extend([
        // Text without the closing tag, then the closing tag: a lazy lexeme, so
        // it ends at the first closing tag. A greedy "text without the closing
        // tag" lexeme would swallow `</DSML parameter` and leave no way to
        // emit the final `>`.
        // The value holds neither `</DSML invoke>` nor `</DSML tool_calls>`
        // (see `DsmlDialect::value_forbidden`).
        format!("value_closed[lazy]: /(?s:.*){}/ & ~{}", regex_escape(&param_close), dialect.value_forbidden_regex()),
        "VAR: /[a-zA-Z_][a-zA-Z0-9_]*/".to_owned(),
        "ws: \"\" | WS".to_owned(),
        "WS: /[ \\n\\r\\t]+/".to_owned(),
        "basic_any: BASIC_NUMBER | BASIC_STRING | \"true\" | \"false\" | \"null\" | basic_array | basic_object".to_owned(),
        "basic_array: \"[\" ws basic_any (ws \",\" ws basic_any)* ws \"]\" | \"[\" ws \"]\"".to_owned(),
        "basic_object: \"{\" ws BASIC_STRING ws \":\" ws basic_any (ws \",\" ws BASIC_STRING ws \":\" ws basic_any)* ws \"}\" | \"{\" ws \"}\"".to_owned(),
        r#"BASIC_STRING: /"([^\x00-\x1f"\\]|\\(["\\\/bfnrt]|u[A-Fa-f0-9]{4}))*"/"#.to_owned(),
        r"BASIC_NUMBER: /-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+\-]?[0-9]+)?/".to_owned(),
    ]);
    lines.join("\n") + "\n"
}
