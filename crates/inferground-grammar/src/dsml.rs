//! DSML tool-call grammar of the DeepSeek-V4 format (full parameter layer).
//!
//! The format, as the DeepSeek-V4 chat template writes it (do not change):
//!
//! ```text
//! <|DSML|tool_calls>
//! <|DSML|invoke name="$TOOL">
//! <|DSML|parameter name="$P" string="true|false">$V</|DSML|parameter>
//! </|DSML|invoke>
//! </|DSML|tool_calls>
//! ```
//!
//! - Each `|` above is the fullwidth bar U+FF5C. The DSML marker
//!   (bar, `DSML`, bar) is one vocabulary token; `<`, `/`, `>` and
//!   `tool_calls` are ordinary tokens.
//! - `string="true"`: `$V` is raw text (may hold spaces, no `<`);
//!   `string="false"`: `$V` is JSON (number, boolean, array or object).
//! - Several invokes may follow each other; with `tool_choice` auto the model
//!   may answer with plain text only.
//!
//! The grammar follows the `deepseek_xml` style of SGLang's
//! `builtin_structural_tag.py`: TriggeredTagsFormat(trigger = the tool_calls
//! tag) with one TagFormat per tool and a JSONSchemaFormat per parameter.
//! This module emits the equivalent llguidance Lark grammar directly:
//! start -> tool_calls -> (invoke per tool) -> (parameter per property).
//!
//! llguidance un-escapes Lark string literals with serde_json at compile time
//! (`parse_string` in lark/parser.rs), so every literal is escaped with
//! `serde_json::to_string`.

use serde_json::Value;

/// Opens the tool-call block: `<|DSML|tool_calls>` (bars are U+FF5C).
pub const DSML_TOOL_CALLS_OPEN: &str = "<\u{ff5c}DSML\u{ff5c}tool_calls>";
/// Closes the tool-call block: `</|DSML|tool_calls>`.
pub const DSML_TOOL_CALLS_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c}tool_calls>";
/// Former name of [`DSML_TOOL_CALLS_OPEN`], kept for existing callers.
pub const DSML_TOOL_CALLS_TRIGGER: &str = DSML_TOOL_CALLS_OPEN;
/// Start of one invoke, up to the tool name: `<|DSML|invoke name="`.
pub const DSML_INVOKE_OPEN_PREFIX: &str = "<\u{ff5c}DSML\u{ff5c}invoke name=\"";
/// End of the invoke open tag after the name: `">`.
pub const DSML_INVOKE_OPEN_SUFFIX: &str = r#"">"#;
/// Closes one invoke: `</|DSML|invoke>`.
pub const DSML_INVOKE_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c}invoke>";
/// Start of one parameter, up to its name: `<|DSML|parameter name="`.
pub const DSML_PARAM_OPEN_PREFIX: &str = "<\u{ff5c}DSML\u{ff5c}parameter name=\"";
/// End of a parameter open tag with `string="true"` (the value is raw text).
pub const DSML_PARAM_STRING_TRUE: &str = r#"" string="true">"#;
/// End of a parameter open tag with `string="false"` (the value is JSON).
pub const DSML_PARAM_STRING_FALSE: &str = r#"" string="false">"#;
/// Closes one parameter: `</|DSML|parameter>`.
pub const DSML_PARAM_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c}parameter>";

/// A newline literal in Lark source (a JSON-escaped double-quoted string).
const LARK_NEWLINE: &str = r#""\n""#;

/// Builds the DSML tool-call grammar (llguidance Lark).
///
/// `tool_names` and `param_schemas` are matched by name; a tool without a
/// schema falls back to `{"type":"object"}`. `parallel = true` allows several
/// invokes (`invoke+`); `false` allows exactly one.
///
/// Measured on hardware (2026-09-15): with `tool_choice="required"` and
/// `invoke+`, the model repeated the same invoke until max_new_tokens cut it
/// off, giving three duplicated or truncated tool calls. The non-parallel case
/// must therefore allow exactly one invoke.
///
/// Parameters expand in the iteration order of the schema's `properties`
/// (serde_json's map order: lexicographic unless `preserve_order` is enabled).
/// Parameters listed in `required` are mandatory; the rest get `?`. A tool
/// without `properties` has an empty invoke body. A `string` parameter takes
/// raw text through `STRVAL = /[^<]*/`; other types use an inline
/// `%json {schema}`.
pub fn dsml_tools_lark(
    tool_names: &[String],
    param_schemas: &[(String, Value)],
    parallel: bool,
) -> String {
    let repetition = if parallel { "+" } else { "" };
    let mut g = String::new();

    push_rule(&mut g, "start", "tool_calls");
    let tool_calls = format!(
        "{} {} invoke_list {}",
        lark_string(DSML_TOOL_CALLS_OPEN),
        LARK_NEWLINE,
        lark_string(DSML_TOOL_CALLS_CLOSE)
    );
    push_rule(&mut g, "tool_calls", &tool_calls);
    push_rule(&mut g, "invoke_list", &format!("invoke{repetition}"));

    // No tools: a degenerate invoke holding one inline object. tool_choice with
    // tools never takes this path; it keeps the function total and the grammar
    // still contains %json.
    if tool_names.is_empty() {
        push_rule(&mut g, "invoke", r#"%json {"type":"object"}"#);
        return g;
    }

    let mut alts: Vec<String> = Vec::with_capacity(tool_names.len());
    let mut defs: Vec<(String, String)> = Vec::new();
    for (i, name) in tool_names.iter().enumerate() {
        let schema = param_schemas
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, s)| s.clone())
            .unwrap_or_else(|| serde_json::json!({ "type": "object" }));

        let open = format!("{DSML_INVOKE_OPEN_PREFIX}{name}{DSML_INVOKE_OPEN_SUFFIX}");
        let mut body = String::new();
        body.push_str(&lark_string(&open));
        body.push(' ');
        body.push_str(LARK_NEWLINE);

        let required: Vec<&str> = schema
            .get("required")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();

        // One rule per parameter; each rule ends with its own newline literal.
        let mut param_defs: Vec<(String, String)> = Vec::new();
        if let Some(props) = schema.get("properties").and_then(Value::as_object) {
            for (pi, (pname, pschema)) in props.iter().enumerate() {
                let rule = format!("param_{i}_{pi}");
                let optional = if required.contains(&pname.as_str()) {
                    ""
                } else {
                    "?"
                };
                body.push(' ');
                body.push_str(&rule);
                body.push_str(optional);
                param_defs.push((rule, param_rule(pname, pschema)));
            }
        }

        // The invoke close line ends with a newline, so the next invoke or the
        // tool_calls close starts on its own line.
        body.push(' ');
        body.push_str(&lark_string(DSML_INVOKE_CLOSE));
        body.push(' ');
        body.push_str(LARK_NEWLINE);

        alts.push(format!("invoke_{i}"));
        defs.push((format!("invoke_{i}"), body));
        defs.extend(param_defs);
    }

    push_rule(&mut g, "invoke", &alts.join(" | "));
    for (name, body) in &defs {
        push_rule(&mut g, name, body);
    }
    push_rule(&mut g, "STRVAL", "/[^<]*/");
    g
}

/// The body of one parameter rule, ending with a newline literal.
fn param_rule(name: &str, schema: &Value) -> String {
    let is_string = schema.get("type").and_then(Value::as_str) == Some("string");
    let open = format!(
        "{DSML_PARAM_OPEN_PREFIX}{name}{}",
        if is_string {
            DSML_PARAM_STRING_TRUE
        } else {
            DSML_PARAM_STRING_FALSE
        }
    );
    let mut body = String::new();
    body.push_str(&lark_string(&open));
    body.push(' ');
    if is_string {
        body.push_str("STRVAL");
    } else {
        body.push_str("%json ");
        body.push_str(&schema.to_string());
    }
    body.push(' ');
    body.push_str(&lark_string(DSML_PARAM_CLOSE));
    body.push(' ');
    body.push_str(LARK_NEWLINE);
    body
}

/// Appends the rule `name: body` and a newline.
fn push_rule(g: &mut String, name: &str, body: &str) {
    g.push_str(name);
    g.push_str(": ");
    g.push_str(body);
    g.push('\n');
}

/// Encodes a string as a double-quoted llguidance Lark literal.
fn lark_string(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_default()
}
