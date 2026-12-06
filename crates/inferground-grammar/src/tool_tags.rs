//! The tool-call constraints SGLang 0.5.22 builds once a request offers a
//! `strict` tool: xgrammar's builtin `glm_4_7`, `deepseek_v4` and
//! `deepseek_v4_1` structural tags (`get_model_structural_tag`, xgrammar
//! 0.2.7, Apache-2.0) with each strict tool's parameter schema, written as an
//! llguidance Lark grammar with the language of xgrammar's expansion.
//!
//! When SGLang uses them (`serving_chat.py`, `function_call_parser.py`):
//!
//! - GLM: as soon as any offered tool is strict, instead of the whole-turn
//!   grammar ([`crate::glm_tool_grammar`]), for tool_choice auto, required and
//!   named alike;
//! - DSML: for tool_choice required or named when a tool is strict (without
//!   one, [`crate::dsml_tool_grammar`]), and for tool_choice auto when a tool
//!   is strict (without one, auto is unconstrained);
//! - with a reasoning parser the constraint starts after the reasoning block
//!   ([`crate::gate::ReasoningGate`]); SGLang strips the think tokens from the
//!   tag's excluded strings for that reason.
//!
//! Only strict tools get their schema; the other tools of the request keep
//! `json_schema: true` (any parameter names and values), as xgrammar's
//! `_get_function_parameters` does for `strict: false`. Which tools count as
//! strict is the caller's call: the server follows the Pro reference (SGLang
//! 297e54fd) on DSML, where a tool without `strict` is strict, so a required
//! or named tool_choice there takes this tag, not the free-parameter grammar.
//!
//! The parameter layer follows xgrammar's XML styles (`glm_xml`,
//! `deepseek_xml`, `deepseek_v4_1_xml`): parameters in declaration order,
//! required ones mandatory, undeclared ones only with `additionalProperties`,
//! a plain string as raw text up to the closing tag, a string enum or const
//! as its raw literal, a string with a pattern or a length range as raw text
//! matching it, and every other type as JSON. V4.1 writes `string="true"` for
//! string values and `string="false"` for JSON values; V4 accepts either.
//! Nested JSON values go to llguidance's JSON schema compiler, with
//! undeclared object properties refused as in xgrammar's strict mode.
//!
//! Differences from xgrammar, by construction:
//!
//! - DSML parameter text holds neither the invoke nor the block closing tag
//!   (the parser drops the call otherwise; deliberate, no SGLang precedent);
//! - GLM parameter text holds no GLM marker (`</tool_call>`, `<arg_key>`,
//!   ...), as in SGLang's whole-turn grammar; xgrammar's strict tag only
//!   refuses `</arg_value>` there, which lets through values the text-based
//!   tool-call parser then splits (deliberate);
//! - llguidance's JSON strings take neither the `\/` escape nor a raw U+007F,
//!   which xgrammar's accept (only inside JSON-typed parameter values);
//! - `format` on a top-level string parameter is not enforced (raw text);
//! - a raw value with a pattern or length range ends at the first closing tag
//!   (xgrammar would let such a value contain the closing tag);
//! - `allOf` at the top level falls back to any parameters.

use serde_json::{json, Map, Value};

use crate::dsml_tool_grammar::DsmlDialect;

const DSML: &str = "\u{ff5c}DSML\u{ff5c}";

/// Which model-native tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TagStyle {
    /// `glm_4_7` (GLM-4.7 / GLM-5.x, `glm47` tool parser).
    Glm,
    /// `deepseek_v4` / `deepseek_v4_1`.
    Dsml(DsmlDialect),
}

/// The request's tool_choice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TagChoice {
    Auto,
    Required,
    /// A named tool (xgrammar's `forced`).
    Named(String),
}

/// One offered tool.
#[derive(Debug, Clone, PartialEq)]
pub struct TagTool {
    pub name: String,
    /// The `parameters` schema (`null` when absent).
    pub parameters: Value,
    /// `function.strict`: only strict tools constrain their parameters.
    pub strict: bool,
}

/// The constraint for `tools` (all offered tools; a named choice picks its
/// tool among them) as an llguidance Lark grammar. `parallel_tool_calls`
/// false allows one call. `is_special_token` says whether a GLM marker is a
/// special token of the tokenizer (then it also matches as that token).
pub fn tool_tag_lark(
    style: TagStyle,
    tools: &[TagTool],
    choice: &TagChoice,
    parallel_tool_calls: bool,
    is_special_token: impl Fn(&str) -> bool,
) -> Result<String, String> {
    let picked: Vec<&TagTool> = match choice {
        TagChoice::Named(name) => tools.iter().filter(|t| &t.name == name).collect(),
        _ => tools.iter().collect(),
    };
    if picked.is_empty() {
        return Err(match choice {
            TagChoice::Named(name) => format!("tool_choice names `{name}`, which is not among the tools"),
            _ => "a tool-call constraint needs at least one tool".into(),
        });
    }
    let st = Style::new(style, &is_special_token);
    let mut g = Rules::default();
    let bodies: Vec<(String, String)> = picked
        .iter()
        .map(|t| {
            let obj = if t.strict {
                st.object(&mut g, &t.parameters, &t.parameters)
            } else {
                "xml_object".to_owned()
            };
            (t.name.clone(), obj)
        })
        .collect();
    let named = matches!(choice, TagChoice::Named(_));
    match style {
        TagStyle::Glm => {
            // A call after the trigger: the name, the parameters, the close.
            let bodies: Vec<String> = bodies
                .iter()
                .map(|(name, obj)| g.add_fresh("tag_body", format!("{} {obj} {}", lit(name), st.mk("</tool_call>"))))
                .collect();
            g.add("tag_body", bodies.join(" | "));
            // A call with nothing before it, and a call after free text. Free
            // text and a trigger spelled with text tokens are one lazy lexeme:
            // a greedy text lexeme would take the spelling's first pieces and
            // leave its `>` unreachable. The added token takes the other way.
            g.add("tag", format!("{} tag_body", st.mk("<tool_call>")));
            let after_text = match st.token("<tool_call>") {
                Some(token) => format!("(glm_text_trigger | t {token}) tag_body"),
                None => "glm_text_trigger tag_body".to_owned(),
            };
            g.add("call", after_text);
            g.add("t", "\"\" | GLM_TEXT".into());
            let start = match (choice, parallel_tool_calls) {
                (TagChoice::Named(_), _) => "tag",
                (TagChoice::Auto, true) => "call* t",
                (TagChoice::Auto, false) => "t | call",
                (TagChoice::Required, true) => "tag call* t",
                (TagChoice::Required, false) => "tag",
            };
            g.add("start", start.into());
        }
        TagStyle::Dsml(dialect) => {
            let (block, invoke, _) = dialect_tags(dialect);
            let tags: Vec<String> = bodies
                .iter()
                .map(|(name, obj)| {
                    let open = format!("<{DSML}{invoke} name=\"{name}\">\n");
                    let close = format!("</{DSML}{invoke}>\n");
                    g.add_fresh("tag", format!("{} {obj} {}", lit(&open), lit(&close)))
                })
                .collect();
            g.add("tag", tags.join(" | "));
            g.add("calls", if named || !parallel_tool_calls { "tag" } else { "tag+" }.into());
            let close = lit(&format!("</{DSML}{block}>"));
            let trigger = format!("<{DSML}{block}>");
            if *choice == TagChoice::Auto {
                // Free text up to the trigger as one lazy lexeme: the trigger is
                // several ordinary tokens, and a greedy "text without the
                // trigger" lexeme would swallow all of it but the final `>`.
                g.add("block", format!("text_trigger {} calls {close}", lit("\n")));
                g.add("t", "\"\" | TEXT_END".into());
                g.add("start", if parallel_tool_calls { "block* t" } else { "t | block" }.into());
                g.raw(format!("text_trigger[lazy]: /(?s:.*){}/", rx(&trigger)));
                g.raw(format!("TEXT_END: /(?s:.+)/ & ~/(?s:.*){}(?s:.*)/", rx(&trigger)));
            } else {
                g.add("start", format!("{} calls {close}", lit(&format!("\n\n{trigger}\n"))));
            }
        }
    }
    let mut lines = vec![
        // Let the model pick the tokenization of forced text, as xgrammar does.
        "%llguidance {\"no_forcing\": true}".to_owned(),
        String::new(),
    ];
    lines.extend(g.rules);
    lines.extend(st.shared_rules());
    Ok(lines.join("\n") + "\n")
}

fn dialect_tags(dialect: DsmlDialect) -> (&'static str, &'static str, &'static str) {
    match dialect {
        DsmlDialect::V4 => ("tool_calls", "invoke", "parameter"),
        DsmlDialect::V41 => (" calls", " invoke", " parameter"),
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

/// Grammar rules with numbered names.
#[derive(Default)]
struct Rules {
    rules: Vec<String>,
    n: usize,
}

impl Rules {
    fn add(&mut self, name: &str, body: String) -> String {
        self.rules.push(format!("{name}: {body}"));
        name.to_owned()
    }

    fn add_fresh(&mut self, base: &str, body: String) -> String {
        self.n += 1;
        let name = format!("{base}_{}", self.n);
        self.add(&name, body)
    }

    /// A rule with an attribute (`name[lazy]: ...`); returns the bare name.
    fn add_fresh_lazy(&mut self, base: &str, body: String) -> String {
        self.n += 1;
        let name = format!("{base}_{}", self.n);
        self.rules.push(format!("{name}[lazy]: {body}"));
        name
    }

    fn raw(&mut self, line: String) {
        self.rules.push(line);
    }
}

/// Follow local `$ref`s (`#/$defs/X`, `#/definitions/X`).
fn resolve<'a>(mut schema: &'a Value, root: &'a Value) -> &'a Value {
    for _ in 0..32 {
        let Some(reference) = schema.get("$ref").and_then(Value::as_str) else {
            break;
        };
        let target = ["$defs", "definitions"].iter().find_map(|key| {
            let name = reference.strip_prefix(&format!("#/{key}/"))?;
            root.get(*key)?.get(name)
        });
        match target {
            Some(t) => schema = t,
            None => break,
        }
    }
    schema
}

/// xgrammar's strict mode: an object schema with `properties` and no
/// `additionalProperties` allows no undeclared properties.
fn strict_objects(schema: &Value) -> Value {
    match schema {
        Value::Array(items) => Value::Array(items.iter().map(strict_objects).collect()),
        Value::Object(fields) => {
            let mut out: Map<String, Value> = fields.iter().map(|(k, v)| (k.clone(), strict_objects(v))).collect();
            if out.contains_key("properties") && !out.contains_key("additionalProperties") {
                out.insert("additionalProperties".into(), Value::Bool(false));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

/// How xgrammar's XML styles write a top-level parameter value.
enum Kind {
    /// A plain string: raw text up to the closing tag.
    Text,
    /// No schema: raw text, or (V4.1 `string="false"`) any JSON value.
    Any,
    /// A string enum or const: one of these raw literals.
    Literals(Vec<String>),
    /// A string with a pattern or a length range: raw text matching this regex.
    Pattern(String),
    /// A string or some other type: raw text, or JSON of this schema.
    Mixed(Value),
    /// Any other type: JSON of this schema.
    Json(Value),
}

fn classify(schema: &Value, root: &Value) -> Kind {
    let schema = resolve(schema, root);
    let Value::Object(s) = schema else {
        return match schema {
            Value::Bool(true) | Value::Null => Kind::Any,
            other => Kind::Json(other.clone()),
        };
    };
    if s.is_empty() {
        return Kind::Any;
    }
    if let Some(value) = s.get("const") {
        return match value {
            Value::String(v) => Kind::Literals(vec![v.clone()]),
            _ => Kind::Json(schema.clone()),
        };
    }
    if let Some(Value::Array(values)) = s.get("enum") {
        if values.iter().all(Value::is_string) {
            return Kind::Literals(values.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect());
        }
        return Kind::Json(schema.clone());
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(Value::Array(branches)) = s.get(key) {
            let is_string = |b: &Value| resolve(b, root).get("type").and_then(Value::as_str) == Some("string");
            let strings: Vec<&Value> = branches.iter().filter(|b| is_string(b)).collect();
            let others: Vec<Value> = branches.iter().filter(|b| !is_string(b)).cloned().collect();
            return match (strings.first(), others.is_empty()) {
                (Some(_), false) => Kind::Mixed(Value::Object(Map::from_iter([(key.to_owned(), Value::Array(others))]))),
                (Some(first), true) => classify(resolve(first, root), root),
                (None, _) => Kind::Json(schema.clone()),
            };
        }
    }
    let kind = match s.get("type") {
        Some(Value::Array(types)) => {
            let others: Vec<Value> = types.iter().filter(|t| t.as_str() != Some("string")).cloned().collect();
            let has_string = others.len() < types.len();
            if has_string && !others.is_empty() {
                let mut other = s.clone();
                other.insert("type".into(), if others.len() == 1 { others[0].clone() } else { Value::Array(others) });
                return Kind::Mixed(Value::Object(other));
            }
            if !has_string {
                return Kind::Json(schema.clone());
            }
            "string"
        }
        Some(Value::String(t)) => t.as_str(),
        _ => return Kind::Json(schema.clone()),
    };
    if kind != "string" {
        return Kind::Json(schema.clone());
    }
    if s.contains_key("minLength") || s.contains_key("maxLength") {
        let lo = s.get("minLength").and_then(Value::as_u64).unwrap_or(0);
        let hi = s.get("maxLength").and_then(Value::as_u64).map(|v| v.to_string()).unwrap_or_default();
        return Kind::Pattern(format!("(?s:.{{{lo},{hi}}})"));
    }
    if let Some(pattern) = s.get("pattern").and_then(Value::as_str) {
        let p = pattern.strip_prefix('^').unwrap_or(pattern);
        let p = match p.strip_suffix('$') {
            Some(q) if !q.ends_with('\\') => q,
            _ => p,
        };
        return Kind::Pattern(format!("(?:{})", p.replace('/', "\\/")));
    }
    Kind::Text
}

struct Style<'f> {
    style: TagStyle,
    is_special: &'f dyn Fn(&str) -> bool,
    param_open: String,
    param_close: String,
}

impl<'f> Style<'f> {
    fn new(style: TagStyle, is_special: &'f dyn Fn(&str) -> bool) -> Self {
        let (param_open, param_close) = match style {
            TagStyle::Glm => (String::new(), String::new()),
            TagStyle::Dsml(d) => {
                let (_, _, parameter) = dialect_tags(d);
                (format!("<{DSML}{parameter} name=\""), format!("</{DSML}{parameter}>"))
            }
        };
        Self { style, is_special, param_open, param_close }
    }

    /// The marker as a special-token reference, when it is one.
    fn token(&self, marker: &str) -> Option<String> {
        (self.is_special)(marker).then(|| marker.to_owned())
    }

    /// GLM raw parameter text and its closing tag. The text and a closing tag
    /// spelled with text tokens are one lazy lexeme, as for DSML; the added
    /// `</arg_value>` token closes the text lexeme instead.
    fn glm_text_closed(&self) -> String {
        match self.token("</arg_value>") {
            Some(token) => format!("(glm_value_closed | (\"\" | GLM_VALUE_TEXT) {token})"),
            None => "glm_value_closed".to_owned(),
        }
    }

    /// A GLM raw value matching `pattern`, then its closing tag (see
    /// [`Self::glm_text_closed`]).
    fn glm_pattern_closed(&self, g: &mut Rules, pattern: &str) -> String {
        let spelled = g.add_fresh_lazy("glm_raw_closed", format!("/{pattern}[ \\n\\r\\t]*{}/", rx("</arg_value>")));
        match self.token("</arg_value>") {
            Some(token) => {
                let raw = g.add_fresh("RAW", format!("/{pattern}/"));
                format!("({spelled} | {raw} ws {token})")
            }
            None => spelled,
        }
    }

    /// A marker literal; a special token also matches as its token.
    fn mk(&self, marker: &str) -> String {
        if (self.is_special)(marker) {
            format!("({} | {marker})", lit(marker))
        } else {
            lit(marker)
        }
    }

    /// A JSON value of `schema`, through llguidance's JSON compiler.
    fn json_value(&self, g: &mut Rules, schema: &Value, root: &Value) -> String {
        let mut s = strict_objects(schema);
        if let Value::Object(fields) = &mut s {
            for key in ["$defs", "definitions"] {
                if let Some(defs) = root.get(key) {
                    fields.entry(key).or_insert_with(|| strict_objects(defs));
                }
            }
            fields.insert(
                "x-guidance".into(),
                json!({"whitespace_flexible": true, "json_allow_general_unicode_escapes": true}),
            );
        }
        let text = serde_json::to_string(&s).expect("schemas serialize");
        g.add_fresh("json", format!("%json {text}"))
    }

    /// A raw value matching `pattern` and the closing tag as one lazy lexeme: a
    /// greedy pattern lexeme (`.{2,8}`) would run into the closing tag.
    fn pattern_closed(&self, g: &mut Rules, pattern: &str, trailing_ws: bool) -> String {
        let ws = if trailing_ws { "[ \\n\\r\\t]*" } else { "" };
        let forbidden = match self.style {
            TagStyle::Dsml(d) => format!(" & ~{}", d.value_forbidden_regex()),
            TagStyle::Glm => String::new(),
        };
        g.add_fresh_lazy("raw_closed", format!("/{pattern}{ws}{}/{forbidden}", rx(&self.param_close)))
    }

    /// The value of a literal or JSON parameter, without its closing tag.
    fn value(&self, g: &mut Rules, kind: &Kind, root: &Value) -> String {
        match kind {
            Kind::Literals(values) => format!("({})", values.iter().map(|v| lit(v)).collect::<Vec<_>>().join(" | ")),
            Kind::Pattern(pattern) => g.add_fresh("RAW", format!("/{pattern}/")),
            Kind::Json(schema) | Kind::Mixed(schema) => self.json_value(g, schema, root),
            Kind::Text | Kind::Any => unreachable!("raw text has no separate value rule"),
        }
    }

    /// One declared parameter of a strict tool.
    fn param(&self, g: &mut Rules, name: &str, schema: &Value, root: &Value) -> String {
        let kind = classify(schema, root);
        let dialect = match self.style {
            TagStyle::Glm => {
                let head = format!(
                    "{} {} {} ws {}",
                    self.mk("<arg_key>"),
                    lit(name),
                    self.mk("</arg_key>"),
                    self.mk("<arg_value>")
                );
                let close = self.mk("</arg_value>");
                return match &kind {
                    Kind::Text | Kind::Any | Kind::Mixed(_) => format!("{head} {}", self.glm_text_closed()),
                    Kind::Pattern(p) => format!("{head} ws {}", self.glm_pattern_closed(g, p)),
                    _ => format!("{head} ws {} ws {close}", self.value(g, &kind, root)),
                };
            }
            TagStyle::Dsml(d) => d,
        };
        // The name is its own literal after the shared prefix, so that it and an
        // undeclared parameter's VAR start at the same lexeme boundary.
        let head = format!("{} {} {}", lit(&self.param_open), lit(name), lit("\" string=\""));
        let close = lit(&self.param_close);
        if dialect == DsmlDialect::V4 {
            let attr = format!("(\"true\" | \"false\") {}", lit("\">"));
            return match &kind {
                Kind::Text | Kind::Any | Kind::Mixed(_) => format!("{head} {attr} value_closed"),
                Kind::Pattern(p) => format!("{head} {attr} ws {}", self.pattern_closed(g, p, true)),
                _ => format!("{head} {attr} ws {} ws {close}", self.value(g, &kind, root)),
            };
        }
        // V4.1: the attribute follows the value type.
        let (t_attr, f_attr) = (lit("true\">"), lit("false\">"));
        match &kind {
            Kind::Text => format!("{head} {t_attr} value_closed"),
            Kind::Pattern(p) => format!("{head} {t_attr} {}", self.pattern_closed(g, p, false)),
            Kind::Literals(_) => format!("{head} {t_attr} {} {close}", self.value(g, &kind, root)),
            Kind::Any => format!("{head} ({t_attr} value_closed | {f_attr} ws json_value ws {close})"),
            Kind::Mixed(other) => {
                let other = self.json_value(g, other, root);
                format!("{head} ({t_attr} value_closed | {f_attr} ws {other} ws {close})")
            }
            Kind::Json(_) => format!("{head} {f_attr} ws {} ws {close}", self.value(g, &kind, root)),
        }
    }

    /// The parameter layer of a strict tool's schema.
    fn object(&self, g: &mut Rules, schema: &Value, root: &Value) -> String {
        let schema = resolve(schema, root);
        let Value::Object(s) = schema else {
            return "xml_object".into();
        };
        if !s.contains_key("properties") {
            for key in ["anyOf", "oneOf"] {
                if let Some(Value::Array(branches)) = s.get(key) {
                    let cases: Vec<String> = branches.iter().map(|b| self.object(g, b, root)).collect();
                    return g.add_fresh("cases", cases.join(" | "));
                }
            }
        }
        let Some(Value::Object(properties)) = s.get("properties") else {
            return "xml_object".into();
        };
        let required: Vec<&str> =
            s.get("required").and_then(Value::as_array).map(|r| r.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
        let mut parts = Vec::new();
        for (name, prop) in properties {
            let body = self.param(g, name, prop, root);
            let rule = g.add_fresh("param", body);
            parts.push(if required.contains(&name.as_str()) { format!("({rule} ws)") } else { format!("({rule} ws)?") });
        }
        if !matches!(s.get("additionalProperties"), None | Some(Value::Bool(false))) {
            parts.push("(xml_param ws)*".into());
        }
        let body = if parts.is_empty() { "ws".to_owned() } else { format!("ws {}", parts.join(" ")) };
        g.add_fresh("obj", body)
    }

    /// Rules every grammar of this style uses: whitespace, free text, and the
    /// parameter layer of a non-strict tool (xgrammar's `json_schema: true`).
    fn shared_rules(&self) -> Vec<String> {
        let mut rules = vec!["ws: \"\" | WS".to_owned(), "WS: /[ \\n\\r\\t]+/".to_owned()];
        match self.style {
            TagStyle::Glm => {
                let markers = ["<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"];
                let alts: Vec<String> = markers.iter().map(|m| rx(m)).collect();
                let others: Vec<String> = markers[1..].iter().map(|m| rx(m)).collect();
                let all = crate::glm_tool_grammar::ALL_SPECIAL_TOKENS;
                let value_excluded: Vec<String> = all.iter().map(|m| rx(m)).collect();
                let value_others: Vec<String> = all.iter().filter(|m| **m != "</arg_value>").map(|m| rx(m)).collect();
                rules.extend([
                    format!("GLM_TEXT: /(?s:.+)/ & ~/(?s:.*)({})(?s:.*)/", alts.join("|")),
                    // Parameter text holds no GLM marker at all, as in SGLang's
                    // whole-turn grammar (`text_without_special_tokens`).
                    // xgrammar's glm_xml string only refuses `</arg_value>`,
                    // but the tool-call parser splits on the marker text, so
                    // a value with `</tool_call>` in it would not survive
                    // parsing. A deliberate departure from the strict tag.
                    format!("GLM_VALUE_TEXT: /(?s:.+)/ & ~/(?s:.*)({})(?s:.*)/", value_excluded.join("|")),
                    // Lazy: they end at the first closing tag / trigger.
                    format!(
                        "glm_value_closed[lazy]: /(?s:.*){}/ & ~/(?s:.*)({})(?s:.*)/",
                        rx("</arg_value>"),
                        value_others.join("|")
                    ),
                    format!(
                        "glm_text_trigger[lazy]: /(?s:.*){}/ & ~/(?s:.*)({})(?s:.*)/",
                        rx("<tool_call>"),
                        others.join("|")
                    ),
                    "xml_object: ws (xml_param ws)*".to_owned(),
                    format!(
                        "xml_param: {} VAR {} ws {} {}",
                        self.mk("<arg_key>"),
                        self.mk("</arg_key>"),
                        self.mk("<arg_value>"),
                        self.glm_text_closed()
                    ),
                ]);
            }
            TagStyle::Dsml(dialect) => {
                let (open, close) = (&self.param_open, &self.param_close);
                rules.extend([
                    "xml_object: ws (xml_param ws)*".to_owned(),
                    // Text without the closing tag, then the closing tag: a lazy
                    // lexeme, so it ends at the first closing tag.
                    // Nor `</DSML invoke>` / `</DSML tool_calls>` inside it
                    // (deliberate, see `DsmlDialect::value_forbidden`).
                    format!("value_closed[lazy]: /(?s:.*){}/ & ~{}", rx(close), dialect.value_forbidden_regex()),
                ]);
                rules.push(match dialect {
                    DsmlDialect::V4 => format!(
                        "xml_param: {} VAR {} (\"true\" | \"false\") {} value_closed",
                        lit(open),
                        lit("\" string=\""),
                        lit("\">")
                    ),
                    DsmlDialect::V41 => format!(
                        "xml_param: {} VAR ({} value_closed | {} ws json_value ws {})",
                        lit(open),
                        lit("\" string=\"true\">"),
                        lit("\" string=\"false\">"),
                        lit(close)
                    ),
                });
                rules.extend([
                    "json_value: BASIC_NUMBER | \"true\" | \"false\" | \"null\" | basic_array | basic_object".to_owned(),
                    "basic_any: BASIC_NUMBER | BASIC_STRING | \"true\" | \"false\" | \"null\" | basic_array | basic_object".to_owned(),
                    "basic_array: \"[\" ws basic_any (ws \",\" ws basic_any)* ws \"]\" | \"[\" ws \"]\"".to_owned(),
                    "basic_object: \"{\" ws BASIC_STRING ws \":\" ws basic_any (ws \",\" ws BASIC_STRING ws \":\" ws basic_any)* ws \"}\" | \"{\" ws \"}\"".to_owned(),
                    r#"BASIC_STRING: /"([^\x00-\x1f"\\]|\\(["\\\/bfnrt]|u[A-Fa-f0-9]{4}))*"/"#.to_owned(),
                    r"BASIC_NUMBER: /-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+\-]?[0-9]+)?/".to_owned(),
                ]);
            }
        }
        rules.push("VAR: /[a-zA-Z_][a-zA-Z0-9_]*/".to_owned());
        rules
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool(name: &str, parameters: Value, strict: bool) -> TagTool {
        TagTool { name: name.into(), parameters, strict }
    }

    #[test]
    fn named_tool_must_be_offered() {
        let tools = [tool("a", json!({"type": "object"}), true)];
        let err = tool_tag_lark(TagStyle::Glm, &tools, &TagChoice::Named("b".into()), true, |_| false).unwrap_err();
        assert!(err.contains("`b`"));
    }

    #[test]
    fn strict_schema_shapes_the_parameter_layer() {
        let tools = [tool(
            "f",
            json!({"type": "object", "properties": {"s": {"type": "string"}, "n": {"type": "integer"}, "e": {"enum": ["x", "y"]}}, "required": ["s"]}),
            true,
        )];
        let lark = tool_tag_lark(TagStyle::Dsml(DsmlDialect::V41), &tools, &TagChoice::Required, true, |_| false).unwrap();
        assert!(lark.contains("\"true\\\">\" value_closed"), "a plain string is raw text:\n{lark}");
        assert!(lark.contains("%json {\"type\":\"integer\""), "an integer is JSON:\n{lark}");
        assert!(lark.contains("(\"x\" | \"y\")"), "a string enum is raw literals:\n{lark}");
        assert!(lark.contains("ws (param_1 ws) (param_3 ws)? (param_4 ws)?"), "declaration order, s required:\n{lark}");
    }

    #[test]
    fn non_strict_tools_keep_any_parameters() {
        let tools = [tool("f", json!({"type": "object", "properties": {"s": {"type": "string"}}}), false)];
        let lark = tool_tag_lark(TagStyle::Dsml(DsmlDialect::V4), &tools, &TagChoice::Auto, true, |_| false).unwrap();
        assert!(lark.contains("xml_object \"</"), "{lark}");
        assert!(!lark.contains("param_"), "{lark}");
        assert!(lark.contains("text_trigger[lazy]"), "auto keeps free text:\n{lark}");
    }
}
