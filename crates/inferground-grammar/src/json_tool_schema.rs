//! The JSON-array tool-call constraint: what SGLang 0.5.23 forces for
//! tool_choice `required` or a named tool when the tool parser has no
//! model-native format (`get_json_schema_constraint` and its helpers in
//! `python/sglang/srt/function_call/utils.py`, Apache-2.0).
//!
//! The model then answers with `[{"name": ..., "parameters": {...}}, ...]`
//! instead of its own tool-call markup, and the server parses that array.
//!
//! SGLang hands the schema to xgrammar, which reads some schemas more strictly
//! than llguidance does; [`xgrammar_semantics`] spells those readings out so
//! llguidance enforces the same language, and [`llguidance_schema`] adds
//! xgrammar's string escapes (any `\uXXXX`). What stays different: where the
//! schema forces the next text, llguidance allows only the longest token that
//! spells it (xgrammar also its prefixes; the text is the same); an
//! `integer` may be `-0`, which xgrammar refuses; and strings refuse the `\/`
//! escape and a lone low surrogate escape, which xgrammar allows.
//!
//! The readings:
//! - a subschema without `type` is an object when it has `properties` or
//!   `additionalProperties`, and an array when it has `items` or
//!   `prefixItems` (the items of a named tool's array say no `type`);
//! - strict mode: an object schema with `properties` and no
//!   `additionalProperties` allows no undeclared properties, and an array
//!   schema with `prefixItems` and no `items` no items past the prefix.

use serde_json::{json, Map, Value};

/// One tool of the request: `function.name` and `function.parameters` as the
/// request wrote them (`Null` when absent).
#[derive(Debug, Clone, PartialEq)]
pub struct JsonTool {
    pub name: String,
    pub parameters: Value,
}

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

/// `_get_tool_schema`.
fn tool_schema(tool: &JsonTool) -> Value {
    let parameters = if truthy(&tool.parameters) {
        tool.parameters.clone()
    } else {
        json!({"type": "object", "properties": {}})
    };
    json!({
        "properties": {
            "name": {"type": "string", "enum": [tool.name]},
            "parameters": parameters,
        },
        "required": ["name", "parameters"],
    })
}

/// `_get_tool_schema_defs`: the `$defs` of every tool, merged; a name two
/// tools define differently is an error.
fn tool_schema_defs(tools: &[JsonTool]) -> Result<Map<String, Value>, String> {
    let mut all = Map::new();
    for tool in tools {
        if tool.parameters.is_null() {
            continue;
        }
        let Value::Object(parameters) = &tool.parameters else {
            return Err(format!("the parameters of tool `{}` are not a JSON object", tool.name));
        };
        let Some(defs) = parameters.get("$defs") else {
            continue;
        };
        let Value::Object(defs) = defs else {
            return Err(format!("the `$defs` of tool `{}` are not a JSON object", tool.name));
        };
        for (name, schema) in defs {
            match all.get(name) {
                Some(seen) if seen != schema => {
                    return Err(format!("Tool definition '{name}' has multiple schemas, which is not supported."));
                }
                _ => {
                    all.insert(name.clone(), schema.clone());
                }
            }
        }
    }
    Ok(all)
}

/// `get_json_schema_constraint` for tool_choice `required` (`named: None`)
/// or a named tool. `None` when the named tool is not among `tools`.
pub fn tool_call_array_schema(tools: &[JsonTool], named: Option<&str>, parallel: bool) -> Result<Option<Value>, String> {
    let mut schema = match named {
        Some(name) => {
            let Some(tool) = tools.iter().find(|t| t.name == name) else {
                return Ok(None);
            };
            json!({"type": "array", "minItems": 1, "items": tool_schema(tool)})
        }
        None => json!({
            "type": "array",
            "minItems": 1,
            "items": {"type": "object", "anyOf": tools.iter().map(tool_schema).collect::<Vec<_>>()},
        }),
    };
    if !parallel {
        schema["maxItems"] = json!(1);
    }
    if named.is_none() {
        let defs = tool_schema_defs(tools)?;
        if !defs.is_empty() {
            schema["$defs"] = Value::Object(defs);
        }
    }
    Ok(Some(schema))
}

/// The schema the server hands llguidance for `schema`: [`xgrammar_semantics`]
/// and xgrammar's `\uXXXX` escapes in strings.
pub fn llguidance_schema(schema: &Value) -> Value {
    let mut out = xgrammar_semantics(schema);
    if let Value::Object(fields) = &mut out {
        if let Value::Object(options) = fields.entry("x-guidance").or_insert_with(|| json!({})) {
            options.insert("json_allow_general_unicode_escapes".into(), Value::Bool(true));
        }
    }
    out
}

/// Keywords whose value is one subschema.
const SCHEMA_KEYS: &[&str] =
    &["items", "additionalProperties", "additionalItems", "contains", "propertyNames", "not", "if", "then", "else", "unevaluatedProperties", "unevaluatedItems"];
/// Keywords whose value is a list of subschemas.
const SCHEMA_LIST_KEYS: &[&str] = &["anyOf", "oneOf", "allOf", "prefixItems"];
/// Keywords whose value maps names to subschemas.
const SCHEMA_MAP_KEYS: &[&str] = &["properties", "patternProperties", "$defs", "definitions", "dependentSchemas"];

/// `schema` with xgrammar's readings made explicit (see the module docs).
pub fn xgrammar_semantics(schema: &Value) -> Value {
    let Value::Object(fields) = schema else {
        return schema.clone();
    };
    let mut out = Map::with_capacity(fields.len() + 2);
    for (key, value) in fields {
        let k = key.as_str();
        let value = if SCHEMA_KEYS.contains(&k) {
            match value {
                // Draft-4 tuple form of `items`.
                Value::Array(list) if k == "items" => Value::Array(list.iter().map(xgrammar_semantics).collect()),
                _ => xgrammar_semantics(value),
            }
        } else if SCHEMA_LIST_KEYS.contains(&k) {
            match value {
                Value::Array(list) => Value::Array(list.iter().map(xgrammar_semantics).collect()),
                other => other.clone(),
            }
        } else if SCHEMA_MAP_KEYS.contains(&k) {
            match value {
                Value::Object(map) => Value::Object(map.iter().map(|(n, s)| (n.clone(), xgrammar_semantics(s))).collect()),
                other => other.clone(),
            }
        } else {
            value.clone()
        };
        out.insert(key.clone(), value);
    }
    if !out.contains_key("type") {
        if out.contains_key("properties") || out.contains_key("additionalProperties") {
            out.insert("type".into(), json!("object"));
        } else if out.contains_key("items") || out.contains_key("prefixItems") {
            out.insert("type".into(), json!("array"));
        }
    }
    if out.contains_key("properties") && !out.contains_key("additionalProperties") {
        out.insert("additionalProperties".into(), Value::Bool(false));
    }
    if out.contains_key("prefixItems") && !out.contains_key("items") {
        out.insert("items".into(), Value::Bool(false));
    }
    Value::Object(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool(name: &str, parameters: Value) -> JsonTool {
        JsonTool { name: name.into(), parameters }
    }

    #[test]
    fn named_schema_has_untyped_items_and_no_defs() {
        let p = json!({"type": "object", "properties": {"x": {"$ref": "#/$defs/X"}}, "$defs": {"X": {"type": "integer"}}});
        let s = tool_call_array_schema(&[tool("a", json!(null)), tool("f", p.clone())], Some("f"), false).unwrap().unwrap();
        assert_eq!(
            s,
            json!({"type": "array", "minItems": 1, "maxItems": 1, "items": {
                "properties": {"name": {"type": "string", "enum": ["f"]}, "parameters": p},
                "required": ["name", "parameters"]}})
        );
        assert_eq!(tool_call_array_schema(&[tool("a", json!(null))], Some("g"), true).unwrap(), None);
    }

    #[test]
    fn required_schema_merges_defs_and_defaults_empty_parameters() {
        let p1 = json!({"type": "object", "$defs": {"X": {"type": "integer"}}});
        let p2 = json!({"type": "object", "$defs": {"X": {"type": "integer"}, "Y": {"type": "string"}}});
        let s = tool_call_array_schema(&[tool("a", p1), tool("b", p2), tool("c", json!({})), tool("d", json!(null))], None, true)
            .unwrap()
            .unwrap();
        assert_eq!(s["$defs"], json!({"X": {"type": "integer"}, "Y": {"type": "string"}}));
        assert_eq!(s["items"]["anyOf"][2]["properties"]["parameters"], json!({"type": "object", "properties": {}}));
        assert_eq!(s["items"]["anyOf"][3]["properties"]["parameters"], json!({"type": "object", "properties": {}}));
        assert!(s.get("maxItems").is_none());
    }

    #[test]
    fn conflicting_defs_are_an_error() {
        let p1 = json!({"$defs": {"X": {"type": "integer"}}});
        let p2 = json!({"$defs": {"X": {"type": "string"}}});
        let e = tool_call_array_schema(&[tool("a", p1), tool("b", p2)], None, true).unwrap_err();
        assert!(e.contains("'X' has multiple schemas"), "{e}");
    }

    #[test]
    fn xgrammar_readings_are_explicit() {
        let s = json!({"items": {"properties": {"properties": {"type": "object", "properties": {"items": {}}}}},
                       "anyOf": [{"additionalProperties": {"type": "integer"}}]});
        assert_eq!(
            xgrammar_semantics(&s),
            json!({"items": {"properties": {"properties": {"type": "object", "properties": {"items": {}},
                                                          "additionalProperties": false}},
                             "type": "object", "additionalProperties": false},
                   "anyOf": [{"additionalProperties": {"type": "integer"}, "type": "object"}],
                   "type": "array"})
        );
    }
}
