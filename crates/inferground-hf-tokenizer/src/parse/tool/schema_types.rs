//! JSON Schema argument-type inference of SGLang's GLM-4.7 detector
//! (`_json_type`, `_json_equal`, `_argument_types`, `get_argument_type` and
//! `_needs_argument_context` in
//! `python/sglang/srt/function_call/glm47_moe_detector.py`, SGLang 0.5.22,
//! Apache-2.0), ported to `serde_json::Value`.
//!
//! Python identifies visited schemas by `id()`; here it is the node address.
//! A non-object `properties` raises in Python and is treated as absent here.

use std::collections::BTreeSet;

use serde_json::{Map, Value};

pub(crate) type Types = BTreeSet<String>;

/// `_json_type`: an integral float counts as an integer.
pub(crate) fn json_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_f64() => match n.as_f64() {
            Some(f) if f.is_finite() && f.fract() == 0.0 => "integer",
            _ => "number",
        },
        Value::Number(_) => "integer",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// `_json_equal`: equal values of the same JSON type.
pub(crate) fn json_equal(left: &Value, right: &Value) -> bool {
    if json_type(left) != json_type(right) {
        return false;
    }
    match (left, right) {
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(key, value)| b.get(key).is_some_and(|other| json_equal(value, other)))
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| json_equal(x, y))
        }
        (Value::Number(a), Value::Number(b)) => match (a.as_i64(), b.as_i64()) {
            (Some(x), Some(y)) => x == y,
            _ => a.as_f64() == b.as_f64(),
        },
        _ => left == right,
    }
}

fn address(value: &Value) -> usize {
    value as *const Value as usize
}

/// `$ref` resolution against the root schema (`#` and `#/...` only).
fn resolve_ref<'a>(root: &'a Value, reference: &str) -> Option<&'a Value> {
    if reference == "#" {
        return Some(root);
    }
    let path = reference.strip_prefix("#/")?;
    let mut target = root;
    for part in path.split('/') {
        let part = part.replace("~1", "/").replace("~0", "~");
        target = match target {
            Value::Array(items) => items.get(part.parse::<usize>().ok()?)?,
            Value::Object(fields) => fields.get(&part)?,
            _ => return None,
        };
    }
    Some(target)
}

fn matches_discriminators(schema: &Value, root: &Value, arguments: &Map<String, Value>) -> bool {
    arguments.iter().all(|(name, value)| {
        match argument_types(schema, root, Some(name), &[], None, Some(value)) {
            Some(types) => types.contains(json_type(value)),
            None => true,
        }
    })
}

fn intersection(constraints: Vec<Types>) -> Option<Types> {
    let mut iter = constraints.into_iter();
    let first = iter.next()?;
    Some(iter.fold(first, |acc, next| acc.intersection(&next).cloned().collect()))
}

/// `_argument_types`: every possible type of the argument `key` of `schema`
/// (or of `schema` itself without a key), until `value` disambiguates a union.
pub(crate) fn argument_types(
    schema: &Value,
    root: &Value,
    key: Option<&str>,
    seen: &[usize],
    arguments: Option<&Map<String, Value>>,
    value: Option<&Value>,
) -> Option<Types> {
    let Value::Object(fields) = schema else {
        return None;
    };
    if seen.contains(&address(schema)) {
        return None;
    }
    let mut seen = seen.to_vec();
    seen.push(address(schema));
    let mut constraints: Vec<Types> = Vec::new();
    if let Some(Value::String(reference)) = fields.get("$ref") {
        if reference == "#" || reference.starts_with("#/") {
            if let Some(target) = resolve_ref(root, reference) {
                if let Some(types) = argument_types(target, root, key, &seen, arguments, value) {
                    constraints.push(types);
                }
            }
        }
    }
    if let Some(key) = key {
        let field = fields
            .get("properties")
            .and_then(Value::as_object)
            .and_then(|properties| properties.get(key));
        if let Some(field) = field {
            if let Some(types) = argument_types(field, root, None, &seen, None, value) {
                constraints.push(types);
            }
        }
    } else {
        match fields.get("type") {
            Some(Value::String(kind)) => {
                let mut types: Types = [kind.clone()].into();
                if kind == "number" {
                    types.insert("integer".into());
                }
                constraints.push(types);
            }
            Some(Value::Array(kinds)) => {
                let mut types: Types = kinds
                    .iter()
                    .filter_map(|kind| kind.as_str().map(str::to_owned))
                    .collect();
                if types.contains("number") {
                    types.insert("integer".into());
                }
                constraints.push(types);
            }
            _ => {}
        }
        let values: Option<Vec<&Value>> = match fields.get("const") {
            Some(constant) => Some(vec![constant]),
            None => fields
                .get("enum")
                .and_then(Value::as_array)
                .map(|values| values.iter().collect()),
        };
        if let Some(values) = values {
            constraints.push(
                values
                    .into_iter()
                    .filter(|allowed| value.is_none_or(|value| json_equal(value, allowed)))
                    .map(|allowed| json_type(allowed).to_owned())
                    .collect(),
            );
        }
    }
    let empty = Map::new();
    for keyword in ["anyOf", "oneOf"] {
        if let Some(Value::Array(branches)) = fields.get(keyword) {
            let alternatives: Vec<Option<Types>> = branches
                .iter()
                .filter(|branch| {
                    key.is_none()
                        || matches_discriminators(branch, root, arguments.unwrap_or(&empty))
                })
                .map(|branch| argument_types(branch, root, key, &seen, arguments, value))
                .collect();
            if !alternatives.is_empty() && alternatives.iter().all(Option::is_some) {
                constraints.push(alternatives.into_iter().flatten().flatten().collect());
            }
        }
    }
    if let Some(Value::Array(branches)) = fields.get("allOf") {
        for branch in branches {
            if let Some(types) = argument_types(branch, root, key, &seen, arguments, value) {
                constraints.push(types);
            }
        }
    }
    intersection(constraints)
}

/// The `function.parameters` schema of the named tool (the first match).
pub(crate) fn tool_schema<'a>(tools: &'a [Value], func_name: &str) -> Option<&'a Value> {
    tools
        .iter()
        .find(|tool| tool["function"]["name"].as_str() == Some(func_name))
        .map(|tool| &tool["function"]["parameters"])
}

/// `_get_argument_types`.
pub(crate) fn get_argument_types(
    func_name: &str,
    arg_key: &str,
    tools: &[Value],
    arguments: Option<&Map<String, Value>>,
    value: Option<&Value>,
) -> Option<Types> {
    let schema = tool_schema(tools, func_name)?;
    argument_types(schema, schema, Some(arg_key), &[], arguments, value)
}

/// `get_argument_type`: the one type an argument can have, if any.
pub(crate) fn get_argument_type(
    func_name: &str,
    arg_key: &str,
    tools: &[Value],
    arguments: Option<&Map<String, Value>>,
) -> Option<String> {
    let types = get_argument_types(func_name, arg_key, tools, arguments, None)?;
    if types.len() == 2 && types.contains("number") && types.contains("integer") {
        return Some("number".into());
    }
    if types.len() == 1 {
        return types.into_iter().next();
    }
    None
}

/// `_needs_argument_context`: whether some argument's type depends on its
/// siblings (a union whose branches give it different types).
pub(crate) fn needs_argument_context(schema: &Value) -> bool {
    fn visit<'a>(
        node: &'a Value,
        schema: &'a Value,
        seen: &mut Vec<usize>,
        keys: &mut Vec<String>,
        has_union: &mut bool,
    ) {
        let Value::Object(fields) = node else {
            return;
        };
        if seen.contains(&address(node)) {
            return;
        }
        seen.push(address(node));
        if let Some(Value::Object(properties)) = fields.get("properties") {
            for key in properties.keys() {
                if !keys.contains(key) {
                    keys.push(key.clone());
                }
            }
        }
        if let Some(Value::String(reference)) = fields.get("$ref") {
            if reference == "#" || reference.starts_with("#/") {
                if let Some(target) = resolve_ref(schema, reference) {
                    visit(target, schema, seen, keys, has_union);
                }
            }
        }
        for keyword in ["anyOf", "oneOf", "allOf"] {
            if let Some(Value::Array(branches)) = fields.get(keyword) {
                *has_union |= keyword != "allOf";
                for branch in branches {
                    visit(branch, schema, seen, keys, has_union);
                }
            }
        }
    }
    let (mut seen, mut keys, mut has_union) = (Vec::new(), Vec::new(), false);
    visit(schema, schema, &mut seen, &mut keys, &mut has_union);
    if !has_union {
        return false;
    }
    keys.iter().any(|key| {
        match argument_types(schema, schema, Some(key), &[], None, None) {
            None => true,
            Some(types) => {
                types.len() > 1
                    && !(types.len() == 2 && types.contains("number") && types.contains("integer"))
            }
        }
    })
}
