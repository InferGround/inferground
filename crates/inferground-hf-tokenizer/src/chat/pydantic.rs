//! Ported from sgl-project/sglang `rust/sglang-processor/src/render/models/pydantic_dump.rs` at commit
//! 297e54fd105e974cdf401e5b4d20253a22c16f90 (Apache-2.0); edition-2021 syntax.
//!
//! The pydantic dumps of SGLang's `ChatCompletionRequest` that the model
//! renderers build their templates and encoders from.

use serde_json::{Map, Value, json};

use super::schema_normalize::normalize_json_schema_types;

/// The request's `continue_final_message`, coerced as pydantic's `bool`.
pub(crate) fn continues_final_message(request: &Value) -> Result<bool, String> {
    request
        .get("continue_final_message")
        .map_or(Ok(false), pydantic_bool)
}

/// `_handle_last_assistant_message`: the `continue_final_message` prefix, taken
/// off a final assistant turn with text content; without the flag that turn
/// renders as a user turn.
pub(crate) fn split_continuation(messages: &mut Vec<Value>, continuing: bool) -> String {
    let Some(last) = messages.last_mut().filter(|m| m["role"] == "assistant") else {
        return String::new();
    };
    let Some(content) = last["content"].as_str().map(str::to_owned) else {
        return String::new();
    };
    if continuing {
        messages.pop();
        return content;
    }
    *last = json!({"role": "user", "content": content});
    String::new()
}

/// The pydantic dump SGLang renders: roles lowercased, unknown and null fields
/// dropped, `user` reduced to role and content, null content blanked.
pub(crate) fn engine_message(message: Value) -> Value {
    let mut message = match message {
        Value::Object(message) => message,
        _ => Map::new(),
    };
    let role = message
        .get("role")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_lowercase();
    let kept: &[&str] = if role == "user" {
        &["content"]
    } else {
        &[
            "content",
            "tool_call_id",
            "name",
            "reasoning_content",
            "tool_calls",
            "tools",
        ]
    };
    message.retain(|key, value| kept.contains(&key.as_str()) && !value.is_null());
    message.insert("role".into(), role.into());
    message.entry("content").or_insert_with(|| "".into());
    if let Some(Value::Array(calls)) = message.get_mut("tool_calls") {
        calls
            .iter_mut()
            .for_each(|call| *call = tool_call_dump(call));
    }
    message.into()
}

/// `ToolCall.model_dump()`: its declared fields only, unset ones null.
fn tool_call_dump(call: &Value) -> Value {
    let function = &call["function"];
    json!({
        "id": call["id"],
        "index": call["index"],
        "type": "function",
        "function": {"name": function["name"], "arguments": function["arguments"]},
    })
}

/// `Tool.model_dump()` for each request tool (SGLang 0.5.22 `protocol.py`):
/// `{"type", "function", "defer_loading"}`.
pub(crate) fn normalize_tools(tools: &[Value]) -> Result<Vec<Value>, String> {
    tools
        .iter()
        .map(|tool| {
            let defer = tool
                .get("defer_loading")
                .filter(|value| !value.is_null())
                .map(pydantic_bool)
                .transpose()?;
            Ok(json!({
                "type": tool.get("type").filter(|t| !t.is_null()).cloned().unwrap_or_else(|| "function".into()),
                "function": function_dump(tool)?,
                "defer_loading": defer,
            }))
        })
        .collect()
}

/// SGLang 0.5.22 `protocol.py::Function.model_dump()`, after
/// `Tool._propagate_defer_loading` and `_validate_request`'s schema-type
/// normalization: the declared fields in declaration order (`description`,
/// `name`, `parameters`, `strict` defaulting to false), and `defer_loading`
/// only when set.
pub(crate) fn function_dump(tool: &Value) -> Result<Map<String, Value>, String> {
    let f = &tool["function"];
    let name = f["name"].as_str().ok_or("tool function requires name")?;
    let flag = |value: Option<&Value>| {
        value
            .filter(|value| !value.is_null())
            .map(pydantic_bool)
            .transpose()
    };
    let defer = match flag(f.get("defer_loading"))? {
        Some(defer) => Some(defer),
        None => flag(tool.get("defer_loading"))?,
    };
    let description = match &f["description"] {
        Value::Null | Value::String(_) => f["description"].clone(),
        _ => return Err("tool function description must be a string".into()),
    };
    let mut parameters = f["parameters"].clone();
    normalize_json_schema_types(&mut parameters);
    let mut function = Map::new();
    function.insert("description".into(), description);
    function.insert("name".into(), name.into());
    function.insert("parameters".into(), parameters);
    function.insert("strict".into(), flag(f.get("strict"))?.unwrap_or(false).into());
    if let Some(defer) = defer {
        function.insert("defer_loading".into(), defer.into());
    }
    Ok(function)
}

/// pydantic's lax `bool`: booleans, 0 and 1, and the yes/no words in any case.
pub(crate) fn pydantic_bool(value: &Value) -> Result<bool, String> {
    let parsed = match value {
        Value::Bool(value) => Some(*value),
        Value::Number(number) => match number.as_f64() {
            Some(0.0) => Some(false),
            Some(1.0) => Some(true),
            _ => None,
        },
        Value::String(text) => match text.to_lowercase().as_str() {
            "0" | "off" | "f" | "false" | "n" | "no" => Some(false),
            "1" | "on" | "t" | "true" | "y" | "yes" => Some(true),
            _ => None,
        },
        _ => None,
    };
    parsed.ok_or_else(|| format!("expected a boolean, got {value}"))
}
