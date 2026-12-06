"""Tiny structural validator for OpenAI / Anthropic response shapes.

Spec language:
  str, int, float, bool        type (float accepts int; bool is not int)
  ("lit", v1, v2, ...)         one of the literal values
  ("opt", spec)                key may be absent or null
  ("nullable", spec)           key must be present, value may be null
  [spec]                       list whose items match spec
  {"k": spec, ...}             object; listed keys are required unless wrapped in ("opt", ...)
  ("any",)                     anything
"""

from __future__ import annotations

from typing import Any

ANY = ("any",)


def opt(spec):
    return ("opt", spec)


def nullable(spec):
    return ("nullable", spec)


def lit(*values):
    return ("lit",) + values


def validate(obj: Any, spec: Any, path: str = "$") -> list[str]:
    errs: list[str] = []
    _v(obj, spec, path, errs)
    return errs


def _v(obj, spec, path, errs):
    if spec is ANY:
        return
    if isinstance(spec, tuple):
        tag = spec[0]
        if tag == "opt":
            if obj is not None:
                _v(obj, spec[1], path, errs)
            return
        if tag == "nullable":
            if obj is not None:
                _v(obj, spec[1], path, errs)
            return
        if tag == "lit":
            if obj not in spec[1:]:
                errs.append(f"{path}: {obj!r} not in {list(spec[1:])!r}")
            return
        if tag == "any":
            return
        raise ValueError(f"bad spec tag {tag}")
    if spec is str:
        if not isinstance(obj, str):
            errs.append(f"{path}: expected string, got {type(obj).__name__}")
        return
    if spec is bool:
        if not isinstance(obj, bool):
            errs.append(f"{path}: expected bool, got {type(obj).__name__}")
        return
    if spec is int:
        if isinstance(obj, bool) or not isinstance(obj, int):
            errs.append(f"{path}: expected int, got {type(obj).__name__}")
        return
    if spec is float:
        if isinstance(obj, bool) or not isinstance(obj, (int, float)):
            errs.append(f"{path}: expected number, got {type(obj).__name__}")
        return
    if isinstance(spec, list):
        if not isinstance(obj, list):
            errs.append(f"{path}: expected array, got {type(obj).__name__}")
            return
        for i, item in enumerate(obj):
            _v(item, spec[0], f"{path}[{i}]", errs)
        return
    if isinstance(spec, dict):
        if not isinstance(obj, dict):
            errs.append(f"{path}: expected object, got {type(obj).__name__}")
            return
        for k, sub in spec.items():
            optional = isinstance(sub, tuple) and sub[0] == "opt"
            if k not in obj:
                if not optional:
                    errs.append(f"{path}.{k}: missing")
                continue
            if obj[k] is None and isinstance(sub, tuple) and sub[0] in ("opt", "nullable"):
                continue
            _v(obj[k], sub, f"{path}.{k}", errs)
        return
    raise ValueError(f"bad spec {spec!r}")


# ---------------------------------------------------------------------------
# OpenAI shapes (fields every compatible server must emit)

USAGE = {"prompt_tokens": int, "completion_tokens": int, "total_tokens": int,
         "prompt_tokens_details": opt({"cached_tokens": opt(int)})}

FINISH = lit("stop", "length", "tool_calls", "content_filter", "abort", "error")

TOOL_CALL = {"id": str, "type": lit("function"), "function": {"name": str, "arguments": str}}

TOP_LOGPROB = {"token": str, "logprob": float, "bytes": opt([int])}
LOGPROB_CONTENT = {"token": str, "logprob": float, "bytes": opt([int]), "top_logprobs": [TOP_LOGPROB]}

CHAT_COMPLETION = {
    "id": str,
    "object": lit("chat.completion"),
    "created": int,
    "model": str,
    "choices": [{
        "index": int,
        "message": {"role": lit("assistant"), "content": nullable(str),
                    "reasoning_content": opt(str), "reasoning": opt(str), "tool_calls": opt([TOOL_CALL])},
        "finish_reason": FINISH,
        "logprobs": opt({"content": nullable([LOGPROB_CONTENT])}),
    }],
    "usage": USAGE,
}

CHAT_CHUNK = {
    "id": str,
    "object": lit("chat.completion.chunk"),
    "created": int,
    "model": str,
    "choices": [{
        "index": int,
        "delta": {"role": opt(lit("assistant")), "content": opt(str), "reasoning_content": opt(str), "reasoning": opt(str),
                  "tool_calls": opt([{"index": int, "id": opt(str), "type": opt(lit("function")),
                                      "function": opt({"name": opt(str), "arguments": opt(str)})}])},
        "finish_reason": opt(FINISH),
        "logprobs": opt({"content": nullable([LOGPROB_CONTENT])}),
    }],
    "usage": opt(USAGE),
}

COMPLETION = {
    "id": str,
    "object": lit("text_completion"),
    "created": int,
    "model": str,
    "choices": [{
        "index": int, "text": str, "finish_reason": FINISH,
        "logprobs": opt({"tokens": [str], "token_logprobs": [float], "top_logprobs": opt([ANY]),
                         "text_offset": opt([int])}),
    }],
    "usage": USAGE,
}

MODELS = {"object": lit("list"), "data": [{"id": str, "object": lit("model"), "created": opt(int),
                                           "owned_by": opt(str)}]}

ERROR = {"error": {"message": str, "type": opt(str), "code": opt(ANY), "param": opt(ANY)}}

# ---------------------------------------------------------------------------
# Anthropic shapes

ANTH_USAGE = {"input_tokens": int, "output_tokens": int, "cache_read_input_tokens": opt(int),
              "cache_creation_input_tokens": opt(int)}

ANTH_MESSAGE = {
    "id": str,
    "type": lit("message"),
    "role": lit("assistant"),
    "model": str,
    "content": [{"type": lit("text", "thinking", "tool_use"), "text": opt(str), "thinking": opt(str),
                 "id": opt(str), "name": opt(str), "input": opt(ANY)}],
    "stop_reason": nullable(lit("end_turn", "max_tokens", "stop_sequence", "tool_use")),
    "stop_sequence": opt(str),
    "usage": ANTH_USAGE,
}

ANTH_EVENTS = ("message_start", "content_block_start", "content_block_delta", "content_block_stop",
               "message_delta", "message_stop", "ping")
