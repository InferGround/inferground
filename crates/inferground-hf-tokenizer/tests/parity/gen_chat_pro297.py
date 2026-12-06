"""DeepSeek-V4 response_format fixtures from the Pro reference, SGLang 297e54fd
(0.5.23 dev, deepseek-recipe 0.2.0), whose chat path puts a json_schema
response_format's schema in the prompt; 0.5.22 (`gen_chat.py`) leaves it out.

The cases avoid the other known 297e54fd differences: V4 runs with thinking
off (297e54fd adds an effort preamble the Pro checkpoint's own encoder does
not), only V4.1 offers tools, and no case has multi-part text, a developer
message or a named tool_choice.

Run under the 297e54fd venv: python -I gen_chat_pro297.py deepseek_v4 deepseek_v41
Output: fixtures/chat_rf297_<family>.json
"""

import copy
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import gen_chat  # noqa: E402,F401 - stubs the serving config the chat path reads

from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest  # noqa: E402
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat  # noqa: E402
from sglang.srt.parser.template_manager import TemplateManager  # noqa: E402

SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string", "description": "\u57ce\u5e02\u540d"}, "days": {"type": "integer"}},
    "required": ["city"],
}
NESTED = {
    "type": "object",
    "$defs": {"place": {"type": "object", "properties": {"lat": {"type": "number"}, "lon": {"type": "number"}}}},
    "properties": {
        "places": {"type": "array", "items": {"$ref": "#/$defs/place"}, "minItems": 1},
        "note": {"type": ["string", "null"], "description": 'a/b "q" é'},
        "ratio": {"type": "number", "minimum": 1.0, "maximum": 2.5},
        "ok": {"type": "boolean", "default": False},
    },
    "additionalProperties": False,
}
WEATHER = {
    "type": "function",
    "function": {"name": "get_weather", "description": "Get the weather of a city.", "parameters": SCHEMA},
}


def js(schema=SCHEMA, **extra):
    return {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema, **extra}}


JO = {"type": "json_object"}
U = lambda text: {"role": "user", "content": text}
A = lambda text: {"role": "assistant", "content": text}
S = lambda text: {"role": "system", "content": text}


def cases(family):
    def case(name, messages, thinking=False, **request):
        body = {"model": "m", "messages": messages, "chat_template_kwargs": {"thinking": thinking}, **request}
        return {"name": name, "request": body}

    out = [
        case("rf_schema", [U("Weather in Berlin?")], response_format=js()),
        case("rf_schema_described", [U("Weather in Berlin?")], response_format=js(description="the answer")),
        case("rf_schema_strict_false", [U("Weather in Berlin?")], response_format=js(strict=False)),
        case("rf_schema_nested", [U("Places?")], response_format=js(NESTED)),
        case("rf_schema_scalar", [U("A ratio?")], response_format=js({"type": "number", "minimum": 1.0})),
        case("rf_schema_system", [S("Be brief."), U("Weather in Berlin?")], response_format=js()),
        case("rf_schema_tools_none", [U("Weather in Berlin?")], response_format=js(), tools=[WEATHER], tool_choice="none"),
        case("rf_schema_multiturn", [U("Weather in Berlin?"), A('{"city": "Berlin"}'), U("And Paris?")], response_format=js()),
        case("rf_schema_continue", [U("Weather in Berlin?"), A('{"city": "Be')], response_format=js(), continue_final_message=True),
        case("rf_text", [U("Weather in Berlin?")], response_format={"type": "text"}),
        case("rf_object", [U("Describe a fruit as a JSON object.")], response_format=JO),
        case("rf_object_system", [S("Be brief."), U("Describe a fruit as a JSON object.")], response_format=JO),
        case("rf_object_empty_system", [S(""), U("Describe a fruit as a JSON object.")], response_format=JO),
        case("rf_object_multiturn", [U("A fruit as JSON?"), A('{"name": "apple"}'), U("And a pear?")], response_format=JO),
        case("rf_object_tools_none", [U("Weather in Berlin as JSON?")], response_format=JO, tools=[WEATHER], tool_choice="none"),
        case("rf_object_continue", [U("A fruit as JSON?"), A('{"na')], response_format=JO, continue_final_message=True),
    ]
    # 297e54fd renders V4 tools in the client's key order without `strict`
    # (0.5.22: sorted keys, `"strict": false`); V4.1 tools as 0.5.22 does.
    # No case has a developer message: 297e54fd renders it as system text
    # (on V4 moved into the leading system message), 0.5.22 as a user turn.
    if family == "deepseek_v41":
        out += [
            case("rf_schema_tools", [U("Weather in Berlin?")], response_format=js(), tools=[WEATHER]),
            case("rf_schema_system_tools", [S("Be brief."), U("Weather in Berlin?")], response_format=js(), tools=[WEATHER]),
            case("rf_schema_thinking", [U("Weather in Berlin?")], thinking=True, response_format=js()),
            case("rf_schema_thinking_effort", [U("Weather in Berlin?")], thinking=True, reasoning_effort="high", response_format=js()),
            case("rf_schema_thinking_system", [S("Be brief."), U("Weather in Berlin?")], thinking=True, response_format=js()),
            case("rf_object_tools", [U("Weather in Berlin as JSON?")], response_format=JO, tools=[WEATHER]),
            case("rf_object_thinking", [U("A fruit as JSON?")], thinking=True, response_format=JO),
            case("rf_object_thinking_effort", [U("A fruit as JSON?")], thinking=True, reasoning_effort="high", response_format=JO),
        ]
    return out


class Tokenizer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)


def serving_chat(family, tokenizer):
    """The real __init__ against a stub TokenizerManager."""
    path = common.MODEL_DIRS[family]
    info = common.checkpoint_info(family)
    hf_config = SimpleNamespace(
        model_type=info["config"].get("model_type"),
        architectures=info["config"].get("architectures"),
        to_dict=lambda: {},
    )
    cfg = {"tool_call_parser": common.TOOL_PARSERS[family], "reasoning_parser": common.REASONING_PARSERS[family]}
    manager = SimpleNamespace(
        tokenizer=tokenizer,
        processor=None,
        model_path=path,
        model_config=SimpleNamespace(is_multimodal=False, hf_config=hf_config, get_default_sampling_params=lambda: None),
        image_token_id=None,
        config_value=lambda key: cfg.get(key),
        server_args=SimpleNamespace(),
    )
    template = TemplateManager()
    template.load_chat_template(manager, None, path)
    return OpenAIServingChat(manager, template)


def generate(family):
    tok = Tokenizer(common.load_hf_tokenizer(family))
    server = serving_chat(family, tok)
    results = []
    for case in cases(family):
        entry = {"name": case["name"], "request": case["request"]}
        try:
            request = ChatCompletionRequest(**copy.deepcopy(case["request"]))
            invalid = server._validate_request(request)
            if invalid:
                raise ValueError(invalid)
            result = server._process_messages(request, False)
            ids = list(result.prompt_ids)
            # Token-first encoding: the prompt text is the ids' decoding.
            entry["prompt"] = tok.decode(ids, skip_special_tokens=False)
            entry["prefix"] = ""
            entry["token_count"] = len(ids)
            entry["token_sha256"] = common.ids_sha256(ids)
            entry["token_ids"] = ids if len(ids) <= 64 else None
            entry["force_reasoning"] = bool(server._get_reasoning_from_request(request))
        except Exception as error:  # noqa: BLE001 - the fixture records the rejection
            entry["error"] = f"{type(error).__name__}: {error}"
        results.append(entry)
    common.write_fixture(
        f"chat_rf297_{family}.json",
        {"family": family, "sglang": common.sglang_version(), **common.checkpoint_info(family), "cases": results},
    )


if __name__ == "__main__":
    for family in sys.argv[1:] or ["deepseek_v4", "deepseek_v41"]:
        generate(family)
