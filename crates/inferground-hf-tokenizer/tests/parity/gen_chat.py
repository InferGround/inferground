"""Chat-template parity fixtures: SGLang 0.5.22's OpenAIServingChat renders
each request on the local checkpoint; the fixture records the prompt text and
its token ids (or the error SGLang raises).

Output: fixtures/chat_<family>.json
"""

import copy
import os
import sys
from collections import OrderedDict
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402


from sglang.srt.entrypoints.openai import chat_encoding
from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.parser.template_manager import TemplateManager
import sglang.srt.entrypoints.openai.serving_chat as serving_chat_module
import sglang.srt.parser.template_manager as template_manager_module

# The serving config the chat path reads, at ServerArgs defaults; resolving a
# real ServerArgs needs a GPU.
_SERVING = SimpleNamespace(
    default_chat_template_kwargs=None,
    trust_request_chat_template=False,
    allow_auto_truncate=False,
    hf_chat_template_name=None,
    enable_cache_report=False,
    return_input_ids=False,
    return_output_ids=False,
    incremental_streaming_output=False,
    stream_response_default_include_usage=False,
)
_MODEL = SimpleNamespace(revision=None, context_length=None)
serving_chat_module.get_serving = lambda: _SERVING
serving_chat_module.get_model = lambda: _MODEL
template_manager_module.get_serving = lambda: _SERVING

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather of a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "\u57ce\u5e02\u540d"},
                "days": {"type": "integer"},
                "unit": {"type": "string", "enum": ["c", "f"]},
            },
            "required": ["city"],
        },
    },
}
SEARCH = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Search the web 🔍",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "top_k": {"type": "number"}},
        },
    },
}
CALL = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city": "\u5317\u4eac", "days": 2}'},
}

U = lambda text: {"role": "user", "content": text}
A = lambda text, **kw: {"role": "assistant", "content": text, **kw}
S = lambda text: {"role": "system", "content": text}
TOOL = lambda text, tid="call_1": {"role": "tool", "content": text, "tool_call_id": tid}

CODE = "def add(a, b):\n    return a + b  # \u52a0\u6cd5\n\nprint(add(1, 2))\n"


def cases():
    base = [
        ("single", {"messages": [U("Hi")]}),
        ("single_zh_emoji", {"messages": [U("\u4f60\u597d\uff0c\u4eca\u5929\u5929\u6c14\u600e\u4e48\u6837\uff1f☀️🌧️")]}),
        ("code", {"messages": [U("Explain:\n```python\n" + CODE + "```")]}),
        ("system", {"messages": [S("Be terse."), U("Hi")]}),
        (
            "multi_turn",
            {"messages": [U("Hi"), A("Hello! \u6709\u4ec0\u4e48\u53ef\u4ee5\u5e2e\u4f60\uff1f"), U("\u8bb2\u4e2a\u7b11\u8bdd")]},
        ),
        (
            "multi_turn_reasoning",
            {
                "messages": [
                    U("1+1?"),
                    A("2", reasoning_content="Simple arithmetic."),
                    U("2+2?"),
                ]
            },
        ),
        ("parts", {"messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}, {"type": "text", "text": "world"}]}]}),
        ("tools", {"messages": [U("\u5317\u4eac\u5929\u6c14\uff1f")], "tools": [WEATHER, SEARCH]}),
        ("tools_auto", {"messages": [U("\u5317\u4eac\u5929\u6c14\uff1f")], "tools": [WEATHER], "tool_choice": "auto"}),
        ("tools_none", {"messages": [U("\u5317\u4eac\u5929\u6c14\uff1f")], "tools": [WEATHER], "tool_choice": "none"}),
        ("tools_required", {"messages": [U("\u5317\u4eac\u5929\u6c14\uff1f")], "tools": [WEATHER, SEARCH], "tool_choice": "required"}),
        (
            "tools_named",
            {
                "messages": [U("\u5317\u4eac\u5929\u6c14\uff1f")],
                "tools": [WEATHER, SEARCH],
                "tool_choice": {"type": "function", "function": {"name": "search"}},
            },
        ),
        (
            "tool_round_trip",
            {
                "messages": [
                    S("You can call tools."),
                    U("\u5317\u4eac\u5929\u6c14\uff1f"),
                    A("", tool_calls=[CALL]),
                    TOOL('{"temp": 21, "sky": "\u6674"}'),
                ],
                "tools": [WEATHER],
            },
        ),
        (
            "tool_round_trip_two_calls",
            {
                "messages": [
                    U("Weather in A and B?"),
                    A(
                        "Checking.",
                        tool_calls=[
                            {**CALL, "id": "c1", "function": {"name": "get_weather", "arguments": '{"city": "A"}'}},
                            {**CALL, "id": "c2", "function": {"name": "get_weather", "arguments": '{"city": "B", "days": 3}'}},
                        ],
                    ),
                    TOOL("sunny", "c1"),
                    TOOL("rain", "c2"),
                    U("Thanks"),
                ],
                "tools": [WEATHER],
            },
        ),
        ("continue_final", {"messages": [U("Write a haiku"), A("Autumn moon")], "continue_final_message": True}),
        ("trailing_assistant", {"messages": [U("Hi"), A("Partial")]}),
    ]
    out = []
    for name, req in base:
        req = {"model": "m", **req}
        out.append({"name": name, "request": req})
        for label, kwargs in [
            ("thinking_on", {"thinking": True, "enable_thinking": True}),
            ("thinking_off", {"thinking": False, "enable_thinking": False}),
        ]:
            out.append(
                {
                    "name": f"{name}.{label}",
                    "request": {**copy.deepcopy(req), "chat_template_kwargs": kwargs},
                }
            )
    for effort in ["low", "high", "max"]:
        out.append(
            {
                "name": f"effort_{effort}",
                "request": {"model": "m", "messages": [U("Hi")], "reasoning_effort": effort},
            }
        )
        out.append(
            {
                "name": f"effort_{effort}.thinking_on",
                "request": {
                    "model": "m",
                    "messages": [U("Hi")],
                    "reasoning_effort": effort,
                    "chat_template_kwargs": {"thinking": True},
                },
            }
        )
    out.append({"name": "special_token_text", "request": {"model": "m", "messages": [U("<think>x</think><|user|><\uff5cUser\uff5c>")]}})
    return out


class RecordingTokenizer:
    """Records the text the serving path renders and encodes."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.rendered = []
        self.encoded = []

    def clear(self):
        self.rendered.clear()
        self.encoded.clear()

    def prompt_and_prefix(self):
        """The rendered prompt, and the continuation prefix encoded after it."""
        texts = self.rendered + self.encoded
        prompt = texts[0] if texts else None
        rest = [t for t in self.encoded if t != prompt]
        return prompt, rest[-1] if rest else ""

    def encode(self, text, **kwargs):
        self.encoded.append(text)
        return self.tokenizer.encode(text, **kwargs)

    def apply_chat_template(self, *args, **kwargs):
        if not kwargs.get("tokenize"):
            text = self.tokenizer.apply_chat_template(*args, **kwargs)
            self.rendered.append(text)
            return text
        return self.tokenizer.apply_chat_template(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)


def serving_chat(family, tokenizer):
    path = common.MODEL_DIRS[family]
    info = common.checkpoint_info(family)
    hf_config = SimpleNamespace(
        model_type=info["config"].get("model_type"),
        architectures=info["config"].get("architectures"),
        to_dict=lambda: {},
    )
    server = object.__new__(OpenAIServingChat)
    server.tokenizer_manager = SimpleNamespace(
        tokenizer=tokenizer,
        processor=None,
        model_path=path,
        model_config=SimpleNamespace(is_multimodal=False, hf_config=hf_config),
        image_token_id=None,
    )
    server.template_manager = TemplateManager()
    server.template_manager.load_chat_template(server.tokenizer_manager, None, path)
    server.tool_call_parser = common.TOOL_PARSERS[family]
    server.reasoning_parser = common.REASONING_PARSERS[family]
    from sglang.srt.parser.reasoning_parser import ReasoningParser

    server._reasoning_detector = ReasoningParser(
        model_type=server.reasoning_parser, stream_reasoning=True, tokenizer=tokenizer
    ).detector
    server.default_chat_template_kwargs = {}
    server.is_gpt_oss = server.is_gemma4 = server.is_minimax_m3 = False
    server.chat_encoding_spec = chat_encoding.resolve_chat_encoding_spec(
        hf_config=hf_config, tokenizer=tokenizer, tool_call_parser=server.tool_call_parser
    )
    server.supports_inline_system = server._resolve_inline_system_support()
    server._dsv4_reasoning_effort_profile = (
        chat_encoding.resolve_dsv4_reasoning_effort_profile(model_path=path)
        if server.chat_encoding_spec == "dsv4"
        else None
    )
    server._inkling_default_reasoning_effort = None
    server._dsv41_default_reasoning_effort = (
        chat_encoding.default_dsv41_reasoning_effort_from_env(None)
        if server.chat_encoding_spec == "dsv41"
        else None
    )
    server._response_parser = None
    server._tokenizer_auto_adds_specials = len(tokenizer.encode("")) > 0
    server._prompt_text_round_trip_is_lossy = server._probe_prompt_text_round_trip()
    server._chat_template_cache = OrderedDict()
    return server


def generate(family):
    tok = RecordingTokenizer(common.load_hf_tokenizer(family))
    server = serving_chat(family, tok)
    results = []
    for case in cases():
        tok.clear()
        entry = {"name": case["name"], "request": case["request"]}
        try:
            request = ChatCompletionRequest(**copy.deepcopy(case["request"]))
            invalid = server._validate_request(request)
            if invalid:
                raise ValueError(invalid)
            # `_convert_to_internal_request`: the kwargs effort replaces the request's.
            if request.chat_template_kwargs:
                effort = request.chat_template_kwargs.pop("reasoning_effort", None)
                if effort is not None:
                    request.reasoning_effort = effort
            result = server._process_messages(request, False)
            entry["stop"] = result.stop
            constraint = result.tool_call_constraint
            entry["tool_call_constraint"] = constraint[0] if constraint else None
            ids = list(result.prompt_ids)
            # `_append_assistant_prefix_to_prompt_ids` encodes the prefix on its own.
            entry["prompt"], entry["prefix"] = tok.prompt_and_prefix()
            entry["token_count"] = len(ids)
            entry["token_sha256"] = common.ids_sha256(ids)
            entry["token_ids"] = ids if len(ids) <= 64 else None
            entry["force_reasoning"] = bool(
                server.template_manager.force_reasoning or server._get_reasoning_from_request(request)
            )
        except Exception as error:  # noqa: BLE001 - the fixture records SGLang's rejection
            entry["error"] = f"{type(error).__name__}: {error}"
        results.append(entry)
    common.write_fixture(
        f"chat_{family}.json",
        {
            "family": family,
            "sglang": common.sglang_version(),
            "chat_encoding_spec": server.chat_encoding_spec,
            **common.checkpoint_info(family),
            "cases": results,
        },
    )


if __name__ == "__main__":
    for family in sys.argv[1:] or list(common.MODEL_DIRS):
        generate(family)
