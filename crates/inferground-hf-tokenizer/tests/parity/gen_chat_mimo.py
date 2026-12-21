"""Chat-template parity fixtures for MiMo-V2.6-Flash against SGLang 0.5.23.

The MiMo reference launch runs `--reasoning-parser mimo --tool-call-parser
mimo`. SGLang renders each request on the local checkpoint's own chat template
through `OpenAIServingChat._process_messages`, after the steps
`_convert_to_internal_request` runs first. Per request the fixture records the
prompt text, its token ids (or the error SGLang raises), the reasoning state
(`_get_reasoning_from_request`), `skip_special_tokens` and the stop strings.
Media parts are out of scope (the MiMo server refuses them for now).

Run with the interpreter of the SGLang 0.5.23 environment:
    IG_PARITY_MIMO_DIR=/path/to/MiMo $SGLANG_VENV/bin/python -I gen_chat_mimo.py
Output: fixtures/chat_mimo.json
"""

import copy
import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import common  # noqa: E402


def gen_parsers_tools():
    """`gen_parsers.TOOLS`, read without importing SGLang (the vLLM generator
    shares these cases)."""
    import ast

    source = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gen_parsers.py")).read()
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "TOOLS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise SystemExit("gen_parsers.py has no TOOLS")


TOOLS = gen_parsers_tools()

PARSERS = {"reasoning_parser": "mimo", "tool_call_parser": "mimo"}


def cases():
    hi = [{"role": "user", "content": "Hi"}]
    sys_hi = [{"role": "system", "content": "You are a helpful assistant."}] + hi
    multi = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "4", "reasoning_content": "Add two and two."},
        {"role": "user", "content": "And 3+3?"},
    ]
    multi_no_reasoning = [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "4"},
        {"role": "user", "content": "Thanks!"},
    ]
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris", "days": 3})},
    }
    round_trip = [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "", "reasoning_content": "Use the tool.", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp\": 21}"},
    ]
    two_calls = [
        {"role": "user", "content": "Weather in Paris and Rome, then ping."},
        {
            "role": "assistant",
            "content": "Checking.",
            "tool_calls": [
                call,
                {"id": "call_2", "type": "function", "function": {"name": "ping", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        {"role": "tool", "tool_call_id": "call_2", "content": "pong"},
        {"role": "user", "content": "Summarize."},
    ]
    raw_args = [
        {"role": "user", "content": "Search."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c", "type": "function", "function": {"name": "search", "arguments": "not json"}}],
        },
        {"role": "tool", "tool_call_id": "c", "content": "ok"},
    ]
    typed_args = [
        {"role": "user", "content": "Search."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c",
                    "type": "function",
                    "function": {
                        "name": "search",
                        "arguments": json.dumps(
                            {"query": "a <b> & c", "top_k": 5, "filters": {"lang": "zh"}, "tags": ["x", "y"], "exact": True}
                        ),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c", "content": "ok"},
    ]
    zh = [{"role": "user", "content": "\u4f60\u597d\uff0c\u4eca\u5929\u5929\u6c14\u600e\u4e48\u6837\uff1f \U0001f600"}]
    parts = [{"role": "user", "content": [{"type": "text", "text": "Part one."}, {"type": "text", "text": "Part two."}]}]
    out = []

    def add(name, messages, **extra):
        out.append((name, {"model": "m", "messages": copy.deepcopy(messages), **extra}))

    def thinking_variants(name, messages, **extra):
        add(name, messages, **extra)
        add(name + ".think_on", messages, chat_template_kwargs={"enable_thinking": True}, **extra)
        add(name + ".think_off", messages, chat_template_kwargs={"enable_thinking": False}, **extra)

    thinking_variants("single", hi)
    thinking_variants("system", sys_hi)
    thinking_variants("multi_turn", multi)
    add("multi_turn_no_reasoning", multi_no_reasoning)
    thinking_variants("zh_emoji", zh)
    add("parts", parts)
    thinking_variants("tools", sys_hi, tools=TOOLS)
    add("tools.no_system", hi, tools=TOOLS)
    add("tools.auto", hi, tools=TOOLS, tool_choice="auto")
    add("tools.none", hi, tools=TOOLS, tool_choice="none")
    add("tools.required", hi, tools=TOOLS, tool_choice="required")
    add("tools.named", hi, tools=TOOLS, tool_choice={"type": "function", "function": {"name": "search"}})
    thinking_variants("round_trip", round_trip, tools=TOOLS)
    add("two_calls", two_calls, tools=TOOLS)
    add("raw_args", raw_args, tools=TOOLS)
    add("typed_args", typed_args, tools=TOOLS)
    add("developer", [{"role": "developer", "content": "Answer in French."}] + hi)
    add("unknown_role", [{"role": "narrator", "content": "x"}] + hi)
    add("trailing_assistant", hi + [{"role": "assistant", "content": "Hello"}])
    add("continue_final", hi + [{"role": "assistant", "content": "Hello"}], continue_final_message=True)
    add("continue_final.think_off", hi + [{"role": "assistant", "content": "Hello"}],
        continue_final_message=True, chat_template_kwargs={"enable_thinking": False})
    add("effort_high", hi, reasoning_effort="high")
    add("effort_none", hi, reasoning_effort="none")
    add("kwargs_thinking_string", hi, chat_template_kwargs={"enable_thinking": "true"})
    add("kwargs_thinking_alias", hi, chat_template_kwargs={"thinking": False})
    add("separate_reasoning_off", hi, separate_reasoning=False)
    add("json_object", hi, response_format={"type": "json_object"})
    add("tool_message_list", [
        {"role": "user", "content": "Ping."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "p", "type": "function", "function": {"name": "ping", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "p", "content": [{"type": "text", "text": "pong"}]},
    ], tools=TOOLS)
    # `parameters` left out (optional), or null.
    clock = {"type": "function", "function": {"name": "clock", "description": "Current time."}}
    clock_null = {"type": "function", "function": {"name": "clock", "parameters": None}}
    add("tools.no_parameters", hi, tools=[clock] + TOOLS)
    add("tools.null_parameters", hi, tools=[clock_null])
    add("tools.no_parameters.required", hi, tools=[clock], tool_choice="required")
    return out


def serving_chat(d, tok):
    from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
    from sglang.srt.parser.template_manager import TemplateManager

    try:
        from sglang.srt.runtime_context import get_context

        get_context().override_server_args(**PARSERS).install()
    except ImportError:
        pass
    config = json.loads(open(os.path.join(d, "config.json")).read())
    hf_config = SimpleNamespace(
        model_type=config.get("model_type"), architectures=config["architectures"], to_dict=lambda: config
    )
    model_config = SimpleNamespace(
        is_multimodal="vision_config" in config,
        hf_config=hf_config,
        get_default_sampling_params=lambda: {},
        vocab_size=config.get("vocab_size", len(tok)),
        context_len=config.get("max_position_embeddings"),
    )
    server_args = SimpleNamespace(**PARSERS)
    manager = SimpleNamespace(
        tokenizer=tok,
        processor=None,
        model_path=d,
        model_config=model_config,
        image_token_id=config.get("image_token_id"),
        server_args=server_args,
        config_value=PARSERS.get,
    )
    templates = TemplateManager()
    templates.load_chat_template(manager, None, d)
    return OpenAIServingChat(manager, templates), templates


def main():
    from transformers import AutoTokenizer
    import sglang
    import transformers

    d = os.environ.get("IG_PARITY_MIMO_DIR")
    if not d:
        raise SystemExit("set IG_PARITY_MIMO_DIR to the MiMo checkpoint directory")
    tok = AutoTokenizer.from_pretrained(d, local_files_only=True, trust_remote_code=True)
    server, templates = serving_chat(d, tok)
    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

    out = []
    for name, req in cases():
        case = {"name": name, "request": copy.deepcopy(req)}
        try:
            request = ChatCompletionRequest(**copy.deepcopy(req))
            invalid = server._validate_request(request)
            if invalid:
                raise ValueError(invalid)
            effort = request.chat_template_kwargs.pop("reasoning_effort", None) if request.chat_template_kwargs else None
            if effort is not None:
                request.reasoning_effort = effort
            result = server._process_messages(request, True)
            ids = result.prompt_ids
            if isinstance(ids, str):
                ids = tok.encode(ids, add_special_tokens=False)
            ids = list(ids)
            case["prompt"] = result.prompt
            case["token_count"] = len(ids)
            case["token_sha256"] = common.ids_sha256(ids)
            case["token_ids"] = ids if len(ids) <= 64 else None
            case["force_reasoning"] = bool(templates.force_reasoning or server._get_reasoning_from_request(request))
            case["skip_special_tokens"] = request.skip_special_tokens
            case["stop"] = result.stop
            constraint = result.tool_call_constraint
            case["tool_call_constraint"] = constraint[0] if constraint else None
        except Exception as error:  # noqa: BLE001 - the fixture records SGLang's rejection
            case["error"] = f"{type(error).__name__}: {str(error)[:300]}"
        out.append(case)
        print(name, "ERROR " + case["error"] if "error" in case else case["token_count"])
    common.write_fixture(
        "chat_mimo.json",
        {
            "family": "mimo",
            "reference": f"SGLang {sglang.__version__}, transformers {transformers.__version__}",
            "parsers": PARSERS,
            "template_force_reasoning": bool(templates.force_reasoning),
            "reasoning_config": repr(templates.reasoning_config),
            "tokenizer_sha256": common.file_sha256(os.path.join(d, "tokenizer.json")),
            "chat_template_sha256": common.file_sha256(os.path.join(d, "chat_template.jinja")),
            "config": {"architectures": json.load(open(os.path.join(d, "config.json")))["architectures"]},
            "cases": out,
        },
        ascii=True,
    )


if __name__ == "__main__":
    main()
