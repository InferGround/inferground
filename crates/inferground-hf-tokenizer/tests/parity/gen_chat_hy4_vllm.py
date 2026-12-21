"""Chat-template parity fixtures for Hy4 against the vLLM reference.

vLLM (the Hy4 reference frontend, its `hy_v4` tokenizer mode and
`HYV4Renderer`) renders each request on the local checkpoint's
`chat_template.jinja`, through the same path its OpenAI chat server takes:
`ChatCompletionRequest.build_chat_params`, `parse_chat_messages` and
`safe_apply_chat_template` (HF `apply_chat_template`, tokenized). The fixture
records the prompt text, its token ids (or the error vLLM raises) and the
reasoning state its `hy_v4` parser starts in, read from the prompt tokens.

The reference here is transformers 5.23.0 (the checkpoint's
generation_config names 5.24.0).

Run with the interpreter of the vLLM environment:
    IG_PARITY_HY4_DIR=/path/to/Hy4 $VLLM_VENV/bin/python -I gen_chat_hy4_vllm.py
Output: fixtures/chat_hy4_vllm.json (the secondary reference; SGLang is the primary one, gen_chat_hy4.py)
"""

import base64
import copy
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import common  # noqa: E402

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
        "description": "Search the web.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
            "required": ["query"],
        },
        "strict": True,
    },
}
DATE = {
    "type": "function",
    "function": {"name": "get_current_date", "parameters": {"type": "object", "properties": {}}},
}


def png_data_url(color):
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (28, 28), color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def call(id_, name, arguments):
    import json

    return {"id": id_, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}


def cases():
    hi = [{"role": "user", "content": "Hi"}]
    sys_hi = [{"role": "system", "content": "You are a helpful assistant."}] + hi
    multi = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "4", "reasoning_content": "Simple sum."},
        {"role": "user", "content": "\u90a3 3+3 \u5462\uff1f"},
    ]
    tool_turn = [
        {"role": "user", "content": "Weather in Paris and the date?"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "Need two tools.",
            "tool_calls": [call("c1", "get_weather", {"city": "Paris", "days": 2}), call("c2", "get_current_date", {})],
        },
        {"role": "tool", "tool_call_id": "c2", "content": "2026-11-28"},
        {"role": "tool", "tool_call_id": "c1", "content": "{\"temp\": 12}"},
    ]
    red, blue = png_data_url((255, 0, 0)), png_data_url((0, 0, 255))
    out = [
        ("plain", {"messages": hi}),
        ("system", {"messages": sys_hi}),
        ("system_empty", {"messages": [{"role": "system", "content": ""}] + hi}),
        ("two_systems", {"messages": sys_hi + [{"role": "system", "content": "Second."}]}),
        ("developer", {"messages": [{"role": "developer", "content": "Dev note."}] + hi}),
        ("multiturn", {"messages": multi}),
        ("multiturn_no_think", {"messages": multi, "chat_template_kwargs": {"reasoning_effort": "no_think"}}),
        ("multiturn_preserved", {"messages": multi, "chat_template_kwargs": {"preserved_thinking": True}}),
        ("no_think", {"messages": hi, "chat_template_kwargs": {"reasoning_effort": "no_think"}}),
        ("high_kwarg", {"messages": hi, "chat_template_kwargs": {"reasoning_effort": "high"}}),
        ("effort_high", {"messages": hi, "reasoning_effort": "high"}),
        ("effort_low", {"messages": hi, "reasoning_effort": "low"}),
        ("effort_none", {"messages": hi, "reasoning_effort": "none"}),
        ("kwarg_effort_bad", {"messages": hi, "chat_template_kwargs": {"reasoning_effort": "medium"}}),
        ("tools", {"messages": hi, "tools": [WEATHER, SEARCH]}),
        ("tools_system", {"messages": sys_hi, "tools": [WEATHER]}),
        ("tools_system_empty", {"messages": [{"role": "system", "content": ""}] + hi, "tools": [WEATHER]}),
        ("tools_no_think", {"messages": hi, "tools": [WEATHER], "chat_template_kwargs": {"reasoning_effort": "no_think"}}),
        ("tools_defer", {"messages": hi, "tools": [WEATHER, {"type": "function", "function": {**SEARCH["function"], "defer_loading": True}}]}),
        ("tool_choice_none", {"messages": hi, "tools": [WEATHER], "tool_choice": "none"}),
        ("tool_history", {"messages": tool_turn, "tools": [WEATHER, DATE]}),
        ("tool_history_not_preserved", {"messages": tool_turn, "tools": [WEATHER, DATE], "chat_template_kwargs": {"preserved_thinking": False}}),
        ("tool_history_no_tools", {"messages": tool_turn}),
        ("tool_history_then_answer", {"messages": tool_turn + [{"role": "assistant", "content": "Sunny, 12C."}, {"role": "user", "content": "Thanks"}], "tools": [WEATHER, DATE]}),
        ("tool_unicode_args", {"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": None, "tool_calls": [call("c9", "get_weather", {"city": "\u4e0a\u6d77", "unit": "c", "days": 3})]}, {"role": "tool", "tool_call_id": "c9", "content": "\u6674"}], "tools": [WEATHER]}),
        ("tool_nested_args", {"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "ok", "tool_calls": [call("c3", "search", {"query": "a \"b\"", "top_k": 5, "filters": {"lang": ["en", "zh"]}, "flag": True, "none": None})]}], "tools": [SEARCH]}),
        ("parts_text", {"messages": [{"role": "user", "content": [{"type": "text", "text": "Part one."}, {"type": "text", "text": "Part two."}]}]}),
        ("image_one", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": red}}, {"type": "text", "text": "What color?"}]}]}),
        ("image_after_text", {"messages": [{"role": "user", "content": [{"type": "text", "text": "Compare:"}, {"type": "image_url", "image_url": {"url": red}}, {"type": "image_url", "image_url": {"url": blue}}]}]}),
        ("image_two_turns", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": red}}, {"type": "text", "text": "A?"}]}, {"role": "assistant", "content": "Red."}, {"role": "user", "content": [{"type": "image_url", "image_url": {"url": blue}}, {"type": "text", "text": "B?"}]}]}),
        ("image_in_system", {"messages": [{"role": "system", "content": [{"type": "image_url", "image_url": {"url": red}}]}] + hi}),
        ("continue_final", {"messages": hi + [{"role": "assistant", "content": "Hello"}], "continue_final_message": True, "add_generation_prompt": False}),
        ("last_assistant_closed", {"messages": hi + [{"role": "assistant", "content": "Hello"}]}),
        ("no_generation_prompt", {"messages": hi, "add_generation_prompt": False}),
        ("raw_last_assistant", {"messages": hi + [{"role": "assistant", "content": "Par"}], "add_generation_prompt": False, "chat_template_kwargs": {"raw_last_assistant": True}}),
        ("add_vision_id", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": red}}, {"type": "text", "text": "?"}]}], "chat_template_kwargs": {"add_vision_id": True}}),
        ("unknown_role", {"messages": hi + [{"role": "observer", "content": "note"}]}),
        ("reasoning_field", {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "reasoning": "r1", "reasoning_content": "r2"}, {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2", "reasoning_content": "r3"}]}),
        ("special_text", {"messages": [{"role": "user", "content": "Say <think:opensource> and </tool_calls:opensource> literally."}]}),
        ("tool_results_without_ids", {"messages": tool_turn[:2] + [{"role": "tool", "content": "second"}, {"role": "tool", "content": "first"}], "tools": [WEATHER, DATE]}),
        ("tool_results_duplicate_ids", {"messages": tool_turn[:2] + [{"role": "tool", "tool_call_id": "c1", "content": "a"}, {"role": "tool", "tool_call_id": "c1", "content": "b"}], "tools": [WEATHER, DATE]}),
        ("tool_result_parts", {"messages": tool_turn[:2] + [{"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "x"}, {"type": "text", "text": "y"}]}, {"role": "tool", "tool_call_id": "c2", "content": "z"}], "tools": [WEATHER, DATE]}),
        ("tool_choice_named", {"messages": hi, "tools": [WEATHER, SEARCH], "tool_choice": {"type": "function", "function": {"name": "search"}}}),
        ("tool_choice_required", {"messages": hi, "tools": [WEATHER], "tool_choice": "required"}),
        ("effort_xhigh", {"messages": hi, "reasoning_effort": "xhigh"}),
        ("effort_max", {"messages": hi, "reasoning_effort": "max"}),
        ("effort_minimal", {"messages": hi, "reasoning_effort": "minimal"}),
        ("effort_medium", {"messages": hi, "reasoning_effort": "medium"}),
        ("effort_both", {"messages": hi, "reasoning_effort": "none", "chat_template_kwargs": {"reasoning_effort": "high"}}),
        ("image_with_tools", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": red}}, {"type": "text", "text": "Weather here?"}]}], "tools": [WEATHER]}),
        ("tool_args_string", {"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "", "tool_calls": [call("c4", "get_weather", {"city": "Rome"})]}, {"role": "tool", "tool_call_id": "c4", "content": "ok"}, {"role": "user", "content": "and?"}], "tools": [WEATHER], "chat_template_kwargs": {"reasoning_effort": "no_think"}}),
        # `parameters` left out (optional), or null.
        ("tools_no_parameters", {"messages": hi, "tools": [{"type": "function", "function": {"name": "clock", "description": "Current time."}}, WEATHER]}),
        ("tools_null_parameters", {"messages": hi, "tools": [{"type": "function", "function": {"name": "clock", "parameters": None}}]}),
        ("tools_no_parameters_required", {"messages": hi, "tools": [{"type": "function", "function": {"name": "clock"}}], "tool_choice": "required"}),
    ]
    return [(name, {"model": "hy4", **req}) for name, req in out]


def reasoning_start(ids, tok, start_id, end_id):
    """vLLM `last_reasoning_boundary`: the last think tag before any other
    special token, scanning back from the end of the prompt."""
    special = set(tok.all_special_ids)
    for i in reversed(ids):
        if i == start_id:
            return True
        if i == end_id:
            return False
        if i in special:
            return False
    return False


def main():
    from vllm.config import ModelConfig, VllmConfig
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.renderers.registry import renderer_from_config
    import transformers
    import vllm

    d = os.environ.get("IG_PARITY_HY4_DIR")
    if not d:
        raise SystemExit("set IG_PARITY_HY4_DIR to the Hy4 checkpoint directory")
    mc = ModelConfig(model=d, tokenizer=d)
    renderer = renderer_from_config(VllmConfig(model_config=mc))
    tok = renderer.get_tokenizer()
    start_id = tok.convert_tokens_to_ids("<think:opensource>")
    end_id = tok.convert_tokens_to_ids("</think:opensource>")
    out = []
    for name, req in cases():
        case = {"name": name, "request": copy.deepcopy(req)}
        try:
            request = ChatCompletionRequest(**req)
            # OnlineRenderer.render_chat / preprocess_chat, with the server's
            # defaults (no --exclude-tools-when-tool-choice-none, no
            # reasoning_effort_map, no default chat template kwargs).
            tool_dicts = None if request.tools is None else [t.model_dump() for t in request.tools]
            params = request.build_chat_params(None, "auto").with_defaults(
                {"tools": tool_dicts, "tokenize": False},
                default_media_io_kwargs=None,
                default_mm_processor_kwargs=None,
            )
            _, prompt = renderer.render_messages(request.messages, params)
            (prompt,) = renderer.tokenize_prompts([prompt], request.build_tok_params(mc))
            ids = prompt["prompt_token_ids"]
            case["prompt"] = tok.decode(ids)
            case["token_count"] = len(ids)
            case["token_sha256"] = common.ids_sha256(ids)
            case["force_reasoning"] = reasoning_start(ids, tok, start_id, end_id)
        except Exception as error:  # noqa: BLE001
            case["error"] = f"{type(error).__name__}: {str(error)[:200]}"
        out.append(case)
        print(name, "ERROR " + case["error"] if "error" in case else case["token_count"])
    common.write_fixture(
        "chat_hy4_vllm.json",
        {
            "reference": f"vLLM {vllm.__version__} HYV4Renderer, transformers {transformers.__version__} "
            "(the checkpoint's generation_config names 5.24.0)",
            "tokenizer_sha256": common.file_sha256(os.path.join(d, "tokenizer.json")),
            "chat_template_sha256": common.file_sha256(os.path.join(d, "chat_template.jinja")),
            "config": {"architectures": mc.architectures},
            "cases": out,
        },
        ascii=True,
    )


if __name__ == "__main__":
    main()
