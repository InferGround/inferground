"""Chat-template parity fixtures for Hy4 against its primary reference, SGLang.

SGLang 74c6c8e (the Hy4 reference launch, `--reasoning-parser auto
--tool-call-parser auto`) renders each request on the local checkpoint through
`OpenAIServingChat._process_messages`, after the steps
`_convert_to_internal_request` runs first. The fixture records what `auto`
resolves to on this checkpoint, and per request the prompt text, its token ids
(or the error SGLang raises), the reasoning state, `skip_special_tokens`, the
normalized `reasoning_effort` and the image order. The request cases are the
ones `gen_chat_hy4_vllm.py` (the secondary, vLLM reference) uses.

The reference here is transformers 5.19.0 from the SGLang environment.

Run with the interpreter of the SGLang environment:
    IG_PARITY_HY4_DIR=/path/to/Hy4 $SGLANG_VENV/bin/python -I gen_chat_hy4.py
Output: fixtures/chat_hy4.json
"""

import copy
import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import common  # noqa: E402
from gen_chat_hy4_vllm import cases  # noqa: E402


def auto_parsers(tok):
    """`resolve_auto_parsers` on the checkpoint's template and tokenizer."""
    from sglang.srt.parser import template_detection as td

    force, config = td.detect_reasoning_pattern(tok.chat_template)
    ctx = td.build_detection_context(tok.chat_template, tok, config, force)
    return {
        "reasoning_parser": td.match_rules(ctx, td.REASONING_PARSER_RULES, "reasoning parser"),
        "tool_call_parser": td.match_rules(ctx, td.TOOL_CALL_PARSER_RULES, "tool-call parser"),
        "reasoning_config": repr(config),
    }


def serving_chat(d, tok, parsers):
    from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
    from sglang.srt.parser.template_manager import TemplateManager
    from sglang.srt.runtime_context import get_context

    get_context().override_server_args(
        reasoning_parser=parsers["reasoning_parser"], tool_call_parser=parsers["tool_call_parser"]
    ).install()
    config = json.loads(open(os.path.join(d, "config.json")).read())
    hf_config = SimpleNamespace(
        model_type=config.get("model_type"), architectures=config["architectures"], to_dict=lambda: config
    )
    model_config = SimpleNamespace(
        is_multimodal=True,
        hf_config=hf_config,
        get_default_sampling_params=lambda: {},
        vocab_size=config.get("vocab_size", len(tok)),
        context_len=config.get("max_position_embeddings"),
    )
    values = {k: parsers[k] for k in ("reasoning_parser", "tool_call_parser")}
    manager = SimpleNamespace(
        tokenizer=tok,
        processor=None,
        model_path=d,
        model_config=model_config,
        image_token_id=config.get("image_token_id"),
        server_args=None,
        config_value=values.get,
    )
    templates = TemplateManager()
    templates.load_chat_template(manager, None, d)
    return OpenAIServingChat(manager, templates)


def main():
    from transformers import AutoTokenizer
    import sglang
    import transformers

    d = os.environ.get("IG_PARITY_HY4_DIR")
    if not d:
        raise SystemExit("set IG_PARITY_HY4_DIR to the Hy4 checkpoint directory")
    tok = AutoTokenizer.from_pretrained(d, local_files_only=True)
    parsers = auto_parsers(tok)
    server = serving_chat(d, tok, parsers)
    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
    from sglang.srt.parser.hunyuan_reasoning import uses_hunyuan_reasoning_effort

    out = []
    for name, req in cases():
        case = {"name": name, "request": copy.deepcopy(req)}
        try:
            request = ChatCompletionRequest(**copy.deepcopy(req))
            invalid = server._validate_request(request)
            if invalid:
                raise ValueError(invalid)
            # `_convert_to_internal_request`, before `_process_messages`.
            if not uses_hunyuan_reasoning_effort(server.reasoning_parser, server.template_manager.reasoning_config):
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
            case["force_reasoning"] = bool(server._get_reasoning_from_request(request))
            case["reasoning_effort"] = request.reasoning_effort
            case["skip_special_tokens"] = request.skip_special_tokens
            case["stop"] = result.stop
            constraint = result.tool_call_constraint
            case["tool_call_constraint"] = constraint[0] if constraint else None
            images = result.image_data or []
            case["images"] = [i if isinstance(i, str) else getattr(i, "url", repr(i)) for i in images]
        except Exception as error:  # noqa: BLE001 - the fixture records SGLang's rejection
            case["error"] = f"{type(error).__name__}: {str(error)[:300]}"
        out.append(case)
        print(name, "ERROR " + case["error"] if "error" in case else case["token_count"])
    common.write_fixture(
        "chat_hy4.json",
        {
            "family": "hy4",
            "reference": f"SGLang {sglang.__version__} (74c6c8e), transformers {transformers.__version__} "
            "(the checkpoint's generation_config names 5.24.0)",
            "auto": parsers,
            "tokenizer_sha256": common.file_sha256(os.path.join(d, "tokenizer.json")),
            "chat_template_sha256": common.file_sha256(os.path.join(d, "chat_template.jinja")),
            "config": {"architectures": json.load(open(os.path.join(d, "config.json")))["architectures"]},
            "cases": out,
        },
        ascii=True,
    )


if __name__ == "__main__":
    main()
