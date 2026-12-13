"""MiMo chat requests on vLLM, the secondary reference (not a test target).

vLLM renders each request of `gen_chat_mimo.py` on the local checkpoint's
`chat_template.jinja` through the path its OpenAI chat server takes:
`ChatCompletionRequest.build_chat_params`, `render_messages` and
`tokenize_prompts`. The fixture records the prompt text and token ids (or the
error vLLM raises), so the differences from SGLang 0.5.23 can be listed.

Run with the interpreter of the vLLM environment:
    IG_PARITY_MIMO_DIR=/path/to/MiMo $VLLM_VENV/bin/python -I gen_chat_mimo_vllm.py
Output: fixtures/chat_mimo_vllm.json
"""

import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import common  # noqa: E402
from gen_chat_mimo import cases  # noqa: E402


def main():
    from vllm.config import ModelConfig, VllmConfig
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.renderers.registry import renderer_from_config
    import transformers
    import vllm

    d = os.environ.get("IG_PARITY_MIMO_DIR")
    if not d:
        raise SystemExit("set IG_PARITY_MIMO_DIR to the MiMo checkpoint directory")
    mc = ModelConfig(model=d, tokenizer=d, trust_remote_code=True)
    renderer = renderer_from_config(VllmConfig(model_config=mc))
    tok = renderer.get_tokenizer()
    out = []
    for name, req in cases():
        case = {"name": name, "request": copy.deepcopy(req)}
        try:
            request = ChatCompletionRequest(**req)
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
        except Exception as error:  # noqa: BLE001
            case["error"] = f"{type(error).__name__}: {str(error)[:200]}"
        out.append(case)
        print(name, "ERROR " + case["error"] if "error" in case else case["token_count"])
    common.write_fixture(
        "chat_mimo_vllm.json",
        {
            "reference": f"vLLM {vllm.__version__}, transformers {transformers.__version__}",
            "tokenizer_sha256": common.file_sha256(os.path.join(d, "tokenizer.json")),
            "chat_template_sha256": common.file_sha256(os.path.join(d, "chat_template.jinja")),
            "cases": out,
        },
        ascii=True,
    )


if __name__ == "__main__":
    main()
