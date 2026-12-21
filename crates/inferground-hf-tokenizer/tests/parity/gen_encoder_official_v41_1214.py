"""Encoder-level V4.1 cases from the -1214 encoder's own tests: runs its
`test_encoding.py` and records every `encode_messages` call the tests make,
with the prompt text and the `tokenize_prompt` ids (or the error).

Calls with a `context`, `drop_thinking=False` or no default BOS are left out
(the serving path never makes them), and so are messages with a tool
`namespace` (the serving layer does not pass one to the encoder).

Run under a venv with transformers and pytest:
    python -I gen_encoder_official_v41_1214.py <-1214 encoding dir>
Output: fixtures/encoder_official_deepseek_v41_1214.json
"""

import copy
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(HERE))
import common  # noqa: E402

ENCODING = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ENCODING))
import encoding  # noqa: E402
import pytest  # noqa: E402

from transformers import AutoTokenizer  # noqa: E402

TOK = AutoTokenizer.from_pretrained(common.MODEL_DIRS["deepseek_v41"], local_files_only=True)
original = encoding.encode_messages
calls = []


def has_namespace(value):
    if isinstance(value, dict):
        return "namespace" in value or any(has_namespace(v) for v in value.values())
    if isinstance(value, list):
        return any(has_namespace(v) for v in value)
    return False


def recording(messages, thinking_mode, context=None, drop_thinking=True, add_default_bos_token=True,
              reasoning_effort=None, return_multi_modal_data=False):
    snapshot = copy.deepcopy(messages)
    try:
        result = original(messages, thinking_mode, context=context, drop_thinking=drop_thinking,
                          add_default_bos_token=add_default_bos_token, reasoning_effort=reasoning_effort,
                          return_multi_modal_data=return_multi_modal_data)
    except Exception as error:
        outcome = {"error": f"{type(error).__name__}: {error}"}
        raise
    else:
        prompt = result[0] if return_multi_modal_data else result
        ids = encoding.tokenize_prompt(prompt, TOK)
        outcome = {"prompt": str(prompt), "token_count": len(ids), "token_sha256": common.ids_sha256(ids),
                   "plain_encode_differs": TOK.encode(str(prompt), add_special_tokens=False) != ids}
        return result
    finally:
        serving = not context and drop_thinking and add_default_bos_token and not has_namespace(snapshot)
        if serving and isinstance(reasoning_effort, (str, int, type(None))) and not isinstance(reasoning_effort, bool):
            calls.append({"messages": snapshot, "thinking": thinking_mode == "thinking",
                          "reasoning_effort": reasoning_effort, **outcome})


encoding.encode_messages = recording
code = pytest.main(["-q", "-p", "no:cacheprovider", str(ENCODING / "test_encoding.py")])
assert code == 0, f"test_encoding.py failed ({code})"

seen, cases = set(), []
for call in calls:
    key = json.dumps([call["messages"], call["thinking"], call["reasoning_effort"]], sort_keys=True, ensure_ascii=False)
    if key not in seen:
        seen.add(key)
        cases.append({"name": f"call{len(cases)}", **call})
common.write_fixture("encoder_official_deepseek_v41_1214.json", {
    "family": "deepseek_v41",
    "encoder": "HF deepseek-ai/DeepSeek-V4.1-Flash-1214 encoding/encoding.py, tokenize_prompt; calls of test_encoding.py",
    "encoder_sha256": hashlib.sha256((ENCODING / "encoding.py").read_bytes()).hexdigest(),
    "tests_sha256": hashlib.sha256((ENCODING / "test_encoding.py").read_bytes()).hexdigest(),
    **common.checkpoint_info("deepseek_v41"),
    "cases": cases,
})
errors = sum("error" in c for c in cases)
differs = sum(c.get("plain_encode_differs", False) for c in cases)
print(f"{len(cases)} distinct calls ({errors} rejected, {differs} where a plain encode differs)")
