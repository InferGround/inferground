"""DeepSeek-V4.1-Flash chat fixture from the checkpoint's own encoder: the
`encoding/encoding.py` of HF deepseek-ai/DeepSeek-V4.1-Flash-1017 (sha256
13231c59...), which InferGround follows on V4.1.

That encoder differs from SGLang 0.5.22 / 297e54fd in two places, and the
targeted cases below cover both:
- a user message holding only tool results does not start a new turn, so with
  thinking on and no `tools` the current turn's reasoning is kept;
- images are collected after tool results are sorted into call order.

Each case is a request with plain serving semantics (messages, tools, thinking,
effort) and does not end with an assistant message (SGLang's serving layer
folds that into the user turn first); the encoder sees what SGLang's serving
layer would hand it. Requests
the encoder rejects are left out and listed (a `developer` role, for one,
which InferGround renders as SGLang does).

Run under the SGLang 0.5.22 venv (for the tokenizer):
    python -I gen_chat_official_v41.py <encoding dir> [chat fixture JSON...]
Output: fixtures/chat_official_deepseek_v41.json
"""

import copy
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

ENCODING = Path(sys.argv[1])
SPEC = importlib.util.spec_from_file_location("official_v41_encoding", ENCODING / "encoding.py")
official = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(official)

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Weather.",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
SHOT = {"type": "function", "function": {"name": "screenshot", "description": "Screenshot.",
        "parameters": {"type": "object", "properties": {"page": {"type": "string"}}}}}
IMG_A = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
IMG_B = {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBBB"}}
U = lambda text: {"role": "user", "content": text}


def call(i, name, args):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def targeted():
    turn = [U("Weather in Berlin and Paris?"),
            {"role": "assistant", "content": "", "reasoning_content": "Need two lookups.",
             "tool_calls": [call(1, "get_weather", {"city": "Berlin"}), call(2, "get_weather", {"city": "Paris"})]},
            {"role": "tool", "tool_call_id": "call_2", "content": "Paris: rain"},
            {"role": "tool", "tool_call_id": "call_1", "content": "Berlin: sun"}]
    second = turn + [{"role": "assistant", "content": "", "reasoning_content": "Now compare.",
                      "tool_calls": [call(3, "get_weather", {"city": "Rome"})]},
                     {"role": "tool", "tool_call_id": "call_3", "content": "Rome: hot"}]
    done = second + [{"role": "assistant", "content": "Sun, rain, hot.", "reasoning_content": "Summarize."},
                     U("Thanks. And Oslo?")]
    mid_system = turn + [{"role": "system", "content": "Answer in one line."}]
    shots = [U("Shoot pages a and b."),
             {"role": "assistant", "content": "", "reasoning_content": "Two shots.",
              "tool_calls": [call(1, "screenshot", {"page": "a"}), call(2, "screenshot", {"page": "b"})]},
             {"role": "tool", "tool_call_id": "call_2", "content": [{"type": "text", "text": "page b"}, IMG_B]},
             {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "text", "text": "page a"}, IMG_A]}]
    shots_text_after = shots + [{"role": "user", "content": [{"type": "text", "text": "Compare them."}, IMG_A]}]
    out = []
    for tag, msgs, tools in [("tool_turn", turn, WEATHER), ("tool_turn2", second, WEATHER),
                             ("tool_done_newuser", done, WEATHER), ("tool_turn_mid_system", mid_system, WEATHER),
                             ("tool_images", shots, SHOT), ("tool_images_then_user", shots_text_after, SHOT)]:
        out.append((f"{tag}.notools", msgs, None))
        out.append((f"{tag}.tools", msgs, [tools]))
    out.append(("user_list_image", [{"role": "user", "content": [{"type": "text", "text": "Describe"}, IMG_A]}], None))
    out.append(("user_list_two_images", [{"role": "user", "content": [IMG_B, {"type": "text", "text": "and"}, IMG_A]}], None))
    return out


PLAIN_KEYS = {"model", "messages", "tools", "chat_template_kwargs", "reasoning_effort"}


def from_fixtures(paths):
    out = []
    for path in paths:
        for c in json.load(open(path))["cases"]:
            req = c["request"]
            # A trailing assistant message is folded into the user turn by
            # SGLang's serving layer before the encoder sees it.
            if "error" in c or not set(req) <= PLAIN_KEYS or req["messages"][-1]["role"] == "assistant":
                continue
            out.append((Path(path).stem + "/" + c["name"], req["messages"], req.get("tools")))
    return out


def official_messages(messages, tools):
    msgs = copy.deepcopy(messages)
    for m in msgs:
        if m.get("content") is None:
            m["content"] = ""
    if tools:
        if msgs[0]["role"] != "system":
            msgs.insert(0, {"role": "system", "content": ""})
        msgs[0]["tools"] = tools
    return msgs


def main():
    tok = common.load_hf_tokenizer("deepseek_v41")
    cases, skipped = [], []
    for name, messages, tools in targeted() + from_fixtures(sys.argv[2:]):
        for thinking in (True, False):
            for effort in (None, "high", "max"):
                label = f"{name}.{'think' if thinking else 'chat'}.{effort or 'default'}"
                try:
                    prompt, media = official.encode_messages(
                        official_messages(messages, tools), thinking_mode="thinking" if thinking else "chat",
                        reasoning_effort=effort, return_multi_modal_data=True)
                except Exception as error:  # noqa: BLE001 - listed, not recorded
                    skipped.append(f"{label}: {type(error).__name__}: {str(error)[:80]}")
                    continue
                request = {"model": "m", "messages": messages, "chat_template_kwargs": {"thinking": thinking}}
                if tools:
                    request["tools"] = tools
                if effort:
                    request["reasoning_effort"] = effort
                ids = tok.encode(prompt, add_special_tokens=False)
                cases.append({
                    "name": label,
                    "request": request,
                    "prompt": prompt,
                    "prefix": "",
                    "token_count": len(ids),
                    "token_sha256": common.ids_sha256(ids),
                    "force_reasoning": thinking,
                    "images": [image["url"] for image in media["images"]],
                })
    encoder_sha = hashlib.sha256((ENCODING / "encoding.py").read_bytes()).hexdigest()
    common.write_fixture("chat_official_deepseek_v41.json", {
        "family": "deepseek_v41",
        "encoder": "HF deepseek-ai/DeepSeek-V4.1-Flash-1017 encoding/encoding.py",
        "encoder_sha256": encoder_sha,
        "image_token": official.IMAGE_PLACEHOLDER,
        **common.checkpoint_info("deepseek_v41"),
        "cases": cases,
    })
    print(f"{len(cases)} cases; {len(skipped)} rejected by the encoder")
    for line in skipped:
        print("  skipped", line)


if __name__ == "__main__":
    main()
