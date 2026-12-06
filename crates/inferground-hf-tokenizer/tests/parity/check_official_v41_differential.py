"""V4.1 official encoder check, part 2: encoder-level differential between the
official `encoding.py` and SGLang 0.5.22's `encoding_dsv41` over the message
lists of chat fixtures, in chat and thinking mode and four efforts.

    python -I check_official_v41_differential.py <encoding dir> <chat fixture JSON>...

Against the encoder of HF deepseek-ai/DeepSeek-V4.1-Flash-1017 (which this
crate follows), the two changes it made over 0.5.22 show up as expected
differences too: tool-result-only turns and image order (HF-FRONTEND.md,
Known deviations).
"""
import copy, importlib.util, json, sys
from collections import Counter
from pathlib import Path

D = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("official_encoding", D / "encoding.py")
official = importlib.util.module_from_spec(spec); spec.loader.exec_module(official)
from sglang.srt.entrypoints.openai import encoding_dsv41 as sgl

sources = []
for path in sys.argv[2:]:
    for c in json.load(open(path))["cases"]:
        req = c["request"]
        msgs = copy.deepcopy(req["messages"])
        for m in msgs:
            if m.get("content") is None: m["content"] = ""
        if req.get("tools"):
            if msgs[0]["role"] != "system": msgs.insert(0, {"role": "system", "content": ""})
            msgs[0]["tools"] = req["tools"]
        sources.append((Path(path).stem + "/" + c["name"], msgs))
stats = Counter(); diffs = []
for name, msgs in sources:
    for mode in ("chat", "thinking"):
        for effort in (None, "high", "max", 30):
            outs = []
            for mod in (official, sgl):
                try: outs.append(("ok", mod.encode_messages(copy.deepcopy(msgs), thinking_mode=mode, reasoning_effort=effort)))
                except Exception as e: outs.append(("err", f"{type(e).__name__}: {str(e)[:80]}"))
            if outs[0] == outs[1]: stats["same"] += 1
            else:
                stats["diff"] += 1; diffs.append((name, mode, effort, outs))
print(dict(stats), "message lists:", len(sources))
seen = set()
for name, mode, effort, (o, s) in diffs:
    key = name.split(".")[0]
    if key in seen: continue
    seen.add(key)
    print(f"--- {name} mode={mode} effort={effort}\n  official: {o[0]} {o[1][:300]!r}\n  sglang:   {s[0]} {s[1][:300]!r}")
print("distinct:", sorted({(n, o[0], s[0], (o[1] if o[0]=="err" else "")[:60]) for n, m, e, (o, s) in diffs}))
print("message lists with developer:", sorted({n for n, msgs in sources if any(m["role"]=="developer" for m in msgs)}))
