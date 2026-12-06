"""DeepSeek-V4-Pro official encoder check: encoder-level differential between the
`encoding/encoding_dsv4.py` shipped with the Pro checkpoint and SGLang 0.5.22's
`encoding_dsv4` (preview effort profile, which `EffortProfile::detect` picks for
that encoder) over the message lists of chat fixtures, in chat and thinking
mode and three efforts.

    python -I check_official_pro_encoder.py <encoding dir> <chat fixture JSON>...
"""
import copy, importlib.util, json, sys
from collections import Counter
from pathlib import Path

D = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("official_encoding", D / "encoding_dsv4.py")
official = importlib.util.module_from_spec(spec); spec.loader.exec_module(official)
from sglang.srt.entrypoints.openai import encoding_dsv4 as sgl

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
        for effort in (None, "high", "max"):
            outs = []
            for mod in (official, sgl):
                try:
                    merged = mod.merge_tool_messages(copy.deepcopy(msgs))
                    outs.append(("ok", mod.encode_messages(merged, thinking_mode=mode, reasoning_effort=effort)))
                except Exception as e: outs.append(("err", f"{type(e).__name__}: {str(e)[:80]}"))
            if outs[0] == outs[1]: stats["same"] += 1
            else: stats["diff"] += 1; diffs.append((name, mode, effort, outs))
print(dict(stats), "message lists:", len(sources))
for name, mode, effort, (o, s) in diffs[:10]:
    print(f"--- {name} mode={mode} effort={effort}\n  official: {o[0]} {o[1][:300]!r}\n  sglang:   {s[0]} {s[1][:300]!r}")
sys.exit(1 if diffs else 0)
