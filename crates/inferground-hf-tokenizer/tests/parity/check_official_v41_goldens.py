"""V4.1 official encoder check, part 1: render the golden cases DeepSeek ships
with the V4.1 encoder (`encoding/tests` of the HF release) with the official
`encoding.py` and with SGLang 0.5.22's `encoding_dsv41`, and compare both with
the golden outputs.

    python -I check_official_v41_goldens.py $IG_PARITY_DEEPSEEK_V41_DIR/encoding
"""
import difflib, importlib.util, sys
from pathlib import Path

D = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("official_encoding", D / "encoding.py")
official = importlib.util.module_from_spec(spec); spec.loader.exec_module(official)
from sglang.srt.entrypoints.openai import encoding_dsv41 as sgl

def show(a, b):
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for op, a1, a2, b1, b2 in sm.get_opcodes():
        if op != "equal":
            print(f"      {op}: want {a[max(0,a1-40):a2+20]!r}\n            got  {b[max(0,b1-40):b2+20]!r}")

for i in range(1, 6):
    want = (D / "tests" / f"test_output_{i}.txt").read_text()
    case = official.load_cases(str(D / "tests" / f"test_input_{i}.json"))[0]
    kw = dict(thinking_mode=case["thinking_mode"] or "chat", context=case["context"], reasoning_effort=case["reasoning_effort"])
    for name, mod in (("official", official), ("sglang", sgl)):
        try:
            got = mod.encode_messages(__import__("copy").deepcopy(case["messages"]), **kw)
        except Exception as e:
            print(f"case {i} {name}: ERROR {type(e).__name__}: {e}"); continue
        print(f"case {i} {name}: {'MATCH' if got == want else 'DIFF'} (thinking_mode={kw['thinking_mode']}, effort={kw['reasoning_effort']})")
        if got != want: show(want, got)
