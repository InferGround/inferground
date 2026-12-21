"""jobs/internal/sampling-dedup.py: one draw per replicated block, refused without replication or fit."""
import json
import math
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "jobs" / "internal" / "sampling-dedup.py"
DIST = {" a": 0.5, " b": 0.3, " c": 0.2}


def _write_run(out: Path, prompts: int, n: int, *, block: int, offset: int, replicated: bool, biased: bool,
               seed: int = 7) -> None:
    rng = random.Random(seed)
    toks, probs = list(DIST), list(DIST.values())
    tops = {t: math.log(p) for t, p in DIST.items()}
    for j in range(prompts):
        d = out / "artifacts" / "load" / f"sampling.{j}"
        d.mkdir(parents=True)
        draw, recs = None, []
        for i in range(n):
            if not replicated or i < offset or (i - offset) % block == 0:
                draw = " a" if biased else rng.choices(toks, probs)[0]
            recs.append({"i": i, "ok": True, "text": "\x00" + draw, "logprobs": {"top_logprobs": [tops]}})
        (d / "loadgen.0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))


def _run(tmp: Path, out: Path):
    entry = tmp / "entry.json"
    p = subprocess.run([sys.executable, str(SCRIPT), "--run", str(out), "--tree", str(ROOT), "--entry", str(entry)],
                       capture_output=True, text=True, timeout=120)
    return p, entry


def test_replicated_blocks_are_kept_once(tmp_path):
    out = tmp_path / "run"
    _write_run(out, 2, 2000, block=8, offset=3, replicated=True, biased=False)
    p, entry = _run(tmp_path, out)
    assert p.returncode == 0, p.stdout + p.stderr
    e = json.loads(entry.read_text())
    assert e["case"] == "correctness.sampling.self" and e["metric"] == "first_token_hist"
    assert [x["offset"] for x in e["dedup"]["per_prompt"]] == [3, 3]
    assert all(x["identical_share"] == 1.0 for x in e["dedup"]["per_prompt"])
    assert e["n"] == 249 and e["dedup"]["block"] == 8 and e["dedup"]["p_bonferroni_n_eff"] >= 0.001
    assert all(sum(h.values()) == 249 for h in e["artifact_obj"].values())


def test_no_replication_is_refused(tmp_path):
    out = tmp_path / "run"
    _write_run(out, 2, 2000, block=8, offset=0, replicated=False, biased=False)
    p, entry = _run(tmp_path, out)
    assert p.returncode == 3 and "no replication" in p.stderr, p.stdout + p.stderr
    assert not entry.exists()


def test_kept_draws_that_do_not_fit_are_refused(tmp_path):
    out = tmp_path / "run"
    _write_run(out, 2, 2000, block=8, offset=0, replicated=True, biased=True)
    p, entry = _run(tmp_path, out)
    assert p.returncode == 4 and "below" in p.stderr, p.stdout + p.stderr
    assert not entry.exists()
