"""A video server's requests (POST /v1/videos, poll, download) and the recording of a reference engine's outputs.

  python -m testkit.video record --base URL --cases profiles/video/<model>.json --group G --media DIR --out DIR

sends every case of the group one after another, then every API call, and writes OUT/jobs.jsonl (the job
record, each output's sha256 and ffprobe summary), OUT/calls.jsonl (status, content type, body) and
OUT/reference.json. Exit 1 when a job did not complete or an output differs from the case's `expect` or
`same_as`: the recording is then not a reference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx


def fill(value, names: dict):
    """The value with every {name} of `names` replaced, in strings at any depth."""
    if isinstance(value, str):
        for k, v in names.items():
            value = value.replace("{" + k + "}", v)
        return value
    if isinstance(value, list):
        return [fill(v, names) for v in value]
    if isinstance(value, dict):
        return {k: fill(v, names) for k, v in value.items()}
    return value


def probe(path: Path) -> dict | None:
    """What ffprobe reports of an MP4; None without ffprobe or for a file it cannot read."""
    try:
        p = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams",
                            str(path)], capture_output=True, text=True, timeout=120)
        j = json.loads(p.stdout or "{}")
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    if p.returncode or not j.get("streams"):
        return None
    keep = ("codec_type", "codec_name", "pix_fmt", "width", "height", "nb_frames", "avg_frame_rate", "sample_rate",
            "channels", "duration", "start_time")
    return {"duration": j.get("format", {}).get("duration"),
            "streams": [{k: s[k] for k in keep if k in s} for s in j["streams"]]}


def run_job(c: httpx.Client, body: dict, keep_dir: Path, name: str, timeout_s: float = 900, poll_s: float = 0.5) -> dict:
    """Create a job, wait for its end and download its outputs."""
    t0 = time.monotonic()
    rec: dict = {"outputs": [], "seconds": None}
    r = c.post("/v1/videos", json=body)
    rec["post_status"], rec["post_reply"] = r.status_code, r.text[:4000]
    if r.status_code != 200:
        return rec
    vid = rec["job_id"] = r.json()["id"]
    while True:
        state = c.get(f"/v1/videos/{vid}").json()
        if state.get("status") in ("completed", "failed") or time.monotonic() - t0 > timeout_s:
            break
        time.sleep(poll_s)
    rec["record"], rec["seconds"] = state, round(time.monotonic() - t0, 2)
    if state.get("status") != "completed":
        return rec
    for i in range(int(state.get("num_outputs") or 1)):
        r = c.get(f"/v1/videos/{vid}/content", params={"variant": i} if i else None)
        out = {"variant": i, "status": r.status_code, "type": r.headers.get("content-type"), "bytes": len(r.content),
               "sha256": hashlib.sha256(r.content).hexdigest()}
        if r.status_code == 200:
            f = keep_dir / f"{name}-{i}.mp4"
            f.write_bytes(r.content)
            out["probe"] = probe(f)
        rec["outputs"].append(out)
    return rec


def api_call(c: httpx.Client, call: dict, names: dict) -> dict:
    call = fill(call, names)
    kw: dict = {}
    if "json" in call:
        kw["json"] = call["json"]
    elif "raw" in call:
        kw.update(content=call["raw"], headers={"content-type": call.get("type", "application/json")})
    elif "form" in call:
        kw["files"] = {k: (None, v) for k, v in call["form"].items()}   # multipart text fields
    r = c.request(call["method"], call["path"], **kw)
    ctype = r.headers.get("content-type", "")
    rec = {"id": call["id"], "status": r.status_code, "type": ctype, "bytes": len(r.content),
           "sha256": hashlib.sha256(r.content).hexdigest()}
    if "json" in ctype or "text" in ctype:
        rec["body"] = r.text[:8000]
    return rec


def complaint(case: dict, rec: dict, done: dict) -> str | None:
    """Why this job cannot be a reference, or None."""
    if (rec.get("record") or {}).get("status") != "completed":
        return f"not completed: POST {rec.get('post_status')} {(rec.get('record') or {}).get('error') or rec.get('post_reply')}"[:300]
    shas = [o["sha256"] for o in rec["outputs"]]
    want = int(case["body"].get("num_outputs_per_prompt") or 1)
    if len(shas) != want or any(o["status"] != 200 or not o["bytes"] for o in rec["outputs"]):
        return f"{len(shas)} outputs of {want}"
    if case.get("expect") and not shas[0].startswith(case["expect"]):
        return f"output {shas[0][:16]}, an earlier run gave {case['expect']}"
    if case.get("same_as") and shas != done.get(case["same_as"]):
        return f"output differs from {case['same_as']}'s"
    return None


def record(base: str, spec: dict, group: str, media: str, out: Path, deadline: float | None = None) -> int:
    (out / "mp4").mkdir(parents=True)
    names, done, bad, n = {"media": media}, {}, {}, 0
    cases = [c for c in spec["cases"] if c["group"] == group]
    with httpx.Client(base_url=base, timeout=httpx.Timeout(180.0)) as c, open(out / "jobs.jsonl", "w") as jobs:
        for case in cases:
            if deadline and time.time() > deadline:
                bad[case["id"]] = "not run: the lease is ending"
                continue
            rec = run_job(c, fill(case["body"], names), out / "mp4", case["id"])
            why = complaint(case, rec, done)
            done[case["id"]] = [o["sha256"] for o in rec["outputs"]]
            names.setdefault("first", rec.get("job_id") or "none")
            n += 1
            if why:
                bad[case["id"]] = why
            jobs.write(json.dumps({"id": case["id"], "group": group, "why": why, **rec}) + "\n")
            jobs.flush()
            print(f"{case['id']}: {why or 'ok'} {rec['seconds']} s {[o['sha256'][:16] for o in rec['outputs']]}", flush=True)
        with open(out / "calls.jsonl", "w") as calls:
            for call in spec["calls"]:
                try:
                    calls.write(json.dumps(api_call(c, call, names)) + "\n")
                except httpx.HTTPError as exc:
                    bad["call " + call["id"]] = f"{type(exc).__name__}: {exc}"
    ok = not bad
    (out / "reference.json").write_text(json.dumps(
        {"group": group, "ok": ok, "bad": bad, "sha256": {k: v for k, v in done.items() if k not in bad}}, indent=1) + "\n")
    print(f"VIDEO_REFERENCE {group} {'OK' if ok else 'FAIL'} jobs={n} bad={json.dumps(bad)}")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m testkit.video", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["record"])
    for a in ("--base", "--cases", "--group", "--media", "--out"):
        ap.add_argument(a, required=True)
    ap.add_argument("--deadline", type=float, help="epoch seconds after which no further job starts")
    a = ap.parse_args(argv)
    return record(a.base, json.loads(Path(a.cases).read_text()), a.group, a.media, Path(a.out), a.deadline)


if __name__ == "__main__":
    sys.exit(main())
