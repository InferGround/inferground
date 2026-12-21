"""A video server's requests (POST /v1/videos, poll, download) and the recording of a reference engine's outputs.

  python -m testkit.video record --base URL --cases profiles/video/<model>.json --group G --media DIR --out DIR

sends every case of the group one after another, then every API call, and writes OUT/jobs.jsonl (the job
record, each output's sha256 and ffprobe summary), OUT/calls.jsonl (status, content type, body) and
OUT/reference.json (`reference` joins the groups' into one file). Exit 1 when a job did not complete or an output differs from the case's `expect` or
`same_as`: the recording is then not a reference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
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


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# Values that differ from run to run by nature: masked on both sides before a reply is compared.
VOLATILE = ("root", "model_path", "served_model_name", "id",
            "created", "created_at", "completed_at", "expires_at", "inference_time_s", "peak_memory_mb", "file_path",
            "file_paths", "first_id", "last_id")
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def masked(value, media: str = "\0"):
    """A reply body ready to compare or store: volatile values, job ids and the media directory masked."""
    if isinstance(value, dict):
        return {k: ("<masked>" if k in VOLATILE and v is not None else masked(v, media)) for k, v in value.items()}
    if isinstance(value, list):
        return [masked(v, media) for v in value]
    if isinstance(value, str):
        return _UUID.sub("<id>", value.replace(media, "{media}"))
    return value


def reply(row: dict, media: str) -> dict:
    """What of an API call's record is compared: status, media type, body (JSON parsed and masked)."""
    out = {"status": row["status"], "type": row["type"].split(";")[0]}
    if "body" in row:
        try:
            out["body"] = masked(json.loads(row["body"]), media)
        except ValueError:
            out["body"] = masked(row["body"], media)
    return out


def _walk(a, b, path: str):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted({*a, *b}):
            p = f"{path}.{k}"
            if k not in b:
                yield p, "missing"
            elif k not in a:
                yield p, f"extra: {json.dumps(b[k])[:80]}"
            else:
                yield from _walk(a[k], b[k], p)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            yield from _walk(x, y, f"{path}[{i}]")
    elif type(a) is not type(b) and not (isinstance(a, (int, float)) and isinstance(b, (int, float))) or a != b:
        yield path, f"{json.dumps(b)[:120]}, the reference {json.dumps(a)[:120]}"


def call_differences(ref: dict, row: dict, media: str) -> list[tuple[str, str]]:
    """[(where, text)] between the recorded reply of an API call and this server's."""
    return list(_walk(ref["reply"], reply(row, media), ""))


def approved(spec: dict, call: dict, where: str) -> str | None:
    """The case file's reason for a difference at this place: {"differs": {"<path prefix>": "<reason>"}} of
    the call, or of the whole file."""
    path = re.sub(r"\[\d+\]", "[]", where)
    for table in (call.get("differs") or {}, spec.get("differs") or {}):
        for prefix, why in table.items():
            if path == prefix or path.startswith((prefix + ".", prefix + "[")):
                return why
    return None


def build_reference(dirs: list[Path], media: str, about: dict, without: list[str] = ()) -> dict:
    """One reference file from the recordings (OUT/<group> directories); a failed one is refused. `without`
    names API calls that were not recorded and are not in the case file either."""
    ref: dict = {**about, "sha256": {}, "seconds": {}, "calls": {}}
    for d in dirs:
        r = json.loads((d / "reference.json").read_text())
        bad = {k: v for k, v in r["bad"].items() if k not in {f"call {w}" for w in without}}
        if bad:
            raise SystemExit(f"{d}: not a reference: {json.dumps(bad)[:300]}")
        ref["sha256"].update(r["sha256"])
        for line in (d / "jobs.jsonl").read_text().splitlines():
            j = json.loads(line)
            ref["seconds"][j["id"]] = j["seconds"]
        ref["calls"][r["group"]] = [{"id": x["id"], "reply": reply(x, media)} for x in
                                    map(json.loads, (d / "calls.jsonl").read_text().splitlines())]
    return ref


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
    # a connection of its own: a server may close the one it answered an internal error on
    kw["headers"] = {**kw.get("headers", {}), "connection": "close"}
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


def split_cases(cases: list[dict]) -> tuple[list[dict], list[dict]]:
    """A server's cases before its API calls, and those marked after_calls (added after the reference's calls
    were recorded: its job lists do not hold them), in file order."""
    return [c for c in cases if not c.get("after_calls")], [c for c in cases if c.get("after_calls")]


def record(base: str, spec: dict, group: str, media: str, out: Path, deadline: float | None = None) -> int:
    (out / "mp4").mkdir(parents=True)
    names, done, bad, n = {"media": media}, {}, {}, 0
    before, after = split_cases([c for c in spec["cases"] if c["group"] == group])
    with httpx.Client(base_url=base, timeout=httpx.Timeout(180.0)) as c, open(out / "jobs.jsonl", "w") as jobs:
        def run(case):
            nonlocal n
            if deadline and time.time() > deadline:
                bad[case["id"]] = "not run: the lease is ending"
                return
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

        for case in before:
            run(case)
        with open(out / "calls.jsonl", "w") as calls:
            for call in spec["calls"]:
                try:
                    calls.write(json.dumps(api_call(c, call, names)) + "\n")
                except httpx.HTTPError as exc:
                    bad["call " + call["id"]] = f"{type(exc).__name__}: {exc}"
        for case in after:
            run(case)
    ok = not bad
    (out / "reference.json").write_text(json.dumps(
        {"group": group, "ok": ok, "bad": bad, "sha256": {k: v for k, v in done.items() if k not in bad}}, indent=1) + "\n")
    print(f"VIDEO_REFERENCE {group} {'OK' if ok else 'FAIL'} jobs={n} bad={json.dumps(bad)}")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m testkit.video", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    r = sub.add_parser("record", help="send a group's cases and calls to a reference server")
    for a in ("--base", "--cases", "--group", "--media", "--out"):
        r.add_argument(a, required=True)
    r.add_argument("--deadline", type=float, help="epoch seconds after which no further job starts")
    b = sub.add_parser("reference", help="one reference file from the recordings")
    b.add_argument("dirs", nargs="+", type=Path)
    b.add_argument("--media", required=True)
    b.add_argument("--engine", required=True, help="the reference engine and its version")
    b.add_argument("--without", action="append", default=[], help="an API call that was not recorded")
    b.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.what == "reference":
        a.out.write_text(json.dumps(build_reference(a.dirs, a.media, {"engine": a.engine}, a.without), indent=1) + "\n")
        return 0
    return record(a.base, json.loads(Path(a.cases).read_text()), a.group, a.media, Path(a.out), a.deadline)


if __name__ == "__main__":
    sys.exit(main())
