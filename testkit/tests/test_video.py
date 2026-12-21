"""The video suite and the recording of a reference, on the CPU fake."""
import json
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from testkit import video
from testkit.suites import video as vs

ROOT = Path(__file__).resolve().parents[1]
FAKE = [sys.executable, "-m", "testkit.fake_video"]
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="no ffmpeg")


def _case(cid, seed=1, n=1, task="t2va", group="g", **kw):
    return {"id": cid, "group": group, "body": {"prompt": "a cat {media}", "task": task, "seed": seed,
            "num_outputs_per_prompt": n, "target": {"duration_seconds": 5}}, **kw}


SPEC = {"cases": [_case("a"), _case("two", 2, 2), _case("again", same_as="a"), _case("b", 3),
                  _case("r", 4, task="ref2va", group="h"), _case("r2", 5, task="ref2va", group="h")],
        "fallback": [{"id": "one", "prompt": "cat"}],
        "calls": [{"id": "gone", "method": "GET", "path": "/v1/videos/none"},
                  {"id": "models", "method": "GET", "path": "/v1/models", "differs": {".body.data[].owned_by": "own name"}},
                  {"id": "raw", "method": "POST", "path": "/v1/videos", "raw": "{"},
                  {"id": "form", "method": "POST", "path": "/v1/videos", "form": {"n": "x"}},
                  {"id": "del", "method": "DELETE", "path": "/v1/videos/{first}"},
                  {"id": "after", "method": "GET", "path": "/v1/videos/{first}"}],
        "refusals": [{**_case("too_many", 6, task="ref2va", group="h"), "status": 400, "mentions": ["12"]},
                     {**_case("too_many_images", 7, task="ref2va", group="h"), "status": 400, "mentions": ["image", "9"]}]}
SPEC["refusals"][0]["body"]["conditions"] = [{"type": t, "uri": "{media}/x", "role": "reference"}
                                             for t in ["image"] * 7 + ["video_audio"] * 3 + ["audio"] * 3]
SPEC["refusals"][1]["body"]["conditions"] = [{"type": "image", "uri": "{media}/x", "role": "reference"}] * 10


@pytest.fixture
def server(request):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    p = subprocess.Popen([*FAKE, "--port", str(port), *getattr(request, "param", [])], cwd=ROOT)
    base = f"http://127.0.0.1:{port}"
    for _ in range(200):
        try:
            httpx.get(base + "/health", timeout=1)
            break
        except httpx.HTTPError:
            time.sleep(0.05)
    yield base
    p.kill()
    p.wait()


@needs_ffmpeg
def test_records_a_group(tmp_path, server):
    assert video.record(server, SPEC, "g", "/m", tmp_path / "o") == 0
    ref = json.loads((tmp_path / "o" / "reference.json").read_text())
    assert ref["ok"] and list(ref["sha256"]) == ["a", "two", "again", "b"]
    assert len(ref["sha256"]["two"]) == 2 and ref["sha256"]["a"] == ref["sha256"]["again"]
    calls = {c["id"]: c["status"] for c in map(json.loads, (tmp_path / "o" / "calls.jsonl").read_text().splitlines())}
    assert calls == {"gone": 404, "models": 200, "raw": 400, "form": 422, "del": 200, "after": 404}


@needs_ffmpeg
def test_after_calls_cases_run_after_the_calls(tmp_path, server):
    spec = {"cases": [_case("a"), _case("late", 2, after_calls=True), _case("b", 3)],
            "calls": [{"id": "list", "method": "GET", "path": "/v1/videos"}]}
    assert video.record(server, spec, "g", "/m", tmp_path / "o") == 0
    jobs = [json.loads(x)["id"] for x in (tmp_path / "o" / "jobs.jsonl").read_text().splitlines()]
    assert jobs == ["a", "b", "late"]
    row = json.loads((tmp_path / "o" / "calls.jsonl").read_text())
    assert len(json.loads(row["body"])["data"]) == 2


@needs_ffmpeg
@pytest.mark.parametrize("server", [["--fault", "drift"]], indirect=True)
def test_an_output_that_changes_is_no_reference(tmp_path, server):
    assert video.record(server, SPEC, "g", "/m", tmp_path / "o") == 1
    ref = json.loads((tmp_path / "o" / "reference.json").read_text())
    assert "differs from a's" in ref["bad"]["again"] and "again" not in ref["sha256"]
    with pytest.raises(SystemExit, match="not a reference"):
        video.build_reference([tmp_path / "o"], "/m", {})


@needs_ffmpeg
def test_expect_failed_jobs_and_the_deadline(tmp_path, server):
    spec = {"cases": [_case("a", expect="00"), {**_case("b"), "body": {"prompt": ""}}], "calls": []}
    assert video.record(server, spec, "g", "/m", tmp_path / "o") == 1
    bad = json.loads((tmp_path / "o" / "reference.json").read_text())["bad"]
    assert "an earlier run gave 00" in bad["a"] and "not completed: POST 400" in bad["b"]
    assert video.record(server, SPEC, "g", "/m", tmp_path / "late", deadline=time.time() - 1) == 1


def test_reply_differences_and_approval():
    uid = "0a1b2c3d-0000-0000-0000-0a1b2c3d4e5f"
    ref = {"reply": video.reply({"status": 200, "type": "application/json; charset=utf-8",
                                 "body": json.dumps({"id": "x", "data": [{"owned_by": "s", "n": 1}], "msg": f"job {uid}"})}, "/m")}
    row = {"status": 200, "type": "application/json", "body": json.dumps({"id": "y", "data": [{"owned_by": "t", "n": 1.0}],
                                                                          "msg": f"job {uid[::-1][:0]}{uid}", "more": 2})}
    diffs = video.call_differences(ref, row, "/m")
    assert [w for w, _ in diffs] == [".body.data[0].owned_by", ".body.more"]
    call = {"differs": {".body.data[].owned_by": "own name"}}
    assert video.approved({}, call, diffs[0][0]) == "own name" and video.approved({}, call, diffs[1][0]) is None
    assert video.approved({"differs": {".body": "all"}}, {}, diffs[1][0]) == "all"
    assert video.approved({"differs": {".body.mo": "x"}}, {}, ".body.more") is None
    assert [w for w, _ in video.call_differences(ref, {**row, "status": 500}, "/m")][-1] == ".status"


def test_hour_work():
    rows = [{"t": 100 + i * 600, "ok": i != 3, "work": 10.0} for i in range(13)]
    assert vs.hour_work(rows, 100, 2) == [50.0, 60.0]


def test_case_files_are_consistent():
    for f in (ROOT / "profiles" / "video").glob("*.json"):
        spec = json.loads(f.read_text())
        if "cases" not in spec:
            continue
        groups = {c["id"]: c["group"] for c in spec["cases"]}
        assert len(groups) == len(spec["cases"]) and len({c["id"] for c in spec["calls"]}) == len(spec["calls"])
        assert all(groups.get(c["same_as"]) == c["group"] for c in spec["cases"] if "same_as" in c)


@pytest.fixture(scope="module")
def ref(tmp_path_factory):
    """The case file, the fake's own outputs as the reference, and a profile that names them."""
    d = tmp_path_factory.mktemp("video")
    (d / "media").mkdir()
    (d / "cases.json").write_text(json.dumps(SPEC))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    for g in ("g", "h"):
        p = subprocess.Popen([*FAKE, "--port", str(port)], cwd=ROOT)
        for _ in range(200):
            try:
                httpx.get(f"http://127.0.0.1:{port}/health", timeout=1)
                break
            except httpx.HTTPError:
                time.sleep(0.05)
        assert video.record(f"http://127.0.0.1:{port}", SPEC, g, str(d / "media"), d / g) == 0
        p.kill()
        p.wait()
    assert video.main(["reference", str(d / "g"), str(d / "h"), "--media", str(d / "media"), "--engine", "e", "--out",
                       str(d / "ref.json")]) == 0
    text = (ROOT / "profiles" / "models" / "mxh3.toml").read_text()
    text = text.replace("video/mxh3.json", str(d / "cases.json")).replace("video/mxh3-reference.json", str(d / "ref.json"))
    (d / "m.toml").write_text(text)
    return d


def _suite(ref, out, *, only=(), fake=(), sets=()):
    store = out.parent / (out.name + "-store")
    cmd = [sys.executable, "-m", "testkit", "run", "--model", str(ref / "m.toml"), "--hw", "cpu", "--suite", "video", "--quick",
           "--launch-cmd", " ".join([*FAKE, "--port", "{port}", "--step-s", "0.02", "--store", str(store), "--owner", "o", *fake]),
           "--guard-gpu", "none", "--out", str(out)]
    for k in only:
        cmd += ["--only", k]
    for k in (f"video.media={ref / 'media'}", f"video.store_dir={store}", "video.poll_s=0.05", "lifecycle.drain_s=10", 'video.restart_cut_extra={"fake_hold": true}', *sets):
        cmd += ["--set", k]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=400)
    assert (out / "result.json").is_file(), p.stdout + p.stderr
    res = json.loads((out / "result.json").read_text())
    return {c["id"]: c for c in res["cases"]}, p.stdout + p.stderr


@needs_ffmpeg
def test_the_whole_suite_on_the_fake_and_its_round(tmp_path, ref):
    r = tmp_path / "r"
    cases, log = _suite(ref, r / "a", fake=["--queue-limit", "3"], sets=["video.queue_limit=3"])
    assert {k: c["verdict"] for k, c in cases.items()} == {
        "video.equivalence": "PASS", "video.api": "PASS", "video.output": "PASS", "video.mixed": "PASS",
        "video.fallback": "PASS", "video.lifecycle": "PASS", "video.soak": "SKIP", "video.restart": "PASS"}, log
    assert cases["video.api"]["metrics"]["approved_differences"], "the owned_by of the calls"
    assert [x["status"] for x in cases["video.api"]["metrics"]["refusals"]] == [400, 400]
    rs = [sys.executable, "-m", "testkit", "round-summary", str(r)]
    (tmp_path / "models").mkdir()
    shutil.copy(ref / "m.toml", tmp_path / "models" / "mxh3.toml")
    import os
    env = dict(os.environ, TESTKIT_PROFILE_DIR=str(tmp_path))
    p = subprocess.run(rs, cwd=ROOT, capture_output=True, text=True, timeout=120, env=env)
    assert p.returncode == 1 and "MISSING      video.soak" in p.stdout and "accuracy" not in p.stdout, p.stdout + p.stderr
    cases, log = _suite(ref, r / "b", only=["video.soak"], fake=["--ttl-s", "1"],
                        sets=["video.soak_hours=0.01", "video.ttl_s=1", "video.sweep_s=1", "video.soak_abort_share=0.2"])
    assert cases["video.soak"]["verdict"] == "PASS", log
    assert cases["video.soak"]["metrics"]["deleted"] > 0
    p = subprocess.run(rs, cwd=ROOT, capture_output=True, text=True, timeout=120, env=env)
    doc = json.loads((r / "round.json").read_text())
    assert not doc["missing_suites"] and not doc["missing_robust_runs"], doc
    assert doc["paths"]["not_reached"] == [], doc["paths"]


@needs_ffmpeg
@pytest.mark.parametrize("fault,case,text", [("drift", "video.equivalence", "is not the reference's"),
                                             ("leak", "video.lifecycle", "deleted jobs still there"),
                                             ("lost", "video.restart", "the finished job after the restart"),
                                             ("no_reference_limits", "video.api", "too_many: status 200, want 400")])
def test_a_fault_fails_its_case(tmp_path, ref, fault, case, text):
    cases, log = _suite(ref, tmp_path / "o", only=[case], fake=["--fault", fault])
    assert cases[case]["verdict"] == "FAIL" and text in cases[case]["reason"], log + json.dumps(cases)


@needs_ffmpeg
def test_a_soak_that_sees_other_bytes_fails(tmp_path, ref):
    d = json.loads((ref / "ref.json").read_text())
    d["sha256"]["b"] = ["0" * 64]
    (tmp_path / "ref.json").write_text(json.dumps(d))
    cases, log = _suite(ref, tmp_path / "o", only=["video.soak"],
                        sets=["video.soak_hours=0.01", f"video.reference={tmp_path / 'ref.json'}"])
    assert cases["video.soak"]["verdict"] == "FAIL" and "is not the reference's" in cases["video.soak"]["reason"], log


def test_a_video_profile_needs_no_context_length():
    from testkit import core, profiles

    m = profiles.load_model("mxh3")
    assert m.get("model.kind") == "video" and "video" not in core.ROUND_SUITES["language"]
    with pytest.raises(ValueError, match="kind"):
        profiles._validate_model({"model": {"id": "x", "served_name": "x", "kind": "audio"}}, Path("x"))
