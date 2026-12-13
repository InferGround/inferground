"""testkit.video: the recording of a reference engine's outputs, on the CPU fake."""
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from testkit import video

ROOT = Path(__file__).resolve().parents[1]


def _case(cid, seed=1, n=1, **kw):
    return {"id": cid, "group": "g", "body": {"prompt": "a cat {media}", "task": "t2va", "seed": seed,
            "num_outputs_per_prompt": n, "target": {"duration_seconds": 5}}, **kw}


@pytest.fixture
def server(request):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    p = subprocess.Popen([sys.executable, str(ROOT / "tests" / "fake_video_server.py"), str(port),
                          *getattr(request, "param", [])])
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


SPEC = {"cases": [_case("a"), _case("two", 2, 2), {**_case("other"), "group": "h"}, _case("again", same_as="a")],
        "calls": [{"id": "gone", "method": "GET", "path": "/v1/videos/none"},
                  {"id": "raw", "method": "POST", "path": "/v1/videos", "raw": "{"},
                  {"id": "form", "method": "POST", "path": "/v1/videos", "form": {"n": "x"}},
                  {"id": "del", "method": "DELETE", "path": "/v1/videos/{first}"},
                  {"id": "after", "method": "GET", "path": "/v1/videos/{first}"}]}


def test_records_a_group(tmp_path, server):
    assert video.record(server, SPEC, "g", "/m", tmp_path / "o") == 0
    ref = json.loads((tmp_path / "o" / "reference.json").read_text())
    assert ref["ok"] and list(ref["sha256"]) == ["a", "two", "again"]
    assert len(ref["sha256"]["two"]) == 2 and ref["sha256"]["a"] == ref["sha256"]["again"]
    calls = {c["id"]: c["status"] for c in map(json.loads, (tmp_path / "o" / "calls.jsonl").read_text().splitlines())}
    assert calls == {"gone": 404, "raw": 400, "form": 400, "del": 200, "after": 404}


@pytest.mark.parametrize("server", [["--drift"]], indirect=True)
def test_an_output_that_changes_is_no_reference(tmp_path, server):
    assert video.record(server, SPEC, "g", "/m", tmp_path / "o") == 1
    ref = json.loads((tmp_path / "o" / "reference.json").read_text())
    assert "differs from a's" in ref["bad"]["again"] and "again" not in ref["sha256"]


def test_expect_failed_jobs_and_the_deadline(tmp_path, server):
    spec = {"cases": [_case("a", expect="00"), {**_case("b"), "body": {"prompt": ""}}], "calls": []}
    assert video.record(server, spec, "g", "/m", tmp_path / "o") == 1
    bad = json.loads((tmp_path / "o" / "reference.json").read_text())["bad"]
    assert "an earlier run gave 00" in bad["a"] and "not completed: POST 400" in bad["b"]
    assert video.record(server, SPEC, "g", "/m", tmp_path / "late", deadline=time.time() - 1) == 1


def test_case_files_are_consistent():
    for f in (ROOT / "profiles" / "video").glob("*.json"):
        spec = json.loads(f.read_text())
        groups = {c["id"]: c["group"] for c in spec["cases"]}
        assert len(groups) == len(spec["cases"]) and len({c["id"] for c in spec["calls"]}) == len(spec["calls"])
        assert all(groups.get(c["same_as"]) == c["group"] for c in spec["cases"] if "same_as" in c)
