"""sglang-dp-rank-compat.py (the router's data_parallel_rank copied to routed_dp_rank) and sglang-sticky-check.py
(one prompt N times through the router: every repeat must hit), with stand-in servers."""

from __future__ import annotations

import asyncio
import http.server
import importlib.util
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMPAT = ROOT / "jobs" / "internal" / "sglang-dp-rank-compat.py"
STICKY = ROOT / "jobs" / "internal" / "sglang-sticky-check.py"
pytestmark = pytest.mark.skipif(not COMPAT.exists(), reason="internal job scripts are not published")


def _compat():
    spec = importlib.util.spec_from_file_location("dp_rank_compat", COMPAT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rewrite_copies_the_rank_only_when_routed_dp_rank_is_unset():
    c = _compat()
    out = c.rewrite(json.dumps({"model": "m", "data_parallel_rank": 3}).encode())
    assert json.loads(out) == {"model": "m", "data_parallel_rank": 3, "routed_dp_rank": 3}
    assert c.rewrite(json.dumps({"data_parallel_rank": 3, "routed_dp_rank": 1}).encode()) is None
    assert c.rewrite(json.dumps({"data_parallel_rank": None}).encode()) is None
    assert c.rewrite(b'{"model": "m"}') is None
    assert c.rewrite(b"data_parallel_rank but not json") is None
    assert c.rewrite(b'["data_parallel_rank"]') is None


def _through(mw_cls, scope, chunks):
    seen = {}

    async def inner(sc, receive, send):
        m = await receive()
        seen["body"], seen["headers"] = m["body"], dict(sc["headers"])
        seen["next"] = await receive()

    msgs = [{"type": "http.request", "body": b, "more_body": i < len(chunks) - 1} for i, b in enumerate(chunks)]
    msgs.append({"type": "http.disconnect"})

    async def recv():
        return msgs.pop(0)

    asyncio.run(mw_cls(inner)(scope, recv, None))
    return seen


def test_the_middleware_rewrites_a_chunked_post_body_and_its_length_then_hands_receive_back():
    c = _compat()
    body = json.dumps({"model": "m", "messages": [], "data_parallel_rank": 6}).encode()
    seen = _through(c.DpRankCompat, {"type": "http", "method": "POST",
                                     "headers": [(b"content-length", str(len(body)).encode())]}, [body[:9], body[9:]])
    assert json.loads(seen["body"])["routed_dp_rank"] == 6
    assert int(seen["headers"][b"content-length"]) == len(seen["body"])
    assert seen["next"] == {"type": "http.disconnect"}     # the client's later messages still arrive


def test_the_middleware_leaves_other_requests_alone():
    c = _compat()
    body = b'{"model": "m"}'
    seen = _through(c.DpRankCompat, {"type": "http", "method": "POST", "headers": [(b"content-length", b"14")]}, [body])
    assert seen["body"] == body and seen["headers"][b"content-length"] == b"14"


class _Cache(http.server.BaseHTTPRequestHandler):
    """/v1/models, and chat completions whose cached_tokens follow the class's pattern."""
    hits: list[int] = []

    def log_message(self, *a):
        pass

    def _j(self, o):
        b = json.dumps(o).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._j({"data": []})

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        cached = self.hits.pop(0) if self.hits else 0
        self._j({"usage": {"prompt_tokens": 1000, "completion_tokens": 1,
                           "prompt_tokens_details": {"cached_tokens": cached}}})


@pytest.mark.parametrize("hits,ok", [([0] + [992] * 8, True), ([0, 992, 0, 992, 992, 992, 992, 992, 992], False),
                                     ([0] * 9, False)])
def test_sticky_check_needs_every_repeat_to_hit(hits, ok):
    handler = type("H", (_Cache,), {"hits": list(hits)})
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        r = subprocess.run([sys.executable, "-I", str(STICKY), "--port", str(srv.server_port), "--model", "m",
                            "--words", "50", "--n", "9", "--pid", str(os.getpid()), "--wait-s", "20"],
                           capture_output=True, text=True, timeout=60)
    finally:
        srv.shutdown()
    assert (r.returncode == 0) is ok, r.stdout + r.stderr
    assert ("STICKY_OK" if ok else "STICKY_FAIL") in r.stdout
