"""No server process outlives testkit, however testkit ends.

The stub server's leader exits on SIGTERM like a well-behaved front end, but the worker it
forks ignores SIGTERM and never exits on its own (a rank or engine core stuck in a call). testkit
is then stopped while it waits for the server to become ready or while a case is running, by
SIGTERM, SIGINT or SIGKILL. Afterwards neither process may be left (the leader alone held the port).
SIGKILL cannot be caught: that case relies on the reaper (testkit/reaper.py).
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable

STUB = r'''
import http.server, os, signal, sys, time
port, pids, ready, posted = int(sys.argv[1]), sys.argv[2], sys.argv[3] == "1", sys.argv[4]
kid = os.fork()
if kid == 0:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)   # the worker that never exits on its own
    while True:
        time.sleep(60)
with open(pids + ".tmp", "w") as fh:
    fh.write(f"{os.getpid()} {kid}\n")
os.replace(pids + ".tmp", pids)
if not ready:
    while True:
        time.sleep(60)

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        body = b'{"object": "list", "data": [{"id": "fake-model", "object": "model"}]}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_POST(self):
        open(posted, "a").close()
        time.sleep(600)                                # a case is running when testkit is stopped

http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
'''


def _alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def _wait(cond, timeout: float) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.2)
    return cond()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _scenario(tmp: Path, sig: int, ready: bool) -> None:
    stub = tmp / "stub.py"
    stub.write_text(STUB)
    pids, posted = tmp / "pids", tmp / "posted"
    port = _free_port()
    env = dict(os.environ)
    env["TESTKIT_BASELINES"] = str(tmp / "baselines")
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = f"{PY} {stub} {{port}} {pids} {int(ready)} {posted}"
    p = subprocess.Popen([PY, "-m", "testkit", "run", "--model", "fake", "--hw", "cpu", "--suite", "api",
                          "--only", "api.chat.schema", "--guard-gpu", "none", "--port", str(port),
                          "--launch-cmd", cmd, "--ready-timeout", "300", "--timeout", "900",
                          "--out", str(tmp / "out")],
                         cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         # SIGINT as at a terminal: a suite started in the background of a non-interactive
                         # shell inherits it ignored, and then testkit could not be interrupted at all
                         preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
    leader = worker = None
    try:
        assert _wait(pids.exists, 60), "the stub server did not start"
        leader, worker = map(int, pids.read_text().split())
        if ready:
            assert _wait(posted.exists, 120), "no case reached the server"
        else:
            time.sleep(1.0)  # testkit is polling for readiness
        p.send_signal(sig)
        p.wait(timeout=180)
        # SIGKILL: the reaper needs its TERM grace (10 s) before it kills the worker
        assert _wait(lambda: not _alive(leader) and not _alive(worker), 60), (
            f"left behind: leader {_alive(leader)}, worker {_alive(worker)}")
        # The leader alone held the port (the worker is forked before it binds), so the port is free
        # once the leader is gone; probing it here would race other tests that take free ports.
    finally:
        if p.poll() is None:
            p.kill()
        for pid in (leader, worker):  # only the stub's own pids, recorded above
            if pid and _alive(pid):
                os.kill(pid, signal.SIGKILL)


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT, signal.SIGKILL], ids=["term", "int", "kill"])
def test_stopped_while_waiting_for_ready(tmp_path, sig):
    _scenario(tmp_path, sig, ready=False)


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT, signal.SIGKILL], ids=["term", "int", "kill"])
def test_stopped_while_a_case_runs(tmp_path, sig):
    _scenario(tmp_path, sig, ready=True)


def test_reaper_stops_a_group_left_behind(tmp_path):
    """The reaper on its own: its stdin closes (testkit gone) while a marked group is still alive."""
    run_id = "orphan-test-" + os.urandom(6).hex()
    env = dict(os.environ, TESTKIT_RUN_ID=run_id)
    stub = tmp_path / "stub.py"
    stub.write_text(STUB)
    pids = tmp_path / "pids"
    srv = subprocess.Popen([PY, str(stub), "0", str(pids), "0", str(tmp_path / "posted")], env=env,
                           start_new_session=True)
    r = subprocess.Popen([PY, str(ROOT / "testkit" / "reaper.py"), run_id, "2"], stdin=subprocess.PIPE, text=True,
                         env={k: v for k, v in os.environ.items() if k != "TESTKIT_RUN_ID"}, start_new_session=True)
    leader = worker = None
    try:
        assert _wait(pids.exists, 30)
        leader, worker = map(int, pids.read_text().split())
        r.stdin.write(f"pgid {srv.pid}\n")
        r.stdin.close()
        assert r.wait(timeout=30) == 0
        srv.wait(timeout=10)
        assert _wait(lambda: not _alive(worker), 10)
    finally:
        for pid in (leader, worker):
            if pid and _alive(pid):
                os.kill(pid, signal.SIGKILL)
        if r.poll() is None:
            r.kill()


def test_reaper_after_a_clean_run_signals_nothing(tmp_path):
    """Nothing marked is alive: the reaper exits at once without signalling anything."""
    r = subprocess.run([PY, str(ROOT / "testkit" / "reaper.py"), "nothing-" + os.urandom(6).hex(), "2"],
                       input="pgid 1\n", text=True, capture_output=True, timeout=30)
    assert r.returncode == 0 and r.stderr == ""
