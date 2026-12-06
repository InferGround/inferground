"""The guard reports STALL when its process is not scheduled for stall_s or more: a child process runs
a Guard and is stopped with SIGSTOP for longer than its threshold, then resumed."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from testkit.guard import Guard  # noqa: E402

CHILD = """
import json, sys, time
sys.path.insert(0, {root!r})
from testkit.guard import Guard
g = Guard(interval=0.2, gpu="none", stall_s=1.5).start()
print("ready", flush=True)
sys.stdin.readline()   # the parent says when to stop, so a pause always falls inside the guarded window
print(json.dumps(g.stop()), flush=True)
"""


def _run_child(pause_s: float) -> dict:
    p = subprocess.Popen([sys.executable, "-c", CHILD.format(root=str(ROOT))],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "ready"
        time.sleep(0.5)
        if pause_s:
            os.kill(p.pid, signal.SIGSTOP)
            time.sleep(pause_s)
            os.kill(p.pid, signal.SIGCONT)
            time.sleep(0.5)  # the sampler wakes, late, before the stop
        out, _ = p.communicate("stop\n", timeout=60)
    finally:
        if p.poll() is None:
            p.kill()
    return json.loads(out.strip().splitlines()[-1])


def test_a_paused_process_is_a_stall():
    s = _run_child(pause_s=3.0)
    assert s["guard"] == "STALL", s
    assert s["stall_max_s"] >= 1.5 and s["stall_events"], s


def test_no_pause_is_no_stall():
    s = _run_child(pause_s=0)
    assert s["guard"] == "ok", s
    assert s["stall_max_s"] < 1.5 and not s["stall_events"], s


def test_a_stall_the_caller_saw_is_reported():
    g = Guard(interval=0.1, gpu="none").start()
    g.mark_stall("no new token for 120 s")
    s = g.stop()
    assert s["guard"] == "STALL" and s["stall_events"][0]["reason"] == "no new token for 120 s"
