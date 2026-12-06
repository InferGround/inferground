"""The crash watchdog leaves alone the server a destructive case took down, and watches a restarted one."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from testkit.runner import CrashWatch  # noqa: E402


class _Srv:
    def __init__(self):
        self.generation, self.up, self.proc = 1, True, SimpleNamespace(returncode=None)

    def alive(self):
        return self.up

    def log_size(self):
        return 0

    def log_since(self, offset):
        return ""

    def failure_excerpt(self, runtime=True):
        return ""


def test_destructive_generation_is_quiet(tmp_path):
    srv = _Srv()
    ctx = SimpleNamespace(server=srv, expect_server_down=False, server_crash=None, quiet_generation=None)
    w = CrashWatch(ctx, tmp_path / "ABORT")
    w.case = "stability.worker_kill"
    srv.up, srv.proc.returncode = False, 3      # killed on purpose; the case is over, the flag cleared
    ctx.quiet_generation = srv.generation
    w.check()
    assert ctx.server_crash is None and not (tmp_path / "ABORT").exists()
    srv.generation, srv.up = 2, True            # restarted: watched again
    w.check()
    assert ctx.server_crash is None
    srv.up, srv.proc.returncode = False, 1
    w.check()
    assert ctx.server_crash and "exited (code 1)" in ctx.server_crash["reason"]
