"""The leftover check knows a run's processes by kernel ids (session, process group, tracked pid and
start time), not by the run marker or a name: a child that rewrote its environment and title (as
setproctitle leaves SGLang's scheduler) and ignores SIGTERM is still found, killed, and reported
when it cannot be killed."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from testkit import launch
from testkit.launch import ManagedServer, free_port, has_marker

HERE = Path(__file__).resolve().parent.parent
PY = sys.executable


def _wait_pid(pf: Path) -> int:
    for _ in range(100):
        if pf.exists() and pf.read_text().strip():
            return int(pf.read_text())
        time.sleep(0.1)
    raise AssertionError("no pid file")


def _gone(pid: int, s: float = 10.0) -> bool:
    t = time.monotonic() + s
    while time.monotonic() < t:
        st = launch.proc_stat(pid)
        if st is None or st[0] == "Z":
            return True
        time.sleep(0.1)
    return False


def _server(tmp_path, mode, pf):
    argv = [PY, "-m", "testkit.fake_server", "--port", "{port}", "--served-name", "fake-model",
            "--retitled-child", mode, "--retitled-pidfile", str(pf)]
    srv = ManagedServer(argv, free_port(), tmp_path / f"server-{mode}", ready_timeout=60, shutdown_timeout=10)
    return srv


@pytest.mark.parametrize("mode", ["group", "session"])
def test_retitled_child_found_and_killed(tmp_path, mode):
    pf = tmp_path / f"{mode}.pid"
    srv = _server(tmp_path, mode, pf)
    srv.start()
    pid = _wait_pid(pf)
    try:
        assert not has_marker(pid, srv.run_id), "the stand-in should carry no run marker"
        assert b"fake::scheduler" in Path(f"/proc/{pid}/cmdline").read_bytes()
        assert pid in srv.owned()
        srv.stop()
        left = srv.kill_group()
        assert left == [], left
        assert _gone(pid), f"retitled child {pid} ({mode}) survived the clean-up"
        srv.release_reaper()
    finally:
        if not _gone(pid, 0.1):
            os.kill(pid, signal.SIGKILL)


def test_retitled_child_reported_when_it_survives(tmp_path, monkeypatch):
    """A process of the run that no signal removes is reported by name and pid, not missed."""
    pf = tmp_path / "keep.pid"
    srv = _server(tmp_path, "session", pf)
    srv.start()
    pid = _wait_pid(pf)
    try:
        srv.stop()
        real = launch._signal
        monkeypatch.setattr(launch, "_signal", lambda p, sig: None if p == pid else real(p, sig))
        left = srv.cleanup(grace=0.5, kill_wait=1.0)
        assert [x["pid"] for x in left] == [pid], left
        assert "fake::scheduler" in left[0]["cmd"]
    finally:
        os.kill(pid, signal.SIGKILL)
        _gone(pid)
        srv.release_reaper(timeout=5)


def test_reused_pid_is_not_taken():
    """A tracked pid whose start time differs (the pid was reused) is not this run's."""
    srv = ManagedServer(["true"], 1, Path("/nonexistent"))
    p = subprocess.Popen([PY, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        st = launch.proc_stat(p.pid)
        srv._seen[p.pid] = st[3] - 1
        assert p.pid not in srv.owned()
        srv._seen[p.pid] = st[3]
        assert p.pid in srv.owned()
    finally:
        p.kill()
        p.wait()
