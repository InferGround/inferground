"""A port testkit picked can be taken between the check and the server's bind (parallel runs pick from one
range): the readiness probe must not take another process's answer for this server's, and a start that
finds its port taken moves to a fresh one once when testkit picked the port."""
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from testkit.launch import ManagedServer, PortTaken, free_port

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def _other_server(port):
    """A fake server outside any ManagedServer's tree, answering on `port`."""
    p = subprocess.Popen([PY, "-m", "testkit.fake_server", "--port", str(port), "--served-name", "fake-model"],
                         cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    t_end = time.monotonic() + 60
    while time.monotonic() < t_end:
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                return p
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    p.kill()
    raise RuntimeError("the other server did not come up")


def _late_server(tmp_path, port, auto_port):
    """Binds its port only after 4 s (a front that starts its ranks first): until then another process on
    the port answers the readiness probe."""
    argv = ["sh", "-c", f"sleep 4; exec {PY} -m testkit.fake_server --port {{port}} --served-name fake-model"]
    return ManagedServer(argv, port, tmp_path / "server", ready_timeout=60, shutdown_timeout=10, auto_port=auto_port)


@pytest.mark.parametrize("auto_port", [False, True])
def test_an_answer_from_another_process_is_not_ready(tmp_path, auto_port):
    port = free_port()
    other = _other_server(port)
    srv = _late_server(tmp_path, port, auto_port)
    try:
        if not auto_port:
            with pytest.raises(PortTaken):
                srv.start()
            assert not srv.alive()
        else:
            srv.start()
            assert srv.port != port and srv.alive()
            assert httpx.get(f"{srv.base_url}/health", timeout=5).status_code == 200
        assert other.poll() is None, "the other process is never signalled"
    finally:
        if srv.alive():
            srv.stop(timeout=10)
        srv.kill_group()
        srv.release_reaper()
        other.kill()
        other.wait()


def test_a_port_in_use_at_bind_moves_once(tmp_path):
    """The server itself fails to bind (EADDRINUSE in its log): with a picked port it starts again on another."""
    port = free_port()
    other = _other_server(port)
    argv = [PY, "-m", "testkit.fake_server", "--port", "{port}", "--served-name", "fake-model"]
    srv = ManagedServer(argv, port, tmp_path / "server", ready_timeout=60, shutdown_timeout=10, auto_port=True)
    try:
        srv.start()
        assert srv.port != port and srv.generation == 2
    finally:
        if srv.alive():
            srv.stop(timeout=10)
        srv.kill_group()
        srv.release_reaper()
        other.kill()
        other.wait()


def test_a_killed_fake_server_leaves_no_worker():
    p = _other_server(free_port())
    kids = [int(x) for x in open(f"/proc/{p.pid}/task/{p.pid}/children").read().split()]
    assert kids
    p.kill()
    p.wait()
    end = time.time() + 10
    while any(os.path.exists(f"/proc/{k}") for k in kids) and time.time() < end:
        time.sleep(0.1)
    assert not [k for k in kids if os.path.exists(f"/proc/{k}")]
