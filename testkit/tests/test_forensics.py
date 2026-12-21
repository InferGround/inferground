"""testkit.forensics: crash-<n>/ holds the server log, the evidence that can be read, and the stacks of the
server processes still alive (or a note saying why there are none)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from testkit import forensics  # noqa: E402


class _Srv:
    def __init__(self, log_dir: Path, pids: list[int]):
        self.log_dir, self.generation, self._pids = log_dir, 2, pids

    def alive(self) -> bool:
        return bool(self._pids)

    def tree(self) -> list[int]:
        return list(self._pids)


class _Client:
    base_url = "http://127.0.0.1:9"


def _ctx(tmp: Path, pids: list[int]):
    (tmp / "server").mkdir()
    (tmp / "server" / "server.2.log").write_text("panicked at src/x.rs:1\n")
    return SimpleNamespace(server=_Srv(tmp / "server", pids), client=_Client(), out_dir=tmp, forensics=[])


def test_a_dead_server_leaves_its_log_and_says_why_there_are_no_stacks(tmp_path, monkeypatch):
    monkeypatch.setenv("TESTKIT_NO_NVIDIA_SMI", "1")
    man = forensics.capture(_ctx(tmp_path, []), "crash", "server process exited (code 9)", "x.case")
    d = tmp_path / man["dir"]
    assert man["n"] == 1 and (d / "server.2.log").read_text().startswith("panicked")
    assert man["stacks"]["note"] == "no server process alive"
    assert json.loads((d / "README.txt").read_text())["reason"] == "server process exited (code 9)"


def test_a_live_server_gets_a_stack_per_process_or_a_note(tmp_path, monkeypatch):
    monkeypatch.setenv("TESTKIT_NO_NVIDIA_SMI", "1")
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        time.sleep(0.3)
        man = forensics.capture(_ctx(tmp_path, [p.pid]), "stuck", "suite budget exhausted", None)
    finally:
        p.kill()
        p.wait()
    d = tmp_path / man["dir"]
    if forensics.stack_tool():
        assert (d / f"stack.{p.pid}.txt").is_file() and man["stacks"]["tool"] in ("eu-stack", "gdb")
        text = (d / f"stack.{p.pid}.txt").read_text()
        if any(m in text for m in forensics.ATTACH_DENIED):   # a host that lets only ancestors attach
            assert "could not be attached" in man["stacks"]["note"]
    else:
        assert man["stacks"]["note"].startswith("no stack tool")
