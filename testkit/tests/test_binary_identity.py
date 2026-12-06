"""The binary under test's identity in result env: binary_sha256 is the sha256
of the binary that actually runs, not of a launcher script in front of it (a V4.1-Flash launch through
the internal V4.1-Flash launcher recorded the script's sha). A launcher declares its target with a
TESTKIT_PRINT_TARGET hook; its own sha goes to launcher_sha256; one without the hook leaves
binary_sha256 empty with the reason. The kernel library next to the binary is identified by its STAMP."""

from __future__ import annotations

import hashlib
import stat
from pathlib import Path

import pytest

from testkit.runner import binary_info

ROOT = Path(__file__).resolve().parents[1]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _fake_install(tmp: Path) -> Path:
    d = tmp / "install"
    (d / "inferground-kernels" / "dsv41f").mkdir(parents=True)
    (d / "inferground-kernels" / "STAMP").write_text("0123456789abcdef\n")
    b = d / "inferground"
    b.write_bytes(b"\x7fELF\x02\x01\x01" + b"\0" * 57 + b"fake binary under test")
    b.chmod(b.stat().st_mode | stat.S_IXUSR)
    return b


def _script(p: Path, body: str) -> Path:
    p.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body)
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return p


def test_a_binary_is_its_own_identity(tmp_path):
    b = _fake_install(tmp_path)
    got = binary_info(str(b))
    assert got["binary_sha256"] == _sha(b) and got["binary_path"] == str(b)
    assert got.get("launcher_sha256") is None
    assert got["kernels"] == {"dir": str(b.parent / "inferground-kernels"), "stamp": "0123456789abcdef",
                              "groups": ["dsv41f"]}, got["kernels"]


def test_a_launcher_records_the_binary_it_runs(tmp_path, monkeypatch):
    b = _fake_install(tmp_path)
    monkeypatch.setenv("FAKE_BIN", str(b))
    w = _script(tmp_path / "launch.sh",
                'if [ "${TESTKIT_PRINT_TARGET:-}" = 1 ]; then printf "%s\\n" "$FAKE_BIN"; exit 0; fi\n'
                'exec "$FAKE_BIN" "$@"\n')
    got = binary_info(str(w))
    assert got["binary_sha256"] == _sha(b) != _sha(w), got           # red before 2026-11-29: the script's sha
    assert got["launcher_sha256"] == _sha(w) and got["launcher"] == str(w) and got["binary_path"] == str(b)
    assert got["kernels"]["stamp"] == "0123456789abcdef"


def test_a_launcher_without_the_hook_is_never_taken_for_the_binary(tmp_path):
    b = _fake_install(tmp_path)
    marker = tmp_path / "ran"
    w = _script(tmp_path / "opaque.sh", f'touch {marker}\nexec "{b}" "$@"\n')
    got = binary_info(str(w))
    assert got["binary_sha256"] is None and got["launcher_sha256"] == _sha(w), got
    assert "TESTKIT_PRINT_TARGET" in got["binary_sha256_unknown"]
    # the target query never runs it (only `info --json` does, as before)
    del marker


def test_the_internal_v41f_launcher_declares_its_binary(tmp_path, monkeypatch):
    launcher = ROOT / "jobs" / "internal" / "v41f-serve-launch.sh"
    if not launcher.exists():
        pytest.skip("internal launcher not present")
    b = _fake_install(tmp_path)
    monkeypatch.setenv("V41F_BIN", str(b))
    got = binary_info(str(launcher))
    assert got["binary_sha256"] == _sha(b) and got["binary_path"] == str(b), got
    assert got["launcher_sha256"] == _sha(launcher)


def test_round_summary_flags_older_shas():
    """round-summary: a result recorded before the fix (no binary_path) says its binary_sha256 may be a
    launcher's; a new one carries the launcher's sha and the kernel stamp beside it."""
    from testkit.cli import _binary_of
    old = _binary_of({"env": {"binary_sha256": "ab" * 32, "binary_info": {"git_sha": "a1b2" * 5, "kernel_stamp": "k"}}})
    assert "before 2026-11-29" in old["binary_sha256_note"] and old["git_sha"] == "a1b2a1b2a"
    new = _binary_of({"env": {"binary_sha256": "cd" * 32, "binary_path": "/x/inferground", "launcher_sha256": "ef" * 32,
                              "kernels": {"stamp": "s1"}, "binary_info": {"git_sha": "a1b2" * 5}}})
    assert "binary_sha256_note" not in new and new["launcher_sha256"] == "ef" * 8 and new["kernels_stamp"] == "s1"
