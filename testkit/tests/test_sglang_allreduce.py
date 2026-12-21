"""A managed SGLang whose custom allreduce did not come up (silent NCCL fall back) makes the suite ERROR."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from testkit.runner import sglang_allreduce  # noqa: E402

ARGS = "[2026-12-15 01:00:00] server_args={'model_path': 'm', 'tp_size': 8, 'dp_size': 8}\n"


def _log(d: Path, gen: int, body: str) -> None:
    d.mkdir(exist_ok=True)
    (d / f"server.{gen}.log").write_text(ARGS + body)


def test_config_line_or_workspace_is_ok(tmp_path):
    _log(tmp_path, 1, "[x DP0 TP0 EP0] All Reduce config: symmetric_memory = 48.01 MB\n")
    _log(tmp_path, 2, "[x DP0 TP0] Symmetric workspace #0 (4, world_size=8): 48.02 MB, requests:\n"
                      "  custom_all_reduce_v2: slot = 2097152 B\n")
    assert [a["ok"] for a in sglang_allreduce(tmp_path)] == [True, True]


def test_failed_setup_or_no_config_is_not(tmp_path):
    _log(tmp_path, 1, "WARNING Setup Custom allreduce failed with Failed to bind socket. To silence this\n"
                      "All Reduce config: symmetric_memory = 48.01 MB\n")
    _log(tmp_path, 2, "nothing about allreduce\n")
    r = sglang_allreduce(tmp_path)
    assert [a["ok"] for a in r] == [False, False] and "Failed to bind socket" in r[0]["failed"][0]


def test_single_gpu_and_foreign_logs(tmp_path):
    (tmp_path / "server.1.log").write_text("[x] server_args={'tp_size': 1}\nready\n")
    (tmp_path / "server.2.log").write_text("inferground: ready\n")
    assert [(a["generation"], a["ok"]) for a in sglang_allreduce(tmp_path)] == [("1", True)]
