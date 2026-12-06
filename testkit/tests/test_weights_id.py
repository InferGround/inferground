"""weights-id ignores Python bytecode an engine may write next to the weights' encoding module."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from testkit.data import weights_id  # noqa: E402


def test_bytecode_does_not_change_the_id(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "encoding").mkdir()
    (tmp_path / "encoding" / "encoding.py").write_text("x = 1\n")
    before = weights_id(tmp_path)
    (tmp_path / "encoding" / "__pycache__").mkdir()
    (tmp_path / "encoding" / "__pycache__" / "encoding.cpython-312.pyc").write_bytes(b"\x00" * 64)
    (tmp_path / "stray.pyc").write_bytes(b"\x00")
    assert weights_id(tmp_path) == before
    (tmp_path / "encoding" / "encoding.py").write_text("x = 22\n")
    assert weights_id(tmp_path) != before
