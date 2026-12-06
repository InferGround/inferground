"""Think tags with a suffix (a template that tags them, e.g. <think:opensource>) are think tags too: the
content-leak check of api.reasoning.split, the engine-neutral comparable form and the answer part all
recognise them, as they do the plain <think> / </think>."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from testkit.client import THINK_TAG, answer_part, comparable  # noqa: E402


def test_leak_check_sees_suffixed_tags():
    for leaked in ("<think>x", "a</think>b", "<think:opensource>x", "a</think:opensource>b"):
        assert THINK_TAG.search(leaked), leaked
    for clean in ("no tags here", "<thinking>", "<thinker>", "think: done"):
        assert not THINK_TAG.search(clean), clean


def test_comparable_drops_plain_and_suffixed_tags():
    assert comparable("<think>r</think>\x00a") == comparable("<think:opensource>r</think:opensource>\x00a") == "ra"


def test_answer_part_after_the_last_closing_tag():
    assert answer_part("\x00reason</think>answer") == "answer"
    assert answer_part("\x00reason</think:opensource>answer") == "answer"
    assert answer_part("\x00a</think>b</think:opensource>c") == "c"
    assert answer_part("r\x00plain answer") == "plain answer"
    assert answer_part("\x00unfinished", always_thinks=True) == ""
