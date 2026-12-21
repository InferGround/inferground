"""free_port: below the ephemeral range, with every port an engine derives from it free."""

from __future__ import annotations

import random
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from testkit import launch  # noqa: E402


def test_a_port_with_all_its_offsets_free_below_the_ephemeral_range():
    p = launch.free_port()
    assert launch.PORT_LOW <= p <= launch.PORT_HIGH - 240
    with socket.socket() as s:
        s.bind(("127.0.0.1", p))


def test_a_port_whose_offset_is_taken_is_skipped():
    taken = {12000 + 235}   # the detokenizer offset of 12000
    p = launch.free_port(rng=random.Random(0), free=lambda q: q not in taken)
    assert p + 235 not in taken and all((p + o) not in taken for o in launch.PORT_OFFSETS)
    order = iter([12000, 12100])

    class R:
        def sample(self, pop, k):
            return [next(order), next(order)]
    assert launch.free_port(rng=R(), free=lambda q: q not in taken) == 12100
