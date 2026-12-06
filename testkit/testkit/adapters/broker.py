"""Internal job adapter (`run --submit broker`). Optional; external users never need it.

It does not submit anything. It writes a plan line in the format of the
release team's serial submitter (``label<TAB>time<TAB>payload``) plus a
self-contained payload script, and prints both, so the queue owner can append
the line to its plan. The lease time is the sum of the hardware profile's
budgets for the requested suites (plus a 15 minute start-up margin).
"""

from __future__ import annotations

import math
import os
import shlex
import sys
from pathlib import Path

from testkit import profiles

_DROP_WITH_VALUE = {"--submit"}


def _payload_argv(argv: list[str]) -> list[str]:
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
            continue
        if a in _DROP_WITH_VALUE:
            skip = True
            continue
        if a.startswith("--submit="):
            continue
        out.append(a)
    return out


def lease_minutes(hw, suites: list[str]) -> int:
    total = sum(profiles.parse_duration(hw.get(f"budgets.{s}", "1h")) for s in suites)
    return int(math.ceil(total / 60.0)) + 15


def submit(args) -> int:
    from testkit.cli import _suites

    hw = profiles.load_hw(args.hw)
    suites = _suites(args.suite)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parent.parent.parent
    argv = _payload_argv(sys.argv[1:])
    env = {k: v for k, v in os.environ.items() if k.startswith("TESTKIT_")}
    script = out / "payload.sh"
    lines = ["#!/usr/bin/env bash", "set -euo pipefail", f"cd {shlex.quote(str(root))}"]
    lines += [f"export {k}={shlex.quote(v)}" for k, v in sorted(env.items())]
    lines.append(" ".join([shlex.quote(sys.executable), "-m", "testkit"] + [shlex.quote(a) for a in argv]))
    script.write_text("\n".join(lines) + "\n")
    script.chmod(0o755)
    label = f"testkit-{args.model}-{'-'.join(suites) if len(suites) < 4 else 'full'}"
    plan = f"{label}\t{lease_minutes(hw, suites)}m\tbash {script}\n"
    (out / "plan.line").write_text(plan)
    print(f"testkit broker adapter: payload {script}")
    print(f"testkit broker adapter: plan line (hand to the queue owner):\n{plan}", end="")
    return 0
