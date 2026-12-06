"""Last-resort cleanup of a managed server, for when testkit itself cannot clean up.

testkit stops its server in a ``finally`` block, which covers a normal end, an error and
Ctrl-C. Nothing in-process covers testkit being killed outright (SIGKILL, e.g. a harness
timeout): the server runs in its own session, so it would outlive testkit, keep its port and
possibly its GPU memory. This helper closes that gap.

``ManagedServer`` starts one helper per run, in a session of its own, and keeps the write end
of its stdin. It sends ``pgid <n>`` for every server generation it starts. The helper does
nothing until its stdin reaches end-of-file, which happens however testkit exits; it then
stops what is left:

* each recorded process group, but only while some member still carries this run's
  ``TESTKIT_RUN_ID`` (a reused group id is never signalled);
* every process carrying the marker, inside or outside those groups (engines that fork out of
  the session).

TERM first, KILL after ``grace`` seconds. After a normal run testkit has already cleaned up,
so the helper finds nothing and exits. Self-contained on purpose: it imports nothing from
testkit and runs as ``python reaper.py <run_id> [grace_s]``.
"""

from __future__ import annotations

import os
import signal
import sys
import time


def _stat(pid: int) -> tuple[str, int] | None:
    """(state, process group) of ``pid``, or None if it is gone."""
    try:
        with open(f"/proc/{pid}/stat") as fh:
            f = fh.read().rsplit(")", 1)[1].split()
        return f[0], int(f[2])
    except (OSError, IndexError, ValueError):
        return None


def _marked(pid: int, run_id: str) -> bool:
    try:
        with open(f"/proc/{pid}/environ", "rb") as fh:
            env = fh.read()
    except OSError:
        return False
    return (b"\0TESTKIT_RUN_ID=" + run_id.encode() + b"\0") in (b"\0" + env + b"\0")


def live(run_id: str) -> list[tuple[int, int]]:
    """(pid, process group) of every live, non-zombie process carrying the marker."""
    me = os.getpid()
    out = []
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) == me:
            continue
        st = _stat(int(d))
        if st and st[0] != "Z" and _marked(int(d), run_id):
            out.append((int(d), st[1]))
    return out


def _signal_all(run_id: str, pgids: set[int], sig: int) -> int:
    procs = live(run_id)
    for pg in pgids & {g for _, g in procs}:
        try:
            os.killpg(pg, sig)
        except (ProcessLookupError, PermissionError):
            pass
    for pid, _ in procs:
        try:
            os.kill(pid, sig)
        except (ProcessLookupError, PermissionError):
            pass
    return len(procs)


def reap(run_id: str, pgids: set[int], grace: float) -> int:
    """TERM, wait up to ``grace`` s, KILL, wait up to 10 s; returns how many remain."""
    if not _signal_all(run_id, pgids, signal.SIGTERM):
        return 0
    end = time.monotonic() + grace
    while live(run_id) and time.monotonic() < end:
        time.sleep(0.25)
    _signal_all(run_id, pgids, signal.SIGKILL)
    end = time.monotonic() + 10.0
    while live(run_id) and time.monotonic() < end:
        time.sleep(0.25)
    return len(live(run_id))


def main(argv: list[str]) -> int:
    run_id = argv[1]
    grace = float(argv[2]) if len(argv) > 2 else 10.0
    # A Ctrl-C or a closed terminal reaches testkit, which cleans up itself; the helper must
    # still be there afterwards in case that cleanup is cut short.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    pgids: set[int] = set()
    for line in sys.stdin:   # end-of-file: testkit has exited (or released the helper)
        w = line.split()
        if len(w) == 2 and w[0] == "pgid" and w[1].isdigit():
            pgids.add(int(w[1]))
    left = reap(run_id, pgids, grace)
    if left:
        print(f"testkit reaper: {left} process(es) of run {run_id} still alive", file=sys.stderr, flush=True)
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
