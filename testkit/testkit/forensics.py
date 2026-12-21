"""What is left to read after a managed server crashed or got stuck: one directory per event.

crash-<n>/ under the suite's output directory holds the server log of that generation, its last /metrics
(when it still answers), nvidia-smi, the kernel log tail (when readable), and every thread's stack of each
server process still alive (eu-stack, else gdb in batch mode; neither installed: noted). Nothing here judges:
the runner records the event and its directory, the reader reads it.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

MAX_STACK_PIDS = 16
STACK_TIMEOUT_S = 60
NOTE = "README.txt"
ATTACH_DENIED = ("Could not attach to process", "Operation not permitted", "ptrace: ")


def _run(cmd: list[str], timeout: float) -> tuple[int | None, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout + (("\n" + p.stderr) if p.stderr else "")
    except subprocess.TimeoutExpired:
        return None, f"timed out after {timeout:.0f} s"
    except OSError as e:
        return None, str(e)


def stack_tool() -> list[str] | None:
    """The command prefix that prints every thread's stack of one pid (the pid is appended)."""
    if shutil.which("eu-stack"):
        return ["eu-stack", "-p"]
    if shutil.which("gdb"):
        return ["gdb", "-q", "-batch", "-nx", "-ex", "set pagination off", "-ex", "thread apply all bt", "-p"]
    return None


def capture(ctx, kind: str, reason: str, case: str | None) -> dict:
    """One event (kind 'crash' or 'stuck') of ctx.server: write crash-<n>/ and return its manifest."""
    from testkit.core import nvidia_smi

    srv = ctx.server
    n = len(getattr(ctx, "forensics", [])) + 1
    d = ctx.out_dir / f"crash-{n}"
    d.mkdir(parents=True, exist_ok=True)
    man: dict = {"n": n, "kind": kind, "reason": reason, "case": case, "generation": srv.generation,
                 "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "dir": str(d.relative_to(ctx.out_dir)), "files": []}
    log = Path(srv.log_dir) / f"server.{srv.generation}.log"
    if log.is_file():
        shutil.copyfile(log, d / log.name)
        man["files"].append(log.name)
    if srv.alive():
        try:
            from testkit.suites.robust import scrape

            m = scrape(ctx.client)
        except Exception:  # noqa: BLE001 - a server that does not answer leaves no metrics
            m = None
        if m is not None:
            (d / "metrics.json").write_text(json.dumps(m, sort_keys=True) + "\n")
            man["files"].append("metrics.json")
    if nvidia_smi():
        _, out = _run([nvidia_smi()], 30)
        (d / "nvidia-smi.txt").write_text(out)
        man["files"].append("nvidia-smi.txt")
    rc, out = _run(["dmesg", "-T"], 20)
    if rc == 0 and out:
        (d / "dmesg-tail.txt").write_text("\n".join(out.splitlines()[-300:]) + "\n")
        man["files"].append("dmesg-tail.txt")
    else:
        man["dmesg"] = "not readable"
    pids = srv.tree()[:MAX_STACK_PIDS]
    tool = stack_tool()
    man["stacks"] = {"tool": tool[0] if tool else None, "pids": pids}
    try:
        man["stacks"]["ptrace_scope"] = int(Path("/proc/sys/kernel/yama/ptrace_scope").read_text())
    except (OSError, ValueError):
        pass
    if pids and tool:
        denied = 0
        for pid in pids:
            _, out = _run(tool + [str(pid)], STACK_TIMEOUT_S)
            (d / f"stack.{pid}.txt").write_text(out)
            man["files"].append(f"stack.{pid}.txt")
            denied += any(m in out for m in ATTACH_DENIED)
        if denied:
            man["stacks"]["note"] = (f"{denied} of {len(pids)} processes could not be attached (ptrace_scope "
                                     f"{man['stacks'].get('ptrace_scope')}: only an ancestor may attach); "
                                     "a Rust engine's panic stack is in its log (RUST_BACKTRACE=1)")
    elif pids:
        man["stacks"]["note"] = "no stack tool on this host (eu-stack or gdb)"
    else:
        man["stacks"]["note"] = "no server process alive"
    (d / NOTE).write_text(json.dumps(man, indent=1) + "\n")
    return man
