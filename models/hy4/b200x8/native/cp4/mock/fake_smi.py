#!/usr/bin/env python3
"""fake_smi.py -- answers ctxprobe.py's two nvidia-smi queries from cudart_ctx_stub.c's context files (rehearsal only).

A context counts while its process is alive. Every GPU has 183,359 MiB, 1,024 of them used before any context.
Usage: fake_smi.py --query-gpu=... --format=... | --query-compute-apps=... --format=...   (CTX_STUB_DIR set)
English-only code (gate: scripts/check-code-english.sh).
"""
import os
import sys

TOTAL, BASE = 183359, 1024


def contexts():
    d = os.environ["CTX_STUB_DIR"]
    out = []
    for name in sorted(os.listdir(d)):
        parts = name.split(".")
        if len(parts) != 3 or parts[0] != "ctx":
            continue
        dev, pid = int(parts[1]), int(parts[2])
        if not os.path.exists(f"/proc/{pid}"):
            continue
        with open(os.path.join(d, name)) as f:
            out.append((dev, pid, int(f.read().strip() or 0)))
    return out


def main(argv):
    ctx = contexts()
    if any(a.startswith("--query-gpu=") for a in argv):
        for g in range(8):
            used = BASE + sum(m for d, _, m in ctx if d == g)
            print(f"{g}, GPU-stub-{g}, {TOTAL}, {used}, {TOTAL - used}")
        return 0
    if any(a.startswith("--query-compute-apps=") for a in argv):
        for d, pid, m in ctx:
            print(f"GPU-stub-{d}, {pid}, {m}")
        return 0
    print("fake_smi.py: unsupported query", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
