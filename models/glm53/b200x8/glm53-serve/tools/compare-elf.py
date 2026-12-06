#!/usr/bin/env python3
"""Compare an official library with its relative-path rebuild (the gate for a rebuilt
release asset): the code must be the same and only path strings may differ.

  host   every defined function symbol of .text: `objdump -d` instructions with addresses,
         displacements and immediates normalised (a rebuild with shorter path strings moves
         .rodata, so RIP-relative displacements change while the instructions do not)
  sass   every device function of every embedded cubin: `cuobjdump -sass` with the
         /*addr*/ columns and the per-build name hashes (_GLOBAL__N__<hex>, _INTERNAL_<hex>,
         tmpxft_<hex>) normalised
  strings  `strings -a -n 8` of both files; a difference must involve a path (a '/' or a
         source file name) on both sides
  dynamic  the same NEEDED list and exported symbols; a RUNPATH without host paths
  device   no host path in any device ELF of the rebuild (`cuobjdump -xelf all`: the fatbin
           may be compressed, out of reach of `strings`)

Exit 0 when host and sass match function by function and every string difference is a path;
1 otherwise. Prints a JSON report (--json FILE also writes it).

Usage: compare-elf.py OFFICIAL REBUILT [--json FILE]
"""
import argparse
import json
import os
import re
import subprocess
import sys

HASHES = [
    (re.compile(r"_GLOBAL__N__[0-9a-f]+_"), "_GLOBAL__N__H_"),
    (re.compile(r"_INTERNAL_[0-9a-f]{8,}_"), "_INTERNAL_H_"),
    (re.compile(r"tmpxft_[0-9a-f]+_[0-9a-f]+"), "tmpxft_H"),
]
ADDR = re.compile(r"^\s*[0-9a-f]+:\s*")
SYMREF = re.compile(r"<[^>]*>")
HOST_ROOT = re.compile(r"/(home|data)/")
PATH_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.+-")

def host_path(s):
    """True when s holds an absolute path under /home or /data. A '/home/' or '/data/' that
    continues a relative path (site-packages/flashinfer/data/include: the component before it
    starts the string or follows a '/') is a package directory, not a host path; an option
    such as -I/data/... is one."""
    for m in HOST_ROOT.finditer(s):
        j = m.start()
        while j > 0 and s[j - 1:j] in PATH_CHARS:
            j -= 1
        if j < m.start() and s[j:j + 1] != "-" and (j == 0 or s[j - 1:j] == "/"):
            continue
        return True
    return False



def run(*argv):
    return subprocess.run(argv, capture_output=True, text=True).stdout


def unhash(text):
    for pattern, repl in HASHES:
        text = pattern.sub(repl, text)
    return text


def host_functions(path):
    out = run("objdump", "-d", "--no-show-raw-insn", "-j", ".text", path)
    functions, name = {}, None
    for line in out.splitlines():
        m = re.match(r"^[0-9a-f]+ <(.+)>:$", line)
        if m:
            name = unhash(m.group(1))
            functions[name] = []
            continue
        if name is None or not ADDR.match(line):
            continue
        insn = unhash(ADDR.sub("", line).split("#", 1)[0])   # drop the resolved-address comment
        # Only what moves when .rodata shrinks: RIP-relative displacements and the targets of
        # direct branches and calls. Immediates and other displacements must match.
        insn = re.sub(r"-?0x[0-9a-f]+\(%rip\)", "X(%rip)", insn)
        if re.match(r"(call|jmp|j[a-z]+|loop\w*)\s", insn):
            insn = re.sub(r"\b[0-9a-f]+\b", "X", SYMREF.sub("<S>", insn))
        insn = " ".join(insn.split())
        functions[name].append(insn.strip())
    return functions


def sass_functions(path):
    out = run("cuobjdump", "-sass", path)
    functions, name = {}, None
    for line in out.splitlines():
        m = re.match(r"^\s*Function : (\S+)", line)
        if m:
            name = unhash(m.group(1))
            functions[name] = []
            continue
        if name is None:
            continue
        line = re.sub(r"/\*[0-9a-f]{4,}\*/", "", line)
        line = re.sub(r"/\* 0x[0-9a-f]+ \*/", "", line).strip()
        if line:
            functions[name].append(unhash(line))
    return functions


def compare(a, b):
    same = [k for k in a if k in b and a[k] == b[k]]
    differ = [k for k in a if k in b and a[k] != b[k]]
    return {"official": len(a), "rebuilt": len(b), "same": len(same), "differ": differ[:20],
            "differ_count": len(differ), "only_official": sorted(set(a) - set(b))[:20],
            "only_rebuilt": sorted(set(b) - set(a))[:20]}


IMM = re.compile(r"\$0x([0-9a-f]+)")


def path_length_only(fa, fb, len_a, len_b):
    """True when two instruction lists differ only in immediates that are, on each side, the
    length of a path string only that side has (a std::string built from __FILE__)."""
    if len(fa) != len(fb):
        return False
    for x, y in zip(fa, fb):
        if x == y:
            continue
        if IMM.sub("$I", x) != IMM.sub("$I", y):
            return False
        for u, v in zip(IMM.findall(x), IMM.findall(y)):
            if u != v and not (int(u, 16) in len_a and int(v, 16) in len_b):
                return False
    return True


def is_path(s):
    return "/" in s or re.search(r"\.(h|hpp|cuh|cu|cc|c|cpp|py)\b", s) is not None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("official")
    ap.add_argument("rebuilt")
    ap.add_argument("--json")
    args = ap.parse_args()
    report = {"official": args.official, "rebuilt": args.rebuilt}
    sa = {unhash(x) for x in run("strings", "-a", "-n", "8", args.official).splitlines()}
    sb = {unhash(x) for x in run("strings", "-a", "-n", "8", args.rebuilt).splitlines()}
    only_a, only_b = sorted(sa - sb), sorted(sb - sa)
    len_a = {len(x) for x in only_a if is_path(x)}
    len_b = {len(x) for x in only_b if is_path(x)}
    ha, hb = host_functions(args.official), host_functions(args.rebuilt)
    report["host"] = compare(ha, hb)
    explained = [k for k in report["host"]["differ"] if path_length_only(ha[k], hb[k], len_a, len_b)]
    if len(explained) == report["host"]["differ_count"] <= len(report["host"]["differ"]):
        report["host"]["path_length_only"] = explained
        report["host"]["differ"], report["host"]["differ_count"] = [], 0
    report["sass"] = compare(sass_functions(args.official), sass_functions(args.rebuilt))
    # Device ELFs may sit compressed in the fatbin, out of reach of `strings`: extract them.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["cuobjdump", "-xelf", "all", os.path.abspath(args.rebuilt)], cwd=tmp,
                       capture_output=True)
        device = []
        for name in sorted(os.listdir(tmp)):
            for line in run("strings", "-a", "-n", "8", os.path.join(tmp, name)).splitlines():
                if host_path(line):
                    device.append(f"{name}: {line}")
        report["device_elfs"] = len(os.listdir(tmp))
        report["device_host_paths"] = device[:10]
    dyn = {}
    for side, path in (("official", args.official), ("rebuilt", args.rebuilt)):
        d = run("readelf", "-d", "-W", path)
        dyn[side] = {"needed": re.findall(r"\(NEEDED\).*\[(.+?)\]", d),
                     "runpath": re.findall(r"\((?:RUNPATH|RPATH)\).*\[(.+?)\]", d),
                     "exports": sorted(set(run("nm", "-D", "--defined-only", "--format=just-symbols", path).split()))}
    report["dynamic"] = {"needed_same": dyn["official"]["needed"] == dyn["rebuilt"]["needed"],
                         "exports_same": dyn["official"]["exports"] == dyn["rebuilt"]["exports"],
                         "exports": len(dyn["official"]["exports"]),
                         "runpath": [dyn["official"]["runpath"], dyn["rebuilt"]["runpath"]]}
    report["strings"] = {"only_official": len(only_a), "only_rebuilt": len(only_b),
                         "non_path_official": [s for s in only_a if not is_path(s)][:20],
                         "non_path_rebuilt": [s for s in only_b if not is_path(s)][:20],
                         "host_paths_rebuilt": [s for s in sb if host_path(s)][:10]}
    ok = all(report[k]["differ_count"] == 0 and not report[k]["only_official"] and not report[k]["only_rebuilt"]
             for k in ("host", "sass")) and not report["strings"]["host_paths_rebuilt"] \
        and report["dynamic"]["needed_same"] and report["dynamic"]["exports_same"] \
        and not any(host_path(p) for p in dyn["rebuilt"]["runpath"]) and not report["device_host_paths"]
    report["verdict"] = "SAME_CODE" if ok else "DIFFERENT"
    text = json.dumps(report, indent=1)
    if args.json:
        open(args.json, "w").write(text + "\n")
    print(text)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
