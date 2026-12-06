#!/usr/bin/env python3
"""Build jit/deepgemm-instances.json, the DeepGEMM JIT instances `prepare`
pre-compiles into --cache-dir, from DeepJIT disk caches.

Every `<root>/cache/<tag>.<key>/` entry with a meta.json contributes
(tag, flags, kernel.cu). Before an entry is taken, its key is recomputed the
way DeepJIT does (deep_jit/runtime/runtime.hpp cache_key) from its own meta.json
and the headers it names; an entry whose key does not reproduce is refused, so
the list only holds instances whose key src/jit_prepare.rs computes the same
way. With --loaded (a serve smoke result.json), only the instances serve loaded
(result.json jit.loaded.instances) are kept, and any loaded DeepGEMM instance
missing from the caches is an error.

With --kind ep the list holds DeepEP's JIT instances instead (prefix deep_ep/, the
Engram ABI library's runtime): their flags name the NCCL include directory, so that
absolute path becomes the placeholder {NCCL_INCLUDE}, which prepare fills with the
installed NCCL before it computes the key (as the library builds the flags at run time).

Usage: jit-instances.py [--kind dg|ep] --cache ROOT [--cache ROOT ...] [--loaded result.json] --out FILE
CPU only, Python standard library only.
"""
import argparse
import json
import os
import sys

M = (1 << 64) - 1


class Fnv1a:
    def __init__(self):
        self.a, self.b = 0xc6a4a7935bd1e995, 0xff51afd7ed558ccd

    def update(self, data):
        if isinstance(data, str):
            data = data.encode()
        for byte in list(len(data).to_bytes(8, "little")) + list(data):
            self.a = ((self.a ^ byte) * 0x100000001b3) & M
            self.b = ((self.b ^ byte) * 0x9e3779b97f4a7c15) & M
        return self

    def hex(self):
        def mix(v):
            v = ((v ^ (v >> 30)) * 0xbf58476d1ce4e5b9) & M
            v = ((v ^ (v >> 27)) * 0x94d049bb133111eb) & M
            return v ^ (v >> 31)
        return f"{mix(self.a):016x}{mix(self.b):016x}"


def include(line, prefixes):
    space = " \t\f\v"
    line = line.lstrip(space)
    if not line.startswith("#"):
        return None
    line = line[1:].lstrip(space)
    if not line.startswith("include"):
        return None
    line = line[len("include"):].lstrip(space)
    if not line or line[0] not in "<\"":
        return None
    ends = [i for i in (line.find(">", 1), line.find("\"", 1)) if i >= 0]
    if not ends:
        return None
    close = min(ends)
    name = line[1:close]
    if line[0] != "<" or line[close] != ">" or not name:
        return None
    return name if any(name.startswith(p) for p in prefixes) else None


class Parser:
    def __init__(self, dirs, prefixes):
        self.dirs, self.prefixes, self.cache = dirs, prefixes, {}

    def header(self, name):
        if name not in self.cache:
            path = next((os.path.join(d, name) for d in self.dirs if os.path.exists(os.path.join(d, name))), None)
            if path is None:
                raise FileNotFoundError(name)
            self.cache[name] = self.source(open(path, "rb").read())
        return self.cache[name]

    def source(self, code):
        h = Fnv1a().update(code)
        for line in code.split(b"\n"):
            name = include(line.decode("latin1"), self.prefixes)
            if name:
                h.update(self.header(name))
        return h.hex()


def entry_record(path):
    meta = json.load(open(os.path.join(path, "meta.json")))
    source = open(os.path.join(path, "kernel.cu"), "rb").read()
    tokens = meta["command"].split(" ")
    start = next(i for i, t in enumerate(tokens) if t.startswith("--gpu-architecture"))
    end = next(i for i, t in enumerate(tokens) if t == "--include-path")
    flags = " ".join(tokens[start:end])
    cfg = meta["config"]
    if meta["compiler_options"].get("post_hook"):
        raise ValueError("post hook")
    key = (Fnv1a().update(cfg.get("extra_signature", "")).update(Fnv1a().update(meta["compiler_info"]["version"]).hex())
           .update(flags).update("").update(Parser(cfg["include_dirs"], cfg["include_prefixes"]).source(source)).hex())
    tag, _, want = os.path.basename(path).rpartition(".")
    if key != want:
        raise ValueError(f"key {key} does not reproduce {want}")
    return dict(tag=tag, flags=flags, source=source.decode(), signature=cfg.get("extra_signature", ""),
                prefixes=cfg["include_prefixes"], include_dirs=cfg["include_dirs"], name=os.path.basename(path))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", action="append", required=True)
    ap.add_argument("--loaded", default=None)
    ap.add_argument("--kind", choices=("dg", "ep"), default="dg")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    loaded = None
    if a.loaded:
        loaded = set(json.load(open(a.loaded))["jit"]["loaded"]["instances"])
    records, refused = {}, []
    for root in a.cache:
        cache = os.path.join(root, "cache")
        for name in sorted(os.listdir(cache)) if os.path.isdir(cache) else []:
            path = os.path.join(cache, name)
            if not os.path.exists(os.path.join(path, "meta.json")) or (loaded is not None and name not in loaded):
                continue
            try:
                rec = entry_record(path)
            except (ValueError, OSError, KeyError, StopIteration) as e:
                refused.append(f"{path}: {e}")
                continue
            if a.kind == "dg" and rec["prefixes"] == ["deep_gemm/"] and rec["signature"].startswith("cutlass-"):
                records.setdefault((rec["tag"], rec["flags"], rec["source"]), rec)
            elif a.kind == "ep" and rec["prefixes"] == ["deep_ep/"]:
                nccl = next((d for d in rec["include_dirs"] if d.rstrip("/").endswith("nccl/include")), None)
                if nccl is None or nccl not in rec["flags"]:
                    refused.append(f"{path}: no NCCL include in the flags")
                    continue
                rec["flags"] = rec["flags"].replace(nccl, "{NCCL_INCLUDE}")
                records.setdefault((rec["tag"], rec["flags"], rec["source"]), rec)
    signatures = {r["signature"] for r in records.values()}
    if len(signatures) != 1:
        sys.exit(f"expected one extra signature, got {sorted(signatures)}")
    if loaded is not None:
        mine = (lambda n: n.startswith(("sm100_", "transpose_"))) if a.kind == "dg" else \
            (lambda n: n.split(".")[0] in {"barrier", "engram_fetch", "engram_fetch_wait"})
        missing = sorted(n for n in loaded if mine(n) and n not in {r["name"] for r in records.values()})
        if missing:
            sys.exit(f"{len(missing)} loaded instances are not in the caches: {missing[:5]}")
    instances = sorted(records.values(), key=lambda r: (r["tag"], r["name"]))
    out = dict(signature=signatures.pop(), prefixes=["deep_gemm/"] if a.kind == "dg" else ["deep_ep/"],
               instances=[dict(tag=r["tag"], flags=r["flags"], source=r["source"]) for r in instances])
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    by_tag = {}
    for r in instances:
        by_tag[r["tag"]] = by_tag.get(r["tag"], 0) + 1
    print(json.dumps(dict(instances=len(instances), by_tag=by_tag, refused=len(refused), refused_first=refused[:3]),
                     indent=1))


if __name__ == "__main__":
    main()
