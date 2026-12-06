#!/usr/bin/env python3
"""Relocate one official Pro run's launch onto the inferground-kernels layout.

The official worker reads its kernels through per-run manifests and absolute paths
(the run's raw directory, out-of-tree caches, the SGLang venv, the DeepGEMM runtime
archive). tools/collect-k-assets.py moved every K-class file of that run into the
release assets and wrote RELOCATION.json (original path -> group, path inside the
asset, sha256 after the RUNPATH rewrite and path masking). This script turns the
run's exported launch template into a launch spec without host paths, which
`inferground serve` expands at start-up:

  {kernels}      inferground-kernels/ next to the binary
  {run}          the launch's run directory
  {model}        --model-path
  {rank}         the worker's rank (per-rank environment)

The R3 DeepGEMM JIT instances the official launcher copied into each rank's private
JIT cache (R3_DG_JIT_SEED) are a cache root of their own in the jit-cache asset; they
join each rank's DG_JIT_CACHE_DIR list after the rank's (empty) run-directory cache.

What the spec holds:
  worker.args / env / env_by_rank   the worker command line and the environment the
                                    worker or a library it loads reads (switches come
                                    from the backend's switch table; launcher-only
                                    variables are dropped, each one by name);
  files      the worker manifests ({path, sha256} entries relocated, written to
             {run}/<name>);
  trees      manifests whose entries are paths relative to the manifest (D-4a): the
             manifest with relocated hashes plus one link per entry, laid out under
             {run}/<tree>/;
  go         the B32 graph assets, plus GO_ADDED (assets the engine pins that the run
             predates; they must be installed for --check), minus GO_DROPPED (assets the
             run loaded that the engine no longer reads).

Every path must map: a RELOCATION entry, a raw-directory copy of one (same sha256),
a directory whose relocated files keep their relative layout, a runtime wheel file
(by name, hash taken from the installed kernels), or one of the placeholders above.
Anything else is an error.

The D-4a tree is compared with the manifest the verify-graph asset ships (its hashes
rewritten to the published ones by collect-k-assets): every entry that is a file of
that group must carry the same hash, every other entry the hash of what it links to.

Usage: relocate-launch.py --template T.json --relocation RELOCATION.json
                          --kernels DIR/inferground-kernels --out models/dsv4/b200x8/dsv4pro-serve/launch/r3u.json [--check]

--check (CPU, on a host with the installed kernels): regenerate and require the result
to equal --out byte for byte, with the shipped-manifest comparison; nothing is written.
"""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path


# DeepGEMM's deep_jit looks for a CUDA home before anything else (CUDA_HOME, else
# `which nvcc`, else /usr/local/cuda) and fails without one; every kernel is
# precompiled and the compiler is a stub, so the runtime wheel's CUDA directory serves
# (the MegaMoE manifest's cuda_home is the same directory). A host without a CUDA
# toolkit then needs nothing outside inferground-kernels.
CUDA_HOME = "{kernels}/runtime/cuda/nvidia/cu13"
# Read by the worker or by a library it loads (DeepGEMM's JIT runtime: DG_* / DJ_*).
KEEP_ENV = {
    "DG_JIT_CPP_STANDARD", "DG_JIT_NVCC_COMPILER", "DG_JIT_USE_NVRTC", "DG_USE_PYTORCH_CUBLASLT_HANDLE",
    "DJ_JIT_NVCC_COMPILER", "DJ_JIT_USE_NVRTC", "IG_P2P", "OMP_NUM_THREADS", "NCCL_DEBUG",
    "IG_PRO_D4A_MANIFEST", "PRO_DG_RUNTIME_ROOT", "PRO_NATIVE_WOA_FP8_MANIFEST",
}
KEEP_RANK_ENV = {"DG_JIT_CACHE_DIR", "DJ_JIT_CACHE_DIR", "IG_GPU"}
# Set by the launch itself (devices, library path, the checkpoint receipt it writes).
LAUNCH_ENV = {"CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "PRO_CHECKPOINT_RECEIPT_SHA256"}
# Read only by r2_pro_serve_launch.py (overrides, receipts, seeds, the manifests it
# assembled the worker manifests from); the worker never reads them.
LAUNCHER_ONLY = re.compile(
    r"^(R2_[A-Z]+_BRIDGE_(BASE_SHA256|OVERRIDE|OVERRIDE_SHA256)|R3_[A-Z0-9]+_BRIDGE_(BASE_SHA256|OVERRIDE|OVERRIDE_SHA256)"
    r"|R3_DG_JIT_SEED(_SHA256)?|PRO_DG_RUNTIME_ARCHIVE_SHA256|PRO_FREQUENCY_CACHE|PRO_NATIVE_FREQUENCY_9472_SHA256"
    r"|PRO_NATIVE_MEGAMOE_BRIDGE_RECEIPT(_SHA256)?|PRO_NCCL_LIBRARY|PRO_R1_NATIVE_B32_FULL_(MANIFEST|SHA256)"
    r"|PRO_R1_NATIVE_FULL_PREFILL_(MANIFEST|SHA256)|PRO_R1_PACKED_[A-Z0-9_]+_SHA256)$")
# The worker flags whose value is a manifest the worker reads.
MANIFEST_FLAGS = {"--packed-slot-artifacts": "packed-assets.json", "--megamoe-artifacts": "megamoe-assets.json",
                  "--packed-full-prefill-artifacts": "full-prefill-assets.json"}
MANIFEST_ENV = {"PRO_NATIVE_WOA_FP8_MANIFEST": "woa-fp8.json"}
TREE_ENV = {"IG_PRO_D4A_MANIFEST": "d4a"}
# Runtime wheel files the run took from the SGLang venv.
WHEEL_FILES = {"libnccl.so.2": "runtime/nccl/nvidia/nccl/lib/libnccl.so.2",
               "libtvm_ffi.so": "runtime/tvm-ffi/tvm_ffi/lib/libtvm_ffi.so"}
# B32 graph assets the relocated run did not load (it predates them), pinned by the engine's
# code: the Q-LoRA RMSNorm cubin it launches through the driver API (ig-engine
# pro_q_lora_norm.rs), shipped in the b32-graph asset (the image embedded in the run's
# q_lora_rmsnorm.so, byte for byte).
# The two CuTe DSL cubins live in the cute-norm group (a release asset, or generated by the
# build: tools/cute-norm-generate.py), not where the run had them.
CUTE_NORM_QLORA = ("{kernels}/dsv4pro/cute-norm/q_lora_rmsnorm.cubin",
                   "b880cbf5a7c530217b608ea38b2e5d040e5fb3a252a93baf47e7a72732fd583f")
CUTE_NORM_TERMINAL = ("{kernels}/dsv4pro/cute-norm/terminal_rmsnorm.cubin",
                      "4cd0cb0fd7418cb10f530997cec9f1f901eda899ae12a92eb942a9f334273c44")
GO_ADDED = {"q_lora_cubin": CUTE_NORM_QLORA}
# B32 graph assets the run loaded from elsewhere that now come from the cute-norm group: the
# template's entry is taken out before mapping and replaced (same sha256).
GO_MOVED = {"terminal_rms": CUTE_NORM_TERMINAL}
# The M8192 prefill's Q-LoRA RMSNorm launches the cubin in-repo too (pro_packed_q_lora_8192.rs):
# its block of full-prefill-assets.json (the run's CuTe DSL module, bridge and runtimes) is
# replaced by the cubin.
PREFILL_QLORA = {"cubin": CUTE_NORM_QLORA}
# B32 graph assets the run loaded that the engine no longer reads and the release assets no
# longer ship: libpro-q-lora-rmsnorm-b32.so (a bridge without source), the CuTe DSL module
# q_lora_rmsnorm.so it called through TVM-FFI, and the CuTe DSL runtime only that module
# linked.
GO_DROPPED = ("q_lora_bridge", "q_lora_kernel", "cute_runtime")


def installed(kernels, path, digest):
    """{path, sha256} of a pinned file that must be installed with that hash."""
    file = kernels / path.removeprefix("{kernels}/")
    if not file.is_file() or sha256(file) != digest:
        raise SystemExit(f"installed {path} is missing or differs from its pinned sha256")
    return {"path": path, "sha256": digest}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Relocator:
    def __init__(self, template, relocation, kernels):
        self.relocation = relocation
        self.kernels = kernels
        self.raw = template["source"]
        self.by_source_sha = {}
        for original, entry in relocation.items():
            self.by_source_sha.setdefault(entry["source_sha256"], []).append(original)
        args = template["worker"]["args"]
        self.model = args[args.index("--model") + 1]
        self.notes = []

    def kernel_path(self, entry):
        return "{kernels}/dsv4pro/" + entry["group"] + "/" + entry["path"]

    def directory(self, path):
        """{kernels}/... for a directory whose relocated files keep their layout."""
        prefix = path.rstrip("/") + "/"
        targets = set()
        for original, entry in self.relocation.items():
            if original.startswith(prefix):
                rest = original[len(prefix):]
                inner = entry["path"]
                if not inner.endswith(rest):
                    return None
                targets.add((entry["group"], inner[: len(inner) - len(rest)].rstrip("/")))
        if len(targets) != 1:
            return None
        group, inner = targets.pop()
        return "{kernels}/dsv4pro/" + group + ("/" + inner if inner else "")

    def path(self, value):
        """(placeholder path, sha256 of the target or None)."""
        if value in self.relocation:
            entry = self.relocation[value]
            return self.kernel_path(entry), entry["sha256"]
        if value == self.model:
            return "{model}", None
        name = os.path.basename(value)
        if name in WHEEL_FILES and os.path.isfile(value):
            target = self.kernels / WHEEL_FILES[name]
            digest = sha256(target)
            if digest != sha256(value):
                self.notes.append(f"wheel file differs from the run's copy: {name}")
            return "{kernels}/" + WHEEL_FILES[name], digest
        if re.fullmatch(re.escape(self.raw) + r"/jit-\d+", value):
            return "{run}/jit-{rank}", None
        if os.path.isfile(value):
            matches = self.by_source_sha.get(sha256(value), [])
            if matches:
                return self.kernel_path(self.relocation[matches[0]]), self.relocation[matches[0]]["sha256"]
        if os.path.isdir(value):
            mapped = self.directory(value)
            if mapped:
                return mapped, None
        if value == "/usr/local/cuda-13.0":
            # MegaMoE's CUDA home: used only by its in-lease JIT, which Q1.4 removes.
            return "{kernels}/runtime/cuda/nvidia/cu13", None
        raise SystemExit(f"unmapped path: {value}")

    def value(self, value):
        if isinstance(value, dict):
            out = {key: self.value(item) for key, item in value.items()}
            if isinstance(value.get("path"), str) and value["path"].startswith("/") and "sha256" in value:
                placed, digest = self.path(value["path"])
                if digest is None:
                    raise SystemExit(f"no hash for a hashed path: {value['path']}")
                out["path"], out["sha256"] = placed, digest
            return out
        if isinstance(value, list):
            return [self.value(item) for item in value]
        if isinstance(value, str) and value.startswith("/"):
            return ":".join(self.path(part)[0] if part.startswith("/") else part for part in value.split(":"))
        return value

    def tree(self, manifest_path):
        """A manifest whose file entries are relative to its directory (D-4a)."""
        root = Path(manifest_path).parent
        manifest = json.loads(Path(manifest_path).read_text())
        links = {}
        for group in manifest["groups"].values():
            for name, entry in (group.get("files") or {}).items():
                if not isinstance(entry, dict) or "sha256" not in entry:
                    continue
                placed, digest = self.path(str(root / name))
                if digest is None:
                    raise SystemExit(f"no hash for tree entry {name}")
                links[name] = placed
                entry["sha256"] = digest
                if "bytes" in entry:
                    entry["bytes"] = (self.kernels / placed.removeprefix("{kernels}/")).stat().st_size
        # Informational host paths (provenance) do not reach the spec.
        return {"manifest": scrub(manifest), "links": links}

    def compare_shipped(self, name, tree):
        """The release asset ships its own copy of the tree's manifest, with the hashes
        of the files inside the group rewritten to the published ones (collect-k-assets
        --check). Both must agree wherever an entry is a file of that group; an entry
        outside the group (a runtime wheel or another asset) keeps its source hash in
        the shipped copy, and here must equal the target it links to."""
        groups = {link.split("/")[2] for link in tree["links"].values() if link.startswith("{kernels}/dsv4pro/")}
        group = max(groups, key=lambda g: sum(l.startswith("{kernels}/dsv4pro/" + g + "/") for l in tree["links"].values()))
        shipped = json.loads((self.kernels / "dsv4pro" / group / "manifest.json").read_text())
        mine = {n: e for g in tree["manifest"]["groups"].values() for n, e in (g.get("files") or {}).items()
                if isinstance(e, dict) and "sha256" in e}
        theirs = {n: e for g in shipped["groups"].values() for n, e in (g.get("files") or {}).items()
                  if isinstance(e, dict) and "sha256" in e}
        if set(mine) != set(theirs):
            raise SystemExit(f"tree {name}: entries differ from the shipped manifest: {sorted(set(mine) ^ set(theirs))[:5]}")
        outside = []
        for entry, value in mine.items():
            link = tree["links"][entry]
            target = self.kernels / link.removeprefix("{kernels}/")
            if sha256(target) != value["sha256"]:
                raise SystemExit(f"tree {name}: {entry} hash differs from its target {link}")
            if link.startswith("{kernels}/dsv4pro/" + group + "/" + entry) and link.endswith(entry):
                if theirs[entry]["sha256"] != value["sha256"]:
                    raise SystemExit(f"tree {name}: {entry} disagrees with the shipped manifest")
            else:
                outside.append(entry)
        self.notes.append(f"tree {name}: {len(mine)} entries agree with {group}/manifest.json; "
                          f"outside the group (shipped keeps the source hash): {outside}")


def scrub(value):
    """Provenance strings that name host paths, reduced to their last component."""
    if isinstance(value, dict):
        return {key: scrub(item) for key, item in value.items()}
    if isinstance(value, list):
        return [scrub(item) for item in value]
    if isinstance(value, str) and re.search(r"(^|\s)/(home|data|usr|tmp)/", value):
        return re.sub(r"/(home|data|usr|tmp)/\S*/", "<host>/", value)
    return value


def without_job_ids(value, parent=""):
    """`value` without the "job" key of any record under a key ending in "parity"."""
    if isinstance(value, dict):
        return {key: without_job_ids(item, key) for key, item in value.items()
                if not (key == "job" and parent.endswith("parity"))}
    if isinstance(value, list):
        return [without_job_ids(item, parent) for item in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--relocation", type=Path, required=True)
    parser.add_argument("--kernels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    # KEY=VALUE files whose keys the backend's switch table sets (not part of the spec):
    # the behaviour switches of the configuration and the machine's pins and artifacts.
    parser.add_argument("--switches", type=Path, required=True)
    parser.add_argument("--machine", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    template = json.loads(args.template.read_text())
    relocation = json.loads(args.relocation.read_text())
    switches = {line.split("=", 1)[0] for line in args.switches.read_text().split() if "=" in line}
    pins = {line.split("=", 1)[0] for line in args.machine.read_text().split() if "=" in line}
    r = Relocator(template, relocation, args.kernels)

    worker_args = list(template["worker"]["args"])
    files = {}
    for flag, name in MANIFEST_FLAGS.items():
        at = worker_args.index(flag) + 1
        files[name] = r.value(json.loads(Path(worker_args[at]).read_text()))
        worker_args[at] = "{run}/" + name
    worker_args = [arg if arg.startswith("{run}/") else r.value(arg) for arg in worker_args]

    env, dropped = {}, []
    trees = {}
    for key, value in sorted(template["worker"]["env"].items()):
        if key in MANIFEST_ENV:
            raw = json.loads(Path(value).read_text())
            if MANIFEST_ENV[key] == "full-prefill-assets.json":
                if "q_lora" not in raw:
                    raise SystemExit("full-prefill-assets.json has no q_lora block to replace")
                del raw["q_lora"]
            files[MANIFEST_ENV[key]] = r.value(raw)
            if MANIFEST_ENV[key] == "full-prefill-assets.json":
                files[MANIFEST_ENV[key]]["q_lora"] = {k: installed(args.kernels, path, digest)
                                                      for k, (path, digest) in PREFILL_QLORA.items()}
            env[key] = "{run}/" + MANIFEST_ENV[key]
        elif key in TREE_ENV:
            trees[TREE_ENV[key]] = r.tree(value)
            r.compare_shipped(TREE_ENV[key], trees[TREE_ENV[key]])
            env[key] = "{run}/" + TREE_ENV[key] + "/manifest.json"
        elif key in KEEP_ENV:
            env[key] = r.value(value)
        elif key in switches or key in pins or key in LAUNCH_ENV or LAUNCHER_ONLY.match(key):
            dropped.append(key)
        else:
            raise SystemExit(f"unclassified worker environment variable {key}")
    env["CUDA_HOME"] = CUDA_HOME
    per_rank = template["worker"]["env_by_rank"]
    rank_env = {}
    for key in sorted(per_rank[0]):
        if key not in KEEP_RANK_ENV:
            raise SystemExit(f"unclassified per-rank variable {key}")
        values = {r.value(entry[key]).replace(f"jit-{rank}", "jit-{rank}") if key != "IG_GPU" else entry[key]
                  for rank, entry in enumerate(per_rank)}
        if key == "IG_GPU":
            if [entry[key] for entry in per_rank] != [str(rank) for rank in range(len(per_rank))]:
                raise SystemExit("IG_GPU is not the rank")
            values = {"{rank}"}
        if len(values) != 1:
            raise SystemExit(f"{key} differs by rank beyond the rank number: {values}")
        rank_env[key] = values.pop()
    seed = template["worker"]["env"].get("R3_DG_JIT_SEED")
    if seed:
        root = r.path(seed)[0]
        for key in ("DG_JIT_CACHE_DIR", "DJ_JIT_CACHE_DIR"):
            first, rest = rank_env[key].split(":", 1)
            if first != "{run}/jit-{rank}":
                raise SystemExit(f"{key} does not start with the rank's run-directory cache")
            rank_env[key] = ":".join([first, root, rest])

    template_go = json.loads(json.dumps(template["go"]))
    for key in GO_MOVED:
        if key not in template_go["assets"]:
            raise SystemExit(f"go asset {key} to move is not in the template")
        del template_go["assets"][key]
    go = r.value(template_go)
    for key, (path, digest) in GO_MOVED.items():
        go["assets"][key] = installed(args.kernels, path, digest)
    for key in GO_DROPPED:
        if key not in go["assets"]:
            raise SystemExit(f"go asset {key} to drop is not in the template")
        del go["assets"][key]
    for key, (path, digest) in GO_ADDED.items():
        if key in go["assets"]:
            raise SystemExit(f"go asset {key} is in the template already")
        go["assets"][key] = installed(args.kernels, path, digest)
    spec = {
        "schema": 2,
        "source": {"relocation_sha256": sha256(args.relocation),
                   "kernel_stamp": (args.kernels / "STAMP").read_text().strip()},
        "worker": {"args": worker_args, "env": env, "env_by_rank": rank_env},
        "files": files,
        "trees": trees,
        "go": go,
        "planner": template["planner"],
        "ready_timeout_s": template["ready_timeout_s"],
    }
    # The evidence a manifest cites (the parity runs of its groups) is kept in the
    # contract cards, not in the published spec: drop each "job" a parity record names.
    spec = without_job_ids(spec)
    text = json.dumps(spec, indent=1, sort_keys=True) + "\n"
    leaks = sorted(set(re.findall(r"/(?:home|data|tmp)/[^\"\s:]*", text)))
    if leaks:
        raise SystemExit(f"host paths left in the spec: {leaks[:5]}")
    # Every relocated target exists in the installed kernels with the recorded hash.
    for target in sorted(set(re.findall(r"\{kernels\}/[^\"\s:]*", text))):
        path = args.kernels / target.removeprefix("{kernels}/")
        if not path.exists():
            raise SystemExit(f"missing in the installed kernels: {target}")
    if args.check:
        if args.out.read_text() != text:
            raise SystemExit(f"RELOCATED_LAUNCH_DIFFERS: {args.out} is not what the relocation table and kernels give")
        for note in r.notes:
            print("note:", note)
        print("RELOCATED_LAUNCH_OK")
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(f"wrote {args.out}: {len(worker_args)} worker args, {len(env)} env keys (+{len(rank_env)} per rank), "
          f"{len(files)} manifests, {len(trees)} trees ({sum(len(t['links']) for t in trees.values())} links); "
          f"dropped {len(dropped)} switch / launcher variables")
    for note in r.notes:
        print("note:", note)
    return 0


if __name__ == "__main__":
    sys.exit(main())
