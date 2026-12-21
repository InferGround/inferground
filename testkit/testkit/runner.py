"""Suite runner: builds the context, runs cases, writes result.json."""

from __future__ import annotations

import gzip
import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from testkit import core
from testkit.baselines import Baselines
from testkit.client import Client
from testkit.guard import Guard
from testkit.launch import ManagedServer
from testkit.profiles import Profile, parse_duration

SUITE_MODULES = {s: f"testkit.suites.{s}" for s in core.SUITES}


def load_suites(names) -> None:
    for n in names:
        importlib.import_module(SUITE_MODULES[n])


def _md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Ctx:
    """Everything a case may touch. Cases read the profiles, never model names."""

    def __init__(self, *, model: Profile, hw: Profile, client: Client, server: ManagedServer | None,
                 out_dir: Path, baselines: Baselines, mode: str = "run", quick: bool = False,
                 dialect: str = "inferground", options: dict | None = None, data=None):
        self.model, self.hw, self.client, self.server = model, hw, client, server
        self.out_dir = out_dir
        self.art_dir = out_dir / "artifacts"
        self.art_dir.mkdir(parents=True, exist_ok=True)
        self.baselines = baselines
        self.mode = mode
        self.quick = quick
        self.dialect = dialect
        self.options = options or {}
        self.data = data
        self.rec: core.CaseRecorder | None = None
        self.medians: dict[str, Any] = {}
        self.baseline_out: list[dict] = []
        self.baseline_artifacts: dict[str, bytes] = {}
        self.shared: dict[str, Any] = {}  # cross-case memo within one suite run
        self.metrics_snapshots: list[dict] = []   # /metrics of each server generation (path coverage)
        self.deadline: float | None = None
        self.guard: Guard | None = None
        self.server_crash: dict | None = None  # set by the crash watchdog
        self.expect_server_down = False        # destructive cases / restarts stop the server on purpose
        self.quiet_generation: int | None = None  # server generation a destructive case took down
        self.forensics: list[dict] = []        # crash-<n>/ directories written this suite (testkit.forensics)
        self.crashes: list[dict] = []          # every server crash of this suite, in order
        self.restarts: list[dict] = []         # restarts after a crash (runner.crash_restarts)

    # -- facts ---------------------------------------------------------
    @property
    def managed(self) -> bool:
        return self.server is not None

    @property
    def served_name(self) -> str:
        return self.model.get("model.served_name")

    def has(self, req: str) -> bool:
        """Feature test. 'tools' -> features.tools; 'structured:regex' -> list membership;
        'model.vision' -> dotted lookup; '!x' negates."""
        neg = req.startswith("!")
        req = req[1:] if neg else req
        if ":" in req:
            key, item = req.split(":", 1)
            val = self.model.get(f"features.{key}") or []
            ok = item in val
        elif "." in req:
            ok = bool(self.model.get(req))
        else:
            ok = bool(self.model.get(f"features.{req}"))
        return ok != neg

    def n(self, full: int, quick: int) -> int:
        """Sample size: the contract size, or a small size in --quick (selftest) mode."""
        return quick if self.quick else full

    def check_budget(self) -> None:
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise core.Budget("suite wall-clock budget exhausted")

    def budget_left(self) -> float:
        return float("inf") if self.deadline is None else self.deadline - time.monotonic()

    def new_client(self, **kw) -> Client:
        c = self.client
        return Client(c.base_url, api_key=kw.get("api_key", c.api_key), timeout=kw.get("timeout", c.timeout),
                      dialect=c.dialect, served_name=c.served_name)

    def restart(self, extra_args: list[str] | None = None, drop_args: list[str] | None = None) -> float:
        if not self.server:
            raise core.Skip("restart needs a managed server")
        self.expect_server_down = True
        self.snapshot_metrics()
        self.server.stop()
        self.server.cleanup()
        self.client.close()
        t = self.server.start(extra_args, drop_args)
        self.expect_server_down = False
        self.client = Client(self.server.base_url, api_key=self.client.api_key, timeout=self.client.timeout,
                             dialect=self.client.dialect, served_name=self.client.served_name)
        return t

    def snapshot_metrics(self) -> None:
        """Keep this server generation's /metrics (its counters end with it): path coverage adds the
        generations of a run."""
        from testkit.suites.robust import scrape, snapshot_entry

        try:
            s = scrape(self.client)
        except Exception:  # noqa: BLE001 - a server that does not answer leaves no snapshot
            s = None
        if s is not None:
            self.metrics_snapshots.append(snapshot_entry(s))

    # -- outputs -------------------------------------------------------
    def artifact(self, name: str, obj, *, compress: bool | None = None) -> str:
        """Write an artifact; record md5 and line count in the case (large files stay out of result.json)."""
        path = self.art_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(obj, (bytes, bytearray)):
            data = bytes(obj)
        elif isinstance(obj, str):
            data = obj.encode()
        elif isinstance(obj, list):
            data = "".join(json.dumps(x, sort_keys=True) + "\n" for x in obj).encode()
        else:
            data = json.dumps(obj, sort_keys=True, indent=1).encode()
        if compress or (compress is None and len(data) > 64 * 1024):
            path = path.with_name(path.name + ".gz")
            payload = gzip.compress(data, mtime=0)
        else:
            payload = data
        path.write_bytes(payload)
        rel = str(path.relative_to(self.out_dir))
        entry = {"path": rel, "md5": _md5_file(path), "lines": data.count(b"\n"), "bytes": len(payload)}
        if self.rec is not None:
            self.rec.artifacts.append(entry)
        return str(path)

    def median(self, name: str, value) -> None:
        self.medians[name] = value

    def emit_baseline(self, metric: str, mean: float, *, stderr: float | None = None, n: int,
                      artifact_obj=None, keep_on_fail: bool = False, extra: dict | None = None) -> None:
        """Record a baseline-able measurement. Only persisted by `testkit baseline`, and only for a
        passing case unless ``keep_on_fail`` (a rate the system under test is compared with, which
        is then marked with the reference's own verdict)."""
        assert self.rec is not None
        entry = {"case": self.rec.case_id, "metric": metric, "mean": mean, "stderr": stderr, "n": n}
        if keep_on_fail:
            entry["keep_on_fail"] = True
        if extra:
            entry.update(extra)
        if artifact_obj is not None:
            rel = f"artifacts/{self.rec.case_id}.{metric}.json.gz"
            self.baseline_artifacts[rel] = gzip.compress(json.dumps(artifact_obj, sort_keys=True).encode(), mtime=0)
            entry["artifact"] = {"path": rel, "sha256": ""}
        self.baseline_out.append(entry)


def nvidia_env() -> dict:
    if not core.nvidia_smi():
        return {"driver": None, "cuda": None}
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return {"driver": None, "cuda": None}
    drv = cuda = None
    for tok in out.split("|"):
        if "Driver Version:" in tok:
            parts = tok.replace(":", " ").split()
            for i, p in enumerate(parts):
                if p == "Version" and parts[i - 1] == "Driver":
                    drv = parts[i + 1]
                if p == "Version" and parts[i - 1] == "CUDA":
                    cuda = parts[i + 1]
    return {"driver": drv, "cuda": cuda}


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_elf(path: str) -> bool:
    try:
        with open(path, "rb") as fh:
            return fh.read(4) == b"\x7fELF"
    except OSError:
        return False


# A launcher script in front of the binary names the binary it runs when called with this variable set
# to 1 (prints the path, starts nothing). testkit only calls a script whose text contains the name.
LAUNCH_TARGET_HOOK = "TESTKIT_PRINT_TARGET"


def launch_target(launch: str) -> tuple[str | None, str | None]:
    """(the binary a --launch path runs, None) or (None, why it is unknown): an ELF file is itself; a
    script declares its target through LAUNCH_TARGET_HOOK; anything else is unknown, never the script."""
    if _is_elf(launch):
        return launch, None
    try:
        with open(launch, "rb") as fh:
            text = fh.read(1 << 16).decode("utf-8", "replace")
    except OSError as exc:
        return None, f"launcher not readable: {exc}"
    if LAUNCH_TARGET_HOOK not in text:
        return None, f"launcher {launch} does not declare its binary ({LAUNCH_TARGET_HOOK} hook)"
    try:
        out = subprocess.run([launch], capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL,
                             env=dict(os.environ, **{LAUNCH_TARGET_HOOK: "1", "CUDA_VISIBLE_DEVICES": ""}))
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"launcher target query failed: {exc}"
    lines = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
    target = lines[-1] if lines else ""
    if out.returncode != 0 or not target or not os.path.isfile(target):
        return None, f"launcher target query gave {target!r} (exit {out.returncode})"
    if not _is_elf(target):
        return None, f"launcher target {target} is not an ELF binary"
    return os.path.realpath(target) if os.path.islink(target) else target, None


def kernels_identity(binary: str) -> dict | None:
    """The kernel library next to the binary (<dir>/inferground-kernels): its STAMP (the build's
    identity of the library) and the model groups it holds."""
    d = os.path.join(os.path.dirname(binary), "inferground-kernels")
    if os.path.isdir(d):
        stamp = None
        try:
            with open(os.path.join(d, "STAMP")) as fh:
                stamp = fh.read().strip() or None
        except OSError:
            pass
        groups = sorted(e for e in os.listdir(d) if os.path.isdir(os.path.join(d, e)))
        return {"dir": d, "stamp": stamp, "groups": groups}
    return None


def binary_info(binary: str | None) -> dict:
    """Identity of the binary under test (result env): binary_sha256 / binary_path of the binary that
    actually runs, binary_info its `info --json`, kernels its kernel library; when --launch is a
    launcher script, launcher / launcher_sha256 as well, and binary_sha256 None with
    binary_sha256_unknown when the script does not declare its binary (before 2026-11-29 a
    launcher's own sha was recorded as binary_sha256). The names do not carry the binary's name."""
    if not binary or not os.path.exists(binary):
        return {"binary_sha256": None, "binary_info": None}
    target, why = launch_target(binary)
    out: dict[str, Any] = {"binary_sha256": _sha256_file(target) if target else None, "binary_path": target}
    if target != binary:
        out["launcher"] = binary
        out["launcher_sha256"] = _sha256_file(binary)
        if why:
            out["binary_sha256_unknown"] = why
    run = target or binary
    info: Any = None
    try:
        cpu = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        res = subprocess.run(["nice", "-n", "19", run, "info", "--json"], capture_output=True, text=True,
                             timeout=60, env=cpu)
        if res.returncode != 0:
            res = subprocess.run(["nice", "-n", "19", run, "info"], capture_output=True, text=True,
                                 timeout=60, env=cpu)
        try:
            info = json.loads(res.stdout)
        except ValueError:
            info = res.stdout.strip()[:4000] or None
    except (OSError, subprocess.SubprocessError) as exc:
        info = f"info failed: {exc}"
    out["binary_info"] = info
    out["kernels"] = kernels_identity(target) if target else None
    return out


def serve_config(binary: str | None, model_path: str | None, serve_args: str = "") -> dict | str | None:
    """`<binary> serve ... --print-config` (parses the configuration and exits; CPU, no GPU)."""
    import shlex

    if not binary or not model_path or not os.path.exists(binary):
        return None
    cmd = ["nice", "-n", "19", binary, "serve", "--model-path", model_path, *shlex.split(serve_args or ""),
           "--print-config"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=120,
                             env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    except (OSError, subprocess.SubprocessError) as exc:
        return f"print-config failed: {exc}"
    text = out.stdout.strip()
    try:
        return json.loads(text)
    except ValueError:
        return text[:8000] or f"print-config exit {out.returncode}: {out.stderr.strip()[-400:]}"


def spec_state(config, key: str):
    """The value of `key` anywhere in a --print-config document (the last one wins: the derived values come
    after the configured ones); None when it is not there."""
    found = None
    if isinstance(config, dict):
        for k, v in config.items():
            if k == key and not isinstance(v, (dict, list)):
                found = v
            elif isinstance(v, dict):
                inner = spec_state(v, key)
                found = inner if inner is not None else found
    return found


def spec_mismatch(model, config) -> str | None:
    """Whether the binary speculates by default as the profile says (model.spec_decode against
    model.spec_config_key of --print-config): a profile that says "none" for a binary that drafts skips the
    speculation cases without a word. The problem, or None."""
    key = model.get("model.spec_config_key")
    if not key:
        return None
    if not isinstance(config, dict):
        return f"speculation: --print-config gave no document to check {key!r} in: {str(config)[:200]}"
    value = spec_state(config, key)
    if value is None:
        return f"speculation: --print-config has no {key!r} (model.spec_config_key)"
    on = str(value).lower() not in ("false", "0", "off", "none", "")
    want = model.get("model.spec_decode") not in (None, "", "none")
    if on != want:
        return (f"speculation: the profile says spec_decode = {model.get('model.spec_decode')!r}, the binary's "
                f"default is {key} = {value!r}")
    return None


def git_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                              cwd=Path(__file__).resolve().parent).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


class CrashWatch:
    """Watches a managed server while a suite runs. If it dies (process gone, or a crash signature
    appears in its log) outside a destructive case or restart, it records the crash and creates the
    abort file the load generator honours, so the rest of the suite fails fast."""

    def __init__(self, ctx: Ctx, abort_file: Path, interval: float = 2.0):
        import re
        import threading

        from testkit.launch import RUNTIME_FAIL_PATTERN

        self.ctx, self.abort_file, self.interval = ctx, abort_file, interval
        self.pat = re.compile(RUNTIME_FAIL_PATTERN)
        self.gen = ctx.server.generation
        self.offset = ctx.server.log_size()
        self.case: str | None = None
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self._t.start()
        return self

    def stop(self):
        self._stop.set()
        self._t.join(timeout=self.interval * 3)

    def _loop(self):
        while not self._stop.wait(self.interval):
            self.check()

    def check(self) -> None:
        """One probe; also called synchronously after every case (cases can be shorter than the interval)."""
        srv = self.ctx.server
        if self.ctx.expect_server_down or self.ctx.server_crash:
            return
        if srv.generation == self.ctx.quiet_generation:
            return   # the server a destructive case killed: its exit (and its log) is the case's to judge
        if srv.generation != self.gen:  # restarted on purpose: watch the new log from its start
            self.gen, self.offset = srv.generation, 0
        reason = None
        if not srv.alive():
            reason = f"server process exited (code {srv.proc.returncode if srv.proc else None})"
        else:
            m = self.pat.search(srv.log_since(self.offset))
            if m:
                reason = f"crash signature in server log: {m.group(0)[:160]!r}"
        if reason:
            self.ctx.server_crash = {"reason": reason, "during_case": self.case,
                                     "log": f"server/server.{srv.generation}.log",
                                     "excerpt": srv.failure_excerpt(runtime=True)}
            self.abort_file.parent.mkdir(parents=True, exist_ok=True)
            self.abort_file.write_text(reason + "\n")
            print(f"testkit: SERVER_CRASH {reason} (case {self.case})", flush=True)


def suite_budget(suite: str, ctx: Ctx, only: list[str] | None = None) -> float:
    """Wall clock of one suite run in seconds: the hardware profile's budget (1 h without one) plus what the
    selected cases say they need on top (CaseDef.budget), so a soak of N hours is not cut at the budget of a
    run without it. Past it the suite is TEST_BOUND."""
    total = parse_duration(ctx.hw.get(f"budgets.{suite}", "1h"))
    for c in core.cases_for(suite):
        if c.budget is not None and (not only or core.only_match(c.id, only)) and all(ctx.has(r) for r in c.requires):
            total += float(c.budget(ctx))
    return total


# Suites whose readings depend on the server's uptime and load history: after a restart that followed a
# crash, their remaining cases still run (their numbers are kept for reading) but their verdict is ERROR,
# marked void.
TIMED_SUITES = ("perf", "robust")
CRASH_RESTARTS_DEFAULT = 2


def crash_restarts(ctx) -> int:
    """--set runner.crash_restarts=N: restarts of a managed server after a crash within one suite (default 2;
    0: a crash ends the suite as before)."""
    raw = ctx.options.get("runner.crash_restarts", CRASH_RESTARTS_DEFAULT)
    try:
        n = int(raw)
    except (TypeError, ValueError):
        raise core.InfraError(f"runner.crash_restarts {raw!r}: a whole number >= 0") from None
    if n < 0:
        raise core.InfraError(f"runner.crash_restarts {raw!r}: a whole number >= 0")
    return n


def _record_crash(ctx) -> None:
    """Keep the current crash (with its crash-<n>/ directory) in ctx.crashes, once."""
    from testkit import forensics

    c = ctx.server_crash
    if c is None or c.get("recorded"):
        return
    try:
        man = forensics.capture(ctx, "crash", c["reason"], c.get("during_case"))
        ctx.forensics.append(man)
        c["forensics"] = man["dir"]
    except Exception as e:  # noqa: BLE001 - evidence is best effort; the crash itself is still recorded
        c["forensics_error"] = f"{type(e).__name__}: {e}"[:200]
    c["recorded"] = True
    ctx.crashes.append({k: v for k, v in c.items() if k != "recorded"})


def _recover(ctx, abort_file: Path, watch) -> bool:
    """Restart the managed server after a crash, within runner.crash_restarts; True when it is serving again."""
    if ctx.server is None or len(ctx.restarts) >= crash_restarts(ctx):
        return False
    crash = ctx.server_crash
    entry = {"n": len(ctx.restarts) + 1, "after_case": crash.get("during_case"), "reason": crash["reason"],
             "forensics": crash.get("forensics")}
    print(f"testkit: restarting the server after a crash ({entry['n']} of {crash_restarts(ctx)})", flush=True)
    ctx.expect_server_down = True
    try:
        ctx.server.stop()
        ctx.server.cleanup()
        ctx.client.close()
        entry["restart_s"] = round(ctx.server.start(), 1)
    except Exception as e:  # noqa: BLE001 - a server that does not come back ends the suite as before
        entry["error"] = f"{type(e).__name__}: {e}"[:300]
        ctx.restarts.append(entry)
        ctx.expect_server_down = False
        return False
    ctx.client = Client(ctx.server.base_url, api_key=ctx.client.api_key, timeout=ctx.client.timeout,
                        dialect=ctx.client.dialect, served_name=ctx.client.served_name)
    ctx.restarts.append(entry)
    if abort_file.exists():
        abort_file.unlink()
    ctx.server_crash = None
    ctx.expect_server_down = False
    if watch:
        watch.check()
    return True


def run_suite(suite: str, ctx: Ctx, *, job_id: str, env_info: dict, only: list[str] | None = None,
              guard_gpu: str = "auto") -> dict:
    load_suites([suite])
    abort_file = ctx.out_dir / "ABORT"
    if abort_file.exists():
        abort_file.unlink()
    os.environ["TESTKIT_ABORT_FILE"] = str(abort_file)
    watch = CrashWatch(ctx, abort_file).start() if ctx.server is not None and ctx.server.alive() else None
    budget = suite_budget(suite, ctx, only)
    ctx.deadline = time.monotonic() + budget
    guard = Guard(wall_budget=budget, gpu=guard_gpu,
                  exclude=lambda: set(ctx.server.tree()) if ctx.server else set())
    ctx.guard = guard
    guard.start()
    results: list[core.CaseResult] = []
    t0 = time.monotonic()
    # Transition switch cache.prefix_cache = "not_implemented": the engine under test has no
    # cross-request cache yet, so its cache cases would pass trivially (equivalence) or fail for a
    # reason already known; they are not run and count as ERROR, never PASS (references unaffected).
    no_cache = ctx.model.get("cache.prefix_cache") == "not_implemented" and ctx.mode not in ("baseline", "prewarm")
    for cdef in core.cases_for(suite):
        if only and not core.only_match(cdef.id, only):
            continue
        if no_cache and (cdef.suite == "cache" or cdef.id.startswith("correctness.cache_equiv.")):
            results.append(core.CaseResult(cdef.id, core.ERROR, reason="not implemented: the engine under test has no "
                                           "prefix cache yet (transition switch cache.prefix_cache = not_implemented)"))
            print(f"  {'ERROR':<10} {cdef.id:<48} {0.0:7.1f}s  not implemented (transition switch)", flush=True)
            continue
        if time.monotonic() > ctx.deadline:
            results.append(core.CaseResult(cdef.id, core.TEST_BOUND, reason="suite budget exhausted before case"))
            continue
        if ctx.server_crash:
            _record_crash(ctx)
            if not _recover(ctx, abort_file, watch):
                results.append(core.CaseResult(cdef.id, core.ERROR,
                                               reason=f"not run: server crashed earlier ({ctx.server_crash['reason']})"))
                print(f"  {'ERROR':<10} {cdef.id:<48} {0.0:7.1f}s  not run: server crashed", flush=True)
                continue
        if watch:
            watch.case = cdef.id
        ctx.expect_server_down = cdef.destructive
        gen0 = ctx.server.generation if ctx.server is not None else None
        r = core.run_case(cdef, ctx)
        # A destructive case may leave the server it attacked exiting or exited (worker_kill: exit 3 by
        # design). That generation is not watched again, set before the flag is cleared so the watchdog
        # thread never sees the gap; a server the case (or a later case) started is watched as usual.
        if cdef.destructive and ctx.server is not None and (ctx.server.generation == gen0 or not ctx.server.alive()):
            ctx.quiet_generation = ctx.server.generation
        ctx.expect_server_down = False
        if watch and not cdef.destructive:
            watch.check()
        if ctx.server_crash and ctx.server_crash.get("during_case") == cdef.id:
            # the engine went down under this case's load: the case fails (its evidence: crash-<n>/)
            _record_crash(ctx)
            r.verdict = core.FAIL
            r.reason = f"server crashed during this case ({ctx.server_crash['reason']}); " + r.reason
        elif ctx.restarts and suite in TIMED_SUITES and r.verdict != core.SKIP:
            r.verdict = core.ERROR
            r.reason = "void: ran on a server restarted after a crash; " + r.reason
            r.metrics["void_after_restart"] = True
        results.append(r)
        print(f"  {r.verdict:<10} {r.id:<48} {r.duration_s:7.1f}s  {r.reason[:120]}", flush=True)
    if watch:
        watch.stop()
    if ctx.server_crash:
        _record_crash(ctx)
    elif ctx.server is not None and ctx.server.alive() and any(r.verdict == core.TEST_BOUND for r in results):
        # out of time with the server still up: it may be stuck, keep its stacks
        from testkit import forensics

        try:
            ctx.forensics.append(forensics.capture(ctx, "stuck", "suite budget exhausted with the server up", None))
        except Exception as e:  # noqa: BLE001 - best effort
            print(f"testkit: could not capture the stuck server: {e}", flush=True)
    if not ctx.server_crash:
        ctx.snapshot_metrics()
    write_metrics_final(ctx, job_id, suite)
    os.environ.pop("TESTKIT_ABORT_FILE", None)
    g = guard.stop()
    g["wall_budget_s"] = budget
    verdict = core.suite_verdict(results, g["guard"])
    empty_reason = None
    if only and not results:
        # A filter that leaves the suite empty ran nothing: never a PASS.
        verdict = core.ERROR
        empty_reason = f"--only {' '.join(only)} selects no case of suite {suite}"
        print(f"testkit: {empty_reason}", flush=True)
    prof_sha = hashlib.sha256((ctx.model.path.read_bytes() + ctx.hw.path.read_bytes())).hexdigest()
    result = {
        "job_id": job_id,
        "suite": suite,
        "verdict": verdict,
        "config": {"model": ctx.model.id, "hw": ctx.hw.id, "profile_sha": prof_sha,
                   "model_profile_sha": ctx.model.sha256, "hw_profile_sha": ctx.hw.sha256,
                   "baseline_sha": ctx.baselines.sha(suite), "mode": ctx.mode, "quick": ctx.quick,
                   "dialect": ctx.dialect, "base_url": ctx.client.base_url,
                   "promise_overrides": {k: {"run": v, "profile": ctx.model.get(k)} for k, v in ctx.options.items()
                                         if k in core.PROMISE_OVERRIDES}},
        "env": env_info,
        "guard": g,
        "cases": [r.to_json() for r in results],
        "counts": {v: sum(1 for r in results if r.verdict == v) for v in core.VERDICTS},
        "n_runs": 1,
        "medians": ctx.medians,
        "artifacts": [a for r in results for a in r.artifacts],
        "wall_s": round(time.monotonic() - t0, 1),
    }
    if ctx.crashes:
        result["server_crashes"] = ctx.crashes
        result["server_crash"] = ctx.crashes[0]
    if ctx.restarts:
        result["restarts"] = ctx.restarts
    if ctx.forensics:
        result["forensics"] = [f["dir"] for f in ctx.forensics]
    unrecovered = any((r.reason or "").startswith("not run: server crashed") for r in results)
    if ctx.server_crash and unrecovered:   # a crash the runner did not (or could not) recover from
        result["server_crash"] = {k: v for k, v in ctx.server_crash.items() if k != "recorded"}
        result["verdict"] = core.ERROR
        result["verdict_reason"] = f"server crashed: {ctx.server_crash['reason']}"
    elif ctx.crashes:
        if result["verdict"] in (core.PASS, core.SKIP):
            result["verdict"] = core.FAIL
        result["verdict_reason"] = (f"server crashed {len(ctx.crashes)} time(s), restarted {len(ctx.restarts)} "
                                    f"time(s): {ctx.crashes[0]['reason']}")
    if empty_reason:
        result["verdict_reason"] = empty_reason
    if verdict == core.ERROR and g["guard"] == "HOST_BOUND_UNKNOWN":
        result["verdict_reason"] = "guard numbers missing (client CPU, system CPU, GPU)"
    if ctx.dialect == "sglang":
        ar = sglang_allreduce(getattr(ctx.server, "log_dir", None))
        if ar:
            result["sglang_allreduce"] = ar
            bad = [a for a in ar if not a["ok"]]
            if bad:
                result["verdict"] = core.ERROR
                result["verdict_reason"] = (
                    "SGLang custom allreduce did not come up (it fell back to NCCL; the numbers are not the "
                    f"reference's): generation {bad[0]['generation']}, "
                    + (bad[0]["failed"][0] if bad[0]["failed"] else "no 'All Reduce config' line"))
                print(f"testkit: {result['verdict_reason']}", flush=True)
    warns = server_log_warnings(getattr(ctx.server, "log_dir", None))
    if warns:
        result["server_warnings"] = warns
        for w in warns:
            print(f"testkit: server log: {w}", flush=True)
    ctx.out_dir.mkdir(parents=True, exist_ok=True)
    (ctx.out_dir / "result.json").write_text(json.dumps(result, indent=1, sort_keys=False) + "\n")
    return result


def write_metrics_final(ctx, job_id: str, suite: str) -> None:
    """metrics.final.json: this run's /metrics snapshots and the log evidence of the model profile's
    log-evidenced required paths (testkit path-coverage reads them). Logs are read line by line, and only
    when the profile has such a path."""
    from testkit.suites.robust import log_patterns

    pats = log_patterns(ctx.model)
    files: list[Path] = []
    srv = getattr(ctx, "server", None)
    if srv is not None and getattr(srv, "log_dir", None) and Path(srv.log_dir).is_dir():
        files = sorted(Path(srv.log_dir).glob("server.*.log"))
    elif ctx.options.get("robust.server_log"):
        files = [Path(ctx.options["robust.server_log"])]
    hits = {name: 0 for name in pats} if files else {}
    for f in files if pats else []:
        try:
            with open(f, errors="replace") as fh:
                for line in fh:
                    for name, rx in pats.items():
                        hits[name] += len(rx.findall(line))
        except OSError:
            pass
    doc = {"job_id": job_id, "suite": suite, "model": ctx.model.id, "snapshots": ctx.metrics_snapshots,
           "log_hits": hits}
    ctx.out_dir.mkdir(parents=True, exist_ok=True)
    (ctx.out_dir / "metrics.final.json").write_text(json.dumps(doc) + "\n")


# Server log lines that do not fail anything but change how a result reads: inferground serve prints
# the first before ready when an environment variable moves its JIT cache away from the one it
# prepared under --cache-dir (instances then compile inside the measured run).
SERVER_WARNINGS = [re.compile(r"inferground: WARN (DG|EP)_JIT_CACHE_DIR is set.*")]


def server_log_warnings(log_dir, limit: int = 10) -> list[str]:
    """Distinct SERVER_WARNINGS lines of the managed server's logs (all generations so far)."""
    if not log_dir or not Path(log_dir).is_dir():
        return []
    seen: list[str] = []
    for f in sorted(Path(log_dir).glob("server.*.log")):
        with open(f, errors="replace") as fh:
            for line in fh:
                if "inferground: WARN" not in line:
                    continue
                for pat in SERVER_WARNINGS:
                    m = pat.search(line)
                    if m and m.group(0).strip() not in seen:
                        seen.append(m.group(0).strip())
                if len(seen) >= limit:
                    return seen
    return seen


SGL_AR_OK = ("All Reduce config:",)                 # SGLang's custom allreduce v2 set up (most builds)
SGL_AR_WORKSPACE = "Symmetric workspace #"            # builds that log the workspace and its users instead
SGL_AR_FAILED = "Setup Custom allreduce failed"
SGL_TP = re.compile(r"'tp_size': (\d+)")


def sglang_allreduce(log_dir) -> list[dict]:
    """Per server generation of a managed SGLang: whether its custom allreduce came up. SGLang falls back to
    NCCL when it does not (e.g. a socket path over the unix limit under a long TMPDIR) and still serves, with
    other numbers. [{"generation", "tp_size", "config_lines", "failed": [lines], "ok"}]; a single-GPU server
    (tp_size 1) has no allreduce and is ok."""
    out = []
    if not log_dir or not Path(log_dir).is_dir():
        return out
    for f in sorted(Path(log_dir).glob("server.*.log"), key=lambda q: int(q.stem.split(".")[-1]) if q.stem.split(".")[-1].isdigit() else 0):
        tp, n_ok, failed, ws = None, 0, [], False
        with open(f, errors="replace") as fh:
            for line in fh:
                if tp is None and "server_args=" in line:
                    m = SGL_TP.search(line)
                    tp = int(m.group(1)) if m else None
                if any(k in line for k in SGL_AR_OK) or (ws and "custom_all_reduce" in line):
                    n_ok += 1
                if SGL_AR_FAILED in line and len(failed) < 3:
                    failed.append(line.strip()[:240])
                ws = SGL_AR_WORKSPACE in line or (ws and line.startswith(" "))
        if tp is None and not n_ok and not failed:
            continue   # not an SGLang log
        out.append({"generation": f.stem.split(".")[-1], "tp_size": tp, "config_lines": n_ok, "failed": failed,
                    "ok": not failed and (n_ok > 0 or tp == 1)})
    return out


def new_job_id() -> str:
    """--job-id, else $TESTKIT_JOB_ID (a job scheduler's id, mapped by the caller), else a local id."""
    return os.environ.get("TESTKIT_JOB_ID") or time.strftime("tk-%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
