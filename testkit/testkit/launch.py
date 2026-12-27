"""Server lifecycle: managed launch (testkit owns the process) or external.

Managed launch starts the server in its own session, waits for
``/health_generate`` to return 200, and shuts it down with SIGTERM (the stop every
engine must handle: exit 0 and leave no process behind). Shutdown time and exit
code are recorded; the smoke and stability suites judge them.
"""

from __future__ import annotations

import os
import re
import random
import shlex
import signal
import socket
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from testkit.guard import descendants


# Start-up failure signatures of the engines testkit launches (InferGround, SGLang, vLLM,
# the DeepInfer front). Always active; --ready-fail-pattern adds to them.
DEFAULT_FAIL_PATTERN = (r"EngineCore failed to start|Engine core initialization failed|Scheduler hit an exception|"
                        r"No available memory for the cache blocks|CUDA out of memory|compiler guard failed|"
                        r"DEEPINFER_RANK_DEAD|flashinfer-cubin version .* does not match|"
                        r"system\.hpp:39\): pipe != nullptr")  # DeepGEMM JIT blocked by a compile guard
# Signatures of a server that died while serving (scheduler / engine core crash).
RUNTIME_FAIL_PATTERN = (DEFAULT_FAIL_PATTERN + r"|crashed with exit code|EngineDeadError|"
                        r"EngineCore encountered a fatal error|DEEPINFER_RANK_DEAD")
# Whole-word ERROR: CUDA status names such as CUDA_ERROR_NOT_PERMITTED (logged by fallbacks that then
# succeed) are not errors of the server.
ERROR_MARK = re.compile(r"\bERROR\b|Traceback|Exception|panicked")
# Short-lived helpers a server spawns while it compiles kernels at start-up; their exit is not a failure.
TOOL_COMMS = frozenset({"sh", "bash", "nvcc", "cicc", "ptxas", "fatbinary", "nvlink", "cudafe++", "gcc", "g++",
                        "cc", "c++", "cc1", "cc1plus", "as", "ld", "collect2", "ninja", "nvdisasm", "cuobjdump"})


def _comm(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/comm") as fh:
            return fh.read().strip()
    except OSError:
        return ""


def drop_flags(argv: list[str], patterns: list[str]) -> tuple[list[str], list[str]]:
    """argv without the options whose name matches a pattern (fnmatch, e.g. '--speculative-*'),
    and the removed tokens. '--flag=value' goes as one token; '--flag value' takes the next token
    with it unless that one is an option itself."""
    from fnmatch import fnmatchcase

    out, removed, i = [], [], 0
    while i < len(argv):
        a = argv[i]
        name = a.split("=", 1)[0]
        if a.startswith("-") and any(fnmatchcase(name, p) for p in patterns):
            removed.append(a)
            if "=" not in a and i + 1 < len(argv) and not argv[i + 1].startswith("-"):
                removed.append(argv[i + 1])
                i += 1
        else:
            out.append(a)
        i += 1
    return out, removed


# A served engine may bind more ports at fixed offsets from its --port without checking them first: SGLang
# with DP attention takes the DP handshake at +13 and its ZMQ block from +233 (dist init, then the derived
# ports). A port from bind(0) lies in the kernel's ephemeral range, where any outgoing connection may hold
# one of those offsets ("detokenizer_port ... is not available"). So the port is picked below SGLang's own
# random range (22000 and up) and below the ephemeral range, with every offset free.
PORT_OFFSETS = (0, 13) + tuple(range(233, 241))
PORT_LOW, PORT_HIGH = 12000, 21999


def _bindable(port: int) -> bool:
    for host in ("0.0.0.0", "127.0.0.1"):
        s = socket.socket()
        try:
            s.bind((host, port))
        except OSError:
            return False
        finally:
            s.close()
    return True


def free_port(rng=None, free=_bindable) -> int:
    """A port for a managed server: in PORT_LOW..PORT_HIGH with the port and every PORT_OFFSETS port above it
    free; bind(0) only when that whole range is taken."""
    rng = rng or random.SystemRandom()
    top = PORT_HIGH - max(PORT_OFFSETS)
    for p in rng.sample(range(PORT_LOW, top + 1), min(400, top + 1 - PORT_LOW)):
        if all(free(p + o) for o in PORT_OFFSETS):
            return p
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class PortTaken(RuntimeError):
    """The managed server's port is (or was) held by a process outside its tree."""


def listening_inodes(port: int) -> set[str]:
    """Socket inodes listening on `port` (IPv4 and IPv6, this network namespace)."""
    out = set()
    for f in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            rows = Path(f).read_text().splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            col = row.split()
            if len(col) > 9 and col[3] == "0A" and int(col[1].rsplit(":", 1)[1], 16) == port:
                out.add(col[9])
    return out


def socket_holders(inodes: set[str]) -> set[int]:
    """Processes (that this user may inspect) with one of these sockets open."""
    want = {f"socket:[{i}]" for i in inodes}
    out = set()
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            for fd in os.listdir(f"/proc/{d}/fd"):
                if os.readlink(f"/proc/{d}/fd/{fd}") in want:
                    out.add(int(d))
                    break
        except OSError:
            continue
    return out


@dataclass
class StopResult:
    exit_code: int | None
    seconds: float
    killed: bool


@dataclass
class ManagedServer:
    argv_template: list[str]
    port: int
    log_dir: Path
    env: dict = field(default_factory=dict)
    ready_timeout: float = 3600.0
    shutdown_timeout: float = 90.0
    proc: subprocess.Popen | None = None
    startup_s: float | None = None
    generation: int = 0
    extra_args: list[str] = field(default_factory=list)
    # Option names (fnmatch patterns) taken out of argv_template for the next starts, e.g. a
    # reference engine started with speculation off by removing its speculative options.
    drop_args: list[str] = field(default_factory=list)
    # Regex over the server log that means start-up has failed even if the process lingers
    # (e.g. an engine core died but the API process is still alive).
    fail_pattern: str | None = None
    # The port was picked by testkit (free_port), not given: a start that finds it taken by another
    # process moves to a fresh port once (a free port can be taken between the check and the bind).
    auto_port: bool = False
    # Every process the server ever spawns inherits TESTKIT_RUN_ID=<run_id>. Engines that fork
    # out of the session (vLLM EngineCore) are still found and cleaned up by this marker; nothing
    # else is ever signalled (never a kill by process-name pattern).
    # The marker alone misses a process that rewrote its environment (setproctitle overwrites the
    # environ area: SGLang's sglang::scheduler), so a run's processes are also known by kernel ids:
    # the session and process group of each server generation (start_new_session: both equal the
    # leader's pid), and every process seen in the server's tree or session, kept as (pid, start
    # time) so that a reused pid is never taken for it (see owned()).
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    # Seconds the reaper (testkit/reaper.py) waits between TERM and KILL.
    reaper_grace: float = 10.0
    _reaper: subprocess.Popen | None = field(default=None, init=False, repr=False)
    _sessions: dict = field(default_factory=dict, init=False, repr=False)   # sid -> leader start time
    _seen: dict = field(default_factory=dict, init=False, repr=False)       # pid -> start time

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc else None

    def argv(self) -> list[str]:
        base = [a.replace("{port}", str(self.port)) for a in self.argv_template]
        if self.drop_args:
            base, _ = drop_flags(base, self.drop_args)
        return base + self.extra_args

    def start(self, extra_args: list[str] | None = None, drop_args: list[str] | None = None) -> float:
        if extra_args is not None:
            self.extra_args = list(extra_args)
        if drop_args is not None:
            self.drop_args = list(drop_args)
        try:
            return self._start_once()
        except RuntimeError as exc:
            if not (self.auto_port and (isinstance(exc, PortTaken) or "Address already in use" in self.log_tail(64 << 10))):
                raise
            old, self.port = self.port, free_port()
            print(f"testkit: port {old} is taken by another process ({exc}); starting again on {self.port}", flush=True)
            return self._start_once()

    def _start_once(self) -> float:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.generation += 1
        log = open(self.log_dir / f"server.{self.generation}.log", "wb")
        env = dict(os.environ)
        env.update(self.env)
        env["TESTKIT_RUN_ID"] = self.run_id
        env.setdefault("RUST_BACKTRACE", "1")   # a Rust engine's panic prints its stack into the log
        self._arm_reaper()
        t0 = time.monotonic()
        self.proc = subprocess.Popen(self.argv(), stdout=log, stderr=subprocess.STDOUT, env=env,
                                     start_new_session=True)
        log.close()
        st = proc_stat(self.proc.pid)
        self._sessions[self.proc.pid] = st[3] if st else 0
        self._tell_reaper(f"pgid {self.proc.pid}")
        try:
            self._wait_ready(t0)
        except BaseException:
            # Not ready, or interrupted while waiting (Ctrl-C, SIGTERM): nothing may outlive this.
            self.kill_group()
            raise
        self.startup_s = time.monotonic() - t0
        self.track()
        return self.startup_s

    def _arm_reaper(self) -> None:
        """Start the reaper once per run: it stops this run's processes when testkit exits by any
        means, SIGKILL included (it sees end-of-file on its stdin)."""
        if self._reaper is not None and self._reaper.poll() is None:
            return
        env = {k: v for k, v in os.environ.items() if k != "TESTKIT_RUN_ID"}
        self._reaper = subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name("reaper.py")), self.run_id, str(self.reaper_grace)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, env=env, start_new_session=True, text=True)

    def _tell_reaper(self, line: str) -> None:
        try:
            self._reaper.stdin.write(line + "\n")
            self._reaper.stdin.flush()
        except (AttributeError, OSError, ValueError):
            pass

    def release_reaper(self, timeout: float | None = None) -> None:
        """End of run: close the reaper's stdin; it stops anything still marked, then exits."""
        r, self._reaper = self._reaper, None
        if r is None:
            return
        try:
            r.stdin.close()
        except OSError:
            pass
        try:
            r.wait(timeout=self.reaper_grace + 20 if timeout is None else timeout)
        except subprocess.TimeoutExpired:
            pass

    def log_tail(self, max_bytes: int = 4 << 20) -> str:
        path = self.log_dir / f"server.{self.generation}.log"
        try:
            with open(path, "rb") as fh:
                fh.seek(max(0, path.stat().st_size - max_bytes))
                return fh.read().decode("utf-8", "replace")
        except OSError:
            return ""

    def log_size(self) -> int:
        try:
            return (self.log_dir / f"server.{self.generation}.log").stat().st_size
        except OSError:
            return 0

    def log_since(self, offset: int, max_bytes: int = 4 << 20) -> str:
        path = self.log_dir / f"server.{self.generation}.log"
        try:
            with open(path, "rb") as fh:
                size = path.stat().st_size
                fh.seek(max(offset, size - max_bytes))
                return fh.read().decode("utf-8", "replace")
        except OSError:
            return ""

    def failure_excerpt(self, lines: int = 40, runtime: bool = False) -> list[str]:
        """The log lines around the first failure signature (or the last lines)."""
        tail = self.log_tail().splitlines()
        base = RUNTIME_FAIL_PATTERN if runtime else DEFAULT_FAIL_PATTERN
        pat = re.compile(base + (f"|{self.fail_pattern}" if self.fail_pattern else ""))
        for i, line in enumerate(tail):
            if pat.search(line):
                return [ln[:300] for ln in tail[max(0, i - 10): i + lines - 10]]
        return [ln[:300] for ln in tail[-lines:]]

    def _log_failure(self) -> str | None:
        pat = DEFAULT_FAIL_PATTERN + (f"|{self.fail_pattern}" if self.fail_pattern else "")
        m = re.search(pat, self.log_tail())
        return m.group(0)[:200] if m else None

    def _check_port_owner(self) -> None:
        """The process that answered must be this server: raise PortTaken when the port's listening socket is
        held only by processes outside the server's tree (another run's server on a port both picked). A
        holder this user cannot inspect (another user's, a container proxy) is not judged."""
        holders = socket_holders(listening_inodes(self.port))
        if not holders:
            return
        ours = set(self.owned()) | set(descendants(self.proc.pid)) | {self.proc.pid}
        if not holders & ours:
            self.stop(timeout=60)
            self.kill_group()
            raise PortTaken(f"port {self.port} is held by pid(s) {sorted(holders)[:4]}, outside this server")

    def _wait_ready(self, t0: float) -> None:
        """Ready = /health_generate 200; servers without it (404) are ready on /health and /v1/models 200."""
        deadline = t0 + self.ready_timeout
        log = f"{self.log_dir}/server.{self.generation}.log"
        seen: dict[int, int] = {}  # descendant pid -> consecutive polls seen
        comm: dict[int, str] = {}  # descendant pid -> process name when first seen
        with httpx.Client(timeout=30.0) as c:
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"server exited during startup with code {self.proc.returncode}; see {log}")
                # A long-lived child (an engine core / rank) that vanished while the log reports an
                # error means start-up failed even though the leader lingers.
                kids = set(descendants(self.proc.pid))
                gone = [p for p, n in seen.items() if n >= 3 and p not in kids and comm.get(p) not in TOOL_COMMS]
                seen = {p: seen.get(p, 0) + 1 for p in kids}
                comm = {p: comm.get(p) or _comm(p) for p in kids}
                if gone and ERROR_MARK.search(self.log_tail(256 << 10)[-20000:]):
                    self.stop(timeout=60)
                    self.kill_group()
                    raise RuntimeError(f"server child processes {gone[:4]} exited during start-up with errors "
                                       f"in the log; see {log}")
                hit = self._log_failure()
                if hit:
                    self.stop(timeout=60)
                    self.kill_group()
                    raise RuntimeError(f"start-up failure in server log ({hit!r}); see {log}")
                try:
                    r = c.get(f"{self.base_url}/health_generate")
                    ok = r.status_code == 200
                    if r.status_code == 404:
                        h = c.get(f"{self.base_url}/health")
                        m = c.get(f"{self.base_url}/v1/models")
                        ok = h.status_code == 200 and m.status_code == 200
                    if ok:
                        self._check_port_owner()
                        return
                except httpx.HTTPError:
                    pass
                time.sleep(2.0)
        self.stop(timeout=60)
        self.kill_group()
        raise TimeoutError(f"server not ready after {self.ready_timeout:.0f}s; see {log}")

    def stop(self, sig: int = signal.SIGTERM, timeout: float | None = None) -> StopResult:
        if not self.proc or self.proc.poll() is not None:
            return StopResult(self.proc.returncode if self.proc else None, 0.0, False)
        timeout = self.shutdown_timeout if timeout is None else timeout
        self.track()
        t0 = time.monotonic()
        try:
            self.proc.send_signal(sig)
        except ProcessLookupError:
            pass
        killed = False
        try:
            self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            killed = True
            self.kill_group()
            self.proc.wait(timeout=60)
        dt = time.monotonic() - t0
        # Leftover workers after the front end exited are a shutdown defect.
        return StopResult(self.proc.returncode, dt, killed)

    def kill_group(self) -> list[dict]:
        """SIGKILL the session, then clean up every marked process; returns what is left."""
        if not self.proc:
            return []
        self.track()
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        return self.cleanup()

    def track(self) -> None:
        """Remember (pid, start time) of every process now in the server's tree, its sessions or
        process groups, or carrying the marker: found later even if it left the session, lost its
        parent or rewrote its environment and title."""
        for pid in set(self.owned()) | (set(descendants(self.proc.pid)) if self.alive() else set()):
            st = proc_stat(pid)
            if st and st[0] != "Z":
                self._seen[pid] = st[3]

    def owned(self) -> list[int]:
        """Live, non-zombie processes of this run, by kernel ids and the run marker, never by name:
        in a server generation's session or process group (started no earlier than its leader, so a
        reused id is not taken), tracked earlier with the same start time, or carrying the marker.
        A session with no live member is forgotten, so its id cannot be matched once reused."""
        me = os.getpid()
        out, alive_in = [], set()
        for d in os.listdir("/proc"):
            if not d.isdigit() or int(d) == me:
                continue
            pid = int(d)
            st = proc_stat(pid)
            if not st or st[0] == "Z":
                continue
            state, pgid, sid, start = st
            for g in (sid, pgid):
                if g in self._sessions and start >= self._sessions[g]:
                    alive_in.add(g)
                    out.append(pid)
                    break
            else:
                if self._seen.get(pid) == start or has_marker(pid, self.run_id):
                    out.append(pid)
        for g in [g for g in self._sessions if g not in alive_in and not (self.proc and self.proc.pid == g and self.alive())]:
            del self._sessions[g]
        return sorted(out)

    def marked(self) -> list[int]:
        """This run's live processes (in or out of the session): see owned()."""
        return self.owned()

    def cleanup(self, grace: float = 10.0, kill_wait: float = 30.0) -> list[dict]:
        """TERM the session and every process of this run, wait ``grace`` s, KILL the rest, wait up to
        30 s (a GPU process can take that long to go after SIGKILL). Returns the processes still alive
        afterwards (should be none)."""
        self.track()
        if self.proc is not None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
        pids = self.marked()
        for p in pids:
            _signal(p, signal.SIGTERM)
        t_end = time.monotonic() + grace
        while pids and time.monotonic() < t_end:
            time.sleep(0.5)
            pids = self.marked()
        for p in pids:
            _signal(p, signal.SIGKILL)
        t_end = time.monotonic() + kill_wait
        while pids and time.monotonic() < t_end:
            time.sleep(0.5)
            pids = self.marked()
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        return [describe(p) for p in pids]

    def gpu_leftovers(self) -> list[dict]:
        """Read-only nvidia-smi check: GPU compute processes that belong to this run."""
        mine = set(self.owned())
        return [dict(describe(pid), gpu_mem_mib=mem) for pid, mem in gpu_compute_pids()
                if pid in mine or has_marker(pid, self.run_id)]

    def recheck_leftovers(self, first: list[dict], wait: float = 15.0, every: float = 1.0) -> list[dict]:
        """A process found at clean-up may still be on its way out (a GPU worker the engine itself
        force-killed, already without a command line): look again for up to ``wait`` s and return
        only those of ``first`` still alive (a live process of this run, or a GPU compute process)."""
        t_end = time.monotonic() + wait
        while True:
            live = set(self.owned()) | {pid for pid, _ in gpu_compute_pids()}
            still = [x for x in first if x["pid"] in live]
            if not still or time.monotonic() >= t_end:
                return still
            time.sleep(every)

    def alive(self) -> bool:
        return bool(self.proc) and self.proc.poll() is None

    def tree(self) -> list[int]:
        if not self.alive():
            return []
        return [self.proc.pid] + descendants(self.proc.pid)

    def orphans(self) -> list[int]:
        """Processes still in the server's session after the leader exited."""
        if not self.proc:
            return []
        sid = self.proc.pid
        out = []
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                if os.getsid(int(d)) == sid and int(d) != sid:
                    out.append(int(d))
            except OSError:
                continue
        return out


def _signal(pid: int, sig: int) -> None:
    try:
        os.kill(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def proc_stat(pid: int) -> tuple[str, int, int, int] | None:
    """(state, process group, session, start time in clock ticks) of ``pid``, None if it is gone."""
    try:
        with open(f"/proc/{pid}/stat") as fh:
            f = fh.read().rsplit(")", 1)[1].split()
        return f[0], int(f[2]), int(f[3]), int(f[19])
    except (OSError, IndexError, ValueError):
        return None


def has_marker(pid: int, run_id: str) -> bool:
    try:
        with open(f"/proc/{pid}/environ", "rb") as fh:
            env = fh.read()
    except OSError:
        return False
    return (b"\0TESTKIT_RUN_ID=" + run_id.encode() + b"\0") in (b"\0" + env + b"\0")


def marked_pids(run_id: str) -> list[int]:
    me = os.getpid()
    out = []
    for d in os.listdir("/proc"):
        if d.isdigit() and int(d) != me and has_marker(int(d), run_id):
            try:
                with open(f"/proc/{d}/stat") as fh:
                    if fh.read().rsplit(")", 1)[1].split()[0] == "Z":
                        continue  # a zombie holds no resources; its parent reaps it
            except OSError:
                continue
            out.append(int(d))
    return sorted(out)


def describe(pid: int) -> dict:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as fh:
            cmd = fh.read().replace(b"\0", b" ").decode("utf-8", "replace").strip()
    except OSError:
        cmd = ""
    return {"pid": pid, "cmd": cmd[:200]}


def gpu_compute_pids() -> list[tuple[int, int]]:
    from testkit.core import nvidia_smi

    if not nvidia_smi():
        return []
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    rows = []
    for line in out.strip().splitlines():
        try:
            pid, mem = (int(float(x.strip())) for x in line.split(","))
        except ValueError:
            continue
        rows.append((pid, mem))
    return rows


def tree_rss_fd(pids: list[int]) -> tuple[float | None, int | None]:
    """(sum RSS MiB, sum open fds) over a process tree."""
    if not pids:
        return None, None
    rss = 0.0
    fds = 0
    for p in pids:
        try:
            with open(f"/proc/{p}/status") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        rss += int(line.split()[1]) / 1024.0
                        break
            fds += len(os.listdir(f"/proc/{p}/fd"))
        except OSError:
            continue
    return rss, fds


_BARE = re.compile(r"^[A-Za-z0-9_-]+$")


def _toml_key(k: str) -> str:
    return k if _BARE.match(k) else '"' + k.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise ValueError(f"unsupported TOML value {v!r}")


def toml_dumps(table: dict, prefix: tuple = ()) -> str:
    """Minimal TOML writer: scalars and arrays, nested tables as [a.b] sections."""
    lines = [f"{_toml_key(k)} = {_toml_value(v)}" for k, v in table.items() if not isinstance(v, dict)]
    out = "\n".join(lines) + ("\n" if lines else "")
    for k, v in table.items():
        if isinstance(v, dict):
            path = prefix + (k,)
            body = toml_dumps(v, path)
            scalars = any(not isinstance(x, dict) for x in v.values())
            head = f"\n[{'.'.join(_toml_key(p) for p in path)}]\n" if scalars or not v else ""
            out += head + body
    return out


def deep_merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for k, v in extra.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def split_config_arg(argv: list[str]) -> tuple[list[str], str | None]:
    """Remove a single `--config X` / `--config=X` from serve arguments; return (rest, X)."""
    rest, cfg, skip = [], None, False
    for i, a in enumerate(argv):
        if skip:
            skip = False
            continue
        if a == "--config" and i + 1 < len(argv):
            if cfg is not None:
                raise ValueError("serve arguments carry --config twice; serve accepts one config file")
            cfg, skip = argv[i + 1], True
        elif a.startswith("--config="):
            if cfg is not None:
                raise ValueError("serve arguments carry --config twice; serve accepts one config file")
            cfg = a.split("=", 1)[1]
        else:
            rest.append(a)
    return rest, cfg


def merged_serve_config(table: dict, serve_args: list[str], path: Path) -> list[str]:
    """`serve` accepts exactly one --config file. Fold the profile's [serve.config] table into the
    config file the serve arguments already pass (if any) and return arguments with one --config."""
    from testkit import tomlcompat

    rest, existing = split_config_arg(serve_args)
    base = tomlcompat.load_path(existing) if existing else {}
    merged = deep_merge(base, table)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = f"# written by testkit: {existing or 'no --config given'} + profile [serve.config]\n"
    path.write_text(header + toml_dumps(merged))
    return rest + ["--config", str(path)]


def launched_serve_args(server: "ManagedServer | None", serve_args: str | None) -> str:
    """The serve arguments a managed InferGround start really passes (after the host, port and API key):
    with a merged --config file in place of the given one, so --print-config describes that start."""
    if server is None or "--port" not in server.argv_template:
        return serve_args or ""
    rest = list(server.argv_template[server.argv_template.index("--port") + 2:])
    if rest[:1] == ["--api-key"]:
        rest = rest[2:]
    return shlex.join(rest)


def build_launcher(args, served_name: str, out_dir: Path, serve_config: dict | None = None) -> ManagedServer | None:
    """Turn CLI launch options into a ManagedServer, or None for --base-url."""
    port = args.port or free_port()
    if getattr(args, "launch_cmd", None):
        argv = shlex.split(args.launch_cmd)
    elif args.launch == "fake":
        # --wrap-token-ids: a real model's token-id corpus (official-c256-*) runs on the byte-level fake
        argv = [sys.executable, "-m", "testkit.fake_server", "--port", "{port}",
                "--served-name", served_name, "--wrap-token-ids"]
        for f in args.fake_fault or []:
            argv += ["--fault", f]
        argv += list(getattr(args, "fake_args", None) or [])
        if args.api_key:
            argv += ["--api-key", args.api_key]
    elif args.launch:
        if not args.model_path:
            raise SystemExit("--launch BIN needs --model-path")
        argv = [args.launch, "serve", "--model-path", args.model_path, "--host", "127.0.0.1",
                "--port", "{port}"]
        if args.api_key:
            argv += ["--api-key", args.api_key]
        extra = shlex.split(args.serve_args or "")
        if serve_config:
            extra = merged_serve_config(serve_config, extra, out_dir / "server" / "serve-config.toml")
        argv += extra
    else:
        return None
    return ManagedServer(argv, port, out_dir / "server", ready_timeout=args.ready_timeout,
                         fail_pattern=getattr(args, "ready_fail_pattern", None), auto_port=not args.port)
