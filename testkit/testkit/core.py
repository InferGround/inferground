"""Case registry, verdicts and gates.

A case is a function ``fn(ctx) -> None`` registered under a fixed id
``<suite>.<case>[.<variant>]``. It records metrics through ``ctx`` and signals
its outcome by returning normally (PASS), raising :class:`CheckFailed` (FAIL),
:class:`Skip` (SKIP), :class:`Budget` (TEST_BOUND), or any other exception
(ERROR). Gates are looked up from the model profile first and the generic
defaults second; the gate source is always recorded in the result.
"""

from __future__ import annotations

import operator
import os
import shutil
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable


def nvidia_smi() -> str | None:
    """The nvidia-smi to run, or None: not installed, or TESTKIT_NO_NVIDIA_SMI=1 (the CPU self-tests set it,
    so they never query the driver of a machine whose GPUs other jobs are using)."""
    if os.environ.get("TESTKIT_NO_NVIDIA_SMI") == "1":
        return None
    return shutil.which("nvidia-smi")

PASS, FAIL, ERROR, SKIP, TEST_BOUND = "PASS", "FAIL", "ERROR", "SKIP", "TEST_BOUND"
VERDICTS = (PASS, FAIL, ERROR, SKIP, TEST_BOUND)
SUITES = ("smoke", "api", "correctness", "accuracy", "cache", "stability", "perf", "robust", "video")
# The suites of a release round, by the model profile's kind (model.kind).
ROUND_SUITES = {"language": SUITES[:-1], "video": ("video",)}
# --set keys that override a release promise the profile states. A run that uses one records it in
# result.json (config.promise_overrides) and round-summary marks the round: such a run is not
# release evidence for that promise.
PROMISE_OVERRIDES = ("long_context.required_max", "correctness.stop_token_counted")

# Generic thresholds. Model profiles override by key in [gates].
# Every value here is a draft; changing one to a looser value needs user approval.
GENERIC_GATES: dict[str, tuple[str, float]] = {
    "greedy_agreement_min": (">=", 0.96),
    "self_agreement_floor": (">=", 0.90),       # raw completion path only (correctness.greedy_raw)
    "chat_divergence_pvalue_min": (">=", 0.01),  # chat path wide gate (one-sided Mann-Whitney)
    "structured_valid_rate_min": (">=", 0.98),
    "grammar_violations_max": ("<=", 0),          # constrained output ended normally yet invalid
    "reference_rate_pvalue_min": (">=", 0.01),    # constrained rate vs reference, one-sided Fisher
    "tool_call_valid_rate_min": (">=", 0.90),
    "tool_call_forced_valid_rate_min": (">=", 0.98),
    "parallel_tool_rate_min": (">=", 0.60),
    "logprob_mae_max": ("<=", 0.05),
    "logprob_top1_match_min": (">=", 0.98),
    "sampling_chi2_pvalue_min": (">=", 0.001),
    "min_p_violations_max": ("<=", 0),          # correctness.sampling.min_p_multi, every position
    "sampling_greedy_identical_max": ("<=", 0.5),  # sampling.not_greedy at T=0.8; draft until the references measure
    "accuracy_tolerance_sigma": ("<=", 2.0),
    "cache_hit_ratio_min": (">=", 0.80),
    "cache_unexpected_errors_max": ("<=", 0),
    "rss_slope_mib_per_h_max": ("<=", 64.0),
    "vram_slope_mib_per_h_max": ("<=", 16.0),
    "fd_slope_per_h_max": ("<=", 10.0),
    "unexpected_errors_max": ("<=", 0),
    "perf_regression_max": ("<=", 0.02),
    "mix_pvalue_min": (">=", 0.001),            # perf.mix vs the competitor, one-sided, Bonferroni
    "mix_kind_pvalue_min": (">=", 0.001),       # perf.mix TTFT / latency p90 per request kind vs the competitor's
    "agent_pvalue_min": (">=", 0.001),          # perf.agent vs every competitor, one-sided, Bonferroni
    "shutdown_seconds_max": ("<=", 60.0),
    # robust.soak (release robustness gates, 2026-12-10): failure share of the agent load's own requests (the
    # injected ones excluded), the fixed probe's output rate after the load over before it, a gauge's hourly
    # minimum above 1.05 x the first hour's + 2
    "robust_fail_share_max": ("<=", 0.001),
    "robust_probe_after_before_min": (">=", 0.95),
    "robust_tput_last_first_min": (">=", 0.95),   # video.soak: its last hour over its first
    "robust_gauge_excess_max": ("<=", 0.0),
}

_OPS: dict[str, Callable[[Any, Any], bool]] = {
    ">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt, "==": operator.eq,
}


class CheckFailed(Exception):
    """The system under test violated an expectation."""


class Skip(Exception):
    """The case does not apply (reason is recorded)."""


class Budget(Exception):
    """The case ran out of its wall-clock budget."""


class InfraError(Exception):
    """The test infrastructure itself failed (missing data, missing baseline)."""


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise CheckFailed(msg)


@dataclass
class CaseDef:
    id: str
    suite: str
    fn: Callable
    requires: tuple[str, ...] = ()
    managed_only: bool = False
    destructive: bool = False
    order: int = 0
    doc: str = ""
    # seconds this case needs in this run (a function of the run's Ctx) on top of the suite's budget:
    # for a case whose length the run's own settings decide
    budget: Callable | None = None


@dataclass
class CaseResult:
    id: str
    verdict: str
    metrics: dict = field(default_factory=dict)
    gate: dict | None = None
    gates: list = field(default_factory=list)
    baseline_ref: str | None = None
    artifacts: list = field(default_factory=list)
    reason: str = ""
    duration_s: float = 0.0

    def to_json(self) -> dict:
        out: dict[str, Any] = {"id": self.id, "verdict": self.verdict, "metrics": self.metrics}
        if self.gates:
            out["gate"] = self.gates[0] if len(self.gates) == 1 else None
            out["gates"] = self.gates
        if out.get("gate") is None:
            out.pop("gate", None)
        if self.baseline_ref:
            out["baseline_ref"] = self.baseline_ref
        out["artifacts"] = self.artifacts
        if self.reason:
            out["reason"] = self.reason
        out["duration_s"] = round(self.duration_s, 3)
        return out


REGISTRY: dict[str, CaseDef] = {}


def case(case_id: str, *, requires: tuple[str, ...] | list[str] = (), managed_only: bool = False,
         destructive: bool = False, order: int = 0, budget: Callable | None = None):
    """Register a case. ``requires`` lists profile feature flags (dotted)."""
    suite = case_id.split(".", 1)[0]
    if suite not in SUITES:
        raise ValueError(f"case {case_id}: unknown suite {suite}")

    def deco(fn):
        if case_id in REGISTRY:
            raise ValueError(f"duplicate case id {case_id}")
        REGISTRY[case_id] = CaseDef(case_id, suite, fn, tuple(requires), managed_only, destructive,
                                    order, (fn.__doc__ or "").strip().splitlines()[0] if fn.__doc__ else "", budget)
        return fn

    return deco


def only_match(case_id: str, patterns) -> bool:
    """--only: a case id, or a prefix of whole id parts ("api.tools" or "api.tools." both select
    api.tools.*; "api.tool" selects nothing)."""
    for p in patterns:
        if p.endswith("."):
            if case_id.startswith(p):
                return True
        elif case_id == p or case_id.startswith(p + "."):
            return True
    return False


def cases_for(suite: str) -> list[CaseDef]:
    items = [c for c in REGISTRY.values() if c.suite == suite]
    # Destructive cases (they kill or stop the server) always run last.
    return sorted(items, key=lambda c: (c.destructive, c.order, c.id))


class CaseRecorder:
    """Per-case scratch handed to the case function via ``ctx.rec``."""

    def __init__(self, case_id: str, model_profile, baselines):
        self.case_id = case_id
        self.metrics: dict[str, Any] = {}
        self.gates: list[dict] = []
        self.failed_gates: list[str] = []
        self.artifacts: list[str] = []
        self.baseline_ref: str | None = None
        self.notes: list[str] = []
        self._model = model_profile
        self._baselines = baselines

    def metric(self, name: str, value) -> None:
        self.metrics[name] = value

    def note(self, text: str) -> None:
        self.notes.append(text)

    def gate(self, key: str, value, *, metric: str | None = None, op: str | None = None,
             threshold=None, source: str | None = None) -> bool:
        """Evaluate ``value`` against gate ``key``; record and return pass/fail.

        A failed gate does not raise; the case is marked FAIL at the end so all
        gates of a case are always reported together.
        """
        if threshold is None:
            prof = self._model.get(f"gates.{key}") if self._model is not None else None
            if prof is not None:
                op = op or GENERIC_GATES.get(key, (">=", 0))[0]
                threshold, source = prof, source or "profile"
            elif key in GENERIC_GATES:
                gop, gval = GENERIC_GATES[key]
                op, threshold, source = op or gop, gval, source or "generic"
            else:
                raise InfraError(f"no gate named {key}")
        op = op or ">="
        source = source or "case"
        ok = value is not None and _OPS[op](value, threshold)
        entry = {"key": key, "metric": metric or key, "value": value, "op": op,
                 "threshold": threshold, "source": source, "pass": bool(ok)}
        self.gates.append(entry)
        if not ok:
            self.failed_gates.append(f"{metric or key}={value!r} not {op} {threshold!r} ({source})")
        return bool(ok)


def run_case(cdef: CaseDef, ctx) -> CaseResult:
    rec = CaseRecorder(cdef.id, ctx.model, ctx.baselines)
    ctx.rec = rec
    t0 = time.monotonic()
    verdict, reason = PASS, ""
    try:
        missing = [r for r in cdef.requires if not ctx.has(r)]
        if missing:
            raise Skip("profile disables: " + ", ".join(missing))
        if cdef.managed_only and not ctx.managed:
            raise Skip("launch=external: needs a managed server")
        cdef.fn(ctx)
        if rec.failed_gates:
            verdict, reason = FAIL, "; ".join(rec.failed_gates)
    except CheckFailed as exc:
        verdict, reason = FAIL, str(exc)
        if rec.failed_gates:
            reason += "; " + "; ".join(rec.failed_gates)
    except Skip as exc:
        verdict, reason = SKIP, str(exc)
    except Budget as exc:
        verdict, reason = TEST_BOUND, str(exc)
    except InfraError as exc:
        verdict, reason = ERROR, f"infra: {exc}"
    except Exception as exc:  # noqa: BLE001 - any other exception is an ERROR verdict
        verdict = ERROR
        reason = f"{type(exc).__name__}: {exc}"
        rec.note(traceback.format_exc(limit=6))
    finally:
        ctx.rec = None
    if rec.notes:
        rec.metrics.setdefault("notes", rec.notes[-5:])
    return CaseResult(cdef.id, verdict, rec.metrics, None, rec.gates, rec.baseline_ref,
                      rec.artifacts, reason, time.monotonic() - t0)


def suite_verdict(results: list[CaseResult], guard_state: str | None) -> str:
    vs = [r.verdict for r in results]
    if guard_state in ("HOST_BOUND_UNKNOWN", None):
        # A result without the three guard numbers (client CPU, system CPU, GPU) is an ERROR.
        return ERROR
    if ERROR in vs:
        return ERROR
    if FAIL in vs:
        return FAIL
    if TEST_BOUND in vs or guard_state == "TEST_BOUND":
        return TEST_BOUND
    if guard_state in ("HOST_BOUND", "STALL"):
        return ERROR
    return PASS
