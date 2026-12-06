"""smoke: start, health, one chat, one streaming chat, models, graceful shutdown."""

from __future__ import annotations

import signal
import time

from testkit import schema
from testkit.core import Skip, case, check

HELLO = [{"role": "user", "content": "Say hello in one short sentence."}]


@case("smoke.startup", order=0)
def startup(ctx):
    """The server came up and /health_generate returned 200."""
    if not ctx.managed:
        raise Skip("launch=external: startup not observed")
    ctx.rec.metric("startup_s", round(ctx.server.startup_s or 0.0, 2))
    ctx.median("startup_s", round(ctx.server.startup_s or 0.0, 2))


@case("smoke.health", order=1)
def health(ctx):
    """GET /health and /health_generate return 200."""
    for path in ("/health", "/health_generate"):
        r = ctx.client.get(path)
        ctx.rec.metric(path.strip("/") + "_status", r.status_code)
        check(r.status_code == 200, f"{path} -> {r.status_code}")


@case("smoke.models", order=2)
def models(ctx):
    """GET /v1/models lists the served model name."""
    r = ctx.client.get("/v1/models")
    check(r.status_code == 200, f"/v1/models -> {r.status_code}")
    d = r.json()
    errs = schema.validate(d, schema.MODELS)
    check(not errs, "schema: " + "; ".join(errs[:5]))
    ids = [m["id"] for m in d["data"]]
    check(ctx.served_name in ids, f"served name {ctx.served_name!r} not in {ids}")


@case("smoke.chat", order=3)
def chat(ctx):
    """One non-streaming chat completion returns text and usage."""
    d = ctx.client.chat(HELLO, max_tokens=64, temperature=0)
    errs = schema.validate(d, schema.CHAT_COMPLETION)
    check(not errs, "schema: " + "; ".join(errs[:5]))
    msg = d["choices"][0]["message"]
    check(bool((msg.get("content") or "") + (msg.get("reasoning_content") or msg.get("reasoning") or "")), "empty completion")
    check(d["usage"]["completion_tokens"] > 0, "completion_tokens == 0")
    ctx.rec.metric("completion_tokens", d["usage"]["completion_tokens"])


@case("smoke.chat_stream", order=4)
def chat_stream(ctx):
    """One streaming chat completion ends with [DONE] and carries content."""
    body = ctx.client.chat_body(HELLO, max_tokens=64, temperature=0, stream=True)
    s = ctx.client.stream("/v1/chat/completions", body)
    check(s.status == 200, f"status {s.status}: {s.body[:200]!r}")
    check(s.error is None, f"stream error: {s.error}")
    check(s.done, "no [DONE] terminator")
    chunks = s.data_json()
    text = "".join((c["choices"][0]["delta"].get("content") or "") + (c["choices"][0]["delta"].get("reasoning_content") or c["choices"][0]["delta"].get("reasoning") or "")
                   for c in chunks if c.get("choices"))
    check(bool(text), "stream carried no content")
    ctx.rec.metric("chunks", len(chunks))
    if s.ttft is not None:
        ctx.rec.metric("ttft_s", round(s.ttft, 4))


@case("smoke.shutdown", managed_only=True, destructive=True, order=100)
def shutdown(ctx):
    """SIGTERM: the server exits 0 within the gate, leaving no process behind."""
    res = ctx.server.stop(signal.SIGTERM)
    # Leftovers = still in the server's session, or anywhere with this run's marker (processes
    # that forked out of the session). Checked before testkit's own clean-up runs.
    left = sorted(set(ctx.server.orphans()) | set(ctx.server.marked()))
    t_end = time.monotonic() + 10.0  # after a graceful shutdown every worker is gone within 10 s
    while left and time.monotonic() < t_end:
        time.sleep(0.5)
        left = sorted(set(ctx.server.orphans()) | set(ctx.server.marked()))
    ctx.rec.metric("shutdown_s", round(res.seconds, 2))
    ctx.rec.metric("exit_code", res.exit_code)
    ctx.rec.metric("leftover_pids", len(left))
    check(not res.killed, f"did not exit within {ctx.server.shutdown_timeout:.0f}s; killed")
    check(res.exit_code == 0, f"exit code {res.exit_code}")
    check(not left, f"processes left after shutdown: {left[:8]}")
    ctx.rec.gate("shutdown_seconds_max", res.seconds, metric="shutdown_s")
