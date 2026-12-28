"""api: protocol conformance of the OpenAI and Anthropic surfaces.

Protocol cases pass or fail item by item; validity-rate cases (tool calls,
structured outputs) are gated by rates from the profile / generic gates.
Request shapes follow SGLang test/registered/openai_server and
function_call tests, adapted to a black-box HTTP client.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import math
import re
import time

from testkit import schema
from testkit.client import THINK_TAG, cached_tokens
from testkit.core import GENERIC_GATES, CheckFailed, InfraError, Skip, case, check
from testkit.suites.common import thinking_kwargs

Q = [{"role": "user", "content": "Write two sentences about the ocean."}]
COUNT = [{"role": "user", "content": "Count from 1 to 40, separated by commas, and nothing else."}]

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_current_weather",
        "description": "Get the current weather in a given city",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "The city to find the weather for, e.g. 'Paris'"},
                "unit": {"type": "string", "description": "Temperature unit", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city", "unit"],
        },
    },
}
TIME_TOOL = {
    "type": "function",
    "function": {
        "name": "get_local_time",
        "description": "Get the local time in a given city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}



def _strict(tool: dict) -> dict:
    """The tool with ``strict``: the server promises arguments that follow the parameter schema
    (OpenAI semantics; without it only the call format and the function name are promised)."""
    fn = dict(tool["function"], strict=True,
              parameters=dict(tool["function"]["parameters"], additionalProperties=False))
    return dict(tool, function=fn)


PERSON_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "maxLength": 40},
        "age": {"type": "integer", "minimum": 0, "maximum": 150},
        "city": {"type": "string", "maxLength": 40},
    },
    "required": ["name", "age", "city"],
    "additionalProperties": False,
}
CONSTRAINED_LOGPROBS_K = (5, 20)
FORBIDDEN_LOGPROB = -9000.0   # engines write a masked token as the lowest float, -9999 or leave it out
PHONE_REGEX = r"\(\d{3}\) \d{3}-\d{4}"


def _thinking_kwargs(ctx, on: bool) -> dict:
    return thinking_kwargs(ctx, on).get("chat_template_kwargs", {})


def _no_think(ctx) -> dict:
    """Disable thinking where the profile has a toggle; add the profile's api chat_template_kwargs
    (e.g. a low reasoning effort for a model that always thinks)."""
    kw = dict(_thinking_kwargs(ctx, False))
    kw.update(ctx.model.get("api.chat_template_kwargs") or {})
    return {"chat_template_kwargs": kw} if kw else {}


def _mt(ctx, n: int) -> int:
    """max_tokens for a case that needs the answer text: at least the profile's
    api.content_max_tokens (a model that thinks first spends tokens before the answer)."""
    return max(n, int(ctx.model.get("api.content_max_tokens", 0) or 0))


def _schema(obj, spec, what: str) -> None:
    errs = schema.validate(obj, spec)
    check(not errs, f"{what} schema: " + "; ".join(errs[:6]))


def _status(r, want, what: str) -> None:
    ok = r.status_code in want if isinstance(want, (tuple, list, set)) else r.status_code == want
    check(ok, f"{what}: HTTP {r.status_code} (want {want}): {r.text[:200]}")


# ---------------------------------------------------------------------------
# shapes


@case("api.chat.schema")
def chat_schema(ctx):
    """Non-streaming chat completion: every required field, consistent usage."""
    d = ctx.client.chat(Q, max_tokens=48, temperature=0, **_no_think(ctx))
    _schema(d, schema.CHAT_COMPLETION, "chat.completion")
    u = d["usage"]
    check(u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"], f"usage does not add up: {u}")
    check(d["model"] == ctx.served_name, f"model {d['model']!r} != served name {ctx.served_name!r}")
    check(len(d["choices"]) == 1, "n=1 must return one choice")


@case("api.completion.schema")
def completion_schema(ctx):
    """Non-streaming /v1/completions: required fields and usage."""
    d = ctx.client.completion("The capital of France is", max_tokens=16, temperature=0)
    _schema(d, schema.COMPLETION, "text_completion")
    u = d["usage"]
    check(u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"], f"usage does not add up: {u}")


@case("api.completion.token_prompt")
def completion_token_prompt(ctx):
    """/v1/completions accepts a token-id prompt (the official perf method uses it)."""
    ids = ctx.client.tokenize("The capital of France is")
    d = ctx.client.completion(ids, max_tokens=8, temperature=0)
    _schema(d, schema.COMPLETION, "text_completion")
    check(d["usage"]["prompt_tokens"] == len(ids), f"prompt_tokens {d['usage']['prompt_tokens']} != {len(ids)}")


@case("api.chat.sse")
def chat_sse(ctx):
    """Streaming chat: SSE framing, chunk schema, one id, role first, finish last, [DONE]."""
    body = ctx.client.chat_body(Q, max_tokens=48, temperature=0, stream=True, **_no_think(ctx))
    s = ctx.client.stream("/v1/chat/completions", body)
    check(s.status == 200, f"HTTP {s.status}: {s.body[:200]!r}")
    check("text/event-stream" in s.headers.get("content-type", ""), f"content-type {s.headers.get('content-type')}")
    check(s.error is None, f"stream error: {s.error}")
    check(s.done, "missing data: [DONE]")
    check(s.events[-1].data.strip() == "[DONE]", "[DONE] is not the last event")
    chunks = s.data_json()
    check(len(chunks) >= 2, f"only {len(chunks)} chunks")
    for i, c in enumerate(chunks):
        _schema(c, schema.CHAT_CHUNK, f"chunk[{i}]")
    ids = {c["id"] for c in chunks}
    check(len(ids) == 1, f"chunk ids differ: {sorted(ids)[:3]}")
    first = next(c for c in chunks if c["choices"])
    check(first["choices"][0]["delta"].get("role") == "assistant", "first delta lacks role=assistant")
    finishes = [(i, c["choices"][0].get("finish_reason")) for i, c in enumerate(chunks)
                if c["choices"] and c["choices"][0].get("finish_reason")]
    check(len(finishes) == 1, f"finish_reason must appear exactly once, saw {finishes}")
    last_content = max((i for i, c in enumerate(chunks) if c["choices"]), default=-1)
    check(finishes[0][0] == last_content, "finish_reason is not on the last choice chunk")
    ctx.rec.metric("chunks", len(chunks))


@case("api.completion.sse")
def completion_sse(ctx):
    """Streaming /v1/completions: framing, schema, [DONE]."""
    body = ctx.client.completion_body("Once upon a time", max_tokens=24, temperature=0, stream=True)
    s = ctx.client.stream("/v1/completions", body)
    check(s.status == 200 and s.error is None, f"HTTP {s.status} error {s.error}")
    check(s.done, "missing data: [DONE]")
    chunks = s.data_json()
    check(chunks and all(c.get("object") == "text_completion" for c in chunks), "chunk object != text_completion")


@case("api.chat.include_usage")
def include_usage(ctx):
    """stream_options.include_usage: one final usage chunk with empty choices, equal to non-stream usage."""
    kw = dict(max_tokens=32, temperature=0, ignore_eos=True, **_no_think(ctx))
    body = ctx.client.chat_body(Q, stream=True, stream_options={"include_usage": True}, **kw)
    s = ctx.client.stream("/v1/chat/completions", body)
    check(s.status == 200 and s.done, f"HTTP {s.status} done={s.done} err={s.error}")
    chunks = s.data_json()
    usage_chunks = [c for c in chunks if c.get("usage")]
    check(len(usage_chunks) >= 1, "no usage chunk")
    last = usage_chunks[-1]
    check(last is chunks[-1], "usage chunk is not the last data chunk")
    check(last.get("choices") == [], "usage chunk must have empty choices")
    u = last["usage"]
    check(u["completion_tokens"] == 32, f"completion_tokens {u['completion_tokens']} != 32 with ignore_eos")
    ref = ctx.client.chat(Q, **kw)["usage"]
    check(u["prompt_tokens"] == ref["prompt_tokens"], f"stream prompt_tokens {u['prompt_tokens']} != {ref['prompt_tokens']}")
    # Without include_usage no chunk may carry usage.
    body2 = ctx.client.chat_body(Q, stream=True, **kw)
    s2 = ctx.client.stream("/v1/chat/completions", body2)
    check(not any(c.get("usage") for c in s2.data_json()), "usage chunk sent without include_usage")


# ---------------------------------------------------------------------------
# length / stop controls


@case("api.max_tokens")
def max_tokens(ctx):
    """max_tokens with ignore_eos yields exactly N tokens and finish_reason=length."""
    for n in (1, 17):
        d = ctx.client.chat(Q, max_tokens=n, temperature=0, ignore_eos=True, **_no_think(ctx))
        u = d["usage"]["completion_tokens"]
        check(u == n, f"max_tokens={n}: completion_tokens={u}")
        fr = d["choices"][0]["finish_reason"]
        check(fr == "length", f"max_tokens={n}: finish_reason={fr}")


@case("api.min_tokens")
def min_tokens(ctx):
    """min_tokens suppresses EOS until N tokens were generated. An EOS that ended the reply is not one of them:
    where its logprob entry shows it is counted, the count must be past N."""
    d = ctx.client.chat([{"role": "user", "content": "Reply with just: ok"}], max_tokens=64, min_tokens=24,
                        temperature=0, **_no_think(ctx))
    u = d["usage"]["completion_tokens"]
    check(u >= 24, f"completion_tokens {u} < min_tokens 24")
    if u == 24 and d["choices"][0]["finish_reason"] == "stop":
        # the same request with logprobs: is the EOS the 24th token?
        d = ctx.client.chat([{"role": "user", "content": "Reply with just: ok"}], max_tokens=64, min_tokens=24,
                            temperature=0, logprobs=True, top_logprobs=1, **_no_think(ctx))
        ch = d["choices"][0]
        lp = (ch.get("logprobs") or {}).get("content") or []
        last, text = (lp[-1]["token"] if lp else ""), ch["message"].get("content") or ""
        check(d["usage"]["completion_tokens"] > 24 or ch["finish_reason"] != "stop"
              or (last.strip() and text.rstrip().endswith(last.strip())),
              "the EOS is the 24th token: min_tokens 24 let it through one token early")


def _greedy_text(ctx, n=96):
    d = ctx.client.chat(COUNT, max_tokens=_mt(ctx, n), temperature=0, **_no_think(ctx))
    return d["choices"][0]["message"].get("content") or ""


@case("api.stop.string")
def stop_string(ctx):
    """stop strings: output ends before the stop string, finish_reason=stop."""
    base = _greedy_text(ctx)
    check(len(base) >= 12, f"greedy output too short to pick a stop string: {base!r}")
    stop = base[len(base) // 2: len(base) // 2 + 3]
    hits = 0
    for _ in range(3):
        d = ctx.client.chat(COUNT, max_tokens=_mt(ctx, 96), temperature=0, stop=[stop], **_no_think(ctx))
        text = d["choices"][0]["message"].get("content") or ""
        check(stop not in text, f"stop string {stop!r} present in output {text[-60:]!r}")
        if d["choices"][0]["finish_reason"] == "stop" and len(text) < len(base):
            hits += 1
            break
    check(hits >= 1, f"stop string {stop!r} never ended generation")


@case("api.stop.token_ids")
def stop_token_ids(ctx):
    """stop_token_ids: generation ends at the token, which is not returned."""
    base = _greedy_text(ctx)
    ids = ctx.client.tokenize(base)
    check(len(ids) >= 8, "greedy output too short")
    k = len(ids) // 2
    tok = ids[k]
    hit = False
    for _ in range(3):
        d = ctx.client.chat(COUNT, max_tokens=_mt(ctx, 96), temperature=0, stop_token_ids=[tok], **_no_think(ctx))
        n = d["usage"]["completion_tokens"]
        if d["choices"][0]["finish_reason"] == "stop" and n < len(ids):
            hit = True
            break
    check(hit, f"stop_token_ids=[{tok}] never ended generation early")


# ---------------------------------------------------------------------------
# logprobs


@case("api.logprobs.chat")
def logprobs_chat(ctx):
    """Chat logprobs/top_logprobs: shape, ordering, greedy token is top-1, logprob <= 0."""
    k = min(5, ctx.model.get("features.max_top_logprobs", 5))
    d = ctx.client.chat(Q, max_tokens=16, temperature=0, logprobs=True, top_logprobs=k, **_no_think(ctx))
    _schema(d, schema.CHAT_COMPLETION, "chat.completion")
    lp = (d["choices"][0].get("logprobs") or {}).get("content")
    check(isinstance(lp, list) and lp, "no logprobs.content")
    check(len(lp) == d["usage"]["completion_tokens"], f"{len(lp)} logprob entries != {d['usage']['completion_tokens']} tokens")
    for i, e in enumerate(lp):
        check(e["logprob"] <= 1e-6, f"[{i}] logprob {e['logprob']} > 0")
        tops = e["top_logprobs"]
        check(len(tops) == k, f"[{i}] {len(tops)} top_logprobs != {k}")
        vals = [t["logprob"] for t in tops]
        check(vals == sorted(vals, reverse=True), f"[{i}] top_logprobs not sorted")
        check(abs(tops[0]["logprob"] - e["logprob"]) < 1e-3 or tops[0]["token"] == e["token"],
              f"[{i}] greedy token {e['token']!r} is not top-1 {tops[0]['token']!r}")


@case("api.logprobs.completion")
def logprobs_completion(ctx):
    """Completions logprobs=k: tokens, token_logprobs, top_logprobs aligned."""
    d = ctx.client.completion("The capital of France is", max_tokens=8, temperature=0, logprobs=3)
    lp = d["choices"][0].get("logprobs")
    check(isinstance(lp, dict), "no logprobs")
    n = d["usage"]["completion_tokens"]
    check(len(lp.get("tokens", [])) == n and len(lp.get("token_logprobs", [])) == n,
          f"logprobs arrays not aligned to {n} tokens")
    tops = lp.get("top_logprobs") or []
    check(len(tops) == n and all(isinstance(t, dict) and len(t) >= 1 for t in tops), "top_logprobs malformed")


# ---------------------------------------------------------------------------
# errors


def _post_raw(ctx, path, body=None, raw=None, auth=True):
    return ctx.client.post(path, body, raw=raw, auth=auth, timeout=120)


def _err_ok(r, codes, what):
    _status(r, codes, what)
    try:
        d = r.json()
    except ValueError:
        raise CheckFailed(f"{what}: error body is not JSON: {r.text[:120]!r}")
    _schema(d, schema.ERROR, f"{what} error body")


@case("api.errors.400")
def errors_400(ctx):
    """Invalid requests return 400 with an OpenAI error body (never 5xx)."""
    import httpx

    m = ctx.served_name
    # max_tokens 16 wherever it is not the invalid field: a server that wrongly accepts a request
    # answers quickly, and the case reports that request instead of timing out.
    bad = {
        "invalid_json": (None, b"{not json"),
        "missing_messages": ({"model": m, "max_tokens": 16}, None),
        "empty_messages": ({"model": m, "messages": [], "max_tokens": 16}, None),
        "bad_role": ({"model": m, "messages": [{"role": "wizard", "content": "x"}], "max_tokens": 16}, None),
        "negative_max_tokens": ({"model": m, "messages": Q, "max_tokens": -1}, None),
        "temperature_out_of_range": ({"model": m, "messages": Q, "temperature": -0.5, "max_tokens": 16}, None),
        "top_p_out_of_range": ({"model": m, "messages": Q, "top_p": 1.5, "max_tokens": 16}, None),
        "top_logprobs_too_many": ({"model": m, "messages": Q, "logprobs": True, "top_logprobs": 10_000,
                                   "max_tokens": 16}, None),
        "stop_wrong_type": ({"model": m, "messages": Q, "stop": 7, "max_tokens": 16}, None),
    }
    statuses = {}
    for name, (body, raw) in bad.items():
        try:
            r = _post_raw(ctx, "/v1/chat/completions", body, raw)
        except httpx.TimeoutException:  # not rejected within the timeout: a FAIL of this item, not an ERROR
            statuses[name] = "timeout"
            continue
        statuses[name] = r.status_code
    ctx.rec.metric("statuses", statuses)
    wrong = {k: v for k, v in statuses.items() if v != 400}
    check(not wrong, f"expected 400: {wrong}")
    r = _post_raw(ctx, "/v1/chat/completions", None, b"{not json")
    _err_ok(r, 400, "invalid_json")


@case("api.errors.prompt_too_long")
def errors_prompt_too_long(ctx):
    """A prompt longer than max_model_len returns 400 (the serving contract's too-long rejection)."""
    n = int(ctx.model.get("model.max_model_len"))
    ids = ctx.client.tokenize("hello")
    tok = ids[0] if ids else 1
    r = ctx.client.post("/v1/completions", {"model": ctx.served_name, "prompt": [tok] * (n + 8), "max_tokens": 1},
                        timeout=600)
    _err_ok(r, 400, "prompt_too_long")


@case("api.errors.401")
def errors_401(ctx):
    """With an API key configured, a missing or wrong key returns 401."""
    if not ctx.client.api_key:
        raise Skip("no --api-key configured for this run")
    r = _post_raw(ctx, "/v1/chat/completions", {"model": ctx.served_name, "messages": Q, "max_tokens": 4}, auth=False)
    _err_ok(r, 401, "missing key")
    r = ctx.client.post("/v1/chat/completions", {"model": ctx.served_name, "messages": Q, "max_tokens": 4},
                        headers={"Authorization": "Bearer wrong-key", "x-api-key": "wrong-key"})
    _status(r, 401, "wrong key")


@case("api.errors.413")
def errors_413(ctx):
    """A request body above the server limit returns 413 (not 5xx, no crash)."""
    size = int(ctx.options.get("api.body_limit_probe_bytes", 64 << 20))
    blob = b'{"model": "x", "messages": [{"role": "user", "content": "' + b"a" * size + b'"}]}'
    try:
        r = _post_raw(ctx, "/v1/chat/completions", None, blob)
        code = r.status_code
    except Exception as exc:  # noqa: BLE001 - server may close the socket early, which is acceptable
        code = f"closed:{type(exc).__name__}"
    ctx.rec.metric("status", code)
    check(code in (413, "closed:RemoteProtocolError", "closed:WriteError", "closed:ReadError"),
          f"oversized body -> {code}")
    h = ctx.client.get("/health")
    check(h.status_code == 200, f"/health {h.status_code} after oversized body")


BOUNDS_IDS = 4_000_000        # stop_token_ids of 7 bytes each: a 28 MB body, over a 16 MiB line between two processes
BOUNDS_BODY = 32 << 20        # the largest body a server takes; it may be less, and its 413 names it


def _bounds_fields(ctx) -> list[tuple[str, str, dict]]:
    """(name, path, fields) of requests at or past the edge of one field: each is a client's mistake or an extreme that
    the API allows, so each must be refused with a 4xx or answered."""
    small = ctx.quick
    ids = lambda n: [100_000 + i % 20_000 for i in range(min(n, 5000) if small else n)]  # noqa: E731 - inside every served vocabulary
    many = 1000 if small else 100_000
    deep: dict = {"type": "string"}
    for _ in range(40):
        deep = {"type": "object", "properties": {"a": deep}, "required": ["a"]}
    comp, chat = "/v1/completions", "/v1/chat/completions"
    c = {
        "stop_token_ids outside the vocabulary": {"stop_token_ids": [200_000]},
        "stop_token_ids 2^32-1": {"stop_token_ids": [2**32 - 1]},
        "stop_token_ids 2^32": {"stop_token_ids": [2**32]},
        "stop_token_ids -1": {"stop_token_ids": [-1]},
        "stop_token_ids 1.5": {"stop_token_ids": [1.5]},
        "stop_token_ids distinct, half of them outside the vocabulary": {"stop_token_ids": list(range(1000, 1000 + (5000 if small else 2_000_000)))},
        "stop_token_ids by the million": {"stop_token_ids": ids(BOUNDS_IDS)},
        "stop_token_ids up to the body limit": {"stop_token_ids": ids((BOUNDS_BODY - 400) // 7)},
        "cache_salt of 5,000 bytes": {"cache_salt": "s" * 5000},
        "cache_salt of 5 MB": {"cache_salt": "s" * (5000 if small else 5_000_000)},
        "cache_salt with a NUL and an emoji": {"cache_salt": "\0\U0001f600"},
        "stop string of 1 MB": {"stop": ["x" * (10 * many)]},
        "stop strings by the hundred thousand": {"stop": [f"stop{i}" for i in range(many)]},
        "logit_bias on many ids": {"logit_bias": {str(1000 + i): 1.0 for i in range(many)}},
        "logit_bias outside the vocabulary": {"logit_bias": {"200000": 5.0}},
        "logit_bias id 2^32-1": {"logit_bias": {str(2**32 - 1): 5.0}},
        "logit_bias 1e30": {"logit_bias": {"1000": 1e30}},
        "prompt id outside the vocabulary": {"prompt": [1000, 200_000]},
        "prompt id 2^32-1": {"prompt": [1000, 2**32 - 1]},
        "prompt without ids": {"prompt": []},
        "max_tokens 2^31": {"max_tokens": 2**31, "stop": ["5"]},
        "max_tokens 2^63": {"max_tokens": 2**63, "stop": ["5"]},
        "max_tokens 1.5": {"max_tokens": 1.5},
        "max_tokens 0": {"max_tokens": 0},
        "min_tokens 2^32-1": {"min_tokens": 2**32 - 1},
        "min_tokens -1": {"min_tokens": -1},
        "top_k 2^31-1": {"temperature": 1, "top_k": 2**31 - 1},
        "top_k -5": {"temperature": 1, "top_k": -5},
        "seed -1": {"temperature": 1, "seed": -1},
        "seed 2^63": {"temperature": 1, "seed": 2**63},
        "temperature 1e30": {"temperature": 1e30},
        "temperature 1e-45": {"temperature": 1e-45},
        "top_p 1e-45": {"temperature": 1, "top_p": 1e-45},
        "repetition_penalty 1e30": {"repetition_penalty": 1e30},
        "repetition_penalty 1e-30": {"repetition_penalty": 1e-30},
        "frequency_penalty 1e30": {"frequency_penalty": 1e30},
        "logprobs 2^31": {"logprobs": 2**31},
        "n 100,000": {"n": 100_000},
        "priority 2^40": {"priority": 2**40},
        "routed_dp_rank 99": {"routed_dp_rank": 99},
        "rid of 1 MB": {"rid": "r" * (10 * many)},
        "rid empty": {"rid": ""},
        "regex of nested repeats": {"regex": "((a{1,999}){1,999}){1,999}"},
    }
    h = {
        "messages empty": {"messages": []},
        "message content empty": {"messages": [{"role": "user", "content": ""}]},
        "json_schema 40 levels deep": {"response_format": {"type": "json_schema", "json_schema": {"name": "d", "schema": deep}}},
    }
    return [(k, comp, v) for k, v in c.items()] + [(k, chat, v) for k, v in h.items()]


def _bounds_alive(ctx) -> str | None:
    """Why the server no longer serves, or None: /health, 16 ordinary requests at once (some on every GPU), /health."""
    def health():
        r = ctx.client.get("/health")
        return None if r.status_code == 200 else f"/health {r.status_code}: {r.text[:160]}"

    def one(i: int):
        r = ctx.client.post("/v1/completions", {"model": ctx.served_name, "prompt": f"The capital of France is ({i})",
                                                "max_tokens": 8, "temperature": 0}, timeout=60)
        return None if r.status_code == 200 else f"an ordinary request: HTTP {r.status_code}: {r.text[:160]}"
    try:
        with cf.ThreadPoolExecutor(16) as ex:
            return health() or next((x for x in ex.map(one, range(16)) if x), None) or health()
    except Exception as exc:  # noqa: BLE001 - it does not answer: that is the finding
        return f"{type(exc).__name__}: {str(exc)[:160]}"


def _bounds_run(ctx, requests, timeout: float) -> None:
    """Send the requests one at a time; each must end in a 2xx or a 4xx, and the server must still serve after it."""
    rows, wrong = [], []

    def send(path, body):
        try:
            raw = json.dumps(body, separators=(",", ":")).encode()
            r = ctx.client.post(path, raw=raw, timeout=timeout)
            return r.status_code, r.text[:300]
        except Exception as exc:  # noqa: BLE001 - a dropped connection or a timeout is a failure of this request
            return type(exc).__name__, str(exc)[:300]

    try:
        for name, path, fields in requests:
            base = {"model": ctx.served_name, "max_tokens": 16, "temperature": 0}
            base.update({"prompt": "Count from 1 to 20:"} if path == "/v1/completions" else {"messages": COUNT})
            t0 = time.monotonic()
            got = [send(path, {**base, **fields})]
            limit = re.search(r"limit of (\d+) bytes", got[0][1]) if name.endswith("up to the body limit") and got[0][0] == 413 else None
            if limit:   # the served limit follows the context length: once more, just under it
                got.append(send(path, {**base, "stop_token_ids": fields["stop_token_ids"][: (int(limit[1]) - 400) // 7]}))
            if name == "rid empty":   # and one rid on two requests at once
                twice = {**base, "max_tokens": 64, "ignore_eos": True, "rid": "testkit-same-rid"}
                with cf.ThreadPoolExecutor(2) as ex:
                    got += list(ex.map(lambda _: send(path, twice), range(2)))
            row = {"request": name, "status": [g[0] for g in got], "seconds": round(time.monotonic() - t0, 2),
                   "reply": got[0][1], "after": _bounds_alive(ctx)}
            rows.append(row)
            if row["after"]:
                raise CheckFailed(f"{name} (HTTP {row['status']}): the server no longer serves: {row['after']}")
            if any(not isinstance(g[0], int) or not (200 <= g[0] < 300 or 400 <= g[0] < 500) for g in got):
                wrong.append(f"{name}: {row['status']} {row['reply'][:120]}")
    finally:
        ctx.rec.metrics.update(requests=len(rows), refused=sum(isinstance(x, int) and 400 <= x < 500 for r in rows for x in r["status"]),
                               slowest_s=max((r["seconds"] for r in rows), default=0))
        ctx.artifact(f"{ctx.rec.case_id}.requests.jsonl", rows)
    check(not wrong, f"{len(wrong)} requests neither answered nor refused with a 4xx: " + "; ".join(wrong[:4]))


@case("api.bounds.fields")
def bounds_fields(ctx):
    """One request with a field at or past its limit is refused (4xx) or answered, and never ends the service."""
    _bounds_run(ctx, _bounds_fields(ctx), 180)


@case("api.bounds.images", requires=("model.vision",))
def bounds_images(ctx):
    """As many images of the largest size as a request may hold (api.bounds_images: counts; api.bounds_image_size),
    and images that cannot be read: refused or answered, and the server still serves."""
    import base64

    from testkit.suites.common import _synthetic_png

    def msg(urls):
        return {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}} for u in urls]
                              + [{"type": "text", "text": "Describe the colours."}]}]}
    b64 = lambda raw: "data:image/png;base64," + base64.b64encode(raw).decode()  # noqa: E731
    w, h = (64, 64) if ctx.quick else ctx.model.get("api.bounds_image_size", [2800, 2240])
    counts = ctx.model.get("api.bounds_images", [1, 2])
    pool = [b64(_synthetic_png(w, h, i * 5)) for i in range(max(counts))]
    good = bytearray(_synthetic_png(64, 64, 1))
    huge = bytes(good[:16]) + (60_000).to_bytes(4, "big") * 2 + bytes(good[24:])
    rows = [("image data that is not base64", msg(["data:image/png;base64,\u00ff***"])),
            ("image bytes that are no image", msg([b64(bytes([255, 254, 0, 200]) * 64)])),
            ("image cut in half", msg([b64(bytes(good[: len(good) // 2]))])),
            ("image header of 60,000 x 60,000", msg([b64(huge)])),
            ("image of 1 x 1", msg([b64(_synthetic_png(1, 1, 3))])),
            ("image of 4,000 x 1", msg([b64(_synthetic_png(4000, 1, 3))]))]
    rows += [(f"{n} images of {w} x {h}", msg(pool[:n])) for n in counts]
    _bounds_run(ctx, [(name, "/v1/chat/completions", f) for name, f in rows], 300)


def _capacity(ctx) -> int | None:
    from testkit.suites.common import server_capacity

    return server_capacity(ctx)


@case("api.errors.overload")
def errors_overload(ctx):
    """Past queue capacity the server answers 503 (or 429); never other 5xx; healthy after."""
    from testkit.bench import loadgen

    cap = _capacity(ctx)
    n = 2 * cap if cap else ctx.n(int(ctx.hw.get("load.overload_concurrency", 4096)), 512)
    ctx.rec.metric("capacity", cap)
    ctx.rec.metric("concurrency", n)
    body = {"model": ctx.served_name, "messages": Q, "max_tokens": 64, "ignore_eos": True, "temperature": 0}
    spec = loadgen.LoadSpec(ctx.client.base_url, [{"path": "/v1/chat/completions", "body": body}], concurrency=n,
                            procs=int(ctx.hw.get("load.client_procs", 8)), out_dir=str(ctx.art_dir / "overload"),
                            api_key=ctx.client.api_key, total=n, timeout=900)
    res = loadgen.run(spec)
    codes: dict = {}
    for r in res["records"]:
        k = r["status"] if r["status"] else f"exc:{(r['err'] or '')[:24]}"
        codes[k] = codes.get(k, 0) + 1
    ctx.rec.metric("codes", {str(k): v for k, v in codes.items()})
    bad = {k: v for k, v in codes.items() if k not in (200, 503, 429)}
    check(not bad, f"unexpected outcomes under overload: {bad}")
    rejected = codes.get(503, 0) + codes.get(429, 0)
    ctx.rec.metric("rejected", rejected)
    if cap:
        check(rejected > 0, f"no 503/429 at 2x the advertised capacity ({n} concurrent)")
    elif rejected == 0:
        ctx.rec.note(f"no request was rejected at concurrency {n}; raise load.overload_concurrency")
    h = ctx.client.get("/health_generate")
    check(h.status_code == 200, f"/health_generate {h.status_code} after overload")


@case("api.errors.unknown_model")
def errors_unknown_model(ctx):
    """An unknown model name is rejected with 404 or 400."""
    r = _post_raw(ctx, "/v1/chat/completions", {"model": "no-such-model-xyz", "messages": Q, "max_tokens": 4})
    _err_ok(r, (400, 404), "unknown model")


# ---------------------------------------------------------------------------
# tool calls (shapes after SGLang test_openai_function_calling.py)


def _p(ctx, key: str, default: str) -> str:
    """Probe prompt for a case; a profile may override it ([api.prompts]) for engines whose
    output is a fixed function of the prompt (an echo mock), so the same protocol path is hit."""
    return ctx.model.get(f"api.prompts.{key}") or default


def _tool_msgs(text):
    return [{"role": "user", "content": text}]


def _valid_call(call, tools) -> str | None:
    names = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    fn = call.get("function") or {}
    if fn.get("name") not in names:
        return f"unknown function {fn.get('name')!r}"
    try:
        args = json.loads(fn.get("arguments") or "")
    except ValueError:
        return f"arguments not JSON: {fn.get('arguments')!r:.80}"
    if not isinstance(args, dict):
        return "arguments not an object"
    params = names[fn["name"]]
    missing = [k for k in params.get("required", []) if k not in args]
    if missing:
        return f"missing required {missing}"
    extra = sorted(set(args) - set(params.get("properties", {})))
    if params.get("additionalProperties") is False and extra:
        return f"additional properties {extra}"
    for k, spec in params.get("properties", {}).items():
        if k in args and "enum" in spec and args[k] not in spec["enum"]:
            return f"{k}={args[k]!r} not in enum"
    if not call.get("id"):
        return "tool call has no id"
    return None


# Constrained-output rate cases: 150 requests at 16-way concurrency,
# T=0.7, seeds 0..149; the rate gate is unchanged, a constrained output that ends normally yet is
# invalid is a grammar violation (none allowed), and the rate must not be significantly lower than
# the reference engine's (one-sided Fisher exact test).
CONSTRAINED_N = (150, 4)
CONSTRAINED_CONCURRENCY = 16


def _constrained_n(ctx) -> int:
    """CONSTRAINED_N, or more requests with --set api.constrained_n=N (seeds 0..N-1; never fewer: a
    violation that one request in a thousand shows needs them)."""
    n = ctx.n(*CONSTRAINED_N)
    more = ctx.options.get("api.constrained_n")
    if more and not ctx.quick:
        if int(more) < n:
            raise InfraError(f"api.constrained_n {more} is below the case's {n}")
        n = int(more)
    return n


def _concurrent_chats(ctx, bodies: list[dict]) -> list[dict]:
    """POST every chat body with CONSTRAINED_CONCURRENCY requests in flight (threads of this
    process: no load-generator processes for a functional case); one outcome per body, in order."""
    def one(body):
        t0 = time.monotonic()
        try:
            r = ctx.client.post("/v1/chat/completions", body)
        except Exception as exc:  # noqa: BLE001 - a transport error is this request's outcome
            return {"ok": False, "status": None, "err": f"{type(exc).__name__}: {exc}",
                    "latency_s": time.monotonic() - t0}
        if r.status_code != 200:
            return {"ok": False, "status": r.status_code, "err": r.text[:200], "latency_s": time.monotonic() - t0}
        d = r.json()
        ch = (d.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        return {"ok": True, "finish": ch.get("finish_reason"), "content": msg.get("content") or "",
                "latency_s": time.monotonic() - t0, "completion_tokens": (d.get("usage") or {}).get("completion_tokens"),
                "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
                "tool_calls": msg.get("tool_calls") or []}

    with cf.ThreadPoolExecutor(max_workers=CONSTRAINED_CONCURRENCY) as ex:
        return list(ex.map(one, bodies))


def _keep_sample(samples: list, i: int, kind: str, err, rec: dict) -> None:
    """Raw evidence of a failed constrained request (first 30 per case, written as an artifact)."""
    if len(samples) < 30:
        samples.append({"i": i, "class": kind, "reason": err, "finish": rec.get("finish"),
                        "status": rec.get("status"), "content": (rec.get("content") or "")[:2000],
                        "reasoning_tail": (rec.get("reasoning") or "")[-800:],
                        "tool_calls": rec.get("tool_calls") or [], "error": rec.get("err")})


def fisher_lower(k1: int, n1: int, k2: int, n2: int) -> float:
    """One-sided Fisher exact p-value that sample 1's success rate is lower than sample 2's:
    P(X <= k1) for X hypergeometric with the margins fixed (same as scipy's alternative='less')."""
    from math import comb

    k, total = k1 + k2, n1 + n2
    return min(1.0, sum(comb(n1, x) * comb(n2, k - x) for x in range(max(0, k - n2), k1 + 1)) / comb(total, k))


def _constrained_verdict(ctx, rate_gate: str, n: int, ok: int, violations: list, truncated: list, other: list,
                         schema_fail: list | None = None, *, rate_gated: bool = True, report_only: str = "",
                         no_call: list | None = None):
    """Metrics and gates shared by the constrained-output rate cases.

    ``rate_gated=False``: the absolute rate is reported, not gated (non-strict forced tools, where
    the server does not promise schema-valid arguments); violations
    and the comparison with the reference still gate. ``report_only``: no gate at all (a known
    gap of the system under test, with the reason)."""
    rate = ok / n
    schema_fail = schema_fail or []
    no_call = no_call or []
    ctx.rec.metric("valid_rate", rate)
    ctx.rec.metric("valid", f"{ok}/{n}")
    ctx.rec.metric("grammar_violations", len(violations))
    ctx.rec.metric("schema_noncompliant", len(schema_fail))
    ctx.rec.metric("length_truncated", len(truncated))
    ctx.rec.metric("other_failures", len(other))
    ctx.rec.metric("failures", {"grammar_violation": violations[:5], "schema": schema_fail[:5],
                                "no_call": no_call[:5], "length": truncated[:5], "other": other[:5]})
    if no_call:
        # Strict forced tools: a reply that ended without any call (EOS while thinking, which both
        # reference engines allow) is listed apart from grammar violations until it is decided
        # whether forced tool choice bars it; it still counts against the valid rate.
        ctx.rec.metric("no_call", len(no_call))
    ctx.emit_baseline("valid", rate, n=n, keep_on_fail=True)
    if report_only and ctx.mode not in ("baseline", "prewarm"):
        ctx.rec.metric("known_gap", report_only)
        return
    if rate_gated:
        ctx.rec.gate(rate_gate, rate, metric="valid_rate")
    else:
        ctx.rec.metric("valid_rate_gate", "report only (non-strict: arguments are not promised)")
    ctx.rec.gate("grammar_violations_max", len(violations), metric="grammar_violations")
    if ctx.mode in ("baseline", "prewarm"):
        return
    ref = ctx.baselines.find(ctx.rec.case_id, "valid")
    if ref is None:
        if ctx.model.get("api.reference_compare"):
            raise InfraError(f"no reference baseline {ctx.rec.case_id}/valid")
        ctx.rec.note("no reference baseline: rate not compared with a reference")
        return
    k_ref = round(ref["mean"] * ref["n"])
    ctx.rec.baseline_ref = ref["provenance"]["engine"]
    ctx.rec.metric("reference_valid", f"{k_ref}/{ref['n']}")
    if ref.get("reference_verdict", "PASS") != "PASS":
        # The reference fails this case itself: no comparison, the absolute gates decide.
        ctx.rec.metric("reference", "non-compliant; judged by absolute gates")
        return
    p = fisher_lower(ok, n, k_ref, ref["n"])
    ctx.rec.metric("fisher_p_lower", round(p, 6))
    ctx.rec.gate("reference_rate_pvalue_min", p, metric="fisher_p_lower")


_JSON_TYPES = {"string": (str,), "integer": (int,), "number": (int, float), "boolean": (bool,),
               "object": (dict,), "array": (list,), "null": (type(None),)}


def _call_kind(call, tools, strict: bool) -> tuple[str | None, str | None]:
    """(None, None) for a valid call, else ("violation" | "schema", reason).

    Always a violation: unknown function, arguments that are not a JSON object, a given argument
    of the wrong type, no call id (format and types are constrained even without strict). Missing
    required arguments, enum values and extra properties are schema non-compliance, a violation
    only for a strict tool (whose arguments the server promises)."""
    names = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    fn = call.get("function") or {}
    if fn.get("name") not in names:
        return "violation", f"unknown function {fn.get('name')!r}"
    try:
        args = json.loads(fn.get("arguments") or "")
    except ValueError:
        return "violation", f"arguments not JSON: {fn.get('arguments')!r:.80}"
    if not isinstance(args, dict):
        return "violation", "arguments not an object"
    if not call.get("id"):
        return "violation", "tool call has no id"
    params = names[fn["name"]]
    props = params.get("properties", {})
    for k, v in args.items():
        want = _JSON_TYPES.get((props.get(k) or {}).get("type"))
        if want and (not isinstance(v, want) or (isinstance(v, bool) and bool not in want)):
            return "violation", f"{k}={v!r} is not {props[k]['type']}"
    kind = "violation" if strict else "schema"
    missing = [k for k in params.get("required", []) if k not in args]
    if missing:
        return kind, f"missing required {missing}"
    for k, spec in props.items():
        if k in args and "enum" in spec and args[k] not in spec["enum"]:
            return kind, f"{k}={args[k]!r} not in enum"
    extra = sorted(set(args) - set(props))
    if params.get("additionalProperties") is False and extra:
        return kind, f"additional properties {extra}"
    return None, None


def _outcome_stats(ctx, outcomes: list) -> None:
    """Per-request outcomes of a forced-tools case: rates, token and latency distribution, and
    the full list as an artifact (index i = seed i)."""
    n = len(outcomes) or 1

    def dist(key):
        v = sorted(o[key] for o in outcomes if isinstance(o.get(key), (int, float)))
        return {"mean": round(sum(v) / len(v), 3), "p99": v[min(len(v) - 1, int(0.99 * len(v)))]} if v else {}
    ctx.rec.metric("no_call_rate", round(sum(o["class"] == "no_call" for o in outcomes) / n, 4))
    ctx.rec.metric("length_rate", round(sum(o["finish"] == "length" for o in outcomes) / n, 4))
    ctx.rec.metric("completion_tokens", dist("completion_tokens"))
    ctx.rec.metric("latency_s", {k: round(v, 3) for k, v in dist("latency_s").items()})
    ctx.artifact(f"{ctx.rec.case_id}.requests.json", outcomes)


def _tool_rate_concurrent(ctx, n, body_kw, *, rate_gate, want_name=None, strict=False):
    """Forced tool_choice at the constrained-output sample size; classifies every failure.
    Option api.forced_ignore_eos=1 adds ignore_eos to every request (a probe: EOS barred while
    thinking, the grammar still ends the reply after the call)."""
    tools = body_kw["tools"]
    extra = {"ignore_eos": True} if str(ctx.options.get("api.forced_ignore_eos", "")) in ("1", "true") else {}
    if extra:
        ctx.rec.metric("ignore_eos", True)
    bodies = [ctx.client.chat_body(_tool_msgs(body_kw["prompt"]), tools=tools, max_tokens=_mt(ctx, 512),
                                   tool_choice=body_kw.get("tool_choice"), temperature=0.7, seed=i,
                                   **extra, **_no_think(ctx)) for i in range(n)]
    ok, viol, schema_fail, trunc, other, samples, outcomes, no_call = 0, [], [], [], [], [], [], []
    for i, rec in enumerate(_concurrent_chats(ctx, bodies)):
        outcomes.append({"i": i, "finish": rec.get("finish"), "completion_tokens": rec.get("completion_tokens"),
                         "latency_s": round(rec.get("latency_s") or 0.0, 3), "class": "ok"})
        if not rec.get("ok"):
            other.append(f"HTTP {rec.get('status')}: {str(rec.get('err'))[:80]}")
            _keep_sample(samples, i, "other", other[-1], rec)
            outcomes[-1]["class"] = "other"
            continue
        calls = rec.get("tool_calls") or []
        kind, err = None, None
        if not calls:
            kind, err = "violation", "no tool_calls"
        elif rec.get("finish") != "tool_calls":
            kind, err = "violation", f"finish_reason {rec.get('finish')} with tool calls"
        else:
            for c in calls:
                k2, e2 = _call_kind(c, tools, strict)
                if k2 == "violation":
                    kind, err = k2, e2
                    break
                if k2 and kind is None:
                    kind, err = k2, e2
            if kind != "violation" and want_name and any(c["function"]["name"] != want_name for c in calls):
                kind, err = "violation", "named tool_choice not honoured"
        if kind is None:
            ok += 1
            continue
        if rec.get("finish") == "length":
            trunc.append(err)
            kind = "length"
        elif strict and err == "no tool_calls":
            no_call.append(err)
        elif kind == "violation":
            viol.append(err)
        else:
            schema_fail.append(err)
        outcomes[-1]["class"] = "no_call" if err == "no tool_calls" and kind != "length" else kind
        _keep_sample(samples, i, kind, err, rec)
    if samples:
        ctx.artifact(f"{ctx.rec.case_id}.failures.json", samples)
    _outcome_stats(ctx, outcomes)
    gap = ""
    if strict and ctx.model.get("api.strict_tools") == "known_gap":
        gap = "strict tools not implemented yet: report only"
    _constrained_verdict(ctx, rate_gate, n, ok, viol, trunc, other, schema_fail, rate_gated=strict, report_only=gap,
                         no_call=no_call)


def _tool_rate(ctx, n, body_kw, *, want_name=None, want_parallel=False):
    ok = 0
    reasons = []
    tools = body_kw["tools"]
    for i in range(n):
        d = ctx.client.chat(_tool_msgs(body_kw["prompt"]), tools=tools, max_tokens=_mt(ctx, 512),
                            tool_choice=body_kw.get("tool_choice"), temperature=body_kw.get("temperature", 0),
                            seed=i, **_no_think(ctx))
        _schema(d, schema.CHAT_COMPLETION, "chat.completion")
        ch = d["choices"][0]
        calls = ch["message"].get("tool_calls") or []
        err = None
        if not calls:
            err = "no tool_calls"
        elif ch["finish_reason"] != "tool_calls":
            err = f"finish_reason {ch['finish_reason']} with tool calls"
        else:
            for c in calls:
                err = _valid_call(c, tools)
                if err:
                    break
            if not err and want_name and any(c["function"]["name"] != want_name for c in calls):
                err = "named tool_choice not honoured"
            if not err and want_parallel and len(calls) < 2:
                err = f"{len(calls)} calls, expected parallel"
        if err:
            reasons.append(err)
        else:
            ok += 1
    return ok / n, reasons


@case("api.tools.auto", requires=("tools",))
def tools_auto(ctx):
    """tool_choice=auto on a prompt that needs the tool: valid call rate >= gate."""
    n = ctx.n(20, 4)
    rate, reasons = _tool_rate(ctx, n, {"tools": [WEATHER_TOOL], "tool_choice": "auto",
                                        "prompt": _p(ctx, "tools_auto", "What is the weather like in Paris today? Use celsius.")})
    ctx.rec.metric("valid_rate", rate)
    ctx.rec.metric("failures", reasons[:5])
    ctx.rec.gate("tool_call_valid_rate_min", rate, metric="valid_rate")


def _interim_forced(ctx, choice) -> bool:
    """Profile switch ([api].tools_forced_choice = "interim_400"): the server rejects forced
    tool_choice with a well-formed 400 (a build without a grammar compiler, or a transition
    agreement). Returns True when the case was judged that way. `testkit profiles-check --release`
    fails while a product profile has it on."""
    if ctx.model.get("api.tools_forced_choice") != "interim_400":
        return False
    r = ctx.client.post("/v1/chat/completions", ctx.client.chat_body(
        _tool_msgs("Weather in Paris?"), tools=[WEATHER_TOOL, TIME_TOOL], tool_choice=choice, max_tokens=64,
        temperature=0, **_no_think(ctx)))
    _err_ok(r, 400, "forced tool_choice (interim)")
    ctx.rec.metric("interim", "forced tool_choice rejected with 400 as agreed; real forced calls not tested")
    return True


@case("api.tools.required", requires=("tools",))
def tools_required(ctx):
    """tool_choice=required, tools without strict: no format violation; argument schema compliance
    not significantly below the reference (absolute rate reported)."""
    if _interim_forced(ctx, "required"):
        return
    _tool_rate_concurrent(ctx, _constrained_n(ctx), {
        "tools": [WEATHER_TOOL, TIME_TOOL], "tool_choice": "required",
        "prompt": _p(ctx, "tools_required", "I am travelling to Tokyo tomorrow.")},
        rate_gate="tool_call_forced_valid_rate_min")


@case("api.tools.named", requires=("tools",))
def tools_named(ctx):
    """tool_choice={"type":"function",...}, tools without strict: the named function, no format
    violation; argument schema compliance not significantly below the reference."""
    choice = {"type": "function", "function": {"name": "get_local_time"}}
    if _interim_forced(ctx, choice):
        return
    _tool_rate_concurrent(ctx, _constrained_n(ctx), {
        "tools": [WEATHER_TOOL, TIME_TOOL], "tool_choice": choice,
        "prompt": _p(ctx, "tools_named", "Tell me about Berlin.")},
        rate_gate="tool_call_forced_valid_rate_min", want_name="get_local_time")


@case("api.tools.required_strict", requires=("tools",))
def tools_required_strict(ctx):
    """tool_choice=required with strict tools: arguments follow the schema every time (a schema
    miss is a grammar violation), valid rate >= gate, not below the reference."""
    if _interim_forced(ctx, "required"):
        return
    _tool_rate_concurrent(ctx, _constrained_n(ctx), {
        "tools": [_strict(WEATHER_TOOL), _strict(TIME_TOOL)], "tool_choice": "required",
        "prompt": _p(ctx, "tools_required", "I am travelling to Tokyo tomorrow.")},
        rate_gate="tool_call_forced_valid_rate_min", strict=True)


@case("api.tools.named_strict", requires=("tools",))
def tools_named_strict(ctx):
    """Named tool_choice with strict tools: as required_strict, and the named function."""
    choice = {"type": "function", "function": {"name": "get_local_time"}}
    if _interim_forced(ctx, choice):
        return
    _tool_rate_concurrent(ctx, _constrained_n(ctx), {
        "tools": [_strict(WEATHER_TOOL), _strict(TIME_TOOL)], "tool_choice": choice,
        "prompt": _p(ctx, "tools_named", "Tell me about Berlin.")},
        rate_gate="tool_call_forced_valid_rate_min", want_name="get_local_time", strict=True)


@case("api.tools.parallel", requires=("parallel_tools",))
def tools_parallel(ctx):
    """Two independent lookups in one turn produce >= 2 valid calls at the gated rate."""
    n = ctx.n(20, 4)
    rate, reasons = _tool_rate(ctx, n, {"tools": [WEATHER_TOOL], "tool_choice": "auto",
                                        "prompt": _p(ctx, "tools_parallel", "What is the weather in Paris and in Tokyo right now? "
                                                     "Use celsius. Call the tool once per city.")},
                               want_parallel=True)
    ctx.rec.metric("parallel_rate", rate)
    ctx.rec.metric("failures", reasons[:5])
    ctx.rec.gate("parallel_tool_rate_min", rate, metric="parallel_rate")


@case("api.tools.conflicts", requires=("tools",))
def tools_conflicts(ctx):
    """tool_choice conflict rules (as SGLang): forced + structured -> 400; unknown named tool -> 400;
    allowed_tools -> 400; auto + response_format -> the response format wins (no tool call)."""
    m = ctx.served_name
    rf = {"type": "json_schema", "json_schema": {"name": "person", "schema": PERSON_SCHEMA}}
    base = {"model": m, "messages": _tool_msgs("What is the weather like in Paris today?"),
            "tools": [WEATHER_TOOL, TIME_TOOL], "max_tokens": 128, "temperature": 0, **_no_think(ctx)}
    statuses = {}
    probes = {
        "required+response_format": {**base, "tool_choice": "required", "response_format": rf},
        "named+response_format": {**base, "tool_choice": {"type": "function", "function": {"name": "get_local_time"}},
                                  "response_format": rf},
        "named_unknown_tool": {**base, "tool_choice": {"type": "function", "function": {"name": "no_such_tool"}}},
        "allowed_tools": {**base, "tool_choice": {"type": "allowed_tools", "mode": "auto",
                                                  "tools": [{"type": "function", "function": {"name": "get_local_time"}}]}},
    }
    if ctx.has("structured:regex"):
        probes["required+regex"] = {**base, "tool_choice": "required", "regex": PHONE_REGEX}
    for name, body in probes.items():
        r = ctx.client.post("/v1/chat/completions", body)
        statuses[name] = r.status_code
        if r.status_code == 400:
            _err_ok(r, 400, name)
    ctx.rec.metric("statuses", statuses)
    wrong = {k: v for k, v in statuses.items() if v != 400}
    check(not wrong, f"expected 400: {wrong}")
    if ctx.has("structured:json_schema"):
        d = ctx.client.chat(base["messages"], tools=base["tools"], tool_choice="auto", response_format=rf,
                            max_tokens=_mt(ctx, 256), temperature=0, **_no_think(ctx))
        msg = d["choices"][0]["message"]
        check(not msg.get("tool_calls"), "auto + response_format: a tool call was produced")
        err = _check_person(msg.get("content") or "")
        check(err is None, f"auto + response_format: output does not follow the schema: {err}")


@case("api.tools.stream", requires=("tools",))
def tools_stream(ctx):
    """Streaming tool calls: deltas reassemble into a valid call; finish_reason=tool_calls."""
    body = ctx.client.chat_body(_tool_msgs(_p(ctx, "tools_auto", "What is the weather like in Paris today? Use celsius.")),
                                tools=[WEATHER_TOOL], tool_choice="auto", max_tokens=_mt(ctx, 512), temperature=0,
                                stream=True, **_no_think(ctx))
    s = ctx.client.stream("/v1/chat/completions", body)
    check(s.status == 200 and s.done and s.error is None, f"HTTP {s.status} done={s.done} err={s.error}")
    calls: dict = {}
    finish = None
    for c in s.data_json():
        for ch in c.get("choices") or []:
            for tc in (ch.get("delta") or {}).get("tool_calls") or []:
                slot = calls.setdefault(tc["index"], {"id": None, "type": "function",
                                                      "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                slot["function"]["name"] += fn.get("name") or ""
                slot["function"]["arguments"] += fn.get("arguments") or ""
            finish = ch.get("finish_reason") or finish
    check(calls, "no tool_call deltas")
    for c in calls.values():
        err = _valid_call(c, [WEATHER_TOOL])
        check(err is None, f"reassembled call invalid: {err}")
    check(finish == "tool_calls", f"finish_reason {finish}")


@case("api.tools.roundtrip", requires=("tools",))
def tools_roundtrip(ctx):
    """A tool result message is accepted and answered with content."""
    msgs = [{"role": "user", "content": "What is the weather like in Paris today? Use celsius."},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": "get_current_weather", "arguments": json.dumps({"city": "Paris", "unit": "celsius"})}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": json.dumps({"temperature": 18, "sky": "clear"})}]
    d = ctx.client.chat(msgs, tools=[WEATHER_TOOL], max_tokens=_mt(ctx, 128), temperature=0, **_no_think(ctx))
    _schema(d, schema.CHAT_COMPLETION, "chat.completion")


# ---------------------------------------------------------------------------
# reasoning split (after SGLang test/registered/reasoning)


@case("api.reasoning.split", requires=("reasoning",))
def reasoning_split(ctx):
    """Thinking on: reasoning_content separated from content; no think tags leak into content."""
    kw = _thinking_kwargs(ctx, True)
    d = ctx.client.chat([{"role": "user", "content": _p(ctx, "reasoning", "What is 17 * 23? Answer briefly.")}], max_tokens=2048,
                        temperature=0, chat_template_kwargs=kw or None)
    msg = d["choices"][0]["message"]
    rc = msg.get("reasoning_content") or msg.get("reasoning")
    check(isinstance(rc, str) and rc.strip(), "thinking on but reasoning_content is empty")
    content = msg.get("content") or ""
    check(not THINK_TAG.search(content), f"think tags leaked into content: {content[:80]!r}")


@case("api.reasoning.toggle_off", requires=("reasoning",))
def reasoning_off(ctx):
    """Thinking off: no reasoning_content."""
    kw = _thinking_kwargs(ctx, False)
    if not kw:
        raise Skip("profile has no reasoning toggle")
    d = ctx.client.chat([{"role": "user", "content": _p(ctx, "reasoning", "What is 17 * 23? Answer briefly.")}], max_tokens=256,
                        temperature=0, chat_template_kwargs=kw)
    msg = d["choices"][0]["message"]
    check(not (msg.get("reasoning_content") or msg.get("reasoning") or "").strip(),
          "thinking off but reasoning_content present")
    check(bool((msg.get("content") or "").strip()), "thinking off and content empty")


@case("api.reasoning.stream", requires=("reasoning",))
def reasoning_stream(ctx):
    """Streaming with thinking on: reasoning_content deltas precede content deltas."""
    kw = _thinking_kwargs(ctx, True)
    body = ctx.client.chat_body([{"role": "user", "content": _p(ctx, "reasoning", "What is 17 * 23? Answer briefly.")}], max_tokens=2048,
                                temperature=0, stream=True, chat_template_kwargs=kw or None)
    s = ctx.client.stream("/v1/chat/completions", body)
    check(s.status == 200 and s.done, f"HTTP {s.status} done={s.done}")
    kinds = []
    for c in s.data_json():
        for ch in c.get("choices") or []:
            dl = ch.get("delta") or {}
            if dl.get("reasoning_content") or dl.get("reasoning"):
                kinds.append("r")
            if dl.get("content"):
                kinds.append("c")
    check("r" in kinds, "no reasoning_content deltas")
    if "c" in kinds:
        first_c = kinds.index("c")
        check("r" not in kinds[first_c:], "reasoning_content after content started")


# ---------------------------------------------------------------------------
# structured outputs (after SGLang test/registered/constrained_decoding)


def _structured(ctx, make_kw, validate):
    """Constrained-output rate case: n requests at 16-way concurrency, failures classified as
    grammar violations (ended normally, invalid), length truncations, or other errors."""
    n = _constrained_n(ctx)
    bodies = []
    for i in range(n):
        kw = make_kw(i)
        bodies.append(ctx.client.chat_body(kw.pop("messages"), **kw))
    ok, viol, trunc, other, samples = 0, [], [], [], []
    for i, rec in enumerate(_concurrent_chats(ctx, bodies)):
        if not rec.get("ok"):
            other.append(f"HTTP {rec.get('status')}: {str(rec.get('err'))[:80]}")
            _keep_sample(samples, i, "other", other[-1], rec)
            continue
        err = validate(rec["content"])
        if err is None:
            ok += 1
        elif rec.get("finish") == "length":
            trunc.append(err)
            _keep_sample(samples, i, "length", err, rec)
        else:
            viol.append(f"finish {rec.get('finish')}: {err}")
            _keep_sample(samples, i, "violation", viol[-1], rec)
    if samples:
        ctx.artifact(f"{ctx.rec.case_id}.failures.json", samples)
    _constrained_verdict(ctx, "structured_valid_rate_min", n, ok, viol, trunc, other)


def _check_person(text):
    try:
        v = json.loads(text)
    except ValueError:
        return f"not JSON: {text[:60]!r}"
    errs = schema.validate(v, {"name": str, "age": int, "city": str})
    if errs:
        return "; ".join(errs[:3])
    if set(v) - {"name", "age", "city"}:
        return "additionalProperties present"
    if not 0 <= v["age"] <= 150:
        return "age out of range"
    return None


@case("api.structured.json_schema", requires=("structured:json_schema",))
def structured_json_schema(ctx):
    """response_format json_schema: output validates against the schema at the gated rate."""
    rf = {"type": "json_schema", "json_schema": {"name": "person", "schema": PERSON_SCHEMA, "strict": True}}
    _structured(ctx, lambda i: dict(
        messages=[{"role": "user", "content": f"Invent a fictional person #{i}. Give name, age and city as JSON."}],
        response_format=rf, max_tokens=_mt(ctx, 256), temperature=0.7, seed=i, **_no_think(ctx)), _check_person)


@case("api.structured.json_object", requires=("structured:json_object",))
def structured_json_object(ctx):
    """response_format json_object: output is a JSON object at the gated rate."""
    def val(text):
        try:
            return None if isinstance(json.loads(text), dict) else "not an object"
        except ValueError:
            return f"not JSON: {text[:60]!r}"

    _structured(ctx, lambda i: dict(
        messages=[{"role": "user", "content": f"Describe a fruit #{i} as a JSON object."}],
        response_format={"type": "json_object"}, max_tokens=_mt(ctx, 256), temperature=0.7, seed=i, **_no_think(ctx)), val)


@case("api.structured.regex", requires=("structured:regex",))
def structured_regex(ctx):
    """regex constraint: output fully matches the pattern at the gated rate."""
    pat = re.compile(PHONE_REGEX)
    _structured(ctx, lambda i: dict(
        messages=[{"role": "user", "content": f"Give me a US phone number #{i}."}], regex=PHONE_REGEX,
        max_tokens=_mt(ctx, 32), temperature=0.7, seed=i, **_no_think(ctx)),
        lambda t: None if pat.fullmatch(t) else f"no match: {t[:40]!r}")


def _constraint(ctx, kind: str, path: str) -> dict:
    """The constraint in the spelling the endpoint takes: response_format on chat; on completions the
    ``json_schema`` string (vLLM: structured_outputs)."""
    if kind == "regex":
        return {"regex": PHONE_REGEX}
    if path.endswith("chat/completions"):
        return {"response_format": {"type": "json_schema", "json_schema": {"name": "person", "schema": PERSON_SCHEMA,
                                                                           "strict": True}}}
    if ctx.client.dialect == "vllm":
        return {"structured_outputs": {"json": PERSON_SCHEMA}}
    return {"json_schema": json.dumps(PERSON_SCHEMA)}


def _logprob_entries(choice: dict, chat: bool) -> list[tuple]:
    """(token, logprob, top logprobs) per output token of one choice or one stream chunk."""
    lp = choice.get("logprobs") or {}
    if chat:
        return [(e.get("token"), e.get("logprob"), [t.get("logprob") for t in e.get("top_logprobs") or []])
                for e in lp.get("content") or []]
    toks, vals, tops = lp.get("tokens") or [], lp.get("token_logprobs") or [], lp.get("top_logprobs") or []
    check(len(toks) == len(vals) == len(tops), f"logprobs arrays not aligned: {len(toks)}/{len(vals)}/{len(tops)}")
    return [(t, v, list((top or {}).values())) for t, v, top in zip(toks, vals, tops)]


def _constrained_logprobs_one(ctx, kind: str, path: str, stream: bool, k: int, seed: int) -> dict:
    """One constrained request with k logprobs. Returns what it answered; raises CheckFailed on an error
    status, a broken stream, a logprob that is not a finite number, or a finished text that breaks the constraint."""
    chat = path.endswith("chat/completions")
    want = (f"Invent a fictional person #{seed}. Give name, age and city as JSON." if kind == "json_schema"
            else f"Give me a US phone number #{seed}.")
    kw = dict(max_tokens=_mt(ctx, 256 if kind == "json_schema" else 32), temperature=0.7, seed=seed, **_constraint(ctx, kind, path))
    if stream:
        kw.update(stream=True, stream_options={"include_usage": True})
    if chat:
        body = ctx.client.chat_body([{"role": "user", "content": want}], logprobs=True, top_logprobs=k, **kw, **_no_think(ctx))
    else:
        body = ctx.client.completion_body(want + "\n", logprobs=k, **kw)
    if stream:
        r = ctx.client.stream(path, body)
        check(r.status == 200, f"HTTP {r.status}: {r.body[:200]!r}")
        check(r.error is None and r.done, f"the stream broke off ({r.error}) after {len(r.events)} events")
        docs = r.data_json()
        bad = next((d for d in docs if d.get("error")), None)
        check(bad is None, f"error event in the stream: {str(bad)[:200]}")
    else:
        r = ctx.client.post(path, body)
        check(r.status_code == 200, f"HTTP {r.status_code}: {r.text[:200]}")
        docs = [r.json()]
    text, finish, usage, ent = "", None, None, []
    for d in docs:
        usage = d.get("usage") or usage
        for ch in d.get("choices") or []:
            part = (ch.get("delta") or ch.get("message") or {}).get("content") if chat else ch.get("text")
            text += part or ""
            finish = ch.get("finish_reason") or finish
            ent += _logprob_entries(ch, chat)
    n = (usage or {}).get("completion_tokens")
    check(ent, "no logprobs in the answer")
    check(n is not None and len(ent) == n, f"{len(ent)} logprob entries != {n} tokens")
    for i, (tok, v, tops) in enumerate(ent):
        for x in (v, *tops):
            check(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x <= 1e-6,
                  f"[{i}] {tok!r}: logprob {x!r} is not a finite number <= 0")
        check(v > FORBIDDEN_LOGPROB, f"[{i}] the chosen token {tok!r} has a forbidden token's logprob {v}")
        # completions may list the chosen token beside the k best; tokens of the same text share one key
        check(1 <= len(tops) <= k + (not chat), f"[{i}] {len(tops)} top logprobs for k = {k}")
    if finish == "stop":
        err = _check_person(text) if kind == "json_schema" else (
            None if re.fullmatch(PHONE_REGEX, text) else f"no match: {text[:60]!r}")
        check(err is None, f"finished, but the output breaks the constraint: {err}")
    return {"finish": finish, "tokens": n, "tops_min": min(len(t) for _, _, t in ent),
            "forbidden_listed": sum(x <= FORBIDDEN_LOGPROB for _, _, t in ent for x in t)}


def _constrained_logprobs(ctx, kind: str):
    """The grid completions / chat x whole / stream x k, first one request at a time (the first failure names its
    combination), then all at once with several seeds beside unconstrained neighbours; the server is asked after each part."""
    cap = int(ctx.model.get("features.max_top_logprobs", 5))
    ks = sorted({min(k, cap) for k in CONSTRAINED_LOGPROBS_K})
    grid = [(p, s, k) for p in ("/v1/completions", "/v1/chat/completions") for s in (False, True) for k in ks]
    name = lambda p, s, k: f"{'chat' if 'chat' in p else 'completions'} {'stream' if s else 'whole'} logprobs {k}"  # noqa: E731

    def plain(seed: int):
        d = ctx.client.completion(f"The capital of France is ({seed})", max_tokens=16, temperature=0, logprobs=min(5, cap))
        return {"finish": d["choices"][0]["finish_reason"], "tokens": d["usage"]["completion_tokens"]}

    def alive(after: str):
        h = ctx.client.get("/health")
        check(h.status_code == 200, f"/health {h.status_code} after {after}: {h.text[:120]}")
        try:
            plain(0)
        except Exception as exc:  # noqa: BLE001 - the server does not answer any more: that is the finding
            raise CheckFailed(f"an ordinary request fails after {after}: {type(exc).__name__}: {str(exc)[:160]}")

    rows = []
    for p, s, k in grid:
        try:
            rows.append({"request": name(p, s, k), "seed": 0, **_constrained_logprobs_one(ctx, kind, p, s, k, 0)})
        except Exception as exc:  # noqa: BLE001 - a transport error is a failure of this combination
            why = str(exc) if isinstance(exc, CheckFailed) else f"{type(exc).__name__}: {str(exc)[:200]}"
            try:
                alive("it")
            except Exception as dead:  # noqa: BLE001
                why += f"; then {dead if isinstance(dead, CheckFailed) else type(dead).__name__}"
            raise CheckFailed(f"{kind}, {name(p, s, k)}: {why}")
        alive(f"{kind}, {name(p, s, k)}")
    jobs = []
    for seed in range(1, 1 + ctx.n(6, 2)):
        jobs += [(name(*g), seed, lambda g=g, seed=seed: _constrained_logprobs_one(ctx, kind, *g, seed)) for g in grid]
        jobs += [("unconstrained", seed * 10 + j, lambda x=seed * 10 + j: plain(x)) for j in range(4)]
    bad = []
    with cf.ThreadPoolExecutor(CONSTRAINED_CONCURRENCY) as ex:
        for (what, seed, _), f in zip(jobs, [ex.submit(j[2]) for j in jobs]):
            try:
                rows.append({"request": what, "seed": seed, **f.result()})
            except Exception as exc:  # noqa: BLE001
                bad.append(f"{what} (seed {seed}): {str(exc)[:200] or type(exc).__name__}")
    con = [r for r in rows if r["request"] != "unconstrained"]
    ctx.rec.metrics.update(requests=len(grid) + len(jobs), failed=len(bad), finished=sum(r["finish"] == "stop" for r in con),
                           cut_by_length=sum(r["finish"] == "length" for r in con),
                           forbidden_listed=sum(r["forbidden_listed"] for r in con))
    ctx.artifact(f"{ctx.rec.case_id}.requests.json", {"rows": rows, "failed": bad})
    try:
        alive("the concurrent part")
    except CheckFailed as exc:
        bad.append(str(exc))
    check(not bad, f"{len(bad)} of {len(jobs)} concurrent requests: " + "; ".join(bad[:3]))
    check(any(r["finish"] == "stop" for r in con), "no constrained request finished: the constraint was never seen to end")


@case("api.structured.logprobs.json_schema", requires=("structured:json_schema",))
def structured_logprobs_json_schema(ctx):
    """json_schema with logprobs 5 and 20, on completions and chat, whole and streamed, alone and under load.
    Where the grammar allows fewer tokens than asked for, the rest have no probability: the server must report
    finite numbers or leave them out, and must go on serving."""
    _constrained_logprobs(ctx, "json_schema")


@case("api.structured.logprobs.regex", requires=("structured:regex",))
def structured_logprobs_regex(ctx):
    """The same requests under a regex, most of whose positions allow one token or a few."""
    _constrained_logprobs(ctx, "regex")


# ---------------------------------------------------------------------------
# Anthropic /v1/messages


ANTH_Q = {"max_tokens": 64, "messages": [{"role": "user", "content": "Write one sentence about rivers."}]}


def _anth_thinking(ctx) -> dict:
    """The Anthropic request's thinking field, from the profile's api.anthropic_thinking ("disabled" or
    "enabled"; unset: no field, the template's default). These cases check the protocol, not reasoning,
    so a model that thinks by default can turn it off here (the answer then fits max_tokens)."""
    t = ctx.model.get("api.anthropic_thinking")
    if not t:
        return {}
    if t not in ("disabled", "enabled"):
        raise InfraError(f"api.anthropic_thinking must be disabled or enabled, not {t!r}")
    return {"thinking": {"type": t}}


@case("api.anthropic.messages", requires=("anthropic",))
def anthropic_messages(ctx):
    """POST /v1/messages (non-stream): Anthropic message schema."""
    body = {"model": ctx.served_name, **ANTH_Q, "max_tokens": _mt(ctx, ANTH_Q["max_tokens"]), "temperature": 0,
            **_anth_thinking(ctx)}
    r = ctx.client.post("/v1/messages", body, headers={"anthropic-version": "2023-06-01"})
    _status(r, 200, "/v1/messages")
    d = r.json()
    _schema(d, schema.ANTH_MESSAGE, "message")
    check(any(b["type"] == "text" and b.get("text") for b in d["content"]), "no text block")
    check(d["usage"]["output_tokens"] > 0, "output_tokens == 0")


@case("api.anthropic.stream", requires=("anthropic",))
def anthropic_stream(ctx):
    """POST /v1/messages stream: event order message_start .. message_stop, deltas carry text."""
    body = {"model": ctx.served_name, **ANTH_Q, "max_tokens": _mt(ctx, ANTH_Q["max_tokens"]), "temperature": 0,
            "stream": True, **_anth_thinking(ctx)}
    s = ctx.client.stream("/v1/messages", body, headers={"anthropic-version": "2023-06-01"})
    check(s.status == 200 and s.error is None, f"HTTP {s.status} err={s.error}")
    names = [e.event for e in s.events]
    check(names and names[0] == "message_start", f"first event {names[:1]}")
    check(names[-1] == "message_stop", f"last event {names[-1:]}; done={s.done}")
    check(all(n in schema.ANTH_EVENTS for n in names), f"unknown event types {set(names) - set(schema.ANTH_EVENTS)}")
    for ev in s.events:
        d = json.loads(ev.data)
        check(d.get("type") == ev.event, f"event {ev.event} data.type {d.get('type')}")
    text = "".join(json.loads(e.data)["delta"].get("text", "") for e in s.events if e.event == "content_block_delta")
    check(bool(text), "no text deltas")
    check("message_delta" in names, "no message_delta (stop_reason / usage)")


@case("api.anthropic.sdk", requires=("anthropic",))
def anthropic_sdk(ctx):
    """The official anthropic SDK parses the response (client compatibility)."""
    import anthropic

    c = anthropic.Anthropic(base_url=ctx.client.base_url, api_key=ctx.client.api_key or "none", max_retries=0)
    msg = c.messages.create(model=ctx.served_name, messages=ANTH_Q["messages"], max_tokens=_mt(ctx, ANTH_Q["max_tokens"]),
                            extra_body=_anth_thinking(ctx) or None)
    check(msg.content and msg.usage.output_tokens > 0, "SDK parsed an empty message")


@case("api.openai.sdk")
def openai_sdk(ctx):
    """The official openai SDK parses non-stream and stream chat (client compatibility)."""
    import openai

    c = openai.OpenAI(base_url=ctx.client.base_url + "/v1", api_key=ctx.client.api_key or "none", max_retries=0)
    extra = _no_think(ctx)
    r = c.chat.completions.create(model=ctx.served_name, messages=Q, max_tokens=_mt(ctx, 32), temperature=0,
                                  extra_body=extra or None)
    check(r.choices and r.usage.completion_tokens > 0, "SDK parsed an empty completion")
    parts = []
    for chunk in c.chat.completions.create(model=ctx.served_name, messages=Q, max_tokens=_mt(ctx, 32), temperature=0,
                                           stream=True, extra_body=extra or None):
        for ch in chunk.choices:
            parts.append(ch.delta.content or "")
    check("".join(parts), "SDK stream produced no content")


# ---------------------------------------------------------------------------
# tokenizer endpoints and misc


@case("api.tokenize.roundtrip")
def tokenize_roundtrip(ctx):
    """/tokenize then /detokenize returns the original text (ASCII and multilingual)."""
    texts = ["Hello, world! 123", "The quick brown fox jumps over the lazy dog.",
             "Unicode: caf" + chr(0xE9) + " " + chr(0x4F60) + chr(0x597D) + " " + chr(0x1F680), "  leading and trailing spaces  "]
    for t in texts:
        ids = ctx.client.tokenize(t)
        check(ids and all(isinstance(i, int) for i in ids), f"bad token list for {t!r}")
        back = ctx.client.detokenize(ids)
        check(back == t, f"roundtrip mismatch: {t!r} -> {back!r}")


@case("api.metrics")
def metrics(ctx):
    """/metrics serves Prometheus text with request counters."""
    r = ctx.client.get("/metrics")
    _status(r, 200, "/metrics")
    lines = [ln for ln in r.text.splitlines() if ln and not ln.startswith("#")]
    check(lines, "empty /metrics")
    # Sample values per the Prometheus text format: a float, +Inf / -Inf, or NaN; optional timestamp.
    value = r"(?:[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[-+]?Inf|NaN)"
    bad = [ln for ln in lines if not re.match(r"^[a-zA-Z_:][a-zA-Z0-9_:]*(\{[^}]*\})?\s+" + value + r"(\s+-?\d+)?$", ln)]
    check(not bad, f"malformed metric lines: {bad[:3]}")
    ctx.rec.metric("series", len(lines))


@case("api.server_info")
def server_info(ctx):
    """/get_server_info returns a JSON object."""
    r = ctx.client.get("/get_server_info")
    _status(r, 200, "/get_server_info")
    check(isinstance(r.json(), dict), "not a JSON object")


@case("api.usage.cached_tokens", requires=("cache_tiers:device",))
def usage_cached_tokens(ctx):
    """A repeated long prompt reports prompt_tokens_details.cached_tokens > 0 (prefix cache on)."""
    long_sys = "You are a meticulous assistant. " * 120
    msgs = [{"role": "system", "content": long_sys}, {"role": "user", "content": "Say ok."}]
    ctx.client.chat(msgs, max_tokens=4, temperature=0, **_no_think(ctx))
    time.sleep(0.2)
    d = ctx.client.chat(msgs, max_tokens=4, temperature=0, **_no_think(ctx))
    ct = cached_tokens(d)
    ctx.rec.metric("cached_tokens", ct)
    check(ct is not None, "usage.prompt_tokens_details.cached_tokens absent")
    check(ct > 0, "second identical request reported no cached tokens")


# Exact prompt lengths, odd and even on both sides of 144 tokens, and 8191 beside the official
# corpus's 8192 (an engine can mishandle one parity of prompt length on one path, e.g. a layer
# that pairs positions).
PROMPT_LENGTHS = (143, 144, 145, 146, 511, 512, 8191)


# Runs of a recorded reference: every length's first token must be the same in all of them, or
# there is no reference (a single sampled run of an engine that is not reproducible at a length
# would make that length's gate a coin toss).
REFERENCE_RUNS = 3


def _length_runs_agree(runs: list[dict]) -> dict:
    """Per length, the first tokens of every run and whether all are equal, and whether the whole
    continuations are equal (reported only)."""
    out = {}
    for L in runs[0]:
        seqs = [r.get(L) or [] for r in runs]
        firsts = [s[0][0] if s else None for s in seqs]
        out[L] = {"first_tokens": firsts, "first_agree": len(set(firsts)) == 1 and firsts[0] is not None,
                  "sequence_agree": all([t for t, _, _ in s] == [t for t, _, _ in seqs[0]] for s in seqs)}
    return out


def _mean_reference(runs: list[dict]) -> dict:
    """The reference as the per-position mean of its runs: chosen-token logprob averaged over the runs
    where all of them chose the same tokens (each length's common prefix), the first run beyond it
    (the runs themselves diverged there); top lists from the first run."""
    out = {}
    for L, first in runs[0].items():
        seqs = [r.get(L) or [] for r in runs]
        k = 0
        while k < min(len(s) for s in seqs) and len({s[k][0] for s in seqs}) == 1:
            k += 1
        out[L] = [[first[i][0], sum(s[i][1] for s in seqs) / len(seqs), first[i][2]] for i in range(k)] + first[k:]
    return out


# Reference prompt selection (a measurement fix, the lengths and gates unchanged):
# per length, the first corpus prompt (corpus order) whose REFERENCE_RUNS cold runs agree on the first
# token, trying at most PROMPT_CANDIDATES prompts; with --set api.prompt_lengths_agree_with=ENGINE the
# second reference takes that engine's recorded choice per length and must reproduce it and agree with
# its first token. The rule is fixed before any engine under test is measured and is written into the
# reference entry; the engine under test is judged on the reference's prompts, and a length whose first
# corpus prompt was replaced is also sent with that prompt and reported only.
PROMPT_CANDIDATES = 8
SELECTION_RULE = ("per length, the first corpus prompt (corpus order, MANIFEST exclusions dropped) whose "
                  f"{REFERENCE_RUNS} cold runs agree on the first token, at most {PROMPT_CANDIDATES} tried")


def _psha(p) -> str:
    import hashlib

    return hashlib.sha256(json.dumps(p, separators=(",", ":")).encode()).hexdigest()[:16]


@case("api.prompt_lengths")
def prompt_lengths(ctx):
    """Token-id prompts of exact lengths (prefixes of the profile's official corpus prompts): the
    server counts exactly that many prompt tokens and returns a finite greedy continuation; with a
    reference baseline, its chosen-token logprobs on the common greedy prefix are gated like
    correctness.logprobs (MAE, top-1 match) and every length's first token must be the reference's (under FIRST_TOKEN_RULE).
    A recorded reference is REFERENCE_RUNS cold runs (prefix cache flushed and a fresh cache_salt
    before each) whose first tokens agree at every length, on the prompt SELECTION_RULE picks per
    length; it is kept as run 1 (logprobs) and all runs (logprobs_runs), and the MAE is gated against
    their per-position mean and reported against run 1. A reference without raw logprobs is refused."""
    import math
    import uuid

    from testkit.suites.common import _logprob_error, _postsampling_logprobs, failed, run_items

    ds = ctx.model.get("correctness.raw_corpus") or ctx.model.get("perf.official_corpus")
    if not ds:
        raise Skip("profile has no token-id corpus")
    d = ctx.data.json(ds)
    drop = ctx.data.excluded(ds)   # prompts whose outputs must not be recorded
    prompts = [p for p in (d["prompts"] if isinstance(d, dict) else d) if _psha(p) not in drop]
    longest = max(len(p) for p in prompts)
    lengths = [n for n in PROMPT_LENGTHS if n <= longest]
    check(any(n > 144 for n in lengths), f"no corpus prompt longer than 144 tokens ({longest})")
    # candidates in corpus order; the first is the longest prompt (what a reference before the
    # selection rule used for every length)
    first = max(prompts, key=len)
    cands = [first] + [p for p in prompts if p is not first]
    by_sha = {_psha(p): p for p in prompts}
    ctx.rec.metric("lengths", lengths)
    k = min(5, int(ctx.model.get("features.max_top_logprobs", 5)))
    recording = ctx.mode == "baseline"
    flush_path = "/reset_prefix_cache" if ctx.client.dialect == "vllm" else "/flush_cache"
    calls = {"n": 0}

    def send(plan, cold):
        """One run over plan [(length, prompt)]: {str(length): [[token, logprob, tops], ...]}, records."""
        salt = {"cache_salt": uuid.uuid4().hex} if cold else {}
        if cold:
            r = ctx.client.post(flush_path, {})
            if r.status_code != 200:
                raise InfraError(f"reference run: {flush_path} returned {r.status_code}; the reference runs "
                                 "must be cold")
        items = [{"path": "/v1/completions", "keep_text": True, "keep_logprobs": True,
                  "body": ctx.client.completion_body(p[:n], max_tokens=16, temperature=0, logprobs=k, ignore_eos=True,
                                                     **salt)} for n, p in plan]
        res = run_items(ctx, items, name="prompt_lengths" if calls["n"] == 0 else f"prompt_lengths.{calls['n'] + 1}")
        calls["n"] += 1
        bad = failed(res)
        check(not bad, f"{len(bad)} requests failed: {str(bad[0].get('err'))[:160] if bad else ''}")
        out, problems = {}, []
        for (n, _), r in zip(plan, res["records"]):
            lp = r.get("logprobs") or {}
            toks, tlps, tops = lp.get("tokens") or [], lp.get("token_logprobs") or [], lp.get("top_logprobs") or []
            if r.get("n_in") is not None and r.get("n_in") != n:
                problems.append(f"length {n}: usage.prompt_tokens {r.get('n_in')}")
            if not toks:
                problems.append(f"length {n}: empty continuation")
            if any(v is None or not math.isfinite(v) for v in tlps):
                problems.append(f"length {n}: non-finite logprob")
            out[str(n)] = [[t, v, sorted(([a, b] for a, b in (top or {}).items()), key=lambda x: -x[1])]
                           for t, v, top in zip(toks, tlps, tops)]
        check(not problems, "; ".join(problems))
        return out, res["records"]

    if recording:
        _record_reference(ctx, lengths, cands, by_sha, send, _postsampling_logprobs, _logprob_error, flush_path)
        return
    # api.prompt_lengths_reference names the judging reference's engine when a model has several
    # (the others then only enter the MAE threshold); without it, the usual engine order.
    judge = ctx.model.get("api.prompt_lengths_reference")
    ref_e = (ctx.baselines.find(ctx.rec.case_id, "logprobs", engine=judge)
             if ctx.mode != "prewarm" and ctx.baselines else None)
    if judge and ctx.mode not in ("prewarm", "baseline") and ref_e is None:
        raise InfraError(f"api.prompt_lengths_reference = {judge!r}, but there is no {judge} api.prompt_lengths reference")
    chosen = (ref_e or {}).get("prompt_by_length") or {}
    missing = [s for s in chosen.values() if s not in by_sha]
    if missing:
        raise InfraError(f"reference prompt(s) {missing} not in {ds} (corpus changed since the reference was recorded)")
    plan = [(n, by_sha[chosen[str(n)]] if str(n) in chosen else first) for n in lengths]
    mine, records = send(plan, cold=False)
    ctx.rec.metric("prompt_tokens", {str(n): r.get("n_in") for (n, _), r in zip(plan, records)})
    ctx.rec.metric("prompt_by_length", {str(n): _psha(p) for n, p in plan})
    ctx.emit_baseline("logprobs", 0.0, n=len(lengths), artifact_obj=mine)   # kept by baseline mode only
    if ctx.mode == "prewarm":
        return
    if ref_e is None:
        ctx.rec.note("no reference baseline api.prompt_lengths/logprobs: lengths and finiteness only")
        return
    ref = ctx.baselines.artifact(ref_e)
    ctx.rec.baseline_ref = ref_e["provenance"]["engine"]
    ctx.rec.metric("reference_runs", ref_e.get("reference_runs", 1))
    ctx.rec.metric("reference_self_mae", ref_e.get("reference_self_mae"))
    if ref_e.get("judging_rule"):
        ctx.rec.metric("judging_rule", ref_e["judging_rule"])
    # Lengths whose first corpus prompt the reference replaced: that prompt again, reported only.
    replaced = ref_e.get("replaced") or {}
    if replaced:
        rplan = [(int(L), first) for L in replaced]
        rmine, _ = send(rplan, cold=False)
        ctx.rec.metric("replaced_report_only", {
            L: {"prompt": v.get("prompt"), "engine_first": (rmine.get(L) or [[None]])[0][0],
                "reference_first_tokens": v.get("first_tokens")} for L, v in replaced.items()})
    bad_ref = _postsampling_logprobs(ref)
    if bad_ref:   # the first-token gate is still judged (no tie: one-hot logprobs cannot show one)
        _first_token_gate(ctx, _first_token_judgement(mine, ref, None, None, (), 0.0))
        raise InfraError(f"reference {ref_e['provenance']['engine']} logprobs are not raw: {bad_ref}; the logprob "
                         "comparison needs a reference that returns log_softmax (record it with such an engine)")
    # MAE against the mean of the reference's runs (the reference's own run-to-run noise averaged
    # down), gated, and against its single run 1, reported. With a second reference of
    # REFERENCE_RUNS runs, the gated MAE and its threshold are taken on one set of positions
    # (SHARED_POSITIONS_RULE); with one reference, on the engine's common prefix with that reference
    # and the gate alone.
    mae_single, mx, top1, n = _logprob_error(mine, ref)
    runs_e = ctx.baselines.find(ctx.rec.case_id, "logprobs_runs", engine=ref_e["provenance"]["engine"])
    runs = (ctx.baselines.artifact(runs_e)["runs"] if runs_e is not None
            and runs_e["provenance"].get("job_ids") == ref_e["provenance"].get("job_ids") else None)
    base = ctx.model.get("gates.logprob_mae_max")
    base = float(base if base is not None else GENERIC_GATES["logprob_mae_max"][1])
    other = _second_reference(ctx, ref_e, runs) if runs is not None else None
    # The first generated token of every length must be the reference's (a wrong state for one
    # parity shows here first; the common-prefix comparison alone would skip that length), under
    # FIRST_TOKEN_RULE: lengths where the two references disagree are not judged, and a token the
    # judging reference scores within logprob_mae_max of its own first token counts as a tie.
    ft = _first_token_judgement(mine, ref, runs, other[1] if other else None,
                                other[0]["lengths"] if other else (), base)
    judged, firsts = _first_token_gate(ctx, ft)
    inter = inter_info = None
    rule_used = "one_reference"
    if other is not None:
        inter_info, orun = other
        mean_mae, _, _, mean_n = _logprob_error(mine, _mean_reference(runs))
        ctx.rec.metric("mae_engine_prefix", mean_mae)         # the position set before SHARED_POSITIONS_RULE
        ctx.rec.metric("positions_engine_prefix", mean_n)
        sh = _shared_positions(mine, runs, orun, inter_info["lengths"])
        mae, mx, top1, n, inter = sh["mae"], sh["max_abs"], sh["top1"], sh["positions"], sh["inter_reference_mae"]
        mae_mean, basis = mae, f"mean of {len(runs)} runs, on the shared positions"
        inter_info["positions"] = n
        ctx.rec.metric("positions_rule", SHARED_POSITIONS_RULE)
        ctx.rec.metric("shared_positions_by_length", sh["by_length"])
        one = {L: v for L, v in mine.items() if L not in inter_info["lengths"]}
        if one:   # the references chose different prompts here: the second one has no positions
            om, _, _, on = _logprob_error(one, {L: v for L, v in _mean_reference(runs).items() if L in one})
            ctx.rec.metric("one_reference_lengths_report_only", {"lengths": sorted(one, key=int), "mae": om,
                                                                 "positions": on})
        rule_used = "shared_positions"
        if n < MIN_POSITIONS:
            # Too few shared positions: the one-reference rule on the engine's common prefix with the
            # judging reference, the gate alone as threshold (never looser than the shared rule's
            # threshold); the shared figures stay in the result, reported only.
            ctx.rec.metric("shared_positions_report_only", {"mae": mae, "positions": n,
                                                            "inter_reference_mae": inter})
            mae_mean, mx, top1, n = _logprob_error(mine, _mean_reference(runs))
            mae, inter, basis = mae_mean, None, f"mean of {len(runs)} runs, judging reference only"
            rule_used = "judging_reference_fallback"
    elif runs is not None:
        mae_mean, mx, top1, n = _logprob_error(mine, _mean_reference(runs))
        mae, basis = mae_mean, f"mean of {len(runs)} runs"
    else:
        mae_mean, mae, basis = None, mae_single, "single run"
    threshold = max(base, inter) if inter is not None else base
    ctx.rec.metric("positions_rule_used", rule_used)
    ctx.rec.metric("mae_threshold", threshold)
    ctx.rec.metric("mae_threshold_rule", "max(logprob_mae_max, MAE between two references' means on the same positions)")
    ctx.rec.metric("inter_reference_mae", inter)
    ctx.rec.metric("inter_reference", inter_info)
    ctx.rec.metric("mae", mae)
    ctx.rec.metric("mae_basis", basis)
    ctx.rec.metric("mae_single", mae_single)
    ctx.rec.metric("mae_mean", mae_mean)
    ctx.rec.metric("max_abs", mx)
    ctx.rec.metric("top1_match", top1)
    ctx.rec.metric("positions", n)
    ctx.rec.metric("min_positions", MIN_POSITIONS)
    if n < MIN_POSITIONS:
        if len(firsts) < len(judged):
            ctx.rec.note(f"{n} positions (< {MIN_POSITIONS}): the MAE is not judged; the first-token gate decides")
            return
        raise InfraError(f"{n} compared positions (< {MIN_POSITIONS}): too few to judge the logprob MAE"
                         + f" ({rule_used})")
    if inter is not None and inter > base:
        ctx.rec.gate("logprob_mae_max", mae, metric="mae", op="<=", threshold=round(threshold, 6),
                     source=f"inter_reference ({inter_info['engines']}, jobs {inter_info['job_ids']})")
    else:
        ctx.rec.gate("logprob_mae_max", mae, metric="mae")
    ctx.rec.gate("logprob_top1_match_min", top1, metric="top1_match")


# First-token rule (from testkit 2026.12.21 on; earlier trees required the judging reference's
# first token at every length): a length where the second reference, on the same prompt, chose another
# first token than the judging reference is not judged (the references themselves disagree there), and
# on the other lengths a different token still matches when its logprob, averaged over the judging
# reference's runs, is within logprob_mae_max of the reference's own first token (a tie the reference
# cannot tell apart either); a token missing from any run's top list never matches that way.
FIRST_TOKEN_RULE = ("per length, the judging reference's first token; lengths where the second reference "
                    "(same prompt) chose another first token are not judged; a different token matches when "
                    "the judging reference's run mean scores it within logprob_mae_max of its own first token")


def _first_token_gate(ctx, ft: dict):
    """Records FIRST_TOKEN_RULE's outcome and its gate; (judged, accepted)."""
    judged, firsts = ft["judged"], ft["accepted"]
    ctx.rec.metric("first_token_rule", FIRST_TOKEN_RULE)
    ctx.rec.metric("first_token_match", f"{len(firsts)}/{len(judged)}")
    ctx.rec.metric("first_token_differs", sorted(set(judged) - set(firsts), key=int))
    ctx.rec.metric("first_token_references_disagree", ft["references_disagree"])
    ctx.rec.metric("first_token_ties", ft["ties"])
    ctx.rec.gate("logprob_top1_match_min", len(firsts) / len(judged) if judged else None, metric="first_token_match")
    return judged, firsts


def _first_token_judgement(mine: dict, ref: dict, runs, other_runs, same_lengths, tie: float) -> dict:
    """FIRST_TOKEN_RULE on the lengths both the engine and the judging reference answered:
    {judged, accepted, references_disagree, ties}."""
    runs = runs or [ref]
    judged, accepted, disagree, ties = [], [], [], {}
    for L in mine:
        if not mine[L] or not ref.get(L):
            continue
        rfirst = ref[L][0][0]
        if other_runs and L in same_lengths and any((r.get(L) or [[None]])[0][0] not in (None, rfirst)
                                                    for r in other_runs):
            disagree.append(L)
            continue
        judged.append(L)
        efirst = mine[L][0][0]
        if efirst == rfirst:
            accepted.append(L)
            continue
        own, alt = [], []
        for r in runs:
            pos = (r.get(L) or [None])[0]
            if not pos or pos[0] != rfirst:
                break
            tops = dict((t, v) for t, v in pos[2] or [])
            if efirst not in tops:
                break
            own.append(pos[1])
            alt.append(tops[efirst])
        else:
            gap = sum(own) / len(own) - sum(alt) / len(alt)
            if gap <= tie:
                accepted.append(L)
                ties[L] = {"engine": efirst, "reference": rfirst, "gap": round(gap, 6)}
    key = int
    return {"judged": sorted(judged, key=key), "accepted": sorted(accepted, key=key),
            "references_disagree": sorted(disagree, key=key), "ties": ties}


# Positions of a comparison with two references: per length, the common token prefix of the engine
# under test and every run of both references (each reference's mean is a mean only where its runs
# agree), the first position where any of them differs excluded. The engine's MAE against the judging
# reference and the threshold's MAE between the two references are both taken on these positions, so
# that the measured value and its threshold cover the same tokens. A length where the two references
# chose different prompts has no positions here (reported only, against the judging reference).
SHARED_POSITIONS_RULE = ("per length, the common token prefix of the engine and every run of both references; "
                         "the engine's MAE against the judging reference's mean and the MAE between the two "
                         "references' means both on these positions")
# Fewest compared positions the MAE is judged on: at 20, one position at 0.3 (the size of the larger
# per-position gaps seen between references) moves the MAE by 0.015, under a third of the 0.05 gate.
# Fewer shared positions: the one-reference rule instead (the engine's common prefix with the judging
# reference, threshold the gate alone), recorded as positions_rule_used; fewer than this there too,
# and the verdict is InfraError, not PASS or FAIL (unless a first token differs: then FAIL).
MIN_POSITIONS = 20


def _shared_positions(mine: dict, runs_a: list[dict], runs_b: list[dict], lengths) -> dict:
    """The engine (mine) against reference A's run mean and A's mean against B's, on
    SHARED_POSITIONS_RULE's positions: {mae, max_abs, top1, positions, inter_reference_mae, by_length}."""
    from testkit.suites.common import _logprob_error

    e, ma, mb, by_len = {}, {}, {}, {}
    for L in lengths:
        seqs = [mine.get(L) or []] + [r.get(L) or [] for r in runs_a] + [r.get(L) or [] for r in runs_b]
        k = 0
        while k < min(len(s) for s in seqs) and len({s[k][0] for s in seqs}) == 1:
            k += 1
        by_len[L] = k
        e[L] = (mine.get(L) or [])[:k]
        ma[L] = [[t, sum(r[L][i][1] for r in runs_a) / len(runs_a), tops]
                 for i, (t, _, tops) in enumerate(runs_a[0][L][:k])]
        mb[L] = [[t, sum(r[L][i][1] for r in runs_b) / len(runs_b), tops]
                 for i, (t, _, tops) in enumerate(runs_b[0][L][:k])]
    mae, mx, top1, n = _logprob_error(e, ma)
    inter = _logprob_error(ma, mb)[0]
    return {"mae": mae, "max_abs": mx, "top1": top1, "positions": n, "inter_reference_mae": inter,
            "by_length": by_len}


def _second_reference(ctx, ref_e: dict, runs: list[dict]):
    """(info, runs) of another engine's reference of REFERENCE_RUNS runs, info naming the lengths where
    both references chose the same prompt, or None."""
    eng = ref_e["provenance"]["engine"]
    pa = ref_e.get("prompt_by_length") or {}
    for oe in ctx.baselines.all(ctx.rec.case_id, "logprobs"):
        oeng = oe["provenance"]["engine"]
        if oeng == eng or int(oe.get("reference_runs", 1)) < REFERENCE_RUNS:
            continue
        ore = ctx.baselines.find(ctx.rec.case_id, "logprobs_runs", engine=oeng)
        if ore is None or ore["provenance"].get("job_ids") != oe["provenance"].get("job_ids"):
            continue
        pb = oe.get("prompt_by_length") or {}
        same = [L for L in runs[0] if pa.get(L) and pa.get(L) == pb.get(L)]
        if not same:
            continue
        return ({"engines": f"{eng} vs {oeng}",
                 "job_ids": (ref_e["provenance"].get("job_ids") or []) + (oe["provenance"].get("job_ids") or []),
                 "lengths": same}, ctx.baselines.artifact(ore)["runs"])
    return None


def _record_reference(ctx, lengths, cands, by_sha, send, raw_bad, lp_error, flush_path):
    """baseline mode of api.prompt_lengths: SELECTION_RULE per length, REFERENCE_RUNS cold runs per
    candidate; InfraError (no reference) when a length finds no reproducible prompt."""
    agree_with = ctx.options.get("api.prompt_lengths_agree_with")
    other, other_first = {}, {}
    if agree_with:
        oe = ctx.baselines.find(ctx.rec.case_id, "logprobs", engine=agree_with) if ctx.baselines else None
        if not oe or not oe.get("prompt_by_length"):
            raise InfraError(f"api.prompt_lengths_agree_with={agree_with}: no {agree_with} reference with "
                             "prompt_by_length")
        other, other_replaced = oe["prompt_by_length"], oe.get("replaced") or {}
        oart = ctx.baselines.artifact(oe)
        other_first = {L: (oart.get(L) or [[None]])[0][0] for L in other}
    first_sha = _psha(cands[0])
    pending = [str(n) for n in lengths]
    chosen, runs_by_len, rejected = {}, {}, {}
    for ci in range(PROMPT_CANDIDATES if not agree_with else 1):
        if not pending:
            break
        if agree_with:
            plan = [(int(L), by_sha[other[L]]) for L in pending if other.get(L) in by_sha]
        else:
            plan = [(int(L), cands[ci]) for L in pending if ci < len(cands)]
        if not plan:
            break
        runs = [send(plan, cold=True)[0] for _ in range(REFERENCE_RUNS)]
        if ci == 0:
            bad = raw_bad(runs[0])
            if bad:
                raise InfraError(f"this engine's logprobs are not raw: {bad}; it cannot be the prompt_lengths "
                                 "reference")
        agree = _length_runs_agree(runs)
        for (n, p) in plan:
            L = str(n)
            ok = agree[L]["first_agree"] and (not agree_with or agree[L]["first_tokens"][0] == other_first.get(L))
            if ok:
                chosen[L] = _psha(p)
                runs_by_len[L] = [r[L] for r in runs]
            else:
                rejected.setdefault(L, []).append({"prompt": _psha(p), "first_tokens": agree[L]["first_tokens"]})
        pending = [L for L in pending if L not in chosen]
    ctx.rec.metric("reference_runs", REFERENCE_RUNS)
    ctx.rec.metric("prompt_by_length", chosen)
    ctx.rec.metric("rejected_prompts", rejected)
    if pending:
        raise InfraError(f"reference not reproducible: no prompt whose {REFERENCE_RUNS} cold runs agree on the first "
                         f"token at length(s) {', '.join(pending)}"
                         + (f" (agreeing with {agree_with})" if agree_with else "")
                         + "; tried: " + "; ".join(f"{L}: {rejected.get(L)}" for L in pending))
    order = [str(n) for n in lengths]
    runs = [{L: runs_by_len[L][i] for L in order} for i in range(REFERENCE_RUNS)]
    # The reference's own logprob noise over its runs (reported, not gated): the largest pairwise MAE
    # on the common greedy prefix, as the engine under test is measured, and per length the spread of
    # the first token's logprob.
    pairs = [lp_error(runs[i], runs[j]) for i in range(len(runs)) for j in range(i + 1, len(runs))]
    self_maes = [p[0] for p in pairs if p[0] is not None]
    self_mae = max(self_maes) if self_maes else None
    spread = {L: max(r[L][0][1] for r in runs) - min(r[L][0][1] for r in runs) for L in order}
    ctx.rec.metric("reference_first_tokens", {L: [r[L][0][0] for r in runs] for L in order})
    ctx.rec.metric("reference_self_mae", self_mae)
    ctx.rec.metric("reference_self_mae_pairs", [p[0] for p in pairs])
    ctx.rec.metric("reference_self_positions", [p[3] for p in pairs])
    ctx.rec.metric("reference_first_logprob_spread", spread)
    replaced = {L: v[0] for L, v in rejected.items() if v and v[0]["prompt"] == first_sha}
    extra = {"reference_runs": REFERENCE_RUNS, "flush": flush_path, "reference_self_mae": self_mae,
             "prompt_by_length": chosen, "selection_rule": SELECTION_RULE, "replaced": replaced,
             "reference_basis": f"mean of {REFERENCE_RUNS} cold runs (logprobs_runs) where they agree; "
                                "this artifact is run 1"}
    if agree_with:
        extra["agrees_with"] = agree_with
        extra["replaced"] = other_replaced
    ctx.emit_baseline("logprobs", 0.0, n=len(lengths), artifact_obj=runs[0], extra=extra)
    ctx.emit_baseline("logprobs_runs", 0.0, n=len(lengths), artifact_obj={"runs": runs},
                      extra={"reference_runs": REFERENCE_RUNS})


# ---------------------------------------------------------------------------
# long context

# Prompt lengths of api.long_context; 1M - 32 leaves room for the 16 generated tokens at 1M.
LONG_CONTEXT_LENGTHS = (16384, 32768, 65536, 131072, 262144, 524288, 1048544)
LONG_CONTEXT_REFERENCE_RUNS = 2
LONG_CONTEXT_MAX_TOKENS = 16


def _long_context_lengths(ctx, served: int | None) -> tuple[list[int], int | None]:
    """The lengths to send and the cap they were cut at: LONG_CONTEXT_LENGTHS (or
    --set api.long_context_lengths=a,b,..., or the profile's long_context.lengths) up to the served context minus room for the reply;
    when the cap drops a length, the cap itself is sent as the last length."""
    opt = ctx.options.get("api.long_context_lengths") or ctx.model.get("long_context.lengths")
    if isinstance(opt, (list, tuple)):
        opt = ",".join(str(x) for x in opt)
    want = sorted({int(x) for x in str(opt).split(",") if str(x).strip()}) if opt else list(LONG_CONTEXT_LENGTHS)
    limit = served or ctx.model.get("model.max_model_len")
    cap = int(limit) - 2 * LONG_CONTEXT_MAX_TOKENS if limit else None
    if cap is None:
        return want, None
    keep = [n for n in want if n <= cap]
    if len(keep) < len(want) and cap > 0 and cap not in keep:
        keep.append(cap)
    return keep, cap


def _long_context_stream(ctx, ds: str, need: int) -> tuple[list[int], dict]:
    """One token stream of at least ``need`` ids: the corpus prompts in corpus order (exclusions
    dropped) joined end to end, the whole corpus again when it is shorter than ``need``."""
    d = ctx.data.json(ds)
    drop = ctx.data.excluded(ds)
    prompts = [p for p in (d["prompts"] if isinstance(d, dict) else d) if _psha(p) not in drop]
    one = [t for p in prompts for t in p]
    check(one, f"{ds}: no prompts")
    reps = -(-need // len(one))
    stream = (one * reps)[:need]
    return stream, {"corpus": ds, "corpus_tokens": len(one), "corpus_repeats": reps, "corpus_sha": _psha(one)}


def _long_context_timeout(ctx, n: int) -> float:
    """Per-request timeout: --set api.long_context_timeout_s, else 600 s plus 4 ms per prompt token
    (a 1M prefill is minutes, not seconds)."""
    opt = ctx.options.get("api.long_context_timeout_s")
    return float(opt) if opt else 600.0 + 0.004 * n


def _served_max_model_len(ctx) -> int | None:
    """The server's own context limit (/v1/models max_model_len), None when it does not report one."""
    try:
        data = (ctx.client.get("/v1/models").json() or {}).get("data") or []
        return int(data[0]["max_model_len"]) if data and data[0].get("max_model_len") else None
    except (ValueError, KeyError, TypeError):
        return None


def _healthy(ctx) -> int:
    r = ctx.client.get("/health_generate")
    if r.status_code == 404:
        r = ctx.client.get("/health")
    return r.status_code


@case("api.long_context", requires=("long_context.run",))
def long_context(ctx):
    """Single requests at long prompt lengths (16K to 1M - 32, cut at the served context): token-id
    prompts taken from one stream of the profile's official corpus prompts joined end to end; each
    length is one request, sent alone and cold (its own cache_salt, so a longer length does not reuse
    a shorter one's prefix), greedy, LONG_CONTEXT_MAX_TOKENS tokens, top-5 logprobs, ignore_eos. Every
    length must be served with exactly that many prompt tokens, a non-empty finite continuation, and a
    healthy server afterwards. A profile's long_context.required_max (the context the release
    promises) above the served context fails. With a reference (LONG_CONTEXT_REFERENCE_RUNS cold runs,
    flushed before each), judged like api.prompt_lengths: every common length's first token must be
    the reference's (lengths whose reference runs disagree are reported only) and the chosen-token
    logprob MAE on the common greedy prefix against the mean of the runs is gated by
    gates.logprob_mae_max; the reference's own run-to-run MAE is reported beside it. A reference
    records the lengths it could serve; the others are listed, not failed. Runs only when the profile
    sets long_context.run (a 1M request takes minutes; a plain --suite api does not pay for it)."""
    import math
    import uuid

    from testkit.suites.common import _logprob_error, _postsampling_logprobs, run_items

    ds = ctx.model.get("correctness.raw_corpus") or ctx.model.get("perf.official_corpus")
    if not ds:
        raise Skip("profile has no token-id corpus")
    served = _served_max_model_len(ctx)
    ctx.rec.metric("served_max_model_len", served)
    required = ctx.model.get("long_context.required_max")
    if "long_context.required_max" in ctx.options:
        # a run at a deliberately shorter context (e.g. a 128K tier); 0 checks nothing. Recorded in
        # result.json config.promise_overrides: not release evidence for the promised context.
        over = ctx.options["long_context.required_max"]
        ctx.rec.metric("required_max_override", {"profile": required, "run": over})
        ctx.rec.note(f"long_context.required_max overridden: {over} (profile {required}); not release evidence")
        required = int(over) or None
    ctx.rec.metric("required_max", required)
    recording = ctx.mode == "baseline"
    lengths, cap = _long_context_lengths(ctx, served)
    ctx.rec.metric("lengths", lengths)
    ctx.rec.metric("cap", cap)
    check(lengths, f"no length fits the served context ({served})")
    stream, info = _long_context_stream(ctx, ds, max(lengths))
    ctx.rec.metric("stream", info)
    k = min(5, int(ctx.model.get("features.max_top_logprobs", 5)))
    flush_path = "/reset_prefix_cache" if ctx.client.dialect == "vllm" else "/flush_cache"

    def send(n: int, cold: bool, tag: str):
        """One request of length n: ([[token, logprob, tops], ...], record) or (None, why)."""
        if cold:
            r = ctx.client.post(flush_path, {})
            if r.status_code != 200:
                raise InfraError(f"reference run: {flush_path} returned {r.status_code}; the reference runs "
                                 "must be cold")
        body = ctx.client.completion_body(stream[:n], max_tokens=LONG_CONTEXT_MAX_TOKENS, temperature=0,
                                          logprobs=k, ignore_eos=True, cache_salt=uuid.uuid4().hex)
        t0 = time.monotonic()
        res = run_items(ctx, [{"path": "/v1/completions", "keep_text": True, "keep_logprobs": True, "body": body}],
                        name=f"long_context.{n}{tag}", concurrency=1, timeout=_long_context_timeout(ctx, n))
        rec = res["records"][0]
        rec["wall_s"] = round(time.monotonic() - t0, 3)
        if not rec.get("ok"):
            return None, f"status {rec.get('status')}: {str(rec.get('err'))[:160]}", rec
        lp = rec.get("logprobs") or {}
        toks, tlps, tops = lp.get("tokens") or [], lp.get("token_logprobs") or [], lp.get("top_logprobs") or []
        problems = []
        if rec.get("n_in") is not None and rec.get("n_in") != n:
            problems.append(f"usage.prompt_tokens {rec.get('n_in')}")
        if not toks:
            problems.append("empty continuation")
        if any(v is None or not math.isfinite(v) for v in tlps):
            problems.append("non-finite logprob")
        h = _healthy(ctx)
        if h != 200:
            problems.append(f"server unhealthy afterwards ({h})")
        if problems:
            return None, "; ".join(problems), rec
        return [[t, v, sorted(([a, b] for a, b in (top or {}).items()), key=lambda x: -x[1])]
                for t, v, top in zip(toks, tlps, tops)], None, rec

    def run(cold: bool, tag: str = ""):
        out, why, per = {}, {}, {}
        for n in lengths:
            seq, err, rec = send(n, cold, tag)
            per[str(n)] = {"status": rec.get("status"), "prompt_tokens": rec.get("n_in"), "ttft_s": rec.get("ttft"),
                           "wall_s": rec.get("wall_s")}
            if seq is None:
                why[str(n)] = err
            else:
                out[str(n)] = seq
        return out, why, per

    if recording:
        runs, fails = [], {}
        for i in range(LONG_CONTEXT_REFERENCE_RUNS):
            out, why, per = run(cold=True, tag=f".ref{i + 1}")
            runs.append(out)
            fails.update(why)
            ctx.rec.metric(f"requests_run{i + 1}", per)
        served_lengths = [str(n) for n in lengths if all(str(n) in r for r in runs)]
        ctx.rec.metric("reference_failed_lengths", fails)
        check(served_lengths, f"the reference served no length: {fails}")
        runs = [{L: r[L] for L in served_lengths} for r in runs]
        bad = _postsampling_logprobs(runs[0])
        if bad:
            raise InfraError(f"this engine's logprobs are not raw: {bad}; it cannot be the long_context reference")
        agree = _length_runs_agree(runs)
        unrep = {L: v["first_tokens"] for L, v in agree.items() if not v["first_agree"]}
        pairs = [_logprob_error(runs[i], runs[j]) for i in range(len(runs)) for j in range(i + 1, len(runs))]
        self_mae = max((p[0] for p in pairs if p[0] is not None), default=None)
        ctx.rec.metric("reference_runs", LONG_CONTEXT_REFERENCE_RUNS)
        ctx.rec.metric("reference_self_mae", self_mae)
        ctx.rec.metric("reference_first_tokens", {L: v["first_tokens"] for L, v in agree.items()})
        ctx.rec.metric("reference_unreproducible_lengths", unrep)
        extra = {"reference_runs": LONG_CONTEXT_REFERENCE_RUNS, "flush": flush_path, "reference_self_mae": self_mae,
                 "lengths": [int(L) for L in served_lengths], "failed_lengths": fails,
                 "unreproducible_lengths": unrep, "served_max_model_len": served, **info,
                 "reference_basis": f"mean of {LONG_CONTEXT_REFERENCE_RUNS} cold runs (logprobs_runs) where they "
                                    "agree; this artifact is run 1"}
        ctx.emit_baseline("logprobs", 0.0, n=len(served_lengths), artifact_obj=runs[0], extra=extra)
        ctx.emit_baseline("logprobs_runs", 0.0, n=len(served_lengths), artifact_obj={"runs": runs},
                          extra={"reference_runs": LONG_CONTEXT_REFERENCE_RUNS})
        return

    mine, why, per = run(cold=False)
    ctx.rec.metric("requests", per)
    ctx.rec.metric("failed_lengths", why)
    check(not why, "; ".join(f"length {L}: {w}" for L, w in why.items()))
    if required is not None and served is not None:
        check(served >= int(required), f"the server serves {served} tokens of context; the release promises "
                                       f"{int(required)} (long_context.required_max)")
    if ctx.mode == "prewarm":
        return
    judge = ctx.model.get("api.long_context_reference")
    ref_e = ctx.baselines.find(ctx.rec.case_id, "logprobs", engine=judge) if ctx.baselines else None
    if ref_e is None:
        if judge:
            raise InfraError(f"api.long_context_reference = {judge!r}, but there is no {judge} api.long_context "
                             "reference")
        ctx.rec.note("no reference baseline api.long_context/logprobs: served lengths and health only")
        return
    if ref_e.get("corpus") != ds or ref_e.get("corpus_sha") != info["corpus_sha"]:
        raise InfraError(f"the reference was recorded on {ref_e.get('corpus')} ({ref_e.get('corpus_sha')}), this run "
                         f"uses {ds} ({info['corpus_sha']}): the prompts differ")
    ref_runs_e = ctx.baselines.find(ctx.rec.case_id, "logprobs_runs", engine=ref_e["provenance"]["engine"])
    runs = (ctx.baselines.artifact(ref_runs_e)["runs"] if ref_runs_e is not None
            and ref_runs_e["provenance"].get("job_ids") == ref_e["provenance"].get("job_ids") else None)
    ref = _mean_reference(runs) if runs else ctx.baselines.artifact(ref_e)
    ctx.rec.baseline_ref = ref_e["provenance"]["engine"]
    unrep = set((ref_e.get("unreproducible_lengths") or {}).keys())
    common = [L for L in mine if L in ref]
    ctx.rec.metric("compared_lengths", common)
    ctx.rec.metric("reference_missing_lengths", sorted(set(mine) - set(ref), key=int))
    ctx.rec.metric("reference_failed_lengths", ref_e.get("failed_lengths") or {})
    ctx.rec.metric("reference_unreproducible_lengths", sorted(unrep, key=int))
    ctx.rec.metric("reference_self_mae", ref_e.get("reference_self_mae"))
    judged = [L for L in common if L not in unrep]
    firsts = [L for L in judged if mine[L][0][0] == ref[L][0][0]]
    ctx.rec.metric("first_token_match", f"{len(firsts)}/{len(judged)}")
    ctx.rec.metric("first_token_differs", sorted(set(judged) - set(firsts), key=int))
    ctx.rec.metric("unreproducible_first_tokens_report_only",
                   {L: {"engine": mine[L][0][0], "reference": ref[L][0][0]} for L in common if L in unrep})
    check(judged, "no length the engine and the reference share (with reproducible reference runs)")
    ctx.rec.gate("logprob_top1_match_min", len(firsts) / len(judged), metric="first_token_match")
    mae, mx, top1, n = _logprob_error({L: mine[L] for L in common}, {L: ref[L] for L in common})
    ctx.rec.metric("mae", mae)
    ctx.rec.metric("mae_basis", f"mean of {len(runs)} runs" if runs else "single run")
    ctx.rec.metric("max_abs", mx)
    ctx.rec.metric("top1_match", top1)
    ctx.rec.metric("positions", n)
    if n < MIN_POSITIONS:
        ctx.rec.note(f"{n} positions (< {MIN_POSITIONS}): the MAE is reported, not judged; the first-token gate decides")
        return
    ctx.rec.gate("logprob_mae_max", mae, metric="mae")
