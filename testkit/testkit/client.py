"""HTTP client for the system under test: OpenAI and Anthropic surfaces, SSE.

The client is deliberately thin: suites must be able to see raw status codes,
raw SSE framing and raw JSON, so nothing here hides protocol errors.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Iterator

import httpx

# Engine dialects only differ in where non-OpenAI sampling extras live.
DIALECTS = ("inferground", "sglang", "vllm", "deepinfer")

# A built body may carry request headers under this key (an extra the engine reads from a header,
# e.g. vLLM's DP rank); every sender moves them out of the body before sending.
HEADERS_KEY = "_testkit_headers"


def split_headers(body: Any) -> tuple[Any, dict]:
    """(body without HEADERS_KEY, the headers it carried)."""
    if isinstance(body, dict) and HEADERS_KEY in body:
        body = dict(body)
        return body, dict(body.pop(HEADERS_KEY))
    return body, {}


# Seconds a /flush_cache answered "busy" (tier copies in flight) is retried.
FLUSH_BUSY_RETRY_S = 60.0


@dataclass
class SSEEvent:
    event: str | None
    data: str
    t: float  # monotonic arrival time

    def json(self) -> Any:
        return json.loads(self.data)


@dataclass
class StreamResult:
    status: int
    headers: dict
    events: list[SSEEvent] = field(default_factory=list)
    raw: bytes = b""
    error: str | None = None
    t_start: float = 0.0
    t_end: float = 0.0
    done: bool = False  # saw a terminal "[DONE]" (OpenAI) or message_stop (Anthropic)
    body: bytes = b""   # non-200 body

    def data_json(self) -> list[dict]:
        out = []
        for ev in self.events:
            if ev.data.strip() == "[DONE]":
                continue
            out.append(json.loads(ev.data))
        return out

    @property
    def ttft(self) -> float | None:
        for ev in self.events:
            if ev.data.strip() == "[DONE]":
                continue
            try:
                d = json.loads(ev.data)
            except ValueError:
                continue
            if _has_content(d):
                return ev.t - self.t_start
        return None

    def token_times(self) -> list[float]:
        ts = []
        for ev in self.events:
            if ev.data.strip() == "[DONE]":
                continue
            try:
                d = json.loads(ev.data)
            except ValueError:
                continue
            if _has_content(d):
                ts.append(ev.t)
        return ts


def _has_content(d: dict) -> bool:
    for ch in d.get("choices") or []:
        delta = ch.get("delta") or {}
        if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or delta.get("tool_calls"):
            return True
        if ch.get("text"):
            return True
    if d.get("type") == "content_block_delta":
        return True
    return False


def parse_sse(chunks: Iterator[bytes], on_event=None) -> tuple[list[SSEEvent], bytes, bool, str | None]:
    """Parse an SSE byte stream per the WHATWG rules (fields: event, data)."""
    events: list[SSEEvent] = []
    raw = bytearray()
    buf = b""
    ev_name: str | None = None
    data_lines: list[str] = []
    done = False
    error = None
    try:
        for chunk in chunks:
            raw += chunk
            buf += chunk
            while True:
                idx = buf.find(b"\n")
                if idx < 0:
                    break
                line = buf[:idx].rstrip(b"\r")
                buf = buf[idx + 1:]
                if not line:
                    if data_lines or ev_name:
                        ev = SSEEvent(ev_name, "\n".join(data_lines), time.monotonic())
                        events.append(ev)
                        if on_event:
                            on_event(ev)
                        if ev.data.strip() == "[DONE]" or ev.event == "message_stop":
                            done = True
                    ev_name, data_lines = None, []
                    continue
                if line.startswith(b":"):
                    continue
                name, _, value = line.partition(b":")
                if value.startswith(b" "):
                    value = value[1:]
                if name == b"data":
                    data_lines.append(value.decode("utf-8", "strict"))
                elif name == b"event":
                    ev_name = value.decode("utf-8", "strict")
    except (httpx.HTTPError, UnicodeDecodeError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    if buf.strip() or data_lines:
        # Bytes after the last blank line: an unterminated event.
        error = error or "stream ended inside an event (no terminating blank line)"
    return events, bytes(raw), done, error


class Client:
    def __init__(self, base_url: str, *, api_key: str | None = None, timeout: float = 600.0,
                 dialect: str = "inferground", served_name: str | None = None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.dialect = dialect
        self.served_name = served_name
        self.timeout = timeout
        limits = httpx.Limits(max_connections=512, max_keepalive_connections=64)
        self.http = httpx.Client(base_url=self.base_url, timeout=httpx.Timeout(timeout, connect=30.0),
                                 limits=limits)

    def close(self) -> None:
        self.http.close()

    # -- plumbing -------------------------------------------------------
    def headers(self, extra: dict | None = None, auth: bool = True) -> dict:
        h = {"Content-Type": "application/json"}
        if auth and self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
            h["x-api-key"] = self.api_key
        if extra:
            h.update(extra)
        return h

    def get(self, path: str, **kw) -> httpx.Response:
        return self.http.get(path, headers=self.headers(kw.pop("headers", None)), **kw)

    def post(self, path: str, body: Any = None, *, raw: bytes | None = None, headers: dict | None = None,
             auth: bool = True, timeout: float | None = None) -> httpx.Response:
        body, routed = split_headers(body)
        h = self.headers({**routed, **(headers or {})}, auth=auth)
        content = raw if raw is not None else json.dumps(body).encode()
        r = self.http.post(path, content=content, headers=h, timeout=timeout if timeout is not None else self.timeout)
        # A cache flush that finds copies to the host or disk tier still in flight answers "busy";
        # it is retried for up to FLUSH_BUSY_RETRY_S, like an operator would.
        end = time.monotonic() + FLUSH_BUSY_RETRY_S
        while (path.startswith("/flush_cache") and r.status_code != 200 and "busy" in r.text[:200].lower()
               and time.monotonic() < end):
            time.sleep(1.0)
            r = self.http.post(path, content=content, headers=h,
                               timeout=timeout if timeout is not None else self.timeout)
        return r

    def post_json(self, path: str, body: Any, **kw) -> dict:
        r = self.post(path, body, **kw)
        if r.status_code != 200:
            raise HTTPStatus(r.status_code, r.text[:2000], path)
        return r.json()

    def stream(self, path: str, body: Any, *, headers: dict | None = None, on_event=None,
               stop_after_events: int | None = None, timeout: float | None = None) -> StreamResult:
        body, routed = split_headers(body)
        h = self.headers({**routed, **(headers or {})})
        t0 = time.monotonic()
        res = StreamResult(status=0, headers={}, t_start=t0)
        try:
            with self.http.stream("POST", path, content=json.dumps(body).encode(), headers=h,
                                  timeout=timeout if timeout is not None else self.timeout) as r:
                res.status = r.status_code
                res.headers = dict(r.headers)
                if r.status_code != 200:
                    res.body = r.read()
                    res.t_end = time.monotonic()
                    return res
                if stop_after_events is not None:
                    count = [0]

                    class _Stop(Exception):
                        pass

                    def cb(ev):
                        count[0] += 1
                        if on_event:
                            on_event(ev)
                        if count[0] >= stop_after_events:
                            raise _Stop()

                    try:
                        events, raw, done, err = parse_sse(r.iter_raw(), cb)
                    except _Stop:
                        events, raw, done, err = [], b"", False, "client-disconnect"
                    res.events, res.raw, res.done, res.error = events, raw, done, err
                else:
                    res.events, res.raw, res.done, res.error = parse_sse(r.iter_raw(), on_event)
        except httpx.HTTPError as exc:
            res.error = f"{type(exc).__name__}: {exc}"
        res.t_end = time.monotonic()
        return res

    # -- request builders ----------------------------------------------
    def extras(self, body: dict, *, top_k=None, min_p=None, repetition_penalty=None, ignore_eos=None,
               min_tokens=None, regex=None, stop_token_ids=None, chat_template_kwargs=None,
               cache_salt=None, routed_dp_rank=None) -> dict:
        """Place non-OpenAI extras per the engine dialect."""
        if routed_dp_rank is not None:
            # Pin the request to one DP rank: SGLang reads a body field, vLLM's DP front end a header.
            if self.dialect == "vllm":
                body.setdefault(HEADERS_KEY, {})["X-data-parallel-rank"] = str(int(routed_dp_rank))
            else:
                body["routed_dp_rank"] = routed_dp_rank
        simple = {"top_k": top_k, "min_p": min_p, "repetition_penalty": repetition_penalty,
                  "ignore_eos": ignore_eos, "stop_token_ids": stop_token_ids,
                  "chat_template_kwargs": chat_template_kwargs, "cache_salt": cache_salt,
                  "min_tokens": min_tokens}
        for k, v in simple.items():
            if v is not None:
                body[k] = v
        if regex is not None:
            if self.dialect == "vllm":
                body["structured_outputs"] = {"regex": regex}
            else:
                body["regex"] = regex
        return body

    def chat_body(self, messages: list[dict], **kw) -> dict:
        body: dict[str, Any] = {"model": kw.pop("model", None) or self.served_name, "messages": messages}
        ex = {k: kw.pop(k) for k in list(kw) if k in _EXTRA_KEYS}
        body.update({k: v for k, v in kw.items() if v is not None})
        return self.extras(body, **ex)

    def chat(self, messages: list[dict], **kw) -> dict:
        return self.post_json("/v1/chat/completions", self.chat_body(messages, **kw))

    def completion_body(self, prompt, **kw) -> dict:
        body: dict[str, Any] = {"model": kw.pop("model", None) or self.served_name, "prompt": prompt}
        ex = {k: kw.pop(k) for k in list(kw) if k in _EXTRA_KEYS}
        body.update({k: v for k, v in kw.items() if v is not None})
        return self.extras(body, **ex)

    def completion(self, prompt, **kw) -> dict:
        return self.post_json("/v1/completions", self.completion_body(prompt, **kw))

    def tokenize(self, text: str, add_special_tokens: bool = False) -> list[int]:
        d = self.post_json("/tokenize", {"model": self.served_name, "prompt": text,
                                         "add_special_tokens": add_special_tokens})
        toks = d.get("tokens", d.get("input_ids"))
        if not isinstance(toks, list):
            raise HTTPStatus(200, f"/tokenize returned no tokens: {str(d)[:200]}", "/tokenize")
        return toks

    def detokenize(self, tokens: list[int]) -> str:
        d = self.post_json("/detokenize", {"model": self.served_name, "tokens": tokens})
        text = d.get("prompt", d.get("text"))
        if not isinstance(text, str):
            raise HTTPStatus(200, f"/detokenize returned no text: {str(d)[:200]}", "/detokenize")
        return text


_EXTRA_KEYS = {"top_k", "min_p", "repetition_penalty", "ignore_eos", "min_tokens", "regex",
               "stop_token_ids", "chat_template_kwargs", "cache_salt", "routed_dp_rank"}


class HTTPStatus(Exception):
    def __init__(self, status: int, body: str, path: str):
        super().__init__(f"{path} -> HTTP {status}: {body[:300]}")
        self.status = status
        self.body = body
        self.path = path


def message_text(resp: dict) -> str:
    msg = resp["choices"][0]["message"]
    return msg.get("content") or ""


def full_text(resp: dict) -> str:
    """Reasoning + content: the comparable output of a chat completion."""
    msg = resp["choices"][0]["message"]
    return reasoning_of(msg) + "\x00" + (msg.get("content") or "")


def reasoning_of(msg: dict) -> str:
    """Reasoning text of a message or delta: SGLang / InferGround 'reasoning_content', vLLM 'reasoning'."""
    return msg.get("reasoning_content") or msg.get("reasoning") or ""


# Think tags with an optional suffix: <think> / </think>, and templates that tag them, e.g.
# <think:opensource> / </think:opensource>.
THINK_TAG = re.compile(r"</?think(?::[^>]*)?>")
THINK_CLOSE = re.compile(r"</think(?::[^>]*)?>")


def comparable(text):
    """Engine-neutral form of a captured 'reasoning\x00content' output for agreement checks.

    Engines split thinking from the answer differently (vLLM separates it, SGLang may leave a
    template-forced think block in the content), so outputs are compared as one string with the
    split marker and think tags removed."""
    if text is None:
        return None
    joined = text.replace("\x00", "")
    return THINK_TAG.sub("", joined).strip()


def answer_part(text, always_thinks: bool = False) -> str:
    """The answer of a captured output: text after the think block. For a model that always
    thinks, an output with no closing tag and no separated reasoning is unfinished reasoning."""
    if text is None:
        return ""
    reasoning, _, content = text.partition("\x00")
    closes = list(THINK_CLOSE.finditer(content))
    if closes:
        return content[closes[-1].end():]
    if always_thinks and not reasoning:
        return ""
    return content


def cached_tokens(resp: dict) -> int | None:
    usage = resp.get("usage") or {}
    det = usage.get("prompt_tokens_details") or {}
    v = det.get("cached_tokens")
    if v is None:
        v = (resp.get("meta_info") or {}).get("cached_tokens")
    return v


def set_dotted(d: dict, dotted: str, value) -> dict:
    keys = dotted.split(".")
    cur = d
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value
    return d
