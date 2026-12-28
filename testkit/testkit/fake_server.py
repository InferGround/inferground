"""CPU fake of an OpenAI + Anthropic compatible inference server, for the self-test.

Standard library only. It implements every protocol path the suites exercise,
with a deterministic toy "model", so that the whole testkit can be self-tested
without a GPU. ``--fault NAME`` injects a specific defect; the self-test asserts
that the case guarding that behaviour turns FAIL.

Toy model: tokens are bytes (ids 0-255) plus EOS (id 256). At step ``i`` of a
request the logits are a seeded function of (prompt hash, i); the greedy token
spells a canned, prompt-dependent sentence and then EOS. Sampling honours
temperature, top_p, top_k, min_p and seed exactly, so distribution tests work.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import signal
import socket
try:  # Python 3.11+ moved the regex parser
    from re import _constants as sre_constants  # type: ignore[attr-defined]
    from re import _parser as sre_parse  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - python 3.10
    import sre_constants  # type: ignore[no-redef]
    import sre_parse  # type: ignore[no-redef]
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

EOS = 256
VOCAB = 257
# --wrap-token-ids reduces ids below this bound (larger than any real vocabulary); larger ones stay
# out of range, as an engine rejects them.
WRAP_MAX = 1 << 24
PRINTABLE = list(range(32, 127)) + [10]
WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar "
         "papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu one two three four five "
         "six seven eight nine ten").split()
PAGE = 16
MAX_BODY = 32 << 20


class State:
    def __init__(self, args):
        self.args = args
        self.faults = set(args.fault or [])
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.running = threading.BoundedSemaphore(args.max_running)
        self.failed = False
        self.draining = False
        self.device: OrderedDict = OrderedDict()   # page-chain hash -> True (LRU)
        self.host: OrderedDict = OrderedDict()
        self.disk_dir = Path(args.disk_dir) if args.disk_dir else None
        if self.disk_dir:
            self.disk_dir.mkdir(parents=True, exist_ok=True)
        self.counters = {"requests_total": 0, "prompt_tokens_total": 0, "generation_tokens_total": 0,
                         "cached_device": 0, "cached_host": 0, "cached_storage": 0, "evicted_tokens_total": 0,
                         "aborted_total": 0, "rejected_total": 0, "client_disconnects_total": 0}
        self.running_now = 0
        self.leak: list[bytes] = []
        self.streams: set[str] = set()   # response ids being streamed; those /abort_request named
        self.aborts: set[str] = set()
        self.started = time.time()
        self.worker: subprocess.Popen | None = None

    def fault(self, name: str) -> bool:
        return name in self.faults


ST: State


# ---------------------------------------------------------------------------
# toy model


def _inflight_limit() -> int:
    """Requests admitted at once. Fault inflight_half: a queue bound that counts the running
    requests too, so the server admits half of max_running + max_queued (and does not say so
    unless fault inflight_report is set as well)."""
    cap = ST.args.max_running + ST.args.max_queued
    return cap // 2 if ST.fault("inflight_half") else cap


def _h(*parts) -> int:
    m = hashlib.sha256()
    for p in parts:
        m.update(repr(p).encode())
    return int.from_bytes(m.digest()[:8], "little")


def canned_text(seed: int) -> str:
    rng = random.Random(seed)
    n = rng.randint(8, 30)
    words = [rng.choice(WORDS) for _ in range(n)]
    return " ".join(words).capitalize() + "."


def step_logits(phash: int, i: int, greedy_tok: int) -> list[float]:
    rng = random.Random(_h(phash, i))
    logits = [-1e9] * VOCAB
    for t in PRINTABLE:
        logits[t] = rng.gauss(0.0, 1.0)
    logits[EOS] = rng.gauss(-1.0, 1.0)
    logits[greedy_tok] = max(logits) + 2.0 + rng.random()
    return logits


def log_softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    s = sum(math.exp(x - m) for x in logits if x > -1e8)
    lz = m + math.log(s)
    return [x - lz if x > -1e8 else -1e9 for x in logits]


def sample(logits: list[float], sp: dict, rng: random.Random) -> int:
    t = sp["temperature"]
    if ST.fault("temperature_ignored") and 0 < t < 1:
        t = 0   # a sampler that drops temperatures below 1 to greedy
    if t == 0:
        return max(range(VOCAB), key=lambda k: logits[k])
    lg = [x / t if x > -1e8 else -1e9 for x in logits]
    lp = log_softmax(lg)
    probs = [(k, math.exp(v)) for k, v in enumerate(lp) if v > -1e8]
    probs.sort(key=lambda kv: -kv[1])
    if sp["top_k"] and sp["top_k"] > 0:
        probs = probs[: sp["top_k"]]
    if sp["min_p"] and sp["min_p"] > 0:
        pmax = probs[0][1]
        probs = [kv for kv in probs if kv[1] >= sp["min_p"] * pmax]
    if sp["top_p"] < 1.0:
        acc, kept = 0.0, []
        for kv in probs:
            kept.append(kv)
            acc += kv[1]
            if acc >= sp["top_p"]:
                break
        probs = kept
    z = sum(p for _, p in probs)
    r = rng.random() * z
    if ST.fault("sampling_biased"):
        return probs[0][0]
    for k, p in probs:
        r -= p
        if r <= 0:
            return k
    return probs[-1][0]


def tok_str(t: int) -> str:
    return "" if t == EOS else chr(t)


def _part_text(p: dict) -> str:
    """A content part as prompt text: text as is, an image as a marker of its content's hash."""
    if p.get("type") == "image_url":
        url = (p.get("image_url") or {}).get("url") or ""
        return f"<image:{hashlib.sha256(url.encode()).hexdigest()[:12]}>"
    return p.get("text", "")


def has_images(messages) -> bool:
    return any(isinstance(m, dict) and isinstance(m.get("content"), list) and
               any(isinstance(p, dict) and p.get("type") == "image_url" for p in m["content"]) for m in messages)


def render_chat(messages, tools, thinking: bool) -> str:
    out = []
    if tools:
        out.append("tools: " + json.dumps(tools, sort_keys=True))
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            c = "".join(_part_text(p) for p in c if isinstance(p, dict))
        out.append(f"<{m.get('role')}>{c or ''}")
    out.append("<assistant>" + ("<think>" if thinking else ""))
    return "\n".join(out)


def encode(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def decode(ids) -> str:
    return bytes(i for i in ids if 0 <= i < 256).decode("utf-8", "replace")


_CODE_TAIL = "\nWhat was the code word? The code word is"
_CODE_WORD = re.compile(r"Remember the code word: ([a-z]+)\.\n")


def code_word(ids) -> str | None:
    """The word of a robust.thresholds prompt (head 'Remember the code word: W.', tail asking for it), else None."""
    if len(ids) < 2 * len(_CODE_TAIL) or decode(ids[-len(_CODE_TAIL):]) != _CODE_TAIL:
        return None
    m = _CODE_WORD.match(decode(ids[:64]))
    return m.group(1) if m else None


# ---------------------------------------------------------------------------
# structured output generation


def value_for_schema(schema: dict, rng: random.Random, depth: int = 0):
    t = schema.get("type")
    if "enum" in schema:
        return schema["enum"][0]
    if "const" in schema:
        return schema["const"]
    if isinstance(t, list):
        t = t[0]
    if t == "object" or "properties" in schema:
        props = schema.get("properties", {})
        return {k: value_for_schema(v, rng, depth + 1) for k, v in props.items()}
    if t == "array":
        n = max(schema.get("minItems", 1), 1)
        return [value_for_schema(schema.get("items", {"type": "string"}), rng, depth + 1) for _ in range(n)]
    if t == "integer":
        lo = schema.get("minimum", 0)
        return int(lo) + rng.randint(0, 9)
    if t == "number":
        return float(schema.get("minimum", 0)) + 0.5
    if t == "boolean":
        return True
    if t == "null":
        return None
    s = rng.choice(WORDS)
    if "pattern" in schema:
        s = regex_example(schema["pattern"])
    return s[: schema.get("maxLength", 64)]


def regex_example(pattern: str) -> str:
    """Shortest-ish string matching a regex (subset: literals, classes, repeats, groups, alternation)."""
    tree = sre_parse.parse(pattern)
    return _gen(tree)


def _gen(seq) -> str:
    out = []
    for op, av in seq:
        if op == sre_constants.LITERAL:
            out.append(chr(av))
        elif op == sre_constants.NOT_LITERAL:
            out.append("a" if av != ord("a") else "b")
        elif op == sre_constants.ANY:
            out.append("a")
        elif op == sre_constants.IN:
            out.append(_gen_in(av))
        elif op in (sre_constants.MAX_REPEAT, sre_constants.MIN_REPEAT):
            lo, hi, sub = av
            n = max(lo, 1) if hi != 0 else 0
            n = min(n, hi) if hi != sre_constants.MAXREPEAT else n
            out.append("".join(_gen(sub) for _ in range(n)))
        elif op == sre_constants.SUBPATTERN:
            out.append(_gen(av[-1]))
        elif op == sre_constants.BRANCH:
            out.append(_gen(av[1][0]))
        elif op in (sre_constants.AT,):
            continue
        elif op == sre_constants.CATEGORY:
            out.append(_cat(av))
        else:
            raise ValueError(f"unsupported regex op {op}")
    return "".join(out)


def _cat(av) -> str:
    name = str(av)
    if "DIGIT" in name and "NOT" not in name:
        return "7"
    if "SPACE" in name and "NOT" not in name:
        return " "
    return "a"


def _gen_in(items) -> str:
    negate = any(op == sre_constants.NEGATE for op, _ in items)
    for op, av in items:
        if op == sre_constants.LITERAL and not negate:
            return chr(av)
        if op == sre_constants.RANGE and not negate:
            return chr(av[0])
        if op == sre_constants.CATEGORY and not negate:
            return _cat(av)
    return "q"


# ---------------------------------------------------------------------------
# request handling


class Aborted(Exception):
    """Raised inside a stream that /abort_request named."""


class BadRequest(Exception):
    def __init__(self, msg, status=400):
        super().__init__(msg)
        self.status = status


def _num(body, key, default, lo=None, hi=None, kind=float):
    v = body.get(key, default)
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise BadRequest(f"{key} must be a number")
    if kind is int and not float(v).is_integer():
        raise BadRequest(f"{key} must be an integer")
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise BadRequest(f"{key} out of range")
    return kind(v)


def sampling_params(body) -> dict:
    sp = {
        "temperature": _num(body, "temperature", 1.0, 0.0, 2.0),
        "top_p": _num(body, "top_p", 1.0, 1e-9, 1.0),
        "top_k": _num(body, "top_k", 0, -1, 1 << 20, int),
        "min_p": _num(body, "min_p", 0.0, 0.0, 1.0),
        "seed": body.get("seed"),
        "max_tokens": _num(body, "max_tokens", body.get("max_completion_tokens", 256) or 256, 1, 1 << 20, int),
        "min_tokens": _num(body, "min_tokens", body.get("min_new_tokens", 0) or 0, 0, 1 << 20, int),
        "ignore_eos": bool(body.get("ignore_eos", False)),
        "stop_token_ids": body.get("stop_token_ids") or [],
        "logprobs": body.get("logprobs"),
        "top_logprobs": body.get("top_logprobs"),
        "cache_salt": body.get("cache_salt") or "",
        "logit_bias": {int(k): float(v) for k, v in (body.get("logit_bias") or {}).items()},
    }
    for k in ("presence_penalty", "frequency_penalty"):
        _num(body, k, 0.0, -2.0, 2.0)
    _num(body, "repetition_penalty", 1.0, 0.0, 2.0)
    stop = body.get("stop")
    if isinstance(stop, str):
        stop = [stop]
    if stop is not None and (not isinstance(stop, list) or not all(isinstance(s, str) for s in stop)):
        raise BadRequest("stop must be a string or list of strings")
    sp["stop"] = stop or []
    if ST.fault("stop_id_crash") and any(isinstance(t, int) and t >= VOCAB for t in sp["stop_token_ids"]):
        ST.failed = True   # fault: a worker gives up on a request that the front end let through
    tl = sp["top_logprobs"]
    if tl is not None and (not isinstance(tl, int) or isinstance(tl, bool) or tl < 0 or tl > 20):
        raise BadRequest("top_logprobs must be an integer in [0, 20]")
    return sp


def generate(prompt_ids: list[int], sp: dict, *, forced_text: str | None = None, on_token=None,
             cancel=None, variant: int = 0, use_cache: bool = True, cache_upto: int | None = None) -> dict:
    """Run the toy model. Returns tokens, text, finish_reason, logprobs, cached. ``cache_upto``: only
    the first that many prompt tokens read and write the prefix cache (nor the generated tokens)."""
    phash = _h(tuple(prompt_ids)) ^ variant
    if ST.fault("nondeterministic"):
        phash ^= random.getrandbits(8)
    # an image request's limit is the text before its image (a real image is hundreds of tokens, so the
    # recomputed tail of --uncached-tail never reaches back into that text)
    cache_ids = prompt_ids if cache_upto is None else prompt_ids[:cache_upto] + [0] * max(1, ST.args.uncached_tail)
    cached = cache_lookup(cache_ids, sp.get("cache_salt", "")) if use_cache else 0
    if cached and ST.fault("cache_corrupt"):
        phash ^= 1
    if ST.fault("odd_long_prompt") and len(prompt_ids) > 144 and len(prompt_ids) % 2:
        phash ^= 2   # a different (wrong) model state for odd prompt lengths above 144
    if ST.fault("long_prompt_wrong") and len(prompt_ids) > 8192:
        phash ^= 4   # a wrong model state for prompts longer than 8K (a long-context path defect)
    if forced_text is None:
        word = code_word(prompt_ids)
        if word is not None:
            # robust.thresholds' prompt: the toy model reads its code word back unless a fault broke its state
            forced_text = " " + (word if phash == _h(tuple(prompt_ids)) ^ variant else word[::-1]) + "."
    target = forced_text if forced_text is not None else canned_text(phash)
    target_ids = encode(target) + [EOS]
    # fault eos_first_sglang: the model would end at once, and ignore_eos (as SGLang's) does not mask
    # the end of sequence, it only keeps generating after it
    eos_sglang = ST.fault("eos_first_sglang")
    if eos_sglang:
        target_ids = [EOS] + target_ids
    seed = sp["seed"] if sp["seed"] is not None else random.getrandbits(32)
    rng = random.Random(_h("seed", seed))
    toks: list[int] = []
    lps: list[dict] = []
    finish = "length"
    text = ""
    stopped, end_lp = None, None   # the token that ended the reply, and its logprob entry
    n_lp = sp["top_logprobs"] if sp["top_logprobs"] is not None else (1 if sp["logprobs"] else 0)
    want_lp = bool(sp["logprobs"])
    budget = min(sp["max_tokens"], max(0, ST.args.max_model_len - len(prompt_ids)))
    if ST.fault("eos_ignored") and sp["ignore_eos"]:
        budget = 0   # fault: ignore_eos not honoured and an end of sequence first: an empty reply
    for i in range(budget):
        if cancel is not None and cancel():
            finish = "abort"
            break
        if ST.failed:
            finish = "error"
            break
        g = target_ids[i] if i < len(target_ids) else EOS
        if forced_text is not None:
            logits = [-1e9] * VOCAB
            logits[g] = 0.0
            for t in PRINTABLE[:5]:
                if t != g:
                    logits[t] = -20.0
        else:
            logits = step_logits(phash, i, g)
            if ST.fault("sampling_hot") and sp["temperature"] > 0:
                # Sampled and reported distributions shifted together (as if T were 1.5x): only a
                # comparison with a reference engine can see it.
                logits = [x / 1.5 if x > -1e8 else x for x in logits]
        for k, v in sp["logit_bias"].items():
            if 0 <= k < len(logits):
                logits[k] += v
        if i < sp["min_tokens"] or (sp["ignore_eos"] and not eos_sglang):
            logits[EOS] = -1e9
            if g == EOS:
                logits[32] = max(logits) + 1.0
        # Fault min_p_first_only: min_p applied to the first token only (a verify step that skips it).
        sp_i = {**sp, "min_p": 0.0} if i > 0 and ST.fault("min_p_first_only") else sp
        tok = sample(logits, sp_i, rng) if forced_text is None else g if g != EOS or logits[EOS] > -1e8 else 32
        if tok == EOS and not (eos_sglang and sp["ignore_eos"]):   # (fault: an EOS that does not stop)
            stopped = tok
        elif tok in sp["stop_token_ids"] and i >= sp["min_tokens"]:
            stopped = tok
        if stopped is not None:
            # as engines do: the token that ends the reply counts and has its logprob entry, and is not
            # in the text (faults: not counted at all, counted without an entry, shown)
            if not ST.fault("stop_token_uncounted"):
                toks.append(tok)
                if want_lp and not ST.fault("stop_token_no_logprob"):
                    lsm = log_softmax(logits)
                    top = sorted(range(VOCAB), key=lambda k: -lsm[k])[: max(n_lp, 0)]
                    lps.append({"token": tok_str(tok), "id": tok, "logprob": lsm[tok],
                                "top": [(tok_str(k), k, lsm[k]) for k in top]})
                    end_lp = lps[-1]
            if ST.fault("stop_token_in_text"):
                text += tok_str(tok)
            finish = "stop"
            break
        lp = None
        if want_lp:
            lsm = log_softmax(logits)
            top = sorted(range(VOCAB), key=lambda k: -lsm[k])[: max(n_lp, 0)]
            if ST.fault("logprobs_unsorted"):
                top = list(reversed(top))
            lp = {"token": tok_str(tok), "id": tok, "logprob": lsm[tok],
                  "top": [(tok_str(k), k, lsm[k]) for k in top]}
            if forced_text is not None and any(lsm[k] < -1e8 for k in top):   # more asked for than the constraint allows
                if ST.fault("constrained_logprobs_crash"):
                    ST.failed, finish = True, "error"   # fault: the service gives up on the -inf
                    break
                if ST.fault("constrained_logprobs_null"):   # fault: -inf goes out as null
                    lp["top"] = [(s, k, v if v > -1e8 else None) for s, k, v in lp["top"]]
        toks.append(tok)
        lps.append(lp)
        text += tok_str(tok)
        hit = None
        if sp["stop"] and not ST.fault("stop_ignored"):
            for s in sp["stop"]:
                j = text.find(s)
                if j >= 0:
                    hit = j
                    break
        if hit is not None:
            text = text[:hit]
            finish = "stop"
            break
        if ST.fault("mix_slow_first") and i == 0:
            time.sleep(0.2)   # every request's first token is late
        if ST.fault("mix_long_starved") and i == 0 and len(prompt_ids) > 2048:
            time.sleep(1.5)   # long prompts wait (a scheduler that starves them); short ones unaffected
        if on_token:
            on_token(tok, lp)
        delay = ST.args.token_delay_ms / 1000.0
        if ST.fault("mix_sampled_slow") and sp["temperature"] > 0:
            delay *= 6   # sampled requests decode slowly (greedy unaffected)
        if delay:
            time.sleep(delay)
    if ST.fault("wrong_finish") and finish == "length":
        finish = "stop"
    if ST.fault("leak"):
        ST.leak.append(b"x" * (4 << 20))
    if use_cache:
        # the generated tokens enter the prefix cache too (as a serving engine's radix / paged cache):
        # a follow-up whose prompt repeats this reply hits them
        gen = [] if ST.fault("no_generated_cache") else toks[:-1] if stopped is not None and toks[-1:] == [stopped] else list(toks)   # fault: prompt only
        if cache_upto is not None:
            cache_insert(prompt_ids[:cache_upto], sp.get("cache_salt", ""))
        else:
            cache_insert(prompt_ids + gen, sp.get("cache_salt", ""))
    with ST.lock:
        ST.counters["generation_tokens_total"] += len(toks)
        ST.counters["prompt_tokens_total"] += len(prompt_ids)
    return {"tokens": toks, "text": text, "finish": finish, "logprobs": lps, "end_lp": end_lp, "cached": cached}


# ---------------------------------------------------------------------------
# prefix cache simulation (three tiers)


def _chain(ids: list[int], salt: str = "") -> list[str]:
    out, h = [], hashlib.sha256(salt.encode())
    for p in range(0, len(ids) // PAGE):
        h.update(bytes(str(ids[p * PAGE:(p + 1) * PAGE]), "ascii"))
        out.append(h.hexdigest()[:24])
    return out


def cache_lookup(ids: list[int], salt: str = "") -> int:
    if ST.args.no_prefix_cache:
        return 0
    # --uncached-tail N: the last N prompt tokens are always recomputed (a model whose final layers
    # attend over a recomputed tail), so at most the whole pages of len - N can hit
    keep = len(ids) - max(1, ST.args.uncached_tail)
    chain = _chain(ids[:keep], salt) if keep > 0 else []
    n = 0
    src = {"device": 0, "host": 0, "storage": 0}
    with ST.lock:
        for key in chain:
            if key in ST.device:
                ST.device.move_to_end(key)
                src["device"] += PAGE
            elif key in ST.host:
                src["host"] += PAGE
            elif ST.disk_dir and (ST.disk_dir / key).exists():
                src["storage"] += PAGE
            else:
                break
            n += PAGE
        ST.counters["cached_device"] += src["device"]
        ST.counters["cached_host"] += src["host"]
        ST.counters["cached_storage"] += src["storage"]
    return n


def cache_insert(ids: list[int], salt: str = "") -> None:
    if ST.args.no_prefix_cache:
        return
    chain = _chain(ids, salt)
    cap = ST.args.device_cache_pages
    with ST.lock:
        for key in chain:
            ST.device[key] = True
            ST.device.move_to_end(key)
            ST.host[key] = True
            if ST.disk_dir:
                (ST.disk_dir / key).touch()
        while len(ST.device) > cap:
            ST.device.popitem(last=False)
            ST.counters["evicted_tokens_total"] += PAGE
        while len(ST.host) > ST.args.host_cache_pages:
            ST.host.popitem(last=False)


# ---------------------------------------------------------------------------
# tools / reasoning


def _call_tokens(calls) -> int:
    """Completion tokens of the tool calls (an engine counts the call it generated)."""
    return len(encode(json.dumps(calls))) if calls else 0


def tool_calls_for(body, user_text: str):
    tools = body.get("tools") or []
    choice = body.get("tool_choice", "auto")
    if isinstance(choice, dict) and choice.get("type") == "allowed_tools":
        raise BadRequest("tool_choice allowed_tools is not supported")
    structured = bool(body.get("response_format") and (body["response_format"] or {}).get("type") != "text") \
        or bool(body.get("regex")) or bool(body.get("ebnf"))
    forced = choice == "required" or isinstance(choice, dict)
    if tools and forced and structured:
        raise BadRequest("forced tool_choice cannot be combined with a structured output constraint")
    if not tools or choice == "none" or structured:  # auto + response_format: the format wins
        return None
    if not isinstance(tools, list) or not all(isinstance(t, dict) and t.get("type") == "function"
                                              and isinstance(t.get("function"), dict)
                                              and t["function"].get("name") for t in tools):
        raise BadRequest("invalid tools")
    names = [t["function"]["name"] for t in tools]
    if isinstance(choice, dict):
        name = (choice.get("function") or {}).get("name")
        if name not in names:
            raise BadRequest("tool_choice names an unknown function")
        picks = [name]
    elif choice == "required":
        picks = [names[0]]
    elif "weather" in user_text.lower() or "call" in user_text.lower():
        picks = [names[0]]
    else:
        return None
    n = 2 if (" and " in user_text and body.get("parallel_tool_calls", True) is not False
              and not isinstance(choice, dict)) else 1
    rng = random.Random(_h(user_text))
    calls = []
    for k in range(n):
        name = picks[0]
        schema = next(t["function"].get("parameters") or {} for t in tools if t["function"]["name"] == name)
        args = value_for_schema(schema, rng)
        args_s = json.dumps(args)
        if ST.fault("tool_args_invalid"):
            args_s = args_s[:-1]
        calls.append({"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
                      "function": {"name": name, "arguments": args_s}})
    return calls


def thinking_on(body) -> bool:
    kw = body.get("chat_template_kwargs") or {}
    for k in ("enable_thinking", "thinking"):
        if k in kw:
            return bool(kw[k])
    return ST.args.thinking_default


# ---------------------------------------------------------------------------
# HTTP


def now() -> int:
    return int(time.time())


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "testkit-fake/0.1"

    def log_message(self, fmt, *args):  # quiet
        return

    # -- helpers --------------------------------------------------------
    def _send(self, status: int, obj=None, *, text: str | None = None, ctype="application/json", headers=None):
        if ST.fault("bad_status") and status == 400:
            status = 500
        data = (text if text is not None else json.dumps(obj)).encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _err(self, status: int, msg: str, typ="invalid_request_error"):
        self._send(status, {"error": {"message": msg, "type": typ, "code": status}})

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            # Drain is skipped deliberately; close the connection after replying.
            self.close_connection = True
            raise BadRequest("request body too large", 413)
        raw = self.rfile.read(n) if n else b""
        try:
            body = json.loads(raw.decode("utf-8")) if raw else {}
        except RecursionError:
            raise BadRequest("JSON nested too deeply")
        except (ValueError, UnicodeDecodeError):
            if ST.fault("crash_on_fuzz"):
                raise RuntimeError("parse crash")
            raise BadRequest("invalid JSON body")
        if not isinstance(body, dict):
            raise BadRequest("body must be a JSON object")
        return body

    def _auth(self) -> bool:
        key = ST.args.api_key
        if not key:
            return True
        h = self.headers.get("Authorization", "")
        if h == f"Bearer {key}" or self.headers.get("x-api-key") == key:
            return True
        self._err(401, "invalid api key", "authentication_error")
        return False

    def _start_sse(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def _chunk(self, data: bytes):
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    def _sse(self, obj, event: str | None = None):
        line = (f"event: {event}\n" if event else "") + "data: " + (obj if isinstance(obj, str) else json.dumps(obj)) + "\n\n"
        self._chunk(line.encode())

    def _end_chunks(self):
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    # -- routing --------------------------------------------------------
    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/health":
            return self._send(503 if ST.failed else 200, {"status": "failed" if ST.failed else "ok"})
        if path == "/health_generate":
            if ST.args.no_health_generate:
                return self._err(404, f"no route {path}")
            if ST.failed:
                return self._send(503, {"status": "failed"})
            generate(encode("ping"), sampling_params({"max_tokens": 1, "temperature": 0}))
            return self._send(200, {"status": "ok"})
        if path == "/v1/models":
            if not self._auth():
                return
            return self._send(200, {"object": "list", "data": [
                {"id": ST.args.served_name, "object": "model", "created": int(ST.started), "owned_by": "testkit",
                 "max_model_len": ST.args.max_model_len}]})
        if path == "/metrics":
            return self._send(200, text=self._metrics(), ctype="text/plain; version=0.0.4")
        if ST.args.sglang_worker and path in ("/server_info", "/get_server_info"):
            # what sglang-router reads when it registers a worker, and what testkit reads per worker
            return self._send(200, {"model_path": ST.args.model_path, "tokenizer_path": ST.args.model_path,
                                    "served_model_name": ST.args.served_name, "is_generation": True,
                                    "disable_radix_cache": ST.args.no_prefix_cache, "tp_size": 4, "dp_size": 1,
                                    "context_length": ST.args.max_model_len, "engine": "testkit-fake"})
        if ST.args.sglang_worker and path in ("/model_info", "/get_model_info"):
            return self._send(200, {"model_path": ST.args.model_path, "tokenizer_path": ST.args.model_path,
                                    "served_model_name": ST.args.served_name, "is_generation": True})
        if path == "/get_server_info":
            return self._send(200, {"served_model_name": ST.args.served_name, "max_model_len": ST.args.max_model_len,
                                    "max_running_requests": ST.args.max_running,
                                    "max_queued_requests": ST.args.max_queued, "engine": "testkit-fake",
                                    "prefix_cache": not ST.args.no_prefix_cache,
                                    **({"max_in_flight_requests": _inflight_limit()} if ST.fault("inflight_report") else {})})
        return self._err(404, f"no route {path}")

    def do_POST(self):
        path = self.path.split("?")[0]
        try:
            body = self._body()  # read first: an unread body would poison the keep-alive connection
            if path in ("/v1/chat/completions", "/v1/completions", "/v1/messages") and not self._auth():
                return
            if path == "/v1/chat/completions":
                return self._admit(self._chat, body)
            if path == "/v1/completions":
                return self._admit(self._completion, body)
            if path == "/v1/messages":
                return self._admit(self._messages, body)
            if path == "/tokenize":
                return self._tokenize(body)
            if path == "/detokenize":
                return self._detokenize(body)
            if path == "/abort_request":   # ends a streaming request by its response id
                if not body.get("rid"):
                    return self._err(400, "`rid` is required")
                if ST.fault("abort_hang"):   # fault: the abort is read and never answered
                    time.sleep(3600)
                hit = body["rid"] in ST.streams and not ST.fault("abort_ignored")
                if hit:
                    ST.aborts.add(body["rid"])
                return self._send(200, {"aborted": int(hit)})
            if path in ("/flush_cache", "/reset_prefix_cache"):   # SGLang's and vLLM's (dev mode) names
                if ST.fault("no_prefix_cache"):   # a backend without a prefix cache refuses the flush
                    return self._err(400, "this backend has no prefix cache to flush")
                # ?tier=device evicts the device tier only (lower tiers keep their pages, for the cases that
                # read them back); the plain flush empties every tier, so the next request is cold.
                device_only = "tier=device" in self.path.partition("?")[2].split("&")
                if ST.fault("flush_busy") and not ST.counters.get("flush_busy_sent"):
                    ST.counters["flush_busy_sent"] = 1   # fault: the first flush finds copies in flight
                    return self._send(503, {"error": {"message": "busy: tier copies in flight, retry"}})
                with ST.lock:
                    ST.device.clear()
                    if not device_only:
                        ST.host.clear()
                        if ST.disk_dir:
                            for f in ST.disk_dir.iterdir():   # only the fake's own page files
                                if f.is_file() and re.fullmatch(r"[0-9a-f]{24}", f.name):
                                    f.unlink()
                return self._send(200, {"flushed": True, "tiers": ["device"] if device_only else
                                        ["device"] + (["host"] if ST.args.host_cache_pages else []) +
                                        (["storage"] if ST.disk_dir else [])})
            return self._err(404, f"no route {path}")
        except BadRequest as exc:
            return self._err(exc.status, str(exc))
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:  # noqa: BLE001
            try:
                self._err(500, f"internal error: {exc}", "server_error")
            except OSError:
                pass

    def _admit(self, fn, body):
        if ST.failed or ST.draining:
            return self._err(503, "server unavailable", "unavailable")
        with ST.lock:
            if ST.active >= _inflight_limit():
                ST.counters["rejected_total"] += 1
                over = True
            else:
                ST.active += 1
                ST.max_active = max(ST.max_active, ST.active)
                ST.counters["requests_total"] += 1
                over = False
        if over:
            if ST.fault("retry_after"):
                return self._send(503, {"error": {"message": "server overloaded", "type": "overloaded", "code": 503}},
                                  headers={"Retry-After": "1"})
            return self._err(500 if ST.fault("overload_500") else 503, "server overloaded", "overloaded")
        if ST.fault("crash_mid") and ST.counters["requests_total"] > 12:
            print("Scheduler hit an exception: injected crash (crash_mid)", flush=True)
            os._exit(9)
        leak = False
        try:
            with ST.running:  # beyond max_running a request waits here: that is the queue
                with ST.lock:
                    ST.running_now += 1
                try:
                    return fn(body)
                finally:
                    with ST.lock:
                        ST.running_now -= 1
        except (BrokenPipeError, ConnectionResetError):
            # the client went away: counted as the front end counts it; fault cancel_leak keeps the request
            # in flight for ever, fault cancel_panic writes a panic line to the server log
            with ST.lock:
                ST.counters["client_disconnects_total"] += 1
            leak = ST.fault("cancel_leak")
            if ST.fault("cancel_panic"):
                print("thread 'scheduler' panicked at src/scheduler.rs:1:1: injected (cancel_panic)", flush=True)
            raise
        finally:
            if not leak:
                with ST.lock:
                    ST.active -= 1

    def _sse_aborted(self, base, choice):
        with ST.lock:
            ST.counters["aborted_total"] += 1
        self._sse({**base, "choices": [{"index": 0, **choice, "finish_reason": "abort"}]})
        self._sse("[DONE]")
        self._end_chunks()

    def _check_model(self, body):
        m = body.get("model")
        if m is not None and m != ST.args.served_name:
            raise BadRequest(f"model {m!r} not found", 404)

    def _prompt_ok(self, ids, sp):
        if len(ids) >= ST.args.max_model_len or len(ids) + 1 > ST.args.max_model_len:
            raise BadRequest(f"prompt is too long: {len(ids)} tokens >= max_model_len {ST.args.max_model_len}")

    # -- chat -----------------------------------------------------------
    def _chat(self, body):
        self._check_model(body)
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise BadRequest("messages must be a non-empty list")
        for m in msgs:
            if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant", "tool", "developer"):
                raise BadRequest("invalid message role")
            c = m.get("content")
            if c is not None and not isinstance(c, (str, list)):
                raise BadRequest("invalid message content")
        sp = sampling_params(body)
        n_choices = body.get("n", 1)
        if isinstance(n_choices, bool) or not isinstance(n_choices, int) or not 1 <= n_choices <= 8:
            raise BadRequest("n must be an integer in [1, 8]")
        stream = bool(body.get("stream", False))
        thinking = thinking_on(body)
        prompt = render_chat(msgs, body.get("tools"), thinking)
        ids = encode(prompt)
        self._prompt_ok(ids, sp)
        # Requests with images never read or write the prefix cache (as a vision server that bypasses
        # it); fault image_cache_mix lets them use it, fault image_hang never answers them.
        images = has_images(msgs)
        use_cache = not images or ST.fault("image_cache_mix")
        cache_upto = None
        if images and ST.args.image_cache == "text_prefix":
            # --image-cache text_prefix: an image request reads and writes only the text before its
            # first image (whole pages); fault image_namespace_leak lets the part after it in too
            use_cache = True
            if not ST.fault("image_namespace_leak"):
                cache_upto = len(encode(prompt[:prompt.index("<image:")])) if "<image:" in prompt else None
        if images and ST.args.image_cache == "request":
            # --image-cache request: image requests use the cache in a namespace of their images (the
            # whole request, as an engine keying the cache by the image content): only the same images
            # (and salt) hit. Fault image_namespace_leak drops the namespace (another image, or the
            # bare text, then hits the shared text before the image).
            use_cache = True
            if not ST.fault("image_namespace_leak"):
                urls = [(p.get("image_url") or {}).get("url") or "" for m in msgs if isinstance(m.get("content"), list)
                        for p in m["content"] if isinstance(p, dict) and p.get("type") == "image_url"]
                sp = dict(sp, cache_salt=(sp.get("cache_salt") or "") + "|img:" +
                          hashlib.sha256("\n".join(urls).encode()).hexdigest()[:16])
        if ST.fault("many_images_crash") and prompt.count("<image:") > 1:
            ST.failed = True   # fault: a worker gives up on a request with more image data than it reads
        if images and ST.fault("image_hang"):
            time.sleep(3600)
        user_text = next((m.get("content") or "" for m in reversed(msgs) if m.get("role") == "user"), "")
        if isinstance(user_text, list):
            user_text = " ".join(p.get("text", "") for p in user_text if isinstance(p, dict))
        calls = tool_calls_for(body, user_text)
        forced = None
        rf = body.get("response_format") or {}
        regex = body.get("regex") or (body.get("structured_outputs") or {}).get("regex")
        if rf.get("type") == "json_schema":
            schema = (rf.get("json_schema") or {}).get("schema") or {}
            forced = json.dumps(value_for_schema(schema, random.Random(_h(prompt))))
        elif rf.get("type") == "json_object":
            forced = json.dumps({"answer": canned_text(_h(prompt))})
        elif rf and rf.get("type") not in ("text",):
            raise BadRequest("unsupported response_format")
        elif regex:
            try:
                forced = regex_example(regex)
            except (ValueError, re.error, sre_constants.error) as exc:
                raise BadRequest(f"invalid regex: {exc}")
        if forced is not None and ST.fault("json_invalid"):
            forced = forced[:-1] + "#"
        if calls:
            forced = forced if forced is not None else ""
        reasoning = "Let me think about this step by step." if thinking and forced is None else None
        rid = f"chatcmpl-{uuid.uuid4().hex}"
        include_usage = bool((body.get("stream_options") or {}).get("include_usage")) and not ST.fault("no_include_usage")
        if not stream:
            res = generate(ids, sp, forced_text=forced, use_cache=use_cache, cache_upto=cache_upto)
            content = res["text"]
            if reasoning and ST.fault("reasoning_leak"):
                content, reasoning_out = "<think>" + reasoning + "</think>" + content, None
            else:
                reasoning_out = reasoning
            msg = {"role": "assistant", "content": content if not calls else (content or None)}
            if reasoning_out:
                msg["reasoning_content"] = reasoning_out
            finish = res["finish"]
            if calls:
                msg["tool_calls"] = calls
                finish = "tool_calls"
            choice = {"index": 0, "message": msg, "finish_reason": finish}
            if sp["logprobs"]:
                choice["logprobs"] = {"content": [self._lp_chat(lp) for lp in res["logprobs"]]}
            # n > 1: the toy model is greedy, every choice is the same; fault n_logprobs_dropped loses the
            # logprobs of every choice but the first (a defect only the combination n + logprobs shows)
            choices = [choice] + [dict(json.loads(json.dumps(choice)), index=k) for k in range(1, n_choices)]
            if ST.fault("n_logprobs_dropped"):
                for ch in choices[1:]:
                    ch.pop("logprobs", None)
            out = {"id": rid, "object": "chat.completion", "created": now(), "model": ST.args.served_name,
                   "choices": choices,
                   "usage": self._usage(len(ids), n_choices * (len(res["tokens"]) + _call_tokens(calls)), res["cached"])}
            if ST.fault("missing_usage"):
                out.pop("usage")
            if ST.fault("missing_field_id"):
                out.pop("id")
            return self._send(200, out)
        # streaming
        self._start_sse()
        replay: list = []

        def emit(obj):
            if n_choices > 1:
                replay.append(obj)
            self._sse(obj)
        base = {"id": rid, "object": "chat.completion.chunk", "created": now(), "model": ST.args.served_name}
        emit({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""},
                                        "finish_reason": None}]})
        if reasoning:
            for piece in re.findall(r"\S+\s*", reasoning):
                emit({**base, "choices": [{"index": 0, "delta": {"reasoning_content": piece},
                                                "finish_reason": None}]})
        sent = [0]
        truncated = [False]

        def on_token(tok, lp):
            if calls:
                return
            if rid in ST.aborts:
                raise Aborted()
            ch = {"index": 0, "delta": {"content": tok_str(tok)}, "finish_reason": None}
            if lp is not None:
                ch["logprobs"] = {"content": [self._lp_chat(lp)]}
            emit({**base, "choices": [ch]})
            sent[0] += 1
            if ST.fault("sse_truncate") and sent[0] == 3:
                self._chunk(b"data: {\"partial\": ")
                truncated[0] = True
                raise BrokenPipeError()

        ST.streams.add(rid)
        try:
            res = generate(ids, sp, forced_text=forced, on_token=on_token, use_cache=use_cache,
                           cache_upto=cache_upto)
        except Aborted:
            return self._sse_aborted(base, {"delta": {}})
        except BrokenPipeError:
            if truncated[0]:
                self._end_chunks()
                self.close_connection = True
            return
        if calls:
            for k, c in enumerate(calls):
                emit({**base, "choices": [{"index": 0, "delta": {"tool_calls": [
                    {"index": k, "id": c["id"], "type": "function",
                     "function": {"name": c["function"]["name"], "arguments": ""}}]}, "finish_reason": None}]})
                args = c["function"]["arguments"]
                for j in range(0, len(args), 7):
                    emit({**base, "choices": [{"index": 0, "delta": {"tool_calls": [
                        {"index": k, "function": {"arguments": args[j:j + 7]}}]}, "finish_reason": None}]})
        finish = "tool_calls" if calls else res["finish"]
        if res["end_lp"] is not None:
            emit({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": None,
                                            "logprobs": {"content": [self._lp_chat(res["end_lp"])]}}]})
        emit({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
        for k in range(1, n_choices):   # the other choices of n > 1, the same tokens under their own index
            for obj in replay:
                self._sse({**obj, "choices": [dict(ch, index=k) for ch in obj["choices"]]})
        if include_usage:
            self._sse({**base, "choices": [], "usage": self._usage(len(ids), n_choices * (len(res["tokens"]) + _call_tokens(calls)),
                                                                    res["cached"])})
        if not ST.fault("sse_no_done"):
            self._sse("[DONE]")
        self._end_chunks()

    def _lp_chat(self, lp):
        return {"token": lp["token"], "logprob": lp["logprob"], "bytes": list(lp["token"].encode()),
                "top_logprobs": [{"token": s, "logprob": v, "bytes": list(s.encode())} for s, _, v in lp["top"]]}

    def _lp_completion(self, lps):
        return {"tokens": [lp["token"] for lp in lps], "token_logprobs": [lp["logprob"] for lp in lps],
                "top_logprobs": [{s: v for s, _, v in lp["top"]} for lp in lps]}

    def _usage(self, p, c, cached):
        u = {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c,
             "prompt_tokens_details": {"cached_tokens": cached}}
        if ST.fault("no_cache_report"):   # a server that does not report cached tokens at all
            del u["prompt_tokens_details"]
        return u

    # -- completions ----------------------------------------------------
    def _completion(self, body):
        self._check_model(body)
        prompt = body.get("prompt")
        if (isinstance(prompt, list) and len(prompt) > 1 and all(isinstance(p, list) for p in prompt)
                and not body.get("stream")):
            return self._completion_list(body, prompt)
        if isinstance(prompt, str):
            ids = encode(prompt)
        elif isinstance(prompt, list) and prompt and all(isinstance(x, int) and not isinstance(x, bool) for x in prompt):
            if ST.args.wrap_token_ids and all(0 <= x < WRAP_MAX for x in prompt):
                prompt = [x % VOCAB for x in prompt]   # a real model's corpus on the byte-level fake
            if any(x < 0 or x >= VOCAB for x in prompt):
                raise BadRequest("token id out of range")
            ids = list(prompt)
        else:
            raise BadRequest("prompt must be a string or a list of token ids")
        sp = sampling_params(body)
        if sp["logprobs"] is not None:
            lpn = sp["logprobs"]
            if isinstance(lpn, bool) or not isinstance(lpn, int) or lpn < 0 or lpn > 20:
                raise BadRequest("logprobs must be an integer in [0, 20]")
            sp["top_logprobs"], sp["logprobs"] = lpn, True
        self._prompt_ok(ids, sp)
        forced, so = None, body.get("structured_outputs") or {}
        if body.get("json_schema") or so.get("json"):
            schema = json.loads(body["json_schema"]) if body.get("json_schema") else so["json"]
            forced = json.dumps(value_for_schema(schema, random.Random(_h(tuple(ids)))))
        elif body.get("regex") or so.get("regex"):
            forced = regex_example(body.get("regex") or so["regex"])
        rid = f"cmpl-{uuid.uuid4().hex}"
        base = {"id": rid, "object": "text_completion", "created": now(), "model": ST.args.served_name}
        include_usage = bool((body.get("stream_options") or {}).get("include_usage")) and not ST.fault("no_include_usage")
        if not body.get("stream"):
            # fault batch_variant: a request queued right behind a single-token request (a blocker, so it
            # shares that rank's next forward) gets another model state
            variant = 0
            if ST.fault("batch_variant"):
                if sp["max_tokens"] == 1:
                    ST.blocker_t = time.monotonic()
                elif time.monotonic() - getattr(ST, "blocker_t", -1e9) < 0.5:
                    variant = 4
            res = generate(ids, sp, variant=variant, forced_text=forced)
            ch = {"index": 0, "text": res["text"], "finish_reason": res["finish"]}
            if sp["logprobs"]:
                ch["logprobs"] = {"tokens": [lp["token"] for lp in res["logprobs"]],
                                  "token_logprobs": [lp["logprob"] for lp in res["logprobs"]],
                                  "top_logprobs": [{s: v for s, _, v in lp["top"]} for lp in res["logprobs"]]}
                if ST.fault("no_top_logprobs"):
                    ch["logprobs"]["top_logprobs"] = []   # fault: logprobs requested, top lists not returned
            out = {**base, "choices": [ch], "usage": self._usage(len(ids), len(res["tokens"]), res["cached"])}
            if ST.fault("missing_usage"):
                out.pop("usage")
            return self._send(200, out)
        self._start_sse()

        def on_token(tok, lp):
            if rid in ST.aborts:
                raise Aborted()
            ch = {"index": 0, "text": tok_str(tok), "finish_reason": None}
            if lp is not None:
                ch["logprobs"] = self._lp_completion([lp])
            self._sse({**base, "choices": [ch]})

        ST.streams.add(rid)
        try:
            res = generate(ids, sp, on_token=on_token, forced_text=forced)
        except Aborted:
            return self._sse_aborted(base, {"text": ""})
        except BrokenPipeError:
            return
        ch = {"index": 0, "text": "", "finish_reason": res["finish"]}
        if res["end_lp"] is not None:
            ch["logprobs"] = self._lp_completion([res["end_lp"]])
        self._sse({**base, "choices": [ch]})
        if include_usage:
            self._sse({**base, "choices": [], "usage": self._usage(len(ids), len(res["tokens"]), res["cached"])})
        if not ST.fault("sse_no_done"):
            self._sse("[DONE]")
        self._end_chunks()

    def _completion_list(self, body, prompts):
        """A prompt list (token-id lists), answered with one choice per prompt in order."""
        choices, pt, ct = [], 0, 0
        base = {"id": f"cmpl-{uuid.uuid4().hex}", "object": "text_completion", "created": now(),
                "model": ST.args.served_name}
        for i, ids in enumerate(prompts):
            if ST.args.wrap_token_ids and all(isinstance(x, int) and 0 <= x < WRAP_MAX for x in ids):
                ids = [x % VOCAB for x in ids]
            if not ids or any(not isinstance(x, int) or x < 0 or x >= VOCAB for x in ids):
                raise BadRequest("token id out of range")
            sp = sampling_params(body)
            if sp["logprobs"] is not None:
                sp["top_logprobs"], sp["logprobs"] = sp["logprobs"], True
            self._prompt_ok(ids, sp)
            res = generate(ids, sp, variant=4 if ST.fault("batch_variant") else 0)
            ch = {"index": i, "text": res["text"], "finish_reason": res["finish"]}
            if sp["logprobs"]:
                ch["logprobs"] = {"tokens": [lp["token"] for lp in res["logprobs"]],
                                  "token_logprobs": [lp["logprob"] for lp in res["logprobs"]],
                                  "top_logprobs": [{s: v for s, _, v in lp["top"]} for lp in res["logprobs"]]}
                if ST.fault("no_top_logprobs"):
                    ch["logprobs"]["top_logprobs"] = []   # fault: logprobs requested, top lists not returned
            choices.append(ch)
            pt, ct = pt + len(ids), ct + len(res["tokens"])
        return self._send(200, {**base, "choices": choices, "usage": {"prompt_tokens": pt, "completion_tokens": ct,
                                                                     "total_tokens": pt + ct}})

    # -- anthropic ------------------------------------------------------
    def _messages(self, body):
        self._check_model(body)
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise BadRequest("messages must be a non-empty list")
        if "max_tokens" not in body:
            raise BadRequest("max_tokens is required")
        system = body.get("system")
        chat_msgs = ([{"role": "system", "content": system if isinstance(system, str) else
                       "".join(b.get("text", "") for b in system)}] if system else []) + msgs
        sp = sampling_params({"max_tokens": body["max_tokens"], "temperature": body.get("temperature", 1.0),
                              "top_p": body.get("top_p", 1.0), "top_k": body.get("top_k", 0),
                              "stop": body.get("stop_sequences")})
        thinking = (body.get("thinking") or {}).get("type") == "enabled"
        ids = encode(render_chat(chat_msgs, None, thinking))
        self._prompt_ok(ids, sp)
        mid = f"msg_{uuid.uuid4().hex[:24]}"
        stop_map = {"stop": "end_turn", "length": "max_tokens"}
        if not body.get("stream"):
            res = generate(ids, sp)
            stop_reason = stop_map.get(res["finish"], "end_turn")
            if res["finish"] == "stop" and sp["stop"] and res["text"] != canned_text(_h(tuple(ids))):
                stop_reason = "stop_sequence"
            content = []
            if thinking:
                content.append({"type": "thinking", "thinking": "Let me think.", "signature": ""})
            content.append({"type": "text", "text": res["text"]})
            return self._send(200, {"id": mid, "type": "message", "role": "assistant", "model": ST.args.served_name,
                                    "content": content, "stop_reason": stop_reason, "stop_sequence": None,
                                    "usage": {"input_tokens": len(ids), "output_tokens": len(res["tokens"]),
                                              "cache_read_input_tokens": res["cached"]}})
        self._start_sse()
        self._sse({"type": "message_start", "message": {
            "id": mid, "type": "message", "role": "assistant", "model": ST.args.served_name, "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": len(ids), "output_tokens": 0}}},
            "message_start")
        self._sse({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                  "content_block_start")

        def on_token(tok, lp):
            self._sse({"type": "content_block_delta", "index": 0,
                       "delta": {"type": "text_delta", "text": tok_str(tok)}}, "content_block_delta")

        res = generate(ids, sp, on_token=on_token)
        self._sse({"type": "content_block_stop", "index": 0}, "content_block_stop")
        self._sse({"type": "message_delta", "delta": {"stop_reason": stop_map.get(res["finish"], "end_turn"),
                                                       "stop_sequence": None},
                   "usage": {"output_tokens": len(res["tokens"])}}, "message_delta")
        if not ST.fault("anthropic_bad_events"):
            self._sse({"type": "message_stop"}, "message_stop")
        self._end_chunks()

    # -- tokenizer ------------------------------------------------------
    def _tokenize(self, body):
        text = body.get("prompt", body.get("text"))
        if not isinstance(text, str):
            raise BadRequest("prompt must be a string")
        ids = encode(text)
        return self._send(200, {"tokens": ids, "count": len(ids), "max_model_len": ST.args.max_model_len})  # inferground shape

    def _detokenize(self, body):
        toks = body.get("tokens")
        if not isinstance(toks, list) or not all(isinstance(t, int) for t in toks):
            raise BadRequest("tokens must be a list of ints")
        text = decode(toks)
        if ST.fault("tokenize_mismatch"):
            text = text[::-1]
        return self._send(200, {"text": text})

    def _metrics(self) -> str:
        c = ST.counters
        rss = 0
        try:
            with open("/proc/self/status") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        rss = int(line.split()[1]) * 1024
        except OSError:
            pass
        fds = len(os.listdir("/proc/self/fd")) if os.path.isdir("/proc/self/fd") else 0
        lines = [
            f"process_resident_memory_bytes {rss}",
            f"process_open_fds {fds}",
            f"inferground:num_running_reqs {ST.active}",
            f"inferground:num_queue_reqs {max(0, ST.active - ST.running_now)}",
            f'vllm:num_requests_waiting{{engine="0"}} {0 if ST.fault("waiting_zero") else max(0, ST.active - ST.running_now)}',
            f'vllm:kv_cache_usage_perc{{engine="0"}} {(2.0 if ST.fault("usage_over_one") else 0.5) if ST.active else 0}',
            f"inferground:client_disconnects_total {c['client_disconnects_total']}",
            f"inferground:aborted_requests_total {c['aborted_total']}",
            f"testkit_fake_max_active {ST.max_active}",
            f"inferground:requests_total {c['requests_total']}",
            f"inferground_prompt_tokens_total {c['prompt_tokens_total']}",
            f"inferground_generation_tokens_total {c['generation_tokens_total']}",
            f'inferground_cached_tokens_total{{source="device"}} {c["cached_device"]}',
            f'inferground_cached_tokens_total{{source="host"}} {c["cached_host"]}',
            f'inferground_cached_tokens_total{{source="storage"}} {c["cached_storage"]}',
            f"inferground_evicted_tokens_total {c['evicted_tokens_total']}",
            f"inferground_rejected_requests_total {c['rejected_total']}",
        ]
        if ST.args.sglang_worker:
            # SGLang's acceptance counters (AgentX's reading): AL = 1 + (generation - requests - verify) / verify,
            # simulated at 3.5; sglang-router's own /metrics has none of them
            n, g = c["requests_total"], c["generation_tokens_total"]
            lines += [f"sglang:num_requests_total {n}", f"sglang:generation_tokens_total {g}",
                      f"sglang:spec_verify_calls_total {round(max(g - n, 0) / 3.5)}"]
        return "\n".join(lines) + "\n"


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 1024


def _watch_worker(httpd):
    while True:
        time.sleep(0.5)
        if ST.worker and ST.worker.poll() is not None and not ST.draining:
            ST.failed = True
            time.sleep(2.0)
            os._exit(3)


def _escape_child(pidfile=None):
    pid = os.fork()
    if pid == 0:
        os.setsid()
        if os.fork() != 0:
            os._exit(0)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if pidfile:
            Path(pidfile).write_text(str(os.getpid()))
        for fd in (0, 1, 2):
            try:
                os.close(fd)
            except OSError:
                pass
        while True:
            time.sleep(3600)
    os.waitpid(pid, 0)


def _retitled_child(mode: str, pidfile: str | None) -> None:
    """A child that, like a process after setproctitle, carries neither the run marker nor its own
    command line, and ignores SIGTERM; it outlives this server unless the leftover check finds it."""
    env = {k: v for k, v in os.environ.items() if k != "TESTKIT_RUN_ID"}
    code = "import signal,time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\nwhile True: time.sleep(3600)"
    pre = os.setsid if mode == "session" else (lambda: os.setpgid(0, 0))
    p = subprocess.Popen(["fake::scheduler", "-c", code], executable=sys.executable, env=env,
                         preexec_fn=pre, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if pidfile:
        Path(pidfile).write_text(str(p.pid))


def main(argv=None):
    global ST
    ap = argparse.ArgumentParser(description="testkit fake OpenAI/Anthropic server (CPU)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--served-name", default="fake-model")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--max-running", type=int, default=8)
    ap.add_argument("--max-queued", type=int, default=56)
    ap.add_argument("--token-delay-ms", type=float, default=2.0)
    ap.add_argument("--device-cache-pages", type=int, default=65536)
    ap.add_argument("--host-cache-pages", type=int, default=1 << 20)
    ap.add_argument("--image-cache", choices=("off", "request", "text_prefix"), default="off",
                    help="off: image requests bypass the prefix cache; request: they use it, namespaced by their "
                         "images; text_prefix: only the text before their first image")
    ap.add_argument("--uncached-tail", type=int, default=1,
                    help="the last N prompt tokens never hit the prefix cache (default 1, the token that is computed)")
    ap.add_argument("--disk-dir", "--kv-disk-cache-dir", dest="disk_dir", default=None)
    ap.add_argument("--kv-disk-cache-size", default=None)
    ap.add_argument("--kv-host-cache-size", default=None,
                    help="the host tier, off by default (as on every model served): a non-zero size or auto turns it "
                         "on with --host-cache-pages pages")
    ap.add_argument("--thinking-default", action="store_true", default=True)
    ap.add_argument("--no-thinking-default", dest="thinking_default", action="store_false")
    ap.add_argument("--shutdown-timeout", type=float, default=30.0)
    ap.add_argument("--fault", action="append", default=[])
    ap.add_argument("--no-prefix-cache", action="store_true",
                    help="no cross-request prefix cache (lookups miss, nothing is inserted); reported in /get_server_info")
    ap.add_argument("--wrap-token-ids", action="store_true",
                    help="accept any prompt token id a real vocabulary can hold (below 2**24), reduced mod the "
                         "fake's vocabulary (a real model's token-id corpus); larger ids stay out of range")
    ap.add_argument("--escape-child", action="store_true",
                    help="double-fork a session-less child that ignores SIGTERM (like an engine core that "
                         "leaves the process group); exercises marker-based clean-up")
    ap.add_argument("--escape-pidfile", default=None, help="write the escaped child's pid here")
    ap.add_argument("--sglang-worker", action="store_true",
                    help="answer like an SGLang worker behind sglang-router: /server_info (disable_radix_cache) and /model_info")
    ap.add_argument("--model-path", default="", help="model and tokenizer path reported with --sglang-worker")
    ap.add_argument("--no-health-generate", action="store_true", help="behave like a server without /health_generate")
    ap.add_argument("--retitled-child", choices=("group", "session"), default=None,
                    help="start a child that rewrites its environment and title (no run marker, as setproctitle "
                         "leaves SGLang's scheduler) and ignores SIGTERM; 'group': own process group in the "
                         "server's session, 'session': a session of its own (exercises the leftover check)")
    ap.add_argument("--retitled-pidfile", default=None, help="write the retitled child's pid here")
    args = ap.parse_args(argv)
    host = (args.kv_host_cache_size or "0").strip().lower()
    if host != "auto" and not re.fullmatch(r"[0-9.]*[1-9][0-9.]*[KMGT]?B?", host, re.I):
        args.host_cache_pages = 0   # host tier off: nothing is kept below the device tier
    ST = State(args)
    if args.escape_child:
        _escape_child(args.escape_pidfile)
    httpd = Server((args.host, args.port), Handler)
    # An SGLang worker with DP attention also binds ports at fixed offsets from --port (the DP
    # handshake at +13, the ZMQ block from +233) and fails on one already taken; the stand-in holds
    # them too, so a rehearsal meets the same collisions.
    held = []
    if args.sglang_worker:
        for off in (13,) + tuple(range(233, 241)):
            s = socket.socket()
            try:
                s.bind((args.host, args.port + off))
                s.listen(1)
            except OSError as e:
                print(f"fake SGLang worker: Address already in use (port {args.port + off}, +{off}): {e}",
                      file=sys.stderr, flush=True)
                httpd.server_close()
                return 1
            held.append(s)
    # A child "worker" so the worker-death path can be exercised. It ends within a second of this server,
    # however the server ends: a test that kills the server outright runs none of its cleanup.
    ST.worker = subprocess.Popen([sys.executable, "-c", f"import os,time\nwhile os.getppid() == {os.getpid()}: time.sleep(1)"])
    if args.retitled_child:
        _retitled_child(args.retitled_child, args.retitled_pidfile)
    threading.Thread(target=_watch_worker, args=(httpd,), daemon=True).start()

    def on_term(signum, frame):
        if ST.fault("shutdown_hang"):
            return
        ST.draining = True

        def drain():
            deadline = time.time() + args.shutdown_timeout
            while ST.active > 0 and time.time() < deadline:
                time.sleep(0.05)
            httpd.shutdown()

        threading.Thread(target=drain, daemon=True).start()

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    try:
        httpd.serve_forever(poll_interval=0.1)
    finally:
        try:
            ST.worker.kill()
            ST.worker.wait(timeout=5)
        except OSError:
            pass
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
