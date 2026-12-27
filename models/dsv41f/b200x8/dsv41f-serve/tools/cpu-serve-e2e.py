#!/usr/bin/env python3
"""CPU end-to-end check of the DSV41F `inferground serve` process model.

Runs a `inferground` built with `model-dsv41f,hw-b200x8,dsv41f-serve/mock-engine`
(no GPU: 8 worker processes run the deterministic mock engine over a
cross-process vote group) against the real HTTP frontend, tokenizer and
template of the release weights view, listening on 127.0.0.1 only.

Cases: greedy completion, 8 concurrent requests, SSE streaming, an odd prompt
length, sampling (temperature, top_p, top_k),
explicit 400s (beyond the model length, out-of-range penalties), logit processors, prefix-cache hits, structured output (json_schema and
regex: the matchers run in the frontend, the mock workers decode greedily
under the masks they read from the shared mask buffer), logprobs, a client
that disconnects mid-stream, graceful SIGTERM, and a killed worker (group
failure: /health 503, non-zero exit). Writes a JSON report and exits non-zero
on any failure.

Usage: cpu-serve-e2e.py BINARY OUT_DIR [WEIGHTS_DIR]
WEIGHTS_DIR (default $DS41F_WEIGHTS_DIR) needs only the HF files: config.json,
tokenizer.json, tokenizer_config.json and the chat template.
"""
import concurrent.futures
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

WEIGHTS_VIEW = None  # set in main()
KERNELS_TOML = Path(__file__).resolve().parents[1] / "kernels.toml"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def request(port, method, path, body=None, timeout=60):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def png_rgb(width, height):
    """A small RGB gradient as a PNG data URL (no imaging library needed)."""
    import base64
    import struct
    import zlib
    rows = b"".join(b"\x00" + bytes((x * 7 + y * 3) % 256 for x in range(width) for _ in range(3)) for y in range(height))
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


def image_chat(model, url, text, max_tokens=4):
    content = ([{"type": "image_url", "image_url": {"url": url}}] if url else []) + [{"type": "text", "text": text}]
    return dict(model=model, messages=[{"role": "user", "content": content}], max_tokens=max_tokens, temperature=0)


def metric(port, pattern):
    """The sum of the /metrics samples whose name and labels match `pattern` (0 if none)."""
    status, body = request(port, "GET", "/metrics")
    if status != 200:
        return -1
    total = 0.0
    for line in body.decode(errors="replace").splitlines():
        if not line.startswith("#") and re.search(pattern, line):
            total += float(line.rsplit(" ", 1)[1])
    return total



def metric_reaches(port, pattern, at_least, timeout=10.0):
    """`metric` once it reaches `at_least`, or its last value after `timeout` s: the ranks report
    their cache counters every 100 ms, so a counter can trail the response that moved it."""
    deadline = time.time() + timeout
    value = metric(port, pattern)
    while value < at_least and time.time() < deadline:
        time.sleep(0.1)
        value = metric(port, pattern)
    return value

def children(pid):
    out = subprocess.run(["ps", "-o", "pid=", "--ppid", str(pid)], capture_output=True, text=True).stdout
    return [int(x) for x in out.split()]


def start(binary, out, tag, extra=()):
    import hashlib
    port = free_port()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    log = (out / f"{tag}.log").open("w")
    cmd = ["nice", "-n", "19", str(binary), "serve", "--model-path", WEIGHTS_VIEW, "--host", "127.0.0.1",
           "--port", str(port), "--cache-dir", str(out / "cache"), *extra]
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.time() + 120
    while time.time() < deadline and proc.poll() is None:
        try:
            if request(port, "GET", "/health", timeout=2)[0] == 200:
                return proc, port
        except OSError:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"{tag}: server not healthy (exit {proc.poll()}); see {out / (tag + '.log')}")


def stop(proc, sig=signal.SIGTERM, wait=30):
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass
    try:
        return proc.wait(timeout=wait)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        return proc.wait(timeout=10)


def main():
    global WEIGHTS_VIEW
    binary, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    WEIGHTS_VIEW = sys.argv[3] if len(sys.argv) > 3 else os.environ["DS41F_WEIGHTS_DIR"]
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    # `serve` checks inferground-kernels/STAMP next to the binary; the mock build
    # needs no artifact, so only the stamp file is provided.
    run_dir = out / "bin"
    (run_dir / "inferground-kernels").mkdir(parents=True)
    shutil.copy2(binary, run_dir / "inferground")
    import hashlib
    (run_dir / "inferground-kernels" / "STAMP").write_text(hashlib.sha256(KERNELS_TOML.read_bytes()).hexdigest()[:16] + "\n")
    binary = run_dir / "inferground"
    report = {"cases": {}}
    ok = True

    def case(name, passed, **info):
        nonlocal ok
        ok &= bool(passed)
        report["cases"][name] = dict(passed=bool(passed), **info)

    # The mixed-load defaults: on in the resolved configuration, and
    # each one turns off from a --config file.
    def resolved(*extra):
        text = subprocess.run([str(binary), "serve", "--model-path", WEIGHTS_VIEW, "--print-config", *extra],
                              capture_output=True, text=True, timeout=60, env=dict(os.environ, CUDA_VISIBLE_DEVICES="")).stdout
        sched = json.loads(text)["scheduler"]
        return {k: sched.get(k) for k in ("alloc_pool_geometric_min_mb", "short_prompt_max", "producer_after_tail")}
    off_config = out / "mixed-load-off.toml"
    off_config.write_text("[scheduler]\nalloc_pool_geometric_min_mb = 64\nshort_prompt_max = 0\nproducer_after_tail = false\n")
    default, off = resolved(), resolved("--config", str(off_config))
    case("mixed_load_defaults_on_and_overridable",
         default == {"alloc_pool_geometric_min_mb": 1, "short_prompt_max": 2048, "producer_after_tail": True}
         and off == {"alloc_pool_geometric_min_mb": 64, "short_prompt_max": 0, "producer_after_tail": False},
         default=default, off=off)

    # The mixed-load refill defaults: on in the resolved configuration,
    # and each key turns off from a --config file.
    def resolved_refill(*extra):
        text = subprocess.run([str(binary), "serve", "--model-path", WEIGHTS_VIEW, "--print-config", *extra],
                              capture_output=True, text=True, timeout=60, env=dict(os.environ, CUDA_VISIBLE_DEVICES="")).stdout
        sched = json.loads(text)["scheduler"]
        return {k: sched.get(k) for k in ("refill_slots", "producer_slot_reserve", "prefill_gemm_dynamic_m")}
    refill_off = out / "refill-off.toml"
    refill_off.write_text("[scheduler]\nrefill_slots = 0\nproducer_slot_reserve = false\nprefill_gemm_dynamic_m = false\n")
    default, off = resolved_refill(), resolved_refill("--config", str(refill_off))
    case("serving_combination_on_and_overridable",
         default == {"refill_slots": 8, "producer_slot_reserve": True, "prefill_gemm_dynamic_m": True}
         and off == {"refill_slots": 0, "producer_slot_reserve": False, "prefill_gemm_dynamic_m": False},
         default=default, off=off)

    # Prefix affinity: off (threshold 1.0) at the default prefix_cache_mb = 0, on (0.5, derived from
    # the prefix cache) with the cache on, and an explicit threshold wins.
    def router(*extra):
        text = subprocess.run([str(binary), "serve", "--model-path", WEIGHTS_VIEW, "--print-config", *extra],
                              capture_output=True, text=True, timeout=60, env=dict(os.environ, CUDA_VISIBLE_DEVICES="")).stdout
        r = json.loads(text)["router"]
        return round(r["cache_threshold"], 3), r["cache_threshold_source"]
    cache_on, user_set = out / "router-cache-on.toml", out / "router-user.toml"
    cache_on.write_text("[scheduler]\nprefix_cache_mb = 1024\nvision = false\n")
    user_set.write_text("[scheduler]\nprefix_cache_mb = 1024\nrouter_cache_threshold = 0.7\n")
    routes = dict(off=router(), on=router("--config", str(cache_on)), user=router("--config", str(user_set)))
    case("router_affinity_follows_the_prefix_cache",
         routes == {"off": (1.0, "default"), "on": (0.5, "derived"), "user": (0.7, "user")}, routes=routes)

    # The main server runs with the prefix cache on (prefix_cache_mb > 0) and prefix affinity set
    # explicitly (0.5, also the cache-on default): the mock engine always keeps its prefix cache, and
    # the hit cases below rely on a repeat reaching the rank that holds it (least-loaded routing would
    # send it anywhere), so they keep that routing whatever the default.
    # Text only (vision = false): the image-refusal case below needs it.
    main_config = out / "main-server.toml"
    main_config.write_text("[scheduler]\nprefix_cache_mb = 1024\nvision = false\nrouter_cache_threshold = 0.5\n")
    # The host tier is off by default: the main server turns it on (1G) for the host-tier cases.
    proc, port = start(binary, out, "serve", ("--config", str(main_config), "--kv-host-cache-size", "1G"))
    try:
        model = json.loads(request(port, "GET", "/v1/models")[1])["data"][0]["id"]
        prompt = list(range(100, 116))  # 16 tokens
        status, body = request(port, "POST", "/v1/completions",
                               dict(model=model, prompt=prompt, max_tokens=5, temperature=0))
        reply = json.loads(body) if status == 200 else {}
        case("greedy_completion", status == 200 and reply["usage"]["completion_tokens"] <= 5
             and reply["choices"][0]["finish_reason"] in ("length", "stop"), status=status, reply=reply)

        def one(i):
            s, b = request(port, "POST", "/v1/completions", dict(model=model, prompt=prompt, max_tokens=7 + i, temperature=0))
            return s, json.loads(b) if s == 200 else b.decode(errors="replace")
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            replies = list(pool.map(one, range(8)))
        case("concurrent_8", all(s == 200 for s, _ in replies),
             finishes=[r["choices"][0]["finish_reason"] if s == 200 else r for s, r in replies])

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        conn.request("POST", "/v1/completions", json.dumps(dict(model=model, prompt=prompt, max_tokens=6, temperature=0,
                                                                stream=True)), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        events = [l for l in resp.read().decode().splitlines() if l.startswith("data:")]
        conn.close()
        case("stream", resp.status == 200 and events and events[-1].strip() == "data: [DONE]", events=len(events))

        # Any prompt length: an odd length is served; a request beyond the
        # model length is refused explicitly. temperature 0 so the length gate (not
        # the greedy-only gate) answers.
        status, body = request(port, "POST", "/v1/completions",
                               dict(model=model, prompt=prompt + [5], max_tokens=4, temperature=0))
        case("odd_length_200", status == 200, status=status, body=body.decode(errors="replace")[:200])
        status, body = request(port, "POST", "/v1/completions",
                               dict(model=model, prompt=prompt, max_tokens=1 << 20, temperature=0))
        text = body.decode(errors="replace")
        case("too_long_400", status == 400, status=status, body=text[:200])
        # Temperature / top-p / top-k are served (the mock decodes greedily
        # whatever they are), and so are the logit processors: penalties and
        # min_p reach the engine (the mock's tokens stay), logit_bias of +100 forces a
        # token and -100 bans one, out-of-range values are refused.
        status, body = request(port, "POST", "/v1/completions",
                               dict(model=model, prompt=prompt, max_tokens=4, temperature=0.7, top_p=0.9, top_k=40))
        case("sampling_200", status == 200, status=status, body=body.decode(errors="replace")[:200])
        status, body = request(port, "POST", "/v1/completions",
                               dict(model=model, prompt=prompt, max_tokens=4, temperature=0.7, presence_penalty=0.5,
                                    frequency_penalty=0.3, repetition_penalty=1.2, min_p=0.05))
        case("penalties_min_p_200", status == 200, status=status, body=body.decode(errors="replace")[:200])

        def forced(bias):
            s, b = request(port, "POST", "/v1/completions",
                           dict(model=model, prompt=prompt, max_tokens=6, temperature=0, ignore_eos=True, logit_bias=bias))
            return s, json.loads(b)["choices"][0]["text"] if s == 200 else b.decode(errors="replace")
        detok = lambda ids: json.loads(request(port, "POST", "/detokenize", dict(tokens=ids))[1])["text"]
        status, text = forced({"42": 100})
        case("logit_bias_forces", status == 200 and text == detok([42] * 6), status=status, text=text[:80])
        # The mock's natural tokens are 10..59: banning 10..58 leaves 59 at every position.
        status, text = forced({str(t): -100 for t in range(10, 59)})
        case("logit_bias_bans", status == 200 and text == detok([59] * 6), status=status, text=text[:80])
        status, body = request(port, "POST", "/v1/completions",
                               dict(model=model, prompt=prompt, max_tokens=4, temperature=0.7, repetition_penalty=0.0))
        case("repetition_zero_400", status == 400, status=status, body=body.decode(errors="replace")[:200])

        # Prefix cache: a repeated 1200-token prompt hits the last page boundary at or before 1200 - 144, 1024
        # tokens on the rank that holds it (the router sends a repeat there); another salt does
        # not hit; a prompt too short for a page past the tail block never does.
        def cached(ids, salt=None):
            body = dict(model=model, prompt=ids, max_tokens=2, temperature=0)
            if salt:
                body["cache_salt"] = salt
            s, b = request(port, "POST", "/v1/completions", body)
            return s, (json.loads(b)["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") if s == 200 else None
        long_ids = [1000 + (i * 37) % 90_000 for i in range(1200)]
        first = cached(long_ids)
        again = cached(long_ids)
        salted = cached(long_ids, "tenant-e2e")
        short = cached(long_ids[:200])
        case("prefix_cache_hits", first == (200, 0) and again == (200, 1024) and salted == (200, 0) and short[1] == 0,
             first=first, again=again, salted=salted, short=short)
        # Image input off ([scheduler] vision = false, as the main server runs): an image part is a 400.
        status, body = request(port, "POST", "/v1/chat/completions", image_chat(model, png_rgb(40, 30), "Describe it."))
        case("image_refused_when_vision_off", status == 400 and b"image" in body, status=status, body=body.decode(errors="replace")[:200])

        # A repeat follows the router, not the least-loaded rank (DSV4-Pro 11-23: a backend that
        # ignored the routed rank hit 36/64). R is sent once (its rank caches it); then three
        # streams with other prompts hold ranks busy, so the least-loaded rank is no longer R's;
        # R again must still hit the cap on R's rank, while they run.
        rep_ids = [3000 + (i * 61) % 90_000 for i in range(1200)]
        rep_first = cached(rep_ids)
        holders = []
        for k in range(3):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
            c.request("POST", "/v1/completions", json.dumps(dict(model=model, prompt=[4000 + 97 * k + i for i in range(300)],
                                                                 max_tokens=4000, temperature=0, stream=True, ignore_eos=True)),
                      {"Content-Type": "application/json"})
            r = c.getresponse()
            r.fp.readline()  # admitted and running
            holders.append((c, r))
        rep_again = cached(rep_ids)
        held = [c.sock is not None for c, _ in holders]
        for c, _ in holders:
            c.close()
        case("prefix_cache_repeat_follows_the_router", rep_first == (200, 0) and rep_again == (200, 1024) and all(held),
             first=rep_first, again=rep_again)

        # A capture enters the tree when it is queued, not when its request leaves (oss-cache,
        # 11-22): while A (a new 1200-token prompt, long output) still decodes, B with the same
        # prompt hits the cap. A's stream must still be open when B's reply arrives, else the
        # case proves nothing and fails.
        live_ids = [2000 + (i * 53) % 90_000 for i in range(1200)]
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
        conn.request("POST", "/v1/completions", json.dumps(dict(model=model, prompt=live_ids, max_tokens=4000, temperature=0,
                                                                stream=True, ignore_eos=True)), {"Content-Type": "application/json"})
        live = conn.getresponse()
        live.fp.readline()  # A has its first token: prefilled and captured
        a_done = {}

        def drain():  # read A to its end as it streams, so the end time is when A finished
            while True:
                line = live.fp.readline()
                if not line or line.strip() == b"data: [DONE]":
                    a_done["t"] = time.time()
                    return

        reader = threading.Thread(target=drain)
        reader.start()
        during = cached(live_ids)
        b_done = time.time()
        reader.join(timeout=120)
        conn.close()
        case("prefix_cache_hits_while_the_first_request_runs", during == (200, 1024) and a_done.get("t", 0) > b_done,
             during=during, a_ran_on_s=round(a_done.get("t", 0) - b_done, 3))

        # /flush_cache on an idle server (tier all, the default) empties every rank's device and
        # host tiers: the repeat then reports 0 cached tokens (the perf method's warmup-and-flush
        # relies on it); the host tier alone flushes too (this server turns the host tier on); the disk
        # tier is refused (its directory is cleared with the server stopped).
        flush_status, flush_body = request(port, "POST", "/flush_cache?timeout=10")
        after = cached(long_ids)
        host_status, _ = request(port, "POST", "/flush_cache?tier=host&timeout=10")
        storage_status, _ = request(port, "POST", "/flush_cache?tier=storage")
        case("flush_cache_empties", flush_status == 200 and after == (200, 0) and host_status == 200 and storage_status == 400,
             flush=(flush_status, flush_body.decode(errors="replace")[:120]), after=after, host=host_status, storage=storage_status)

        # Host tier: a device-only flush demotes the cached prefix to host memory, and the repeat
        # hits it there (loaded back), counted under source="host" in /metrics.
        host_ids = [5000 + (i * 71) % 90_000 for i in range(1200)]
        host_first = cached(host_ids)
        device_flush, _ = request(port, "POST", "/flush_cache?tier=device&timeout=10")
        host_again = cached(host_ids)
        host_hits = metric_reaches(port, r'cached_tokens_total\{[^}]*source="host"[^}]*\}', 1024)
        case("host_tier_hits_after_a_device_flush", host_first == (200, 0) and device_flush == 200 and host_again == (200, 1024)
             and host_hits >= 1024, first=host_first, device_flush=device_flush, again=host_again, host_hit_tokens=host_hits)

        # Structured output: /v1/completions takes `json_schema` as a string
        # (and `regex`, `ebnf`); the mock picks the smallest allowed token.
        schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"],
                  "additionalProperties": False}
        status, body = request(port, "POST", "/v1/completions",
                               dict(model=model, prompt=prompt, max_tokens=64, temperature=0, json_schema=json.dumps(schema)))
        reply = json.loads(body) if status == 200 else {}
        text = reply["choices"][0]["text"] if status == 200 else body.decode(errors="replace")
        try:
            value = json.loads(text)
        except ValueError:
            value = None
        case("json_schema", status == 200 and reply["choices"][0]["finish_reason"] == "stop" and isinstance(value, dict)
             and set(value) == {"a"} and type(value["a"]) is int, status=status, text=text[:200])

        pattern = "[0-9]{3}-[a-z]{2}"
        status, body = request(port, "POST", "/v1/completions",
                               dict(model=model, prompt=prompt, max_tokens=32, temperature=0, regex=pattern))
        reply = json.loads(body) if status == 200 else {}
        text = reply["choices"][0]["text"] if status == 200 else body.decode(errors="replace")
        case("regex", status == 200 and re.fullmatch(pattern, text) is not None
             and reply["choices"][0]["finish_reason"] == "stop", status=status, text=text[:200])

        # Constrained requests on every rank at once, mixed with plain ones.
        def constrained(i):
            body = dict(model=model, prompt=prompt, max_tokens=32, temperature=0)
            if i % 2 == 0:
                body["regex"] = pattern
            s, b = request(port, "POST", "/v1/completions", body)
            return s, json.loads(b)["choices"][0]["text"] if s == 200 else b.decode(errors="replace")
        with concurrent.futures.ThreadPoolExecutor(16) as pool:
            replies = list(pool.map(constrained, range(16)))
        case("regex_concurrent_16", all(s == 200 for s, _ in replies)
             and all(re.fullmatch(pattern, t) for i, (_, t) in enumerate(replies) if i % 2 == 0),
             texts=[t[:40] for _, t in replies])

        # Completions logprobs: the integer is the number of alternatives.
        status, body = request(port, "POST", "/v1/completions",
                               dict(model=model, prompt=prompt, max_tokens=6, temperature=0, logprobs=3))
        reply = json.loads(body) if status == 200 else {}
        lp = reply["choices"][0].get("logprobs") if status == 200 else None
        # A stop token counts as output and has its own entry, so the two counts agree on either finish.
        good = (lp is not None and len(lp["tokens"]) == reply["usage"]["completion_tokens"] and len(lp["tokens"]) > 0
            and all(len(top) == 3 and all(v <= 0 for v in top.values()) for top in lp["top_logprobs"])
            and all(v <= 0 for v in lp["token_logprobs"]))
        case("logprobs_top3", status == 200 and good, status=status, logprobs=lp if lp is not None else body.decode(errors="replace")[:200])
        status, body = request(port, "POST", "/v1/completions",
                               dict(model=model, prompt=prompt, max_tokens=4, temperature=0, logprobs=21))
        case("logprobs_over_cap_400", status == 400, status=status, body=body.decode(errors="replace")[:200])
        # Both at once: a constrained request with logprobs.
        status, body = request(port, "POST", "/v1/completions",
                               dict(model=model, prompt=prompt, max_tokens=32, temperature=0, regex=pattern, logprobs=2))
        reply = json.loads(body) if status == 200 else {}
        text = reply["choices"][0]["text"] if status == 200 else body.decode(errors="replace")
        lp = reply["choices"][0].get("logprobs") if status == 200 else None
        # The last entry belongs to the stop token when one ended the request; its text is not shown.
        stopped = status == 200 and reply["choices"][0]["finish_reason"] == "stop"
        shown = lp["tokens"][:-1] if lp is not None and stopped else (lp or {}).get("tokens", [])
        case("regex_with_logprobs", status == 200 and re.fullmatch(pattern, text) is not None and lp is not None
             and "".join(shown) == text and len(lp["tokens"]) == reply["usage"]["completion_tokens"]
             and all(len(top) <= 2 for top in lp["top_logprobs"]),
             status=status, text=text[:200], logprobs=lp)

        # Alternatives a grammar forbids: the engine reports them as -inf, which JSON cannot carry
        # between the processes. On both endpoints, streamed or not, the answer is complete, every
        # value is a number, the forbidden ones are the lowest finite f32, and the server still serves afterwards.
        def constrained_logprobs(chat, stream):
            if chat:
                path = "/v1/chat/completions"
                body = dict(messages=[{"role": "user", "content": "a"}], logprobs=True, top_logprobs=5,
                            response_format=dict(type="json_schema", json_schema=dict(name="r", schema=schema)))
            else:
                path, body = "/v1/completions", dict(prompt=[100], logprobs=5, json_schema=json.dumps(schema))
            s, raw = request(port, "POST", path, dict(model=model, max_tokens=64, temperature=0.7, seed=11, stream=stream, **body))
            raw = raw.decode(errors="replace")
            if s != 200:
                return s, raw[:300], []
            if stream:
                lines = [l[5:].strip() for l in raw.splitlines() if l.startswith("data:")]
                if not lines or lines[-1] != "[DONE]":
                    return s, raw[-300:], []
                chunks = [json.loads(l) for l in lines[:-1]]
            else:
                chunks = [json.loads(raw)]
            text, values = "", []
            for choice in (c for chunk in chunks for c in chunk.get("choices", [])):
                part = choice.get("delta" if stream else "message", {}) if chat else choice
                text += part.get("content" if chat else "text") or ""
                lp = choice.get("logprobs") or {}
                for entry in lp.get("content") or []:
                    values += [entry["logprob"], *(t["logprob"] for t in entry["top_logprobs"])]
                values += lp.get("token_logprobs") or []
                values += [v for top in lp.get("top_logprobs") or [] for v in top.values()]
            return s, text, values

        lowest = -3.4028234663852886e38
        for chat in (False, True):
            for stream in (False, True):
                name = f"json_schema_with_logprobs_{'chat' if chat else 'completions'}_{'stream' if stream else 'whole'}"
                status, text, values = constrained_logprobs(chat, stream)
                try:
                    value = json.loads(text)
                except ValueError:
                    value = None
                after = request(port, "POST", "/v1/completions", dict(model=model, prompt=prompt, max_tokens=3, temperature=0))[0]
                health = request(port, "GET", "/health")[0]
                numbers = bool(values) and all(type(v) in (int, float) and lowest <= v <= 0 for v in values)
                case(name, status == 200 and isinstance(value, dict) and set(value) == {"a"} and numbers and lowest in values
                     and after == 200 and health == 200, status=status, text=text[:300], values=len(values),
                     lowest=sum(v == lowest for v in values), after=after, health=health)

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        conn.request("POST", "/v1/completions", json.dumps(dict(model=model, prompt=prompt, max_tokens=1000, temperature=0,
                                                                stream=True, ignore_eos=True)), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        resp.fp.readline()
        conn.sock.shutdown(socket.SHUT_RDWR)
        conn.close()
        time.sleep(1.0)
        status, body = request(port, "POST", "/v1/completions", dict(model=model, prompt=prompt, max_tokens=3, temperature=0))
        case("disconnect_then_serve", status == 200 and request(port, "GET", "/health")[0] == 200, status=status)

        # A stop signal that reaches a worker directly (the whole process group gets it on Ctrl-C
        # or from a service manager) must not end that worker: the frontend owns shutdown.
        rank_pid = children(proc.pid)[5]
        os.kill(rank_pid, signal.SIGTERM)
        time.sleep(1.0)
        try:
            status = request(port, "POST", "/v1/completions", dict(model=model, prompt=prompt, max_tokens=3, temperature=0))[0]
            health = request(port, "GET", "/health")[0]
        except OSError as err:  # the server went down with the worker
            status, health = repr(err), None
        case("worker_ignores_a_direct_sigterm", status == 200 and health == 200 and os.path.exists(f"/proc/{rank_pid}"),
             status=status, health=health)

        code = stop(proc)
        case("sigterm_exit_0", code == 0, exit=code)
    finally:
        if proc.poll() is None:
            stop(proc, signal.SIGKILL)

    proc, port = start(binary, out, "serve-kill")
    try:
        workers = children(proc.pid)
        os.kill(workers[3], signal.SIGKILL)
        deadline = time.time() + 30
        health = None
        while time.time() < deadline and proc.poll() is None:
            try:
                health = request(port, "GET", "/health", timeout=2)[0]
            except OSError:
                break
            if health == 503:
                break
            time.sleep(0.2)
        code = proc.wait(timeout=60) if proc.poll() is None else proc.returncode
        leftover = [w for w in workers if os.path.exists(f"/proc/{w}")]
        case("worker_killed_group_fails", code not in (0, None) and not leftover, workers=len(workers), health=health,
             exit=code, leftover=leftover)
    finally:
        if proc.poll() is None:
            stop(proc, signal.SIGKILL)

    # Image input on ([scheduler] vision = true) with the prefix cache on: an image chat reaches
    # the rank with its pixels and span (the mock checks the span's ids and logs what arrived),
    # get_server_info reports vision, and image requests bypass the prefix cache while text
    # requests over the same long text hit as usual, interleaved on the same server (prefix affinity
    # set explicitly, 0.5: the text repeat must reach the rank holding its prefix; the default is 1.0).
    vision_on = out / "vision-on.toml"
    vision_on.write_text("[scheduler]\nvision = true\nprefix_cache_mb = 1024\nrouter_cache_threshold = 0.5\n")
    proc, port = start(binary, out, "serve-vision", ("--config", str(vision_on)))
    try:
        model = json.loads(request(port, "GET", "/v1/models")[1])["data"][0]["id"]
        info = json.loads(request(port, "GET", "/get_server_info")[1])
        long_text = " ".join(f"word{i % 97}" for i in range(1500))
        def chat(url):
            s, b = request(port, "POST", "/v1/chat/completions", image_chat(model, url, long_text))
            usage = json.loads(b).get("usage", {}) if s == 200 else {}
            return s, (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0), usage.get("prompt_tokens")
        url = png_rgb(40, 30)
        runs = {"image_1": chat(url), "text_1": chat(None), "image_2": chat(url), "text_2": chat(None), "image_3": chat(url)}
        # Text before the image: the second request hits the text prefix (up to the page boundary
        # before the image), never past it.
        def text_then_image(text):
            body = dict(model=model, messages=[{"role": "user", "content": [{"type": "text", "text": text},
                                                                          {"type": "image_url", "image_url": {"url": url}}]}],
                        max_tokens=4, temperature=0)
            s, b = request(port, "POST", "/v1/chat/completions", body)
            usage = json.loads(b).get("usage", {}) if s == 200 else {}
            return s, (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0), usage.get("prompt_tokens")
        prefix_text = " ".join(f"lead{i % 89}" for i in range(1500))
        runs["text_image_1"] = text_then_image(prefix_text)
        runs["text_image_2"] = text_then_image(prefix_text)
        stop(proc)
    finally:
        if proc.poll() is None:
            stop(proc, signal.SIGKILL)
    arrived = [l for l in (out / "serve-vision.log").read_text().splitlines() if re.search(r"mock rank \d+: request \d+ image at \d+\+\d+ \d+x\d+ from 40x30 ", l)]
    images_ok = all(runs[k][0] == 200 and runs[k][1] == 0 for k in ("image_1", "image_2", "image_3"))
    t1, t2 = runs["text_image_1"], runs["text_image_2"]
    text_prefix_ok = t1[:2] == (200, 0) and t2[0] == 200 and 0 < t2[1] < t2[2] and t2[1] % 128 == 0
    text_ok = runs["text_1"][:2] == (200, 0) and runs["text_2"][0] == 200 and runs["text_2"][1] > 0
    case("image_input_reaches_the_rank_and_caches_only_the_text_before_the_image",
         info.get("capabilities", {}).get("vision") is True and len(arrived) == 5 and images_ok and text_ok and text_prefix_ok
         and runs["image_1"][2] > runs["text_1"][2],
         vision=info.get("capabilities", {}).get("vision"), runs=runs, arrived=arrived)

    # Disk tier across a restart: a prompt served by one server is written through host memory
    # to the shared disk directory; a new server over the same directory (empty device and host
    # tiers) hits it from disk, counted as disk prefetched tokens.
    disk_dir = out / "kv-disk"
    disk_cfg = out / "disk.toml"
    disk_cfg.write_text("[scheduler]\nprefix_cache_mb = 1024\nvision = false\n")
    disk_args = ("--config", str(disk_cfg), "--kv-host-cache-size", "1G", "--kv-disk-cache-dir", str(disk_dir),
                 "--kv-disk-cache-size", "2G")
    disk_ids = [7000 + (i * 83) % 90_000 for i in range(1200)]
    def disk_request(port):
        model = json.loads(request(port, "GET", "/v1/models")[1])["data"][0]["id"]
        s, b = request(port, "POST", "/v1/completions", dict(model=model, prompt=disk_ids, max_tokens=2, temperature=0))
        return s, (json.loads(b)["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") if s == 200 else None
    proc, port = start(binary, out, "serve-disk-1", disk_args)
    try:
        disk_first = disk_request(port)
        deadline = time.time() + 30
        while time.time() < deadline and metric(port, r"dsv41f_prefix_disk_backup_pages_total") <= 0:
            time.sleep(0.2)
        backed = metric(port, r"dsv41f_prefix_disk_backup_pages_total")
        stop(proc)
    finally:
        if proc.poll() is None:
            stop(proc, signal.SIGKILL)
    proc, port = start(binary, out, "serve-disk-2", disk_args)
    try:
        disk_again = disk_request(port)
        prefetched = metric_reaches(port, r"dsv41f_prefix_disk_prefetched_tokens_total", 1024)
        stop(proc)
    finally:
        if proc.poll() is None:
            stop(proc, signal.SIGKILL)
    files = sum(1 for p in disk_dir.rglob("*") if p.is_file()) if disk_dir.exists() else 0
    case("disk_tier_hits_after_a_restart", disk_first == (200, 0) and backed > 0 and disk_again == (200, 1024) and prefetched >= 1024,
         first=disk_first, backed_pages=backed, again=disk_again, prefetched=prefetched, files=files)

    # A disk directory without the host tier: the server warns, leaves the disk tier off and serves.
    no_host_dir = out / "kv-disk-no-host"
    proc, port = start(binary, out, "serve-disk-no-host",
                       ("--config", str(disk_cfg), "--kv-disk-cache-dir", str(no_host_dir), "--kv-disk-cache-size", "2G"))
    try:
        no_host_first, no_host_again = disk_request(port), disk_request(port)
        stop(proc)
    finally:
        if proc.poll() is None:
            stop(proc, signal.SIGKILL)
    warned = "the disk KV tier is off: the disk tier needs the host tier" in (out / "serve-disk-no-host.log").read_text()
    case("a_disk_tier_without_the_host_tier_is_off_with_a_warning",
         warned and no_host_first == (200, 0) and no_host_again == (200, 1024) and not no_host_dir.exists(),
         warned=warned, first=no_host_first, again=no_host_again, dir_exists=no_host_dir.exists())

    # A prefill budget below the default long dispatch: the dispatch follows it above the 32K tier
    # (print-config and the start-up log say so), the 32K tier is as before, and an explicit long
    # dispatch above the budget is refused by both keys' names before any worker starts.
    small = out / "small-budget.toml"
    small.write_text("[scheduler]\nprefill_budget_tokens = 8192\n")
    def small_budget(*extra):
        r = subprocess.run([str(binary), "serve", "--model-path", WEIGHTS_VIEW, "--print-config", "--config", str(small), *extra],
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True, timeout=120)
        return {k: v for k, v in json.loads(r.stdout)["derived"].items() if k.startswith("long_dispatch_rows")}
    shown = {"1m": small_budget(), "128k": small_budget("--max-model-len", "131072"), "32k": small_budget("--max-model-len", "32768")}
    served = {}
    for tag, extra in (("1m", ()), ("32k", ("--max-model-len", "32768"))):
        proc, port = start(binary, out, f"serve-small-budget-{tag}", ("--config", str(small), *extra))
        try:
            served[tag] = disk_request(port)[0]
            stop(proc)
        finally:
            if proc.poll() is None:
                stop(proc, signal.SIGKILL)
        served[tag + "_log"] = [l for l in (out / f"serve-small-budget-{tag}.log").read_text().splitlines() if "long_dispatch_rows" in l]
    above = out / "long-dispatch-above-budget.toml"
    above.write_text("[scheduler]\nprefill_budget_tokens = 4096\nlong_dispatch_rows = 8192\n")
    r = subprocess.run([str(binary), "serve", "--model-path", WEIGHTS_VIEW, "--host", "127.0.0.1", "--port", str(free_port()),
                        "--cache-dir", str(out / "cache"), "--config", str(above)],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True, timeout=120)
    def lowered(length):
        return {"long_dispatch_rows": 8192, "long_dispatch_rows_source": "auto",
                "long_dispatch_rows_basis": f"the default 16384 is above prefill_budget_tokens 8192, max_model_len {length}"}
    case("a_long_dispatch_follows_a_small_prefill_budget",
         shown == {"1m": lowered(1048576), "128k": lowered(131072), "32k": {}}
         and (served["1m"], served["32k"]) == (200, 200) and len(served["1m_log"]) == 1 and not served["32k_log"]
         and r.returncode != 0 and "long_dispatch_rows (8192) is above prefill_budget_tokens (4096)" in r.stderr and "worker rank" not in r.stderr,
         shown=shown, served=served, refused=r.stderr[-400:])

    # persistent_jit (on by default; set here explicitly): the writable JIT roots sit in
    # <--cache-dir>/dsv41f/serve-jit, survive a restart, and jit_compiles_at_serve counts
    # only what a launch added.
    config = out / "persistent-jit.toml"
    config.write_text("[scheduler]\npersistent_jit = true\n")
    counts, roots = [], []
    for launch in range(2):
        tag = f"serve-pjit-{launch}"
        proc, port = start(binary, out, tag, ("--config", str(config)))
        try:
            roots = sorted((out / "cache").glob("dsv41f/serve-jit/dg-jit/cache"))
            if launch == 0 and roots:
                (roots[0] / "sm100_bf16_gemm.0123").mkdir()  # what a mid-serve compile leaves
            code = stop(proc)
        finally:
            if proc.poll() is None:
                stop(proc, signal.SIGKILL)
        lines = [l for l in (out / f"{tag}.log").read_text().splitlines() if "jit_compiles_at_serve" in l]
        counts.append((code, lines))
    case("persistent_jit_counts_new_entries_only", len(roots) == 1 and (roots[0] / "sm100_bf16_gemm.0123").is_dir()
         and counts[0][0] == 0 and len(counts[0][1]) == 1 and "jit_compiles_at_serve 1 (sm100_bf16_gemm.0123)" in counts[0][1][0]
         and counts[1][0] == 0 and not counts[1][1], roots=[str(r) for r in roots], launches=counts)

    # The allocation pool by tier: `serve --print-config` reads back
    # the value in effect under "derived", and the start-up line names the value, the length and
    # prefix cache and vision it was picked from, and its source: 46080 on the 32K tier (an
    # explicit --max-model-len 32768) with the cache and vision off, 40960 otherwise (the default
    # is the 1M tier, and vision is on by default). The hot-block reserve beside it: 20480 only on
    # the measured launch (the 1M tier, the cache off, vision on, a 40960 pool from any source), 0
    # on every other; an exported DS41F_ALLOC_POOL_KEEP_HOT_MB wins.
    def derived(extra=(), extra_env=None, config=None):
        args = [str(binary), "serve", "--model-path", WEIGHTS_VIEW, "--print-config", *extra]
        if config is not None:
            path = out / f"alloc-pool-{len(list(out.glob('alloc-pool-*.toml')))}.toml"
            path.write_text(config)
            args += ["--config", str(path)]
        r = subprocess.run(args, capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", **(extra_env or {})))
        if r.returncode != 0:
            return {"exit": r.returncode, "stderr": r.stderr[-400:]}
        return json.loads(r.stdout).get("derived")
    def pool(mb, source, basis, hot=0, hot_source="auto"):
        # The reserve's basis: the same launch values without the tier comparison, and the pool.
        hot_basis = basis.replace(" <= 32768", "").replace(" > 32768", "") + f", alloc_pool_mb {mb}"
        return {"alloc_pool_mb": mb, "alloc_pool_mb_source": source, "alloc_pool_mb_basis": basis,
                "alloc_pool_keep_hot_mb": hot, "alloc_pool_keep_hot_mb_source": hot_source,
                "alloc_pool_keep_hot_mb_basis": hot_basis}
    cache_on = "[scheduler]\nprefix_cache_mb = 1024\n"
    vision = "[scheduler]\nvision = true\n"
    shown = {
        "no_arguments": derived(),
        "128k": derived(("--max-model-len", "131072")),
        "1m": derived(("--max-model-len", "1048576")),
        "prefix_cache_on": derived(config=cache_on),
        "user": derived(config="[scheduler]\nalloc_pool_mb = 61440\n"),
        "env": derived(extra_env={"DS41F_ALLOC_POOL_MB": "50000"}),
        "text_only": derived(config="[scheduler]\nvision = false\n"),
        "text_only_32k": derived(("--max-model-len", "32768"), config="[scheduler]\nvision = false\n"),
        "vision_32k": derived(("--max-model-len", "32768"), config=vision),
        "vision_128k": derived(("--max-model-len", "131072"), config=vision),
        "vision_prefix_cache_on": derived(config=vision + "prefix_cache_mb = 1024\n"),
        "user_40960": derived(config="[scheduler]\nalloc_pool_mb = 40960\n"),
        "env_40960": derived(extra_env={"DS41F_ALLOC_POOL_MB": "40960"}),
        "keep_hot_env_off": derived(extra_env={"DS41F_ALLOC_POOL_KEEP_HOT_MB": "0"}),
        "keep_hot_env_32k": derived(("--max-model-len", "32768"), extra_env={"DS41F_ALLOC_POOL_KEEP_HOT_MB": "8192"}),
    }
    want = {
        "no_arguments": pool(40960, "auto", "max_model_len 1048576 > 32768, prefix_cache_mb 0, vision true", hot=20480),
        "text_only": pool(40960, "auto", "max_model_len 1048576 > 32768, prefix_cache_mb 0, vision false"),
        "text_only_32k": pool(46080, "auto", "max_model_len 32768 <= 32768, prefix_cache_mb 0, vision false"),
        "128k": pool(40960, "auto", "max_model_len 131072 > 32768, prefix_cache_mb 0, vision true"),
        "1m": pool(40960, "auto", "max_model_len 1048576 > 32768, prefix_cache_mb 0, vision true", hot=20480),
        "prefix_cache_on": pool(40960, "auto", "max_model_len 1048576 > 32768, prefix_cache_mb 1024, vision true"),
        "user": pool(61440, "user", "max_model_len 1048576, prefix_cache_mb 0, vision true"),
        "env": pool(50000, "env", "max_model_len 1048576, prefix_cache_mb 0, vision true"),
        "vision_32k": pool(40960, "auto", "max_model_len 32768 <= 32768, prefix_cache_mb 0, vision true"),
        "vision_128k": pool(40960, "auto", "max_model_len 131072 > 32768, prefix_cache_mb 0, vision true"),
        "vision_prefix_cache_on": pool(40960, "auto", "max_model_len 1048576 > 32768, prefix_cache_mb 1024, vision true"),
        "user_40960": pool(40960, "user", "max_model_len 1048576, prefix_cache_mb 0, vision true", hot=20480),
        "env_40960": pool(40960, "env", "max_model_len 1048576, prefix_cache_mb 0, vision true", hot=20480),
        "keep_hot_env_off": pool(40960, "auto", "max_model_len 1048576 > 32768, prefix_cache_mb 0, vision true", hot=0, hot_source="env"),
        "keep_hot_env_32k": pool(40960, "auto", "max_model_len 32768 <= 32768, prefix_cache_mb 0, vision true", hot=8192, hot_source="env"),
    }
    # The launches above: the main server with the prefix cache on, the persistent_jit ones with
    # the default configuration.
    def pool_lines(tag):
        return [l for l in (out / f"{tag}.log").read_text().splitlines()
                if "dsv41f alloc_pool_mb" in l or "dsv41f alloc_pool_keep_hot_mb" in l]
    lines = {"cache_on": pool_lines("serve"), "default": pool_lines("serve-pjit-0"), "vision": pool_lines("serve-vision")}
    hot_off = "inferground: dsv41f alloc_pool_keep_hot_mb = 0 (auto: off, measured only at max_model_len 1048576, prefix_cache_mb 0, vision true, alloc_pool_mb 40960; "
    want_lines = {
        "cache_on": ["inferground: dsv41f alloc_pool_mb = 40960 (auto: max_model_len 1048576 > 32768, prefix_cache_mb 1024, vision false)",
                     hot_off + "max_model_len 1048576, prefix_cache_mb 1024, vision false, alloc_pool_mb 40960)"],
        "default": ["inferground: dsv41f alloc_pool_mb = 40960 (auto: max_model_len 1048576 > 32768, prefix_cache_mb 0, vision true)",
                    "inferground: dsv41f alloc_pool_keep_hot_mb = 20480 (auto: the measured launch, max_model_len 1048576, prefix_cache_mb 0, vision true, alloc_pool_mb 40960; kept beyond alloc_pool_mb)"],
        "vision": ["inferground: dsv41f alloc_pool_mb = 40960 (auto: max_model_len 1048576 > 32768, prefix_cache_mb 1024, vision true)",
                   hot_off + "max_model_len 1048576, prefix_cache_mb 1024, vision true, alloc_pool_mb 40960)"],
    }
    case("alloc_pool_follows_tier_and_cache", shown == want and lines == want_lines, derived=shown, log_lines=lines)

    report["verdict"] = "PASS" if ok else "FAIL"
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v["passed"] for k, v in report["cases"].items()} | {"verdict": report["verdict"]}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
