"""Helpers shared by suites. Nothing here may name a model."""

from __future__ import annotations

import math

from testkit.bench import loadgen
from testkit.client import set_dotted


def toggle_value(ctx, on: bool):
    """The value the reasoning toggle takes: true / false, or the profile's reasoning.toggle_on /
    toggle_off for a template whose switch takes other values (an effort name, say)."""
    key = "model.reasoning.toggle_on" if on else "model.reasoning.toggle_off"
    value = ctx.model.get(key)
    return on if value is None else value


def thinking_kwargs(ctx, on: bool) -> dict:
    toggle = ctx.model.get("model.reasoning.toggle")
    body: dict = {}
    if toggle:
        set_dotted(body, toggle, toggle_value(ctx, on))
    return body


def no_think(ctx) -> dict:
    """Extra body that disables thinking where the profile has a toggle."""
    return thinking_kwargs(ctx, False)


def chat_item(ctx, messages, *, keep_text=True, stream=False, **kw) -> dict:
    body = ctx.client.chat_body(messages, stream=True if stream else None, **kw)
    return {"path": "/v1/chat/completions", "body": body, "keep_text": keep_text, "stream": stream}


def server_capacity(ctx) -> int | None:
    """Requests the server admits at once (running + waiting) before it answers 503 (memoised).

    In order: the recipe's or the run's `server.max_inflight`; the in-flight limit /get_server_info
    reports (`max_in_flight_requests`); else max_running + max_queued, which overstates the limit of
    a server whose queue bound counts the running requests too. ctx.shared["capacity_source"] says
    which one was used."""
    if "capacity" not in ctx.shared:
        cap, src = None, None
        conf = ctx.options.get("server.max_inflight") or ctx.model.get("server.max_inflight")
        if conf:
            cap, src = int(conf), "configured server.max_inflight"
        else:
            try:
                info = ctx.client.get("/get_server_info").json()
                inflight = info.get("max_in_flight_requests")
                run, queued = info.get("max_running_requests"), info.get("max_queued_requests")
                caps = info.get("capabilities") or {}
                if run is None and isinstance(caps.get("max_running_per_rank"), int):
                    run = caps["max_running_per_rank"] * int(caps.get("dp_ranks") or 1)  # the server's declared capabilities
                if isinstance(inflight, int) and inflight > 0:
                    cap, src = inflight, "server_info max_in_flight_requests"
                elif isinstance(run, int) and isinstance(queued, int) and run > 0:
                    cap, src = run + queued, "server_info max_running_requests + max_queued_requests"
            except Exception:  # noqa: BLE001
                cap, src = None, None
        ctx.shared["capacity"] = cap
        ctx.shared["capacity_source"] = src
    return ctx.shared["capacity"]


def run_items(ctx, items, *, concurrency=None, name="batch", total=None, deadline_s=None, timeout=None) -> dict:
    conc = concurrency or int(ctx.model.get("correctness.concurrency", 0) or ctx.hw.get("load.correctness_concurrency", 64))
    cap = server_capacity(ctx)
    if cap:
        conc = min(conc, cap)  # functional runs must not trip admission control
    procs = int(ctx.hw.get("load.client_procs", 8))
    spec = loadgen.LoadSpec(ctx.client.base_url, items, concurrency=min(conc, max(1, len(items) if total is None else total)),
                            procs=procs, out_dir=str(ctx.art_dir / "load" / name), api_key=ctx.client.api_key,
                            total=total, deadline_s=deadline_s, timeout=timeout or ctx.client.timeout)
    res = loadgen.run(spec)
    return res


def texts(res) -> list:
    """Engine-neutral greedy outputs (see client.comparable) of a load result."""
    from testkit.client import comparable

    return [comparable(r.get("text")) if r.get("ok") else None for r in res["records"]]


def always_thinks(ctx) -> bool:
    """The model has no thinking switch and always reasons (profile: reasoning.default_on, no toggle)."""
    return bool(ctx.model.get("model.reasoning.default_on")) and not ctx.model.get("model.reasoning.toggle")


def agreement(a: list, b: list) -> tuple[float, int, list[int]]:
    """Fraction of positions where both outputs exist and are identical."""
    n = min(len(a), len(b))
    pairs = [(x, y) for x, y in zip(a[:n], b[:n])]
    valid = [i for i, (x, y) in enumerate(pairs) if x is not None and y is not None]
    if not valid:
        return 0.0, 0, []
    diff = [i for i in valid if pairs[i][0] != pairs[i][1]]
    return (len(valid) - len(diff)) / len(valid), len(valid), diff


def wilson_lower(p: float, n: int, z: float = 1.96) -> float:
    """Lower end of the Wilson score interval: 'the lower bound' of an observed rate."""
    if n == 0:
        return 0.0
    den = 1 + z * z / n
    centre = p + z * z / (2 * n)
    rad = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - rad) / den)


def failed(res) -> list:
    return [r for r in res["records"] if not r.get("ok")]


def _postsampling_logprobs(runs: dict) -> str | None:
    """Why chosen-token logprobs are not the model's log_softmax, or None: every chosen token at 0.0
    (a one-hot distribution, as an engine that reports logprobs after greedy sampling returns), or a
    candidate at a sentinel <= -1000 (a masked logit, not a probability)."""
    chosen = [lp for seq in runs.values() for _, lp, _ in (seq or [])]
    if not chosen:
        return None
    if len(chosen) >= 32 and all(lp == 0.0 for lp in chosen):
        return f"all {len(chosen)} chosen-token logprobs are 0.0 (a one-hot, post-sampling distribution)"
    low = [v for seq in runs.values() for _, _, tops in (seq or []) for _, v in (tops or []) if v is not None and v <= -1000]
    if low:
        return f"{len(low)} candidate logprobs <= -1000 (e.g. {low[0]}): masked logits, not log_softmax"
    return None


def _logprob_error(a: dict, b: dict):
    """(MAE, max abs error, top-1 match, positions) of chosen-token logprobs on the common greedy
    prefix of each item (pure Python: the api suite uses it without numpy / scipy)."""
    errs, top1, total = [], 0, 0
    for pid, seq_a in a.items():
        seq_b = b.get(pid) or []
        for (ta, la, tops_a), (tb, lb, tops_b) in zip(seq_a, seq_b):
            if ta != tb:
                break  # compare only the common greedy prefix
            errs.append(abs(la - lb))
            total += 1
            if tops_a and tops_b and tops_a[0][0] == tops_b[0][0]:
                top1 += 1
    return (sum(errs) / len(errs) if errs else None, max(errs) if errs else None,
            (top1 / total) if total else None, total)


# ---------------------------------------------------------------------------
# images for the vision paths of the stability and cache suites

IMAGE_QUESTIONS = ("Describe the image briefly.", "What is shown here?", "List the main objects in this picture.")


def _synthetic_png(w: int, h: int, shade: int) -> bytes:
    """A w x h RGB PNG of horizontal bands (no imaging library needed)."""
    import struct
    import zlib

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    rows = b"".join(b"\x00" + bytes(((y * 7 + shade) % 256, (y * 3 + 2 * shade) % 256, shade % 256)) * w
                    for y in range(h))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b""))


def vision_images(ctx, k: int = 16) -> list[dict]:
    """k images {mime, b64} for the vision load, smallest to largest. vision.test_images names the
    source: a dataset with an image_1 column (default mmmu-validation: the image bytes only, never its
    questions), the k picked evenly over the size order so the largest image is always among them;
    "synthetic" builds PNGs in code (the CPU fake)."""
    import base64

    memo = ctx.shared.setdefault("vision_images", {})
    if k in memo:
        return memo[k]
    src = ctx.model.get("vision.test_images", "mmmu-validation")
    if src == "synthetic":
        sides = [32 + (1024 - 32) * i // max(1, k - 1) for i in range(k)]
        out = [{"mime": "image/png", "b64": base64.b64encode(_synthetic_png(s, max(16, s * 3 // 4), i * 37)).decode()}
               for i, s in enumerate(sides)]
    else:
        rows = [r["image_1"] for r in ctx.data.jsonl(src) if r.get("image_1")]
        rows.sort(key=lambda im: (len(im["b64"]), im["b64"][:64]))
        out = [rows[round(i * (len(rows) - 1) / max(1, k - 1))] for i in range(k)]
    memo[k] = out
    return out


def image_content(text: str, image: dict) -> list[dict]:
    """OpenAI content parts: the text, then the image as a data URL."""
    return [{"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": f"data:{image['mime']};base64,{image['b64']}"}}]


# ---------------------------------------------------------------------------
# the host-memory KV tier: off by default on every model, so a case that needs it turns it on itself

HOST_SIZE_FLAG = "--kv-host-cache-size"


def _host_size_arg(argv: list[str]) -> str | None:
    """The last --kv-host-cache-size value in launch arguments, or None."""
    val = None
    for i, a in enumerate(argv):
        if a == HOST_SIZE_FLAG and i + 1 < len(argv):
            val = argv[i + 1]
        elif a.startswith(HOST_SIZE_FLAG + "="):
            val = a.split("=", 1)[1]
    return val


def _config_host_size(argv: list[str]) -> str | None:
    """The kv-host-cache-size key of the --config file in launch arguments, or None (no file, no key,
    or a file testkit cannot read)."""
    from testkit import tomlcompat
    from testkit.launch import split_config_arg

    try:
        _, path = split_config_arg(argv)
        val = tomlcompat.load_path(path).get("kv-host-cache-size") if path else None
    except Exception:  # noqa: BLE001
        return None
    return None if val is None else str(val)


def _launch_host_size(argv: list[str]) -> str | None:
    """The host-tier size a launch asks for: --kv-host-cache-size on the command line wins (as in serve),
    else the kv-host-cache-size key of its --config file, else None."""
    val = _host_size_arg(argv)
    return val if val is not None else _config_host_size(argv)


def _host_size_on(val: str | None) -> bool:
    from testkit.profiles import parse_size

    if val is None:
        return False
    if val.strip().lower() == "auto":
        return True
    try:
        return parse_size(val.strip()) > 0
    except ValueError:
        return False


def host_tier_args(ctx) -> tuple[list[str], list[str]] | None:
    """(extra args, option names to drop) that relaunch a server testkit launched with the host-memory
    KV tier on, or None when nothing is to change: the launch already turns it on (--kv-host-cache-size
    on the command line, or the kv-host-cache-size key of its --config file), or testkit did not launch
    the server (launch=external: the tier as served). The size is [cache] host_args,
    by default --kv-host-cache-size <hw.kv_host_cache>; an engine whose host tier also needs a switch in
    its serve config names it in [cache] host_config, merged into the launch's --config."""
    srv = getattr(ctx, "server", None)
    if srv is None:
        return None
    argv = srv.argv()
    if _host_size_on(_launch_host_size(argv)):
        return None
    args = [str(a) for a in (ctx.model.get("cache.host_args") or
                             [HOST_SIZE_FLAG, str(ctx.hw.get("hw.kv_host_cache", "64G"))])]
    drop = [HOST_SIZE_FLAG]
    cfg = ctx.model.get("cache.host_config")
    if cfg:
        from pathlib import Path

        from testkit.launch import merged_serve_config, split_config_arg
        from testkit.suites.perf_mix import engine_binary_launch

        if engine_binary_launch(argv):
            _, existing = split_config_arg(argv)
            path = Path(srv.log_dir) / "serve-config-host-tier.toml"
            args += merged_serve_config(cfg, ["--config", existing] if existing else [], path)
            drop.append("--config")
    return args, drop


def host_tier_restart(ctx, more: list[str] | None = None) -> tuple[list[str], list[str]] | None:
    """Relaunch a managed server with the host tier on (plus `more` arguments, e.g. the disk tier's) and
    record how the tier was set (metric host_tier). Returns the launch to restore after the case, or
    None when the server was not relaunched."""
    h = host_tier_args(ctx)
    extra, drop = (h if h else ([], []))
    extra = extra + list(more or [])
    if h:
        ctx.rec.metric("host_tier", " ".join(h[0][:2]))
    else:
        ctx.rec.metric("host_tier", "as launched" if getattr(ctx, "server", None) else "as served (launch=external)")
    if not extra:
        return None
    restore = list(ctx.server.extra_args), list(ctx.server.drop_args)
    ctx.restart(restore[0] + extra, restore[1] + drop)
    return restore


def host_tier_bytes(ctx) -> int:
    """Host-tier size of the server as now launched: its --kv-host-cache-size (or its --config file's
    kv-host-cache-size) when that is a size, otherwise (auto, external server) hw.kv_host_cache."""
    from testkit.profiles import parse_size

    srv = getattr(ctx, "server", None)
    val = _launch_host_size(srv.argv()) if srv is not None else None
    try:
        if val is not None and val.strip().lower() != "auto":
            return parse_size(val.strip())
    except ValueError:
        pass
    return parse_size(ctx.hw.get("hw.kv_host_cache", "0"))
