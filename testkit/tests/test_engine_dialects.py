"""Engine dialects of a reference run: the DP rank a request is pinned to (SGLang: body field, vLLM:
X-data-parallel-rank header, through Client and the load generator alike), and speculation off
by removing options from the launch command (vLLM has no switch for it)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from testkit.bench import loadgen  # noqa: E402
from testkit.client import HEADERS_KEY, Client, split_headers  # noqa: E402
from testkit.core import InfraError  # noqa: E402
from testkit.launch import ManagedServer, drop_flags  # noqa: E402
from testkit.suites.correctness import spec_off  # noqa: E402


def _capture(client: Client) -> list:
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((dict(req.headers), json.loads(req.content)))
        if json.loads(req.content).get("stream"):
            return httpx.Response(200, stream=httpx.ByteStream(b"data: [DONE]\n\n"))
        return httpx.Response(200, json={"choices": [{"text": "x", "logprobs": None}], "usage": {}})

    client.http = httpx.Client(base_url="http://t", transport=httpx.MockTransport(handler))
    return seen


def test_dp_rank_per_dialect():
    for dialect, in_body, header in (("sglang", 3, None), ("inferground", 3, None), ("vllm", None, "3")):
        c = Client("http://t", dialect=dialect)
        seen = _capture(c)
        c.completion([1, 2], max_tokens=1, routed_dp_rank=3)
        c.stream("/v1/completions", c.completion_body([1], max_tokens=1, stream=True, routed_dp_rank=3))
        for h, body in seen:
            assert body.get("routed_dp_rank") == in_body, (dialect, body)
            assert HEADERS_KEY not in body
            assert h.get("x-data-parallel-rank") == header, (dialect, h)
        assert len(seen) == 2
    # no rank: nothing added anywhere
    c = Client("http://t", dialect="vllm")
    b = c.completion_body([1], max_tokens=1, routed_dp_rank=None)
    assert "routed_dp_rank" not in b and HEADERS_KEY not in b
    # split_headers leaves the caller's body untouched (items are reused across runs)
    b = Client("http://t", dialect="vllm").completion_body([1], routed_dp_rank=0)
    nb, h = split_headers(b)
    assert h == {"X-data-parallel-rank": "0"} and HEADERS_KEY not in nb and HEADERS_KEY in b


def test_dp_rank_header_through_loadgen():
    body = Client("http://t", dialect="vllm").completion_body([1], max_tokens=1, routed_dp_rank=5)
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((dict(req.headers), json.loads(req.content)))
        return httpx.Response(200, json={"choices": [{"text": "x"}], "usage": {"completion_tokens": 1}})

    async def go():
        async with httpx.AsyncClient(base_url="http://t", transport=httpx.MockTransport(handler)) as ac:
            return await loadgen._one(ac, {"path": "/v1/completions", "body": body}, 0, None)

    rec = asyncio.run(go())
    assert rec["ok"], rec
    h, sent = seen[0]
    assert h.get("x-data-parallel-rank") == "5" and HEADERS_KEY not in sent and "routed_dp_rank" not in sent


def test_drop_flags():
    argv = ["vllm", "serve", "/w", "--port", "{port}", "--speculative-config", '{"method": "mtp"}',
            "--enable-prefix-caching", "--speculative-x=1", "-tp", "8"]
    out, removed = drop_flags(argv, ["--speculative-*"])
    assert out == ["vllm", "serve", "/w", "--port", "{port}", "--enable-prefix-caching", "-tp", "8"]
    assert removed == ["--speculative-config", '{"method": "mtp"}', "--speculative-x=1"]
    # a valueless option followed by another option takes nothing with it
    assert drop_flags(["a", "--flag", "--next", "v"], ["--flag"]) == (["a", "--next", "v"], ["--flag"])
    assert drop_flags(["a", "b"], ["--flag"]) == (["a", "b"], [])


def test_managed_server_drop_args(tmp_path):
    s = ManagedServer(["eng", "--port", "{port}", "--speculative-config", "{}"], 1234, tmp_path)
    assert s.argv() == ["eng", "--port", "1234", "--speculative-config", "{}"]
    s.drop_args, s.extra_args = ["--speculative-config"], ["--seed", "1"]
    assert s.argv() == ["eng", "--port", "1234", "--seed", "1"]


def _ctx(dialect, correctness, argv=("eng", "--speculative-config", "{}")):
    model = SimpleNamespace(get=lambda k, d=None: correctness.get(k.split(".", 1)[1], d))
    return SimpleNamespace(dialect=dialect, model=model, server=SimpleNamespace(argv_template=list(argv)))


def test_spec_off_resolution():
    prof = {"spec_off_args": ["--disable-speculative-decoding"],
            "spec_off": {"vllm": {"drop": ["--speculative-config"]}}}
    assert spec_off(_ctx("inferground", prof)) == (["--disable-speculative-decoding"], [])
    assert spec_off(_ctx("vllm", prof)) == ([], ["--speculative-config"])
    with pytest.raises(InfraError, match=r"no \[correctness.spec_off.sglang\]"):
        spec_off(_ctx("sglang", prof))   # never the InferGround flag on another engine
    with pytest.raises(InfraError, match="matches no option"):
        spec_off(_ctx("vllm", prof, argv=("eng", "--port", "1")))   # would compare spec on with itself
    with pytest.raises(InfraError, match="not set"):
        spec_off(_ctx("inferground", {}))


def test_raw_items_limit_and_routing(tmp_path):
    """--set correctness.raw_limit / raw_routed_dp: the first N prompts, prompt j on rank j % dp,
    output length unchanged, and the setup recorded for the cases."""
    from testkit.suites.correctness import _raw_items

    prompts = [[i, i + 1] for i in range(20)]

    class Data:
        def json(self, ds):
            return {"prompts": prompts}

        def excluded(self, ds):
            return set()

    prof = {"perf.official_corpus": "c", "correctness.raw_output_len": 77}
    for dialect in ("sglang", "vllm"):
        ctx = SimpleNamespace(model=SimpleNamespace(get=lambda k, d=None: prof.get(k, d)), data=Data(),
                              quick=False, n=lambda full, quick: full, shared={},
                              options={"correctness.raw_limit": 5, "correctness.raw_routed_dp": 2},
                              client=Client("http://t", dialect=dialect))
        keys, items = _raw_items(ctx)
        assert len(keys) == len(items) == 5
        assert ctx.shared["raw_setup"] == {"raw_limit": 5, "raw_routed_dp": 2}
        for j, it in enumerate(items):
            b = it["body"]
            assert b["max_tokens"] == 77 and b["prompt"] == prompts[j]
            rank = b.get("routed_dp_rank") if dialect == "sglang" else int(b[HEADERS_KEY]["X-data-parallel-rank"])
            assert rank == j % 2, (dialect, j, b)
        ctx.options, ctx.shared = {}, {}
        keys, items = _raw_items(ctx)
        assert len(items) == 20 and ctx.shared["raw_setup"] == {}
        assert all("routed_dp_rank" not in it["body"] and HEADERS_KEY not in it["body"] for it in items)


def test_cross_engine_threshold():
    """not_below_cross_engine: the point value by default, its Wilson 95 % lower bound on request."""
    from testkit.suites.correctness import cross_engine_threshold

    def ctx(prof):
        return SimpleNamespace(model=SimpleNamespace(get=lambda k, d=None: prof.get(k, d)))

    assert cross_engine_threshold(ctx({}), 117 / 504, 504) == (117 / 504, "baseline:sglang~vllm")
    thr, src = cross_engine_threshold(ctx({"correctness.cross_engine_bound": "wilson95"}), 117 / 504, 504)
    assert src.endswith("wilson95") and round(thr, 3) == 0.197, thr
    with pytest.raises(InfraError, match="cross_engine_bound"):
        cross_engine_threshold(ctx({"correctness.cross_engine_bound": "lower"}), 0.5, 10)


def test_cross_engine_agreement_pools_runs():
    """[correctness] cross_engine_runs: SGLang and vLLM runs paired by name, counts summed (default: run a)."""
    from testkit.suites.correctness import cross_engine_agreement

    def ctx(prof):
        return SimpleNamespace(model=SimpleNamespace(get=lambda k, d=None: prof.get(k, d)))

    sgl = {"a": {"k1": "x", "k2": "y", "k3": "z"}, "b": {"k1": "x", "k2": "q", "k3": "z"}}
    vll = {"a": {"k1": "x", "k2": "n", "k3": "n"}, "b": {"k1": "x", "k2": "q", "k3": "z", "k4": "w"}}
    assert cross_engine_agreement(ctx({}), sgl, vll) == (1 / 3, 1, 3, {"a": "1/3"})
    rate, same, n, per = cross_engine_agreement(ctx({"correctness.cross_engine_runs": ["a", "b"]}), sgl, vll)
    assert (same, n, per) == (4, 6, {"a": "1/3", "b": "3/3"}) and rate == 4 / 6
    with pytest.raises(InfraError, match="cross_engine_runs"):
        cross_engine_agreement(ctx({"correctness.cross_engine_runs": ["a", "c"]}), sgl, vll)
    with pytest.raises(InfraError, match="cross_engine_runs"):
        cross_engine_agreement(ctx({"correctness.cross_engine_runs": "a"}), sgl, vll)


def test_equiv_threshold_cap():
    """spec / cache equivalence: min(own Wilson lower bound, cap); the cap is equiv_agreement_cap when set,
    else greedy_agreement_min."""
    from testkit.suites.common import wilson_lower
    from testkit.suites.correctness import _equiv_threshold

    def ctx(prof):
        return SimpleNamespace(model=SimpleNamespace(get=lambda k, d=None: prof.get(k, d)))

    lb = wilson_lower(111 / 504, 504)   # 0.186
    assert _equiv_threshold(ctx({"gates.greedy_agreement_min": 0.96}), 111 / 504, 504) == (lb, "self_lower_bound")
    assert _equiv_threshold(ctx({"gates.greedy_agreement_min": 0.18}), 111 / 504, 504) == (0.18, "profile")
    assert _equiv_threshold(ctx({"gates.greedy_agreement_min": 0.18, "correctness.equiv_agreement_cap": 0.96}),
                            111 / 504, 504) == (lb, "self_lower_bound")


def test_postsampling_logprobs_are_refused():
    """A reference whose chosen-token logprobs are all 0.0 (one-hot after greedy sampling) or whose
    candidates sit at a -9999 sentinel is not a logprobs reference (the V4.1-Flash DeepInfer case)."""
    from testkit.suites.correctness import _postsampling_logprobs

    onehot = {f"p{i}": [["a", 0.0, [["a", 0.0], ["b", -9999.0]]]] * 8 for i in range(8)}
    assert "0.0" in _postsampling_logprobs(onehot)
    sentinel = {"p": [["a", -0.1, [["a", -0.1], ["b", -9999.0]]]]}
    assert "-1000" in _postsampling_logprobs(sentinel)
    raw = {f"p{i}": [["a", -0.01 * i, [["a", -0.01 * i], ["b", -3.2]]]] * 8 for i in range(8)}
    assert _postsampling_logprobs(raw) is None
    import gzip
    import json
    from pathlib import Path
    art = Path(__file__).resolve().parents[1] / "baselines/dsv41f/b200x8/artifacts/deepinfer/correctness.logprobs.logprobs.json.gz"
    if art.exists():   # the recorded DeepInfer reference is refused
        assert _postsampling_logprobs(json.load(gzip.open(art))) is not None
