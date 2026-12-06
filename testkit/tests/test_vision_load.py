"""The vision paths of the stability and cache suites (CPU fake, synthetic images; no model is named)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _ctx(model):
    from testkit import profiles
    from testkit.client import Client
    from testkit.data import DataStore

    m = profiles.load_model(model)

    def has(req):
        if ":" in req:
            key, item = req.split(":", 1)
            return item in (m.get(f"features.{key}") or [])
        return bool(m.get(req) if "." in req else m.get(f"features.{req}"))
    return SimpleNamespace(model=m, options={}, shared={}, data=DataStore(),
                           client=Client("http://127.0.0.1:1", served_name="m"), has=has)


def _digest(items) -> str:
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()[:16]


def test_mix_without_images_is_unchanged():
    """perf.mix (and a model without vision) gets exactly the mixed items of before the image kinds
    (digests taken from the code before the change), so perf.mix comparisons stay valid."""
    from testkit.suites import stability

    # fake: re-pinned 2026-11-28 when its stability.long_chars became 16,000 (its long requests had reached
    # the fake's 32,768-token context; the fake has no reference perf.mix baselines to stay comparable with)
    pinned = {"fake": "e62fbd1a4ac78ace", "dsv41f": "027bbb247a9eec2e", "glm53": "6b787d67f35e6b69"}
    for model, digest in pinned.items():
        assert _digest(stability._mixed_items(_ctx(model), n=400)) == digest, model


def _vision_profile(tmp_path, *, image_requests="bypass", extra="") -> str:
    text = (ROOT / "profiles" / "models" / "fake.toml").read_text()
    assert "vision = false\n" in text and "\n[cache]\n" in text
    text = text.replace("vision = false\n", "vision = true\n", 1)
    if image_requests:
        text = text.replace("\n[cache]\n", f'\n[cache]\nimage_requests = "{image_requests}"\ndp_ranks = 4\n{extra}', 1)
    prof = tmp_path / f"fake-vision-{image_requests}.toml"
    prof.write_text(text + '\n[vision]\ntest_images = "synthetic"\n')
    return str(prof)


def test_mix_with_images(tmp_path):
    """With vision the band 0.35..0.45 becomes image requests (a quarter dropped after 3 chunks), the
    largest synthetic image is among the 16, and every image item carries a data URL."""
    from testkit.suites import stability
    from testkit.suites.common import vision_images

    ctx = _ctx(_vision_profile(tmp_path))
    items = stability._mixed_items(ctx, n=400, images=True)
    kinds = [it.get("kind") for it in items]
    img = [it for it in items if it.get("kind") in ("image", "image_disconnect")]
    assert 20 <= len(img) <= 60 and "image_disconnect" in kinds, len(img)
    assert all(it["body"]["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
               for it in img)
    assert all(it["disconnect_after"] == 3 for it in img if it["kind"] == "image_disconnect")
    pics = vision_images(ctx)
    assert len(pics) == 16 and len(pics[-1]["b64"]) == max(len(p["b64"]) for p in pics)


def _run(tmp_path, model, out, suite, only, *extra):
    env = dict(os.environ, TESTKIT_BASELINES=str(tmp_path / "baselines"), PYTHONPATH=str(ROOT))
    env.setdefault("TESTKIT_DATA", str(ROOT / "data" / "cache"))
    launch = [] if "--launch-cmd" in extra else ["--launch", "fake"]
    p = subprocess.run([sys.executable, "-m", "testkit", "run", "--model", model, "--hw", "cpu", *launch,
                        "--quick", "--suite", suite, "--only", only, *extra, "--out", str(tmp_path / out)],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    return json.loads((tmp_path / out / "result.json").read_text())["cases"], p


def test_cache_image_prefix(tmp_path):
    """Bypass engine: PASS; image requests that use the cache, or never answer, FAIL (the hang within
    the configured limit); no image_requests declared: ERROR; no vision: SKIP."""
    prof = _vision_profile(tmp_path)
    (c,), p = _run(tmp_path, prof, "ok", "cache", "cache.image_prefix")
    assert c["verdict"] == "PASS", (c, p.stderr[-600:])
    assert c["metrics"]["step1_cached_tokens"] == [0, 0] and all(c["metrics"]["step3_same_as_cold"])
    assert c["metrics"]["step4"]["text_cached_min"] >= c["metrics"]["step4"]["want_at_least"] > 0
    assert c["metrics"]["dp_ranks_warmed"] == 4
    (c,), _ = _run(tmp_path, prof, "mix", "cache", "cache.image_prefix", "--fake-fault", "image_cache_mix")
    assert c["verdict"] == "FAIL" and "step 1" in c["reason"], c
    (c,), _ = _run(tmp_path, prof, "hang", "cache", "cache.image_prefix", "--fake-fault", "image_hang",
                   "--set", "cache.image_timeout_s=5")
    assert c["verdict"] == "FAIL" and "timed out" in c["reason"], c
    (c,), _ = _run(tmp_path, _vision_profile(tmp_path, image_requests=None), "undeclared", "cache",
                   "cache.image_prefix")
    assert c["verdict"] == "ERROR" and "image_requests" in c["reason"], c
    (c,), _ = _run(tmp_path, "fake", "novision", "cache", "cache.image_prefix")
    assert c["verdict"] == "SKIP", c


def test_cache_image_prefix_cached_and_isolated(tmp_path):
    """image_requests = "cached" with cache.image_isolation = "request": an engine keying image requests
    by their images (fake --image-cache request) passes, the repeat hits and another image, the bare
    text and a new salt hit 0; an engine whose image requests share the text before the image with
    other requests fails step 5; without the isolation rule the same leak is reported only."""
    fake = (f"{sys.executable} -m testkit.fake_server --port {{port}} --served-name fake-model --wrap-token-ids "
            "--image-cache request")
    prof = _vision_profile(tmp_path, image_requests="cached", extra='image_isolation = "request"\n')
    (c,), p = _run(tmp_path, prof, "ok", "cache", "cache.image_prefix", "--launch-cmd", fake)
    assert c["verdict"] == "PASS", (c, p.stderr[-600:])
    got = c["metrics"]["step5_cached_tokens"]
    assert got["same"] > 0 and got["other_image"] == got["text_only"] == got["new_salt"] == 0, got
    assert c["metrics"]["step1_cached_tokens"][1] > 0, c["metrics"]
    (c,), _ = _run(tmp_path, prof, "leak", "cache", "cache.image_prefix", "--launch-cmd",
                   fake + " --fault image_namespace_leak")
    assert c["verdict"] == "FAIL" and "step 5" in c["reason"] and "other_image" in c["reason"], c
    report = _vision_profile(tmp_path, image_requests="cached")
    (c,), _ = _run(tmp_path, report, "leak-report", "cache", "cache.image_prefix", "--launch-cmd",
                   fake + " --fault image_namespace_leak")
    assert c["verdict"] == "PASS" and c["metrics"]["step5_rule"] == "report only", c
    assert c["metrics"]["step5_cached_tokens"]["other_image"] > 0, c["metrics"]


def test_cache_image_prefix_text_prefix(tmp_path):
    """image_requests = "text_prefix": an engine that caches only the text before an image (fake
    --image-cache text_prefix) passes, every hit within the pages of that text; one that also caches
    the image part (fault image_namespace_leak) fails step 5."""
    fake = (f"{sys.executable} -m testkit.fake_server --port {{port}} --served-name fake-model --wrap-token-ids "
            "--image-cache text_prefix")
    prof = _vision_profile(tmp_path, image_requests="text_prefix")
    (c,), p = _run(tmp_path, prof, "ok", "cache", "cache.image_prefix", "--launch-cmd", fake)
    assert c["verdict"] == "PASS", (c, p.stderr[-600:])
    m = c["metrics"]
    lo, hi = m["step5_text_prefix_range"]
    got = m["step5_cached_tokens"]
    assert 0 < lo <= got["same"] <= hi and lo <= got["other_image"] <= hi and got["new_salt"] == 0, (lo, hi, got)
    assert all(x <= m["step1_text_prefix_bound"] for x in m["step1_cached_tokens"]), m
    (c,), _ = _run(tmp_path, prof, "leak", "cache", "cache.image_prefix", "--launch-cmd",
                   fake + " --fault image_namespace_leak")
    assert c["verdict"] == "FAIL" and ("step 5" in c["reason"] or "step 1" in c["reason"]), c


def test_cache_image_prefix_text_prefix_with_tail(tmp_path):
    """text_prefix on a model that recomputes the last 144 prompt tokens (fake --uncached-tail 144): the
    bare text alone could not reach the image request's pages, so it is sent with a 144-token suffix and
    must hit exactly what the repeated image request hit; an engine caching the image part still fails."""
    fake = (f"{sys.executable} -m testkit.fake_server --port {{port}} --served-name fake-model --wrap-token-ids "
            "--image-cache text_prefix --uncached-tail 144")
    prof = _vision_profile(tmp_path, image_requests="text_prefix", extra="uncached_tail_tokens = 144\n")
    (c,), p = _run(tmp_path, prof, "ok", "cache", "cache.image_prefix", "--launch-cmd", fake)
    assert c["verdict"] == "PASS", (c, p.stderr[-600:])
    got = c["metrics"]["step5_cached_tokens"]
    assert c["metrics"]["step5_text_only_suffix"] and got["text_only"] == got["same"] > 0, got
    (c,), _ = _run(tmp_path, prof, "leak", "cache", "cache.image_prefix", "--launch-cmd",
                   fake + " --fault image_namespace_leak")
    assert c["verdict"] == "FAIL" and ("step 5" in c["reason"] or "step 1" in c["reason"]), c


def test_stability_with_images(tmp_path):
    """The soak reports the image kinds with their TTFT and success rate; the storm drops image
    streams too; both PASS on the fake."""
    prof = _vision_profile(tmp_path)
    cases, p = _run(tmp_path, prof, "stab", "stability", "stability.soak", "--only", "stability.disconnect_storm")
    by = {c["id"]: c for c in cases}
    assert all(c["verdict"] == "PASS" for c in cases), ([(c["id"], c["verdict"], c.get("reason")) for c in cases],
                                                        p.stderr[-600:])
    kinds = by["stability.soak"]["metrics"]["by_kind"]
    assert "image" in kinds and "image_disconnect" in kinds, kinds.keys()
    assert kinds["image"]["success_rate"] == 1.0 and kinds["image"]["ttft_s"]["p50"] is not None
    assert by["stability.disconnect_storm"]["metrics"]["image_share"] == 0.1
