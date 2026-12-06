"""The fake server's /flush_cache: the plain flush leaves nothing cached in any tier (perf.official's
flush check on a device-only profile reads the warmed prompt back cold); ?tier=device evicts the
device tier only, so a lower tier still serves the prompt."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def fake(tmp_path):
    port = _free_port()
    disk = tmp_path / "disk"
    p = subprocess.Popen([sys.executable, "-m", "testkit.fake_server", "--port", str(port), "--served-name", "fake-model",
                          "--disk-dir", str(disk), "--kv-host-cache-size", "64M"], cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(200):
            try:
                urllib.request.urlopen(base + "/health", timeout=1)
                break
            except OSError:
                time.sleep(0.1)
        else:
            pytest.fail("fake server did not start")
        yield base, disk
    finally:
        p.terminate()
        p.wait(timeout=30)


def _post(url, body) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def _cached(base) -> int:
    prompt = [(7 * i) % 250 + 1 for i in range(2048)]
    r = _post(base + "/v1/completions", {"model": "fake-model", "prompt": prompt, "max_tokens": 1, "temperature": 0})
    return (r.get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0


def test_plain_flush_empties_every_tier(fake):
    base, disk = fake
    _cached(base)
    assert _cached(base) > 0  # warmed
    assert any(disk.iterdir())
    r = _post(base + "/flush_cache", {})
    assert r["tiers"] == ["device", "host", "storage"]
    assert not any(disk.iterdir())
    assert _cached(base) == 0


def test_device_flush_keeps_lower_tiers(fake):
    base, _ = fake
    _cached(base)
    warm = _cached(base)
    assert warm > 0
    assert _post(base + "/flush_cache?tier=device", {})["tiers"] == ["device"]
    assert _cached(base) == warm  # served from the host tier


def test_a_busy_flush_is_retried(tmp_path):
    """A /flush_cache answered "busy" (tier copies in flight) is retried by the client until it
    succeeds, so a case never mistakes a busy server for one without a flush endpoint."""
    port = _free_port()
    p = subprocess.Popen([sys.executable, "-m", "testkit.fake_server", "--port", str(port), "--served-name", "m",
                          "--fault", "flush_busy"], cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        sys.path.insert(0, str(ROOT))
        from testkit.client import Client
        base = f"http://127.0.0.1:{port}"
        for _ in range(200):
            try:
                urllib.request.urlopen(base + "/health", timeout=1)
                break
            except OSError:
                time.sleep(0.1)
        c = Client(base, served_name="m")
        t0 = time.monotonic()
        r = c.post("/flush_cache", {})
        assert r.status_code == 200 and 0.9 <= time.monotonic() - t0 < 10, (r.status_code, r.text)
        c.close()
    finally:
        p.terminate()
        p.wait(timeout=30)
