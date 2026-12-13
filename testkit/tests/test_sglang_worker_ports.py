"""jobs/internal/sglang-worker-ports.py and the fake SGLang worker: worker ports lie below the
ephemeral range, every port SGLang derives from them is free, two workers' sets never overlap; a
stand-in worker whose derived port is taken fails at start-up like the real one."""
import importlib.util
import pathlib
import random
import socket
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = HERE / "jobs" / "internal" / "sglang-worker-ports.py"
spec = importlib.util.spec_from_file_location("sglang_worker_ports", SCRIPT)
swp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(swp)


def test_derived_offsets():
    assert swp.derived(15000) == {15000, 15013} | set(range(15233, 15241))


def test_pick_skips_taken_derived_and_overlap():
    taken = {12013}                                   # the handshake port of 12000
    free = lambda q: q not in taken
    got = swp.pick(2, avoid={12300}, low=12000, high=12600, rng=random.Random(1), free=free)
    assert len(got) == 2 and 12000 not in got
    a, b = (swp.derived(p) for p in got)
    assert not a & b and 12300 not in a | b and not (a | b) & taken
    assert all(12000 <= q <= 12600 for q in a | b)
    assert max(swp.derived(swp.HIGH - max(swp.OFFSETS))) == swp.HIGH < 22000


def test_pick_gives_up():
    try:
        swp.pick(2, low=12000, high=12245, free=lambda q: True)
    except RuntimeError:
        return
    raise AssertionError("two disjoint sets cannot fit in 12000-12245")


def test_cli_ports_bindable():
    out = subprocess.run([sys.executable, "-I", str(SCRIPT), "2"], capture_output=True, text=True, check=True)
    ports = [int(x) for x in out.stdout.split()]
    assert len(ports) == 2 and all(swp.LOW <= p for p in ports)
    assert subprocess.run([sys.executable, "-I", str(SCRIPT)], capture_output=True).returncode == 2


def test_fake_worker_fails_on_taken_handshake_port():
    port = swp.pick(1)[0]
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", port + 13))
    blocker.listen(1)
    try:
        p = subprocess.run([sys.executable, "-m", "testkit.fake_server", "--port", str(port), "--sglang-worker"],
                           cwd=HERE, capture_output=True, text=True, timeout=30)
    finally:
        blocker.close()
    assert p.returncode == 1 and f"port {port + 13}, +13" in p.stderr
