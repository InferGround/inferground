"""vllm-agentx-dp8.sh argument checks that run before any server starts (no GPU, no vLLM)."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAUNCH = ROOT / "jobs" / "internal" / "vllm-agentx-dp8.sh"


def _models():
    """(engram model, other model): the launcher's model names, read from its MODEL check and its
    Engram branch, so this exported file names none of them."""
    text = LAUNCH.read_text()
    names = re.search(r'case "\$MODEL" in ([a-z0-9|]+)\)', text).group(1).split("|")
    eng = re.search(r'if \[ "\$MODEL" = ([a-z0-9]+) \]; then\n\s+ENGRAM=', text).group(1)
    return eng, next(n for n in names if n != eng)


ENG, OTHER = _models()


def _run(tmp_path, model, pc="--enable-prefix-caching", **env):
    e = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_")}
    e.update(VLLM_ROUTER="/bin/true", **env)
    return subprocess.run(["bash", str(LAUNCH), model, "39990", "probe", str(tmp_path / "w"), str(tmp_path / "c"),
                           "4096", *([pc] if pc else [])], env=e, capture_output=True, text=True, timeout=60)


def test_prefix_caching_flag_is_required(tmp_path):
    # the flag on the launch command is where testkit reads the prefix-cache state (the router reports none)
    for pc in (None, "--no-enable-prefix-caching"):
        p = _run(tmp_path, ENG, pc=pc)
        assert p.returncode == 2 and "--enable-prefix-caching" in p.stderr, (pc, p.stderr)
    text = LAUNCH.read_text()
    assert "--enable-prefix-caching --enable-prompt-tokens-details" in text


def test_dfly_with_a_host_tier_is_refused(tmp_path):
    for tier in ({"VLLM_AGENT_OFFLOAD_GIB": "8"}, {"VLLM_AGENT_HISPARSE_GIB": "8"},
                 {"VLLM_AGENT_KVT": '{"kv_connector":"OffloadingConnector","kv_role":"kv_both"}'}):
        p = _run(tmp_path, ENG, **tier)
        assert p.returncode == 2 and "VLLM_AGENT_SPEC=off" in p.stderr, (tier, p.stderr)


def test_spec_values_and_scope(tmp_path):
    p = _run(tmp_path, ENG, VLLM_AGENT_SPEC="eagle")
    assert p.returncode == 2 and "dfly or off" in p.stderr
    p = _run(tmp_path, OTHER, VLLM_AGENT_SPEC="off")
    assert p.returncode == 2 and f"{ENG} only" in p.stderr


def test_default_engram_has_no_shared_memory(tmp_path):
    # with a mock worker that exits at once the launch reports its settings and stops: the line shows
    # the Engram default and the speculation setting the server would get
    p = _run(tmp_path, ENG, VLLM_AGENT_SPEC="off", VLLM_AGENT_OFFLOAD_GIB="8", VLLM_MOCK_WORKER="/bin/false")
    line = next(l for l in p.stderr.splitlines() if l.startswith(f"{ENG} vllm agent:"))
    assert 'engram={"cpu_offload":true}' in line and "spec=off" in line and "dp_shared_memory" not in line


def test_router_retries_values(tmp_path):
    # AgentX's router settings disable retries; VLLM_ROUTER_RETRIES=1 leaves the flag out
    p = _run(tmp_path, ENG, VLLM_ROUTER_RETRIES="2")
    assert p.returncode == 2 and "VLLM_ROUTER_RETRIES: 0 or 1" in p.stderr
    text = LAUNCH.read_text()
    assert "0) RETRY=--disable-retries" in text and "--request-timeout-secs 14400 $RETRY" in text
