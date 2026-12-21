"""Model and hardware profiles (format: README, Profiles).

Suites never reference a model by name; everything model specific is read from
these profiles.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from testkit import tomlcompat

ROOT = Path(__file__).resolve().parent.parent
PROFILE_DIR = ROOT / "profiles"
BASELINE_DIR = Path(os.environ.get("TESTKIT_BASELINES") or (ROOT / "baselines"))

_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([KMGT]?)i?B?\s*$", re.I)
_DUR_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([smhd])", re.I)


def parse_size(text: str | int) -> int:
    """'512G' -> bytes (binary units)."""
    if isinstance(text, int):
        return text
    m = _SIZE_RE.match(str(text))
    if not m:
        raise ValueError(f"bad size: {text!r}")
    mult = {"": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}[m.group(2).upper()]
    return int(float(m.group(1)) * mult)


def parse_duration(text: str | int | float) -> float:
    """'1h30m' -> seconds."""
    if isinstance(text, (int, float)):
        return float(text)
    parts = _DUR_RE.findall(str(text))
    if not parts:
        raise ValueError(f"bad duration: {text!r}")
    unit = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    return sum(float(v) * unit[u.lower()] for v, u in parts)


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dig(d: dict, dotted: str, default=None):
    cur: Any = d
    for key in dotted.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


@dataclass
class Profile:
    kind: str
    path: Path
    data: dict = field(default_factory=dict)

    @property
    def id(self) -> str:
        return self.data[self.kind]["id"]

    @property
    def sha256(self) -> str:
        return _sha_file(self.path)

    def get(self, dotted: str, default=None):
        return _dig(self.data, dotted, default)

    def feature(self, name: str, default=False):
        return self.get(f"features.{name}", default)


def _resolve(kind: str, name_or_path: str) -> Path:
    p = Path(name_or_path)
    if p.suffix == ".toml" and p.exists():
        return p
    sub = "models" if kind == "model" else "hw"
    extra = os.environ.get("TESTKIT_PROFILE_DIR")
    for base in ([Path(extra)] if extra else []) + [PROFILE_DIR]:
        cand = base / sub / f"{name_or_path}.toml"
        if cand.exists():
            return cand
    raise FileNotFoundError(f"no {kind} profile named {name_or_path!r} under {PROFILE_DIR / sub}")


def load_model(name_or_path: str) -> Profile:
    path = _resolve("model", name_or_path)
    data = tomlcompat.load_path(path)
    _validate_model(data, path)
    return Profile("model", path, data)


def load_hw(name_or_path: str) -> Profile:
    path = _resolve("hw", name_or_path)
    data = tomlcompat.load_path(path)
    for key in ("id", "gpus"):
        if key not in data.get("hw", {}):
            raise ValueError(f"{path}: [hw].{key} is required")
    return Profile("hw", path, data)


def _validate_model(data: dict, path: Path) -> None:
    m = data.get("model")
    if not isinstance(m, dict):
        raise ValueError(f"{path}: missing [model]")
    kind = m.get("kind", "language")
    if kind not in ("language", "video"):
        raise ValueError(f"{path}: [model].kind {kind!r}: language or video")
    for key in ("id", "served_name") + (("max_model_len",) if kind == "language" else ()):
        if key not in m:
            raise ValueError(f"{path}: [model].{key} is required")


def list_profiles(kind: str) -> list[str]:
    sub = "models" if kind == "model" else "hw"
    return sorted(p.stem for p in (PROFILE_DIR / sub).glob("*.toml"))
