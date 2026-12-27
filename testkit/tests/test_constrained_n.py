"""api.constrained_n: more requests in the constrained-output cases, never fewer."""
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from testkit.core import InfraError  # noqa: E402
from testkit.suites import api  # noqa: E402


def _ctx(more=None, quick=False):
    return SimpleNamespace(quick=quick, options={} if more is None else {"api.constrained_n": more},
                           n=lambda full, small: small if quick else full)


def test_sample_size():
    full, small = api.CONSTRAINED_N
    assert api._constrained_n(_ctx()) == full
    assert api._constrained_n(_ctx("600")) == 600
    assert api._constrained_n(_ctx("600", quick=True)) == small   # a rehearsal stays small
    with pytest.raises(InfraError, match="below"):
        api._constrained_n(_ctx("100"))


def test_every_constrained_case_uses_it():
    text = (ROOT / "testkit" / "suites" / "api.py").read_text()
    assert len(re.findall(r"ctx\.n\(\*CONSTRAINED_N\)", text)) == 1
    assert len(re.findall(r"= _constrained_n\(ctx\)\n|, _constrained_n\(ctx\), {", text)) == 5
