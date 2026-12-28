"""api.bounds.*: a request at the edge of a field is refused or answered, and the service goes on."""
import json

from test_selftest import ROOT, _result, _run


def _profile(tmp_path):
    p = tmp_path / "fake-vision.toml"
    text = (ROOT / "profiles" / "models" / "fake.toml").read_text()
    assert "vision = false\n" in text
    p.write_text(text.replace("vision = false\n", "vision = true\n", 1))
    return p


def _case(tmp_path, name, *args, only="api.bounds.images"):
    out = tmp_path / name
    _run(["run", "--model", str(_profile(tmp_path)), "--hw", "cpu", "--suite", "api", "--launch", "fake", "--quick", *args,
          "--only", only, "--out", str(out)], tmp_path)
    return out, next(c for c in _result(out)["cases"] if c["id"] == only)


def test_images_at_the_limit(tmp_path):
    out, c = _case(tmp_path, "ok")
    assert c["verdict"] == "PASS", c
    out, c = _case(tmp_path, "crash", "--fake-fault", "many_images_crash")
    assert c["verdict"] == "FAIL" and "2 images" in c["reason"] and "no longer serves" in c["reason"], c


def test_the_failure_names_the_request(tmp_path):
    out, c = _case(tmp_path, "stop", "--fake-fault", "stop_id_crash", only="api.bounds.fields")
    assert c["verdict"] == "FAIL" and c["reason"].count("stop_token_ids outside the vocabulary") == 1, c
    rows = [json.loads(x) for x in next(out.rglob("api.bounds.fields.requests.jsonl")).read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["after"], rows
