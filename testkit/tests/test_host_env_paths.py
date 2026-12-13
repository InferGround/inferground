"""jobs/internal/host-env-paths.sh: every path a host env names exists where it runs."""
import pathlib
import subprocess

HERE = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = HERE / "jobs" / "internal" / "host-env-paths.sh"


def _run(tmp_path, text):
    env = tmp_path / "h.env"
    env.write_text(text)
    return subprocess.run(["bash", str(SCRIPT), str(env)], capture_output=True, text=True)


def test_all_present(tmp_path):
    d = tmp_path / "d"
    d.mkdir()
    r = _run(tmp_path, f"# c\nA={d}\nB=\nC=word\nX_PATH_MAPS=/nowhere/from={d},/also/not={tmp_path}\n")
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.strip().splitlines()[-1] == "ENV_PATHS_OK 3"


def test_missing_reported(tmp_path):
    r = _run(tmp_path, f"A={tmp_path}/gone\nB={tmp_path}\nX_PATH_MAPS=/a={tmp_path}/gone2\n")
    assert r.returncode == 1
    out = r.stdout.splitlines()
    assert f"MISSING A {tmp_path}/gone" in out
    assert f"MISSING X_PATH_MAPS {tmp_path}/gone2" in out
    assert out[-1] == "ENV_PATHS_MISSING 2 of 3"

