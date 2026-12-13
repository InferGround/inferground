"""jobs/internal/page-cache-drop.py: the files advised out of the page cache are the model's own, of
64 MiB or more, resolved under the drop root only; the blocks line names every NUMA node."""
import importlib.util
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = HERE / "jobs" / "internal" / "page-cache-drop.py"
spec = importlib.util.spec_from_file_location("page_cache_drop", SCRIPT)
pcd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pcd)


def _big(p, mb=65):
    with open(p, "wb") as f:
        f.truncate(mb << 20)   # sparse: no disk used


def test_only_large_files_under_root(tmp_path):
    root, other, model = tmp_path / "root", tmp_path / "other", tmp_path / "root" / "model"
    for d in (root, other, model):
        d.mkdir(parents=True, exist_ok=True)
    _big(model / "a.safetensors")
    _big(model / "small.json", mb=1)
    _big(other / "outside.safetensors")
    os.symlink(other / "outside.safetensors", model / "link-out.safetensors")
    _big(root / "inside.bin")
    os.symlink(root / "inside.bin", model / "link-in.bin")
    view = tmp_path / "view"
    os.symlink(model, view)   # the model path given may itself be a link
    got = sorted(pathlib.Path(p).name for p in pcd.candidates(str(root), [str(view)]))
    assert got == ["a.safetensors", "inside.bin"]
    assert list(pcd.candidates(str(other / "nothing"), [str(view)])) == []


def test_cli(tmp_path):
    model = tmp_path / "m"
    model.mkdir()
    _big(model / "w.safetensors")
    r = subprocess.run([sys.executable, "-I", str(SCRIPT), "drop", "before worker 1", str(tmp_path), str(model)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert lines[0].startswith("page cache before worker 1: 1 files")
    assert lines[1].startswith("host memory before worker 1 after the drop: node0: ")
    assert subprocess.run([sys.executable, "-I", str(SCRIPT)], capture_output=True).returncode == 2
