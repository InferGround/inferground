"""perf.agent health: no kernel cache file may be written inside the timed window (a compile after warm-up)."""

import os

from testkit.suites import perf_agent as pa


def _touch(path, mtime_s):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("x")
    os.utime(path, ns=(int(mtime_s * 1e9), int(mtime_s * 1e9)))


def _rec(start_s, end_s):
    return {"metadata": {"request_start_ns": int(start_s * 1e9), "request_end_ns": int(end_s * 1e9)}}


def test_dirs_from_variables_home_defaults_and_extra(tmp_path):
    home, tri, xdg, extra = tmp_path / "h", tmp_path / "tri", tmp_path / "xdg", tmp_path / "extra"
    for d in (home / ".triton/cache", home / ".cache/flashinfer/sub", tri, xdg / "tvm-ffi", extra, tmp_path / "unused"):
        d.mkdir(parents=True)
    envs = [{"HOME": str(home), "TRITON_CACHE_DIR": str(tri), "XDG_CACHE_HOME": str(xdg), "HF_HOME": str(tmp_path / "unused")}]
    got = pa.kernel_cache_dirs(envs, [], [str(extra), str(tri / "missing")])
    assert got == sorted(os.path.realpath(str(p)) for p in
                         (home / ".triton/cache", home / ".cache/flashinfer", tri, xdg / "tvm-ffi", extra))


def test_nested_dirs_fold_into_their_parent(tmp_path):
    (tmp_path / "c/flashinfer").mkdir(parents=True)
    envs = [{"FLASHINFER_WORKSPACE_BASE": str(tmp_path / "c/.."), "XDG_CACHE_HOME": str(tmp_path / "c")}]
    (tmp_path / ".cache/flashinfer").mkdir(parents=True)
    got = pa.kernel_cache_dirs(envs, [], [str(tmp_path / "c")])
    assert got == sorted({os.path.realpath(str(tmp_path / ".cache/flashinfer")), os.path.realpath(str(tmp_path / "c"))})


def test_only_files_written_inside_the_window_count(tmp_path):
    d = tmp_path / "cache"
    _touch(str(d / "old/k1.cubin"), 100)          # before: warm-up
    _touch(str(d / "a/b/k2.cubin"), 150)          # inside
    _touch(str(d / "a/k3.lock"), 150)             # lock file: not counted
    _touch(str(d / "late.so"), 300)               # after the last request ended
    kc = pa.kernel_cache_check(None, [str(d)], "test", [_rec(120, 180), _rec(130, 200)])
    assert kc["checked"] and kc["n"] == 1 and kc["examples"] == [str(d / "a/b/k2.cubin")]
    assert kc["window_ns"] == [int(120e9), int(200e9)] and not kc["stopped_short"]
    why = pa.kernel_cache_unhealthy(kc, 0)
    assert why and "1 kernel cache file(s)" in why
    assert pa.kernel_cache_unhealthy(kc, 1) is None and pa.kernel_cache_unhealthy(kc, -1) is None


def test_a_marker_touched_by_a_first_load_is_not_a_compile(tmp_path):
    d = tmp_path / "cache"
    for entry, kernel_s in (("loaded", 100), ("compiled", 150)):
        _touch(str(d / entry / "kernel.cubin"), kernel_s)
        (d / entry / ".committed").touch()
        os.utime(d / entry / ".committed", ns=(int(150e9), int(150e9)))
    kc = pa.kernel_cache_check(None, [str(d)], "test", [_rec(120, 180)])
    assert kc["n"] == 2 and kc["loaded"] == 1
    assert kc["examples"] == [str(d / "compiled/.committed"), str(d / "compiled/kernel.cubin")]


def test_unchecked_is_recorded_not_judged(tmp_path):
    kc = pa.kernel_cache_check(None, [], "test", [_rec(1, 2)])
    assert kc == {"checked": False, "why": "no kernel cache directory found", "dirs": [], "how": "test"}
    assert pa.kernel_cache_unhealthy(kc, 0) is None
    assert not pa.kernel_cache_check(None, [str(tmp_path)], "test", [{"metadata": {}}])["checked"]
    assert pa.kernel_cache_unhealthy(None, 0) is None


def test_walk_stops_at_the_cap(tmp_path):
    for i in range(5):
        _touch(str(tmp_path / f"f{i}"), 150)
    r = pa.files_written_between([str(tmp_path)], int(100e9), int(200e9), cap=3)
    assert r["stopped_short"] and r["n"] <= 3


class _Srv:
    def __init__(self, pid):
        self._pid = pid

    @property
    def pid(self):
        return self._pid


class _Ctx:
    def __init__(self, srv, managed=True, opts=None):
        self.server, self.managed, self.options, self.model = srv, managed, opts or {}, {}


def test_server_dirs_read_the_process_tree(tmp_path, monkeypatch):
    home = tmp_path / "h"
    (home / ".triton/cache").mkdir(parents=True)
    monkeypatch.setattr(pa, "_environ", lambda pid: {"HOME": str(home)} if pid == 4242 else {})
    monkeypatch.setattr(pa, "_uid_name", lambda pid: None)
    import testkit.launch as launch
    monkeypatch.setattr(launch, "descendants", lambda pid: [4243])
    dirs, how = pa.server_kernel_dirs(_Ctx(_Srv(4242)))
    assert dirs == [os.path.realpath(str(home / ".triton/cache"))] and how == "environments of 1 server processes"
    dirs, how = pa.server_kernel_dirs(_Ctx(None, managed=False, opts={"perf.agent_kernel_cache_dirs": str(tmp_path)}))
    assert dirs == [os.path.realpath(str(tmp_path))] and "perf.agent_kernel_cache_dirs only" in how
