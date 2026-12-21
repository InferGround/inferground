"""video: a text / image / reference to video server (model profiles with kind = "video").

The requests and API calls come from the profile's case file (video.cases), what the reference engine
answered from its reference file (video.reference, recorded by `python -m testkit.video`). An MP4 must be
the reference's bytes; an API reply must be the reference's except where the case file lists an approved
difference. Options the job passes with --set: video.media (the case media directory, required),
video.groups, video.queue_limit, video.ttl_s, video.store_dir (what the server was configured with),
video.soak_hours, video.soak_depth.
"""

from __future__ import annotations

import json
import random
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path

import httpx

from testkit import video as vd
from testkit.core import InfraError, Skip, case, check
from testkit.profiles import PROFILE_DIR
from testkit.suites import robust as rb

_opt = rb._opt


def _load(ctx, key: str) -> dict:
    raw = _opt(ctx, key, None)
    if not raw:
        raise InfraError(f"profile has no {key}")
    p = Path(str(raw))
    p = p if p.is_absolute() else PROFILE_DIR / p
    if not p.is_file():
        raise InfraError(f"{key}: {p.name} not found")
    return json.loads(p.read_text())


def _setup(ctx) -> dict:
    """The case file, the reference and the groups this server serves (memo)."""
    if "video" not in ctx.shared:
        media = str(_opt(ctx, "video.media", ""))
        if not Path(media).is_dir() or not media:
            raise InfraError("video.media: no such directory (--set video.media=DIR)")
        spec, ref = _load(ctx, "video.cases"), _load(ctx, "video.reference")
        groups = str(_opt(ctx, "video.groups", ",".join(dict.fromkeys(c["group"] for c in spec["cases"])))).split(",")
        ctx.shared["video"] = {"media": media, "spec": spec, "ref": ref, "groups": groups}
    return ctx.shared["video"]


def _cases(v: dict, group: str | None = None) -> list[dict]:
    return [c for c in v["spec"]["cases"] if c["group"] in v["groups"] and group in (None, c["group"])]


def _http(ctx, timeout: float = 180.0) -> httpx.Client:
    return httpx.Client(base_url=ctx.client.base_url, timeout=httpx.Timeout(timeout))


def _mp4_dir(ctx) -> Path:
    d = ctx.out_dir / "mp4"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _body(v: dict, c: dict, **over) -> dict:
    return {**vd.fill(c["body"], {"media": v["media"]}), **over}


def _run(ctx, c: httpx.Client, v: dict, case_: dict, tag: str = "") -> dict:
    return vd.run_job(c, _body(v, case_), _mp4_dir(ctx), case_["id"] + tag, poll_s=float(_opt(ctx, "video.poll_s", 0.5)))


def _judge(v: dict, case_: dict, rec: dict) -> str | None:
    """Why this job's outputs are not the reference's, or None."""
    want = v["ref"]["sha256"].get(case_["id"])
    if want is None:
        return f"{case_['id']}: no reference"
    if (rec.get("record") or {}).get("status") != "completed":
        return f"{case_['id']}: {rec.get('post_status')} {json.dumps(rec.get('record') or rec.get('post_reply'))[:200]}"
    got = [o["sha256"] for o in rec["outputs"]]
    if got != want:
        return f"{case_['id']}: {[g[:12] for g in got]} is not the reference's {[w[:12] for w in want]}"
    return None


def _first(v: dict, n: int = 1) -> list[dict]:
    """The first n one-output cases, one per group as far as they go: the cheap controls."""
    one = [c for c in _cases(v) if not c.get("same_as") and int(c["body"].get("num_outputs_per_prompt") or 1) == 1]
    heads = [next(c for c in one if c["group"] == g) for g in v["groups"]]
    return (heads + [c for c in one if c not in heads])[:n]


def _series(ctx) -> dict:
    c = ctx.new_client(timeout=30)
    try:
        return rb.scrape(c) or {}
    finally:
        c.close()


def _count(ctx, spec: str) -> float:
    return rb.metric_value(_series(ctx), spec) or 0.0


def _state(c: httpx.Client, vid: str) -> dict:
    return c.get(f"/v1/videos/{vid}").json()


def _post(c: httpx.Client, body: dict) -> str:
    r = c.post("/v1/videos", json=body)
    check(r.status_code == 200, f"POST /v1/videos: {r.status_code} {r.text[:200]}")
    return r.json()["id"]


def _wait(c: httpx.Client, vid: str, cond, timeout_s: float, poll_s: float = 0.05) -> dict:
    """Poll a job until cond(state) or its end; the last state."""
    t_end = time.monotonic() + timeout_s
    while True:
        s = _state(c, vid)
        if cond(s) or s.get("status") in ("completed", "failed") or time.monotonic() > t_end:
            return s
        time.sleep(poll_s)


def _calls(ctx) -> dict:
    """Every group's cases, then the API calls on that state: {"jobs": {id: record}, "calls": {group: [...]}}
    (memo). The calls run right after the first group only: the reference's lists held that group's jobs."""
    if "video_pass" in ctx.shared:
        return ctx.shared["video_pass"]
    v = _setup(ctx)
    jobs, calls = {}, {}
    with _http(ctx) as c:
        for i, g in enumerate(v["groups"]):
            names = {"media": v["media"]}
            before, after = vd.split_cases(_cases(v, g))
            for case_ in before:
                ctx.check_budget()
                jobs[case_["id"]] = rec = _run(ctx, c, v, case_)
                names.setdefault("first", rec.get("job_id") or "none")
            if i == 0:
                # text fields of the replies are compared with the job ids and the media directory masked
                calls[g] = [vd.api_call(c, call, names) for call in v["spec"]["calls"]]
            for case_ in after:
                ctx.check_budget()
                jobs[case_["id"]] = _run(ctx, c, v, case_)
    ctx.artifact("video.jobs.jsonl", [{"id": k, **r} for k, r in jobs.items()])
    for g, rows in calls.items():
        ctx.artifact(f"video.calls.{g}.jsonl", rows)
    ctx.shared["video_pass"] = {"jobs": jobs, "calls": calls}
    return ctx.shared["video_pass"]


@case("video.equivalence", order=0)
def equivalence(ctx):
    """Every case's MP4 is the reference engine's, byte for byte."""
    v = _setup(ctx)
    jobs = _calls(ctx)["jobs"]
    bad = [b for b in (_judge(v, c, jobs[c["id"]]) for c in _cases(v)) if b]
    ctx.rec.metric("cases", len(jobs))
    ctx.rec.metric("seconds", {k: r["seconds"] for k, r in jobs.items()})
    ctx.rec.metric("differences", bad)
    check(jobs and not bad, f"{len(bad)} of {len(jobs)} cases: {'; '.join(bad[:3])}")


@case("video.api", order=1)
def api(ctx):
    """Routes, statuses, fields and error bodies are the reference's, or an approved difference."""
    v = _setup(ctx)
    calls = _calls(ctx)["calls"]
    problems, approved = [], []
    for g, rows in calls.items():
        ref = {r["id"]: r for r in v["ref"]["calls"].get(g, [])}
        for call, row in zip(v["spec"]["calls"], rows):
            if row["id"] not in ref:
                problems.append(f"{row['id']}: no reference")
                continue
            for where, text in vd.call_differences(ref[row["id"]], row, v["media"]):
                why = vd.approved(v["spec"], call, where)
                (approved if why else problems).append(f"{row['id']} {where}: {text}" + (f" [{why}]" if why else ""))
    refused = _refusals(ctx, v)
    problems += refused
    ctx.rec.metric("calls", sum(map(len, calls.values())))
    ctx.rec.metric("approved_differences", approved)
    ctx.rec.metric("problems", problems)
    check(not problems, f"{len(problems)} reply difference(s): {'; '.join(problems[:4])}")


def _refusals(ctx, v: dict) -> list[str]:
    """The case file's "refusals": requests this server must turn down although the reference engine accepts
    them (a limit of the model card). Each one whose group this server serves must get its status and an error
    message that names every word of its "mentions" (case-insensitive). A job that was accepted is deleted."""
    problems, rows = [], []
    with _http(ctx, timeout=60) as c:
        for x in v["spec"].get("refusals") or ():
            if x["group"] not in v["groups"]:
                continue
            r = c.post("/v1/videos", json=_body(v, x), headers={"connection": "close"})
            text = r.text[:2000]
            rows.append({"id": x["id"], "status": r.status_code, "body": text})
            if r.status_code == 200:
                try:
                    c.delete(f"/v1/videos/{r.json()['id']}")
                except (httpx.HTTPError, ValueError, KeyError):
                    pass
            if r.status_code != int(x["status"]):
                problems.append(f"{x['id']}: status {r.status_code}, want {x['status']} ({text[:160]})")
                continue
            try:
                j = r.json()
                err = j.get("error") if isinstance(j, dict) else None
                msg = (err.get("message") if isinstance(err, dict) else err) or (j.get("detail") if isinstance(j, dict) else None)
            except ValueError:
                msg = None
            missing = [w for w in x.get("mentions") or () if w.lower() not in str(msg or "").lower()]
            if not msg or missing:
                problems.append(f"{x['id']}: the error does not name {missing or 'anything'} ({text[:160]})")
    ctx.rec.metric("refusals", rows)
    return problems


@case("video.output", order=2)
def output(ctx):
    """Each MP4 is H.264 + AAC with the size, frames, rates and length its request asked for, and decodes."""
    v = _setup(ctx)
    jobs = _calls(ctx)["jobs"]
    fps, (mul, add) = int(_opt(ctx, "video.fps", 24)), _opt(ctx, "video.frame_align", [1, 0])
    tol = float(_opt(ctx, "video.av_tolerance_s", 0.1))
    bad, worst = [], 0.0
    for c in _cases(v):
        rec = jobs[c["id"]]
        want = float(c["body"]["target"]["duration_seconds"]) * fps
        frames = next(n for n in range(add, 10 ** 6, mul) if n >= want)
        for o in rec["outputs"]:
            f, p = _mp4_dir(ctx) / f"{c['id']}-{o['variant']}.mp4", o.get("probe")
            if not p:
                bad.append(f"{f.name}: ffprobe cannot read it")
                continue
            s = {x["codec_type"]: x for x in p["streams"]}
            vi, au = s.get("video") or {}, s.get("audio") or {}
            got = {"video": vi.get("codec_name"), "audio": au.get("codec_name"), "pix": vi.get("pix_fmt"),
                   "size": f"{vi.get('width')}x{vi.get('height')}", "frames": vi.get("nb_frames"),
                   "rate": vi.get("avg_frame_rate"), "hz": au.get("sample_rate"), "channels": au.get("channels")}
            exp = {"video": "h264", "audio": "aac", "pix": "yuv420p", "size": rec["record"].get("size"),
                   "frames": str(frames), "rate": f"{fps}/1", "hz": str(_opt(ctx, "video.audio_hz", 32000)), "channels": 2}
            bad += [f"{f.name} {k}: {got[k]}, want {exp[k]}" for k in exp if got[k] != exp[k]]
            drift = abs(float(vi.get("duration") or 0) - float(au.get("duration") or 0))
            worst = max(worst, drift)
            if drift > tol:
                bad.append(f"{f.name}: video and audio lengths {drift:.3f} s apart")
            d = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-f", "null", "-"], capture_output=True,
                               text=True, timeout=300)
            if d.returncode or d.stderr.strip():
                bad.append(f"{f.name}: decode: {d.stderr.strip()[:120]}")
    ctx.rec.metric("av_length_difference_s_max", round(worst, 4))
    ctx.rec.metric("problems", bad)
    check(jobs and not bad, f"{len(bad)} problem(s): {'; '.join(bad[:4])}")


@case("video.mixed", order=3)
def mixed(ctx):
    """Jobs of every task queued together in a shuffled order: still the reference's bytes, every one."""
    v = _setup(ctx)
    if len(v["groups"]) < 2:
        raise Skip("the server serves one group of cases")
    todo = [c for c in _cases(v) if not c.get("same_as") and int(c["body"].get("num_outputs_per_prompt") or 1) == 1]
    random.Random(1).shuffle(todo)
    switches = sum(a["group"] != b["group"] for a, b in zip(todo, todo[1:]))
    depth = int(_opt(ctx, "video.mixed_depth", 4))
    bad, it, lock = [], iter(todo), threading.Lock()

    def work():
        with _http(ctx) as c:
            while True:
                with lock:
                    case_ = next(it, None)
                if case_ is None:
                    return
                try:
                    why = _judge(v, case_, _run(ctx, c, v, case_, ".mixed"))
                except Exception as exc:  # noqa: BLE001 - a job that could not run is a failed job
                    why = f"{case_['id']}: {type(exc).__name__}: {exc}"
                if why:
                    bad.append(why)

    ts = [threading.Thread(target=work) for _ in range(depth)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    ctx.rec.metric("order", [c["id"] for c in todo])
    ctx.rec.metric("group_changes", switches)
    check(switches >= 3, f"the order changes group only {switches} times")
    check(not bad, f"{len(bad)} of {len(todo)} jobs: {'; '.join(bad[:3])}")


@case("video.fallback", order=4)
def fallback(ctx):
    """Prompts whose length takes the engine's attention fallback: served, repeatable, later jobs unaffected."""
    v = _setup(ctx)
    prompts = v["spec"].get("fallback") or []
    if not prompts:
        raise Skip("the case file has no fallback prompts")
    ctl = _first(v)[0]
    shas, bad = {}, []
    with _http(ctx) as c:
        for p in prompts:
            for k in (0, 1):
                rec = vd.run_job(c, _body(v, ctl, prompt=p["prompt"]), _mp4_dir(ctx), f"fallback-{p['id']}-{k}",
                                 poll_s=float(_opt(ctx, "video.poll_s", 0.5)))
                if (rec.get("record") or {}).get("status") != "completed":
                    bad.append(f"{p['id']}: {str(rec.get('record') or rec.get('post_reply'))[:160]}")
                    break
                shas.setdefault(p["id"], []).append(rec["outputs"][0]["sha256"])
            why = _judge(v, ctl, _run(ctx, c, v, ctl, f".after-{p['id']}"))
            bad += [f"after {p['id']}: {why}"] if why else []
    bad += [f"{k}: the same request gave two outputs" for k, s in shas.items() if len(set(s)) > 1]
    ctx.rec.metric("sha256", shas)
    check(not bad, "; ".join(bad[:4]))


def _half_upload(ctx, raw: bytes) -> None:
    """Open a POST, send part of its body, drop the connection."""
    u = httpx.URL(ctx.client.base_url)
    with socket.create_connection((u.host, u.port), timeout=20) as s:
        s.sendall(b"POST /v1/videos HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: "
                  + str(len(raw)).encode() + b"\r\n\r\n" + raw[:len(raw) // 2])
        time.sleep(0.2)


def _vram(ctx) -> float | None:
    s = ctx.guard.samples[-1] if ctx.guard is not None and ctx.guard.samples else {}
    return float(sum(s["vram_per_gpu"])) if s.get("vram_per_gpu") else None


@case("video.lifecycle", order=5)
def lifecycle(ctx):
    """Jobs deleted while queued, denoising and encoding; clients gone mid upload and mid download; a full queue."""
    v = _setup(ctx)
    ctl = _first(v)[0]
    body = _body(v, ctl)
    log, log_at = rb._log_source(ctx)
    gen0 = getattr(ctx.server, "generation", None)
    gauges = rb.zero_gauges(ctx)
    ab = str(ctx.model.get("video.metrics.aborts"))
    bad, gone = [], []
    with _http(ctx) as c:
        bad += [b for b in [_judge(v, ctl, _run(ctx, c, v, ctl, ".before"))] if b]
        time.sleep(3)
        vram0, n0 = _vram(ctx), {p: _count(ctx, f'{ab}{{phase="{p}"}}') for p in ("queue", "denoise", "encode")}
        watch = rb.Watch(ctx, 2.0, gauges).start()
        try:
            def drop(vid):
                r = c.delete(f"/v1/videos/{vid}")
                check(r.status_code == 200 and r.json().get("status") == "deleted", f"DELETE: {r.status_code} {r.text[:120]}")
                gone.append(vid)

            def until(phase, t=90.0):
                end = time.monotonic() + t
                while _count(ctx, f'{ab}{{phase="{phase}"}}') <= n0[phase] and time.monotonic() < end:
                    time.sleep(0.2)
                return _count(ctx, f'{ab}{{phase="{phase}"}}') > n0[phase]

            keep = _post(c, body)          # runs to its end: nothing below may change it
            drop(_post(c, body))           # queued behind it
            s = _wait(c, keep, lambda s: False, 600)
            got = c.get(f"/v1/videos/{keep}/content").content
            why = _judge(v, ctl, {"record": s, "outputs": [{"sha256": vd.sha(got)}]})
            bad += [f"the job ahead of a deleted one: {why}"] if why else []
            hit = {"queue": until("queue", 5)}
            vid = _post(c, body)
            _wait(c, vid, lambda s: 5 <= (s.get("progress") or 0) < 90, 300)
            drop(vid)
            hit["denoise"] = until("denoise")
            hit["encode"] = False
            for _ in range(4):             # at 99 the denoise loop has ended and the output is being written
                vid = _post(c, body)
                s = _wait(c, vid, lambda s: (s.get("progress") or 0) >= 99, 300, poll_s=0.02)
                if s.get("status") == "completed":
                    continue
                drop(vid)
                hit["encode"] = until("encode")
                if hit["encode"]:
                    break
            raw = json.dumps(body).encode()
            for _ in range(8):
                _half_upload(ctx, raw)
                with c.stream("GET", f"/v1/videos/{keep}/content") as r:
                    next(r.iter_raw(1024), None)
            limit = int(_opt(ctx, "video.queue_limit", 0))
            full = None
            if limit:
                posts = []
                for _ in range(limit + 4):
                    r = c.post("/v1/videos", json=body)
                    if r.status_code == 200:
                        posts.append(r.json()["id"])
                    else:
                        full = r.status_code
                        break
                for vid in reversed(posts):
                    drop(vid)
            else:
                ctx.rec.note("video.queue_limit not set: the full queue was not tried")
            high = rb.drain(ctx, gauges, {}, float(_opt(ctx, "lifecycle.drain_s", 180.0)))
            why = _judge(v, ctl, _run(ctx, c, v, ctl, ".after"))
            bad += [f"after the injections: {why}"] if why else []
            left = [x for x in gone if c.get(f"/v1/videos/{x}").status_code != 404]
            store = _opt(ctx, "video.store_dir", None)
            files = [str(p.name) for p in Path(str(store)).rglob("*") if any(x in p.name for x in gone)] if store else []
            time.sleep(3)
            vram1 = _vram(ctx)
        finally:
            watch.stop()
    fatal = rb.fatal_lines(ctx, log, log_at)
    ctx.rec.metric("aborted", hit)
    ctx.rec.metric("queue_full_status", full)
    ctx.rec.metric("vram_mib", [vram0, vram1])
    ctx.rec.metric("gauges_after_drain", high)
    ctx.rec.metric("unhealthy_samples", watch.unhealthy[:10])
    check(not bad, "; ".join(bad[:3]))
    check(all(hit.values()), f"deleted jobs not counted as aborted in: {[k for k, x in hit.items() if not x]}")
    check(full in (None, 429), f"a full queue answered {full}")
    check(not limit or full == 429, f"{limit + 4} jobs were queued with a limit of {limit}")
    check(not left and not files, f"deleted jobs still there: {left[:3]} {files[:3]}")
    check(not high, f"gauges not back after the load: {high}")
    check(not watch.unhealthy, f"/health not 200, first {watch.unhealthy[:1]}")
    check(not fatal, f"fatal server log lines: {fatal[:3]}")
    if ctx.server is not None:
        check(ctx.server.generation == gen0 and ctx.server.alive(), "the server restarted or exited")
    if vram0 is not None and vram1 is not None:
        ctx.rec.gate("video_vram_growth_mib_max", vram1 - vram0, op="<=", threshold=256.0, source="case")


@case("video.restart", managed_only=True, destructive=True, order=90)
def restart(ctx):
    """SIGTERM during a job, then a start: the finished job is still there, the others failed, outputs unchanged."""
    v = _setup(ctx)
    ctls = _first(v, len(v["groups"]))
    ctl = ctls[0]
    with _http(ctx) as c:
        keep = _post(c, _body(v, ctl))
        _wait(c, keep, lambda s: False, 600, 0.2)
        # video.restart_cut_extra: fields added to the two jobs that the stop cuts, so a test engine can hold
        # them in progress until it is stopped instead of racing the stop
        extra = dict(_opt(ctx, "video.restart_cut_extra", {}) or {})
        cut = [_post(c, {**_body(v, ctl), **extra}) for _ in range(2)]
        _wait(c, cut[0], lambda s: 5 <= (s.get("progress") or 0) < 90, 300)
    ctx.snapshot_metrics()
    res = ctx.server.stop(signal.SIGTERM)
    left = ctx.server.orphans()
    ctx.rec.metric("exit", {"code": res.exit_code, "seconds": round(res.seconds, 2), "killed": res.killed})
    ctx.server.cleanup()
    ctx.client.close()
    ctx.server.start()
    ctx.client = ctx.new_client()
    with _http(ctx) as c:
        kept = c.get(f"/v1/videos/{keep}/content")
        states = [_state(c, x) for x in cut]
        after = [_judge(v, x, _run(ctx, c, v, x, ".restarted")) for x in ctls]
    ctx.rec.metric("cut_jobs", [{"status": s.get("status"), "error": s.get("error")} for s in states])
    check(not res.killed and res.exit_code == 0, f"exit {res.exit_code} killed={res.killed}")
    check(not left, f"processes left after the server exited: {left[:8]}")
    check(kept.status_code == 200 and vd.sha(kept.content) == v["ref"]["sha256"][ctl["id"]][0],
          f"the finished job after the restart: {kept.status_code}")
    want = str(_opt(ctx, "video.restart_error", ""))
    check(all(s.get("status") == "failed" and want in json.dumps(s.get("error")) for s in states),
          f"unfinished jobs after the restart: {states}"[:300])
    check(not any(after), "; ".join(a for a in after if a))


def hour_work(rows: list[dict], t0: float, hours: int) -> list[float]:
    """Reference seconds of the jobs completed in each full hour from t0."""
    out = [0.0] * hours
    for r in rows:
        h = int((r["t"] - t0) // 3600)
        if r["ok"] and 0 <= h < hours:
            out[h] += r["work"]
    return [round(x, 1) for x in out]


@case("video.soak", order=20)
def soak(ctx):
    """Every task's jobs back to back for hours, one in 50 deleted: every output the reference's, no leak, no slowdown."""
    from testkit.suites import stability as st

    if _opt(ctx, "video.soak_hours", None) is None:
        raise Skip("runs in a job of its own: --set video.soak_hours=H")
    v = _setup(ctx)
    hours = float(_opt(ctx, "video.soak_hours", 6.0))
    length = 10.0 if ctx.quick else hours * 3600.0
    depth = int(_opt(ctx, "video.soak_depth", 3))
    every = max(1, int(round(1 / float(_opt(ctx, "video.soak_abort_share", 0.02)))))
    mix = [c for c in _cases(v) if not c.get("same_as") and int(c["body"].get("num_outputs_per_prompt") or 1) == 1]
    gauges = rb.zero_gauges(ctx) + [str(_opt(ctx, "video.metrics.jobs_stored", "none"))]
    log, log_at = rb._log_source(ctx)
    gen0 = getattr(ctx.server, "generation", None)
    with _http(ctx) as c:   # every task once first: first-use work is not the load's
        warm = [w for w in (_judge(v, x, _run(ctx, c, v, x, ".warm")) for x in _first(v, len(v["groups"]))) if w]
    check(not warm, f"before the load: {warm[:2]}")
    scope = st.vram_scope(ctx)
    mon = st.Monitor(ctx, 1.0 if ctx.quick else 60.0, scope).start()
    watch = rb.Watch(ctx, 1.0 if ctx.quick else 30.0, gauges).start()
    lock, n, rows, rng = threading.Lock(), [0], [], random.Random(7)
    block: list[dict] = []
    t0 = time.time()
    t_end = t0 + length

    def take():
        """The next job: whole shuffled blocks of the mix, so every hour holds the same work."""
        with lock:
            if not block:
                block.extend(rng.sample(mix, len(mix)))
            n[0] += 1
            return n[0], block.pop()

    def give_up() -> bool:
        return sum(not r["ok"] and not r["deleted"] for r in rows) >= 10

    def work():
        with _http(ctx) as c:
            while time.time() < t_end and not give_up() and not (ctx.server is not None and not ctx.server.alive()):
                i, case_ = take()
                row = {"i": i, "case": case_["id"], "ok": False, "deleted": i % every == 0, "why": None,
                       "work": float(v["ref"]["seconds"].get(case_["id"]) or 1.0)}
                try:
                    if row["deleted"]:
                        vid = _post(c, _body(v, case_))
                        stop_at = (i // every) % 3 * 45    # right away, at 45 % or at 90 %
                        _wait(c, vid, lambda s: (s.get("progress") or 0) >= stop_at, 600)
                        row["status"] = c.delete(f"/v1/videos/{vid}").status_code
                        row["why"] = None if row["status"] == 200 else f"DELETE {row['status']}"
                    else:
                        rec = _run(ctx, c, v, case_, f".soak{i % depth}")
                        row["why"], row["seconds"] = _judge(v, case_, rec), rec["seconds"]
                        row["ok"] = row["why"] is None
                except Exception as exc:  # noqa: BLE001 - counted as a failed job
                    row["why"] = f"{case_['id']}: {type(exc).__name__}: {exc}"
                row["t"] = time.time()
                with lock:
                    rows.append(row)
                if row["why"]:
                    time.sleep(1)

    ts = [threading.Thread(target=work) for _ in range(depth)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    t_done = time.time()
    high = rb.drain(ctx, rb.zero_gauges(ctx), {}, float(_opt(ctx, "lifecycle.drain_s", 180.0)))
    mrows = mon.stop()
    watch.stop()
    ttl, stored = float(_opt(ctx, "video.ttl_s", 0)), None
    if ttl:   # finished jobs must be swept: the store's sweeper runs once a minute
        end = time.monotonic() + ttl + float(_opt(ctx, "video.sweep_s", 60.0)) + 20
        while (stored := _count(ctx, gauges[-1])) > 0 and time.monotonic() < end:
            time.sleep(1.0)
    jobs = [r for r in rows if not r["deleted"]]
    fails = [r["why"] for r in rows if r["why"]]
    per_h = hour_work(rows, t0, int((t_done - t0) // 3600))
    ratio = round(per_h[-1] / per_h[0], 4) if len(per_h) >= 2 and per_h[0] else None
    fatal = rb.fatal_lines(ctx, log, log_at)
    ctx.artifact("soak.jobs.jsonl", rows)
    ctx.artifact("soak.monitor.jsonl", mrows)
    ctx.artifact("soak.gauges.jsonl", watch.rows)
    ctx.rec.metric("hours", round((t_done - t0) / 3600, 2))
    ctx.rec.metric("jobs", len(jobs))
    ctx.rec.metric("deleted", len(rows) - len(jobs))
    ctx.rec.metric("failed", len(fails))
    ctx.rec.metric("first_failures", fails[:5])
    ctx.rec.metric("work_by_hour", per_h)
    ctx.rec.metric("last_over_first_hour", ratio)
    ctx.rec.metric("jobs_stored_after", stored)
    ctx.rec.metric("gauges_after_drain", high)
    ctx.rec.metric("unhealthy_samples", watch.unhealthy[:10])
    ctx.rec.metric("fatal_log_lines", fatal[:10])
    check(jobs, "no job ran")
    check(not fails, f"{len(fails)} of {len(rows)} jobs failed: {fails[:3]}")
    check(not watch.unhealthy, f"/health not 200 in {len(watch.unhealthy)} samples, first {watch.unhealthy[:1]}")
    if ctx.server is not None:
        check(ctx.server.generation == gen0 and ctx.server.alive(), "the server restarted or exited")
    check(not high, f"gauges not back after the load: {high}")
    check(not fatal, f"fatal server log lines: {fatal[:3]}")
    check(not stored, f"{stored} finished job(s) still stored {ttl:.0f} s after their time to live")
    if not ctx.quick:
        check(t_done - t0 >= length - 1, f"the load ended after {(t_done - t0) / 3600:.2f} of {hours:g} h")
    if ratio is None:
        ctx.rec.note(f"throughput by hour not judged: {len(per_h)} full hour(s) measured")
    else:
        ctx.rec.gate("robust_tput_last_first_min", ratio, metric="last_over_first_hour")
    st._gate_trend(ctx, mrows, "rss_mib", "rss_slope_mib_per_h_max", "MiB", 256.0)
    if scope["mode"] == "not_applicable":
        ctx.rec.metric("vram_gate", "not_applicable")
    else:
        st._gate_trend(ctx, mrows, "vram_mib", "vram_slope_mib_per_h_max", "MiB", 256.0)
    st._gate_trend(ctx, mrows, "fds", "fd_slope_per_h_max", "fds", 64.0)
