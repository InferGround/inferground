"""A CPU stand-in of a video server, for the self-tests of the video suite.

Jobs run one at a time: a denoise loop of --step-s steps, an encode pause, then an MP4 (ffmpeg makes one per
request shape) whose bytes follow from the request. Faults: drift (the same request gives other bytes every
time), leak (a deleted job's record stays), lost (a restart forgets the finished jobs), no_reference_limits
(accepts more reference files than the model card allows: 12 in all, 9 images, 3 videos, 3 audio files).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import signal
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

A: argparse.Namespace
JOBS: dict[str, dict] = {}
ORDER: "queue.Queue[str]" = queue.Queue()
COUNT: dict[str, float] = {}
LOCK = threading.RLock()
PRE = "inferground:mxh3_"
STEPS = 20
SHAPES: dict[float, bytes] = {}


def bump(series: str) -> None:
    with LOCK:
        COUNT[series] = COUNT.get(series, 0) + 1


def movie(seconds: float) -> bytes:
    """A valid MP4 of a 17n + 5 frame count, 24 fps, 32 kHz stereo."""
    if seconds not in SHAPES:
        frames = next(n for n in range(5, 10 ** 4, 17) if n >= seconds * 24)
        d = frames / 24
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "a.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc=size=64x64:rate=24:duration={d + 1}",
                            "-f", "lavfi", "-i", f"anullsrc=r=32000:cl=stereo:d={d}", "-frames:v", str(frames),
                            "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac", "-t", str(d), str(f)], check=True)
            SHAPES[seconds] = f.read_bytes()
    return SHAPES[seconds]


def record(j: dict) -> dict:
    return {k: j[k] for k in ("id", "object", "status", "progress", "size", "num_outputs", "error", "created_at")}


def save(j: dict) -> None:
    (Path(A.store) / f"{j['id']}.json").write_text(json.dumps({k: v for k, v in j.items() if k != "gone"}))


def forget(vid: str) -> None:
    for f in Path(A.store).glob(f"{vid}*"):
        f.unlink(missing_ok=True)


def run(j: dict, held: list) -> None:
    body = j["body"]
    group = "ref2va" if body["task"] == "ref2va" else "fl2va"
    if held[0] != group:
        held[0] = group
        bump(f'{PRE}dit_swaps_total{{to="{group}"}}')
    if group == "ref2va":
        bump(f'{PRE}ref2va_prefetch_total{{result="hit"}}')

    def gone(phase: str) -> bool:
        if j.get("gone"):
            bump(f'{PRE}aborts_total{{phase="{phase}"}}')
        return bool(j.get("gone"))

    for i in range(j["num_outputs"]):
        for s in range(STEPS):
            if gone("denoise"):
                return
            time.sleep(A.step_s)
            j["status"], j["progress"] = "in_progress", min(99, int(100 * (i + (s + 1) / STEPS) / j["num_outputs"]))
            while body.get("fake_hold") and j["progress"] >= 50 and not j.get("gone"):
                time.sleep(0.05)   # a job asked to hold stays in progress until the server is stopped
        time.sleep(A.step_s * 6)
        if gone("encode"):
            return
        key = json.dumps(body, sort_keys=True) + str(i) + (os.urandom(4).hex() if "drift" in A.fault else "")
        h = hashlib.sha512(key.encode()).digest()
        # a trailing 'free' box keeps the file valid
        (Path(A.store) / f"{j['id']}-{i}.mp4").write_bytes(
            movie(float(body["target"]["duration_seconds"])) + (8 + len(h)).to_bytes(4, "big") + b"free" + h)
    with LOCK:
        if not gone("encode"):
            j.update(status="completed", progress=100, done_at=time.time())
            bump(f'{PRE}requests_total{{status="completed"}}')
            save(j)


def worker() -> None:
    held = ["fl2va"]
    while True:
        vid = ORDER.get()
        j = JOBS.get(vid)
        if j is None:
            continue
        j["running"] = True
        run(j, held)
        j["running"] = False
        if j.get("gone"):
            forget(vid)


def sweeper() -> None:
    while A.ttl_s:
        time.sleep(0.2)
        with LOCK:
            for vid in [v for v, j in JOBS.items() if j.get("done_at") and time.time() - j["done_at"] > A.ttl_s]:
                JOBS.pop(vid)
                forget(vid)
                bump(f'{PRE}jobs_swept_total{{reason="ttl"}}')


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def send(self, status, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body).encode()
        if status in (400, 422, 429):
            bump(f'{PRE}rejected_requests_total{{code="{status}"}}')
        try:
            self.send_response(status)
            self.send_header("content-type", ctype)
            self.send_header("content-length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        except OSError:
            self.close_connection = True

    def do_POST(self):
        n = int(self.headers.get("content-length") or 0)
        raw = self.rfile.read(n)
        if len(raw) < n:
            self.close_connection = True
            return None
        if "multipart" in (self.headers.get("content-type") or ""):
            return self.send(422, {"detail": [{"msg": "bad field"}]})
        try:
            body = json.loads(raw)
            assert isinstance(body, dict) and body["prompt"] and body["task"] in ("t2va", "fl2va", "ref2va")
            assert 4 <= body["target"]["duration_seconds"] <= 15
        except Exception:  # noqa: BLE001 - any bad request
            return self.send(400, {"detail": "bad request"})
        if "no_reference_limits" not in A.fault:   # the model card's limits on reference files
            kinds = [c.get("type") for c in body.get("conditions") or () if c.get("role") == "reference"]
            n = {"image": kinds.count("image"), "video": kinds.count("video") + kinds.count("video_audio"),
                 "audio": kinds.count("audio")}
            for k, most in (("image", 9), ("video", 3), ("audio", 3)):
                if n[k] > most:
                    return self.send(400, {"error": {"message": f"at most {most} reference {k} files, got {n[k]}"}})
            if len(kinds) > 12:
                return self.send(400, {"error": {"message": f"at most 12 reference files in all, got {len(kinds)}"}})
        with LOCK:
            if A.queue_limit and sum(j["status"] == "queued" and not j.get("running") for j in JOBS.values()) >= A.queue_limit:
                return self.send(429, {"detail": "queue full"})
            vid = os.urandom(4).hex() + "-0000-0000-0000-" + os.urandom(6).hex()
            j = {"id": vid, "object": "video", "status": "queued", "progress": 0, "size": "64x64", "error": None,
                 "num_outputs": int(body.get("num_outputs_per_prompt") or 1), "created_at": int(time.time()), "body": body}
            JOBS[vid] = j
            save(j)
        ORDER.put(vid)
        return self.send(200, record(j))

    def do_GET(self):
        path, _, query = self.path.partition("?")
        if path == "/metrics":
            with LOCK:
                live = [j for j in JOBS.values() if j["status"] in ("queued", "in_progress")]
                gauges = {"num_queue_reqs": sum(not j.get("running") for j in live), "jobs_stored": len(JOBS),
                          "num_running_reqs": sum(bool(j.get("running")) for j in live)}
                text = "".join(f"{PRE}{k} {v}\n" for k, v in gauges.items()) + "".join(f"{k} {v}\n" for k, v in COUNT.items())
            return self.send(200, text.encode(), "text/plain")
        if path in ("/health", "/health_generate"):
            return self.send(200, {"status": "ok"})
        if path == "/v1/models":
            return self.send(200, {"data": [{"id": "fake-video", "owned_by": A.owner}]})
        if path == "/v1/videos":
            with LOCK:
                return self.send(200, {"object": "list", "data": [record(j) for j in JOBS.values()]})
        parts = path.strip("/").split("/")
        job = JOBS.get(parts[2]) if len(parts) > 2 and parts[:2] == ["v1", "videos"] else None
        if not job:
            return self.send(404, {"detail": "Not Found"})
        if len(parts) == 4:
            f = Path(A.store) / f"{job['id']}-{int(query.partition('=')[2] or 0)}.mp4"
            if job["status"] != "completed" or not f.is_file():
                return self.send(404, {"detail": "no such output"})
            return self.send(200, f.read_bytes(), "video/mp4")
        return self.send(200, record(job))

    def do_DELETE(self):
        vid = self.path.rsplit("/", 1)[-1]
        with LOCK:
            j = JOBS.get(vid) if "leak" in A.fault else JOBS.pop(vid, None)
            if j is None:
                return self.send(404, {"detail": "Not Found"})
            j["gone"] = True
            if j["status"] == "queued" and not j.get("running"):
                bump(f'{PRE}aborts_total{{phase="queue"}}')
            if not j.get("running"):
                forget(vid)
        return self.send(200, {**record(j), "status": "deleted"})

    do_PUT = do_POST


def main() -> None:
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--store", default=None)
    ap.add_argument("--step-s", type=float, default=0.0)
    ap.add_argument("--queue-limit", type=int, default=0)
    ap.add_argument("--ttl-s", type=float, default=0)
    ap.add_argument("--owner", default="fake")
    ap.add_argument("--fault", action="append", default=[])
    A = ap.parse_args()
    tmp = None
    if A.store is None:
        tmp = tempfile.TemporaryDirectory()
        A.store = tmp.name
    Path(A.store).mkdir(parents=True, exist_ok=True)
    for f in Path(A.store).glob("*.json"):
        j = json.loads(f.read_text())
        if j["status"] != "completed":
            j.update(status="failed", error={"message": "server restarted before the job finished"})
        if "lost" not in A.fault:
            JOBS[j["id"]] = {**j, "running": False}
    for t in (worker, sweeper):
        threading.Thread(target=t, daemon=True).start()
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    ThreadingHTTPServer(("127.0.0.1", A.port), H).serve_forever()


if __name__ == "__main__":
    main()
