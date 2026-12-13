"""A CPU stand-in of a video server: jobs complete at once, the output bytes follow from the request."""
import hashlib
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

JOBS: dict = {}
DRIFT = "--drift" in sys.argv     # the same request gives other bytes the second time


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, status, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("content-length") or 0))
        try:
            body = json.loads(raw)
            assert isinstance(body, dict) and body["prompt"] and body["task"] in ("t2va", "fl2va", "ref2va")
            assert 4 <= body["target"]["duration_seconds"] <= 15
        except Exception:  # noqa: BLE001 - any bad request
            return self.send(400, {"detail": "bad request"})
        vid = f"job-{len(JOBS)}"
        salt = str(len(JOBS)).encode() if DRIFT else b""
        JOBS[vid] = {"body": raw + salt, "n": int(body.get("num_outputs_per_prompt") or 1)}
        self.send(200, {"id": vid, "status": "queued"})

    def do_GET(self):
        path, _, query = self.path.partition("?")
        if path == "/health":
            return self.send(200, {"status": "ok"})
        parts = path.strip("/").split("/")
        job = JOBS.get(parts[2]) if len(parts) > 2 else None
        if not job:
            return self.send(404, {"detail": "Not Found"})
        if len(parts) == 4:
            i = int(query.partition("=")[2] or 0)
            if i >= job["n"]:
                return self.send(404, {"detail": "no such variant"})
            return self.send(200, hashlib.sha512(job["body"] + bytes([i])).digest(), "video/mp4")
        self.send(200, {"id": parts[2], "status": "completed", "num_outputs": job["n"]})

    def do_DELETE(self):
        vid = self.path.rsplit("/", 1)[-1]
        self.send(200 if JOBS.pop(vid, None) else 404, {"id": vid, "status": "deleted"})

    do_PUT = do_POST


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
