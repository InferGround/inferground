"""Writes sglang_json_body_errors.json: what SGLang 0.5.23 answers to each JSON body of
sglang_json_body_cases.json at POST /v1/videos, up to VideoGenerationsRequest(**payload)
("OK" when that passes). Run with SGLang 0.5.23's Python (pydantic 2.14):
    <sglang venv>/bin/python -I gen_sglang_json_body_errors.py
The steps are video_api.create_video's non-multipart branch, in its order; the reference_url
image download is left out (no case has an image reference_url).
English-only code.
"""
import json
from pathlib import Path

from sglang.multimodal_gen.runtime.entrypoints.openai import video_api as V
from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import VideoGenerationsRequest as R

HERE = Path(__file__).resolve().parent


def answer(raw: bytes) -> str:
    try:
        body = json.loads(raw)
    except Exception:
        body = {}
    try:
        payload = dict(body or {})
        extra = payload.pop("extra_body", None)
        if isinstance(extra, str):
            extra = json.loads(extra)
        if isinstance(extra, dict):
            for key, value in V.flatten_extra_params(extra).items():
                payload.setdefault(key, value)
        extra_json = payload.pop("extra_json", None)
        if isinstance(extra_json, str):
            extra_json = json.loads(extra_json)
        if isinstance(extra_json, dict):
            for key, value in V.flatten_extra_params(extra_json).items():
                payload.setdefault(key, value)
        V.flatten_extra_params(payload)
        if payload.get("video_url") and not payload.get("video_path"):
            payload["video_path"] = payload["video_url"]
        if V._is_probably_video_source(payload.get("reference_url")):
            payload.setdefault("video_path", payload.get("reference_url"))
        if V._is_probably_video_source(payload.get("input_reference")):
            payload.setdefault("video_path", payload.get("input_reference"))
        R(**payload)
        return "OK"
    except Exception as e:
        return f"Invalid request body: {e}"


cases = json.loads((HERE / "sglang_json_body_cases.json").read_text())
out = [[c, answer(c.encode())] for c in cases]
(HERE / "sglang_json_body_errors.json").write_text(json.dumps(out, ensure_ascii=False, indent=0) + "\n")
