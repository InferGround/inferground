"""Freeze the official-method prompts as token ids (run inside an SGLang environment; CPU only).

The official method is SGLang bench_serving with
  --dataset-name random --dataset-path ShareGPT --random-input-len 8192
  --random-output-len 1024 --random-range-ratio 1.0 --num-prompts 512 --seed 42 --tokenize-prompt
This runs bench_serving's own argument parser, seeding, tokenizer loading and
get_dataset() in that order, captures the sampled rows and stops before any
network use, so the frozen prompts are exactly what that client would send.
The output is canonical JSON (no spaces) of the list of token-id lists, so its
sha256 is the corpus id. Same procedure as the GLM-5.3 C256 calibration tool.

usage: <sglang python> -m testkit.bench.freeze_corpus --tokenizer DIR --dataset ShareGPT.json --out FILE
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--input-len", type=int, default=8192)
    ap.add_argument("--output-len", type=int, default=1024)
    ap.add_argument("--num-prompts", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    import sglang.benchmark.serving as serving  # type: ignore[import-not-found]

    captured = {}

    class Captured(Exception):
        pass

    original = serving.get_dataset

    def intercept(args, tok, model_id=None):
        captured["rows"] = original(args, tok, model_id)
        raise Captured()

    def no_network(*args, **kwargs):
        raise ConnectionError("network disabled while freezing the corpus")

    serving.get_dataset = intercept
    serving.requests.get = no_network
    serving.requests.post = no_network
    sys.argv = ["bench_serving", "--backend", "sglang", "--host", "127.0.0.1", "--port", "9",
                "--model", a.tokenizer, "--tokenizer", a.tokenizer, "--dataset-name", "random",
                "--dataset-path", a.dataset, "--random-input-len", str(a.input_len),
                "--random-output-len", str(a.output_len), "--random-range-ratio", "1.0",
                "--num-prompts", str(a.num_prompts), "--max-concurrency", "256",
                "--warmup-requests", "64", "--seed", str(a.seed), "--disable-tqdm",
                "--tokenize-prompt", "--ready-check-timeout-sec", "0"]
    try:
        serving.cli_main()
    except Captured:
        pass
    prompts = [list(map(int, row.prompt)) for row in captured["rows"]]
    raw = json.dumps(prompts, separators=(",", ":")).encode()
    Path(a.out).write_bytes(raw)
    print(json.dumps({"out": a.out, "sha256": hashlib.sha256(raw).hexdigest(), "prompts": len(prompts),
                      "input_lens": sorted({len(p) for p in prompts})}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
