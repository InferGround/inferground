"""Generate an official C256 corpus from public sources: ShareGPT and a pinned Hugging Face tokenizer.

The official method is SGLang bench_serving with
  --dataset-name random --dataset-path ShareGPT --random-input-len 8192
  --random-output-len 1024 --random-range-ratio 1.0 --num-prompts 512 --seed 42 --tokenize-prompt
This module reproduces the prompts that client samples, without SGLang:
  1. seed Python's ``random`` with the seed;
  2. keep the ShareGPT conversations with at least two turns, take each one's first turn;
  3. shuffle them with ``random.shuffle``;
  4. walk the shuffled list, encode each first turn with the tokenizer (``AutoTokenizer``,
     ``encode`` with its default special tokens), skip empty encodings, and cut the ids to the
     input length or repeat them until they reach it, until there are num_prompts prompts.
With range ratio 1.0 every prompt has exactly the input length. The output is canonical JSON (no
spaces) of the list of token-id lists; its sha256 is what data/MANIFEST records, so a generated file
is checked like any imported one. Token ids are tokenizer specific; the ShareGPT text and the
generated token ids are not redistributed, only generated locally.

Needs the ``corpus`` extra (``pip install -e 'testkit[corpus]'``): transformers loads the tokenizer
(tokenizer files only, no model code is run) and huggingface_hub fetches them at the pinned revision.

usage: python -m testkit.bench.official_corpus --dataset ShareGPT.json --out FILE
           (--tokenizer DIR | --repo ORG/NAME --revision COMMIT [--tokenizer-cache DIR])
       [--input-len 8192] [--num-prompts 512] [--seed 42]
The usual way is `python -m testkit data import <corpus id> --allow-network`, which runs this with the
parameters recorded in data/MANIFEST and checks the sha256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

# Files AutoTokenizer reads from a tokenizer directory; absent ones are skipped.
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


def fetch_tokenizer(repo: str, revision: str, cache_dir: Path) -> Path:
    """Download the tokenizer files of ``repo`` at ``revision`` into cache_dir/<org>--<name>@<revision>."""
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
    from huggingface_hub.errors import EntryNotFoundError  # type: ignore[import-not-found]

    dst = Path(cache_dir) / f"{repo.replace('/', '--')}@{revision}"
    dst.mkdir(parents=True, exist_ok=True)
    got = []
    for name in TOKENIZER_FILES:
        try:
            hf_hub_download(repo, name, revision=revision, local_dir=dst)
            got.append(name)
        except EntryNotFoundError:
            continue
    if "tokenizer.json" not in got:
        raise FileNotFoundError(f"{repo}@{revision} has no tokenizer.json")
    return dst


def generate(tokenizer_dir: str | Path, sharegpt_path: str | Path, *, input_len: int = 8192,
             num_prompts: int = 512, seed: int = 42) -> bytes:
    """Canonical JSON bytes of the corpus (see the module docstring for the procedure)."""
    from transformers import AutoTokenizer  # type: ignore[import-not-found]

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    random.seed(seed)
    with open(sharegpt_path, encoding="utf-8") as fh:
        data = json.load(fh)

    def turns(d):
        return d.get("conversations", d.get("conversation", []))

    firsts = [turns(d)[0]["value"] for d in data if len(turns(d)) >= 2]
    random.shuffle(firsts)
    prompts: list[list[int]] = []
    for text in firsts:
        if len(prompts) == num_prompts:
            break
        ids = tok.encode(text)
        if not ids:
            continue
        if len(ids) > input_len:
            ids = ids[:input_len]
        else:
            ids = (ids * ((input_len + len(ids) - 1) // len(ids)))[:input_len]
        prompts.append([int(t) for t in ids])
    if len(prompts) != num_prompts:
        raise ValueError(f"only {len(prompts)} of {num_prompts} prompts from {sharegpt_path}")
    return json.dumps(prompts, separators=(",", ":")).encode()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="ShareGPT_V3_unfiltered_cleaned_split.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", help="a local directory with the tokenizer files")
    ap.add_argument("--repo", help="Hugging Face repository of the tokenizer (with --revision)")
    ap.add_argument("--revision", help="the repository commit the corpus was generated with")
    ap.add_argument("--tokenizer-cache", default="tokenizers", help="where --repo downloads go")
    ap.add_argument("--input-len", type=int, default=8192)
    ap.add_argument("--num-prompts", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    if bool(a.tokenizer) == bool(a.repo) or (a.repo and not a.revision):
        ap.error("give --tokenizer DIR, or --repo with --revision")
    tok_dir = a.tokenizer or fetch_tokenizer(a.repo, a.revision, Path(a.tokenizer_cache))
    raw = generate(tok_dir, a.dataset, input_len=a.input_len, num_prompts=a.num_prompts, seed=a.seed)
    Path(a.out).write_bytes(raw)
    print(json.dumps({"out": a.out, "sha256": hashlib.sha256(raw).hexdigest(), "prompts": a.num_prompts}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
