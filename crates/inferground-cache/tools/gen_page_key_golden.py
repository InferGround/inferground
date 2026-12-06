#!/usr/bin/env python3
"""Generate page-key golden vectors from SGLang's native hash (hash_binding.cpp).

Run with the Python environment that has the reference sglang installed:

    TORCH_EXTENSIONS_DIR=<scratch> python3 gen_page_key_golden.py OUT.json

Tokens are not stored: both sides regenerate them from `seed` with splitmix64,
so the fixture holds only parameters and the expected per-page digests.
"""

import json
import sys
from array import array

import sglang
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.utils import get_storage_hash_str

MASK = (1 << 64) - 1
NUM_CASES = 1000
PAGE_SIZES = [1, 2, 3, 16, 64, 128, 256]
VOCABS = [151_552, 129_280, 1 << 17, 1 << 32]
NAMESPACES = [
    (None, None),
    (None, "salt-a"),
    (None, ""),
    ("lora-7", None),
    ("lora-7", "salt-a"),
    ("", "salt-b"),
    # Non-ASCII salt (U+00E9, U+4E2D, U+1F600), built from code points.
    ("ns", "".join(map(chr, (0xE9, 0x4E2D, 0x1F600)))),
]


class SplitMix64:
    def __init__(self, seed):
        self.state = seed & MASK

    def next(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return z ^ (z >> 31)


def case_params(seed):
    """Must match `case_params` in tests/page_key_golden.rs."""
    rng = SplitMix64(seed)
    page_size = PAGE_SIZES[rng.next() % len(PAGE_SIZES)]
    vocab = VOCABS[rng.next() % len(VOCABS)]
    bigram = rng.next() % 3 == 0
    extra_key, cache_salt = NAMESPACES[rng.next() % len(NAMESPACES)]
    full_pages = rng.next() % 9
    partial = rng.next() % page_size if rng.next() % 4 == 0 else 0
    n_atoms = full_pages * page_size + partial
    use_prior = rng.next() % 5 == 0
    prior = None
    if use_prior:
        prior = "".join(f"{rng.next() & 0xFF:02x}" for _ in range(32))
    n_raw = n_atoms + 1 if (bigram and n_atoms > 0) else n_atoms
    tokens = [rng.next() % vocab for _ in range(n_raw)]
    return page_size, vocab, bigram, extra_key, cache_salt, prior, tokens


def main():
    out_path = sys.argv[1]
    cases = []
    for seed in range(NUM_CASES):
        page_size, vocab, bigram, extra_key, cache_salt, prior, tokens = case_params(
            seed
        )
        key = RadixKey(
            array("q", tokens), extra_key, is_bigram=bigram, cache_salt=cache_salt
        )
        hashes = get_storage_hash_str(key, prior, page_size=page_size)
        cases.append(
            {
                "seed": seed,
                "page_size": page_size,
                "bigram": bigram,
                "n_tokens": len(tokens),
                "hashes": hashes,
            }
        )
    doc = {
        "generator": "crates/inferground-cache/tools/gen_page_key_golden.py",
        "reference": f"sglang {sglang.__version__} get_storage_hash_str (hash_binding.cpp)",
        "cases": cases,
    }
    with open(out_path, "w") as f:
        json.dump(doc, f, separators=(",", ":"))
        f.write("\n")
    print(f"wrote {len(cases)} cases, {sum(len(c['hashes']) for c in cases)} digests")


if __name__ == "__main__":
    main()
