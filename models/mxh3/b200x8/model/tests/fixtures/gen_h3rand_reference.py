#!/usr/bin/env python3
"""Regenerate the H3Rand bit-exactness fixture for the Rust port.

The fixture is produced by the Python oracle itself (`scripts/mxh3/h3rand.py`,
the implementation the H3 cases and probes use), so the Rust test that reads it
asserts equality against the oracle rather than against a re-typed table.

Run from anywhere:

    python3 models/mxh3/model/tests/fixtures/gen_h3rand_reference.py

The output path is fixed next to this script. See the fixture header for the
record format. Every numeric field is the *integer bit pattern* in hex, so the
fixture is byte-order independent and the Rust side never parses a decimal
float literal.
"""
import struct
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "mxh3"))

from h3rand import fnv1a64, h3_rand, splitmix64  # noqa: E402

OUT_PATH = Path(__file__).resolve().parent / "h3rand_reference.txt"

# (name, count): names are real oracle stream names, so the fixture also pins
# the seed derivation used by the cases (`h3.probe` is the golden project's own
# `kH3RandProbe` stream; see scripts/mxh3/selfcheck.py).
RAND_CASES = [
    ("h3.probe", 8),
    ("packing.video_latent", 33),
    ("packing.audio_latent", 17),
    ("sched.xt", 64),
    ("sched.v", 64),
    ("dit.prompt_embeds", 48),
    ("adaln_t_table", 96),
    ("tiling.a", 12),
    ("cond.clean_video", 24),
    ("ladder.r0.prompt_embeds", 32),
    ("single.value", 1),
    ("empty.stream", 0),
]

# (name, count, scale, offset): the affine store the oracle's `make_param`
# performs before the f32 cast. Scale/offset are written as f64 bit patterns so
# the Rust side does not have to parse a decimal literal.
PARAM_CASES = [
    ("dit.weight.qkv", 24, 0.1, 0.0),
    ("dit.weight.norm", 9, 0.03, 0.15),
    ("dit.input.video_rows", 33, 1.0, 0.0),
]


def f64_bits_hex(value):
    """Integer bit pattern of an f64, as 16 hex digits."""
    return "%016x" % struct.unpack("<Q", struct.pack("<d", float(value)))[0]


def f64_bits(values):
    """Integer bit patterns of an f64 array, one 16-hex-digit field each."""
    return [f64_bits_hex(v) for v in values]


def f32_bits(values):
    """Integer bit patterns of a float32 numpy array, one 8-hex-digit field each."""
    raw = values.astype("float32").view("uint32")
    return ["%08x" % int(v) for v in raw]


def u64_words(seed, count):
    """The splitmix64 chain the stream consumes for (seed, count)."""
    return ["%016x" % splitmix64((seed + i) % (1 << 64)) for i in range(count)]


def join(fields):
    return " ".join(fields)


def main():
    lines = [
        "# H3Rand bit-exactness fixture -- generated, do not hand-edit.",
        "# Source of truth: scripts/mxh3/h3rand.py (the Python oracle).",
        "# Regenerate: python3 models/mxh3/model/tests/fixtures/gen_h3rand_reference.py",
        "#",
        "# Record format, one record per line; every numeric field is an integer",
        "# bit pattern in hex (f64 = 16 digits, f32 = 8 digits):",
        "#   seed  <name> <u64 bits>",
        "#   bits  <name> <count> <count x u64 bits>       (splitmix64 chain)",
        "#   rand  <name> <count> f64|f32 <count x bits>   (h3_rand / f32 store)",
        "#   param <name> <count> <scale f64 bits> <offset f64 bits> <count x f32 bits>",
        "#",
        "# Coverage: 12 stream names, counts 0/1/12/17/24/32/33/48/64/96, dtypes",
        "# f64 (raw stream) and f32 (the oracle's .astype(np.float32) store), plus",
        "# 3 affine make_param cases.",
        "",
    ]

    for name, _ in RAND_CASES:
        lines.append("seed %s %016x" % (name, fnv1a64(name)))
    lines.append("")

    for name, count in RAND_CASES:
        lines.append(("bits %s %d " % (name, count) + join(u64_words(fnv1a64(name), count))).rstrip())
    lines.append("")

    for name, count in RAND_CASES:
        values = h3_rand(name, count)
        lines.append(("rand %s %d f64 " % (name, count) + join(f64_bits(values))).rstrip())
    lines.append("")

    for name, count in RAND_CASES:
        values = h3_rand(name, count)
        lines.append(("rand %s %d f32 " % (name, count) + join(f32_bits(values))).rstrip())
    lines.append("")

    for name, count, scale, offset in PARAM_CASES:
        values = (h3_rand(name, count) * scale + offset).astype("float32")
        lines.append(
            "param %s %d %s %s %s"
            % (name, count, f64_bits_hex(scale), f64_bits_hex(offset), join(f32_bits(values)))
        )

    text = "\n".join(lines) + "\n"
    assert text.isascii(), "fixture must stay ASCII"
    OUT_PATH.write_text(text, encoding="ascii")
    total = sum(count for _, count in RAND_CASES)
    print(
        "wrote %s: %d bytes, %d stream names, %d values per dtype"
        % (OUT_PATH, len(text), len(RAND_CASES), total)
    )


if __name__ == "__main__":
    main()
