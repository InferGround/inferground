#!/usr/bin/env python3
"""Regenerate the fp64 position-grid bit-exactness fixture for the Rust port.

The fixture is produced by the Python host twin itself
(`scripts/mxh3/h3_ref_pack.py:60-138`), which is a line-by-line restatement of
the vendored C++ reference (`scripts/mxh3/upstream/cpp/minimax_h3_packing.cpp`
:38-127) and is the candidate source the L1 packed-sequence cases use. The Rust
test therefore asserts equality against the oracle rather than against a
hand-typed table.

Run from anywhere:

    python3 models/mxh3/model/tests/fixtures/gen_grid_reference.py

The output path is fixed next to this script. Every numeric field is the
*integer bit pattern* of an f64 in hex, so the fixture is byte-order independent
and the Rust side never parses a decimal float literal (a decimal round trip
would hide a last-ulp regression, which is the whole point of this domain).
"""
import struct
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "mxh3"))

import numpy as np  # noqa: E402
import h3_ref_pack as ref  # noqa: E402

OUT_PATH = Path(__file__).resolve().parent / "grid_reference.txt"

# (start, stop, num)
LINSPACE_CASES = [
    (0.5, 1.5, 4),
    (-0.1, 0.9, 7),
    (0.0, 1.0, 1),
    (0.25, 0.75, 2),
]

# (dim, patch, sqrt_area): the exact shapes the two L1 builders call.
AXIS_CASES = [
    (4, 2, float(np.sqrt(4.0 * 6.0))),
    (6, 2, float(np.sqrt(4.0 * 6.0))),
    (4, 2, 4.0),
    (16, 2, 4.0),
    (4, 2, 2.0),
]

# Deterministic vectors that exercise every branch of numpy's pairwise kernel:
# n < 8 (sequential), n == 8, 8 < n <= 128 (8-way unrolled body + remainder),
# n > 128 (halving with n2 -= n2 % 8). The span vectors are the actual
# `temporal_position_span` inputs at the lengths where pairwise and sequential
# summation diverge, so the fixture pins the kernel on real data too.
PAIRWISE_CASES = [
    [],
    [1.5],
    [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
    [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0],
    [float((i % 7) * 0.125 + 0.0625) for i in range(100)],
    [float((i % 5) * 0.2 + 0.1) for i in range(128)],
    [float((i % 11) * 0.05 + 0.0125) for i in range(129)],
    [float((i % 13) * 0.01 + 0.001) for i in range(200)],
]

TEMPORAL_SPAN_LENGTHS = [0, 1, 2, 5, 8, 15, 16, 17, 24, 64, 128, 129, 200]
VIDEO_SPAN_LENGTHS = [0, 1, 2, 5, 16, 17, 24, 64, 128, 129, 200]

# (n, origin)
VIDEO_T_GRID_CASES = [
    (0, 0.0),
    (1, 0.0),
    (16, 7.0),
    (24, 5.0),
    (16, 0.0),
]

# (h_grid, w_grid)
FRAME_GRID_CASES = [
    ([0.0, 1.0], [0.0, 1.0, 2.0]),
    ([-0.5, 0.5], [0.25]),
]

ALIGN_UP_CASES = [0, 1, 63, 64, 65, 127, 128, 129, 192, 256]


def f64_hex(value):
    """Integer bit pattern of an f64, 16 hex digits."""
    return "%016x" % struct.unpack("<Q", struct.pack("<d", float(value)))[0]


def f64_hexes(values):
    return [f64_hex(v) for v in values]


def span_input(length):
    """The `spans` array `_temporal_position_span` sums (h3_ref_pack.py:104-110)."""
    spans = np.full(length, ref.FRAME_RESCALE, dtype=np.float64)
    for token_index in range(ref.T_GROUP):
        for i in range(token_index, length, ref.T_GROUP):
            spans[i] *= ref.FRAME_PER_TOKEN[token_index]
    return [float(v) for v in spans]


def join(fields):
    return " ".join(fields)


def main():
    lines = [
        "# fp64 position-grid bit-exactness fixture -- generated, do not hand-edit.",
        "# Source of truth: scripts/mxh3/h3_ref_pack.py (the Python host twin),",
        "# itself a restatement of the vendored C++ reference",
        "# scripts/mxh3/upstream/cpp/minimax_h3_packing.cpp:38-127.",
        "# Regenerate: python3 models/mxh3/model/tests/fixtures/gen_grid_reference.py",
        "#",
        "# Every numeric field is an f64 IEEE-754 bit pattern in hex (16 digits);",
        "# `num`/`n`/`used`/counts are decimal integers. Record format:",
        "#   linspace <start bits> <stop bits> <num> <num x result bits>",
        "#   axis <dim> <patch> <sqrt_area bits> <dim/patch x result bits>",
        "#   pairwise <n> <n x input bits> <result bits>",
        "#   temporal_span <n> <result bits>",
        "#   video_span <n> <result bits>",
        "#   video_t_grid <n> <origin bits> <n x result bits>",
        "#   frame_grid <h count> <h x bits> <w count> <w x bits> <result bits>",
        "#   align_up <used> <result>",
        "",
    ]

    for start, stop, num in LINSPACE_CASES:
        out = ref.linspace_no_endpoint(start, stop, num)
        lines.append("linspace %s %s %d %s"
                     % (f64_hex(start), f64_hex(stop), num, join(f64_hexes(out))))
    lines.append("")

    for dim, patch, sqrt_area in AXIS_CASES:
        out = ref.axis_from_sqrt_area(dim, patch, sqrt_area)
        lines.append("axis %d %d %s %s"
                     % (dim, patch, f64_hex(sqrt_area), join(f64_hexes(out))))
    lines.append("")

    pairwise_inputs = list(PAIRWISE_CASES)
    for length in (16, 24, 64, 129):
        pairwise_inputs.append(span_input(length))
    for values in pairwise_inputs:
        result = ref.pairwise_sum(np.asarray(values, dtype=np.float64))
        lines.append("pairwise %d %s %s"
                     % (len(values), join(f64_hexes(values)), f64_hex(result)))
    lines.append("")

    for length in TEMPORAL_SPAN_LENGTHS:
        lines.append("temporal_span %d %s"
                     % (length, f64_hex(ref.temporal_position_span(length))))
    lines.append("")

    for length in VIDEO_SPAN_LENGTHS:
        lines.append("video_span %d %s"
                     % (length, f64_hex(ref.video_t_span(length))))
    lines.append("")

    for n, origin in VIDEO_T_GRID_CASES:
        out = ref.video_t_grid(n, origin)
        lines.append("video_t_grid %d %s %s"
                     % (n, f64_hex(origin), join(f64_hexes(out))))
    lines.append("")

    for h_grid, w_grid in FRAME_GRID_CASES:
        out = ref.frame_grid(h_grid, w_grid)
        lines.append("frame_grid %d %s %d %s %s"
                     % (len(h_grid), join(f64_hexes(h_grid)),
                        len(w_grid), join(f64_hexes(w_grid)), join(f64_hexes(out))))
    lines.append("")

    for used in ALIGN_UP_CASES:
        lines.append("align_up %d %d" % (used, ref.align_up(used)))

    text = "\n".join(lines) + "\n"
    assert text.isascii(), "fixture must stay ASCII"
    OUT_PATH.write_text(text, encoding="ascii")
    print("wrote %s: %d bytes, %d records"
          % (OUT_PATH, len(text),
             sum(1 for line in lines if line and not line.startswith("#"))))


if __name__ == "__main__":
    main()
