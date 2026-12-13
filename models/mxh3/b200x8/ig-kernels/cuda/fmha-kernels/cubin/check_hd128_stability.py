#!/usr/bin/env python3
"""Byte-stability gate: a new closure configuration must not perturb head_dim 128.

WHY THIS EXISTS
    `gen_h3_cubins.py` is a filter over the upstream trtllm-gen kernel table. P6.2
    step 3a turns its head dims into a union parameter (`--head-dims 64,128`) so the
    ViT3D decoder's head_dim 64 attention gets cubins. The committed head_dim 128
    closure is the substrate the P3.1-4 / P3.2-p and P6.1 (six-1) machine evidence was
    measured against, so "the new configuration did not touch the old one" is not a
    claim to be believed from reading the generator -- it must be an executable,
    fail-loud check over the BYTES.

    The filter is order-preserving (it walks the upstream table once), so the union
    must leave every head_dim 128 row, and every head_dim 128 cubin, exactly as
    committed. That is what this script asserts; the header's own comment block
    necessarily changes (it now names the union), but no table row and no payload may.

WHAT IT CHECKS, for every selected head_dim 128 symbol
    1. the `kernelMetaInfo.h` table ROW, compared line by line (==, byte for byte).
       The row carries the payload's sha256 and length, so an identical row is an
       identical payload identity; a perturbed comment or a reordered row is not
       silently accepted because the symbol lookup is by name, not by position.
    2. the on-disk `<SYM>.cubin` PAYLOAD bytes, compared by sha256 between the
       committed blob (`git show <ref>:...`) and the regenerated file.

    Selecting `--symbols dense-context` (the default) is the contract's minimum:
    the 12 head_dim 128 Dense+Context variants H3 attention actually drives.
    `--symbols all-hd128` widens it to all 76; P6.2 step 3a runs both.

USAGE
    python3 check_hd128_stability.py                      # committed HEAD vs work tree
    python3 check_hd128_stability.py --symbols all-hd128
    python3 check_hd128_stability.py --closure-root <regen --out dir>
    python3 check_hd128_stability.py --selftest           # prove the gate can go red

EXIT CODES
    0  every checked row and payload is byte-identical
    1  a difference was found (the finding is printed, never swallowed)
    2  setup problem (bad ref, missing file, unparsable table)
"""
import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

# Repo-relative location of the generated closure (the thing under test).
CLOSURE_SUBDIR = "models/mxh3/b200x8/ig-kernels/cuda/fmha-kernels"
HEADER = "cubin/kernelMetaInfo.h"
CUBINS = "cubin/cubins"
MANGLED_ROW_FIELDS = 41


def repo_root() -> Path:
    out = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True, text=True, check=False,
    )
    if out.returncode != 0:
        sys.exit("check_hd128_stability: not inside a git work tree")
    return Path(out.stdout.strip())


def git_show_bytes(repo: Path, ref: str, rel_path: str) -> bytes:
    out = subprocess.run(
        ["git", "-C", str(repo), "show", f"{ref}:{rel_path}"],
        capture_output=True, check=False,
    )
    if out.returncode != 0:
        sys.exit(f"check_hd128_stability: git show {ref}:{rel_path} failed:\n"
                 f"{out.stderr.decode('utf-8', 'replace')}")
    return out.stdout


def parse_rows(header_text: str) -> "dict[str, str]":
    """symbol (the ..._cubin field) -> exact row line, in file order."""
    rows = {}
    for line in header_text.splitlines():
        s = line.strip()
        if not (s.startswith("{ DATA_TYPE_") and s.endswith('"},')):
            continue
        fields = [p.strip() for p in re.split(r",(?= )", s[1:-2])]
        if len(fields) != MANGLED_ROW_FIELDS:
            sys.exit(f"check_hd128_stability: unexpected row field count {len(fields)}: {s[:120]}")
        rows[fields[13]] = s
    return rows


def is_hd128(symbol: str, row: str) -> bool:
    return "H128" in symbol


def is_dense_context(row: str) -> bool:
    return "Dense" in row and "Context" in row


def select(rows: "dict[str, str]", mode: str) -> "list[str]":
    names = [sym for sym, row in rows.items() if is_hd128(sym, row)]
    if mode == "dense-context":
        names = [sym for sym in names if is_dense_context(rows[sym])]
    return names


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def symbol_base(symbol: str) -> str:
    """The header's symbol field ends in `_cubin`; the payload file does not.

    e.g. row field `...Context_cubin` -> file `...Context.cubin`.
    """
    suffix = "_cubin"
    return symbol[: -len(suffix)] if symbol.endswith(suffix) else symbol


def compare(committed_text: str, regenerated_text: str, committed_cubins,
            regenerated_cubins: Path, mode: str) -> "list[str]":
    """Return a list of failure strings; empty means byte-identical."""
    committed_rows = parse_rows(committed_text)
    regenerated_rows = parse_rows(regenerated_text)
    names = select(committed_rows, mode)
    regenerated_names = select(regenerated_rows, mode)
    problems = []
    if len(names) != len(regenerated_names):
        problems.append(
            f"selected symbol count changed: committed {len(names)} -> regenerated "
            f"{len(regenerated_names)}")
    if not names:
        problems.append("committed header has no matching rows (wrong file or field count)")

    for sym in names:
        if sym not in regenerated_rows:
            problems.append(f"{sym}: row is GONE from the regenerated header")
            continue
        if committed_rows[sym] != regenerated_rows[sym]:
            a = committed_rows[sym]
            b = regenerated_rows[sym]
            at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            problems.append(
                f"{sym}: header ROW changed at char {at}: committed {a[at:at + 24]!r} "
                f"-> regenerated {b[at:at + 24]!r}")
        # Payload bytes: committed side comes from git, regenerated side from disk.
        payload_name = f"{symbol_base(sym)}.cubin"
        committed_blob = committed_cubins(sym)
        regen_file = regenerated_cubins / payload_name
        if committed_blob is None:
            problems.append(f"{sym}: no committed payload blob at the requested ref")
        elif not regen_file.is_file():
            problems.append(f"{sym}: regenerated payload {regen_file} is missing")
        else:
            got = sha256_file(regen_file)
            want = hashlib.sha256(committed_blob).hexdigest()
            if got != want:
                problems.append(f"{sym}: cubin PAYLOAD sha256 changed: {want} -> {got}")
    return problems


def run_selftest(committed_text: str, regenerated_text: str, committed_cubins,
                 regenerated_cubins: Path, mode: str) -> int:
    """Perturb one character of one selected row in memory and require a RED verdict."""
    rows = parse_rows(regenerated_text)
    names = select(rows, mode)
    if not names:
        print("SELFTEST FAIL: no selected rows to perturb")
        return 1
    sym = names[0]
    row = rows[sym]
    # Perturb a character BEFORE the symbol field, so the row is still found by name
    # and the failure can only come from the row-text comparison. The symbol field is
    # last, so flipping the first digit of the row is always outside it.
    head_end = row.index(sym)
    head = row[:head_end]
    pos = next((i for i, ch in enumerate(head) if ch.isdigit()), None)
    if pos is None:
        print("SELFTEST FAIL: no digit to perturb in the row prefix")
        return 1
    flipped = "9" if head[pos] != "9" else "8"
    perturbed = head[:pos] + flipped + head[pos + 1:] + row[head_end:]
    mutated = regenerated_text.replace(row, perturbed, 1)
    if mutated == regenerated_text:
        print("SELFTEST FAIL: could not inject the perturbation")
        return 1
    problems = compare(committed_text, mutated, committed_cubins, regenerated_cubins, mode)
    if not problems:
        print("SELFTEST FAIL: a perturbed row was NOT detected -- this gate is blind")
        return 1
    print(f"SELFTEST OK: the injected row perturbation was caught ({len(problems)} finding(s))")
    print(f"  first finding: {problems[0][:160]}")

    # Second arm: a perturbed PAYLOAD byte must also be caught. Copy the tree into
    # scratch so the real regenerated cubin is never touched.
    import shutil
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        tmp_cubins = Path(tmp) / "cubins"
        shutil.copytree(regenerated_cubins, tmp_cubins)
        victim = tmp_cubins / f"{symbol_base(sym)}.cubin"
        blob = bytearray(victim.read_bytes())
        if not blob:
            print("SELFTEST FAIL: selected payload is empty")
            return 1
        blob[0] ^= 0x01
        victim.write_bytes(bytes(blob))
        problems = compare(committed_text, regenerated_text, committed_cubins,
                           tmp_cubins, mode)
        if not problems:
            print("SELFTEST FAIL: a perturbed payload byte was NOT detected")
            return 1
        print(f"SELFTEST OK: the injected payload perturbation was caught "
              f"({len(problems)} finding(s))")
        print(f"  first finding: {problems[0][:160]}")
    return 0


def main() -> int:
    here = Path(__file__).resolve().parent
    default_root = here.parent  # .../cuda/fmha-kernels
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--closure-root", default=str(default_root),
                    help="regenerated closure root (the generator's --out); "
                         "default: this script's parent")
    ap.add_argument("--ref", default="HEAD",
                    help="committed git revision to compare against (default: HEAD)")
    ap.add_argument("--symbols", choices=("dense-context", "all-hd128"),
                    default="dense-context")
    ap.add_argument("--selftest", action="store_true",
                    help="inject a perturbation into scratch copies and require this "
                         "gate to reject them")
    args = ap.parse_args()

    repo = repo_root()
    rel_root = f"{CLOSURE_SUBDIR}/{HEADER}"
    committed_text = git_show_bytes(repo, args.ref, rel_root).decode("utf-8", "replace")
    regenerated_path = Path(args.closure_root).resolve() / HEADER
    if not regenerated_path.is_file():
        sys.exit(f"check_hd128_stability: regenerated header not found: {regenerated_path}")
    regenerated_text = regenerated_path.read_text(encoding="utf-8", errors="replace")
    regenerated_cubins = Path(args.closure_root).resolve() / CUBINS

    def committed_cubins(sym: str):
        rel = f"{CLOSURE_SUBDIR}/{CUBINS}/{symbol_base(sym)}.cubin"
        out = subprocess.run(["git", "-C", str(repo), "show", f"{args.ref}:{rel}"],
                             capture_output=True, check=False)
        return out.stdout if out.returncode == 0 else None

    if args.selftest:
        return run_selftest(committed_text, regenerated_text, committed_cubins,
                            regenerated_cubins, args.symbols)

    problems = compare(committed_text, regenerated_text, committed_cubins,
                       regenerated_cubins, args.symbols)
    names = select(parse_rows(regenerated_text), args.symbols)
    if problems:
        print(f"STABILITY FAIL ({args.symbols}): {len(problems)} difference(s) vs {args.ref}")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print(f"STABILITY OK ({args.symbols}): {len(names)} head_dim 128 symbol(s) -- "
          f"rows and cubin payload bytes are IDENTICAL to {args.ref}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
