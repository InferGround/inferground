#!/usr/bin/env python3
"""Generate the H3 (mxh3) FMHA cubin closure for models/mxh3/b200x8/ig-kernels.

This is the H3 line's own closure generator (route Y: each model line owns its
implementation). It is structurally the same job a sibling model line's generator does
-- filter upstream table rows, extract the matching cubin payloads, trim the meta
header, emit the in-cbin aggregator TU -- but it selects the geometry H3 needs
(head_dim 128) and writes into this line's tree.

SELECTION
    table rows in the upstream `kernelMetaInfo.h` with
      - all five dtype fields DATA_TYPE_BF16 (Q/Kv/K/V/O)
      - (mHeadDimQk, mHeadDimV) == (d, d) for some d in --head-dims
      - mSM in {kSM_100, kSM_100f}                 (B200 / SM100 family)
    -> the UNION over the requested head dims. At `--head-dims 128` this is the
       original H3 closure (76 variants at the pinned upstream revision); H3's own
       attention is dense non-causal, i.e. the `Dense`+`Context` subset (12
       variants on kSM_100); the rest are kept as same-family fallbacks so the
       closure mirrors the upstream coverage of that geometry. `--head-dims
       64,128` adds the ViT3D decoder's head_dim 64 (P6.2 step 3a). The pair must
       match on BOTH fields: upstream also carries asymmetric pairs such as
       128/64, and those are NOT part of either closure's geometry.

INPUTS (decoupled on purpose: this line does not carry a full TRT-LLM checkout)
    --meta PATH       upstream `kernelMetaInfo.h` (the table)
    --payloads DIR    directory holding `<cubin-symbol>.cubin.tar.zst` payloads,
                      fetched per file from the pinned upstream revision
    --out DIR         this line's `cuda/fmha-kernels/` directory (default: parent
                      of this script's directory)
    --head-dims LIST  comma-separated head dims to select, unioned (default:
                      "128", i.e. the pre-P6.2 behaviour). Both mHeadDimQk and
                      mHeadDimV must equal one of them.

OUTPUTS (all committed by this line; regenerate only when bumping the pin;
         the `cubin/` directory is where upstream's own CMake globs them and
         where `fmhaKernels.h` includes `cubin/kernelMetaInfo.h` from)
    cubin/cubins/<SYM>.cubin   payloads, sha256-verified against the table
    cubin/kernelMetaInfo.h     trimmed copy: H3 externs + verbatim struct + 76 rows
    cubin/cubinAggregator.cpp  one TLLM_INCBIN_NS per symbol, mangled names

USAGE
    python3 gen_h3_cubins.py --meta kernelMetaInfo.h --payloads payloads/ --dry-run
    python3 gen_h3_cubins.py --meta kernelMetaInfo.h --payloads payloads/ --out ../..
    python3 gen_h3_cubins.py --meta kernelMetaInfo.h --payloads payloads/ \
        --head-dims 64,128 --out ../..
"""
import argparse
import hashlib
import io
import re
import sys
import tarfile
from pathlib import Path

try:
    import zstandard
except ImportError:
    sys.exit("python zstandard module required (pip install zstandard)")

# tensorrt_llm::_v1::kernels, Itanium-mangled namespace prefix (see upstream
# tllm_cubin_archive.cmake: _ZN + <len><ns> per namespace segment).
MANGLED_NS_PREFIX = "_ZN12tensorrt_llm3_v17kernels"

DTYPES = ("DATA_TYPE_BF16",) * 5
WANT_SM = ("kSM_100", "kSM_100f")
DEFAULT_HEAD_DIMS = "128"


def parse_head_dims(text: str) -> list:
    """Parse `--head-dims` into a sorted, de-duplicated list of positive ints.

    Refuses loudly (generator style) rather than silently falling back to 128, so a
    typo cannot select the wrong geometry and still report success.
    """
    dims = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            sys.exit(f"--head-dims has an empty entry in {text!r}")
        try:
            dim = int(token)
        except ValueError:
            sys.exit(f"--head-dims entry {token!r} is not an integer (got {text!r})")
        if dim <= 0:
            sys.exit(f"--head-dims entry {dim} must be positive (got {text!r})")
        if dim not in dims:
            dims.append(dim)
    if not dims:
        sys.exit("--head-dims selected no head dim")
    return sorted(dims)


def mangled(symbol: str) -> str:
    return f"{MANGLED_NS_PREFIX}{len(symbol)}{symbol}E"


def parse_rows(meta_text: str):
    """Yield (fields, raw_line) for every table row (same rule as upstream users)."""
    for line in meta_text.splitlines():
        s = line.strip()
        if not (s.startswith("{ DATA_TYPE_") and s.endswith('"},')):
            continue
        fields = [p.strip() for p in re.split(r",(?= )", s[1:-2])]
        if len(fields) != 41:
            sys.exit(f"unexpected field count {len(fields)}: {s[:120]}")
        yield fields, s


def main() -> None:
    here = Path(__file__).resolve().parent          # .../cuda/fmha-kernels/cubin
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--meta", required=True)
    ap.add_argument("--payloads", required=True)
    ap.add_argument("--out", default=str(here.parent))
    ap.add_argument("--head-dims", default=DEFAULT_HEAD_DIMS,
                    help="comma-separated head dims, unioned (default: %(default)s)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    head_dims = parse_head_dims(args.head_dims)
    head_dims_text = ",".join(str(d) for d in head_dims)
    # Union selection is over PAIRS: upstream also carries asymmetric rows (e.g.
    # 128/64) and those belong to neither closure geometry.
    wanted_pairs = {(str(d), str(d)) for d in head_dims}

    fmha_dir = Path(args.out).resolve()
    meta_text = Path(args.meta).read_text(encoding="utf-8", errors="replace")
    payload_dir = Path(args.payloads)

    version = re.search(r'#define TLLM_GEN_VERSION "([^"]+)"', meta_text)
    gen_version = version.group(1) if version else "unknown"

    selected = []
    for parts, raw in parse_rows(meta_text):
        if tuple(parts[0:5]) != DTYPES:
            continue
        if (parts[10], parts[11]) not in wanted_pairs:
            continue
        if parts[12] not in WANT_SM:
            continue
        selected.append((parts, raw))
    if not selected:
        sys.exit("filter matched nothing - wrong meta file or upstream format change")
    print(f"selected {len(selected)} H3 variants "
          f"(head_dim {head_dims_text}, BF16, SM100/100f)")

    dense_context = [p for p, _ in selected if "Dense" in p[13] and "Context" in p[13]]
    print(f"  of which Dense+Context (what H3 attention uses): {len(dense_context)}")
    for dim in head_dims:
        per_dim = [p for p in dense_context if (p[10], p[11]) == (str(dim), str(dim))]
        print(f"    head_dim {dim}: {len(per_dim)} Dense+Context")
        for p in per_dim:
            print(f"      {p[12]}  {p[13]}")

    if args.dry_run:
        missing = [
            p[13][: -len("_cubin")]
            for p, _ in selected
            if not (payload_dir / f"{p[13][: -len('_cubin')]}.cubin.tar.zst").is_file()
        ]
        print(f"dry-run: payloads missing in {payload_dir}: {len(missing)}")
        for name in missing[:8]:
            print(f"    {name}.cubin.tar.zst")
        return

    # ---- extract + verify payloads --------------------------------------
    out_cubins = fmha_dir / "cubin" / "cubins"
    out_cubins.mkdir(parents=True, exist_ok=True)
    dec = zstandard.ZstdDecompressor()
    total = 0
    for parts, _ in selected:
        sym = parts[13][: -len("_cubin")]
        tarball = payload_dir / f"{sym}.cubin.tar.zst"
        if not tarball.is_file():
            sys.exit(f"missing tarball for {sym} in {payload_dir}")
        # Stream rather than one-shot decompress: upstream frames do not always
        # declare their content size, which `decompress(..., max_output_size=...)`
        # rejects with "error determining content size from frame header".
        with open(tarball, "rb") as handle:
            with dec.stream_reader(handle) as reader:
                raw = reader.read()
        with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
            member = tf.next()
            if member is None or not member.name.endswith(".cubin"):
                sys.exit(f"unexpected tar member in {tarball.name}: {member and member.name}")
            payload = tf.extractfile(member).read()
        digest = hashlib.sha256(payload).hexdigest()
        want_sha = parts[40].strip('"')
        if digest != want_sha:
            sys.exit(f"sha256 mismatch for {sym}: table={want_sha} got={digest}")
        (out_cubins / f"{sym}.cubin").write_bytes(payload)
        total += len(payload)
    print(f"extracted {len(selected)} cubins, {total / 1e6:.1f} MB total, sha256 verified")

    # ---- trimmed kernelMetaInfo.h ---------------------------------------
    externs = "".join(
        sorted(
            {
                line
                for parts, _ in selected
                for line in (
                    f"extern unsigned char const {parts[13][: -len('_cubin')]}_cubin[];\n",
                    f"extern unsigned int const {parts[13][: -len('_cubin')]}_cubin_len;\n",
                )
            }
        )
    )

    struct_src = re.search(r"struct TllmGenFmhaKernelMetaInfo\b.*?\n\};", meta_text, re.S)
    if not struct_src:
        sys.exit("TllmGenFmhaKernelMetaInfo struct not found in the meta header")
    # `.group(0)`, never the Match object: interpolating the Match itself writes
    # a Python repr into the header and the closure stops compiling.
    struct_text = struct_src.group(0)
    if not struct_text.startswith("struct TllmGenFmhaKernelMetaInfo") or "mFuncName" not in struct_text:
        sys.exit(f"extracted struct looks wrong: {struct_text[:120]!r}")
    # upstream rows carry their own trailing comma; strip it so the join adds one
    table_rows = ",\n".join(raw.rstrip(", \t") for _, raw in selected)

    # The comment states the selection in the same words the pre-P6.2 generator
    # used when there is exactly one head dim, so a `--head-dims 128` rerun still
    # reproduces the committed header byte for byte (the byte-stability gate).
    dim_clause = (
        f"headDimQk=headDimV={head_dims[0]}"
        if len(head_dims) == 1
        else f"headDimQk=headDimV in {{{head_dims_text}}}"
    )
    meta_path = fmha_dir / "cubin" / "kernelMetaInfo.h"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(
        f"""/*
 * AUTO-GENERATED by gen_h3_cubins.py (mxh3 line) from upstream TRT-LLM
 *   cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin/kernelMetaInfo.h
 * (TLLM_GEN_VERSION "{gen_version}"). Trimmed to the H3 closure:
 * all-BF16, {dim_clause}, SM100/SM100f - {len(selected)} variants,
 * of which {len(dense_context)} are Dense+Context (the non-causal packed-attention
 * shape H3 uses). Externs, struct and rows are verbatim upstream; only the set
 * was filtered so the link needs exactly the {len(selected)} payloads in cubin/cubins/.
 * Do not edit; re-run the generator to change the selection.
 */
#pragma once

#include "tensorrt_llm/common/config.h"
#include "tensorrt_llm/kernels/multiHeadAttentionCommon.h"

TRTLLM_NAMESPACE_BEGIN
namespace kernels
{{
// clang-format off

#define TLLM_GEN_VERSION "{gen_version}"

{externs}
{struct_text};

static const TllmGenFmhaKernelMetaInfo sTllmGenFmhaKernelMetaInfos[] = {{
{table_rows},
}};
// clang-format on
}} // namespace kernels
TRTLLM_NAMESPACE_END
""",
        encoding="utf-8",
    )
    print("wrote cubin/kernelMetaInfo.h (trimmed to the H3 closure)")

    # ---- cubinAggregator.cpp --------------------------------------------
    incbin_lines = "".join(
        f'TLLM_INCBIN_NS({base}_cubin, "{mangled(base + "_cubin")}", '
        f'"{mangled(base + "_cubin_end")}", '
        f'"{mangled(base + "_cubin_len")}", "{base}.cubin");\n'
        for base in (parts[13][: -len("_cubin")] for parts, _ in selected)
    )
    (fmha_dir / "cubin" / "cubinAggregator.cpp").write_text(
        f"""// AUTO-GENERATED by gen_h3_cubins.py (mxh3 line) from the H3 cubin closure
// ({len(selected)} variants, TLLM_GEN_VERSION "{gen_version}"). Mirrors upstream
// tllm_cubin_archive.cmake: one TLLM_INCBIN_NS per cubin, symbols pinned to the
// Itanium-mangled names for tensorrt_llm::_v1::kernels so the externs in
// kernelMetaInfo.h resolve against this TU. Compile with -I<fmha-kernels root>
// (for cubinIncbin.h) and -Wa,-I<cubins dir>.

#include "tensorrt_llm/common/cubinIncbin.h"

namespace tensorrt_llm {{ namespace _v1 {{ namespace kernels {{

{incbin_lines}
}} }} }} // namespace tensorrt_llm::_v1::kernels
""",
        encoding="utf-8",
    )
    print("wrote cubin/cubinAggregator.cpp")

    # ---- self-verify (the artefacts this line's build actually consumes) --
    problems = []
    wrote = sorted(p.name for p in (fmha_dir / "cubin" / "cubins").glob("*.cubin"))
    if len(wrote) != len(selected):
        problems.append(f"cubins on disk {len(wrote)} != selected {len(selected)}")
    header = (fmha_dir / "cubin" / "kernelMetaInfo.h").read_text(encoding="utf-8")
    for needle in ("struct TllmGenFmhaKernelMetaInfo", "mFuncName",
                   "sTllmGenFmhaKernelMetaInfos[]", "#define TLLM_GEN_VERSION"):
        if needle not in header:
            problems.append(f"header missing {needle!r}")
    if "<re.Match" in header or "<re.Match" in (fmha_dir / "cubin" / "cubinAggregator.cpp").read_text(encoding="utf-8"):
        problems.append("a Python repr leaked into a generated file")
    if problems:
        sys.exit("self-verify FAILED: " + "; ".join(problems))
    print(f"self-verify OK: {len(wrote)} cubins + header + aggregator in {fmha_dir / 'cubin'}")
    return


if __name__ == "__main__":
    main()
