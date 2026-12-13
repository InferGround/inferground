# H3 FMHA closure — provenance

Pristine upstream source fetched per-file (Y2: no code inherited from another model line).

- upstream: NVIDIA/TensorRT-LLM @ d1166c722ad3b81d7809c9ea98c05e0f1f860248
- prefix: cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/ (headers also tried at cpp/include/tensorrt_llm/; the two `tensorrt_llm/common/{cudaBf16Wrapper,cudaFp8Utils}.h` exist only under cpp/include/ and `tensorrt_llm/common/{logger,assert}.cpp` under cpp/tensorrt_llm/)
- vendored: **75 files, every one verified byte-identical to the pinned revision** by
  `scripts/mxh3/verify-fmha-closure-pristine.py` (per-file fetch + sha256 compare; report
  `reports/mxh3/p3.1-fmha-h128/closure-pristine.txt`, machine-readable JSON alongside it).
  Local digests of the whole tree (including this line's own files) are in
  `_scratch/y2_manifest.sha256`.

> The earlier count in this file ("74 files, manifest sha256") was the size of the *fetch
> list*, not the number of files actually carried over -- the list also named files that
> this line replaces (the three `third_party` shims, the sibling line's cubin generator) or that came from
> a different source (`nlohmann/json.hpp`). Use the verification script's number, which is
> derived from what is on disk and checked against upstream.


## Implementation TUs vendored alongside the headers

The prebuilt archives carry the trtllm-gen DSL, **not** TRT-LLM's `common::` support code,
so the probe must compile that code itself. Four of these were vendored from the start;
two were discovered by the linker (`undefined reference to Logger::getLogger()` and
`DebugConfig::isCheckDebugEnabled()`), which is why they are called out here:

| TU | symbol it supplies |
| -- | -- |
| `tensorrt_llm/common/cudaDriverWrapper.cpp` | the `cu*` driver wrappers |
| `tensorrt_llm/common/envUtils.cpp` | environment lookups |
| `tensorrt_llm/common/stringUtils.cpp` | string helpers |
| `tensorrt_llm/common/tllmException.cpp` | `TllmException` |
| `tensorrt_llm/common/logger.cpp` | `common::Logger::getLogger()` |
| `tensorrt_llm/common/assert.cpp` | `DebugConfig::isCheckDebugEnabled()` |

Linking also needs `-lcuda` (the driver API, for `cuLaunchKernelEx` / `cuModuleLoad` /
`cuLink*`) and `-ldl` (`cudaDriverWrapper.cpp` uses `dlopen`). Both are in the probe's
`build.sh`. Note `-ldl` is a no-op on glibc >= 2.34 hosts (Ubuntu 24.04) but required on
older ones (Ubuntu 20.04), so it stays for portability.

## Host toolchain floor (measured, not assumed)

The prebuilt `lib/libTrtLlmGen*.a` archives were compiled with **GCC 11+** libstdc++;
they reference `std::__throw_bad_array_new_length()` and
`std::to_chars(char*, char*, float)`. A GCC 9 host compiles every TU in this closure and
then fails at the final link on exactly those two symbols and nothing else. The B200
machine (g++ 13.3) resolves both. Consequence: the dev sandbox can be used as a
**compile-only** pre-validation for this closure, not as a link validation.


## Deliberately NOT copied (H3 writes its own)

| file | why |
| -- | -- |
| `fmha_glue.cpp` | a sibling line's own \`ig_fmha_*\` C API + self-test; H3 writes its own glue |
| `deepseekV4BlockTable.cu`, `tensorrt_llm/kernels/deepseekV4BlockTable.h` | paged block table of another model's KV layout, not used by H3 |
| the sibling line's cubin generator script | its closure generator; H3 writes `gen_h3_cubins.py` (`--head-dims`, default 128) |
| `cubin/kernelMetaInfo.h`, `cubin/cubinAggregator.cpp`, `cubin/cubins/*` | generated artefacts; H3 regenerates its own H128/H64 closure |
| `lib/libTrtLlmGen*.a` | prebuilt binaries committed upstream via Git LFS at `d1166c722` (sha256 = LFS pointer oid); byte-identical copies are redistributable unchanged, no rebuild needed |

### Correction: `trtllmGen_fmha_export/Dsv4Constants.h` IS vendored

It was originally on the exclusion list above, on the assumption that the name meant
code of a sibling model line. It is **upstream NVIDIA code** (Apache-2.0 header, HTTP 200 at the pinned
revision: `.../fmha/trtllmGen_fmha_export/Dsv4Constants.h`), and `FmhaOptions.h` includes it
**unconditionally** (line 19), so the closure cannot preprocess without it. It is therefore
fetched pristine like every other vendored file. The isolation gate's vendored-prefix list
already covers `trtllmGen_fmha_export/`, and that gate matches lowercase tokens only, so
upstream's `DSv4` spelling does not register as a cross-line reference. (Do not spell that
token in lowercase in prose under `models/mxh3/b200x8/` -- the gate counts it; that mistake cost one
round here.)

The same misreading of "looks specific to another model line" is what put 19 upstream identifier
hits in this tree in the first place.

## Layout contract (cost us one round)

The generated pair and the payloads must live under `cubin/`, not at the closure root:

| artefact | wrong (earlier) | correct |
| -- | -- | -- |
| trimmed table | `kernelMetaInfo.h` | `cubin/kernelMetaInfo.h` |
| incbin TU | `cubinAggregator.cpp` | `cubin/cubinAggregator.cpp` |
| payloads | `cubins/*.cubin` | `cubin/cubins/*.cubin` |

Two independent consumers fix this layout: `fmhaKernels.h:42` includes
`"cubin/kernelMetaInfo.h"` (quoted, so resolved relative to the closure root), and upstream's
own `CMakeLists.txt` passes `${CMAKE_CURRENT_SOURCE_DIR}/cubin` as the cubin-archive root to
`tllm_add_cubin_archive_sources`. The probe build's `-Wa,-I"$FMHA/cubin/cubins"` matches the
sibling line's working invocation.


## Third-party caveat

- `third_party/nlohmann/json.hpp` (919 975 B) is genuine third-party code (nlohmann/json), not model implementation, and was taken from a sibling line's vendored snapshot. Its upstream pin (the TRT-LLM submodule revision) is not recorded anywhere we have; if strict third-party provenance is required, fetch it from nlohmann/json at that revision and re-hash.
- `third_party/cutlass/{cutlass.h,half.h}` and `third_party/cute/tensor.hpp` are **H3-authored** minimal stand-ins (see the header comments). A sibling model line needed an equivalent shim for the same include contract; that file was read for the contract, not copied.

## Generated closure (this line's own)

```sh
PYTHONPATH=<zstandard> python3 cubin/gen_h3_cubins.py \
  --meta <upstream cubin/kernelMetaInfo.h> --payloads <dir of <sym>.cubin.tar.zst> \
  [--head-dims 64,128] [--dry-run]
```

- selection: 5×BF16, `(headDimQk, headDimV) == (d, d)` for `d` in `--head-dims`
  (union; default `128`), SM ∈ {kSM_100, kSM_100f}. At `--head-dims 64,128` →
  **144 variants** (76 at head_dim 128 + 68 at head_dim 64), of which **20 are
  Dense+Context** (the shape H3's attention uses: 12 at 128, 8 at 64). The pair must
  match on BOTH fields: upstream also carries asymmetric rows such as 128/64, and those
  belong to neither geometry;
- payloads: 144 cubins, **16.9 MB**, every one **sha256-verified against the upstream
  table** (field 40) inside the generator; a mismatch aborts the run;
- outputs: `cubin/cubins/*.cubin`, `cubin/kernelMetaInfo.h` (trimmed), `cubin/cubinAggregator.cpp`.
- the generator ends with a **self-verify** pass over exactly those three outputs (payload
  count, four required header markers, and a check that no Python `repr` leaked into a
  generated file — see below).

### Byte-stability gate (`cubin/check_hd128_stability.py`, P6.2 step 3a)

Adding a head dim is a **union**, so it must not perturb the head_dim 128 configuration:
the P3.1-4 / P3.2-p and P6.1 machine evidence is bound to those exact cubin bytes. The
gate compares, for every committed head_dim 128 symbol, (1) the `kernelMetaInfo.h` table
**row** line by line and (2) the `.cubin` **payload** bytes by sha256, between the
committed revision and the regenerated tree:

```sh
python3 cubin/check_hd128_stability.py --symbols dense-context   # 12 symbols (the minimum)
python3 cubin/check_hd128_stability.py --symbols all-hd128      # 76 symbols (stronger)
python3 cubin/check_hd128_stability.py --selftest               # prove the gate can go red
```

`--selftest` injects a row perturbation and a payload perturbation into scratch copies and
requires both to be caught, so "we have seen it red" is reproducible, not narratable. A
`--head-dims 128` rerun also reproduces the pre-P6.2 header byte for byte (checked in the
P6.2 step 3a log).

### Generator defect (cost us one round)

The first revision interpolated the `re.Match` **object** instead of `match.group(0)` into the
trimmed table, so `cubin/kernelMetaInfo.h` contained the literal text

```
<re.Match object; span=(2071437, 2072535), match='struct TllmGenFmhaKernelMetaInfo\n{...
```

where the `struct TllmGenFmhaKernelMetaInfo` definition should be. The struct was therefore
undeclared, which surfaced as 56 cascading errors ("`TllmGenFmhaKernelMetaInfo` does not name
a type", "`sTllmGenFmhaKernelMetaInfos` was not declared") rather than one clear failure — the
real defect is the *first* error in the log, not the loudest. Guard added: the extraction is
asserted to start with `struct TllmGenFmhaKernelMetaInfo` and contain `mFuncName`, and the
self-verify rejects any generated file containing `<re.Match`.


### Payload distribution gotcha (cost us one round)

Upstream stores these payloads in **Git LFS**. `raw.githubusercontent.com/...` therefore
returns a ~130-byte **pointer** (`version https://git-lfs.github.com/spec/v1` / `oid sha256:` /
`size`), not the payload — 76 such pointers totalled 324 KB, which is how it was caught.
The real bytes come from the LFS media endpoint:

```
https://media.githubusercontent.com/media/NVIDIA/TensorRT-LLM/<ref>/cpp/.../cubin/<sym>.cubin.tar.zst
```

The pointer's `oid sha256:` is the digest of the `.tar.zst` itself (a second, independent
check), while the table's field 40 is the digest of the extracted `.cubin`.

### zstandard note

`ZstdDecompressor().decompress(..., max_output_size=...)` fails with *"error determining
content size from frame header"* on frames that do not declare their size; the generator
uses `stream_reader()` instead.
