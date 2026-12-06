# Vendored FlashInfer trtllm-gen FP4 MoE artifacts (P2-M1)

Offline artifact set for
`flashinfer.trtllm_fp4_block_scale_routed_moe` (`flashinfer::trtllm_fp4_block_scale_moe`)
at the DSV4 short-cell shape: hidden 4096, intermediate 2048, 32 local experts,
384 routed (token, expert) pairs, top_k 6, 64 tokens, MXFP8 activation /
MXFP4 weights with block-32 scales. Version: flashinfer 0.6.16.post3, B200
(`sm100a` build, `sm100f` cubins).

This directory is self-contained: a host with flashinfer 0.6.16.post3, CUDA 13
runtime and no network can load the module and resolve the cubins selected by
every P2-M0 harness config from here. See `BUILDINFO.json` for machine-readable
provenance and `COVERAGE.tsv` for the config -> tactic map.

## Why this exists

The P2-M0 measurement (job `20261024-115832-6747`, 5.376 ms/step for the
expert GEMM) ran on a host that had already paid two costs a fresh host would
pay again:

1. **No JIT cache-hit path.** `flashinfer/jit/core.py` `try_load()` returns
   `None` for every non-AOT spec, even when the module `.so` exists under
   `cached_ops/<name>/`. `build_and_load()` therefore calls `build()` and
   `run_ninja()`; the first build measured `BUILD_WALL_S = 823.91` (13.7 min
   of nvcc, `build/ninja_build_log.txt` line for the final link).
2. **On-demand cubin downloads.** `flashinfer/jit/cubin_loader.py`
   `get_artifact()` fetches a missing cubin from the artifact repository. The
   upstream manifest (`checksums.txt`) has 3436 entries (3418 `.cubin` + 18
   headers); the local cache held 175 BMM cubins, and a fresh host would
   download misses.

A port that depends on either is not deployable in our containers. This vendor
tree removes both: the AOT `.so` is dlopened directly, and every cubin selected
by the M0 harness configs is present locally.

## Inventory

Exact counts and hashes are in [`MANIFEST.tsv`](MANIFEST.tsv) and
[`MANIFEST.sha256`](MANIFEST.sha256). Summary:

| kind | files | bytes | note |
| -- | --: | --: | -- |
| module | 1 | 19,693,680 | `fused_moe_trtllm_sm100.so`, the measured local build |
| meta | 1 | 14,892,606 | `include/flashinferMetaInfo.h`; `gen_trtllm_gen_fused_moe_sm100_module()` fetches it even on the AOT path |
| manifest | 1 | 808,284 | upstream `checksums.txt` (3436 entries); verified by sha256 |
| header | 17 | 406,088 | `include/trtllmGen_bmm_export/**`; fetched, symlinked and hash-verified by the module generator |
| cubin | 6 | 2,029,104 | three tactic pairs (see the coverage table below) |
| build | 3 | 23,650 | `build.ninja`, `ninja_build_log.txt`, `BUILDINFO.json` |
| shim | 1 | 1,570 | `flashinfer_jit_cache` AOT hook |
| coverage | 1 | 4,717 | `COVERAGE.tsv`, the config -> tactic map |
| docs | 3 | ~28,500 | this file plus the two manifests |

Total file payload is about **37.9 MB (36.1 MiB)** across 32 files: 19.7 MB
module + 14.9 MB upstream meta header + 1.2 MB upstream manifest/export
headers + 2.03 MB cubins + build metadata and loader/documentation files.
This is below the 100 MB threshold, so both the `.so` and the full six-cubin
set are vendored.

Deliberately **not** vendored:

- the JIT object files (`*.o`, about 38 MB) and `.ninja_deps` (659 KB): the
  AOT loader path never invokes ninja;
- the other 169 BMM cubins in the M0 cache (about 53.5 MB) and the other
  upstream cubins: the eight M0 configs select only these three tactic pairs;
- the official `flashinfer-jit-cache` wheel (1.4 GB) and its 30.9 MB module
  build: it is a different binary (see cross-check in `BUILDINFO.json`).

## The six cubins: three tactic pairs

The trtllm-gen BMM runner splits the routed MoE GEMM into `numBatches` local
expert batches and selects a tile variant from the compiled meta list for the
resulting `(numBatches, M, N, K)`. At our geometry `GemmMNK` is
`64 4096 4096`; `numBatches` follows the local expert count. The M0 harness
sweeps eight configs, and three tactic pairs cover all of them:

| config(s) | local experts | tactic pair (GEMM1 swiGlu + GEMM2) | evidence |
| -- | --: | -- | -- |
| `primary_short_cell` | 32 | `t128x8x512u2_s3` | P2-M0 job `20261024-115832-6747` atime, exactly two files read |
| `pairs_48_x1`, `rows_384_x1`, `tokens_64_x1`, `experts_8_x1`, `experts_16_x1` | 32 | `t128x8x512u2_s3` | full 8-config sweep `20261024-122340-7066`; the `20261024-125951-8938` lease ran these six configs successfully with the t128x8 pair |
| `locals_16` | 16 | `t128x16x256u2_s3` | lease `20261024-125951-8938` requested exactly this kernel (`numBatches: 16`, `GemmMNK: 64 4096 4096`) and failed closed because it was not vendored |
| `locals_8` | 8 | `t128x32x256u2_s3` | the full sweep `20261024-122340-7066` refreshed the atime of the t128x32 pair; `locals_8` is the only remaining config |

The full sweep's atime evidence (2026-10-24) touched exactly six BMM files:
the t128x8 pair at 11:58 (the four-config M0 run), and the t128x16 and
t128x32 pairs at 12:23 (the eight-config run `20261024-122340-7066`). The
`20261024-125951-8938` lease then ran the first six configs with the vendored
t128x8 pair and failed at `locals_16` on the missing t128x16 pair. The tactic
names in the lease summary that looked like `t128x1...` are the truncated
`t128x16x256u2_s3` name.

The files (all paths are under
`cubins/5988e15c0e6d006c6a64c0f6c6748b4d3150c1af/batched_gemm-3d40263-3e19f0a/`):

```
t128x8x512u2_s3   Bmm_MxE4m3_..._t128x8x512u2_s3_..._swiGlu_dynB_sm100f   348,744 B  e62ce6dd...
                  Bmm_Bfloat16_..._t128x8x512u2_s3_..._rgTma_clmp_dynB     329,840 B  d651d5d5...
t128x16x256u2_s3  Bmm_MxE4m3_..._t128x16x256u2_s3_..._swiGlu_dynB_sm100f  344,848 B  8c6baf5a...
                  Bmm_Bfloat16_..._t128x16x256u2_s3_..._rgTma_clmp_dynB    310,432 B  c62644cb...
t128x32x256u2_s3  Bmm_MxE4m3_..._t128x32x256u2_s3_..._swiGlu_dynB_sm100f  381,168 B  4d514de7...
                  Bmm_Bfloat16_..._t128x32x256u2_s3_..._rgTma_clmp_dynB    314,072 B  e6719a78...
```

All six are upstream bytes and match the corresponding `checksums.txt`
entries. The first file of each pair is the gated GEMM1 (swiGlu) kernel; the
second is GEMM2.

**Why not narrow to primary only.** The full sweep needs six cubins (three
tactic pairs), well under the "more than ten" threshold: the four extra files
add 1.35 MB. Vendoring them keeps the whole M0 sweep verifiable in one lease
and avoids a second, config-specialized definition of "the measured path".
`--coverage primary` remains available for a two-cubin narrow check.

How the name is formed: `trtllmGen_bmm_export/GemmOptions.h`
`loadCubinData()` uses the compile-time macro `TLLM_GEN_GEMM_CUBIN_PATH`
(embedded in the `.so` as
`5988e15c0e6d006c6a64c0f6c6748b4d3150c1af/batched_gemm-3d40263-3e19f0a/`),
uppercases the first character of `config.mFunctionName`, appends `.cubin`,
and calls the FlashInfer Python callback. `get_artifact()` then reads
`FLASHINFER_CUBIN_DIR / <macro>/<Bmm_...>.cubin`. The vendored tree mirrors
that exact relative path, and `COVERAGE.tsv` records which config selects
which pair.

If a future shape selects another cubin, the loader fails closed (no
download) rather than silently changing kernels. Add the cubin under
`cubins/<artifact-path>/`, add or update its `COVERAGE.tsv` row, run
`scripts/dsv4/p2-vendor-manifest.py`, and commit the changed files.

## Provenance

The module is the exact `.so` the P2-M0 measurement used, built on the B200
host with the JIT compiler:

| item | value |
| -- | -- |
| module name | `fused_moe_trtllm_sm100` |
| module bytes / sha256 | 19,693,680 / `dfab09e30ae942284ef770aa04358f5feeb39db4101572c8581f0ffe4ba3ba07` |
| build wall | 823.91 s (`ninja` link 823715→823910 ms) |
| nvcc | 13.0.88 (CUDA 13.0) |
| torch / python | 2.13.0+cu130 / 3.12.3 |
| arch flags | `-gencode=arch=compute_100a,code=sm_100a` |
| link flags | `-shared -L$cuda_home/lib64 -L$cuda_home/lib64/stubs -lcudart -lcuda` |
| build host mtime | 2026-10-24T11:58:20.401595659+07:00 |
| build metadata | `build/build.ninja`, `build/ninja_build_log.txt` (verbatim) |

The `.so` is not stripped and its debug info contains absolute build-host
paths; it is not bit-identical to the official AOT wheel build. The official
`flashinfer_jit_cache-0.6.16.post3+cu130` wheel ships a 30,877,408-byte module
with sha256 `06ace352ef30f712aa23c2e0e048ed5e3a639517f460d857756cbe1d03c31856`
(different BuildID, same embedded artifact path and kernel names). It is
recorded in `BUILDINFO.json` as a cross-check and is **not** the vendored
artifact: this tree keeps the bytes that produced the measured 5.376 ms/step.

## Loader mechanism (no flashinfer patch)

### Cubins: `FLASHINFER_CUBIN_DIR`

`flashinfer/jit/env.py::_get_cubin_dir()` gives the environment variable
priority 1, so:

```sh
export FLASHINFER_CUBIN_DIR=<this-dir>/cubins
export FLASHINFER_NO_DOWNLOAD=1        # documented refusal on a miss
```

`get_artifact()` (documented in `jit/cubin_loader.py`) reads
`FLASHINFER_CUBIN_DIR / <callback-name>`, verifies the sha256 and only then
hands the bytes to the C++ launcher. With `FLASHINFER_NO_DOWNLOAD=1` a miss
raises `RuntimeError: Artifact not found locally ... FLASHINFER_NO_DOWNLOAD is
set` instead of downloading. An unusable `FLASHINFER_CUBINS_REPOSITORY` is set
by the verifier as a second guard.

### Module: the documented AOT hook, via a vendored shim

There is **no** environment variable for the JIT module `.so` in flashinfer
0.6.16.post3. The only prebuilt path is the AOT hook: `_get_aot_dir()` imports
the optional `flashinfer_jit_cache` package, calls `get_jit_cache_dir()`, and
`JitSpec.aot_path` becomes `<jit_cache_dir>/<name>/<name>.so`.
`JitSpec.try_load()` returns that artifact without ninja.

The vendored `shim/flashinfer_jit_cache/__init__.py` implements the same
two-symbol contract (`__version__ = "0.6.16.post3"` and
`get_jit_cache_dir() -> <this-dir>/aot`) and needs no change to flashinfer.
Put the shim first on `PYTHONPATH`:

```sh
export PYTHONPATH=<this-dir>/shim
```

The version string is checked by `_get_aot_dir()` against the installed
flashinfer version, so an accidental flashinfer upgrade fails loudly instead
of loading an ABI-mismatched module.

### Why not just put the `.so` in the JIT cache?

Negative control on the B200 host: with the same `.so` copied into
`<workspace>/0.6.16.post3/100a/cached_ops/fused_moe_trtllm_sm100/`, the JIT
path reports `is_aot=false`, `jit_exists=true`, and `try_load()` returns
`None`; with `FLASHINFER_DISABLE_JIT=1` `build_and_load()` raises
`MissingJITCacheError`. Without that flag it would call ninja/nvcc and rebuild.
The AOT shim is the only no-patch path that actually loads the vendored `.so`.

If a real `flashinfer-jit-cache` wheel is installed, do not put this shim in
front of it, or use `FLASHINFER_JIT_CACHE_DIR=<this-dir>/aot` explicitly.

## Offline verification

From a checkout of this repository (no GPU, no lease):

```sh
# manifest + tactic coverage (no Python/flashinfer needed)
bash scripts/dsv4/p2-vendor-verify.sh --manifest-only

# only the two cubins of the primary config (narrow GPU follow-up)
bash scripts/dsv4/p2-vendor-verify.sh --manifest-only --coverage primary

# full CPU-only offline probe (needs the flashinfer 0.6.16.post3 venv)
bash scripts/dsv4/p2-vendor-verify.sh \
  --python ~/benchmark/venv-vllm/bin/python --strace
```

The verifier:

1. runs `sha256sum -c MANIFEST.sha256` and cross-checks every row of
   `MANIFEST.tsv` (size, sha256, file-set coverage, no unlisted files);
2. parses the M0 harness `VARIANTS` list plus `primary_short_cell`, maps every
   selected config through `COVERAGE.tsv`, and fails with the missing names
   (`COVERAGE_FAIL reason=missing_tactics MISSING=...`) if a required cubin is
   absent. `--coverage all` is the default; `primary` checks only the two
   t128x8 files; `none` skips this check;
3. exports the loader environment above with `FLASHINFER_DISABLE_JIT=1`,
   `FLASHINFER_NVCC=/bin/false`, an unusable repository URL,
   `CUDA_VISIBLE_DEVICES=` and `FLASHINFER_CUDA_ARCH_LIST=10.0`, so
   `CompilationContext` never touches a GPU;
4. runs `scripts/dsv4/p2-vendor-probe.py`, which imports flashinfer, builds the
   module spec, dlopens the vendored AOT `.so`, registers the cubin callback,
   and calls `get_artifact()` for every vendored cubin with the exact callback
   name formed by `loadCubinData()`; `--require-vendored-cubins` makes the
   coverage count explicit;
5. proves a non-vendored cubin from the upstream 3436-entry manifest fails
   closed instead of downloading, records every `socket.connect` attempt, and
   (with `--strace`) checks that no `AF_INET`/`AF_INET6` connect happens at the
   syscall level.

Expected lines:

```
COVERAGE_OK configs=8 tactics=3 required_cubins=6 selected=...
P2_VENDOR_VERIFY_OK mode=offline ... coverage=all required_cubins=6 ... network_connects=0
P2_VENDOR_NEXT gpu_first_call: source <(bash .../p2-vendor-verify.sh --print-env) && bash .../p2-m0-payload.sh
```

### Measured CPU-only cold start

On the same B200 host, with the vendored module and the six cubins (fresh temporary
workspace, `CUDA_VISIBLE_DEVICES=`):

| step | time |
| -- | --: |
| `import torch + flashinfer` | 2.1 s warm page cache (6-7 s cold) |
| module generation (checksums + 14.9 MB meta + 17 headers) | 90-125 ms |
| `JitSpec.build_and_load()` = dlopen of the 19.7 MB `.so` | **4.7-10.8 ms** |
| cubin callback registration (`setup_cubin_loader`) | 0.36-2.0 ms |
| all six cubins read + sha256-verified | 1-2 ms |

The 823.91 s nvcc build is gone; the module load is a dlopen. Note that these
are loader numbers, not a kernel launch.

## What still needs a GPU

Everything up to and including the cubin resolution is CPU-only verified.
The following still needs one lease because it calls
`torch.cuda.current_device()` and launches the kernel:

- `get_trtllm_moe_sm100_module()` (it picks `enable_rubin` from the device
  capability) and therefore the first op call;
- the C++ launcher's actual cubin *selection* for each config (the coverage
  map is derived from the atime evidence and the failed lease; only a real
  launch exercises the selector).

Exact one-lease command:

```sh
source <(bash scripts/dsv4/p2-vendor-verify.sh --print-env)
bash scripts/dsv4/p2-m0-payload.sh
```

`--print-env` sets `PYTHONPATH`, `FLASHINFER_CUBIN_DIR`,
`FLASHINFER_NO_DOWNLOAD=1`, `FLASHINFER_DISABLE_JIT=1`,
`FLASHINFER_NVCC=/bin/false` and an unusable repository, but deliberately
leaves `CUDA_VISIBLE_DEVICES` and the CUDA arch to the GPU run. The expected
result is `cubin_artifacts.downloaded_during_run = 0`, all eight configs
complete, and `expert_graph_ms_primary ~4.7` ms/step.

## Regenerating the manifests

```sh
python3 scripts/dsv4/p2-vendor-manifest.py --vendor \
  models/dsv4/b200x8/ds-kernels/vendor/flashinfer/0.6.16.post3/100a
```

`COVERAGE.tsv` is maintained with the config list; the verifier is the
enforcement: a stale `MANIFEST.tsv`/`MANIFEST.sha256` or a config in the
harness without a coverage row is a hard failure, never a silent trust
decision.

## License

FlashInfer is Apache-2.0. The vendored binaries are unmodified upstream
artifacts; see `THIRD_PARTY_NOTICES` in the repository root.
