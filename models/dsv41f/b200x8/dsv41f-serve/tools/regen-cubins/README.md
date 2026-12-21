# Regenerating the pinned DSV41F device kernels

These tools rebuild the 66 pinned cubins of the official R11 configuration from DeepInfer's
JIT caches: 61 TileLang 0.1.15 exports of DeepInfer 774ce244 (release asset `tilelang-cubins`)
and 5 DeepGEMM 1fc9c669 template instances (`deepgemm-cubins`). They run offline on a build
host, CPU only (nothing compiled is executed, `CUDA_VISIBLE_DEVICES` is forced empty), and are
never used at serve time. Python 3 standard library only.

## Inputs

1. Run DeepInfer 774ce244 once with the official DSV41F configuration, and once with nextn 5
   for the R11 (DSpark) kernels, so that TileLang 0.1.15 and DeepGEMM 1fc9c669 JIT every
   kernel into their caches.
2. Keep the TileLang 0.1.15 source tree that run used (it holds `src/tl_templates` and
   `3rdparty/cutlass`). Its absolute path is part of TileLang's binary-cache key, so pass the
   same path the run used.
3. CUDA 13.2 (`nvcc`, `cuobjdump`) and `/usr/bin/g++`.

| option | environment default | meaning |
|---|---|---|
| `--jit-cache DIR` | `TILELANG_JIT_CACHE` | TileLang 0.1.15 JIT cache root (holds `linux-x86_64/kernels` and `cuda-binaries`) |
| `--tilelang-src DIR` | `TILELANG_SRC` | TileLang 0.1.15 source root used by the JIT run |
| `--tilelang-key-root DIR` | `--tilelang-src` | the path the JIT run had for that source root, when the tree has moved since: the binary-cache keys are computed with it, the recompile reads the headers from `--tilelang-src` |
| `--deepgemm-cache DIR` (repeatable) | `DEEPGEMM_CACHE`, else `<jit-cache>/../../deep_gemm/cache` | DeepGEMM JIT cache with `sm100_bf16_gemm.<key>/` entries |
| `--out DIR` | `DS41F_REGEN_OUT` | output root |
| `--nvcc PATH` | `NVCC`, else `$CUDA_HOME/bin/nvcc` (`CUDA_HOME` default `/usr/local/cuda`) | nvcc; `cuobjdump` is taken from the same directory |
| `--rust-src DIR` | `DS41F_RUST_SRC`, else this repository's `models/dsv41f/b200x8/ds41f-cli/src` | Rust sources whose pins are checked |
| `--work DIR` | `<out>/.work` | scratch directory |

## Regenerate

```sh
models/dsv41f/b200x8/dsv41f-serve/tools/regen-cubins/regen.sh \
  --out /path/to/regen-out \
  --jit-cache  /path/to/deepinfer-jit/tilelang/0.1.15 \
  --tilelang-src /path/to/tilelang \
  --deepgemm-cache /path/to/deepinfer-jit/deep_gemm/cache \
  --nvcc /usr/local/cuda-13.2/bin/nvcc \
  [--keep-assert-paths] [--reference /path/to/released/dsv41f-cubins]
```

`regen.sh` runs

1. `build_pins.py --out <out>/r10` (R10 set, 52 entries: 43 plus three instances each for the 32K, 128K and 1M context tiers) and `build_pins_r11.py --out <out>/r11`
   (R11 set, 14 entries: 12 plus the G2 structured-output token bitmask and the reject-sampling
   sampler `DS41F_R11_NATIVE_FUSED_SAMPLER_REJECT_DIR`, whose cache entry comes from a DeepInfer
   run at temperature 1 with speculation). For every env var the engine reads they locate the DeepInfer kernel,
   check its identity against what the Rust source records (source sha256, cache key, byte
   length) or against the Rust launch contract (symbols, argument count and sizes, geometry
   constants, TileLang host launch), recompute TileLang's binary-cache key to find the cubin
   TileLang compiled, recompile the same source with the same nvcc options, compare SASS with
   it and with the image inside the kernel-cache `executable.so`, and write
   `<ENV>/kernel.cubin`, the compiled source, `manifest.json`, `pins.tsv` and a relative
   `jit-cache-kernel-to-cubin.json`.
2. `stage_release.py`, which lays out `<out>/stage/{tilelang,deepgemm}/<ENV>/kernel.cubin`
   exactly as the release assets (61 + 5; `DS41F_R10_NATIVE_QA_NORM_STRIDED_DIR` is a copy of
   the `QA_NORM_WIDTH8` image) and writes `<out>/stage/pins.tsv` (sha256, bytes, whether the
   sha is pinned in the Rust source, host-path strings). With `--reference` it also checks
   that every staged cubin has the same SASS as a released tree.

Then pack with `scripts/oss/release-assets.py pack ... --stage <out>/stage`; its artifact
scan rejects any cubin that still carries a host path. Positional `ENV` names restrict a run
to those entries.

## No -lineinfo (release default)

TileLang compiles with `nvcc -ccbin=/usr/bin/g++ --cubin -O3 -lineinfo -arch=sm_100a
<options>`. `-lineinfo` adds `.debug_line`, `.nv.merc.debug_line` and an embedded PTX copy
that record the absolute paths of the build host (scratch directory, TileLang root, CUDA
include directory). Release builds (`--no-lineinfo`, the default) deliver the recompiled
cubin built with the same command minus `-lineinfo`, and pass TileLang's `-I` roots relative
to `--tilelang-src` (nvcc runs from that directory), so `__FILE__` in TileLang headers
(`assert` in `tl_templates/cuda/debug.h`) does not expand to the absolute TileLang root.
Neither change alters SASS: the harvest fails if the recompiled SASS differs from
TileLang's own `-lineinfo` cubin. `--lineinfo` restores TileLang's exact command and delivers
the binary-cache cubin itself; `--absolute-includes` keeps absolute `-I` roots.

Without `-lineinfo` the cubin bytes no longer match the binary-cache cubins, so the sha256
pins in the Rust engine (`ds41f-cli/src`) and the asset sha256 in `kernels.toml` must be
updated to the values in `<out>/stage/pins.tsv`. Byte identity across rebuild locations also
depends on the scratch directory for kernels with internal-linkage helpers (nvcc derives
their `_INTERNAL_<hash>_` symbol prefix from the absolute source path, currently only
`DS41F_R10_NATIVE_ENGRAM_TEXT_GATE_DIR`); SASS does not.

### Source locations in device asserts

TileLang writes the Python source location of every `T.device_assert` into the message
literal, so the fused sampler (`DS41F_R10_NATIVE_FUSED_SAMPLER_DIR`) carries the absolute
DeepInfer path of the JIT host in `.nv.global.init` even without `-lineinfo`.
`--relativize-assert-paths` rewrites those locations before compiling, dropping everything up
to and including the first `/src/` or `/overlay/` component (`at deepinfer/model_executor/...`).
Only message text changes; SASS stays identical to TileLang's build. The compiled source is
written next to each cubin.

### Derived entries

`DS41F_R10_NATIVE_PREFILL_LOAD_CA_64_DIR` and `_128_DIR` (compact CA layout) are not compiled
verbatim by TileLang: they are the original-CA gather source (kernel-cache source 76be5d7f)
with the cache block stride 114048 replaced by the compact page size (18432 and 36864 bytes).
`regen_common.DERIVED_SPECS` records the rewrite. The harvest checks that SASS differs from
the original-CA image in exactly that one immediate.

## Checking a released tree

```sh
models/dsv41f/b200x8/dsv41f-serve/tools/regen-cubins/verify_no_lineinfo.py \
  --assets /path/to/dsv41f-cubins/tilelang --jit-cache ... --tilelang-src ... \
  --nvcc /usr/local/cuda-13.2/bin/nvcc --out /path/to/verify-out
```

finds each released TileLang cubin's source by its sha256 in
`jit-cache-kernel-to-cubin.relative.json` (or in a map recomputed from `--jit-cache`),
rebuilds it without `-lineinfo`, compares SASS (`cuobjdump -sass`, address comments and
banners removed), counts `/home/` and `/data/` strings, and for sources with absolute assert
locations also builds the `--relativize-assert-paths` variant. It writes the rebuilt cubins
and `no-lineinfo-report.json`.

## Files

| file | role |
|---|---|
| `regen.sh` | entry point named in the release-asset manifests |
| `build_pins.py`, `build_pins_r11.py` | harvest and verify (R10 and R11 sets) |
| `stage_release.py` | release-asset layout and pin table |
| `verify_no_lineinfo.py` | rebuild and SASS check of a released tree |
| `regen_common.py` | nvcc command, SASS normalisation, path scans, derived entries, release lists |
| `cuda_binary_key.py` | TileLang binary-cache key recomputation (kernel -> cubin map) |
| `cubin_inspect.py`, `extract_embedded_cubin.py`, `host_launch.py` | static cubin / `executable.so` / host-launch inspection |
| `jit-cache-kernel-to-cubin.relative.json` | kernel -> cubin map of the cache the release was built from (paths relative to the cache root) |

`INTERNAL-ONLY.txt` lists the files and options that served the internal reconciliation and
are excluded from the release snapshot.

Release default (`regen.sh`): device_assert source locations are rewritten to
repo-relative paths (`--relativize-assert-paths` of `build_pins.py`, only the
fused sampler has such asserts; SASS verified identical). Pass
`--keep-assert-paths` (or `--lineinfo`) to compile the kernel-cache text as is.


## Reproducibility

The release cubins are reproducible **at the SASS level**: a rebuild with
`regen.sh` on any host gives the same `cuobjdump -sass` (address comments
removed) for all 66 kernels, which `stage_release.py --reference` checks.
Byte-for-byte equality across hosts is not guaranteed for one kernel,
`DS41F_R10_NATIVE_ENGRAM_TEXT_GATE_DIR`: nvcc derives its `_INTERNAL_<hash>_`
symbol prefix from the absolute source path (`-frandom-seed` does not change
it), so the cubin bytes depend on where the kernel cache sits while its SASS
does not. The other 59 TileLang cubins and the 5 DeepGEMM ones (staged from
the released bytes with `--keep-reference-deepgemm`) are byte-identical.
Release checks therefore compare SASS, and the asset's sha256 pins the bytes
that were published.
