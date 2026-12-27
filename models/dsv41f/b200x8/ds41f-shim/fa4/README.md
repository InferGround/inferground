# FA4 vision attention: generated on the user's machine

The vision tower's attention (DeepInfer `vit.py:107-122`: varlen, non-causal, 16 heads x 64, bf16) runs on DeepInfer's
FA4 kernels (flash-attn-4, written in NVIDIA's CuTe DSL) when `libd41f_fa4.so` is installed, and on the built-in kernel
(`csrc/cuda/w5v_attn_cuda.cu`) otherwise. This directory builds that library. Nothing here contains generated code.

## Provenance

| file | origin |
|---|---|
| `gen_fa4.py` | the host-side harvest of DeepInfer's call, reduced to the three calls that create FA4's three compile keys; the call itself is DeepInfer's (`flash_attn.cute.interface._flash_attn_fwd`, arguments as in `vit.py:107-122`) |
| `fa4_entry.cc` | written here: TVM-FFI glue that calls the three generated functions (their 25-argument signature is printed in each generated object's own argument check) |
| `requirements-fa4.txt` | the 24 wheels the generator needs, pinned by version and SHA-256 (installed `--no-deps --require-hashes`): flash-attn-4 4.0.0b36 and nvidia-cutlass-dsl 4.8.0 (cu13) as in the environment DeepInfer's baselines ran in; torch 2.14.1 as its CPU build (fake tensors only: the same kernels byte for byte, without CUDA's native libraries); setuptools 84.2.1, newer than in that environment for its security fixes (the same objects byte for byte); no cu12 flavour |
| `fa4-wheels.toml` | the same wheels as build inputs of `build.sh --fa4 on` (fetch-artifacts, `--extra-manifest`; `--mirror` / `--offline` work; the kernel stamp is unchanged); build-fa4.sh checks it agrees with `requirements-fa4.txt` |
| `expected-fatbins.sha256` | the SHA-256 of the three fatbins the GPU check ran |

The packages are downloaded by the user under their own licences (listed per wheel in `fa4-wheels.toml`); the
nvidia-cutlass-dsl packages are under the NVIDIA Software License Agreement. The generated objects are linked against the
user's own CuTe DSL runtime (`libcute_dsl_runtime.so`) and TVM-FFI (`libtvm_ffi.so`), copied from the user's download
next to the library; no runtime symbol is reimplemented here. Nothing this directory builds is part of a release package.

## Build

`./build.sh --model dsv41f --hw b200x8 --fa4 on` does it as part of the build: it fetches the wheels of `fa4-wheels.toml`
into `inferground-sources/fa4-wheels/` and runs

```
models/dsv41f/b200x8/ds41f-shim/fa4/build-fa4.sh OUT [--python PY | --wheelhouse DIR] [--install KERNELS_DIR]
```

with `--wheelhouse` on those wheels and `--install` on the binary's `inferground-kernels`.

- Needs Python 3.12 (or an existing interpreter with the pinned versions, `--python`), a C++17 compiler, and network
  access or a wheel directory. No GPU and no CUDA toolkit: the kernels are compiled for B200 on the host.
- The wheels are about 560 MiB (2.2 GiB installed); with them at hand the whole build takes about 40 s.
- The build fails unless the CuTe DSL picks its cu13 toolkit flavour (a CUDA 12 driver makes it pick cu12, whose
  machine code differs) and the generated fatbins match `expected-fatbins.sha256`, so only the tested kernels are used.
- `--install KERNELS_DIR` writes `KERNELS_DIR/fa4/`: `libd41f_fa4.so` with the two runtime libraries next to it (its
  search path is `$ORIGIN` only, so the directory can move with the binary). The server finds it there (`DS41F_FA4_LIB`
  overrides the path, `DS41F_FA4=0` keeps the built-in kernel). The worker logs which one runs:
  `DS41F-VISION-ATTN backend=fa4 lib=...` or `backend=builtin (...)`.
