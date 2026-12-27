# Building InferGround

InferGround is built for exactly one model and one hardware profile. Both are
Cargo features of the `inferground` crate, and the build fails with a list of
valid values if you pass none or more than one of either.

```bash
./build.sh --model <model> --hw <hw>
```

`build.sh` checks the toolchain, downloads the pinned third-party inputs
(see below) and runs
`cargo build --release -p inferground --features "model-<model>,hw-<hw>"`.
It prints the path of the binary as its last line.

| Option | Meaning |
|---|---|
| `--profile release` (default), `release-fast`, `dev` | Cargo profile; published numbers always use `release` |
| `--mirror DIR` | Look for downloads in `DIR` (by file name, then by SHA-256) before the network |
| `--offline` | Never use the network for downloads |
| `--no-fetch` | Build the binary only, without third-party inputs |
| `-j N` | Compile jobs, for cargo and for the native builds of `native-build.toml` (default: the CPUs, capped at one job per 2 GiB of available memory) |
| `--fa4 on`, `--fa4 off` | DeepSeek-V4.1-Flash only, and required there: the build stops, before it downloads anything, until you choose whether to generate the FA4 vision attention library (see the FA4 row of the dependency matrix). `INFERGROUND_FA4=on` or `off` in the environment makes the same choice, for CI; `--fa4` wins |

| Axis | Values |
|---|---|
| Model | `model-glm53`, `model-dsv4pro`, `model-dsv41f`, `model-hy4`, `model-hy4f`, `model-mimo26f`, `model-glm53f`; MiniMax-H3 (`--model mxh3`) is built from its own crate, `models/mxh3/b200x8/mxh3-serve`, with no feature to choose |
| Hardware | `hw-b200x8` |

The release profile (thin LTO, one codegen unit) is the one used for all
published performance numbers.

## Dependency matrix

The validated host. `scripts/oss/print-toolchain.sh` prints the same fields
for your machine.

| Component | Validated version | Notes |
|---|---|---|
| OS | Ubuntu 24.04 (x86_64) | |
| GPU | 8x NVIDIA B200, 183 GiB | |
| NVIDIA driver | 580.159.04 | 580 or newer |
| CUDA toolkit | 13.0.3 (nvcc V13.0.88) | Kernels are compiled for B200 (`sm_100`, and `sm_100a` where a kernel needs the arch-specific instructions); leave `IG_CUDA_ARCH` unset, a release build stops when it is set. GLM-5.3, GLM-5.3-Flash, Hy4 and Hy4-Flash need no toolkit at run time (they ship placeholder `nvcc` and `cuobjdump` in `inferground-kernels/`), and neither do MiMo-V2.6-Flash and MiniMax-H3 |
| CUDA compiler (DeepSeek-V4.1-Flash) | 13.2.86 (`nvidia-cuda-nvcc`, `nvidia-nvvm`, `nvidia-cuda-crt`, `nvidia-cuda-cccl` wheels) | DeepGEMM compiles some kernels while the runtime artifacts are prepared, with exactly this compiler (its kernel cache key covers the full `nvcc --version` output). The build downloads the four wheels from PyPI by SHA-256 into `inferground-kernels/runtime/`, and preparing the runtime artifacts assembles them, with the headers of the pinned `nvidia-cuda-runtime` 13.2.75 and `nvidia-curand` 10.4.2.55 wheels (the MoE gate kernels include `<curand_kernel.h>`), into a toolkit directory under the cache directory. `DS41F_CUDA_HOME` points prepare and the server at a toolkit of your own instead (an absolute path with `bin/nvcc` and `include/`); CUDA 13.2.86 gives the same kernels, another CUDA 13 version changes the kernel cache keys. The server checks the compiler and the DeepGEMM headers before it starts any GPU worker. `./build.sh` compiles the Engram library (`inferground-kernels/dsv41f-deps/engram/libd41f_engram_r11.so`) with the same 13.2.86 compiler: `DS41F_CUDA_HOME` when set (a CUDA 13.2.86 toolkit); else the toolkit the pinned wheels make, assembled under `target/<profile>/inferground-build/dsv41f-cuda` with the cuBLAS and cuSPARSE headers of their runtime wheels and the cuSOLVER headers of the `nvidia-cusolver` build input (the torch headers include all three), linked against the host's `libcuda` (a CUDA toolkit's `lib64/stubs/libcuda.so`, else the installed driver); else a full CUDA 13.2.86 toolkit at `CUDA_HOME`, `/usr/local/cuda-13.2` or `/usr/local/cuda`. The build stops if none of them has nvcc V13.2.86. The assembled toolkit has no NVTX headers, so the CUB code in the binary carries no NVTX ranges; for Nsight ranges, build with `DS41F_CUDA_HOME` set to a full CUDA 13.2.86 install. G++ 13 must be installed at run time, because nvcc calls the host compiler. The wheels are under the NVIDIA CUDA EULA (`LICENSES/NVIDIA-CUDA-13.2-EULA.txt`) and InferGround does not redistribute them. The host's CUDA toolkit is not used for this |
| NCCL | Pinned per model, the version used for the published numbers: GLM-5.3 2.30.7; DeepSeek-V4-Pro 2.30.7; DeepSeek-V4.1-Flash 2.32.3; Hy4 2.30.7; Hy4-Flash 2.30.7; MiMo-V2.6-Flash 2.30.7; GLM-5.3-Flash 2.30.7; MiniMax-H3 2.30.7 | Fetched as the `nvidia-nccl-cu13` wheel during the build into `inferground-kernels/runtime/`; one build contains one model, so only that model's NCCL is loaded. The host's system NCCL (validated host: 2.31.2, headers only at build time) is not loaded at run time |
| Rust | 1.98.1 | Pinned in the Dockerfile and CI |
| GCC (C compiler) | 13.3 | Build time only: cargo compiles the GLM-5.3 compiler guard (`models/glm53/b200x8/native/guard`) through `cc`; not needed at run time. MiniMax-H3's build also needs a C++ compiler, for `nvcc` |
| Python | 3.12 (with headers, `python3.12-dev`) | Build-time kernel helpers and testkit; the interpreter is not needed to run the server, only the `libpython3.12` library (see below) |
| libjpeg-turbo 3.1.1 (DeepSeek-V4.1-Flash, Hy4, Hy4-Flash and GLM-5.3-Flash) | The version bundled with Pillow 11.3.0, the image-preprocessing reference | The C sources of its libjpeg API library (no SIMD) are compiled from the pinned release source during the build and linked statically, so decoded pixels match Pillow bit for bit; no system packages needed. A release binary built without it refuses to start; build it with `./build.sh` |
| libwebp 1.5.0 (DeepSeek-V4.1-Flash, Hy4, Hy4-Flash and GLM-5.3-Flash) | The version bundled with Pillow 11.3.0, the image-preprocessing reference | Its decoder and demuxer (no encoder, no libsharpyuv; the SSE2 code paths, not the SSE4.1 ones) are compiled from the pinned release source during the build and linked statically, so decoded pixels match Pillow bit for bit; no system packages needed. A release binary built without it refuses to start; build it with `./build.sh` |
| FA4 vision attention generator (DeepSeek-V4.1-Flash with `--fa4 on`; its build requires `--fa4 on` or `--fa4 off`) | flash-attn-4 4.0.0b36, nvidia-cutlass-dsl 4.8.0 (cu13), torch 2.14.1, triton 3.8.0 and their Python dependencies, pinned by SHA-256 in `models/dsv41f/b200x8/ds41f-shim/fa4/fa4-wheels.toml` | With `--fa4 on` the build downloads `nvidia-cutlass-dsl` and its `nvidia-cutlass-dsl-libs-*` wheels from PyPI to generate the FA4 vision attention kernels. That software is licensed by NVIDIA under the NVIDIA Software License Agreement, not under Apache-2.0 (the text is the `LICENSE` file of those wheels, also on [PyPI](https://pypi.org/project/nvidia-cutlass-dsl/4.8.0/)); building with `--fa4 on` means accepting those terms, and the build prints a line saying so before its first download. The generated library, the CuTe DSL runtime and the downloaded wheels (`inferground-kernels/fa4/`, `inferground-sources/fa4-wheels/`) must not be redistributed: remove them before passing on a build directory or an image made from it. Needs Python 3.12 and a C++17 compiler on the build host, no GPU and no CUDA toolkit. The build downloads the wheels (about 560 MiB) into `inferground-sources/fa4-wheels/`, installs them in a venv of its own (about 2.2 GiB, in the target directory, not next to the binary), generates the FA4 kernels (about 6 s; the whole step about 40 s once the wheels are downloaded), checks them against the pinned fatbin hashes and writes `inferground-kernels/fa4/libd41f_fa4.so`. With `--fa4 off` none of this is downloaded or run, and the vision tower uses the built-in attention, about 12 times slower per image, and mixed image and text throughput is about 0.43 of `--fa4 on`; text-only requests are not affected. None of these packages, nor the generated library, is redistributed by InferGround |
| FlashInfer FMHA host module (GLM-5.3, GLM-5.3-Flash) | flashinfer-python 0.7.1 for GLM-5.3, 0.7.4 for GLM-5.3-Flash, pinned by SHA-256 | The build downloads the flashinfer-python wheel from PyPI and compiles the trtllm-gen FMHA host module `libfmha.so` from its sources and headers on the build host. This needs the CUDA 13.0 toolkit with exactly nvcc V13.0.88 (found through `INFERGROUND_NATIVE_CUDA_HOME`, then `CUDA_HOME`, then `/usr/local/cuda-13.0`, then `/usr/local/cuda`) and a C++ compiler; it takes about 2 minutes of CPU time. Recommended: GCC 13.3. Other GCC versions print a warning; the build checks the library's GPU code against the validated build, and if it does not match, the build stops with a 'device digest' error and installs nothing (rebuild with GCC 13.3). The library is written to `inferground-kernels/glm53/sdk/` next to the binary (GLM-5.3-Flash: `inferground-kernels/glm53f/sdk/`). InferGround publishes only its build script: neither the FlashInfer files nor the compiled library are in the release assets or the Docker image layers it publishes. Individual files in the FlashInfer package carry their own copyright notices |
| FlashInfer FMHA and vision attention libraries (Hy4, Hy4-Flash) | flashinfer-python 0.7.4, pinned by SHA-256 | The build downloads the flashinfer-python wheel from PyPI and compiles two libraries on the build host: the trtllm-gen FMHA host module `libfmha.so` (from its sources and headers, the `flashinfer-cubin` 0.7.4 metainfo header and the `apache-tvm-ffi` 0.1.11 headers) and the vision tower library `libhy4_vit.so` (Hy4-Flash: `libhy4f_vit.so`; its cuBLASLt GEMMs, LayerNorm, RMSNorm and GELU kernels and the attention from the `flashinfer-cubin` 0.7.4 cubins). Both need the CUDA 13.0 toolkit with exactly nvcc V13.0.88 (found the same way as for GLM-5.3) and a C++ compiler; the vision library also needs the toolkit's cuBLAS development files (`cublasLt.h`, `lib64/libcublasLt.so`; Ubuntu package `libcublas-dev-13-0`) and binutils. Recommended: GCC 13.3. Other GCC versions print a warning; each library's GPU code is checked against the validated build, and a library that does not match stops the build with a 'device digest' error (`libfmha.so`) or 'the device code differs from the pinned build' (`libhy4_vit.so`, `libhy4f_vit.so`) and is not installed; `libfmha.so` is built first, so it can already be installed when the vision library stops (rebuild with GCC 13.3). The libraries are written to `inferground-kernels/hy4/sdk/libfmha.so` and `inferground-kernels/hy4/vit/libhy4_vit.so` next to the binary (Hy4-Flash: `inferground-kernels/hy4f/sdk/libfmha.so` and `inferground-kernels/hy4f/vit/libhy4f_vit.so`). InferGround publishes only its build scripts: neither the FlashInfer files nor the compiled libraries are in the release assets. Individual files in the FlashInfer package carry their own copyright notices |
| libpython3.12 (GLM-5.3, GLM-5.3-Flash, DeepSeek-V4.1-Flash, Hy4, Hy4-Flash, MiMo-V2.6-Flash) | 3.12 (`libpython3.12.so.1.0`) | Some prebuilt kernel libraries reference Python C-API symbols (GLM-5.3, GLM-5.3-Flash, Hy4, Hy4-Flash and MiMo-V2.6-Flash: DeepGEMM's `_C.so`; DeepSeek-V4.1-Flash: binding hooks in vendored kernels, and the Engram library `inferground-kernels/dsv41f-deps/engram/libd41f_engram_r11.so`, which the build compiles from DeepEP's host code and links against `libpython3.12` because DeepEP takes the NCCL id through pybind11). `python3.12-dev` is needed to build and `libpython3.12` must be loadable at run time; the worker preloads it but never initializes the interpreter, and the `inferground` binary itself does not link it |
| elfutils libdw headers (DeepSeek-V4.1-Flash) | elfutils 0.190 (Ubuntu package `libdw-dev`) | Build time only: the Engram library is compiled from DeepEP's host code, whose JIT error header includes `elfutils/libdwfl.h`. At run time `libdw.so.1` is optional: it is opened only to symbolize backtraces in JIT error messages, and the server runs without it |
| MiniMax-H3 runtime wheels | nvidia-cublas v13.1.1.3, nvidia-cuda-nvrtc 13.0.88, nvidia-cudnn-cu13 v9.24.0.43, apache-tvm-ffi 0.1.11, nvidia-cutlass-dsl-libs-cu13 4.8.0 (CuTe DSL runtime), Pillow 11.3.0, imageio-ffmpeg 0.5.1; nvidia-cudnn-frontend 1.33.0 headers at build time; all pinned by SHA-256 | Downloaded from PyPI during the build into `inferground-kernels/runtime/` and never redistributed. The service loads cuBLAS, cuBLASLt, NVRTC, cuDNN, the CuTe DSL runtime and tvm-ffi (SGLang's FA4 attention), and Pillow's bundled libjpeg-turbo and libwebp libraries to decode reference images exactly as SGLang does. It runs imageio-ffmpeg's static ffmpeg 4.2.2 (GPL-3.0-or-later) as a separate program to encode the MP4 output; `[media] ffmpeg` in the config can point at another ffmpeg, but the output is then not guaranteed byte-identical |
| ffprobe and ffmpeg (MiniMax-H3) | 6.1.1 (Ubuntu 24.04 package `ffmpeg`) | Host prerequisite: probing and decoding reference videos and audio use the `ffprobe` and `ffmpeg` on `PATH`, as SGLang does; version 6.0 or newer of both is required, and the default service does not start without them. Not used to encode the output |
| libgomp (GLM-5.3, GLM-5.3-Flash, Hy4, Hy4-Flash) | GCC 13 runtime (`libgomp1`) | OpenMP runtime needed by the torch runtime libraries of GLM-5.3; GLM-5.3-Flash, Hy4 and Hy4-Flash load the same torch 2.14.1 wheel, so install it there too |
| NVSHMEM (GLM-5.3, GLM-5.3-Flash, DeepSeek-V4-Pro, Hy4, Hy4-Flash, MiMo-V2.6-Flash) | nvidia-nvshmem-cu13 3.4.5 | Loaded by the torch runtime (`libtorch_cuda.so` → `libtorch_nvshmem.so` → `libnvshmem_host.so.3`); downloaded from PyPI during the build into `inferground-kernels/runtime/`, under NVIDIA's license, never redistributed by InferGround |
| Runtime wheels | torch (2.14.1 CUDA 13 for GLM-5.3, GLM-5.3-Flash, DeepSeek-V4-Pro, Hy4, Hy4-Flash and MiMo-V2.6-Flash; 2.13.0+cu132 for DeepSeek-V4.1-Flash) and the NVIDIA CUDA library wheels it loads, nvidia-nccl-cu13 (per model, see NCCL), nvidia-nvshmem-cu13 3.4.5, apache-tvm-ffi 0.1.11 (GLM-5.3, GLM-5.3-Flash, DeepSeek-V4-Pro, Hy4, Hy4-Flash, MiMo-V2.6-Flash), nvidia-cutlass-dsl-libs-cu13 4.8.0 (the CuTe DSL runtime; GLM-5.3, GLM-5.3-Flash, Hy4, Hy4-Flash, MiMo-V2.6-Flash); the full list is under [Third-party build inputs](#third-party-build-inputs) | Downloaded by pinned version and SHA-256 during the build and unpacked next to the binary in `inferground-kernels/runtime/` (several GB) |
| Pre-generated kernels | Release assets of the matching InferGround release | Triton, TileLang and tvm-ffi outputs generated at pinned upstream commits; downloaded and verified during the build |
| Third-party kernel libraries | FlashInfer's trtllm-gen kernel images (`flashinfer-cubin` 0.7.1 for GLM-5.3, 0.7.2 for MiMo-V2.6-Flash, 0.7.4 for GLM-5.3-Flash, Hy4 and Hy4-Flash), downloaded from FlashInfer's GitHub release; the FlashInfer FMHA libraries and the Hy4 and Hy4-Flash vision libraries, compiled on the build host (rows above) | Fetched at build time by pinned version and verified by SHA-256; see [Third-party build inputs](#third-party-build-inputs) |

## Build from source

1. Install the driver, CUDA 13.0 and NCCL from NVIDIA's packages.
2. Install Rust 1.98.1 with rustup:
   `rustup toolchain install 1.98.1 --profile minimal --component clippy`.
3. Build:
   ```bash
   export IG_NVCC=/usr/local/cuda/bin/nvcc   # only if nvcc is not on PATH
   ./build.sh --model glm53 --hw b200x8
   ```
4. The binary is `target/release/inferground`. Kernel images built alongside it
   are in `target/release/inferground-kernels/`. Keep the two together when you
   copy the binary elsewhere.

**Building outside a git checkout** (release tarball or exported snapshot):
set `INFERGROUND_GIT_SHA` to the full 40-digit commit id the source was taken
from, e.g. `INFERGROUND_GIT_SHA=<commit> ./build.sh --model glm53 --hw b200x8`.
`inferground info --json` then reports it as `git_sha` with
`"git_sha_source": "env"`; inside a checkout the commit comes from git
(`"git"`, with `-dirty` for modified tracked files), and without either it is
`"unknown"` (`"none"`). A value that is not 40 hexadecimal digits fails the
build. For a release tarball, the commit is the one listed on the release
page.

**Checking a build.** The `inferground` binary is not reproducible byte for
byte: nvcc gives every compilation a new module id, so two builds of the same
commit have different SHA-256 sums. Check a binary by `git_sha` and
`kernel_stamp` in `inferground info --json` instead. The files unpacked from the
release assets into `inferground-kernels/` are byte-identical to the assets, and
the libraries compiled on your machine are checked against their pinned
device-code digest during the build.

## Docker

```bash
docker build -t inferground:glm53 --build-arg MODEL=glm53 \
  --build-arg INFERGROUND_GIT_SHA=$(git rev-parse HEAD) .
docker run --gpus all --ipc=host --network=host \
  -v /path/to/GLM-5.3:/models/GLM-5.3:ro \
  -v inferground-cache:/root/.cache/inferground \
  inferground:glm53 serve --model-path /models/GLM-5.3 --host 0.0.0.0 --port 30000
```

Build arguments: `MODEL`, `HW` (default `b200x8`), `INFERGROUND_GIT_SHA`
(required: the build context has no `.git`, so pass the commit you are
building; from a release tarball, the commit listed on the release page),
`CUDA_VERSION`, `NCCL_VERSION`, `RUST_TOOLCHAIN`. Without `INFERGROUND_GIT_SHA`
the build stops; `--build-arg INFERGROUND_ALLOW_UNKNOWN_SHA=1` accepts an
"unknown" commit for a throwaway local image. Change the versions only together with the
dependency matrix above. Mount the cache directory as a volume so prepared
artifacts and the disk KV cache survive container restarts.

apt retries each download and gives up on a stalled connection after 30
seconds. If your network cannot reach `archive.ubuntu.com` and
`security.ubuntu.com`, pass an Ubuntu mirror, for example
`--build-arg UBUNTU_APT_MIRROR=http://azure.archive.ubuntu.com/ubuntu`. Both
image stages then take Ubuntu packages from that mirror; the CUDA package
repository is not changed. Without the argument, the base image's sources are
used as they are.

No GLM-5.3, GLM-5.3-Flash, Hy4 or Hy4-Flash image is published: they hold the libraries the
build compiles from your FlashInfer download (`libfmha.so`, and for Hy4 also
`libhy4_vit.so`, for Hy4-Flash `libhy4f_vit.so`), so build them yourself with
the command above (`--build-arg MODEL=hy4` for Hy4, `--build-arg MODEL=hy4f`
for Hy4-Flash, `--build-arg MODEL=glm53f` for GLM-5.3-Flash). No MiniMax-H3 image is published either: it holds the CuTe
DSL runtime, which must not be redistributed, and a GPL-licensed `ffmpeg`,
both from your build's downloads. Build it with `--build-arg MODEL=mxh3`. For
the same runtime no MiMo-V2.6-Flash image is published; build it with
`--build-arg MODEL=mimo26f`.

## Third-party build inputs

The repository contains no prebuilt binaries. The build downloads three kinds
of inputs, each at a pinned version, checks its SHA-256 and fails on a
mismatch:

1. **Upstream binary artifacts**, from the publisher's official location
   (for example the FlashInfer cubin wheel of GLM-5.3).
2. **Runtime wheels** (torch, tvm-ffi, NCCL, DeepGEMM), from PyPI or the
   publisher's index, unpacked into `inferground-kernels/runtime/`.
3. **Pre-generated kernels**, from the assets of the InferGround release. Each
   archive contains the upstream license texts and a `MANIFEST.json` that
   names the upstream commit, the toolchain versions and the script that
   regenerates it, so you can rebuild them yourself (one exception in 2026.12.7,
   below). A rebuilt kernel is equivalent when its SASS matches function by
   function and the disassembly of its exported functions matches; the files themselves
   differ byte for byte, because nvcc, Triton and DeepGEMM embed temporary
   build paths.

   One DeepSeek-V4-Pro asset holds upstream binaries rather than kernels
   InferGround generated: `dsv4pro-fmha-kernels` carries the trtllm-gen FMHA
   kernel images and the two static libraries of TensorRT-LLM that the
   attention runner links, unchanged, under TensorRT-LLM's Apache-2.0 license
   (see `THIRD_PARTY_NOTICES`, entry 1a). `IG_PRO_FMHA_KERNELS_DIR` points the
   build at another copy of its contents.

   Exception in 2026.12.7: the GLM-5.3 regenerate scripts read source bundles
   that are not published yet, so the GLM-5.3 archives cannot be rebuilt from
   this repository. They were checked with the comparison above against the
   kernels of the validated internal build that produced the published
   numbers. The script paths their `MANIFEST.json` names are not in this
   repository yet; the scripts follow in a later release.

Some inputs are not open source (the CuTe DSL runtime is under the NVIDIA
Software License Agreement; the CUDA 13.2.86 compiler wheels of
DeepSeek-V4.1-Flash and the NVIDIA runtime wheels are under the NVIDIA CUDA
EULA; see `LICENSES/SOURCES.md` for the wheels and their SHA-256). By building InferGround you download them from
NVIDIA and accept their terms.

The third-party inputs a build downloads:

| Input | Version | Models | Downloaded from | License |
|---|---|---|---|---|
| torch | 2.14.1 (CUDA 13); 2.13.0+cu132 for DeepSeek-V4.1-Flash | all except MiniMax-H3 | PyPI; download.pytorch.org for 2.13.0+cu132 | BSD-3-Clause |
| NVIDIA CUDA library wheels (cuda-runtime, cublas, cufft, cufile, curand, cusparse, nvrtc, cupti; nvjitlink except for DeepSeek-V4.1-Flash) | CUDA 13.0 builds; CUDA 13.2 builds for DeepSeek-V4.1-Flash | all; MiniMax-H3 only cublas and nvrtc | PyPI | NVIDIA CUDA Toolkit EULA |
| nvidia-cudnn-cu13 | 9.24; 9.20 for DeepSeek-V4.1-Flash (exact build in `kernels.toml`) | all | PyPI | License Agreement for NVIDIA Software Development Kits |
| nvidia-cusparselt-cu13 | 0.8.1 | all except MiniMax-H3 | PyPI | NVIDIA proprietary license |
| nvidia-nccl-cu13 | 2.30.7; 2.32.3 for DeepSeek-V4.1-Flash | all | PyPI | BSD-3-Clause |
| nvidia-nvshmem-cu13 | 3.4.5 | all except MiniMax-H3 | PyPI | NVIDIA End User License Agreement |
| apache-tvm-ffi | 0.1.11 | GLM-5.3, GLM-5.3-Flash, DeepSeek-V4-Pro, Hy4, Hy4-Flash, MiMo-V2.6-Flash, MiniMax-H3 | PyPI | Apache-2.0 |
| nvidia-cutlass-dsl-libs-cu13 | 4.8.0 | GLM-5.3, GLM-5.3-Flash, Hy4, Hy4-Flash, MiMo-V2.6-Flash, MiniMax-H3 | PyPI | NVIDIA Software License Agreement |
| nvidia-cudnn-frontend (headers, build time only) | 1.33.0 | MiniMax-H3 | PyPI | Apache-2.0 and MIT |
| Pillow (its bundled libjpeg-turbo and libwebp) | 11.3.0 | MiniMax-H3 | PyPI | MIT-CMU; the bundled libraries' own terms are in the wheel |
| imageio-ffmpeg (its static ffmpeg 4.2.2) | 0.5.1 | MiniMax-H3 | PyPI | BSD-2-Clause; the ffmpeg program GPL-3.0-or-later |
| NVIDIA CUDA compiler wheels (nvidia-cuda-nvcc, nvidia-nvvm, nvidia-cuda-crt, nvidia-cuda-cccl) | 13.2.86 | DeepSeek-V4.1-Flash | PyPI | NVIDIA CUDA Toolkit EULA |
| nvidia-cusolver | 12.2 (exact build in `kernels.toml`) | DeepSeek-V4.1-Flash | PyPI | NVIDIA CUDA Toolkit EULA |
| flashinfer-cubin | 0.7.1; 0.7.2 for MiMo-V2.6-Flash; 0.7.4 for GLM-5.3-Flash, Hy4 and Hy4-Flash | GLM-5.3, GLM-5.3-Flash, Hy4, Hy4-Flash, MiMo-V2.6-Flash | FlashInfer's GitHub release | Apache-2.0 |
| flashinfer-python | 0.7.1; 0.7.4 for GLM-5.3-Flash, Hy4 and Hy4-Flash | GLM-5.3, GLM-5.3-Flash, Hy4, Hy4-Flash | PyPI | Apache-2.0; individual files carry their own notices |
| libjpeg-turbo source | 3.1.1 | DeepSeek-V4.1-Flash, Hy4, Hy4-Flash, GLM-5.3-Flash | libjpeg-turbo's GitHub release | IJG License (the parts compiled in) |
| libwebp source | 1.5.0 | DeepSeek-V4.1-Flash, Hy4, Hy4-Flash, GLM-5.3-Flash | Google's download server | BSD-3-Clause with Google's patent grant |
| FA4 generator packages (only with `--fa4 on`) | see `models/dsv41f/b200x8/ds41f-shim/fa4/fa4-wheels.toml` | DeepSeek-V4.1-Flash | PyPI | each its own, listed in that file |
| InferGround prebuilt kernels | the release's assets | all | the InferGround `assets` release | see the release-asset entries of `THIRD_PARTY_NOTICES` |

The exact URL and SHA-256 of each file are in the model's `kernels.toml`; the
license texts and notices are in `THIRD_PARTY_NOTICES` (build-time and runtime dependencies) and
`LICENSES/`.

Each model lists its inputs (name, kind, version, URL, SHA-256,
destination) in `models/<dir>/<model>-serve/kernels.toml`. Downloads are
cached under `~/.cache/inferground/downloads/`. To build without internet
access, copy the files (for example the release assets plus the wheels) into
a directory and run `./build.sh --model <model> --hw <hw> --mirror DIR
--offline`; a missing file fails the build with its name and SHA-256.

## CPU-only checks

Hosts without CUDA can still compile and test the host code:

```bash
IG_NO_CUDA=1 bash scripts/oss/ci-cpu-gates.sh
```

This is what CI runs on every pull request.
