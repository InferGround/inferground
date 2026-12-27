# syntax=docker/dockerfile:1.7
#
# InferGround build and runtime image for one model x hardware pair.
#
#   docker build -t inferground:glm53 --build-arg MODEL=glm53 \
#     --build-arg INFERGROUND_GIT_SHA=$(git rev-parse HEAD) .
#   docker run --gpus all --ipc=host --network=host \
#     -v /path/to/GLM-5.3:/models/GLM-5.3:ro -v inferground-cache:/root/.cache/inferground \
#     inferground:glm53 serve --model-path /models/GLM-5.3 --host 0.0.0.0 --port 30000
#
# Versions are pinned to the validated host; see the dependency matrix in
# docs/en/build.md. Change them only together with that table.

ARG CUDA_VERSION=13.0.3
ARG UBUNTU_VERSION=24.04
# Optional Ubuntu package mirror (for example http://azure.archive.ubuntu.com/ubuntu) for a
# network that cannot reach archive.ubuntu.com and security.ubuntu.com. Unset by default: the
# base image's sources are used as they are.
ARG UBUNTU_APT_MIRROR=

FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS build

ARG RUST_TOOLCHAIN=1.98.1
# System NCCL headers for the build only; the runtime NCCL comes from the
# per-model wheel.
ARG NCCL_VERSION=2.31.2-1+cuda13.3
# One model and one hardware profile per image (selected at compile time).
ARG MODEL=glm53
ARG HW=b200x8
# Source commit recorded in the binary (`inferground info`): the build context
# has no .git, so it must be passed in. Required; INFERGROUND_ALLOW_UNKNOWN_SHA=1
# accepts "unknown" for a throwaway local image.
ARG INFERGROUND_GIT_SHA=
ARG INFERGROUND_ALLOW_UNKNOWN_SHA=0

ENV DEBIAN_FRONTEND=noninteractive
# apt retries each download and times out instead of hanging; with UBUNTU_APT_MIRROR set, the
# Ubuntu archive and security addresses point at that mirror (the CUDA repository is unchanged).
ARG UBUNTU_APT_MIRROR
RUN printf 'Acquire::Retries "5";\nAcquire::http::Timeout "30";\nAcquire::https::Timeout "30";\n' \
      > /etc/apt/apt.conf.d/80-inferground-retries \
 && if [ -n "${UBUNTU_APT_MIRROR}" ]; then \
      m="${UBUNTU_APT_MIRROR%/}"; n=0; \
      for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do \
        [ -f "$f" ] && grep -Eq 'https?://(archive|security)\.ubuntu\.com/ubuntu' "$f" || continue; \
        sed -i -E "s#https?://(archive|security)\.ubuntu\.com/ubuntu/?#$m/#g" "$f"; n=$((n + 1)); \
      done; \
      [ "$n" -gt 0 ] || { echo "UBUNTU_APT_MIRROR: no Ubuntu archive address found in the apt sources" >&2; exit 1; }; \
      echo "apt: Ubuntu archive and security from $m ($n file(s))"; \
    fi
# The CUDA devel base image holds libnccl2 and libnccl-dev at its own version; release the hold so
# apt can move them to the pinned NCCL_VERSION (apt refuses to change held packages otherwise).
# libdw-dev: the elfutils headers that DeepSeek-V4.1-Flash's vendored DeepJIT includes (it loads
# libdw itself at run time, only for stack traces, so the runtime stage does not need it).
RUN apt-mark unhold libnccl2 libnccl-dev \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential ca-certificates curl git pkg-config python3 python3.12-dev \
      libnccl2=${NCCL_VERSION} libnccl-dev=${NCCL_VERSION} \
      libdw-dev \
 && rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain ${RUST_TOOLCHAIN}
ENV PATH=/root/.cargo/bin:${PATH} \
    CUDA_HOME=/usr/local/cuda \
    IG_NVCC=/usr/local/cuda/bin/nvcc
# IG_CUDA_ARCH is left unset: every model's kernels.toml lists it under [build] off, and a
# release build stops when it is set (the official build uses each model's default).

WORKDIR /src
COPY . .
# build.sh checks the toolchain, downloads the pinned third-party inputs
# (runtime wheels, upstream kernel images, release assets) with SHA-256
# checks, then runs the release cargo build. The download cache persists
# across image builds through the cache mount.
# The image has no FA4. A DeepSeek-V4.1-Flash build needs an explicit --fa4 on or --fa4 off
# (--fa4 on downloads NVIDIA's CuTe DSL under the NVIDIA Software License Agreement and is the
# user's acceptance of it); the image is built with --fa4 off, so nothing of FA4 is downloaded,
# generated or installed, and the vision tower uses the built-in attention. To use FA4, build on
# your own machine with ./build.sh --model dsv41f --hw b200x8 --fa4 on. inferground-kernels/fa4/
# is still removed below, in case a later default puts anything there.
# A GLM-5.3 image keeps the FMHA library build.sh compiles from the user's FlashInfer download
# (libfmha.so), a Hy4 image the two it compiles from it (libfmha.so and libhy4_vit.so), and a
# Hy4-Flash image its two (libfmha.so and libhy4f_vit.so): such an image is for the machine that
# built it, and InferGround does not publish it.
# The binary and inferground-kernels/ are built at their final path: some
# kernel directories (GLM-5.3) are tied to the absolute location they were
# generated in, so the runtime stage copies them to the very same path.
# The target directory is created fresh inside this build and is not a cache
# mount: a target shared with another tree reuses build-script binaries, which
# carry that tree's paths. Keep it that way (only the cargo registry and the
# download cache are mounted).
# The last step runs `inferground info` as a check. A build container has no NVIDIA driver, and
# the binary links libcuda.so.1, so it runs against the CUDA toolkit's stub library (in a
# temporary directory, named libcuda.so.1); info needs no GPU.
ENV CARGO_TARGET_DIR=/opt/inferground
RUN if [ -z "${INFERGROUND_GIT_SHA}" ] && [ "${INFERGROUND_ALLOW_UNKNOWN_SHA}" != 1 ]; then \
      echo "error: pass --build-arg INFERGROUND_GIT_SHA=\$(git rev-parse HEAD) (the build context has no .git);" \
           "use --build-arg INFERGROUND_ALLOW_UNKNOWN_SHA=1 only for a throwaway local image" >&2; \
      exit 1; \
    fi
RUN --mount=type=cache,target=/root/.cargo/registry \
    --mount=type=cache,target=/root/.cache/inferground \
    FA4_ARG="" \
 && if [ "${MODEL}" = dsv41f ] && [ "${HW}" = b200x8 ]; then FA4_ARG="--fa4 off"; fi \
 && INFERGROUND_GIT_SHA=${INFERGROUND_GIT_SHA} ./build.sh --model ${MODEL} --hw ${HW} ${FA4_ARG} > /tmp/build.sh.out \
 && BIN="$(tail -n 1 /tmp/build.sh.out)" && rm -f /tmp/build.sh.out \
 && test "$BIN" = /opt/inferground/release/inferground \
 && rm -rf /opt/inferground/release/build /opt/inferground/release/deps /opt/inferground/release/incremental \
      /opt/inferground/release/.fingerprint /opt/inferground/release/examples /opt/inferground/debug \
      /opt/inferground/release/inferground-sources /opt/inferground/release/inferground-build \
      /opt/inferground/release/inferground-kernels/fa4 \
 && stub="$(mktemp -d)" && ln -s /usr/local/cuda/lib64/stubs/libcuda.so "$stub/libcuda.so.1" \
 && LD_LIBRARY_PATH="$stub" "$BIN" info && rm -rf "$stub"

FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION} AS runtime
ARG MODEL=glm53

# No system NCCL at run time: every model build loads its own pinned NCCL
# (nvidia-nccl-cu13 wheel) from inferground-kernels/runtime/.
ENV DEBIAN_FRONTEND=noninteractive
# libpython3.12 (GLM-5.3, DeepSeek-V4.1-Flash and Hy4: prebuilt kernel libraries
# reference Python C-API symbols; the interpreter is never initialized) and
# libgomp (GLM-5.3: torch runtime). The image codecs are built from pinned
# source and linked statically; NVSHMEM and NCCL come with the runtime wheels.
# MiniMax-H3 needs ffprobe and ffmpeg 6.x on PATH (Ubuntu 24.04 ships 6.1.1) to probe
# and decode reference videos and audio as SGLang does; its MP4 encoder is the pinned
# ffmpeg 4.2.2 under inferground-kernels/runtime/.
# DeepSeek-V4.1-Flash also needs g++ at run time: DeepGEMM compiles kernels
# while artifacts are prepared and at server start, with the pinned CUDA
# 13.2.86 compiler: the build downloads its wheels into
# inferground-kernels/runtime/ and prepare assembles the toolkit under the cache
# directory (nvcc drives the host compiler).
# apt retries each download and times out instead of hanging; with UBUNTU_APT_MIRROR set, the
# Ubuntu archive and security addresses point at that mirror (the CUDA repository is unchanged).
ARG UBUNTU_APT_MIRROR
RUN printf 'Acquire::Retries "5";\nAcquire::http::Timeout "30";\nAcquire::https::Timeout "30";\n' \
      > /etc/apt/apt.conf.d/80-inferground-retries \
 && if [ -n "${UBUNTU_APT_MIRROR}" ]; then \
      m="${UBUNTU_APT_MIRROR%/}"; n=0; \
      for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do \
        [ -f "$f" ] && grep -Eq 'https?://(archive|security)\.ubuntu\.com/ubuntu' "$f" || continue; \
        sed -i -E "s#https?://(archive|security)\.ubuntu\.com/ubuntu/?#$m/#g" "$f"; n=$((n + 1)); \
      done; \
      [ "$n" -gt 0 ] || { echo "UBUNTU_APT_MIRROR: no Ubuntu archive address found in the apt sources" >&2; exit 1; }; \
      echo "apt: Ubuntu archive and security from $m ($n file(s))"; \
    fi
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates \
      libpython3.12t64 libgomp1 \
 && if [ "${MODEL}" = dsv41f ]; then apt-get install -y --no-install-recommends g++; fi \
 && if [ "${MODEL}" = mxh3 ]; then apt-get install -y --no-install-recommends ffmpeg; fi \
 && rm -rf /var/lib/apt/lists/*

COPY --from=build /opt/inferground/release/ /opt/inferground/release/
# License texts of InferGround and of the third-party code in the binary and
# in inferground-kernels/ (THIRD_PARTY_NOTICES says which text covers what).
COPY --from=build /src/LICENSE /src/NOTICE /src/THIRD_PARTY_NOTICES /usr/share/doc/inferground/
COPY --from=build /src/LICENSES/ /usr/share/doc/inferground/LICENSES/
ENV PATH=/opt/inferground/release:${PATH}
EXPOSE 30000
ENTRYPOINT ["inferground"]
CMD ["serve", "--help"]
