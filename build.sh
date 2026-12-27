#!/usr/bin/env bash
# Build the inferground binary for one model and one hardware profile.
#
#   ./build.sh --model glm53 --hw b200x8
#
# 1. checks the toolchain (fail loud, no silent downgrade);
# 2. fetches and sha-verifies the model's pinned artifacts listed in
#    models/<dir>/<model>-serve/kernels.toml into
#    <target>/<profile>/inferground-kernels/ (shipped next to the binary) and
#    build inputs into <target>/<profile>/inferground-sources/, exporting the
#    variables the model crate's build.rs reads (scripts/build/fetch-artifacts.py);
# 3. builds the model's native libraries that ship next to the binary
#    (dsv41f: the Engram C ABI, see build_engram_abi below), and the
#    libraries a model declares in native-build.toml next to its kernels.toml
#    (compiled on this host, never shipped; scripts/build/native-build.py);
# 4. runs `cargo build -p inferground --features model-<m>,hw-<hw>`;
# 5. prints the binary path.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="" HW="" PROFILE="release" MIRROR="${INFERGROUND_ARTIFACT_MIRROR:-}" OFFLINE=0 FETCH=1 JOBS=""
# --fa4 (DeepSeek-V4.1-Flash on b200x8) has no default: FA4 means downloading and using NVIDIA's
# CuTe DSL under the NVIDIA Software License Agreement, which the user accepts by choosing it, so
# the build stops before anything else unless --fa4 on|off or INFERGROUND_FA4=on|off (for CI) says
# which (fa4_choice_required below).
FA4="" FA4_GIVEN=0

usage() {
  cat <<'USAGE'
usage: ./build.sh --model MODEL --hw HW [options]

  --model MODEL     glm53 | dsv4pro | dsv41f | hy4 | hy4f | mxh3 | mimo26f | glm53f | mock (CPU protocol tests only)
  --hw HW           b200x8
  --profile P       release (default; the only profile for timing) | release-fast | dev
  --mirror DIR      look for artifacts in DIR before the network
                    (also env INFERGROUND_ARTIFACT_MIRROR)
  --offline         never use the network for artifacts
  --no-fetch        skip the artifact step (binary only)
  -j, --jobs N      compile jobs, for cargo and for the native builds of
                    native-build.toml (default: the CPUs, capped at one job per
                    2 GiB of available memory)
  --fa4 on|off      dsv41f on b200x8: required, no default (also env
                    INFERGROUND_FA4=on|off; --fa4 wins). on generates the FA4
                    vision attention library (libd41f_fa4.so) next to the binary
                    with NVIDIA's CuTe DSL, downloaded from PyPI under the NVIDIA
                    Software License Agreement (needs python3.12 and a C++17
                    compiler, about 560 MiB); off keeps the built-in attention
                    (images about 12x slower). Not accepted for other models

The model's kernels.toml decides what is compiled in ([build] table): nothing
else needs to be set, and with --profile release a conflicting value in the
environment is an error. IG_NO_CUDA=1 builds declarations only and links no
device library: the binary is for CPU protocol tests, never the official one
(`inferground info --check` reports what it lacks).
USAGE
}

die() { echo "build.sh: error: $*" >&2; exit 1; }
say() { echo "build.sh: $*" >&2; }

# Where the NVIDIA Software License Agreement of nvidia-cutlass-dsl can be read before choosing.
FA4_LICENSE_TEXT="the LICENSE file of the nvidia-cutlass-dsl wheels (https://pypi.org/project/nvidia-cutlass-dsl/4.8.0/)"

# DeepSeek-V4.1-Flash without --fa4 on|off: say what each choice means and stop, before any
# toolchain check or download.
fa4_choice_required() {
  cat >&2 <<EOF
build.sh: error: building DeepSeek-V4.1-Flash needs an explicit FA4 choice: --fa4 on or --fa4 off
(or INFERGROUND_FA4=on|off in the environment, for CI). Nothing has been downloaded.

  --fa4 on   generates the FA4 vision attention library on this machine. The build downloads
             nvidia-cutlass-dsl and its nvidia-cutlass-dsl-libs-* wheels from PyPI; NVIDIA licenses
             them under the NVIDIA Software License Agreement, not under Apache-2.0. The text is
             $FA4_LICENSE_TEXT.
             Building with --fa4 on means you accept that agreement. The generated
             inferground-kernels/fa4/ and the downloaded inferground-sources/fa4-wheels/ must not be
             redistributed. Needs python3.12 and a C++17 compiler; downloads about 560 MiB.
  --fa4 off  builds without it: the vision tower uses the built-in attention, about 12 times slower
             per image, and mixed image and text throughput is about 0.43 of --fa4 on. Text-only
             requests are not affected.

  ./build.sh --model dsv41f --hw $HW --fa4 on
  ./build.sh --model dsv41f --hw $HW --fa4 off
EOF
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="${2:-}"; shift 2 ;;
    --hw) HW="${2:-}"; shift 2 ;;
    --profile) PROFILE="${2:-}"; shift 2 ;;
    --mirror) MIRROR="${2:-}"; shift 2 ;;
    --offline) OFFLINE=1; shift ;;
    --no-fetch) FETCH=0; shift ;;
    -j|--jobs) JOBS="${2:-}"; shift 2 ;;
    --fa4) FA4="${2:-}"; FA4_GIVEN=1; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "unknown option: $1" ;;
  esac
done

case "$MODEL" in
  glm53) SERVE_DIR="models/glm53/b200x8/glm53-serve" ;;
  dsv4pro) SERVE_DIR="models/dsv4/b200x8/dsv4pro-serve" ;;
  dsv41f) SERVE_DIR="models/dsv41f/b200x8/dsv41f-serve" ;;
  hy4) SERVE_DIR="models/hy4/b200x8/hy4-serve" ;;
  hy4f) SERVE_DIR="models/hy4f/b200x8/hy4f-serve" ;;
  # MiniMax-H3 (video): its binary comes from its own sub-workspace (SUBWS below), not from
  # crates/inferground, because the video service does not run on the language-model backend.
  mxh3) SERVE_DIR="models/mxh3/b200x8/mxh3-serve" ;;
  mock) SERVE_DIR="" ;;
  mimo26f) SERVE_DIR="models/mimo26f/b200x8/mimo26f-serve" ;;
  glm53f) SERVE_DIR="models/glm53f/b200x8/glm53f-serve" ;;
  "") usage >&2; die "--model is required (glm53, dsv4pro, dsv41f, hy4, hy4f, mxh3, mimo26f, glm53f or mock)" ;;
  *) die "unknown model '$MODEL' (valid: glm53, dsv4pro, dsv41f, hy4, hy4f, mxh3, mimo26f, glm53f, mock)" ;;
esac
case "$HW" in
  b200x8) ;;
  "") usage >&2; die "--hw is required (b200x8)" ;;
  *) die "unknown hardware '$HW' (valid: b200x8)" ;;
esac
if [[ "$FA4_GIVEN" == 1 ]]; then
  case "$FA4" in
    on|off) ;;
    *) die "unknown --fa4 value '$FA4' (valid: on, off)" ;;
  esac
  [[ "$MODEL" == dsv41f && "$HW" == b200x8 ]] || die "--fa4 applies to --model dsv41f --hw b200x8 only"
fi
if [[ "$MODEL" == dsv41f && "$HW" == b200x8 ]]; then
  # --fa4 wins over INFERGROUND_FA4; other models ignore the variable (a CI may set it for all).
  if [[ "$FA4_GIVEN" == 0 ]]; then
    FA4="${INFERGROUND_FA4:-}"
    case "$FA4" in
      ""|on|off) ;;
      *) die "unknown INFERGROUND_FA4 value '$FA4' (valid: on, off)" ;;
    esac
  fi
  [[ -n "$FA4" ]] || fa4_choice_required
else
  FA4=off
fi
case "$PROFILE" in
  release|release-fast) PROFILE_DIR="$PROFILE" ;;
  dev) PROFILE_DIR="debug" ;;
  *) die "unknown profile '$PROFILE' (valid: release, release-fast, dev)" ;;
esac
# A model built from its own sub-workspace: the cargo workspace, the package and the features of
# its official binary. It builds into the same target directory, so the binary is
# <target>/<profile>/inferground for every model.
SUBWS="" SUBWS_PKG="" SUBWS_FEATURES=""
if [[ "$MODEL" == mxh3 ]]; then
  SUBWS="models/mxh3/b200x8" SUBWS_PKG="mxh3-serve" SUBWS_FEATURES="serve"
  [[ "$PROFILE" == release-fast ]] && die "--profile release-fast is not defined for mxh3 (valid: release, dev)"
fi

# --- toolchain ---------------------------------------------------------------
version_ge() { [[ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n1)" == "$2" ]]; }

command -v cargo >/dev/null || die "cargo not found; install Rust (https://rustup.rs), 1.87 or newer"
RUSTC_VER="$(rustc --version | awk '{print $2}')"
version_ge "$RUSTC_VER" "1.87.0" || die "rustc $RUSTC_VER is too old; 1.87 or newer is required"
command -v python3 >/dev/null || die "python3 (3.11 or newer) is required for the artifact step"
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' \
  || die "python3 $(python3 -c 'import platform; print(platform.python_version())') is too old; 3.11 or newer is required"

if [[ "$MODEL" != "mock" && -z "${IG_NO_CUDA:-}" ]]; then
  NVCC="$(command -v nvcc || true)"
  for c in "${CUDA_HOME:-}/bin/nvcc" /usr/local/cuda/bin/nvcc; do
    [[ -z "$NVCC" && -x "$c" ]] && NVCC="$c"
  done
  [[ -n "$NVCC" ]] || die "nvcc not found (CUDA 13.0 or newer); set CUDA_HOME or add it to PATH"
  NVCC_VER="$("$NVCC" --version | sed -n 's/.*release \([0-9.]*\).*/\1/p' | head -n1)"
  version_ge "$NVCC_VER" "13.0" || die "CUDA $NVCC_VER found at $NVCC; CUDA 13.0 or newer is required"
  export PATH="$(dirname "$NVCC"):$PATH"
  say "CUDA $NVCC_VER ($NVCC)"
fi

cd "$ROOT"
# Compile jobs: -j, else the CPUs capped by available memory (scripts/build/native-build.py
# --print-jobs, which says how it got the number).
if [[ -z "$JOBS" ]]; then
  JOBS="$(python3 -I scripts/build/native-build.py --print-jobs)" || die "could not work out the compile jobs; pass -j N"
fi
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || die "-j/--jobs needs a positive whole number (got '$JOBS')"
say "compile jobs: $JOBS"
# The commit recorded in the binary (`inferground info`: git_sha and
# git_sha_source): this checkout's HEAD, else INFERGROUND_GIT_SHA (a snapshot or
# release-tarball build; 40 hex digits, checked again by crates/inferground/build.rs).
if [[ "$(git -C "$ROOT" rev-parse --show-toplevel 2>/dev/null)" != "$(cd "$ROOT" && pwd -P)" ]]; then
  if [[ -z "${INFERGROUND_GIT_SHA:-}" ]]; then
    say "warning: not a git checkout and INFERGROUND_GIT_SHA is unset; the binary records git_sha \"unknown\""
  elif [[ ! "$INFERGROUND_GIT_SHA" =~ ^[0-9a-fA-F]{40}$ ]]; then
    die "INFERGROUND_GIT_SHA must be a full 40-digit hexadecimal commit id (got '$INFERGROUND_GIT_SHA')"
  else
    export INFERGROUND_GIT_SHA   # read by crates/inferground and the model engines' build.rs
    say "source commit $INFERGROUND_GIT_SHA (from INFERGROUND_GIT_SHA)"
  fi
fi
TARGET_DIR="$(cargo metadata --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')"
OUT="$TARGET_DIR/$PROFILE_DIR"
mkdir -p "$OUT"

# --- artifacts ---------------------------------------------------------------
# The model's kernels.toml also states how the official binary is built
# ([build] table, see scripts/build/fetch-artifacts.py): fixed switch values,
# switches that stay unset, extra cargo features, and the variables that point
# at an installed artifact. fetch-artifacts merges them into
# <out>/inferground-sources/build.{env,off,features}, which are applied below with
# or without --no-fetch, so `./build.sh` needs no extra environment.
FEATURES="model-$MODEL,hw-$HW"
[[ -n "$SUBWS" ]] && FEATURES="$SUBWS_FEATURES"
MODEL_MANIFEST="${SERVE_DIR:+$(realpath "$ROOT/$SERVE_DIR/kernels.toml" 2>/dev/null)}"
if [[ -n "$MODEL_MANIFEST" && -f "$MODEL_MANIFEST" ]]; then
  # A CPU-only build (IG_NO_CUDA) adds none of them either: they select device
  # code (e.g. a model's engine), which needs the CUDA toolkit and the device
  # libraries such a build does not link (see the switches below).
  while IFS= read -r f; do
    [[ -n "$f" ]] || continue
    if [[ -n "${IG_NO_CUDA:-}" ]]; then
      say "IG_NO_CUDA: not adding build feature $f"
      continue
    fi
    FEATURES="$FEATURES,$f"
  done < <(python3 -I -c 'import sys, tomllib; print("\n".join(tomllib.load(open(sys.argv[1], "rb")).get("build", {}).get("features", [])))' "$MODEL_MANIFEST")
fi
FETCH_ARGS=(--out "$OUT" --hw "$HW")
[[ -n "$MODEL_MANIFEST" && -f "$MODEL_MANIFEST" ]] && FETCH_ARGS+=(--manifest "$MODEL_MANIFEST")
# Other crates linked into this build (e.g. the model's device sampling crate) bring
# their own kernels.toml: every path package of the resolved dependency tree of the
# selected features that has one, except the model crate itself. (`cargo
# metadata` would also list inactive weak optional dependencies.)
while IFS= read -r dir; do
  k="$(realpath "$dir/kernels.toml" 2>/dev/null || true)"
  [[ -n "$k" && -f "$k" && "$k" != "$MODEL_MANIFEST" ]] && FETCH_ARGS+=(--extra-manifest "$k")
done < <([[ -z "$SUBWS" ]] && cargo tree -q -p inferground --features "$FEATURES" -e normal --prefix none 2>/dev/null \
  | sed -n 's/.*(\(\/[^)]*\)).*/\1/p' | sort -u)
# FA4 (--fa4 on): the generator's pinned wheels are build inputs (kind "source", sha256
# checked) of their own manifest; the kernel stamp is the model manifest's alone, so it and
# the prepared cache are the same with FA4 on or off.
FA4_DIR="models/dsv41f/b200x8/ds41f-shim/fa4"
if [[ "$FA4" == on ]]; then
  [[ -f "$ROOT/$FA4_DIR/fa4-wheels.toml" ]] || die "--fa4 on: $FA4_DIR/fa4-wheels.toml not found"
  FETCH_ARGS+=(--extra-manifest "$(realpath "$ROOT/$FA4_DIR/fa4-wheels.toml")")
  # Before the first download: what the user accepted with --fa4 on.
  say "--fa4 on: nvidia-cutlass-dsl is downloaded under the NVIDIA Software License Agreement (not Apache-2.0; text: $FA4_LICENSE_TEXT); inferground-kernels/fa4/ and inferground-sources/fa4-wheels/ must not be redistributed; --fa4 off builds without it"
fi
if [[ "$FETCH" == 1 ]]; then
  [[ -n "$MIRROR" ]] && FETCH_ARGS+=(--mirror "$MIRROR")
  [[ "$OFFLINE" == 1 ]] && FETCH_ARGS+=(--offline)
  # One build is one model: drop a kernel directory left by another manifest.
  NEW_STAMP="$(python3 scripts/build/fetch-artifacts.py "${FETCH_ARGS[@]}" --print-stamp)"
  if [[ -f "$OUT/inferground-kernels/STAMP" && "$(cat "$OUT/inferground-kernels/STAMP")" != "$NEW_STAMP" ]]; then
    say "kernel stamp changed; replacing $OUT/inferground-kernels"
    rm -rf "$OUT/inferground-kernels"
  fi
  python3 scripts/build/fetch-artifacts.py "${FETCH_ARGS[@]}"
else
  # Paths of an earlier install; a dev build may lack them (CPU-only hosts).
  ONLY_ARGS=(--build-env-only)
  [[ "$PROFILE" == dev ]] && ONLY_ARGS+=(--allow-missing)
  python3 scripts/build/fetch-artifacts.py "${FETCH_ARGS[@]}" "${ONLY_ARGS[@]}"
fi

# A value in the caller's environment that differs from the manifest would
# change what is compiled: an error for release profiles, a warning for dev
# (the manifest wins either way).
env_conflict() {
  if [[ "$PROFILE" == dev ]]; then say "warning: $*; using the manifest's value"
  else die "$* (release builds take these from kernels.toml; unset it, or build with --profile dev)"; fi
}
SRC_DIR="$OUT/inferground-sources"
while IFS= read -r key; do
  [[ -n "$key" ]] || continue
  [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || die "bad variable name '$key' in build.off"
  if [[ -n "${!key+set}" ]]; then
    env_conflict "$key is set in the environment ('${!key}') but the official build leaves it unset"
    unset "$key"
  fi
done < "$SRC_DIR/build.off"
while IFS= read -r line; do
  [[ -n "$line" ]] || continue
  key="${line%%=*}" val="${line#*=}"
  [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || die "bad variable name '$key' in build.env"
  if [[ -n "${!key+set}" && "${!key}" != "$val" ]]; then
    env_conflict "$key='${!key}' in the environment, kernels.toml says '$val'"
  fi
  export "$key=$val"
  say "build input $key=$val"
done < "$SRC_DIR/build.env"
# Fixed switch values. A CPU-only build (IG_NO_CUDA) compiles declarations only and
# links no device library, so it leaves the device switches at their defaults: it is
# a protocol-test binary, never the official one.
while IFS= read -r line; do
  [[ -n "$line" ]] || continue
  key="${line%%=*}" val="${line#*=}"
  [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || die "bad variable name '$key' in build.switches"
  if [[ -n "${IG_NO_CUDA:-}" ]]; then
    say "IG_NO_CUDA: not applying build switch $key=$val"
    continue
  fi
  if [[ -n "${!key+set}" && "${!key}" != "$val" ]]; then
    env_conflict "$key='${!key}' in the environment, kernels.toml says '$val'"
  fi
  export "$key=$val"
  say "build switch $key=$val"
done < "$SRC_DIR/build.switches"

# DeepSeek-V4-Pro's CuTe DSL cubins, when kernels.toml has the build generate them instead of
# fetching the prebuilt cute-norm asset ([build] env IG_PRO_CUTE_NORM = "generate", see
# models/dsv4/b200x8/dsv4pro-serve/tools/cute-norm-switch.py): the generator compiles them without a
# GPU from the source wheels fetched above (Python 3.12) and refuses any output but the pinned
# bytes, written to inferground-kernels/dsv4pro/cute-norm.
if [[ "$MODEL" == dsv4pro && "$FETCH" == 1 ]] && grep -qx 'IG_PRO_CUTE_NORM=generate' "$SRC_DIR/build.switches"; then
  command -v python3.12 >/dev/null \
    || die "DeepSeek-V4-Pro generates its CuTe DSL cubins with Python 3.12 (python3.12 not found)"
  python3.12 -I models/dsv4/b200x8/dsv4pro-serve/tools/cute-norm-generate.py \
    --wheels "$SRC_DIR/dsv4pro-cute-dsl" --out "$OUT/inferground-kernels/dsv4pro/cute-norm" \
    || die "generating the DeepSeek-V4-Pro CuTe DSL cubins failed"
fi

# Hy4's norm kernel group, when kernels.toml has the build generate it instead of fetching the
# prebuilt norm asset ([build] env IG_HY4_NORM = "generate", see
# models/hy4/b200x8/hy4-serve/tools/norm-switch.py): the generator compiles the CuTe DSL norm
# kernels without a GPU from the source wheels fetched above (Python 3.12), links them and the
# row-bounded wrapper with the host C compiler, and refuses any output but the pinned bytes,
# written to inferground-kernels/hy4/norm.
if [[ "$MODEL" == hy4 && "$FETCH" == 1 ]] && grep -qx 'IG_HY4_NORM=generate' "$SRC_DIR/build.switches"; then
  command -v python3.12 >/dev/null \
    || die "Hy4 generates its norm kernels with Python 3.12 (python3.12 not found)"
  python3.12 -I models/hy4/b200x8/hy4-serve/tools/norm-generate.py \
    --wheels "$SRC_DIR/hy4-norm-dsl" --out "$OUT/inferground-kernels/hy4/norm" \
    || die "generating the Hy4 norm kernels failed"
fi

# glm53 norm kernels: with [build] env IG_GLM53_NORM = "generate" in glm53's kernels.toml
# (glm53 tools/norm-switch.py), glm53's tools/norm-generate.py builds the glm53 norm group
# (CuTe DSL objects compiled without a GPU, pinned; glm53 adapter) into glm53/norm.
if [[ "$MODEL" == glm53 && "$FETCH" == 1 ]] && grep -qx 'IG_GLM53_NORM=generate' "$SRC_DIR/build.switches"; then
  command -v python3.12 >/dev/null || die "glm53 norm generation needs Python 3.12 (python3.12 not found)"
  python3.12 -I models/glm53/b200x8/glm53-serve/tools/norm-generate.py --wheels "$SRC_DIR/glm53-cute-dsl" \
    --flashinfer "$SRC_DIR/glm53/flashinfer-python" --out "$OUT/inferground-kernels/glm53/norm" \
    || die "generating the glm53 norm kernels failed"
fi # glm53 norm kernels

# glm53f norm kernels: with [build] env IG_GLM53F_NORM = "generate" in glm53f's kernels.toml
# (glm53f tools/norm-switch.py), glm53f's tools/norm-generate.py builds the glm53f norm group
# (CuTe DSL objects compiled without a GPU, pinned; glm53f adapter) into glm53f/norm.
if [[ "$MODEL" == glm53f && "$FETCH" == 1 ]] && grep -qx 'IG_GLM53F_NORM=generate' "$SRC_DIR/build.switches"; then
  command -v python3.12 >/dev/null || die "glm53f norm generation needs Python 3.12 (python3.12 not found)"
  python3.12 -I models/glm53f/b200x8/glm53f-serve/tools/norm-generate.py --wheels "$SRC_DIR/glm53f-cute-dsl" \
    --flashinfer "$SRC_DIR/glm53f/flashinfer-python" --out "$OUT/inferground-kernels/glm53f/norm" \
    || die "generating the glm53f norm kernels failed"
fi # glm53f norm kernels

# --- binary ------------------------------------------------------------------
# Release builds carry no host paths (release and release-fast; dev builds keep
# the real paths for debugging). One prefix map, least specific first, is
# applied to every compiler of the build:
#
#   $HOME                         -> /buildhome  (fallback: local installs such
#                                                 as a libtorch tree)
#   <repo root>                   -> /inferground
#   <target dir>, if outside it   -> /inferground/target
#   <out>/inferground-sources       -> /inferground-sources  (every build.env input)
#   <out>/inferground-kernels       -> /inferground-kernels  (runtime and kernels)
#   $CARGO_HOME                   -> /cargo
#   $RUSTUP_HOME                  -> /rustup
#   INFERGROUND_PREFIX_MAP entries  -> as given ("OLD=NEW;OLD2=NEW2", last)
#
# rustc and GCC both try the maps last-first, so a more specific prefix later
# in the list wins over the one above it. Symlinked paths are mapped in both
# spellings. How each compiler gets the map:
#
#   rustc          --remap-path-prefix through CARGO_ENCODED_RUSTFLAGS, added
#                  to the user's RUSTFLAGS / CARGO_ENCODED_RUSTFLAGS (like
#                  those, it replaces a `build.rustflags` of a cargo config).
#   cc crate       CFLAGS / CXXFLAGS get -ffile-prefix-map=OLD=NEW (appended to
#                  the user's); with .cuda(true) the cc crate passes each one
#                  as -Xcompiler to nvcc. Setting these variables also drops
#                  the cc crate's default warning flags (-Wall -Wextra) unless
#                  a build.rs asks for warnings explicitly.
#   own commands   a build.rs that runs nvcc or a host compiler itself reads
#                  INFERGROUND_NVCC_PREFIX_MAP (nvcc) or INFERGROUND_CC_PREFIX_MAP
#                  (gcc / clang): arguments separated by \x1f, as in
#                  CARGO_ENCODED_RUSTFLAGS. In build.rs:
#
#                    println!("cargo:rerun-if-env-changed=INFERGROUND_NVCC_PREFIX_MAP");
#                    let map = std::env::var("INFERGROUND_NVCC_PREFIX_MAP").unwrap_or_default();
#                    cmd.args(map.split('\x1f').filter(|a| !a.is_empty()));
#
# Measured with nvcc 13.0 (sm_100a): the map covers __FILE__ in host code and
# in device code (e.g. printf), but NOT the file name of a device-side
# assert(), which keeps the path as passed on the command line. For those,
# compile with relative paths (run nvcc with current_dir at the crate or
# source root and pass the .cu file and -I directories relative to it), or
# accept the hits. Do not build release objects with -lineinfo or -G: line
# info embeds the source paths in the fatbin. None of this changes the SASS.
if [[ "$PROFILE" != dev ]]; then
  MAP_OLD=() MAP_NEW=()
  add_map() {
    local old="${1%/}" new="$2" real
    [[ "$old" == /?* ]] || return 0
    MAP_OLD+=("$old") MAP_NEW+=("$new")
    real="$(realpath -m "$old" 2>/dev/null || true)"
    if [[ -n "$real" && "$real" != "$old" ]]; then MAP_OLD+=("$real") MAP_NEW+=("$new"); fi
  }
  [[ -n "${HOME:-}" && "${HOME%/}" != "" ]] && add_map "$HOME" /buildhome
  add_map "$ROOT" /inferground
  [[ "$TARGET_DIR" == "$ROOT"/* ]] || add_map "$TARGET_DIR" /inferground/target
  add_map "$OUT/inferground-sources" /inferground-sources
  add_map "$OUT/inferground-kernels" /inferground-kernels
  add_map "${CARGO_HOME:-$HOME/.cargo}" /cargo
  add_map "${RUSTUP_HOME:-$HOME/.rustup}" /rustup
  if [[ -n "${INFERGROUND_PREFIX_MAP:-}" ]]; then
    IFS=';' read -ra EXTRA <<<"$INFERGROUND_PREFIX_MAP"
    for e in "${EXTRA[@]}"; do
      [[ "$e" == *=* ]] || die "INFERGROUND_PREFIX_MAP entry '$e' is not OLD=NEW"
      add_map "${e%%=*}" "${e#*=}"
    done
  fi

  SEP=$'\x1f'
  RUST_FLAGS="${CARGO_ENCODED_RUSTFLAGS:-}"
  if [[ -z "$RUST_FLAGS" && -n "${RUSTFLAGS:-}" ]]; then
    read -ra WORDS <<<"$RUSTFLAGS"
    RUST_FLAGS="$(IFS="$SEP"; echo "${WORDS[*]}")"
  fi
  C_FLAGS=() NVCC_FLAGS=()
  for i in "${!MAP_OLD[@]}"; do
    pair="${MAP_OLD[$i]}=${MAP_NEW[$i]}"
    RUST_FLAGS="${RUST_FLAGS:+$RUST_FLAGS$SEP}--remap-path-prefix=$pair"
    C_FLAGS+=("-ffile-prefix-map=$pair")
    NVCC_FLAGS+=("-Xcompiler=-ffile-prefix-map=$pair")
    say "path map: $pair"
  done
  export CARGO_ENCODED_RUSTFLAGS="$RUST_FLAGS"
  unset RUSTFLAGS
  export INFERGROUND_CC_PREFIX_MAP="$(IFS="$SEP"; echo "${C_FLAGS[*]}")"
  export INFERGROUND_NVCC_PREFIX_MAP="$(IFS="$SEP"; echo "${NVCC_FLAGS[*]}")"
  # CFLAGS / CXXFLAGS are split on whitespace: a path with spaces cannot be
  # mapped there (rustc and the INFERGROUND_* variables still map it).
  C_ENV=""
  for f in "${C_FLAGS[@]}"; do
    if [[ "$f" =~ [[:space:]] ]]; then say "warning: not mapped in CFLAGS/CXXFLAGS (whitespace): $f"; continue; fi
    C_ENV="${C_ENV:+$C_ENV }$f"
  done
  export CFLAGS="${CFLAGS:+$CFLAGS }$C_ENV"
  export CXXFLAGS="${CXXFLAGS:+$CXXFLAGS }$C_ENV"
fi

# --- native libraries ----------------------------------------------------------
# DSV4.1-Flash loads libd41f_engram_r11.so (DS41F_R10_NATIVE_ENGRAM_ABI) from
# inferground-kernels/dsv41f-deps/engram/. models/dsv41f/b200x8/ds41f-engram-abi/build.sh
# builds it from the pinned libtorch and NCCL wheels of kernels.toml, the CUDA
# toolkit above and the Python 3.12 headers; the library links libpython3.12,
# so serving hosts need it too. Objects stay in <out>/inferground-build/ (never
# shipped). The compilers run through wrappers that add the path maps above.
# Rebuilt only when an input changes (sources, vendor trees, wheels, compilers).

# compiler_wrapper OUT VAR REAL: OUT runs REAL with the arguments in $VAR
# (separated by \x1f, read when OUT runs) before its own.
compiler_wrapper() {
  {
    echo '#!/usr/bin/env bash'
    echo "IFS=\$'\\x1f' read -ra m <<<\"\${$2:-}\""
    printf 'exec %q "${m[@]}" "$@"\n' "$3"
  } > "$1"
  chmod +x "$1"
}
# The CUDA toolkit the pinned wheels make, merged into one CUDA home at $1 as
# the DSV4.1-Flash runtime assembles it for DeepGEMM (dsv41f-serve
# jit_prepare::TOOLKIT_WHEELS), plus what the Engram C ABI build needs on top:
# the cuBLAS and cuSPARSE headers of their runtime wheels, the cuSOLVER
# headers of a build input (DS41F_CUSOLVER_INCLUDE; the torch headers include
# all three), the cuRAND headers of its runtime wheel (curand_kernel.h, for the
# sampling kernels and a TileLang export), lib64/libcudart.so, and a libcuda.so to link against (a CUDA
# toolkit's stub, else the installed driver's). Returns 1, assembling nothing,
# when a piece is missing; reassembled when an input changes.
assemble_wheel_toolkit() {
  local out="$1" runtime="$OUT/inferground-kernels/runtime" w stamp stub="" c
  local tools=(nvidia-cuda-nvcc nvidia-nvvm nvidia-cuda-crt nvidia-cuda-cccl nvidia-cuda-runtime)
  local headers=(nvidia-cublas nvidia-cusparse nvidia-curand)
  [[ -n "${DS41F_CUSOLVER_INCLUDE:-}" && -f "$DS41F_CUSOLVER_INCLUDE/cusolverDn.h" ]] || return 1
  for w in "${tools[@]}" "${headers[@]}"; do
    [[ -d "$runtime/$w/nvidia/cu13" && -f "$runtime/$w/.inferground-artifact.json" ]] || return 1
  done
  for c in "${CUDA_HOME:-}/lib64/stubs/libcuda.so" /usr/local/cuda-13.2/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so \
           "$(ldconfig -p 2>/dev/null | awk '/libcuda\.so\.1 .*x86-64/ {print $NF; exit}')"; do
    [[ -n "$c" && -f "$c" ]] && { stub="$(realpath "$c")"; break; }
  done
  [[ -n "$stub" ]] || return 1
  stamp="$({ for w in "${tools[@]}" "${headers[@]}"; do cat "$runtime/$w/.inferground-artifact.json"; done
             python3 scripts/build/fetch-artifacts.py --tree-digest "$DS41F_CUSOLVER_INCLUDE"; echo "$stub"; } | sha256sum | cut -d' ' -f1)"
  [[ -x "$out/bin/nvcc" && "$(cat "$out/.assembled" 2>/dev/null)" == "$stamp" ]] && return 0
  rm -rf "$out" "$out.tmp"
  mkdir -p "$out.tmp/lib64/stubs" "$out.tmp/include"
  for w in "${tools[@]}"; do
    cp -a "$runtime/$w/nvidia/cu13/." "$out.tmp/"
  done
  for w in "${headers[@]}"; do
    cp -a "$runtime/$w/nvidia/cu13/include/." "$out.tmp/include/"
  done
  cp -a "$DS41F_CUSOLVER_INCLUDE/." "$out.tmp/include/"
  find "$out.tmp/bin" "$out.tmp/nvvm/bin" -maxdepth 1 -type f -exec chmod 755 {} +
  ln -s ../lib/libcudart.so.13 "$out.tmp/lib64/libcudart.so"
  ln -s "$stub" "$out.tmp/lib64/stubs/libcuda.so"
  echo "$stamp" > "$out.tmp/.assembled"
  mv "$out.tmp" "$out"
}
# The DSV4.1-Flash toolchain, shared by the Engram C ABI and the cargo build
# (its device code, the vendor kernels and the sampling crate are compiled by
# the same compiler as the official binary): sets V41F_CUDA and V41F_PY_INC.
#
# nvcc 13.2.86: the compiler of the adopted R11 library and of the pinned
# wheels the runtime's DeepGEMM JIT uses. DS41F_CUDA_HOME when set, else the
# toolkit the pinned wheels make (assemble_wheel_toolkit), else a full CUDA
# 13.2.86 toolkit (CUDA_HOME, /usr/local/cuda-13.2, /usr/local/cuda). The
# chosen home must have the layout check_v41f_cuda lists. Python 3.12 headers
# are needed by both (torch's headers include Python.h); libpython3.12 only by
# the Engram C ABI.
V41F_WANT="V13.2.86"
is_cuda_1322() { [[ -n "$1" && -x "$1/bin/nvcc" ]] && "$1/bin/nvcc" --version 2>/dev/null | grep -q "$V41F_WANT"; }
check_v41f_cuda() {
  local home="$1" f missing=()
  for f in bin/nvcc nvvm/bin/cicc include/cuda_runtime.h include/cccl include/cublas_v2.h \
           include/cusparse.h include/cusolverDn.h include/curand_kernel.h lib64/libcudart.so lib64/stubs/libcuda.so; do
    [[ -e "$home/$f" ]] || missing+=("$f")
  done
  [[ ${#missing[@]} -eq 0 ]] || die "CUDA home $home lacks ${missing[*]} (the DSV4.1-Flash build needs a complete CUDA 13.2.86 toolkit)"
}
resolve_v41f_toolchain() {
  local c py=""
  V41F_CUDA=""
  if [[ -n "${DS41F_CUDA_HOME:-}" ]]; then
    is_cuda_1322 "$DS41F_CUDA_HOME" || die "DS41F_CUDA_HOME=$DS41F_CUDA_HOME: no nvcc $V41F_WANT there (DSV4.1-Flash needs CUDA 13.2.86)"
    V41F_CUDA="$(cd "$DS41F_CUDA_HOME" && pwd)"
  elif assemble_wheel_toolkit "$OUT/inferground-build/dsv41f-cuda" && is_cuda_1322 "$OUT/inferground-build/dsv41f-cuda"; then
    V41F_CUDA="$OUT/inferground-build/dsv41f-cuda"
  else
    for c in "${CUDA_HOME:-}" /usr/local/cuda-13.2 /usr/local/cuda; do
      is_cuda_1322 "$c" && { V41F_CUDA="$(cd "$c" && pwd)"; break; }
    done
  fi
  [[ -n "$V41F_CUDA" ]] || die "DSV4.1-Flash needs CUDA 13.2.86 (nvcc $V41F_WANT): the pinned toolkit wheels with DS41F_CUSOLVER_INCLUDE (kernels.toml), DS41F_CUDA_HOME, or a toolkit at CUDA_HOME, /usr/local/cuda-13.2 or /usr/local/cuda"
  check_v41f_cuda "$V41F_CUDA"
  say "DSV4.1-Flash toolkit: $V41F_CUDA (nvcc $V41F_WANT)"
  for c in python3.12 python3; do
    if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)'; then py="$c"; break; fi
  done
  [[ -n "$py" ]] || die "DSV4.1-Flash needs the Python 3.12 headers (python3.12 not found); install python3.12-dev"
  V41F_PY="$py"
  V41F_PY_INC="$("$py" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"
  [[ -f "$V41F_PY_INC/Python.h" ]] || die "Python 3.12 headers not found ($V41F_PY_INC/Python.h); install python3.12-dev"
}
build_engram_abi() {
  local abi="$ROOT/models/dsv41f/b200x8/ds41f-engram-abi" kernels="$OUT/inferground-kernels"
  local dest="$kernels/dsv41f-deps/engram" work="$OUT/inferground-build/dsv41f-engram"
  local torch="$kernels/runtime/torch/torch" nccl="$kernels/runtime/nccl/nvidia/nccl"
  [[ -x "$abi/build.sh" ]] || die "$abi/build.sh is missing (DSV4.1-Flash Engram C ABI sources)"
  local cuda="$V41F_CUDA" nvcc="$V41F_CUDA/bin/nvcc" py="$V41F_PY" py_inc="$V41F_PY_INC" py_lib
  py_lib="$("$py" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR") or "")')"
  [[ -n "$py_lib" && -e "$py_lib/libpython3.12.so" ]] \
    || die "libpython3.12.so not found in '$py_lib'; install python3.12-dev (the library links libpython3.12)"
  local cxx="${CXX:-g++}"
  command -v "$cxx" >/dev/null || die "C++ compiler '$cxx' not found (set CXX)"

  local trees=("$abi" "$ROOT/models/dsv41f/b200x8/vendor/DeepEP" "$ROOT/models/dsv41f/b200x8/vendor/DeepJIT-deepep") d key
  for d in "${trees[@]}"; do
    [[ -d "$d" ]] || die "$d is missing (an input of the Engram C ABI)"
  done
  for d in "$torch" "$nccl"; do
    [[ -d "$d" ]] || die "$d is missing: the torch and nccl wheels of kernels.toml come first"
  done
  key="$({
    for d in "${trees[@]}"; do
      echo "${d#"$ROOT"/} $(python3 scripts/build/fetch-artifacts.py --tree-digest "$d")"
    done
    cat "$kernels/runtime/torch/.inferground-artifact.json" "$kernels/runtime/nccl/.inferground-artifact.json"
    "$nvcc" --version; echo "$cuda"; cat "$cuda/.assembled" 2>/dev/null; "$cxx" --version; echo "$py_inc $py_lib"
    echo "${INFERGROUND_CC_PREFIX_MAP:-}"; echo "${INFERGROUND_NVCC_PREFIX_MAP:-}"
  } | sha256sum | cut -d' ' -f1)"
  if [[ -f "$dest/libd41f_engram_r11.so" && "$(cat "$work/KEY" 2>/dev/null)" == "$key" ]]; then
    say "Engram C ABI up to date ($dest/libd41f_engram_r11.so)"
    return
  fi
  rm -rf "$work"
  mkdir -p "$work/bin" "$dest"
  # Wrappers: the library's build script takes CXX / NVCC, not compiler flags.
  compiler_wrapper "$work/bin/cxx" INFERGROUND_CC_PREFIX_MAP "$(command -v "$cxx")"
  compiler_wrapper "$work/bin/nvcc" INFERGROUND_NVCC_PREFIX_MAP "$nvcc"
  # libcuda: the toolkit's link stub where there is one (build hosts without a driver).
  local libs="$py_lib"
  [[ -d "$cuda/lib64/stubs" ]] && libs="$libs:$cuda/lib64/stubs"
  say "building the Engram C ABI ($abi/build.sh)"
  DS41F_TORCH_DIR="$torch" DS41F_NCCL_DIR="$nccl" DS41F_CUDA_HOME="$cuda" DS41F_PY_INCLUDE="$py_inc" \
    CXX="$work/bin/cxx" NVCC="$work/bin/nvcc" LIBRARY_PATH="$libs${LIBRARY_PATH:+:$LIBRARY_PATH}" \
    "$abi/build.sh" "$work/obj" >&2 || die "the Engram C ABI build failed"
  cp "$work/obj/libd41f_engram_r11.so" "$dest/libd41f_engram_r11.so.part"
  mv "$dest/libd41f_engram_r11.so.part" "$dest/libd41f_engram_r11.so"
  echo "$key" > "$work/KEY"
  say "Engram C ABI -> $dest/libd41f_engram_r11.so"
}
if [[ "$MODEL" == dsv41f && -z "${IG_NO_CUDA:-}" ]]; then
  resolve_v41f_toolchain
  [[ "$FETCH" == 1 ]] && build_engram_abi
  # The cargo build compiles with the same toolkit (DS41F_CUDA_HOME for the
  # model crates, IG_NVCC for the shared CUDA crates, nvcc first on PATH).
  export DS41F_CUDA_HOME="$V41F_CUDA" IG_NVCC="$V41F_CUDA/bin/nvcc" DS41F_PY_INCLUDE="$V41F_PY_INC"
  export PATH="$V41F_CUDA/bin:$PATH"
  say "build toolchain DS41F_CUDA_HOME=$DS41F_CUDA_HOME IG_NVCC=$IG_NVCC DS41F_PY_INCLUDE=$DS41F_PY_INCLUDE"
fi

# FA4 (--fa4 on): generate libd41f_fa4.so from the wheels fetched above into
# inferground-kernels/fa4/, where serve finds it (the binary does not link it: it is the same
# with FA4 on or off). The generator checks the cu13 flavour and the pinned fatbin hashes and
# fails on any difference. Its venv and objects stay outside <out>. A CPU-only build
# (IG_NO_CUDA) is a protocol-test binary and skips it, as it skips the Engram C ABI.
if [[ "$FA4" == off && "$FETCH" == 1 && -d "$OUT/inferground-kernels/fa4" ]]; then
  # A library left by an earlier --fa4 on build would still be picked up by serve.
  say "--fa4 off: removing $OUT/inferground-kernels/fa4"
  rm -rf "$OUT/inferground-kernels/fa4"
fi
if [[ "$FA4" == on && "$FETCH" == 1 ]]; then
  if [[ -n "${IG_NO_CUDA:-}" ]]; then
    say "IG_NO_CUDA: not generating the FA4 library"
  else
    command -v python3.12 >/dev/null \
      || die "--fa4 on needs python3.12 (or build with --fa4 off: the built-in vision attention, much slower)"
    FA4_WORK="$TARGET_DIR/inferground-fa4-build/$PROFILE_DIR"
    say "generating the FA4 library ($FA4_DIR/build-fa4.sh)"
    "$FA4_DIR/build-fa4.sh" "$FA4_WORK" --wheelhouse "$OUT/inferground-sources/fa4-wheels" \
      --install "$OUT/inferground-kernels" >&2 \
      || die "generating the FA4 library failed; --fa4 off builds with the built-in vision attention (much slower)"
    say "FA4 library -> $OUT/inferground-kernels/fa4/libd41f_fa4.so"
  fi
fi

# --- model-declared native builds ----------------------------------------------
# Libraries that may not be redistributed in binary form, compiled here from
# pinned inputs of kernels.toml with the nvcc release the model pins, their
# device code checked against the hashes the model pins
# (scripts/build/native-build.py, scripts/build/device-sections.py). They go
# into inferground-kernels/ next to this build's binary only.
NATIVE_MANIFEST="${SERVE_DIR:+$ROOT/$SERVE_DIR/native-build.toml}"
if [[ -n "$NATIVE_MANIFEST" && -f "$NATIVE_MANIFEST" ]]; then
  if [[ -n "${IG_NO_CUDA:-}" ]]; then
    say "IG_NO_CUDA: not running the native builds of $SERVE_DIR/native-build.toml"
  elif [[ "$FETCH" != 1 ]]; then
    say "--no-fetch: not running the native builds of $SERVE_DIR/native-build.toml (earlier outputs kept)"
  else
    [[ -n "$MODEL_MANIFEST" && -f "$MODEL_MANIFEST" ]] || die "$SERVE_DIR/native-build.toml needs the model's kernels.toml (its inputs)"
    python3 -I scripts/build/native-build.py --model "$MODEL" --manifest "$NATIVE_MANIFEST" \
      --kernels-manifest "$MODEL_MANIFEST" --out "$OUT" --jobs "$JOBS"
  fi
fi

CARGO_ARGS=(build --profile "$PROFILE" -p inferground --features "$FEATURES" -j "$JOBS")
if [[ -n "$SUBWS" ]]; then
  # The features stay on with IG_NO_CUDA: the kernel crate then compiles declarations
  # only, so a CPU-only build still checks the whole service and runs info and
  # serve --print-config.
  export CARGO_TARGET_DIR="$TARGET_DIR"
  CARGO_ARGS=(build --manifest-path "$ROOT/$SUBWS/Cargo.toml" --profile "$PROFILE" -p "$SUBWS_PKG" -j "$JOBS")
  [[ -n "$FEATURES" ]] && CARGO_ARGS+=(--features "$FEATURES")
fi
say "cargo ${CARGO_ARGS[*]}"
cargo "${CARGO_ARGS[@]}"

say "built $OUT/inferground (model $MODEL, hardware $HW, profile $PROFILE)"
echo "$OUT/inferground"
