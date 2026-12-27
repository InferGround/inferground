#!/usr/bin/env bash
# scripts/oss/ci-cpu-gates.sh -- CPU-only release gates (no GPU, no nvcc).
#
# Usage:
#   scripts/oss/ci-cpu-gates.sh [--root DIR] [--only LEG[,LEG...]] [--no-run]
#                               [--allow-missing]
#
# Legs (default: all, in this order):
#   tools      self-tests of the snapshot exporter, the scan gate, the
#              third-party fetcher, the build artifact fetcher, the
#              binary check (scripts/build/check-binary.py), the native
#              build and the target-owner guard below
#   buildenv   every variable a build script of a model's binary reads is
#              declared by its kernels.toml (scripts/build/check-build-env.py;
#              models without a [build] table are reported as SKIP)
#   scan       scan gate on the tree (public rules only)
#   licenses   every Rust dependency license is allowed, and
#              LICENSES/CARGO-DEPENDENCIES.md matches the lock files; every
#              release-asset URL in models/*/b200x8/*/kernels.toml follows the
#              naming rule of scripts/oss/release-assets.py. The table
#              describes the public snapshot only, so in the internal tree
#              (where scripts/oss/snapshot.py exists) the leg exports the
#              committed HEAD without scanning into a temporary directory
#              .ci-licenses.* at the root and checks the table there;
#              uncommitted changes are not seen and are reported as a NOTE
#   english    scripts/check-code-english.sh --strict on the internal tree; on a
#              public tree (no scripts/oss/snapshot.py) --all: every file English,
#              with the exceptions of scripts/oss/english-exceptions.toml
#   isolation  scripts/model-isolation-check.sh --strict
#   devicefree the shared crates hold no device code: no CUDA source, no nvcc
#              in a build.rs, no architecture setting
#              (scripts/oss/check-crates-device-free.py); device code lives in
#              each model's hardware layer, models/<model>/<hw>/
#   root       IG_NO_CUDA=1 `cargo check`, `cargo clippy`, `cargo test` of the
#              root workspace's default members (everything but crates/inferground)
#   mock       the inferground binary with the CPU mock backend (model-mock),
#              the backend and server tests, `./build.sh --model mock
#              --profile dev --no-fetch`, and the feature-axis negative cases
#   glm53, dsv4pro, dsv41f, hy4, hy4f, mimo26f, glm53f
#              per model: check, clippy and test of the inferground binary crate
#              with `model-<m>,hw-b200x8` (once that feature pulls in the
#              model's serve crate), `./build.sh --model <m> --profile dev
#              --no-fetch` (dsv41f with `--fa4 off`: its build has no FA4
#              default), then the model's sub-workspace
#   mxh3       MiniMax-H3 (video): its inferground binary is built from its own
#              sub-workspace (mxh3-serve), so the leg is `./build.sh --model mxh3
#              --profile dev --no-fetch` and the sub-workspace's check, clippy and test
#   (each model leg also runs the line's own standing CPU checks, line_checks below: the
#   isolation of its paths, its audits and self-tests, and the clippy ratchet of its
#   sub-workspace -- warnings may only go away; root and mock clippy deny warnings)
#
#   --only cargo     the legs the public CI runs: root, mock and every model
#                    (check, clippy and test with IG_NO_CUDA=1, and the dev builds);
#                    the other legs are the maintainers' release gates
#   --no-run         compile tests without executing them (`--no-run`); used
#                    on hosts where test binaries must not be run
#   --allow-missing  report a leg whose inputs do not exist yet (for example
#                    crates/inferground before oss-core lands) as SKIP instead
#                    of FAIL; CI on the public repository never passes this
#
# A CARGO_TARGET_DIR outside the tree is bound to the first tree that builds in it
# (target-owner, before the cargo legs): use one target directory per tree.
#
# Prints one GATE line per step and CPU_GATES_OK / CPU_GATES_FAIL at the end.
set -uo pipefail

# Lowest CPU priority unless the caller opts out (CI_NICE=0).
if [ "${CI_NICE:-1}" = 1 ] && [ -z "${CI_GATES_NICED:-}" ]; then
  export CI_GATES_NICED=1
  exec nice -n 19 bash "$0" "$@"
fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ONLY="tools,buildenv,scan,licenses,english,isolation,devicefree,root,mock,glm53,dsv4pro,dsv41f,hy4,hy4f,mxh3,mimo26f,glm53f"
NO_RUN=0
ALLOW_MISSING=0
MODELS=(glm53 dsv4pro dsv41f hy4 hy4f mxh3 mimo26f glm53f)
HW="hw-b200x8"

while [ $# -gt 0 ]; do
  case "$1" in
    --root) ROOT="$(cd "$2" && pwd)"; shift 2 ;;
    --only) ONLY="$2"; shift 2 ;;
    --no-run) NO_RUN=1; shift ;;
    --allow-missing) ALLOW_MISSING=1; shift ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
# "cargo" names the legs a contributor and the public CI run: the root workspace, the
# mock binary and every model, with no release tools needed.
case ",$ONLY," in
  *",cargo,"*) ONLY="${ONLY//cargo/root,mock,$(IFS=,; echo "${MODELS[*]}")}" ;;
esac

# CPU only, always: a test that sees a GPU would run its CUDA self-tests on it.
export IG_NO_CUDA=1
export CUDA_VISIBLE_DEVICES=""
echo "== CPU gates: CUDA_VISIBLE_DEVICES=\"\" IG_NO_CUDA=1 (no GPU is used)"
cd "$ROOT" || exit 2
fail=0

gate() {
  local name="$1"; shift
  echo "== $name: $*"
  if "$@"; then echo "GATE $name OK"; else echo "GATE $name FAIL"; fail=1; fi
}

missing() {
  local name="$1" what="$2"
  if [ "$ALLOW_MISSING" = 1 ]; then echo "GATE $name SKIP ($what not present)"
  else echo "GATE $name FAIL ($what not present)"; fail=1; fi
}

want() { case ",$ONLY," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }

# Bounded parallelism: shared hosts run GPU benchmarks that are sensitive to
# host CPU load, so builds and test harnesses default to 4 jobs/threads.
# CI sets CI_JOBS / CI_TEST_THREADS explicitly (raise them on a dedicated runner).
CI_JOBS="${CI_JOBS:-4}"
CI_TEST_THREADS="${CI_TEST_THREADS:-4}"
export CARGO_BUILD_JOBS="$CI_JOBS"
test_args() {
  if [ "$NO_RUN" = 1 ]; then echo "--no-run"; else echo "-- --test-threads=$CI_TEST_THREADS"; fi
}

# One target directory per tree. Dev and test builds carry no path map, so when a
# CARGO_TARGET_DIR is shared and this tree's sources are older than another tree's build
# there, cargo reuses that tree's crates as fresh and the gates check the wrong code. A
# target directory outside the tree belongs to the first tree that builds in it (recorded
# in its .inferground-target-tree); any other tree is refused, and so is a target that
# already holds a build with no record. A target under the tree is always that tree's.
target_owner() {
  local td="${CARGO_TARGET_DIR:-}" me rec
  [ -n "$td" ] || return 0
  case "$td" in /*) ;; *) td="$ROOT/$td" ;; esac
  me="$(cd "$ROOT" && pwd -P)" || return 1
  mkdir -p "$td" && td="$(cd "$td" && pwd -P)" || return 1
  case "$td/" in "$me"/*) return 0 ;; esac
  rec="$td/.inferground-target-tree"
  if [ -f "$rec" ]; then
    [ "$(cat "$rec")" = "$me" ] && return 0
    echo "CARGO_TARGET_DIR $td was used for $(cat "$rec"), not $me: use one target directory per tree" >&2
    return 1
  fi
  if ls -A "$td" | grep -qvx 'CACHEDIR.TAG'; then
    echo "CARGO_TARGET_DIR $td holds a build with no record of its tree: use a new target directory for $me" >&2
    return 1
  fi
  printf '%s\n' "$me" > "$rec"
}
want_cargo() {
  local m
  if want root || want mock; then return 0; fi
  for m in "${MODELS[@]}"; do want "$m" && return 0; done
  return 1
}
if want_cargo; then
  gate target-owner target_owner
  if [ "$fail" != 0 ]; then echo CPU_GATES_FAIL; exit 1; fi
fi

if want tools; then
  # snapshot.py and fetch-third-party.py are internal (not in the public tree).
  [ -f scripts/oss/snapshot.py ] && gate tools-snapshot python3 scripts/oss/snapshot.py self-test
  gate tools-scan python3 scripts/oss/scan-snapshot.py --self-test
  [ -f scripts/oss/internal/test-private-rules.py ] && gate tools-private-rules python3 scripts/oss/internal/test-private-rules.py
  # The isolation gates are internal (not in the public tree).
  [ -d scripts/oss/isolation ] && gate tools-isolation-shared python3 scripts/oss/isolation/check_shared_untouched.py --selftest
  [ -d scripts/oss/isolation ] && gate tools-isolation-foreign python3 scripts/oss/isolation/check_foreign_paths.py --selftest
  [ -d scripts/oss/isolation ] && gate tools-isolation-copied python3 scripts/oss/isolation/copied_check.py --selftest
  [ -f scripts/oss/fetch-third-party.py ] && gate tools-fetch python3 scripts/oss/fetch-third-party.py self-test
  gate tools-codelex python3 scripts/oss/codelex.py
  gate tools-licenses python3 scripts/oss/cargo-licenses.py --self-test
  gate tools-assets python3 scripts/oss/release-assets.py self-test
  [ -f examples/lb/min_router.py ] && gate tools-lb-example python3 -I examples/lb/min_router.py --self-test
  gate tools-artifacts python3 scripts/oss/scan-artifacts.py --self-test
  gate tools-fetch-artifacts python3 scripts/build/fetch-artifacts-selftest.py
  gate tools-check-binary python3 scripts/build/check-binary-selftest.py
  gate tools-native-build python3 scripts/build/native-build-selftest.py
  gate tools-build-fa4 python3 scripts/build/build-sh-fa4-selftest.py
  gate tools-target-owner bash scripts/oss/ci-cpu-gates-target-selftest.sh
  gate tools-devicefree python3 scripts/oss/check-crates-device-free.py --self-test
  gate tools-clippy-ratchet python3 scripts/oss/clippy-ratchet.py --self-test
fi

if want buildenv; then
  gate buildenv python3 scripts/build/check-build-env.py --all
fi

if want scan; then
  gate scan python3 scripts/oss/scan-snapshot.py "$ROOT" --allowlist scripts/oss/scan-allowlist.toml \
    --section-wide scripts/oss/section-public.toml --decision-ref
fi

# The Rust dependency table describes the public snapshot: the internal tree has more
# workspaces and workspace members, which the export removes. Check it on an export of HEAD.
licenses_internal() {
  local dirty tmp rc=0
  dirty="$(git status --porcelain -- '*Cargo.toml' '*Cargo.lock' LICENSES/CARGO-DEPENDENCIES.md \
           scripts/oss/snapshot-manifest.toml 2>/dev/null)"
  [ -z "$dirty" ] || echo "NOTE: uncommitted changes are not part of this check (it exports HEAD):"$'\n'"$dirty"
  # Not under any target/ directory: the export skips every path below one when it looks for
  # workspaces, and would then leave the lock files unpruned.
  tmp="$(mktemp -d "$ROOT/.ci-licenses.XXXXXX")" || return 1
  bash scripts/oss/export-snapshot.sh --ref HEAD --out "$tmp" --no-scan --verify-cargo \
    > "$tmp.log" 2>&1 || rc=$?
  grep -E "CARGO_LICENSES|STALE|REVIEW|DENY|WORKSPACE_ERROR|FAIL|^  FAIL" "$tmp.log" || true
  if [ "$rc" != 0 ]; then
    tail -5 "$tmp.log"
    echo "NOTE: the export above is removed; to regenerate the table, export HEAD with"
    echo "      scripts/oss/export-snapshot.sh --no-scan --verify-cargo --out DIR, run"
    echo "      python3 DIR/scripts/oss/cargo-licenses.py --root DIR --write LICENSES/CARGO-DEPENDENCIES.md"
  fi
  case "$tmp" in
    "$ROOT"/.ci-licenses.?*) rm -rf -- "$tmp"; rm -f -- "$tmp.log" "$tmp.export.json" "$tmp.scan.json" ;;
  esac
  return "$rc"
}

if want licenses; then
  if [ -f scripts/oss/snapshot.py ]; then
    gate licenses licenses_internal
  else
    gate licenses python3 scripts/oss/cargo-licenses.py --check LICENSES/CARGO-DEPENDENCIES.md
  fi
  mapfile -t KT < <(ls models/*/b200x8/*/kernels.toml 2>/dev/null)
  if [ "${#KT[@]}" -gt 0 ]; then
    gate release-asset-names python3 scripts/oss/release-assets.py check "${KT[@]}"
  fi
fi

if want english; then
  if [ -f scripts/check-code-english.sh ] && [ ! -f scripts/oss/snapshot.py ]; then
    # A public tree (a snapshot, or the public repository) is English in every file,
    # with the exceptions of scripts/oss/english-exceptions.toml; --all reads the files
    # themselves, so the tree need not be a git checkout.
    gate english bash scripts/check-code-english.sh --all --root "$ROOT"
  elif [ -f scripts/check-code-english.sh ] && ! git -C "$ROOT" rev-parse --git-dir >/dev/null 2>&1; then
    # check-code-english.sh judges `git ls-files`; outside a repository it would
    # see no files and pass vacuously.
    echo "GATE english FAIL (not a git repository; export with --init-repo or git init first)"; fail=1
  elif [ -f scripts/check-code-english.sh ]; then gate english bash scripts/check-code-english.sh --strict
  else missing english scripts/check-code-english.sh; fi
  # The docs index is generated (scripts/gen-index.py): it must match the tree.
  [ -f scripts/gen-index.py ] && [ -f scripts/oss/snapshot.py ] && gate docs-index python3 scripts/gen-index.py --check
fi

if want isolation; then
  if [ -f scripts/model-isolation-check.sh ]; then gate isolation bash scripts/model-isolation-check.sh --strict
  elif [ ! -f scripts/oss/snapshot.py ]; then
    # A public tree carries no isolation check: the export ran it on this snapshot (release gate G2).
    echo "GATE isolation SKIP (public tree: checked by the export)"
  else missing isolation scripts/model-isolation-check.sh; fi
fi

if want devicefree; then
  gate devicefree python3 scripts/oss/check-crates-device-free.py --root "$ROOT"
fi

# Known failures skipped in CI: one "--skip <test>" per entry, each with an
# owner and a deadline. All are must-fix; release gate: both lists are empty.
skips_of() {
  case "$1" in
    *) echo "" ;;
  esac
}

# Clippy lints allowed per sub-workspace until fixed (same rule as skips_of).
clippy_allows_of() {
  case "$1" in
    *) echo "" ;;
  esac
}

subws_of() {
  case "$1" in glm53) echo models/glm53/b200x8 ;; dsv4pro) echo models/dsv4/b200x8 ;; dsv41f) echo models/dsv41f/b200x8 ;; hy4) echo models/hy4/b200x8 ;; hy4f) echo models/hy4f/b200x8 ;; mxh3) echo models/mxh3/b200x8 ;; mimo26f) echo models/mimo26f/b200x8 ;; glm53f) echo models/glm53f/b200x8 ;; esac
}

# Models whose inferground binary is built from their own sub-workspace (not on the
# crates/inferground model axis).
own_binary() {
  case "$1" in mxh3) return 0 ;; *) return 1 ;; esac
}

# Features of the sub-workspace's check, clippy and test. mxh3's engine has its service path,
# and most of its tests, behind features that also build without CUDA.
subws_features_of() {
  case "$1" in mxh3) echo "--features mxh3-engine/sgl-gate,mxh3-engine/nccl-a2a" ;; *) echo "" ;; esac
}

# A model feature counts as wired once it pulls in its serve crate.
feature_wired() {
  grep -qE "^model-$1 *= *\[[^]]*dep:" crates/inferground/Cargo.toml 2>/dev/null
}

if want root; then
  # No --workspace: the root manifest's default-members leave out crates/inferground,
  # which is a compile_error without exactly one model and one hw feature;
  # the mock and per-model legs build it with those features.
  gate root-check cargo check --all-targets
  gate root-clippy cargo clippy --all-targets -- -D warnings
  # shellcheck disable=SC2046
  gate root-test cargo test --no-fail-fast $(test_args)
fi

if want mock; then
  # crates/inferground is not a default member of the root workspace: always -p.
  if [ -f crates/inferground/Cargo.toml ]; then
    gate mock-check cargo check -p inferground --features "model-mock,$HW" --all-targets
    gate mock-clippy cargo clippy -p inferground --features "model-mock,$HW" --all-targets -- -D warnings
    # shellcheck disable=SC2046
    gate mock-test cargo test --no-fail-fast -p inferground-backend -p inferground-server -p inferground \
      --features "inferground/model-mock,inferground/$HW" $(test_args)
    if [ -x build.sh ]; then
      gate mock-buildsh ./build.sh --model mock --hw "${HW#hw-}" --profile dev --no-fetch -j "$CI_JOBS"
    else
      missing mock-buildsh build.sh
    fi
    # Negative cases of the build selection: no model, two models
    # and no hardware must each fail to compile.
    second=""
    for m in "${MODELS[@]}"; do feature_wired "$m" && { second="model-$m"; break; }; done
    for bad in "$HW" "model-mock${second:+,$second},$HW" "model-mock"; do
      if [ "$bad" = "model-mock,$HW" ]; then
        echo "GATE feature-negative[two models] SKIP (no second wired model yet)"; continue
      fi
      echo "== feature-negative: --features $bad (must fail)"
      if cargo check -q -p inferground --features "$bad" >/dev/null 2>&1; then
        echo "GATE feature-negative[$bad] FAIL (compiled)"; fail=1
      else
        echo "GATE feature-negative[$bad] OK"
      fi
    done
  else
    missing mock crates/inferground
  fi
fi

# The model lines' own standing CPU checks, run with each model leg: the checks a line's gate
# runner or pre-push runs that the cargo legs above do not (isolation of the line's paths, the
# line's audits and self-tests, its clippy ratchet). Internal tools: each runs only when its
# script is in the tree (the public snapshot leaves them out). Checks that need host paths,
# weights or built packs stay in the lines' own runners. A check must leave the tree as it found
# it: every model leg ends with a clean-tree check (line-<m>-tree).
line_gate() {  # NAME SCRIPT CMD...: gate NAME when SCRIPT exists
  local name=$1 script=$2; shift 2
  [ -e "$script" ] && gate "$name" "$@"
}

iso_line_of() {
  case "$1" in dsv4pro) echo dsv4 ;; *) echo "$1" ;; esac
}

line_checks() {  # MODEL SUB_WORKSPACE SUB_WORKSPACE_FEATURES
  local m=$1 ws=$2 wsf=$3 iso tmp before
  iso="$(iso_line_of "$m")"
  before="$(git status --porcelain 2>/dev/null)"
  tmp="$(mktemp -d "${TMPDIR:-/tmp}/ci-line-$m.XXXXXX")"
  line_gate "line-$m-foreign-paths" "scripts/$iso/ISOLATION.toml" \
    python3 -I scripts/oss/isolation/check_foreign_paths.py --config "scripts/$iso/ISOLATION.toml"
  case "$m" in
    dsv4pro)
      # The engine's strategy features (the default members build it with its defaults only).
      line_gate "line-$m-engine-single" crates/inferground-engine/Cargo.toml \
        cargo check -p inferground-engine --no-default-features --features strategy-single
      line_gate "line-$m-engine-single-test" crates/inferground-engine/Cargo.toml \
        cargo test -p inferground-engine --no-default-features --features strategy-single --lib
      line_gate "line-$m-engine-ep8" crates/inferground-engine/Cargo.toml \
        cargo check -p inferground-engine --no-default-features --features strategy-ep8-b200
      # sandbox-verify's checks after the cargo steps: the host-structure asserts, the host glue
      # syntax checks against the stub CUDA headers and the CPU gates and self-tests of the
      # line's payloads (its cargo steps are the legs above).
      line_gate "line-$m-structural" scripts/sandbox-verify.sh \
        env SANDBOX_VERIFY_ONLY=structural B200_RESULT_DIR="$tmp/results" BUILD="$tmp/p2m4-build" \
        bash scripts/sandbox-verify.sh
      ;;
    dsv41f)
      line_gate "line-$m-op-abi" scripts/dsv41f/op-abi-check.sh bash scripts/dsv41f/op-abi-check.sh
      line_gate "line-$m-w5v-tap-audit" scripts/dsv41f/w5v-tap-audit-selftest.sh bash scripts/dsv41f/w5v-tap-audit-selftest.sh
      line_gate "line-$m-abi-symbol-audit" scripts/dsv41f/abi-symbol-audit-selftest.sh bash scripts/dsv41f/abi-symbol-audit-selftest.sh
      line_gate "line-$m-ep-mode" scripts/dsv41f/ep-mode-selftest.sh bash scripts/dsv41f/ep-mode-selftest.sh
      line_gate "line-$m-struct-padding" scripts/dsv41f/struct-padding-audit.sh bash scripts/dsv41f/struct-padding-audit.sh --quiet
      # Code behind cfg(ds41f_cuda_ops) / cfg(ds41f_shim_vendor), type-checked without torch or nvcc.
      line_gate "line-$m-shim-vendor-cfg" models/dsv41f/b200x8/Cargo.toml bash -c \
        "cd models/dsv41f/b200x8 && RUSTFLAGS='--cfg ds41f_cuda_ops --cfg ds41f_shim_vendor' cargo check -p ds41f-shim --tests"
      ;;
    glm53)
      line_gate "line-$m-engine-model" crates/inferground-engine/Cargo.toml \
        cargo check -p inferground-engine --no-default-features --features model-glm53
      line_gate "line-$m-collect-k-assets" models/glm53/b200x8/glm53-serve/tools/test-collect-k-assets.py \
        python3 models/glm53/b200x8/glm53-serve/tools/test-collect-k-assets.py
      ;;
    hy4)
      line_gate "line-$m-own-foreign-paths" scripts/hy4/check-foreign-paths.py python3 -I scripts/hy4/check-foreign-paths.py
      line_gate "line-$m-derive" scripts/hy4/derive-check.py python3 -I scripts/hy4/derive-check.py check
      line_gate "line-$m-derive-drift" scripts/hy4/derive-check.py python3 -I scripts/hy4/derive-check.py drift --rev HEAD
      local t
      for t in assemble-kernels check-pack-pins check-export-lock check-root-depth; do
        mkdir -p "$tmp/$t"
        line_gate "line-$m-$t-selftest" "scripts/hy4/$t.py" python3 -I -B "scripts/hy4/$t.py" --selftest "$tmp/$t"
      done
      mkdir -p "$tmp/target-guard"
      line_gate "line-$m-target-guard-selftest" scripts/hy4/target-guard-selftest.sh bash scripts/hy4/target-guard-selftest.sh "$tmp/target-guard"
      # Clippy warnings in the hy4 sub-workspace may only go away (scripts/hy4/clippy-baseline.json).
      line_gate "line-$m-clippy-ratchet" scripts/hy4/clippy-ratchet.py python3 -I scripts/hy4/clippy-ratchet.py check
      ;;
    mxh3)
      line_gate "line-$m-citations" scripts/mxh3/check-transformer-citations.py python3 scripts/mxh3/check-transformer-citations.py
      ;;
  esac
  # The other lines' clippy ratchet: their sub-workspace's warnings against
  # scripts/oss/clippy-baselines/<model>.json (hy4 keeps its own, above).
  # Internal only: the baselines count the internal tree, and the public tree
  # drops the device-test files, which changes the counts.
  if [ "$m" != hy4 ] && [ -f "scripts/oss/clippy-baselines/$m.json" ] && [ -f scripts/oss/snapshot.py ]; then
    gate "line-$m-clippy-ratchet" python3 scripts/oss/clippy-ratchet.py check --line "$m" --ws "$ws" --features "${wsf#--features }"
  fi
  rm -rf "$tmp"
  if [ "$(git status --porcelain 2>/dev/null)" = "$before" ]; then
    echo "GATE line-$m-tree OK"
  else
    echo "GATE line-$m-tree FAIL (a check changed the tree: $(git status --porcelain | head -5 | tr '\n' ' '))"; fail=1
  fi
}

for m in "${MODELS[@]}"; do
  want "$m" || continue
  feats="model-$m,$HW"
  if own_binary "$m"; then
    gate "buildsh-$m" ./build.sh --model "$m" --hw "${HW#hw-}" --profile dev --no-fetch -j "$CI_JOBS"
  elif feature_wired "$m"; then
    gate "check-$m" cargo check -p inferground --no-default-features --features "$feats" --all-targets
    gate "clippy-$m" cargo clippy -p inferground --no-default-features --features "$feats" --all-targets
    # shellcheck disable=SC2046
    gate "test-$m" cargo test --no-fail-fast -p inferground --no-default-features --features "$feats" $(test_args)
    # The user entry point, without artifact downloads (CPU-only host). DeepSeek-V4.1-Flash's
    # build stops without an FA4 choice; off downloads and generates nothing.
    fa4=(); [ "$m" = dsv41f ] && fa4=(--fa4 off)
    gate "buildsh-$m" ./build.sh --model "$m" --hw "${HW#hw-}" --profile dev --no-fetch -j "$CI_JOBS" "${fa4[@]}"
  else
    missing "inferground-$m" "a wired model-$m feature in crates/inferground"
  fi
  ws="$(subws_of "$m")"
  wsf="$(subws_features_of "$m")"
  if [ ! -f "$ws/Cargo.toml" ]; then missing "$ws" "$ws"; continue; fi
  gate "check-$ws" bash -c "cd '$ws' && cargo check --workspace $wsf --all-targets"
  gate "clippy-$ws" bash -c "cd '$ws' && cargo clippy --workspace $wsf --all-targets -- $(clippy_allows_of "$m")"
  if [ "$NO_RUN" = 1 ]; then
    gate "test-$ws" bash -c "cd '$ws' && cargo test --workspace $wsf --no-run"
  else
    gate "test-$ws" bash -c "cd '$ws' && cargo test --workspace $wsf --no-fail-fast -- --test-threads=$CI_TEST_THREADS $(skips_of "$m")"
  fi
  line_checks "$m" "$ws" "$wsf"
done

if [ "$fail" = 0 ]; then echo "CPU_GATES_OK"; else echo "CPU_GATES_FAIL"; fi
exit "$fail"
