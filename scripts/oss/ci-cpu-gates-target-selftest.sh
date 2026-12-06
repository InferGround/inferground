#!/usr/bin/env bash
# Self-test of the target-owner guard of scripts/oss/ci-cpu-gates.sh: runs its root leg
# with a stub cargo on PATH, so nothing is compiled. Prints TARGET_OWNER_SELFTEST_OK.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd -P)"
GATES="$HERE/ci-cpu-gates.sh"
W="$(mktemp -d "${TMPDIR:-/tmp}/ci-target-owner.XXXXXX")" || exit 2
trap 'rm -rf -- "$W"' EXIT
mkdir -p "$W/bin" "$W/a/scripts/oss" "$W/b/scripts/oss"
printf '#!/bin/sh\nexit 0\n' > "$W/bin/cargo"; chmod +x "$W/bin/cargo"
for t in a b; do cp "$GATES" "$W/$t/scripts/oss/ci-cpu-gates.sh"; done
bad=0
run() { # tree target -> output of the root leg
  env PATH="$W/bin:$PATH" CI_NICE=0 CARGO_TARGET_DIR="$2" bash "$W/$1/scripts/oss/ci-cpu-gates.sh" --only root 2>&1
}
expect() { # name want(OK|FAIL) output
  if printf '%s\n' "$3" | grep -qx "GATE target-owner $2"; then echo "ok   $1"
  else echo "FAIL $1"; printf '%s\n' "$3" | sed 's/^/    /'; bad=1; fi
}
expect "new target is recorded"   OK   "$(run a "$W/t1")"
[ "$(cat "$W/t1/.inferground-target-tree" 2>/dev/null)" = "$W/a" ] || { echo "FAIL record names tree a"; bad=1; }
expect "same tree again"          OK   "$(run a "$W/t1")"
out="$(run b "$W/t1")"
expect "another tree is refused"  FAIL "$out"
printf '%s\n' "$out" | grep -q "^GATE root-check" && { echo "FAIL refused run went on to cargo"; bad=1; }
mkdir -p "$W/t2/debug"
expect "unrecorded build refused" FAIL "$(run a "$W/t2")"
mkdir -p "$W/t3"; : > "$W/t3/CACHEDIR.TAG"
expect "empty target (tag only)"  OK   "$(run a "$W/t3")"
expect "target inside the tree"   OK   "$(run b "$W/b/target")"
[ -e "$W/b/target/.inferground-target-tree" ] && { echo "FAIL in-tree target got a record"; bad=1; }
expect "no CARGO_TARGET_DIR"      OK   "$(run a "")"
[ "$bad" = 0 ] && echo TARGET_OWNER_SELFTEST_OK || { echo TARGET_OWNER_SELFTEST_FAIL; exit 1; }
