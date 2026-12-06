#!/usr/bin/env bash
# scripts/oss/stage-cutlass-include.sh -- stage the CUTLASS headers that a
# release asset ships, from the upstream source archive.
#
# Usage:
#   scripts/oss/stage-cutlass-include.sh OUT [ARCHIVE]
#
# Puts include/ of NVIDIA CUTLASS at the pinned commit into OUT/include and
# its LICENSE.txt into OUT/LICENSE.txt. ARCHIVE is the GitHub source archive
# of that commit; without it the archive is downloaded from GitHub. Either
# way its SHA-256 must match the pin below, so the staged files are exactly
# the upstream ones. DeepSeek-V4.1-Flash compiles its DeepGEMM kernels at
# prepare time against these headers (the kernel cache key covers their
# contents), so the commit is the one its kernels were validated with.
set -euo pipefail

COMMIT=f3fde58372d33e9a5650ba7b80fc48b3b49d40c8   # v4.2.1
SHA256=2e5890306557bd87136e1d6914e4ee42536050b9116433848175520fd15991f2
URL="https://github.com/NVIDIA/cutlass/archive/$COMMIT.tar.gz"

OUT="${1:?usage: stage-cutlass-include.sh OUT [ARCHIVE]}"
ARCHIVE="${2:-}"
[ ! -e "$OUT" ] || [ -z "$(ls -A "$OUT")" ] || { echo "OUT must be empty: $OUT" >&2; exit 2; }
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

WORK="$(mktemp -d "$OUT/.stage.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
if [ -z "$ARCHIVE" ]; then
  ARCHIVE="$WORK/cutlass-$COMMIT.tar.gz"
  curl --proto '=https' --tlsv1.2 -fsSL -o "$ARCHIVE" "$URL"
fi
echo "$SHA256  $ARCHIVE" | sha256sum -c --quiet - || { echo "archive SHA-256 differs from the pin" >&2; exit 1; }

tar -xzf "$ARCHIVE" -C "$WORK" "cutlass-$COMMIT/include" "cutlass-$COMMIT/LICENSE.txt"
mv "$WORK/cutlass-$COMMIT/include" "$OUT/include"
mv "$WORK/cutlass-$COMMIT/LICENSE.txt" "$OUT/LICENSE.txt"
echo "STAGED cutlass $COMMIT: $(find "$OUT/include" -type f | wc -l) headers in $OUT/include"
