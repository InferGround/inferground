#!/usr/bin/env bash
# scripts/oss/print-toolchain.sh -- print the build and runtime dependency
# versions of this host as `key=value` lines (read-only; runs no GPU work).
#
# Used to fill the dependency matrix in docs/en/build.md and to compare a
# user's host with the validated one. `nvidia-smi` is only queried.
set -uo pipefail

kv() { printf '%s=%s\n' "$1" "${2:-unknown}"; }

os="$(. /etc/os-release 2>/dev/null && echo "$ID $VERSION_ID")"
kv os "$os"
kv kernel "$(uname -r)"
kv arch "$(uname -m)"

if command -v nvidia-smi >/dev/null 2>&1; then
  kv driver "$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
  kv gpu "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | sort | uniq -c | sed 's/^ *//' | paste -sd';' -)"
  kv gpu_memory "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader 2>/dev/null | head -1)"
else
  kv driver "absent"
fi

NVCC="${IG_NVCC:-$(command -v nvcc || true)}"
[ -z "$NVCC" ] && [ -x /usr/local/cuda/bin/nvcc ] && NVCC=/usr/local/cuda/bin/nvcc
if [ -n "$NVCC" ]; then
  kv nvcc "$("$NVCC" --version | sed -n 's/.*release \([0-9.]*\), V\([0-9.]*\).*/\1 (V\2)/p')"
  kv cuda_home "$(cd "$(dirname "$NVCC")/.." && pwd)"
else
  kv nvcc "absent"
fi

nccl_hdr=""
for d in ${NCCL_HOME:+"$NCCL_HOME/include"} /usr/include /usr/local/include /usr/local/cuda/include; do
  [ -f "$d/nccl.h" ] && { nccl_hdr="$d/nccl.h"; break; }
done
if [ -n "$nccl_hdr" ]; then
  v="$(awk '/#define NCCL_(MAJOR|MINOR|PATCH)/{printf "%s.", $3}' "$nccl_hdr" | sed 's/\.$//')"
  kv nccl_header "$v ($nccl_hdr)"
fi
kv nccl_lib "$(ldconfig -p 2>/dev/null | awk '/libnccl\.so\.2 /{print $NF; exit}' | xargs -r readlink -f)"

kv rustc "$(rustc --version 2>/dev/null)"
kv cargo "$(cargo --version 2>/dev/null)"
kv gcc "$(gcc -dumpfullversion 2>/dev/null)"
kv python "$(python3 --version 2>/dev/null | cut -d' ' -f2)"
kv cmake "$(cmake --version 2>/dev/null | head -1 | awk '{print $3}')"
kv git "$(git --version 2>/dev/null | awk '{print $3}')"
