#!/usr/bin/env bash
# build-fa4.sh OUT [--python PY | --wheelhouse DIR] [--install KERNELS_DIR]
# Builds libd41f_fa4.so, DeepInfer's FA4 vision attention, on this machine (build.sh --fa4 on calls it):
#   1. a Python 3.12 venv in OUT with requirements-fa4.txt, installed --no-deps --require-hashes: from DIR (--wheelhouse:
#      the wheels fetch-artifacts installed from fa4-wheels.toml, one directory per wheel; offline) or from PyPI and the
#      PyTorch CPU index; or an existing interpreter (--python PY) whose versions must match the pins;
#   2. gen_fa4.py (no GPU, no CUDA toolkit): the three kernels, checked for the cu13 toolkit flavour and for the tested copy's
#      fatbin hashes (expected-fatbins.sha256) - any difference fails the build;
#   3. fa4_entry.cc compiled against that environment's TVM-FFI headers and linked with the three objects against its CuTe DSL
#      runtime and libtvm_ffi (-z defs, DT_RPATH $ORIGIN); the two runtime libraries are copied next to it, so OUT/fa4/ is
#      self-contained (no path into the venv); selfcheck_fa4.py on that directory (no GPU);
#   4. --install KERNELS_DIR: KERNELS_DIR/fa4/ = libd41f_fa4.so + libcute_dsl_runtime.so + libtvm_ffi.so (the directory
#      `inferground serve` looks in; DS41F_FA4_LIB overrides), replaced as a whole.
# OUT is this script's own directory: an OUT left by an earlier run (it carries .build-fa4) is removed first; any other
# existing path is refused. Needs: python3.12 (or --python), a C++17 compiler (CXX, default c++), network or a wheelhouse.
# No GPU.
set -euo pipefail
A=$(dirname "$(readlink -f "$0")"); CSRC=$A/../csrc
fail() { echo "BUILD_FA4_FAIL $*" >&2; exit 2; }
[ $# -ge 1 ] || fail "usage: build-fa4.sh OUT [--python PY | --wheelhouse DIR] [--install KERNELS_DIR]"
OUT=$1; shift; PY=""; WH=""; INSTALL=""
while [ $# -gt 0 ]; do
  case "$1" in
    --python) PY=$2; shift 2 ;;
    --wheelhouse) WH=$2; shift 2 ;;
    --install) INSTALL=$2; shift 2 ;;
    *) fail "unknown argument $1" ;;
  esac
done
if [ -e "$OUT" ]; then
  [ -f "$OUT/.build-fa4" ] || fail "$OUT exists and is not a build-fa4.sh directory"
  rm -rf "$OUT"
fi
mkdir -p "$OUT"; OUT=$(readlink -f "$OUT"); : > "$OUT/.build-fa4"

# requirements-fa4.txt and fa4-wheels.toml must name the same wheels with the same hashes.
python3 -I - "$A/requirements-fa4.txt" "$A/fa4-wheels.toml" <<'PY' || fail "requirements-fa4.txt and fa4-wheels.toml disagree"
import re, sys, tomllib
req = dict(re.findall(r"^([A-Za-z0-9_.-]+)==\S+ \\\n\s+--hash=sha256:([0-9a-f]{64})", open(sys.argv[1]).read(), re.M))
toml = {a["sha256"] for a in tomllib.load(open(sys.argv[2], "rb"))["artifact"]}
if not req or set(req.values()) != toml:
    print("requirements:", len(req), "manifest:", len(toml), "differ:", sorted(set(req.values()) ^ toml)[:4])
    sys.exit(1)
PY

if [ -z "$PY" ]; then
  command -v python3.12 >/dev/null || fail "python3.12 not found (or pass --python)"
  python3.12 -m venv "$OUT/venv"; PY=$OUT/venv/bin/python
  if [ -n "$WH" ]; then
    [ -d "$WH" ] || fail "wheelhouse $WH not found"
    PIP=(--no-index)
    while IFS= read -r d; do PIP+=(--find-links "$d"); done < <(find "$WH" -name '*.whl' -printf '%h\n' | sort -u)
  else
    PIP=(--extra-index-url https://download.pytorch.org/whl/cpu)
  fi
  "$PY" -m pip install --no-input --disable-pip-version-check --no-cache-dir --no-deps --require-hashes "${PIP[@]}" \
    -r "$A/requirements-fa4.txt" > "$OUT/pip.log" 2>&1 || { tail -5 "$OUT/pip.log" >&2; fail "pip install (see $OUT/pip.log)"; }
fi
"$PY" -I - "$A/requirements-fa4.txt" <<'PY' || fail "the interpreter's versions do not match requirements-fa4.txt"
import importlib.metadata as md, re, sys
bad = []
for name, version in re.findall(r"^([A-Za-z0-9_.-]+)==(\S+)", open(sys.argv[1]).read(), re.M):
    try:
        have = md.version(name)
    except md.PackageNotFoundError:
        have = None
    # Local versions (+cpu) aside: an existing interpreter (--python) may carry the CUDA build of the same torch.
    if have is None or have.split("+")[0] != version.split("+")[0]:
        bad.append(f"{name} {have} (want {version})")
print("\n".join(bad) if bad else "PINS_OK")
sys.exit(1 if bad else 0)
PY
CUDA_VISIBLE_DEVICES= "$PY" -I "$A/gen_fa4.py" "$OUT/gen" > "$OUT/gen.log" 2>&1 || true
grep -q '^GEN_FA4_OK' "$OUT/gen.log" || { grep -h 'GEN_FA4_FAIL' "$OUT/gen.log" >&2 || true; fail "generation (see $OUT/gen.log)"; }
TVM=$("$PY" -I -c 'import tvm_ffi, os; print(os.path.dirname(tvm_ffi.__file__))')
RT=$("$PY" -I -c 'import importlib.util, os; s = importlib.util.find_spec("nvidia_cutlass_dsl"); print(os.path.join(list(s.submodule_search_locations)[0], "cu13", "lib"))')
[ -f "$RT/libcute_dsl_runtime.so" ] || fail "no libcute_dsl_runtime.so under $RT"
[ -f "$TVM/lib/libtvm_ffi.so" ] || fail "no libtvm_ffi.so under $TVM/lib"
CXX=${CXX:-c++}
L=$OUT/fa4; mkdir "$L"
"$CXX" -std=c++17 -O2 -fPIC -c "$A/fa4_entry.cc" -I"$TVM/include" -I"$CSRC" -o "$OUT/fa4_entry.o"
"$CXX" -shared -o "$L/libd41f_fa4.so" "$OUT/fa4_entry.o" "$OUT"/gen/flash_attn_fwd_{0,1,2}.o \
  -L"$RT" -lcute_dsl_runtime -L"$TVM/lib" -ltvm_ffi -Wl,--disable-new-dtags,-rpath,'$ORIGIN' -Wl,-z,defs
cp "$RT/libcute_dsl_runtime.so" "$TVM/lib/libtvm_ffi.so" "$L/"
# The library must find its runtime next to itself only (nothing that points into OUT/venv), and LD_LIBRARY_PATH must not
# move it: ld.so looks a DT_RUNPATH up after LD_LIBRARY_PATH, a DT_RPATH before it (the release check, check-binary.py,
# refuses a DT_RUNPATH under inferground-kernels outside runtime/).
rp=$(readelf -d "$L/libd41f_fa4.so" | sed -n 's/.*(\(RUNPATH\|RPATH\)).*\[\(.*\)\]/\1 \2/p')
[ "$rp" = 'RPATH $ORIGIN' ] || fail "libd41f_fa4.so search path is '$rp', expected RPATH \$ORIGIN"
CUDA_VISIBLE_DEVICES= "$PY" -I "$A/selfcheck_fa4.py" "$L/libd41f_fa4.so" > "$OUT/selfcheck.log" 2>&1 || true
grep -q '^SELFCHECK_OK' "$OUT/selfcheck.log" || fail "self check (see $OUT/selfcheck.log)"
(cd "$L" && sha256sum libd41f_fa4.so libcute_dsl_runtime.so libtvm_ffi.so > SHA256SUMS)
if [ -n "$INSTALL" ]; then
  mkdir -p "$INSTALL"; T=$(mktemp -d "$INSTALL/.fa4-new-XXXXXX")
  install -m 0555 "$L"/lib*.so "$T/"; install -m 0444 "$L/SHA256SUMS" "$T/"; chmod 0755 "$T"
  rm -rf "$INSTALL/fa4"; mv "$T" "$INSTALL/fa4"
  echo "installed $INSTALL/fa4/ (libd41f_fa4.so, libcute_dsl_runtime.so, libtvm_ffi.so)"
fi
echo "BUILD_FA4_OK $L/libd41f_fa4.so sha256 $(sha256sum "$L/libd41f_fa4.so" | cut -c1-16)"
