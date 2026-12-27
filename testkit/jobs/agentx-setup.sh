#!/bin/bash
# Build the perf.agent harness install under HOME_DIR (the TESTKIT_AGENTX_HOME of perf.agent):
#   HOME_DIR/venv-1.0.14   agentx-harness 1.0.14 and its dependencies, exactly jobs/agentx-requirements.txt
#   HOME_DIR/hf-home       the AgentX corpus in a Hugging Face cache at the pinned revision (one online
#                          load; perf.agent then runs offline) whose traces.jsonl must hash to the
#                          data/MANIFEST sha256 of agentx-cc-traces-weka-062126
# usage: bash jobs/agentx-setup.sh HOME_DIR [PYTHON]   (network needed; no GPU; set TMPDIR to a roomy disk)
set -euo pipefail
HOME_DIR=${1:?HOME_DIR}; PY=${2:-python3}
HERE=$(cd "$(dirname "$0")/.." && pwd)
REV=23f152f6f0f9399a85901b89a6458def0ef16729
REPO=semianalysisai/cc-traces-weka-062126
WANT=$(awk '/^id = "agentx-cc-traces-weka-062126"/{f=1} f&&/^sha256/{gsub(/"/,"",$3); print $3; exit}' "$HERE/data/MANIFEST")
mkdir -p "$HOME_DIR"
if [ ! -x "$HOME_DIR/venv-1.0.14/bin/agentx" ]; then
  "$PY" -m venv "$HOME_DIR/venv-1.0.14"
  "$HOME_DIR/venv-1.0.14/bin/pip" install -q --no-deps -r "$HERE/jobs/agentx-requirements.txt"
fi
# the three packages the lock holds above the harness's declared ranges (see its header), and no other conflict
if bad=$("$HOME_DIR/venv-1.0.14/bin/pip" check); then bad=; fi
bad=$(printf '%s\n' "$bad" | grep -vE '^$|^agentx-harness 1\.0\.14 has requirement (aiohttp|huggingface-hub|pillow)[~<]' || true)
[ -z "$bad" ] || { echo "agentx-setup: $bad" >&2; exit 1; }
diff <(grep -v '^#' "$HERE/jobs/agentx-requirements.txt" | sort) <("$HOME_DIR/venv-1.0.14/bin/pip" freeze | sort) \
  || { echo "agentx-setup: the venv differs from jobs/agentx-requirements.txt" >&2; exit 1; }
CUDA_VISIBLE_DEVICES="" HF_HOME="$HOME_DIR/hf-home" "$HOME_DIR/venv-1.0.14/bin/python" -c "
import datasets
ds = datasets.load_dataset('$REPO', revision='$REV', split='train')
assert len(ds) == 393, len(ds)"
F="$HOME_DIR/hf-home/hub/datasets--${REPO/\//--}/snapshots/$REV/traces.jsonl"
GOT=$(sha256sum "$F" | cut -d' ' -f1)
[ "$GOT" = "$WANT" ] || { echo "agentx-setup: $F sha256 $GOT != data/MANIFEST $WANT" >&2; exit 1; }
echo "AGENTX_SETUP_OK home=$HOME_DIR corpus=$GOT"
