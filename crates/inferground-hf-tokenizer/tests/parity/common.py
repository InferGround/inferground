"""Shared setup for the SGLang parity fixture generators.

The generators run SGLang's own Python code (the reference) on the local
checkpoint files and write JSON fixtures that the Rust tests of
inferground-hf-tokenizer and inferground-grammar compare against. Only tokenizer and
template files are read from the checkpoint directories.

Run with the interpreter of an SGLang 0.5.22 environment, with each family's
checkpoint directory in IG_PARITY_<FAMILY>_DIR, e.g.
    IG_PARITY_GLM_DIR=/path/to/GLM-5.3 $SGLANG_VENV/bin/python -I gen_chat.py glm
"""

import hashlib
import json
import os
import struct
from pathlib import Path

# Fixtures must not depend on the generating machine's environment.
# Importing serving_chat pulls in flashinfer; the generators never touch a GPU.
os.environ.setdefault("FLASHINFER_DISABLE_VERSION_CHECK", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["SGLANG_DEFAULT_THINKING"] = "false"
os.environ["SGLANG_DSV4_REASONING_EFFORT"] = ""
os.environ["SGLANG_DSV41_REASONING_EFFORT"] = ""

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"

# Format family -> environment variable naming its checkpoint directory, which
# holds tokenizer.json, tokenizer_config.json, config.json and (for Jinja
# checkpoints) chat_template.jinja.
MODEL_DIR_VARS = {
    "glm": "IG_PARITY_GLM_DIR",
    "deepseek_v4": "IG_PARITY_DEEPSEEK_V4_DIR",
    "deepseek_v41": "IG_PARITY_DEEPSEEK_V41_DIR",
}


# Families with their own reference environment, generated only when named:
# Hy4 against SGLang 74c6c8e (`gen_*_hy4.py`, `gen_tokenize.py hy4`).
OTHER_MODEL_DIR_VARS = {"hy4": "IG_PARITY_HY4_DIR", "mimo": "IG_PARITY_MIMO_DIR"}


class _ModelDirs(dict):
    """Family -> checkpoint directory, read from the environment on access."""

    def __getitem__(self, family):
        var = {**MODEL_DIR_VARS, **OTHER_MODEL_DIR_VARS}[family]
        d = os.environ.get(var)
        if not d:
            raise SystemExit(f"{family}: set {var} to the checkpoint directory")
        return d


MODEL_DIRS = _ModelDirs({f: None for f in MODEL_DIR_VARS})

TOOL_PARSERS = {"glm": "glm47", "deepseek_v4": "deepseekv4", "deepseek_v41": "deepseekv41"}
REASONING_PARSERS = {"glm": "glm45", "deepseek_v4": "deepseek-v4", "deepseek_v41": "deepseek-v41"}


def ids_sha256(ids):
    return hashlib.sha256(b"".join(struct.pack("<I", i) for i in ids)).hexdigest()


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_fixture(name, data, compact=False, ascii=False):
    """`ascii` writes non-ASCII text as `\\u` escapes (the Hy4 fixtures)."""
    FIXTURES.mkdir(parents=True, exist_ok=True)
    path = FIXTURES / name
    text = json.dumps(data, ensure_ascii=ascii, indent=None if compact else 1)
    path.write_text(text + "\n")
    print(f"wrote {path} ({path.stat().st_size} bytes)")


def sglang_version():
    import sglang

    return sglang.__version__


def load_hf_tokenizer(family):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL_DIRS[family], local_files_only=True)


def checkpoint_info(family):
    d = Path(MODEL_DIRS[family])
    return {
        "tokenizer_sha256": file_sha256(d / "tokenizer.json"),
        "config": {
            k: v
            for k, v in json.loads((d / "config.json").read_text()).items()
            if k in ("model_type", "architectures")
        },
    }


def write_fixture_to(path, data, ascii=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=ascii, indent=None) + "\n")
    print(f"wrote {path} ({path.stat().st_size} bytes)")
