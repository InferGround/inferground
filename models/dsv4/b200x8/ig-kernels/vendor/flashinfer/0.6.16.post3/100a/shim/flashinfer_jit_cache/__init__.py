"""AOT hook for the vendored FlashInfer JIT module.

FlashInfer discovers prebuilt ("AOT") modules through the optional
``flashinfer_jit_cache`` package.  ``flashinfer/jit/env.py::_get_aot_dir()``
imports that package and calls ``get_jit_cache_dir()``; ``JitSpec.aot_path``
then resolves to ``<jit_cache_dir>/<module_name>/<module_name>.so`` and
``JitSpec.try_load()`` dlopens it without running ninja or nvcc.

The real ``flashinfer-jit-cache`` wheel ships those compiled modules.  This
shim implements the same two-symbol contract and points it at the vendored
tree, so a fresh host needs neither the wheel nor a compiler:

    <vendor_root>/aot/fused_moe_trtllm_sm100/fused_moe_trtllm_sm100.so

The version string is checked by ``_get_aot_dir()`` against the installed
flashinfer version (``flashinfer_jit_cache.__version__.startswith(...)``).
Keeping it equal to the vendored module's flashinfer version makes an
accidental upgrade fail loudly instead of loading an ABI-mismatched .so.

Set ``FLASHINFER_JIT_CACHE_DIR`` to stage the AOT tree somewhere else; the
default is resolved relative to this file, so the vendor directory can be
moved or bind-mounted as a unit.
"""

import os
from pathlib import Path

__version__ = "0.6.16.post3"


def get_jit_cache_dir():
    """Return the directory holding ``<module>/<module>.so`` trees."""
    override = os.environ.get("FLASHINFER_JIT_CACHE_DIR")
    if override:
        return Path(override)
    # __file__ = <vendor_root>/shim/flashinfer_jit_cache/__init__.py
    return Path(__file__).resolve().parents[2] / "aot"
