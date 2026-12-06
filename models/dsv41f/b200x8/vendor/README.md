# vendor — pinned third-party sources

All sources are vendored at the commits frozen in
each directory's `PIN` file (source, commit, license and local modifications).
Do not upgrade a component alone: FlashMLA's KV format and the checkpoint
quantization format move together.

| Directory | Repo | Commit | License | Python |
| -- | -- | -- | -- | -- |
| DeepGEMM | deepseek-ai/DeepGEMM | `1fc9c669` | MIT | stripped |
| FlashMLA | deepseek-ai/FlashMLA | `2e5429fc` | MIT | stripped |
| DeepEP | deepseek-ai/DeepEP | `93eb6eb2` | MIT | stripped |
| DeepSelect | deepseek-ai/DeepSelect | `bfa4507d` | MIT | stripped |
| DeepJIT | deepseek-ai/DeepJIT | `2efdab42` (DeepGEMM's submodule pin) | MIT | stripped |
| DeepJIT-deepep | deepseek-ai/DeepJIT | `cba802df` (DeepEP's submodule pin; headers only, for ds41f-engram-abi) | MIT | stripped |
| TileLang | tile-ai/tilelang | `0.1.15` (PyPI `ca021a34`) | MIT | stripped (C++ headers only) |

## Why Python is stripped

`models/dsv41f/b200x8` must contain no Python: the engine's build and runtime run no
Python, and nothing in them may depend on a Python environment. Only the C++/CUDA
sources needed by the build are kept. Upstream packaging, tests, docs and
wrappers are removed; `PIN` in each directory records the exact commit and
what was changed.

## Why four includes were rewritten

FlashMLA and DeepSelect include `<torch/extension.h>`, which pulls in
`Python.h`. The build must not depend on a Python development environment, so
those includes became `<torch/torch.h>` (same ATen API, no pybind). The change
is comment-level for the kernels we compile and is recorded in each PIN.

## Why some comment characters were replaced

The repository gate `scripts/check-code-english.sh` rejects CJK characters in
code files. A few upstream comments contain Chinese; those characters were
replaced by spaces. No code or identifier was changed (recorded in each PIN).
