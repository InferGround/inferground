# vendor/DeepJIT-deepep (the DeepEP pin, headers only)

- Upstream: https://github.com/deepseek-ai/DeepJIT, commit `cba802df081985141eeee36803685775c183a047`
  (see `PIN`).
- Source: DeepEP `93eb6eb2` `third-party/deep_jit` submodule (DeepInfer `vendor/DeepEP`, DeepInfer
  `774ce244`).
- Contents: **`include/` only** (header-only use); nothing is compiled from this tree on its own.
  No modification (the tree is identical to DeepInfer `774ce244`'s `vendor/DeepEP/third-party/deep_jit/include`).
- License: MIT. The submodule checkout carries no license file; `LICENSE` is the upstream DeepJIT
  license copied from `../DeepJIT` (same repository, byte-identical, Copyright (c) 2026 DeepSeek).
- Used by: `ds41f-engram-abi/build.sh` only (DeepEP's `context.cpp`, `driver.cpp` and
  `engram.hpp` include these headers).

Why a second copy: `../DeepJIT` is the DeepGEMM pin `2efdab42`. Against it four headers differ
(`backend/ascend/options.hpp`, `backend/cuda/driver.hpp`, `utils/gil.hpp`, `utils/lazy.hpp`), and
DeepEP builds against its own pin.
