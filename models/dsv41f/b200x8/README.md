# models/dsv41f/b200x8

DeepSeek-V4.1-Flash (checkpoints 1017 and 1214) on NVIDIA B200 (SM100): a Rust host engine
that runs DeepInfer's device kernels (DeepGEMM, FlashMLA, DeepSelect, TileLang
exports) through a C++/CUDA shim. The delivered tree, the build and the runtime
contain no Python.

- Third-party components, their pinned commits and licenses: `vendor/README.md`
  and each component's `PIN` file.

This directory is a **separate Cargo workspace**, not a member of the root
workspace. Without nvcc (CPU-only sandboxes) `ds41f-ops` builds its declared
`IG_NO_CUDA` path and the shim builds a mock backend for unit tests.
