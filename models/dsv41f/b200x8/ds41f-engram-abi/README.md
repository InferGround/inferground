# ds41f-engram-abi

`libd41f_engram_r11.so` is the C ABI the DSV41F engine loads for Engram row fetches (`DS41F_R10_NATIVE_ENGRAM_ABI`). It wraps DeepEP-V2's `EngramBuffer` and keeps its entry points and memory layouts, so the engine's Engram code is the same as with DeepEP's own fetch.

## Sources

| File | Role |
|---|---|
| `src/probe_r11.cpp` | The ABI (`d41f_engram_probe_*`): opens the communicator and `EngramBuffer`, plans and writes the table shards, fetches and waits. The hot path gathers rows directly from the eight intra-node storage segments, and SFs from the LSA-mapped SF shards, instead of using NCCL GIN RDMA gets. With `D41F_R11_ENGRAM_DI_FETCH=1` it launches the NVLink stand-in fetch kernel that the DeepInfer reference also uses on this host (below). |
| `src/gather.cu` | The direct row and SF gather (`D41F_R11_ENGRAM_DI_FETCH` unset). |
| cubin directories | The two Triton `_fetch_kernel` cubins (aligned and generic) are not in the source tree. With `D41F_R11_ENGRAM_DI_FETCH=1` the library loads `kernel.cubin` from `DS41F_R11_NATIVE_ENGRAM_FETCH_ALIGNED_DIR` and `DS41F_R11_NATIVE_ENGRAM_FETCH_GENERIC_DIR` at init and refuses one whose sha256 is not the pinned value. Source and rebuild script: `tools/dsv41f/engram-fetch/`. |
| `build.sh` | Builds the library from these sources and the pinned vendor trees. |

DeepEP's `csrc/kernels/comm/context.cpp` and `csrc/kernels/driver/driver.cpp` are compiled from `vendor/DeepEP` (93eb6eb2) unchanged. DeepEP builds against its own DeepJIT submodule pin `cba802df`, vendored headers-only as `vendor/DeepJIT-deepep`. `vendor/DeepJIT` is DeepGEMM's pin `2efdab42`, and four headers differ between the two pins.

## Build

```
DS41F_TORCH_DIR=<libtorch root> \
DS41F_NCCL_DIR=<unpacked nvidia-nccl-cu13 2.32.3 wheel>/nvidia/nccl \
DS41F_CUDA_HOME=/usr/local/cuda-13.2 \
DS41F_PY_INCLUDE=/usr/include/python3.12 \
models/dsv41f/b200x8/ds41f-engram-abi/build.sh <out-dir>
```

NCCL is the `nvidia-nccl-cu13` 2.32.3 wheel that `kernels.toml` pins. Its `libnccl.so.2` is byte-identical to the one in the reference runtime's overlay, which the reference launcher also preloads (`LD_PRELOAD`).

## Why the library links libpython

DeepEP's `context.cpp` takes the NCCL unique id through pybind11, and DeepJIT's `utils/gil.hpp` includes `Python.h`. Removing both would mean changing vendored host code, which this release does not do. The library therefore links `libpython3.12` and needs the Python headers to build.

## Verification

- **Exported symbols:** the library built by `build.sh` exports the same `d41f_engram_probe_*` entries and has the same `NEEDED` set as the library used for the measurements (`libd41f_engram_r11-65b245326865.so`), which was built with prebuilt `context.o` / `driver.o` objects and embedded the two cubins. The only differences in the dynamic symbol table are weak C++ template instantiations.
- **Token output:** an official run with the rebuilt library must be token-identical to the reference.
