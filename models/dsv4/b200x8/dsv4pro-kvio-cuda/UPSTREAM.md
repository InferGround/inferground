# Upstream provenance and deviation ledger

## Vendored, unchanged

| Source | Version | Here |
|---|---|---|
| SGLang `python/sglang/kernels/jit/csrc/kvcacheio/{hicache.cuh,hicache_tma.cuh}` | tag `v0.5.22`, commit `baa9befa381511cd4d56f83980951e5a45fffc6d` (byte-identical to the installed sglang 0.5.22) | `csrc/vendor/sglang/kvcacheio/` |
| SGLang `python/sglang/kernels/jit/include/sgl_kernel/` (the 12 headers the two kernels include) | same | `csrc/vendor/sglang/include/sgl_kernel/` |
| SGLang `python/sglang/kernels/aot/csrc/kvcacheio/transfer.cu` (sgl-kernel 0.4.9, matching the installed `sglang_kernel 0.4.9`), lines 52-341: the device half (`transfer_item_warp`, the offset functions, `transfer_page_head_kernel_impl`, `transfer_kernel_impl`); the file's sha256 is `b46994b2a5b0eb83a1b9e48689582d903cfd32f538322f903141229433ed4406` | tag `v0.5.22` | `csrc/vendor/sglang_aot/kvcacheio/transfer_device.inc` (those lines, unchanged) |
| apache-tvm-ffi headers (the 22 the kernels include) and `dlpack/dlpack.h` | `0.1.11` (as installed with sglang 0.5.22) | `csrc/vendor/tvm_ffi/include/`, with its `LICENSE` and `NOTICE` |

All are Apache-2.0. No vendored file is modified; their checksums are listed
below.

## InferGround code

`csrc/ig_kvio.{h,cu}` (C ABI), `src/lib.rs` (Rust API), `build.rs`,
`shapes.toml`, `tests/gpu_roundtrip.rs`.

| # | Deviation from upstream use | Reason |
|---|---|---|
| K1 | The tvm-ffi tensor front ends (`HiCacheKernel::run_one/run_all/run_*_mla`, `HiCacheTmaKernel::run_*`) are not called; `ig_kvio.cu` builds the same `HicacheKernelParams` / `HicacheTmaParams` they build and calls the same kernels, `LaunchKernel`, `HiCacheTmaKernel::launch`, `encode_src_map` and `units_per_row_magic` | The front ends' `TensorMatcher` checks need the tvm-ffi runtime library, which belongs to the Python package. Their shape checks are applied as plain conditions instead |
| K2 | `ig_kvio.cu` defines `TVMFFIEnvGetStream`, returning the caller's stream for the duration of one launch | Upstream's `LaunchKernel(..., DLDevice)` resolves the stream through tvm-ffi's environment; this is the only runtime symbol the reused code needs (`nm -u` shows no other) |
| K3 | Kernel choice is `ig_kvio_kernel_for`, mirroring `use_hicache_tma_kernel` and `_jit_hicache_module` (`sglang/kernels/ops/kvcache/hicache.py`): TMA for 16-byte-multiple rows on sm90+ when the page size divides into TMA chunks and shared memory fits, else the register kernel when built for the size | Same dispatch; `SGLANG_HICACHE_TMA_TRANSFER` defaults to on and is not an option here |
| K4 | Block quotas are fixed at upstream's CUDA defaults (TMA 4, register 2) and the register kernel uses upstream's default unroll | Upstream callers do not override them; the register kernel takes them as template parameters |
| K5 | Register-kernel row sizes are instantiated at build time from `shapes.toml` (multiples of 128 only, upstream's `_tiles_across_lanes` on CUDA) instead of JIT | Build-time generation for the actual shapes (C3/C4); the TMA kernel takes the row size at run time |
| K6 | One build targets one architecture (`IG_CUDA_ARCH`, default `100a`, `-DSGL_CUDA_ARCH=1000`) with upstream's JIT flags `-std=c++20 -O3 --expt-relaxed-constexpr` | The vendored headers assert the device pass matches `SGL_CUDA_ARCH` |
| K8 | `ig_kvio_kernel_for` never picks TMA for rows wider than one 32 KiB stage | `HiCacheTmaKernel::launch` rejects them; upstream's selector never sees such rows because whole-page pools (`DeepSeekV4PagedHostPool`, `can_use_jit = False`) move through sgl-kernel's item kernels |
| K9 | Whole-item copies (`ig_kvio_transfer_items`) launch sgl-kernel's `transfer_kernel_impl` through a launcher written after `transfer_kv_launcher`: the same checks (int64 indices, item size a multiple of 8), grid (`items_per_warp = ceil(n / (block_quota * warps))`) and CUDA defaults (block quota 2, 32 warps per block), with raw pointers and the caller's stream instead of `at::Tensor` and torch's current stream. Any pairing of layer-first, page-first and layer-table addressing is accepted (upstream instantiates a subset of the same templates) | The torch launchers need libtorch; the device code is reused verbatim |
| K7 | Not carried: the page-unified load-back, the staged write-back kernel, `transfer_mamba.cuh`, `hisparse*` | No backend uses those layouts; add when one does |

## Checksums (sha256)

- `5bab56d2578d151d3224994eeeae0abb939c26a1ac1e84205a1c942dab9cd605`  `csrc/vendor/sglang/include/sgl_kernel/bits.h`
- `73e182466976d821f8ad89017fd2492c50ea456d5e7007d4e869cb6730568477`  `csrc/vendor/sglang/include/sgl_kernel/math.cuh`
- `17e0aa119ce7307f36ce9745f8a311ac29d67aacd442814230d983124e500b8a`  `csrc/vendor/sglang/include/sgl_kernel/mbarrier.cuh`
- `d7c161d2d9eb60cef3b5fc98220487a0f234bfb0e2e7e43a73fad672a8c31642`  `csrc/vendor/sglang/include/sgl_kernel/runtime.cuh`
- `300026cbeeabe03b10b0c46b70e2e85b19a743cbe9ff462faa1dff4268cf806e`  `csrc/vendor/sglang/include/sgl_kernel/source_location.h`
- `c66eba28e0f7661711947309c12014d2e880025c7d91ff8a7ac544d4ece60ce2`  `csrc/vendor/sglang/include/sgl_kernel/tensor.h`
- `692446727a0353f1eb0d7249f6564d2c79ee6c9066e2c61e2ab450014fb217b7`  `csrc/vendor/sglang/include/sgl_kernel/tile.cuh`
- `4c72b0892e8d003490bdab2633056172a674bc6a9689be552861564c7aaf8edc`  `csrc/vendor/sglang/include/sgl_kernel/type.cuh`
- `d7e858444067635f6d52f3958be4341e35e5bd0bc6437a21b085ce1a1b2218b9`  `csrc/vendor/sglang/include/sgl_kernel/utils.cuh`
- `68cd3ec640f9ceaf66f46be99b1e025c2a70dde32ea95ce462a1558af78d3515`  `csrc/vendor/sglang/include/sgl_kernel/utils.h`
- `11224cc483b7fbc93e2bcb1c2092715d80f1fa645920f4c82ee0e1d45a4eb551`  `csrc/vendor/sglang/include/sgl_kernel/vec.cuh`
- `264e64c3f386a70de938ed831f05f7a5f3c4b3ed9cfea58e1fbad433a8f860db`  `csrc/vendor/sglang/include/sgl_kernel/warp.cuh`
- `a5ba675a076689051c27c88cc2a9aa87eed2b0948cab064c67aced698eaa6e92`  `csrc/vendor/sglang/kvcacheio/hicache.cuh`
- `027f0dc64ef82525038d36859b1d5a81f2c214fbbd87afca33a127af80341411`  `csrc/vendor/sglang/kvcacheio/hicache_tma.cuh`
- `a1d0dd82d836c1fdd2560ee10f48fad1ee317b29d60ffe577b1fc1d4a6ce211c`  `csrc/vendor/sglang_aot/kvcacheio/transfer_device.inc`
- `bb354d8b94589ad8817f2dff029d39a1133d217407f73679d0b0311c980e511f`  `csrc/vendor/tvm_ffi/LICENSE`
- `5181189219b74687e08884d813b8f98c874d0e4ba84eb7afc4bb350d22502c24`  `csrc/vendor/tvm_ffi/NOTICE`
- `62052bef24bd69bb7b52e95428f9e99bd7951783850c36c5f2a41e71fd63c2fc`  `csrc/vendor/tvm_ffi/include/dlpack/dlpack.h`
- `2b2bd80d47e07c6c849e7e93c959d126d716f45a3b93178be609f34527709123`  `csrc/vendor/tvm_ffi/include/tvm/ffi/any.h`
- `fe1db814c948105e825fdbb07b8d738b7890798a2b8a5ca6b63ff2eb3a09400f`  `csrc/vendor/tvm_ffi/include/tvm/ffi/base_details.h`
- `9c4010e4d6a321fb6749d3f8c5fba0d5b40ab504b3227b418d16aaadad47a6ca`  `csrc/vendor/tvm_ffi/include/tvm/ffi/c_api.h`
- `d5f63f6a7100fe680cc19011dda172fda22da567ce3b758da9a1457f11c6940d`  `csrc/vendor/tvm_ffi/include/tvm/ffi/container/array.h`
- `1e8023107b3f0ae38f9f022df7cc09901e65e0b5270fe61b2350d455670032f5`  `csrc/vendor/tvm_ffi/include/tvm/ffi/container/container_details.h`
- `a21dab0e87b93bcb45e6a7c93373ca95aff9a87fa8470720b39c65401b6cb44f`  `csrc/vendor/tvm_ffi/include/tvm/ffi/container/seq_base.h`
- `fffc4d3f6f8150ff1208efbebeb5b866b004b442adcecdcee844bc04e7b36718`  `csrc/vendor/tvm_ffi/include/tvm/ffi/container/shape.h`
- `ecd08135109c2391c7247e3ab1744b97985c9ab287c148d810639f59b7276f0a`  `csrc/vendor/tvm_ffi/include/tvm/ffi/container/tensor.h`
- `9ab33b0bc7b8d13f13d62c244337a930b31996433d77d0da6a1548dd7c6702e7`  `csrc/vendor/tvm_ffi/include/tvm/ffi/dtype.h`
- `1d20ae0a24a6dd558e0b8877631aeb8ad2f4eda31860a8a3ddeccbe63abcb115`  `csrc/vendor/tvm_ffi/include/tvm/ffi/endian.h`
- `37c5b6747b0f8f4b4fb3db48410492236ebaa00edabd9a0fcabb9b3b3ded2f5b`  `csrc/vendor/tvm_ffi/include/tvm/ffi/error.h`
- `70614e2cffa8d61f42cff5d4b19c5523255835d82e718aada7d68cc0f281576f`  `csrc/vendor/tvm_ffi/include/tvm/ffi/expected.h`
- `afca6fcd61cc385772c7bd0aef1d75b41195e40ed50075be9f7166dbeed6b0c9`  `csrc/vendor/tvm_ffi/include/tvm/ffi/extra/c_env_api.h`
- `36267b0c8d604e944500c1fba163d398736bb389c1415bae9b6849957619115d`  `csrc/vendor/tvm_ffi/include/tvm/ffi/extra/cuda/base.h`
- `97376eb35a262a3f87c40663b1900ea712e6864d51af8e0d5d672af2371e59da`  `csrc/vendor/tvm_ffi/include/tvm/ffi/extra/cuda/device_guard.h`
- `42dd75a992d4fc9b5216709a5e115c6af91270843a7ab63cc3e9b6ba3d5a1236`  `csrc/vendor/tvm_ffi/include/tvm/ffi/function.h`
- `fb7f741036bb278bbad760b9e81340d2e9ffef32387ac716dc021f9e4aba694f`  `csrc/vendor/tvm_ffi/include/tvm/ffi/function_details.h`
- `1f5c24dd5c740645606bb4bc39f066b44b5a9d244334399d9fb37006c460d9d4`  `csrc/vendor/tvm_ffi/include/tvm/ffi/memory.h`
- `b1c98cf2f0e9e4c1b347b1aea09013f48f6dd75f26459290d382b647d17f8d34`  `csrc/vendor/tvm_ffi/include/tvm/ffi/object.h`
- `b5f9abccb7d7ddecea36fa850457296b7cb5002cd0b9002450c2e24934cf9987`  `csrc/vendor/tvm_ffi/include/tvm/ffi/optional.h`
- `1661c3d6fe73891a80aed865bbbf85e90278ea037e029ba117560259d142fbab`  `csrc/vendor/tvm_ffi/include/tvm/ffi/string.h`
- `bd6a81abed03b66ca326769b048360a09f6d564347056a96c98e3cade1954ee3`  `csrc/vendor/tvm_ffi/include/tvm/ffi/type_traits.h`
