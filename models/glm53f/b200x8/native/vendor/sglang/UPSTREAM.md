# Vendored SGLang source (prefill kernel group)

| Source | Version | Here |
|---|---|---|
| SGLang `python/sglang/kernels/jit/csrc/elementwise/activation.cuh` | tag `v0.5.22`, commit `baa9befa381511cd4d56f83980951e5a45fffc6d` | `csrc/elementwise/activation.cuh` |

Apache-2.0; `LICENSE` is SGLang's license text at that commit (the same file as
`LICENSES/sglang.LICENSE`). The file is unmodified.

It is the SiLU-and-multiply kernel of the prefill group's `libactivation.so`, which
`native/r5_deepgemm/activation_interleaved.cu` includes to build
`libactivation_interleaved.so` (Mega MoE verify's interleaved gate/up columns). The other
headers that file includes are SGLang's `sgl_kernel/` and apache-tvm-ffi's, from the same
release, vendored in `models/glm53f/b200x8/glm53f-kvio-cuda/csrc/vendor/`. The recipe is
`glm53f-serve/tools/build-prefill-modules.py`.

## Checksums (sha256)

- `1f2274f0fab1538a632869ab2f857a6ddc42dfbd8ba56bf5c26adbeb6289a0f3`  `csrc/elementwise/activation.cuh`
- `1495e1e757ef4d0925a2350563cf5754bb23c51701a8ec4fb3c5cdcbedae6747`  `LICENSE`
