# Vendored SGLang source (exact top-k)

| Source | Version | Here |
|---|---|---|
| `sglang/kernels/jit/csrc/` and `sglang/kernels/jit/include/` of the PyPI wheel `sglang-1.0.0` | release `1.0.0` | `csrc/`, `include/` |

Apache-2.0; `LICENSE` is the wheel's license file (the same file as `LICENSES/sglang.LICENSE`). The
files are unmodified: `csrc/deepseek_v4/topk_v2.cuh`, the two other kernel files the bridges include
and the `sgl_kernel` headers those include (the wheel's other headers are left out).

They are the top-k kernels of DeepSeek sparse attention. `cuda/pro_r1/pro_c4_paged_metadata.cu` and
`cuda/pro_r1/pro_c4_nonpaged_long_topk.cu` compile against them with `-DSGL_TOPK_MODE=1` (SGLang's
default `SGLANG_TOPK_V2_MODE`, exact: the selected values equal `torch.topk`'s) for the libraries that
`[scheduler] long_exact_topk` loads (on by default); with `false` the workers load the libraries
compiled over SGLang 297e54f's kernels.
The recipe is `scripts/dsv4/pro-exact-topk-build.py`.

## Checksums (sha256)

- `77168812edde134a14d98f9b6a24a140cf391c5c101addf07e716c7b02270227`  `csrc/deepseek_v4/paged_mqa_metadata.cuh`
- `e326e4c4b83dbce5e0eaa55256bcd796a8e6d71e80bd39a027b499a8dc84c957`  `csrc/deepseek_v4/topk_v2.cuh`
- `1b3d2461ddc82190655c53fbb1ea4c38b44fb811284d1facc6318085af808a13`  `csrc/occupancy/cluster_probe.cuh`
- `5bab56d2578d151d3224994eeeae0abb939c26a1ac1e84205a1c942dab9cd605`  `include/sgl_kernel/bits.h`
- `9c37a9906a8506b197dc950204afe24b74eab1234eb216f21262b4b32fa12974`  `include/sgl_kernel/deepseek_v4/topk_impl.cuh`
- `06a5e6d214de3a01bf233d4f40cea2c27e12f02dc3b370a5bb6ff39364d773bc`  `include/sgl_kernel/math.cuh`
- `50080505e3171725ec5dc2d68c74b123f1b049da2321bed6f9ad239e887e50a8`  `include/sgl_kernel/ptx/barrier.cuh`
- `1f989a2dee7a32ab519eeb49adf407c5e4054195faa77aa92ce4211343973213`  `include/sgl_kernel/runtime.cuh`
- `300026cbeeabe03b10b0c46b70e2e85b19a743cbe9ff462faa1dff4268cf806e`  `include/sgl_kernel/source_location.h`
- `7855ecda0dfcd8c9def90f559a57c5c47bbbe0ba85304d99bbc4857be6abec46`  `include/sgl_kernel/tensor.h`
- `692446727a0353f1eb0d7249f6564d2c79ee6c9066e2c61e2ab450014fb217b7`  `include/sgl_kernel/tile.cuh`
- `4c72b0892e8d003490bdab2633056172a674bc6a9689be552861564c7aaf8edc`  `include/sgl_kernel/type.cuh`
- `a3544ef1c0f803d2da1c08cdbd946b18f465aa83ce534a7ecba08f2493c8d019`  `include/sgl_kernel/utils.cuh`
- `fe54010a29dd4d65110bf4afe60ff91b0f37f3b9704bb5bae4f1086347d7e32d`  `include/sgl_kernel/utils.h`
- `d8a34fa6bdf7bce6c3d68345aa5cda97fa793187365a57767ce29a5625ecf7f1`  `include/sgl_kernel/vec.cuh`
- `264e64c3f386a70de938ed831f05f7a5f3c4b3ed9cfea58e1fbad433a8f860db`  `include/sgl_kernel/warp.cuh`
- `1495e1e757ef4d0925a2350563cf5754bb23c51701a8ec4fb3c5cdcbedae6747`  `LICENSE`
