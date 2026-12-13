# PyTorch ATen snapshot (R1 S3a reference semantics)

- Upstream: pytorch/pytorch, commit `5c4886908584029761b579af026dcfb627c84070`
  (`torch.version.git_version` of torch 2.14.1+cu130 in the SGLang 0.5.23 venv).
- License: BSD-3-Clause. `LICENSE` and `NOTICE` were copied unmodified from the same commit.
- Integrity: `SNAPSHOT.json` records the sha256 and git blob sha1 of every file. All 88 files match the
  commit's tree (29 for S3a, 16 more for S3b, 1 more for S3b-3, 8 more for S4c, 2026-12-05, 3 more for R3 G2 A1, 2026-12-06, 5 more for R3 G2 A2, 2026-12-07, 19 more for R3 G8a audio VAE encoder, 2026-12-07; 7 more for R3 G8b C-2 VAE-encoder glue launches (ATen/cuda/detail/OffsetCalculator.cuh, ATen/cuda/detail/IntegerDivider.cuh, ATen/core/Array.h, ATen/TensorIterator.cpp, ATen/detail/FunctionTraits.h, c10/macros/Macros.h, torch/headeronly/macros/Macros.h; raw.githubusercontent.com, each checked against the GitHub contents API blob sha of the commit), 2026-12-09; the S4c and R3 files were checked
  against the GitHub contents API blob sha of the commit). The files are byte-identical to upstream and none have been edited.
- Purpose: these files are the reference for the denoise-loop kernels in
  `../../cuda/h3-aten-kernels.cu` (S3a) and the decode kernels in `../../cuda/h3-aten-decode.cu`
  and the cuDNN replay in `../../cuda/h3-cudnn-conv.cpp` (S3b). The kernels reimplement only the ops and dtypes the SGLang
  denoise loop actually runs (R1 S3a, option A, approved 2026-12-05). The snapshot is not compiled.
- Build: `h3-aten-kernels.cu` and `h3-aten-decode.cu` build as its own object with `-prec-div=true -prec-sqrt=true -ftz=false`
  and without `--use_fast_math` (see `build.rs`, `mxh3_aten_dev`).

## Which kernel follows which file

| Kernel (h3-aten-kernels.cu) | Torch op in the loop | Reference files |
|---|---|---|
| `mxh3_aten_rms_norm_bf16` | `nn.RMSNorm` → `torch.rms_norm` (final layer, bf16, eps 1e-5) | `native/layer_norm.cpp`, `native/cuda/layer_norm_kernel.cu` (`vectorized_layer_norm_kernel`, rms branch), `native/cuda/block_reduce.cuh`, `native/cuda/MemoryAccess.cuh` |
| `mxh3_aten_cast_bf16_f32`, `mxh3_aten_cast_f32_bf16` | `.float()`, `.to(bf16)` | `native/cuda/Copy.cu`, `c10/util/BFloat16.h`, `c10/util/BFloat16-inl.h`, `torch/headeronly/util/BFloat16.h` |
| `mxh3_aten_silu_f32` | `F.silu` on f32 (time embedding), optionally followed by `.to(bf16)` | `native/cuda/ActivationSiluKernel.cu`, `OpMathType.h`, `c10/cuda/CUDAMathCompat.h` |
| `mxh3_aten_time_freqs` | `torch.exp(-ln(1e4) * arange / half)` | `native/cuda/BinaryMulKernel.cu`, `native/cuda/BinaryDivTrueKernel.cu` (division by a CPU scalar is multiplication by its reciprocal) |
| `mxh3_aten_time_sincos` | `t[:,None] * freqs`, `cat([cos, sin])` | `native/cuda/BinaryMulKernel.cu`, `native/cuda/UnaryGeometricCosKernel.cu`, `native/cuda/UnaryGeometricSinKernel.cu`, `native/cuda/Shape.cu` |
| `mxh3_aten_euler_f32` | Euler update with eta 0 (five f32 elementwise ops) | `native/cuda/BinaryMulKernel.cu`, `native/ufunc/add.h`, `native/cuda/BinaryMiscOpsKernels.cu`, `native/cuda/CUDALoops.cuh`, `native/cuda/Loops.cuh` |
| `mxh3_aten_copy_rows` | `index_select`, `index_copy_`, slice copies | `native/cuda/Indexing.cu`, `native/cuda/IndexKernel.cu`, `native/cuda/IndexKernelUtils.{cu,h}`, `native/cuda/KernelUtils.cuh`, `native/cuda/thread_constants.h` |
| `mxh3_aten_zero` | `zero_()` / `fill_(0)` | `native/cuda/FillKernel.cu` |

These ops are not reimplemented and keep their existing paths:
- The fp32 linears (time proj_in/out, video_out, audio_out, patch projs) call cuBLASLt with
  `EPILOGUE_BIAS`, using the same heuristic query torch makes.
- The bf16 adaLN projection goes through the S2 path.
- The indexed scale-shift is SGLang's Triton kernel, run as an S2 cubin.
- The all_gather is NCCL.

## S3b decode (ATen-semantics kernels only for the ops and dtypes the decode runs)

| Kernel / file | Torch op in the decode | Reference files |
|---|---|---|
| `mxh3_dec_weight_norm_f32` (h3-aten-decode.cu) | `weight_norm` (dim 0) of the vocoder convs, `_weight_norm_interface` | `native/WeightNorm.cpp`, `native/cuda/WeightNorm.cu`, `native/cuda/block_reduce.cuh` |
| `mxh3_dec_replication_pad1d_f32` | `F.pad(mode="replicate")` in upsample / lowpass | `native/ReplicationPadding.cpp`, `native/cuda/ReplicationPadding.cu` |
| `mxh3_dec_depthwise_conv1d_f32` | depthwise lowpass conv (groups = channels), torch's non-cuDNN path | `native/Convolution.cpp` (backend selection), `native/cuda/DepthwiseConv2d.cu` (generic kernel) |
| `mxh3_dec_add_channel_f32`, `mxh3_dec_mul_scalar_f32`, `mxh3_dec_add_f32` | conv bias add, `* ratio`, `/ scalar`, residual add | `native/ufunc/add.h`, `native/cuda/BinaryMulKernel.cu`, `native/cuda/BinaryDivTrueKernel.cu`, `native/cuda/CUDALoops.cuh` |
| `mxh3_dec_clamp_f32` | `clamp(-1, 1)` on the waveform, video denorm clamp | `native/cuda/TensorCompare.cu` |
| `mxh3_dec_exp_f32` | `torch.exp` (snakebeta parameters with `alpha_logscale`) | `native/cuda/UnaryOpsKernel.cu` |
| `mxh3_dec_cast_f32_f16`, `mxh3_dec_cast_f16_f32` | `.half()` / `.float()` around the f16 video convs | `native/cuda/Copy.cu`, `c10/util/Half.h`, `c10/util/Half-inl.h`, `torch/headeronly/util/Half.h` (device conversion is `__float2half` / `__half2float`, round to nearest even) |
| `mxh3_dec_tile_assemble_f32` | klvae `_assemble_tiles` / `blend`: `positions / extent` (device tensor / Python int), `1 - w`, `a * wa`, `b * wb`, `add_`, slice `copy_` (one fused pass, same per-element ops and roundings) | `native/cuda/BinaryDivTrueKernel.cu`, `native/cuda/BinaryMulKernel.cu`, `native/ufunc/add.h`, `native/cuda/CUDALoops.cuh` |
| `mxh3_dec_mul_channel_f32` | `latents * std.view(1, C, 1, ...)` (latent reverse normalisation; the `+ mean` is `mxh3_dec_add_channel_f32`) | `native/cuda/BinaryMulKernel.cu` |
| `mxh3_dec_frames_u8` | `(frames * 255).clamp_(0, 255).to(torch.uint8).permute(1, 2, 3, 0).contiguous()` (MP4 encoder input) | `native/cuda/BinaryMulKernel.cu`, `native/cuda/TensorCompare.cu`, `native/cuda/Copy.cu`, `c10/util/TypeCast.h` (float -> uint8 through int64) |
| `mxh3_dec_layer_norm_f32` | `F.layer_norm` (float, Welford) in the video decoder | `native/layer_norm.cpp`, `native/cuda/layer_norm_kernel.cu`, `native/cuda/block_reduce.cuh` |
| `mxh3_cudnn_conv` (h3-cudnn-conv.cpp) | every cuDNN convolution: same operation graph torch builds, engine id + knobs from the S3b ledger (no heuristics, no rewrite) | `native/cudnn/Conv_v8.cpp`, `native/cudnn/ConvShared.{cpp,h}`, `native/Convolution.cpp` |
| `mxh3_nnc_snakebeta` (h3-nnc-glue.cpp) | NNC-fused snakebeta; source and NVRTC options reused verbatim (`../torch-2.14.1-nnc/PROVENANCE.md`) | `torch/csrc/jit/tensorexpr/cuda_codegen.cpp`, `torch/csrc/jit/codegen/fuser/cuda/fused_kernel.cpp` |

## R3 G2 A1 vision tower (N1-N5, same scope as the S3b decode)

Three more files (2026-12-06, raw.githubusercontent.com at the commit; git blob sha checked against the GitHub
contents API at the same ref; total now 57): `native/cuda/ActivationGeluKernel.cu`, `native/cuda/UnarySignKernels.cu`,
`native/cudnn/MHA.cpp`. Kernels in `../../cuda/h3-aten-vision.cu` (same precise-flag object `mxh3_aten_dev`).

| Kernel / file | Torch op in the vision tower | Reference files |
|---|---|---|
| `mxh3_aten_layer_norm_bf16` (N1) | `nn.LayerNorm(1152 / 4608, eps 1e-6)` on bf16, bf16 weight / bias: `vectorized_layer_norm_kernel<BFloat16, float>` | `native/cuda/layer_norm_kernel.cu`, `native/layer_norm.cpp`, `torch/headeronly/util/BFloat16.h` |
| `mxh3_aten_gelu_tanh_bf16` (N2) | `F.gelu(approximate="tanh")` (GELUTanh) | `native/cuda/ActivationGeluKernel.cu` (Tanh branch), `c10/cuda/CUDAMathCompat.h` |
| `mxh3_aten_gelu_erf_bf16` (N3) | `nn.GELU()` (approximate="none") in the mergers | `native/cuda/ActivationGeluKernel.cu` (None branch) |
| `mxh3_aten_vision_rotary_bf16` (N4) | `q.float()`, `q * cos`, `chunk` / `neg` / `cat`, `* sin`, `+`, `.to(bf16)` (7 ops fused, same roundings) | `native/cuda/Copy.cu`, `native/cuda/BinaryMulKernel.cu`, `native/cuda/UnarySignKernels.cu`, `native/cuda/Shape.cu`, `native/ufunc/add.h` |
| `mxh3_aten_vision_rope_table` (N5) | `1 / (1e4 ** (arange(0, 36, 2) / 36))`, `outer`, `cos`, `sin` | `native/cuda/BinaryDivTrueKernel.cu`, `native/cuda/PowKernel.cu`, `native/cuda/Pow.cuh`, `native/cuda/UnaryFractionKernels.cu`, `native/cuda/BinaryMulKernel.cu`, `native/cuda/UnaryGeometric{Cos,Sin}Kernel.cu` |
| `mxh3_cudnn_conv` dtype 9 (G1) | patch-embed `F.conv3d` on bf16 (cuDNN v8 graph, compute float) | `native/cudnn/Conv_v8.cpp` (getConvDescriptor :126-127), `native/Convolution.cpp` |
| `mxh3_sgl_sdpa_bf16_v` (G2) | `F.scaled_dot_product_attention` under CUDNN_ATTENTION with V on its own strides | `native/cudnn/MHA.cpp` (build_graph: Q / K / V / O strides from each tensor) |

## R3 G2 A2 video-VAE encoder (N-GN and N-PAD, only the branches / forms the encoder runs)

Five more files (2026-12-07, raw.githubusercontent.com at the commit, fetched for the A2 survey; git blob sha recomputed
locally and checked against the GitHub contents API at the same ref; total now 62): `native/cuda/group_norm_kernel.cu`,
`native/group_norm.cpp`, `native/cuda/ReflectionPad.cu`, `native/ReflectionPad.cpp`, `native/PadNd.cpp`. Kernels in
`../../cuda/h3-aten-vae-enc.cu`, built with the same precise flags as `mxh3_aten_dev` but as its own one-file object
`mxh3_aten_vae_enc_dev` (no `--device-c`; see `build.rs`).

| Kernel / file | Torch op in the encoder | Reference files |
|---|---|---|
| `mxh3_aten_group_norm_f32` (N-GN) | `F.group_norm(x, 32, w, b, 1e-6)` on fp32 [1, C, 1, H, W] (TemporalIsolatedGroupNorm): RowwiseMomentsCUDAKernel<float, float> (512-thread BlockReduce branch only), ComputeFusedParamsCUDAKernel, `a * x + b` through launch_legacy_kernel<128, 2> | `native/group_norm.cpp`, `native/cuda/group_norm_kernel.cu`, `native/SharedReduceOps.h` (WelfordOps), `native/cuda/block_reduce.cuh` (BlockReduce), `native/cuda/CUDALoops.cuh` (legacy elementwise kernel), `c10/cuda/CUDAMathCompat.h` (rsqrt) |
| `mxh3_aten_reflection_pad3d_f32` (N-PAD) | `F.pad(x, (1,1,1,1,0,0) / (0,1,0,1,0,0) / (0,)*6, mode="reflect")` on contiguous fp32 [1, C, D, H, W] | `native/PadNd.cpp` (mode dispatch), `native/ReflectionPad.cpp` (meta checks), `native/cuda/ReflectionPad.cu` (reflection_pad3d_out_kernel, launch) |
| `mxh3_cudnn_conv` knobs LDGA / LDGC / CTA_COUNT / SPLIT_K_SLC / TILE_CGA_N | the 19 encoder `F.conv3d` plans (engines 48 / 58 / 73, from the A2 conv ledger) | `native/cudnn/Conv_v8.cpp`, `native/Convolution.cpp` |
| `mxh3_dec_tile_assemble_f32` kMaxTileAxis 8 -> 12 | klvae `_assemble_tiles` on fl2va canvases (up to 11 tiles per axis); arithmetic unchanged | as in the S3b table |

## R3 G8a audio VAE encoder (same scope as the S3b decode)

Nineteen more files (2026-12-07; total now 81). The kernel list, the launch counts and each op's reference files were
collected by H0b-1b on the GPU. No audio-encoder kernel is written yet; these files are its reference.

- How they were checked: every file was copied from the commit's codeload tarball and compared byte for byte with a
  second copy. 13 were compared with raw.githubusercontent.com copies fetched for the audio-encoder survey. 3 more
  (`aten/src/ATen/cuda/CUDABlas.cpp`, `torchgen/api/ufunc.py`, `torchgen/dest/ufunc.py`) were compared with copies
  fetched from raw.githubusercontent.com at the commit on 2026-12-07. The 3 `torch/_native` files were compared with the
  SGLang venv's installed torch. Git blob sha1 and sha256 were recomputed locally and match the survey's table.
- The files:
  - im2col conv1d path (cuDNN is off during the encode): `native/ConvolutionMM2d.cpp`, `native/cuda/ConvolutionMM2d.cu`,
    `native/cuda/im2col.cuh`, `native/NaiveDilatedConvolution.cpp`, `native/cuda/NaiveDilatedConvolution.cu`,
    `native/cuda/vol2col.cuh`.
  - GEMM wrappers: `native/cuda/Blas.cpp` and `aten/src/ATen/cuda/CUDABlas.cpp`. These record the arguments torch passes to cuBLAS / cuBLASLt. mxh3
    calls the same library with the same arguments and does not reimplement it. The ledger condition is nvidia-cublas
    version 13.1.1.3: `libcublas.so.13` sha256 `25cde43210854362…`, `libcublasLt.so.13` `1489aeb75d55ee55…`.
  - Math SDPA: `native/transformers/attention.cpp`, `native/cuda/SoftMax.cu`, `native/cuda/PersistentSoftmax.cuh`.
  - Mask and reduce kernels: `native/cuda/TriangularOps.cu`, `native/cuda/ReduceLogicKernel.cu`,
    `native/cuda/AdaptiveAveragePooling.cu`.
  - The generator of the `CUDAFunctor_add` / `CUDAFunctorOnSelf_add` functors: `torchgen/api/ufunc.py`,
    `torchgen/dest/ufunc.py`. The functors are generated at build time from `native/ufunc/add.h`; management treats them as
    native kernels.
  - torch's Triton override of `aten::bmm` for batched outer products: `torch/_native/ops/bmm_outer_product/{__init__,
    triton_impl,triton_kernels}.py`. Only T = 1 reaches it. It is not ported: the kernel is reused as an AOT cubin built
    with the same triton 3.8.0, see `../torch-2.14.1-triton/PROVENANCE.md`.

