# P6 ViT CPU oracle (Hy4 image path)

Test tooling only: nothing here is part of the engine or of a release asset. It computes Hy4's
vision tower on the CPU as a float64 truth and as two BF16 emulations, so that the single-GPU
layer-by-layer lease L1 can be judged against criteria fixed before its data, with every
deliberate-error control measured at real size first.

Reference: vLLM 5790aa81 (paths below are relative to the vLLM repository root) and the
Hy4-FP8 checkpoint (revision d063b585). The oracle reads only the 649 `vit.*` tensors (2.30 GiB,
by name through `safetensors.safe_open`); the language model is never read.

## Files

| File | What |
| -- | -- |
| `vit_oracle.py` | the oracle: config checks, weight loading, preprocessing mirror, forward in three modes, controls, metrics, token grid, mRoPE record |
| `vit_oracle_cli.py` | `headers`, `run`, `summarize`, `propose`, `judge`, `compare-index` |
| `vit_oracle_selftest.py` | self-test without the checkpoint (about a minute); `--ckpt` adds the header check |
| `synth_images.py` | the deterministic synthetic images (integer arithmetic only; no photos) |
| `vllm_check.py` | cross-check against vLLM's own processor and vision module, run on the CPU |

## Running

Requirements: Python 3 with `torch`, `numpy` and `safetensors` (`vllm_check.py` needs an
environment with vLLM at the pinned commit; it only reads and runs it). On the B200 host every
command goes through `scripts/hy4/cpu-only.sh` (no GPU, nice 19, recorded process group); keep it
to 16 threads (`HY4_CPU_ONLY_CPUS` with 16 cores, `--threads 16`).

Paths come from arguments or the environment:

| Variable | Argument | Meaning |
| -- | -- | -- |
| `HY4_P6_CKPT` | `--ckpt` | checkpoint directory (config.json, processor_config.json, safetensors index and shards) |
| `HY4_P6_OUT` | `--out` | output directory (several GiB for the standard run; keep it off the root partition) |
| `HY4_P6_CKPT_REV` | `--ckpt-rev` | checkpoint revision recorded in the manifest |

```
python3 -I vit_oracle_selftest.py [--ckpt $HY4_P6_CKPT]
python3 -I vit_oracle_cli.py run --images A,B,C --control-modes f64,emu_ours
python3 -I vit_oracle_cli.py summarize [--all] [--proj-stages merger.out,block.00.out]
python3 -I vit_oracle_cli.py propose --factor 4 --write criteria.json
python3 -I vit_oracle_cli.py judge --criteria criteria.json
python3 -I vit_oracle_cli.py compare-index RUN1/index.json RUN2/index.json
python3 -I vllm_check.py --out DIR [--image A]
python3 -I synth_images.py --out DIR [--png]
```

## Images

| Name | H x W | After smart_resize | Grid (patches) | Pads rows x cols | Prompt span |
| -- | -- | -- | -- | -- | -- |
| A | 384 x 512 | unchanged | 24 x 32 (768) | 12 x 17 = 204 | 206 |
| B | 1024 x 1024 | unchanged | 64 x 64 (4096) | 32 x 33 = 1056 | 1058 |
| C | 800 x 1100 | 800 x 1088 | 50 x 68 (3400) | 25 x 35 = 875 | 877 |

The span is start 120118, rows x cols pads 120120, end 120119; rows = H/32, cols = W/32 + 1
(the newline column). The images are generated at run time; the run records their sha256.

## What is computed, step by step

| Step | vLLM | Oracle |
| -- | -- | -- |
| smart_resize (factor 32, 4096..4194304 pixels from processor_config.json) | `vllm/transformers_utils/processors/hy_v4.py:35-54,109-121,146-153` | `smart_resize` |
| resize: unchanged if the size is unchanged, else antialiased bicubic (a = -0.5), LANCZOS replaced by BICUBIC | `hy_v4.py:117-118,154-156`; transformers `TorchvisionBackend.resize`; torchvision `resize_image` | `aa_bicubic_matrix`, float64, clamp, round half to even |
| rescale and normalise fused: (x - 127.5) / 127.5 in float32 | `hy_v4.py:163-165`; transformers `rescale_and_normalize` | float64, then float32 (equal by the double-rounding bound) |
| patchify: row-major patches, element c*256 + y*16 + x | `hy_v4.py:57-72,166-169` | `patchify` |
| pixels to BF16 | `vllm/model_executor/layers/fusion/mm_input_norm.py:202-217`, `vllm/models/hy_v4/nvidia/vision.py:356-358` | the truth runs on these BF16 values |
| patch embedding, Conv2d(3, 1536, 16, s16, bias) | `vision.py:136-152` | GEMM with weight.reshape(1536, 768) |
| position embedding: weight[1:], bilinear, align_corners False, scale_factor (h + 0.1)/128 | `vision.py:143-145,154-178,183` | `position_embedding` (see the CUDA rule below) |
| 40 blocks: LN, q/k/v with bias, 16 x 96 non-causal attention, o_proj, LN, fc1, exact GELU, fc2 | `vision.py:32-128`; GELU `vllm/model_executor/layers/activation.py:350-375,795` | `block`, `attention` |
| merger: RMSNorm, Conv2d k2 s2, GELU, Conv2d 1x1, newline column at the end of each row | `vision.py:192-279` | `merger`, convolutions as GEMMs over the weight's (c, ky, kx) order |
| token grid and span | `hy_v4.py:386-406,517-520`, `vllm/models/hy_v4/nvidia/mm_preprocess.py:259-265` | `token_grid`, `token_expansion` |
| mRoPE positions (record only) | `vllm/models/hy_v4/nvidia/vl_model.py:247-338` | `mrope_positions` |

### Modes

- `f64` (truth): every step in float64 on the checkpoint's BF16 weights and the BF16-rounded
  pixels; nothing else is rounded.
- `emu_vllm`: float32 arithmetic (float32 accumulation), rounded to BF16 where vLLM's BF16 path
  lands a tensor: every linear output (bias inside, one rounding), the conv outputs and then
  their bias add (two roundings: PyTorch's `_convolution` adds the bias after `cudnn_convolution`, `aten/src/ATen/native/Convolution.cpp` on PyTorch main; not checked against the 2.14 binary), the residual
  adds, LayerNorm and GELU outputs, attention with the probabilities rounded to BF16 before P.V
  and a float32 row sum (as flash attention does), the native RMSNorm's two roundings
  (`vllm/ir/ops/layernorm.py:14-21`; native is the impl when the IR priority lists it, see
  `vllm/platforms/cuda.py:768-796`), the position embedding interpolated in float32 and rounded.
- `emu_ours`: as `emu_vllm`, rounded where the planned hy4 implementation rounds: bias, residual
  and position embedding fused into the GEMM epilogue (one rounding), single-rounding norms.

### Position embedding on grids with one side of 128 patches

torch's CPU bilinear kernel copies along a dimension whose size is unchanged, while its CUDA
kernel only copies when the whole size is unchanged (`upsample_bilinear2d_out_cuda_template`)
and otherwise interpolates with 1/s on both axes. For a grid with exactly one side of 128
patches (an image side of 2048 pixels) the two differ in most elements. The reference runs on
CUDA, so the oracle follows the CUDA rule there (written-out formula, `bilinear_reference`); a
128 x 128 grid is a plain copy on both. The `posgrid/*` dumps cover these grids.

## Outputs

`run` writes under `--out`:

- `index.json`: manifest (vLLM commit, checkpoint revision, sha256 of config.json and
  processor_config.json, digest of the 649 tensors, sha256 of these scripts, torch and numpy
  versions, threads), per-image info (sizes, grid, pads, timings, sha256 of the final outputs)
  and every array: file, dtype, shape, sha256 of the array's C-order element bytes (not of the
  `.npy` file).
- `<image>/input/`: `rgb_u8`, `resized_u8`, `pixel_values_f32` (the processor's dtype),
  `pixel_values_bf16` (the tower's input).
- `<image>/tokens/`: `span_ids`, `mrope_prompt_ids`, `mrope_positions` [3, L].
- `<image>/truth/`, `<image>/emu_vllm/`, `<image>/emu_ours/`: the stages below.
- `<image>/controls/<mode>/<control>/merger.out`.
- `posgrid/<h>x<w>/`: `truth`, `emu_f32`, `emu_bf16` position embeddings.
- `metrics.json`: every variant's distance from the truth per stage, and projections.
- `metrics/<image>__<variant>.npz`: the per-row relative L2 arrays per stage (offline judging).

dtypes: `float64`, `float32`, `bf16` (BF16 bit patterns stored as uint16: view as bfloat16),
`uint8`, `int64`. The truth is float64 for images of up to 1024 patches; for larger images it
is float32 except `embed.out`, `block.00.out`, `block.39.out` and `merger.out` (float64). The
emulations keep block intermediates only for images of up to 1024 patches.

### Stage names (all row-major, one row per patch or token)

| Stage | Shape | Content |
| -- | -- | -- |
| `embed.patch` | [P, 1536] | patch conv with bias |
| `embed.pos` (truth), `embed.pos_f32`, `embed.pos_bf16` (emulations) | [P, 1536] | interpolated position embedding |
| `embed.out` | [P, 1536] | input of block 0 |
| `block.NN.out` | [P, 1536] | output of block NN (00..39) |
| `block.NN.{ln1,q,k,v,attn,o_proj,resid1,ln2,fc1,gelu,fc2}` | [P, 1536] or [P, 6144] | blocks 00, 01, 20, 39; q/k/v/attn heads concatenated (column h*96 + d); `resid1` is x after the attention residual |
| `merger.rmsnorm` | [P, 1536] | |
| `merger.conv1`, `merger.gelu`, `merger.conv2` | [(h/2)(w/2), 6144] | channel last, row-major over the merged grid (vLLM's NCHW permuted) |
| `merger.out` | [rows * cols, 6144] | the embeddings that replace the pad tokens |

## Controls (deliberate errors)

| Name | Error |
| -- | -- |
| `c1_interp_scale_h_over_edge` | position scale factor h/128 instead of (h + 0.1)/128 |
| `c2_align_corners_true` | bilinear with align_corners True |
| `c3_pos_rows_drop_last` | position table weight[:-1] instead of weight[1:] |
| `c4_gelu_tanh` | tanh-approximate GELU (blocks and merger) |
| `c5_ln_eps_1e-6` | LayerNorm eps 1e-6 instead of 1e-5 |
| `c6_merger_k_order_unreordered` | merger 2x2 conv input gathered as (ky, kx, c) with the weight left in (c, ky, kx) |
| `c7a_newline_row_start`, `c7b_newline_missing` | newline column at the start of each row; or missing (token count rows x (cols - 1)) |
| `c8a_patch_inner_xy`, `c8b_patch_order_col_major` | each patch transposed (c*256 + x*16 + y); or patches in column-major order |
| `c9_heads_12x128` | heads split 12 x 128 (scale 128^-0.5) |

Controls run in `f64` (the measurement the criteria rule asks for) and, with `--control-modes`,
inside an emulation (the error plus BF16 noise, as a buggy implementation would show it).

## Metrics

Per stage, against the truth: `cos` over all elements; per row (patch or token) relative L2
`|y_i - t_i| / |t_i|` with p50, p99 (numpy linear percentile) and max; minimum row cosine; max
abs. Projection on control k: `alpha = <y - t, c_k - t> / |c_k - t|^2` (1 for the control,
about 0 for an error unrelated to it), measured at `embed.out`, `block.{00,01,20,39}.out` and
`merger.out`. Random BF16 noise has almost no component along one fixed direction of millions of
elements, so alpha can expose a systematic error that sits below the per-row noise.

English-only code (gate: `scripts/check-code-english.sh`); this README is documentation.

## Measured at real size (2026-11-28; vLLM 5790aa81, checkpoint d063b585)

BF16 noise of the two emulations against the truth, per-row relative L2 p99 / p50 and 1 - cos,
worst of A, B and C (full tables: `metrics.json`):

| Stage | p99 | p50 | 1 - cos |
| -- | -- | -- | -- |
| embed.pos_bf16 | 2.1e-3 | 1.6e-3 | 1.4e-6 |
| embed.out | 3.2e-3 | 2.9e-3 | 4.2e-6 |
| block.00.out | 2.9e-2 | 1.8e-2 | 7.2e-5 |
| block.20.out | 6.8e-2 | 2.5e-2 | 2.9e-4 |
| block.38.out | 2.7e-1 | 4.3e-2 | 2.1e-3 |
| block.39.out | 4.0e-1 | 2.4e-2 | 1.6e-3 |
| merger.out | 3.0e-1 | 5.1e-2 | 3.4e-3 |

The noise grows through the blocks and is concentrated in a few tokens (p99 far above p50).
vLLM's own module with its BF16 CPU kernels lands at the same level (image A, merger.out p99
0.19, p50 0.036, 1 - cos 1.1e-3), and its float64 build equals the truth to p99 5e-6 at
merger.out (embed.patch exactly; the rest is its float32 position interpolation and RMSNorm).

Controls (float64 and inside `emu_ours`, all three images): every control except c4 and c5 is
caught at the stage where it enters (embed.pos_bf16 for 1-3, embed.patch for 8, block outputs for
9, merger stages for 6 and 7) by at least 32 times a limit of 4 x the emulations' noise. c4 (tanh
GELU) stays below the noise per row (merger.out p50 1.1e-2 to 1.4e-2) but shows in the projection
at block.20.out: alpha >= 0.91 for the emulated control, |alpha| <= 0.09 for both emulations and
0.11 for vLLM's BF16 CPU module. c5 (LayerNorm eps 1e-6) moves merger.out by p50 1.2e-4, about
300 times below the noise, and its projection noise is of order 10 to 100: it cannot be judged
end to end on BF16 outputs; judge it in a unit test of the LayerNorm kernel on rows of variance
near 1e-5 (where eps 1e-5 against 1e-6 changes the output by about 35%).

Draft for L1 (`propose --factor 4`; S6 commits the final criteria before L1's data): every
judged stage within 4 x the emulations' worst p99, p50 and 1 - cos over A, B, C; c4 by
|alpha| <= 0.5 at block.20.out; the merger output's shape rows x cols; c5 in the unit arm only.
