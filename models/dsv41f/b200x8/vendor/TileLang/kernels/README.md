# Exported TileLang kernels (generated artifacts, no Python)

Generated offline on the B200 host from pinned `tilelang==0.1.15` (see
`../PIN`) with `fn.get_tir(...)` -> `tilelang.compile(target={"kind":"cuda",
"arch":"sm_100a"})`. No GPU was used: every variant is compiled with
`nvcc --cubin -gencode arch=compute_100a,code=sm_100a`, and the manifests record
the resulting `arch = sm_100a` line.

| directory | content |
| -- | -- |
| `w4a/` | 14 factories / 32 variants (W4a metadata + index), 172 formula checks |
| `w4bcd/` | 29 factories / 51 variants (W4b, W4c, W4d, plus `convert_kv_index`), 51/51 nvcc rc=0 |
| `w5v06/` | Two vision-tower kernels from the same pinned wheel: the 2D rotary with the four-segment column order the tower uses, and SwiGLU. The SwiGLU half order is not a convention here - it was read from the wheel's own indexing (gate is the left half) - and the manifest records it, because a swapped half would look like a precision problem. |
| `w6engram/` | The engram gate, two variants for the presence or absence of the image-token mask. Its launch is persistent in a way worth knowing: the second grid dimension is four times the SM count, baked in at export, so a device with a different SM count needs a re-export. The shared-memory size hides behind a spurious trailing slot on the stack and had to be reverse-solved, which is the fourth time that pattern has appeared in this port. |
| `w6norm/` | Twelve `norm` variants at the layer's widths. The first pair is `d = 5120` (bf16+residual and fp8+ue8m0 scale factors), because the W4b export baked 4096 into the kernel and into the ABI check itself; structurally identical to the 4096 variants (same 128 threads, same 512 bytes of dynamic shared memory, same flags), and that shared-memory figure was cross-checked against the ABI's own variant table. The last two are the round-4 fused pair (`d5120_fp8_ue8m0_npc32_rm_origin`, `d1280_fp8_ue8m0_npc32_rm_origin`): fp8 + row-major packed ue8m0 scales + the bf16 pre-cast value in ONE launch, the reference's `return_bf16=True, **cast_kwargs` spelling (`hc.py:360-364`), at 128 threads/512 B and the 1280 family's 32 threads/0 B. Their launch geometry and 11-parameter signature (`sf_stride_b` present because the row-major sf batch stride is a runtime symbol) were read back from the generated host stack and manifest. |
| `w5g1/` | The six mHC kernels from `tile-kernels==2.1.0` (wheel sha256 `df3ddffc...`), exported offline with the pinned tilelang. Two of them need dynamic shared memory (8192 and 20480 bytes) and their manifests record the full host stack because the tail slot would otherwise read as zero. All six are pure kernels: the twenty sinkhorn iterations are unrolled inside the kernel, not driven from Python, so the runtime surface is one dynamic extent each. |
| `w5v/` | 2 vision variants at the geometry V4.1 actually uses: `hidden=5120` and `batch_downsample ratio=3/dim=1024/no-downsample`. The earlier W4d exports were at 4096 and 2/128, which the model never calls, so those two entries were verified against the wrong variants; these replace them for the vision tower. Both have zero dynamic shared memory, and the manifests carry the full host stack for reconciliation. |

Each `<entry>/<variant>/` holds `kernel.cu`, `host.c` and `manifest.json`. The
manifest is the contract for a launcher:

- `symbols` in `.cu` order, which is outputs first;
- `host_c_authoritative` (`raw_launch_stack`, `grid`, `block`, `smem`) plus
  `grid_confidence`. Read the host side when the confidence is low: several
  kernels carry no `__launch_bounds__`, so the anchor method degrades and the
  parsed grid is truncated to the axes the kernel actually uses;
- `injected` (values the exporter had to supply, e.g. the SM count for a grid
  dimension) with their codegen impact stated;
- sha256 per artifact.

Two variants were flagged by the exporter's self-check and cleared here after
reading the artifacts: `confidence_head_fused_tl/e2048_r64_m1` does carry the
`x1` markov operand (the check compared the wrong signature), and
`remap_draft_topk_tl/topk64_v4096` legitimately never sees `vocab_size` in device
code or host assertions.
