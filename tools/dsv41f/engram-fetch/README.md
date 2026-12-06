# engram-fetch

Source and rebuild script for the two Engram fetch cubins that `libd41f_engram_r11.so` loads when `D41F_R11_ENGRAM_DI_FETCH=1` (the adopted DSV41F configuration).

## What this is

DeepEP-V2's Engram fetch issues every row read as an NCCL GIN RDMA get, also between GPUs of one node. On a host without a usable RDMA NIC per GPU those reads are slow. `r11_nvl_engram.py` is the NVLink stand-in written for that case in round 11: every rank keeps its shard of each Engram table in symmetric memory, and a Triton kernel (`_fetch_kernel`) gathers rows and scale factors over NVLink into buffers with DeepEP's layouts. The DeepInfer reference runs on this host use the same module. The DSV41F engine does not run Python: it loads the kernel's cubins and launches them from `models/dsv41f/b200x8/ds41f-engram-abi`.

## Files

| File | Role |
|---|---|
| `r11_nvl_engram.py` | The stand-in module, unchanged (sha256 `08ac6abf…`). Only `_fetch_kernel` is compiled here. |
| `regenerate.py` | Compiles `_fetch_kernel` into the two cubins the engine loads. |

## Rebuild

Triton 3.8.0, CPU only:

```
TRITON_DISABLE_LINE_INFO=1 CUDA_VISIBLE_DEVICES= python3 tools/dsv41f/engram-fetch/regenerate.py OUT_DIR
```

It writes:

| Cubin directory (environment variable of the same name) | sha256 of `kernel.cubin` | Specialization |
|---|---|---|
| `DS41F_R11_NATIVE_ENGRAM_FETCH_ALIGNED_DIR` | `10880445e97baff8f4f9b05d4b8124379a920552d9b8f0365801c151c2a63779` | every pointer 16-byte aligned; `num_entries`, `rows_per_rank` and `sf_hidden_stride` divisible by 16 |
| `DS41F_R11_NATIVE_ENGRAM_FETCH_GENERIC_DIR` | `b6e28a7ab21663c6d18e0543ad8c0e2796f0e83bba7dafb745bfb83f45c21d28` | every pointer 16-byte aligned; `rows_per_rank` divisible by 16 |

Both use `ENTRIES=24`, `ROW_WORDS=32`, `NSF=2`, `BLOCK=64`, 4 warps, 3 stages, target sm_100. The library picks the aligned one when the call's entry count and SF stride allow it, as Triton's launcher does.

The library refuses a cubin whose sha256 is not the one above.

## Verification (2026-11-19, this host)

- Two rebuilds with separate empty Triton caches gave byte-identical cubins.
- Their SASS is identical to the cubins the DeepInfer reference's own Triton cache holds (`a3d322c6…` aligned, `27082f94…` generic). Those two differ from the rebuilt ones only in embedded line information, which carries the path of the source file they were compiled from; `TRITON_DISABLE_LINE_INFO=1` leaves it out.
