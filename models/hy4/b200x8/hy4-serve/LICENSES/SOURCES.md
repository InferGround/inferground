# License texts of the Hy4 release assets kept beside the model

Verbatim texts packed into the `LICENSES/` directory of a `hy4-*` release asset (specs in `../assets/`)
that the repository's own `LICENSES/` does not carry. The other texts those assets carry are the
repository's (`LICENSES/SOURCES.md`).

| File | Project | Copied from | Upstream | SHA-256 |
|---|---|---|---|---|
| `hpc-ops.LICENSE` | Tencent/hpc-ops (its CUDA iHC, `src/iHC/iHC.cu`, compiled into the `ihc` asset's `libhy4_ihc_hpc.so`; the text also carries the BSD-3-Clause notice of the CUTLASS headers hpc-ops uses) | 4c3b3c9891d8f53d5d9c6b884006a8817cc69fec `LICENSE.txt` | https://github.com/Tencent/hpc-ops | `a55d9fa3d7cc23f33541ec9a770f8b5a5e184e6d96dae2a1cf58adb803bcaffb` |

| Asset group | Contents | License files in the asset | Notes |
|---|---|---|---|
| ihc | `libhy4_ihc_hpc.so` (hpc-ops' iHC behind InferGround's host shell) and its `manifest.json` | LICENSE, NOTICE, hpc-ops.LICENSE, cutlass.LICENSE, NVIDIA-CUDA-13.0-EULA.txt | Used only with `[scheduler] ihc_hpc` on (the default); built by `scripts/hy4/build-ihc-hpc.py` |
