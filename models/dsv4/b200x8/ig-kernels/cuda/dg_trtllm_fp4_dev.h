/* dg_trtllm_fp4_dev.h - device-side hooks of the trtllm-gen FP4 expert path.
 *
 * P2-M4. The library's host half (`dg_trtllm_fp4.cu`) is a host-only
 * translation unit so the CPU gate can build and run it without nvcc; the three
 * device kernels it needs live in `dg_trtllm_fp4_dev.cu` (nvcc) behind these
 * entry points. `dg_trtllm_fp4_dev_stub.cpp` provides them for the CPU gate, so
 * the host half is exercised -- including its refusal paths -- with no CUDA
 * toolchain and no GPU.
 *
 * Every entry returns 0 on success or a nonzero code (the CUDA error code
 * where one is available). None of them allocates, reads back or synchronises.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
#ifndef DSV4_DG_TRTLLM_FP4_DEV_H
#define DSV4_DG_TRTLLM_FP4_DEV_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Block-32 MX quantiser, f32 source -> E4M3 [rows, cols] plus one E8M0 byte per
 * (row, 32-element block) in the LINEAR [rows, cols/32] layout. The arithmetic
 * is p2m3's proven set (dg_trtllm_fp4_mx.h). */
int dg_trtllm_fp4_dev_quant(const void *x_f32, void *q, void *sf, int32_t rows, int32_t cols,
                            void *stream);

/* Tight padded-plan builder. Re-indexes the merged CSR (bounds | ids | counts)
 * into the trtllm-gen routeMap / ctaIdxXyTo* tables and rewrites the DG
 * masked-layout source-row table (padded row = expert * t_cap + i) into the
 * tight layout. Writes `stat[0..4]` = {real rows, sum counts, active CTAs,
 * total padded rows, call counter}. */
int dg_trtllm_fp4_dev_plan(const void *bounds, const void *ids, const void *counts,
                           const void *dg_src_row, int32_t experts, int32_t t_cap,
                           int32_t max_ctas, int32_t rows, int32_t top_k, int32_t tile_n,
                           void *route_map, void *cta_batch, void *cta_mn, void *nonexit,
                           void *total, void *out_src_row, void *row_live, void *stat,
                           void *stream);

/* GEMM1 self-dot bisect (one-shot, measurement only).
 *
 * Recomputes ONE output element of the fused gate|up GEMM in f64 on the device,
 * straight from the buffers the kernel consumed -- the E4M3 activation with its
 * block-32 E8M0 scales, the E4M3 weight image with its R128c4 scales -- and
 * compares it with the kernel's own C1 byte dequantised by the R8c4 output
 * scale. That separates "the kernel is fed the wrong bytes/layout" from "the
 * bytes themselves are wrong", which no host-only audit can do.
 *
 * `out[0]` = the kernel's activated, quantised value; `out[1]` = the reference
 * from the same bytes; `out[2]` = the raw C1 byte; `out[3]`/`out[4]` = the
 * reference `up` / `gate` dot products before the gated activation.
 */
typedef struct DgTrtllmFp4SelfDotArgs {
  const void *act_e4m3;
  const void *act_sf;
  const void *w1_e4m3; /* the w31 gate|up image, [experts * 2 * inter, hidden] */
  const void *w1_sf;   /* its R128c4 scales */
  const void *c1_e4m3; /* GEMM1's activated output, [rows_buf, inter] */
  const void *c1_sf;   /* its R8c4 scales */
  int64_t act_row;
  int32_t expert;
  int32_t channel;
  int32_t hidden;
  int32_t inter;
  int32_t padded_row;
  void *diag; /* int32[16] out: terms, non-finite, sf==255, code NaN, first bad term */
  int32_t nibble_swap; /* 0/1: which nibble of a packed FP4 byte is even k */
} DgTrtllmFp4SelfDotArgs;

int dg_trtllm_fp4_dev_selfdot(const DgTrtllmFp4SelfDotArgs *args, float *out, void *stream);

/* Probe arguments: everything the probe reduces, all device pointers. Sizes are
 * the launch's (`rows`) for the per-layer buffers and the prepare bound
 * (`rows_buf`) for the padded GEMM outputs.
 *
 * The probe is GRAPH-SAFE by construction: it only launches kernels that
 * accumulate into `counters` (a device buffer), so a captured step can carry it.
 * The single device-to-host copy happens in the engine's step epilogue, outside
 * every capture (the IG_PROF / AGRS drain pattern). */
typedef struct DgTrtllmFp4ProbeArgs {
  const void *act_e4m3;  /* [rows, hidden] */
  const void *act_sf;    /* [rows, hidden/32] linear E8M0 */
  const void *c1_e4m3;   /* [rows_buf, inter] GEMM1's C */
  const void *c2_bf16;   /* [rows_buf, hidden] GEMM2's C (the finalize's src) */
  const void *accum_f32; /* [rows, hidden] or null */
  const void *ref_f32;   /* [rows, hidden] or null: enables the DG comparison */
  const void *row_live;  /* [rows] int32, 1 = the plan mapped this receive row */
  int32_t rows;
  int32_t hidden;
  int32_t inter;
  int32_t rows_buf;
  int32_t reset; /* zero the counters first (first layer of a step) */
  float tol_abs;
  float tol_rel;
} DgTrtllmFp4ProbeArgs;

/* Reduce the real buffers (and, when ref_f32 is set, compare against it) into
 * `counters`, a device buffer of DG_TRTLLM_FP4_PROBE_COUNTERS int64 slots. */
int dg_trtllm_fp4_dev_probe(const DgTrtllmFp4ProbeArgs *args, void *counters, void *stream);

/* `stat` layout (12 int64): [0] sum of the per-expert counts (= pairs),
 * [1] padded rows, [2] active CTAs, [3] total padded rows, [4] plan calls,
 * [5] dedup skips (a slot the DG table leaves without a row), [6] out-of-range
 * source rows, [7] the `rows` this plan was built for, [8] live receive rows
 * (rows with at least one mapped slot), [9] the tight max CTAs, [10..11]
 * reserved. `rows` here MUST be the same value both GEMMs and the plan use; a
 * mismatch is what a measured run exposed. */
/* One device-to-host copy of `counters` (called from the step epilogue only).
 * Slot [1] (compared) is exact + within + over -- the denominator of the
 * tolerance check is the same population as its numerator, so the fraction
 * cannot be mis-scaled. Slot [22] is `within`. */
int dg_trtllm_fp4_dev_probe_read(const void *counters, int64_t *out, int32_t n);

#ifdef __cplusplus
}
#endif

#endif /* DSV4_DG_TRTLLM_FP4_DEV_H */
