/* dg_trtllm_fp4.h - C ABI for the trtllm-gen FP4 routed-MoE expert path.
 *
 * P2-M4. The prototype in proto/p2-m2-trtllm-bmm-abi.cu proved the route-(B)
 * invocation (vendored trtllm-gen cubins, no torch, no flashinfer, no ninja,
 * no python) and the numeric layer that feeds it (proto/p2-m3-mx-quant.h, now
 * promoted to cuda/dg_trtllm_fp4_mx.h). This header is the library form of
 * that path: a prepare/launch pair the engine calls from the short (batch)
 * lane behind IG_EXPERT_TRTLLM=1 (default off).
 *
 * WHAT THE ABI IS (exactly the proven one, unchanged):
 *   - the vendored `batchedGemm::KernelParams` parameter block, passed BY VALUE,
 *     17472 B (field span 17448 rounded up to the cubin's declared 64 B
 *     alignment). Built host-side by the vendored `setKernelParams`, never by
 *     hand.
 *   - the two pinned tactics from the vendored 3418-entry manifest:
 *       config[1293]  GEMM1 gate|up, MxE4m3 x MxE2m1 -> MxE4m3, swiGlu fused,
 *                     mSfLayoutA=R128c4  mSfLayoutB=Linear  mSfLayoutC=R8c4
 *       config[2742]  GEMM2 down,    MxE4m3 x MxE2m1 -> Bfloat16, no fused act,
 *                     mSfLayoutA=R128c4  mSfLayoutB=R8c4
 *     loaded from models/dsv4/b200x8/ig-kernels/vendor/flashinfer/0.6.16.post3/100a/
 *     cubins/... through the vendored header set (one file read, no network).
 *   - routeMap = token rows, one int32 per padded row of an expert's tile-N
 *     capacity block; ctaIdxXyToBatchIdx / ctaIdxXyToMnLimit per token-dim CTA;
 *     totalNumPaddedTokens and numNonExitingCtas as DEVICE values (the plan is
 *     built on the device, so a CUDA-graph replay re-issues it).
 *   - per-expert epilogue scalars (clamp 10, alpha 1, beta 0) for GEMM1;
 *     nullptr for GEMM2's (no fused act), exactly like flashinfer's runners.
 *   - R8c4 SfC for GEMM1 at the pinned extents: ceil(rows_buf/8) * (inter/32/4)
 *     * 32 bytes -- 38912 B at 64 tokens, 161792 B at 384 tokens for the
 *     production geometry.
 *
 * WEIGHT PREPARATION (host, at load): both GEMMs read their A rows in the
 * reference implementation's PRE-PERMUTED order, because both pinned tactics
 * set mUseShuffledMatrix=1 (GEMM1 config[1293], GEMM2 config[2742]) and the
 * reorder is the caller's job (vendored GemmOptions.h:998-1008/1013-1019,
 * BatchedGemmInterface.h:296-298). With `q = shuffleInv(p)` and
 * `shuffle(q) = 32*(q/32) + 8*((q%32)%4) + (q%32)/4`, physical row p of
 * expert g carries
 *     GEMM1:  q even -> the UP   role row q/2      (the two-sided / w3 half)
 *             q odd  -> the GATE role row (q-1)/2  (the silu half / w1)
 *     GEMM2:  q      -> the DOWN role row q        (its own tactic also sets
 *                      mUseShuffledMatrix=1 with mEpilogueTileM=128, so the
 *                      shuffle block is the same 32 rows; GEMM2's A rows are
 *                      pre-permuted by the same 32-row map even though it has
 *                      no fused act)
 * The GEMM1 pairing scored 384/384 bit-identical against flashinfer (P2-M4
 * parity, a measured run: prototype_vs_golden.w31
 * exact=786432/786432). Scales are re-emitted from the packed UE8M0 words into
 * R128c4 (both GEMMs' A). Row order in the image is
 * `image[p] = role.row(shuffle_row_inv(p))` for both GEMMs, with the destination
 * rows unchanged (so the R128c4 launch geometry is untouched).
 * `dg_trtllm_fp4_prepare` audits the permutation (bijection + the parity-derived
 * pairing expression + row/byte spot checks) and returns fnv1a64 checksums of
 * every image it uploads.
 *
 * ACTIVATION PATH: the receive rows are quantised on the device to E4M3 with
 * one E8M0 byte per 32-element block in the LINEAR [T, K/32] layout the routed
 * MxE4m3 path requires (see p2m3::check_activation_scale; the engine's packed
 * word buffer is rejected by layout even when its numel passes the launcher's
 * size heuristic).
 *
 * CAPTURE CONTRACT: every allocation, module load and cubin read happens in
 * `dg_trtllm_fp4_prepare`. `dg_trtllm_fp4_launch` performs no allocation, no
 * host readback, no stream synchronisation and no environment read; it only
 * issues launches on the stream it is given, so it is legal inside a captured
 * region.
 *
 * This unit is compiled only when the build switch IG_TRTLLM_FP4=1 is set, so
 * the default build carries no symbol from it and links nothing new.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
#ifndef DSV4_DG_TRTLLM_FP4_H
#define DSV4_DG_TRTLLM_FP4_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ABI facts. The engine asserts these against the linked library, so a header
 * or manifest drift fails at startup instead of at the first launch.
 *
 * DG_TRTLLM_FP4_PARAM_BYTES is the CUBIN's declared parameter-block size (and
 * the field span rounded up to the cubin's declared 64 B alignment), NOT
 * sizeof(KernelParams): the host struct is 17472 under CUDA 12 and 17536 under
 * CUDA 13, where CUtensorMap is 128 B aligned. `dg_trtllm_fp4_prepare` reads the
 * real number out of the cubin's PTX and checks the round-up, so both toolkits
 * pass while a field being inserted or resized still fails. */
#define DG_TRTLLM_FP4_ABI_VERSION 1
#define DG_TRTLLM_FP4_PARAM_BYTES 17472
#define DG_TRTLLM_FP4_PARAM_ALIGN 64
#define DG_TRTLLM_FP4_FIELD_SPAN 17448
#define DG_TRTLLM_FP4_MANIFEST_CONFIGS 3418
#define DG_TRTLLM_FP4_CONFIG_GEMM1 1293
#define DG_TRTLLM_FP4_CONFIG_GEMM2 2742
#define DG_TRTLLM_FP4_TILE_M 128
#define DG_TRTLLM_FP4_TILE_N 8
#define DG_TRTLLM_FP4_MAX_SLOTS 128

/* Return codes. 0 is success; every other value is a named refusal. */
#define DG_TRTLLM_FP4_OK 0
#define DG_TRTLLM_FP4_ERR_ARG 1    /* null pointer, bad version, bad extent */
#define DG_TRTLLM_FP4_ERR_SHAPE 2  /* shape outside the pinned contract */
#define DG_TRTLLM_FP4_ERR_STATE 3  /* launch before prepare / rows > capacity */
#define DG_TRTLLM_FP4_ERR_CUBIN 4  /* vendored cubin missing or unreadable */
#define DG_TRTLLM_FP4_ERR_AUDIT 5  /* permutation/checksum/spot-check failure */
#define DG_TRTLLM_FP4_ERR_DEVICE 6 /* CUDA/driver call failed */

/* The problem shape. `hidden` is GEMM1's K and GEMM2's M; `inter` is GEMM1's
 * stored output width and GEMM2's K; `top_k` is the routed slots per row and
 * `rows_cap` the largest receive the caller will pass to launch. The plan
 * (max_ctas / rows_buf / SfC extent) is derived from these at prepare.
 *
 * `rows_cap` is a CAPACITY, not part of the geometry: a process that serves a
 * decode phase at one width and a prefill phase at a much wider one prepares at
 * the DECODE width (so the adopt-time allocation sequence matches the
 * decode-only arm byte for byte) and raises the capacity once, at the prefill
 * seam, through dg_trtllm_fp4_set_rows_cap. The geometry check therefore covers
 * (experts, hidden, inter, top_k) only; rows_cap may only move through that
 * entry, and only upward. */
typedef struct DgTrtllmFp4Shape {
  int32_t abi_version; /* DG_TRTLLM_FP4_ABI_VERSION */
  int32_t experts;     /* local experts = GEMM numBatches */
  int32_t hidden;      /* n_embd: GEMM1 K, GEMM2 M */
  int32_t inter;       /* n_ff_exp: GEMM1 stored width, GEMM2 K */
  int32_t top_k;       /* routed slots per receive row */
  int32_t rows_cap;    /* receive-row capacity */
} DgTrtllmFp4Shape;

/* One role's MXFP4 expert slab, as a STRIDED VIEW of whatever the engine
 * already holds host-side. It is a view and not a copy because the DG carrier
 * stores GEMM1's two roles interleaved in one image (P2w adjacency:
 * `native_layout.rs::from_layouts_merged` fills `merged_gate_up` /
 * `merged_gate_up_sf` and deliberately leaves the separate `gate`/`up` vectors
 * EMPTY), so "the gate slab" there starts at byte 0 of that image while "the up
 * slab" starts at `rows * cols/2`, and both keep an expert stride of twice one
 * role's bytes. Reading the separate members on that carrier is what produced
 * `EXPERT_TRTLLM_REFUSED: role slab is short (weight 0 < 4194304, sf 0 <
 * 65536)` in a measured run; the strides make the interleaved form
 * expressible without a single byte of copying.
 *
 * For a CONTIGUOUS per-role image (the non-adjacency form) the strides are
 *   weight_expert_stride = rows * (cols/2),  weight_row_stride = cols/2
 *   sf_expert_stride = tma_mn * packed_sf_k, sf_word_stride = tma_mn,
 *   sf_row_stride = 1
 * with tma_mn = align(rows,4) and packed_sf_k = ceil(cols/32/4) -- the arena's
 * own packed form (native_layout.rs::pack_ue8m0_mn_major, one UE8M0 byte per
 * 32-element block, four blocks per uint32 word).
 *
 * Element (expert g, row m, block b) is
 *   weight at  weight   + g*weight_expert_stride + m*weight_row_stride, b/2 bytes in
 *   scale  at  sf_words + g*sf_expert_stride + (b/4)*sf_word_stride + m*sf_row_stride,
 *              byte (b%4) of that word. */
typedef struct DgTrtllmFp4Role {
  const void *weight;
  const void *sf_words;
  int32_t rows;        /* rows per expert (GEMM1: inter; GEMM2: hidden) */
  int32_t cols;        /* logical inner extent (GEMM1: hidden; GEMM2: inter) */
  int32_t packed_sf_k; /* ceil(cols/32/4) */
  int64_t weight_expert_stride;
  int64_t weight_row_stride;
  int64_t sf_expert_stride;
  int64_t sf_word_stride;
  int64_t sf_row_stride;
} DgTrtllmFp4Role;

/* What prepare proved, for the startup line and the CPU gate. Every field is a
 * count or a hash, never a device read.
 *
 * `cubin_param_bytes` is the CUBIN's declared parameter block (read out of its
 * embedded PTX) and `header_param_bytes` is this toolkit's `sizeof(KernelParams)`.
 * They are deliberately separate: the host struct's size depends on the CUDA
 * toolkit's `CUtensorMap` alignment (64 B in CUDA 12 -> 17472, 128 B in CUDA 13
 * -> 17536), while the cubin's block is a fixed 17472 with a declared 64 B
 * alignment. The invariant is
 *   roundUp(field_span, cubin_param_align) == cubin_param_bytes
 * plus "the host struct is at least that big, and the difference is tail padding
 * smaller than the struct's own alignment". Comparing sizeof() to 17472 directly
 * is a CUDA-12-only check and refuses a correct CUDA-13 build (lease
 * a measured run: param_bytes=17536). */
typedef struct DgTrtllmFp4Audit {
  int64_t param_bytes;            /* DEPRECATED alias of cubin_param_bytes */
  int64_t cubin_param_bytes;      /* the cubin's declared block: 17472 */
  int64_t cubin_param_align;      /* the cubin's declared alignment: 64 */
  int64_t header_param_bytes;     /* sizeof(KernelParams) on this toolkit */
  int64_t field_span_bytes;       /* end of the last declared member: 17448 */
  int64_t struct_align_bytes;     /* alignof(KernelParams) on this toolkit */
  int64_t checks_run;             /* host-side ABI/manifest checks executed */
  int64_t checks_failed;          /* how many of them failed */
  int64_t fail_mask;              /* one bit per failed check (see the header) */
  int64_t audit_stage;            /* 0 ok, 1 abi, 2 manifest, 3 tactics, 4 weights */
  int64_t manifest_configs;       /* 3418 */
  int64_t config_gemm1;           /* 1293 */
  int64_t config_gemm2;           /* 2742 */
  int64_t plan_max_ctas;          /* grid.y of both GEMMs */
  int64_t plan_rows_buf;          /* max_ctas * 8 */
  int64_t plan_sf_c_bytes;        /* R8c4 SfC extent of GEMM1 */
  int64_t perm_bijection_errors;  /* nonzero = a reported row map is broken */
  int64_t perm_reference_misses;  /* rows that disagree with the w31 pairing */
  int64_t sf_bijection_errors;    /* R128c4 round-trip failures */
  int64_t spot_rows;              /* rows compared against the role slab */
  int64_t spot_bytes;             /* weight bytes compared */
  int64_t spot_mismatches;
  uint64_t gemm1_weight_fnv;
  uint64_t gemm1_sf_fnv;
  uint64_t gemm2_weight_fnv;
  uint64_t gemm2_sf_fnv;
} DgTrtllmFp4Audit;

/* Prepare ONE layer's weights and, on the first call, every persistent buffer.
 * Host + device work only (no launch stream is started); call at load, outside
 * any capture. `slot` is the layer index in [0, DG_TRTLLM_FP4_MAX_SLOTS); every
 * slot must share the same shape (the activation/intermediate/plan buffers are
 * per-process, the weights are per slot).
 * Returns DG_TRTLLM_FP4_OK or a named error; on error `*audit` is still filled
 * with whatever was proven, so a refusal can be reported with its evidence. */
/* Test-only (`p2-m4-lib-parity`): prepare a slot from ALREADY-EMITTED images, i.e.
 * exactly the bytes the engine uploads, bypassing the host emitter. `w1`/`sf1` are
 * the GEMM1 gate|up image and its R128c4 scales, `w2`/`sf2` the GEMM2 down image and
 * its R128c4 scales, all packed FP4 with two values per byte. The shipped launch
 * path is unchanged: this only replaces the emit+upload step. */
int dg_trtllm_fp4_prepare_images(int32_t slot, const DgTrtllmFp4Shape *shape, const void *w1,
                                 const void *sf1, const void *w2, const void *sf2,
                                 DgTrtllmFp4Audit *audit);

int dg_trtllm_fp4_prepare(int32_t slot, const DgTrtllmFp4Shape *shape,
                          const DgTrtllmFp4Role *gate, const DgTrtllmFp4Role *up,
                          const DgTrtllmFp4Role *down, DgTrtllmFp4Audit *audit);

/* Run the expert chain for one layer: quantise the receive rows (linear
 * [rows, hidden/32] E4M3 scales), build the tight padded plan from the merged
 * CSR table, then GEMM1 (gate|up, swiGLU) followed by GEMM2 (down) into the
 * library-owned bf16 output buffer (dg_trtllm_fp4_output()).
 *
 *   act_f32     device [rows, hidden] f32 receive rows (the DG chain's `recv`)
 *   csr_bounds  device [experts+1] int32 bucket bounds of the ONE merged chain
 *   csr_ids     device int32 bucket ids (`ids[bounds[g] + i]` = receive row)
 *   csr_counts  device [experts] int32 per-expert counts
 *   dg_src_row  device int32 [top_k, rows], the DG masked-layout source-row
 *               table (padded row = expert * t_cap + i); re-indexed into the
 *               library's own tight table, never modified
 *   rows        receive rows this layer (<= rows_cap)
 *   t_cap       the stride `dg_src_row` was encoded with: the DG masked layout
 *               writes `expert * t_cap + i` and the plan kernel divides it back
 *               out, so the value MUST be the one `dev_csr_merged` built the
 *               table with. The decode arm passes the masked capacity T (128);
 *               the prefill arm (`IG_EXPERT_TRTLLM_PREFILL=1`) passes its own
 *               dispatch-table capacity, because there is no masked chain at
 *               that width, and that capacity is what the prefill seam raised
 *               the plan capacity to. Requirements: rows <= t_cap <= rows_cap.
 *   stream      CUDA stream handle, or NULL for the per-thread default stream
 *
 * No allocation, no readback, no sync: only launches between the quantiser and
 * the two GEMMs. Returns DG_TRTLLM_FP4_OK or a named error. */
int dg_trtllm_fp4_launch(int32_t slot, const void *act_f32, const void *csr_bounds,
                         const void *csr_ids, const void *csr_counts, const void *dg_src_row,
                         uint32_t rows, uint32_t t_cap, void *stream);

/* Device views of the buffers the caller needs after a launch:
 *   output()  bf16 [rows_buf, hidden], padded-row order (the finalize reads it)
 *   src_row() int32 [k, rows_cap], lane-major slot table for the finalize
 * Both are library-owned and stable for the library's lifetime. */
const void *dg_trtllm_fp4_output(void);
const void *dg_trtllm_fp4_src_row(void);
/* Measurement only: the f32 [rows_cap, hidden] accumulator the gate arm
 * finalizes into, so both expert paths can be compared at the same level. */
const void *dg_trtllm_fp4_accum(void);

/* Plan geometry the caller sizes its own buffers from (0 before prepare). */
uint32_t dg_trtllm_fp4_rows_buf(void);
uint32_t dg_trtllm_fp4_max_ctas(void);
uint32_t dg_trtllm_fp4_tile_n(void);
/* The receive-row capacity currently installed (0 before prepare). */
int32_t dg_trtllm_fp4_rows_cap(void);

/* Raise the receive-row capacity of the plan buffers AFTER prepare.
 *
 * WHY IT EXISTS. `prepare` derives the plan geometry (max_ctas, rows_buf, the
 * R8c4 SfC extent) and every capacity-sized buffer from `shape->rows_cap`, and
 * allocates them on its first call. A process that serves a DECODE phase at one
 * width and a PREFILL phase at a much wider one would otherwise have to prepare
 * at the wider number, i.e. allocate the prefill footprint inside the adopt
 * sequence -- which is what moves every buffer allocated after it. This entry
 * lets the caller prepare at the decode width (the adopt sequence then matches
 * the decode-only arm byte for byte) and raise the capacity once, at the prefill
 * seam, outside any capture. It is the C side of the engine's
 * `moe_trtllm::prefill_phase_begin()` / `decode_phase_begin()` pair, and it
 * follows the same high-water-mark contract as the DeepEP handle buffers
 * (`ensure_device` in deep_ep_cabi.cpp): reuse when already large enough, grow
 * otherwise, never shrink.
 *
 * CONTRACT
 *   - Monotone high-water mark. rows_cap == the installed capacity is a no-op;
 *     a SMALLER value is refused with ERR_ARG (a shrink would have to move
 *     pointers that a captured graph may already hold, and no phase needs it);
 *     a larger one reallocates exactly the capacity-sized group and keeps the
 *     per-layer weight images and every counter/scalar.
 *   - The capacity-sized group is: accum, act, actsf, c1, sfc1 (its R8c4
 *     extent), c2, route, cta_batch, cta_mn, src_row, row_live, dg_src_row,
 *     snap_dg, snap_ours, self_in, self_out, ids_shadow. cta_batch/cta_mn are
 *     small but they are indexed by CTA id up to the launch's `mc`, so they
 *     scale with the capacity just like route.
 *   - Call it with no launch in flight; it device-synchronises first.
 *   - The derived max_ctas must stay inside the launcher's token-dim bound
 *     (`KernelParams::MaxNumCtas` = 2048); a capacity past it is refused with
 *     ERR_ARG instead of silently clipping the TMA extent at the first launch.
 * Returns DG_TRTLLM_FP4_OK, ERR_STATE before prepare, ERR_ARG for a
 * non-positive/shrinking/over-budget capacity, ERR_DEVICE when the
 * synchronisation or an allocation fails (the library then reports ERR_STATE
 * for every later call: fail loud, never launch into a half-freed plan). */
int dg_trtllm_fp4_set_rows_cap(int32_t rows_cap);

/* The probe: reduces the REAL buffers of the last launch (and, when `ref` is
 * set, compares the accumulator against the DG chain's for the same layer and
 * step) into the library's device counter array.
 *
 * This is the graph-safe form: the probe only LAUNCHES kernels that accumulate
 * on the device, so a captured step can carry it. `dg_trtllm_fp4_probe_read`
 * does the single device-to-host copy, and the engine calls it from its step
 * epilogue -- outside every capture, the IG_PROF / AGRS drain pattern. The
 * previous form did one synchronous D2H per layer and therefore needed
 * IG_EP_CUDA_GRAPH=0, which the arm's own mode_env overrides.
 *
 * `reset` zeroes the counters first (the first layer of a step).
 * Counter slots (DG_TRTLLM_FP4_PROBE_COUNTERS of them):
 *   0  gate max |a-b| as float bits        1  gate compared (= exact+within+over)
 *   2  gate bit-identical                  3  gate over tolerance
 *   4  gate calls                          5  act E4M3 non-finite codes
 *   6  act E4M3 zero bytes                 7  act E4M3 max code
 *   8  act SF zero bytes                   9  act SF == 127 (scale 1.0)
 *  10  act SF == 255 (NaN exponent)       11  act SF byte sum
 *  12  C1 non-finite                       13  C1 zero cells
 *  14  C1 max code                        15  C2 non-finite
 *  16  C2 zero cells                      17  C2 max |x|
 *  18  accum non-finite                   19  accum zero cells
 *  20  accum max |x|                      21  probe calls
 *  22  gate within tolerance              23..37 gate population / samples
 *  38  top-1 argmax matches               39  top-1 rows compared
 * (the plan counters -- real rows, sum counts, CTAs, padded total, calls,
 *  src_row skips, out-of-range src rows -- are read by dg_trtllm_fp4_plan_read) */
#define DG_TRTLLM_FP4_PROBE_COUNTERS 64
int dg_trtllm_fp4_probe(const void *ref, uint32_t rows, float tol_abs, float tol_rel, int reset,
                        void *stream);
/* Self-check support: mark every row [0, rows) live (a nonzero fill) so the
 * probe compares ALL rows even when no plan ran in this process. Used only by
 * the gate self-check, where both sides come from the same Q8/static chain. */
int dg_trtllm_fp4_row_live_fill(uint32_t rows, void *stream);
int dg_trtllm_fp4_probe_read(int64_t *out, int32_t n);

/* One device-to-host copy of the plan counters of the LAST launch (12 slots):
 *   [0] sum of the per-expert counts (= routed pairs)
 *   [1] total padded rows            [2] active token-dim CTAs
 *   [3] total padded rows            [4] plan-kernel calls
 *   [5] dedup skips (a slot the DG table leaves without a padded row) -- a
 *       BLOCK total: every thread folds its hits in, thread 0 publishes it
 *   [6] out-of-range source rows (must be 0) -- a BLOCK total. Before the
 *       block-wide counters landed, [5]/[6] were thread-0 samples (1/blockDim of
 *       the top_k*rows table), so an out_of_range=0 in older logs is NOT
 *       evidence that the merged table was intact
 *   [7] the `rows` this plan was built for -- MUST equal the value both GEMMs
 *       and the probe use; a mismatch is what a measured run showed
 *   [8] live receive rows (rows with at least one mapped slot)
 *   [9] tight max CTAs               [10..11] reserved
 * Read together with the probe, from the step epilogue. */
int dg_trtllm_fp4_plan_read(int64_t *out, int32_t n);

/* Table instrumentation (`IG_EXPERT_TRTLLM_TABLE_DUMP=1`, default off).
 *
 * `table_dump` shadows the DG masked chain's own `src_row` table and the CSR
 * counts BEFORE the trtllm plan overwrites the merged table region, and
 * `table_diff` converts that DG table into the tight layout through the plan's
 * own bases and compares it element by element with the plan's table. The DG
 * table left in the region at layer L belongs to layer L-1, which is fine: the
 * routing is identical for every layer of a forward (same tokens, same
 * dispatch). Returns 0 when the two tables are equivalent, 1 when they differ
 * (the count and the first entries are printed), 2 on an internal error. */
int dg_trtllm_fp4_table_dump(const void *dg_src_row, const void *csr_counts, uint32_t experts,
                             uint32_t rows, void *stream);
int dg_trtllm_fp4_table_diff(uint32_t experts, uint32_t rows, void *stream);

/* Shadow the PLAN's own inputs and output for this layer, D2D, capture-legal:
 * the `dg_src_row` table the plan kernel read (i.e. what OUR CSR built), the plan
 * kernel's `out_src_row`, and this launch's `csr_ids` / `csr_bounds`. Then the
 * epilogue can compare the two CSR tables directly -- which separates "the plan's
 * conversion is off" from "the two CSRs disagree about the selection". */
int dg_trtllm_fp4_table_self(void *stream);

/* GEMM1 self-dot bisect (measurement only, epilogue-only: it reads back).
 * Picks the first expert that has routing in the LAST launch, its first padded
 * row and that row's activation row, recomputes one output channel of the fused
 * gate|up GEMM in f64 from the very bytes the kernel consumed, and returns
 *   out[0] the kernel's activated quantised value, out[1] the reference,
 *   out[2] the raw C1 byte, out[3] the reference `up` dot, out[4] `gate`,
 *   out[5] the expert, out[6] the padded row, out[7] the activation row.
 * If out[0] ~= out[1] the kernel computes what its inputs say (so the inputs are
 * wrong); if they differ, the descriptor/layout plumbing is. */
int dg_trtllm_fp4_selfdot(int32_t channel, float *out8, void *stream);

/* COVER (measurement only, epilogue): per-side row support of the armed result
 * versus `ref`, i.e. how many rows each finalize actually wrote. The finalize is
 * an accumulate into a zeroed buffer, so "written" = "any non-zero element", and a
 * difference here is a coverage bug rather than a numeric one. Returns 0 when the
 * two supports match. */
int dg_trtllm_fp4_cover(const void *ref, uint32_t rows, uint32_t dim);

/* SNAP (measurement only, `IG_EXPERT_TRTLLM_SNAPSHOT=1`): copy the DG chain's
 * result for one layer AND our accumulator from the same layer, at the only moment
 * both are final (the start of the next layer), with two D2D copies -- capture
 * legal. `snap_compare` prints the comparison at the epilogue. */
/* DUMP OPERANDS (`IG_EXPERT_TRTLLM_DUMP_OPERANDS=<dir>`, epilogue only): write ONE
 * layer's REAL operands into <dir> in the parity driver's layout -- hidden_states,
 * hidden_states_scale, gemm1_weights(+_scale, +_scale_linear), gemm2_weights(+_scale),
 * route_map, cta_batch, cta_mn_limit, topk_ids -- plus meta.txt. This is what makes
 * the bit-exact-vs-flashinfer comparison runnable on engine bytes with no engine.
 * `topk_weights.bin` is written as zeros: the library never holds them. */
int dg_trtllm_fp4_dump_operands(const char *dir, uint32_t rows, void *stream);

/* Dump the ARENA role rows (the strided views `prepare` emits FROM) as dense arrays:
 * gemm1_arena_{weights,scale}.bin, gemm1_arena_up_{weights,scale}.bin,
 * gemm2_arena_{weights,scale}.bin. A container built from these reproduces the
 * engine's kernel image exactly, so a parity comparison on it is a kernel
 * comparison rather than a permutation comparison. */
int dg_trtllm_fp4_dump_arena(const DgTrtllmFp4Role *gate, const DgTrtllmFp4Role *up,
                             const DgTrtllmFp4Role *down, uint32_t experts, const char *dir);

int dg_trtllm_fp4_snap(const void *dg_buf, uint32_t rows, void *stream);
int dg_trtllm_fp4_snap_compare(int32_t layer, void *stream);

/* 1 when prepare has completed for the current context, else 0. */
int dg_trtllm_fp4_ready(void);

/* Number of prepared layer slots (0 before the first prepare). */
int dg_trtllm_fp4_slots(void);

/* Free everything prepare allocated. Safe to call twice. */
void dg_trtllm_fp4_release(void);

/* CPU-only self-check: the pinned ABI offsets and parameter-block size, the
 * manifest length and the two tactic indices, the plan geometry, the R8c4 SfC
 * extent at 64 and 384 tokens, the w31 permutation against the parity-derived
 * pairing expression, the R128c4 emitter round trip, the linear activation
 * contract (including the packed-word buffer the contract must reject) and the
 * GEMM1/GEMM2 row pairing spot check on synthetic role slabs. Needs no GPU and
 * no CUDA driver call; `verbose` prints every check. Returns 0, or the number
 * of failures. */
int dg_trtllm_fp4_selftest(int verbose);

#ifdef __cplusplus
}
#endif

#endif /* DSV4_DG_TRTLLM_FP4_H */
