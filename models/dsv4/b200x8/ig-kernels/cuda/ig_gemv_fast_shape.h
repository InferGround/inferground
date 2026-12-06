/* ig_gemv_fast_shape.h -- host-only launch envelope for the Stage-2 W5 fast
 * t==1 q8_0 GEMV (matmul_q8_0_preq_gemv_fast_kernel in ig_kernels.cu).
 *
 * WHY THIS HEADER IS SEPARATE. IG_GEMV_FAST=1 (W5-L4) took every n_tok==1
 * site inside the base envelope, including the tiny-N projections (idx_proj
 * 4096x64, idx_kv 4096x256, kv_a 4096x512, q_a 4096x1024) that the probe bills
 * as latency-bound: their per-call time is pinned at the ~10.25 us launch
 * floor independent of bytes, so the fast form's per-CTA activation staging
 * and double buffering can only add cost there. W5-L5 keeps the switch and
 * adds the shape gate below: mode 2 admits only the sites whose per-call
 * weight bytes make them throughput-bound (the probe's own class), mode 1
 * keeps the frozen W5-L4 "all sites" form for a same-lease A/B/C.
 *
 * This header is deliberately free of CUDA so a CPU-only host test
 * (ig_gemv_fast_shape_test.cpp, run by scripts/dsv4/w5l5-gemv-fast-shape-gate.sh)
 * exercises exactly the predicate the dispatch uses. The envelope constants
 * are also parsed by scripts/dsv4/w5l4-gemv-probe.py, whose --selftest asserts
 * that the admitted set equals the probe's measured throughput-bound site
 * class: move a threshold here and that test fails until the bill and the
 * predicate agree again.
 */
#ifndef DS_GEMV_FAST_SHAPE_H
#define DS_GEMV_FAST_SHAPE_H

#include <stdint.h>

/* IG_GEMV_FAST values. Unset/empty/0 keeps the reference warp8 GEMV. */
enum {
    DS_GEMV_FAST_OFF = 0,
    DS_GEMV_FAST_ALL = 1, /* W5-L4 form: every site inside the base envelope */
    DS_GEMV_FAST_BIG = 2  /* W5-L5 form: the big-K sites only */
};

/* Base envelope: the staged chunk is 1088 B (32 blocks) and each lane loads
 * whole 16-B vectors, so the row stride blocks*34 B must be 16-B aligned
 * (blocks % 8 == 0) and the weight base 16-B aligned. blocks <= 256 (K <=
 * 8192) keeps the staged activation row inside the 48 KB static shared-memory
 * limit next to the eight double-buffered chunks; 256 blocks is the longest
 * projection this model has (attn_output, K=8192). */
#define DS_GEMV_FAST_MAX_BLOCKS 256u

/* Big-K class, both bounds are launch properties rather than per-site wishes:
 *  - at least one whole 32-block staged chunk per row (K >= 1024). Below that
 *    the staged loop (blocks / 32) never runs and only the reference tail path
 *    executes, so the form pays the staging cost without the coalesced load;
 *  - at least 2048 output rows, i.e. 256 CTAs at 8 rows per CTA, the point
 *    where the per-CTA prologue (activation copy + first-chunk load) is hidden
 *    by CTA-level parallelism. For a banked launch the row count is the total
 *    across bank slices: the launch, not the slice, is what fills the GPU. */
#define DS_GEMV_FAST_BIG_MIN_IN_DIM 1024u
#define DS_GEMV_FAST_BIG_MIN_OUT_ROWS 2048u

/* Base launch envelope: pure, no launch state beyond the shape and the weight
 * base alignment. */
static inline int ig_gemv_fast_env_ok(uint64_t blocks, int aligned) {
    if (!aligned) return 0;
    if (blocks == 0u || blocks > DS_GEMV_FAST_MAX_BLOCKS) return 0;
    if ((blocks & 7u) != 0u) return 0;
    return 1;
}

/* Big-K class: pure. `out_rows` is the launch's total row count (out_dim for a
 * plain launch, out_dim * n_bank for the banked o-projection). */
static inline int ig_gemv_fast_big_ok(
        uint64_t in_dim, uint64_t out_rows, uint64_t blocks) {
    if (in_dim < DS_GEMV_FAST_BIG_MIN_IN_DIM) return 0;
    if (blocks < 32u) return 0;
    if (out_rows < DS_GEMV_FAST_BIG_MIN_OUT_ROWS) return 0;
    return 1;
}

/* The dispatch predicate: pure f(mode, K, N, blocks, aligned). Mode 1 is the
 * frozen W5-L4 envelope (so a C arm reproduces it exactly); mode 2 additionally
 * requires the big-K class; every other mode keeps the reference kernel. */
static inline int ig_gemv_fast_shape_ok(
        int mode, uint64_t in_dim, uint64_t out_rows, uint64_t blocks,
        int aligned) {
    if (!ig_gemv_fast_env_ok(blocks, aligned)) return 0;
    if (mode == DS_GEMV_FAST_ALL) return 1;
    if (mode == DS_GEMV_FAST_BIG) return ig_gemv_fast_big_ok(in_dim, out_rows, blocks);
    return 0;
}

#endif /* DS_GEMV_FAST_SHAPE_H */
