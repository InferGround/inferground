/* d41f_abi_w4b_quant.h - "quant" operator group (normalise / compress).
 *
 * Group rules (on top of the d41f_abi_w4.h contract):
 *   - factory parameters become runtime scalars and are validated against the
 *     descriptors before the first write, so a rejected call writes nothing;
 *   - optional tensors are null exactly when their flag is off;
 *   - copy the ABI/dtype/layout decisions the earlier groups settled (see
 *     csrc/d41f_abi_w4a_idx.h and csrc/d41f_abi_w4b_kvcache.h) instead of
 *     inventing new ones.
 *
 * Upstream modules (DeepInfer deepinfer/model_executor/layers/tilelang_ops/cuda)
 * and the entries this header declares:
 *   norm.py               norm_tl(...)                      -> d41f_norm
 *   outlier_detection.py  detect_outlier_and_abort_tl(...)   -> d41f_detect_outlier_and_abort
 *   compress.py           compress_and_update_state_prefill_tl(...)
 *                                                   -> d41f_compress_and_update_state_prefill
 *   compress.py           compress_and_update_state_decode_tl(...)
 *                                                   -> d41f_compress_and_update_state_decode
 *   compress.py           _num_threads(...)                -> d41f_compress_num_threads
 *   compress.py           _compute_dim_block(...)          -> d41f_compress_compute_dim_block
 *
 * The last two are plain Python helpers, not `@tilelang.jit` factories, but the
 * machine-readable spec counts them as `compress.py` entries (it lists 4 for that
 * module). They are pure integer functions that pick the device grid, so they are
 * exported as host entries instead of being folded into the two kernels: the CUDA
 * backing then reproduces the upstream tile choice from one place and the choice
 * is covered by tests. They touch no tensor.
 *
 * `quant.py` is **not** ported: it has no `@tilelang.jit` factory and no kernel,
 * only the `T.macro` helper `ue8m0_exp_scale` (9 lines). As with
 * `store_kv_cache.py::_amax_to_ue8m0_scales`, the macro is inlined into
 * its caller, so its arithmetic lives inside `d41f_norm` (and inside
 * `d41f_store_kv_cache` for the kv-cache group).
 *
 * Semantics the source forces without stating them:
 *   - `d41f_norm` writes scale factors for the valid rows only. Upstream copies a
 *     whole `blk_m` row tile (`T.copy(sf_local[:, :d_scale], sf[bb, bs*blk_m :
 *     (bs+1)*blk_m, :])`), which overruns the batch's row range whenever
 *     `seqlen % blk_m != 0`; the host reference stops at `seqlen` and leaves the
 *     pad rows alone.
 *   - a group's ue8m0 scale comes from that group's own amax, so
 *     `|y * 2**exp| <= 448` always: the 448 saturation rule of the e4m3 cast is
 *     unreachable through this entry. The cast still follows the kv-cache
 *     convention (round to nearest even, saturate at 448).
 *   - `rstd` is `rsqrtf` on the device and `1/sqrt` here, which may differ in the
 *     last bit; parity cases must pick variances whose reciprocal square root is
 *     exactly representable.
 *   - the variance accumulation order is the device fragment reduction order,
 *     which is unspecified; the host reference sums sequentially in f32.
 */
#ifndef D41F_ABI_W4B_QUANT_H
#define D41F_ABI_W4B_QUANT_H

#include <stdint.h>

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Device access bounds (audited against the exported .cu). The CUDA path
 * validates every bound except the ones marked "device value"; those stay the
 * caller's responsibility because reading them would need a synchronizing copy:
 *
 *   d41f_norm          reads/writes rows [0,batch) x [0,seqlen) x [0,d) with the
 *                      row stride baked to d == 4096, so the allocation must hold
 *                      batch * stride[0] elements with stride[0] >= seqlen*4096.
 *                      sf: writes exactly the bytes of the valid rows -
 *                      (b*ads + (ads-1)) * m4 + (seqlen-1)*4 + 3 at most - with
 *                      ads = ceil(ds/4), m4 = align(seqlen,4)*4; the
 *                      align(seqlen,4) - seqlen pad rows of every plane are never
 *                      touched, and the buffer must hold batch*ads*m4 bytes.
 *                      Device values: none (all extents come from descriptors).
 *   outlier            reads [0,numel), writes nothing.
 *   compress prefill   kernel 0 writes kv_compressed rows [0,total_c) x [0,DIM)
 *                      and nothing else; kernel 1 writes the ring-buffer pages
 *                      (last_slot - i) mod state_cache_size of slot
 *                      state_block_idx[seq] for i < min(state_cache_size, qlen).
 *                      Device values: state_block_idx contents (must be inside
 *                      [0, state_cache.shape[0])), the cu_seqlens tables.
 *   compress decode    kernel 0 writes page (klen-1) mod state_cache_size of slot
 *                      state_block_idx[r] and zero-fills kv_compressed row r when
 *                      klen is odd (ratio 2); kernel 1 reads that page back and
 *                      writes kv_compressed row r. Device values: klen >= 1 (the
 *                      kernel computes uint32(klen-1), so 0 wraps to a huge page
 *                      index), state_block_idx contents.
 *
 * Why it matters that a kernel's dynamic shared memory matches its launch: both
 * norm kernels and both confidence_head kernels reduce through
 * tl::AllReduce<SumOp, ...>::run(x, workspace) with workspace in
 * `extern __shared__`, so they need 512 bytes of dynamic shared memory. The
 * exported manifests report `dyn_smem: "0"` for those four kernels; the
 * authoritative host.c launch stack says 512, and this port launches with 512
 * (pinned by a non-GPU test against the host.c files).
 */

/* Host references (oracles) for the four dispatching entries below.
 *
 * Same signatures, same validation, same arithmetic, but always computed on the
 * host: they are what the parity harness compares against and what the oracle
 * unit tests call. They exist in every build (mock and CUDA).
 *
 * Dispatch rule (no runtime fallback):
 *   - DS41F_WITH_CUDA_OPS=1: the launcher TU csrc/cuda/w4b_quant_dflash_cuda.cu
 *     defines d41f_<op> strongly and launches a compiled TileLang kernel when the
 *     requested factory tuple is bound; otherwise the call returns
 *     D41F_ERR_UNSUPPORTED with a message naming the tuple and the bound
 *     variants. It never silently runs the host reference.
 *   - DS41F_WITH_CUDA_OPS unset/0: the weak definition in w4b_quant_ops.cpp is
 *     the only one, so d41f_<op> is the host reference (mock build, sandbox).
 * The bound tuples are: norm (2) bf16 residual add / fp8 cast with packed ue8m0
 * scale factors; outlier detection (1) bf16 with max_abs 1e4; compress prefill
 * (3) ratio 1, ratio 2, ratio 2 with the mirror index; compress decode (2)
 * ratio 1 and ratio 2.
 *
 * The CUDA dispatcher validates descriptor-level properties (rank, dtype,
 * layout, stride, shape agreement, factory tuple) but cannot validate values
 * held in device buffers; value checks (cu_seqlens monotonicity, context_lens >=
 * 1, compressed_batch_mapping in range, klen >= 1) remain part of the host
 * reference, as documented for the device kernels.
 */

/* Bound `d41f_norm` variants, as a host-side table of exact keys.
 *
 * The table lives in w4b_quant_ops.cpp, i.e. in every build, so the CUDA
 * dispatcher and the sandbox tests read one selection. A row is a key, and every
 * field must match:
 *
 *   d      the row width the kernel indexes (dense; there is no row-stride arg)
 *   flags  the exact ABI flag set the variant was traced with - exact, not a
 *          mask. 30 = DO_FP8_CAST|TMA_ALIGNED_SF|ROUND_SF|PACKED_UE8M0 is the
 *          layer's cast probe and 63 = 30|HAS_RESIDUAL|RETURN_ORIGIN is the
 *          with-residual spelling; they are two different kernels (the 30 one
 *          takes no residual operands and writes no y_origin), so a mask rule
 *          would silently drop the residual add or the y_origin output.
 *   xdim   2 (flat `seqlen` grid) or 3 (`batch * seqlen`)
 *   npc    the scale-factor group size, unconstrained for the bf16 rows (they
 *          write no scale factors)
 *   eps, out_scale   compared bit for bit: both are baked into the device code,
 *          and two 5120 residual variants with different eps have the same code
 *          size but different binaries
 *
 * The fourteen rows: 4096-wide bf16/residual and fp8 (w4bcd), and (w6norm) the
 * 5120-wide bf16 residual, bf16 plain xdim 2/3, bf16 residual with eps 1e-20, fp8
 * npc 128 and npc 32 without the residual/origin flags, 5120 fp8 with them, the
 * 1280-wide plain bf16 row the layer's s8_q_a_norm needs (q_lora), the
 * 1024-wide pair the vision tower's three norm steps use (residual xdim 3 and
 * plain xdim 2, both at eps 1e-6), and the fused fp8 + row-major packed sf +
 * bf16 `y_origin` pair (flags 58, npc 32, eps 1e-20) at d = 5120 and d = 1280
 * that the layer's three norm calls use in one call (the reference's
 * `return_bf16=True, **cast_kwargs` spelling, `hc.py:360-364`). 58 is
 * `DO_FP8_CAST|ROUND_SF|PACKED_UE8M0|RETURN_ORIGIN` with TMA_ALIGNED_SF clear,
 * i.e. the row-major packed scale layout the port's GEMM consumes; the 30 rows
 * keep their col-major store, and that one bit is what tells the two apart.
 *
 * eps provenance: the text tower runs eps = 1e-20 (`config.json`'s
 * text_config/rms_norm_eps; layer0.rs also defaults to 1e-20), the 1e-6 rows are
 * the vision tower's spelling. Both stay bound. The KV norm at d = 512 is a
 * different entry (`d41f_kv_norm_rope`) and has no row here.
 *
 * A tuple with no row returns D41F_NORM_VARIANT_NONE and the entry reports
 * D41F_ERR_UNSUPPORTED naming it. `d` is part of the key precisely because a
 * 4096-wide call must never reach a 5120 kernel (and the reverse).
 */
/* Which optional descriptors a call must supply, derived from `flags` alone.
 *
 *   bit 0  residual and residual_out   (HAS_RESIDUAL)
 *   bit 1  sf                          (DO_FP8_CAST)
 *   bit 2  y_origin                    (RETURN_ORIGIN)
 *
 * `shared_sf` is not in the mask: the mega-MoE variant that writes it is not
 * exported, so the dispatcher rejects a non-null `shared_sf` separately while the
 * reference still implements the path.
 *
 * `d41f_norm_check_presence` applies the rule to a descriptor set and returns
 * D41F_ERR_INVALID naming the first disagreement. Both the reference and the CUDA
 * launcher call it before touching a descriptor, so neither can dereference a
 * tensor its flag says is absent (that was a host segfault in the launcher: it
 * ran `require_tensor3(residual, ...)` with `residual == nullptr`).
 */
#define D41F_NORM_NEEDS_RESIDUAL 1u
#define D41F_NORM_NEEDS_SF 2u
#define D41F_NORM_NEEDS_ORIGIN 4u

uint32_t d41f_norm_required_tensors(uint32_t flags);
int32_t d41f_norm_check_presence(uint32_t flags, const void *residual, const void *residual_out,
                                 const void *sf, const void *y_origin);

#define D41F_NORM_VARIANT_NONE (-1)
#define D41F_NORM_VARIANT_COUNT 14

int32_t d41f_norm_variant(int32_t d, uint32_t flags, int32_t xdim, int32_t num_per_channels,
                          int32_t shared_sf_block_m, float eps, float out_scale);
/* The `d` the variant bakes (4096 or 5120), or 0 for an unknown index. */
int32_t d41f_norm_variant_dim(int32_t variant);
/* The manifest directory of the variant, or "" for an unknown index. */
const char *d41f_norm_variant_name(int32_t variant);
/* 1 when the variant casts to fp8 and writes scale factors. */
int32_t d41f_norm_variant_is_fp8(int32_t variant);

/* ---------------------------------------------------------------- norm --- */

/* `d41f_norm_args::flags` bits, mirroring the boolean factory arguments. */
#define D41F_NORM_HAS_RESIDUAL 1u   /* residual/residual_out are non-null */
#define D41F_NORM_DO_FP8_CAST 2u    /* y is fp8_e4m3 and sf is non-null */
#define D41F_NORM_TMA_ALIGNED_SF 4u /* scale factors in the col-major layout */
#define D41F_NORM_ROUND_SF 8u       /* ue8m0 power-of-two scales */
#define D41F_NORM_PACKED_UE8M0 16u  /* scale bytes, not fp32 words */
#define D41F_NORM_RETURN_ORIGIN 32u /* y_origin is non-null */

/* Scale-factor layouts `d41f_norm` accepts; the sf descriptor alone decides:
 *
 *   row-major fp32    sf[b, s, g]           f32  stride (s*ds, ds, 1)
 *   row-major packed  sf[b, s, g]           u8   runtime strides, last axis 1
 *   col-major fp32    sf[b, s, g]           f32  stride (ds*al, 1, al)
 *   col-major packed  sf[b, s, g//4, g%4]   u8   stride (ads*m4, 4, m4, 1)
 *
 * with ds = d/num_per_channels, al = align(seqlen, 4), ads = ceil(ds/4) and
 * m4 = 4*ceil(seqlen/4) = al (four ue8m0 bytes per row, one row per `s`). The
 * exported store of the fp8 variant is literally
 * `sf[b*ads*m4 + (g//4)*m4 + s*4 + g%4]`, so m4 is the g/4 plane in *bytes*; an
 * earlier revision of this comment used four bytes per row times four, which
 * would have placed the plane 4x past the kernel's. The two col-major layouts are
 * frozen at JIT time
 * upstream (`use_tma_aligned_col_major_sf`), and the fp32 row-major layout is
 * frozen dense as well. A descriptor that does not match exactly is rejected
 * instead of being re-indexed with another layout's formula.
 */

/* norm.py::norm_tl(d, dtype, return_dtype, reduce_dtype, has_residual, eps,
 *                  out_scale, do_fp8_cast, num_per_channels,
 *                  use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0,
 *                  return_origin_out, xdim, shared_sf_block_m, *_stride_s)
 *
 * RMSNorm over the innermost axis, with an optional residual add, an optional
 * fp8_e4m3 cast with per-group scale factors, and an optional mega-MoE shared
 * scale-factor output.
 *
 *   x            [batch, seqlen, d], strided, bf16 or f32. The last axis is
 *                dense; `stride[0]`/`stride[1]` may carry a pad and are used
 *                verbatim. `dtype` is `x->dtype`.
 *   y            same shape as x. bf16 when DO_FP8_CAST is off, fp8_e4m3 when it
 *                is on (`return_dtype`; upstream asserts fp8 there).
 *   w            [d], dense, same dtype as x.
 *   residual     [batch, seqlen, d], strided, dtype of x; null unless
 *                HAS_RESIDUAL. Added in the input dtype before the norm.
 *   residual_out same layout; null unless HAS_RESIDUAL. Holds the rounded sum.
 *   sf           scale factors; null unless DO_FP8_CAST. Layout per the comment
 *                above; the flag pair (TMA_ALIGNED_SF, PACKED_UE8M0) must agree
 *                with the descriptor or the call is rejected.
 *   shared_sf    [rows, d/128, 4] u8, col-major (stride (4, rows*4, 1)); null
 *                unless `shared_sf_block_m > 0`. Only valid token rows are
 *                written; pad rows keep the caller's bytes.
 *   y_origin     same layout as x, dtype of x; null unless RETURN_ORIGIN. Holds
 *                the pre-cast normalised value.
 *
 * `xdim` is 2 or 3 and only selects the device grid upstream (flat versus
 * per-batch); with `xdim == 2` only batch 0 is processed, exactly as the kernel
 * does (`bb = 0`). The descriptors stay 3-D in both cases.
 *
 * `reduce_dtype` is the dtype code of the reduction accumulator; only f32 (0) is
 * accepted, because the whole expression tree is f32 in every upstream caller and
 * a bf16 accumulator would change every bit.
 */
typedef struct d41f_norm_args {
    uint32_t flags;
    int32_t xdim;
    int32_t num_per_channels;
    int32_t shared_sf_block_m;
    int32_t reduce_dtype;
    float eps;
    float out_scale;
} d41f_norm_args;

int32_t d41f_norm(const d41f_tensor *x, d41f_tensor *y, const d41f_tensor *w,
                  const d41f_tensor *residual, d41f_tensor *residual_out, d41f_tensor *sf,
                  d41f_tensor *shared_sf, d41f_tensor *y_origin, const d41f_norm_args *args,
                  void *stream);
int32_t d41f_norm_ref(const d41f_tensor *x, d41f_tensor *y, const d41f_tensor *w,
                      const d41f_tensor *residual, d41f_tensor *residual_out, d41f_tensor *sf,
                      d41f_tensor *shared_sf, d41f_tensor *y_origin, const d41f_norm_args *args,
                      void *stream);

/* ---------------------------------------------------- outlier detection --- */

/* What the device would have printed before `T.device_assert(False)`.
 * `offset` is the lowest offending element offset (the device order across CTAs is
 * unspecified, and the assert aborts the launch either way). */
typedef struct d41f_outlier_report {
    int64_t offset; /* -1 when no element was rejected */
    float value;    /* its f32 value */
    int32_t found;  /* 1 when the device would abort */
    int32_t reserved;
} d41f_outlier_report;

/* `sizeof` is 24 (the 8-byte `offset` aligns the struct; the four bytes after
 * `reserved` are padding). Both writers - the reference and the CUDA launcher -
 * zero the destination before storing the four fields, so every byte of the
 * struct, padding included, is defined and a caller may compare or hash it. The
 * fields themselves end at byte 20. */

/* outlier_detection.py::detect_outlier_and_abort_tl(dtype, max_abs)
 *
 *   data    [numel], dense, f32 or bf16.
 *   id      the `id=%ld` printf argument (a row/slot tag chosen by the caller).
 *   max_abs the bound printed by the factory argument.
 *
 * An element is an outlier when it is NaN or outside the open interval
 * `(-max_abs, +max_abs)`: the kernel tests `isnan(v) or v <= -max_abs or
 * v >= max_abs`, so the bounds themselves are outliers. Scanning a clean tensor
 * writes nothing but the report.
 *
 * The device kernel has no output buffer: it prints and calls
 * `T.device_assert(False)`. On the CUDA path a launch that was not rejected is
 * therefore a clean scan and the report says `{offset = -1, value = 0,
 * found = 0}`; a rejected element aborts the launch (the assert poisons the
 * stream, so the next stream-interacting call fails loudly) instead of filling
 * `found = 1`, and its offset/value only appear in the device printf. The bound
 * variant is bf16 with max_abs 1e4; any other tuple returns
 * D41F_ERR_UNSUPPORTED.
 */
int32_t d41f_detect_outlier_and_abort(const d41f_tensor *data, int64_t id, float max_abs,
                                      d41f_outlier_report *report, void *stream);
int32_t d41f_detect_outlier_and_abort_ref(const d41f_tensor *data, int64_t id, float max_abs,
                                          d41f_outlier_report *report, void *stream);

/* --------------------------------------------------------- compress.py --- */

/* compress.py::compress_and_update_state_prefill_tl(DIM, COMPRESS_RATIO,
 *                                                   HAS_INDEX)
 *
 * Compresses `score`/`latent` into `kv_compressed` one compression window at a
 * time (softmax over the window, weighted sum of `latent`), then copies the tail
 * of every sequence into the ring-buffer `state_cache` for the decode path.
 *
 *   score    [score_rows, DIM] f32, strided (`stride[1] == 1`).
 *   latent   [score_rows, DIM] f32, same geometry.
 *   state_cache [num_state_slots, state_cache_size, 2, DIM] f32, strided with
 *            `stride[2] == DIM`, `stride[3] == 1`; slot 0 is `score`, 1 `latent`.
 *   state_block_idx [num_seqs] i32 dense.
 *   compressed_batch_mapping [total_c] i32 dense; compressed row -> sequence.
 *   cu_seqlens_q, cu_seqlens_k, cu_compressed_seqlens_q [num_seqs+1] i32 dense,
 *            exclusive prefix sums (`seq_base(i) = cu[i]`).
 *   mirror_cp_reverse_index [total_q] i32 dense; null when `has_index == 0`, in
 *            which case the row index is used directly (`score_rows == total_q`).
 *   kv_compressed [total_c, DIM] bf16 dense; rows that fall outside their
 *            sequence's new-block range are zero-filled, as the kernel does.
 *
 * `compress_ratio` is the COMPRESS_RATIO factory argument and must be 1 or 2
 * (upstream asserts). The row is `bx`, and `block_id = bx - cu_compressed[seq]`.
 */
int32_t d41f_compress_and_update_state_prefill(
    const d41f_tensor *score, const d41f_tensor *latent, d41f_tensor *state_cache,
    const d41f_tensor *state_block_idx, const d41f_tensor *compressed_batch_mapping,
    const d41f_tensor *cu_seqlens_q, const d41f_tensor *cu_seqlens_k,
    const d41f_tensor *cu_compressed_seqlens_q, const d41f_tensor *mirror_cp_reverse_index,
    d41f_tensor *kv_compressed, int32_t compress_ratio, int32_t has_index, void *stream);
/* Native compiler contract for DIM128, ratio2, no mirror indices only. */
int32_t d41f_compress_and_update_state_prefill_native(
    const d41f_tensor *score, const d41f_tensor *latent, d41f_tensor *state_cache,
    const d41f_tensor *state_block_idx, const d41f_tensor *compressed_batch_mapping,
    const d41f_tensor *cu_seqlens_q, const d41f_tensor *cu_seqlens_k,
    const d41f_tensor *cu_compressed_seqlens_q, const d41f_tensor *mirror_cp_reverse_index,
    d41f_tensor *kv_compressed, int32_t compress_ratio, int32_t has_index, void *stream);
int32_t d41f_compress_and_update_state_prefill_ref(
    const d41f_tensor *score, const d41f_tensor *latent, d41f_tensor *state_cache,
    const d41f_tensor *state_block_idx, const d41f_tensor *compressed_batch_mapping,
    const d41f_tensor *cu_seqlens_q, const d41f_tensor *cu_seqlens_k,
    const d41f_tensor *cu_compressed_seqlens_q, const d41f_tensor *mirror_cp_reverse_index,
    d41f_tensor *kv_compressed, int32_t compress_ratio, int32_t has_index, void *stream);

/* compress.py::compress_and_update_state_decode_tl(DIM, COMPRESS_RATIO)
 *
 * Stores the current token of every row into the state cache, then emits the
 * compression of the window that ends at that token when the window is full.
 *
 *   score, latent [total_q, DIM] f32, strided (`stride[1] == 1`).
 *   state_cache   as above.
 *   state_block_idx [total_q] i32 dense.
 *   context_lens  [total_q] i32 dense, `klen >= 1` (the kernel casts `klen - 1` to
 *                 uint32, so 0 would wrap).
 *   kv_compressed [total_q, DIM] bf16 dense. Row `i` is zero when
 *                 `context_lens[i] % compress_ratio != 0`, and the window average
 *                 when it is 0; the two conditions are complementary.
 */
int32_t d41f_compress_and_update_state_decode(
    const d41f_tensor *score, const d41f_tensor *latent, d41f_tensor *state_cache,
    const d41f_tensor *state_block_idx, const d41f_tensor *context_lens,
    d41f_tensor *kv_compressed, int32_t compress_ratio, void *stream);
int32_t d41f_compress_and_update_state_decode_ref(
    const d41f_tensor *score, const d41f_tensor *latent, d41f_tensor *state_cache,
    const d41f_tensor *state_block_idx, const d41f_tensor *context_lens,
    d41f_tensor *kv_compressed, int32_t compress_ratio, void *stream);

/* compress.py::_num_threads(elements, elements_per_thread, max_threads=128)
 *
 * `max(32, min(max_threads, next_power_of_2(ceil(elements / elements_per_thread))))`.
 * Returns the thread count in `*threads`. Pure integer arithmetic; no tensor.
 */
int32_t d41f_compress_num_threads(int64_t elements, int64_t elements_per_thread,
                                  int64_t max_threads, int32_t *threads);

/* compress.py::_compute_dim_block(compress_ratio, dim, elements_per_thread,
 *                                 max_threads)
 *
 * `dim_block = gcd(dim, 4096 / compress_ratio)`, `num_dim_blocks = dim /
 * dim_block`, `threads = _num_threads(dim_block * compress_ratio, ...)`.
 */
typedef struct d41f_compress_dim_block {
    int32_t dim_block;
    int32_t num_dim_blocks;
    int32_t threads;
    int32_t reserved;
} d41f_compress_dim_block;

int32_t d41f_compress_compute_dim_block(int32_t compress_ratio, int32_t dim,
                                        int32_t elements_per_thread, int32_t max_threads,
                                        d41f_compress_dim_block *out);

#ifdef __cplusplus
}
#endif

#endif /* D41F_ABI_W4B_QUANT_H */
