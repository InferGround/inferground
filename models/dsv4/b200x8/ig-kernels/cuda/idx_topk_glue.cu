/* ig-idx-topk glue (K2-1): extern "C" surface over the vendored TRT-LLM
 * IndexerTopK (cuda/idx-topk/, upstream NVIDIA/TensorRT-LLM main
 * cpp/tensorrt_llm/kernels/indexerTopK.cu) plus the allowed-mask scatter
 * that turns its top-k indices into the u8 visibility row the dsv4
 * attention path consumes. The vendored TU stays verbatim; every ig-side
 * adaptation lives here.
 *
 * Decode shape used by the dsv4 engine: one query row per call -
 * logits[numRows=1, numColumns=n_rows] row-major (stride0=n_rows,
 * stride1=1), seqLens[0]=n_rows, next_n=1, compressRatio=1. The three
 * upstream dispatch tiers (insertion / radix / split-work with merge)
 * are all reachable through this entry; split-work needs the aux pair
 * sized by ig_idx_topk_radix_blocks_per_row (worst case: 10 blocks/row).
 *
 * Kernels are compiled with __CUDA_ARCH__ >= 900 bodies (upstream gate);
 * the wrapper returns 0 on pre-Hopper devices so the caller can fall
 * back to the host selector.
 */

#include "idx-topk/tensorrt_llm/kernels/IndexerTopK.h"
#include "idx-topk/tensorrt_llm/kernels/IndexerTopKLaunchGuard.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>

/* extern "C" twins from the ig_kernels.cu TU (dsv4_kernels.inc /
 * dsa_indexer.inc): declared here so the devpath selftest can drive the
 * full K2-1 chain; the linker binds them to the ig_kernels objects. */
extern "C" {
int ig_dsv4_idx_qprep(void *x_dev, const void *pos_arr_dev, uint32_t n_tokens,
                      uint32_t n_head, uint32_t head_dim, uint32_t n_rot,
                      uint32_t pos0, uint32_t n_ctx_orig, float freq_base,
                      float freq_scale, float ext_factor, float attn_factor,
                      float beta_fast, float beta_slow);
int ig_idx_score_one_f32(void *scores_dev, void *seq_lens_dev,
                         const void *rows_dev, const void *q_dev,
                         const void *weights_dev, const void *key_cache_dev,
                         uint32_t cap, uint32_t n_head, uint32_t head_dim,
                         float scale);
}

/* K2-1: zero the visibility row then set 1 at each of the top-k selected
 * indices (TRT IndexerTopK output). Replaces the host top-k sort + full-mask
 * H2D write (debt v3). Single block: cap is the compressed-row capacity
 * (ctx/ratio + 2); the live width comes from a device scalar, and the
 * prewrite zeroes the [width, cap) tail so a later constant-bound scan can
 * never see a stale selection bit. */
__global__ static void idx_mask_scatter_kernel(
        uint8_t *mask, const int *indices, const int *rows_dev, uint32_t cap,
        uint32_t top_k) {
    int live = *rows_dev;
    if (live < 0) live = 0;
    uint32_t n_rows = (uint32_t)live;
    if (n_rows > cap) n_rows = cap;
    for (uint32_t i = threadIdx.x; i < n_rows; i += blockDim.x)
        mask[i] = 0;
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < top_k; i += blockDim.x) {
        const int c = indices[i];
        if (c >= 0 && (uint32_t)c < n_rows) mask[c] = 1;
    }
}

extern "C" int ig_idx_mask_scatter(
        void *mask_dev, const void *indices_dev, const void *rows_dev,
        uint32_t cap, uint32_t top_k) {
    if (!mask_dev || !indices_dev || !rows_dev || cap == 0 || top_k == 0 ||
        top_k > cap) {
        return 0;
    }
    idx_mask_scatter_kernel<<<1, 1024>>>(
            (uint8_t *)mask_dev, (const int *)indices_dev,
            (const int *)rows_dev, cap, top_k);
    return cudaGetLastError() == cudaSuccess;
}

/* Blocks-per-row the decode entry will dispatch to; callers size the aux
 * pair (outLogitsAux/outIndicesAux, each numRows*bp*topK ints) with this.
 * <=0 mirrors upstream: use the internal default threshold. */
extern "C" int ig_idx_topk_radix_blocks_per_row(int n_rows) {
    return tensorrt_llm::kernels::computeIndexerTopKDecodeBlocksPerRow(
            1, n_rows, 0);
}

/* S-4 M1: same helper for the ROW-BATCHED entry (numRows > 1). The dispatch
 * tier (and therefore the kernel instantiation) depends on both numRows and
 * numColumns, so a caller that needs the batched launch to reproduce the
 * single-row one bit for bit must compare this value against the single-row
 * one (numRows == 1). */
extern "C" int ig_idx_topk_radix_rows_blocks_per_row(int num_rows,
                                                     int num_columns) {
    return tensorrt_llm::kernels::computeIndexerTopKDecodeBlocksPerRow(
            num_rows, num_columns, 0);
}

/* S-4 M1: row-batched fp32 decode top-k.
 *
 * One launch for `num_rows` query rows: scores are `num_rows` rows of
 * `stride0` floats (row r occupies [r*stride0, r*stride0+num_columns)), the
 * per-row valid count comes from `seq_lens_dev[num_rows]` (the row's causal
 * width, written by ig_idx_score_rows_batched), and indices go to
 * `indices_dev[num_rows*top_k]`. This is the vendored IndexerTopK decode entry
 * with numRows > 1 (its upstream batch shape: next_n == 1, compressRatio == 1,
 * per-row seqLens), i.e. no new selection arithmetic — only the launch shape
 * changes. Same refusal contract as the single-row wrapper: 0 means "not
 * launched / refused loudly", never a silent partial fill. */
extern "C" int ig_idx_topk_radix_rows(
        void *indices_dev, const void *scores_dev, const void *seq_lens_dev,
        void *aux_logits_dev, void *aux_indices_dev, int num_rows,
        int num_columns, int stride0, int top_k) {
    if (!indices_dev || !scores_dev || !seq_lens_dev || num_rows <= 0 ||
        num_columns <= 0 || stride0 < num_columns || top_k <= 0 ||
        top_k > num_columns) {
        return 0;
    }
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                               dev) != cudaSuccess ||
        major < 9) {
        return 0;
    }
    const int bp = tensorrt_llm::kernels::computeIndexerTopKDecodeBlocksPerRow(
            num_rows, num_columns, 0);
    if (bp > 1 && (!aux_logits_dev || !aux_indices_dev)) {
        return 0;
    }
    if (!tensorrt_llm::kernels::indexerTopKDecodeLaunchFits(
                num_rows, num_columns, top_k, 0)) {
        if (std::getenv("IG_IDX_TOPK_DEBUG")) {
            std::fprintf(stderr,
                    "ig_idx_topk_radix_rows: launch budget refused rows=%d "
                    "n=%d k=%d -> caller must fail loud\n",
                    num_rows, num_columns, top_k);
        }
        return 0;
    }
    (void)cudaGetLastError();
    tensorrt_llm::kernels::invokeIndexerTopKDecode(
            (const float *)scores_dev, (const int *)seq_lens_dev,
            (int *)indices_dev, (float *)aux_logits_dev,
            (int *)aux_indices_dev, 0 /* splitWorkThreshold: upstream default */,
            num_rows, num_columns, stride0, 1 /* stride1 */, 1 /* next_n */,
            top_k, 1 /* compressRatio */, 0 /* stream */);
    const cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
        std::fprintf(stderr,
                "ig_idx_topk_radix_rows: launch error rows=%d n=%d k=%d: %s\n",
                num_rows, num_columns, top_k, cudaGetErrorString(launch_err));
        return 0;
    }
    return 1;
}

/* S-4 M1: row-batched visibility scatter — one block per row.
 *
 * Row r owns `mask[r*cap .. (r+1)*cap)` and its causal width `widths[r]`. The
 * gate state is DATA, not launch structure: a row whose width does not exceed
 * top_k gets the identity selection (every visible row selected, i.e. the
 * "all rows are visible" case the per-token path expressed by not selecting at
 * all), and a row whose width exceeds top_k gets the top-k scatter from
 * `indices[r*top_k .. (r+1)*top_k)`. One launch therefore covers the whole
 * sub-chunk whichever rows crossed the gate (the `-1` prefill + valid-count
 * consumption form; the vendored top-k's own `rowLen <= topK` shortcut writes
 * exactly that identity list plus `-1` padding, which this branch reproduces
 * without reading the index set). */
__global__ static void idx_mask_scatter_rows_kernel(
        uint8_t *mask, const int *indices, const int *widths, uint32_t cap,
        uint32_t top_k) {
    const uint32_t row = blockIdx.x;
    int live = widths[row];
    if (live < 0) live = 0;
    uint32_t n_rows = (uint32_t)live;
    if (n_rows > cap) n_rows = cap;
    uint8_t *m = mask + (uint64_t)row * cap;
    for (uint32_t i = threadIdx.x; i < cap; i += blockDim.x) m[i] = 0;
    __syncthreads();
    if (n_rows <= top_k) {
        for (uint32_t i = threadIdx.x; i < n_rows; i += blockDim.x) m[i] = 1;
        return;
    }
    const int *sel = indices + (uint64_t)row * top_k;
    for (uint32_t i = threadIdx.x; i < top_k; i += blockDim.x) {
        const int c = sel[i];
        if (c >= 0 && (uint32_t)c < n_rows) m[c] = 1;
    }
}

extern "C" int ig_idx_mask_scatter_rows(
        void *mask_dev, const void *indices_dev, const void *widths_dev,
        uint32_t num_rows, uint32_t cap, uint32_t top_k) {
    if (!mask_dev || !indices_dev || !widths_dev || num_rows == 0 || cap == 0 ||
        top_k == 0 || top_k > cap) {
        return 0;
    }
    idx_mask_scatter_rows_kernel<<<num_rows, 256>>>(
            (uint8_t *)mask_dev, (const int *)indices_dev,
            (const int *)widths_dev, cap, top_k);
    return cudaGetLastError() == cudaSuccess;
}

/* Single-row fp32 decode top-k over scores_dev[n_rows]. indices_dev
 * receives the top_k selected column indices (unordered set; values are
 * positions in [0, n_rows)). seq_lens_dev is a 1-int device buffer
 * holding n_rows. Returns 0 (caller falls back to the host selector) on
 * null/shape errors, pre-Hopper devices, or a dispatch the driver would
 * reject. The release sync_check_cuda_error is a no-op, so the wide-k
 * launch-budget refusal and any residual launch error are checked here
 * instead of being swallowed (TICKET-idx-topk-radix-wide-k). */
extern "C" int ig_idx_topk_radix(
        void *indices_dev, const void *scores_dev, const void *seq_lens_dev,
        void *aux_logits_dev, void *aux_indices_dev, int num_columns,
        int top_k) {
    /* A2.10 5-5: num_columns is the CONSTANT capacity (the buffer width the
     * graph was captured with). The live row count is seqLens[0], written on
     * the device by ig_idx_score_one_f32; the vendored kernel computes
     * rowEnd = seqLens[0]/compressRatio and only scans that prefix, so the
     * launch geometry is width-independent and the graph replays unchanged
     * across the growing context. */
    if (!indices_dev || !scores_dev || !seq_lens_dev || num_columns <= 0 ||
        top_k <= 0 || top_k > num_columns) {
        return 0;
    }
    /* kernels are empty stubs below sm_90 (upstream __CUDA_ARCH__ gate):
     * a launch there silently leaves indices untouched - refuse instead */
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                               dev) != cudaSuccess ||
        major < 9) {
        return 0;
    }
    const int bp = tensorrt_llm::kernels::computeIndexerTopKDecodeBlocksPerRow(
            1, num_columns, 0);
    if (bp > 1 && (!aux_logits_dev || !aux_indices_dev)) {
        return 0;
    }
    /* Wide-k launch-budget guard (fix A): the split+merge dispatch sizes
     * dynamic shared memory linearly in topK on top of the cub temp storage
     * in each instance's static shared and never opts in with
     * cudaFuncSetAttribute, so the driver rejects the launch once the total
     * exceeds the device default budget. Refuse before launching (return 0 =
     * host fallback) instead of leaving the output buffer unwritten. */
    if (!tensorrt_llm::kernels::indexerTopKDecodeLaunchFits(1, num_columns,
                                                            top_k, 0)) {
        if (std::getenv("IG_IDX_TOPK_DEBUG")) {
            std::fprintf(stderr,
                    "ig_idx_topk_radix: launch budget refused n=%d k=%d -> "
                    "host fallback\n",
                    num_columns, top_k);
        }
        return 0;
    }
    /* Drop any stale error so the post-launch check attributes an error to
     * this dispatch only. */
    (void)cudaGetLastError();
    tensorrt_llm::kernels::invokeIndexerTopKDecode(
            (const float *)scores_dev, (const int *)seq_lens_dev,
            (int *)indices_dev, (float *)aux_logits_dev,
            (int *)aux_indices_dev,
            0 /* splitWorkThreshold: upstream default */, 1 /* numRows */,
            num_columns /* numColumns */, num_columns /* stride0 */,
            1 /* stride1 */, 1 /* next_n */, top_k, 1 /* compressRatio */,
            0 /* stream */);
    const cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
        std::fprintf(stderr,
                "ig_idx_topk_radix: launch error n=%d k=%d: %s -> host "
                "fallback\n",
                num_columns, top_k, cudaGetErrorString(launch_err));
        return 0;
    }
    return 1;
}

/* Selftest gate surface (TICKET-idx-topk-radix-wide-k): the launch-budget
 * verdict the wrapper used, and a deterministic probe that an over-budget
 * launch error is observable rather than swallowed. */
extern "C" int ig_idx_topk_radix_launch_fits(int n_rows, int top_k) {
    return tensorrt_llm::kernels::indexerTopKDecodeLaunchFits(1, n_rows, top_k,
                                                              0);
}

extern "C" int ig_idx_topk_cuda_error_gate(void) {
    return tensorrt_llm::kernels::indexerTopKDecodeErrorVisibilityProbe();
}

/* ---- selftest: three dispatch tiers vs host (score desc, idx asc) ---- */

namespace {

uint32_t lcg_state = 0x1234u;
float lcg_randf() {
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return (float)(lcg_state >> 8) * (1.0f / 16777216.0f) * 3.0f - 1.0f;
}

/* Case paths. kPathGpu: the launch budget must fit and the kernel must run
 * on the device (indices compared to the host reference). kPathRefuse: the
 * budget must be short, the wrapper must return the fallback marker (0) and
 * leave the index buffer untouched (host fallback). kPathAuto: either path is
 * acceptable, but the budget verdict and the wrapper result must agree - a
 * "fits" verdict whose launch still fails would be a guard miss. */
enum { kPathRefuse = 0, kPathGpu = 1, kPathAuto = -1 };

int radix_case(float *h_scores, int n_rows, int top_k, uint8_t *h_mask_ref,
               uint8_t *h_mask_dev, int path) {
    /* host reference: top_k by (score desc, index asc) */
    std::vector<int> order(n_rows);
    for (int i = 0; i < n_rows; i++) order[i] = i;
    std::nth_element(order.begin(), order.begin() + top_k, order.end(),
            [&](int a, int b) {
                if (h_scores[a] != h_scores[b]) return h_scores[a] > h_scores[b];
                return a < b;
            });
    std::vector<int> sel(order.begin(), order.begin() + top_k);
    std::sort(sel.begin(), sel.end());

    float *d_scores;
    int *d_indices, *d_seqlen, *d_aux_i, *d_rows;
    float *d_aux_f;
    uint8_t *d_mask;
    cudaMalloc(&d_scores, (size_t)n_rows * 4);
    cudaMalloc(&d_indices, (size_t)top_k * 4);
    cudaMalloc(&d_seqlen, 4);
    cudaMalloc(&d_rows, 4);
    cudaMalloc(&d_mask, n_rows);
    const int bp = ig_idx_topk_radix_blocks_per_row(n_rows);
    cudaMalloc(&d_aux_f, (size_t)std::max(bp, 1) * top_k * 4);
    cudaMalloc(&d_aux_i, (size_t)std::max(bp, 1) * top_k * 4);
    cudaMemcpy(d_scores, h_scores, (size_t)n_rows * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_seqlen, &n_rows, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rows, &n_rows, 4, cudaMemcpyHostToDevice);
    cudaMemset(d_mask, 0xAA, n_rows); /* poison: scatter must rewrite all */
    /* Poison the index buffer too: a refusal must leave it untouched so a
     * caller that ignores the marker cannot read a plausible-looking index. */
    cudaMemset(d_indices, 0x5A, (size_t)top_k * 4);

    const int fits = ig_idx_topk_radix_launch_fits(n_rows, top_k);
    const int wrapper = ig_idx_topk_radix(d_indices, d_scores, d_seqlen,
                                          d_aux_f, d_aux_i, n_rows, top_k);
    int ok = 1;
    const int used_gpu = (wrapper == 1);

    if (path == kPathGpu && fits != 1) {
        std::printf("idx_topk_radix selftest: FAIL expected the budget to fit "
                    "n=%d k=%d fits=%d\n", n_rows, top_k, fits);
        ok = 0;
    }
    if (path == kPathGpu && wrapper != 1) {
        std::printf("idx_topk_radix selftest: FAIL expected a GPU launch "
                    "n=%d k=%d fits=%d wrapper=%d\n",
                    n_rows, top_k, fits, wrapper);
        ok = 0;
    }
    if (path == kPathRefuse && fits != 0) {
        std::printf("idx_topk_radix selftest: FAIL expected a budget refusal "
                    "n=%d k=%d fits=%d\n", n_rows, top_k, fits);
        ok = 0;
    }
    if (path == kPathRefuse && wrapper != 0) {
        std::printf("idx_topk_radix selftest: FAIL expected a refusal "
                    "n=%d k=%d fits=%d wrapper=%d\n",
                    n_rows, top_k, fits, wrapper);
        ok = 0;
    }
    if (path == kPathAuto && fits != wrapper) {
        std::printf("idx_topk_radix selftest: FAIL guard/wrapper disagree "
                    "n=%d k=%d fits=%d wrapper=%d\n",
                    n_rows, top_k, fits, wrapper);
        ok = 0;
    }

    if (used_gpu) {
        std::vector<int> h_sel(top_k);
        cudaMemcpy(h_sel.data(), d_indices, (size_t)top_k * 4,
                   cudaMemcpyDeviceToHost);
        std::sort(h_sel.begin(), h_sel.end());
        for (int i = 0; i < top_k; i++) {
            if (h_sel[i] != sel[i]) {
                std::printf("idx_topk_radix selftest: MISMATCH n=%d k=%d "
                            "pos %d: dev=%d ref=%d\n",
                            n_rows, top_k, i, h_sel[i], sel[i]);
                ok = 0;
                break;
            }
        }
        std::printf("idx_topk_radix selftest: GPU n=%d k=%d bp=%d fits=%d\n",
                    n_rows, top_k, bp, fits);
    } else {
        /* The refusal must not have written the index buffer at all. */
        std::vector<uint32_t> h_poison(top_k);
        cudaMemcpy(h_poison.data(), d_indices, (size_t)top_k * 4,
                   cudaMemcpyDeviceToHost);
        for (int i = 0; i < top_k; i++) {
            if (h_poison[i] != 0x5A5A5A5Au) {
                std::printf("idx_topk_radix selftest: FAIL refusal wrote "
                            "index buffer n=%d k=%d pos %d: 0x%08x\n",
                            n_rows, top_k, i, h_poison[i]);
                ok = 0;
                break;
            }
        }
        std::printf("idx_topk_radix selftest: GUARDED n=%d k=%d fits=%d "
                    "-> host fallback (index buffer untouched)\n",
                    n_rows, top_k, fits);
    }

    /* visibility row: the device path scatters the device indices; the
     * fallback path builds the same row from the host selector. Both must
     * equal the reference exactly. */
    for (int i = 0; i < n_rows; i++) h_mask_ref[i] = 0;
    for (int c : sel) h_mask_ref[c] = 1;
    if (used_gpu) {
        ok = ok && ig_idx_mask_scatter(d_mask, d_indices, d_rows, n_rows, top_k);
        cudaMemcpy(h_mask_dev, d_mask, n_rows, cudaMemcpyDeviceToHost);
    } else {
        for (int i = 0; i < n_rows; i++) h_mask_dev[i] = h_mask_ref[i];
    }
    cudaDeviceSynchronize();
    for (int i = 0; i < n_rows && ok; i++) {
        if (h_mask_dev[i] != h_mask_ref[i]) {
            std::printf("idx_topk_radix selftest: MASK mismatch n=%d "
                        "k=%d row %d: dev=%u ref=%u\n",
                        n_rows, top_k, i, h_mask_dev[i], h_mask_ref[i]);
            ok = 0;
        }
    }
    cudaFree(d_scores);
    cudaFree(d_indices);
    cudaFree(d_seqlen);
    cudaFree(d_rows);
    cudaFree(d_mask);
    cudaFree(d_aux_f);
    cudaFree(d_aux_i);
    return ok;
}

} // namespace

extern "C" int ig_idx_topk_radix_selftest(void) {
    /* tier coverage: insertion (n < 12288), radix (12288 <= n < 200k, incl.
     * the multi-block split+merge dispatch), split-work (>= 200k). The ticket
     * boundary {13000,2048} is kPathAuto: on the current CUDA 13 / sm_100a
     * toolkit the driver attrs fit it, so it must run on the GPU and match the
     * host; a toolkit whose cub temp storage is larger must refuse it via the
     * guard and then match the host through the fallback. */
    const int cases[][3] = {
            {2050, 512, kPathGpu},    /* insertion, bp=1 */
            {13000, 512, kPathGpu},   /* radix, bp>1 split+merge (production k) */
            {13000, 2048, kPathAuto}, /* ticket boundary (toolkit-dependent) */
            {200100, 512, kPathGpu},  /* split-work tier (forced bp=10) */
    };
    int ok = 1;
    for (auto &c : cases) {
        const int n = c[0], k = c[1], path = c[2];
        std::vector<float> scores(n);
        for (int i = 0; i < n; i++) scores[i] = lcg_randf();
        std::vector<uint8_t> ref(n), dev(n);
        ok = ok && radix_case(scores.data(), n, k, ref.data(), dev.data(),
                              path);
    }

    /* silent-cuda-error gate: an over-budget launch must be rejected by the
     * driver and the rejection must be observable, not swallowed. */
    if (!ig_idx_topk_cuda_error_gate()) {
        std::printf("idx_topk_radix selftest: FAIL over-budget launch error "
                    "not observable\n");
        ok = 0;
    } else {
        std::printf("idx_topk_radix selftest: cuda error visibility gate PASS\n");
    }

    /* attribute evidence: per-instance static/dynamic/max-dynamic shared for
     * the production k=512 and the wide-k boundary (driver truth, not the
     * hard-coded 48KB/2048 the ticket warns about). */
    const int diag_k[2] = {512, 2048};
    for (int ki = 0; ki < 2; ki++) {
        tensorrt_llm::kernels::IndexerTopKDecodeLaunchBudget b{};
        tensorrt_llm::kernels::indexerTopKDecodeLaunchBudgetQuery(
                1, 13000, diag_k[ki], 0, &b);
        std::printf("idx_topk_radix selftest: budget n=13000 k=%d bp=%d "
                    "default=%zu optin=%zu split(static=%zu dyn=%zu maxdyn=%d "
                    "fit=%d) merge(static=%zu dyn=%zu maxdyn=%d fit=%d)\n",
                    diag_k[ki], b.blocksPerRow, b.defaultSharedPerBlock,
                    b.optinSharedPerBlock, b.splitStatic, b.splitDynamic,
                    b.splitMaxDynamic, b.splitFits, b.mergeStatic,
                    b.mergeDynamic, b.mergeMaxDynamic, b.mergeFits);
    }

    /* Driver-derived first-refused top_k for n=13000: part1 requests
     * 2*top_k ints (8 B/row), the merge instance top_k ints (4 B/row), so the
     * first k that no longer fits is min(maxDyn_split/8, maxDyn_merge/4)+1.
     * This is the "first failing k" the ticket asked to bisect, read from the
     * runtime attrs instead of hard-coded. */
    tensorrt_llm::kernels::IndexerTopKDecodeLaunchBudget b{};
    tensorrt_llm::kernels::indexerTopKDecodeLaunchBudgetQuery(1, 13000, 512, 0,
                                                              &b);
    int first_refused = -1;
    if (b.blocksPerRow > 1 && b.splitMaxDynamic > 0 && b.mergeMaxDynamic > 0) {
        const int k_split = (int)(b.splitMaxDynamic / 8) + 1;
        const int k_merge = (int)(b.mergeMaxDynamic / 4) + 1;
        first_refused = std::min(k_split, k_merge);
    }
    std::printf("idx_topk_radix selftest: n=13000 predicted first refused k=%d "
                "(split max k=%d merge max k=%d)\n",
                first_refused, (int)(b.splitMaxDynamic / 8),
                (int)(b.mergeMaxDynamic / 4));

    /* Fallback-path proof that does not depend on the toolkit's cub size: from
     * the driver-derived threshold, a k that must not fit. The guard must
     * refuse it and the caller's host selector must reproduce the reference. */
    if (first_refused > 0 && first_refused <= 13000) {
        std::vector<float> scores(13000);
        for (int i = 0; i < 13000; i++) scores[i] = lcg_randf();
        std::vector<uint8_t> ref(13000), dev(13000);
        ok = ok && radix_case(scores.data(), 13000, first_refused, ref.data(),
                              dev.data(), kPathRefuse);
    } else {
        std::printf("idx_topk_radix selftest: no refusal possible at n=13000 "
                    "(every top_k fits); fallback case skipped\n");
    }
    return ok;
}

/* ---- devpath selftest: the FULL K2-1 device selection chain ----------
 * qprep (rope tail + QAT, dsv4_kernels.inc) -> score_one_f32 (f32 cache,
 * dsa_indexer.inc) -> topk_radix + mask_scatter (this TU) vs host twins
 * that mirror the engine's host reference (dsv4.rs rope_tail_host +
 * qat_row + indexer_allowed) op-for-op. ext_factor stays 0 (production
 * RopeCfg): the yarn branch is the shared mla_rope_yarn helper already
 * covered by the comp_step selftest. Positions stay small so the device
 * fast-math sinf/cosf and the host libm agree well inside the QAT grid
 * (the e2m1 snap absorbs the residual rope ulps; the boundary-flip
 * probability at |theta| < 1 is ~1e-6/element, deterministic per seed). */

namespace {

/* host twin of the device QAT helpers (dsv4_kernels.inc: serial
 * dsv4_qat_row_dev is the reference; the parallel twin is bit-exact
 * with it per its N1-S12b comment) */
void devpath_hadamard128(float *x) {
    for (uint32_t stride = 1; stride < 128; stride <<= 1) {
        for (uint32_t base = 0; base < 128; base += 2u * stride) {
            for (uint32_t i = 0; i < stride; i++) {
                const float a = x[base + i];
                const float b = x[base + stride + i];
                x[base + i] = a + b;
                x[base + stride + i] = a - b;
            }
        }
    }
    for (uint32_t i = 0; i < 128; i++) x[i] *= 0.08838834764831845f;
}

float devpath_e2m1_roundtrip(float x) {
    const float vals[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float sign = x < 0.0f ? -1.0f : 1.0f;
    const float ax = fminf(fabsf(x), 6.0f);
    int best = 0;
    float best_diff = fabsf(ax - vals[0]);
    for (int i = 1; i < 8; i++) {
        const float diff = fabsf(ax - vals[i]);
        if (diff < best_diff || (diff == best_diff && (i & 1) == 0 && (best & 1) != 0)) {
            best = i;
            best_diff = diff;
        }
    }
    return sign * vals[best];
}

void devpath_qat_row(float *x) {
    devpath_hadamard128(x);
    for (uint32_t off = 0; off < 128; off += 32u) {
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32u; i++) amax = fmaxf(amax, fabsf(x[off + i]));
        if (amax < 7.052966104933725e-38f) amax = 7.052966104933725e-38f;
        const float scale = exp2f(ceilf(log2f(amax / 6.0f)));
        for (uint32_t i = 0; i < 32u; i++) {
            float v = fminf(fmaxf(x[off + i] / scale, -6.0f), 6.0f);
            x[off + i] = devpath_e2m1_roundtrip(v) * scale;
        }
    }
}

/* host twin of dsv4.rs rope_tail_host (ext_factor == 0 arm) */
void devpath_rope_tail(float *x, uint32_t n_head, uint32_t head_dim,
                       uint32_t n_rot, uint32_t pos, float freq_base,
                       float freq_scale, float attn_factor) {
    const uint32_t n_nope = head_dim - n_rot;
    const float theta_scale = powf(freq_base, -2.0f / (float)n_rot);
    for (uint32_t h = 0; h < n_head; h++) {
        float *t = x + (uint64_t)h * head_dim + n_nope;
        float theta_extrap = (float)pos;
        for (uint32_t i = 0; i < n_rot; i += 2u) {
            const float theta = freq_scale * theta_extrap;
            const float c = cosf(theta) * attn_factor;
            const float s = sinf(theta) * attn_factor;
            const float x0 = t[i], x1 = t[i + 1u];
            t[i] = x0 * c - x1 * s;
            t[i + 1u] = x0 * s + x1 * c;
            theta_extrap *= theta_scale;
        }
    }
}

int devpath_case(uint32_t n_tok, uint32_t n_rows, uint32_t top_k,
                 uint32_t use_pos_arr) {
    const uint32_t n_head = 64, head_dim = 128, n_rot = 64;
    const float freq_base = 10000.0f, freq_scale = 1.0f / 16.0f;
    const float attn_factor = 1.0f;
    const float scale = 1.0f / sqrtf((float)(head_dim * n_head));
    const uint32_t pos0 = 8;

    std::vector<float> q((size_t)n_tok * n_head * head_dim);
    std::vector<float> w((size_t)n_tok * n_head);
    std::vector<float> cache((size_t)n_rows * head_dim);
    for (auto &v : q) v = lcg_randf();
    for (auto &v : w) v = 0.5f + lcg_randf();
    for (auto &v : cache) v = lcg_randf();
    std::vector<uint32_t> pos(n_tok);
    for (uint32_t t = 0; t < n_tok; t++) pos[t] = pos0 + t;

    /* device: qprep the whole batch in place (pos_arr or pos0 path),
     * then per token score -> topk -> scatter, exactly as the engine */
    float *d_q;
    float *d_w, *d_scores;
    float *d_cache;
    int *d_ix, *d_seqlen, *d_aux_i, *d_rows;
    float *d_aux_f;
    uint8_t *d_mask;
    uint32_t *d_pos = nullptr;
    cudaMalloc(&d_q, q.size() * 4);
    cudaMalloc(&d_w, w.size() * 4);
    cudaMalloc(&d_cache, cache.size() * 4);
    cudaMalloc(&d_scores, (size_t)n_rows * 4);
    cudaMalloc(&d_ix, (size_t)top_k * 4);
    cudaMalloc(&d_seqlen, 4);
    cudaMalloc(&d_rows, 4);
    cudaMalloc(&d_mask, n_rows);
    const int bp = std::max(ig_idx_topk_radix_blocks_per_row((int)n_rows), 1);
    cudaMalloc(&d_aux_f, (size_t)bp * top_k * 4);
    cudaMalloc(&d_aux_i, (size_t)bp * top_k * 4);
    if (use_pos_arr) cudaMalloc(&d_pos, n_tok * 4);
    cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cache, cache.data(), cache.size() * 4, cudaMemcpyHostToDevice);
    if (use_pos_arr) cudaMemcpy(d_pos, pos.data(), n_tok * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rows, &n_rows, 4, cudaMemcpyHostToDevice);

    int ok = ig_dsv4_idx_qprep(d_q, d_pos, n_tok, n_head, head_dim, n_rot,
                               pos0, 0, freq_base, freq_scale, 0.0f,
                               attn_factor, 0.0f, 0.0f);
    if (!ok) std::printf("idx devpath selftest: qprep refused\n");

    /* host reference rows (rope + QAT on a copy) and qprep check */
    std::vector<float> qref(q);
    float q_diff = 0.0f;
    if (ok) {
        for (uint32_t t = 0; t < n_tok; t++) {
            float *row = &qref[(size_t)t * n_head * head_dim];
            devpath_rope_tail(row, n_head, head_dim, n_rot, pos[t],
                              freq_base, freq_scale, attn_factor);
            for (uint32_t h = 0; h < n_head; h++)
                devpath_qat_row(row + h * head_dim);
        }
        std::vector<float> qdev(q.size());
        cudaMemcpy(qdev.data(), d_q, q.size() * 4, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < q.size(); i++) {
            const float r = qref[i];
            q_diff = fmaxf(q_diff, fabsf(qdev[i] - r));
            if (fabsf(qdev[i] - r) > 2.0e-3f * fmaxf(1.0f, fabsf(r))) {
                if (ok) std::printf("idx devpath selftest: qprep MISMATCH "
                                    "at %zu: %g vs %g\n", i, qdev[i], r);
                ok = 0;
            }
        }
    }

    /* per-token chain: score -> topk -> scatter, vs host scores/sort */
    for (uint32_t t = 0; t < n_tok && ok; t++) {
        const float *qrow = &qref[(size_t)t * n_head * head_dim];
        ok = ig_idx_score_one_f32(d_scores, d_seqlen, d_rows,
                                  (const char *)d_q + (size_t)t * n_head * head_dim * 4,
                                  (const char *)d_w + (size_t)t * n_head * 4,
                                  d_cache, n_rows, n_head, head_dim, scale);
        if (!ok) {
            std::printf("idx devpath selftest: score refused t=%u\n", t);
            break;
        }
        /* host reference scores (same association as the kernel) */
        std::vector<float> ref(n_rows);
        for (uint32_t r = 0; r < n_rows; r++) {
            const float *kv = &cache[(size_t)r * head_dim];
            float s = 0.0f;
            for (uint32_t h = 0; h < n_head; h++) {
                const float *qh = qrow + h * head_dim;
                float dot = 0.0f;
                for (uint32_t d = 0; d < head_dim; d++) dot += qh[d] * kv[d];
                s += fmaxf(dot * scale, 0.0f) * w[(size_t)t * n_head + h];
            }
            ref[r] = s;
        }
        std::vector<float> dev(n_rows);
        cudaMemcpy(dev.data(), d_scores, (size_t)n_rows * 4, cudaMemcpyDeviceToHost);
        float s_diff = 0.0f;
        for (uint32_t r = 0; r < n_rows; r++)
            s_diff = fmaxf(s_diff, fabsf(dev[r] - ref[r]));
        if (s_diff > 2.0e-3f) {
            std::printf("idx devpath selftest: score MISMATCH t=%u "
                        "max diff %.2e\n", t, s_diff);
            ok = 0;
            break;
        }
        /* top-k by (score desc, index asc), mask compare - exact */
        std::vector<int> order(n_rows);
        for (uint32_t i = 0; i < n_rows; i++) order[i] = (int)i;
        std::nth_element(order.begin(), order.begin() + top_k, order.end(),
                [&](int a, int b) {
                    if (ref[a] != ref[b]) return ref[a] > ref[b];
                    return a < b;
                });
        std::vector<uint8_t> mask_ref(n_rows, 0);
        for (uint32_t i = 0; i < top_k; i++) mask_ref[order[i]] = 1;
        ok = ok && ig_idx_topk_radix(d_ix, d_scores, d_seqlen, d_aux_f,
                                     d_aux_i, (int)n_rows, (int)top_k);
        ok = ok && ig_idx_mask_scatter(d_mask, d_ix, d_rows, n_rows, top_k);
        std::vector<uint8_t> mask_dev(n_rows);
        cudaMemcpy(mask_dev.data(), d_mask, n_rows, cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize();
        for (uint32_t r = 0; r < n_rows && ok; r++) {
            if (mask_dev[r] != mask_ref[r]) {
                std::printf("idx devpath selftest: MASK mismatch t=%u "
                            "row %u: dev=%u ref=%u\n", t, r, mask_dev[r],
                            mask_ref[r]);
                ok = 0;
            }
        }
    }
    std::printf("idx devpath selftest: n_tok=%u n_rows=%u pos_arr=%u "
                "top_k=%u: %s (qprep max diff %.2e)\n",
                n_tok, n_rows, use_pos_arr, top_k, ok ? "PASS" : "FAIL",
                q_diff);
    cudaFree(d_q);
    cudaFree(d_w);
    cudaFree(d_cache);
    cudaFree(d_scores);
    cudaFree(d_ix);
    cudaFree(d_seqlen);
    cudaFree(d_rows);
    cudaFree(d_mask);
    cudaFree(d_aux_f);
    cudaFree(d_aux_i);
    if (d_pos) cudaFree(d_pos);
    return ok;
}

} // namespace

extern "C" int ig_idx_devpath_selftest(void) {
    /* production shape (n_idx_head 64, n_idx_dim 128, top_k 512): one
     * insertion-tier row count, one multi-block radix count; both
     * qprep position modes (pos0 consecutive / pos_arr) */
    return devpath_case(3, 600, 512, 0) &&
           devpath_case(2, 13000, 512, 1);
}
