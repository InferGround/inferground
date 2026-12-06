/* Cell-4 S1 (routing P1): merged "topk indices -> page-row dense-half direct
 * write" kernel. One launch replaces the idx_mask_scatter +
 * paged_row_mask_compact pair on the IG_ROUTE_P1=1 lane: the same top-k
 * index set the two old kernels consume is written straight into the page
 * row, with no u8 mask round trip and no compaction scan (form reference:
 * SGLang topk_transform_paged / vLLM C128A single-kernel transform; terminal
 * form = TRT-LLM direct index output).
 *
 * Bitwise contract with the old pair (OR-mask scatter, then the ascending
 * compact walk): a selected column c is valid when 0 <= c < n_mask with
 * n_mask = min(live width, cap); the mask OR makes duplicate selections
 * idempotent; the compact walk emits each valid column exactly once in
 * ascending logical row order, bounded by topk - swa, and publishes lens
 * plus the [4] u64 attribution counters. The merged kernel emits exactly
 * that set, in exactly that order: a first-occurrence pass collapses
 * duplicate slots (the OR dedupe), then each first occurrence counts the
 * DISTINCT valid values below it to own its ascending rank - no sort, no
 * scan, no global mask. The n_mask <= 0 early return (lens and counters
 * untouched, as in the compact kernels) and every counter fold reproduce
 * the serial compact kernel bit for bit.
 *
 * In-graph safe: one launch, static shared memory only, no host access, no
 * allocation; the two shared accumulators are folded by thread 0 after the
 * final barrier. The kernel lives in the main ig_kernels build (it has no
 * cutlass dependency), so the IG_ROUTE_P1 runtime switch needs no compile
 * cfg and the default build carries the symbol unarmed.
 */

#include <cuda_runtime.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <vector>

/* The pair this kernel replaces, for the selftest A/B (defined in the other
 * main-build TUs; the linker binds them to the ig_kernels objects). */
extern "C" {
int ig_idx_mask_scatter(void *mask_dev, const void *indices_dev,
                        const void *rows_dev, uint32_t cap, uint32_t top_k);
int ig_paged_row_mask_compact(int *row_dev, const void *allowed_dev,
                              const int *dense_tab_dev, const int *rows_dev,
                              int cap, int swa, int topk, int *lens_dev,
                              unsigned long long *ctr_dev, int threads);
}

/* Shared index-set capacity: the largest top_k the engine sizes the index
 * buffers for (n_idx_topk <= 2048, the wide-k radix tier ceiling). */
#define ROUTE_P1_MAX_TOPK 2048

static int route_p1_ok(cudaError_t err, const char *what) {
    if (err == cudaSuccess)
        return 1;
    fprintf(stderr, "ig-kernels: %s: %s\n", what, cudaGetErrorString(err));
    return 0;
}

static __device__ unsigned long long route_p1_now_ns(void) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__global__ static void route_p1_write_kernel(
        int *row, const int *indices, const int *dense_tab,
        const int *rows_dev, int cap, int swa, int topk, int top_k,
        int *lens, unsigned long long *ctr) {
    __shared__ int s_val[ROUTE_P1_MAX_TOPK];   /* selected column per slot  */
    __shared__ unsigned char s_first[ROUTE_P1_MAX_TOPK]; /* first occurrence */
    __shared__ int s_nemit;                    /* total unique valid slots  */
    __shared__ int s_kmax;                     /* largest emitted column    */
    if (blockIdx.x != 0)
        return;
    const int t = (int)threadIdx.x;
    const unsigned long long t0 = ctr ? route_p1_now_ns() : 0ull;
    if (t == 0) {
        s_nemit = 0;
        s_kmax = 0;
    }
    int n_mask = *rows_dev;
    if (n_mask > cap)
        n_mask = cap;
    /* The old compact kernels return here without touching lens or ctr. */
    if (n_mask <= 0)
        return;
    /* Load the index set; out-of-range and negative selections become the
     * sentinel (never below a real column, never emitted). */
    for (int i = t; i < top_k; i += (int)blockDim.x) {
        const int c = indices[i];
        s_val[i] = (c >= 0 && c < n_mask) ? c : INT_MAX;
    }
    __syncthreads();
    /* Phase 1: first-occurrence flags (the OR-mask dedupe basis). A rank
     * must count each VALUE once: duplicates in the index set must not
     * inflate the ascending position of higher values, and only the first
     * slot of each equal group may emit (the OR mask emits each selected
     * column exactly once regardless of multiplicity). */
    for (int i = t; i < top_k; i += (int)blockDim.x) {
        const int v = s_val[i];
        unsigned char first = (unsigned char)(v != INT_MAX);
        if (first) {
            for (int j = 0; j < i; ++j) {
                if (s_val[j] == v) {
                    first = 0;
                    break;
                }
            }
        }
        s_first[i] = first;
    }
    __syncthreads();
    /* Phase 2: rank by count of DISTINCT lower values (see the file
     * comment): the emission order is the ascending logical row order of
     * the compact walk, so every write targets a distinct slot and no
     * output slot is written twice. */
    const int limit = topk - swa;
    for (int i = t; i < top_k; i += (int)blockDim.x) {
        if (!s_first[i])
            continue;
        const int v = s_val[i];
        int less = 0;
        for (int j = 0; j < top_k; ++j) {
            if (s_first[j] && s_val[j] < v)
                ++less;
        }
        if (less >= limit)
            continue;
        row[swa + less] = dense_tab[v];
        atomicAdd(&s_nemit, 1);
        atomicMax(&s_kmax, v);
    }
    __syncthreads();
    if (t == 0) {
        const int n_emit = s_nemit;
        const int w_final = swa + (n_emit < limit ? n_emit : limit);
        if (lens)
            *lens = w_final;
        if (ctr) {
            const unsigned long long t1 = route_p1_now_ns();
            /* Serial loop parity: the scan index stops at n_mask when fewer
             * than `limit` rows were selected, otherwise right after the
             * last emitted column (the early-stop k). */
            ctr[0] +=
                    (unsigned long long)(n_emit >= limit ? (s_kmax + 1)
                                                         : n_mask);
            ctr[1] += (unsigned long long)w_final;
            ctr[2] += (t1 - t0);
            ctr[3] += 1ull;
        }
    }
}

extern "C" int ig_route_p1_write(
        int *row_dev, const void *indices_dev, const int *dense_tab_dev,
        const int *rows_dev, int cap, int swa, int topk, int top_k,
        int *lens_dev, unsigned long long *ctr_dev) {
    /* The same refusal surface as the pair it replaces (scatter: top_k == 0
     * or top_k > cap; compact: null args, cap <= 0, swa < 0, topk <= swa)
     * plus the fixed shared-memory ceiling. A refusal surfaces as a launch
     * error to the caller, never as a silent skip. */
    if (!row_dev || !indices_dev || !dense_tab_dev || !rows_dev ||
        cap <= 0 || swa < 0 || topk <= swa || top_k <= 0 || top_k > cap ||
        top_k > ROUTE_P1_MAX_TOPK) {
        return 0;
    }
    const int nthreads = top_k < 1024 ? top_k : 1024;
    route_p1_write_kernel<<<1, nthreads>>>(
            row_dev, (const int *)indices_dev, dense_tab_dev, rows_dev, cap,
            swa, topk, top_k, lens_dev, ctr_dev);
    return route_p1_ok(cudaGetLastError(), "route p1 write launch");
}

/* ---- S-1 4a (default off, IG_PREFILL_PAGEROW_DEV): SWA half + tail padding
 * of a per-token eager-prefill page row.
 *
 * The engine's eager masked prefill row is built in two stream-ordered
 * launches instead of the historical host build + inline H2D:
 *   1. ig_route_p1_write (above) writes the dense half from the device top-k
 *      index set and publishes sparse_topk_lens = swa + emitted. That kernel
 *      is already proven on device against the scatter + compact pair by
 *      ig_route_p1_selftest (byte compare of page row / lens / counters).
 *   2. this kernel writes the remaining half of build_page_row: the SWA ring
 *      rows [pos+1-n_swa, pos] (row = seq*ring_cap + pos % ring_cap), the -1
 *      not-yet-visible SWA slots, and the -1 tail padding from the lens the
 *      dense writer just published. Reading `lens_dev` in the same stream is
 *      the ordering contract; the host lane never enters this kernel unless
 *      the dense writer ran first (guarded in ig-engine).
 *
 * Equivalence to paged_kv.rs build_page_row / build_page_row_cap is the
 * byte-level CPU test in that file (the arithmetic below is its literal
 * transliteration), plus the engine's one-shot first-row A/B on device.
 * Default off: with IG_PREFILL_PAGEROW_DEV unset this symbol is never
 * launched, so every existing page row keeps its historical bytes. */

__global__ static void pagerow_dev_swa_kernel(
        int *row, const int *lens_dev, int seq, int pos, int ring_cap,
        int swa, int topk) {
    if (blockIdx.x != 0)
        return;
    const int tid = (int)threadIdx.x;
    const int nt = (int)blockDim.x;
    /* Visible SWA positions: min(swa, pos + 1), oldest first. */
    int n_swa = swa;
    if (pos + 1 < n_swa)
        n_swa = pos + 1;
    for (int k = tid; k < n_swa; k += nt) {
        const int t = pos + 1 - n_swa + k;
        row[k] = seq * ring_cap + t % ring_cap;
    }
    for (int k = n_swa + tid; k < swa; k += nt)
        row[k] = -1;
    /* Dense half [swa, w) is already final (launch 1). Pad its tail. */
    const int w = *lens_dev;
    for (int k = w + tid; k < topk; k += nt)
        row[k] = -1;
}

extern "C" int ig_pagerow_dev_swa(
        int *row_dev, const int *lens_dev, int seq, int pos, int ring_cap,
        int swa, int topk) {
    /* Same refusal contract as the other page-row entries: 0 means "not
     * launched", never a silent partial write. `topk <= swa` has no dense
     * capacity, and a non-positive ring capacity has no row arithmetic. */
    if (!row_dev || !lens_dev || swa < 0 || topk <= swa || ring_cap <= 0 ||
        seq < 0 || pos < 0) {
        return 0;
    }
    const int nthreads = topk < 256 ? (topk > 0 ? topk : 1) : 256;
    pagerow_dev_swa_kernel<<<1, nthreads>>>(
            row_dev, lens_dev, seq, pos, ring_cap, swa, topk);
    return route_p1_ok(cudaGetLastError(), "pagerow dev swa launch");
}

/* ---- Round five (default off, IG_PREFILL_PAGEROW_DEV, batch lane): the whole
 * page table of ONE attention call, written on the device.
 *
 * The batched prefill call builds its page table on the host today: for every
 * (layer, run) it walks b rows of `build_page_row_cap` (a `vec![0i32; b*topk]`
 * plus b x topk stores and one ring modulo per SWA slot) and then copies the
 * whole b x topk table through the pinned stage. On the reference lane that is
 * 128 x 640 = 81,920 stores and 320 KiB per call, 344 calls per forward.
 *
 * The table is a pure function of (seq slot, ring capacity, per-row position,
 * per-row visible dense prefix length, the seq's block table), all of which the
 * caller already holds, so the same bytes can be produced in ONE grid = b
 * launch: block i writes row i, and the dense half reads the device block table
 * prefix directly instead of a host-selected copy of it. This is vLLM's
 * placement (page table on the device, once per step) applied to our
 * per-(layer, run) call; it is a placement change, not a math change.
 *
 * Byte contract with `build_page_row_cap` (the shipped host function; the
 * engine's selftest compares EVERY row of the production geometry against it):
 *   SWA half   row[k] = seq*ring_cap + (pos+1-n_swa+k) % ring_cap, k < n_swa,
 *              n_swa = min(swa, pos+1); row[k] = -1 for n_swa <= k < swa.
 *   dense half row[swa+j] = blocks[cnt-len+j], j < len, len = min(cnt, cap),
 *              cap = topk - swa; row[swa+j] = -1 for len <= j < cap.
 *   lens[i]    = swa + len.
 * Both halves and the tail are written every launch, so no caller has to
 * pre-zero the buffer and no stale byte can survive from a previous call.
 *
 * Synchronisation: NONE added and none removed. The launch goes on the calling
 * thread's stream, i.e. after the block-table/meta copies that feed it and
 * before the FMHA launch that consumes it (same stream FIFO), which is exactly
 * where the host build and the H2D of the table sat. The upload it removes did
 * not carry a drain of its own (the four staged copies share the call's
 * trailing drain), so the call's drain count is unchanged.
 *
 * Refusals return 0 without launching (same convention as the sibling page-row
 * entries), never a silent partial write. `blk_rows` is the uploaded block
 * table's row count; the caller proves max(cnt) <= blk_rows before launching
 * (a cnt past the table would read unwritten device bytes, so the guard here is
 * a memory-safety backstop, not a clamp: it degrades that row to an empty dense
 * half instead of reading out of bounds). */
__global__ static void pagerow_prefix_batch_kernel(
        int *rows, int *lens, const int *blocks, const int *cnt,
        const int *pos, int seq, int ring_cap, int swa, int topk,
        int blk_rows) {
    const int i = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int nt = (int)blockDim.x;
    int *row = rows + (size_t)i * (size_t)topk;
    const int p = pos[i];
    /* Visible SWA positions: min(swa, pos + 1), oldest first. */
    int n_swa = swa;
    if (p + 1 < n_swa)
        n_swa = p + 1;
    for (int k = tid; k < n_swa; k += nt) {
        const int t = p + 1 - n_swa + k;
        row[k] = (int)((unsigned)seq * (unsigned)ring_cap +
                       (unsigned)t % (unsigned)ring_cap);
    }
    for (int k = n_swa + tid; k < swa; k += nt)
        row[k] = -1;
    const int cap = topk - swa;
    int len = cnt[i];
    if (len < 0)
        len = 0;
    if (len > cap)
        len = cap;
    int start = cnt[i] - len;
    if (start < 0 || start + len > blk_rows)
        len = 0; /* unreachable: the caller refuses max(cnt) > blk_rows */
    for (int j = tid; j < len; j += nt)
        row[swa + j] = blocks[start + j];
    for (int j = len + tid; j < cap; j += nt)
        row[swa + j] = -1;
    if (tid == 0)
        lens[i] = swa + len;
}

extern "C" int ig_pagerow_prefix_batch(
        int *rows_dev, int *lens_dev, const int *blocks_dev,
        const int *cnt_dev, const int *pos_dev, int b, int seq, int ring_cap,
        int swa, int topk, int blk_rows) {
    if (!rows_dev || !lens_dev || !blocks_dev || !cnt_dev || !pos_dev ||
        b <= 0 || seq < 0 || ring_cap <= 0 || swa <= 0 || topk <= swa ||
        blk_rows <= 0) {
        return 0;
    }
    /* One block per row: the batched form is the point (a per-row launch would
     * trade the host build for 128 launches and could lose). 256 threads cover
     * the 128-wide SWA half and the 512-wide dense half in a few strides. */
    pagerow_prefix_batch_kernel<<<b, 256>>>(
            rows_dev, lens_dev, blocks_dev, cnt_dev, pos_dev, seq, ring_cap,
            swa, topk, blk_rows);
    return route_p1_ok(cudaGetLastError(), "pagerow prefix batch launch");
}

/* ---- selftest: merged kernel vs the scatter + compact pair ---------------
 * Cell-4 S1 gate: the graph-on factory lane is cross-run bitwise
 * nondeterministic (DeepEP dispatch/combine arrival order, the M8-7-Q4 /
 * cross-run reproducibility study family; IG_DETERMINISTIC opt-in exists),
 * so the only valid bitwise proof that the merged kernel is a pure launch
 * merge is an IN-PROCESS on-device A/B: run the historical idx_mask_scatter
 * + paged_row_mask_compact (serial AND the S4-lite-C2 block-parallel
 * default) against ig_route_p1_write on identical synthetic index sets and
 * byte-compare the page row, the lens slot and the attribution counters.
 * Every edge the static equivalence argument rests on gets a case:
 * duplicates (OR-mask dedupe), out-of-range and negative selections, live
 * width below cap, live width above cap (clamp), the n_mask <= 0 early
 * return (lens and counters untouched) and the early-stop boundary where
 * the emitted count reaches topk - swa. dense_tab is the injective
 * tab[i] = i * 7 + 13, so a value/index mixup cannot cancel. ctr[2]
 * (kernel ns) is excluded from the comparison by construction (three
 * different kernels). */

namespace {

struct RouteP1Case {
    const char *name;
    std::vector<int> indices;
    int live; /* rows_dev value */
    int cap;
    int swa;
    int topk;
    bool expect_untouched; /* n_mask <= 0: lens and ctr must survive */
};

uint32_t route_p1_rng = 0x9e3779b9u;
int route_p1_rand(int lo, int hi) { /* [lo, hi) */
    route_p1_rng = route_p1_rng * 1664525u + 1013904223u;
    return lo + (int)(route_p1_rng % (uint32_t)(hi - lo));
}

/* Host twin of the composite scatter + serial compact semantics. */
void route_p1_host_ref(const RouteP1Case &c, std::vector<int> &row_out,
                       int *lens_out, unsigned long long *ctr0_out,
                       unsigned long long *ctr1_out) {
    int n_mask = c.live;
    if (n_mask > c.cap)
        n_mask = c.cap;
    row_out.assign((size_t)c.topk, 0);
    if (n_mask <= 0)
        return; /* both kernels leave lens and ctr untouched */
    std::vector<unsigned char> mask((size_t)n_mask, 0);
    for (int ix : c.indices) {
        if (ix >= 0 && ix < n_mask)
            mask[ix] = 1;
    }
    int w = c.swa;
    int k = 0;
    for (; k < n_mask && w < c.topk; ++k) {
        if (mask[k]) {
            row_out[(size_t)w] = k * 7 + 13;
            ++w;
        }
    }
    *lens_out = w;
    *ctr0_out = (unsigned long long)k;
    *ctr1_out = (unsigned long long)w;
}

int route_p1_case(const RouteP1Case &c) {
    const int k = (int)c.indices.size();
    const int poison = 0x5A5A5A5A;
    int *d_row_ref, *d_row_mt, *d_row_p1;
    int *d_tab, *d_rows, *d_lens_ref, *d_lens_mt, *d_lens_p1, *d_ix;
    unsigned char *d_mask;
    unsigned long long *d_ctr_ref, *d_ctr_mt, *d_ctr_p1;
    const size_t topk_bytes = (size_t)c.topk * 4;
    cudaMalloc(&d_row_ref, topk_bytes);
    cudaMalloc(&d_row_mt, topk_bytes);
    cudaMalloc(&d_row_p1, topk_bytes);
    cudaMalloc(&d_tab, (size_t)c.cap * 4);
    cudaMalloc(&d_rows, 4);
    cudaMalloc(&d_lens_ref, 4);
    cudaMalloc(&d_lens_mt, 4);
    cudaMalloc(&d_lens_p1, 4);
    cudaMalloc(&d_mask, (size_t)c.cap);
    cudaMalloc(&d_ix, (size_t)k * 4);
    cudaMalloc(&d_ctr_ref, 4 * 8);
    cudaMalloc(&d_ctr_mt, 4 * 8);
    cudaMalloc(&d_ctr_p1, 4 * 8);
    cudaMemset(d_row_ref, 0x5A, topk_bytes);
    cudaMemset(d_row_mt, 0x5A, topk_bytes);
    cudaMemset(d_row_p1, 0x5A, topk_bytes);
    cudaMemset(d_mask, 0xA5, (size_t)c.cap);
    cudaMemset(d_lens_ref, 0x5A, 4);
    cudaMemset(d_lens_mt, 0x5A, 4);
    cudaMemset(d_lens_p1, 0x5A, 4);
    cudaMemset(d_ctr_ref, 0, 4 * 8);
    cudaMemset(d_ctr_mt, 0, 4 * 8);
    cudaMemset(d_ctr_p1, 0, 4 * 8);
    cudaMemcpy(d_rows, &c.live, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ix, c.indices.data(), (size_t)k * 4,
               cudaMemcpyHostToDevice);
    std::vector<int> tab((size_t)c.cap);
    for (int i = 0; i < c.cap; ++i)
        tab[(size_t)i] = i * 7 + 13;
    cudaMemcpy(d_tab, tab.data(), (size_t)c.cap * 4, cudaMemcpyHostToDevice);

    int ok = ig_idx_mask_scatter(d_mask, d_ix, d_rows, (uint32_t)c.cap,
                                 (uint32_t)k);
    ok = ok && ig_paged_row_mask_compact(d_row_ref, d_mask, d_tab, d_rows,
                                         c.cap, c.swa, c.topk, d_lens_ref,
                                         d_ctr_ref, 1);
    ok = ok && ig_paged_row_mask_compact(d_row_mt, d_mask, d_tab, d_rows,
                                         c.cap, c.swa, c.topk, d_lens_mt,
                                         d_ctr_mt, 256);
    ok = ok && ig_route_p1_write(d_row_p1, d_ix, d_tab, d_rows, c.cap, c.swa,
                                 c.topk, k, d_lens_p1, d_ctr_p1);
    cudaDeviceSynchronize();
    if (!ok) {
        printf("route_p1 selftest: case %s FAIL (a launch refused)\n",
                    c.name);
        return 0;
    }
    std::vector<int> ref(topk_bytes / 4), mt(topk_bytes / 4),
            p1(topk_bytes / 4);
    int lens_ref = 0, lens_mt = 0, lens_p1 = 0;
    unsigned long long ctr_ref[4] = {}, ctr_mt[4] = {}, ctr_p1[4] = {};
    cudaMemcpy(ref.data(), d_row_ref, topk_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(mt.data(), d_row_mt, topk_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(p1.data(), d_row_p1, topk_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(&lens_ref, d_lens_ref, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&lens_mt, d_lens_mt, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&lens_p1, d_lens_p1, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(ctr_ref, d_ctr_ref, 4 * 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(ctr_mt, d_ctr_mt, 4 * 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(ctr_p1, d_ctr_p1, 4 * 8, cudaMemcpyDeviceToHost);
    cudaFree(d_row_ref);
    cudaFree(d_row_mt);
    cudaFree(d_row_p1);
    cudaFree(d_tab);
    cudaFree(d_rows);
    cudaFree(d_lens_ref);
    cudaFree(d_lens_mt);
    cudaFree(d_lens_p1);
    cudaFree(d_mask);
    cudaFree(d_ix);
    cudaFree(d_ctr_ref);
    cudaFree(d_ctr_mt);
    cudaFree(d_ctr_p1);

    std::vector<int> want;
    int want_lens = poison;
    unsigned long long want_ctr0 = 0, want_ctr1 = 0;
    if (!c.expect_untouched) {
        route_p1_host_ref(c, want, &want_lens, &want_ctr0, &want_ctr1);
    }
    /* The SWA half [0, swa) is prewritten by the engine and must stay
     * untouched by all three kernels; the dense half [swa, w_final) must
     * equal the host reference, and the tail [w_final, topk) must stay
     * untouched too (the compact walk never zeroes beyond the lens - the
     * FMHA reads only lens slots, and the page-row bytes beyond the lens
     * are dead in every lane). */
    for (int i = 0; i < c.topk; ++i) {
        int want_v;
        if (c.expect_untouched || i < c.swa || i >= want_lens) {
            want_v = poison;
        } else {
            want_v = want[(size_t)i];
        }
        if (ref[(size_t)i] != mt[(size_t)i] ||
            ref[(size_t)i] != p1[(size_t)i] || ref[(size_t)i] != want_v) {
            printf("route_p1 selftest: case %s FAIL row slot %d: "
                        "serial=%d mt=%d p1=%d want=%d\n",
                        c.name, i, ref[(size_t)i], mt[(size_t)i],
                        p1[(size_t)i], want_v);
            return 0;
        }
    }
    if (lens_ref != lens_mt || lens_ref != lens_p1 ||
        (c.expect_untouched ? lens_ref != poison : lens_ref != want_lens)) {
        printf("route_p1 selftest: case %s FAIL lens serial=%d mt=%d "
                    "p1=%d want=%d\n",
                    c.name, lens_ref, lens_mt, lens_p1,
                    c.expect_untouched ? poison : want_lens);
        return 0;
    }
    if (c.expect_untouched) {
        for (int j = 0; j < 4; ++j) {
            if (ctr_ref[j] != 0 || ctr_mt[j] != 0 || ctr_p1[j] != 0) {
                printf("route_p1 selftest: case %s FAIL ctr[%d] written "
                            "on the untouched path\n", c.name, j);
                return 0;
            }
        }
    } else {
        for (int j = 0; j < 4; ++j) {
            if (j == 2)
                continue; /* kernel ns: three different kernels */
            const unsigned long long want_v =
                    j == 0 ? want_ctr0 : (j == 1 ? want_ctr1 : 1ull);
            if (ctr_ref[j] != ctr_mt[j] || ctr_ref[j] != ctr_p1[j] ||
                ctr_ref[j] != want_v) {
                printf("route_p1 selftest: case %s FAIL ctr[%d] "
                            "serial=%llu mt=%llu p1=%llu want=%llu\n",
                            c.name, j, ctr_ref[j], ctr_mt[j], ctr_p1[j],
                            want_v);
                return 0;
            }
        }
    }
    printf("route_p1 selftest: case %s PASS\n", c.name);
    return 1;
}

} // namespace

extern "C" int ig_route_p1_selftest(void) {
    std::vector<RouteP1Case> cases;
    { /* production shape: duplicates, out-of-range and negative junk mixed
       * into a 512-slot index set over the long-cell compressed width */
        RouteP1Case c{"prod_mixed", {}, 2053, 2053, 128, 640, false};
        for (int i = 0; i < 480; ++i)
            c.indices.push_back(route_p1_rand(0, 2053));
        for (int i = 0; i < 16; ++i)
            c.indices.push_back(c.indices[(size_t)i]); /* duplicates */
        for (int i = 0; i < 8; ++i)
            c.indices.push_back(2053 + route_p1_rand(0, 100)); /* >= live */
        for (int i = 0; i < 8; ++i)
            c.indices.push_back(-1 - route_p1_rand(0, 50)); /* negative */
        cases.push_back(c);
    }
    { /* live width below the constant capacity */
        RouteP1Case c{"live_below_cap", {}, 777, 2053, 128, 640, false};
        for (int i = 0; i < 400; ++i)
            c.indices.push_back(route_p1_rand(0, 777));
        for (int i = 0; i < 100; ++i)
            c.indices.push_back(route_p1_rand(777, 2053)); /* >= live */
        for (int i = 0; i < 12; ++i)
            c.indices.push_back(-1 - i);
        cases.push_back(c);
    }
    { /* live width above the capacity: the clamp is the scan bound */
        RouteP1Case c{"live_above_cap", {}, 5000, 2053, 128, 640, false};
        for (int i = 0; i < 400; ++i)
            c.indices.push_back(route_p1_rand(0, 2053));
        for (int i = 0; i < 100; ++i)
            c.indices.push_back(route_p1_rand(2053, 5000)); /* >= cap */
        for (int i = 0; i < 12; ++i)
            c.indices.push_back(-1 - i);
        cases.push_back(c);
    }
    { /* dedicated dedupe case: every duplicate emits exactly once */
        RouteP1Case c{"dedupe", {}, 16, 16, 0, 8, false};
        const int raw[] = {7, 7, 3, 3, 3, -1, 12, 14, 20, 0};
        c.indices.assign(raw, raw + 10);
        cases.push_back(c);
    }
    { /* all-duplicates case: one unique value among 32 slots emits once and
       * must not inflate the ranks of anything else (cap sized so the
       * scatter guard top_k <= cap accepts the 32-slot set) */
        RouteP1Case c{"all_duplicates", {}, 16, 64, 0, 8, false};
        for (int i = 0; i < 32; ++i)
            c.indices.push_back(5);
        cases.push_back(c);
    }
    { /* early-stop boundary: more selected than topk - swa; the emission
       * stops right after the (topk - swa)-th ascending column */
        RouteP1Case c{"early_stop", {}, 64, 64, 8, 16, false};
        for (int i = 0; i < 64; ++i)
            c.indices.push_back(i);
        cases.push_back(c);
    }
    { /* exact fill: emitted count == topk - swa */
        RouteP1Case c{"exact_fill", {}, 64, 64, 8, 16, false};
        for (int i = 0; i < 8; ++i)
            c.indices.push_back(route_p1_rand(0, 64));
        cases.push_back(c);
    }
    { /* live width zero: lens and counters must stay untouched */
        RouteP1Case c{"dead_row_zero", {1, 2, 3}, 0, 64, 8, 16, true};
        cases.push_back(c);
    }
    { /* negative live width: same untouched contract */
        RouteP1Case c{"dead_row_neg", {1, 2, 3}, -3, 64, 8, 16, true};
        cases.push_back(c);
    }
    int ok = 1;
    for (const RouteP1Case &c : cases)
        ok = route_p1_case(c) && ok;
    if (ok) {
        printf("route_p1 selftest: ALL PASS (%zu cases)\n",
                    cases.size());
    } else {
        printf("route_p1 selftest: FAIL\n");
    }
    return ok;
}
