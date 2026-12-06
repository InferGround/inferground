/* ig-comp-kernels glue (K2-2): extern "C" surface over the vendored TRT-LLM
 * compressorKernels (cuda/comp-kernels/, upstream NVIDIA/TensorRT-LLM main
 * cpp/tensorrt_llm/kernels/compressorKernels/compressorKernels.cu) — the
 * DSV4 compressor's paged state machinery: pagedKvCompressLaunch (decode:
 * write NEXT_N new tokens + online-softmax reduction of every completed
 * compression window) and prefillReductionLaunch (bulk window reduction +
 * remainder state persistence for window continuation). The vendored TU
 * stays verbatim; every ig-side adaptation lives here.
 *
 * The third kernel in the file (postProcessScatterLaunch: RMSNorm + RoPE +
 * Hadamard + paged scatter) is wrapped as ig_comp_postprocess_scatter since
 * K2-5b — it is the formal implementation of the 5a compressed-row adapter's
 * bf16_row sampling point (post-rope, pre-quantization paged scatter), so the
 * attention read side (5a single-table dense pool) is untouched.
 *
 * Paged layout (upstream contract, mirrored by the selftest twins):
 *   kv_score:    [total_new_tokens, 2*state_dim] (kv half | score half),
 *                bf16 or fp32 elements
 *   ape:         [compress_ratio, state_dim] fp32, fused into the paged
 *                score at write time (index = pos % compress_ratio)
 *   paged_kv/score: [num_blocks, page_size, state_dim] via per-batch
 *                block_table_kv/block_table_score [bsz, max_blocks]
 *   state_dim = 2*head_dim when compress_ratio==4 (overlap: two column
 *   halves; window w reduces prev window's first half + own second half),
 *   else head_dim
 *   output:      [total_outputs, head_dim] at cu_kv_comp[b] row offsets
 *
 * Selftest twins re-implement both kernels op-for-op on the host (same
 * paged indirection, same bf16 rounding at every state store, same online
 * softmax), so the paged-state comparison is EXACT and only the reduced
 * output needs a tolerance (fast-math __expf + multi-warp LSE merge order
 * vs sequential host expf; the state writes carry no reduction).
 */

#include "comp-kernels/tensorrt_llm/kernels/compressorKernels/compressorKernels.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <vector>

namespace tcomp = tensorrt_llm::kernels::compressor;

/* ---- wrappers ---------------------------------------------------------- */

/* Every upstream TLLM_CHECK_WITH_INFO / TLLM_THROW constraint (which aborts,
 * not returns) is pre-checked here; a refused shape surfaces as 0 so the
 * Rust layer can Err before anything launches. */
static int comp_shape_ok(int head_dim, int compress_ratio, int kv_eb, int st_eb, int out_eb)
{
    return (head_dim == 128 || head_dim == 512) && (compress_ratio == 4 || compress_ratio == 128)
        && (kv_eb == 2 || kv_eb == 4) && (st_eb == 2 || st_eb == 4) && (out_eb == 2 || out_eb == 4);
}

/* Decode: write this step's NEXT_N tokens per sequence to the paged pools
 * (score gets ape[pos % cr] fused) and emit one output row per compression
 * window that completed inside those tokens. kv_lens[b] is the full length
 * AFTER the new tokens; cu_seq_lens[b] offsets this step's bsz*next_n input
 * rows; cu_kv_comp[b] offsets the (kv_len/cr - (kv_len-next_n)/cr) output
 * rows. Stream: per-thread default (build-wide --default-stream=per-thread,
 * same convention as every other ds kernel launch). */
extern "C" int ig_comp_paged_compress(
    const void *kv_score, const void *ape, void *paged_kv, void *paged_score,
    const void *block_table_kv, const void *block_table_score, void *output,
    const void *kv_lens, const void *cu_seq_lens, const void *cu_kv_comp,
    int batch_size, int page_size, int max_blocks, int head_dim, int compress_ratio,
    int next_n, int kv_score_elem_bytes, int state_elem_bytes, int out_elem_bytes)
{
    if (!kv_score || !ape || !paged_kv || !paged_score || !block_table_kv || !block_table_score
        || !output || !kv_lens || !cu_seq_lens || !cu_kv_comp)
        return 0;
    if (batch_size < 1 || page_size < 1 || max_blocks < 1)
        return 0;
    if (!comp_shape_ok(head_dim, compress_ratio, kv_score_elem_bytes, state_elem_bytes, out_elem_bytes))
        return 0;
    if (next_n < 1 || next_n > 8)
        return 0;
    tcomp::pagedKvCompressLaunch(kv_score, static_cast<float const *>(ape), paged_kv, paged_score,
        static_cast<int32_t const *>(block_table_kv), static_cast<int32_t const *>(block_table_score),
        output, static_cast<int32_t const *>(kv_lens), static_cast<int32_t const *>(cu_seq_lens),
        static_cast<int32_t const *>(cu_kv_comp), batch_size, page_size, max_blocks, head_dim,
        compress_ratio, next_n, kv_score_elem_bytes, state_elem_bytes, out_elem_bytes,
        static_cast<cudaStream_t>(nullptr));
    return cudaGetLastError() == cudaSuccess;
}

/* Prefill: reduce every compression window that gains at least one new
 * token (positions [start_pos[b], kv_lens[b]) are new; earlier positions
 * must already live in the paged pools with ape fused — the kernel reads
 * them back for window continuation) and persist ALL new positions to the
 * paged pools, including the trailing remainder window, so a later decode
 * or prefill continues the same alignment. max_outputs sizes grid.y
 * (>= max_b(kv_len/cr - start_pos/cr)); blocks past a batch's window count
 * early-exit. */
extern "C" int ig_comp_prefill_reduction(
    const void *kv_score, const void *ape, void *paged_kv, void *paged_score,
    const void *block_table_kv, const void *block_table_score, void *output,
    const void *kv_lens, const void *start_pos, const void *cu_seq_lens, const void *cu_kv_comp,
    int batch_size, int page_size, int max_blocks, int head_dim, int compress_ratio,
    int max_outputs, int kv_score_elem_bytes, int state_elem_bytes, int out_elem_bytes)
{
    if (!kv_score || !ape || !paged_kv || !paged_score || !block_table_kv || !block_table_score
        || !output || !kv_lens || !start_pos || !cu_seq_lens || !cu_kv_comp)
        return 0;
    if (batch_size < 1 || page_size < 1 || max_blocks < 1 || max_outputs < 0)
        return 0;
    if (!comp_shape_ok(head_dim, compress_ratio, kv_score_elem_bytes, state_elem_bytes, out_elem_bytes))
        return 0;
    tcomp::prefillReductionLaunch(kv_score, static_cast<float const *>(ape), paged_kv, paged_score,
        static_cast<int32_t const *>(block_table_kv), static_cast<int32_t const *>(block_table_score),
        output, static_cast<int32_t const *>(kv_lens), static_cast<int32_t const *>(start_pos),
        static_cast<int32_t const *>(cu_seq_lens), static_cast<int32_t const *>(cu_kv_comp),
        batch_size, page_size, max_blocks, head_dim, compress_ratio, max_outputs,
        kv_score_elem_bytes, state_elem_bytes, out_elem_bytes, static_cast<cudaStream_t>(nullptr));
    return cudaGetLastError() == cudaSuccess;
}

/* Postprocess + paged scatter (K2-5b): consume the reduction outputs of
 * ig_comp_paged_compress / ig_comp_prefill_reduction (kv_comp rows at the
 * SHARED cu_kv_comp[b] offsets — the row-glue between the two kernel pairs)
 * and apply RMSNorm -> RoPE (table lookup, [nope_dim, head_dim) interleaved
 * pairs, table row = [cos(rope_dim/2) | sin(rope_dim/2)]) -> optional
 * Hadamard butterfly -> scatter into the paged kv_cache
 * (cache_pos = start_pos[b] + local_output_idx; block via
 * block_offsets[bsz, max_blocks_per_seq]; block stride =
 * tokens_per_block*head_dim*elem_bytes at cache_scale_type=0).
 *
 * total_tokens==0 is a legal NO-OP that returns 1 without launching —
 * CR=4 decode emits output rows only every 4th step, the other steps call
 * this with zero tokens (upstream early-return, a feature not a refusal).
 *
 * Pre-checked upstream constraints (abort -> return 0): cache_scale_type
 * domain, MXFP4 head_dim divisibility, quantized-store elem_bytes==2, plus
 * the template dispatch domain (head_dim {128,512} — the launch macro's
 * default branch would silently instantiate 512 — and elem_bytes {2,4}).
 * One implicit upstream contract is enforced here because violating it
 * reads past the cos_sin_table row instead of failing: nope_dim+rope_dim
 * must equal head_dim with rope_dim even (rope covers exactly the tail;
 * S12's emit-tail applies rope to the last n_rot dims the same way).
 * position_ids values must stay below the table's max_pos (caller
 * contract — no table height parameter exists to check here). */
extern "C" int ig_comp_postprocess_scatter(
    const void *kv_comp, void *kv_out, const void *rms_weight, float rms_eps,
    const void *cos_sin_table, const void *position_ids, int nope_dim, int rope_dim,
    void *kv_cache, const void *num_outputs, const void *cu_kv_comp, const void *start_pos,
    const void *block_offsets, const void *compressed_mask, int batch_size, int tokens_per_block,
    int head_dim, int max_blocks_per_seq, int elem_bytes, int total_tokens, int cache_scale_type,
    int rotate_activation, void *quant_output, void *scale_output)
{
    if (!kv_comp || !rms_weight || !cos_sin_table || !position_ids || !kv_cache || !num_outputs
        || !cu_kv_comp || !start_pos || !block_offsets || !compressed_mask)
        return 0;
    if (batch_size < 1 || tokens_per_block < 1 || max_blocks_per_seq < 1)
        return 0;
    if (total_tokens == 0)
        return 1;
    if (head_dim != 128 && head_dim != 512)
        return 0;
    if (elem_bytes != 2 && elem_bytes != 4)
        return 0;
    if (cache_scale_type < 0 || cache_scale_type > 3)
        return 0;
    if (cache_scale_type == 3 && head_dim % 32 != 0)
        return 0;
    if (cache_scale_type != 0 && elem_bytes != 2)
        return 0;
    if (nope_dim < 0 || rope_dim < 0 || rope_dim % 2 != 0 || nope_dim + rope_dim != head_dim)
        return 0;
    tcomp::postProcessScatterLaunch(kv_comp, kv_out, static_cast<void const *>(rms_weight), rms_eps,
        static_cast<float const *>(cos_sin_table), static_cast<int32_t const *>(position_ids),
        nope_dim, rope_dim, kv_cache, static_cast<int32_t const *>(num_outputs),
        static_cast<int32_t const *>(cu_kv_comp), static_cast<int32_t const *>(start_pos),
        static_cast<int32_t const *>(block_offsets), static_cast<bool const *>(compressed_mask),
        batch_size, tokens_per_block, head_dim, max_blocks_per_seq, elem_bytes, total_tokens,
        cache_scale_type, rotate_activation != 0, quant_output, scale_output,
        static_cast<cudaStream_t>(nullptr));
    return cudaGetLastError() == cudaSuccess;
}

/* ---- selftest ----------------------------------------------------------- */

namespace {

uint32_t lcg_state = 0xC0FFEEu;
float lcg_randf()
{
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return (float)(lcg_state >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f;
}

/* bf16 round-trip: mirrors the kernel's __float2bfloat16_rn state stores
 * (host side of cuda_bf16.h provides the same rounding). */
float bf16rt(float x)
{
    return __bfloat162float(__float2bfloat16_rn(x));
}

/* host reciprocal sqrt for the twins: CUDA's rsqrtf intrinsic has no glibc
 * counterpart, so the plain form keeps the sandbox g++ pass (sandbox-verify
 * step 6) and the real nvcc host pass equally happy; the approximation
 * difference vs the device intrinsic is part of the documented output
 * tolerance (same split as the fast-math exp note). */
float twin_rsqrtf(float x)
{
    return 1.0f / sqrtf(x);
}

const float POISON = -768.0f; /* bf16-exact sentinel for unwritten memory */

struct CompCase
{
    int hd, cr, nn; /* nn: decode only */
    int kv_eb, st_eb, out_eb, page;
    int bsz;
    int kv_len[3];
    int start_pos[3]; /* prefill only */
};

struct CompSetup
{
    int bsz = 0, hd = 0, cr = 0, nn = 0, sd = 0, coff = 0, page = 0;
    int kv_eb = 0, st_eb = 0, out_eb = 0;
    int max_blocks = 0, num_blocks = 0, total_in = 0, total_out = 0;
    std::vector<int> sp, kv_len, n_out; /* per batch */
    std::vector<int> cu_seq, cu_comp;   /* [bsz+1] prefixes */
    std::vector<int> bt_kv, bt_sc;      /* [bsz*max_blocks] */
    std::vector<float> ape;             /* [cr*sd] */
    std::vector<float> ks;              /* f32 view of kv_score [total_in*2*sd] */
    std::vector<float> pkv, psc;        /* twin paged state [num_blocks*page*sd] */
};

size_t paged_idx(const CompSetup &s, int b, int pos, int col, int d, bool kv_tbl)
{
    int const log = pos / s.page, off = pos % s.page;
    std::vector<int> const &bt = kv_tbl ? s.bt_kv : s.bt_sc;
    int const phys = bt[(size_t)b * s.max_blocks + log];
    return ((size_t)phys * s.page + (size_t)off) * s.sd + col + d;
}

/* Build the shared scenario: block tables (scrambled per pool so the
 * indirection is actually exercised), ape, kv_score input (pre-quantized
 * to kv_eb so device and twin see identical values), and the pre-filled
 * paged twin for positions < sp (the state a prior call left behind). */
void comp_setup(const CompCase &c, CompSetup &s, bool prefill)
{
    s.bsz = c.bsz;
    s.hd = c.hd;
    s.cr = c.cr;
    s.nn = c.nn;
    s.page = c.page;
    s.kv_eb = c.kv_eb;
    s.st_eb = c.st_eb;
    s.out_eb = c.out_eb;
    bool const ov = (c.cr == 4);
    s.sd = ov ? 2 * c.hd : c.hd;
    s.coff = ov ? 2 : 1;

    s.sp.assign(c.bsz, 0);
    s.kv_len.assign(c.bsz, 0);
    s.n_out.assign(c.bsz, 0);
    s.cu_seq.assign(1, 0);
    s.cu_comp.assign(1, 0);
    for (int b = 0; b < c.bsz; b++)
    {
        s.kv_len[b] = c.kv_len[b];
        s.sp[b] = prefill ? c.start_pos[b] : c.kv_len[b] - c.nn;
        /* both kernels: outputs = floor(kv_len/cr) - floor(sp/cr) */
        s.n_out[b] = s.kv_len[b] / c.cr - s.sp[b] / c.cr;
        int const rows = prefill ? s.kv_len[b] - s.sp[b] : c.nn;
        s.total_in += rows;
        s.total_out += s.n_out[b];
        s.cu_seq.push_back(s.total_in);
        s.cu_comp.push_back(s.total_out);
    }

    std::vector<int> ppb(c.bsz, 0), base(c.bsz, 0);
    s.max_blocks = 0;
    for (int b = 0; b < c.bsz; b++)
    {
        ppb[b] = (s.kv_len[b] + c.page - 1) / c.page;
        base[b] = (b == 0) ? 0 : base[b - 1] + ppb[b - 1];
        s.max_blocks = std::max(s.max_blocks, ppb[b]);
    }
    s.num_blocks = base[c.bsz - 1] + ppb[c.bsz - 1];
    s.bt_kv.assign((size_t)c.bsz * s.max_blocks, 0);
    s.bt_sc.assign((size_t)c.bsz * s.max_blocks, 0);
    for (int b = 0; b < c.bsz; b++)
        for (int log = 0; log < ppb[b]; log++)
        {
            /* two independent permutations: kv reversed, score rotated */
            s.bt_kv[(size_t)b * s.max_blocks + log] = base[b] + (ppb[b] - 1 - log);
            s.bt_sc[(size_t)b * s.max_blocks + log] = base[b] + ((log + 1) % ppb[b]);
        }

    s.ape.resize((size_t)c.cr * s.sd);
    for (auto &v : s.ape)
        v = lcg_randf();
    s.ks.resize((size_t)s.total_in * 2 * s.sd);
    for (size_t i = 0; i < s.ks.size(); i++)
    {
        /* first sd of each row = kv half, second sd = score half */
        float v = lcg_randf() * ((i % (size_t)(2 * s.sd)) < (size_t)s.sd ? 1.5f : 2.0f);
        if (c.kv_eb == 2)
            v = bf16rt(v);
        s.ks[i] = v;
    }

    s.pkv.assign((size_t)s.num_blocks * c.page * s.sd, POISON);
    s.psc.assign((size_t)s.num_blocks * c.page * s.sd, POISON);
    for (int b = 0; b < c.bsz; b++)
        for (int pos = 0; pos < s.sp[b]; pos++)
        {
            int const ape_row = pos % c.cr;
            for (int ci = 0; ci < s.coff; ci++)
            {
                int const col = ci * c.hd;
                for (int d = 0; d < c.hd; d++)
                {
                    float const ape_v = s.ape[(size_t)ape_row * s.sd + col + d];
                    float const k = lcg_randf() * 1.5f;
                    float const sc = lcg_randf() * 2.0f + ape_v;
                    s.pkv[paged_idx(s, b, pos, col, d, true)] = c.st_eb == 2 ? bf16rt(k) : k;
                    s.psc[paged_idx(s, b, pos, col, d, false)] = c.st_eb == 2 ? bf16rt(sc) : sc;
                }
            }
        }
}

void twin_write(CompSetup &s, int b, int pos, int col, int d, float k, float sc)
{
    s.pkv[paged_idx(s, b, pos, col, d, true)] = s.st_eb == 2 ? bf16rt(k) : k;
    s.psc[paged_idx(s, b, pos, col, d, false)] = s.st_eb == 2 ? bf16rt(sc) : sc;
}

float twin_read(std::vector<float> const &pg, CompSetup const &s, int b, int pos, int col, int d,
    bool kv_tbl)
{
    return pg[paged_idx(s, b, pos, col, d, kv_tbl)];
}

/* Decode twin: Phase 1 writes this step's tokens (ape fused into score),
 * Phase 3 online-softmax-reduces every completed window (overlap mode
 * combines the previous window's first half with this window's second
 * half, exactly like the kernel's prev/current decodeSoftmaxVec calls). */
void decode_twin(CompSetup &s, std::vector<float> &out)
{
    for (int b = 0; b < s.bsz; b++)
    {
        int const sp = s.sp[b], nn = s.nn, in_off = s.cu_seq[b];
        for (int t = 0; t < nn; t++)
        {
            int const tok = sp + t;
            if (tok >= s.kv_len[b])
                continue;
            int const ape_row = tok % s.cr;
            float const *row = &s.ks[(size_t)(in_off + t) * 2 * s.sd];
            for (int ci = 0; ci < s.coff; ci++)
            {
                int const col = ci * s.hd;
                for (int d = 0; d < s.hd; d++)
                    twin_write(s, b, tok, col, d, row[col + d],
                        row[s.sd + col + d] + s.ape[(size_t)ape_row * s.sd + col + d]);
            }
        }
    }
    out.assign((size_t)s.total_out * s.hd, POISON);
    for (int b = 0; b < s.bsz; b++)
    {
        int const sp = s.sp[b], out_off = s.cu_comp[b];
        for (int cc = 0; cc < s.n_out[b]; cc++)
        {
            int const chunk = (sp / s.cr + cc) * s.cr;
            for (int d = 0; d < s.hd; d++)
            {
                float mx = -INFINITY, sum = 0.0f, wsum = 0.0f;
                auto step = [&](int pos, int col) {
                    float const k = twin_read(s.pkv, s, b, pos, col, d, true);
                    float const sc = twin_read(s.psc, s, b, pos, col, d, false);
                    float const nm = fmaxf(mx, sc);
                    float const rs = expf(mx - nm), tm = expf(sc - nm);
                    sum = sum * rs + tm;
                    wsum = wsum * rs + k * tm;
                    mx = nm;
                };
                if (s.cr == 4)
                {
                    int const prev = chunk - 4;
                    if (prev >= 0)
                        for (int r = 0; r < 4; r++)
                            step(prev + r, 0);
                    for (int r = 0; r < 4; r++)
                        step(chunk + r, s.hd);
                }
                else
                {
                    for (int r = 0; r < s.cr; r++)
                        step(chunk + r, 0);
                }
                out[(size_t)(out_off + cc) * s.hd + d] = wsum / sum;
            }
        }
    }
}

/* Prefill twin: persist every new position [sp, kv_len) (ape row =
 * pos % cr), then reduce each window that gained a token — overlap mode
 * reduces prev window col 0 + own window col hd; positions < sp come back
 * from the paged pools (ape already fused), new positions read the input
 * rows with live ape (row r within the window, mirroring prefillSoftmaxVec). */
void prefill_twin(CompSetup &s, std::vector<float> &out)
{
    for (int b = 0; b < s.bsz; b++)
    {
        int const sp = s.sp[b], in_off = s.cu_seq[b];
        for (int pos = sp; pos < s.kv_len[b]; pos++)
        {
            int const ape_row = pos % s.cr;
            float const *row = &s.ks[(size_t)(in_off + (pos - sp)) * 2 * s.sd];
            for (int ci = 0; ci < s.coff; ci++)
            {
                int const col = ci * s.hd;
                for (int d = 0; d < s.hd; d++)
                    twin_write(s, b, pos, col, d, row[col + d],
                        row[s.sd + col + d] + s.ape[(size_t)ape_row * s.sd + col + d]);
            }
        }
    }
    out.assign((size_t)s.total_out * s.hd, POISON);
    for (int b = 0; b < s.bsz; b++)
    {
        int const sp = s.sp[b], out_off = s.cu_comp[b];
        for (int local = 0; local < s.n_out[b]; local++)
        {
            int const abs_idx = sp / s.cr + local;
            int const win = abs_idx * s.cr;
            for (int d = 0; d < s.hd; d++)
            {
                float mx = -INFINITY, sum = 0.0f, wsum = 0.0f;
                auto seg = [&](int seg_start, int col) {
                    for (int r = 0; r < s.cr; r++)
                    {
                        int const pos = seg_start + r;
                        float k, sc;
                        if (pos < sp)
                        {
                            k = twin_read(s.pkv, s, b, pos, col, d, true);
                            sc = twin_read(s.psc, s, b, pos, col, d, false);
                        }
                        else
                        {
                            float const *row
                                = &s.ks[(size_t)(s.cu_seq[b] + (pos - sp)) * 2 * s.sd];
                            k = row[col + d];
                            sc = row[s.sd + col + d] + s.ape[(size_t)r * s.sd + col + d];
                        }
                        float const nm = fmaxf(mx, sc);
                        float const rs = expf(mx - nm), tm = expf(sc - nm);
                        sum = sum * rs + tm;
                        wsum = wsum * rs + k * tm;
                        mx = nm;
                    }
                };
                if (s.cr == 4)
                {
                    if (abs_idx > 0)
                        seg(win - 4, 0);
                    seg(win, s.hd);
                }
                else
                {
                    seg(win, 0);
                }
                out[(size_t)(out_off + local) * s.hd + d] = wsum / sum;
            }
        }
    }
}

/* pack a host f32 (already quantized when relevant) into eb-byte elements */
void pack_elem(std::vector<uint8_t> &buf, size_t idx, float v, int eb)
{
    if (eb == 2)
    {
        __nv_bfloat16 const h = __float2bfloat16_rn(v);
        std::memcpy(&buf[idx * 2], &h, 2);
    }
    else
    {
        std::memcpy(&buf[idx * 4], &v, 4);
    }
}

float unpack_elem(const uint8_t *buf, size_t idx, int eb)
{
    if (eb == 2)
    {
        __nv_bfloat16 h;
        std::memcpy(&h, &buf[idx * 2], 2);
        return __bfloat162float(h);
    }
    float v;
    std::memcpy(&v, &buf[idx * 4], 4);
    return v;
}

/* Run the device kernel against the setup and compare vs the twin:
 *   - output rows [0, total_out): tolerance (fast-math exp + warp-merge
 *     order; bf16 out adds a quantization step)
 *   - 3 poison tail rows must stay untouched (no stray writes)
 *   - both paged pools: EXACT (every store is deterministic and the twin
 *     mirrors each bf16 rounding) */
int run_and_compare(CompSetup &s, bool prefill, int max_outputs, std::vector<float> const &ref_out,
    const char *tag)
{
    /* device input packing (values are pre-quantized: exact passthrough) */
    std::vector<uint8_t> ks_buf((size_t)s.total_in * 2 * s.sd * s.kv_eb);
    for (size_t i = 0; i < s.ks.size(); i++)
        pack_elem(ks_buf, i, s.ks[i], s.kv_eb);
    std::vector<uint8_t> pkv_buf((size_t)s.num_blocks * s.page * s.sd * s.st_eb);
    std::vector<uint8_t> psc_buf(pkv_buf.size());
    for (size_t i = 0; i < s.pkv.size(); i++)
        pack_elem(pkv_buf, i, s.pkv[i], s.st_eb);
    for (size_t i = 0; i < s.psc.size(); i++)
        pack_elem(psc_buf, i, s.psc[i], s.st_eb);
    int const out_rows = s.total_out + 3;
    std::vector<uint8_t> out_buf((size_t)out_rows * s.hd * s.out_eb);
    for (int i = 0; i < out_rows * s.hd; i++)
        pack_elem(out_buf, (size_t)i, POISON, s.out_eb);

    void *d_ks = nullptr, *d_ape = nullptr, *d_pkv = nullptr, *d_psc = nullptr;
    void *d_btk = nullptr, *d_bts = nullptr, *d_out = nullptr;
    int *d_lens = nullptr, *d_sp = nullptr, *d_seq = nullptr, *d_comp = nullptr;
    cudaMalloc(&d_ks, ks_buf.size());
    cudaMalloc(&d_ape, s.ape.size() * 4);
    cudaMalloc(&d_pkv, pkv_buf.size());
    cudaMalloc(&d_psc, psc_buf.size());
    cudaMalloc(&d_btk, s.bt_kv.size() * 4);
    cudaMalloc(&d_bts, s.bt_sc.size() * 4);
    cudaMalloc(&d_out, out_buf.size());
    cudaMalloc(&d_lens, (size_t)s.bsz * 4);
    cudaMalloc(&d_sp, (size_t)s.bsz * 4);
    cudaMalloc(&d_seq, (size_t)(s.bsz + 1) * 4);
    cudaMalloc(&d_comp, (size_t)(s.bsz + 1) * 4);
    cudaMemcpy(d_ks, ks_buf.data(), ks_buf.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ape, s.ape.data(), s.ape.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pkv, pkv_buf.data(), pkv_buf.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_psc, psc_buf.data(), psc_buf.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_btk, s.bt_kv.data(), s.bt_kv.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bts, s.bt_sc.data(), s.bt_sc.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_out, out_buf.data(), out_buf.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lens, s.kv_len.data(), (size_t)s.bsz * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sp, s.sp.data(), (size_t)s.bsz * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_seq, s.cu_seq.data(), (size_t)(s.bsz + 1) * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_comp, s.cu_comp.data(), (size_t)(s.bsz + 1) * 4, cudaMemcpyHostToDevice);

    int ok = prefill ? ig_comp_prefill_reduction(d_ks, d_ape, d_pkv, d_psc, d_btk, d_bts, d_out,
                      d_lens, d_sp, d_seq, d_comp, s.bsz, s.page, s.max_blocks, s.hd, s.cr,
                      max_outputs, s.kv_eb, s.st_eb, s.out_eb)
                     : ig_comp_paged_compress(d_ks, d_ape, d_pkv, d_psc, d_btk, d_bts, d_out,
                         d_lens, d_seq, d_comp, s.bsz, s.page, s.max_blocks, s.hd, s.cr, s.nn,
                         s.kv_eb, s.st_eb, s.out_eb);
    cudaDeviceSynchronize();
    if (!ok)
    {
        std::printf("comp %s selftest: wrapper refused (shape validation?)\n", tag);
        ok = 0;
    }
    else
    {
        std::vector<uint8_t> out_dev(out_buf.size());
        std::vector<uint8_t> pkv_dev(pkv_buf.size()), psc_dev(psc_buf.size());
        cudaMemcpy(out_dev.data(), d_out, out_buf.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(pkv_dev.data(), d_pkv, pkv_buf.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(psc_dev.data(), d_psc, psc_buf.size(), cudaMemcpyDeviceToHost);

        float const tol = s.out_eb == 2 ? 3e-2f : 5e-4f;
        float max_diff = 0.0f;
        for (int r = 0; r < out_rows && ok; r++)
        {
            for (int d = 0; d < s.hd && ok; d++)
            {
                float const dev = unpack_elem(out_dev.data(), (size_t)r * s.hd + d, s.out_eb);
                if (r < s.total_out)
                {
                    float const ref = ref_out[(size_t)r * s.hd + d];
                    max_diff = fmaxf(max_diff, fabsf(dev - ref));
                    if (!(fabsf(dev - ref) <= tol * fmaxf(1.0f, fabsf(ref))))
                    {
                        std::printf("comp %s selftest: OUT mismatch row %d dim %d: "
                                    "dev=%.6g ref=%.6g\n",
                            tag, r, d, dev, ref);
                        ok = 0;
                    }
                }
                else if (dev != POISON)
                {
                    std::printf("comp %s selftest: STRAY output write row %d dim %d: "
                                "%.6g (poison row)\n",
                        tag, r, d, dev);
                    ok = 0;
                }
            }
        }
        for (size_t i = 0; i < s.pkv.size() && ok; i++)
        {
            float const dev = unpack_elem(pkv_dev.data(), i, s.st_eb);
            if (dev != s.pkv[i])
            {
                std::printf("comp %s selftest: PAGED-KV mismatch elem %zu: dev=%.6g "
                            "ref=%.6g\n",
                    tag, i, dev, s.pkv[i]);
                ok = 0;
            }
        }
        for (size_t i = 0; i < s.psc.size() && ok; i++)
        {
            float const dev = unpack_elem(psc_dev.data(), i, s.st_eb);
            if (dev != s.psc[i])
            {
                std::printf("comp %s selftest: PAGED-SCORE mismatch elem %zu: dev=%.6g "
                            "ref=%.6g\n",
                    tag, i, dev, s.psc[i]);
                ok = 0;
            }
        }
        if (ok)
            std::printf("comp %s selftest: HD=%d CR=%d NN=%d eb=%d/%d/%d page=%d "
                        "lens=[%d,%d] sp=[%d,%d]: PASS (out max diff %.2e)\n",
                tag, s.hd, s.cr, s.nn, s.kv_eb, s.st_eb, s.out_eb, s.page, s.kv_len[0],
                s.kv_len[1], s.sp[0], s.sp[1], max_diff);
    }
    cudaFree(d_ks);
    cudaFree(d_ape);
    cudaFree(d_pkv);
    cudaFree(d_psc);
    cudaFree(d_btk);
    cudaFree(d_bts);
    cudaFree(d_out);
    cudaFree(d_lens);
    cudaFree(d_sp);
    cudaFree(d_seq);
    cudaFree(d_comp);
    return ok;
}

int decode_case(const CompCase &c)
{
    CompSetup s;
    comp_setup(c, s, /*prefill=*/false);
    std::vector<float> ref;
    decode_twin(s, ref);
    return run_and_compare(s, /*prefill=*/false, 0, ref, "paged");
}

int prefill_case(const CompCase &c)
{
    CompSetup s;
    comp_setup(c, s, /*prefill=*/true);
    int max_outputs = 1;
    for (int b = 0; b < s.bsz; b++)
        max_outputs = std::max(max_outputs, s.n_out[b]);
    std::vector<float> ref;
    prefill_twin(s, ref);
    return run_and_compare(s, /*prefill=*/true, max_outputs, ref, "prefill");
}

/* ---- postProcessScatter selftest (K2-5b) ---------------------------------
 *
 * Host twin transcribes the kernel op-for-op per surviving token: load ->
 * RMSNorm (sum of squares / HD + eps, rsqrtf, weight) -> RoPE (table lookup
 * over [nope_dim, head_dim), interleaved even/odd pairs, table row =
 * [cos(rope_dim/2) | sin(rope_dim/2)]) -> optional Walsh-Hadamard butterfly
 * + 1/sqrt(HD) -> optional kv_out store -> batch locate (cu_kv_comp segment
 * or the bsz==1 shortcut that IGNORES cu) -> num_outputs gate -> paged
 * scatter (cache_pos = start_pos[b] + local_output_idx, physical block via
 * the table).
 *
 * Equivalence note (butterfly): the kernel's three-phase butterfly (local
 * registers / warp shuffle / XOR-swizzled smem) is the standard
 * stride-doubling XOR butterfly H_n — same fp32 add/sub pairs, no
 * reassociation — so the twin's standard form is bit-identical. The RMS
 * warp-merge order, FMA contraction inside the RoPE rotation and the
 * device rsqrtf approximation land in the tolerance (bf16 output 3e-2 /
 * fp32 5e-4 relative, the K2-2 split). Unwritten cache/kv_out slots must
 * stay POISON exactly (no stray writes). Diagnostics on stderr (K2V4
 * discipline: stdout is fully buffered under test-harness redirection). */

struct PpsSetup
{
    int bsz = 0, hd = 0, eb = 0, nope = 0, rope = 0, tpb = 0;
    bool rotate = false, kv_out_on = false;
    float eps = 1e-6f;
    int max_blocks = 0, num_blocks = 0, total_tokens = 0;
    std::vector<int> sp, n_out, cu;   /* cu: [bsz+1] segment prefixes */
    std::vector<int> pos_ids;         /* [total_tokens] */
    std::vector<int> bo;              /* [bsz*max_blocks] block table */
    std::vector<uint8_t> mask;        /* [total_tokens] bool bytes */
    std::vector<float> in;            /* f32 view of kv_comp rows (pre-quantized to eb) */
    std::vector<float> wt;            /* f32 view of rms_weight (pre-quantized) */
    std::vector<float> tbl;           /* [max_pos, rope] */
};

struct PpsCase
{
    const char *tag;
    int hd, eb, nope, tpb, bsz;
    bool rotate, kv_out_on;
    int n_out[3], cu_pad[3], grid_pad, sp[3], max_pos;
};

/* cos_sin_table via the plain power form (pos * base^(-2d/rope)); the twin
 * reads the same table the device reads, so the anchor values only need to
 * be well-conditioned. The chained-vs-power quantification is P7 below. */
void pps_rope_table(std::vector<float> &tbl, int rope, int max_pos, float base)
{
    tbl.assign((size_t)max_pos * rope, 0.0f);
    int const half = rope / 2;
    for (int p = 0; p < max_pos; p++)
        for (int d = 0; d < half; d++)
        {
            float const theta = (float)p * powf(base, -2.0f * d / (float)rope);
            tbl[(size_t)p * rope + d] = cosf(theta);
            tbl[(size_t)p * rope + half + d] = sinf(theta);
        }
}

void pps_setup(const PpsCase &c, PpsSetup &s)
{
    s.bsz = c.bsz;
    s.hd = c.hd;
    s.eb = c.eb;
    s.nope = c.nope;
    s.rope = c.hd - c.nope;
    s.tpb = c.tpb;
    s.rotate = c.rotate;
    s.kv_out_on = c.kv_out_on;
    s.n_out.assign(c.bsz, 0);
    s.sp.assign(c.bsz, 0);
    s.cu.assign(1, 0);
    int tot = 0;
    for (int b = 0; b < c.bsz; b++)
    {
        s.n_out[b] = c.n_out[b];
        s.sp[b] = c.sp[b];
        tot += c.n_out[b] + c.cu_pad[b];
        s.cu.push_back(tot);
    }
    s.total_tokens = tot + c.grid_pad;

    /* per-token mask / positions: live slots [cu[b], cu[b]+n_out) masked;
     * dead cu-segment slots alternate mask-gated (false) and
     * num_outputs-gated (true but past n_out); grid padding mask-gated */
    s.mask.assign((size_t)s.total_tokens, 0);
    s.pos_ids.assign((size_t)s.total_tokens, 0);
    for (int b = 0; b < c.bsz; b++)
    {
        int pad = 0;
        for (int t = s.cu[b]; t < s.cu[b + 1]; t++)
        {
            int const local = t - s.cu[b];
            if (local < s.n_out[b])
            {
                s.mask[t] = 1;
                s.pos_ids[t] = s.sp[b] + local;
            }
            else
                s.mask[t] = (pad++ % 2) ? 1 : 0;
        }
    }

    /* dense-cache block table: per-seq reversed physical blocks (the
     * indirection is exercised), 2 poison-tail blocks beyond the used set.
     * ppb clamped to >=1: a total_tokens==0 caller still owns a valid
     * block table (glue requires max_blocks >= 1), and the poison compare
     * then proves the no-op wrote nothing. */
    std::vector<int> ppb(c.bsz, 0), base(c.bsz, 0);
    s.max_blocks = 0;
    for (int b = 0; b < c.bsz; b++)
    {
        ppb[b] = std::max(1, (s.sp[b] + s.n_out[b] + c.tpb - 1) / c.tpb);
        base[b] = (b == 0) ? 0 : base[b - 1] + ppb[b - 1];
        s.max_blocks = std::max(s.max_blocks, ppb[b]);
    }
    s.num_blocks = base[c.bsz - 1] + ppb[c.bsz - 1] + 2;
    s.bo.assign((size_t)c.bsz * s.max_blocks, 0);
    for (int b = 0; b < c.bsz; b++)
        for (int lb = 0; lb < ppb[b]; lb++)
            s.bo[(size_t)b * s.max_blocks + lb] = base[b] + (ppb[b] - 1 - lb);

    s.in.resize((size_t)s.total_tokens * c.hd);
    for (auto &v : s.in)
    {
        v = lcg_randf() * 1.5f;
        if (c.eb == 2)
            v = bf16rt(v);
    }
    s.wt.resize(c.hd);
    for (auto &v : s.wt)
    {
        v = 1.0f + 0.5f * lcg_randf();
        if (c.eb == 2)
            v = bf16rt(v);
    }
    pps_rope_table(s.tbl, s.rope, c.max_pos, 10000.0f);
}

void pps_twin(PpsSetup const &s, std::vector<float> &ref_cache, std::vector<float> &ref_kvout)
{
    ref_cache.assign((size_t)s.num_blocks * s.tpb * s.hd, POISON);
    if (s.kv_out_on)
        ref_kvout.assign((size_t)s.total_tokens * s.hd, POISON);
    int const half = s.rope / 2;
    for (int t = 0; t < s.total_tokens; t++)
    {
        if (!s.mask[t])
            continue;
        int b, local;
        if (s.bsz <= 1)
        {
            /* kernel shortcut at bsz==1: cu_kv_comp is not consulted —
             * num_outputs[0] alone gates the token range */
            b = 0;
            local = t;
        }
        else
        {
            b = -1;
            for (int i = 0; i < s.bsz; i++)
                if (t >= s.cu[i] && t < s.cu[i + 1])
                {
                    b = i;
                    break;
                }
            if (b < 0)
                continue; /* past cu[bsz]: grid padding */
            local = t - s.cu[b];
        }
        if (local >= s.n_out[b])
            continue;
        float v[512];
        for (int d = 0; d < s.hd; d++)
            v[d] = s.in[(size_t)t * s.hd + d];
        float sq = 0.0f;
        for (int d = 0; d < s.hd; d++)
            sq += v[d] * v[d];
        float const rms = twin_rsqrtf(sq / (float)s.hd + s.eps);
        for (int d = 0; d < s.hd; d++)
            v[d] = v[d] * rms * s.wt[d];
        int const pos = s.pos_ids[t];
        for (int e = s.nope; e + 1 < s.hd; e += 2)
        {
            int const d = (e - s.nope) >> 1;
            float const cs = s.tbl[(size_t)pos * s.rope + d];
            float const sn = s.tbl[(size_t)pos * s.rope + half + d];
            float const x0 = v[e], x1 = v[e + 1];
            v[e] = x0 * cs - x1 * sn;
            v[e + 1] = x1 * cs + x0 * sn;
        }
        if (s.rotate)
        {
            for (int stride = 1; stride < s.hd; stride <<= 1)
                for (int idx = 0; idx < s.hd; idx++)
                    if ((idx & stride) == 0)
                    {
                        float const a = v[idx], bb = v[idx ^ stride];
                        v[idx] = a + bb;
                        v[idx ^ stride] = a - bb;
                    }
            float const hs = twin_rsqrtf((float)s.hd);
            for (int d = 0; d < s.hd; d++)
                v[d] *= hs;
        }
        if (s.kv_out_on)
            for (int d = 0; d < s.hd; d++)
                ref_kvout[(size_t)t * s.hd + d] = s.eb == 2 ? bf16rt(v[d]) : v[d];
        int const cache_pos = s.sp[b] + local;
        int const lb = cache_pos / s.tpb, off = cache_pos % s.tpb;
        int const phys = s.bo[(size_t)b * s.max_blocks + lb];
        for (int d = 0; d < s.hd; d++)
            ref_cache[((size_t)phys * s.tpb + (size_t)off) * s.hd + d]
                = s.eb == 2 ? bf16rt(v[d]) : v[d];
    }
}

/* launch-parameter domain diagnostics (5a MultiCtasKv lesson: the hidden
 * upgrade class of defense — print the derived nthreads/smem per case so a
 * template-dispatch surprise shows in the log without a debugger) */
int pps_nthreads(int head_dim, int elem_bytes)
{
    int const max_vec = 16 / elem_bytes;
    int const vec = (head_dim / max_vec >= 32) ? max_vec : (head_dim / 32);
    return head_dim / vec;
}

int run_pps_case(const PpsCase &c)
{
    PpsSetup s;
    pps_setup(c, s);
    std::vector<float> ref_cache, ref_kvout;
    pps_twin(s, ref_cache, ref_kvout);

    std::vector<uint8_t> in_buf((size_t)s.total_tokens * s.hd * s.eb);
    for (size_t i = 0; i < s.in.size(); i++)
        pack_elem(in_buf, i, s.in[i], s.eb);
    std::vector<uint8_t> wt_buf((size_t)s.hd * s.eb);
    for (size_t i = 0; i < s.wt.size(); i++)
        pack_elem(wt_buf, i, s.wt[i], s.eb);
    size_t const cache_elems = (size_t)s.num_blocks * s.tpb * s.hd;
    std::vector<uint8_t> cache_buf(cache_elems * s.eb);
    for (size_t i = 0; i < cache_elems; i++)
        pack_elem(cache_buf, i, POISON, s.eb);
    std::vector<uint8_t> kvout_buf;
    if (c.kv_out_on)
    {
        kvout_buf.assign((size_t)s.total_tokens * s.hd * s.eb, 0);
        for (size_t i = 0; i < (size_t)s.total_tokens * s.hd; i++)
            pack_elem(kvout_buf, i, POISON, s.eb);
    }

    void *d_in = nullptr, *d_wt = nullptr, *d_tbl = nullptr, *d_pos = nullptr;
    void *d_nout = nullptr, *d_cu = nullptr, *d_sp = nullptr, *d_bo = nullptr;
    void *d_mask = nullptr, *d_cache = nullptr, *d_kvout = nullptr;
    /* cudaMalloc(0) need not yield a non-null pointer (toolkit-dependent)
     * and the glue null-checks every buffer — P6's three empty buffers
     * (in/pos/mask at total_tokens==0) get a 1-byte placeholder so the
     * wrapper's null check passes and what gets exercised is the
     * total_tokens==0 early-return (legal no-op) + poison intact. */
    cudaMalloc(&d_in, std::max<size_t>(in_buf.size(), 1));
    cudaMalloc(&d_wt, wt_buf.size());
    cudaMalloc(&d_tbl, s.tbl.size() * 4);
    cudaMalloc(&d_pos, std::max<size_t>(s.pos_ids.size() * 4, 1));
    cudaMalloc(&d_nout, (size_t)s.bsz * 4);
    cudaMalloc(&d_cu, (size_t)(s.bsz + 1) * 4);
    cudaMalloc(&d_sp, (size_t)s.bsz * 4);
    cudaMalloc(&d_bo, s.bo.size() * 4);
    cudaMalloc(&d_mask, std::max<size_t>(s.mask.size(), 1));
    cudaMalloc(&d_cache, cache_buf.size());
    if (c.kv_out_on)
        cudaMalloc(&d_kvout, kvout_buf.size());
    /* uploads: the three buffers that are EMPTY at total_tokens==0 (P6) are
     * guarded — a count-0 memcpy off a null data() pointer is toolkit-
     * ambiguous, and P6's point (wrapper early-return + poison intact) does
     * not need the upload to happen at all. */
    if (!in_buf.empty())
        cudaMemcpy(d_in, in_buf.data(), in_buf.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_wt, wt_buf.data(), wt_buf.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tbl, s.tbl.data(), s.tbl.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos, s.pos_ids.data(), s.pos_ids.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nout, s.n_out.data(), (size_t)s.bsz * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cu, s.cu.data(), (size_t)(s.bsz + 1) * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sp, s.sp.data(), (size_t)s.bsz * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bo, s.bo.data(), s.bo.size() * 4, cudaMemcpyHostToDevice);
    if (!s.mask.empty())
        cudaMemcpy(d_mask, s.mask.data(), s.mask.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cache, cache_buf.data(), cache_buf.size(), cudaMemcpyHostToDevice);
    if (c.kv_out_on && !kvout_buf.empty())
        cudaMemcpy(d_kvout, kvout_buf.data(), kvout_buf.size(), cudaMemcpyHostToDevice);

    std::fprintf(stderr,
        "ig_comp_postprocess_selftest: case %s: HD=%d EB=%d nope=%d rotate=%d "
        "bsz=%d tpb=%d tokens=%d grid=%d nthr=%d smem=%d\n",
        c.tag, c.hd, c.eb, c.nope, c.rotate ? 1 : 0, c.bsz, c.tpb, s.cu[s.bsz],
        s.total_tokens, pps_nthreads(c.hd, c.eb), c.hd * 4);
    int ok = ig_comp_postprocess_scatter(d_in, d_kvout, d_wt, s.eps, d_tbl, d_pos, c.nope,
        s.rope, d_cache, d_nout, d_cu, d_sp, d_bo, d_mask, s.bsz, c.tpb, c.hd, s.max_blocks,
        s.eb, s.total_tokens, /*cache_scale_type=*/0, c.rotate ? 1 : 0, nullptr, nullptr);
    cudaDeviceSynchronize();
    if (!ok)
    {
        std::fprintf(stderr, "ig_comp_postprocess_selftest: case %s: wrapper refused\n", c.tag);
    }
    else
    {
        cudaMemcpy(cache_buf.data(), d_cache, cache_buf.size(), cudaMemcpyDeviceToHost);
        if (c.kv_out_on)
            cudaMemcpy(kvout_buf.data(), d_kvout, kvout_buf.size(), cudaMemcpyDeviceToHost);
        float const tol = s.eb == 2 ? 3e-2f : 5e-4f;
        float max_diff = 0.0f;
        auto cmp = [&](std::vector<uint8_t> const &dev, std::vector<float> const &ref,
                       char const *what) {
            for (size_t i = 0; i < ref.size() && ok; i++)
            {
                float const dv = unpack_elem(dev.data(), i, s.eb);
                if (ref[i] == POISON)
                {
                    if (dv != POISON)
                    {
                        std::fprintf(stderr,
                            "ig_comp_postprocess_selftest: case %s: STRAY %s write "
                            "elem %zu: %.6g (poison)\n",
                            c.tag, what, i, dv);
                        ok = 0;
                    }
                }
                else
                {
                    max_diff = fmaxf(max_diff, fabsf(dv - ref[i]));
                    if (!(fabsf(dv - ref[i]) <= tol * fmaxf(1.0f, fabsf(ref[i]))))
                    {
                        std::fprintf(stderr,
                            "ig_comp_postprocess_selftest: case %s: %s mismatch "
                            "elem %zu: dev=%.6g ref=%.6g\n",
                            c.tag, what, i, dv, ref[i]);
                        ok = 0;
                    }
                }
            }
        };
        cmp(cache_buf, ref_cache, "cache");
        if (c.kv_out_on)
            cmp(kvout_buf, ref_kvout, "kv_out");
        if (ok)
            std::fprintf(stderr,
                "ig_comp_postprocess_selftest: case %s: PASS (max diff %.2e)\n", c.tag,
                max_diff);
    }
    cudaFree(d_in);
    cudaFree(d_wt);
    cudaFree(d_tbl);
    cudaFree(d_pos);
    cudaFree(d_nout);
    cudaFree(d_cu);
    cudaFree(d_sp);
    cudaFree(d_bo);
    cudaFree(d_mask);
    cudaFree(d_cache);
    cudaFree(d_kvout);
    return ok;
}

/* P7: rope formula parity anchor — transcribes S12's chained-theta yarn
 * rope (dsv4_kernels.inc emit tail calling mla_rope_yarn /
 * mla_rope_corr_dims, beta_fast=32 / beta_slow=1) and quantifies it against
 * the direct power form a cos_sin_table is naturally built with.
 *
 * Gate design (revised after the first probe run flagged 4.4e-04..9.5e-04
 * against a naive 1e-4 absolute cos/sin threshold): the two theta forms are
 * MATHEMATICALLY identical (pos*scale^m vs pos*base^(-2m/n_rot)), so the
 * discriminator is the RELATIVE angle error — pure rounding accumulation,
 * ~(m+2) ulp ≈ 4e-6 at n_rot=128, gated at 1e-5; a formula transcription
 * bug (wrong exponent, wrong pair index) shows ≥1e-3. The cos/sin absolute
 * diff reported alongside is angle-amplified noise (|Δcos| ≤ |Δθ| ≤
 * θ·(m+2)·eps with θ up to pos ≈ 1.6e4 rad) — that number is the
 * tolerance basis for the F2 table-construction decision, not a failure:
 * a power-form table is mathematically the same rope as S12's chained form,
 * and building the table from the chained form collapses even this noise. */
int pps_rope_parity(void)
{
    struct YarnForm
    {
        float base, scale, ext, mscale;
        int n_ctx, n_rot;
    };
    const YarnForm forms[] = {
        {10000.0f, 1.0f, 0.0f, 1.0f, 16384, 64},  /* plain (ext off) */
        {10000.0f, 0.4f, 1.0f, 1.0f, 16384, 64},  /* yarn: scale + ramp + mscale */
        {500000.0f, 1.0f, 1.0f, 1.0f, 65536, 128},/* long-context base, ext on */
    };
    int ok = 1;
    for (auto const &f : forms)
    {
        float c0 = 0.0f, c1 = 0.0f;
        if (f.ext != 0.0f)
        {
            float const denom = 2.0f * logf(f.base);
            float const f_fast = (float)f.n_rot
                * logf((float)f.n_ctx / (32.0f * 2.0f * (float)M_PI)) / denom;
            float const f_slow = (float)f.n_rot
                * logf((float)f.n_ctx / (1.0f * 2.0f * (float)M_PI)) / denom;
            c0 = fmaxf(0.0f, floorf(f_fast));
            c1 = fminf((float)f.n_rot - 1.0f, ceilf(f_slow));
        }
        float const theta_scale = powf(f.base, -2.0f / (float)f.n_rot);
        int const half = f.n_rot / 2;
        const int poses[] = {0, 1, 7, 100, 4095, 8191, 16383};
        float max_rel = 0.0f, max_cs = 0.0f;
        for (int pos : poses)
            for (int m = 0; m < half; m++)
            {
                /* chained (S12): theta = pos iteratively multiplied */
                float th_ch = (float)pos;
                for (int k = 0; k < m; k++)
                    th_ch *= theta_scale;
                /* power (table construction): theta = pos * base^(-2m/n_rot) */
                float th_pw = (float)pos * powf(f.base, -2.0f * m / (float)f.n_rot);
                /* relative angle error — the transcription gate */
                if (pos > 0)
                    max_rel = fmaxf(max_rel,
                        fabsf(th_ch - th_pw) / fmaxf(fabsf(th_pw), 1e-30f));
                auto yarn = [&](float th_raw, float *cs, float *sn) {
                    float const interp = f.scale * th_raw;
                    float th = interp;
                    float ms = f.mscale;
                    if (f.ext != 0.0f)
                    {
                        float const y = ((float)m - c0) / fmaxf(0.001f, c1 - c0);
                        float const ramp = 1.0f - fminf(1.0f, fmaxf(0.0f, y));
                        float const mix = ramp * f.ext;
                        th = interp * (1.0f - mix) + th_raw * mix;
                        ms *= 1.0f + 0.1f * logf(1.0f / f.scale);
                    }
                    *cs = cosf(th) * ms;
                    *sn = sinf(th) * ms;
                };
                float cs1, sn1, cs2, sn2;
                yarn(th_ch, &cs1, &sn1);
                yarn(th_pw, &cs2, &sn2);
                max_cs = fmaxf(max_cs, fmaxf(fabsf(cs1 - cs2), fabsf(sn1 - sn2)));
            }
        std::fprintf(stderr,
            "ig_comp_postprocess_selftest: rope parity base=%.0f scale=%.3g ext=%.3g "
            "n_rot=%d: rel-angle %.2e (gate 1e-5), cos/sin %.2e (F2 noise basis)\n",
            f.base, f.scale, f.ext, f.n_rot, max_rel, max_cs);
        if (!(max_rel <= 1e-5f))
        {
            std::fprintf(stderr,
                "ig_comp_postprocess_selftest: rope parity rel-angle EXCEEDED 1e-5 "
                "(transcription suspect)\n");
            ok = 0;
        }
    }
    return ok;
}

/* ---- chain selftest (K2-5b F1.3): compress/prefill -> postProcess -------
 *
 * End-to-end device chain on one stream: the reduction kernel's output
 * buffer (cu_kv_comp row offsets — the shared contract) feeds
 * ig_comp_postprocess_scatter in place, then BOTH are compared: outputs vs
 * the K2-2 twins (tolerance), the scattered dense cache vs the pps twin
 * started from the quantized output rows (what the device postProcess
 * actually read). Dense-cache geometry mirrors the 5a pool: start_pos =
 * sp/cr (compressed-row logical index = the dense_emit_block contract F2
 * wires), scrambled per-seq block tables, poison canaries. Also carries
 * the Q3 read-back-range anchor: the compress twin's arbitrary block-table
 * permutations pass through, so a twin-vs-device cache agreement under
 * scrambled state tables pins the state read-back range contract. */
int chain_case(const CompCase &c, bool prefill, int tpb, bool kv_out_on)
{
    CompSetup s;
    comp_setup(c, s, prefill);
    std::vector<float> out_ref;
    if (prefill)
        prefill_twin(s, out_ref);
    else
        decode_twin(s, out_ref);
    /* the device postProcess reads the reduction kernel's out_eb stores —
     * the chain twin must start from the same quantized values */
    for (auto &v : out_ref)
        v = s.out_eb == 2 ? bf16rt(v) : v;

    /* postprocess geometry from the compress setup */
    PpsSetup p;
    p.bsz = s.bsz;
    p.hd = s.hd;
    p.eb = s.out_eb;
    p.nope = s.hd - 64;
    p.rope = 64;
    p.tpb = tpb;
    p.rotate = false;
    p.kv_out_on = kv_out_on;
    p.eps = 1e-6f;
    p.n_out = s.n_out;
    p.cu = s.cu_comp;
    p.sp.assign(s.bsz, 0);
    int max_pos = 1;
    for (int b = 0; b < s.bsz; b++)
    {
        p.sp[b] = s.sp[b] / s.cr;
        max_pos = std::max(max_pos, p.sp[b] + s.n_out[b] + 1);
    }
    p.total_tokens = s.total_out;
    p.pos_ids.assign((size_t)p.total_tokens, 0);
    p.mask.assign((size_t)p.total_tokens, 1);
    for (int b = 0; b < s.bsz; b++)
        for (int t = s.cu_comp[b]; t < s.cu_comp[b + 1]; t++)
            p.pos_ids[t] = p.sp[b] + (t - s.cu_comp[b]);
    std::vector<int> ppb(s.bsz, 0), base(s.bsz, 0);
    p.max_blocks = 0;
    for (int b = 0; b < s.bsz; b++)
    {
        ppb[b] = (p.sp[b] + s.n_out[b] + tpb - 1) / tpb;
        base[b] = (b == 0) ? 0 : base[b - 1] + ppb[b - 1];
        p.max_blocks = std::max(p.max_blocks, ppb[b]);
    }
    p.num_blocks = base[s.bsz - 1] + ppb[s.bsz - 1] + 2;
    p.bo.assign((size_t)s.bsz * p.max_blocks, 0);
    for (int b = 0; b < s.bsz; b++)
        for (int lb = 0; lb < ppb[b]; lb++)
            p.bo[(size_t)b * p.max_blocks + lb] = base[b] + (ppb[b] - 1 - lb);
    p.in = out_ref; /* twin input rows = quantized reduction outputs */
    p.wt.resize(s.hd);
    for (auto &v : p.wt)
    {
        v = 1.0f + 0.5f * lcg_randf();
        if (p.eb == 2)
            v = bf16rt(v);
    }
    pps_rope_table(p.tbl, p.rope, max_pos, 10000.0f);

    std::vector<float> ref_cache, ref_kvout;
    pps_twin(p, ref_cache, ref_kvout);

    /* stage 1 device buffers (same packing discipline as run_and_compare) */
    std::vector<uint8_t> ks_buf((size_t)s.total_in * 2 * s.sd * s.kv_eb);
    for (size_t i = 0; i < s.ks.size(); i++)
        pack_elem(ks_buf, i, s.ks[i], s.kv_eb);
    std::vector<uint8_t> pkv_buf((size_t)s.num_blocks * s.page * s.sd * s.st_eb);
    std::vector<uint8_t> psc_buf(pkv_buf.size());
    for (size_t i = 0; i < s.pkv.size(); i++)
        pack_elem(pkv_buf, i, s.pkv[i], s.st_eb);
    for (size_t i = 0; i < s.psc.size(); i++)
        pack_elem(psc_buf, i, s.psc[i], s.st_eb);
    int const out_rows = s.total_out + 3; /* 3 poison canary rows */
    std::vector<uint8_t> out_buf((size_t)out_rows * s.hd * s.out_eb);
    for (int i = 0; i < out_rows * s.hd; i++)
        pack_elem(out_buf, (size_t)i, POISON, s.out_eb);
    std::vector<uint8_t> wt_buf((size_t)s.hd * p.eb);
    for (size_t i = 0; i < p.wt.size(); i++)
        pack_elem(wt_buf, i, p.wt[i], p.eb);
    size_t const cache_elems = (size_t)p.num_blocks * tpb * s.hd;
    std::vector<uint8_t> cache_buf(cache_elems * p.eb);
    for (size_t i = 0; i < cache_elems; i++)
        pack_elem(cache_buf, i, POISON, p.eb);
    std::vector<uint8_t> kvout_buf;
    if (kv_out_on)
    {
        kvout_buf.assign((size_t)p.total_tokens * s.hd * p.eb, 0);
        for (size_t i = 0; i < (size_t)p.total_tokens * s.hd; i++)
            pack_elem(kvout_buf, i, POISON, p.eb);
    }

    void *d_ks = nullptr, *d_ape = nullptr, *d_pkv = nullptr, *d_psc = nullptr;
    void *d_btk = nullptr, *d_bts = nullptr, *d_out = nullptr;
    int *d_lens = nullptr, *d_sp = nullptr, *d_seq = nullptr, *d_comp = nullptr;
    void *d_wt = nullptr, *d_tbl = nullptr, *d_pos = nullptr, *d_nout = nullptr;
    void *d_cusp = nullptr, *d_bo = nullptr, *d_mask = nullptr, *d_cache = nullptr;
    void *d_kvout = nullptr;
    cudaMalloc(&d_ks, ks_buf.size());
    cudaMalloc(&d_ape, s.ape.size() * 4);
    cudaMalloc(&d_pkv, pkv_buf.size());
    cudaMalloc(&d_psc, psc_buf.size());
    cudaMalloc(&d_btk, s.bt_kv.size() * 4);
    cudaMalloc(&d_bts, s.bt_sc.size() * 4);
    cudaMalloc(&d_out, out_buf.size());
    cudaMalloc(&d_lens, (size_t)s.bsz * 4);
    cudaMalloc(&d_sp, (size_t)s.bsz * 4);
    cudaMalloc(&d_seq, (size_t)(s.bsz + 1) * 4);
    cudaMalloc(&d_comp, (size_t)(s.bsz + 1) * 4);
    cudaMalloc(&d_wt, wt_buf.size());
    cudaMalloc(&d_tbl, p.tbl.size() * 4);
    cudaMalloc(&d_pos, p.pos_ids.size() * 4);
    cudaMalloc(&d_nout, (size_t)s.bsz * 4);
    cudaMalloc(&d_cusp, (size_t)s.bsz * 4);
    cudaMalloc(&d_bo, p.bo.size() * 4);
    cudaMalloc(&d_mask, p.mask.size());
    cudaMalloc(&d_cache, cache_buf.size());
    if (kv_out_on)
        cudaMalloc(&d_kvout, kvout_buf.size());
    cudaMemcpy(d_ks, ks_buf.data(), ks_buf.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ape, s.ape.data(), s.ape.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pkv, pkv_buf.data(), pkv_buf.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_psc, psc_buf.data(), psc_buf.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_btk, s.bt_kv.data(), s.bt_kv.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bts, s.bt_sc.data(), s.bt_sc.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_out, out_buf.data(), out_buf.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lens, s.kv_len.data(), (size_t)s.bsz * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sp, s.sp.data(), (size_t)s.bsz * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_seq, s.cu_seq.data(), (size_t)(s.bsz + 1) * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_comp, s.cu_comp.data(), (size_t)(s.bsz + 1) * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wt, wt_buf.data(), wt_buf.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tbl, p.tbl.data(), p.tbl.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos, p.pos_ids.data(), p.pos_ids.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nout, p.n_out.data(), (size_t)s.bsz * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cusp, p.sp.data(), (size_t)s.bsz * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bo, p.bo.data(), p.bo.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_mask, p.mask.data(), p.mask.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cache, cache_buf.data(), cache_buf.size(), cudaMemcpyHostToDevice);
    if (kv_out_on)
        cudaMemcpy(d_kvout, kvout_buf.data(), kvout_buf.size(), cudaMemcpyHostToDevice);

    std::fprintf(stderr,
        "ig_comp_chain_selftest: %s HD=%d CR=%d eb=%d bsz=%d tpb=%d "
        "outputs=%d\n",
        prefill ? "prefill" : "decode", s.hd, s.cr, s.out_eb, s.bsz, tpb, s.total_out);
    int ok = prefill
        ? ig_comp_prefill_reduction(d_ks, d_ape, d_pkv, d_psc, d_btk, d_bts, d_out, d_lens,
            d_sp, d_seq, d_comp, s.bsz, s.page, s.max_blocks, s.hd, s.cr,
            [&] {
                int m = 1;
                for (int b = 0; b < s.bsz; b++)
                    m = std::max(m, s.n_out[b]);
                return m;
            }(),
            s.kv_eb, s.st_eb, s.out_eb)
        : ig_comp_paged_compress(d_ks, d_ape, d_pkv, d_psc, d_btk, d_bts, d_out, d_lens,
            d_seq, d_comp, s.bsz, s.page, s.max_blocks, s.hd, s.cr, s.nn, s.kv_eb, s.st_eb,
            s.out_eb);
    if (ok)
        ok = ig_comp_postprocess_scatter(d_out, d_kvout, d_wt, p.eps, d_tbl, d_pos, p.nope,
            p.rope, d_cache, d_nout, d_comp, d_cusp, d_bo, d_mask, s.bsz, tpb, s.hd,
            p.max_blocks, p.eb, s.total_out, 0, 0, nullptr, nullptr);
    cudaDeviceSynchronize();
    if (!ok)
    {
        std::fprintf(stderr, "ig_comp_chain_selftest: wrapper refused (%s leg)\n",
            prefill ? "prefill" : "decode");
    }
    else
    {
        cudaMemcpy(out_buf.data(), d_out, out_buf.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(cache_buf.data(), d_cache, cache_buf.size(), cudaMemcpyDeviceToHost);
        if (kv_out_on)
            cudaMemcpy(kvout_buf.data(), d_kvout, kvout_buf.size(), cudaMemcpyDeviceToHost);
        float const tol = p.eb == 2 ? 3e-2f : 5e-4f;
        float max_diff = 0.0f;
        for (int r = 0; r < out_rows && ok; r++)
            for (int d = 0; d < s.hd && ok; d++)
            {
                float const dev = unpack_elem(out_buf.data(), (size_t)r * s.hd + d, s.out_eb);
                if (r < s.total_out)
                {
                    max_diff = fmaxf(max_diff, fabsf(dev - out_ref[(size_t)r * s.hd + d]));
                    if (!(fabsf(dev - out_ref[(size_t)r * s.hd + d])
                            <= tol * fmaxf(1.0f, fabsf(out_ref[(size_t)r * s.hd + d]))))
                    {
                        std::fprintf(stderr,
                            "ig_comp_chain_selftest: OUT mismatch row %d dim %d: "
                            "dev=%.6g ref=%.6g\n",
                            r, d, dev, out_ref[(size_t)r * s.hd + d]);
                        ok = 0;
                    }
                }
                else if (dev != POISON)
                {
                    std::fprintf(stderr,
                        "ig_comp_chain_selftest: STRAY output write row %d dim %d\n", r, d);
                    ok = 0;
                }
            }
        for (size_t i = 0; i < cache_elems && ok; i++)
        {
            float const dev = unpack_elem(cache_buf.data(), i, p.eb);
            if (ref_cache[i] == POISON)
            {
                if (dev != POISON)
                {
                    std::fprintf(stderr,
                        "ig_comp_chain_selftest: STRAY cache write elem %zu\n", i);
                    ok = 0;
                }
            }
            else
            {
                max_diff = fmaxf(max_diff, fabsf(dev - ref_cache[i]));
                if (!(fabsf(dev - ref_cache[i]) <= tol * fmaxf(1.0f, fabsf(ref_cache[i]))))
                {
                    std::fprintf(stderr,
                        "ig_comp_chain_selftest: CACHE mismatch elem %zu: "
                        "dev=%.6g ref=%.6g\n",
                        i, dev, ref_cache[i]);
                    ok = 0;
                }
            }
        }
        if (kv_out_on)
            for (size_t i = 0; i < (size_t)p.total_tokens * s.hd && ok; i++)
            {
                float const dev = unpack_elem(kvout_buf.data(), i, p.eb);
                if (ref_kvout[i] == POISON)
                {
                    if (dev != POISON)
                    {
                        std::fprintf(stderr,
                            "ig_comp_chain_selftest: STRAY kv_out write elem %zu\n", i);
                        ok = 0;
                    }
                }
                else if (!(fabsf(dev - ref_kvout[i]) <= tol * fmaxf(1.0f, fabsf(ref_kvout[i]))))
                {
                    std::fprintf(stderr,
                        "ig_comp_chain_selftest: KV_OUT mismatch elem %zu: "
                        "dev=%.6g ref=%.6g\n",
                        i, dev, ref_kvout[i]);
                    ok = 0;
                }
            }
        if (ok)
            std::fprintf(stderr, "ig_comp_chain_selftest: %s: PASS (max diff %.2e)\n",
                prefill ? "prefill" : "decode", max_diff);
    }
    cudaFree(d_ks);
    cudaFree(d_ape);
    cudaFree(d_pkv);
    cudaFree(d_psc);
    cudaFree(d_btk);
    cudaFree(d_bts);
    cudaFree(d_out);
    cudaFree(d_lens);
    cudaFree(d_sp);
    cudaFree(d_seq);
    cudaFree(d_comp);
    cudaFree(d_wt);
    cudaFree(d_tbl);
    cudaFree(d_pos);
    cudaFree(d_nout);
    cudaFree(d_cusp);
    cudaFree(d_bo);
    cudaFree(d_mask);
    cudaFree(d_cache);
    cudaFree(d_kvout);
    return ok;
}

} // namespace

extern "C" int ig_comp_paged_selftest(void)
{
    /* decode matrix: both HDs, both CRs (overlap + plain), fp32 + bf16
     * state dtypes, single- and multi-compression steps, page_size on both
     * sides of the page>=CR kernel branch, next_n 1..8 (NRW=4 multi-warp
     * for CR=128 NN<=4, single-warp fallback beyond), and a batch with
     * zero completed windows (state write only) */
    const CompCase cases[] = {
        {128, 4, 3, 4, 4, 4, 8, 2, {40, 33, 0}, {0, 0, 0}},   /* overlap, page>=CR */
        {128, 4, 8, 4, 4, 4, 2, 2, {40, 33, 0}, {0, 0, 0}},   /* 2 windows/batch, page<CR */
        {128, 128, 1, 4, 4, 4, 256, 2, {512, 256, 0}, {0, 0, 0}}, /* multi-warp, page>=CR */
        {128, 128, 8, 2, 2, 2, 16, 2, {516, 132, 0}, {0, 0, 0}},  /* bf16, single-warp NN>=5 */
        {512, 4, 1, 2, 2, 2, 8, 2, {20, 13, 0}, {0, 0, 0}},   /* HD=512 bf16; b1 zero windows */
        {512, 128, 2, 4, 4, 4, 256, 2, {385, 257, 0}, {0, 0, 0}}, /* HD=512 multi-warp */
    };
    int ok = 1;
    for (auto const &c : cases)
        ok = ok && decode_case(c);
    return ok;
}

extern "C" int ig_comp_prefill_selftest(void)
{
    /* prefill matrix: fresh (sp=0, all-live reads), continuation (sp>0,
     * paged prefix + live tail in one window), remainder-only batch (zero
     * outputs, poison must survive), both HDs, both CRs, fp32 + bf16,
     * odd page sizes */
    const CompCase cases[] = {
        {128, 128, 0, 4, 4, 4, 64, 2, {520, 300, 0}, {0, 0, 0}},    /* fresh */
        {128, 128, 0, 4, 4, 4, 64, 2, {520, 300, 0}, {384, 128, 0}},/* continuation */
        {128, 4, 0, 4, 4, 4, 8, 2, {502, 25, 0}, {500, 20, 0}},     /* b0 remainder-only */
        {512, 4, 0, 2, 2, 2, 8, 2, {64, 19, 0}, {32, 3, 0}},        /* bf16, sp mid-window */
        {512, 128, 0, 2, 2, 2, 32, 2, {520, 300, 0}, {256, 128, 0}},/* bf16 continuation */
        {128, 4, 0, 4, 4, 4, 3, 2, {13, 21, 0}, {0, 0, 0}},         /* fresh, page<CR */
    };
    int ok = 1;
    for (auto const &c : cases)
        ok = ok && prefill_case(c);
    return ok;
}

extern "C" int ig_comp_postprocess_selftest(void)
{
    /* postProcessScatter matrix (P1-P6 + P7 anchor):
     *  P1 production form: HD=512 bf16 cst=none rotate=false, bsz=3 with
     *     staggered start_pos, kv_out off (scatter-only, the 5b wiring)
     *  P2 rotate + kv_out: HD=512 bf16, single batch (binary-search
     *     shortcut), butterfly cross-warp phases + Step-7 write-back
     *  P3 padded grid: HD=128 bf16 rotate, tpb=1 (5a dense-pool page
     *     granularity), dead cu slots split mask-gated/num_outputs-gated,
     *     grid blocks past cu[bsz] (padded generation slots)
     *  P4 fp32 cache: HD=128 EB=4 rotate=false, multi-row pages (tpb=4,
     *     partial-block poison must survive)
     *  P5 fp32 + rotate: HD=512 EB=4 (VEC=4/NTHRD=128, smem butterfly
     *     phase C), kv_out on
     *  P6 total_tokens=0 legal no-op: returns 1, cache stays poison
     *  P7 rope formula parity anchor (host-only quantification) */
    const PpsCase cases[] = {
        {"P1-prod-512bf16", 512, 2, 448, 1, 3, false, false,
            {5, 8, 2}, {1, 0, 2}, 1, {10, 0, 40}, 64},
        {"P2-rot-kvout-512bf16", 512, 2, 448, 1, 1, true, true,
            {9, 0, 0}, {0, 0, 0}, 0, {7, 0, 0}, 32},
        {"P3-padded-128bf16", 128, 2, 64, 1, 2, true, false,
            {6, 4, 0}, {2, 1, 0}, 2, {5, 12, 0}, 32},
        {"P4-fp32-128", 128, 4, 96, 4, 2, false, false,
            {7, 3, 0}, {1, 1, 0}, 0, {2, 9, 0}, 32},
        {"P5-rot-fp32-512", 512, 4, 384, 2, 3, true, true,
            {4, 6, 1}, {1, 2, 1}, 1, {8, 3, 15}, 32},
        {"P6-zero-tokens", 512, 2, 448, 1, 1, false, false,
            {0, 0, 0}, {0, 0, 0}, 0, {0, 0, 0}, 8},
    };
    int ok = 1;
    for (auto const &c : cases)
        ok = ok && run_pps_case(c);
    ok = ok && pps_rope_parity();
    return ok;
}

extern "C" int ig_comp_chain_selftest(void)
{
    /* compress/prefill -> postProcess end-to-end on device-resident output
     * rows (the cu_kv_comp contract). C1: production form decode chain
     * (HD=512 CR=4 bf16, bsz=3 with a zero-output batch — its cache region
     * must stay poison), tpb=1 dense pages. C2: prefill continuation chain
     * (HD=128 CR=128 fp32, sp>0 paged prefix), tpb=4 + kv_out on. */
    int ok = chain_case({512, 4, 1, 2, 2, 2, 8, 3, {40, 33, 3}, {0, 0, 0}},
        /*prefill=*/false, /*tpb=*/1, /*kv_out_on=*/false);
    ok = ok && chain_case({128, 128, 0, 4, 4, 4, 64, 2, {520, 300, 0}, {384, 128, 0}},
        /*prefill=*/true, /*tpb=*/4, /*kv_out_on=*/true);
    return ok;
}
