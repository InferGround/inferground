/* Decode lever B, site lm_head -- repacked q8_0 head GEMM with a multi-stage
 * cp.async load path (IG_HEAD_PREQ8_REPACK=1, default OFF).
 *
 * What this file is
 * -----------------
 * The shipped head body (matmul_q8_0_preq8_kernel<TOK,true,false> above) reads
 * each 34-byte q8_0 block through a 4-byte window plus funnel shifts: the block
 * scale occupies the first two bytes, so the 32 payload bytes are 2-byte
 * misaligned and a warp instruction of 32 lanes at a 34-byte stride touches 9
 * sectors for 128 bytes of useful data. It also runs one synchronous buffer:
 * every lane loads, then every lane computes.
 *
 * This entry consumes the SAME values through two aligned planes, built once at
 * weight load by q8_0_repack (ig-kernels/src/q8_repack.rs) and audited there:
 *
 *   qs plane    rows x blocks*32 int8   block (r, b) at r*blocks*32 + b*32
 *   scale plane rows x blocks    fp16   block (r, b) at r*blocks    + b
 *
 * and stages them with cp.async: one stage is 32 blocks (1024 B of qs + 64 B of
 * scales per row), four stages cover a 128-block row, and three stages are in
 * flight while the warp computes the oldest one. Each lane copies its OWN 32
 * bytes as two 16-byte cp.async (a warp instruction is then 512 contiguous
 * bytes = 4 sectors, fully used), and lanes 0..3 copy the stage's 64 bytes of
 * scales. Shared memory is per warp (no CTA-wide buffer), so the four
 * __syncthreads of the MMQ-style staging collapse to one cp.async.wait_group
 * plus __syncwarp per stage; the only cross-lane dependency is the scale half
 * (written by lanes 0..3, read by all 32), which is what the __syncwarp covers.
 *
 * What is deliberately NOT touched
 * --------------------------------
 * The arithmetic is the shipped arithmetic, statement for statement: the same
 * int8 x int8 dot (__dp4a chain over the same 8 words in the same order), the
 * same per-32-K accumulator dump (p = __fmul_rn(half2float(d), xs);
 * term = __fmaf_rn(p, dot, 0); acc = __fadd_rn(acc, term)), the same lane ->
 * block map (lane L owns blocks L, L+32, ...) and the same ascending-K order,
 * the same token loop, and the same __shfl_down_sync reduction tree
 * (warp_sum_f32). Only the byte source and the staging change, so the output is
 * required to be bit-identical to the shipped launch, not close: the CPU twin
 * (ig-kernels/src/q8_repack.rs test repacked_body_is_bit_identical_...) and the
 * device gate (ig_q8_0_preq8_repack_selftest below) both compare f32 bits.
 *
 * This kernel has no stream-K split and no fixup launch (the head body is a
 * one-warp-per-row GEMV, not the MMQ tile body); the K iteration order and the
 * warp reduction tree are the two structural invariants it must preserve, and
 * both are preserved.
 *
 * Entry contract
 * --------------
 *   in_dim % 256 == 0 (blocks % 8): the scale plane row stride is blocks*2
 *   bytes, and a 16-byte cp.async into the scale stage must stay aligned, so a
 *   row that is not a multiple of 8 blocks is refused (the caller keeps the
 *   shipped launch). Every head shape in scope (K = 4096) satisfies it.
 *   Refusals return 0: batch-invariant mode, pre-Ampere (the synchronous twin
 *   compiled for older archs is NOT the experiment), a misaligned base, or a
 *   shape outside 3..=8 rows. A failed launch returns -1, never a fallback.
 */
#ifndef DS_Q8_PREQ8_REPACK_CUH
#define DS_Q8_PREQ8_REPACK_CUH

/* Stage shape: 32 blocks = one block per lane, so every lane has exactly one
 * 32-byte qs chunk and one scale per stage, and a 128-block row is four stages. */
#define Q8RP_LANES 32
#define Q8RP_STAGE_BLOCKS 32
#define Q8RP_STAGES 4
#define Q8RP_WARPS 8
/* Shared bytes per CTA: 8 warps * 4 stages * (1024 B qs + 64 B scales). Static,
 * under the 48 KB limit, so no cudaFuncSetAttribute is needed. */
#define Q8RP_SMEM_BYTES (Q8RP_WARPS * Q8RP_STAGES * (Q8RP_STAGE_BLOCKS * 32 + Q8RP_STAGE_BLOCKS * 2))

__device__ __forceinline__ static void q8rp_cp16(void *dst_smem, const void *src_global) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(dst_smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(src_global));
#else
    /* Pre-Ampere twin: same bytes, synchronous. Never armed (the entry refuses
     * below cc 8), kept so the fatbin still compiles for the older archs. */
    *(uint4 *)dst_smem = __ldg((const uint4 *)src_global);
#endif
}

__device__ __forceinline__ static void q8rp_commit(void) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ static void q8rp_wait(void) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

/* One warp per output row, TOK activation rows, one lane per 32-K block.
 * Bit-identical to matmul_q8_0_preq8_kernel<TOK, true, false>; see the header. */
template <int TOK>
__global__ static void matmul_q8_0_preq8_rp_kernel(
        float *out, const int8_t *w_qs, const __half *w_sf,
        const int8_t *xq, const float *xscale, uint64_t out_dim,
        uint64_t blocks) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t row = (uint64_t)blockIdx.x * Q8RP_WARPS + warp;
    if (row >= out_dim) return;

    __shared__ __align__(16) int8_t sqs[Q8RP_WARPS][Q8RP_STAGES][Q8RP_STAGE_BLOCKS * 32];
    __shared__ __align__(16) __half ssc[Q8RP_WARPS][Q8RP_STAGES][Q8RP_STAGE_BLOCKS];

    const int8_t *rq = w_qs + row * blocks * 32u;
    const __half *rs = w_sf + row * blocks;
    const uint64_t nstage = (blocks + Q8RP_STAGE_BLOCKS - 1u) / Q8RP_STAGE_BLOCKS;

    /* Issue stage s into its slot: lane L copies block (s*32 + L) of this row
     * as two 16-byte cp.async, lanes 0..3 copy the stage's 64 B of scales
     * (eight 2-byte scales each). A lane whose block is past the row reads the
     * row start instead: the value is never consumed (the compute below guards
     * on the same bound) and the address stays inside the row. */
    auto issue = [&](uint64_t s) {
        int8_t *dst = &sqs[warp][(uint32_t)(s % Q8RP_STAGES)][lane * 32];
        const uint64_t b = s * Q8RP_STAGE_BLOCKS + lane;
        const int8_t *src = (b < blocks) ? rq + b * 32u : rq;
        q8rp_cp16(dst, src);
        q8rp_cp16(dst + 16, src + 16);
        if (lane < 4u) {
            const uint64_t bs = s * Q8RP_STAGE_BLOCKS + (uint64_t)lane * 8u;
            const __half *ssrc = (bs < blocks) ? rs + bs : rs;
            q8rp_cp16(&ssc[warp][(uint32_t)(s % Q8RP_STAGES)][lane * 8u], ssrc);
        }
    };

    float acc[TOK];
#pragma unroll
    for (int t = 0; t < TOK; t++) acc[t] = 0.0f;

    /* Prologue: exactly Q8RP_STAGES-1 groups, empty when the row is shorter, so
     * the wait count below is the same on every iteration. */
    for (uint64_t s = 0; s + 1 < (uint64_t)Q8RP_STAGES; s++) {
        if (s < nstage) issue(s);
        q8rp_commit();
    }

    for (uint64_t s = 0; s < nstage; s++) {
        /* Stage s is the oldest of the Q8RP_STAGES-1 groups in flight. */
        q8rp_wait<Q8RP_STAGES - 2>();
        __syncwarp();
        const uint32_t slot = (uint32_t)(s % Q8RP_STAGES);
        const uint64_t b = s * Q8RP_STAGE_BLOCKS + lane;
        if (b < blocks) {
            const uint4 *q = (const uint4 *)&sqs[warp][slot][lane * 32];
            const uint4 q0 = q[0];
            const uint4 q1 = q[1];
            const uint32_t wq[8] = {q0.x, q0.y, q0.z, q0.w,
                                    q1.x, q1.y, q1.z, q1.w};
            const __half sc = ssc[warp][slot][lane];
#pragma unroll
            for (int t = 0; t < TOK; t++) {
                const int8_t *xt = xq + (uint64_t)t * blocks * 32u + b * 32u;
                const uint4 a0 = __ldg((const uint4 *)xt);
                const uint4 a1 = __ldg((const uint4 *)(xt + 16u));
                const uint32_t xw[8] = {a0.x, a0.y, a0.z, a0.w,
                                        a1.x, a1.y, a1.z, a1.w};
                int32_t dot = 0;
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    dot = __dp4a((int32_t)wq[k], (int32_t)xw[k], dot);
                }
                const float xs = __ldg(xscale + (uint64_t)t * blocks + b);
                const float p = __fmul_rn(__half2float(sc), xs);
                const float term = __fmaf_rn(p, (float)dot, 0.0f);
                acc[t] = __fadd_rn(acc[t], term);
            }
        }
        /* Refill the slot just consumed with stage s + STAGES - 1. The commit
         * is unconditional (an empty group when there is nothing left) so the
         * number of groups in flight stays Q8RP_STAGES-1. */
        if (s + Q8RP_STAGES - 1 < nstage) issue(s + Q8RP_STAGES - 1);
        q8rp_commit();
    }

#pragma unroll
    for (int t = 0; t < TOK; t++) {
        const float v = warp_sum_f32(acc[t]);
        if (lane == 0u) out[(uint64_t)t * out_dim + row] = v;
    }
}

template <int TOK>
static void matmul_q8_0_preq8_rp_launch(
        dim3 grid, float *out, const int8_t *w_qs, const __half *w_sf,
        const int8_t *xq, const float *xscale, uint64_t out_dim,
        uint64_t blocks) {
    matmul_q8_0_preq8_rp_kernel<TOK><<<grid, 256>>>(
            out, w_qs, w_sf, xq, xscale, out_dim, blocks);
}

extern "C" int ig_q8_0_matmul_preq8_repacked(
        void *out_dev, const void *w_qs_dev, const void *w_sf_dev,
        const void *xq_dev, const void *xscale_dev, uint32_t in_dim,
        uint32_t out_dim, uint32_t n_tok) {
    if (!out_dev || !w_qs_dev || !w_sf_dev || !xq_dev || !xscale_dev ||
        in_dim == 0 || in_dim % 32u != 0 || out_dim == 0 || n_tok < 3u ||
        n_tok > 8u) {
        return 0;
    }
    const uint64_t blocks = in_dim / 32u;
    /* blocks % 8 keeps every scale row and every 8-scale stage group 16-byte
     * aligned, which is what cp.async requires; see the header contract. */
    if (blocks % 8u != 0u) {
        fprintf(stderr,
                "ds: IG_HEAD_PREQ8_REPACK refused: in_dim=%u (blocks=%llu) is not "
                "a multiple of 256\n",
                in_dim, (unsigned long long)blocks);
        return 0;
    }
    if (ig_proj_geom_refuse("ig_q8_0_matmul_preq8_repacked")) return 0;
    /* The repack changes the byte source, never the reduction order, but the
     * batch-invariant contract is about the order: keep the shipped launch. */
    if (ig_batch_invariant()) return 0;
    if (ig_device_cc_major() < 8) return 0;
    const uintptr_t a16 = 15u;
    if ((((uintptr_t)xq_dev) & a16) != 0u || (((uintptr_t)w_qs_dev) & a16) != 0u ||
        (((uintptr_t)w_sf_dev) & a16) != 0u) {
        fprintf(stderr,
                "ds: IG_HEAD_PREQ8_REPACK refused: unaligned base xq=%p qs=%p "
                "sf=%p (16-byte planes required)\n",
                xq_dev, w_qs_dev, w_sf_dev);
        return 0;
    }
    ig_gemm_log("q8_0/preq8rp", n_tok);
    const dim3 grid((unsigned)((out_dim + 7u) / 8u), 1u, 1u);
    switch (n_tok) {
        case 3: matmul_q8_0_preq8_rp_launch<3>(grid, (float *)out_dev, (const int8_t *)w_qs_dev, (const __half *)w_sf_dev, (const int8_t *)xq_dev, (const float *)xscale_dev, out_dim, blocks); break;
        case 4: matmul_q8_0_preq8_rp_launch<4>(grid, (float *)out_dev, (const int8_t *)w_qs_dev, (const __half *)w_sf_dev, (const int8_t *)xq_dev, (const float *)xscale_dev, out_dim, blocks); break;
        case 5: matmul_q8_0_preq8_rp_launch<5>(grid, (float *)out_dev, (const int8_t *)w_qs_dev, (const __half *)w_sf_dev, (const int8_t *)xq_dev, (const float *)xscale_dev, out_dim, blocks); break;
        case 6: matmul_q8_0_preq8_rp_launch<6>(grid, (float *)out_dev, (const int8_t *)w_qs_dev, (const __half *)w_sf_dev, (const int8_t *)xq_dev, (const float *)xscale_dev, out_dim, blocks); break;
        case 7: matmul_q8_0_preq8_rp_launch<7>(grid, (float *)out_dev, (const int8_t *)w_qs_dev, (const __half *)w_sf_dev, (const int8_t *)xq_dev, (const float *)xscale_dev, out_dim, blocks); break;
        case 8: matmul_q8_0_preq8_rp_launch<8>(grid, (float *)out_dev, (const int8_t *)w_qs_dev, (const __half *)w_sf_dev, (const int8_t *)xq_dev, (const float *)xscale_dev, out_dim, blocks); break;
        default: return 0;
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "ig-kernels: q8_0 matmul preq8 repacked launch: %s\n",
                cudaGetErrorString(err));
        return -1;
    }
    return 1;
}

/* ------------------------------------------------------------------------- *
 * Device gate: the repacked body must be bitwise identical to the shipped
 * launches at the same shape, and its plane emit must be the source bytes.
 * ------------------------------------------------------------------------- */

/* Reference emit, independent of the Rust one (ig-kernels/src/q8_repack.rs):
 * same documented offsets, written here from the physical side. */
static void q8rp_emit(const q8_0_block *w, int8_t *qs, uint16_t *sf,
                      uint32_t rows, uint32_t blocks) {
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t b = 0; b < blocks; b++) {
            const q8_0_block *blk = &w[(uint64_t)r * blocks + b];
            sf[(uint64_t)r * blocks + b] = blk->scale_f16;
            for (uint32_t k = 0; k < 32; k++) {
                qs[(uint64_t)r * blocks * 32u + (uint64_t)b * 32u + k] = blk->q[k];
            }
        }
    }
}

/* Inverse of the emit through the published offsets: the 34 bytes of block
 * (r, b). The audit below runs it on every block of the emitted planes. */
static void q8rp_read_block(const int8_t *qs, const uint16_t *sf, uint32_t r,
                            uint32_t b, uint32_t blocks, q8_0_block *out) {
    out->scale_f16 = sf[(uint64_t)r * blocks + b];
    for (uint32_t k = 0; k < 32; k++) {
        out->q[k] = qs[(uint64_t)r * blocks * 32u + (uint64_t)b * 32u + k];
    }
}

/* Byte multiset (256 bins) of the source vs the two planes, and the per-block
 * (d, qs) bijection. Returns the number of failures; prints the counts. */
static int64_t q8rp_audit(const q8_0_block *w, const int8_t *qs, const uint16_t *sf,
                          uint32_t rows, uint32_t blocks) {
    const uint64_t nblk = (uint64_t)rows * blocks;
    uint64_t hs[256], hp[256];
    memset(hs, 0, sizeof(hs));
    memset(hp, 0, sizeof(hp));
    const unsigned char *src = (const unsigned char *)w;
    for (uint64_t i = 0; i < nblk * 34u; i++) hs[src[i]]++;
    for (uint64_t i = 0; i < nblk * 32u; i++) hp[(unsigned char)qs[i]]++;
    for (uint64_t i = 0; i < nblk; i++) {
        hp[(unsigned char)(sf[i] & 0xFFu)]++;
        hp[(unsigned char)(sf[i] >> 8)]++;
    }
    int64_t fails = 0;
    int64_t bins = 0;
    for (int i = 0; i < 256; i++) {
        if (hs[i] != hp[i]) bins++;
    }
    fails += bins;
    int64_t block_errors = 0;
    q8_0_block got;
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t b = 0; b < blocks; b++) {
            q8rp_read_block(qs, sf, r, b, blocks, &got);
            if (memcmp(&got, &w[(uint64_t)r * blocks + b], sizeof(got)) != 0) {
                block_errors++;
            }
        }
    }
    fails += block_errors;
    fprintf(stderr,
            "q8_0-preq8-repack-audit rows=%u blocks=%u src=%lluB qs=%lluB sf=%lluB: "
            "multiset_bins=%lld block_errors=%lld %s\n",
            rows, blocks, (unsigned long long)(nblk * 34u),
            (unsigned long long)(nblk * 32u), (unsigned long long)(nblk * 2u),
            (long long)bins, (long long)block_errors,
            fails == 0 ? "PASS" : "FAIL");
    return fails;
}

static int q8_0_preq8_repack_selftest_one(uint32_t in_dim, uint32_t n_tok,
                                          uint32_t out_dim) {
    const uint32_t blocks = in_dim / 32u;
    if (blocks == 0 || blocks % 8u != 0u) {
        fprintf(stderr, "q8_0-preq8-repack-selftest in_dim=%u: FAIL shape\n", in_dim);
        return 0;
    }
    const uint64_t nblk = (uint64_t)out_dim * blocks;
    q8_0_block *w = (q8_0_block *)malloc((uint64_t)nblk * sizeof(*w));
    int8_t *qs = (int8_t *)malloc((uint64_t)nblk * 32u);
    uint16_t *sf = (uint16_t *)malloc((uint64_t)nblk * sizeof(*sf));
    float *x = (float *)malloc((uint64_t)n_tok * in_dim * sizeof(float));
    float *ref_preqn = (float *)calloc((uint64_t)n_tok * out_dim, sizeof(float));
    float *ref_preq8 = (float *)calloc((uint64_t)n_tok * out_dim, sizeof(float));
    float *got = (float *)calloc((uint64_t)n_tok * out_dim, sizeof(float));
    if (!w || !qs || !sf || !x || !ref_preqn || !ref_preq8 || !got) {
        free(w); free(qs); free(sf); free(x);
        free(ref_preqn); free(ref_preq8); free(got);
        fprintf(stderr, "q8_0-preq8-repack-selftest in_dim=%u n_tok=%u out_dim=%u: FAIL alloc\n",
                in_dim, n_tok, out_dim);
        return 0;
    }
    for (uint64_t i = 0; i < (uint64_t)n_tok * in_dim; i++) x[i] = gqa_test_randf();
    for (uint32_t r = 0; r < out_dim; r++) {
        for (uint32_t b = 0; b < blocks; b++) {
            float amax = 0.0f, vals[32];
            for (int i = 0; i < 32; i++) {
                vals[i] = gqa_test_randf();
                const float a = fabsf(vals[i]);
                if (a > amax) amax = a;
            }
            const float scale = amax / 127.0f;
            q8_0_block *blk = &w[(uint64_t)r * blocks + b];
            blk->scale_f16 = f32_to_f16_bits(scale);
            for (int i = 0; i < 32; i++) {
                int qi = scale > 0.0f ? (int)lrintf(vals[i] / scale) : 0;
                if (qi > 127) qi = 127;
                if (qi < -127) qi = -127;
                blk->q[i] = (int8_t)qi;
            }
        }
    }
    /* Emit the planes and prove them against the source before any GEMM. */
    q8rp_emit(w, qs, sf, out_dim, blocks);
    const int64_t audit_fails = q8rp_audit(w, qs, sf, out_dim, blocks);

    void *w_dev = NULL, *qs_dev = NULL, *sf_dev = NULL, *x_dev = NULL;
    void *xq_dev = NULL, *xs_dev = NULL;
    void *ref_preqn_dev = NULL, *ref_preq8_dev = NULL, *got_dev = NULL;
    const uint64_t w_bytes = (uint64_t)nblk * sizeof(*w);
    const uint64_t x_bytes = (uint64_t)n_tok * in_dim * sizeof(float);
    const uint64_t o_bytes = (uint64_t)n_tok * out_dim * sizeof(float);
    int ok = cuda_ok(cudaMalloc(&w_dev, w_bytes), "preq8rp w alloc") &&
             cuda_ok(cudaMalloc(&qs_dev, (uint64_t)nblk * 32u), "preq8rp qs alloc") &&
             cuda_ok(cudaMalloc(&sf_dev, (uint64_t)nblk * sizeof(*sf)), "preq8rp sf alloc") &&
             cuda_ok(cudaMalloc(&x_dev, x_bytes), "preq8rp x alloc") &&
             cuda_ok(cudaMalloc(&xq_dev, (uint64_t)n_tok * in_dim), "preq8rp xq alloc") &&
             cuda_ok(cudaMalloc(&xs_dev, (uint64_t)n_tok * blocks * sizeof(float)),
                     "preq8rp xs alloc") &&
             cuda_ok(cudaMalloc(&ref_preqn_dev, o_bytes), "preq8rp ref preqn alloc") &&
             cuda_ok(cudaMalloc(&ref_preq8_dev, o_bytes), "preq8rp ref preq8 alloc") &&
             cuda_ok(cudaMalloc(&got_dev, o_bytes), "preq8rp got alloc") &&
             cuda_ok(cudaMemcpy(w_dev, w, w_bytes, cudaMemcpyHostToDevice), "preq8rp w h2d") &&
             cuda_ok(cudaMemcpy(qs_dev, qs, (uint64_t)nblk * 32u, cudaMemcpyHostToDevice),
                     "preq8rp qs h2d") &&
             cuda_ok(cudaMemcpy(sf_dev, sf, (uint64_t)nblk * sizeof(*sf), cudaMemcpyHostToDevice),
                     "preq8rp sf h2d") &&
             cuda_ok(cudaMemcpy(x_dev, x, x_bytes, cudaMemcpyHostToDevice), "preq8rp x h2d") &&
             ig_q8_0_quantize(xq_dev, xs_dev, x_dev, in_dim, n_tok) &&
             ig_q8_0_matmul_preqn(ref_preqn_dev, w_dev, xq_dev, xs_dev, in_dim, out_dim, n_tok) &&
             ig_q8_0_matmul_preq8(ref_preq8_dev, w_dev, xq_dev, xs_dev, in_dim, out_dim, n_tok) == 1 &&
             ig_q8_0_matmul_preq8_repacked(got_dev, qs_dev, sf_dev, xq_dev, xs_dev, in_dim, out_dim, n_tok) == 1 &&
             cuda_ok(cudaDeviceSynchronize(), "preq8rp sync") &&
             cuda_ok(cudaMemcpy(ref_preqn, ref_preqn_dev, o_bytes, cudaMemcpyDeviceToHost),
                     "preq8rp ref preqn d2h") &&
             cuda_ok(cudaMemcpy(ref_preq8, ref_preq8_dev, o_bytes, cudaMemcpyDeviceToHost),
                     "preq8rp ref preq8 d2h") &&
             cuda_ok(cudaMemcpy(got, got_dev, o_bytes, cudaMemcpyDeviceToHost),
                     "preq8rp got d2h");
    const int bit_preq8 = ok && memcmp(ref_preq8, got, o_bytes) == 0;
    const int bit_preqn = ok && memcmp(ref_preqn, got, o_bytes) == 0;
    const int pass = ok && audit_fails == 0 && bit_preq8 && bit_preqn;
    int64_t first = -1;
    if (ok && !bit_preqn) {
        for (uint64_t i = 0; i < (uint64_t)n_tok * out_dim; i++) {
            uint32_t a, b;
            memcpy(&a, &ref_preqn[i], 4);
            memcpy(&b, &got[i], 4);
            if (a != b) { first = (int64_t)i; break; }
        }
    }
    fprintf(stderr,
            "q8_0-preq8-repack-selftest in_dim=%u n_tok=%u out_dim=%u: %s"
            " bitwise_vs_preq8=%d bitwise_vs_preqn=%d",
            in_dim, n_tok, out_dim, pass ? "PASS" : "FAIL", bit_preq8, bit_preqn);
    if (first >= 0) fprintf(stderr, " first_diff=%lld", (long long)first);
    fprintf(stderr, "\n");
    if (w_dev) cudaFree(w_dev);
    if (qs_dev) cudaFree(qs_dev);
    if (sf_dev) cudaFree(sf_dev);
    if (x_dev) cudaFree(x_dev);
    if (xq_dev) cudaFree(xq_dev);
    if (xs_dev) cudaFree(xs_dev);
    if (ref_preqn_dev) cudaFree(ref_preqn_dev);
    if (ref_preq8_dev) cudaFree(ref_preq8_dev);
    if (got_dev) cudaFree(got_dev);
    free(w); free(qs); free(sf); free(x);
    free(ref_preqn); free(ref_preq8); free(got);
    return pass;
}

extern "C" int ig_q8_0_preq8_repack_selftest(void) {
    /* The head shape (K=4096, partial warp row), a partial stage
     * (K=4352 -> 136 blocks = 4 full stages + 8 blocks), and the low end of the
     * armed row range. */
    return q8_0_preq8_repack_selftest_one(4096, 8, 512) &&
           q8_0_preq8_repack_selftest_one(4096, 3, 100) &&
           q8_0_preq8_repack_selftest_one(4352, 8, 100) &&
           q8_0_preq8_repack_selftest_one(4096, 5, 8);
}

#endif /* DS_Q8_PREQ8_REPACK_CUH */
