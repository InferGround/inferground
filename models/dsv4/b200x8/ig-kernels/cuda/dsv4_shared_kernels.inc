/* DSV4 shared CUDA kernels.
 *
 * Included by ig_kernels.cu after gqa_kernels.inc / mla_kernels.inc. These are
 * the model-specific pieces DSV4 calls that were previously carried in the
 * former Qwen3.5 module (removed in M8-17a); the qwen35 name was dropped in
 * M8-17b so the include no longer references a deleted model:
 *   - laguna_head_gate: per-head softplus output gate;
 *   - ring_scatter / ring_gather: DFlash feature ring (real/dsv4.rs);
 *   - rope_yarn_partial: partial NEOX YaRN rope (lib.rs DSV4 path).
 */
/* Laguna per-head output gate: x is [n_tok][n_head][head_dim], gate is
 * [n_tok][n_head] (gating="per-head"), so one softplus'd scalar scales a
 * whole head row. softplus is computed in the numerically stable form
 * (log1p(exp(-|g|)) + max(g,0)) so large logits do not overflow expf. */
__global__ static void laguna_head_gate_kernel(
        float *x, const float *gate, uint32_t n_tok, uint32_t n_head, uint32_t head_dim) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t n = n_tok * n_head * head_dim;
    if (i >= n) return;
    uint32_t head = i / head_dim;           /* flat (tok, head) index */
    float g = gate[head];
    float sp = log1pf(expf(-fabsf(g))) + fmaxf(g, 0.0f);
    x[i] *= sp;
}

extern "C" int ig_laguna_head_gate(
        void *x_dev, const void *gate_dev,
        uint32_t n_tok, uint32_t n_head, uint32_t head_dim) {
    if (!x_dev || !gate_dev || n_tok == 0 || n_head == 0 || head_dim == 0) return 0;
    uint32_t n = n_tok * n_head * head_dim;
    laguna_head_gate_kernel<<<(n + 255u) / 256u, 256>>>(
            (float *)x_dev, (const float *)gate_dev, n_tok, n_head, head_dim);
    return cuda_ok(cudaGetLastError(), "laguna head gate launch");
}

/* Ring scatter/gather for the DFlash feature ring (slot = pos % cap):
 * scatter writes t source rows into ring[(pos+i)%cap][off..off+row);
 * gather reads n rows from ring[(start+i)%cap] into a contiguous dst.
 * One launch each (replaces per-row blocking d2d copies). */
__global__ static void ring_scatter_kernel(
        float *ring, const float *src, uint32_t pos, uint32_t cap,
        uint32_t n_rows, uint32_t row_elems, uint32_t ring_stride,
        uint32_t ring_off) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t total = (uint64_t)n_rows * row_elems;
    if (idx >= total) return;
    const uint32_t i = idx / row_elems;
    const uint32_t d = idx % row_elems;
    const uint32_t slot = (pos + i) % cap;
    ring[(uint64_t)slot * ring_stride + ring_off + d] = src[idx];
}

extern "C" int ig_ring_scatter(
        void *ring_dev, const void *src_dev, uint32_t pos, uint32_t cap,
        uint32_t n_rows, uint32_t row_elems, uint32_t ring_stride,
        uint32_t ring_off) {
    if (!ring_dev || !src_dev || cap == 0 || n_rows == 0 || row_elems == 0) {
        return 0;
    }
    const uint64_t total = (uint64_t)n_rows * row_elems;
    ring_scatter_kernel<<<(uint32_t)((total + 255u) / 256u), 256>>>(
            (float *)ring_dev, (const float *)src_dev, pos, cap, n_rows,
            row_elems, ring_stride, ring_off);
    return cuda_ok(cudaGetLastError(), "ring scatter launch");
}

__global__ static void ring_gather_kernel(
        float *dst, const float *ring, uint32_t start, uint32_t cap,
        uint32_t n_rows, uint32_t row_elems) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t total = (uint64_t)n_rows * row_elems;
    if (idx >= total) return;
    const uint32_t i = idx / row_elems;
    const uint32_t d = idx % row_elems;
    const uint32_t slot = (start + i) % cap;
    dst[idx] = ring[(uint64_t)slot * row_elems + d];
}

extern "C" int ig_ring_gather(
        void *dst_dev, const void *ring_dev, uint32_t start, uint32_t cap,
        uint32_t n_rows, uint32_t row_elems) {
    if (!dst_dev || !ring_dev || cap == 0 || n_rows == 0 || row_elems == 0) {
        return 0;
    }
    const uint64_t total = (uint64_t)n_rows * row_elems;
    ring_gather_kernel<<<(uint32_t)((total + 255u) / 256u), 256>>>(
            (float *)dst_dev, (const float *)ring_dev, start, cap, n_rows,
            row_elems);
    return cuda_ok(cudaGetLastError(), "ring gather launch");
}

/* NEOX yarn rope over a PARTIAL rotation width: pairs (p, p+rot/2) live
 * inside the first rot_dim lanes of each head, lanes >= rot_dim pass
 * through untouched (llama.cpp partial-rope convention). Laguna rotates
 * 64 of 128 on its full-attention layers and all 128 on sliding ones. */
__global__ static void rope_yarn_partial_kernel(
        float *x, uint32_t n_tok, uint32_t n_head, uint32_t head_dim,
        uint32_t rot_dim, uint32_t pos0, float freq_base, float freq_scale,
        float ext_factor, float attn_factor, float beta_fast,
        float beta_slow, uint32_t n_ctx_orig) {
    const uint32_t half = rot_dim / 2u;
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t pairs = n_tok * n_head * half;
    if (gid >= pairs) return;
    const uint32_t p = gid % half;
    const uint32_t tmp = gid / half;
    const uint32_t h = tmp % n_head;
    const uint32_t tok = tmp / n_head;
    float c0 = 0.0f, c1 = 0.0f;
    if (ext_factor != 0.0f) {
        mla_rope_corr_dims(rot_dim, n_ctx_orig, freq_base,
                           beta_fast, beta_slow, &c0, &c1);
    }
    const float theta_extrap = (float)(pos0 + tok) *
        powf(freq_base, -2.0f * (float)p / (float)rot_dim);
    float cs, sn;
    mla_rope_yarn(theta_extrap, freq_scale, c0, c1, (int)(2u * p),
                  ext_factor, attn_factor, &cs, &sn);
    /* row stride is the FULL head_dim; only the first rot_dim rotate */
    float *row = x + ((uint64_t)tok * n_head + h) * head_dim;
    const float x0 = row[p];
    const float x1 = row[p + half];
    row[p] = x0 * cs - x1 * sn;
    row[p + half] = x0 * sn + x1 * cs;
}

extern "C" int ig_rope_yarn_partial(
        void *x_dev, uint32_t n_tok, uint32_t n_head, uint32_t head_dim,
        uint32_t rot_dim, uint32_t pos0, float freq_base, float freq_scale,
        float ext_factor, float attn_factor, float beta_fast,
        float beta_slow, uint32_t n_ctx_orig) {
    if (!x_dev || n_tok == 0 || n_head == 0 || rot_dim < 2u || rot_dim > head_dim) return 0;
    uint32_t pairs = n_tok * n_head * (rot_dim / 2u);
    rope_yarn_partial_kernel<<<(pairs + 255u) / 256u, 256>>>(
            (float *)x_dev, n_tok, n_head, head_dim, rot_dim, pos0,
            freq_base, freq_scale, ext_factor, attn_factor,
            beta_fast, beta_slow, n_ctx_orig);
    return cuda_ok(cudaGetLastError(), "rope yarn partial launch");
}
