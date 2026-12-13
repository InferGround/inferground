// Host launchers for the SGLang 0.5.23 device kernels of the MiniMax-H3 DiT block (R1 stage S1).
//
// Every kernel here is SGLang's own machine code (vendor/sglang-0.5.23/, byte-identical to what
// SGLang's runtime compiles on the B200; see its PROVENANCE.md), loaded with the driver API and
// launched with the arguments, grid and block SGLang's launchers compute. Nothing in this TU
// computes; it only reproduces launch decisions:
//
//   rmsnorm_indexed_scale_shift  Triton  sglang/kernels/ops/diffusion/norm/rmsnorm_scale_shift_triton.py:178-206
//   indexed_gate_bf16 (in place) Triton  sglang/kernels/ops/diffusion/modulate/indexed_modulation_triton.py:123-158
//   pack_qkv_destination_major   Triton  sglang/kernels/ops/diffusion/layout/ulysses_qkv_triton.py:66-143
//   qknorm_rope (in place)       JIT     sglang/kernels/jit/csrc/diffusion/qknorm_rope.cuh:713-833
//   usp_merge_heads              JIT     sglang/kernels/jit/csrc/diffusion/usp_relayout.cuh:95-142
//   silu_and_mul (in place)      JIT     sglang/kernels/jit/csrc/elementwise/activation.cuh:186-279
//   qknorm (in place, S4a)       JIT     sglang/kernels/jit/csrc/elementwise/qknorm.cuh:73-129,239-266 (token refiner)
//   linear (no bias)             cuBLAS  torch F.linear -> at::cuda::blas::gemm -> cublasGemmEx, exactly the
//                                        call SGLang's process makes (S1a cuBLAS log: T/N, bf16, COMPUTE_32F,
//                                        CUBLAS_GEMM_DEFAULT_TENSOR_OP, CUBLAS_DEFAULT_MATH, 32 MiB workspace)
//   linear (bias)                cuBLASLt torch addmm -> gemm_and_bias: epilogue BIAS, heuristic top-1 with
//                                        max workspace 1 MiB and pointer alignments (S1a cuBLASLt log)
//
// Triton specializations: a vendored cubin is valid only for the arguments it was specialized for
// (ints equal to 1 folded to constants; 16-divisible ints and 16-byte aligned pointers marked
// divisible). Each launcher refuses arguments outside that specialization instead of launching a
// kernel whose assumptions do not hold. English-only code.

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace {

void set_info(char* info, int len, const std::string& text) {
    if (info && len > 0) {
        std::snprintf(info, static_cast<size_t>(len), "%s", text.c_str());
    }
}

std::string cu_error(CUresult r) {
    const char* name = nullptr;
    const char* text = nullptr;
    cuGetErrorName(r, &name);
    cuGetErrorString(r, &text);
    return std::string(name ? name : "CUDA_ERROR_?") + ": " + (text ? text : "");
}

// --- kernel parameter blocks of the JIT kernels (passed by value, __grid_constant__) -------------
// Field order and types copied from the vendored source; sizes cross-checked against nvcc's own
// layout by scripts/mxh3/s1/check_param_layout.py.

struct QKNormRopeParams {  // qknorm_rope.cuh:18-31
    void* q_ptr;
    void* k_ptr;  // pre-offset by -num_qo_heads * head_stride_bytes
    const void* q_weight_ptr;
    const void* k_weight_ptr;
    const void* cos_sin_cache_ptr;
    const void* positions;
    int64_t q_stride_bytes;
    int64_t k_stride_bytes;
    int64_t head_stride_bytes;
    uint32_t num_qo_heads;
    uint32_t num_kv_heads;
    uint32_t num_tokens;
    float eps;
};
static_assert(sizeof(QKNormRopeParams) == 88, "QKNormRopeParams layout");

struct ActivationParams {  // activation.cuh:46-63
    const void* input;
    void* out;
    uint32_t hidden_dim;
    uint32_t num_tokens;
    const int32_t* expert_ids;
    uint32_t expert_step;
    float clamp_limit;
    const int32_t* sorted_token_ids;
    const int32_t* num_tokens_post_padded;
    uint32_t num_valid_tokens;
};
static_assert(sizeof(ActivationParams) == 64, "ActivationParams layout");

struct QKNormParams {  // qknorm.cuh:21-32
    void* q;
    void* k;  // offset by -num_qo_heads * head_dim elements
    int64_t q_stride;
    int64_t k_stride;
    uint32_t num_qo_heads;
    uint32_t num_kv_heads;
    float eps;
    const void* q_weight;
    const void* k_weight;
    uint32_t num_tokens;
};
static_assert(sizeof(QKNormParams) == 72, "QKNormParams layout");

// --- the vendored kernels -----------------------------------------------------------------------

enum Kernel { kRmsNorm = 0, kGate, kPack, kQkNormRope, kMergeHeads, kSiluMul, kScaleShift, kQkNorm, kKernelCount };

// Image order of mxh3_sgl_open's `images` argument and the symbol looked up in each.
const char* const kSymbols[kKernelCount] = {
    "_rmsnorm_indexed_scale_shift_kernel",
    "_indexed_gate_bf16_kernel",
    "_pack_qkv_destination_major_kernel",
    // QKNormRopeKernel<128,96,true,true,bf16,bf16,true,false,true>::kernel<int64_t>
    "_ZN6sglang27fused_qknorm_rope_half_warpILl96ELb1ELb1E13__nv_bfloat16S1_Lb1ELb0ElLb0EEEvNSt11conditionalILb0ENS_22"
    "QKNormRopePackKVParamsENS2_IXT7_ENS_26QKNormRopeOutOfPlaceParamsENS_16QKNormRopeParamsEE4typeEE4typeE",
    // usp_merge_heads_vec_kernel<bf16, 8>; anonymous-namespace hash of the vendored (our) build
    "_ZN6sglang12usp_relayout39_GLOBAL__N__9413cb47_7_cuda_cu_1bdb14be26usp_merge_heads_vec_kernelI13__nv_"
    "bfloat16Li8EEEvPT_PKS4_llllll",
    // act_and_mul_kernel<bf16, kSiLU, PDL=1, FilterExpert=0, Round=1, Reuse=1, Clamp=0, Sorted=0>
    "_ZN6sglang18act_and_mul_kernelI13__nv_bfloat16LNS_14ActivationKindE0ELb1ELb0ELb1ELb1ELb0ELb0EEEvNS_16ActivationParamsE",
    // S3: the final layer's per-row scale/shift (Triton, in place)
    "_indexed_scale_shift_bf16_kernel",
    // S4a: QKNormKernelWarp<128, PDL=true, bf16>::run takes fused_qknorm_half_warp<true, bf16> (16-byte operands)
    "_ZN6sglang22fused_qknorm_half_warpILb1E13__nv_bfloat16EEvNS_12QKNormParamsE",
};

// Triton launch constants from the compile metadata next to each cubin (vendor/.../triton/*.json).
constexpr unsigned kRmsNormThreads = 8 * 32, kRmsNormShared = 32;
constexpr unsigned kGateThreads = 4 * 32, kGateBlockN = 2048;
constexpr unsigned kPackThreads = 8 * 32, kPackBlock = 1024;
constexpr int64_t kRmsNormDim = 5376;  // DIM constexpr of the vendored specialization
// JIT launch constants.
constexpr unsigned kJitThreads = 256;       // kThreadsPerBlock / kBlockSize in all three .cuh
constexpr unsigned kQkWarpsPerBlock = 8;    // qknorm_rope.cuh kWarpsPerBlock
constexpr unsigned kQknWarpsPerBlock = 4;   // qknorm.cuh kWarpsPerBlock (kThreadsPerBlock = 128)
constexpr unsigned kActVec = 16;            // activation.cuh kVecSize: 32 bytes (SGL_CUDA_ARCH>=1000) / bf16
constexpr int64_t kMergeVec = 8;            // usp_relayout.cuh kAlignment(16) / sizeof(bf16)
constexpr int64_t kMergeMaxGrid = 65535;    // usp_relayout.cuh kMaxGrid

constexpr size_t kCublasWorkspace = 32u << 20;   // torch: CUBLAS workspace per (handle, stream)
constexpr size_t kCublasLtWorkspace = 1u << 20;  // torch: cuBLASLt gemm_and_bias workspace

struct Ctx {
    CUcontext cu = nullptr;
    CUmodule module[kKernelCount] = {};
    CUfunction fn[kKernelCount] = {};
    int sm_count = 0;
    unsigned qk_blocks_per_sm = 0;
    unsigned qkn_blocks_per_sm = 0;
    cublasHandle_t blas = nullptr;
    cublasLtHandle_t lt = nullptr;
    void* blas_ws = nullptr;
    void* lt_ws = nullptr;
};

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }
bool div16(int64_t v) { return v % 16 == 0; }
bool fits_i32(int64_t v) { return v >= 0 && v <= INT32_MAX; }

int launch(Ctx* c, Kernel k, unsigned gx, unsigned gy, unsigned block, unsigned shared, void** params,
           bool pdl, void* stream, char* info, int len) {
    CUlaunchConfig cfg{};
    cfg.gridDimX = gx;
    cfg.gridDimY = gy;
    cfg.gridDimZ = 1;
    cfg.blockDimX = block;
    cfg.blockDimY = 1;
    cfg.blockDimZ = 1;
    cfg.sharedMemBytes = shared;
    cfg.hStream = static_cast<CUstream>(stream);
    CUlaunchAttribute attr{};
    if (pdl) {  // LaunchKernel(...).enable_pdl(true): programmatic stream serialization
        attr.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
        attr.value.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
    }
    CUresult r = cuLaunchKernelEx(&cfg, c->fn[k], params, nullptr);
    if (r != CUDA_SUCCESS) {
        set_info(info, len, std::string("launch ") + kSymbols[k] + ": " + cu_error(r));
        return 1;
    }
    return 0;
}

size_t torch_alignment(const void* p) {  // at::cuda::blas _getAlignment: largest power of two <= 256
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    size_t align = 256;
    while (align > 1 && a % align) align /= 2;
    return align;
}

}  // namespace

extern "C" {

int mxh3_sgl_open(int device, const void* const* images, int n_images, void** out_ctx, char* info, int len) {
    if (n_images != kKernelCount) {
        set_info(info, len, "mxh3_sgl_open: expected " + std::to_string(kKernelCount) + " kernel images");
        return 1;
    }
    Ctx* c = new Ctx();
    auto fail = [&](const std::string& what) {
        set_info(info, len, "mxh3_sgl_open: " + what);
        for (CUmodule m : c->module)
            if (m) cuModuleUnload(m);
        if (c->blas) cublasDestroy(c->blas);
        if (c->lt) cublasLtDestroy(c->lt);
        if (c->blas_ws) cudaFree(c->blas_ws);
        if (c->lt_ws) cudaFree(c->lt_ws);
        delete c;
        return 1;
    };
    if (cudaSetDevice(device) != cudaSuccess || cudaFree(nullptr) != cudaSuccess) return fail("cudaSetDevice failed");
    CUresult r = cuCtxGetCurrent(&c->cu);
    if (r != CUDA_SUCCESS || !c->cu) return fail("no current CUDA context: " + cu_error(r));
    for (int k = 0; k < kKernelCount; ++k) {
        r = cuModuleLoadData(&c->module[k], images[k]);
        if (r != CUDA_SUCCESS) return fail(std::string("cuModuleLoadData ") + kSymbols[k] + ": " + cu_error(r));
        r = cuModuleGetFunction(&c->fn[k], c->module[k], kSymbols[k]);
        if (r != CUDA_SUCCESS) return fail(std::string("cuModuleGetFunction ") + kSymbols[k] + ": " + cu_error(r));
    }
    CUdevice dev;
    cuDeviceGet(&dev, device);
    cuDeviceGetAttribute(&c->sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
    int per_sm = 0;  // runtime::get_blocks_per_sm(kernel, 256) = cudaOccupancyMaxActiveBlocksPerMultiprocessor
    r = cuOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, c->fn[kQkNormRope], kJitThreads, 0);
    if (r != CUDA_SUCCESS || per_sm <= 0) return fail("occupancy query (qknorm_rope): " + cu_error(r));
    c->qk_blocks_per_sm = static_cast<unsigned>(per_sm);
    per_sm = 0;  // QKNormKernelWarp::launch: runtime::get_blocks_per_sm(fused_qknorm_half_warp, 128)
    r = cuOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, c->fn[kQkNorm], kQknWarpsPerBlock * 32, 0);
    if (r != CUDA_SUCCESS || per_sm <= 0) return fail("occupancy query (qknorm): " + cu_error(r));
    c->qkn_blocks_per_sm = static_cast<unsigned>(per_sm);
    if (cublasCreate(&c->blas) != CUBLAS_STATUS_SUCCESS) return fail("cublasCreate");
    if (cublasLtCreate(&c->lt) != CUBLAS_STATUS_SUCCESS) return fail("cublasLtCreate");
    if (cudaMalloc(&c->blas_ws, kCublasWorkspace) != cudaSuccess) return fail("cudaMalloc cuBLAS workspace");
    if (cudaMalloc(&c->lt_ws, kCublasLtWorkspace) != cudaSuccess) return fail("cudaMalloc cuBLASLt workspace");
    *out_ctx = c;
    return 0;
}

void mxh3_sgl_close(void* ctx) {
    Ctx* c = static_cast<Ctx*>(ctx);
    if (!c) return;
    for (CUmodule m : c->module)
        if (m) cuModuleUnload(m);
    if (c->blas) cublasDestroy(c->blas);
    if (c->lt) cublasLtDestroy(c->lt);
    if (c->blas_ws) cudaFree(c->blas_ws);
    if (c->lt_ws) cudaFree(c->lt_ws);
    delete c;
}

int mxh3_sgl_launch_info(void* ctx, int* sm_count, int* qk_blocks_per_sm) {
    Ctx* c = static_cast<Ctx*>(ctx);
    *sm_count = c->sm_count;
    *qk_blocks_per_sm = static_cast<int>(c->qk_blocks_per_sm);
    return 0;
}

// y[r,:] = rmsnorm(x[r,:]) * w * (1 + scale[idx[r],:]) + shift[idx[r],:]; rows x 5376, contiguous rows.
int mxh3_sgl_rmsnorm_indexed_scale_shift(void* ctx, void* stream, void* y, const void* x, const void* w,
                                         const void* scale, const void* shift, const int64_t* idx, int64_t rows,
                                         int64_t dim, int64_t mod_row_stride, char* info, int len) {
    Ctx* c = static_cast<Ctx*>(ctx);
    if (dim != kRmsNormDim) {
        set_info(info, len, "rmsnorm: vendored cubin is specialized for DIM=5376, got " + std::to_string(dim));
        return 1;
    }
    if (!(aligned16(y) && aligned16(x) && aligned16(w) && aligned16(scale) && aligned16(shift) && aligned16(idx)) ||
        !div16(mod_row_stride) || !fits_i32(mod_row_stride) || !fits_i32(rows)) {
        set_info(info, len, "rmsnorm: arguments outside the vendored specialization (16-byte pointers, 16-divisible stride)");
        return 1;
    }
    if (rows == 0) return 0;
    int32_t stride = static_cast<int32_t>(mod_row_stride);
    void* gscratch = nullptr;
    void* pscratch = nullptr;
    void* params[] = {&y, const_cast<void**>(&x), const_cast<void**>(&w), const_cast<void**>(&scale),
                      const_cast<void**>(&shift), const_cast<int64_t**>(&idx), &stride, &gscratch, &pscratch};
    return launch(c, kRmsNorm, static_cast<unsigned>(rows), 1, kRmsNormThreads, kRmsNormShared, params, false, stream,
                  info, len);
}

// out = x + round_bf16(gate[idx[r]] * other) (out may alias x: the in-place form SGLang uses).
int mxh3_sgl_indexed_gate_bf16(void* ctx, void* stream, void* out, const void* x, const void* gate,
                               const void* other, const int64_t* idx, int64_t rows, int64_t hidden,
                               int64_t stride_out, int64_t stride_x, int64_t stride_gate, int64_t stride_other,
                               char* info, int len) {
    Ctx* c = static_cast<Ctx*>(ctx);
    const int64_t ints[] = {hidden, stride_out, stride_x, stride_gate, stride_other};
    bool ok = aligned16(out) && aligned16(x) && aligned16(gate) && aligned16(other) && aligned16(idx) && fits_i32(rows);
    for (int64_t v : ints) ok = ok && div16(v) && fits_i32(v);
    if (!ok) {
        set_info(info, len, "indexed_gate: arguments outside the vendored specialization (16-byte pointers, 16-divisible ints)");
        return 1;
    }
    if (rows == 0) return 0;
    int32_t a[5];
    for (int i = 0; i < 5; ++i) a[i] = static_cast<int32_t>(ints[i]);
    void* gscratch = nullptr;
    void* pscratch = nullptr;
    void* params[] = {&out, const_cast<void**>(&x), const_cast<void**>(&gate), const_cast<void**>(&other),
                      const_cast<int64_t**>(&idx), &a[0], &a[1], &a[2], &a[3], &a[4], &gscratch, &pscratch};
    const unsigned tiles = static_cast<unsigned>((hidden + kGateBlockN - 1) / kGateBlockN);
    return launch(c, kGate, static_cast<unsigned>(rows), tiles, kGateThreads, 0, params, false, stream, info, len);
}

// out = x * (1 + scale[idx[r]]) + shift[idx[r]], per row (the final layer's modulation; SGLang calls it
// in place, out == x). Same launch shape as the gate kernel: grid (rows, cdiv(hidden, 2048)), 4 warps.
int mxh3_sgl_indexed_scale_shift_bf16(void* ctx, void* stream, void* out, const void* x, const void* shift,
                                      const void* scale, const int64_t* idx, int64_t rows, int64_t hidden,
                                      int64_t stride_x, int64_t stride_shift, int64_t stride_scale, char* info,
                                      int len) {
    Ctx* c = static_cast<Ctx*>(ctx);
    const int64_t ints[] = {hidden, stride_x, stride_shift, stride_scale};
    bool ok = aligned16(out) && aligned16(x) && aligned16(shift) && aligned16(scale) && aligned16(idx) && fits_i32(rows);
    for (int64_t v : ints) ok = ok && div16(v) && fits_i32(v);
    if (!ok) {
        set_info(info, len, "indexed_scale_shift: arguments outside the vendored specialization (16-byte pointers, 16-divisible ints)");
        return 1;
    }
    if (rows == 0) return 0;
    int32_t a[4];
    for (int i = 0; i < 4; ++i) a[i] = static_cast<int32_t>(ints[i]);
    void* gscratch = nullptr;
    void* pscratch = nullptr;
    void* params[] = {&out, const_cast<void**>(&x), const_cast<void**>(&shift), const_cast<void**>(&scale),
                      const_cast<int64_t**>(&idx), &a[0], &a[1], &a[2], &a[3], &gscratch, &pscratch};
    const unsigned tiles = static_cast<unsigned>((hidden + kGateBlockN - 1) / kGateBlockN);
    return launch(c, kScaleShift, static_cast<unsigned>(rows), tiles, kGateThreads, 0, params, false, stream, info,
                  len);
}

// out[dst, row, lh, 0:3*hs] = (q|k|v)[row, dst*local_heads + lh, :]  (Ulysses destination-major pack).
int mxh3_sgl_pack_qkv(void* ctx, void* stream, void* out, const void* q, const void* k, const void* v,
                      int64_t rows, int64_t heads, int64_t head_size, int64_t world, int64_t stride_q_row,
                      int64_t stride_q_head, int64_t stride_k_row, int64_t stride_k_head, int64_t stride_v_row,
                      int64_t stride_v_head, char* info, int len) {
    Ctx* c = static_cast<Ctx*>(ctx);
    if (world <= 0 || heads % world) {
        set_info(info, len, "pack_qkv: heads must divide by world");
        return 1;
    }
    const int64_t local_heads = heads / world;
    const int64_t total = rows * heads * head_size;
    // IDX64 = max_offset > INT32_MAX (ulysses_qkv_triton.py:115-121); the vendored cubin is IDX64=False.
    const int64_t out_numel = world * rows * local_heads * 3 * head_size;
    int64_t max_in = 0;
    const int64_t rs[] = {stride_q_row, stride_k_row, stride_v_row}, hs[] = {stride_q_head, stride_k_head, stride_v_head};
    for (int i = 0; i < 3; ++i) max_in = std::max(max_in, (rows - 1) * rs[i] + (heads - 1) * hs[i] + head_size);
    const int64_t divisible[] = {total, head_size, stride_q_row, stride_q_head, stride_k_row, stride_k_head,
                                 stride_v_row, stride_v_head};
    bool ok = aligned16(out) && aligned16(q) && aligned16(k) && aligned16(v) && std::max(out_numel, max_in) <= INT32_MAX &&
              fits_i32(rows) && fits_i32(local_heads) && !div16(local_heads);
    for (int64_t d : divisible) ok = ok && div16(d) && fits_i32(d);
    // rows is do_not_specialize; local_heads is not 16-divisible in the vendored specialization (7):
    // a 16-divisible value would select a different Triton specialization.
    if (!ok) {
        set_info(info, len, "pack_qkv: arguments outside the vendored specialization");
        return 1;
    }
    if (total == 0) return 0;
    int32_t a[] = {static_cast<int32_t>(total), static_cast<int32_t>(rows), static_cast<int32_t>(local_heads),
                   static_cast<int32_t>(head_size), static_cast<int32_t>(stride_q_row),
                   static_cast<int32_t>(stride_q_head), static_cast<int32_t>(stride_k_row),
                   static_cast<int32_t>(stride_k_head), static_cast<int32_t>(stride_v_row),
                   static_cast<int32_t>(stride_v_head)};
    void* gscratch = nullptr;
    void* pscratch = nullptr;
    void* params[] = {&out, const_cast<void**>(&q), const_cast<void**>(&k), const_cast<void**>(&v),
                      &a[0], &a[1], &a[2], &a[3], &a[4], &a[5], &a[6], &a[7], &a[8], &a[9], &gscratch, &pscratch};
    const unsigned grid = static_cast<unsigned>((total + kPackBlock - 1) / kPackBlock);
    return launch(c, kPack, grid, 1, kPackThreads, 0, params, false, stream, info, len);
}

// In place on q/k (head_dim 128, NeoX RoPE over the first 96 dims, int64 positions, bf16 cache).
int mxh3_sgl_qknorm_rope(void* ctx, void* stream, void* q, void* k, const void* q_weight, const void* k_weight,
                         const void* cos_sin_cache, const int64_t* positions, int64_t num_tokens, int64_t num_qo_heads,
                         int64_t num_kv_heads, int64_t q_stride, int64_t k_stride, int64_t head_stride, float eps,
                         char* info, int len) {
    Ctx* c = static_cast<Ctx*>(ctx);
    if (num_tokens == 0 || (num_qo_heads == 0 && num_kv_heads == 0)) return 0;
    QKNormRopeParams p{};
    p.q_ptr = q;
    p.k_ptr = static_cast<char*>(k) - num_qo_heads * head_stride * 2;  // pointer::offset(k, -k_offset), bytes
    p.q_weight_ptr = q_weight;
    p.k_weight_ptr = k_weight;
    p.cos_sin_cache_ptr = cos_sin_cache;
    p.positions = positions;
    p.q_stride_bytes = q_stride * 2;
    p.k_stride_bytes = k_stride * 2;
    p.head_stride_bytes = head_stride * 2;
    p.num_qo_heads = static_cast<uint32_t>(num_qo_heads);
    p.num_kv_heads = static_cast<uint32_t>(num_kv_heads);
    p.num_tokens = static_cast<uint32_t>(num_tokens);
    p.eps = eps;
    const uint64_t num_rows = static_cast<uint64_t>(num_qo_heads + num_kv_heads) * static_cast<uint64_t>(num_tokens);
    const uint64_t num_works = (num_rows + 1) / 2;  // kHalfWarp
    const uint64_t needed = (num_works + kQkWarpsPerBlock - 1) / kQkWarpsPerBlock;
    const uint64_t max_blocks = static_cast<uint64_t>(c->qk_blocks_per_sm) * static_cast<uint64_t>(c->sm_count);
    const unsigned grid = static_cast<unsigned>(std::min(max_blocks, needed));
    void* params[] = {&p};
    return launch(c, kQkNormRope, grid, 1, kJitThreads, 0, params, true, stream, info, len);
}

// In place: per-head RMSNorm of q and k rows (head_dim 128), QKNormKernelWarp<128, true, bf16>::run. Only the
// half-warp path is vendored: it is the one SGLang takes when all operands and strides are 16-byte aligned.
int mxh3_sgl_qknorm(void* ctx, void* stream, void* q, void* k, const void* q_weight, const void* k_weight,
                    int64_t num_tokens, int64_t num_qo_heads, int64_t num_kv_heads, int64_t q_stride, int64_t k_stride,
                    float eps, char* info, int len) {
    Ctx* c = static_cast<Ctx*>(ctx);
    constexpr int64_t kHeadDim = 128;
    const uintptr_t bits = reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) |
                           reinterpret_cast<uintptr_t>(q_weight) | reinterpret_cast<uintptr_t>(k_weight) |
                           static_cast<uintptr_t>(2 * (q_stride | k_stride));
    if (bits % 16 != 0) {
        set_info(info, len, "qknorm: operands not 16-byte aligned (SGLang would take fused_qknorm_warp, not vendored)");
        return 1;
    }
    QKNormParams p{};
    p.q = q;
    p.k = static_cast<char*>(k) - 2 * num_qo_heads * kHeadDim;  // pointer::offset(k, -2 * num_qo_heads * kHeadDim)
    p.q_stride = q_stride;
    p.k_stride = k_stride;
    p.num_qo_heads = static_cast<uint32_t>(num_qo_heads);
    p.num_kv_heads = static_cast<uint32_t>(num_kv_heads);
    p.eps = eps;
    p.q_weight = q_weight;
    p.k_weight = k_weight;
    p.num_tokens = static_cast<uint32_t>(num_tokens);
    const uint32_t num_rows = static_cast<uint32_t>((num_qo_heads + num_kv_heads) * num_tokens);
    const uint32_t num_works = (num_rows + 1) / 2;  // div_ceil(num_rows, 2u)
    const uint32_t needed = (num_works + kQknWarpsPerBlock - 1) / kQknWarpsPerBlock;
    const uint32_t grid = std::min(static_cast<uint32_t>(c->sm_count) * c->qkn_blocks_per_sm, needed);
    if (grid == 0) return 0;
    void* params[] = {&p};
    return launch(c, kQkNorm, grid, 1, kQknWarpsPerBlock * 32, 0, params, true, stream, info, len);
}

// out[b, s, w, h, :] = x[w, s, b, h, :] (vectorized path: head_dim % 8 == 0, 16-byte pointers).
int mxh3_sgl_usp_merge_heads(void* ctx, void* stream, void* out, const void* x, int64_t world, int64_t seq,
                             int64_t batch, int64_t local_heads, int64_t head_dim, char* info, int len) {
    Ctx* c = static_cast<Ctx*>(ctx);
    const int64_t numel = world * seq * batch * local_heads * head_dim;
    if (numel == 0) return 0;
    if (out == x || head_dim % kMergeVec || !aligned16(out) || !aligned16(x)) {
        // SGLang would take usp_merge_heads_scalar_kernel here; it is not vendored (not on the H3 path).
        set_info(info, len, "usp_merge_heads: only the vectorized path is vendored (head_dim % 8, 16-byte, no alias)");
        return 1;
    }
    int64_t work = numel / kMergeVec, head_vectors = head_dim / kMergeVec;
    const unsigned grid = static_cast<unsigned>(std::min<int64_t>((work + kJitThreads - 1) / kJitThreads, kMergeMaxGrid));
    void* params[] = {&out, const_cast<void**>(&x), &work, &head_vectors, &local_heads, &batch, &seq, &world};
    return launch(c, kMergeHeads, grid, 1, kJitThreads, 0, params, false, stream, info, len);
}

// In place: x[:, :H] = round(round(silu(x[:, :H])) * x[:, H:2H]) (run_activation_with_rounding_input_inplace).
int mxh3_sgl_silu_and_mul_inplace(void* ctx, void* stream, void* x, int64_t num_tokens, int64_t hidden, char* info,
                                  int len) {
    Ctx* c = static_cast<Ctx*>(ctx);
    if (num_tokens == 0) return 0;
    if (hidden % kActVec) {
        set_info(info, len, "silu_and_mul: hidden size must be divisible by the vector size (16)");
        return 1;
    }
    const uint64_t items = static_cast<uint64_t>(num_tokens) * static_cast<uint64_t>(hidden / kActVec);
    if (items > UINT32_MAX) {
        set_info(info, len, "silu_and_mul: too many items for 32-bit indexing");
        return 1;
    }
    ActivationParams p{};
    p.input = x;
    p.out = nullptr;  // kReuseInput
    p.hidden_dim = static_cast<uint32_t>(hidden);
    p.num_tokens = static_cast<uint32_t>(num_tokens);
    p.expert_ids = nullptr;
    p.expert_step = 1;  // run_activation_with_rounding_input_inplace passes expert_step=1
    p.clamp_limit = 0.0f;
    void* params[] = {&p};
    const unsigned grid = static_cast<unsigned>((items + kJitThreads - 1) / kJitThreads);
    return launch(c, kSiluMul, grid, 1, kJitThreads, 0, params, true, stream, info, len);
}

// out[M, N] = x[M, K] @ W[N, K]^T, bf16, no bias: torch's cublasGemmEx call (column-major TN).
int mxh3_sgl_linear(void* ctx, void* stream, void* out, const void* x, const void* w, int64_t m, int64_t n, int64_t k,
                    int64_t ldx, char* info, int len) {
    Ctx* c = static_cast<Ctx*>(ctx);
    if (!fits_i32(m) || !fits_i32(n) || !fits_i32(k) || !fits_i32(ldx)) {
        set_info(info, len, "linear: dimension does not fit int");
        return 1;
    }
    cublasStatus_t s = cublasSetStream(c->blas, static_cast<cudaStream_t>(stream));
    if (s == CUBLAS_STATUS_SUCCESS) s = cublasSetWorkspace(c->blas, c->blas_ws, kCublasWorkspace);
    if (s == CUBLAS_STATUS_SUCCESS) s = cublasSetMathMode(c->blas, CUBLAS_DEFAULT_MATH);  // reduced-precision reduction allowed
    const float alpha = 1.0f, beta = 0.0f;
    if (s == CUBLAS_STATUS_SUCCESS)
        s = cublasGemmEx(c->blas, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(n), static_cast<int>(m), static_cast<int>(k),
                         &alpha, w, CUDA_R_16BF, static_cast<int>(k), x, CUDA_R_16BF, static_cast<int>(ldx), &beta, out,
                         CUDA_R_16BF, static_cast<int>(n), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (s != CUBLAS_STATUS_SUCCESS) {
        set_info(info, len, std::string("linear: cuBLAS ") + cublasGetStatusString(s));
        return 1;
    }
    return 0;
}

// out[M, N] = x[M, K] @ W[N, K]^T + bias[N], bf16: torch's cuBLASLt gemm_and_bias (epilogue BIAS).
// `cfg`, when not null, receives the executed algo's [ID, TILE_ID, STAGES_ID, CUSTOM_OPTION, CLUSTER_SHAPE_ID]
// (cublasLtMatmulAlgoConfigGetAttribute), so a gate can pin it to the cuBLASLt log of SGLang's run.
static int linear_bias_impl(cudaDataType_t dt, void* ctx, void* stream, void* out, const void* x, const void* w,
                            const void* bias, int64_t m, int64_t n, int64_t k, int64_t ldx, int64_t* cfg, char* info,
                            int len) {
    Ctx* c = static_cast<Ctx*>(ctx);
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    std::string err;
    auto check = [&](cublasStatus_t s, const char* what) {
        if (s != CUBLAS_STATUS_SUCCESS && err.empty()) err = std::string(what) + ": " + cublasGetStatusString(s);
        return s == CUBLAS_STATUS_SUCCESS;
    };
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    const cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
    const uint64_t ws = kCublasLtWorkspace;
    const uint32_t align_a = static_cast<uint32_t>(torch_alignment(w)), align_b = static_cast<uint32_t>(torch_alignment(x)),
                   align_c = static_cast<uint32_t>(torch_alignment(out));
    cublasLtMatmulHeuristicResult_t heur{};
    int found = 0;
    bool ok = check(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "MatmulDescCreate") &&
              check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), "TRANSA") &&
              check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), "TRANSB") &&
              check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)), "EPILOGUE") &&
              check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)), "BIAS") &&
              check(cublasLtMatrixLayoutCreate(&la, dt, k, n, k), "layout A") &&
              check(cublasLtMatrixLayoutCreate(&lb, dt, k, m, ldx), "layout B") &&
              check(cublasLtMatrixLayoutCreate(&lc, dt, n, m, n), "layout C") &&
              check(cublasLtMatmulPreferenceCreate(&pref), "PreferenceCreate") &&
              check(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)), "WS") &&
              check(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &align_a, 4), "ALIGN_A") &&
              check(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &align_b, 4), "ALIGN_B") &&
              check(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &align_c, 4), "ALIGN_C") &&
              check(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &align_c, 4), "ALIGN_D") &&
              check(cublasLtMatmulAlgoGetHeuristic(c->lt, desc, la, lb, lc, lc, pref, 1, &heur, &found), "Heuristic");
    if (ok && found == 0) err = "Heuristic: no algorithm";
    if (ok && found && cfg) {
        const cublasLtMatmulAlgoConfigAttributes_t attrs[5] = {
            CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_STAGES_ID,
            CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID};
        // Sizes per cublasLt.h: ID int32, TILE / CUSTOM_OPTION / STAGES uint32, CLUSTER_SHAPE uint16 (the
        // call wants the exact size).
        const size_t sizes[5] = {4, 4, 4, 4, 2};
        for (int i = 0; i < 5 && ok; ++i) {
            uint32_t v = 0;  // little-endian: a 2-byte attribute lands in the low half of the zeroed word
            size_t written = 0;
            ok = check(cublasLtMatmulAlgoConfigGetAttribute(&heur.algo, attrs[i], &v, sizes[i], &written),
                       "AlgoConfigGetAttribute");
            cfg[i] = i == 0 ? static_cast<int64_t>(static_cast<int32_t>(v)) : static_cast<int64_t>(v);
        }
    }
    const float alpha = 1.0f, beta = 0.0f;
    if (ok && found)
        check(cublasLtMatmul(c->lt, desc, &alpha, w, la, x, lb, &beta, out, lc, out, lc, &heur.algo, c->lt_ws, ws,
                             static_cast<cudaStream_t>(stream)),
              "Matmul");
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (desc) cublasLtMatmulDescDestroy(desc);
    if (!err.empty()) {
        set_info(info, len, "linear_bias: " + err);
        return 1;
    }
    return 0;
}

// out[m, n] = x[m, k] @ w[n, k]^T + bias[n], bf16: torch addmm -> cuBLASLt gemm_and_bias.
int mxh3_sgl_linear_bias(void* ctx, void* stream, void* out, const void* x, const void* w, const void* bias,
                         int64_t m, int64_t n, int64_t k, int64_t ldx, char* info, int len) {
    return linear_bias_impl(CUDA_R_16BF, ctx, stream, out, x, w, bias, m, n, k, ldx, nullptr, info, len);
}

// The fp32 form of the same call (S3: patch embeds, video_out / audio_out, the time embedder). torch's
// gemm_and_bias<float> with allow_tf32=False: COMPUTE_32F, R_32F everywhere (S1a cuBLASLt log).
int mxh3_sgl_linear_bias_f32(void* ctx, void* stream, void* out, const void* x, const void* w, const void* bias,
                             int64_t m, int64_t n, int64_t k, int64_t ldx, char* info, int len) {
    return linear_bias_impl(CUDA_R_32F, ctx, stream, out, x, w, bias, m, n, k, ldx, nullptr, info, len);
}

// R1 S3b video-VAE ViT: the same torch gemm_and_bias call in fp16 (to_qkv / to_out / w1 / w2 under fp16
// autocast) or fp32 (proj_out, autocast off). dtype 1 = fp16, 0 = fp32; `cfg` as in linear_bias_impl.
int mxh3_sgl_linear_bias_cfg(void* ctx, void* stream, int dtype, void* out, const void* x, const void* w,
                             const void* bias, int64_t m, int64_t n, int64_t k, int64_t ldx, int64_t* cfg, char* info,
                             int len) {
    if (dtype != 0 && dtype != 1) {
        set_info(info, len, "linear_bias_cfg: dtype must be 0 (fp32) or 1 (fp16)");
        return 1;
    }
    return linear_bias_impl(dtype == 1 ? CUDA_R_16F : CUDA_R_32F, ctx, stream, out, x, w, bias, m, n, k, ldx, cfg,
                            info, len);
}

// R3 G8a A2 audio-VAE encoder: torch's at::cuda::blas::gemm<float> -> gemm_internal_cublas<float>, i.e. one
// cublasSgemm (default BLAS backend cuBLAS; CUBLAS_DEFAULT_MATH with TF32 off, 32 MiB handle workspace), for the
// conv fallbacks' per-batch GEMM ('n', 'n', alpha 1, beta 1 onto the bias-initialized output: ConvolutionMM2d.cu,
// NaiveDilatedConvolution.cu). The caller applies cublasAdjustLdLevel3 first, as torch does before this call.
int mxh3_sgl_sgemm_f32(void* ctx, void* stream, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha,
                       const void* a, int64_t lda, const void* b, int64_t ldb, float beta, void* c_out, int64_t ldc,
                       char* info, int len) {
    Ctx* c = static_cast<Ctx*>(ctx);
    if (!fits_i32(m) || !fits_i32(n) || !fits_i32(k) || !fits_i32(lda) || !fits_i32(ldb) || !fits_i32(ldc)) {
        set_info(info, len, "sgemm: dimension does not fit int");
        return 1;
    }
    cublasStatus_t s = cublasSetStream(c->blas, static_cast<cudaStream_t>(stream));
    if (s == CUBLAS_STATUS_SUCCESS) s = cublasSetWorkspace(c->blas, c->blas_ws, kCublasWorkspace);
    if (s == CUBLAS_STATUS_SUCCESS) s = cublasSetMathMode(c->blas, CUBLAS_DEFAULT_MATH);
    if (s == CUBLAS_STATUS_SUCCESS)
        s = cublasSgemm(c->blas, trans_a ? CUBLAS_OP_T : CUBLAS_OP_N, trans_b ? CUBLAS_OP_T : CUBLAS_OP_N,
                        static_cast<int>(m), static_cast<int>(n), static_cast<int>(k), &alpha,
                        static_cast<const float*>(a), static_cast<int>(lda), static_cast<const float*>(b),
                        static_cast<int>(ldb), &beta, static_cast<float*>(c_out), static_cast<int>(ldc));
    if (s != CUBLAS_STATUS_SUCCESS) {
        set_info(info, len, std::string("sgemm: cuBLAS ") + cublasGetStatusString(s));
        return 1;
    }
    return 0;
}

// R1 S3b video-VAE x_embedder: torch's bmm on fp32 (the 3-D strided input does not fold into one mm),
// exactly the cublasSgemmStridedBatched call of SGLang's cuBLAS log (column-major, both operands
// transposed, CUBLAS_DEFAULT_MATH with TF32 off, 32 MiB handle workspace). C = op(A) op(B), alpha 1, beta 0.
int mxh3_sgl_sgemm_strided_batched(void* ctx, void* stream, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k,
                                   const void* a, int64_t lda, int64_t stride_a, const void* b, int64_t ldb,
                                   int64_t stride_b, void* c_out, int64_t ldc, int64_t stride_c, int64_t batch,
                                   char* info, int len) {
    Ctx* c = static_cast<Ctx*>(ctx);
    if (!fits_i32(m) || !fits_i32(n) || !fits_i32(k) || !fits_i32(lda) || !fits_i32(ldb) || !fits_i32(ldc) ||
        !fits_i32(batch)) {
        set_info(info, len, "sgemm_strided_batched: dimension does not fit int");
        return 1;
    }
    cublasStatus_t s = cublasSetStream(c->blas, static_cast<cudaStream_t>(stream));
    if (s == CUBLAS_STATUS_SUCCESS) s = cublasSetWorkspace(c->blas, c->blas_ws, kCublasWorkspace);
    if (s == CUBLAS_STATUS_SUCCESS) s = cublasSetMathMode(c->blas, CUBLAS_DEFAULT_MATH);
    const float alpha = 1.0f, beta = 0.0f;
    if (s == CUBLAS_STATUS_SUCCESS)
        s = cublasSgemmStridedBatched(c->blas, trans_a ? CUBLAS_OP_T : CUBLAS_OP_N, trans_b ? CUBLAS_OP_T : CUBLAS_OP_N,
                                      static_cast<int>(m), static_cast<int>(n), static_cast<int>(k), &alpha,
                                      static_cast<const float*>(a), static_cast<int>(lda), stride_a,
                                      static_cast<const float*>(b), static_cast<int>(ldb), stride_b, &beta,
                                      static_cast<float*>(c_out), static_cast<int>(ldc), stride_c,
                                      static_cast<int>(batch));
    if (s != CUBLAS_STATUS_SUCCESS) {
        set_info(info, len, std::string("sgemm_strided_batched: cuBLAS ") + cublasGetStatusString(s));
        return 1;
    }
    return 0;
}

}  // extern "C"
