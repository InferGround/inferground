// Host launchers for SGLang 0.5.23's MXFP8 linear path (R2 FP8 step 1: --quantization mxfp8, online
// weight quantization, dynamic activations). Off unless the caller opens it (IG_MXH3_MXFP8, default off).
//
// What SGLang runs (multimodal_gen/runtime/layers/quantization/mxfp8_online.py, models/dits/minimax_h3.py):
//   weights, at load      _mxfp8_quant_kernel (Triton)  quantization/mxfp8_swizzled_triton.py:108-135
//   activations           _mxfp8_quant_kernel when the linear gets a bf16 input (out_proj, refiner, AdaLN)
//                         _indexed_scale_shift_mxfp8_kernel (Triton) modulate + quant in front of qkv / fc1
//                           diffusion/modulate/indexed_scale_shift_mxfp8_triton.py:73-115
//                         _silu_mul_mxfp8_kernel (Triton) SiLU*mul + quant in front of fc2
//                           activation/swiglu_mxfp8_swizzled.py:97-146
//   GEMM                  torch.nn.functional.scaled_mm(BlockWise1x32, SWIZZLE_32_4_4) -> cuBLASLt
//                           (mxfp8_online.py:29-49); the descriptor here is the one torch builds, read off
//                           the cuBLASLt API log of SGLang's process (R2 mxfp8 refpack job)
// Every kernel is SGLang's own machine code: the cubins are byte-identical to SGLang's runtime builds
// (vendor/sglang-0.5.23/triton/AOT-REPORT-mxfp8.json, scripts/mxh3/r2/triton_aot_mxfp8.py). Triton
// specializes ints equal to 1 into constants and marks 16-divisible ints; each launcher computes that key
// exactly the way Triton does and uses the cubin compiled for it, and refuses arguments whose key SGLang
// never compiled (and so no vendored cubin exists for). Nothing in this TU computes. English-only code.

#include <cublasLt.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>

namespace {

void set_info(char* info, int len, const std::string& text) {
    if (info && len > 0) std::snprintf(info, static_cast<size_t>(len), "%s", text.c_str());
}

std::string cu_error(CUresult r) {
    const char* name = nullptr;
    const char* text = nullptr;
    cuGetErrorName(r, &name);
    cuGetErrorString(r, &text);
    return std::string(name ? name : "CUDA_ERROR_?") + ": " + (text ? text : "");
}

// Triton's integer specialization of one argument.
enum Spec : int { kAny = 0, kDiv16 = 1, kOne = 2 };
Spec spec_of(int64_t v) { return v == 1 ? kOne : (v % 16 == 0 ? kDiv16 : kAny); }

enum Family { kQuant = 0, kScaleShift, kSiluMul };

// One vendored cubin: its family, the cache entry it reproduces, its int-argument key (in kernel argument
// order), its constexprs that matter for the launch, and the launch constants from its compile metadata.
struct Variant {
    Family family;
    const char* entry;     // Triton cache entry (first 10 chars), the file stem suffix
    Spec key[7];           // int arguments in order; unused trailing slots kAny
    int n_ints;
    int store_bf16;        // scale_shift only
    int block_r;           // quant / silu_mul
    unsigned warps;
    unsigned shared;
};

// Order = the image order mxh3_mx_open takes (src/sgl_mxfp8.rs IMAGES).
//   quant ints:       rows, k, n_groups, n_col_blocks, stride_x
//   scale_shift ints: hidden_size, n_groups, n_col_blocks, stride_x_row, stride_shift_row, stride_scale_row,
//                     stride_indices
//   silu_mul ints:    rows, hidden, n_groups, n_col_blocks, stride_row, dg_rows
const Variant kVariants[] = {
    {kQuant, "F7J33T6Z2V", {kDiv16, kDiv16, kDiv16, kAny, kDiv16}, 5, 0, 32, 4, 256},
    {kQuant, "MONNTZOTUN", {kAny, kDiv16, kAny, kAny, kDiv16}, 5, 0, 32, 4, 256},
    {kQuant, "O6ZBUVWYDE", {kDiv16, kDiv16, kAny, kAny, kDiv16}, 5, 0, 32, 4, 256},
    {kQuant, "ONPTVB5EAJ", {kDiv16, kDiv16, kDiv16, kDiv16, kDiv16}, 5, 0, 32, 4, 256},
    {kQuant, "PCJS66ETRD", {kAny, kDiv16, kDiv16, kAny, kDiv16}, 5, 0, 32, 4, 256},
    {kQuant, "ZDIE6ZMJA2", {kOne, kDiv16, kAny, kAny, kDiv16}, 5, 0, 32, 4, 256},
    {kScaleShift, "JIDMAEEPXF", {kDiv16, kAny, kAny, kDiv16, kDiv16, kDiv16, kOne}, 7, 1, 0, 8, 8192},
    {kScaleShift, "O7MM5NWWS7", {kDiv16, kAny, kAny, kDiv16, kDiv16, kDiv16, kOne}, 7, 0, 0, 8, 256},
    {kSiluMul, "GEJEIGIUEA", {kAny, kDiv16, kDiv16, kDiv16, kDiv16, kDiv16}, 6, 0, 4, 4, 32},
    {kSiluMul, "HWWA5REFBT", {kDiv16, kDiv16, kDiv16, kDiv16, kDiv16, kDiv16}, 6, 0, 16, 4, 128},
    // R2 FP8 wrap-up: refiner row counts other than the two-token open prompt (a multiple of 16; one token).
    // EX7667UHJZ is in SGLang's runtime cache (byte-identical rebuild); the X* two were compiled from the same
    // source with the same compiler for keys SGLang never compiled here (PROVENANCE.md).
    {kSiluMul, "EX7667UHJZ", {kDiv16, kDiv16, kDiv16, kDiv16, kDiv16, kDiv16}, 6, 0, 4, 4, 32},
    {kQuant, "X0AC786052", {kOne, kDiv16, kDiv16, kAny, kDiv16}, 5, 0, 32, 4, 256},
    {kSiluMul, "XCFAC6FC51", {kOne, kDiv16, kDiv16, kDiv16, kDiv16, kDiv16}, 6, 0, 4, 4, 32},
    // R3-1 varlen (J4): DiT block rows that are not a multiple of 16 (BLOCK_R 16), same source / compiler.
    {kSiluMul, "X2E414A8B8", {kAny, kDiv16, kDiv16, kDiv16, kDiv16, kDiv16}, 6, 0, 16, 4, 128},
};
constexpr int kVariantCount = sizeof(kVariants) / sizeof(kVariants[0]);
const char* const kFamilySymbol[] = {"_mxfp8_quant_kernel", "_indexed_scale_shift_mxfp8_kernel",
                                     "_silu_mul_mxfp8_kernel"};

constexpr int kQuantBlockR = 32, kQuantG = 8;  // mxfp8_quantize_swizzled: block_r, g = 32, 8
constexpr int kSiluG = 8;                      // _swiglu_mxfp8: g = 8
constexpr int kScaleShiftBlockN = 8192;        // next_power_of_2(hidden) of both vendored specializations

struct Ctx {
    CUmodule module[kVariantCount] = {};
    CUfunction fn[kVariantCount] = {};
    cublasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 0;
};

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }
bool fits_i32(int64_t v) { return v >= 0 && v <= INT32_MAX; }
int64_t cdiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

// The vendored variant of `family` whose key equals `ints`' Triton key (plus the constexprs), or -1.
int pick(Family family, const int64_t* ints, int n, int store_bf16, int block_r) {
    for (int v = 0; v < kVariantCount; ++v) {
        const Variant& x = kVariants[v];
        if (x.family != family || x.n_ints != n) continue;
        if (family == kScaleShift && x.store_bf16 != store_bf16) continue;
        if (family == kSiluMul && x.block_r != block_r) continue;
        bool same = true;
        for (int i = 0; i < n && same; ++i) same = spec_of(ints[i]) == x.key[i];
        if (same) return v;
    }
    return -1;
}

std::string key_text(const int64_t* ints, int n) {
    std::string s;
    for (int i = 0; i < n; ++i) {
        const Spec k = spec_of(ints[i]);
        s += (i ? "," : "") + std::to_string(ints[i]) + (k == kOne ? "(=1)" : k == kDiv16 ? "(div16)" : "");
    }
    return s;
}

// Kernel parameters: the non-constant int arguments in order, then Triton 3.8's global / profile scratch.
int launch(Ctx* c, int v, void** ptrs, int n_ptrs, const int64_t* ints, int n_ints, unsigned gx, unsigned gy,
           void* stream, char* info, int len) {
    const Variant& x = kVariants[v];
    void* params[16];
    int32_t vals[8];
    int p = 0;
    for (int i = 0; i < n_ptrs; ++i) params[p++] = &ptrs[i];
    int nv = 0;
    for (int i = 0; i < n_ints; ++i) {
        if (x.key[i] == kOne) continue;  // folded into the cubin
        vals[nv] = static_cast<int32_t>(ints[i]);
        params[p++] = &vals[nv++];
    }
    void* gscratch = nullptr;
    void* pscratch = nullptr;
    params[p++] = &gscratch;
    params[p++] = &pscratch;
    CUlaunchConfig cfg{};
    cfg.gridDimX = gx;
    cfg.gridDimY = gy;
    cfg.gridDimZ = 1;
    cfg.blockDimX = x.warps * 32;
    cfg.blockDimY = 1;
    cfg.blockDimZ = 1;
    cfg.sharedMemBytes = x.shared;
    cfg.hStream = static_cast<CUstream>(stream);
    CUresult r = cuLaunchKernelEx(&cfg, c->fn[v], params, nullptr);
    if (r != CUDA_SUCCESS) {
        set_info(info, len, std::string("launch ") + kFamilySymbol[x.family] + "." + x.entry + ": " + cu_error(r));
        return 1;
    }
    return 0;
}

int64_t scale_bytes(int64_t rows, int64_t k) {  // mxfp8_swizzled_triton._scale_numel
    return cdiv(rows, 128) * 128 * (cdiv(k / 32, 4) * 4);
}

}  // namespace

extern "C" {

int mxh3_mx_open(int device, const void* const* images, int n_images, int64_t lt_workspace_bytes, void** out_ctx,
                 char* info, int len) {
    if (n_images != kVariantCount) {
        set_info(info, len, "mxh3_mx_open: expected " + std::to_string(kVariantCount) + " kernel images");
        return 1;
    }
    Ctx* c = new Ctx();
    auto fail = [&](const std::string& what) {
        set_info(info, len, "mxh3_mx_open: " + what);
        for (CUmodule m : c->module)
            if (m) cuModuleUnload(m);
        if (c->lt) cublasLtDestroy(c->lt);
        if (c->lt_ws) cudaFree(c->lt_ws);
        delete c;
        return 1;
    };
    if (cudaSetDevice(device) != cudaSuccess || cudaFree(nullptr) != cudaSuccess) return fail("cudaSetDevice failed");
    for (int v = 0; v < kVariantCount; ++v) {
        CUresult r = cuModuleLoadData(&c->module[v], images[v]);
        if (r != CUDA_SUCCESS) return fail(std::string("cuModuleLoadData ") + kVariants[v].entry + ": " + cu_error(r));
        r = cuModuleGetFunction(&c->fn[v], c->module[v], kFamilySymbol[kVariants[v].family]);
        if (r != CUDA_SUCCESS) return fail(std::string("cuModuleGetFunction ") + kVariants[v].entry + ": " + cu_error(r));
    }
    if (cublasLtCreate(&c->lt) != CUBLAS_STATUS_SUCCESS) return fail("cublasLtCreate");
    c->lt_ws_bytes = static_cast<size_t>(lt_workspace_bytes);
    if (c->lt_ws_bytes && cudaMalloc(&c->lt_ws, c->lt_ws_bytes) != cudaSuccess) return fail("cudaMalloc workspace");
    *out_ctx = c;
    return 0;
}

void mxh3_mx_close(void* ctx) {
    Ctx* c = static_cast<Ctx*>(ctx);
    if (!c) return;
    for (CUmodule m : c->module)
        if (m) cuModuleUnload(m);
    if (c->lt) cublasLtDestroy(c->lt);
    if (c->lt_ws) cudaFree(c->lt_ws);
    delete c;
}

// Bytes of the swizzled E8M0 scale buffer for a [rows, k] operand (rows padded to 128, scale columns to 4).
int64_t mxh3_mx_scale_bytes(int64_t rows, int64_t k) { return scale_bytes(rows, k); }

// mxfp8_quantize_swizzled: x [rows, k] bf16 (row stride stride_x) -> q [rows, k] e4m3 (contiguous) and the
// swizzled scales. SGLang allocates the scales with torch.zeros (padding zero); the kernel writes only
// valid positions, so a scale buffer zeroed once and reused for the same shape holds the same bytes.
int mxh3_mx_quant(void* ctx, void* stream, const void* x, void* q, void* s, int64_t rows, int64_t k,
                  int64_t stride_x, char* info, int len) {
    Ctx* c = static_cast<Ctx*>(ctx);
    if (k % 32 || rows < 0) {
        set_info(info, len, "mx_quant: k must be a multiple of 32");
        return 1;
    }
    if (rows == 0) return 0;
    const int64_t n_groups = k / 32, n_col_blocks = cdiv(n_groups, 4);
    const int64_t ints[] = {rows, k, n_groups, n_col_blocks, stride_x};
    bool ok = aligned16(x) && aligned16(q) && aligned16(s);
    for (int64_t v : ints) ok = ok && fits_i32(v);
    const int v = ok ? pick(kQuant, ints, 5, 0, kQuantBlockR) : -1;
    if (v < 0) {
        set_info(info, len, "mx_quant: no vendored specialization for (rows,k,n_groups,n_col_blocks,stride_x) = " +
                                key_text(ints, 5) + (ok ? "" : " / unaligned pointer"));
        return 1;
    }
    void* ptrs[] = {const_cast<void*>(x), q, s};
    return launch(c, v, ptrs, 3, ints, 5, static_cast<unsigned>(cdiv(rows, kQuantBlockR)),
                  static_cast<unsigned>(cdiv(n_groups, kQuantG)), stream, info, len);
}

// indexed_scale_shift_mxfp8_(x, shift, scale, indices, keep_bf16): x [rows, hidden] bf16 ->
// q e4m3 + swizzled scales of x * (1 + scale[idx]) + shift[idx]; with keep_bf16 the bf16 result is also
// written into x (in place). Grid (rows,), 8 warps. SGLang zero-allocates the scales (_alloc default).
int mxh3_mx_scale_shift(void* ctx, void* stream, void* x, void* q, void* s, const void* shift, const void* scale,
                        const int64_t* idx, int64_t rows, int64_t hidden, int64_t stride_x, int64_t stride_shift,
                        int64_t stride_scale, int64_t stride_idx, int keep_bf16, char* info, int len) {
    Ctx* c = static_cast<Ctx*>(ctx);
    if (hidden % 32 || rows < 0 || hidden > kScaleShiftBlockN || hidden * 2 <= kScaleShiftBlockN) {
        set_info(info, len, "mx_scale_shift: hidden must be a multiple of 32 with next_power_of_2(hidden) = 8192");
        return 1;
    }
    if (rows == 0) return 0;
    const int64_t n_groups = hidden / 32, n_col_blocks = cdiv(n_groups, 4);
    const int64_t ints[] = {hidden, n_groups, n_col_blocks, stride_x, stride_shift, stride_scale, stride_idx};
    bool ok = aligned16(x) && aligned16(q) && aligned16(s) && aligned16(shift) && aligned16(scale) &&
              aligned16(idx) && fits_i32(rows);
    for (int64_t v : ints) ok = ok && fits_i32(v);
    const int v = ok ? pick(kScaleShift, ints, 7, keep_bf16 ? 1 : 0, 0) : -1;
    if (v < 0) {
        set_info(info, len, "mx_scale_shift: no vendored specialization for " + key_text(ints, 7) +
                                (ok ? "" : " / unaligned pointer"));
        return 1;
    }
    void* ptrs[] = {x, q, s, const_cast<void*>(shift), const_cast<void*>(scale),
                    const_cast<void*>(static_cast<const void*>(idx))};
    return launch(c, v, ptrs, 6, ints, 7, static_cast<unsigned>(rows), 1, stream, info, len);
}

// silu_mul_mxfp8(hidden): x [rows, 2n] bf16 (gate | up, row stride stride_row) -> q [rows, n] e4m3 and the
// swizzled scales of silu(gate) * up. SGLang does not zero these scales (zero_scales=False): the grid covers
// the padded rows, which the kernel writes itself. block_r = 4 if rows <= 1024 else 16.
int mxh3_mx_silu_mul(void* ctx, void* stream, const void* x, void* q, void* s, int64_t rows, int64_t n,
                     int64_t stride_row, char* info, int len) {
    Ctx* c = static_cast<Ctx*>(ctx);
    if (n % 32 || rows < 0) {
        set_info(info, len, "mx_silu_mul: n must be a multiple of 32");
        return 1;
    }
    if (rows == 0) return 0;
    const int64_t n_groups = n / 32, n_col_blocks = cdiv(n_groups, 4), dg_rows = 0;
    const int block_r = rows <= 1024 ? 4 : 16;
    const int64_t padded_rows = cdiv(rows, 128) * 128;
    const int64_t ints[] = {rows, n, n_groups, n_col_blocks, stride_row, dg_rows};
    bool ok = aligned16(x) && aligned16(q) && aligned16(s);
    for (int64_t v : ints) ok = ok && fits_i32(v);
    const int v = ok ? pick(kSiluMul, ints, 6, 0, block_r) : -1;
    if (v < 0) {
        set_info(info, len, "mx_silu_mul: no vendored specialization for block_r " + std::to_string(block_r) + ", " +
                                key_text(ints, 6) + (ok ? "" : " / unaligned pointer"));
        return 1;
    }
    void* ptrs[] = {const_cast<void*>(x), q, s};
    return launch(c, v, ptrs, 3, ints, 6, static_cast<unsigned>(cdiv(padded_rows, block_r)),
                  static_cast<unsigned>(cdiv(n_groups, kSiluG)), stream, info, len);
}

// out[m, n] = x[m, k] @ w[n, k]^T (+ bias[n]), both operands e4m3 with swizzled E8M0 block-32 scales:
// torch.nn.functional.scaled_mm(BlockWise1x32, SWIZZLE_32_4_4) as torch builds it, read off SGLang's
// cuBLASLt API log (R2 mxfp8 refpack): COMPUTE_32F / R_32F, TRANSA T, TRANSB N, A/B scale pointers,
// FAST_ACCUM 0 (use_fast_accum=False), epilogue BIAS + BIAS_DATA_TYPE bf16 only with a bias, scale modes
// VEC32_UE8M0, D bf16 [n, m] ld n, C = D (beta 0), preference only MAX_WORKSPACE_BYTES (1 MiB in torch: the
// caller opens the context with that workspace), heuristic top-1. `cfg`, when not null, receives the
// executed algo's [ID, TILE_ID, STAGES_ID, CUSTOM_OPTION, CLUSTER_SHAPE_ID, SPLITK_NUM].
int mxh3_mx_gemm(void* ctx, void* stream, void* out, const void* x, const void* x_scale, const void* w,
                 const void* w_scale, const void* bias, int64_t m, int64_t n, int64_t k, int64_t* cfg, char* info,
                 int len) {
    Ctx* c = static_cast<Ctx*>(ctx);
    if (!fits_i32(m) || !fits_i32(n) || !fits_i32(k) || k % 32 || n % 16) {
        set_info(info, len, "mx_gemm: k must be a multiple of 32 and n of 16");
        return 1;
    }
    if (m == 0) return 0;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    std::string err;
    auto check = [&](cublasStatus_t s, const char* what) {
        if (s != CUBLAS_STATUS_SUCCESS && err.empty()) err = std::string(what) + ": " + cublasGetStatusString(s);
        return s == CUBLAS_STATUS_SUCCESS;
    };
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    const int8_t fast_accum = 0;
    const cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
    const cudaDataType_t bias_type = CUDA_R_16BF;
    const cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    const uint64_t ws = c->lt_ws_bytes;
    cublasLtMatmulHeuristicResult_t heur{};
    int found = 0;
    bool ok = check(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "MatmulDescCreate") &&
              check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), "TRANSA") &&
              check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), "TRANSB") &&
              check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scale, sizeof(w_scale)),
                    "A_SCALE_POINTER") &&
              check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_scale, sizeof(x_scale)),
                    "B_SCALE_POINTER") &&
              check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)),
                    "FAST_ACCUM") &&
              check(cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, k, n, k), "layout A") &&
              check(cublasLtMatrixLayoutCreate(&lb, CUDA_R_8F_E4M3, k, m, k), "layout B") &&
              check(cublasLtMatrixLayoutCreate(&lc, CUDA_R_16BF, n, m, n), "layout C");
    if (ok && bias)
        ok = check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)), "BIAS") &&
             check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)), "EPILOGUE") &&
             check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_type, sizeof(bias_type)),
                   "BIAS_DATA_TYPE");
    ok = ok &&
         check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)), "A_SCALE_MODE") &&
         check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)), "B_SCALE_MODE") &&
         check(cublasLtMatmulPreferenceCreate(&pref), "PreferenceCreate") &&
         check(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)), "WS") &&
         check(cublasLtMatmulAlgoGetHeuristic(c->lt, desc, la, lb, lc, lc, pref, 1, &heur, &found), "Heuristic");
    if (ok && found == 0) err = "Heuristic: no algorithm";
    if (ok && found && cfg) {
        const cublasLtMatmulAlgoConfigAttributes_t attrs[6] = {
            CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_STAGES_ID,
            CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, CUBLASLT_ALGO_CONFIG_SPLITK_NUM};
        const size_t sizes[6] = {4, 4, 4, 4, 2, 4};  // cublasLt.h: the call wants the exact size
        for (int i = 0; i < 6 && ok; ++i) {
            uint32_t v = 0;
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
        set_info(info, len, "mx_gemm: " + err);
        return 1;
    }
    return 0;
}

}  // extern "C"
