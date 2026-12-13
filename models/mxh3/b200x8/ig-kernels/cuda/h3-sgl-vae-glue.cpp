// Launchers for the vendored SGLang 0.5.23 kernels of the MiniMax-H3 video-VAE ViT decoder (R1 S3b).
//
// The cubins are SGLang's own kernels, regenerated on the host and checked byte for byte against the
// builds SGLang's runtime made on the B200 (vendor/sglang-0.5.23/PROVENANCE.md, scripts/mxh3/s3/
// triton_aot_vae.py and jit_aot_vae.py). This file only loads them and launches them with the grid,
// block, shared memory and argument packing SGLang's launchers use:
//   Triton  _rmsnorm_kernel, _scale_add_rmsnorm_kernel        (h3_vae_fused_norm.py: grid rows, 8 warps)
//           _fused_scaled_residual_add_exact_kernel (B = 4 / 3, R3 G1: 1 / 2 / 6; one build per tile batch,
//                                                    numel is a constexpr) (scale_shift_triton.py: grid numel/1024, 4 warps)
//           Triton 3.8 appends two scratch pointers (global, profile) to every kernel's arguments.
//   JIT     fused_qknorm_rope_warp<64,48,neox,pdl,half,half,round,false,false,int64>
//                                           (qknorm_rope.cuh launch_qknorm_rope: 256 threads, PDL,
//                                            grid min(occupancy * SMs, ceil(rows / 8)))
//           act_and_mul_kernel<half,SiLU,pdl,nofilter,round,noreuse,noclamp,unsorted>
//                                           (activation.cuh launch<true>: 256 threads, PDL,
//                                            grid ceil(tokens * hidden / 16 / 256))
//           temporal_blend_write_kernel<true>, denorm_clamp_kernel<true>
//                                           (minimax_h3_vae_output.cuh TemporalBlendWriteKernel /
//                                            DenormClampKernel::run: 256 threads, no PDL,
//                                            grid ceil(vectors / 256), vectorized path preconditions)
// English-only code.

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>

namespace {

void set_info(char* info, int len, const std::string& text) {
    if (info && len > 0) std::snprintf(info, static_cast<size_t>(len), "%s", text.c_str());
}

std::string cu_error(CUresult r) {
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    return s ? s : "unknown CUDA driver error";
}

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

struct Layout5 {  // minimax_h3_vae_output.cuh Layout<5>
    int64_t strides[5];
    uint32_t sizes[5];
};
static_assert(sizeof(Layout5) == 64, "Layout<5> layout");

struct ChannelStats {  // minimax_h3_vae_output.cuh ChannelStats
    float mean[3];
    float std[3];
};
static_assert(sizeof(ChannelStats) == 24, "ChannelStats layout");

enum Kernel {
    kRmsNorm = 0,
    kScaleAddRmsNorm,
    kResidualB4,
    kResidualB3,
    kQkNormRope,
    kActMul,
    kTemporalBlend,
    kDenormClamp,
    kResidualB1,  // R3 G1: the tile batches of the other accepted canvases
    kResidualB2,
    kResidualB6,
    kResidualB5,  // R3 G2: the fl2va canvases of tile batch 5 (IG_MXH3_VAE_TILE5 gate in sgl_serve)
    kKernelCount
};

const char* const kNames[kKernelCount] = {"_rmsnorm_kernel", "_scale_add_rmsnorm_kernel",
                                          "_fused_scaled_residual_add_exact_kernel(B=4)",
                                          "_fused_scaled_residual_add_exact_kernel(B=3)", "fused_qknorm_rope_warp",
                                          "act_and_mul_kernel", "temporal_blend_write_kernel<true>",
                                          "denorm_clamp_kernel<true>",
                                          "_fused_scaled_residual_add_exact_kernel(B=1)",
                                          "_fused_scaled_residual_add_exact_kernel(B=2)",
                                          "_fused_scaled_residual_add_exact_kernel(B=6)",
                                          "_fused_scaled_residual_add_exact_kernel(B=5)"};

// Specialization constants (vendored Triton json / constexprs, JIT .cuh constants).
constexpr int64_t kWidth = 2048;                       // D / BLOCK / width constexpr
constexpr int64_t kTokens = 1797;                      // tokens per tile (1792 patches + 4 registers + cls)
constexpr unsigned kNormThreads = 8 * 32, kNormShared = 32, kScaleAddShared = 8192;
constexpr unsigned kResThreads = 4 * 32, kResShared = 4096, kResBlock = 1024;
constexpr unsigned kJitThreads = 256;                  // kThreadsPerBlock / kBlockSize
constexpr unsigned kQkWarpsPerBlock = 8;               // qknorm_rope.cuh kWarpsPerBlock
constexpr int64_t kQkHeadDim = 64, kQkRopeDim = 48;
constexpr unsigned kActVec = 16;                       // kMaxVecBytes(32) / sizeof(half)

struct Ctx {
    CUcontext cu = nullptr;
    CUmodule module[kKernelCount] = {};
    CUfunction fn[kKernelCount] = {};
    int sm_count = 0;
    unsigned qk_blocks_per_sm = 0;
};

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

constexpr unsigned kOutBlock = 256, kOutVec = 4;  // kBlockSize, kVecWidth

// Layout from 5 sizes and 5 element strides, with the wrapper's _vectorizable test (innermost stride 1,
// W % 4 == 0, other strides % 4 == 0, data 16-byte aligned) and the launcher's uint32 bounds.
bool make_layout5(const void* data, const int64_t* sizes, const int64_t* strides, Layout5* out, std::string* why) {
    if (!aligned16(data)) return *why = "data not 16-byte aligned", false;
    if (strides[4] != 1 || sizes[4] % kOutVec) return *why = "innermost stride must be 1 and W % 4 == 0", false;
    for (int d = 0; d < 5; ++d) {
        if (sizes[d] < 0 || sizes[d] > UINT32_MAX) return *why = "size outside uint32", false;
        if (d < 4 && strides[d] % kOutVec) return *why = "outer strides must be multiples of 4", false;
        out->strides[d] = strides[d];
        out->sizes[d] = static_cast<uint32_t>(sizes[d]);
    }
    return true;
}

int launch(Ctx* c, Kernel k, unsigned gx, unsigned block, unsigned shared, void** params, bool pdl, void* stream,
           char* info, int len) {
    CUlaunchConfig cfg{};
    cfg.gridDimX = gx;
    cfg.gridDimY = 1;
    cfg.gridDimZ = 1;
    cfg.blockDimX = block;
    cfg.blockDimY = 1;
    cfg.blockDimZ = 1;
    cfg.sharedMemBytes = shared;
    cfg.hStream = static_cast<CUstream>(stream);
    CUlaunchAttribute attr{};
    if (pdl) {  // LaunchKernel(...).enable_pdl(true)
        attr.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
        attr.value.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
    }
    CUresult r = cuLaunchKernelEx(&cfg, c->fn[k], params, nullptr);
    if (r != CUDA_SUCCESS) {
        set_info(info, len, std::string("launch ") + kNames[k] + ": " + cu_error(r));
        return 1;
    }
    return 0;
}

}  // namespace

extern "C" {

// images[k] / symbols[k] in Kernel order.
int mxh3_vae_open(int device, const void* const* images, const char* const* symbols, int n, void** out_ctx, char* info,
                  int len) {
    if (n != kKernelCount) {
        set_info(info, len, "mxh3_vae_open: expected " + std::to_string(kKernelCount) + " kernel images");
        return 1;
    }
    Ctx* c = new Ctx();
    auto fail = [&](const std::string& what) {
        set_info(info, len, "mxh3_vae_open: " + what);
        for (CUmodule m : c->module)
            if (m) cuModuleUnload(m);
        delete c;
        return 1;
    };
    if (cudaSetDevice(device) != cudaSuccess || cudaFree(nullptr) != cudaSuccess) return fail("cudaSetDevice failed");
    CUresult r = cuCtxGetCurrent(&c->cu);
    if (r != CUDA_SUCCESS || !c->cu) return fail("no current CUDA context: " + cu_error(r));
    for (int k = 0; k < kKernelCount; ++k) {
        r = cuModuleLoadData(&c->module[k], images[k]);
        if (r != CUDA_SUCCESS) return fail(std::string("cuModuleLoadData ") + kNames[k] + ": " + cu_error(r));
        r = cuModuleGetFunction(&c->fn[k], c->module[k], symbols[k]);
        if (r != CUDA_SUCCESS) return fail(std::string("cuModuleGetFunction ") + symbols[k] + ": " + cu_error(r));
    }
    // Triton kernels with > 48 KiB shared would need the opt-in attribute; these use at most 8 KiB.
    CUdevice dev;
    cuDeviceGet(&dev, device);
    cuDeviceGetAttribute(&c->sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
    int per_sm = 0;  // runtime::get_blocks_per_sm(kernel<int64_t>, 256)
    r = cuOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, c->fn[kQkNormRope], kJitThreads, 0);
    if (r != CUDA_SUCCESS || per_sm <= 0) return fail("occupancy query (qknorm_rope): " + cu_error(r));
    c->qk_blocks_per_sm = static_cast<unsigned>(per_sm);
    *out_ctx = c;
    return 0;
}

void mxh3_vae_close(void* ctx) {
    Ctx* c = static_cast<Ctx*>(ctx);
    if (!c) return;
    for (CUmodule m : c->module)
        if (m) cuModuleUnload(m);
    delete c;
}

// out[r, :] = x[r, :] * rsqrt(mean(x^2) + eps) * w   (fp32 in, fp32 out; rows x 2048, contiguous).
int mxh3_vae_rmsnorm(void* ctx, void* stream, void* out, const void* x, const void* w, int64_t rows, float eps,
                     char* info, int len) {
    Ctx* c = static_cast<Ctx*>(ctx);
    if (!(aligned16(out) && aligned16(x) && aligned16(w)) || rows < 0 || rows > INT32_MAX) {
        set_info(info, len, "vae rmsnorm: arguments outside the vendored specialization (16-byte pointers)");
        return 1;
    }
    if (rows == 0) return 0;
    int32_t r = static_cast<int32_t>(rows);
    void* gs = nullptr;
    void* ps = nullptr;
    void* params[] = {&out, const_cast<void**>(&x), const_cast<void**>(&w), &r, &eps, &gs, &ps};
    return launch(c, kRmsNorm, static_cast<unsigned>(rows), kNormThreads, kNormShared, params, false, stream, info, len);
}

// res_out = res_in + update(fp16) * scale (rounded multiply), out = rmsnorm(res_out) * w; fp32 except update.
int mxh3_vae_scale_add_rmsnorm(void* ctx, void* stream, const void* res_in, const void* update, void* res_out,
                               void* out, const void* scale, const void* w, int64_t rows, float eps, char* info,
                               int len) {
    Ctx* c = static_cast<Ctx*>(ctx);
    if (!(aligned16(res_in) && aligned16(update) && aligned16(res_out) && aligned16(out) && aligned16(scale) &&
          aligned16(w)) ||
        rows < 0 || rows > INT32_MAX) {
        set_info(info, len, "vae scale_add_rmsnorm: arguments outside the vendored specialization");
        return 1;
    }
    if (rows == 0) return 0;
    int32_t r = static_cast<int32_t>(rows);
    void* gs = nullptr;
    void* ps = nullptr;
    void* params[] = {const_cast<void**>(&res_in), const_cast<void**>(&update), &res_out, &out,
                      const_cast<void**>(&scale), const_cast<void**>(&w), &r, &eps, &gs, &ps};
    return launch(c, kScaleAddRmsNorm, static_cast<unsigned>(rows), kNormThreads, kScaleAddShared, params, false,
                  stream, info, len);
}

// out = residual + x(fp16) * scale (rounded multiply); numel must be B * 1797 * 2048 with B in
// {1, 2, 3, 4, 5, 6} (numel is a constexpr of the vendored cubins: one build per tile batch).
int mxh3_vae_scaled_residual_add(void* ctx, void* stream, void* out, const void* residual, const void* x,
                                 const void* scale, int64_t numel, char* info, int len) {
    Ctx* c = static_cast<Ctx*>(ctx);
    Kernel k;
    const int64_t per = kTokens * kWidth;
    if (numel == 4 * per) {
        k = kResidualB4;
    } else if (numel == 3 * per) {
        k = kResidualB3;
    } else if (numel == 1 * per) {
        k = kResidualB1;
    } else if (numel == 2 * per) {
        k = kResidualB2;
    } else if (numel == 6 * per) {
        k = kResidualB6;
    } else if (numel == 5 * per) {
        k = kResidualB5;
    } else {
        set_info(info, len, "vae scaled_residual_add: numel " + std::to_string(numel) + " has no vendored cubin");
        return 1;
    }
    if (!(aligned16(out) && aligned16(residual) && aligned16(x) && aligned16(scale))) {
        set_info(info, len, "vae scaled_residual_add: pointers must be 16-byte aligned");
        return 1;
    }
    void* gs = nullptr;
    void* ps = nullptr;
    void* params[] = {&out, const_cast<void**>(&residual), const_cast<void**>(&x), const_cast<void**>(&scale), &gs, &ps};
    const unsigned grid = static_cast<unsigned>((numel + kResBlock - 1) / kResBlock);
    return launch(c, k, grid, kResThreads, kResShared, params, false, stream, info, len);
}

// In place on fp16 q / k views [tokens, heads, 64] (row strides q_stride / k_stride, head stride
// head_stride, in elements): per-head RMSNorm (unit weight) then NeoX RoPE on the first 48 dims,
// cos_sin_cache [*, 48] fp16, positions int64 [tokens].
int mxh3_vae_qknorm_rope(void* ctx, void* stream, void* q, void* k, const void* q_weight, const void* k_weight,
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
    (void)kQkHeadDim;
    (void)kQkRopeDim;
    const uint64_t num_works = static_cast<uint64_t>(num_qo_heads + num_kv_heads) * static_cast<uint64_t>(num_tokens);
    const uint64_t needed = (num_works + kQkWarpsPerBlock - 1) / kQkWarpsPerBlock;
    const uint64_t max_blocks = static_cast<uint64_t>(c->qk_blocks_per_sm) * static_cast<uint64_t>(c->sm_count);
    const unsigned grid = static_cast<unsigned>(std::min(max_blocks, needed));
    void* params[] = {&p};
    return launch(c, kQkNormRope, grid, kJitThreads, 0, params, true, stream, info, len);
}

// out[t, :H] = round(round(silu(x[t, :H])) * x[t, H:2H]), fp16 (run_activation_with_rounding, out of place).
int mxh3_vae_silu_and_mul(void* ctx, void* stream, void* out, const void* x, int64_t num_tokens, int64_t hidden,
                          char* info, int len) {
    Ctx* c = static_cast<Ctx*>(ctx);
    if (num_tokens == 0) return 0;
    if (hidden % kActVec) {
        set_info(info, len, "vae silu_and_mul: hidden size must be divisible by the vector size (16)");
        return 1;
    }
    const uint64_t items = static_cast<uint64_t>(num_tokens) * static_cast<uint64_t>(hidden / kActVec);
    if (items > UINT32_MAX) {
        set_info(info, len, "vae silu_and_mul: too many items for 32-bit indexing");
        return 1;
    }
    ActivationParams p{};
    p.input = x;
    p.out = out;
    p.hidden_dim = static_cast<uint32_t>(hidden);
    p.num_tokens = static_cast<uint32_t>(num_tokens);
    p.expert_ids = nullptr;
    p.expert_step = 1;
    p.clamp_limit = 0.0f;
    void* params[] = {&p};
    const unsigned grid = static_cast<unsigned>((items + kJitThreads - 1) / kJitThreads);
    return launch(c, kActMul, grid, kJitThreads, 0, params, true, stream, info, len);
}

// minimax_h3_vae_temporal_blend_write, vectorized: out[:, :, start + t] = t < extent ?
// blend(overlap[:, :, To - extent + t], part[:, :, t]) : part[:, :, t] for t < count.
int mxh3_vae_temporal_blend_write(void* ctx, void* stream, const void* part, const int64_t* part_sizes,
                                  const int64_t* part_strides, const void* overlap, const int64_t* overlap_sizes,
                                  const int64_t* overlap_strides, void* out, const int64_t* out_sizes,
                                  const int64_t* out_strides, int64_t start, int64_t count, int64_t extent, char* info,
                                  int len) {
    Ctx* c = static_cast<Ctx*>(ctx);
    Layout5 pl{}, ol{}, outl{};
    std::string why;
    if (!make_layout5(part, part_sizes, part_strides, &pl, &why) ||
        !make_layout5(overlap, overlap_sizes, overlap_strides, &ol, &why) ||
        !make_layout5(out, out_sizes, out_strides, &outl, &why)) {
        set_info(info, len, "vae temporal_blend_write: " + why);
        return 1;
    }
    for (int d : {0, 1, 3, 4}) {
        if (part_sizes[d] != out_sizes[d] || part_sizes[d] != overlap_sizes[d]) {
            set_info(info, len, "vae temporal_blend_write: B, C, H, W must agree");
            return 1;
        }
    }
    if (start < 0 || count < 0 || extent < 0 || count > part_sizes[2] || start + count > out_sizes[2] ||
        extent > overlap_sizes[2] || extent > part_sizes[2]) {
        set_info(info, len, "vae temporal_blend_write: start / count / extent out of range");
        return 1;
    }
    const int64_t total = part_sizes[0] * part_sizes[1] * count * part_sizes[3] * part_sizes[4] / kOutVec;
    if (total == 0) return 0;
    if (total > UINT32_MAX) {
        set_info(info, len, "vae temporal_blend_write: work items exceed uint32 indexing");
        return 1;
    }
    uint32_t st = static_cast<uint32_t>(start), cn = static_cast<uint32_t>(count), ex = static_cast<uint32_t>(extent),
             tot = static_cast<uint32_t>(total);
    void* params[] = {&part, &overlap, &out, &pl, &ol, &outl, &st, &cn, &ex, &tot};
    const unsigned grid = static_cast<unsigned>((total + kOutBlock - 1) / kOutBlock);
    return launch(c, kTemporalBlend, grid, kOutBlock, 0, params, false, stream, info, len);
}

// minimax_h3_vae_denorm_clamp, vectorized: out (contiguous [B, 3, T, H, W]) = clamp((value - mean[c]) /
// std[c], 0, 1). mean / std are the double arguments SGLang passes, narrowed to float as its launcher does.
int mxh3_vae_denorm_clamp(void* ctx, void* stream, const void* value, const int64_t* sizes, const int64_t* strides,
                          void* out, const double* mean, const double* std_dev, char* info, int len) {
    Ctx* c = static_cast<Ctx*>(ctx);
    Layout5 l{};
    std::string why;
    if (!make_layout5(value, sizes, strides, &l, &why) || !aligned16(out)) {
        set_info(info, len, "vae denorm_clamp: " + (why.empty() ? std::string("out not 16-byte aligned") : why));
        return 1;
    }
    if (sizes[1] != 3) {
        set_info(info, len, "vae denorm_clamp: expected 3 channels");
        return 1;
    }
    const int64_t total = sizes[0] * 3 * sizes[2] * sizes[3] * sizes[4] / kOutVec;
    if (total == 0) return 0;
    if (total > UINT32_MAX) {
        set_info(info, len, "vae denorm_clamp: work items exceed uint32 indexing");
        return 1;
    }
    ChannelStats stats{{static_cast<float>(mean[0]), static_cast<float>(mean[1]), static_cast<float>(mean[2])},
                       {static_cast<float>(std_dev[0]), static_cast<float>(std_dev[1]), static_cast<float>(std_dev[2])}};
    uint32_t tot = static_cast<uint32_t>(total);
    void* params[] = {&value, &out, &l, &stats, &tot};
    const unsigned grid = static_cast<unsigned>((total + kOutBlock - 1) / kOutBlock);
    return launch(c, kDenormClamp, grid, kOutBlock, 0, params, false, stream, info, len);
}

}  // extern "C"
