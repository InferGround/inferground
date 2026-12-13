// R3 G2 A2: the two PyTorch ATen kernels SGLang 0.5.23's MiniMax-H3 video-VAE ENCODER (fl2va key-frame encode,
// EncoderFCN3D on 256 x 256 tiles) runs that mxh3 had no copy of, written to the ATen source semantics of torch
// 2.14.1 (git 5c48869; snapshot in vendor/pytorch-5c4886908584/, BSD-3-Clause). N-GN and N-PAD are copied
// from the snapshot, reproducing ONLY the branches / forms the encoder runs. Built in the
// mxh3_aten_dev object with nvcc's precise defaults (-prec-div=true -prec-sqrt=true -ftz=false -fmad=true), never
// --use_fast_math. Every other encoder op reuses an existing mxh3 kernel (conv: h3-cudnn-conv.cpp; bias / residual
// add, posterior chain, tile assembly: h3-aten-decode.cu; SiLU: h3-aten-kernels.cu; zero frames: aten zero +
// copy_rows, kept as two steps and NOT fused into N-PAD, per the ruling).
//
//   N-GN  F.group_norm forward, fp32 storage, fp32 accumulation (T = T_ACC = float), affine, HxW > 1:
//         native/group_norm.cpp:72-130 (native_group_norm) -> native/cuda/group_norm_kernel.cu
//         GroupNormKernelImplInternal<float, float> (:568-662), three launches:
//           1. RowwiseMomentsCUDAKernel<float, float> (:43-89), grid N * G, block 512 (the
//              cuda_utils::kCUDABlockReduceNumThreads branch, taken when D * HxW >= 512): strided Welford
//              (SharedReduceOps.h WelfordOps<float, float, int64_t, pair>: reduce with an IEEE division by the
//              int64 count converted to float, combine with nb_over_n = b.nf / new_count), then
//              cuda_utils::BlockReduce (block_reduce.cuh: warp shfl_down 16..1 tree, shared[wid], second warp
//              tree), project (m2 / nf, correction 0), rstd = c10::cuda::compat::rsqrt(m2 + eps) = ::rsqrtf.
//              When D * HxW < 512 ATen launches the same kernel with at::cuda::warp_size() = 32 threads
//              (group_norm_kernel.cu:602-606) and the body takes its WarpReduce branch; the launch here makes the
//              same choice (R3 G8a, small reference-image tiles).
//           2. ComputeFusedParamsCUDAKernel<float, float> (:91-111), block 256: a = rstd * gamma (FMUL),
//              b = -a * mean + beta (one FFMA).
//           3. the TensorIterator apply y = a * x + b (:649-659). a / b are [N * C, 1] broadcast inputs, so the
//              iterator is not contiguous and gpu_kernel takes gpu_kernel_impl_nocast -> launch_legacy_kernel<128, 2>
//              (CUDALoops.cuh:585-611, 702-730): grid ceil(numel / 256), block 128, two elements per thread at
//              idx and idx + 128. Per element one FFMA(a, x, b). The OffsetCalculator of the iterator is replaced
//              by the row index idx / HxW through the same IntDivider magic division (contiguous [N * C, HxW]); it
//              only computes addresses.
//         SASS FP sequences compared with libtorch's.
//   N-PAD reflection_pad3d forward: native/ReflectionPad.cpp:106-163 (meta: pad < input dim per axis) and
//         native/cuda/ReflectionPad.cu:924-976 (reflection_pad3d_out_cuda: block min(plane, 256), grid
//         (ceil(plane / 256), C chunk <= 65535, N chunk <= 65535)) with reflection_pad3d_out_kernel /
//         parallel_reflection_pad3d (:427-506) statement for statement; PackedTensorAccessor64 is replaced by a
//         sizes / strides struct with the same int64 indexing. Pure data movement (no rounding). Contiguous fp32
//         [n, c, d, h, w] in and out (ATen calls input_.contiguous() first: the caller does that copy, e.g. conv_in's
//         strided canvas view). Forms used by the encoder: (1,1,1,1,0,0), (0,1,0,1,0,0) and all-zero (the seven
//         zero-width reflect "copies" of Downsample3D / nin shortcuts, run through this same kernel as SGLang does).
// English-only code.

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>

namespace {

int report(cudaError_t e, const char* what, char* info, int len) {
    if (e == cudaSuccess) return 0;
    if (info && len > 0) snprintf(info, static_cast<size_t>(len), "%s: %s", what, cudaGetErrorString(e));
    return 1;
}

int fail(const char* text, char* info, int len) {
    if (info && len > 0) snprintf(info, static_cast<size_t>(len), "%s", text);
    return 1;
}

// ---- c10 / ATen device helpers (CUDA build of the snapshot) -----------------------------------------------------
constexpr int C10_WARP_SIZE = 32;              // torch/headeronly/macros/Macros.h, !USE_ROCM
constexpr int C10_WARP_SIZE_UPPER_BOUND = 32;  // same file, !USE_ROCM
constexpr int kCUDABlockReduceNumThreads = 512;  // native/cuda/block_reduce.cuh
constexpr int kCUDANumThreads = 256;             // native/cuda/group_norm_kernel.cu

// ATen/cuda/DeviceUtils.cuh (CUDA branch; the int64 specialisation there is ROCm only)
template <typename T>
__device__ __forceinline__ T WARP_SHFL_DOWN(T value, unsigned int delta, int width = warpSize,
                                            unsigned int mask = 0xffffffff) {
    return __shfl_down_sync(mask, value, delta, width);
}

// ---- N-GN: SharedReduceOps.h WelfordData / WelfordOps ------------------------------------------------------------
template <typename scalar_t, typename index_t>
struct WelfordData {
    scalar_t mean;
    scalar_t m2;
    index_t n;
    scalar_t nf;

    __host__ __device__ WelfordData() : mean(0), m2(0), n(0), nf(0) {}

    __host__ __device__ WelfordData(scalar_t mean, scalar_t m2, index_t n, scalar_t nf)
        : mean(mean), m2(m2), n(n), nf(nf) {}
};

// res_t of the snapshot is std::pair<T_ACC, T_ACC>; a plain aggregate here (std::pair's constexpr constructor would
// need --expt-relaxed-constexpr in device code). Same two values, same order (var, mean).
struct MomentsPair {
    float first;
    float second;
};

template <typename scalar_t, typename acc_scalar_t, typename index_t, typename res_t>
struct WelfordOps {
    acc_scalar_t correction;
    bool take_sqrt;

public:
    using acc_t = WelfordData<acc_scalar_t, index_t>;
    inline __device__ acc_t reduce(acc_t acc, scalar_t data, index_t /*idx*/) const {
        // We accumulate n in index_t to avoid cumulative rounding error, but still
        // need nf for use in combine where int32 may overflow.
        index_t new_n = acc.n + 1;
        acc_scalar_t new_nf = static_cast<acc_scalar_t>(new_n);
        acc_scalar_t delta = data - acc.mean;
        acc_scalar_t new_mean = acc.mean + delta / new_nf;
        acc_scalar_t new_delta = data - new_mean;
        return {
            new_mean,
            acc.m2 + delta * new_delta,
            new_n,
            new_nf,
        };
    }
    inline __device__ acc_t combine(acc_t a, acc_t b) const {
        if (a.nf == 0) {
            return b;
        }
        if (b.nf == 0) {
            return a;
        }
        acc_scalar_t delta = b.mean - a.mean;
        acc_scalar_t new_count = a.nf + b.nf;
        acc_scalar_t nb_over_n = b.nf / new_count;
        return {a.mean + delta * nb_over_n, a.m2 + b.m2 + delta * delta * a.nf * nb_over_n,
                // setting acc.n as -1 since acc.n might not be able to represent the count
                // correctly within its range, setting it to -1 to avoid confusion
                -1, new_count};
    }
    inline __device__ res_t project(acc_t acc) const {
        const auto mean = static_cast<scalar_t>(acc.mean);
        const auto divisor = acc.nf > correction ? acc.nf - correction : 0;
        const auto var = acc.m2 / divisor;
        res_t results{take_sqrt ? ::sqrtf(var) : var, mean};
        return results;
    }

    inline __device__ acc_t warp_shfl_down(acc_t acc, int offset) const {
        return {WARP_SHFL_DOWN(acc.mean, offset), WARP_SHFL_DOWN(acc.m2, offset), WARP_SHFL_DOWN(acc.n, offset),
                WARP_SHFL_DOWN(acc.nf, offset)};
    }
    __host__ __device__ WelfordOps(acc_scalar_t correction, bool take_sqrt)
        : correction(correction), take_sqrt(take_sqrt) {}
};

// ---- N-GN: native/cuda/block_reduce.cuh (cuda_utils) -------------------------------------------------------------
struct Block1D {
    static __forceinline__ __device__ int Tid() { return threadIdx.x; }

    static __forceinline__ __device__ int Warps() { return blockDim.x / C10_WARP_SIZE; }
};

template <typename T, class ReduceOp>
__inline__ __device__ T WarpReduce(T val, const ReduceOp& op) {
#pragma unroll
    for (int offset = (C10_WARP_SIZE >> 1); offset > 0; offset >>= 1) {
        val = op.combine(val, op.warp_shfl_down(val, offset));
    }
    return val;
}

template <typename T, class ReduceOp, typename B = Block1D>
__inline__ __device__ T BlockReduce(T val, const ReduceOp& op, const T& identity_element, T* shared) {
    const int tid = B::Tid();
    const int lid = tid % C10_WARP_SIZE;
    const int wid = tid / C10_WARP_SIZE;
    val = WarpReduce(val, op);
    __syncthreads();  // prevent races when BlockReduces are called in a row.
    if (lid == 0) {
        shared[wid] = val;
    }
    __syncthreads();
    val = (tid < B::Warps()) ? shared[lid] : identity_element;
    if (wid == 0) {
        val = WarpReduce(val, op);
    }
    return val;
}

// ---- N-GN: native/cuda/group_norm_kernel.cu kernels (bodies verbatim, T = T_ACC = float) -------------------------
template <typename T, typename T_ACC>
__global__ void RowwiseMomentsCUDAKernel(int64_t N, T eps, const T* X, T* mean, T* rstd, T_ACC* mean_acc,
                                         T_ACC* rstd_acc) {
    using WelfordType = WelfordData<T_ACC, int64_t>;
    using WelfordOp = WelfordOps<T_ACC, T_ACC, int64_t, MomentsPair>;

    const int64_t i = blockIdx.x;
    WelfordOp welford_op = {/*correction=*/0, /*take_sqrt=*/false};
    WelfordType val(0, 0, 0, 0);
    for (int64_t j = threadIdx.x; j < N; j += blockDim.x) {
        const int64_t index = i * N + j;
        val = welford_op.reduce(val, static_cast<T_ACC>(X[index]), index);
    }
    if (blockDim.x <= C10_WARP_SIZE) {
        val = WarpReduce(val, welford_op);
    } else {
        // Use a byte array with alignas instead of a __shared__ WelfordType array
        // directly, because nvcc warns on non-trivial constructors in __shared__.
        alignas(WelfordType) __shared__ char val_shared[sizeof(WelfordType) * C10_WARP_SIZE_UPPER_BOUND];
        WelfordType* val_shared_ptr = reinterpret_cast<WelfordType*>(val_shared);
        val = BlockReduce(val, welford_op,
                          /*identity_element=*/WelfordType(0, 0, 0, 0), val_shared_ptr);
    }
    if (threadIdx.x == 0) {
        auto [m2, m1] = welford_op.project(val);
        T_ACC rstd_val = ::rsqrtf(m2 + static_cast<T_ACC>(eps));  // c10::cuda::compat::rsqrt(float)
        mean[i] = m1;
        rstd[i] = rstd_val;
        // T == T_ACC here: ATen's "save off the accelerated-precision output" branch is compiled out.
        (void)mean_acc;
        (void)rstd_acc;
    }
}

template <typename T, typename T_ACC>
__global__ void ComputeFusedParamsCUDAKernel(int64_t N, int64_t C, int64_t group, const T_ACC* mean, const T_ACC* rstd,
                                             const T* gamma, const T* beta, T_ACC* a, T_ACC* b) {
    const int64_t index = ((int64_t)blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < N * C) {
        const int64_t ng = index / (C / group);
        const int64_t c = index % C;
        const T_ACC scale = gamma ? rstd[ng] * static_cast<T_ACC>(gamma[c]) : rstd[ng];
        a[index] = scale;
        b[index] = -scale * mean[ng] + (beta ? static_cast<T_ACC>(beta[c]) : 0);
    }
}

// launch_legacy_kernel<128, 2> / elementwise_kernel<128, 2> of gpu_kernel_impl_nocast with the group-norm lambda
// `a * static_cast<T_ACC>(x) + b` (one FFMA). Output / x [rows, hxw] contiguous, a / b [rows] (stride-0 broadcast
// over hxw in the iterator).
// The row of an element is found with ATen's IntDivider<unsigned int> (ATen/cuda/detail/IntegerDivider.cuh of the
// same torch build: magic-number division, as the iterator's OffsetCalculator does it), so no division emulation
// enters the SASS. Addressing only.
struct IntDivider {
    unsigned int divisor;  // d above.
    unsigned int m1;       // Magic number: m' above.
    unsigned int shift;    // Shift amounts.
    __device__ __forceinline__ unsigned int div(unsigned int n) const {
        unsigned int t = __umulhi(n, m1);
        return (t + n) >> shift;
    }
};

IntDivider make_int_divider(unsigned int d) {
    IntDivider r{d, 0, 0};
    for (r.shift = 0; r.shift < 32; r.shift++)
        if ((1U << r.shift) >= d) break;
    uint64_t one = 1;
    uint64_t magic = ((one << 32) * ((one << r.shift) - d)) / d + 1;
    r.m1 = static_cast<unsigned int>(magic);
    return r;
}

template <int nt, int vt>
__launch_bounds__(nt, 4) __global__
    void GroupNormApplyKernel(int N, IntDivider hxw, const float* X, const float* a, const float* b, float* Y) {
    int tid = threadIdx.x;
    int nv = nt * vt;
    int idx = nv * blockIdx.x + tid;
#pragma unroll
    for (int i = 0; i < vt; i++) {
        if (idx < N) {
            const unsigned int row = hxw.div(static_cast<unsigned int>(idx));
            const float x = X[idx];
            const float av = a[row];
            const float bv = b[row];
            Y[idx] = av * static_cast<float>(x) + bv;
            idx += nt;
        }
    }
}

// ---- N-PAD: native/cuda/ReflectionPad.cu ------------------------------------------------------------------------
template <typename T>
struct Accessor5 {  // the parts of PackedTensorAccessor64<T, 5> the kernel uses: int64 sizes / strides
    T* data;
    int64_t sizes[5];
    int64_t strides[5];
    __device__ __forceinline__ int64_t size(int d) const { return sizes[d]; }
    __device__ __forceinline__ T& at(int64_t i0, int64_t i1, int64_t i2, int64_t i3, int64_t i4) const {
        return data[i0 * strides[0] + i1 * strides[1] + i2 * strides[2] + i3 * strides[3] + i4 * strides[4]];
    }
};

template <typename input_scalar_t, typename output_scalar_t, typename F>
__device__ inline void parallel_reflection_pad3d(Accessor5<input_scalar_t> input, Accessor5<output_scalar_t> output,
                                                 int64_t pad_left, int64_t pad_top, int64_t pad_front, int64_t y_shift,
                                                 int64_t z_shift, const F& f) {
    int64_t output_id = threadIdx.x + ((int64_t)blockIdx.x) * blockDim.x;

    if (output_id >= (output.size(2) * output.size(3) * output.size(4))) {
        return;
    }

    int64_t output_x = output_id % output.size(4);
    int64_t output_y = (output_id / output.size(4)) % output.size(3);
    int64_t output_z = output_id / (output.size(3) * output.size(4));

    int64_t i_start_x = ::max(int64_t(0), -pad_left);
    int64_t o_start_x = ::max(int64_t(0), pad_left);
    int64_t i_start_y = ::max(int64_t(0), -pad_top);
    int64_t o_start_y = ::max(int64_t(0), pad_top);
    int64_t i_start_z = ::max(int64_t(0), -pad_front);
    int64_t o_start_z = ::max(int64_t(0), pad_front);

    int64_t input_x = ::abs(output_x - pad_left) - ::abs(output_x - (input.size(4) + pad_left - 1)) - output_x +
                      2 * pad_left + input.size(4) - 1 - o_start_x + i_start_x;
    int64_t input_y = ::abs(output_y - pad_top) - ::abs(output_y - (input.size(3) + pad_top - 1)) - output_y +
                      2 * pad_top + input.size(3) - 1 - o_start_y + i_start_y;

    int64_t input_z = ::abs(output_z - pad_front) - ::abs(output_z - (input.size(2) + pad_front - 1)) - output_z +
                      2 * pad_front + input.size(2) - 1 - o_start_z + i_start_z;

    int64_t plane = blockIdx.y + y_shift;
    int64_t batch = blockIdx.z + z_shift;
    f(plane, batch, output_z, output_y, output_x, input_z, input_y, input_x);
}

// The device lambda of reflection_pad3d_out_kernel as a functor (extended lambdas would need --extended-lambda).
template <typename scalar_t>
struct ReflectionCopy {
    Accessor5<const scalar_t> input;
    Accessor5<scalar_t> output;
    __device__ __forceinline__ void operator()(int64_t plane, int64_t batch, int64_t output_z, int64_t output_y,
                                               int64_t output_x, int64_t input_z, int64_t input_y,
                                               int64_t input_x) const {
        auto value_to_copy = input.at(batch, plane, input_z, input_y, input_x);
        output.at(batch, plane, output_z, output_y, output_x) = value_to_copy;
    }
};

template <typename scalar_t>
__global__ void reflection_pad3d_out_kernel(Accessor5<const scalar_t> input, Accessor5<scalar_t> output,
                                            int64_t pad_left, int64_t pad_top, int64_t pad_front, int64_t y_shift,
                                            int64_t z_shift) {
    parallel_reflection_pad3d(input, output, pad_left, pad_top, pad_front, y_shift, z_shift,
                              ReflectionCopy<scalar_t>{input, output});
}

bool overlaps(const void* a, int64_t a_bytes, const void* b, int64_t b_bytes) {
    const char* a0 = static_cast<const char*>(a);
    const char* b0 = static_cast<const char*>(b);
    return a0 < b0 + b_bytes && b0 < a0 + a_bytes;
}

}  // namespace

extern "C" {

// N-GN. x / y contiguous fp32 [n, c, hxw] (any trailing spatial dims flattened into hxw, as group_norm.cpp does with
// HxW = prod(sizes[2:])); gamma / beta [c] fp32 (both required: the encoder's GroupNorms are affine). scratch holds
// n*g mean, n*g rstd, n*c a, n*c b (f32, in that order; sgl::dec::group_norm_scratch_bytes). y must not alias x.
// Refused (not replicated): hxw == 1 (GroupNorm1dForward),
// numel > INT32_MAX (the iterator would split / use 64-bit indexing), c % groups != 0.
int mxh3_aten_group_norm_f32(void* stream, void* y, const void* x, const void* gamma, const void* beta, int64_t n,
                             int64_t c, int64_t hxw, int64_t groups, float eps, void* scratch, char* info, int len) {
    if (!x || !y || !gamma || !beta || !scratch)
        return fail("group_norm_f32: x, y, gamma, beta and scratch are required", info, len);
    if (n <= 0 || c <= 0 || hxw <= 0 || groups <= 0 || c % groups != 0)
        return fail("group_norm_f32: bad shape (n, c, hxw, groups > 0 and c % groups == 0)", info, len);
    const int64_t d = c / groups;
    if (hxw == 1) return fail("group_norm_f32: hxw == 1 takes ATen's GroupNorm1dForward (not replicated)", info, len);
    const int64_t numel = n * c * hxw;
    if (numel > 2147483647LL || n * groups > 2147483647LL)
        return fail("group_norm_f32: tensor too large for the 32-bit iterator path", info, len);
    if (overlaps(x, numel * 4, y, numel * 4)) return fail("group_norm_f32: y must not alias x", info, len);
    float* mean = static_cast<float*>(scratch);
    float* rstd = mean + n * groups;
    float* a = rstd + n * groups;
    float* b = a + n * c;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    // 1. moments (mean_acc / rstd_acc are mean / rstd for float input, as ATen passes them)
    // group_norm_kernel.cu:602-604: num_threads = D * HxW < kCUDABlockReduceNumThreads ? warp_size() : 512
    const int moments_threads = d * hxw < kCUDABlockReduceNumThreads ? 32 : kCUDABlockReduceNumThreads;
    RowwiseMomentsCUDAKernel<float, float><<<static_cast<unsigned>(n * groups), moments_threads, 0, s>>>(
        d * hxw, eps, static_cast<const float*>(x), mean, rstd, mean, rstd);
    if (report(cudaGetLastError(), "group_norm_f32 moments", info, len)) return 1;
    // 2. fused params
    const int64_t B = (n * c + kCUDANumThreads - 1) / kCUDANumThreads;
    ComputeFusedParamsCUDAKernel<float, float><<<static_cast<unsigned>(B), kCUDANumThreads, 0, s>>>(
        n, c, groups, mean, rstd, static_cast<const float*>(gamma), static_cast<const float*>(beta), a, b);
    if (report(cudaGetLastError(), "group_norm_f32 fused params", info, len)) return 1;
    // 3. apply: launch_legacy_kernel<128, 2>
    constexpr int nt = 128, vt = 2;
    const unsigned grid = static_cast<unsigned>((numel + nt * vt - 1) / (nt * vt));
    GroupNormApplyKernel<nt, vt><<<grid, nt, 0, s>>>(static_cast<int>(numel), make_int_divider(static_cast<unsigned int>(hxw)),
                                                     static_cast<const float*>(x), a, b, static_cast<float*>(y));
    return report(cudaGetLastError(), "group_norm_f32 apply", info, len);
}

// N-PAD. x contiguous fp32 [n, c, d, h, w] -> y contiguous fp32 [n, c, d + front + back, h + top + bottom,
// w + left + right]; pads = [left, right, top, bottom, front, back] (F.pad order). Meta checks of ReflectionPad.cpp
// (each pad < the input size of its axis); negative pads are refused (never run by the encoder). y must not overlap x.
int mxh3_aten_reflection_pad3d_f32(void* stream, void* y, const void* x, int64_t n, int64_t c, int64_t d, int64_t h,
                                   int64_t w, const int64_t* pads, char* info, int len) {
    if (!x || !y || !pads) return fail("reflection_pad3d_f32: x, y and pads are required", info, len);
    if (n <= 0 || c <= 0 || d <= 0 || h <= 0 || w <= 0) return fail("reflection_pad3d_f32: bad shape", info, len);
    const int64_t pad_left = pads[0], pad_right = pads[1], pad_top = pads[2], pad_bottom = pads[3];
    const int64_t pad_front = pads[4], pad_back = pads[5];
    for (int i = 0; i < 6; ++i)
        if (pads[i] < 0) return fail("reflection_pad3d_f32: negative padding is not replicated", info, len);
    if (!(pad_left < w && pad_right < w) || !(pad_top < h && pad_bottom < h) || !(pad_front < d && pad_back < d))
        return fail("reflection_pad3d_f32: padding size should be less than the corresponding input dimension", info,
                    len);
    const int64_t od = d + pad_front + pad_back, oh = h + pad_top + pad_bottom, ow = w + pad_left + pad_right;
    const int64_t in_numel = n * c * d * h * w;
    const int64_t out_numel = n * c * od * oh * ow;
    // canUse32BitIndexMath(input_): max offset of the (contiguous) input below INT32_MAX
    if (in_numel > 2147483647LL) return fail("reflection_pad3d_f32: input must fit into 32-bit index math", info, len);
    if (overlaps(x, in_numel * 4, y, out_numel * 4)) return fail("reflection_pad3d_f32: y overlaps x", info, len);
    Accessor5<const float> input_packed{static_cast<const float*>(x), {n, c, d, h, w}, {c * d * h * w, d * h * w, h * w, w, 1}};
    Accessor5<float> output_packed{static_cast<float*>(y), {n, c, od, oh, ow}, {c * od * oh * ow, od * oh * ow, oh * ow, ow, 1}};
    const cudaStream_t s = static_cast<cudaStream_t>(stream);

    int64_t output_plane_size = od * oh * ow;
    int64_t size_y = c;
    int64_t size_z = n;
    dim3 block_size(output_plane_size > 256 ? 256 : output_plane_size);

    for (int64_t block_y = 0; block_y < size_y; block_y += 65535) {
        int64_t block_y_size = size_y - block_y < 65535 ? size_y - block_y : 65535;
        for (int64_t block_z = 0; block_z < size_z; block_z += 65535) {
            int64_t block_z_size = size_z - block_z < 65535 ? size_z - block_z : 65535;

            dim3 grid_size(static_cast<unsigned>((output_plane_size + 255) / 256), static_cast<unsigned>(block_y_size),
                           static_cast<unsigned>(block_z_size));

            reflection_pad3d_out_kernel<float><<<grid_size, block_size, 0, s>>>(
                input_packed, output_packed, pad_left, pad_top, pad_front, block_y, block_z);
            if (report(cudaGetLastError(), "reflection_pad3d_f32", info, len)) return 1;
        }
    }
    return 0;
}

}  // extern "C"
