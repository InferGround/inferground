/*
 * H3 device kernels: the norm family, RoPE, the activation/modulation ops, the row ops,
 * the rank-1 row-broadcast bias add and the two dtype boundary casts (P6.1 steps 2b-2e and
 * 4a).
 *
 * Provenance, stated the way this line requires it. The host reference is this line's own
 * `mxh3_engine::dit::norm` (`rms_norm_rows` / `per_head_norm`, itself a port of upstream
 * `minimax_h3.cpp:49-59` and `:256-261`), and the upstream SHIPPED device forward routes the
 * same step to `vt::RmsNorm` (`scripts/mxh3/upstream/cpp/minimax_h3_device.cpp:1-27`, the
 * mapping table). `vt` is upstream's own runtime and is not available here, so this file is
 * the H3 line's own equivalent, authored against the host reference's arithmetic order.
 *
 * The one documented divergence is the ACCUMULATOR, and it is a flag rather than a choice:
 * the upstream device path is explicit that its shared `vt::RmsNorm` reduces in f32 where the
 * CPU reference accumulates in double, and that this is why the device path is deliberately
 * NOT bit-identical to the CPU one (`cpp/minimax_h3.h:1714-1721`). This kernel therefore
 * implements BOTH: `fp64_accum != 0` reproduces the host reference exactly (and is what the
 * separable "reduction order" arm uses), while `fp64_accum == 0` is the upstream device shape.
 * A gate that compared only one of them would either overclaim or hide the divergence.
 *
 * The epilogue association is the host's, left to right: `dst = src * inv * weight`, with
 * `inv` narrowed to f32 ONCE before it is used, exactly as `RmsNormRows` does.
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cstdio>
#include <string>

namespace {

/// One block per row; the reduction tree needs a power-of-two thread count.
constexpr int kBlock = 256;

void set_info(char* info, int info_len, const std::string& text) {
    if (info == nullptr || info_len <= 0) {
        return;
    }
    std::snprintf(info, static_cast<size_t>(info_len), "%s", text.c_str());
}

/// Loading a stored value as the f32 the arithmetic happens in.
template <typename T>
struct Load;
template <>
struct Load<float> {
    static __device__ __forceinline__ float get(float value) { return value; }
};
template <>
struct Load<__nv_bfloat16> {
    static __device__ __forceinline__ float get(__nv_bfloat16 value) { return __bfloat162float(value); }
};

/// Narrowing the f32 result back to the stored type (round-to-nearest-even for bf16).
template <typename T>
struct Store;
template <>
struct Store<float> {
    static __device__ __forceinline__ float put(float value) { return value; }
};
template <>
struct Store<__nv_bfloat16> {
    static __device__ __forceinline__ __nv_bfloat16 put(float value) { return __float2bfloat16_rn(value); }
};

/// `out[row, i] = x[row, i] * inv(row) * w[i]` with `inv = 1 / sqrt(mean(x^2) + eps)`.
template <typename T, typename Acc>
__global__ void rms_norm_rows_kernel(const T* __restrict__ x,
                                     const T* __restrict__ w,
                                     T* __restrict__ out,
                                     long long rows,
                                     long long width,
                                     double eps) {
    const long long row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const T* xr = x + row * width;
    Acc sum_squares = Acc(0);
    for (long long i = threadIdx.x; i < width; i += kBlock) {
        const Acc value = Acc(Load<T>::get(xr[i]));
        sum_squares += value * value;
    }
    __shared__ Acc partial[kBlock];
    partial[threadIdx.x] = sum_squares;
    __syncthreads();
    for (int stride = kBlock / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            partial[threadIdx.x] += partial[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const Acc mean = partial[0] / Acc(width);
    const float inv = static_cast<float>(Acc(1) / sqrt(mean + Acc(eps)));
    T* orow = out + row * width;
    for (long long i = threadIdx.x; i < width; i += kBlock) {
        const float value = Load<T>::get(xr[i]);
        const float weight = Load<T>::get(w[i]);
        orow[i] = Store<T>::put(value * inv * weight);
    }
}

/// `out[row, i] = ((x[row, i] - mean(row)) * inv(row)) * w[i] + b[i]`, with
/// `mean = sum(x)/width` and the BIASED `inv = 1 / sqrt(sum((x - mean)^2)/width + eps)`.
///
/// Same structure as `rms_norm_rows_kernel` above -- one block per row, the same reduction
/// tree, the `Acc` template's fp64/f32 selectable accumulator, `inv` narrowed to f32 ONCE
/// before the epilogue -- plus a mean subtraction and a bias, and a SECOND reduction for the
/// variance. `fp64_accum != 0` is the fp64 accumulation all three host
/// `layer_norm_last_dim` baselines share; `0` is `encoder::vision`'s `f32_accumulate` band.
/// The epilogue association is the host's, left to right: `dst = ((src - mean) * inv) * w + b`.
///
/// `out` may alias `x`: the variance pass reads the whole row, and the `__syncthreads()`
/// that publishes its partials guarantees every thread has finished reading the row before
/// any thread's epilogue runs; each thread's epilogue only reads and writes its own element.
template <typename T, typename Acc>
__global__ void layer_norm_rows_kernel(const T* __restrict__ x,
                                       const T* __restrict__ w,
                                       const T* __restrict__ b,
                                       T* __restrict__ out,
                                       long long rows,
                                       long long width,
                                       double eps) {
    const long long row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const T* xr = x + row * width;
    __shared__ Acc partial[kBlock];
    Acc sum = Acc(0);
    for (long long i = threadIdx.x; i < width; i += kBlock) {
        sum += Acc(Load<T>::get(xr[i]));
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = kBlock / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            partial[threadIdx.x] += partial[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const Acc mean = partial[0] / Acc(width);
    __syncthreads();  // every thread has read `partial[0]`; the buffer is reused below
    Acc var_sum = Acc(0);
    for (long long i = threadIdx.x; i < width; i += kBlock) {
        const Acc centred = Acc(Load<T>::get(xr[i])) - mean;
        var_sum += centred * centred;
    }
    partial[threadIdx.x] = var_sum;
    __syncthreads();
    for (int stride = kBlock / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            partial[threadIdx.x] += partial[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const Acc var = partial[0] / Acc(width);
    const Acc inv = Acc(1) / sqrt(var + Acc(eps));
    // The epilogue stays in `Acc` and narrows ONCE, matching `vae::vit3d::layer_norm_last_dim`
    // (`vit3d.rs:686-699`), whose f64 branch computes
    // `((x as f64 - mean) * inv * w as f64 + b as f64) as f32` with `inv` still f64.
    //
    // This deliberately DIFFERS from `rms_norm_rows_kernel`, which narrows `inv` to f32 and
    // runs an f32 epilogue. That is right there because the host `rms_norm_rows` also stores
    // `inv` as f32 (`dit/norm.rs:166`) and applies it in f32 (`apply_inv_rms`) -- which is
    // exactly why its fp64 arm measures bit-exact. Here the host baseline keeps f64, so a
    // narrowed epilogue would report a self-inflicted ~1e-7 residual where the design intends a
    // single pinned formula, and a residual that size would hide a real regression. With
    // `Acc = f64` this mirrors the host expression; with `Acc = f32` it degenerates to the f32
    // band, which is the ungated known-different arm.
    T* orow = out + row * width;
    for (long long i = threadIdx.x; i < width; i += kBlock) {
        const Acc value = Acc(Load<T>::get(xr[i]));
        const Acc weight = Acc(Load<T>::get(w[i]));
        const Acc bias = Acc(Load<T>::get(b[i]));
        orow[i] = Store<T>::put(static_cast<float>((value - mean) * inv * weight + bias));
    }
}

/// The STRIDED per-head RMSNorm: one block per HEAD-ROW.
///
/// `out`/`x` are the q or k section of the fused PackedQkv buffer, addressed as
/// `base + row * row_stride + head * head_stride + d`. The existing `rms_norm_rows_kernel`
/// is the `head_stride == head_dim && row_stride == heads * head_dim` case of this one, so
/// the contiguous path keeps its own kernel and this variant changes no arithmetic:
/// same reduction tree, same `inv` narrowing, same left-to-right epilogue.
///
/// `out` may alias `x`: each block owns exactly one head-row (its `(row, head)` pair is read
/// by no other block), the reduction reads the row before the epilogue writes it, and every
/// thread's epilogue read/write is the same element, so an in-place call is exact.
template <typename T, typename Acc>
__global__ void per_head_norm_strided_kernel(const T* __restrict__ x,
                                             const T* __restrict__ w,
                                             T* __restrict__ out,
                                             long long rows,
                                             long long heads,
                                             long long head_dim,
                                             long long head_stride,
                                             long long row_stride,
                                             double eps) {
    const long long head_row = blockIdx.x;
    const long long total = rows * heads;
    if (head_row >= total) {
        return;
    }
    const long long row = head_row / heads;
    const long long head = head_row % heads;
    const long long base = row * row_stride + head * head_stride;
    const T* xr = x + base;
    Acc sum_squares = Acc(0);
    for (long long i = threadIdx.x; i < head_dim; i += kBlock) {
        const Acc value = Acc(Load<T>::get(xr[i]));
        sum_squares += value * value;
    }
    __shared__ Acc partial[kBlock];
    partial[threadIdx.x] = sum_squares;
    __syncthreads();
    for (int stride = kBlock / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            partial[threadIdx.x] += partial[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const Acc mean = partial[0] / Acc(head_dim);
    const float inv = static_cast<float>(Acc(1) / sqrt(mean + Acc(eps)));
    T* orow = out + base;
    for (long long i = threadIdx.x; i < head_dim; i += kBlock) {
        const float value = Load<T>::get(xr[i]);
        const float weight = Load<T>::get(w[i]);
        orow[i] = Store<T>::put(value * inv * weight);
    }
}

/// Shared argument checking and error reporting for every launcher.
bool check_launch(const void* x, const void* w, void* out, long long rows, long long width, const char* name, char* info, int info_len) {
    if (x == nullptr || w == nullptr || out == nullptr) {
        set_info(info, info_len, std::string(name) + ": null pointer");
        return false;
    }
    if (rows <= 0 || width <= 0) {
        set_info(info, info_len, std::string(name) + ": rows/width must be positive");
        return false;
    }
    if (width > (1LL << 40)) {
        set_info(info, info_len, std::string(name) + ": width is implausibly large");
        return false;
    }
    return true;
}


/// NeoX `rotate_half` over a precomputed `[rows, rot_dim]` cos/sin cache.
///
/// `x`/`out` are `[rows, heads, head_dim]`. Only the first `rot_dim` dims of each head
/// rotate; the rest are copied through UNCHANGED (the host reference does not write them at
/// all, so a separate output buffer must carry them). `out` may alias `x`: every rotated
/// pair is read before either element is written, and the pass-through range never overlaps
/// the rotated one.
template <typename T>
__global__ void rope_from_cache_kernel(T* __restrict__ out,
                                       const T* __restrict__ x,
                                       const float* __restrict__ cos_tab,
                                       const float* __restrict__ sin_tab,
                                       long long rows,
                                       long long heads,
                                       long long head_dim,
                                       long long rot_dim) {
    const long long half = rot_dim / 2;
    const long long pairs = rows * heads * half;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    long long global = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    for (long long p = global; p < pairs; p += stride) {
        const long long i = p % half;
        const long long rh = p / half;      // row * heads + head
        const long long row = rh / heads;
        const long long base = rh * head_dim;
        const float cos_lo = cos_tab[row * rot_dim + i];
        const float sin_lo = sin_tab[row * rot_dim + i];
        const float cos_hi = cos_tab[row * rot_dim + i + half];
        const float sin_hi = sin_tab[row * rot_dim + i + half];
        const float lo = Load<T>::get(x[base + i]);
        const float hi = Load<T>::get(x[base + i + half]);
        out[base + i] = Store<T>::put(lo * cos_lo - hi * sin_lo);
        out[base + i + half] = Store<T>::put(hi * cos_hi + lo * sin_hi);
    }
    const long long tail = head_dim - rot_dim;
    const long long copies = rows * heads * tail;
    for (long long q = global; q < copies; q += stride) {
        const long long d = rot_dim + (q % tail);
        const long long rh = q / tail;
        const long long base = rh * head_dim;
        out[base + d] = x[base + d];
    }
}

/// The STRIDED shape of `rope_from_cache_kernel`: the same NeoX
/// `rotate_half` over the same `[rows, rot_dim]` cos/sin cache, but the `(row, head)` pair
/// is addressed as `row * row_stride + head * head_stride` instead of the contiguous
/// `(row * heads + head) * head_dim`. Setting `head_stride = head_dim` and
/// `row_stride = heads * head_dim` reproduces the existing kernel element for element.
///
/// `out` may alias `x`: each `(row, head, i)` is handled by exactly one thread, and that
/// thread reads BOTH `x[base+i]` and `x[base+i+half]` before writing either, so in-place is
/// exact. The pass-through range `[rot_dim, head_dim)` never overlaps the rotated one.
template <typename T>
__global__ void rope_strided_kernel(T* __restrict__ out,
                                    const T* __restrict__ x,
                                    const float* __restrict__ cos_tab,
                                    const float* __restrict__ sin_tab,
                                    long long rows,
                                    long long heads,
                                    long long head_dim,
                                    long long rot_dim,
                                    long long head_stride,
                                    long long row_stride) {
    const long long half = rot_dim / 2;
    const long long pairs = rows * heads * half;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    long long global = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    for (long long p = global; p < pairs; p += stride) {
        const long long i = p % half;
        const long long rh = p / half;      // row * heads + head
        const long long row = rh / heads;
        const long long head = rh % heads;
        const long long base = row * row_stride + head * head_stride;
        const float cos_lo = cos_tab[row * rot_dim + i];
        const float sin_lo = sin_tab[row * rot_dim + i];
        const float cos_hi = cos_tab[row * rot_dim + i + half];
        const float sin_hi = sin_tab[row * rot_dim + i + half];
        const float lo = Load<T>::get(x[base + i]);
        const float hi = Load<T>::get(x[base + i + half]);
        out[base + i] = Store<T>::put(lo * cos_lo - hi * sin_lo);
        out[base + i + half] = Store<T>::put(hi * cos_hi + lo * sin_hi);
    }
    const long long tail = head_dim - rot_dim;
    const long long copies = rows * heads * tail;
    for (long long q = global; q < copies; q += stride) {
        const long long d = rot_dim + (q % tail);
        const long long rh = q / tail;
        const long long row = rh / heads;
        const long long head = rh % heads;
        const long long base = row * row_stride + head * head_stride;
        out[base + d] = x[base + d];
    }
}


/// `Silu(x) = x / (1 + exp(-x))` (`minimax_h3.cpp:78`), elementwise.
template <typename T>
__global__ void silu_kernel(T* __restrict__ out, const T* __restrict__ x, long long count) {
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        const float v = Load<T>::get(x[i]);
        out[i] = Store<T>::put(v / (1.0f + expf(-v)));
    }
}

/// `MlpForward`'s middle step: `out[r, i] = Silu(src[r, i]) * src[r, ffn + i]`
/// (`minimax_h3.cpp:294-311`), gate in the first half of the fused row.
template <typename T>
__global__ void silu_and_mul_kernel(T* __restrict__ out,
                                    const T* __restrict__ x,
                                    long long rows,
                                    long long ffn) {
    const long long count = rows * ffn;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        const long long r = i / ffn;
        const long long k = i % ffn;
        const long long base = r * 2 * ffn;
        const float gate = Load<T>::get(x[base + k]);
        const float up = Load<T>::get(x[base + ffn + k]);
        out[i] = Store<T>::put((gate / (1.0f + expf(-gate))) * up);
    }
}

/// `ModulateScaleShift` (`minimax_h3.cpp:160-171`): in place,
/// `dst[i] = dst[i] * (1 + scale[idx][i]) + shift[idx][i]` with `idx = indices[r]`.
///
/// The index is a ROW of the modulation table, not the rank's local row: the host reference
/// asserts `idx >= 0` and slices, so an out-of-range index is a loud host failure. On the
/// device the caller must have validated the table (see `ops::checked_modulation_indices`),
/// which is where the `combined` table is built, so this kernel does not re-check per row.
template <typename T>
__global__ void modulate_scale_shift_kernel(T* __restrict__ x,
                                            const T* __restrict__ scale,
                                            const T* __restrict__ shift,
                                            const long long* __restrict__ indices,
                                            long long rows,
                                            long long width) {
    const long long count = rows * width;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        const long long r = i / width;
        const long long k = i % width;
        const long long idx = indices[r];
        const float s = Load<T>::get(scale[idx * width + k]);
        const float h = Load<T>::get(shift[idx * width + k]);
        const float v = Load<T>::get(x[i]);
        x[i] = Store<T>::put(v * (1.0f + s) + h);
    }
}

/// `ModulateGate` (`minimax_h3.cpp:173-182`): in place,
/// `residual[i] += gate[idx][i] * other[r][i]` with `idx = indices[r]`.
template <typename T>
__global__ void modulate_gate_kernel(T* __restrict__ residual,
                                     const T* __restrict__ gate,
                                     const T* __restrict__ other,
                                     const long long* __restrict__ indices,
                                     long long rows,
                                     long long width) {
    const long long count = rows * width;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        const long long r = i / width;
        const long long k = i % width;
        const long long idx = indices[r];
        const float g = Load<T>::get(gate[idx * width + k]);
        const float o = Load<T>::get(other[i]);
        const float v = Load<T>::get(residual[i]);
        residual[i] = Store<T>::put(v + g * o);
    }
}


/// Row gather: `out[i, :] = x[rows_idx[i], :]` (`vt::IndexSelect`'s shape; the host equivalent is
/// `dit::sp::gather_selected_rows`, whose single-shard case this is).
template <typename T>
__global__ void row_gather_kernel(T* __restrict__ out,
                                  const T* __restrict__ x,
                                  const long long* __restrict__ rows_idx,
                                  long long count,
                                  long long width) {
    const long long total = count * width;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
        const long long slot = i / width;
        const long long k = i % width;
        out[i] = x[rows_idx[slot] * width + k];
    }
}

/// The final layer's mask zeroing (`select_sharded_output`'s `keep == 0` branch): a gathered
/// output row whose `update_mask` entry is zero is written as exact zeros, in place.
template <typename T>
__global__ void row_mask_zero_kernel(T* __restrict__ x,
                                     const long long* __restrict__ keep,
                                     long long rows,
                                     long long width) {
    const long long total = rows * width;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
        if (keep[i / width] == 0) {
            x[i] = Store<T>::put(0.0f);
        }
    }
}

/// Plain elementwise `out = a + b` (`vt::Add`): the refiner's ungated residual path
/// (`dit/refiner.rs`, `out[i] += mlp[i]`), which is NOT the AdaLN-gated add.
template <typename T>
__global__ void add_kernel(T* __restrict__ out,
                           const T* __restrict__ a,
                           const T* __restrict__ b,
                           long long count) {
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        out[i] = Store<T>::put(Load<T>::get(a[i]) + Load<T>::get(b[i]));
    }
}

/// Rank-1 row-broadcast bias add: `out[r, i] = x[r, i] + bias[i]` for `r in 0..rows`,
/// `i in 0..width` -- the `nn.Linear` bias term upstream keeps OUT of the GEMM
/// (`minimax_h3_device.cpp:181-183`, `vt::Add(d.q, o, o, *bias)`).
///
/// The bias is indexed by the COLUMN: `bias[i]`, never `bias[r]`, so its length is `width`.
/// `out` may alias `x`: every thread reads `x[i]` and `bias[i % width]` before it writes
/// `out[i]`, and no thread depends on another thread's output, so the in-place
/// `vt::Add(d.q, o, o, *bias)` shape is safe.
template <typename T>
__global__ void add_row_broadcast_kernel(T* __restrict__ out,
                                         const T* __restrict__ x,
                                         const T* __restrict__ bias,
                                         long long rows,
                                         long long width) {
    const long long count = rows * width;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        out[i] = Store<T>::put(Load<T>::get(x[i]) + Load<T>::get(bias[i % width]));
    }
}

/// The C4 boundary cast out of an fp32 island: f32 -> bf16 with round-to-nearest-even.
///
/// `__float2bfloat16_rn` is the intrinsic that matches the host baseline
/// `mxh3_engine::dit::dtype::round_bf16` for every FINITE value and for +/-inf; the two
/// deliberately differ on NaN (the host masks the low 16 bits, the intrinsic canonicalises).
/// The full correspondence is written out in `src/ops.rs`'s `cast_f32_bf16` doc comment.
__global__ void cast_f32_bf16_kernel(__nv_bfloat16* __restrict__ out,
                                     const float* __restrict__ x,
                                     long long count) {
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        out[i] = __float2bfloat16_rn(x[i]);
    }
}

/// The C4 boundary cast into an fp32 island: bf16 -> f32, exact for every input.
__global__ void cast_bf16_f32_kernel(float* __restrict__ out,
                                     const __nv_bfloat16* __restrict__ x,
                                     long long count) {
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        out[i] = __bfloat162float(x[i]);
    }
}

}  // namespace

extern "C" {

/// f32 rows with a selectable accumulator: `fp64_accum != 0` = the host reference's fp64
/// variance, `0` = the upstream device path's f32 reduction.
int mxh3_rms_norm_launch_f32(void* stream,
                             const float* x,
                             const float* w,
                             float* out,
                             long long rows,
                             long long width,
                             double eps,
                             int fp64_accum,
                             char* info,
                             int info_len) {
    if (!check_launch(x, w, out, rows, width, "mxh3_rms_norm_launch_f32", info, info_len)) {
        return 1;
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (fp64_accum != 0) {
        rms_norm_rows_kernel<float, double><<<static_cast<unsigned>(rows), kBlock, 0, s>>>(x, w, out, rows, width, eps);
    } else {
        rms_norm_rows_kernel<float, float><<<static_cast<unsigned>(rows), kBlock, 0, s>>>(x, w, out, rows, width, eps);
    }
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        set_info(info, info_len, std::string("mxh3_rms_norm_launch_f32: ") + cudaGetErrorString(status));
        return 1;
    }
    return 0;
}

/// bf16 rows with an f32 accumulator: the production device shape.
int mxh3_rms_norm_launch_bf16(void* stream,
                              const void* x,
                              const void* w,
                              void* out,
                              long long rows,
                              long long width,
                              double eps,
                              int fp64_accum,
                              char* info,
                              int info_len) {
    if (!check_launch(x, w, out, rows, width, "mxh3_rms_norm_launch_bf16", info, info_len)) {
        return 1;
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const __nv_bfloat16* xb = static_cast<const __nv_bfloat16*>(x);
    const __nv_bfloat16* wb = static_cast<const __nv_bfloat16*>(w);
    __nv_bfloat16* ob = static_cast<__nv_bfloat16*>(out);
    if (fp64_accum != 0) {
        rms_norm_rows_kernel<__nv_bfloat16, double><<<static_cast<unsigned>(rows), kBlock, 0, s>>>(xb, wb, ob, rows, width, eps);
    } else {
        rms_norm_rows_kernel<__nv_bfloat16, float><<<static_cast<unsigned>(rows), kBlock, 0, s>>>(xb, wb, ob, rows, width, eps);
    }
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        set_info(info, info_len, std::string("mxh3_rms_norm_launch_bf16: ") + cudaGetErrorString(status));
        return 1;
    }
    return 0;
}

/// bf16 LayerNorm rows with a selectable accumulator: `fp64_accum != 0` is the fp64
/// mean/variance all three host `layer_norm_last_dim` baselines share, `0` is
/// `encoder::vision`'s f32 accumulation band.
///
/// `bias` is REQUIRED (the caller passes `width` zeros when the model has no bias), so there
/// is no null-bias branch: a dropped bias must be a caller-visible mistake, not a silent
/// arithmetic change. `rows` is the grid's x dimension, so it carries the same explicit
/// grid-limit guard the strided launcher does.
int mxh3_layer_norm_launch_bf16(void* stream,
                                const void* x,
                                const void* w,
                                const void* b,
                                void* out,
                                long long rows,
                                long long width,
                                double eps,
                                int fp64_accum,
                                char* info,
                                int info_len) {
    if (b == nullptr) {
        set_info(info, info_len, "mxh3_layer_norm_launch_bf16: null bias pointer (pass width zeros when the model has no bias)");
        return 1;
    }
    if (!check_launch(x, w, out, rows, width, "mxh3_layer_norm_launch_bf16", info, info_len)) {
        return 1;
    }
    if (rows > 2147483647LL) {
        set_info(info, info_len, "mxh3_layer_norm_launch_bf16: rows exceeds the grid limit");
        return 1;
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const __nv_bfloat16* xb = static_cast<const __nv_bfloat16*>(x);
    const __nv_bfloat16* wb = static_cast<const __nv_bfloat16*>(w);
    const __nv_bfloat16* bb = static_cast<const __nv_bfloat16*>(b);
    __nv_bfloat16* ob = static_cast<__nv_bfloat16*>(out);
    const unsigned grid = static_cast<unsigned>(rows);
    if (fp64_accum != 0) {
        layer_norm_rows_kernel<__nv_bfloat16, double><<<grid, kBlock, 0, s>>>(xb, wb, bb, ob, rows, width, eps);
    } else {
        layer_norm_rows_kernel<__nv_bfloat16, float><<<grid, kBlock, 0, s>>>(xb, wb, bb, ob, rows, width, eps);
    }
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        set_info(info, info_len, std::string("mxh3_layer_norm_launch_bf16: ") + cudaGetErrorString(status));
        return 1;
    }
    return 0;
}

/// Shape / overlap checking shared by the two strided q/k variants.
///
/// The Rust `checked_per_head_norm_strided_shape` / `checked_rope_strided_shape` are the
/// authority on "does this addressing fit the buffer" (they know the element count); this
/// only enforces the shape and the `head_stride >= head_dim` precondition, so a wrong stride
/// stays a named refusal even if a caller bypasses the Rust wrapper.
static bool h3_check_strided(long long rows,
                             long long heads,
                             long long head_dim,
                             long long head_stride,
                             long long row_stride,
                             const char* name,
                             char* info,
                             int info_len) {
    if (rows <= 0 || heads <= 0 || head_dim <= 0 || head_stride <= 0 || row_stride <= 0) {
        set_info(info, info_len, std::string(name) + ": rows/heads/head_dim/head_stride/row_stride must be positive");
        return false;
    }
    if (head_stride < head_dim) {
        set_info(info, info_len, std::string(name) + ": head_stride must be >= head_dim");
        return false;
    }
    return true;
}

/// The STRIDED bf16 per-head q/k norm: the q or k section of the
/// fused PackedQkv buffer is normalised IN PLACE, addressed as
/// `base + row * row_stride + head * head_stride + d`. `out` may alias `x`.
int mxh3_per_head_norm_strided_launch_bf16(void* stream,
                                           const void* x,
                                           const void* w,
                                           void* out,
                                           long long rows,
                                           long long heads,
                                           long long head_dim,
                                           long long head_stride,
                                           long long row_stride,
                                           double eps,
                                           int fp64_accum,
                                           char* info,
                                           int info_len) {
    if (x == nullptr || w == nullptr || out == nullptr) {
        set_info(info, info_len, "mxh3_per_head_norm_strided_launch_bf16: null pointer");
        return 1;
    }
    if (!h3_check_strided(rows, heads, head_dim, head_stride, row_stride,
                          "mxh3_per_head_norm_strided_launch_bf16", info, info_len)) {
        return 1;
    }
    const long long head_rows = rows * heads;
    if (head_rows > 2147483647LL) {
        set_info(info, info_len, "mxh3_per_head_norm_strided_launch_bf16: rows*heads exceeds the grid limit");
        return 1;
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const __nv_bfloat16* xb = static_cast<const __nv_bfloat16*>(x);
    const __nv_bfloat16* wb = static_cast<const __nv_bfloat16*>(w);
    __nv_bfloat16* ob = static_cast<__nv_bfloat16*>(out);
    const unsigned grid = static_cast<unsigned>(head_rows);
    if (fp64_accum != 0) {
        per_head_norm_strided_kernel<__nv_bfloat16, double><<<grid, kBlock, 0, s>>>(
            xb, wb, ob, rows, heads, head_dim, head_stride, row_stride, eps);
    } else {
        per_head_norm_strided_kernel<__nv_bfloat16, float><<<grid, kBlock, 0, s>>>(
            xb, wb, ob, rows, heads, head_dim, head_stride, row_stride, eps);
    }
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        set_info(info, info_len, std::string("mxh3_per_head_norm_strided_launch_bf16: ") + cudaGetErrorString(status));
        return 1;
    }
    return 0;
}


/// `out = rope_from_cache(x)` in f32; `cos`/`sin` hold `[rows, rot_dim]` each.
int mxh3_rope_launch_f32(void* stream,
                         float* out,
                         const float* x,
                         const float* cos_tab,
                         const float* sin_tab,
                         long long rows,
                         long long heads,
                         long long head_dim,
                         long long rot_dim,
                         char* info,
                         int info_len) {
    if (out == nullptr || x == nullptr || cos_tab == nullptr || sin_tab == nullptr) {
        set_info(info, info_len, "mxh3_rope_launch_f32: null pointer");
        return 1;
    }
    if (rows <= 0 || heads <= 0 || head_dim <= 0 || rot_dim <= 0 || rot_dim > head_dim || (rot_dim % 2) != 0) {
        set_info(info, info_len, "mxh3_rope_launch_f32: rows/heads/head_dim/rot_dim out of range");
        return 1;
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const long long work = rows * heads * (rot_dim / 2);
    const int block = 256;
    const int grid = static_cast<int>((work + block - 1) / block);
    rope_from_cache_kernel<float><<<grid, block, 0, s>>>(out, x, cos_tab, sin_tab, rows, heads, head_dim, rot_dim);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        set_info(info, info_len, std::string("mxh3_rope_launch_f32: ") + cudaGetErrorString(status));
        return 1;
    }
    return 0;
}

/// The bf16 shape of the same op: bf16 values, f32 cache, f32 arithmetic, one narrowing.
int mxh3_rope_launch_bf16(void* stream,
                          void* out,
                          const void* x,
                          const float* cos_tab,
                          const float* sin_tab,
                          long long rows,
                          long long heads,
                          long long head_dim,
                          long long rot_dim,
                          char* info,
                          int info_len) {
    if (out == nullptr || x == nullptr || cos_tab == nullptr || sin_tab == nullptr) {
        set_info(info, info_len, "mxh3_rope_launch_bf16: null pointer");
        return 1;
    }
    if (rows <= 0 || heads <= 0 || head_dim <= 0 || rot_dim <= 0 || rot_dim > head_dim || (rot_dim % 2) != 0) {
        set_info(info, info_len, "mxh3_rope_launch_bf16: rows/heads/head_dim/rot_dim out of range");
        return 1;
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const long long work = rows * heads * (rot_dim / 2);
    const int block = 256;
    const int grid = static_cast<int>((work + block - 1) / block);
    rope_from_cache_kernel<__nv_bfloat16><<<grid, block, 0, s>>>(
        static_cast<__nv_bfloat16*>(out),
        static_cast<const __nv_bfloat16*>(x),
        cos_tab,
        sin_tab,
        rows,
        heads,
        head_dim,
        rot_dim);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        set_info(info, info_len, std::string("mxh3_rope_launch_bf16: ") + cudaGetErrorString(status));
        return 1;
    }
    return 0;
}

/// The STRIDED bf16 RoPE: the q or k section of the fused PackedQkv
/// buffer is rotated IN PLACE, addressed as `base + row * row_stride + head * head_stride + d`.
/// `out` may alias `x`.
int mxh3_rope_strided_launch_bf16(void* stream,
                                  void* out,
                                  const void* x,
                                  const float* cos_tab,
                                  const float* sin_tab,
                                  long long rows,
                                  long long heads,
                                  long long head_dim,
                                  long long rot_dim,
                                  long long head_stride,
                                  long long row_stride,
                                  char* info,
                                  int info_len) {
    if (out == nullptr || x == nullptr || cos_tab == nullptr || sin_tab == nullptr) {
        set_info(info, info_len, "mxh3_rope_strided_launch_bf16: null pointer");
        return 1;
    }
    if (!h3_check_strided(rows, heads, head_dim, head_stride, row_stride,
                          "mxh3_rope_strided_launch_bf16", info, info_len)) {
        return 1;
    }
    if (rot_dim <= 0 || rot_dim > head_dim || (rot_dim % 2) != 0) {
        set_info(info, info_len, "mxh3_rope_strided_launch_bf16: rot_dim must be a positive even number <= head_dim");
        return 1;
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const long long work = rows * heads * (rot_dim / 2);
    const int block = 256;
    const int grid = static_cast<int>((work + block - 1) / block);
    rope_strided_kernel<__nv_bfloat16><<<grid, block, 0, s>>>(
        static_cast<__nv_bfloat16*>(out),
        static_cast<const __nv_bfloat16*>(x),
        cos_tab,
        sin_tab,
        rows,
        heads,
        head_dim,
        rot_dim,
        head_stride,
        row_stride);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        set_info(info, info_len, std::string("mxh3_rope_strided_launch_bf16: ") + cudaGetErrorString(status));
        return 1;
    }
    return 0;
}


/// Grid size for `work` elements at 256 threads, clamped into `int` range.
static int h3_grid_for(long long work) {
    const long long block = 256;
    long long grid = (work + block - 1) / block;
    if (grid < 1) {
        grid = 1;
    }
    if (grid > 2147483647LL) {
        grid = 2147483647LL;
    }
    return static_cast<int>(grid);
}

static bool h3_ok_pointers(const void* a, const void* b, const void* c, const char* name, char* info, int info_len) {
    if (a == nullptr || b == nullptr || c == nullptr) {
        set_info(info, info_len, std::string(name) + ": null pointer");
        return false;
    }
    return true;
}

/// Elementwise `Silu` in f32.
int mxh3_silu_launch_f32(void* stream, float* out, const float* x, long long count, char* info, int info_len) {
    if (!h3_ok_pointers(out, x, out, "mxh3_silu_launch_f32", info, info_len) || count < 0) {
        set_info(info, info_len, "mxh3_silu_launch_f32: bad arguments");
        return 1;
    }
    silu_kernel<float><<<h3_grid_for(count), 256, 0, static_cast<cudaStream_t>(stream)>>>(out, x, count);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        set_info(info, info_len, std::string("mxh3_silu_launch_f32: ") + cudaGetErrorString(status));
        return 1;
    }
    return 0;
}

/// Elementwise `Silu` in bf16 (f32 arithmetic, one narrowing).
int mxh3_silu_launch_bf16(void* stream, void* out, const void* x, long long count, char* info, int info_len) {
    if (!h3_ok_pointers(out, x, out, "mxh3_silu_launch_bf16", info, info_len) || count < 0) {
        set_info(info, info_len, "mxh3_silu_launch_bf16: bad arguments");
        return 1;
    }
    silu_kernel<__nv_bfloat16><<<h3_grid_for(count), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(out), static_cast<const __nv_bfloat16*>(x), count);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        set_info(info, info_len, std::string("mxh3_silu_launch_bf16: ") + cudaGetErrorString(status));
        return 1;
    }
    return 0;
}

/// `silu(gate) * up` over a fused `[rows, 2*ffn]` row, f32.
int mxh3_silu_and_mul_launch_f32(void* stream, float* out, const float* x, long long rows, long long ffn, char* info, int info_len) {
    if (!h3_ok_pointers(out, x, out, "mxh3_silu_and_mul_launch_f32", info, info_len) || rows <= 0 || ffn <= 0) {
        set_info(info, info_len, "mxh3_silu_and_mul_launch_f32: rows/ffn must be positive");
        return 1;
    }
    silu_and_mul_kernel<float><<<h3_grid_for(rows * ffn), 256, 0, static_cast<cudaStream_t>(stream)>>>(out, x, rows, ffn);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        set_info(info, info_len, std::string("mxh3_silu_and_mul_launch_f32: ") + cudaGetErrorString(status));
        return 1;
    }
    return 0;
}

/// `silu(gate) * up` over a fused `[rows, 2*ffn]` row, bf16.
int mxh3_silu_and_mul_launch_bf16(void* stream, void* out, const void* x, long long rows, long long ffn, char* info, int info_len) {
    if (!h3_ok_pointers(out, x, out, "mxh3_silu_and_mul_launch_bf16", info, info_len) || rows <= 0 || ffn <= 0) {
        set_info(info, info_len, "mxh3_silu_and_mul_launch_bf16: rows/ffn must be positive");
        return 1;
    }
    silu_and_mul_kernel<__nv_bfloat16><<<h3_grid_for(rows * ffn), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(out), static_cast<const __nv_bfloat16*>(x), rows, ffn);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        set_info(info, info_len, std::string("mxh3_silu_and_mul_launch_bf16: ") + cudaGetErrorString(status));
        return 1;
    }
    return 0;
}

/// In-place AdaLN scale/shift, f32.
int mxh3_modulate_scale_shift_launch_f32(void* stream, float* x, const float* scale, const float* shift,
                                         const long long* indices, long long rows, long long width,
                                         char* info, int info_len) {
    if (!h3_ok_pointers(x, scale, shift, "mxh3_modulate_scale_shift_launch_f32", info, info_len) || indices == nullptr ||
        rows <= 0 || width <= 0) {
        set_info(info, info_len, "mxh3_modulate_scale_shift_launch_f32: rows/width must be positive");
        return 1;
    }
    modulate_scale_shift_kernel<float><<<h3_grid_for(rows * width), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, scale, shift, indices, rows, width);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        set_info(info, info_len, std::string("mxh3_modulate_scale_shift_launch_f32: ") + cudaGetErrorString(status));
        return 1;
    }
    return 0;
}

/// In-place AdaLN scale/shift, bf16.
int mxh3_modulate_scale_shift_launch_bf16(void* stream, void* x, const void* scale, const void* shift,
                                          const long long* indices, long long rows, long long width,
                                          char* info, int info_len) {
    if (!h3_ok_pointers(x, scale, shift, "mxh3_modulate_scale_shift_launch_bf16", info, info_len) || indices == nullptr ||
        rows <= 0 || width <= 0) {
        set_info(info, info_len, "mxh3_modulate_scale_shift_launch_bf16: rows/width must be positive");
        return 1;
    }
    modulate_scale_shift_kernel<__nv_bfloat16><<<h3_grid_for(rows * width), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(scale),
        static_cast<const __nv_bfloat16*>(shift),
        indices,
        rows,
        width);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        set_info(info, info_len, std::string("mxh3_modulate_scale_shift_launch_bf16: ") + cudaGetErrorString(status));
        return 1;
    }
    return 0;
}

/// In-place gated residual add, f32.
int mxh3_modulate_gate_launch_f32(void* stream, float* residual, const float* gate, const float* other,
                                  const long long* indices, long long rows, long long width,
                                  char* info, int info_len) {
    if (!h3_ok_pointers(residual, gate, other, "mxh3_modulate_gate_launch_f32", info, info_len) || indices == nullptr ||
        rows <= 0 || width <= 0) {
        set_info(info, info_len, "mxh3_modulate_gate_launch_f32: rows/width must be positive");
        return 1;
    }
    modulate_gate_kernel<float><<<h3_grid_for(rows * width), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        residual, gate, other, indices, rows, width);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        set_info(info, info_len, std::string("mxh3_modulate_gate_launch_f32: ") + cudaGetErrorString(status));
        return 1;
    }
    return 0;
}

/// In-place gated residual add, bf16.
int mxh3_modulate_gate_launch_bf16(void* stream, void* residual, const void* gate, const void* other,
                                   const long long* indices, long long rows, long long width,
                                   char* info, int info_len) {
    if (!h3_ok_pointers(residual, gate, other, "mxh3_modulate_gate_launch_bf16", info, info_len) || indices == nullptr ||
        rows <= 0 || width <= 0) {
        set_info(info, info_len, "mxh3_modulate_gate_launch_bf16: rows/width must be positive");
        return 1;
    }
    modulate_gate_kernel<__nv_bfloat16><<<h3_grid_for(rows * width), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(residual),
        static_cast<const __nv_bfloat16*>(gate),
        static_cast<const __nv_bfloat16*>(other),
        indices,
        rows,
        width);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        set_info(info, info_len, std::string("mxh3_modulate_gate_launch_bf16: ") + cudaGetErrorString(status));
        return 1;
    }
    return 0;
}


/// Row gather, f32.
int mxh3_row_gather_launch_f32(void* stream, float* out, const float* x, const long long* rows_idx,
                               long long count, long long width, char* info, int info_len) {
    if (out == nullptr || x == nullptr || rows_idx == nullptr) {
        set_info(info, info_len, "mxh3_row_gather_launch_f32: null pointer");
        return 1;
    }
    if (count <= 0 || width <= 0) {
        set_info(info, info_len, "mxh3_row_gather_launch_f32: count/width must be positive");
        return 1;
    }
    row_gather_kernel<float><<<h3_grid_for(count * width), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        out, x, rows_idx, count, width);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        set_info(info, info_len, std::string("mxh3_row_gather_launch_f32: ") + cudaGetErrorString(status));
        return 1;
    }
    return 0;
}

/// Row gather, bf16.
int mxh3_row_gather_launch_bf16(void* stream, void* out, const void* x, const long long* rows_idx,
                                long long count, long long width, char* info, int info_len) {
    if (out == nullptr || x == nullptr || rows_idx == nullptr) {
        set_info(info, info_len, "mxh3_row_gather_launch_bf16: null pointer");
        return 1;
    }
    if (count <= 0 || width <= 0) {
        set_info(info, info_len, "mxh3_row_gather_launch_bf16: count/width must be positive");
        return 1;
    }
    row_gather_kernel<__nv_bfloat16><<<h3_grid_for(count * width), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(out), static_cast<const __nv_bfloat16*>(x), rows_idx, count, width);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        set_info(info, info_len, std::string("mxh3_row_gather_launch_bf16: ") + cudaGetErrorString(status));
        return 1;
    }
    return 0;
}

/// Final-layer mask zeroing, f32.
int mxh3_row_mask_zero_launch_f32(void* stream, float* x, const long long* keep, long long rows,
                                  long long width, char* info, int info_len) {
    if (x == nullptr || keep == nullptr) {
        set_info(info, info_len, "mxh3_row_mask_zero_launch_f32: null pointer");
        return 1;
    }
    if (rows <= 0 || width <= 0) {
        set_info(info, info_len, "mxh3_row_mask_zero_launch_f32: rows/width must be positive");
        return 1;
    }
    row_mask_zero_kernel<float><<<h3_grid_for(rows * width), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, keep, rows, width);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        set_info(info, info_len, std::string("mxh3_row_mask_zero_launch_f32: ") + cudaGetErrorString(status));
        return 1;
    }
    return 0;
}

/// Final-layer mask zeroing, bf16.
int mxh3_row_mask_zero_launch_bf16(void* stream, void* x, const long long* keep, long long rows,
                                   long long width, char* info, int info_len) {
    if (x == nullptr || keep == nullptr) {
        set_info(info, info_len, "mxh3_row_mask_zero_launch_bf16: null pointer");
        return 1;
    }
    if (rows <= 0 || width <= 0) {
        set_info(info, info_len, "mxh3_row_mask_zero_launch_bf16: rows/width must be positive");
        return 1;
    }
    row_mask_zero_kernel<__nv_bfloat16><<<h3_grid_for(rows * width), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(x), keep, rows, width);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        set_info(info, info_len, std::string("mxh3_row_mask_zero_launch_bf16: ") + cudaGetErrorString(status));
        return 1;
    }
    return 0;
}

/// Plain elementwise add, f32.
int mxh3_add_launch_f32(void* stream, float* out, const float* a, const float* b, long long count,
                        char* info, int info_len) {
    if (out == nullptr || a == nullptr || b == nullptr) {
        set_info(info, info_len, "mxh3_add_launch_f32: null pointer");
        return 1;
    }
    if (count <= 0) {
        set_info(info, info_len, "mxh3_add_launch_f32: count must be positive");
        return 1;
    }
    add_kernel<float><<<h3_grid_for(count), 256, 0, static_cast<cudaStream_t>(stream)>>>(out, a, b, count);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        set_info(info, info_len, std::string("mxh3_add_launch_f32: ") + cudaGetErrorString(status));
        return 1;
    }
    return 0;
}

/// Plain elementwise add, bf16.
int mxh3_add_launch_bf16(void* stream, void* out, const void* a, const void* b, long long count,
                         char* info, int info_len) {
    if (out == nullptr || a == nullptr || b == nullptr) {
        set_info(info, info_len, "mxh3_add_launch_bf16: null pointer");
        return 1;
    }
    if (count <= 0) {
        set_info(info, info_len, "mxh3_add_launch_bf16: count must be positive");
        return 1;
    }
    add_kernel<__nv_bfloat16><<<h3_grid_for(count), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(out), static_cast<const __nv_bfloat16*>(a), static_cast<const __nv_bfloat16*>(b), count);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        set_info(info, info_len, std::string("mxh3_add_launch_bf16: ") + cudaGetErrorString(status));
        return 1;
    }
    return 0;
}

/// Rank-1 row-broadcast bias add, f32; `out` may alias `x`.
int mxh3_add_row_broadcast_launch_f32(void* stream, float* out, const float* x, const float* bias,
                                      long long rows, long long width, char* info, int info_len) {
    if (out == nullptr || x == nullptr || bias == nullptr) {
        set_info(info, info_len, "mxh3_add_row_broadcast_launch_f32: null pointer");
        return 1;
    }
    if (rows <= 0 || width <= 0) {
        set_info(info, info_len, "mxh3_add_row_broadcast_launch_f32: rows/width must be positive");
        return 1;
    }
    add_row_broadcast_kernel<float><<<h3_grid_for(rows * width), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        out, x, bias, rows, width);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        set_info(info, info_len, std::string("mxh3_add_row_broadcast_launch_f32: ") + cudaGetErrorString(status));
        return 1;
    }
    return 0;
}

/// Rank-1 row-broadcast bias add, bf16; `out` may alias `x`.
int mxh3_add_row_broadcast_launch_bf16(void* stream, void* out, const void* x, const void* bias,
                                       long long rows, long long width, char* info, int info_len) {
    if (out == nullptr || x == nullptr || bias == nullptr) {
        set_info(info, info_len, "mxh3_add_row_broadcast_launch_bf16: null pointer");
        return 1;
    }
    if (rows <= 0 || width <= 0) {
        set_info(info, info_len, "mxh3_add_row_broadcast_launch_bf16: rows/width must be positive");
        return 1;
    }
    add_row_broadcast_kernel<__nv_bfloat16><<<h3_grid_for(rows * width), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(out), static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(bias), rows, width);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        set_info(info, info_len, std::string("mxh3_add_row_broadcast_launch_bf16: ") + cudaGetErrorString(status));
        return 1;
    }
    return 0;
}

/// f32 -> bf16 round-to-nearest-even, the C4 boundary cast out of an fp32 island.
int mxh3_cast_f32_bf16_launch(void* stream, void* out, const float* x, long long count,
                              char* info, int info_len) {
    if (out == nullptr || x == nullptr) {
        set_info(info, info_len, "mxh3_cast_f32_bf16_launch: null pointer");
        return 1;
    }
    if (count <= 0) {
        set_info(info, info_len, "mxh3_cast_f32_bf16_launch: count must be positive");
        return 1;
    }
    cast_f32_bf16_kernel<<<h3_grid_for(count), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(out), x, count);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        set_info(info, info_len, std::string("mxh3_cast_f32_bf16_launch: ") + cudaGetErrorString(status));
        return 1;
    }
    return 0;
}

/// bf16 -> f32 exact widening, the C4 boundary cast into an fp32 island.
int mxh3_cast_bf16_f32_launch(void* stream, float* out, const void* x, long long count,
                              char* info, int info_len) {
    if (out == nullptr || x == nullptr) {
        set_info(info, info_len, "mxh3_cast_bf16_f32_launch: null pointer");
        return 1;
    }
    if (count <= 0) {
        set_info(info, info_len, "mxh3_cast_bf16_f32_launch: count must be positive");
        return 1;
    }
    cast_bf16_f32_kernel<<<h3_grid_for(count), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        out, static_cast<const __nv_bfloat16*>(x), count);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        set_info(info, info_len, std::string("mxh3_cast_bf16_f32_launch: ") + cudaGetErrorString(status));
        return 1;
    }
    return 0;
}

}  // extern "C"
