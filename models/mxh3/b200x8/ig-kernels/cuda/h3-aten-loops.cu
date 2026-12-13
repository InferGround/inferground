// R3 G8b C-2: ATen's elementwise launch templates (CUDALoops.cuh / MemoryAccess.cuh / Loops.cuh / OffsetCalculator.cuh /
// IntegerDivider.cuh), copied from the torch 2.14.1 snapshot (git 5c48869, vendor/pytorch-5c4886908584/,
// BSD-3-Clause), for the video-VAE encoder's glue ops. A reuse of
// the reference implementation, not a new kernel: the functors are ATen's, the launch (vector width choice,
// alignment check, thread work size, legacy unrolled path with OffsetCalculator) is ATen's; no new algorithm, no
// change of numerics.
//
// What is copied, by source line (paths under vendor/pytorch-5c4886908584/):
//   aten/src/ATen/native/cuda/thread_constants.h:18-21   num_threads() = C10_WARP_SIZE * 4 = 128 (CUDA branch)
//   torch/headeronly/macros/Macros.h:306-324,415          C10_LAUNCH_BOUNDS_1 / _2, C10_WARP_SIZE 32
//   aten/src/ATen/detail/FunctionTraits.h                 function_traits (functor arity, argument / result types)
//   aten/src/ATen/native/cuda/CUDALoops.cuh:74-81         sum_of_sizes
//                                           :102-111       elems_per_thread<io_sizes> (CUDA branch: 16 if 1 B, else 8)
//                                           :132-135       elementwise_thread_work_size() = 4, block work size
//                                           :165-178       calc_io_size (CUDA branch: inputs + output bytes)
//                                           :187-216       vectorized_elementwise_kernel_impl (CUDA branch)
//                                           :218-253       vectorized_elementwise_kernel (CUDA branch; the sm_10x
//                                                          128-byte-per-thread variant is not compiled: it is chosen
//                                                          only on sm_107, which the host side refuses, see below)
//                                           :298-321       unrolled_elementwise_kernel
//                                           :324-438       launch_vectorized_kernel (CUDA branch)
//                                           :585-611       elementwise_kernel<nt, vt> / launch_legacy_kernel
//                                           :647-671       invoke (no-cast form)
//                                           :702-730       gpu_kernel_impl_nocast (CUDA branch: contiguous ->
//                                                          launch_vectorized_kernel, else launch_legacy_kernel<128,
//                                                          sizeof(out) >= 4 ? 2 : 4> over make_offset_calculator)
//   aten/src/ATen/native/cuda/MemoryAccess.cuh:43-57      static_unroll
//                                             :61-72       vectorized_load_helper
//                                             :96-105      unroll_load_helper
//                                             :122-127     LoadWithoutCast
//                                             :153-158     StoreWithoutCast
//                                             :185-227     aligned_vector, load_vector (CUDA branch)
//                                             :242-328     unroll_base / unroll
//                                             :330-381     vectorized
//                                             :520-575     can_vectorize_up_to (CUDA branch)
//   aten/src/ATen/native/cuda/Loops.cuh:44-75             elementwise_kernel_helper
//   aten/src/ATen/cuda/detail/IntegerDivider.cuh:55-122   DivMod, IntDivider<unsigned int>
//   aten/src/ATen/cuda/detail/OffsetCalculator.cuh:14-99  MAX_DIMS 25, OffsetCalculator (CUDA branch),
//                                                          TrivialOffsetCalculator
// Functors (the ops SGLang's EncoderFCN3D runs, VAE/vae_cnn.py, VAE/norm.py, VAE/conv.py):
//   copy  aten/src/ATen/native/cuda/Copy.cu:248-251: gpu_kernel(iter, [] GPU_LAMBDA(scalar_t x) { return x; }) for
//         float (no dynamic casting: gpu_kernel_impl -> gpu_kernel_impl_nocast, CUDALoops.cuh:1017-1020); a contiguous
//         same-dtype copy is a cudaMemcpyAsync instead (Copy.cu:264-320, copy_device_to_device memcpy_eligible).
//   add   torchgen/dest/ufunc.py:200-214 generates CUDAFunctor_add<float> { opmath_t alpha_; operator()(self, other)
//         { return ufunc::add(self, other, alpha_); } } with aten/src/ATen/native/ufunc/add.h:15-17:
//         self + alpha * other (alpha = 1: the conv bias add_ of Convolution.cpp:1612 and the residual add_).
//   silu  aten/src/ATen/native/cuda/ActivationSiluKernel.cu:30-34: x_acc / (opmath_t(1) + ::exp(-x_acc)) in float.
// The TensorIterator itself (reorder + coalesce of the operands' dims, TensorIterator.cpp:231-306 / 607-655, the
// contiguity test :775-783 and can_use_32bit_indexing :1269-1283) runs on the host in Rust
// (mxh3_kernels::sgl::loops::iter_layout); these entries take its result: the coalesced sizes (dim 0 fastest) and
// each operand's byte strides.
//
// Built as one file of its own (build.rs, mxh3_aten_loops_dev) with nvcc's precise defaults spelled out
// (-prec-div=true -prec-sqrt=true -ftz=false -fmad=true, never --use_fast_math) plus libtorch's
// --expt-relaxed-constexpr --expt-extended-lambda (the templates use std::get / std::apply and GPU lambdas on the
// device, as in libtorch). English-only code.

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <tuple>
#include <type_traits>
#include <utility>

namespace mxh3_loops {

// ---- torch/headeronly/macros/Macros.h ---------------------------------------------------------------------------
#define MXH3_CUDA_MAX_THREADS_PER_SM 2048
#define MXH3_CUDA_MAX_THREADS_PER_BLOCK 1024
#define MXH3_CUDA_THREADS_PER_BLOCK_FALLBACK 256
#define MXH3_MAX_THREADS_PER_BLOCK(val) \
  (((val) <= MXH3_CUDA_MAX_THREADS_PER_BLOCK) ? (val) : MXH3_CUDA_THREADS_PER_BLOCK_FALLBACK)
#define MXH3_MIN_BLOCKS_PER_SM(threads_per_block, blocks_per_sm)            \
  ((((threads_per_block) * (blocks_per_sm) <= MXH3_CUDA_MAX_THREADS_PER_SM) \
        ? (blocks_per_sm)                                                   \
        : ((MXH3_CUDA_MAX_THREADS_PER_SM + (threads_per_block) - 1) / (threads_per_block))))
#define MXH3_LAUNCH_BOUNDS_1(max_threads_per_block) \
  __launch_bounds__((MXH3_MAX_THREADS_PER_BLOCK((max_threads_per_block))))
#define MXH3_LAUNCH_BOUNDS_2(max_threads_per_block, min_blocks_per_sm) \
  __launch_bounds__((MXH3_MAX_THREADS_PER_BLOCK((max_threads_per_block))), \
                    (MXH3_MIN_BLOCKS_PER_SM((max_threads_per_block), (min_blocks_per_sm))))
#define MXH3_WARP_SIZE 32
#define GPU_LAMBDA __host__ __device__

// ---- thread_constants.h (CUDA branch) ---------------------------------------------------------------------------
constexpr uint32_t num_threads() { return MXH3_WARP_SIZE * 4; }

// ---- FunctionTraits.h -------------------------------------------------------------------------------------------
template <typename T>
struct function_traits : public function_traits<decltype(&T::operator())> {};
template <typename ClassType, typename T>
struct function_traits<T ClassType::*> : public function_traits<T> {};
template <typename ClassType, typename ReturnType, typename... Args>
struct function_traits<ReturnType (ClassType::*)(Args...) const> : public function_traits<ReturnType(Args...)> {};
template <typename T>
struct function_traits<T&> : public function_traits<T> {};
template <typename T>
struct function_traits<T*> : public function_traits<T> {};
template <typename ReturnType, typename... Args>
struct function_traits<ReturnType(Args...)> {
  enum { arity = sizeof...(Args) };
  using ArgsTuple = std::tuple<Args...>;
  using result_type = ReturnType;
  template <size_t i>
  struct arg {
    using type = std::tuple_element_t<i, std::tuple<Args...>>;
  };
};

// ---- IntegerDivider.cuh -----------------------------------------------------------------------------------------
template <typename Value>
struct DivMod {
  Value div, mod;
  __host__ __device__ DivMod(Value div, Value mod) : div(div), mod(mod) {}
};

template <typename Value>
struct IntDivider;

template <>
struct IntDivider<unsigned int> {
  IntDivider() = default;
  IntDivider(unsigned int d) : divisor(d) {
    for (shift = 0; shift < 32; shift++)
      if ((1U << shift) >= divisor) break;
    uint64_t one = 1;
    uint64_t magic = ((one << 32) * ((one << shift) - divisor)) / divisor + 1;
    m1 = magic;
  }
  __host__ __device__ inline unsigned int div(unsigned int n) const {
#if defined(__CUDA_ARCH__)
    unsigned int t = __umulhi(n, m1);
    return (t + n) >> shift;
#else
    uint64_t t = ((uint64_t)n * m1) >> 32;
    return (t + n) >> shift;
#endif
  }
  __host__ __device__ inline unsigned int mod(unsigned int n) const { return n - div(n) * divisor; }
  __host__ __device__ inline DivMod<unsigned int> divmod(unsigned int n) const {
    unsigned int q = div(n);
    return DivMod<unsigned int>(q, n - q * divisor);
  }
  unsigned int divisor;
  unsigned int m1;
  unsigned int shift;
};

// ---- OffsetCalculator.cuh (CUDA branch) -------------------------------------------------------------------------
constexpr int MAX_DIMS = 25;

template <int NARGS, typename index_t = uint32_t, bool signed_strides = false>
struct OffsetCalculator {
  using stride_t = std::conditional_t<signed_strides, std::make_signed_t<index_t>, index_t>;
  using offset_type = std::array<stride_t, std::max<int>(NARGS, 1)>;

  // sizes[dim], strides[arg][dim] in bytes (make_offset_calculator: element_sizes == nullptr)
  OffsetCalculator(int dims, const int64_t* sizes, const int64_t* const* strides) : dims(dims) {
    for (int i = 0; i < dims; i++) {
      sizes_[i] = IntDivider<index_t>(sizes[i]);
      for (int arg = 0; arg < NARGS; arg++) {
        strides_[i][arg] = strides[arg][i] / 1LL;
      }
    }
  }

  __host__ __device__ offset_type get(index_t linear_idx) const {
    offset_type offsets;
#pragma unroll
    for (int arg = 0; arg < NARGS; arg++) {
      offsets[arg] = 0;
    }
#pragma unroll
    for (int dim = 0; dim < MAX_DIMS; ++dim) {
      if (dim == dims) {
        break;
      }
      auto divmod = sizes_[dim].divmod(linear_idx);
      linear_idx = divmod.div;
#pragma unroll
      for (int arg = 0; arg < NARGS; arg++) {
        offsets[arg] += divmod.mod * strides_[dim][arg];
      }
    }
    return offsets;
  }

  int dims;
  IntDivider<index_t> sizes_[MAX_DIMS];
  stride_t strides_[MAX_DIMS][std::max<int>(NARGS, 1)];
};

template <int NARGS, typename index_t = uint32_t>
struct TrivialOffsetCalculator {
  using offset_type = std::array<index_t, std::max<int>(NARGS, 1)>;
  __host__ __device__ offset_type get(index_t linear_idx) const {
    offset_type offsets;
#pragma unroll
    for (int arg = 0; arg < NARGS; arg++) {
      offsets[arg] = linear_idx;
    }
    return offsets;
  }
};

// ---- MemoryAccess.cuh -------------------------------------------------------------------------------------------
namespace memory {
namespace detail {

template <template <int i> typename func, int end, int current = 0>
struct static_unroll {
  template <typename... Args>
  static inline __host__ __device__ void with_args(Args&&... args) {
    func<current>::apply(std::forward<Args>(args)...);
    static_unroll<func, end, current + 1>::with_args(args...);
  }
};

template <template <int i> typename func, int end>
struct static_unroll<func, end, end> {
  template <typename... Args>
  static inline __host__ __device__ void with_args(Args... /*args*/) {}
};

template <int arg_index>
struct vectorized_load_helper {
  template <typename args_t, typename policy_t>
  static __device__ void apply(policy_t& self, args_t* args, int idx, int block_work_size) {
    using arg_t = std::tuple_element_t<arg_index, args_t>;
    auto ptr = reinterpret_cast<arg_t*>(self.data[arg_index + 1]) + block_work_size * idx;
    auto args_accessor = [&args] __device__(int thread_unroll_idx) -> arg_t& {
      return std::get<arg_index>(args[thread_unroll_idx]);
    };
    self.load_single_arg(args_accessor, ptr);
  }
};

template <int arg_index>
struct unroll_load_helper {
  template <typename args_t, typename policy_t, typename offset_t, typename loader_t>
  static __device__ void apply(policy_t& self, args_t* args, offset_t offset, loader_t loader, int j, int num_outputs) {
    using arg_t = std::tuple_element_t<arg_index, args_t>;
    std::get<arg_index>(args[j]) =
        loader.template load<arg_t>(self.data[arg_index + num_outputs], offset[arg_index], arg_index);
  }
};

}  // namespace detail

struct LoadWithoutCast {
  template <typename scalar_t>
  __device__ scalar_t load(char* base_ptr, uint32_t offset, int arg) {
    // c10::load<scalar_t>(ptr) is a plain load for float
    return *(reinterpret_cast<scalar_t*>(base_ptr) + offset);
  }
};

struct StoreWithoutCast {
  template <typename scalar_t>
  __device__ void store(scalar_t value, char* base_ptr, uint32_t offset, int arg = 0) {
    *(reinterpret_cast<scalar_t*>(base_ptr) + offset) = value;
  }
};

template <typename scalar_t, int vec_size>
struct alignas(sizeof(scalar_t) * vec_size) aligned_vector {
  scalar_t val[vec_size];
};

template <int vec_size, typename scalar_t>
__device__ aligned_vector<scalar_t, vec_size> load_vector(const scalar_t* base_ptr, uint32_t offset) {
  using vec_t = aligned_vector<scalar_t, vec_size>;
  auto* from = reinterpret_cast<const vec_t*>(base_ptr);
  return from[offset];
}

namespace policies {

template <int num_threads, typename data_t, typename inp_calc_t, typename out_calc_t, typename loader_t,
          typename storer_t, int elems_per_thread, int num_outputs = 1>
struct unroll_base {
  data_t data;
  int remaining;
  inp_calc_t input_offset_calculator;
  out_calc_t output_offset_calculator;
  loader_t loader;
  storer_t storer;
  static constexpr int tws = elems_per_thread;
  static constexpr int block_work_size = elems_per_thread * num_threads;

  __device__ unroll_base(data_t data, int remaining, inp_calc_t ic, out_calc_t oc, loader_t l, storer_t s)
      : data(data), remaining(remaining), input_offset_calculator(ic), output_offset_calculator(oc), loader(l),
        storer(s) {}

  __device__ inline bool check_inbounds(int thread_work_elem) {
    return ((int)(threadIdx.x + thread_work_elem * num_threads) < remaining);
  }

  template <typename args_t>
  __device__ inline void load(args_t* args, int idx) {
    constexpr int arity = std::tuple_size_v<args_t>;
    int thread_idx = threadIdx.x;
#pragma unroll
    for (int i = 0; i < elems_per_thread; i++) {
      if (thread_idx < remaining) {
        int linear_idx = thread_idx + block_work_size * idx;
        auto offset = input_offset_calculator.get(linear_idx);
        detail::static_unroll<detail::unroll_load_helper, arity>::with_args(*this, args, offset, loader, i,
                                                                             num_outputs);
        thread_idx += num_threads;
      }
    }
  }

  template <typename scalar_t>
  __device__ inline void store(scalar_t* from, int idx) {
    int thread_idx = threadIdx.x;
#pragma unroll
    for (int i = 0; i < elems_per_thread; i++) {
      if (thread_idx < remaining) {
        int linear_idx = thread_idx + block_work_size * idx;
        int offset = output_offset_calculator.get(linear_idx)[0];
        storer.store(from[i], data[0], offset);
        thread_idx += num_threads;
      }
    }
  }
};

template <typename data_t, typename inp_calc_t, typename out_calc_t, typename loader_t, typename storer_t,
          int elems_per_thread, int num_outputs = 1>
using unroll = unroll_base<num_threads(), data_t, inp_calc_t, out_calc_t, loader_t, storer_t, elems_per_thread,
                           num_outputs>;

template <int vec_size, typename data_t, int elems_per_thread>
struct vectorized {
  static_assert(elems_per_thread % vec_size == 0, "The workload per thread must be a multiple of vec_size");
  static constexpr int loop_size = elems_per_thread / vec_size;
  static constexpr int tws = elems_per_thread;

  data_t data;

  __device__ vectorized(data_t data) : data(data) {}

  __device__ inline constexpr bool check_inbounds(int thread_work_elem) { return true; }

  template <typename accessor_t, typename scalar_t>
  __device__ inline void load_single_arg(accessor_t to, scalar_t* from) {
    int thread_idx = threadIdx.x;
#pragma unroll
    for (int i = 0; i < loop_size; i++) {
      int index = thread_idx + i * num_threads();
      auto v = load_vector<vec_size>(from, index);
#pragma unroll
      for (int j = 0; j < vec_size; j++) {
        to(vec_size * i + j) = v.val[j];
      }
    }
  }

  template <typename args_t>
  __device__ inline void load(args_t* args, int idx) {
    constexpr int arity = std::tuple_size_v<args_t>;
    detail::static_unroll<detail::vectorized_load_helper, arity>::with_args(*this, args, idx,
                                                                            elems_per_thread * num_threads());
  }

  template <typename scalar_t>
  __device__ inline void store(scalar_t* from, int idx) {
    using vec_t = aligned_vector<scalar_t, vec_size>;
    scalar_t* to = reinterpret_cast<scalar_t*>(data[0]) + elems_per_thread * num_threads() * idx;
    vec_t* to_ = reinterpret_cast<vec_t*>(to);
    int thread_idx = threadIdx.x;
#pragma unroll
    for (int i = 0; i < loop_size; i++) {
      int index = thread_idx + i * num_threads();
      vec_t v;
      for (int j = 0; j < vec_size; j++) {
        v.val[j] = from[vec_size * i + j];
      }
      to_[index] = v;
    }
  }
};

}  // namespace policies

template <typename scalar_t>
inline __host__ __device__ int can_vectorize_up_to(const char* pointer) {
  uint64_t address = reinterpret_cast<uint64_t>(pointer);
  constexpr int vec2_alignment = std::alignment_of_v<aligned_vector<scalar_t, 2>>;
  constexpr int vec4_alignment = std::alignment_of_v<aligned_vector<scalar_t, 4>>;
  constexpr int vec8_alignment = std::alignment_of_v<aligned_vector<scalar_t, 8>>;
  if (address % vec8_alignment == 0) {
    return 8;
  } else if (address % vec4_alignment == 0) {
    return 4;
  } else if (address % vec2_alignment == 0) {
    return 2;
  }
  return 1;
}

template <typename scalar_t>
inline __host__ __device__ int can_vectorize_up_to(char* pointer) {
  return can_vectorize_up_to<scalar_t>(static_cast<const char*>(pointer));
}

template <int i>
struct can_vectorize_up_to_helper {
  template <typename array_t, typename traits>
  static __host__ __device__ void apply(int& result, array_t pointers, traits /*_*/) {
    using arg_t = typename traits::template arg<i>::type;
    result = std::min<int>(result, can_vectorize_up_to<arg_t>(pointers[i + 1]));
  }
};

template <typename func_t, typename array_t>
inline int can_vectorize_up_to(array_t pointers) {
  using traits = function_traits<func_t>;
  using return_t = typename traits::result_type;
  constexpr int arity = traits::arity;
  int result = can_vectorize_up_to<return_t>(pointers[0]);
  detail::static_unroll<can_vectorize_up_to_helper, arity>::with_args(result, pointers, traits());
  return result;
}

}  // namespace memory

// ---- Loops.cuh --------------------------------------------------------------------------------------------------
template <bool reverted_idx = false, typename func_t, typename policy_t>
__device__ inline void elementwise_kernel_helper(func_t f, policy_t policy) {
  using traits = function_traits<func_t>;
  using return_t = typename traits::result_type;
  using args_t = typename traits::ArgsTuple;
  constexpr int elems_per_thread = policy_t::tws;

  int idx = blockIdx.x;
  if constexpr (reverted_idx) idx = gridDim.x - blockIdx.x - 1;

  return_t results[elems_per_thread];
  args_t args[elems_per_thread];

  // load
  policy.load(args, idx);

  // compute
#pragma unroll
  for (int i = 0; i < elems_per_thread; i++) {
    if (policy.check_inbounds(i)) {
      results[i] = std::apply(f, args[i]);
    }
  }

  // store
  policy.store(results, idx);
}

// ---- CUDALoops.cuh ----------------------------------------------------------------------------------------------
template <typename args_t, size_t... Is>
constexpr auto sum_of_sizes(args_t args, std::index_sequence<Is...>) {
  if constexpr (sizeof...(Is) == 0) {
    return 0;
  } else {
    return (sizeof(std::tuple_element_t<Is, args_t>) + ...);
  }
}

template <int io_sizes>
constexpr auto elems_per_thread() {
  if constexpr (io_sizes == 1) {
    return 16;
  } else {
    return 8;
  }
}

constexpr int elementwise_thread_work_size() { return 4; }
constexpr int elementwise_block_work_size() { return elementwise_thread_work_size() * num_threads(); }

template <typename func_t>
constexpr auto calc_io_size() {
  using traits = function_traits<func_t>;
  using args_t = typename traits::ArgsTuple;
  constexpr auto input_size = sum_of_sizes(args_t{}, std::make_index_sequence<std::tuple_size_v<args_t>>{});
  constexpr auto output_size = sizeof(typename traits::result_type);
  return input_size + output_size;
}

template <int vec_size, int tws, typename func_t, typename array_t>
__forceinline__ __device__ void vectorized_elementwise_kernel_impl(int N, func_t f, array_t data) {
  using traits = function_traits<func_t>;
  static_assert(tws > 0, "Thread work size must be positive");
  constexpr int bws = tws * num_threads();
  int remaining = N - bws * blockIdx.x;

  if (remaining >= bws) {
    elementwise_kernel_helper(f, memory::policies::vectorized<vec_size, array_t, tws>(data));
  } else {
    auto input_calc = TrivialOffsetCalculator<traits::arity>();
    auto output_calc = TrivialOffsetCalculator<1>();
    auto loader = memory::LoadWithoutCast();
    auto storer = memory::StoreWithoutCast();
    auto policy = memory::policies::unroll<array_t, decltype(input_calc), decltype(output_calc),
                                           memory::LoadWithoutCast, memory::StoreWithoutCast, tws>(
        data, remaining, input_calc, output_calc, loader, storer);
    elementwise_kernel_helper(f, policy);
  }
}

// CUDALoops.cuh:218-253 without the use_128b_tws = true instantiation (sm_107 only; refused on the host). The
// vec_size 8 branch is compiled for sm_90 / sm_10x as in libtorch.
template <int vec_size, typename func_t, typename array_t>
MXH3_LAUNCH_BOUNDS_1(num_threads())
__global__ void vectorized_elementwise_kernel(int N, func_t f, array_t data) {
  if constexpr (vec_size == 8) {
#if __CUDA_ARCH__ / 100 == 9 || __CUDA_ARCH__ / 100 == 10
    constexpr auto io_size = calc_io_size<func_t>();
    constexpr auto tws = elems_per_thread<io_size>();
    vectorized_elementwise_kernel_impl<vec_size, tws>(N, f, data);
#endif
  } else {
    constexpr auto io_size = calc_io_size<func_t>();
    constexpr auto tws = elems_per_thread<io_size>();
    vectorized_elementwise_kernel_impl<vec_size, tws>(N, f, data);
  }
}

template <typename func_t, typename array_t, int elems_per_thread, typename inp_calc_t, typename out_calc_t,
          typename loader_t, typename storer_t>
MXH3_LAUNCH_BOUNDS_1(num_threads())
__global__ void unrolled_elementwise_kernel(int N, func_t f, array_t data, inp_calc_t ic, out_calc_t oc, loader_t l,
                                            storer_t s) {
  int remaining = N - elems_per_thread * num_threads() * blockIdx.x;
  auto policy =
      memory::policies::unroll<array_t, inp_calc_t, out_calc_t, loader_t, storer_t, elems_per_thread>(data, remaining,
                                                                                                       ic, oc, l, s);
  elementwise_kernel_helper(f, policy);
}

struct Device {
  int major = 0, minor = 0;
};

// Returns 0, or 1 with `info` filled. `dev` = the stream's device properties (major / minor).
template <typename func_t, typename array_t>
static inline int launch_vectorized_kernel(cudaStream_t stream, const Device& dev, int64_t N, const func_t& f,
                                           array_t data, char* info, int len) {
  if (!(N > 0 && N <= INT32_MAX)) {
    snprintf(info, static_cast<size_t>(len), "launch_vectorized_kernel: N %lld outside (0, INT32_MAX]",
             static_cast<long long>(N));
    return 1;
  }
  using traits = function_traits<func_t>;
  constexpr auto io_size = calc_io_size<func_t>();
  using cpp_type = typename function_traits<func_t>::result_type;
  const uint16_t max_vec_size = memory::can_vectorize_up_to<func_t>(data);
  uint16_t vec_size = 16 / static_cast<uint16_t>(sizeof(cpp_type));
  constexpr int64_t min_sm107_io_size = 16 * 1024 * 1024;
  const bool use_sm107_optimizations = dev.major == 10 && dev.minor == 7 && N * io_size >= min_sm107_io_size;
  if (use_sm107_optimizations) {
    // CUDALoops.cuh:351-357 / 383-386: the 128-byte-per-thread variant is not copied
    snprintf(info, static_cast<size_t>(len), "launch_vectorized_kernel: the sm_107 path is not reproduced");
    return 1;
  }
  vec_size = std::min<uint16_t>(vec_size, max_vec_size);
  if (dev.major != 9 && dev.major != 10) {
    vec_size = std::min<uint16_t>(vec_size, 4);
  }
  // CUDA_VERSION >= 12080 (cu130): no clamp for 1-byte outputs
  int tws = elems_per_thread<io_size>();
  int bws = tws * num_threads();
  int64_t grid = (N + bws - 1) / bws;
  switch (vec_size) {
    case 8:
      vectorized_elementwise_kernel<8, func_t, array_t><<<grid, num_threads(), 0, stream>>>(N, f, data);
      break;
    case 4:
      vectorized_elementwise_kernel<4, func_t, array_t><<<grid, num_threads(), 0, stream>>>(N, f, data);
      break;
    case 2:
      vectorized_elementwise_kernel<2, func_t, array_t><<<grid, num_threads(), 0, stream>>>(N, f, data);
      break;
    case 1: {
      auto input_calc = TrivialOffsetCalculator<traits::arity>();
      auto output_calc = TrivialOffsetCalculator<1>();
      auto loader = memory::LoadWithoutCast();
      auto storer = memory::StoreWithoutCast();
      int64_t grid_unrolled = (N + elementwise_block_work_size() - 1) / elementwise_block_work_size();
      unrolled_elementwise_kernel<func_t, array_t, elementwise_thread_work_size()>
          <<<grid_unrolled, num_threads(), 0, stream>>>(N, f, data, input_calc, output_calc, loader, storer);
      break;
    }
    default:
      snprintf(info, static_cast<size_t>(len), "launch_vectorized_kernel: unexpected vectorization size");
      return 1;
  }
  return 0;
}

template <int nt, int vt, typename func_t>
MXH3_LAUNCH_BOUNDS_2(nt, 4)
__global__ void elementwise_kernel(int N, func_t f) {
  int tid = threadIdx.x;
  int nv = nt * vt;
  int idx = nv * blockIdx.x + tid;
#pragma unroll
  for (int i = 0; i < vt; i++) {
    if (idx < N) {
      f(idx);
      idx += nt;
    }
  }
}

template <int nt, int vt, typename func_t>
static int launch_legacy_kernel(cudaStream_t stream, int64_t N, const func_t& f, char* info, int len) {
  if (!(N >= 0 && N <= INT32_MAX)) {
    snprintf(info, static_cast<size_t>(len), "launch_legacy_kernel: N %lld outside [0, INT32_MAX]",
             static_cast<long long>(N));
    return 1;
  }
  if (N == 0) {
    return 0;
  }
  dim3 block(nt);
  dim3 grid((N + block.x * vt - 1) / (block.x * vt));
  elementwise_kernel<nt, vt, func_t><<<grid, block, 0, stream>>>(N, f);
  return 0;
}

template <typename traits, typename func_t, typename index_t, size_t... INDEX>
__host__ __device__ typename traits::result_type invoke_impl(const func_t& f, char* const __restrict__ data[],
                                                             const index_t strides[], int i,
                                                             std::index_sequence<INDEX...>) {
  (void)strides;
  (void)i;
  return f(*reinterpret_cast<typename traits::template arg<INDEX>::type*>(data[INDEX] + i * strides[INDEX])...);
}

template <typename func_t, typename index_t, typename traits = function_traits<func_t>>
__host__ __device__ typename traits::result_type invoke(const func_t& f, char* const __restrict__ data[],
                                                        const index_t strides[], int i) {
  using Indices = std::make_index_sequence<traits::arity>;
  return invoke_impl<traits>(f, data, strides, i, Indices{});
}

// The iterator, as TensorIterator leaves it after reorder / coalesce: `ndim` sizes (dim 0 fastest) and per operand
// (output first) the byte strides.
struct Iter {
  int ndim;
  int64_t sizes[MAX_DIMS];
  int64_t strides[3][MAX_DIMS];
  int64_t numel() const {
    int64_t n = 1;
    for (int d = 0; d < ndim; d++) n *= sizes[d];
    return n;
  }
  // TensorIterator.cpp:775-783 with has_contiguous_first_dim (all strides == element size)
  bool is_contiguous(int ntensors, int64_t elem) const {
    if (numel() == 1) return true;
    if (ndim != 1) return false;
    for (int a = 0; a < ntensors; a++)
      if (strides[a][0] != elem) return false;
    return true;
  }
  // TensorIterator.cpp:1269-1283
  bool can_use_32bit_indexing(int ntensors) const {
    int64_t max_value = INT32_MAX;
    if (numel() > max_value) return false;
    for (int a = 0; a < ntensors; a++) {
      int64_t max_offset = 1;
      for (int d = 0; d < ndim; d++) max_offset += (sizes[d] - 1) * strides[a][d];
      if (max_offset > max_value) return false;
    }
    return true;
  }
};

// gpu_kernel_impl_nocast, CUDA branch (CUDALoops.cuh:702-730).
template <typename func_t>
int gpu_kernel_impl_nocast(cudaStream_t stream, const Device& dev, const Iter& iter, char* const* ptrs,
                           const func_t& f, char* info, int len) {
  using traits = function_traits<func_t>;
  using arg0_t = typename traits::result_type;
  constexpr int ntensors = traits::arity + 1;

  if (!iter.can_use_32bit_indexing(ntensors)) {
    snprintf(info, static_cast<size_t>(len), "gpu_kernel: the iterator needs 64-bit indexing (not reproduced)");
    return 1;
  }
  std::array<char*, ntensors> data;
  for (int i = 0; i < ntensors; i++) {
    data[i] = ptrs[i];
  }
  int64_t numel = iter.numel();
  bool contiguous = iter.is_contiguous(ntensors, sizeof(arg0_t));
  if (contiguous) {
    return launch_vectorized_kernel(stream, dev, numel, f, data, info, len);
  }
  const int64_t* strides[ntensors];
  for (int a = 0; a < ntensors; a++) strides[a] = iter.strides[a];
  auto offset_calc = OffsetCalculator<traits::arity + 1>(iter.ndim, iter.sizes, strides);
  constexpr int unroll_factor = sizeof(arg0_t) >= 4 ? 2 : 4;
  return launch_legacy_kernel<128, unroll_factor>(stream, numel, [=] GPU_LAMBDA(int idx) {
    auto offsets = offset_calc.get(idx);
    arg0_t* out = (arg0_t*)(data[0] + offsets[0]);
    *out = invoke(f, &data[1], &offsets[1], 1);
  }, info, len);
}

// ---- functors ---------------------------------------------------------------------------------------------------
// Copy.cu:248-251 (scalar_t = float)
struct CopyFunctor {
  __device__ float operator()(float x) const { return x; }
};

// torchgen/dest/ufunc.py:200-214 + native/ufunc/add.h:15-17 (scalar_t = opmath_t = float)
struct CUDAFunctor_add {
  using opmath_t = float;
  opmath_t alpha_;
  CUDAFunctor_add(opmath_t alpha) : alpha_(alpha) {}
  __device__ float operator()(float self, float other) const {
    return static_cast<opmath_t>(self) + alpha_ * static_cast<opmath_t>(other);
  }
};

// ActivationSiluKernel.cu:30-34 (scalar_t = opmath_t = float)
struct SiluFunctor {
  __device__ float operator()(float x) const {
    using opmath_t = float;
    const opmath_t x_acc = static_cast<opmath_t>(x);
    return x_acc / (opmath_t(1) + ::exp(-x_acc));
  }
};

int fill_iter(Iter& it, int ntensors, int ndim, const int64_t* sizes, const int64_t* strides, char* info, int len) {
  if (ndim < 1 || ndim > MAX_DIMS) {
    snprintf(info, static_cast<size_t>(len), "iterator: ndim %d not in 1..%d", ndim, MAX_DIMS);
    return 1;
  }
  it.ndim = ndim;
  for (int d = 0; d < ndim; d++) {
    if (sizes[d] < 1) {
      snprintf(info, static_cast<size_t>(len), "iterator: size %lld at dim %d", static_cast<long long>(sizes[d]), d);
      return 1;
    }
    it.sizes[d] = sizes[d];
    for (int a = 0; a < ntensors; a++) it.strides[a][d] = strides[a * ndim + d];
  }
  return 0;
}

int device_of(Device& dev, char* info, int len) {
  int d = 0;
  cudaError_t e = cudaGetDevice(&d);
  if (e == cudaSuccess) e = cudaDeviceGetAttribute(&dev.major, cudaDevAttrComputeCapabilityMajor, d);
  if (e == cudaSuccess) e = cudaDeviceGetAttribute(&dev.minor, cudaDevAttrComputeCapabilityMinor, d);
  if (e != cudaSuccess) {
    snprintf(info, static_cast<size_t>(len), "device properties: %s", cudaGetErrorString(e));
    return 1;
  }
  return 0;
}

int report(int rc, const char* what, char* info, int len) {
  if (rc != 0) return rc;
  cudaError_t e = cudaGetLastError();
  if (e == cudaSuccess) return 0;
  snprintf(info, static_cast<size_t>(len), "%s: %s", what, cudaGetErrorString(e));
  return 1;
}

}  // namespace mxh3_loops

extern "C" {

// y = x.copy_() over a TensorIterator layout: `sizes` [ndim] (dim 0 fastest), `strides` [2][ndim] bytes (output,
// input). Contiguous -> cudaMemcpyAsync (Copy.cu copy_device_to_device), else gpu_kernel(CopyFunctor).
int mxh3_loops_copy_f32(void* stream, void* dst, const void* src, int ndim, const int64_t* sizes,
                        const int64_t* strides, char* info, int len) {
  using namespace mxh3_loops;
  Iter it;
  if (fill_iter(it, 2, ndim, sizes, strides, info, len)) return 1;
  auto s = static_cast<cudaStream_t>(stream);
  if (it.is_contiguous(2, sizeof(float))) {
    cudaError_t e = cudaMemcpyAsync(dst, src, static_cast<size_t>(it.numel()) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, s);
    if (e != cudaSuccess) {
      snprintf(info, static_cast<size_t>(len), "copy: %s", cudaGetErrorString(e));
      return 1;
    }
    return 0;
  }
  Device dev;
  if (device_of(dev, info, len)) return 1;
  char* ptrs[2] = {static_cast<char*>(dst), const_cast<char*>(static_cast<const char*>(src))};
  return report(gpu_kernel_impl_nocast(s, dev, it, ptrs, CopyFunctor{}, info, len), "copy", info, len);
}

// y = a + alpha * b over a TensorIterator layout: `strides` [3][ndim] bytes (output, a, b).
int mxh3_loops_add_f32(void* stream, void* y, const void* a, const void* b, float alpha, int ndim,
                       const int64_t* sizes, const int64_t* strides, char* info, int len) {
  using namespace mxh3_loops;
  Iter it;
  if (fill_iter(it, 3, ndim, sizes, strides, info, len)) return 1;
  Device dev;
  if (device_of(dev, info, len)) return 1;
  char* ptrs[3] = {static_cast<char*>(y), const_cast<char*>(static_cast<const char*>(a)),
                   const_cast<char*>(static_cast<const char*>(b))};
  return report(gpu_kernel_impl_nocast(static_cast<cudaStream_t>(stream), dev, it, ptrs, CUDAFunctor_add(alpha), info,
                                       len),
                "add", info, len);
}

// y = silu(x) over a TensorIterator layout: `strides` [2][ndim] bytes (output, input).
int mxh3_loops_silu_f32(void* stream, void* y, const void* x, int ndim, const int64_t* sizes, const int64_t* strides,
                        char* info, int len) {
  using namespace mxh3_loops;
  Iter it;
  if (fill_iter(it, 2, ndim, sizes, strides, info, len)) return 1;
  Device dev;
  if (device_of(dev, info, len)) return 1;
  char* ptrs[2] = {static_cast<char*>(y), const_cast<char*>(static_cast<const char*>(x))};
  return report(gpu_kernel_impl_nocast(static_cast<cudaStream_t>(stream), dev, it, ptrs, SiluFunctor{}, info, len),
                "silu", info, len);
}

}  // extern "C"
