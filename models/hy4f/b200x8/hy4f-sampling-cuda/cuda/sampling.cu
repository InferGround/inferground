// C ABI over the device sampling kernels of inferground-sampling-cuda: every sampling
// parameter is applied on the device. Model-agnostic: shapes come from the caller, nothing names a model.
//
// Sources (pinned by kernels.toml, fetched as headers at build time):
//   * FlashInfer 0.7.1 (0b46115d238d29ea2e92c6b9b2cb077d40fbc352), Apache-2.0:
//     OnlineSoftmax, TopKTopPSamplingFromProb, MinPSamplingFromProb, TopPRenormProb,
//     RadixTopKRenormProbMultiCTA, RadixTopKMultiCTA, StableSortTopKByValue.
//   * SGLang v0.5.22 (baa9befa381511cd4d56f83980951e5a45fffc6d), Apache-2.0:
//     TreeSpeculativeSamplingTargetOnly (sgl_kernel/speculative/sampling.cuh).
//   * The token-bitmask kernel below is ported from SGLang v0.5.22
//     python/sglang/kernels/aot/csrc/grammar/apply_token_bitmask_inplace_cuda.cu, itself
//     adapted from xgrammar v0.1.18 (Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES,
//     Apache-2.0); only the torch dispatch was replaced by a raw-pointer entry.
//   * The small element-wise kernels (BF16 to FP32, logit edits, penalties, log/gather of
//     probabilities, uniforms) follow the semantics of SGLang's torch implementation
//     (srt/sampling/penaltylib, sampling_info.logit_bias, min_new_tokens). They are
//     InferGround's own because no competitor ships a fused kernel for these steps.
//   * min_p renormalization (ig_sampling_min_p_renorm): InferGround's own kernel. It keeps
//     FlashInfer MinPSamplingFromProb's support (p >= min_p * max p) and renormalizes, so
//     speculative verify rows can honour min_p before tree sampling.
//
// Every entry enqueues on `stream`, never synchronizes, and returns a cudaError_t.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <flashinfer/sampling.cuh>
#include <flashinfer/topk.cuh>
#include <sgl_kernel/speculative/sampling.cuh>

#include <algorithm>
#include <cstdint>
#include <numeric>

namespace {

constexpr int kThreads = 256;

inline uint32_t blocks_for(uint64_t n) { return static_cast<uint32_t>((n + kThreads - 1) / kThreads); }

__device__ __forceinline__ float load_logit(const void* base, int dtype, uint64_t index) {
  return dtype == 0 ? static_cast<const float*>(base)[index]
                    : __bfloat162float(static_cast<const __nv_bfloat16*>(base)[index]);
}
__device__ __forceinline__ void store_logit(void* base, int dtype, uint64_t index, float value) {
  if (dtype == 0) {
    static_cast<float*>(base)[index] = value;
  } else {
    static_cast<__nv_bfloat16*>(base)[index] = __float2bfloat16(value);
  }
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* src, float* dst, uint32_t rows, uint32_t vocab,
                                   uint32_t src_stride) {
  uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<uint64_t>(rows) * vocab) return;
  uint64_t r = i / vocab, c = i % vocab;
  dst[i] = __bfloat162float(src[r * src_stride + c]);
}

struct LogitEdit {
  int32_t row;
  int32_t token;
  float value;
};

// mode 0: logits[row][token] += value (logit_bias); mode 1: logits[row][token] = -inf.
__global__ void logit_edits_kernel(void* logits, int dtype, uint32_t rows, uint32_t vocab, uint32_t stride,
                                   const LogitEdit* edits, uint32_t n, int mode) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  LogitEdit e = edits[i];
  if (e.row < 0 || static_cast<uint32_t>(e.row) >= rows || e.token < 0 || static_cast<uint32_t>(e.token) >= vocab)
    return;
  uint64_t at = static_cast<uint64_t>(e.row) * stride + e.token;
  float v = mode == 0 ? load_logit(logits, dtype, at) + e.value : -INFINITY;
  store_logit(logits, dtype, at, v);
}

// SGLang penalizers: frequency += penalty per occurrence, presence and repetition set once.
__global__ void penalties_reset_kernel(float* frequency, float* presence, float* repetition, const int32_t* slots,
                                       uint32_t n, uint32_t vocab) {
  uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<uint64_t>(n) * vocab) return;
  uint64_t at = static_cast<uint64_t>(slots[i / vocab]) * vocab + i % vocab;
  frequency[at] = 0.0f;
  presence[at] = 0.0f;
  repetition[at] = 1.0f;
}

__global__ void penalties_accumulate_kernel(float* frequency, float* presence, float* repetition,
                                            const int32_t* slot_of, const int32_t* tokens, const float* freq,
                                            const float* pres, const float* rep, uint32_t n, uint32_t slots,
                                            uint32_t vocab) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int32_t s = slot_of[i], t = tokens[i];
  if (s < 0 || static_cast<uint32_t>(s) >= slots || t < 0 || static_cast<uint32_t>(t) >= vocab) return;
  uint64_t at = static_cast<uint64_t>(s) * vocab + t;
  atomicAdd(&frequency[at], freq[i]);
  presence[at] = pres[i];
  repetition[at] = rep[i];
}

__global__ void penalties_apply_kernel(void* logits, int dtype, uint32_t rows, uint32_t vocab, uint32_t stride,
                                       const float* frequency, const float* presence, const float* repetition,
                                       const int32_t* slot_of_row, uint32_t slots) {
  uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<uint64_t>(rows) * vocab) return;
  uint32_t r = static_cast<uint32_t>(i / vocab), c = static_cast<uint32_t>(i % vocab);
  int32_t s = slot_of_row[r];
  if (s < 0 || static_cast<uint32_t>(s) >= slots) return;
  uint64_t state = static_cast<uint64_t>(s) * vocab + c, at = static_cast<uint64_t>(r) * stride + c;
  float v = load_logit(logits, dtype, at) - frequency[state] - presence[state];
  float p = repetition[state];
  v = v > 0.0f ? v / p : v * p;
  store_logit(logits, dtype, at, v);
}

// out[i] = log(probs[rows_of[i]][tokens[i]]) (log probabilities of the post-transform
// distribution, as SGLang reports them by default).
__global__ void log_gather_kernel(const float* probs, uint32_t vocab, const int32_t* rows_of, const int32_t* tokens,
                                  float* out, uint32_t n) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = logf(probs[static_cast<uint64_t>(rows_of[i]) * vocab + tokens[i]]);
}

__global__ void log_inplace_kernel(float* values, uint64_t n) {
  uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) values[i] = logf(values[i]);
}

__global__ void uniform_kernel(uint32_t rows, uint32_t per_row, const uint64_t* seed, const uint64_t* offset,
                               float* out) {
  uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<uint64_t>(rows) * per_row) return;
  uint32_t r = static_cast<uint32_t>(i / per_row), k = static_cast<uint32_t>(i % per_row);
  curandStatePhilox4_32_10_t state;
  curand_init(seed[r], k, offset[r], &state);
  // curand_uniform is (0, 1]; map to [0, 1) like torch.rand.
  out[i] = 1.0f - curand_uniform(&state);
}

// ---- token bitmask (ported, see the header) ---------------------------------------------
constexpr int32_t BITS_PER_BLOCK = 32;
constexpr int32_t THREADS_PER_THREAD_BLOCK = 256;

template <typename T>
__device__ T NegativeInfinity() {
  return -INFINITY;
}
template <>
__device__ __nv_bfloat16 NegativeInfinity<__nv_bfloat16>() {
  return __ushort_as_bfloat16(static_cast<unsigned short>(0xFF80U));
}

template <typename T, typename PackedT>
__device__ PackedT PackedNegativeInfinity() {
  constexpr int kAlignment = sizeof(PackedT) / sizeof(T);
  T packed[kAlignment];
#pragma unroll
  for (int i = 0; i < kAlignment; i++) packed[i] = NegativeInfinity<T>();
  return *reinterpret_cast<PackedT*>(packed);
}

template <typename T, typename PackedT, int32_t kBitsPerThread>
__global__ void __launch_bounds__(THREADS_PER_THREAD_BLOCK)
    LogitsBitmaskKernel(T* __restrict__ logits, const int32_t* __restrict__ bitmask, const int32_t* __restrict__ indices,
                        int32_t vocab_size, int32_t logits_stride, int32_t bitmask_stride) {
  constexpr int kAlignment = sizeof(PackedT) / sizeof(T);
  constexpr uint32_t kPackedMask = (1 << kAlignment) - 1;
  // One bitmask row per entry of `indices`; `indices` names the logits row.
  const int batch_idx = (indices == nullptr) ? blockIdx.y : indices[blockIdx.y];
  const int block_offset = blockIdx.x * THREADS_PER_THREAD_BLOCK * kBitsPerThread;
  T* logits_gmem_ptr = logits + static_cast<int64_t>(batch_idx) * logits_stride + block_offset;
  const int32_t* bitmask_gmem_ptr =
      bitmask + static_cast<int64_t>(blockIdx.y) * bitmask_stride + block_offset / BITS_PER_BLOCK;
  const int bitmask_inner_idx = threadIdx.x % (BITS_PER_BLOCK / kAlignment);
  T logits_reg[kAlignment];
#pragma unroll
  for (int offset = threadIdx.x * kAlignment; offset < THREADS_PER_THREAD_BLOCK * kBitsPerThread;
       offset += THREADS_PER_THREAD_BLOCK * kAlignment) {
    if (block_offset + offset >= vocab_size) break;
    const uint32_t bitmask_val =
        (~bitmask_gmem_ptr[offset / BITS_PER_BLOCK] >> (bitmask_inner_idx * kAlignment)) & kPackedMask;
    if (bitmask_val == 0) continue;
    if (bitmask_val == kPackedMask) {
      *reinterpret_cast<PackedT*>(logits_gmem_ptr + offset) = PackedNegativeInfinity<T, PackedT>();
      continue;
    }
    *reinterpret_cast<PackedT*>(logits_reg) = *reinterpret_cast<PackedT*>(logits_gmem_ptr + offset);
#pragma unroll
    for (int i = 0; i < kAlignment; i++) {
      if ((bitmask_val >> i) & 1) logits_reg[i] = NegativeInfinity<T>();
    }
    *reinterpret_cast<PackedT*>(logits_gmem_ptr + offset) = *reinterpret_cast<PackedT*>(logits_reg);
  }
}

constexpr int32_t CeilDiv(int32_t numerator, int32_t denominator) { return (numerator + denominator - 1) / denominator; }

template <typename T, typename PackedT>
cudaError_t BitmaskDispatchBits(T* logits, const int32_t* bitmask, const int32_t* indices, int32_t vocab_size,
                                int32_t logits_stride, int32_t bitmask_stride, int32_t num_rows, cudaStream_t stream) {
  constexpr int kAlignment = sizeof(PackedT) / sizeof(T);
  const int32_t num_blocks_per_row = CeilDiv(2048 / THREADS_PER_THREAD_BLOCK * 128, num_rows);
  const int32_t num_bits_per_thread = CeilDiv(vocab_size, THREADS_PER_THREAD_BLOCK * num_blocks_per_row);
  const dim3 block(THREADS_PER_THREAD_BLOCK);
  if (num_bits_per_thread <= 4 && kAlignment <= 4) {
    LogitsBitmaskKernel<T, PackedT, 4><<<dim3(CeilDiv(vocab_size, THREADS_PER_THREAD_BLOCK * 4), num_rows), block, 0,
                                         stream>>>(logits, bitmask, indices, vocab_size, logits_stride, bitmask_stride);
  } else if (num_bits_per_thread <= 8 && kAlignment <= 8) {
    LogitsBitmaskKernel<T, PackedT, 8><<<dim3(CeilDiv(vocab_size, THREADS_PER_THREAD_BLOCK * 8), num_rows), block, 0,
                                         stream>>>(logits, bitmask, indices, vocab_size, logits_stride, bitmask_stride);
  } else if (num_bits_per_thread <= 16 && kAlignment <= 16) {
    LogitsBitmaskKernel<T, PackedT, 16><<<dim3(CeilDiv(vocab_size, THREADS_PER_THREAD_BLOCK * 16), num_rows), block, 0,
                                          stream>>>(logits, bitmask, indices, vocab_size, logits_stride, bitmask_stride);
  } else {
    LogitsBitmaskKernel<T, PackedT, 32><<<dim3(CeilDiv(vocab_size, THREADS_PER_THREAD_BLOCK * 32), num_rows), block, 0,
                                          stream>>>(logits, bitmask, indices, vocab_size, logits_stride, bitmask_stride);
  }
  return cudaGetLastError();
}

template <typename T>
cudaError_t BitmaskDispatchPacked(T* logits, const int32_t* bitmask, const int32_t* indices, int32_t vocab_size,
                                  int32_t logits_stride, int32_t bitmask_stride, int32_t num_rows, cudaStream_t stream) {
  // The packed path also needs every row start aligned to 16 bytes.
  if (logits_stride % (sizeof(float4) / sizeof(T)) == 0 && reinterpret_cast<uintptr_t>(logits) % 16 == 0) {
    return BitmaskDispatchBits<T, float4>(logits, bitmask, indices, vocab_size, logits_stride, bitmask_stride,
                                          num_rows, stream);
  }
  return BitmaskDispatchBits<T, T>(logits, bitmask, indices, vocab_size, logits_stride, bitmask_stride, num_rows,
                                   stream);
}

template <uint32_t VEC>
cudaError_t TargetOnly(int32_t* predicts, int32_t* accept_index, int32_t* accept_count, int64_t* candidates,
                       int64_t* index, int64_t* next_token, int64_t* next_sibling, float* coins, float* final_coins,
                       float* target, float* draft, uint32_t batch, uint32_t num_speculative, uint32_t num_draft,
                       uint32_t vocab, float threshold_single, float threshold_acc, cudaStream_t stream) {
  using namespace flashinfer::sampling;
  // The kernel writes the target probability of every rejected draft into `draft`, so a
  // stale buffer would bias the next call: clear it here (one-hot drafts, target-only).
  cudaError_t cleared = cudaMemsetAsync(draft, 0, size_t(batch) * num_draft * vocab * sizeof(float), stream);
  if (cleared != cudaSuccess) return cleared;
  constexpr uint32_t kBlock = 1024;
  constexpr size_t smem = sizeof(SamplingTempStorage<kBlock, SCAN_ALGO, REDUCE_ALGO>);
  auto kernel = sglang::speculative_sampling::TreeSpeculativeSamplingTargetOnly<kBlock, SCAN_ALGO, REDUCE_ALGO, VEC,
                                                                               /*DETERMINISTIC=*/true, float, int32_t,
                                                                               int64_t>;
  cudaError_t status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (status != cudaSuccess) return status;
  kernel<<<batch, kBlock, smem, stream>>>(predicts, accept_index, accept_count, candidates, index, next_token,
                                          next_sibling, coins, final_coins, target, draft, batch, num_speculative,
                                          num_draft, vocab, threshold_single, std::max(threshold_acc, 1e-9f));
  return cudaGetLastError();
}

// min_p renormalization of probability rows in place, one block per row: the row's maximum,
// then every p below min_p * max set to 0 (the support FlashInfer MinPSamplingFromProb samples
// from: p >= pivot), then the kept mass rescaled to 1. A row with min_p <= 0 is left as is.
// Fixed-order block reductions, so the result is deterministic.
constexpr int kRenormThreads = 1024;

__device__ __forceinline__ float block_reduce(float v, bool take_max, float* shared) {
  for (int o = 16; o > 0; o >>= 1) {
    float w = __shfl_xor_sync(0xffffffffu, v, o);
    v = take_max ? fmaxf(v, w) : v + w;
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) shared[warp] = v;
  __syncthreads();
  if (warp == 0) {
    v = lane < static_cast<int>(blockDim.x >> 5) ? shared[lane] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) {
      float w = __shfl_xor_sync(0xffffffffu, v, o);
      v = take_max ? fmaxf(v, w) : v + w;
    }
    if (lane == 0) shared[0] = v;
  }
  __syncthreads();
  const float result = shared[0];
  __syncthreads();
  return result;
}

__global__ void min_p_renorm_kernel(float* probs, const float* min_p, uint32_t vocab) {
  __shared__ float shared[32];
  const float m = min_p[blockIdx.x];
  if (!(m > 0.0f)) return;  // uniform across the block
  float* row = probs + static_cast<size_t>(blockIdx.x) * vocab;
  float local = 0.0f;
  for (uint32_t i = threadIdx.x; i < vocab; i += blockDim.x) local = fmaxf(local, row[i]);
  const float pivot = m * block_reduce(local, true, shared);
  local = 0.0f;
  for (uint32_t i = threadIdx.x; i < vocab; i += blockDim.x) {
    const float p = row[i];
    if (p >= pivot) {
      local += p;
    } else {
      row[i] = 0.0f;
    }
  }
  const float kept = block_reduce(local, false, shared);
  if (!(kept > 0.0f)) return;
  const float scale = 1.0f / kept;
  for (uint32_t i = threadIdx.x; i < vocab; i += blockDim.x) row[i] *= scale;
}

}  // namespace

extern "C" {

int ig_sampling_bf16_to_f32(const void* src, float* dst, uint32_t rows, uint32_t vocab, uint32_t src_stride,
                            cudaStream_t stream) {
  uint64_t n = static_cast<uint64_t>(rows) * vocab;
  if (n == 0) return 0;
  bf16_to_f32_kernel<<<blocks_for(n), kThreads, 0, stream>>>(static_cast<const __nv_bfloat16*>(src), dst, rows,
                                                               vocab, src_stride);
  return static_cast<int>(cudaGetLastError());
}

int ig_sampling_logit_edits(void* logits, int dtype, uint32_t rows, uint32_t vocab, uint32_t stride,
                            const void* edits, uint32_t n, int mode, cudaStream_t stream) {
  if (n == 0) return 0;
  logit_edits_kernel<<<blocks_for(n), kThreads, 0, stream>>>(logits, dtype, rows, vocab, stride,
                                                               static_cast<const LogitEdit*>(edits), n, mode);
  return static_cast<int>(cudaGetLastError());
}

int ig_sampling_token_bitmask(void* logits, int dtype, uint32_t vocab, uint32_t stride, const uint32_t* bitmask,
                              const int32_t* rows, uint32_t n, cudaStream_t stream) {
  if (n == 0) return 0;
  const int32_t words = static_cast<int32_t>((vocab + 31) / 32);
  const int32_t* mask = reinterpret_cast<const int32_t*>(bitmask);
  if (dtype == 0) {
    return static_cast<int>(BitmaskDispatchPacked<float>(static_cast<float*>(logits), mask, rows,
                                                         static_cast<int32_t>(vocab), static_cast<int32_t>(stride),
                                                         words, static_cast<int32_t>(n), stream));
  }
  return static_cast<int>(BitmaskDispatchPacked<__nv_bfloat16>(static_cast<__nv_bfloat16*>(logits), mask, rows,
                                                               static_cast<int32_t>(vocab), static_cast<int32_t>(stride),
                                                               words, static_cast<int32_t>(n), stream));
}

int ig_sampling_penalties_reset(float* frequency, float* presence, float* repetition, const int32_t* slots,
                                uint32_t n, uint32_t vocab, cudaStream_t stream) {
  uint64_t total = static_cast<uint64_t>(n) * vocab;
  if (total == 0) return 0;
  penalties_reset_kernel<<<blocks_for(total), kThreads, 0, stream>>>(frequency, presence, repetition, slots, n, vocab);
  return static_cast<int>(cudaGetLastError());
}

int ig_sampling_penalties_accumulate(float* frequency, float* presence, float* repetition, const int32_t* slot_of,
                                     const int32_t* tokens, const float* freq, const float* pres, const float* rep,
                                     uint32_t n, uint32_t slots, uint32_t vocab, cudaStream_t stream) {
  if (n == 0) return 0;
  penalties_accumulate_kernel<<<blocks_for(n), kThreads, 0, stream>>>(frequency, presence, repetition, slot_of, tokens,
                                                                        freq, pres, rep, n, slots, vocab);
  return static_cast<int>(cudaGetLastError());
}

int ig_sampling_penalties_apply(void* logits, int dtype, uint32_t rows, uint32_t vocab, uint32_t stride,
                                const float* frequency, const float* presence, const float* repetition,
                                const int32_t* slot_of_row, uint32_t slots, cudaStream_t stream) {
  uint64_t n = static_cast<uint64_t>(rows) * vocab;
  if (n == 0) return 0;
  penalties_apply_kernel<<<blocks_for(n), kThreads, 0, stream>>>(logits, dtype, rows, vocab, stride, frequency,
                                                                   presence, repetition, slot_of_row, slots);
  return static_cast<int>(cudaGetLastError());
}

int ig_sampling_softmax(float* logits, float* probs, uint32_t rows, uint32_t vocab, float* temperature,
                        void* workspace, size_t workspace_bytes, cudaStream_t stream) {
  if (rows == 0) return 0;
  return static_cast<int>(flashinfer::sampling::OnlineSoftmax<float>(logits, probs, rows, vocab, temperature, 1.0f,
                                                                     workspace, workspace_bytes,
                                                                     /*enable_pdl=*/false, stream));
}

size_t ig_sampling_radix_row_state_bytes() { return sizeof(flashinfer::sampling::RadixRowState); }

// Bytes of the row_states buffer of a launch over `rows` rows. FlashInfer's radix kernels use
// one RadixRowState per CTA group (num_groups = min(SMs / ctas_per_group, rows)), and the
// deterministic RadixTopKMultiCTA of ig_sampling_logprobs also places one
// RadixDeterministicCollectScratch per group right after them (topk.cuh,
// MaybeGetRadixDeterministicCollectScratchBuffer: row_states + num_groups). min(rows, SMs)
// groups of both bound every launch on this device.
int ig_sampling_row_states_bytes(uint32_t rows, size_t* bytes) {
  int device = 0, sms = 0;
  cudaError_t status = cudaGetDevice(&device);
  if (status == cudaSuccess) status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (status != cudaSuccess) return static_cast<int>(status);
  const size_t groups = std::min<size_t>(std::max<uint32_t>(rows, 1u), static_cast<size_t>(std::max(sms, 1)));
  *bytes = groups * (sizeof(flashinfer::sampling::RadixRowState) +
                     sizeof(flashinfer::sampling::RadixDeterministicCollectScratch));
  return 0;
}

// Rows of one RadixTopKRenormProbMultiCTA launch that keep every CTA group on one row.
// FlashInfer runs min(SMs / ctas_per_group, rows) groups and a group walks rows group_id,
// group_id + num_groups, ... reusing its RadixRowState: CTA 0 zeroes the group sum at the
// start of the next row with no barrier after its peers read the previous row's sum
// (topk.cuh, the "First CTA initializes" stores). A launch of at most SMs / ctas_per_group
// rows gives each group one row, and the next launch only starts after this one ends.
// ctas_per_group follows RadixTopKRenormProbMultiCTA's own computation (FP32, 1024 threads).
static uint32_t renorm_rows_per_launch(uint32_t vocab, uint32_t rows) {
  using namespace flashinfer::sampling;
  constexpr uint32_t kBlockThreads = 1024;
  int device = 0, sms = 0, smem = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess) {
    return 1;  // unknown device: one row per launch is always safe
  }
  constexpr size_t fixed = sizeof(uint32_t) * (256 + 256 + 4) + sizeof(float);
  constexpr size_t fixed_aligned = (fixed + 15) / 16 * 16;
  const size_t available = GetRadixTopKAvailableOrderedSmemBytes<kBlockThreads>(smem, fixed_aligned, false);
  if (available == 0) return rows;  // FlashInfer refuses the launch itself
  const uint32_t vec = std::gcd(16u / static_cast<uint32_t>(sizeof(float)), vocab);
  uint32_t max_chunk = static_cast<uint32_t>(available / sizeof(uint32_t)) / vec * vec;
  max_chunk = std::max(max_chunk, vec * kBlockThreads);
  const uint32_t ctas_per_group = (vocab + max_chunk - 1) / max_chunk;
  if (ctas_per_group <= 1) return rows;  // single-CTA rows share no global state
  return std::max(1u, static_cast<uint32_t>(sms) / ctas_per_group);
}

int ig_sampling_top_k_renorm(float* probs, float* out, int32_t* top_k, uint32_t rows, uint32_t vocab,
                             void* row_states, cudaStream_t stream) {
  if (rows == 0) return 0;
  const uint32_t step = renorm_rows_per_launch(vocab, rows);
  for (uint32_t first = 0; first < rows; first += step) {
    const uint32_t n = std::min(step, rows - first);
    const size_t at = static_cast<size_t>(first) * vocab;
    cudaError_t status = flashinfer::sampling::RadixTopKRenormProbMultiCTA<float, int32_t>(
        probs + at, out + at, top_k + first, n, 0, vocab,
        static_cast<flashinfer::sampling::RadixRowState*>(row_states), /*deterministic=*/true, stream);
    if (status != cudaSuccess) return static_cast<int>(status);
  }
  return 0;
}

int ig_sampling_top_p_renorm(float* probs, float* out, float* top_p, uint32_t rows, uint32_t vocab,
                             cudaStream_t stream) {
  if (rows == 0) return 0;
  return static_cast<int>(flashinfer::sampling::TopPRenormProb<float>(probs, out, top_p, rows, 1.0f, vocab, stream));
}

// FlashInfer 0.7.1's TopKTopPSamplingFromProb and MinPSamplingFromProb kernels read seed_arr[0]
// and offset_arr[0] only and take the row index within the launch as the Philox subsequence
// (sampling.cuh: philox_seed = seed_arr[0], curand_init(philox_seed, bx, philox_offset)). A row's
// stream would then depend on its place in the batch and on row 0's seed. Each row is therefore
// launched on its own, every per-row pointer advanced to it: the kernel sees bx = 0 and the row's
// own seed and offset, so a row's draw is a function of (its seed, its offset) only, wherever it
// sits in the batch. Host glue; the vendored kernels are unchanged.
int ig_sampling_top_k_top_p(float* probs, int32_t* top_k, float* top_p, uint64_t* seed, uint64_t* offset,
                            int32_t* samples, uint8_t* valid, uint32_t rows, uint32_t vocab, cudaStream_t stream) {
  for (uint32_t r = 0; r < rows; ++r) {
    cudaError_t status = flashinfer::sampling::TopKTopPSamplingFromProb<float, int32_t>(
        probs + static_cast<size_t>(r) * vocab, top_k + r, top_p + r, samples + r,
        reinterpret_cast<bool*>(valid + r), /*indices=*/nullptr, 1, 0, 1.0f, vocab,
        /*deterministic=*/true, seed + r, 0, offset + r, 0, stream);
    if (status != cudaSuccess) return static_cast<int>(status);
  }
  return 0;
}

// One launch per row, as ig_sampling_top_k_top_p (same kernel behaviour).
int ig_sampling_min_p(float* probs, float* min_p, uint64_t* seed, uint64_t* offset, int32_t* samples, uint8_t* valid,
                      uint32_t rows, uint32_t vocab, cudaStream_t stream) {
  for (uint32_t r = 0; r < rows; ++r) {
    cudaError_t status = flashinfer::sampling::MinPSamplingFromProb<float, int32_t>(
        probs + static_cast<size_t>(r) * vocab, min_p + r, samples + r, reinterpret_cast<bool*>(valid + r), nullptr,
        1, 0.0f, vocab, /*deterministic=*/true, seed + r, 0, offset + r, 0, stream);
    if (status != cudaSuccess) return static_cast<int>(status);
  }
  return 0;
}

int ig_sampling_min_p_renorm(float* probs, const float* min_p, uint32_t rows, uint32_t vocab, cudaStream_t stream) {
  if (rows == 0) return 0;
  min_p_renorm_kernel<<<rows, kRenormThreads, 0, stream>>>(probs, min_p, vocab);
  return static_cast<int>(cudaGetLastError());
}

int ig_sampling_uniform(uint32_t rows, uint32_t per_row, const uint64_t* seed, const uint64_t* offset, float* out,
                        cudaStream_t stream) {
  uint64_t n = static_cast<uint64_t>(rows) * per_row;
  if (n == 0) return 0;
  uniform_kernel<<<blocks_for(n), kThreads, 0, stream>>>(rows, per_row, seed, offset, out);
  return static_cast<int>(cudaGetLastError());
}

int ig_sampling_target_only(int32_t* predicts, int32_t* accept_index, int32_t* accept_count, int64_t* candidates,
                            int64_t* index, int64_t* next_token, int64_t* next_sibling, float* coins,
                            float* final_coins, float* target, float* draft, uint32_t batch, uint32_t num_speculative,
                            uint32_t num_draft, uint32_t vocab, float threshold_single, float threshold_acc,
                            cudaStream_t stream) {
  if (batch == 0) return 0;
  switch (std::gcd(4u, vocab)) {
    case 4:
      return static_cast<int>(TargetOnly<4>(predicts, accept_index, accept_count, candidates, index, next_token,
                                            next_sibling, coins, final_coins, target, draft, batch, num_speculative,
                                            num_draft, vocab, threshold_single, threshold_acc, stream));
    case 2:
      return static_cast<int>(TargetOnly<2>(predicts, accept_index, accept_count, candidates, index, next_token,
                                            next_sibling, coins, final_coins, target, draft, batch, num_speculative,
                                            num_draft, vocab, threshold_single, threshold_acc, stream));
    default:
      return static_cast<int>(TargetOnly<1>(predicts, accept_index, accept_count, candidates, index, next_token,
                                            next_sibling, coins, final_coins, target, draft, batch, num_speculative,
                                            num_draft, vocab, threshold_single, threshold_acc, stream));
  }
}

// Log probabilities: the chosen token's and the `k` largest, sorted, per row.
int ig_sampling_logprobs(float* probs, uint32_t rows, uint32_t vocab, const int32_t* chosen_rows,
                         const int32_t* chosen_tokens, float* chosen_out, uint32_t n_chosen, uint32_t k,
                         int32_t* top_ids, float* top_values, void* row_states, cudaStream_t stream) {
  if (n_chosen > 0) {
    log_gather_kernel<<<blocks_for(n_chosen), kThreads, 0, stream>>>(probs, vocab, chosen_rows, chosen_tokens,
                                                                       chosen_out, n_chosen);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
  }
  if (k == 0 || rows == 0) return 0;
  cudaError_t status = flashinfer::sampling::RadixTopKMultiCTA<float, int32_t>(
      probs, top_ids, top_values, /*top_k_arr=*/nullptr, rows, k, vocab,
      static_cast<flashinfer::sampling::RadixRowState*>(row_states), /*deterministic=*/true, stream);
  if (status != cudaSuccess) return static_cast<int>(status);
  status = flashinfer::sampling::StableSortTopKByValue<float, int32_t>(top_ids, top_values, rows, k, vocab, stream);
  if (status != cudaSuccess) return static_cast<int>(status);
  uint64_t n = static_cast<uint64_t>(rows) * k;
  log_inplace_kernel<<<blocks_for(n), kThreads, 0, stream>>>(top_values, n);
  return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
