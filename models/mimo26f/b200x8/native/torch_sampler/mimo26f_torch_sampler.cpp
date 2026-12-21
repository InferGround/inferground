// SGLang 0.5.23's greedy sampler with logprobs, called through torch's own ATen ops on one device row.
//
// What the competitor runs for a request with temperature 0, return_logprob and top_logprobs_num 20
// (srt/layers/logits_processor.py `_copy_logits_to_buffer`, srt/layers/sampler.py greedy branch,
// srt/layers/logprob_processor.py `OutputLogprobProcessor.compute_logprobs` and `get_top_logprobs_raw`):
//
//   logits   = next_token_logits.float()                 # bf16 [1, vocab] widened to fp32
//   next_id  = torch.argmax(logits, -1)
//   logprobs = torch.nn.functional.log_softmax(logits, dim=-1)
//   logprobs.clamp_(min=torch.finfo(torch.float32).min)
//   values, indices = logprobs.topk(20, dim=-1)          # largest, sorted
//   chosen   = logprobs[torch.arange(1), next_id]
//
// And the competitor's rotary table (srt/layers/rotary_embedding/base.py `RotaryEmbedding._compute_inv_freq` and
// `_compute_cos_sin_cache`, on the card, then `.to(torch.bfloat16)` as `_get_cos_sin_cache` casts it):
//
//   inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
//   t        = torch.arange(0, rows, dtype=torch.float)
//   freqs    = torch.einsum("i,j -> ij", t, inv_freq)
//   table    = torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(torch.bfloat16)
//
// And the multi-layer EAGLE (MTP) steps of the competitor that are torch ops on a B200 (FP32 logits from the
// logits processor; srt/speculative/multi_layer_eagle_draft_extend_cuda_graph_runner.py `_compute_topk` with
// srt/utils/common.py `fast_topk` at topk 1; srt/speculative/eagle_utils.py greedy and sampled verify, where
// sglang.kernels.ops.sampling.softmax falls back to torch.softmax on compute capability 10.0):
//
//   draft token:     probs = torch.softmax(logits, dim=-1); p, index = torch.max(probs, dim=-1, keepdim=True)
//   greedy verify:   target_predict = torch.argmax(logits, dim=-1)
//   sampled verify:  target_probs = torch.softmax(logits / temperatures, dim=-1)   # temperatures [rows, 1]
//
// These three entries leave their results on the device and do not synchronize the stream.
//
// And the two torch steps of the competitor's draft-extend CUDA graph after a verify (the single-graph runner of
// srt/speculative/multi_layer_eagle_draft_extend_cuda_graph_runner.py, where the logits of every row are kept
// and `_select_step_logits` picks each request's row; srt/models/mimo_v2_nextn.py and
// srt/layers/vocab_parallel_embedding.py at attention TP 1 for the embedding):
//
//   embedding:       e = F.embedding(input_ids.clamp(0, vocab - 1), embed_tokens.weight)   # index_select
//   draft token:     probs = torch.softmax(next_token_logits[select_index], dim=-1)
//                    p, index = torch.max(probs, dim=-1, keepdim=True)
//
// They take their device inputs by address (the graph's static buffers) and may be captured into the engine's
// CUDA graph: while the engine captures, torch's allocations on the capturing stream go to a private pool of
// the caching allocator that lives as long as the process (what torch.cuda.graph does for its own captures),
// so the addresses a captured op baked in are never handed to anything else.
//
// And the logprobs of the competitor's verify (srt/layers/logprob_processor.py `compute_spec_logprobs`, on the
// logits the verify edited in place: penalties, logit bias and grammar masks), see the last entry below.
//
// This file is host glue: it wraps the engine's device row with at::from_blob and calls those ATen ops, on
// torch's current stream (the engine makes its own stream current for torch), with torch's caching
// allocator. No kernel of its own. Built on the host against the competitor venv's torch; the engine
// dlopens it after preloading the same torch libraries.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/ops/from_blob.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/version.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

thread_local char last_error[512];

template <typename F>
int guarded(F f) noexcept {
  try {
    f();
    return 0;
  } catch (const std::exception& e) {
    std::snprintf(last_error, sizeof(last_error), "%s", e.what());
    return 1;
  } catch (...) {
    std::snprintf(last_error, sizeof(last_error), "unknown C++ exception");
    return 1;
  }
}

}  // namespace

extern "C" {

// The torch version this file was compiled against, "MAJOR.MINOR.PATCH".
const char* mimo26f_sampler_torch_version() {
  static const std::string v = std::to_string(TORCH_VERSION_MAJOR) + "." + std::to_string(TORCH_VERSION_MINOR) +
                               "." + std::to_string(TORCH_VERSION_PATCH);
  return v.c_str();
}

// The message of the last failed call on this thread.
const char* mimo26f_sampler_last_error() {
  return last_error;
}

// torch's current CUDA stream on `device` (the stream the ops below run on).
int mimo26f_sampler_current_stream(int32_t device, void** stream) {
  return guarded([&] { *stream = c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream(); });
}

// One greedy step on the bf16 logits row `logits` ([1, vocab], contiguous, on `device`). Writes the sampled
// id, the f32 bits of its logprob, and the top `k` (id, f32 bits of the logprob) in torch's order. Returns 0
// on success (results on the host, the stream synchronized by the copies), 1 on failure.
int mimo26f_sampler_greedy(const void* logits, int64_t vocab, int32_t device, int32_t k, int64_t* out_id,
                           uint32_t* out_chosen_bits, int64_t* out_top_ids, uint32_t* out_top_bits) {
  return guarded([&] {
    if (logits == nullptr || vocab <= 0 || k <= 0 || k > vocab) throw std::runtime_error("bad sampler arguments");
    const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    const auto opts = at::TensorOptions().dtype(at::kBFloat16).device(at::kCUDA, device);
    const at::Tensor raw = at::from_blob(const_cast<void*>(logits), {1, vocab}, opts);
    const at::Tensor row = raw.to(at::kFloat);
    const at::Tensor next = at::argmax(row, -1);
    at::Tensor logprobs = at::log_softmax(row, -1);
    logprobs.clamp_(std::numeric_limits<float>::lowest());
    const auto top = logprobs.topk(k, -1, /*largest=*/true, /*sorted=*/true);
    const at::Tensor chosen = logprobs.index({at::arange(1, next.options()), next});
    const at::Tensor next_h = next.to(at::kCPU);
    const at::Tensor chosen_h = chosen.to(at::kCPU);
    const at::Tensor vals_h = std::get<0>(top).to(at::kCPU).contiguous();
    const at::Tensor idx_h = std::get<1>(top).to(at::kCPU).contiguous();
    *out_id = next_h.item<int64_t>();
    const float c = chosen_h.item<float>();
    std::memcpy(out_chosen_bits, &c, 4);
    const float* v = vals_h.data_ptr<float>();
    const int64_t* i = idx_h.data_ptr<int64_t>();
    for (int32_t j = 0; j < k; ++j) {
      out_top_ids[j] = i[j];
      std::memcpy(&out_top_bits[j], &v[j], 4);
    }
  });
}

// The same greedy step on `rows` bf16 logits rows (`logits` [rows, vocab], contiguous, on `device`), as the
// competitor runs it on a batch: every op over the whole [rows, vocab] tensor, `torch.arange(rows)` in the
// gather. Writes per row the sampled id, the f32 bits of its logprob, and the top `k` (id, f32 bits) in torch's
// order (row r at `out_top_*[r * k ..]`). Returns 0 on success, 1 on failure.
int mimo26f_sampler_greedy_rows(const void* logits, int64_t rows, int64_t vocab, int32_t device, int32_t k,
                                int64_t* out_ids, uint32_t* out_chosen_bits, int64_t* out_top_ids,
                                uint32_t* out_top_bits) {
  return guarded([&] {
    if (logits == nullptr || rows <= 0 || vocab <= 0 || k <= 0 || k > vocab) throw std::runtime_error("bad sampler arguments");
    const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    const auto opts = at::TensorOptions().dtype(at::kBFloat16).device(at::kCUDA, device);
    const at::Tensor raw = at::from_blob(const_cast<void*>(logits), {rows, vocab}, opts);
    const at::Tensor batch = raw.to(at::kFloat);
    const at::Tensor next = at::argmax(batch, -1);
    at::Tensor logprobs = at::log_softmax(batch, -1);
    logprobs.clamp_(std::numeric_limits<float>::lowest());
    const auto top = logprobs.topk(k, -1, /*largest=*/true, /*sorted=*/true);
    const at::Tensor chosen = logprobs.index({at::arange(rows, next.options()), next});
    const at::Tensor next_h = next.to(at::kCPU).contiguous();
    const at::Tensor chosen_h = chosen.to(at::kCPU).contiguous();
    const at::Tensor vals_h = std::get<0>(top).to(at::kCPU).contiguous();
    const at::Tensor idx_h = std::get<1>(top).to(at::kCPU).contiguous();
    const int64_t* n = next_h.data_ptr<int64_t>();
    const float* c = chosen_h.data_ptr<float>();
    const float* v = vals_h.data_ptr<float>();
    const int64_t* i = idx_h.data_ptr<int64_t>();
    for (int64_t r = 0; r < rows; ++r) {
      out_ids[r] = n[r];
      std::memcpy(&out_chosen_bits[r], &c[r], 4);
      for (int32_t j = 0; j < k; ++j) {
        out_top_ids[r * k + j] = i[r * k + j];
        std::memcpy(&out_top_bits[r * k + j], &v[r * k + j], 4);
      }
    }
  });
}

// The draft head's token on `rows` FP32 logits rows (`logits` [rows, vocab], contiguous, on `device`): the softmax
// into `probs` (FP32 [rows, vocab], device), then its maximum per row into `out_p` (FP32 [rows], device) and its
// index into `out_index` (int64 [rows], device). Returns 0 when the ops are enqueued, 1 on failure.
int mimo26f_sampler_draft_top1(const void* logits, int64_t rows, int64_t vocab, int32_t device, void* probs,
                               void* out_p, void* out_index) {
  return guarded([&] {
    if (logits == nullptr || probs == nullptr || out_p == nullptr || out_index == nullptr || rows <= 0 || vocab <= 0)
      throw std::runtime_error("bad draft arguments");
    const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    const auto f32 = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, device);
    const at::Tensor x = at::from_blob(const_cast<void*>(logits), {rows, vocab}, f32);
    at::Tensor p = at::from_blob(probs, {rows, vocab}, f32);
    at::Tensor values = at::from_blob(out_p, {rows, 1}, f32);
    at::Tensor indices = at::from_blob(out_index, {rows, 1}, f32.dtype(at::kLong));
    at::softmax_out(p, x, -1);
    at::max_out(values, indices, p, -1, /*keepdim=*/true);
  });
}

// The greedy verify target on `rows` FP32 logits rows (`logits` [rows, vocab], contiguous, on `device`): the argmax
// per row into `out_index` (int64 [rows], device). Returns 0 when the op is enqueued, 1 on failure.
int mimo26f_sampler_argmax_f32(const void* logits, int64_t rows, int64_t vocab, int32_t device, void* out_index) {
  return guarded([&] {
    if (logits == nullptr || out_index == nullptr || rows <= 0 || vocab <= 0) throw std::runtime_error("bad argmax arguments");
    const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    const auto f32 = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, device);
    const at::Tensor x = at::from_blob(const_cast<void*>(logits), {rows, vocab}, f32);
    at::Tensor indices = at::from_blob(out_index, {rows}, f32.dtype(at::kLong));
    at::argmax_out(indices, x, -1, /*keepdim=*/false);
  });
}

// The sampled verify's target probabilities on `rows` FP32 logits rows (`logits` [rows, vocab], contiguous, on
// `device`) with one temperature per row (`temperatures` FP32 [rows], device): softmax(logits / temperature) into
// `probs` (FP32 [rows, vocab], device). The division makes a temporary [rows, vocab] tensor, as the competitor's
// does. Returns 0 when the ops are enqueued, 1 on failure.
int mimo26f_sampler_temperature_softmax(const void* logits, const void* temperatures, int64_t rows, int64_t vocab,
                                        int32_t device, void* probs) {
  return guarded([&] {
    if (logits == nullptr || temperatures == nullptr || probs == nullptr || rows <= 0 || vocab <= 0)
      throw std::runtime_error("bad softmax arguments");
    const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    const auto f32 = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, device);
    const at::Tensor x = at::from_blob(const_cast<void*>(logits), {rows, vocab}, f32);
    const at::Tensor t = at::from_blob(const_cast<void*>(temperatures), {rows, 1}, f32);
    at::Tensor p = at::from_blob(probs, {rows, vocab}, f32);
    at::softmax_out(p, x / t, -1);
  });
}

// The verify's logprobs on the rows `index` (int64 [m], device) of the FP32 logits `logits` ([rows, vocab], on
// `device`), each row divided by its temperature (`temperatures` FP32 [m], device: 1 for every row of a batch whose
// requests are all greedy, where the competitor does not divide, so the values are the same):
//
//   logprobs = torch.nn.functional.log_softmax(logits[index] / temperatures, dim=-1)
//   logprobs.clamp_(min=torch.finfo(torch.float32).min)
//   chosen   = logprobs.gather(1, predict[index].long().view(-1, 1))
//   values, ids = logprobs.topk(k, dim=-1)
//
// `predict` (int32 [rows], device) holds the accept step's tokens. Writes `out_chosen` (FP32 [m]), `out_values`
// (FP32 [m, k]) and `out_ids` (int64 [m, k]) on the device. Returns 0 when the ops are enqueued, 1 on failure.
int mimo26f_sampler_spec_logprobs(const void* logits, int64_t rows, int64_t vocab, const void* index, int64_t m,
                                  const void* temperatures, const void* predict, int32_t device, int32_t k,
                                  void* out_chosen, void* out_values, void* out_ids) {
  return guarded([&] {
    if (logits == nullptr || index == nullptr || temperatures == nullptr || predict == nullptr ||
        out_chosen == nullptr || out_values == nullptr || out_ids == nullptr || rows <= 0 || vocab <= 0 || m <= 0 ||
        k <= 0 || k > vocab)
      throw std::runtime_error("bad logprob arguments");
    const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    const auto f32 = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, device);
    const at::Tensor x = at::from_blob(const_cast<void*>(logits), {rows, vocab}, f32);
    const at::Tensor idx = at::from_blob(const_cast<void*>(index), {m}, f32.dtype(at::kLong));
    const at::Tensor t = at::from_blob(const_cast<void*>(temperatures), {m, 1}, f32);
    const at::Tensor p = at::from_blob(const_cast<void*>(predict), {rows}, f32.dtype(at::kInt));
    at::Tensor logprobs = at::log_softmax(x.index({idx}) / t, -1);
    logprobs.clamp_(std::numeric_limits<float>::lowest());
    at::Tensor chosen = at::from_blob(out_chosen, {m, 1}, f32);
    at::Tensor values = at::from_blob(out_values, {m, k}, f32);
    at::Tensor ids = at::from_blob(out_ids, {m, k}, f32.dtype(at::kLong));
    at::gather_out(chosen, logprobs, 1, p.index({idx}).to(at::kLong).view({-1, 1}));
    at::topk_out(values, ids, logprobs, k, -1, /*largest=*/true, /*sorted=*/true);
  });
}

// The competitor's rotary table of `rows` positions at base `base`, computed on `device`: bf16 [rows, dim] into the
// host buffer `out`, each row its dim / 2 cosines, then its dim / 2 sines. The memory goes back to the card.
// Returns 0 on success, 1 on failure.
int mimo26f_sampler_rope_table(int64_t rows, int64_t dim, double base, int32_t device, uint16_t* out) {
  return guarded([&] {
    if (out == nullptr || rows <= 0 || dim <= 0 || dim % 2 != 0) throw std::runtime_error("bad rotary table arguments");
    const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    {
      const auto f32 = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, device);
      const at::Tensor inv_freq = at::pow(at::Scalar(base), at::arange(0, dim, 2, f32) / dim).reciprocal() * 1.0;
      const at::Tensor t = at::arange(0, rows, f32);
      const at::Tensor freqs = at::einsum("i,j -> ij", {t, inv_freq});
      const at::Tensor table = at::cat({freqs.cos(), freqs.sin()}, -1).to(at::kBFloat16).to(at::kCPU).contiguous();
      std::memcpy(out, table.data_ptr(), static_cast<size_t>(rows) * static_cast<size_t>(dim) * 2);
    }
    c10::cuda::CUDACachingAllocator::emptyCache();
  });
}

// The draft-extend embedding on `rows` int64 token ids at `ids` (device): the ids clamped to [0, vocab - 1] into
// `clamped` (int64 [rows], device), then the rows of the bf16 table `table` ([vocab, hidden], device) they name
// into `out` (bf16 [rows, hidden], device). Returns 0 when the ops are enqueued, 1 on failure.
int mimo26f_sampler_embed_rows(const void* ids, int64_t rows, const void* table, int64_t vocab, int64_t hidden,
                               int32_t device, void* clamped, void* out) {
  return guarded([&] {
    if (ids == nullptr || table == nullptr || clamped == nullptr || out == nullptr || rows <= 0 || vocab <= 0 || hidden <= 0)
      throw std::runtime_error("bad embedding arguments");
    const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    const auto i64 = at::TensorOptions().dtype(at::kLong).device(at::kCUDA, device);
    const auto bf16 = at::TensorOptions().dtype(at::kBFloat16).device(at::kCUDA, device);
    const at::Tensor x = at::from_blob(const_cast<void*>(ids), {rows}, i64);
    at::Tensor c = at::from_blob(clamped, {rows}, i64);
    const at::Tensor w = at::from_blob(const_cast<void*>(table), {vocab, hidden}, bf16);
    at::Tensor e = at::from_blob(out, {rows, hidden}, bf16);
    at::clamp_out(c, x, at::Scalar(int64_t{0}), at::Scalar(vocab - 1));
    at::index_select_out(e, w, 0, c);
  });
}

// The draft token of `n` requests from `rows` FP32 logits rows (`logits` [rows, vocab], contiguous, on `device`):
// the rows `select` names (int64 [n], device) gathered into `picked` (FP32 [n, vocab], device), their softmax into
// `probs` (FP32 [n, vocab]), its maximum per row into `out_p` (FP32 [n]) and its index into `out_index` (int64
// [n]). Returns 0 when the ops are enqueued, 1 on failure.
int mimo26f_sampler_draft_top1_rows(const void* logits, int64_t rows, int64_t vocab, const void* select, int64_t n,
                                    int32_t device, void* picked, void* probs, void* out_p, void* out_index) {
  return guarded([&] {
    if (logits == nullptr || select == nullptr || picked == nullptr || probs == nullptr || out_p == nullptr ||
        out_index == nullptr || rows <= 0 || vocab <= 0 || n <= 0 || n > rows)
      throw std::runtime_error("bad draft arguments");
    const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    const auto f32 = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, device);
    const at::Tensor x = at::from_blob(const_cast<void*>(logits), {rows, vocab}, f32);
    const at::Tensor idx = at::from_blob(const_cast<void*>(select), {n}, f32.dtype(at::kLong));
    at::Tensor sel = at::from_blob(picked, {n, vocab}, f32);
    at::Tensor p = at::from_blob(probs, {n, vocab}, f32);
    at::Tensor values = at::from_blob(out_p, {n, 1}, f32);
    at::Tensor indices = at::from_blob(out_index, {n, 1}, f32.dtype(at::kLong));
    c10::List<std::optional<at::Tensor>> which;
    which.push_back(idx);
    at::index_out(sel, x, which);
    at::softmax_out(p, sel, -1);
    at::max_out(values, indices, p, -1, /*keepdim=*/true);
  });
}

// Starts routing torch's allocations on `stream` (the engine's stream, which the engine is capturing) on `device`
// to the private pool `pool` ({0, 0}: a new pool, whose id is written back). Returns 0 on success, 1 on failure.
int mimo26f_sampler_capture_pool_begin(int32_t device, void* stream, uint64_t* pool) {
  return guarded([&] {
    if (stream == nullptr || pool == nullptr) throw std::runtime_error("bad capture pool arguments");
    const auto dev = static_cast<c10::DeviceIndex>(device);
    c10::cuda::MempoolId_t id{pool[0], pool[1]};
    if (id.first == 0 && id.second == 0) {
      id = at::cuda::graph_pool_handle();
      pool[0] = id.first;
      pool[1] = id.second;
    }
    const auto capturing = static_cast<cudaStream_t>(stream);
    c10::cuda::CUDACachingAllocator::beginAllocateToPool(dev, id, [capturing](cudaStream_t s) { return s == capturing; });
    c10::cuda::CUDACachingAllocator::markCaptureBegin(dev);
  });
}

// Ends the routing mimo26f_sampler_capture_pool_begin started (the pool and its memory stay). Returns 0 on
// success, 1 on failure.
int mimo26f_sampler_capture_pool_end(int32_t device, const uint64_t* pool) {
  return guarded([&] {
    if (pool == nullptr || (pool[0] == 0 && pool[1] == 0)) throw std::runtime_error("bad capture pool arguments");
    const auto dev = static_cast<c10::DeviceIndex>(device);
    c10::cuda::CUDACachingAllocator::endAllocateToPool(dev, c10::cuda::MempoolId_t{pool[0], pool[1]});
    c10::cuda::CUDACachingAllocator::markCaptureEnd(dev);
  });
}

}  // extern "C"
