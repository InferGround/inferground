#ifndef IG_MIMO26F_CAPACITY_INPUT_TOKENS
#define IG_MIMO26F_CAPACITY_INPUT_TOKENS 128
#endif
// The rows per rank of an expanded (decode, verify) round. It keeps its own bound
// so that a larger prefill chunk neither grows the expanded receive extent nor changes the
// kernels of the decode path. DeepEP lays the token buffer out per call and keeps its signals
// in a workspace of fixed layout, so rounds with different bounds share one buffer.
#ifndef IG_MIMO26F_CAPACITY_EXPANDED_TOKENS
#define IG_MIMO26F_CAPACITY_EXPANDED_TOKENS IG_MIMO26F_CAPACITY_INPUT_TOKENS
#endif
#include "transport.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#include <c10/cuda/CUDAGuard.h>
#include <nccl.h>
#include <torch/python.h>

#include "csrc/elastic/buffer.hpp"
#include "csrc/jit/api.hpp"

using deep_ep::elastic::ElasticBuffer;

namespace {
constexpr int ranks = 8;
constexpr int experts = 256;
constexpr int hidden = 6144;
constexpr int topk = 8;
constexpr int capacity = IG_MIMO26F_CAPACITY_INPUT_TOKENS;
constexpr int expanded_tokens = IG_MIMO26F_CAPACITY_EXPANDED_TOKENS;
static_assert(expanded_tokens > 0 && expanded_tokens <= capacity,
              "The expanded bound cannot exceed the buffer's row bound");
constexpr int alignment = 128;
constexpr int scale_words = hidden / 512;
constexpr int dispatch_sms = 64;
constexpr int direct_qps = 9;
constexpr int allocated_qps = 17;
constexpr int64_t aligned_expert_rows(int64_t tokens) {
    return ((ranks * tokens * topk + (alignment - 1) * (experts / ranks) + alignment - 1) / alignment) * alignment;
}
// Rows of the expanded receive layout, and the most expert-aligned rows a prefill round can
// receive (its consumer checks the rows against its own workspace).
constexpr int expanded_capacity = static_cast<int>(aligned_expert_rows(expanded_tokens));
constexpr int64_t contiguous_bound = aligned_expert_rows(capacity);

thread_local char last_error[512] = {};
std::mutex process_mutex;
int process_rank = -1;
bool live_session = false;
bool cold_failure = false;

int fail(const char *message) noexcept {
    std::snprintf(last_error, sizeof(last_error), "%s", message);
    return 1;
}

void require(bool condition, const char *message) {
    if (!condition) throw std::invalid_argument(message);
}

void check_cuda(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

void check_nccl(ncclResult_t code) {
    if (code != ncclSuccess) throw std::runtime_error(ncclGetErrorString(code));
}

cudaStream_t checked_stream(void *raw, int rank) {
    auto stream = static_cast<cudaStream_t>(raw);
    int device = -1;
    require(stream != nullptr, "An explicit non-default CUDA stream is required");
    check_cuda(cudaStreamGetDevice(stream, &device));
    require(device == rank, "The stream belongs to another CUDA device");
    cudaStreamCaptureStatus capture;
    check_cuda(cudaStreamIsCapturing(stream, &capture));
    require(capture == cudaStreamCaptureStatusNone, "The eager transport adapter refuses graph capture");
    return stream;
}

uint64_t matrix_bytes(int64_t rows, int64_t columns, int64_t row_stride,
                      int64_t column_stride, size_t element_size) {
    if (rows == 0) return 0;
    return ((rows - 1) * row_stride + (columns - 1) * column_stride + 1) * element_size;
}

void check_pointer(void *data, int rank) {
    cudaPointerAttributes pointer{};
    require(data != nullptr, "A fixed frame requires device storage");
    check_cuda(cudaPointerGetAttributes(&pointer, data));
    require(pointer.type == cudaMemoryTypeDevice && pointer.device == rank,
            "Matrix does not belong to the rank's CUDA device");
}

at::Tensor borrow(const r5_ep_matrix &matrix, int rank, int64_t rows, int64_t columns,
                  int64_t row_stride, int64_t column_stride, at::ScalarType type, bool checked) {
    require(matrix.rows == rows && matrix.columns == columns &&
            matrix.row_stride == row_stride && matrix.column_stride == column_stride,
            "Invalid matrix geometry or strides");
    const auto options = at::TensorOptions().dtype(type).device(at::kCUDA, rank);
    if (rows == 0) {
        require(matrix.bytes == 0, "An empty matrix must have zero bytes");
        return at::empty_strided({rows, columns}, {row_stride, column_stride}, options);
    }
    require(matrix.data != nullptr && matrix.bytes >=
            matrix_bytes(rows, columns, row_stride, column_stride, c10::elementSize(type)),
            "Matrix storage is too short");
    if (!checked) check_pointer(matrix.data, rank);
    return at::from_blob(matrix.data, {rows, columns}, {row_stride, column_stride}, options);
}

r5_ep_matrix expose(const at::Tensor &tensor) {
    const auto rows = tensor.size(0);
    const auto columns = tensor.dim() == 1 ? 1 : tensor.size(1);
    const auto row_stride = tensor.stride(0);
    const auto column_stride = tensor.dim() == 1 ? 1 : tensor.stride(1);
    return {tensor.data_ptr(), matrix_bytes(rows, columns, row_stride, column_stride,
                                           tensor.element_size()),
            rows, columns, row_stride, column_stride};
}

struct Round {
    uint64_t sequence = 0;
    cudaStream_t stream = nullptr;
    bool combined = false;
    bool expanded = true;
    std::array<at::Tensor, 4> inputs;
    at::Tensor recv_x;
    at::Tensor recv_scales;
    at::Tensor recv_weights;
    at::Tensor recv_ids;
    at::Tensor copied_ids;
    at::Tensor rank_prefix;
    at::Tensor expert_prefix;
    at::Tensor src_metadata;
    std::optional<at::Tensor> token_metadata;
    std::optional<at::Tensor> channel_list;
    at::Tensor weighted;
    at::Tensor result;
    // An asynchronous combine's completion on DeepEP's communication stream; the
    // compute stream waits for it (r10_ep_combine_wait) before reading `result`.
    std::optional<deep_ep::EventHandle> combine_event;
    // Non-expanded (prefill) rounds: total expert-aligned received rows, from the per-expert
    // counts DeepEP's CPU sync already returned.
    int64_t contiguous_rows = -1;
};

// Debug check: also read the device prefix sum and require it to equal the host sum.
bool check_expert_prefix() {
    static const bool enabled = [] {
        const char *value = std::getenv("IG_MIMO26F_DEBUG_CHECK_EXPERT_PREFIX");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}

// Grouped-rows debug log (IG_MIMO26F_DEBUG_LOG_GROUPED_ROWS=1): for every non-expanded (prefill)
// dispatch, this rank's sent rows, received tokens, aligned grouped rows and the unaligned
// per-local-expert row counts (a device bincount of the received top-k ids, read back with a
// synchronization), so the load of larger chunks can be summed offline.
bool log_grouped_rows() {
    static const bool enabled = [] {
        const char *value = std::getenv("IG_MIMO26F_DEBUG_LOG_GROUPED_ROWS");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}
}  // namespace

struct r5_ep_session {
    int rank = -1;
    uint64_t last_retired = 0;
    bool poisoned = false;
    std::unique_ptr<ElasticBuffer> buffer;
    std::unique_ptr<Round> round;
    std::thread::id owner = std::this_thread::get_id();
    cudaStream_t fixed_stream = nullptr;
    std::array<void *, 5> frame{};
};

namespace {
cudaStream_t layer_stream(const r5_ep_session &session, void *raw) {
    if (!session.fixed_stream) return checked_stream(raw, session.rank);
    require(session.owner == std::this_thread::get_id() && raw == session.fixed_stream,
            "Fixed transport frame requires its admitted actor and stream");
    return session.fixed_stream;
}
}  // namespace

extern "C" __attribute__((visibility("default")))
const char *r5_ep_last_error() {
    return last_error;
}

extern "C" __attribute__((visibility("default")))
int r5_ep_open(int rank, const char *ep_root, const char *cuda_root,
               const char *nccl_root, void *communicator, r5_ep_session **out) {
    if (!out) return fail("Session output pointer is required");
    *out = nullptr;
    try {
        require(rank >= 0 && rank < ranks && communicator && ep_root && cuda_root && nccl_root,
                "Invalid EP8 rank, paths or communicator");
        std::lock_guard lock(process_mutex);
        require(!cold_failure && !live_session && (process_rank == -1 || process_rank == rank),
                "This process has already claimed a different DeepEP rank or a live session");
        auto comm = static_cast<ncclComm_t>(communicator);
        int count = 0, actual_rank = -1;
        check_nccl(ncclCommCount(comm, &count));
        check_nccl(ncclCommUserRank(comm, &actual_rank));
        require(count == ranks && actual_rank == rank, "NCCL communicator does not match EP8");
        c10::cuda::CUDAGuard guard(rank);
        deep_ep::jit::init(ep_root, cuda_root, nccl_root);
        const auto opaque_comm = reinterpret_cast<int64_t>(comm);
        const auto bytes = ElasticBuffer::calculate_buffer_size(opaque_comm, capacity, hidden, topk,
                                                                true, false, true);
        auto session = std::make_unique<r5_ep_session>();
        session->rank = rank;
        process_rank = rank;
        cold_failure = true;
        session->buffer = std::make_unique<ElasticBuffer>(
            rank, ranks, opaque_comm, deep_ep::symmetric::cpu_comm_t{}, bytes, 0,
            false, true, false, 0, allocated_qps, 300, 100, true);
        cold_failure = false;
        live_session = true;
        *out = session.release();
        return 0;
    } catch (const std::exception &error) {
        return fail(error.what());
    } catch (...) {
        return fail("Unexpected DeepEP open exception");
    }
}

extern "C" __attribute__((visibility("default")))
int r5_ep_bind_frame(r5_ep_session *session, void *raw_stream, void *fp8, void *scales,
                      void *ids, void *weights, void *weighted) {
    if (!session || session->poisoned || session->round || session->fixed_stream ||
        session->owner != std::this_thread::get_id()) {
        return fail("A healthy transport may bind one fixed frame before use");
    }
    try {
        const auto stream = checked_stream(raw_stream, session->rank);
        const std::array<void *, 5> frame = {fp8, scales, ids, weights, weighted};
        for (auto *data : frame) check_pointer(data, session->rank);
        session->frame = frame;
        session->fixed_stream = stream;
        return 0;
    } catch (const std::exception &error) {
        return fail(error.what());
    } catch (...) {
        return fail("Unexpected fixed frame admission exception");
    }
}

static int dispatch(r5_ep_session *session, void *raw_stream, uint64_t sequence,
                    const r5_ep_matrix *x, const r5_ep_matrix *sf,
                    const r5_ep_matrix *ids, const r5_ep_matrix *weights,
                    r5_ep_dispatch_result *out, r5_ep_matrix *local_ids) {
    if (!session || !x || !sf || !ids || !weights || !out)
        return fail("Dispatch pointers are required");
    *out = {};
    bool submitted = false;
    try {
        require(!session->poisoned && !session->round && sequence > session->last_retired,
                "Dispatch sequence is stale or a round is still live");
        const int round_capacity = local_ids ? capacity : expanded_tokens;
        require(x->rows >= 0 && x->rows <= round_capacity, "Source rows exceed capacity");
        const auto stream = layer_stream(*session, raw_stream);
        if (local_ids) {
            require(x->rows != 0, "Prefill requires a real or dummy source row");
            cudaStreamCaptureStatus capture;
            check_cuda(cudaStreamIsCapturing(stream, &capture));
            require(capture == cudaStreamCaptureStatusNone, "Exact prefill refuses graph capture");
        }
        const bool prepared = session->fixed_stream != nullptr;
        if (prepared) {
            require(x->data == session->frame[0] && sf->data == session->frame[1] &&
                    ids->data == session->frame[2] && weights->data == session->frame[3],
                    "Dispatch inputs differ from the admitted frame");
        }
        c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(stream, session->rank));
        auto round = std::make_unique<Round>();
        round->sequence = sequence;
        round->stream = stream;
        round->expanded = local_ids == nullptr;
        const auto rows = x->rows;
        const auto aligned_rows = ((rows + 3) / 4) * 4;
        round->inputs = {
            borrow(*x, session->rank, rows, hidden, hidden, 1, at::kFloat8_e4m3fn, prepared),
            borrow(*sf, session->rank, rows, scale_words, 1, aligned_rows, at::kInt, prepared),
            borrow(*ids, session->rank, rows, topk, topk, 1, at::kLong, prepared),
            borrow(*weights, session->rank, rows, topk, topk, 1, at::kFloat, prepared),
        };
        session->round = std::move(round);
        auto &r = *session->round;
        const auto none = std::nullopt;
        submitted = true;
        auto result = session->buffer->dispatch(
            r.inputs[0], r.inputs[1], r.inputs[2], r.inputs[3], none,
            none, none, none, none, none, none, none, none, none, none,
            round_capacity, experts, alignment, dispatch_sms, direct_qps, none, none,
            false, false, true, !r.expanded, r.expanded, false, true);
        r.recv_x = std::move(std::get<0>(result));
        r.recv_scales = std::move(std::get<1>(result).value());
        r.recv_weights = std::move(std::get<3>(result).value());
        r.copied_ids = std::move(std::get<4>(result).value());
        r.rank_prefix = std::move(std::get<8>(result));
        r.expert_prefix = std::move(std::get<9>(result));
        r.src_metadata = std::move(std::get<11>(result));
        r.token_metadata = std::move(std::get<13>(result));
        r.channel_list = std::move(std::get<14>(result));
        require(!std::get<15>(result), "Unexpected dispatch event for ordered compute stream");
        if (r.expanded) {
            const auto received = r.recv_x.size(0);
            require(received == expanded_capacity && r.recv_scales.size(0) == received
                        && r.recv_weights.size(0) == received,
                    "Unexpected expanded decode dispatch extent");
        } else {
            const auto received = std::get<5>(result);
            r.recv_ids = std::move(std::get<2>(result).value());
            require(received >= 0 && received <= capacity * ranks
                        && r.recv_x.size(0) >= received && r.recv_scales.size(0) >= received
                        && r.recv_ids.size(0) >= received && r.recv_weights.size(0) >= received
                        && r.recv_ids.dim() == 2 && r.recv_ids.size(1) == topk
                        && r.recv_weights.dim() == 2 && r.recv_weights.size(1) == topk,
                    "Unexpected non-expanded prefill dispatch extent");
            r.recv_x = r.recv_x.narrow(0, 0, received);
            r.recv_scales = r.recv_scales.narrow(0, 0, received);
            r.recv_ids = r.recv_ids.narrow(0, 0, received);
            r.recv_weights = r.recv_weights.narrow(0, 0, received);
            // The CPU sync returned the per-expert counts, already aligned to `alignment`
            // (the notify warps align them before the host write and the prefix sum), so
            // their sum is the last element of the device prefix sum without a readback.
            const auto &counts = std::get<7>(result);
            require(static_cast<int>(counts.size()) == experts / ranks,
                    "Unexpected per-expert count list extent");
            int64_t total = 0;
            for (const int count : counts) {
                require(count >= 0 && count % alignment == 0, "Unaligned per-expert count");
                total += count;
            }
            r.contiguous_rows = total;
            if (log_grouped_rows()) {
                const auto local = r.recv_ids.flatten();
                const auto counts_unaligned =
                    at::bincount(local.masked_select(local.ge(0)), {}, experts / ranks).cpu();
                std::string line = "IG_MIMO26F_P6D_GROUPED rank=" + std::to_string(session->rank)
                    + " sequence=" + std::to_string(sequence) + " rows=" + std::to_string(x->rows)
                    + " received=" + std::to_string(received) + " aligned=" + std::to_string(total)
                    + " counts=";
                for (int64_t e = 0; e < counts_unaligned.size(0); ++e) {
                    if (e) line += ',';
                    line += std::to_string(counts_unaligned[e].item<int64_t>());
                }
                std::fprintf(stderr, "%s\n", line.c_str());
            }
            *local_ids = expose(r.recv_ids);
        }
        *out = {expose(r.recv_x), expose(r.recv_scales), expose(r.recv_weights), expose(r.expert_prefix)};
        return 0;
    } catch (const std::exception &error) {
        if (submitted) session->poisoned = true;
        return fail(error.what());
    } catch (...) {
        if (submitted) session->poisoned = true;
        return fail("Unexpected DeepEP dispatch exception");
    }
}

extern "C" __attribute__((visibility("default")))
int r5_ep_dispatch(r5_ep_session *session, void *stream, uint64_t sequence,
                   const r5_ep_matrix *x, const r5_ep_matrix *scales, const r5_ep_matrix *ids,
                   const r5_ep_matrix *weights, r5_ep_dispatch_result *out) {
    return dispatch(session, stream, sequence, x, scales, ids, weights, out, nullptr);
}

extern "C" __attribute__((visibility("default")))
int r5_ep_dispatch_prefill(r5_ep_session *session, void *stream, uint64_t sequence,
                           const r5_ep_matrix *x, const r5_ep_matrix *scales, const r5_ep_matrix *ids,
                           const r5_ep_matrix *weights, r5_ep_prefill_result *out) {
    if (!out) return fail("Prefill output pointer is required");
    *out = {};
    const auto rc = dispatch(session, stream, sequence, x, scales, ids, weights,
                             &out->tensors, &out->local_expert_ids);
    if (rc != 0) return rc;
    try {
        const auto &prefix = session->round->expert_prefix;
        require(prefix.dim() == 1 && prefix.numel() == experts / ranks,
                "Invalid expert prefix extent");
        const auto rows = session->round->contiguous_rows;
        if (check_expert_prefix()) {
            c10::cuda::CUDAStreamGuard guard(
                c10::cuda::getStreamFromExternal(session->round->stream, session->rank));
            const auto device = prefix.select(0, experts / ranks - 1).item<int32_t>();
            require(device == rows, "Host expert count sum differs from the device prefix sum");
        }
        require(rows >= 0 && rows <= contiguous_bound && rows % alignment == 0,
                "Invalid contiguous expert extent");
        out->contiguous_rows = rows;
        return 0;
    } catch (const std::exception &error) {
        session->poisoned = true;
        return fail(error.what());
    } catch (...) {
        session->poisoned = true;
        return fail("Unexpected contiguous expert extent exception");
    }
}

static int combine(r5_ep_session *session, void *raw_stream, uint64_t sequence,
                   const r5_ep_matrix *weighted, r5_ep_matrix *out, bool async, int sms) {
    if (!session || !weighted || !out) return fail("Combine pointers are required");
    *out = {};
    bool submitted = false;
    try {
        require(!session->poisoned && session->round && !session->round->combined &&
                session->round->sequence == sequence && session->round->stream == raw_stream,
                "Combine must consume the current dispatch sequence on its original stream");
        require(sms > 0 && sms <= 148 && sms % 2 == 0, "Combine SM count must be even and at most 148");
        auto &r = *session->round;
        require(!async || !r.expanded, "Asynchronous combine is for the prefill (normal) layout");
        const auto stream = layer_stream(*session, raw_stream);
        const bool prepared = session->fixed_stream != nullptr;
        require(!prepared || weighted->data == session->frame[4],
                "Combine inputs differ from the admitted frame");
        c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(stream, session->rank));
        r.weighted = borrow(*weighted, session->rank, r.recv_x.size(0), hidden, hidden, 1,
                            at::kBFloat16, prepared);
        r.combined = true;
        const auto none = std::nullopt;
        submitted = true;
        auto result = session->buffer->combine(
            r.weighted, r.expanded ? none : std::make_optional(r.recv_weights),
            none, none, r.src_metadata, r.copied_ids, r.rank_prefix,
            r.token_metadata, r.channel_list, experts, r.expanded ? expanded_tokens : capacity,
            sms, direct_qps,
            none, none, async, false, r.expanded);
        r.result = std::move(std::get<0>(result));
        if (async) {
            require(std::get<2>(result).has_value(), "Asynchronous combine returned no event");
            r.combine_event = std::move(std::get<2>(result));
        } else {
            require(!std::get<2>(result), "Unexpected combine event for ordered compute stream");
        }
        require(r.result.size(0) == r.inputs[0].size(0), "Combine returned the wrong source rows");
        *out = expose(r.result);
        return 0;
    } catch (const std::exception &error) {
        if (submitted) session->poisoned = true;
        return fail(error.what());
    } catch (...) {
        if (submitted) session->poisoned = true;
        return fail("Unexpected DeepEP combine exception");
    }
}

extern "C" __attribute__((visibility("default")))
int r5_ep_combine(r5_ep_session *session, void *raw_stream, uint64_t sequence,
                  const r5_ep_matrix *weighted, r5_ep_matrix *out) {
    return combine(session, raw_stream, sequence, weighted, out, false, dispatch_sms);
}

// The asynchronous prefill combine on DeepEP's communication stream with `sms` SMs. The caller
// may enqueue unrelated compute on `stream` and must call r10_ep_combine_wait before it
// reads `out`.
extern "C" __attribute__((visibility("default")))
int r10_ep_combine_async(r5_ep_session *session, void *raw_stream, uint64_t sequence,
                         const r5_ep_matrix *weighted, r5_ep_matrix *out, int sms) {
    return combine(session, raw_stream, sequence, weighted, out, true, sms);
}

extern "C" __attribute__((visibility("default")))
int r10_ep_combine_wait(r5_ep_session *session, void *raw_stream, uint64_t sequence) {
    if (!session || !session->round || session->poisoned || session->round->sequence != sequence ||
        session->round->stream != raw_stream || !session->round->combined ||
        !session->round->combine_event) {
        return fail("Combine wait requires the current asynchronous combine");
    }
    try {
        const auto stream = layer_stream(*session, raw_stream);
        c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(stream, session->rank));
        session->round->combine_event->current_stream_wait();
        session->round->combine_event.reset();
        return 0;
    } catch (const std::exception &error) {
        session->poisoned = true;
        return fail(error.what());
    } catch (...) {
        session->poisoned = true;
        return fail("Unexpected combine wait exception");
    }
}

extern "C" __attribute__((visibility("default")))
int r5_ep_retire(r5_ep_session *session, void *raw_stream, uint64_t sequence) {
    if (!session || !session->round || session->round->sequence != sequence ||
        session->round->stream != raw_stream || !session->round->combined || session->poisoned)
        return fail("Retirement requires the completed current combine");
    try {
        const auto stream = checked_stream(raw_stream, session->rank);
        c10::cuda::CUDAGuard guard(session->rank);
        check_cuda(cudaStreamSynchronize(stream));
        session->last_retired = sequence;
        session->round.reset();
        return 0;
    } catch (const std::exception &error) {
        session->poisoned = true;
        return fail(error.what());
    } catch (...) {
        session->poisoned = true;
        return fail("Unexpected DeepEP retirement exception");
    }
}

extern "C" __attribute__((visibility("default")))
int r5_ep_retire_ordered(r5_ep_session *session, void *raw_stream, uint64_t sequence) {
    if (!session || !session->fixed_stream || !session->round || session->poisoned ||
        session->round->sequence != sequence || session->round->stream != raw_stream ||
        !session->round->combined || session->round->combine_event) {
        return fail("Ordered retirement requires the combined (and waited) ticket and its admitted frame");
    }
    try {
        const auto stream = layer_stream(*session, raw_stream);
        c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(stream, session->rank));
        // DeepEP allocated these tensors on the compute stream. Both communication
        // phases inserted a wait on this stream before returning. The caller has
        // already enqueued its last consumer, so reuse is ordered on the same stream.
        session->last_retired = sequence;
        session->round.reset();
        return 0;
    } catch (const std::exception &error) {
        session->poisoned = true;
        return fail(error.what());
    } catch (...) {
        session->poisoned = true;
        return fail("Unexpected ordered retirement exception");
    }
}

extern "C" __attribute__((visibility("default")))
int r5_ep_close(r5_ep_session *session) {
    if (!session || session->round || session->poisoned)
        return fail("Close requires a healthy session with no live dispatch");
    try {
        std::lock_guard lock(process_mutex);
        c10::cuda::CUDAGuard guard(session->rank);
        if (session->fixed_stream) {
            require(session->owner == std::this_thread::get_id(), "A fixed frame must close on its actor");
            check_cuda(cudaStreamSynchronize(session->fixed_stream));
        }
        session->buffer->destroy();
        delete session;
        live_session = false;
        return 0;
    } catch (const std::exception &error) {
        session->poisoned = true;
        return fail(error.what());
    } catch (...) {
        session->poisoned = true;
        return fail("Unexpected DeepEP close exception");
    }
}

extern "C" __attribute__((visibility("default")))
int r5_ep_token_capacity(void) { return capacity; }
extern "C" __attribute__((visibility("default")))
int r5_ep_group_capacity(void) { return expanded_capacity; }
