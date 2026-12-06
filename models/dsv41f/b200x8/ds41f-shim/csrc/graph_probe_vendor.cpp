// Private Torch graph ownership for the no-checkpoint mHC operator probe.
// The caller owns all descriptor storage, input/output memory and the stream.
#include "d41f_graph_probe.h"
#include "d41f_internal.h"

#include <ATen/ops/empty.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {
enum class State { Fresh, Warming, Warmed, Capturing, Captured, Instantiated, Failed };

struct TensorIdentity {
    const void* data;
    int32_t ndim;
    int32_t dtype;
    int64_t shape[4]{};
    int64_t stride[4]{};
    explicit TensorIdentity(const d41f_tensor& t) : data(t.data), ndim(t.ndim), dtype(t.dtype) {
        for (int i = 0; i < ndim; ++i) {
            shape[i] = t.shape[i];
            stride[i] = t.stride[i];
        }
    }
    bool matches(const TensorIdentity& other, bool bind_addresses) const {
        return (!bind_addresses || data == other.data) && ndim == other.ndim && dtype == other.dtype &&
               std::memcmp(shape, other.shape, sizeof(shape)) == 0 &&
               std::memcmp(stride, other.stride, sizeof(stride)) == 0;
    }
};

struct CallIdentity {
    std::vector<TensorIdentity> tensors;
    int32_t outputs;
    float hc_eps, norm_eps;
    int32_t block_m;
    bool matches(const CallIdentity& other, bool bind_addresses) const {
        if (outputs != other.outputs || tensors.size() != other.tensors.size() ||
            hc_eps != other.hc_eps || norm_eps != other.norm_eps || block_m != other.block_m) return false;
        for (size_t i = 0; i < tensors.size(); ++i) {
            if (!tensors[i].matches(other.tensors[i], bind_addresses)) return false;
        }
        return true;
    }
};

struct Owner {
    const int device;
    const cudaStream_t stream;
    const bool model;
    at::cuda::CUDAGraph graph{true};
    State state = State::Fresh;
    std::vector<CallIdentity> warm;
    size_t captured_calls = 0;
    uint64_t replay_count = 0;
    uint64_t nodes = 0;
    bool capture_may_be_open = false;
    Owner(int d, cudaStream_t s, bool m) : device(d), stream(s), model(m) { warm.reserve(m ? 80 : 3); }
};

std::atomic<uint64_t> next_owner{1};
thread_local std::unordered_map<uint64_t, std::unique_ptr<Owner>> owners;
thread_local Owner* active = nullptr;

int32_t fail(int32_t code, const char* message) {
    d41f_internal_set_error(message);
    return code;
}

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

constexpr bool expected_state(State state, int32_t op, bool has_active, bool owns_active) {
    switch (op) {
        case D41F_GRAPH_PROBE_WARM_BEGIN: return state == State::Fresh && !has_active;
        case D41F_GRAPH_PROBE_WARM_END: return state == State::Warming && owns_active;
        case D41F_GRAPH_PROBE_CAPTURE_BEGIN: return state == State::Warmed && !has_active;
        case D41F_GRAPH_PROBE_CAPTURE_END: return state == State::Capturing && owns_active;
        case D41F_GRAPH_PROBE_INSTANTIATE: return state == State::Captured && !has_active;
        case D41F_GRAPH_PROBE_REPLAY:
        case D41F_GRAPH_PROBE_PRESSURE:
        case D41F_GRAPH_PROBE_INFO: return state == State::Instantiated && !has_active;
        case D41F_GRAPH_PROBE_DESTROY: return !has_active && state != State::Warming && state != State::Capturing;
        case D41F_GRAPH_PROBE_ABORT: return !has_active || owns_active;
        default: return false;
    }
}

static_assert(expected_state(State::Fresh, D41F_GRAPH_PROBE_WARM_BEGIN, false, false));
static_assert(!expected_state(State::Fresh, D41F_GRAPH_PROBE_CAPTURE_BEGIN, false, false));
static_assert(!expected_state(State::Warming, D41F_GRAPH_PROBE_WARM_END, true, false));
static_assert(!expected_state(State::Warmed, D41F_GRAPH_PROBE_CAPTURE_BEGIN, true, false));
static_assert(!expected_state(State::Captured, D41F_GRAPH_PROBE_CAPTURE_END, false, false));
static_assert(!expected_state(State::Captured, D41F_GRAPH_PROBE_REPLAY, false, false));
static_assert(!expected_state(State::Capturing, D41F_GRAPH_PROBE_DESTROY, true, true));
static_assert(expected_state(State::Failed, D41F_GRAPH_PROBE_ABORT, true, true));

void close_failed_capture(Owner& owner) noexcept {
    if (!owner.capture_may_be_open) return;
    try {
        cudaStreamCaptureStatus state;
        check(cudaStreamIsCapturing(owner.stream, &state));
        if (state != cudaStreamCaptureStatusNone) owner.graph.capture_end();
    } catch (...) {
        // The isolated probe process exits on a capture error. Torch's reset
        // cannot promise recovery of the whole CUDA/allocator context.
    }
    owner.capture_may_be_open = false;
}
} // namespace

const void *d41f_graph_model_capture_owner(void *stream, int32_t device) noexcept {
    if (active && active->model && active->state == State::Capturing &&
        active->capture_may_be_open && active->stream == static_cast<cudaStream_t>(stream) &&
        active->device == device) {
        return active;
    }
    return nullptr;
}

static int32_t create_owner(int32_t device, void* stream, uint64_t* id, bool model) {
    const auto s = static_cast<cudaStream_t>(stream);
    if (!id || !s || s == cudaStreamLegacy || s == cudaStreamPerThread || device < 0 || active) {
        return fail(D41F_ERR_INVALID, "Graph probe create requires a new owner and a non-default stream");
    }
    // The rank's real and placeholder model graphs execute serially on its
    // forward stream. Each retains its own Torch graph and allocator pool.
    // The DSpark verify buckets add one real model graph per bucket. Any number of
    // model owners may share the forward stream; none is mid-warm or mid-capture here
    // (`active` is null), so a parked bucket can stay warmed until its next step captures it.
    for (const auto& entry : owners) {
        const Owner& existing = *entry.second;
        if (!model || !existing.model || existing.stream != s || existing.device != device ||
            existing.state == State::Warming || existing.state == State::Capturing ||
            existing.state == State::Failed) {
            return fail(D41F_ERR_INVALID, "A second graph requires an instantiated model owner on the same device and stream");
        }
    }
    try {
        int actual = -1;
        check(cudaGetDevice(&actual));
        if (actual != device) return fail(D41F_ERR_INVALID, "Graph probe create device mismatch");
        c10::cuda::CUDAStreamGuard guard(at::cuda::getStreamFromExternal(s, device));
        cudaStreamCaptureStatus state;
        check(cudaStreamIsCapturing(s, &state));
        if (state != cudaStreamCaptureStatusNone) return fail(D41F_ERR_INVALID, "Graph probe stream is already capturing");
        // Allocate nonzero IDs globally, while keeping live owner lookup local
        // to the creating thread. Refuse exhaustion without reusing any ID.
        uint64_t token = next_owner.load(std::memory_order_relaxed);
        while (token != UINT64_MAX && !next_owner.compare_exchange_weak(token, token + 1, std::memory_order_relaxed)) {}
        if (token == UINT64_MAX) return fail(D41F_ERR_INVALID, "Graph probe owner IDs exhausted");
        owners.emplace(token, std::make_unique<Owner>(device, s, model));
        *id = token;
        return D41F_OK;
    } catch (const std::exception& error) {
        return fail(D41F_ERR_BACKEND, error.what());
    } catch (...) {
        return fail(D41F_ERR_BACKEND, "Graph probe create failed");
    }
}

using GraphClock = std::chrono::steady_clock;

static uint64_t wall_ns(GraphClock::time_point start, GraphClock::time_point end) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
}

static int32_t control_owner(uint64_t id, void* stream, int32_t op, d41f_graph_probe_info* info, bool model,
                             d41f_graph_replay_times* replay_times = nullptr) {
    const auto started = replay_times ? GraphClock::now() : GraphClock::time_point{};
    const auto it = owners.find(id);
    if (it == owners.end()) return fail(D41F_ERR_INVALID, "Graph probe owner is unknown on this thread");
    Owner& owner = *it->second;
    if (owner.model != model || owner.stream != static_cast<cudaStream_t>(stream) ||
        (model && op == D41F_GRAPH_PROBE_PRESSURE) || !expected_state(owner.state, op, active != nullptr, active == &owner) ||
        (op == D41F_GRAPH_PROBE_INFO && !info)) {
        return fail(D41F_ERR_INVALID, "Graph probe control has the wrong stream, argument, or state");
    }
    const auto validated = replay_times ? GraphClock::now() : GraphClock::time_point{};
    try {
        int actual = -1;
        check(cudaGetDevice(&actual));
        if (actual != owner.device) return fail(D41F_ERR_INVALID, "Graph probe control device mismatch");
        c10::cuda::CUDAStreamGuard guard(at::cuda::getStreamFromExternal(owner.stream, owner.device));
        switch (op) {
            case D41F_GRAPH_PROBE_WARM_BEGIN:
                owner.state = State::Warming;
                active = &owner;
                break;
            case D41F_GRAPH_PROBE_WARM_END:
                if (owner.warm.empty()) return fail(D41F_ERR_INVALID, "Graph probe requires a real warm call");
                check(cudaStreamSynchronize(owner.stream));
                owner.state = State::Warmed;
                active = nullptr;
                break;
            case D41F_GRAPH_PROBE_CAPTURE_BEGIN:
                active = &owner;
                owner.capture_may_be_open = true;
                owner.graph.capture_begin({0,0}, cudaStreamCaptureModeThreadLocal);
                owner.state = State::Capturing;
                break;
            case D41F_GRAPH_PROBE_CAPTURE_END: {
                if (owner.captured_calls != owner.warm.size()) return fail(D41F_ERR_INVALID, "Graph probe capture is missing warm calls");
                owner.graph.capture_end();
                owner.capture_may_be_open = false;
                size_t nodes = 0;
                check(cudaGraphGetNodes(owner.graph.raw_cuda_graph(), nullptr, &nodes));
                if (nodes == 0) throw std::runtime_error("Graph probe captured an empty graph");
                owner.nodes = nodes;
                owner.state = State::Captured;
                active = nullptr;
                break;
            }
            case D41F_GRAPH_PROBE_INSTANTIATE:
                owner.graph.instantiate();
                owner.state = State::Instantiated;
                break;
            case D41F_GRAPH_PROBE_REPLAY: {
                const auto replay_started = replay_times ? GraphClock::now() : GraphClock::time_point{};
                owner.graph.replay();
                if (replay_times) {
                    const auto replay_ended = GraphClock::now();
                    *replay_times = {
                        wall_ns(started, validated),
                        wall_ns(validated, replay_started),
                        wall_ns(replay_started, replay_ended),
                    };
                }
                // The model retains its existing synchronization after launch.
                if (!model) check(cudaStreamSynchronize(owner.stream));
                ++owner.replay_count;
                break;
            }
            case D41F_GRAPH_PROBE_PRESSURE: {
                auto temp = at::empty({256 * 1024}, at::TensorOptions().dtype(at::kByte).device(at::kCUDA, owner.device));
                check(cudaMemsetAsync(temp.data_ptr(), 0x5a, 256 * 1024, owner.stream));
                check(cudaStreamSynchronize(owner.stream));
                break;
            }
            case D41F_GRAPH_PROBE_INFO: {
                auto pool = owner.graph.pool();
                *info = {pool.first, pool.second, owner.nodes, owner.replay_count, owner.captured_calls};
                break;
            }
            case D41F_GRAPH_PROBE_ABORT:
                close_failed_capture(owner);
                if (active == &owner) active = nullptr;
                owners.erase(it);
                break;
            case D41F_GRAPH_PROBE_DESTROY:
                check(cudaStreamSynchronize(owner.stream));
                owners.erase(it);
                break;
        }
        return D41F_OK;
    } catch (const std::exception& error) {
        owner.state = State::Failed;
        return fail(D41F_ERR_BACKEND, error.what());
    } catch (...) {
        owner.state = State::Failed;
        return fail(D41F_ERR_BACKEND, "Graph probe control failed");
    }
}

extern "C" int32_t d41f_torch_graph_probe_create(int32_t device, void* stream, uint64_t* id) {
    return create_owner(device, stream, id, false);
}
extern "C" int32_t d41f_torch_graph_model_create(int32_t device, void* stream, uint64_t* id) {
    return create_owner(device, stream, id, true);
}
extern "C" int32_t d41f_torch_graph_probe_control(uint64_t id, void* stream, int32_t op, d41f_graph_probe_info* info) {
    return control_owner(id, stream, op, info, false);
}
extern "C" int32_t d41f_torch_graph_model_control(uint64_t id, void* stream, int32_t op, d41f_graph_probe_info* info) {
    return control_owner(id, stream, op, info, true);
}

extern "C" int32_t d41f_torch_graph_model_replay_observed(uint64_t id, void* stream, d41f_graph_replay_times* times) {
    if (!times) return fail(D41F_ERR_INVALID, "Torch model graph replay requires timing output");
    return control_owner(id, stream, D41F_GRAPH_PROBE_REPLAY, nullptr, true, times);
}

extern "C" int32_t d41f_torch_graph_model_private_pool(
    uint64_t id, void* stream, d41f_graph_private_pool* result) {
    const auto it = owners.find(id);
    if (it == owners.end() || !result || active || !it->second->model ||
        it->second->stream != static_cast<cudaStream_t>(stream) || it->second->state != State::Instantiated) {
        return fail(D41F_ERR_INVALID, "Torch model graph private pool requires the live instantiated owner");
    }
    try {
        namespace allocator = c10::cuda::CUDACachingAllocator;
        if (allocator::name() != "native") {
            return fail(D41F_ERR_UNSUPPORTED, "Torch model graph private pool requires the native CUDA allocator");
        }
        Owner& owner = *it->second;
        const auto pool = owner.graph.pool();
        // Each model graph creates its own pool with capture_begin({0, 0}).
        if (pool.first == 0 || pool.second != 0) {
            return fail(D41F_ERR_INVALID, "Torch model graph is missing its private capture pool");
        }
        const auto snapshot = allocator::snapshot(pool, /*include_traces=*/false);
        uint64_t reserved_bytes = 0;
        for (const auto& segment : snapshot.segments) {
            if (segment.device != owner.device || segment.total_size == 0) {
                return fail(D41F_ERR_BACKEND, "Torch model graph private pool returned an invalid CUDA segment");
            }
            reserved_bytes += segment.total_size;
        }
        *result = {pool.first, pool.second, snapshot.segments.size(), reserved_bytes};
        return D41F_OK;
    } catch (const std::exception& error) {
        return fail(D41F_ERR_BACKEND, error.what());
    } catch (...) {
        return fail(D41F_ERR_BACKEND, "Torch model graph private pool snapshot failed");
    }
}

extern "C" int32_t d41f_torch_graph_model_topology(uint64_t id, void* stream, d41f_graph_topology* topology) {
    const auto it = owners.find(id);
    if (it == owners.end() || !topology || active || !it->second->model ||
        it->second->stream != static_cast<cudaStream_t>(stream) || it->second->state != State::Instantiated) {
        return fail(D41F_ERR_INVALID, "Torch model graph topology requires the live instantiated owner");
    }
    try {
        Owner& owner = *it->second;
        c10::cuda::CUDAStreamGuard guard(at::cuda::getStreamFromExternal(owner.stream, owner.device));
        const auto graph = owner.graph.raw_cuda_graph();
        size_t nodes = owner.nodes, roots = 0, edges = 0;
        std::vector<cudaGraphNode_t> entries(nodes);
        check(cudaGraphGetNodes(graph, entries.data(), &nodes));
        check(cudaGraphGetRootNodes(graph, nullptr, &roots));
        check(cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &edges));
        if (nodes != owner.nodes || roots == 0 || roots > nodes) {
            return fail(D41F_ERR_BACKEND, "Torch model graph topology differs from capture");
        }
        d41f_graph_topology result{nodes, edges, roots, {}};
        for (const auto node : entries) {
            cudaGraphNodeType type;
            check(cudaGraphNodeGetType(node, &type));
            const auto index = static_cast<unsigned int>(type);
            if (index >= D41F_GRAPH_NODE_TYPE_SLOTS) {
                return fail(D41F_ERR_BACKEND, "Torch model graph node type exceeds diagnostic schema");
            }
            ++result.node_types[index];
        }
        *topology = result;
        return D41F_OK;
    } catch (const std::exception& error) {
        return fail(D41F_ERR_BACKEND, error.what());
    } catch (...) {
        return fail(D41F_ERR_BACKEND, "Torch model graph topology failed");
    }
}

int32_t d41f_graph_probe_before_mhc(const d41f_tensor* const* in, d41f_tensor* const* out,
                                   int32_t nout, float hc_eps, float norm_eps, int32_t block_m,
                                   void* stream, bool capturing) {
    if (!active) {
        return capturing ? fail(D41F_ERR_UNSUPPORTED, "Mega mHC capture requires the private Torch probe owner") : D41F_OK;
    }
    Owner& owner = *active;
    if (owner.stream != static_cast<cudaStream_t>(stream) ||
        (capturing ? owner.state != State::Capturing : owner.state != State::Warming)) {
        return fail(D41F_ERR_INVALID, "Mega mHC probe call has the wrong stream or state");
    }
    try {
        int actual = -1;
        check(cudaGetDevice(&actual));
        if (actual != owner.device) return fail(D41F_ERR_INVALID, "Mega mHC probe call device mismatch");
        c10::cuda::CUDAStreamGuard guard(at::cuda::getStreamFromExternal(owner.stream, owner.device));
        if (capturing && at::cuda::CUDAGraph::get_currently_capturing_graph() != &owner.graph) {
            return fail(D41F_ERR_UNSUPPORTED, "Mega mHC active Torch graph is not the private probe owner");
        }
        CallIdentity call{{}, nout, hc_eps, norm_eps, block_m};
        call.tensors.reserve(9 + nout);
        for (int i = 0; i < 9; ++i) call.tensors.emplace_back(*in[i]);
        for (int i = 0; i < nout; ++i) call.tensors.emplace_back(*out[i]);
        if (capturing) {
            if (owner.captured_calls >= owner.warm.size() || !call.matches(owner.warm[owner.captured_calls], !owner.model)) {
                return fail(D41F_ERR_INVALID, "Mega mHC capture descriptors differ from the ordered warm calls");
            }
        } else {
            if (owner.warm.size() >= (owner.model ? 80u : 3u)) return fail(D41F_ERR_INVALID, "Too many graph probe warm calls");
            owner.warm.emplace_back(std::move(call));
        }
        return D41F_OK;
    } catch (const std::exception& error) {
        return fail(D41F_ERR_BACKEND, error.what());
    } catch (...) {
        return fail(D41F_ERR_BACKEND, "Mega mHC graph probe admission failed");
    }
}

void d41f_graph_probe_after_mhc(bool succeeded) noexcept {
    if (!active) return;
    if (!succeeded) active->state = State::Failed;
    else if (active->state == State::Capturing) ++active->captured_calls;
}
