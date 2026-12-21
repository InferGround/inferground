// SPDX-License-Identifier: Apache-2.0
// Verify-step graphs, linked into the capacity transport library.
//
// One ATen CUDA graph per captured step shape, captured in thread-local mode on the
// owner's stream. Every torch allocation made on a stream of the capture (DeepEP's
// per-layer dispatch / combine tensors) lands in the graph's private pool; later graphs
// of the same owner share the first graph's pool, so the addresses baked into every
// graph stay reserved while the graphs live and the pool is sized by one step.
//
// The capture is split into begin / end so the Rust owner runs its own submission code
// between them (with its registered-capture guard raised).
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <optional>
#include <thread>

namespace {
struct Graph {
    int rank;
    cudaStream_t stream;
    std::thread::id owner = std::this_thread::get_id();
    at::cuda::CUDAGraph graph{true};
    std::optional<c10::cuda::CUDAStream> previous;
    bool capturing = false;
    bool ready = false;
    std::size_t nodes = 0;

    Graph(int rank, cudaStream_t stream) : rank(rank), stream(stream) {}
};

thread_local char last_error[768] = {};

int fail(const char* operation, const char* detail) {
    std::snprintf(last_error, sizeof(last_error), "%s: %s", operation, detail);
    return -1;
}

bool on_owner(const Graph& graph) {
    int device = -1;
    return graph.owner == std::this_thread::get_id() && cudaGetDevice(&device) == cudaSuccess
        && device == graph.rank;
}

void restore_stream(Graph& graph) {
    if (graph.previous) {
        c10::cuda::setCurrentCUDAStream(*graph.previous);
        graph.previous.reset();
    }
}

void require_capture_closed(cudaStream_t stream) {
    cudaStreamCaptureStatus state;
    if (cudaStreamIsCapturing(stream, &state) != cudaSuccess || state != cudaStreamCaptureStatusNone) {
        std::fputs("verify-graph: capture state is unknown; aborting with all owners live\n", stderr);
        std::abort();
    }
}
}  // namespace

extern "C" __attribute__((visibility("default")))
const char* mimo26f_verify_graph_last_error() {
    return last_error;
}

// Open a capture on `raw_stream`. `pool_owner` is null for the owner's first graph, or a
// ready graph of the same owner and stream whose private pool this capture shares.
extern "C" __attribute__((visibility("default")))
int mimo26f_verify_graph_begin(int rank, void* raw_stream, void* pool_owner, void** output) {
    if (output) *output = nullptr;
    int current = -1;
    if (!raw_stream || !output || rank < 0 || rank >= 8 || cudaGetDevice(&current) != cudaSuccess
        || current != rank) {
        return fail("begin", "invalid owner or argument");
    }
    const auto stream = static_cast<cudaStream_t>(raw_stream);
    cudaStreamCaptureStatus state;
    if (cudaStreamIsCapturing(stream, &state) != cudaSuccess || state != cudaStreamCaptureStatusNone) {
        return fail("begin", "stream is unavailable for a new capture");
    }
    const auto* shared = static_cast<const Graph*>(pool_owner);
    if (shared && (!on_owner(*shared) || shared->stream != stream || !shared->ready)) {
        return fail("begin", "the pool owner is foreign, on another stream or not ready");
    }
    try {
        auto graph = std::make_unique<Graph>(rank, stream);
        graph->previous = c10::cuda::getCurrentCUDAStream(rank);
        c10::cuda::setCurrentCUDAStream(c10::cuda::getStreamFromExternal(stream, rank));
        try {
            auto pool = shared ? const_cast<Graph*>(shared)->graph.pool() : decltype(graph->graph.pool()){0, 0};
            graph->graph.capture_begin(pool, cudaStreamCaptureModeThreadLocal);
        } catch (...) {
            restore_stream(*graph);
            require_capture_closed(stream);
            throw;
        }
        graph->capturing = true;
        *output = graph.release();
        return 0;
    } catch (const std::exception& error) {
        return fail("begin", error.what());
    } catch (...) {
        return fail("begin", "unexpected C++ exception");
    }
}

// Close the capture. With `keep` the graph is instantiated and its node count returned;
// without it (the body failed) the captured graph is only retired. The handle stays
// owned by the caller either way and is released with mimo26f_verify_graph_destroy.
extern "C" __attribute__((visibility("default")))
int mimo26f_verify_graph_end(void* handle, int keep, std::size_t* node_count) {
    if (node_count) *node_count = 0;
    auto* graph = static_cast<Graph*>(handle);
    if (!graph || !on_owner(*graph) || !graph->capturing) {
        return fail("end", "foreign or closed capture");
    }
    graph->capturing = false;
    try {
        try {
            graph->graph.capture_end();
        } catch (...) {
            restore_stream(*graph);
            require_capture_closed(graph->stream);
            throw;
        }
        restore_stream(*graph);
        if (!keep) return 0;
        std::size_t nodes = 0;
        const auto status = cudaGraphGetNodes(graph->graph.raw_cuda_graph(), nullptr, &nodes);
        if (status != cudaSuccess) return fail("end topology", cudaGetErrorString(status));
        if (nodes == 0) return fail("end topology", "empty graph");
        graph->graph.instantiate();
        graph->nodes = nodes;
        graph->ready = true;
        if (node_count) *node_count = nodes;
        return 0;
    } catch (const std::exception& error) {
        return fail("end", error.what());
    } catch (...) {
        return fail("end", "unexpected C++ exception");
    }
}

extern "C" __attribute__((visibility("default")))
int mimo26f_verify_graph_launch(void* handle) {
    auto* graph = static_cast<Graph*>(handle);
    if (!graph || !on_owner(*graph) || !graph->ready) return fail("replay", "foreign, open or failed graph");
    try {
        c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(graph->stream, graph->rank));
        graph->graph.replay();
        return 0;
    } catch (const std::exception& error) {
        return fail("replay", error.what());
    } catch (...) {
        return fail("replay", "unexpected C++ exception");
    }
}

// Release a graph after its stream has completed every replay. Graphs that share a pool
// are released in reverse order of capture.
extern "C" __attribute__((visibility("default")))
int mimo26f_verify_graph_destroy(void* handle) {
    auto* graph = static_cast<Graph*>(handle);
    if (!graph || !on_owner(*graph) || graph->capturing) return fail("destroy", "foreign or open graph");
    if (cudaStreamSynchronize(graph->stream) != cudaSuccess) {
        std::fputs("verify-graph: graph completion is unknown; aborting with all owners live\n", stderr);
        std::abort();
    }
    delete graph;
    return 0;
}
