#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <thread>

namespace {
struct Graph {
    int rank;
    cudaStream_t stream;
    std::thread::id owner = std::this_thread::get_id();
    at::cuda::CUDAGraph graph{true};

    Graph(int rank, cudaStream_t stream) : rank(rank), stream(stream) {}
};

thread_local char last_error[768] = {};

int fail(const char* operation, const char* detail) {
    std::snprintf(last_error, sizeof(last_error), "%s: %s", operation, detail);
    return -1;
}

bool on_owner(const Graph& graph) {
    int rank = -1;
    return graph.owner == std::this_thread::get_id() && cudaGetDevice(&rank) == cudaSuccess
        && rank == graph.rank;
}

void require_capture_closed(cudaStream_t stream) {
    cudaStreamCaptureStatus state;
    if (cudaStreamIsCapturing(stream, &state) != cudaSuccess || state != cudaStreamCaptureStatusNone) {
        std::fputs("r5-cudagraph: capture state is unknown; aborting with all owners live\n", stderr);
        std::abort();
    }
}
}  // namespace

extern "C" __attribute__((visibility("default")))
const char* r5_cuda_graph_last_error() {
    return last_error;
}

extern "C" __attribute__((visibility("default")))
int r5_cuda_graph_capture(int rank, void* raw_stream, int (*body)(void*), void* context,
                          void** output, std::size_t* node_count) {
    if (output) *output = nullptr;
    if (node_count) *node_count = 0;
    int current = -1;
    if (!raw_stream || !body || !output || !node_count || rank < 0 || rank >= 8
        || cudaGetDevice(&current) != cudaSuccess || current != rank) {
        return fail("capture", "invalid owner or argument");
    }
    const auto stream = static_cast<cudaStream_t>(raw_stream);
    cudaStreamCaptureStatus state;
    if (cudaStreamIsCapturing(stream, &state) != cudaSuccess || state != cudaStreamCaptureStatusNone) {
        return fail("capture", "stream is unavailable for a new capture");
    }
    try {
        c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(stream, rank));
        auto owner = std::make_unique<Graph>(rank, stream);
        try {
            owner->graph.capture_begin({0, 0}, cudaStreamCaptureModeThreadLocal);
            const int result = body(context);
            owner->graph.capture_end();
            if (result != 0) return fail("capture", "the graph body refused submission");
            const auto status = cudaGraphGetNodes(owner->graph.raw_cuda_graph(), nullptr, node_count);
            if (status != cudaSuccess) return fail("capture topology", cudaGetErrorString(status));
            if (*node_count == 0) return fail("capture topology", "empty graph");
            owner->graph.instantiate();
        } catch (...) {
            require_capture_closed(stream);
            throw;
        }
        *output = owner.release();
        return 0;
    } catch (const std::exception& error) {
        return fail("capture", error.what());
    } catch (...) {
        return fail("capture", "unexpected C++ exception");
    }
}

extern "C" __attribute__((visibility("default")))
int r5_cuda_graph_launch(void* handle) {
    auto* graph = static_cast<Graph*>(handle);
    if (!graph || !on_owner(*graph)) return fail("replay", "foreign or missing graph");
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

extern "C" __attribute__((visibility("default")))
int r5_cuda_graph_destroy(void* handle) {
    auto* graph = static_cast<Graph*>(handle);
    if (!graph || !on_owner(*graph)) return fail("destroy", "foreign or missing graph");
    if (cudaStreamSynchronize(graph->stream) != cudaSuccess) {
        std::fputs("r5-cudagraph: graph completion is unknown; aborting with all owners live\n", stderr);
        std::abort();
    }
    delete graph;
    return 0;
}
