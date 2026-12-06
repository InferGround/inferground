/* Eight-rank, Python-free GPU fixture for the pinned Pro MegaMoE bridge. */
#include "native-megamoe-abi.h"

#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/ops/from_blob.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <csignal>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <execinfo.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>

namespace {
constexpr int ranks = DS_MM_EP_RANKS, experts = 384, local = 48;
constexpr int hidden = 7168, intermediate = 3072, topk = 6, cap = 8320;
constexpr std::array<float, topk> scores{0.125f, 0.125f, 0.125f, 0.125f, 0.25f, 0.25f};

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void abort_trace(int signal_number) {
    constexpr char marker[] = "NATIVE_MEGAMOE_ABORT_STACK\n";
    const auto written = ::write(STDERR_FILENO, marker, sizeof(marker) - 1);
    (void)written;
    void* frames[64];
    const int count = ::backtrace(frames, 64);
    if (count > 0) ::backtrace_symbols_fd(frames, count, STDERR_FILENO);
    // SA_RESETHAND restores the default signal action before this handler.
    ::kill(::getpid(), signal_number);
}

void install_abort_trace() {
    // Preload the unwinder while the allocator is still healthy.
    void* frame[1];
    ::backtrace(frame, 1);
    struct sigaction action{};
    action.sa_handler = abort_trace;
    action.sa_flags = SA_RESETHAND | SA_NODEFER;
    check(::sigemptyset(&action.sa_mask) == 0 && ::sigaction(SIGABRT, &action, nullptr) == 0,
          "Install native MegaMoE SIGABRT diagnostic");
}

void phase(int rank, const char* name) {
    std::fprintf(stderr, "NATIVE_MEGAMOE_PHASE rank=%d phase=%s\n", rank, name);
    std::fflush(stderr);
}

struct ScopePhase {
    int rank;
    const char* name;
    ~ScopePhase() { phase(rank, name); }
};

void cuda(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

template <typename Error> void checked(int status, Error last_error) {
    if (status) throw std::runtime_error(last_error());
}

struct Stream {
    cudaStream_t handle{};
    Stream() { cuda(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
    ~Stream() { if (handle) cudaStreamDestroy(handle); }
};

struct Graph {
    cudaGraph_t definition{};
    cudaGraphExec_t instance{};
    ~Graph() {
        if (instance) cudaGraphExecDestroy(instance);
        if (definition) cudaGraphDestroy(definition);
    }
};

ds_mm_tensor descriptor(const at::Tensor& value, int dtype) {
    ds_mm_tensor desc{};
    if (!value.defined()) return desc;
    desc.data = value.data_ptr();
    desc.bytes = value.nbytes();
    desc.ndim = static_cast<int32_t>(value.dim());
    desc.dtype = dtype;
    for (int index = 0; index < desc.ndim; ++index) {
        desc.sizes[index] = value.size(index);
        desc.strides[index] = value.stride(index);
    }
    return desc;
}

at::Tensor scales(const at::TensorOptions& opts, int groups, int m, int k) {
    // Scale 1.0 is UE8M0 0x7f. The UTCCP row permutation leaves uniform bytes unchanged.
    const int pack = k / 128;
    auto layout = groups > 0
        ? at::empty_strided({groups, m, pack}, {m * pack, 1, m}, opts.dtype(at::kInt))
        : at::empty_strided({m, pack}, {1, m}, opts.dtype(at::kInt));
    return layout.fill_(0x7f7f7f7f);
}

struct Weights {
    at::Tensor l1, l1s, l2, l2s, sh1, sh1s, sh2, sh2s;

    Weights(const at::TensorOptions& opts, int rank, bool shared) {
        const auto bytes = opts.dtype(at::kChar);
        l1 = at::zeros({local, 2 * intermediate, hidden / 2}, bytes);
        l2 = at::zeros({local, hidden, intermediate / 2}, bytes);
        // The first gate/up rows land at indices 0 and 8 in both pinned layouts.
        l1.select(1, 0).select(1, 0).fill_(7);  // FP4 E2M1 6.
        l1.select(1, 8).select(1, 0).fill_(6);  // FP4 E2M1 4.
        for (int expert = 0; expert < local; ++expert)
            l2.select(0, expert).select(0, rank * local + expert).select(0, 0).fill_(2);
        l1s = scales(opts, local, 2 * intermediate, hidden);
        l2s = scales(opts, local, hidden, intermediate);
        if (shared) {
            auto sh1_bytes = at::zeros({2 * intermediate, hidden}, bytes);
            auto sh2_bytes = at::zeros({hidden, intermediate}, bytes);
            sh1_bytes.select(0, 0).select(0, 0).fill_(0x4c);  // FP8 E4M3FN 6.
            sh1_bytes.select(0, 8).select(0, 0).fill_(0x48);  // FP8 E4M3FN 4.
            sh2_bytes.select(0, experts).select(0, 0).fill_(0x38);  // FP8 E4M3FN 1.
            sh1 = sh1_bytes.view(at::kFloat8_e4m3fn);
            sh2 = sh2_bytes.view(at::kFloat8_e4m3fn);
            sh1s = scales(opts, 0, 2 * intermediate, hidden);
            sh2s = scales(opts, 0, hidden, intermediate);
        }
    }

    ds_mm_weights views() const {
        return {descriptor(l1, DS_MM_I8), descriptor(l1s, DS_MM_I32),
                descriptor(l2, DS_MM_I8), descriptor(l2s, DS_MM_I32),
                descriptor(sh1, DS_MM_FP8_E4M3), descriptor(sh1s, DS_MM_I32),
                descriptor(sh2, DS_MM_FP8_E4M3), descriptor(sh2s, DS_MM_I32)};
    }
};

int route(int rank, int row, int step, int phase) {
    return ((rank + step + phase) % ranks) * local +
           (rank * 7 + row * 3 + step * 5 + phase) % local;
}

struct Sample {
    int rows;
    at::Tensor input, ids, routing, output;

    Sample(const at::TensorOptions& opts, int logical_rows) : rows(logical_rows) {
        const int physical = std::max(1, rows);
        input = at::zeros({physical, hidden}, opts.dtype(at::kBFloat16));
        ids = at::zeros({physical, topk}, opts.dtype(at::kInt));
        routing = at::zeros({physical, topk}, opts.dtype(at::kFloat));
        output = at::empty({physical, hidden}, opts.dtype(at::kBFloat16));
    }

    void prepare(int rank, int phase) {
        if (!rows) return;
        input.select(1, 0).fill_(phase ? 0.5f : 1.0f);
        std::vector<int32_t> indices(rows * topk);
        std::vector<float> weights(rows * topk);
        for (int row = 0; row < rows; ++row) {
            for (int step = 0; step < topk; ++step) {
                indices[row * topk + step] = route(rank, row, step + 1, phase);
                weights[row * topk + step] = scores[step];
            }
        }
        ids.copy_(at::from_blob(indices.data(), {rows, topk}, at::TensorOptions().dtype(at::kInt)));
        routing.copy_(at::from_blob(weights.data(), {rows, topk}, at::TensorOptions().dtype(at::kFloat)));
    }

    float verify(int rank, int phase, bool shared) const {
        if (!rows) return 0;
        auto result = output.to(at::kFloat).cpu().contiguous();
        const float x = phase ? 0.5f : 1.0f;
        const float activation = 6 * x / (1 + std::exp(-6 * x)) * 4 * x;
        const auto* data = result.const_data_ptr<float>();
        float max_relative = 0;
        for (int row = 0; row < rows; ++row) {
            std::array<float, experts + 1> expected{};
            for (int step = 0; step < topk; ++step)
                expected[route(rank, row, step + 1, phase)] = scores[step] * activation;
            if (shared) expected[experts] = activation;
            for (int col = 0; col < hidden; ++col) {
                const auto actual = data[row * hidden + col];
                const float ref = col <= experts ? expected[col] : 0.0f;
                check(std::isfinite(actual), "Non-finite native MegaMoE fixture output");
                if (ref == 0) {
                    check(actual == 0, "Unexpected expert/channel output");
                } else {
                    max_relative = std::max(max_relative, std::abs(actual - ref) / ref);
                }
            }
        }
        check(max_relative <= 0.15f, "Native MegaMoE synthetic reference drift exceeded 15%");
        return max_relative;
    }
};

void rendezvous(const std::filesystem::path& directory, int rank, const char* phase) {
    const auto prefix = std::string("native-fixture-") + phase + "-";
    {
        std::ofstream marker(directory / (prefix + std::to_string(rank)));
        check(bool(marker), "Create native fixture phase marker");
    }
    // Ten minutes: a cover forward may JIT-compile a MegaMoE kernel on every rank first.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(10);
    for (int peer = 0; peer < ranks; ++peer) {
        while (!std::filesystem::exists(directory / (prefix + std::to_string(peer)))) {
            check(std::chrono::steady_clock::now() < deadline, "Native fixture rank rendezvous timed out");
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
}

void forward(ds_mm_session* session, ig_mm_a8* producer, const ds_mm_weights& weights,
             const Sample& sample, int rank, cudaStream_t stream) {
    auto x = descriptor(sample.input, DS_MM_BF16);
    auto ids = descriptor(sample.ids, DS_MM_I32);
    auto scores_view = descriptor(sample.routing, DS_MM_F32);
    auto output = descriptor(sample.output, DS_MM_BF16);
    x.sizes[0] = ids.sizes[0] = scores_view.sizes[0] = sample.rows;
    if (producer) {
        ds_mm_tensor views[DS_MM_INPUT_VIEWS]{};
        int32_t block_m = 0;
        checked(ds_mm_input_views(session, views), ds_mm_last_error);
        checked(ds_mm_block_m(session, sample.rows, &block_m), ds_mm_last_error);
        checked(ds_mm_a8_predispatch(producer, &x, &ids, &scores_view, views, rank, block_m, stream),
                ds_mm_a8_last_error);
    } else {
        checked(ds_mm_predispatch_w4a4(session, &x, &ids, &scores_view, sample.rows, stream),
                ds_mm_last_error);
    }
    checked(ds_mm_launch_prepared(session, &weights, &output, sample.rows, stream), ds_mm_last_error);
}

void run(int rank, bool a8, const std::filesystem::path& directory, const char* plugin,
         const char* package, const char* cuda_home, const char* producer_path) {
    int count = 0;
    cuda(cudaGetDeviceCount(&count));
    check(count == ranks && rank >= 0 && rank < ranks, "Exactly eight visible B200s and valid rank required");
    cuda(cudaSetDevice(rank));
    cudaDeviceProp property{};
    cuda(cudaGetDeviceProperties(&property, rank));
    check(std::string(property.name).find("B200") != std::string::npos, "Require a B200");
    at::set_num_threads(1);
    ScopePhase after_stream{rank, "stream_scope_released"};
    Stream stream;
    ScopePhase after_guard{rank, "stream_guard_released"};
    const c10::cuda::CUDAStreamGuard stream_guard(c10::cuda::getStreamFromExternal(
        stream.handle, static_cast<c10::DeviceIndex>(rank)));
    const auto opts = at::TensorOptions().device(at::kCUDA, rank);
    phase(rank, "cuda_ready");

    ds_mm_plan plan{};
    ds_mm_session* session_raw = nullptr;
    checked(ds_mm_open(plugin, package, cuda_home, rank, a8 ? DS_MM_W4A8 : DS_MM_W4A4,
                       cap, &session_raw, &plan), ds_mm_last_error);
    std::unique_ptr<ds_mm_session, decltype(&ds_mm_close)> session(session_raw, ds_mm_close);
    phase(rank, "session_open");
    ig_mm_a8* producer_raw = nullptr;
    if (a8) checked(ds_mm_a8_open(producer_path, &producer_raw), ds_mm_a8_last_error);
    ScopePhase after_producer{rank, "producer_scope_released"};
    std::unique_ptr<ig_mm_a8, decltype(&ds_mm_a8_close)> producer(producer_raw, ds_mm_a8_close);

    ds_mm_vmm* vmm_raw = nullptr;
    ds_mm_peer_map peer_map{};
    constexpr std::array<int32_t, ranks> devices{0, 1, 2, 3, 4, 5, 6, 7};
    const int status = ds_mm_vmm_join(&plan, rank, devices.data(), directory.c_str(),
                                    stream.handle, 60000, &vmm_raw, &peer_map);
    std::unique_ptr<ds_mm_vmm, decltype(&ds_mm_vmm_close)> vmm(vmm_raw, ds_mm_vmm_close);
    checked(status, ds_mm_vmm_join_last_error);
    checked(ds_mm_bind(session.get(), &peer_map), ds_mm_last_error);
    phase(rank, "workspace_bound");
    ScopePhase after_tensors{rank, "tensor_scope_released"};
    Weights weights(opts, rank, a8);
    const auto views = weights.views();
    phase(rank, "weights_ready");
    float eager[2]{};
    for (int index = 0; index < 2; ++index) {
        Sample sample(opts, index ? 32 : 1);
        sample.prepare(rank, 0);
        forward(session.get(), producer.get(), views, sample, rank, stream.handle);
        cuda(cudaStreamSynchronize(stream.handle));
        eager[index] = sample.verify(rank, 0, a8);
    }
    phase(rank, "eager_verified");
    // With IG_MM_FIXTURE_COVER=1, the block M the plugin picks for every row
    // count 1..cap (rank 0 prints the segments), then one eager forward at the first row
    // count of each distinct block M on every rank, so DeepGEMM compiles each kernel the
    // serving session can select into the first DG_JIT_CACHE_DIR entry.
    const char* cover_env = std::getenv("IG_MM_FIXTURE_COVER");
    if (cover_env && std::string(cover_env) == "1") {
        std::vector<std::array<int, 3>> segments;  // first rows, last rows, block M
        for (int rows = 1; rows <= cap; ++rows) {
            int32_t block_m = 0;
            checked(ds_mm_block_m(session.get(), rows, &block_m), ds_mm_last_error);
            if (segments.empty() || segments.back()[2] != block_m) segments.push_back({rows, rows, block_m});
            else segments.back()[1] = rows;
        }
        if (rank == 0) {
            std::string text;
            char item[64];
            for (const auto& segment : segments) {
                std::snprintf(item, sizeof(item), "%s[%d,%d,%d]", text.empty() ? "" : ",",
                              segment[0], segment[1], segment[2]);
                text += item;
            }
            std::printf("{\"status\":\"NATIVE_MEGAMOE_BLOCK_TABLE\",\"mode\":\"%s\",\"segments\":[%s]}\n",
                        a8 ? "w4a8" : "w4a4", text.c_str());
            std::fflush(stdout);
        }
        std::vector<int> covered;
        for (const auto& segment : segments) {
            if (std::find(covered.begin(), covered.end(), segment[2]) != covered.end()) continue;
            covered.push_back(segment[2]);
            Sample sample(opts, segment[0]);
            sample.prepare(rank, 0);
            rendezvous(directory, rank, ("cover" + std::to_string(segment[2])).c_str());
            forward(session.get(), producer.get(), views, sample, rank, stream.handle);
            cuda(cudaStreamSynchronize(stream.handle));
            const float relative = sample.verify(rank, 0, a8);
            std::printf("{\"status\":\"NATIVE_MEGAMOE_COVER\",\"rank\":%d,\"mode\":\"%s\",\"rows\":%d,"
                        "\"block_m\":%d,\"rel\":%g}\n", rank, a8 ? "w4a8" : "w4a4", segment[0], segment[2], relative);
            std::fflush(stdout);
        }
        phase(rank, "cover_verified");
    }

    Sample fixed(opts, rank == ranks - 1 ? 0 : 32);
    fixed.prepare(rank, 0);
    for (int warm = 0; warm < 2; ++warm)
        forward(session.get(), producer.get(), views, fixed, rank, stream.handle);
    cuda(cudaStreamSynchronize(stream.handle));
    const float idle = fixed.verify(rank, 0, a8);
    phase(rank, "idle_verified");
    rendezvous(directory, rank, "warm");
    Graph graph;
    cuda(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeThreadLocal));
    forward(session.get(), producer.get(), views, fixed, rank, stream.handle);
    cuda(cudaStreamEndCapture(stream.handle, &graph.definition));
    cuda(cudaGraphInstantiate(&graph.instance, graph.definition, 0));
    rendezvous(directory, rank, "capture");
    cuda(cudaGraphLaunch(graph.instance, stream.handle));
    cuda(cudaStreamSynchronize(stream.handle));
    const float first = fixed.verify(rank, 0, a8);
    rendezvous(directory, rank, "graph0");
    fixed.prepare(rank, 1);
    cuda(cudaGraphLaunch(graph.instance, stream.handle));
    cuda(cudaStreamSynchronize(stream.handle));
    const float second = fixed.verify(rank, 1, a8);
    phase(rank, "graph_replays_verified");
    const char* capacity_env = std::getenv("IG_MM_FIXTURE_CAPACITY_CASE");
    const bool capacity_case = capacity_env && std::string(capacity_env) == "1";
    float capacity_relative = 0;
    if (capacity_case) {
        Sample capacity_sample(opts, rank == 0 ? cap : 0);
        capacity_sample.prepare(rank, 0);
        // Rank 0 sends one route per token to six distinct peers.
        rendezvous(directory, rank, "capacity");
        forward(session.get(), producer.get(), views, capacity_sample, rank, stream.handle);
        cuda(cudaStreamSynchronize(stream.handle));
        capacity_relative = capacity_sample.verify(rank, 0, a8);
        phase(rank, "capacity_verified");
    }
    rendezvous(directory, rank, "drained");
    phase(rank, "all_ranks_drained");
    cuda(cudaGraphExecDestroy(graph.instance));
    graph.instance = nullptr;
    cuda(cudaGraphDestroy(graph.definition));
    graph.definition = nullptr;
    phase(rank, "graph_released");
    session.reset();
    phase(rank, "session_released");
    if (ds_mm_vmm_close(vmm.get())) throw std::runtime_error(ds_mm_vmm_last_error());
    vmm.release();
    phase(rank, "workspace_released");
    std::printf("{\"status\":\"NATIVE_MEGAMOE_PASS\",\"rank\":%d,\"mode\":\"%s\","
                "\"aligned_rows\":%d,\"workspace_bytes\":%llu,\"idle_rows\":%d,"
                "\"eager_rel\":[%g,%g],\"idle_eager_rel\":%g,\"graph_rel\":[%g,%g],"
                "\"capacity_rows\":%d,\"capacity_rel\":%g}\n",
                rank, a8 ? "w4a8" : "w4a4", plan.aligned_tokens,
                static_cast<unsigned long long>(plan.workspace_bytes), fixed.rows,
                eager[0], eager[1], idle, first, second,
                capacity_case && rank == 0 ? cap : 0, capacity_relative);
    std::fflush(stdout);
}
}  // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 7 || argc == 8,
              "Usage: native-megamoe-fixture RANK w4a4|w4a8 DIR DEEP_GEMM_SO PACKAGE_ROOT CUDA_HOME [A8_SO]");
        const std::string mode = argv[2];
        check((mode == "w4a4" && argc == 7) || (mode == "w4a8" && argc == 8), "Invalid mode or producer");
        const int rank = std::stoi(argv[1]);
        install_abort_trace();
        run(rank, mode == "w4a8", argv[3], argv[4], argv[5], argv[6],
            argc == 8 ? argv[7] : nullptr);
        phase(rank, "main_return");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Native MegaMoE fixture failed: %s\n", error.what());
        return 1;
    }
}
