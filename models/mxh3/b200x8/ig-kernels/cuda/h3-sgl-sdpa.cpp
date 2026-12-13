// cuDNN SDPA for the MiniMax-H3 DiT block, built the way torch builds it inside SGLang's process
// (R1 stage S1-3).
//
// SGLang 0.5.23 calls F.scaled_dot_product_attention under sdpa_kernel(CUDNN_ATTENTION) once per
// packed segment; torch (aten/native/cudnn/MHA.cpp) turns that into a cudnn-frontend graph. The S1a
// frontend log pins what that graph is:
//   context  io BFLOAT16, intermediate FLOAT, compute FLOAT
//   tensors  Q/K/V uid 0/1/2 [b,h,s,d] with the caller's strides, O uid 3, Attn_scale uid 5 FLOAT
//            [1,1,1,1] pass-by-value
//   node     CUDNN_SDPA: no stats (inference), no causal mask, no bias / mask / dropout
//   plans    heuristics mode A, first supported plan (policy HEURISTICS_CHOICE)
// and the engines cuDNN 9.24 picked for the two H3 segments (main: eng10_k40=3_k41=2_k24=2_k38=0_k27=1,
// pad: eng8_k40=2_k41=1_k24=1_k38=0_k27=0). This TU rebuilds that graph with the same library and
// reports the chosen plan name, so the caller can require it to equal SGLang's.
//
// Graphs are cached per (shape, strides, device) like torch's LRU. English-only code.

#include <cudnn.h>
#include <cudnn_frontend.h>

#include <cuda_runtime.h>

#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace fe = cudnn_frontend;

namespace {

void set_info(char* info, int len, const std::string& text) {
    if (info && len > 0) std::snprintf(info, static_cast<size_t>(len), "%s", text.c_str());
}

enum Uid : int64_t { kQ = 0, kK = 1, kV = 2, kO = 3, kScale = 5 };  // MHA.cpp UIDs

using Key = std::tuple<int, int, std::vector<int64_t>, std::vector<int64_t>, std::vector<int64_t>>;
// (device, io type, dims, q/k strides, v strides, o strides, workspace mode)
using KeyV = std::tuple<int, int, std::vector<int64_t>, std::vector<int64_t>, std::vector<int64_t>,
                        std::vector<int64_t>, int>;

// How a graph's workspace is provided: none (refused when a plan asks for one), owned (allocated once per cached
// graph, R3 G2 A1), or the caller's (G8b N2: one buffer of a fixed bound shared by every graph of the caller,
// passed on each call; a plan asking for more is refused).
enum WsMode : int { kWsNone = 0, kWsOwn = 1, kWsCaller = 2 };

struct Entry {
    std::shared_ptr<fe::graph::Graph> graph;
    int64_t workspace = 0;
    void* ws = nullptr;  // owned, only for kWsOwn graphs
    std::string plan;
};

std::mutex g_mutex;
std::map<int, cudnnHandle_t> g_handles;
std::map<KeyV, Entry> g_cache;
// G8b N2: the owned workspaces allocated so far (count, bytes), for the residency check
int64_t g_own_ws_count = 0;
int64_t g_own_ws_bytes = 0;

std::string fe_error(fe::error_t e) { return e.get_message(); }  // get_message() is non-const

// O = softmax(Q K^T * scale) V for one segment, dims [b, h, s, d] (h_q == h_kv), io type `io`
// (BFLOAT16 for the DiT, HALF for the video-VAE ViT under fp16 autocast). q/k strides, v strides and o
// strides are in elements, in [b, h, s, d] order (torch MHA.cpp build_graph sets each of Q, K, V, O from its
// own tensor's strides). The DiT / VAE callers pass v_stride == qk_stride, which builds exactly the graph
// those callers always built. `ws_mode` (WsMode): none refuses a plan that needs a workspace (DiT / VAE
// behaviour, SGLang's segments need none); own allocates it once per cached graph, as torch allocates the
// workspace tensor run_cudnn_SDP_fprop asks for (R3 G2 A1: the vision STREAM_K=1 plans, ledger
// reports/mxh3/r3/g2/vision-vendor-ledger-h0a.json); caller runs on `ws` (`ws_bytes`) and refuses a plan that
// asks for more (G8b N2). `plan_out` receives the plan name (engine + knobs). With `stream` null the graph is
// only built and cached (G8b N2 query: `ws_out` gets its workspace size), nothing runs.
int sdpa_impl(fe::DataType_t io, void* stream, const void* q, const void* k, const void* v, void* o, int64_t b,
              int64_t h, int64_t s, int64_t d, const int64_t* qkv_stride, const int64_t* v_stride,
              const int64_t* o_stride, float scale, int ws_mode, void* ws, int64_t ws_bytes, int64_t* ws_out,
              char* plan_out, int plan_len, char* info, int len) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        set_info(info, len, "sdpa: cudaGetDevice failed");
        return 1;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    cudnnHandle_t& handle = g_handles[device];
    if (!handle && cudnnCreate(&handle) != CUDNN_STATUS_SUCCESS) {
        handle = nullptr;
        set_info(info, len, "sdpa: cudnnCreate failed");
        return 1;
    }
    if (stream && cudnnSetStream(handle, static_cast<cudaStream_t>(stream)) != CUDNN_STATUS_SUCCESS) {
        set_info(info, len, "sdpa: cudnnSetStream failed");
        return 1;
    }
    const std::vector<int64_t> dims{b, h, s, d};
    const std::vector<int64_t> qs(qkv_stride, qkv_stride + 4), vs(v_stride, v_stride + 4), os(o_stride, o_stride + 4);
    KeyV key{device, static_cast<int>(io), dims, qs, vs, os, ws_mode};
    auto it = g_cache.find(key);
    if (it == g_cache.end()) {
        auto graph = std::make_shared<fe::graph::Graph>();
        graph->set_io_data_type(io)
            .set_intermediate_data_type(fe::DataType_t::FLOAT)
            .set_compute_data_type(fe::DataType_t::FLOAT);
        auto Q = graph->tensor(fe::graph::Tensor_attributes().set_name("Q").set_uid(kQ).set_dim(dims).set_stride(qs));
        auto K = graph->tensor(fe::graph::Tensor_attributes().set_name("K").set_uid(kK).set_dim(dims).set_stride(qs));
        auto V = graph->tensor(fe::graph::Tensor_attributes().set_name("V").set_uid(kV).set_dim(dims).set_stride(vs));
        auto attn_scale = graph->tensor(fe::graph::Tensor_attributes()
                                            .set_name("Attn_scale")
                                            .set_uid(kScale)
                                            .set_dim({1, 1, 1, 1})
                                            .set_stride({1, 1, 1, 1})
                                            .set_is_pass_by_value(true)
                                            .set_data_type(fe::DataType_t::FLOAT));
        auto options = fe::graph::SDPA_attributes()
                           .set_name("CUDNN_SDPA")
                           .set_generate_stats(false)
                           .set_causal_mask(false)
                           .set_attn_scale(attn_scale);
        auto [O, stats] = graph->sdpa(Q, K, V, options);
        (void)stats;
        O->set_output(true).set_uid(kO).set_dim(dims).set_stride(os);
        fe::error_t e = graph->validate();
        if (e.is_good()) e = graph->build_operation_graph(handle);
        if (e.is_good()) e = graph->create_execution_plans({fe::HeurMode_t::A});
        if (e.is_good()) e = graph->check_support(handle);
        if (e.is_good()) e = graph->build_plans(handle, fe::BuildPlanPolicy_t::HEURISTICS_CHOICE);
        if (!e.is_good()) {
            set_info(info, len, "sdpa: graph build: " + fe_error(e));
            return 1;
        }
        Entry entry;
        entry.graph = graph;
        graph->get_workspace_size(entry.workspace);
        graph->get_plan_name(entry.plan);
        if (ws_mode == kWsOwn && entry.workspace > 0) {
            if (cudaMalloc(&entry.ws, static_cast<size_t>(entry.workspace)) != cudaSuccess) {
                set_info(info, len, "sdpa: workspace of " + std::to_string(entry.workspace) + " bytes: cudaMalloc failed");
                return 1;
            }
            g_own_ws_count += 1;
            g_own_ws_bytes += entry.workspace;
        }
        it = g_cache.emplace(key, std::move(entry)).first;
    }
    Entry& entry = it->second;
    if (ws_out) *ws_out = entry.workspace;
    if (!stream) {  // query only
        set_info(plan_out, plan_len, entry.plan);
        return 0;
    }
    if (entry.workspace != 0 && ws_mode == kWsNone) {
        // SGLang's segments need none (S1a log: get_workspace_size() is 0); refuse rather than guess.
        set_info(info, len, "sdpa: plan needs workspace " + std::to_string(entry.workspace) + " bytes");
        return 1;
    }
    if (ws_mode == kWsCaller && entry.workspace > ws_bytes) {
        set_info(info, len, "sdpa: plan " + entry.plan + " needs workspace " + std::to_string(entry.workspace) +
                                " bytes > the caller's " + std::to_string(ws_bytes));
        return 1;
    }
    void* run_ws = ws_mode == kWsCaller ? ws : entry.ws;
    float scale_value = scale;
    std::unordered_map<int64_t, void*> pack{{kQ, const_cast<void*>(q)}, {kK, const_cast<void*>(k)},
                                            {kV, const_cast<void*>(v)}, {kO, o}, {kScale, &scale_value}};
    fe::error_t e = entry.graph->execute(handle, pack, run_ws);
    if (!e.is_good()) {
        set_info(info, len, "sdpa: execute: " + fe_error(e));
        return 1;
    }
    set_info(plan_out, plan_len, entry.plan);
    return 0;
}

// R2 FP8 step 2 (IG_MXH3_FP8_ATTN, default off): cuDNN's FP8 SDPA forward on e4m3 Q/K/V with tensorwise
// descales, bf16 O. The graph is the one the C1 microbenchmark ran (scripts/mxh3/r2/c1_fp8_bench.py, after
// flash_attn's benchmark_flash_attention_fp8.py cudnn_sdpa_fp8_setup): io FP8_E4M3, intermediate / compute
// FLOAT, inference (no stats), no mask, attn_scale by value, O set to BFLOAT16, Amax_S / Amax_O virtual;
// heuristics A then FALLBACK, first supported plan. The six scale operands are [1,1,1,1] fp32 device
// tensors: descale_q / k / v from the quantizer, descale_s / scale_s / scale_o from the caller.
// The workspace a plan asks for is allocated once per cached graph (outside any capture: mxh3 runs eagerly).
enum Fp8Uid : int64_t { kDq = 10, kDk = 11, kDv = 12, kDs = 13, kSs = 14, kSo = 15 };

struct Fp8Entry {
    std::shared_ptr<fe::graph::Graph> graph;
    int64_t workspace = 0;
    void* ws = nullptr;
    std::string plan;
};
std::map<Key, Fp8Entry> g_fp8_cache;

int sdpa_fp8_impl(void* stream, const void* q, const void* k, const void* v, void* o, int64_t b, int64_t h,
                  int64_t s, int64_t d, const int64_t* qkv_stride, const int64_t* o_stride, float scale,
                  const void* const* scales, char* plan_out, int plan_len, char* info, int len) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        set_info(info, len, "sdpa_fp8: cudaGetDevice failed");
        return 1;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    cudnnHandle_t& handle = g_handles[device];
    if (!handle && cudnnCreate(&handle) != CUDNN_STATUS_SUCCESS) {
        handle = nullptr;
        set_info(info, len, "sdpa_fp8: cudnnCreate failed");
        return 1;
    }
    if (cudnnSetStream(handle, static_cast<cudaStream_t>(stream)) != CUDNN_STATUS_SUCCESS) {
        set_info(info, len, "sdpa_fp8: cudnnSetStream failed");
        return 1;
    }
    const std::vector<int64_t> dims{b, h, s, d};
    const std::vector<int64_t> qs(qkv_stride, qkv_stride + 4), os(o_stride, o_stride + 4);
    Key key{device, static_cast<int>(fe::DataType_t::FP8_E4M3), dims, qs, os};
    auto it = g_fp8_cache.find(key);
    if (it == g_fp8_cache.end()) {
        auto graph = std::make_shared<fe::graph::Graph>();
        graph->set_io_data_type(fe::DataType_t::FP8_E4M3)
            .set_intermediate_data_type(fe::DataType_t::FLOAT)
            .set_compute_data_type(fe::DataType_t::FLOAT);
        auto t = [&](const char* name, int64_t uid) {
            return graph->tensor(fe::graph::Tensor_attributes().set_name(name).set_uid(uid).set_dim(dims).set_stride(qs)
                                     .set_data_type(fe::DataType_t::FP8_E4M3));
        };
        auto Q = t("Q", kQ);
        auto K = t("K", kK);
        auto V = t("V", kV);
        auto sc = [&](const char* name, int64_t uid) {
            return graph->tensor(fe::graph::Tensor_attributes().set_name(name).set_uid(uid).set_dim({1, 1, 1, 1})
                                     .set_stride({1, 1, 1, 1}).set_data_type(fe::DataType_t::FLOAT));
        };
        auto options = fe::graph::SDPA_fp8_attributes()
                           .set_name("sdpa_fp8")
                           .set_is_inference(true)
                           .set_causal_mask(false)
                           .set_attn_scale(scale);
        auto [O, stats, amax_s, amax_o] = graph->sdpa_fp8(Q, K, V, sc("descale_q", kDq), sc("descale_k", kDk),
                                                          sc("descale_v", kDv), sc("descale_s", kDs),
                                                          sc("scale_s", kSs), sc("scale_o", kSo), options);
        (void)stats;
        O->set_output(true).set_uid(kO).set_dim(dims).set_stride(os).set_data_type(fe::DataType_t::BFLOAT16);
        amax_s->set_output(false).set_dim({1, 1, 1, 1}).set_stride({1, 1, 1, 1});
        amax_o->set_output(false).set_dim({1, 1, 1, 1}).set_stride({1, 1, 1, 1});
        fe::error_t e = graph->validate();
        if (e.is_good()) e = graph->build_operation_graph(handle);
        if (e.is_good()) e = graph->create_execution_plans({fe::HeurMode_t::A, fe::HeurMode_t::FALLBACK});
        if (e.is_good()) e = graph->check_support(handle);
        if (e.is_good()) e = graph->build_plans(handle, fe::BuildPlanPolicy_t::HEURISTICS_CHOICE);
        if (!e.is_good()) {
            set_info(info, len, "sdpa_fp8: graph build: " + fe_error(e));
            return 1;
        }
        Fp8Entry entry;
        entry.graph = graph;
        graph->get_workspace_size(entry.workspace);
        graph->get_plan_name(entry.plan);
        if (entry.workspace > 0 && cudaMalloc(&entry.ws, static_cast<size_t>(entry.workspace)) != cudaSuccess) {
            set_info(info, len, "sdpa_fp8: workspace of " + std::to_string(entry.workspace) + " bytes: cudaMalloc failed");
            return 1;
        }
        it = g_fp8_cache.emplace(key, std::move(entry)).first;
    }
    Fp8Entry& entry = it->second;
    auto cv = [](const void* p) { return const_cast<void*>(p); };
    std::unordered_map<int64_t, void*> pack{{kQ, cv(q)}, {kK, cv(k)}, {kV, cv(v)}, {kO, o},
                                            {kDq, cv(scales[0])}, {kDk, cv(scales[1])}, {kDv, cv(scales[2])},
                                            {kDs, cv(scales[3])}, {kSs, cv(scales[4])}, {kSo, cv(scales[5])}};
    fe::error_t e = entry.graph->execute(handle, pack, entry.ws);
    if (!e.is_good()) {
        set_info(info, len, "sdpa_fp8: execute: " + fe_error(e));
        return 1;
    }
    set_info(plan_out, plan_len, entry.plan);
    return 0;
}

}  // namespace

extern "C" {

// scales: device pointers to fp32 [descale_q, descale_k, descale_v, descale_s, scale_s, scale_o].
int mxh3_sgl_sdpa_fp8(void* stream, const void* q, const void* k, const void* v, void* o, int64_t b, int64_t h,
                      int64_t s, int64_t d, const int64_t* qkv_stride, const int64_t* o_stride, float scale,
                      const void* const* scales, char* plan_out, int plan_len, char* info, int len) {
    return sdpa_fp8_impl(stream, q, k, v, o, b, h, s, d, qkv_stride, o_stride, scale, scales, plan_out, plan_len,
                         info, len);
}


int mxh3_sgl_sdpa_bf16(void* stream, const void* q, const void* k, const void* v, void* o, int64_t b, int64_t h,
                       int64_t s, int64_t d, const int64_t* qkv_stride, const int64_t* o_stride, float scale,
                       char* plan_out, int plan_len, char* info, int len) {
    return sdpa_impl(fe::DataType_t::BFLOAT16, stream, q, k, v, o, b, h, s, d, qkv_stride, qkv_stride, o_stride,
                     scale, kWsNone, nullptr, 0, nullptr, plan_out, plan_len, info, len);
}

// R3 G2 A1: the vision tower's SDPA, where V has its own strides (Q/K are views of the q / k outputs of the
// rotary, V a view of the fused qkv GEMM output). Same graph as mxh3_sgl_sdpa_bf16 with V set from v_stride;
// a plan that asks for a workspace gets one (allocated once per cached graph).
int mxh3_sgl_sdpa_bf16_v(void* stream, const void* q, const void* k, const void* v, void* o, int64_t b, int64_t h,
                         int64_t s, int64_t d, const int64_t* qk_stride, const int64_t* v_stride,
                         const int64_t* o_stride, float scale, char* plan_out, int plan_len, char* info, int len) {
    return sdpa_impl(fe::DataType_t::BFLOAT16, stream, q, k, v, o, b, h, s, d, qk_stride, v_stride, o_stride, scale,
                     kWsOwn, nullptr, 0, nullptr, plan_out, plan_len, info, len);
}

// G8b N2: the vision tower's SDPA on the caller's workspace (`ws`, `ws_bytes`: one buffer of a fixed bound the
// vision tower holds; calls run in order on one stream, so they never overlap). Same graph as
// mxh3_sgl_sdpa_bf16_v; a plan asking for more than `ws_bytes` is refused (no allocation here).
int mxh3_sgl_sdpa_bf16_vw(void* stream, const void* q, const void* k, const void* v, void* o, int64_t b, int64_t h,
                          int64_t s, int64_t d, const int64_t* qk_stride, const int64_t* v_stride,
                          const int64_t* o_stride, float scale, void* ws, int64_t ws_bytes, char* plan_out,
                          int plan_len, char* info, int len) {
    if (!stream) {
        set_info(info, len, "sdpa_vw: no stream");
        return 1;
    }
    return sdpa_impl(fe::DataType_t::BFLOAT16, stream, q, k, v, o, b, h, s, d, qk_stride, v_stride, o_stride, scale,
                     kWsCaller, ws, ws_bytes, nullptr, plan_out, plan_len, info, len);
}

// G8b N2: builds (and caches) the mxh3_sgl_sdpa_bf16_vw graph of a shape without running it: its plan name and
// workspace size (the ledger query of the bound).
int mxh3_sgl_sdpa_bf16_v_plan(int64_t b, int64_t h, int64_t s, int64_t d, const int64_t* qk_stride,
                              const int64_t* v_stride, const int64_t* o_stride, int64_t* workspace, char* plan_out,
                              int plan_len, char* info, int len) {
    return sdpa_impl(fe::DataType_t::BFLOAT16, nullptr, nullptr, nullptr, nullptr, nullptr, b, h, s, d, qk_stride,
                     v_stride, o_stride, 1.0f, kWsCaller, nullptr, 0, workspace, plan_out, plan_len, info, len);
}

// G8b N2: the owned workspaces allocated so far (mxh3_sgl_sdpa_bf16_v graphs), count and bytes.
int mxh3_sgl_sdpa_own_ws(int64_t* count, int64_t* bytes) {
    std::lock_guard<std::mutex> lock(g_mutex);
    *count = g_own_ws_count;
    *bytes = g_own_ws_bytes;
    return 0;
}

// The fp16 form (R1 S3b, video-VAE ViT attention under fp16 autocast).
int mxh3_sgl_sdpa_f16(void* stream, const void* q, const void* k, const void* v, void* o, int64_t b, int64_t h,
                      int64_t s, int64_t d, const int64_t* qkv_stride, const int64_t* o_stride, float scale,
                      char* plan_out, int plan_len, char* info, int len) {
    return sdpa_impl(fe::DataType_t::HALF, stream, q, k, v, o, b, h, s, d, qkv_stride, qkv_stride, o_stride, scale,
                     kWsNone, nullptr, 0, nullptr, plan_out, plan_len, info, len);
}

}  // extern "C"
