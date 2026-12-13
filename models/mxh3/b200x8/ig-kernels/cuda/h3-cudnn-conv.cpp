// cuDNN convolution replay for the MiniMax-H3 decode (R1 stage S3b: vendor calls
// are replayed with SGLang's own cuDNN 9.24 and the engine configuration its log records, not
// re-chosen and not rewritten).
//
// torch 2.14.1 runs convolutions through the cuDNN v8 backend (aten/native/cudnn/Conv_v8.cpp,
// snapshot in vendor/pytorch-5c4886908584): one operation graph per call with tensors uid 'x' / 'y'
// / 'w', the caller's dims and strides, alignment from the data pointer (capped at 32), a
// convolution descriptor (cross-correlation, symmetric padding, compute type), then the first
// plan from its heuristics that runs. The S3b cuDNN ledger (scripts/mxh3/s3/cudnn_exec_ledger.py)
// recorded, per call, the engine_id and knob choices of the plan torch executed; the decode repeats
// them exactly across three decodes. This TU builds the same graph and an engine config pinned to
// that engine_id and those knobs (no heuristics), and executes it. Plans are cached per call
// signature like torch's LRU. English-only code.

#include <cudnn.h>
#include <cudnn_frontend.h>

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

// The dtype codes the Rust side passes are cudnnDataType_t values (sgl::dec::CONV_BF16 = 9).
static_assert(CUDNN_DATA_FLOAT == 0 && CUDNN_DATA_HALF == 2 && CUDNN_DATA_BFLOAT16 == 9, "cudnnDataType_t codes");

namespace {

void set_info(char* info, int len, const std::string& text) {
    if (info && len > 0) std::snprintf(info, static_cast<size_t>(len), "%s", text.c_str());
}

struct KnobName {
    const char* name;
    cudnnBackendKnobType_t type;
};

// The knob types the H3 decode ledger shows (extend only when a ledger shows another).
const KnobName kKnobs[] = {
    {"TILE_SIZE", CUDNN_KNOB_TYPE_TILE_SIZE},   {"USE_TEX", CUDNN_KNOB_TYPE_USE_TEX},
    {"WORKSPACE", CUDNN_KNOB_TYPE_WORKSPACE},   {"KERNEL_CFG", CUDNN_KNOB_TYPE_KERNEL_CFG},
    {"SPLIT_K", CUDNN_KNOB_TYPE_SPLIT_K},       {"TILE_M", CUDNN_KNOB_TYPE_TILE_M},
    {"TILE_N", CUDNN_KNOB_TYPE_TILE_N},         {"STREAM_K", CUDNN_KNOB_TYPE_STREAM_K},
    {"TILE_CGA_M", CUDNN_KNOB_TYPE_TILE_CGA_M},
    // R3 G2 A1: the vision patch-embed conv (engine 22, reports/mxh3/r3/g2/vision-vendor-ledger-h0a.json).
    {"TILEK", CUDNN_KNOB_TYPE_TILEK},           {"STAGES", CUDNN_KNOB_TYPE_STAGES},
    {"IDX_MODE", CUDNN_KNOB_TYPE_IDX_MODE},     {"SPECFILT", CUDNN_KNOB_TYPE_SPECFILT},
    // R3 G2 A2: the video-VAE encoder convs (engines 48 / 73, reports/mxh3/r3/g2/vae-enc/conv-ledger-a2.json).
    // LDGA / LDGC are marked deprecated in cudnn_graph_v9.h but engine 48 still reports them (plan tag k6 / k22).
    {"LDGA", CUDNN_KNOB_TYPE_LDGA},             {"LDGC", CUDNN_KNOB_TYPE_LDGC},
    {"CTA_COUNT", CUDNN_KNOB_TYPE_CTA_COUNT},   {"SPLIT_K_SLC", CUDNN_KNOB_TYPE_SPLIT_K_SLC},
    {"TILE_CGA_N", CUDNN_KNOB_TYPE_TILE_CGA_N},
    // R3 G8a: engine 41 plans of the small reference-image tiles (sgl_vae_enc_plans_ref2va.txt, plan tag k12 / k15).
    {"SPLIT_K_BUF", CUDNN_KNOB_TYPE_SPLIT_K_BUF}, {"REDUCTION_MODE", CUDNN_KNOB_TYPE_REDUCTION_MODE},
};
// cudnnBackendKnobType_t values of the cuDNN 9.24 header (SGLang venv) the plan tags spell as k<type>.
static_assert(CUDNN_KNOB_TYPE_LDGA == 6 && CUDNN_KNOB_TYPE_LDGC == 22 && CUDNN_KNOB_TYPE_CTA_COUNT == 37 &&
                  CUDNN_KNOB_TYPE_SPLIT_K_SLC == 17 && CUDNN_KNOB_TYPE_TILE_CGA_N == 28,
              "cudnnBackendKnobType_t codes of the A2 encoder knobs");
static_assert(CUDNN_KNOB_TYPE_SPLIT_K_BUF == 12 && CUDNN_KNOB_TYPE_REDUCTION_MODE == 15,
              "cudnnBackendKnobType_t codes of the G8a engine 41 knobs");

bool parse_knobs(const char* spec, std::vector<std::pair<cudnnBackendKnobType_t, int64_t>>& out, std::string& err) {
    std::stringstream ss(spec ? spec : "");
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        const auto eq = item.find('=');
        if (eq == std::string::npos) {
            err = "bad knob '" + item + "'";
            return false;
        }
        const std::string name = item.substr(0, eq);
        const int64_t value = std::stoll(item.substr(eq + 1));
        bool found = false;
        for (const auto& k : kKnobs) {
            if (name == k.name) {
                if (value >= 0) out.emplace_back(k.type, value);  // -1: torch left the knob unset
                found = true;
            }
        }
        if (!found) {
            err = "unknown knob '" + name + "'";
            return false;
        }
    }
    return true;
}

struct Entry {
    std::unique_ptr<cudnn_frontend::ExecutionPlan> plan;
    int64_t workspace = 0;
    std::string tag;
};

std::mutex g_mutex;
std::map<int, cudnnHandle_t> g_handles;
std::map<std::string, Entry> g_cache;

cudnn_frontend::Tensor tensor(int64_t uid, cudnnDataType_t type, int nd, const int64_t* dim, const int64_t* stride,
                              int64_t alignment) {
    return cudnn_frontend::TensorBuilder()
        .setDim(nd, dim)
        .setStrides(nd, stride)
        .setId(uid)
        .setAlignment(alignment)
        .setDataType(type)
        .build();
}

}  // namespace

extern "C" {

// One convolution with a pinned engine configuration.
//   op         0 = forward (y = conv(x, w)), 1 = backward data (x = conv_transpose(y, w); x is dx)
//   dtype      0 = float, 2 = half, 9 = bfloat16 (the cudnnDataType_t value of x / w / y: CUDNN_DATA_FLOAT /
//              CUDNN_DATA_HALF / CUDNN_DATA_BFLOAT16); compute type is always float (Conv_v8.cpp
//              getConvDescriptor:126-127 sets CUDNN_DATA_FLOAT for kBFloat16 and kHalf; the R3 G2 A1 vision
//              patch-embed conv is the bf16 user)
//   nd         4 or 5 (tensor rank); pad / stride / dilation have nd - 2 entries (symmetric padding)
//   alignment  bytes for all three tensors (the ledger shows 32 for every H3 decode call and for the
//              vision patch-embed conv)
//   engine     engine_id; knobs "NAME=value,..." as the ledger prints them
//   workspace  device scratch of ws_bytes; *ws_needed receives the plan's requirement (if the given
//              scratch is smaller nothing runs and the call fails)
// plan_out receives the cuDNN plan tag (engine + knobs) of the plan that ran.
int mxh3_cudnn_conv(void* stream, int op, int dtype, int nd, const int64_t* xdim, const int64_t* xstride,
                    const int64_t* wdim, const int64_t* wstride, const int64_t* ydim, const int64_t* ystride,
                    const int64_t* pad, const int64_t* conv_stride, const int64_t* dilation, int64_t alignment,
                    int64_t engine, const char* knobs, void* x, const void* w, void* y, void* workspace,
                    int64_t ws_bytes, int64_t* ws_needed, char* plan_out, int plan_len, char* info, int len) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        set_info(info, len, "conv: cudaGetDevice failed");
        return 1;
    }
    if ((nd != 4 && nd != 5) || (op != 0 && op != 1) || (dtype != 0 && dtype != 2 && dtype != 9)) {
        set_info(info, len, "conv: unsupported op / dtype / rank");
        return 1;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    cudnnHandle_t& handle = g_handles[device];
    if (!handle && cudnnCreate(&handle) != CUDNN_STATUS_SUCCESS) {
        handle = nullptr;
        set_info(info, len, "conv: cudnnCreate failed");
        return 1;
    }
    if (cudnnSetStream(handle, static_cast<cudaStream_t>(stream)) != CUDNN_STATUS_SUCCESS) {
        set_info(info, len, "conv: cudnnSetStream failed");
        return 1;
    }
    std::ostringstream key;
    key << device << '|' << op << '|' << dtype << '|' << nd << '|' << alignment << '|' << engine << '|'
        << (knobs ? knobs : "");
    auto dump = [&](const int64_t* v, int n) {
        for (int i = 0; i < n; i++) key << ',' << v[i];
        key << '|';
    };
    dump(xdim, nd), dump(xstride, nd), dump(wdim, nd), dump(wstride, nd), dump(ydim, nd), dump(ystride, nd);
    dump(pad, nd - 2), dump(conv_stride, nd - 2), dump(dilation, nd - 2);
    auto it = g_cache.find(key.str());
    if (it == g_cache.end()) {
        std::vector<std::pair<cudnnBackendKnobType_t, int64_t>> choices;
        std::string err;
        if (!parse_knobs(knobs, choices, err)) {
            set_info(info, len, "conv: " + err);
            return 1;
        }
        try {
            const auto type = static_cast<cudnnDataType_t>(dtype);
            const int sd = nd - 2;
            auto conv = cudnn_frontend::ConvDescBuilder()
                            .setComputeType(CUDNN_DATA_FLOAT)
                            .setMathMode(CUDNN_CROSS_CORRELATION)
                            .setSpatialDimCount(sd)
                            .setSpatialStride(sd, conv_stride)
                            .setPrePadding(sd, pad)
                            .setPostPadding(sd, pad)
                            .setDilation(sd, dilation)
                            .build();
            const auto desc = op == 0 ? CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR
                                      : CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR;
            auto opn = cudnn_frontend::OperationBuilder(desc)
                           .setxDesc(tensor('x', type, nd, xdim, xstride, alignment))
                           .setyDesc(tensor('y', type, nd, ydim, ystride, alignment))
                           .setwDesc(tensor('w', type, nd, wdim, wstride, alignment))
                           .setcDesc(conv)
                           .build();
            std::array<cudnn_frontend::Operation const*, 1> ops = {&opn};
            auto graph =
                cudnn_frontend::OperationGraphBuilder().setHandle(handle).setOperationGraph(ops.size(), ops.data()).build();
            auto eng = cudnn_frontend::EngineBuilder().setGlobalEngineIdx(engine).setOperationGraph(graph).build();
            auto& supported = eng.getSupportedKnobs();
            for (const auto& [ktype, value] : choices) {
                bool set = false;
                for (auto& k : supported) {
                    if (k.getKnobType() == ktype) {
                        k.setChoice(static_cast<uint64_t>(value));
                        set = true;
                    }
                }
                if (!set) {
                    set_info(info, len, "conv: engine " + std::to_string(engine) + " has no knob type " +
                                            std::to_string(static_cast<int>(ktype)));
                    return 1;
                }
            }
            auto cfg = cudnn_frontend::EngineConfigBuilder().setEngine(eng).build();
            auto plan = cudnn_frontend::ExecutionPlanBuilder().setHandle(handle).setEngineConfig(cfg).build();
            Entry entry;
            entry.workspace = plan.getWorkspaceSize();
            entry.tag = plan.getTag();
            entry.plan = std::make_unique<cudnn_frontend::ExecutionPlan>(std::move(plan));
            it = g_cache.emplace(key.str(), std::move(entry)).first;
        } catch (const cudnn_frontend::cudnnException& e) {
            set_info(info, len, std::string("conv: plan build: ") + e.what());
            return 1;
        }
    }
    Entry& entry = it->second;
    if (ws_needed) *ws_needed = entry.workspace;
    if (entry.workspace > ws_bytes) {
        set_info(info, len, "conv: plan needs workspace " + std::to_string(entry.workspace) + " bytes, have " +
                                std::to_string(ws_bytes));
        return 1;
    }
    void* ptrs[] = {x, y, const_cast<void*>(w)};
    int64_t uids[] = {'x', 'y', 'w'};
    try {
        auto pack = cudnn_frontend::VariantPackBuilder()
                        .setWorkspacePointer(entry.workspace ? workspace : nullptr)
                        .setDataPointers(3, ptrs)
                        .setUids(3, uids)
                        .build();
        const cudnnStatus_t st = cudnnBackendExecute(handle, entry.plan->get_raw_desc(), pack.get_raw_desc());
        if (st != CUDNN_STATUS_SUCCESS) {
            set_info(info, len, std::string("conv: execute: ") + cudnnGetErrorString(st));
            return 1;
        }
    } catch (const cudnn_frontend::cudnnException& e) {
        set_info(info, len, std::string("conv: variant pack: ") + e.what());
        return 1;
    }
    set_info(plan_out, plan_len, entry.tag);
    return 0;
}

}  // extern "C"
