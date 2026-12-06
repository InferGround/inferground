#ifndef D41F_GRAPH_PROBE_H
#define D41F_GRAPH_PROBE_H

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

enum d41f_graph_probe_operation {
    D41F_GRAPH_PROBE_WARM_BEGIN = 1,
    D41F_GRAPH_PROBE_WARM_END,
    D41F_GRAPH_PROBE_CAPTURE_BEGIN,
    D41F_GRAPH_PROBE_CAPTURE_END,
    D41F_GRAPH_PROBE_INSTANTIATE,
    D41F_GRAPH_PROBE_REPLAY,
    D41F_GRAPH_PROBE_PRESSURE,
    D41F_GRAPH_PROBE_INFO,
    D41F_GRAPH_PROBE_DESTROY,
    D41F_GRAPH_PROBE_ABORT,
};

typedef struct d41f_graph_probe_info {
    uint64_t pool_first, pool_second, nodes, replays, captured_calls;
} d41f_graph_probe_info;

typedef struct d41f_graph_replay_times {
    uint64_t owner_validation_ns, device_and_stream_guard_ns, torch_replay_ns;
} d41f_graph_replay_times;

#define D41F_GRAPH_NODE_TYPE_SLOTS 32

typedef struct d41f_graph_topology {
    uint64_t nodes, edges, roots;
    uint64_t node_types[D41F_GRAPH_NODE_TYPE_SLOTS];
} d41f_graph_topology;

typedef struct d41f_graph_private_pool {
    uint64_t pool_first, pool_second, segments, reserved_bytes;
} d41f_graph_private_pool;

int32_t d41f_torch_graph_model_private_pool(uint64_t id, void* stream, d41f_graph_private_pool* pool);
int32_t d41f_torch_graph_model_replay_observed(uint64_t id, void* stream, d41f_graph_replay_times* times);
int32_t d41f_torch_graph_model_topology(uint64_t id, void* stream, d41f_graph_topology* topology);

int32_t d41f_torch_graph_probe_create(int32_t device, void* stream, uint64_t* id);
int32_t d41f_torch_graph_model_create(int32_t device, void* stream, uint64_t* id);
int32_t d41f_torch_graph_model_control(uint64_t id, void* stream, int32_t op, d41f_graph_probe_info* info);
int32_t d41f_torch_graph_probe_control(uint64_t id, void* stream, int32_t op, d41f_graph_probe_info* info);

#ifdef __cplusplus
}

#ifdef D41F_WITH_VENDOR
int32_t d41f_graph_probe_before_mhc(const d41f_tensor* const* in, d41f_tensor* const* out,
                                   int32_t nout, float hc_eps, float norm_eps, int32_t block_m,
                                   void* stream, bool capturing);
void d41f_graph_probe_after_mhc(bool succeeded) noexcept;
const void *d41f_graph_model_capture_owner(void *stream, int32_t device) noexcept;
#endif
#endif
#endif
