#include "d41f_graph_probe.h"
#include "d41f_internal.h"

#ifndef D41F_WITH_VENDOR
extern "C" int32_t d41f_torch_graph_probe_create(int32_t, void*, uint64_t*) {
    d41f_internal_set_error("Torch graph probe needs the vendor backend");
    return D41F_ERR_UNSUPPORTED;
}

extern "C" int32_t d41f_torch_graph_probe_control(uint64_t, void*, int32_t, d41f_graph_probe_info*) {
    d41f_internal_set_error("Torch graph probe needs the vendor backend");
    return D41F_ERR_UNSUPPORTED;
}
extern "C" int32_t d41f_torch_graph_model_create(int32_t, void*, uint64_t*) {
    d41f_internal_set_error("Torch model graph needs the vendor backend");
    return D41F_ERR_UNSUPPORTED;
}
extern "C" int32_t d41f_torch_graph_model_control(uint64_t, void*, int32_t, d41f_graph_probe_info*) {
    d41f_internal_set_error("Torch model graph needs the vendor backend");
    return D41F_ERR_UNSUPPORTED;
}

extern "C" int32_t d41f_torch_graph_model_replay_observed(uint64_t, void*, d41f_graph_replay_times*) {
    d41f_internal_set_error("Torch model graph observations need the vendor backend");
    return D41F_ERR_UNSUPPORTED;
}

extern "C" int32_t d41f_torch_graph_model_private_pool(uint64_t, void*, d41f_graph_private_pool*) {
    d41f_internal_set_error("Torch model graph private pool needs the vendor backend");
    return D41F_ERR_UNSUPPORTED;
}

extern "C" int32_t d41f_torch_graph_model_topology(uint64_t, void*, d41f_graph_topology*) {
    d41f_internal_set_error("Torch model graph topology needs the vendor backend");
    return D41F_ERR_UNSUPPORTED;
}
#endif
