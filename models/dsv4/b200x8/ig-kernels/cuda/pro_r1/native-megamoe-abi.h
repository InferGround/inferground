/* Native host ABI draft for the pinned SGLang Pro MegaMoE operator. */
#ifndef DS_NATIVE_MEGAMOE_ABI_H
#define DS_NATIVE_MEGAMOE_ABI_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { DS_MM_EP_RANKS = 8, DS_MM_INPUT_VIEWS = 5 };
enum ig_mm_mode { DS_MM_W4A8 = 0, DS_MM_W4A4 = 1 };
enum ig_mm_dtype {
    DS_MM_I8 = 1, DS_MM_U8, DS_MM_I32, DS_MM_I64, DS_MM_BF16, DS_MM_F32, DS_MM_FP8_E4M3
};

typedef struct {
    void* data;
    uint64_t bytes;
    int64_t sizes[3];
    int64_t strides[3];
    int32_t ndim;
    int32_t dtype;
} ds_mm_tensor;

typedef struct {
    uint64_t workspace_bytes;
    int32_t requested_tokens;
    int32_t aligned_tokens;
    int32_t device;
    int32_t mode;
    int32_t num_sms;
    int32_t num_shared;
} ds_mm_plan;

typedef struct {
    uint64_t addresses[DS_MM_EP_RANKS];
    uint64_t mapped_bytes;
    int32_t ep_rank;
    int32_t device;
} ds_mm_peer_map;

typedef struct {
    ds_mm_tensor l1, l1_scale, l2, l2_scale;
    ds_mm_tensor shared_l1, shared_l1_scale, shared_l2, shared_l2_scale;
} ds_mm_weights;

typedef struct ds_mm_session ds_mm_session;
typedef struct ds_mm_vmm ds_mm_vmm;
typedef struct ig_mm_a8 ig_mm_a8;

/* Scope: one rank, one process, one mode. Pin plugin and libtorch externally. */
int ds_mm_open(const char* plugin, const char* package_root, const char* cuda_home,
               int32_t device, int32_t mode, int32_t requested_tokens,
               ds_mm_session** session, ds_mm_plan* plan);

/* R3 hybrid: a second session in the other precision mode on the same process and device
 * (no new DeepGEMM init). Bind it with the primary's peer map: its workspace must fit in the
 * primary's, and both sessions share that memory (MegaMoE cleans its workspace after every
 * launch and keeps its control signals at the workspace base). */
int ds_mm_open_secondary(ds_mm_session* primary, int32_t mode, ds_mm_session** session,
                         ds_mm_plan* plan);
int ds_mm_shared_configure_keep_pdl(int32_t device);
/* R3 9.25: full prefill WoA recipe (1,1,32) from the FlashMLA fused attention output
 * (operands a, a_sf, b, b_sf, d); needs ds_mm_shared_configure_keep_pdl on this device. */
int ds_mm_woa32_einsum(int32_t device, const ds_mm_tensor* operands, void* stream);

/* No copies. The caller owns device allocations, CUDA stream, and peer maps. */
int ds_mm_bind(ds_mm_session*, const ds_mm_peer_map*);
int ds_mm_input_views(ds_mm_session*, ds_mm_tensor views[DS_MM_INPUT_VIEWS]);
int ds_mm_block_m(ds_mm_session*, int32_t logical_rows, int32_t* result);
/* Optional DeepGEMM `global_num_tokens` hint (tile choice only): block-M queries and launches
 * with logical_rows <= max_rows pass global_tokens; max_rows < 0 (the default) passes none.
 * Set once after ds_mm_open, before the first block-M query or launch. */
int ds_mm_set_token_hint(ds_mm_session*, int32_t max_rows, int64_t global_tokens);
int ds_mm_predispatch_w4a4(ds_mm_session*, const ds_mm_tensor* hidden,
                         const ds_mm_tensor* ids, const ds_mm_tensor* route_weights,
                         int32_t logical_rows, void* cuda_stream);

/* Bind the verified SGLang JIT .so for group32/shared-SF/copy-top-k. */
int ds_mm_a8_open(const char* module, ig_mm_a8** producer);
int ds_mm_a8_predispatch(ig_mm_a8*, const ds_mm_tensor* hidden, const ds_mm_tensor* ids,
                         const ds_mm_tensor* route_weights, const ds_mm_tensor views[DS_MM_INPUT_VIEWS],
                         int32_t device, int32_t block_m, void* cuda_stream);
void ds_mm_a8_close(ig_mm_a8*);
const char* ds_mm_a8_last_error(void);

/* W4A8 caller uses the separate pinned SGLang producer on the input views.
 * For both modes output.size(0) is max(logical_rows, 1), including idle rank.
 * The caller must await stream completion before releasing buffers. */
int ds_mm_launch_prepared(ds_mm_session*, const ds_mm_weights*, const ds_mm_tensor* output,
                          int32_t logical_rows, void* cuda_stream);
/* Exact eager M8192 geometry on the 8320-token reference session. */
int ds_mm_full_prefill_gate(ds_mm_session*, const ds_mm_tensor* hidden,
                           const ds_mm_tensor* weight, const ds_mm_tensor* logits,
                           void* cuda_stream);
int ds_mm_full_prefill_hash(ds_mm_session*, const ds_mm_tensor* logits,
                           const ds_mm_tensor* tokens, const ds_mm_tensor* table,
                           const ds_mm_tensor* weights, const ds_mm_tensor* ids,
                           float scale, void* cuda_stream);
int ds_mm_full_prefill_shared_add(ds_mm_session*, const ds_mm_tensor* routed,
                                 const ds_mm_tensor* shared, void* cuda_stream);
int ds_mm_full_prefill_score_load(ds_mm_session*, const void* cubin, size_t bytes);
int ds_mm_full_prefill_score(ds_mm_session*, const ds_mm_tensor* logits,
                            const ds_mm_tensor* bias, const ds_mm_tensor* bound,
                            const ds_mm_tensor* weights, const ds_mm_tensor* ids,
                            float scale, void* cuda_stream);
/* Opt-in shared B32 fork. The caller owns the disjoint compact BF16
 * operands and capture stream. The routed operand receives aten::add_. */
int ds_mm_shared_bf16_add_b32(int32_t device, const ds_mm_tensor* routed,
                            const ds_mm_tensor* shared, void* cuda_stream);
void ds_mm_close(ds_mm_session*);
const char* ds_mm_last_error(void);

/* CUDA VMM only. The caller exchanges actual POSIX FDs via SCM_RIGHTS on the
 * control plane, agrees on bytes/mode/EP order, and provides a rendezvous barrier.
 * The join function below reuses the existing native pidfd control plane.
 * The caller owns exported and received FDs and closes them after transfer.
 * If create fails and owner is non-null, call close to retry cleanup. */
int ds_mm_vmm_create(int32_t device, int32_t ep_rank, uint64_t bytes, ds_mm_vmm** owner,
                     int* export_fd, uint64_t* mapped_bytes);
int ds_mm_vmm_map_peer(ds_mm_vmm*, int32_t peer_rank, int32_t peer_device,
                       int received_fd, uint64_t mapped_bytes);
/* Complete the zero stream and rendezvous all EP ranks before first launch. */
int ds_mm_vmm_zero_local(ds_mm_vmm*, void* cuda_stream);
int ds_mm_vmm_complete_zero(ds_mm_vmm*);
int ds_mm_vmm_ready(ds_mm_vmm*, ds_mm_peer_map* peer_map);
int ds_mm_vmm_close(ds_mm_vmm*);
const char* ds_mm_vmm_last_error(void);

/* One startup per fresh private directory shared by eight local ranks.
 * All callers must use the same ordered CUDA ordinals and planned recipe.
 * Success returns one owner per rank and a rank-ordered mapped workspace.
 * On failure, close a non-null owner to retry a CUDA cleanup failure.
 * The readiness timeout bounds the marker barriers. The existing pidfd
 * transport also needs the owning launcher to bound the worker group. */
int ds_mm_vmm_join(const ds_mm_plan*, int32_t ep_rank,
                   const int32_t devices[DS_MM_EP_RANKS], const char* directory,
                   void* cuda_stream, int32_t timeout_ms, ds_mm_vmm** owner,
                   ds_mm_peer_map* peer_map);
const char* ds_mm_vmm_join_last_error(void);


#ifdef __cplusplus
}
#endif
#endif
