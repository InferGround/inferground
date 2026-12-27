#ifndef HY4F_CAPACITY_MAIN_MLA_H
#define HY4F_CAPACITY_MAIN_MLA_H
#include "packed_dsa.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Positions and locations must come from the live owner's validated plan.
 * Explicit-stream storage and modules survive the final reader's completion. */
typedef struct {
    void *stream;
    uint32_t rows, model_context;
    Hy4fDsaBuffer query, kv_projection, positions, rope;
} Hy4fMainRope;
typedef struct {
    void *stream;
    uint32_t rows, reserved;
    Hy4fDsaBuffer absorbed, query, output;
} Hy4fMainConcat;
typedef struct {
    void *stream;
    uint32_t rows, cache_tokens, element_bytes, reserved;
    uint64_t latent_stride, rope_stride;
    Hy4fDsaBuffer latent, rope, locations, cache, status;
} Hy4fMainStore;
typedef struct {
    void *stream;
    uint32_t rows, cache_tokens, element_bytes, reserved;
    Hy4fDsaBuffer locations, cache, output, status;
} Hy4fMainGather;
enum { HY4F_MAIN_GEOMETRY = -1101, HY4F_MAIN_EXTENT = -1102,
       HY4F_MAIN_ALIAS = -1103, HY4F_MAIN_NOT_READY = -1104 };
int hy4f_capacity_main_preload(int rank);
int hy4f_capacity_main_rope(const Hy4fMainRope *args);
int hy4f_capacity_main_rope_heads(const Hy4fMainRope *args, uint32_t heads);
int hy4f_capacity_main_concat(const Hy4fMainConcat *args);
int hy4f_capacity_main_concat_heads(const Hy4fMainConcat *args, uint32_t heads);
int hy4f_capacity_main_store(const Hy4fMainStore *args);
int hy4f_capacity_main_store_prechecked(const Hy4fMainStore *args);
int hy4f_capacity_main_gather(const Hy4fMainGather *args);
int hy4f_reference_main_rope(const Hy4fMainRope *args);
int hy4f_reference_main_concat(const Hy4fMainConcat *args);
#ifdef __cplusplus
}
#endif
#endif
