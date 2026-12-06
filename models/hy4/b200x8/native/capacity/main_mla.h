#ifndef HY4_CAPACITY_MAIN_MLA_H
#define HY4_CAPACITY_MAIN_MLA_H
#include "packed_dsa.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Positions and locations must come from the live owner's validated plan.
 * Explicit-stream storage and modules survive the final reader's completion. */
typedef struct {
    void *stream;
    uint32_t rows, model_context;
    Hy4DsaBuffer query, kv_projection, positions, rope;
} Hy4MainRope;
typedef struct {
    void *stream;
    uint32_t rows, reserved;
    Hy4DsaBuffer absorbed, query, output;
} Hy4MainConcat;
typedef struct {
    void *stream;
    uint32_t rows, cache_tokens, element_bytes, reserved;
    uint64_t latent_stride, rope_stride;
    Hy4DsaBuffer latent, rope, locations, cache, status;
} Hy4MainStore;
typedef struct {
    void *stream;
    uint32_t rows, cache_tokens, element_bytes, reserved;
    Hy4DsaBuffer locations, cache, output, status;
} Hy4MainGather;
enum { HY4_MAIN_GEOMETRY = -1101, HY4_MAIN_EXTENT = -1102,
       HY4_MAIN_ALIAS = -1103, HY4_MAIN_NOT_READY = -1104 };
int hy4_capacity_main_preload(int rank);
int hy4_capacity_main_rope(const Hy4MainRope *args);
int hy4_capacity_main_concat(const Hy4MainConcat *args);
int hy4_capacity_main_store(const Hy4MainStore *args);
int hy4_capacity_main_store_prechecked(const Hy4MainStore *args);
int hy4_capacity_main_gather(const Hy4MainGather *args);
int hy4_reference_main_rope(const Hy4MainRope *args);
int hy4_reference_main_concat(const Hy4MainConcat *args);
#ifdef __cplusplus
}
#endif
#endif
