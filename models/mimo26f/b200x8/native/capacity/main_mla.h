#ifndef IG_MIMO26F_CAPACITY_MAIN_MLA_H
#define IG_MIMO26F_CAPACITY_MAIN_MLA_H
#include "packed_dsa.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Positions and locations must come from the live owner's validated plan.
 * Explicit-stream storage and modules survive the final reader's completion. */
typedef struct {
    void *stream;
    uint32_t rows, model_context;
    Mimo26fDsaBuffer query, kv_projection, positions, rope;
} Mimo26fMainRope;
typedef struct {
    void *stream;
    uint32_t rows, reserved;
    Mimo26fDsaBuffer absorbed, query, output;
} Mimo26fMainConcat;
typedef struct {
    void *stream;
    uint32_t rows, cache_tokens, element_bytes, reserved;
    uint64_t latent_stride, rope_stride;
    Mimo26fDsaBuffer latent, rope, locations, cache, status;
} Mimo26fMainStore;
typedef struct {
    void *stream;
    uint32_t rows, cache_tokens, element_bytes, reserved;
    Mimo26fDsaBuffer locations, cache, output, status;
} Mimo26fMainGather;
enum { IG_MIMO26F_MAIN_GEOMETRY = -1101, IG_MIMO26F_MAIN_EXTENT = -1102,
       IG_MIMO26F_MAIN_ALIAS = -1103, IG_MIMO26F_MAIN_NOT_READY = -1104 };
int mimo26f_capacity_main_preload(int rank);
int mimo26f_capacity_main_rope(const Mimo26fMainRope *args);
int mimo26f_capacity_main_concat(const Mimo26fMainConcat *args);
int mimo26f_capacity_main_store(const Mimo26fMainStore *args);
int mimo26f_capacity_main_store_prechecked(const Mimo26fMainStore *args);
int mimo26f_capacity_main_gather(const Mimo26fMainGather *args);
int mimo26f_reference_main_rope(const Mimo26fMainRope *args);
int mimo26f_reference_main_concat(const Mimo26fMainConcat *args);
#ifdef __cplusplus
}
#endif
#endif
