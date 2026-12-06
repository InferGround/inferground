#ifndef INFERGROUND_PRO_PACKED_SWA_H
#define INFERGROUND_PRO_PACKED_SWA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ig_pro_packed_swa ig_pro_packed_swa;
typedef struct ig_pro_packed_extra ig_pro_packed_extra;
typedef struct ig_pro_packed_query ig_pro_packed_query;

typedef struct {
    void* data;
    uint64_t bytes;
} ig_pro_swa_buffer;

typedef struct {
    ig_pro_swa_buffer projection_bf16;
    ig_pro_swa_buffer norm_weight_bf16;
    ig_pro_swa_buffer rotary_f32;
    ig_pro_swa_buffer positions_i64;
    ig_pro_swa_buffer write_slots_i32;
    ig_pro_swa_buffer pages_u8;
    int64_t rows;
    int64_t projection_row_stride;
    int64_t rotary_rows;
    int64_t page_count;
} ig_pro_swa_write;

/* The artifact must be the pinned BF16, V4, 256-slot, PDL JIT module. */
int ds_pro_packed_swa_open(const char* path, ig_pro_packed_swa** out);

/* Launch on the caller's current CUDA device and stream without draining.
 * The caller owns the buffers and module through the last use and graph replay.
 * The planner guarantees every position and every nonnegative slot is in bounds.
 * Negative slots skip writes. Nonnegative destinations within a step are unique.
 */
int ds_pro_packed_swa_launch(ig_pro_packed_swa* writer, const ig_pro_swa_write* write,
                             int32_t device, void* stream, float epsilon);

void ds_pro_packed_swa_close(ig_pro_packed_swa* writer);
const char* ds_pro_packed_swa_last_error(void);

typedef struct {
    ig_pro_swa_buffer input_bf16;
    ig_pro_swa_buffer output_bf16;
    ig_pro_swa_buffer rotary_f32;
    ig_pro_swa_buffer positions_i64;
    int64_t rotary_rows;
} ig_pro_m8192_query;

/* Pinned main Q norm+RoPE (BF16, head 512, RoPE 64, norm and PDL).
 * Launches 8192 rows and 128 heads on the supplied stream. The caller owns
 * the input, output, rotary table and valid positions through stream drain.
 */
int ds_pro_packed_query_open(const char* path, ig_pro_packed_query** out);
int ds_pro_packed_query_m8192(ig_pro_packed_query* query, const ig_pro_m8192_query* tensors,
                             int32_t device, void* stream, float epsilon);
int ds_pro_packed_query_decode_rows(uint32_t rows, struct ig_pro_packed_query* query,
    const ig_pro_m8192_query* view, int32_t device, void* stream, float epsilon);
int ds_pro_packed_query_b32(ig_pro_packed_query* query, const ig_pro_m8192_query* tensors,
    int32_t device, void* stream, float epsilon);

void ds_pro_packed_query_close(ig_pro_packed_query* query);

typedef struct {
    ig_pro_swa_buffer attended_bf16;
    ig_pro_swa_buffer rotary_f32;
    ig_pro_swa_buffer positions_i64;
    int64_t rotary_rows;
} ig_pro_m8192_inverse_rope;

int ds_pro_packed_inverse_rope_decode_rows(uint32_t rows, struct ig_pro_packed_query* query,
    const ig_pro_m8192_inverse_rope* view, int32_t device, void* stream);
int ds_pro_packed_inverse_rope_b32(ig_pro_packed_query* module,
    const ig_pro_m8192_inverse_rope* tensors, int32_t device, void* stream);


/* Open with ds_pro_packed_query_open on the pinned FusedQKRopeKernel module. */
int ds_pro_packed_inverse_rope_m8192(ig_pro_packed_query* module,
    const ig_pro_m8192_inverse_rope* tensors, int32_t device, void* stream);


typedef struct {
    ig_pro_swa_buffer values_bf16;
    ig_pro_swa_buffer write_slots_i32;
    ig_pro_swa_buffer pages_u8;
    int64_t rows;
    int64_t page_count;
} ig_pro_extra_write;

/* Open the pinned rotated-BF16 V4 store specialization for C4 or C128. */
int ds_pro_packed_extra_open(const char* path, int32_t ratio, ig_pro_packed_extra** out);

/* The caller supplies a committed compression window per row and unique,
 * nonnegative physical slots. This upstream writer does not skip padding.
 */
int ds_pro_packed_extra_launch(ig_pro_packed_extra* writer, const ig_pro_extra_write* write,
                               int32_t device, void* stream);
void ds_pro_packed_extra_close(ig_pro_packed_extra* writer);

#ifdef __cplusplus
}
#endif
#endif
