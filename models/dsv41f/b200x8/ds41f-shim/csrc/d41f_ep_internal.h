/* d41f_ep_internal.h - shared body of the expert-parallel transport.
 *
 * Not part of the C ABI. Included by:
 *   d41f_ep_ops.cpp                 the entries, the pure layout/plan code, the
 *                                   host (file-mapped) body of the transport
 *   d41f_ep_exchange.cpp            the rendezvous file protocol
 *   csrc/cuda/d41f_ep_cuda.cu       the cudaIpc body and the row/pattern kernels
 *
 * Three things live here, and they are here rather than in one translation
 * unit for one reason: the host body and the device body must compute the same
 * address for the same row. `d41f_ep_row_ptr` is called by the host loop and by
 * the kernel; a divergence would be a silent layout difference, which is the
 * failure this whole group exists to make impossible.
 *
 * The segment (one per rank, identical byte layout on every rank)
 * -----------------------------------------------------------------
 *   header             d41f_ep_segment_header, 80 bytes
 *   counts             i32[num_local_experts]  rows this rank received per
 *                      local expert (unaligned)
 *   offsets            i32[num_local_experts]  first row of each local expert
 *                      (aligned; the gap to the previous expert's end is
 *                      alignment padding and is never written)
 *   plan_dst           i32[max_tokens*num_topk] destination rank of (t,k)
 *   plan_row           i32[max_tokens*num_topk] absolute row on that rank
 *   meta               d41f_ep_row_meta[capacity_rows]
 *   data               f32[capacity_rows*hidden]
 *   combine partials   f32[max_tokens][num_ranks][hidden]
 *   combine flags      i32[max_tokens][num_ranks]
 *
 * The layout offsets are computed once by d41f_ep_layout_compute (a pure host
 * function) and published through d41f_ep_segment_layout; nothing else may
 * recompute them.
 *
 * The row metadata is what makes combine a reverse rather than a guess: the
 * receiver knows, per row, which source rank and local token it belongs to
 * without having kept the sender's plan. It is also the only record of the
 * (token, slot) -> row mapping after dispatch returns. */
#ifndef D41F_EP_INTERNAL_H
#define D41F_EP_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#include "d41f_abi_ep.h"

#if defined(__CUDACC__)
#define D41F_EP_HD __host__ __device__ __forceinline__
#else
#define D41F_EP_HD inline
#endif

/* A multiply and an add that a compiler may not fuse. The combine reduction has
 * no multiply at all, but the expert stage's weight application is reproduced
 * in the tests and must stay a plain mul+add so a Rust reference computing
 * `w * v` then `+` matches it bit for bit. nvcc contracts `a*b+c` into FFMA by
 * default; `__fmul_rn` / `__fadd_rn` are the documented way to forbid that.
 *
 * The intrinsics are device-only, so the guard tests `__CUDA_ARCH__` rather
 * than `__CUDACC__`: nvcc compiles every function twice, and the host pass must
 * see the plain operator. Testing `__CUDACC__` would make the host pass emit a
 * call to a device-only function, which is a compile error -- and it is the
 * same trap as a host body compiled into a device build, one level down. */
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
#define D41F_EP_MUL(a, b) __fmul_rn((a), (b))
#define D41F_EP_ADD(a, b) __fadd_rn((a), (b))
#else
#define D41F_EP_MUL(a, b) ((a) * (b))
#define D41F_EP_ADD(a, b) ((a) + (b))
#endif

/* "D41FEP01" little-endian, as a 64-bit constant. */
#define D41F_EP_HEADER_MAGIC ((int64_t)0x3130504546314434LL)

/* d41f_ep_peer_selftest writes its own pattern; the word mix below is the
 * entire pattern definition so the host and the kernel cannot write different
 * bytes for the same (rank, round, index). */
D41F_EP_HD uint64_t d41f_ep_pattern_word(int32_t rank, int32_t round, int64_t index) {
    uint64_t z = (uint64_t)(uint32_t)rank * 0x9E3779B97F4A7C15ULL +
                 (uint64_t)(uint32_t)round * 0xC2B2AE3D27D4EB4FULL +
                 (uint64_t)index * 0x165667B19E3779F9ULL + 0x27D4EB2F165667C5ULL;
    z ^= z >> 30;
    z *= 0xBF58476D1CE4E5B9ULL;
    z ^= z >> 27;
    z *= 0x94D049BB133111EBULL;
    z ^= z >> 31;
    return z;
}

/* One row's metadata. 32 bytes, all words written by d41f_ep_meta_store: the
 * receiver reads whole structs, so an unwritten padding word would compare
 * unequal between two writers without any field differing. */
typedef struct d41f_ep_row_meta {
    int32_t src_rank;
    int32_t token;            /* local token index on the source rank */
    int32_t slot;             /* position in the source's top-k list */
    int32_t expert;           /* global expert id */
    float weight;             /* the slot's router weight (diagnostic; the
                               * expert stage, not this transport, applies it) */
    int32_t src_token_global; /* src_rank*max_tokens_per_rank + token */
    int32_t reserved0;        /* zero */
    int32_t reserved1;        /* zero */
} d41f_ep_row_meta;

/* One rank's segment identity plus its last dispatch's receive counts.
 *
 * The identity words are written by create and never change; dispatch rewrites
 * only total_rows and local_num_tokens. Reading a peer's header after
 * cudaIpcOpenMemHandle / mmap is how the transport proves the pointer really
 * is that rank's segment: the rank field, the session hash and the geometry
 * are all compared before the pointer array is handed to a caller. */
typedef struct d41f_ep_segment_header {
    int64_t magic;
    int64_t session_hash;
    int64_t segment_bytes;
    int64_t total_rows;      /* num_expanded_tokens of the last dispatch */
    int32_t num_ranks;
    int32_t rank;
    int32_t num_experts;
    int32_t num_local_experts;
    int32_t num_topk;
    int32_t hidden;
    int32_t max_tokens_per_rank;
    int32_t expert_alignment;
    int32_t capacity_rows;
    int32_t local_num_tokens; /* tokens the last dispatch carried */
    int32_t reserved0;
    int32_t reserved1;
} d41f_ep_segment_header;

/* Rendezvous record envelope, one per published file. A file is written to a
 * temporary name and renamed, so a reader never sees a partial record; the
 * checksum catches a record whose length or content disagrees with its header
 * (a torn write from a killed process, or a stale file from another layout). */
typedef struct d41f_ep_record_header {
    uint32_t magic;      /* 0x45504C42 "EPLB" */
    uint32_t crc;        /* FNV-1a of the payload */
    int32_t rank;
    int32_t num_ranks;
    int32_t payload_bytes;
    int32_t reserved;
} d41f_ep_record_header;

/* The routing record one rank publishes per dispatch. The whole routing table
 * is exchanged, not just the counts: with every rank's top-k in hand, every
 * rank derives the same global send-count matrix, so the sender's row address
 * and the receiver's row offset are the same arithmetic on the same numbers.
 * Counts alone would need a second exchange round to publish the resulting
 * offsets, and the two rounds would have to agree about ordering as well. */
typedef struct d41f_ep_routing_header {
    int32_t num_tokens;
    int32_t num_topk;
    int32_t reserved0;
    int32_t reserved1;
} d41f_ep_routing_header;

/* A backend is the only difference between the host and the device transport.
 * Every function returns D41F_OK or a D41F_ERR_* code and, on failure, sets the
 * shim's thread-local error message. */
typedef struct d41f_ep_backend d41f_ep_backend;

typedef struct d41f_ep_dispatch_job {
    const int64_t *ptrs;
    d41f_ep_layout layout;
    int32_t num_ranks;
    int32_t rank;
    int32_t num_tokens;
    int32_t num_topk;
    /* The caller's tensors. In the host body these are host pointers; in the
     * device body they are device pointers. The transport never dereferences
     * them itself, which is why one field can carry both. */
    const float *x;
    const int64_t *topk_idx;
    const float *topk_weights;
} d41f_ep_dispatch_job;

typedef struct d41f_ep_combine_job {
    const int64_t *ptrs;
    d41f_ep_layout layout;
    int32_t num_ranks;
    int32_t rank;
    int32_t num_tokens;
    int32_t total_rows;   /* this rank's num_expanded_tokens (header) */
    const d41f_ep_segment_header *header;
    const float *expert_out; /* null => the dispatched rows are the output */
    const float *bias;       /* null => absent */
    float *y;
} d41f_ep_combine_job;

struct d41f_ep_backend {
    int32_t mode;
    /* Device builds only: select the local device (config.device). 0 on
     * success. The host backend rejects a non-negative device at the entry, so
     * "device was selected" cannot be silently ignored. */
    int32_t (*select_device)(int32_t device);
    int32_t (*segment_alloc)(const char *session_dir, int32_t rank, int64_t bytes,
                             void **base);
    int32_t (*segment_free)(void *base, int64_t bytes);
    int32_t (*handle_get)(const void *base, int64_t bytes, int32_t rank, uint8_t *blob,
                          int32_t blob_cap, int32_t *blob_len);
    int32_t (*handle_open)(const char *session_dir, const uint8_t *blob, int32_t blob_len,
                           int64_t bytes, void **ptr);
    int32_t (*handle_close)(void *ptr, int64_t bytes);
    int32_t (*read_i64)(const void *src, int64_t count, int64_t *dst);
    int32_t (*copy_to_segment)(void *dst, const void *src, int64_t bytes);
    int32_t (*copy_from_segment)(void *dst, const void *src, int64_t bytes);
    int32_t (*sync)(void *stream);
    int32_t (*pattern_fill)(void *base, int64_t bytes, int32_t rank, int32_t round);
    int32_t (*pattern_check)(const int64_t *ptrs, int32_t num_ranks, int64_t bytes, int32_t round,
                             int32_t *bad_rank, int64_t *bad_offset, uint64_t *expected,
                             uint64_t *actual);
    int32_t (*dispatch_rows)(const d41f_ep_backend *self, const d41f_ep_dispatch_job *job,
                             void *stream);
    int32_t (*combine_clear)(const d41f_ep_backend *self, const d41f_ep_combine_job *job);
    int32_t (*combine_scatter)(const d41f_ep_backend *self, const d41f_ep_combine_job *job,
                               void *stream);
    int32_t (*combine_reduce)(const d41f_ep_backend *self, const d41f_ep_combine_job *job,
                              void *stream);
};

/* --- pure layout arithmetic (host; one implementation for every body) ----- */

/* Validate `config` and fill `out`. See d41f_ep_segment_layout. */
int32_t d41f_ep_layout_compute(const d41f_ep_geometry *config, d41f_ep_layout *out);

/* Row address arithmetic. D41F_EP_HD so the host loop and the kernel evaluate
 * the identical expression. */
D41F_EP_HD int64_t d41f_ep_row_ptr(int64_t peer_base, const d41f_ep_layout *layout, int32_t row) {
    return peer_base + layout->data_offset + (int64_t)row * layout->row_stride;
}

D41F_EP_HD int64_t d41f_ep_meta_ptr(int64_t peer_base, const d41f_ep_layout *layout, int32_t row) {
    return peer_base + layout->meta_offset + (int64_t)row * layout->meta_stride;
}

/* Absolute row of local expert `local_expert`'s first row, from the segment's
 * offsets array (device or host memory). */
D41F_EP_HD int32_t d41f_ep_expert_offset(const int32_t *offsets, int32_t local_expert) {
    return offsets[local_expert];
}

/* Combine partial slot: partials[token][dst_rank][h] inside the SOURCE rank's
 * segment. */
D41F_EP_HD int64_t d41f_ep_combine_ptr(int64_t src_base, const d41f_ep_layout *layout,
                                       int32_t token, int32_t dst_rank) {
    return src_base + layout->combine_offset +
           ((int64_t)token * layout->num_ranks + (int64_t)dst_rank) * layout->row_stride;
}

D41F_EP_HD int64_t d41f_ep_combine_flag_ptr(int64_t src_base, const d41f_ep_layout *layout,
                                            int32_t token, int32_t dst_rank) {
    return src_base + layout->combine_flags_offset +
           ((int64_t)token * layout->num_ranks + (int64_t)dst_rank) * (int64_t)sizeof(int32_t);
}

/* Metadata store: every field including the two reserved words, so the bytes of
 * a row's meta do not depend on which writer produced it. */
D41F_EP_HD void d41f_ep_meta_store(d41f_ep_row_meta *meta, const d41f_ep_layout *layout,
                                   int32_t src_rank, int32_t token, int32_t slot, int32_t expert,
                                   float weight) {
    meta->src_rank = src_rank;
    meta->token = token;
    meta->slot = slot;
    meta->expert = expert;
    meta->weight = weight;
    meta->src_token_global =
        src_rank * (int32_t)layout->max_tokens_per_rank + token;
    meta->reserved0 = 0;
    meta->reserved1 = 0;
}

/* The combine reduction's single element: the sum of this rank's row
 * contributions for (token, h) in expanded order, then the rank partials in
 * ascending rank order, then the bias. `flags` marks the ranks that actually
 * hold rows for this token; a rank that holds none contributes nothing (not
 * even +0.0, which would turn -0.0 into +0.0 and break a bitwise comparison).
 * D41F_EP_HD so the host body and the kernel evaluate the same expression. */
D41F_EP_HD float d41f_ep_reduce_element(const int64_t own_base, const d41f_ep_layout *layout,
                                        const int32_t *flags, const float *bias, int32_t token,
                                        int32_t hidden_index) {
    float acc = 0.0f;
    for (int32_t rank = 0; rank < (int32_t)layout->num_ranks; ++rank) {
        if (flags[token * (int32_t)layout->num_ranks + rank] == 0) {
            continue;
        }
        const float *partial = (const float *)(uintptr_t)d41f_ep_combine_ptr(
            own_base, layout, token, rank);
        acc = D41F_EP_ADD(acc, partial[hidden_index]);
    }
    if (bias != nullptr) {
        acc = D41F_EP_ADD(acc, bias[token * (int32_t)layout->hidden + hidden_index]);
    }
    return acc;
}

/* --- rendezvous protocol (d41f_ep_exchange.cpp) --------------------------- */

/* Create/verify the per-session directory. Rank 0 creates it and fails if it
 * already exists; every other rank waits for rank 0's owner record. On success
 * `session_dir` holds the path (at most `cap` bytes) and `session_hash` the
 * FNV-1a of the tag and geometry. */
int32_t d41f_ep_xch_session(const char *dir, const char *tag, const d41f_ep_geometry *geometry,
                           int32_t num_ranks, int32_t rank, int32_t timeout_ms,
                           char *session_dir, size_t cap, int64_t *session_hash);

/* Publish this rank's payload under `<session_dir>/<kind><rank>`. */
int32_t d41f_ep_xch_publish(const char *session_dir, const char *kind, int32_t rank,
                            int32_t num_ranks, const void *payload, int32_t bytes);

/* Wait for every rank's `<kind><r>` and copy the payloads into
 * `out[rank * bytes_per_rank]`. `bytes_per_rank` may be negative: then each
 * record's own payload length is used and the caller reads the length from the
 * rank's slot (used for the variable-size records? -- currently unused). */
int32_t d41f_ep_xch_collect(const char *session_dir, const char *kind, int32_t num_ranks,
                            void *out, int32_t bytes_per_rank, int32_t timeout_ms);

/* Barrier with a sequence number and a diagnostic phase. */
int32_t d41f_ep_xch_barrier(const char *session_dir, int32_t seq, const char *phase,
                            int32_t num_ranks, int32_t rank, int32_t timeout_ms);

/* FNV-1a helpers, shared so a hash is computed the same way everywhere. */
uint32_t d41f_ep_fnv32(const void *data, size_t bytes, uint32_t seed);
int64_t d41f_ep_fnv64(const void *data, size_t bytes, int64_t seed);

/* --- device rules of the cudaIpc handle (d41f_ep_ops.cpp) ---------------- */

/* The two device decisions the cudaIpc body makes about a peer handle. They are
 * defined in d41f_ep_ops.cpp, in every build, so a CPU test can execute them
 * with the numbers a device produces: the first device run of this transport
 * failed in the second rule, and a rule that only ever runs on a GPU node is
 * a rule that stays wrong between device runs.
 *
 * `d41f_ep_handle_device_check(recorded, allocation)` is the build-time rule:
 * the device a published handle names must be the device the segment was
 * allocated on. `recorded` is cudaGetDevice() at the point the handle is built,
 * `allocation` is what cudaPointerGetAttributes reports for the segment pointer.
 * A defaulted field, a cudaSetDevice that did not take, or a context switch
 * between the allocation and the handle build all surface here, naming both
 * numbers, instead of in a peer that then enables peer access to a device that
 * does not own the memory.
 *
 * `d41f_ep_mapping_device_check(attributed, peer, current)` is the open-time
 * rule. cudaPointerGetAttributes does not report the exporting device for a
 * pointer returned by cudaIpcOpenMemHandle: the handle is opened by the current
 * context, which maps the peer's memory into THIS process's device address
 * space, and the pointer attribute is the context that mapped it. So
 * `attributed` is the importing device (`current`) for a peer mapping, while
 * `peer` is the exporter's device from the handle. Both ends are explained;
 * a third device is not, and is refused with all three numbers.
 *
 * Both return D41F_OK or D41F_ERR_BACKEND with the device numbers in the
 * message. C linkage: ds41f-shim's tests call them without a device. */
#if defined(__cplusplus)
extern "C" {
#endif
int32_t d41f_ep_handle_device_check(int32_t recorded, int32_t allocation);
int32_t d41f_ep_mapping_device_check(int32_t attributed, int32_t peer, int32_t current);
#if defined(__cplusplus)
} /* extern "C" */
#endif

/* --- shared orchestration (d41f_ep_ops.cpp) ------------------------------- */

/* `segment_bytes` is 0 for "the size the dispatch layout implies"; any other
 * value must be at least that size and is the segment's actual byte count. */
int32_t d41f_ep_int_peer_create(const d41f_ep_backend *backend, const d41f_ep_peer_config *config,
                                int64_t segment_bytes, d41f_ep_peer_set *out);
int32_t d41f_ep_int_peer_destroy(const d41f_ep_backend *backend, d41f_ep_peer_set *set);
int32_t d41f_ep_int_barrier(const d41f_ep_backend *backend, d41f_ep_peer_set *set,
                            const char *phase);
int32_t d41f_ep_int_selftest(const d41f_ep_backend *backend, d41f_ep_peer_set *set, int32_t rounds);
int32_t d41f_ep_int_dispatch(const d41f_ep_backend *backend, d41f_ep_dispatch_args *args,
                             void *stream);
int32_t d41f_ep_int_combine(const d41f_ep_backend *backend, d41f_ep_combine_args *args,
                            void *stream);

/* Plan arithmetic shared by the entry and the transport. `local_rank` selects
 * which rank's receive region is computed. `counts` is [src][dst][le]; the
 * outputs are [src][le]. Returns D41F_OK or D41F_ERR_SHAPE. */
int32_t d41f_ep_int_plan(const d41f_ep_geometry *geometry, int32_t local_rank,
                         const int32_t *counts, int32_t *recv_counts, int32_t *block_base,
                         int32_t *total_rows);

/* The backend the build linked, or nullptr when this build has no transport
 * (a device build without csrc/cuda/d41f_ep_cuda.cu). Defined by the host body
 * or by the .cu, never both: build.rs decides. */
const d41f_ep_backend *d41f_ep_host_backend(void);
#ifdef D41F_EP_DEVICE
const d41f_ep_backend *d41f_ep_cuda_backend(void);
#endif

#endif /* D41F_EP_INTERNAL_H */
