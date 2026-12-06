/* d41f_abi_ep.h - expert-parallel transport and the dispatch/combine skeleton.
 *
 * The device EP transport of the 8-GPU port, as re-shaped by an early feasibility check's outcome (2026-10-23, "B'"): DeepEP's device kernels are not
 * adoptable (impls/dispatch.cuh needs the *host* Buffer class, which the wheel
 * does not ship) and NVSHMEM has no headers on the node, so the transport is
 * cudaIpc/P2P over a symmetric buffer, one segment per rank, addressed by the
 * eight device pointers the port's mega-MoE ABI already calls
 * `sym_buffer_ptrs`.
 *
 * This group exists for one reason: today `sym_buffer_ptrs` carries a single
 * pointer (layer0.rs:4248, d41f_lib.rs:7890), which is correct only for
 * num_ranks == 1. A wrong element of that array is not an addressing fault --
 * the kernel would read or write the wrong rank's range and the symptom would
 * be a numerics difference. So the array is built here, and the transport is
 * made checkable without a GPU:
 *
 *   d41f_ep_peer_create      allocate this rank's segment, publish its handle,
 *                            wait for every peer, open all of them, and return
 *                            the pointer array (`ptrs[0..num_ranks)`), with
 *                            ptrs[rank] == this rank's own base.
 *   d41f_ep_peer_selftest    write a rank- and round-specific pattern into this
 *                            rank's segment, barrier, read every peer's pattern
 *                            through the pointer array, assert 8 distinct and
 *                            correct segments. No compute, no arithmetic.
 *   d41f_ep_dispatch         the forward layout: every valid (token, slot) row
 *                            is written into the owning rank's segment at the
 *                            address the receive layout assigns it.
 *   d41f_ep_combine          the reverse: each rank's supplied expert rows are
 *                            reduced per (token, rank) and written back to the
 *                            source rank, then summed there in rank order.
 *
 * # What "the same semantics as the host reference" means, exactly
 *
 * The pure-Rust reference is ds41f-ops::ep_dispatch. The contract
 * below is transcribed from it, because a dispatch that agrees only in the
 * *set* of rows but not in their *order* is silently different: DeepGEMM's
 * contiguous grouped layout consumes rows positionally.
 *
 *   * Expert e lives on rank e / experts_per_rank (contiguous blocks).
 *   * topk_idx[t][k] < 0 (DeepEP: -1) means "this slot selects no expert"; it
 *     produces no row anywhere.
 *   * A token produces one expanded row per selected local expert. A second
 *     selected expert on the same rank is a second row, not a second token.
 *   * A rank's expanded rows are ordered by (local expert ascending), then by
 *     src_token_global = src_rank * max_tokens_per_rank + src_local ascending,
 *     then by slot ascending.
 *   * The first row of local expert i is at align_up(end of expert i-1,
 *     expert_alignment); `expert_alignment` = 128 is what
 *     deep_gemm.get_mk_alignment_for_contiguous_layout() returns and what the
 *     stage-2.1 reference defaults to. There is no trailing padding after the
 *     last expert.
 *   * The dispatched row data is f32 here (the reference's arithmetic domain).
 *     A rank's row `r` starts at `ptrs[rank] + layout.data_offset + r *
 *     layout.row_stride`. That expression is the interface: it is exactly
 *     ds41f-ops's RecvRegion { base_offset: data_offset, hidden, elem_bytes: 4 }
 *     .row_addr(ptrs, rank, r).
 *   * Combine does NOT apply the router weight: the expert stage does that
 *     before combine (DeepEP README: "the expert computation applies these
 *     router weights before combine"). It sums, for each token, that token's
 *     rows ON ONE RANK in expanded order into a rank partial, then adds the
 *     rank partials in ascending rank order, then adds the optional bias (the
 *     shared expert's output) once, then a zero accumulator. This is the
 *     stage-2.1 reference's documented order; matching it is what makes a
 *     bitwise comparison possible for topk > 1.
 *
 * The launcher is deliberately slow: the cross-rank offsets are computed on
 * the host and the rows are copied by a scalar kernel. Stage 3 replaces the
 * copy with a device-side all-to-all; the *layout* and the pointer array are
 * what this group establishes.
 *
 * # Two modes, one definition of every entry
 *
 * The transport has a device body (cudaIpc, compiled only when
 * csrc/cuda/d41f_ep_cuda.cu is present) and a host body (file-mapped
 * segments, used by the mock build so the whole pipeline can run as eight
 * threads on the CPU). Exactly one body exists per build:
 *
 *   D41F_EP_DEVICE          the .cu is compiled; d41f_ep_peer_mode() == 2 and
 *                           the transport is cudaIpc. A device build without
 *                           the .cu (DS41F_WITH_CUDA_OPS or DS41F_WITH_VENDOR
 *                           set) refuses every entry with D41F_ERR_BACKEND and
 *                           reports mode 0; it must never fall back to the host
 *                           body, which would write host addresses from a
 *                           kernel or device addresses from the CPU.
 *   neither                 the mock build; mode 1, file-mapped segments.
 *
 * `d41f_ep_peer_mode()` is what a test asserts, so a build cannot silently
 * contain the wrong body (the Engram gate's e5_engram_gate SIGSEGV is the
 * precedent: a host oracle was linked into a device build).
 */
#ifndef D41F_ABI_EP_H
#define D41F_ABI_EP_H

#include <stddef.h>
#include <stdint.h>

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Hard ceiling. The node is one 8-GPU NVLink island (an early feasibility check: every pair
 * NV18), and the port's mega-MoE ABI fills an eight-element array, so eight is
 * the contract rather than an implementation limit. A larger world is a
 * different design, not a config value. */
#define D41F_EP_MAX_RANKS 8

/* Bytes of one row's metadata in the receiving segment. */
#define D41F_EP_META_BYTES 32

/* d41f_ep_peer_mode() results. */
#define D41F_EP_MODE_NONE 0    /* device build with no compiled transport: refuse */
#define D41F_EP_MODE_HOST 1    /* file-mapped host segments (mock build) */
#define D41F_EP_MODE_CUDA_IPC 2 /* cudaIpc/P2P over cudaMalloc segments */

/* Session geometry. Every rank must pass byte-identical values; the create
 * path compares them through the rendezvous record and refuses a mismatch by
 * naming the field.
 *
 * `row_capacity` is the number of expanded rows ONE rank's segment can hold,
 * including alignment padding. 0 means the default
 *   num_ranks*max_tokens_per_rank + (num_local_experts-1)*(expert_alignment-1)
 * which is the worst case for a routing table that selects each expert at most
 * once per token (the gate's output). A smaller value is legal and turns an
 * oversized load into a named D41F_ERR_SHAPE at dispatch instead of a write
 * past the segment.
 *
 * `max_tokens_per_rank` is DeepEP's num_max_tokens_per_rank: it is both this
 * rank's token ceiling and the stride of src_token_global, so ranks with fewer
 * tokens leave a hole in the token index space -- that hole is part of the
 * row ordering contract, not slack. */
typedef struct d41f_ep_geometry {
    int32_t num_ranks;            /* 1..D41F_EP_MAX_RANKS */
    int32_t num_experts;          /* divisible by num_ranks */
    int32_t num_topk;             /* 1..num_experts; slots per token */
    int32_t hidden;               /* f32 elements per row; > 0 */
    int32_t max_tokens_per_rank;  /* > 0 */
    int32_t expert_alignment;     /* > 0; 128 for DeepGEMM's contiguous layout */
    int32_t row_capacity;         /* 0 => default (see above) */
    int32_t reserved;             /* must be 0 */
} d41f_ep_geometry;

/* Rendezvous parameters. The exchange is a directory of small files plus
 * atomic renames: on a single node that is the least code that is still
 * multi-process, it needs no daemon, no port and no Python, and every failure
 * leaves the files behind for inspection.
 *
 * `rendezvous_dir` must exist (the shim creates the session subdirectory
 * inside it) and must be writable by every rank. `session_tag` names the
 * session and must be FRESH per run: stale files from an earlier session are
 * not detected by content, so the create path refuses a session directory that
 * already exists (rank 0 creates it with mkdir and fails loudly, which is the
 * only failure mode that can be seen before any data moves). Allowed
 * characters: [A-Za-z0-9._-], length 1..64.
 *
 * `device` selects the local CUDA device in a device build (< 0: keep the
 * caller's current device). In the mock build it is ignored: a host build has
 * no device to select, and pretending otherwise is how a host body ends up
 * looking like a device one.
 *
 * `timeout_ms` bounds every wait. 0 means 60000. A timeout names the ranks
 * that did not arrive, because "the job hung" is otherwise the whole report. */
typedef struct d41f_ep_peer_config {
    const char *rendezvous_dir;
    const char *session_tag;
    d41f_ep_geometry geometry;
    int32_t rank;        /* 0..num_ranks-1 */
    int32_t device;      /* device build: >= 0 selects, < 0 keeps; mock: ignored */
    int32_t timeout_ms;  /* 0 => 60000 */
    int32_t reserved;    /* must be 0 */
} d41f_ep_peer_config;

/* The transport handle. `ptrs` is the whole point: it is the array the port's
 * mega_moe ABI calls sym_buffer_ptrs, filled for every rank. ptrs[rank] is the
 * local base, not a second mapping of it, and is also available as `base`.
 *
 * Ownership: the segment is allocated by create and released only by destroy.
 * The caller owns the handle struct (it may live on the stack) and must not
 * free `base` by any other route. A zeroed handle is the only value destroy
 * accepts as a no-op.
 *
 * `mode` is the body that built it (D41F_EP_MODE_HOST / _CUDA_IPC); `is_open`
 * is 1 between create and destroy. */
typedef struct d41f_ep_peer_set {
    int64_t ptrs[D41F_EP_MAX_RANKS];
    int64_t base;
    int64_t segment_bytes;
    /* Opaque to the caller: indexes the transport's own session table (the
     * rendezvous directory, tag, timeout and barrier sequence). Zero after
     * create fails or destroy succeeds, so a stale handle is refused instead of
     * being used with another session's state. */
    int64_t session_cookie;
    d41f_ep_geometry geometry;
    int32_t num_ranks;
    int32_t rank;
    int32_t mode;
    int32_t is_open;
} d41f_ep_peer_set;

/* Byte layout of ONE rank's segment. Pure host arithmetic: no CUDA, no
 * allocation, and it is the same function the device path and the host path
 * use, so the two cannot disagree about an address.
 *
 * Regions, in order: header (80 bytes, see the internal header), counts
 * [num_local_experts] i32, expert row offsets [num_local_experts] i32,
 * plan_dst [max_tokens_per_rank*num_topk] i32, plan_row [same] i32,
 * row metadata [capacity_rows] of D41F_EP_META_BYTES, row data
 * [capacity_rows*hidden] f32, combine partials
 * [max_tokens_per_rank][num_ranks][hidden] f32, combine flags
 * [max_tokens_per_rank][num_ranks] i32. Every region is 64- or 256-byte
 * aligned and the offsets are published here rather than recomputed by a
 * caller: an off-by-one region overlap reads as a numerics difference.
 *
 * `row_stride` is hidden*sizeof(f32); the address of expanded row r on rank d
 * is ptrs[d] + data_offset + r*row_stride. `combine_row_stride` is
 * num_ranks*hidden*sizeof(f32). */
typedef struct d41f_ep_layout {
    int64_t segment_bytes;
    int64_t header_offset;
    int64_t counts_offset;
    int64_t offsets_offset;
    int64_t plan_dst_offset;
    int64_t plan_row_offset;
    int64_t meta_offset;
    int64_t data_offset;
    int64_t combine_offset;
    int64_t combine_flags_offset;
    int64_t meta_stride;
    int64_t row_stride;
    int64_t combine_row_stride;
    int64_t capacity_rows;
    int64_t max_tokens_per_rank;
    int64_t num_local_experts;
    int64_t hidden;
    int64_t num_ranks;
    int64_t reserved;
} d41f_ep_layout;

/* Fill `out` with the layout `config` implies. Returns D41F_OK,
 * D41F_ERR_INVALID (null pointer, reserved nonzero), D41F_ERR_SHAPE (a
 * geometry the layout cannot express: num_experts not divisible by num_ranks,
 * a non-positive extent, num_ranks > 8, hidden*4 not a multiple of 4, sizes
 * that overflow int64) or D41F_ERR_UNSUPPORTED (expert_alignment outside
 * 1..4096). On failure `out` is untouched. */
int32_t d41f_ep_segment_layout(const d41f_ep_geometry *config, d41f_ep_layout *out);

/* Which transport body this build linked: D41F_EP_MODE_NONE, _HOST or
 * _CUDA_IPC. A test asserts it against the build configuration; see the mode
 * table in the file header. */
int32_t d41f_ep_peer_mode(void);

/* Allocate this rank's segment, publish its handle, wait for all peers, open
 * every peer segment, verify the pointer array, and barrier. On return every
 * rank can read and write every segment in `ptrs`, and its own segment is
 * writable directly.
 *
 * Returns D41F_OK, D41F_ERR_INVALID (null/malformed config, rank out of range,
 * a rendezvous record that disagrees with this rank's geometry, a pointer
 * array that is not distinct, ptrs[rank] != base), D41F_ERR_BACKEND (a device
 * build whose transport is not compiled refuses here -- mode 0, the message
 * names the missing translation unit -- or a CUDA/filesystem failure, named
 * with the call and the device/file) or D41F_ERR_SHAPE (a geometry the segment
 * layout rejects).
 *
 * Failure handling: every failure before the pointer array is verified zeroes
 * `out`, closes what it opened and frees the segment. A failure of the final
 * barrier leaves the handle OPEN and allocated, because freeing a segment a
 * peer may already have mapped would fault in that peer's process; the caller
 * should destroy the handle (destroy takes the barrier again). */
int32_t d41f_ep_peer_create(const d41f_ep_peer_config *config, d41f_ep_peer_set *out);

/* The same allocation and exchange, with a caller-chosen segment size.
 *
 * Why it exists: the fused MoE takes its dispatch rows, activation staging and
 * combine partials out of one per-rank symmetric buffer whose byte count is
 * `d41f_sym_buffer_size`'s, not this transport's dispatch layout. The eight
 * pointers it must be given are exactly the array `peer_create` builds, so the
 * only missing piece was a segment whose size is the caller's rather than the
 * layout's. This entry is that piece and nothing else: the rendezvous, the
 * handle exchange, the pointer-array checks, the barrier and `peer_destroy` are
 * the ones the transport already runs.
 *
 * `segment_bytes` must be positive and at least the geometry's
 * `d41f_ep_layout.segment_bytes`: the dispatch regions are still laid out at
 * their published offsets, and a smaller segment would let a later dispatch
 * write past it. A larger one appends a tail the transport never touches; the
 * MoE's symmetric buffer is placed in that tail by its caller. The segment
 * header records the actual size, so a peer created with another size is a
 * named mismatch rather than a plausible pointer.
 *
 * Returns the same codes as `d41f_ep_peer_create`, plus D41F_ERR_SHAPE for a
 * size below the layout's. */
int32_t d41f_ep_peer_create_sized(const d41f_ep_peer_config *config, int64_t segment_bytes,
                                  d41f_ep_peer_set *out);

/* Barrier, close every peer mapping, free this rank's segment, zero the
 * handle. A zeroed handle is a no-op success. The session directory is left in
 * place for inspection; the caller owns it. */
int32_t d41f_ep_peer_destroy(d41f_ep_peer_set *set);

/* Rendezvous barrier. `phase` is a diagnostic label: the records carry it, and
 * a peer that arrives with a different phase at the same sequence number is a
 * named error rather than a hang. Every rank must call the same entries in the
 * same order (SPMD); the set's internal sequence number is what matches them,
 * so a repeated barrier cannot be satisfied by the previous round's files.
 *
 * Returns D41F_OK, D41F_ERR_INVALID (null set, empty/oversized phase, a
 * sequence mismatch) or D41F_ERR_BACKEND (timeout, with the arrived and
 * missing ranks in the message). */
int32_t d41f_ep_peer_barrier(d41f_ep_peer_set *set, const char *phase);

/* Transport self-test, no compute: for each of `rounds` rounds, fill this
 * rank's WHOLE segment with a pattern of (rank, round, word index), barrier,
 * read every rank's segment through `ptrs` and compare it with that rank's
 * pattern, then barrier again so no rank starts the next fill while a peer is
 * still reading.
 *
 * This is the proof the task asks for and it is deliberately hostile to the
 * two failures that matter: an array whose entries all alias one segment
 * (today's single-pointer shape) fails because each peer's pattern is
 * rank-specific, and a permuted array fails because reading "rank 3" then
 * returns rank 5's pattern. Distinctness, ptrs[rank] == base and every ptr
 * being non-null are also asserted on the host before the first fill.
 *
 * It writes over the segment, so any dispatched content is invalidated. Run it
 * before a dispatch, or accept that the next dispatch rewrites the header.
 *
 * Returns D41F_OK, D41F_ERR_INVALID (null/closed set, rounds <= 0, a pointer
 * array check) or D41F_ERR_BACKEND (a pattern mismatch, with rank, byte offset,
 * expected and actual in the message; or a timeout). */
int32_t d41f_ep_peer_selftest(d41f_ep_peer_set *set, int32_t rounds);

/* One dispatch call. `x` is this rank's tokens [num_tokens, hidden] f32
 * contiguous; `topk_idx` is [num_tokens, num_topk] i64 with GLOBAL expert ids
 * and -1 for a masked slot; `topk_weights` is [num_tokens, num_topk] f32 and is
 * copied into the row metadata (the expert stage, not this entry, applies it).
 *
 * Before any row moves, the entry publishes this rank's routing table and
 * waits for every peer's, then computes the whole receive layout locally from
 * the global routing. That is a device-side all-to-all in a production
 * implementation; here it is a file exchange, and it is why the layout cannot
 * differ between the sender and the receiver: both derive it from the same
 * global table.
 *
 * On D41F_OK every rank's segment holds its expanded rows (valid rows only;
 * alignment padding is not written, matching DeepEP's default do_zero_padding
 * = False) and a header describing counts and expert offsets. The call ends
 * with a barrier, so when it returns on any rank every other rank's rows are
 * in place and the expert stage may run.
 *
 * Returns D41F_OK, D41F_ERR_INVALID (null/malformed arguments, a descriptor
 * that is not f32/i64 or not contiguous, a geometry that disagrees with the
 * peer set, a routing table with an expert id outside -1..num_experts-1 or a
 * peer whose num_topk differs), D41F_ERR_SHAPE (num_tokens above
 * max_tokens_per_rank, or a load above row_capacity -- the message names the
 * expert, the count and the capacity) or D41F_ERR_BACKEND. A rejection writes
 * nothing into any segment and does not advance the barrier sequence. */
typedef struct d41f_ep_dispatch_args {
    d41f_ep_peer_set *peers;
    const d41f_tensor *x;
    const d41f_tensor *topk_idx;
    const d41f_tensor *topk_weights;
    int32_t num_tokens;      /* this rank's token count, 1..max_tokens_per_rank */
    int32_t reserved;        /* must be 0; also pads the pointer below to 8 */
    /* Optional host out-parameter: the number of expanded rows (valid plus
     * alignment padding) this rank received, i.e. the row count of the expert
     * stage's input. Not written on failure. */
    int32_t *num_expanded_rows;
} d41f_ep_dispatch_args;

/* The reverse. `expert_out` holds this rank's expanded rows [rows, hidden] f32
 * in the same order dispatch produced them, already multiplied by the router
 * weight; NULL means "the dispatched rows are the expert output", which is how
 * the identity check runs a round trip without an expert stage. `bias` is the
 * optional shared-expert output [num_tokens, hidden] f32 added once per token
 * after the rank partials; `y` is [num_tokens, hidden] f32.
 *
 * The reduction order is the stage-2.1 reference's: rows of one token on one
 * rank in expanded order -> one partial; partials in ascending rank order; then
 * bias. The arithmetic is one multiply-free add per contribution -- there is
 * no multiply here at all, so an FMA contraction cannot change the result.
 *
 * Returns D41F_OK, D41F_ERR_INVALID (null/malformed arguments, a segment
 * header that does not belong to this peer set's session/geometry, an
 * expert_out with fewer rows than the dispatch produced), D41F_ERR_SHAPE or
 * D41F_ERR_BACKEND. */
typedef struct d41f_ep_combine_args {
    d41f_ep_peer_set *peers;
    const d41f_tensor *expert_out; /* nullable */
    const d41f_tensor *bias;       /* nullable */
    d41f_tensor *y;
    int32_t num_tokens;            /* this rank's token count; must equal dispatch's */
    int32_t reserved;              /* must be 0 */
} d41f_ep_combine_args;

/* See the file header for the semantics; this is the entry. */
int32_t d41f_ep_dispatch(const d41f_ep_dispatch_args *args, void *stream);
int32_t d41f_ep_combine(const d41f_ep_combine_args *args, void *stream);

/* Host-only planning step, exposed because it is the address contract and it
 * must be testable without a transport or a device.
 *
 * `counts` is the global send-count matrix [num_ranks][num_ranks]
 * [num_local_experts] i32, indexed [src][dst][local_expert]: how many rows
 * `src` sends to `dst`'s local expert. For `dst = local_rank` this entry
 * returns, in the reference's units:
 *   recv_counts[src][le]      rows src contributes to that expert
 *   block_base[src][le]       the ABSOLUTE row index where src's block starts
 *                             (after alignment padding of earlier experts)
 *   total_rows                num_expanded_tokens, including padding between
 *                             experts and none after the last one
 * All three outputs are [num_ranks][num_local_experts] except total_rows.
 * The sender's destination row for its n-th row of (dst, le) is
 * block_base_of_dst[me][le] + n; the plane is identical on every rank, which
 * is what makes the sender and the receiver agree without a second exchange.
 *
 * Returns D41F_OK, D41F_ERR_INVALID (null pointers, local_rank out of range) or
 * D41F_ERR_SHAPE (a negative count, or total_rows above row_capacity: the
 * message names the local expert, the total and the capacity). */
int32_t d41f_ep_plan_compute(const d41f_ep_geometry *geometry, int32_t local_rank,
                             const int32_t *counts, int32_t *recv_counts,
                             int32_t *block_base, int32_t *total_rows);

#ifdef __cplusplus
}
#endif

#endif /* D41F_ABI_EP_H */
