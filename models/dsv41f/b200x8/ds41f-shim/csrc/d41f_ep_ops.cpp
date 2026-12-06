/* d41f_ep_ops.cpp - entries, pure layout arithmetic, and the shared
 * orchestration of the expert-parallel transport.
 *
 * Three layers live here, and keeping them in one file is deliberate:
 *
 *  1. PURE ARITHMETIC (every build): the segment layout and the receive plan.
 *     Both are host functions with no allocation, no device and no I/O, so the
 *     address contract can be tested exhaustively on the CPU.
 *  2. ORCHESTRATION (every build): create/destroy/barrier/selftest and the
 *     dispatch/combine sequences -- validation, the routing exchange, the plan,
 *     the barriers, the calls into a backend. This code never touches a row and
 *     never knows whether the segment is host or device memory; it only asks a
 *     backend to move bytes.
 *  3. ENTRY BODIES (one per build): the host body below, the cudaIpc body in
 *     csrc/cuda/d41f_ep_cuda.cu, or a named refusal. Exactly one exists per
 *     build; see the mode table in d41f_abi_ep.h.
 *
 * Why the receive plan is computed on the host from the whole routing table
 * -------------------------------------------------------------------------
 * The receiver's expert offsets depend on counts it does not own, and the
 * sender's destination row depends on the receiver's alignment padding. A
 * second exchange round publishing the offsets would work, but then the offsets
 * would be a transmitted fact that can disagree with the receiver's own view.
 * Instead every rank exchanges its routing table and derives the SAME global
 * count matrix, so the sender's `row = block_base + ordinal` and the receiver's
 * `row = expert_offset + slot` are two names for one number.
 */
#include "d41f_abi.h"
#include "d41f_abi_ep.h"
#include "d41f_ep_internal.h"
#include "d41f_internal.h"

#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

constexpr int32_t kDefaultTimeoutMs = 60000;
constexpr int32_t kMaxRendezvousPath = 512;
constexpr int32_t kMaxSessionTag = 64;
constexpr int32_t kMaxSessions = 64;
constexpr int32_t kMaxSelftestRounds = 1024;
constexpr int64_t kRegionAlign = 256;
constexpr int64_t kSmallAlign = 64;

int32_t fail(int32_t code, const char *format, ...) {
    char message[256];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

int64_t align_up(int64_t value, int64_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

bool mul_overflow(int64_t a, int64_t b) {
    if (a < 0 || b < 0) {
        return true;
    }
    if (a == 0 || b == 0) {
        return false;
    }
    return a > (int64_t)0x7FFFFFFFFFFFFFFFLL / b;
}

/* --- session table ------------------------------------------------------- *
 *
 * The ABI handle is POD and the caller may keep it on the stack, so the
 * rendezvous state (directory, tag, hash, timeout, barrier sequence) lives
 * here, keyed by an opaque cookie in the handle. A linear array plus a mutex is
 * enough: one process holds at most `num_ranks` handles (the mock test holds
 * exactly eight) and the critical sections are a few field copies. */
struct SessionState {
    int64_t cookie;
    char dir[kMaxRendezvousPath];
    char tag[kMaxSessionTag];
    int64_t hash;
    int32_t num_ranks;
    int32_t rank;
    int32_t timeout_ms;
    int32_t barrier_seq;
    /* The routing exchange is per dispatch, and the previous record is still on
     * disk when the next dispatch starts. A fixed file name would let a fast
     * rank's round N+1 collect be satisfied by round N's files, which is a
     * silent mix of two routing tables. The sequence makes each round's record
     * a different file; the barriers guarantee the ranks advance together. */
    int32_t routing_seq;
    bool in_use;
};

SessionState g_sessions[kMaxSessions];
std::mutex g_sessions_mutex;
int64_t g_next_cookie = 1;

int64_t register_session(const char *dir, const char *tag, int64_t hash, int32_t num_ranks,
                         int32_t rank, int32_t timeout_ms) {
    std::lock_guard<std::mutex> guard(g_sessions_mutex);
    for (int32_t i = 0; i < kMaxSessions; ++i) {
        if (g_sessions[i].in_use) {
            continue;
        }
        SessionState &state = g_sessions[i];
        std::memset(&state, 0, sizeof(state));
        std::snprintf(state.dir, sizeof(state.dir), "%s", dir);
        std::snprintf(state.tag, sizeof(state.tag), "%s", tag);
        state.cookie = g_next_cookie++;
        state.hash = hash;
        state.num_ranks = num_ranks;
        state.rank = rank;
        state.timeout_ms = timeout_ms;
        state.barrier_seq = 0;
        state.routing_seq = 0;
        state.in_use = true;
        return state.cookie;
    }
    return 0;
}

bool load_session(int64_t cookie, SessionState *out) {
    if (cookie == 0 || out == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> guard(g_sessions_mutex);
    for (int32_t i = 0; i < kMaxSessions; ++i) {
        if (g_sessions[i].in_use && g_sessions[i].cookie == cookie) {
            *out = g_sessions[i];
            return true;
        }
    }
    return false;
}

bool next_barrier_seq(int64_t cookie, int32_t *seq) {
    if (cookie == 0 || seq == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> guard(g_sessions_mutex);
    for (int32_t i = 0; i < kMaxSessions; ++i) {
        if (g_sessions[i].in_use && g_sessions[i].cookie == cookie) {
            *seq = g_sessions[i].barrier_seq++;
            return true;
        }
    }
    return false;
}

bool next_routing_seq(int64_t cookie, int32_t *seq) {
    if (cookie == 0 || seq == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> guard(g_sessions_mutex);
    for (int32_t i = 0; i < kMaxSessions; ++i) {
        if (g_sessions[i].in_use && g_sessions[i].cookie == cookie) {
            *seq = g_sessions[i].routing_seq++;
            return true;
        }
    }
    return false;
}

void unregister_session(int64_t cookie) {
    std::lock_guard<std::mutex> guard(g_sessions_mutex);
    for (int32_t i = 0; i < kMaxSessions; ++i) {
        if (g_sessions[i].in_use && g_sessions[i].cookie == cookie) {
            g_sessions[i].in_use = false;
            g_sessions[i].cookie = 0;
            return;
        }
    }
}

/* --- tensor validation --------------------------------------------------- */

bool require_2d(const d41f_tensor *tensor, const char *role, int32_t dtype, int64_t rows,
                int64_t columns) {
    if (tensor == nullptr) {
        fail(D41F_ERR_INVALID, "%s: descriptor is null", role);
        return false;
    }
    if (tensor->data == nullptr) {
        fail(D41F_ERR_INVALID, "%s: data is null", role);
        return false;
    }
    if (tensor->ndim != 2) {
        fail(D41F_ERR_SHAPE, "%s: expected 2-D, got ndim %d", role, (int)tensor->ndim);
        return false;
    }
    if (tensor->shape[0] != rows || tensor->shape[1] != columns) {
        fail(D41F_ERR_SHAPE, "%s: [%lld, %lld] disagrees with the expected [%lld, %lld]", role,
             (long long)tensor->shape[0], (long long)tensor->shape[1], (long long)rows,
             (long long)columns);
        return false;
    }
    if (tensor->stride[0] != columns || tensor->stride[1] != 1) {
        fail(D41F_ERR_SHAPE, "%s: stride [%lld, %lld] is not contiguous for [%lld, %lld]", role,
             (long long)tensor->stride[0], (long long)tensor->stride[1], (long long)rows,
             (long long)columns);
        return false;
    }
    if (tensor->dtype != dtype) {
        fail(D41F_ERR_UNSUPPORTED, "%s: dtype %d is not %d", role, (int)tensor->dtype, (int)dtype);
        return false;
    }
    return true;
}

bool require_2d_at_least(const d41f_tensor *tensor, const char *role, int32_t dtype, int64_t rows,
                         int64_t columns) {
    if (tensor == nullptr) {
        fail(D41F_ERR_INVALID, "%s: descriptor is null", role);
        return false;
    }
    if (!require_2d(tensor, role, dtype, tensor->shape[0], columns)) {
        return false;
    }
    if (tensor->shape[0] < rows) {
        fail(D41F_ERR_SHAPE, "%s: has %lld rows, the last dispatch produced %lld", role,
             (long long)tensor->shape[0], (long long)rows);
        return false;
    }
    return true;
}

/* --- shared validation --------------------------------------------------- */

int32_t validate_set(const d41f_ep_peer_set *set, const d41f_ep_backend *backend) {
    if (set == nullptr) {
        return fail(D41F_ERR_INVALID, "peer set is null");
    }
    if (set->is_open != 1 || set->base == 0) {
        return fail(D41F_ERR_INVALID,
                    "peer set is not open (is_open %d, base %lld); call d41f_ep_peer_create first",
                    (int)set->is_open, (long long)set->base);
    }
    if (set->mode != backend->mode) {
        return fail(D41F_ERR_INVALID,
                    "peer set was created by the mode-%d transport, this build's transport is "
                    "mode %d",
                    (int)set->mode, (int)backend->mode);
    }
    d41f_ep_layout layout;
    const int32_t status = d41f_ep_layout_compute(&set->geometry, &layout);
    if (status != D41F_OK) {
        return status;
    }
    if (set->segment_bytes < layout.segment_bytes) {
        /* A sized segment may be larger than the dispatch layout (the fused
         * MoE's symmetric buffer is placed in the tail); it may never be
         * smaller, because every region offset below is relative to the base
         * and dispatch would write past the end. */
        return fail(D41F_ERR_INVALID,
                    "peer set segment is %lld bytes, the geometry implies at least %lld",
                    (long long)set->segment_bytes, (long long)layout.segment_bytes);
    }
    return D41F_OK;
}

int32_t verify_header(const d41f_ep_segment_header &header, const d41f_ep_peer_set *set,
                      int64_t session_hash, int32_t expected_rank) {
    if (header.magic != D41F_EP_HEADER_MAGIC) {
        return fail(D41F_ERR_INVALID,
                    "segment header magic is 0x%llx, not 0x%llx; the mapped range is not a "
                    "dispatch segment",
                    (unsigned long long)header.magic, (unsigned long long)D41F_EP_HEADER_MAGIC);
    }
    if (header.rank != expected_rank) {
        return fail(D41F_ERR_INVALID,
                    "segment header says rank %d but this is rank %d's segment; the pointer "
                    "array is permuted",
                    (int)header.rank, (int)expected_rank);
    }
    if (header.session_hash != session_hash) {
        return fail(D41F_ERR_INVALID,
                    "rank %d's segment was created by a different session (hash %lld, expected "
                    "%lld)",
                    (int)expected_rank, (long long)header.session_hash, (long long)session_hash);
    }
    if (header.segment_bytes != set->segment_bytes) {
        return fail(D41F_ERR_INVALID, "rank %d's segment is %lld bytes, this rank's is %lld",
                    (int)expected_rank, (long long)header.segment_bytes,
                    (long long)set->segment_bytes);
    }
    const d41f_ep_geometry &g = set->geometry;
    d41f_ep_layout layout;
    const int32_t layout_status = d41f_ep_layout_compute(&g, &layout);
    if (layout_status != D41F_OK) {
        return layout_status;
    }
    if (header.num_ranks != g.num_ranks || header.num_experts != g.num_experts ||
        header.num_topk != g.num_topk || header.hidden != g.hidden ||
        header.max_tokens_per_rank != g.max_tokens_per_rank ||
        header.expert_alignment != g.expert_alignment ||
        header.capacity_rows != (int32_t)layout.capacity_rows ||
        header.num_local_experts != (int32_t)layout.num_local_experts) {
        return fail(D41F_ERR_INVALID,
                    "rank %d's segment geometry disagrees with this rank's; the session was "
                    "created with a different d41f_ep_geometry",
                    (int)expected_rank);
    }
    return D41F_OK;
}

} // namespace

/* ========================================================================= *
 * Pure arithmetic
 * ========================================================================= */

int32_t d41f_ep_layout_compute(const d41f_ep_geometry *config, d41f_ep_layout *out) {
    if (config == nullptr) {
        return fail(D41F_ERR_INVALID, "segment layout: geometry is null");
    }
    if (config->reserved != 0) {
        return fail(D41F_ERR_INVALID, "segment layout: geometry.reserved is %d, must be 0",
                    (int)config->reserved);
    }
    if (config->num_ranks < 1 || config->num_ranks > D41F_EP_MAX_RANKS) {
        return fail(D41F_ERR_SHAPE, "segment layout: num_ranks %d is outside 1..%d",
                    (int)config->num_ranks, D41F_EP_MAX_RANKS);
    }
    if (config->num_experts <= 0 || config->num_experts % config->num_ranks != 0) {
        return fail(D41F_ERR_SHAPE,
                    "segment layout: num_experts %d is not a positive multiple of num_ranks %d",
                    (int)config->num_experts, (int)config->num_ranks);
    }
    if (config->num_topk < 1 || config->num_topk > config->num_experts) {
        return fail(D41F_ERR_SHAPE, "segment layout: num_topk %d is outside 1..%d",
                    (int)config->num_topk, (int)config->num_experts);
    }
    if (config->hidden <= 0) {
        return fail(D41F_ERR_SHAPE, "segment layout: hidden %d must be positive",
                    (int)config->hidden);
    }
    if (config->max_tokens_per_rank <= 0) {
        return fail(D41F_ERR_SHAPE, "segment layout: max_tokens_per_rank %d must be positive",
                    (int)config->max_tokens_per_rank);
    }
    if (config->expert_alignment < 1 || config->expert_alignment > 4096) {
        return fail(D41F_ERR_UNSUPPORTED,
                    "segment layout: expert_alignment %d is outside 1..4096",
                    (int)config->expert_alignment);
    }
    if (config->row_capacity < 0) {
        return fail(D41F_ERR_SHAPE, "segment layout: row_capacity %d is negative",
                    (int)config->row_capacity);
    }
    const int64_t local_experts = config->num_experts / config->num_ranks;
    const int64_t ranks = config->num_ranks;
    const int64_t tokens = config->max_tokens_per_rank;
    const int64_t topk = config->num_topk;
    const int64_t hidden = config->hidden;

    /* The default capacity is the worst case for a routing table that selects
     * an expert at most once per token: every rank's every token lands on the
     * same expert, plus the alignment padding before each of the other experts.
     * A table that selects one expert twice from one token needs more, and
     * dispatch says so by name instead of writing past the segment. */
    int64_t capacity = config->row_capacity;
    if (capacity == 0) {
        if (mul_overflow(ranks, tokens)) {
            return fail(D41F_ERR_SHAPE, "segment layout: num_ranks*max_tokens overflows");
        }
        capacity = ranks * tokens;
        if (local_experts > 1) {
            capacity += (local_experts - 1) * (int64_t)(config->expert_alignment - 1);
        }
    }
    if (capacity < 1) {
        return fail(D41F_ERR_SHAPE, "segment layout: row_capacity resolves to 0");
    }
    /* Row indices travel as int32: in the segment header, in the plan arrays
     * the kernel reads, and in the expert offsets. A capacity (or a token*topk
     * plan table) above that would be silently truncated at the first cast, so
     * it is refused here where the geometry is still a value. */
    if (capacity > 0x7FFFFFFFLL) {
        return fail(D41F_ERR_SHAPE,
                    "segment layout: row_capacity resolves to %lld, above the int32 row index "
                    "space",
                    (long long)capacity);
    }
    if (mul_overflow(tokens, topk) || tokens * topk > 0x7FFFFFFFLL) {
        return fail(D41F_ERR_SHAPE,
                    "segment layout: max_tokens_per_rank * num_topk overflows the int32 plan "
                    "table");
    }

    d41f_ep_layout layout;
    std::memset(&layout, 0, sizeof(layout));
    int64_t cursor = 0;
    auto take = [&](int64_t bytes, int64_t alignment) -> int64_t {
        cursor = align_up(cursor, alignment);
        const int64_t at = cursor;
        cursor += bytes;
        return at;
    };
    layout.header_offset = take((int64_t)sizeof(d41f_ep_segment_header), kSmallAlign);
    layout.counts_offset = take(local_experts * 4, kSmallAlign);
    layout.offsets_offset = take(local_experts * 4, kSmallAlign);
    layout.plan_dst_offset = take(tokens * topk * 4, kRegionAlign);
    layout.plan_row_offset = take(tokens * topk * 4, kRegionAlign);
    if (mul_overflow(capacity, D41F_EP_META_BYTES)) {
        return fail(D41F_ERR_SHAPE, "segment layout: meta region size overflows");
    }
    layout.meta_offset = take(capacity * D41F_EP_META_BYTES, kRegionAlign);
    if (mul_overflow(capacity, hidden * 4)) {
        return fail(D41F_ERR_SHAPE, "segment layout: data region size overflows");
    }
    layout.data_offset = take(capacity * hidden * 4, kRegionAlign);
    if (mul_overflow(tokens * ranks, hidden * 4)) {
        return fail(D41F_ERR_SHAPE, "segment layout: combine region size overflows");
    }
    layout.combine_offset = take(tokens * ranks * hidden * 4, kRegionAlign);
    layout.combine_flags_offset = take(tokens * ranks * 4, kSmallAlign);
    layout.segment_bytes = align_up(cursor, kRegionAlign);

    layout.meta_stride = D41F_EP_META_BYTES;
    layout.row_stride = hidden * 4;
    layout.combine_row_stride = ranks * hidden * 4;
    layout.capacity_rows = capacity;
    layout.max_tokens_per_rank = tokens;
    layout.num_local_experts = local_experts;
    layout.hidden = hidden;
    layout.num_ranks = ranks;
    if (out != nullptr) {
        *out = layout;
    }
    return D41F_OK;
}

int32_t d41f_ep_int_plan(const d41f_ep_geometry *geometry, int32_t local_rank,
                         const int32_t *counts, int32_t *recv_counts, int32_t *block_base,
                         int32_t *total_rows) {
    if (geometry == nullptr || counts == nullptr || total_rows == nullptr) {
        return fail(D41F_ERR_INVALID, "plan: null argument");
    }
    d41f_ep_layout layout;
    int32_t status = d41f_ep_layout_compute(geometry, &layout);
    if (status != D41F_OK) {
        return status;
    }
    if (local_rank < 0 || local_rank >= geometry->num_ranks) {
        return fail(D41F_ERR_INVALID, "plan: local_rank %d is outside 0..%d", (int32_t)local_rank,
                    (int32_t)geometry->num_ranks - 1);
    }
    const int32_t local = (int32_t)layout.num_local_experts;
    const int32_t ranks = geometry->num_ranks;
    /* First pass: validate and total, writing nothing. A rejected plan must
     * leave the caller's arrays as it found them; a partial offset table is the
     * kind of thing a later caller reads as a valid layout. */
    int64_t next = 0;
    for (int32_t expert = 0; expert < local; ++expert) {
        next = align_up(next, (int64_t)geometry->expert_alignment);
        for (int32_t src = 0; src < ranks; ++src) {
            const int32_t count = counts[((int32_t)src * ranks + local_rank) * local + expert];
            if (count < 0) {
                return fail(D41F_ERR_SHAPE,
                            "plan: send count %d for source rank %d to rank %d expert %d is "
                            "negative",
                            (int)count, (int32_t)src, (int32_t)local_rank, (int32_t)expert);
            }
            next += count;
        }
    }
    if (next > layout.capacity_rows) {
        return fail(D41F_ERR_SHAPE,
                    "plan: rank %d would receive %lld expanded rows, above row_capacity %lld "
                    "(raise d41f_ep_geometry.row_capacity or use a smaller expert_alignment)",
                    (int32_t)local_rank, (long long)next, (long long)layout.capacity_rows);
    }
    /* Second pass: fill. */
    next = 0;
    for (int32_t expert = 0; expert < local; ++expert) {
        next = align_up(next, (int64_t)geometry->expert_alignment);
        int64_t base = next;
        for (int32_t src = 0; src < ranks; ++src) {
            const int32_t count = counts[((int32_t)src * ranks + local_rank) * local + expert];
            if (recv_counts != nullptr) {
                recv_counts[src * local + expert] = count;
            }
            if (block_base != nullptr) {
                block_base[src * local + expert] = (int32_t)base;
            }
            base += count;
        }
        next = base;
    }
    *total_rows = (int32_t)next;
    return D41F_OK;
}

extern "C" int32_t d41f_ep_segment_layout(const d41f_ep_geometry *config, d41f_ep_layout *out) {
    if (out == nullptr) {
        return fail(D41F_ERR_INVALID, "segment layout: output is null");
    }
    return d41f_ep_layout_compute(config, out);
}

extern "C" int32_t d41f_ep_plan_compute(const d41f_ep_geometry *geometry, int32_t local_rank,
                                        const int32_t *counts, int32_t *recv_counts,
                                        int32_t *block_base, int32_t *total_rows) {
    return d41f_ep_int_plan(geometry, local_rank, counts, recv_counts, block_base, total_rows);
}

/* ========================================================================= *
 * Shared orchestration
 * ========================================================================= */

namespace {

/* Builds and writes this rank's identity header. Called by create, before the
 * handle is published, so a peer that opens the segment can validate it. */
int32_t write_identity_header(const d41f_ep_backend *backend, const d41f_ep_peer_set *set,
                              const d41f_ep_layout &layout, int64_t session_hash) {
    d41f_ep_segment_header header;
    std::memset(&header, 0, sizeof(header));
    header.magic = D41F_EP_HEADER_MAGIC;
    header.session_hash = session_hash;
    header.segment_bytes = set->segment_bytes;
    header.total_rows = 0;
    header.num_ranks = set->geometry.num_ranks;
    header.rank = set->rank;
    header.num_experts = set->geometry.num_experts;
    header.num_local_experts = (int32_t)layout.num_local_experts;
    header.num_topk = set->geometry.num_topk;
    header.hidden = set->geometry.hidden;
    header.max_tokens_per_rank = set->geometry.max_tokens_per_rank;
    header.expert_alignment = set->geometry.expert_alignment;
    header.capacity_rows = (int32_t)layout.capacity_rows;
    header.local_num_tokens = 0;
    const int32_t status = backend->copy_to_segment(
        (void *)(uintptr_t)(set->base + layout.header_offset), &header,
        (int64_t)sizeof(header));
    if (status != D41F_OK) {
        return status;
    }
    return D41F_OK;
}

int32_t read_header(const d41f_ep_backend *backend, int64_t base, const d41f_ep_layout &layout,
                    d41f_ep_segment_header *header) {
    return backend->copy_from_segment(header, (const void *)(uintptr_t)(base + layout.header_offset),
                                      (int64_t)sizeof(*header));
}

} // namespace

int32_t d41f_ep_int_peer_create(const d41f_ep_backend *backend, const d41f_ep_peer_config *config,
                                int64_t requested_segment_bytes, d41f_ep_peer_set *out) {
    if (backend == nullptr || config == nullptr || out == nullptr) {
        return fail(D41F_ERR_INVALID, "peer create: null argument");
    }
    std::memset(out, 0, sizeof(*out));
    if (config->reserved != 0) {
        return fail(D41F_ERR_INVALID, "peer create: config.reserved is %d, must be 0",
                    (int)config->reserved);
    }
    if (config->rendezvous_dir == nullptr || config->session_tag == nullptr) {
        return fail(D41F_ERR_INVALID, "peer create: rendezvous_dir and session_tag are required");
    }
    d41f_ep_layout layout;
    int32_t status = d41f_ep_layout_compute(&config->geometry, &layout);
    if (status != D41F_OK) {
        return status;
    }
    if (requested_segment_bytes != 0 && requested_segment_bytes < layout.segment_bytes) {
        return fail(D41F_ERR_SHAPE,
                    "peer create: a %lld-byte segment is smaller than the %lld bytes the geometry's "
                    "dispatch layout occupies; the tail can grow, the layout cannot shrink",
                    (long long)requested_segment_bytes, (long long)layout.segment_bytes);
    }
    const int64_t segment_bytes =
        requested_segment_bytes == 0 ? layout.segment_bytes : requested_segment_bytes;
    if (config->rank < 0 || config->rank >= config->geometry.num_ranks) {
        return fail(D41F_ERR_INVALID, "peer create: rank %d is outside 0..%d", (int)config->rank,
                    (int)config->geometry.num_ranks - 1);
    }
    const int32_t timeout_ms =
        config->timeout_ms == 0 ? kDefaultTimeoutMs : config->timeout_ms;
    if (timeout_ms < 0) {
        return fail(D41F_ERR_INVALID, "peer create: timeout_ms %d is negative", (int)timeout_ms);
    }
    if (backend->select_device != nullptr) {
        status = backend->select_device(config->device);
        if (status != D41F_OK) {
            return status;
        }
    }

    char session_dir[kMaxRendezvousPath];
    int64_t session_hash = 0;
    status = d41f_ep_xch_session(config->rendezvous_dir, config->session_tag, &config->geometry,
                                 config->geometry.num_ranks, config->rank, timeout_ms, session_dir,
                                 sizeof(session_dir), &session_hash);
    if (status != D41F_OK) {
        return status;
    }

    out->geometry = config->geometry;
    out->num_ranks = config->geometry.num_ranks;
    out->rank = config->rank;
    out->mode = backend->mode;
    out->segment_bytes = segment_bytes;

    void *base = nullptr;
    status = backend->segment_alloc(session_dir, config->rank, segment_bytes, &base);
    if (status != D41F_OK) {
        std::memset(out, 0, sizeof(*out));
        return status;
    }
    out->base = (int64_t)(uintptr_t)base;
    status = write_identity_header(backend, out, layout, session_hash);
    if (status != D41F_OK) {
        backend->segment_free(base, segment_bytes);
        std::memset(out, 0, sizeof(*out));
        return status;
    }

    /* Publish this rank's handle and collect every rank's. The blob is the
     * backend's own opaque token: 16 bytes for the file-mapped transport, 72
     * for cudaIpc (device ordinal + the 64-byte cudaIpcMemHandle_t). */
    /* The record is published at the full slot width, zero padded, so every
     * rank collects a fixed-size payload. A variable-length record would need
     * a length agreement on top of the record header, and a wrong length is
     * exactly the silent-truncation failure the header checks exist to stop. */
    const int32_t blob_stride = 128;
    std::vector<uint8_t> blob((size_t)blob_stride, 0);
    int32_t blob_len = 0;
    status = backend->handle_get(base, segment_bytes, config->rank, blob.data(),
                                 blob_stride, &blob_len);
    if (status == D41F_OK) {
        status = d41f_ep_xch_publish(session_dir, "handle", config->rank,
                                     config->geometry.num_ranks, blob.data(), blob_stride);
    }
    if (status != D41F_OK) {
        backend->segment_free(base, segment_bytes);
        std::memset(out, 0, sizeof(*out));
        return status;
    }
    const int32_t ranks = config->geometry.num_ranks;
    std::vector<uint8_t> blobs((size_t)ranks * blob_stride, 0);
    status = d41f_ep_xch_collect(session_dir, "handle", ranks, blobs.data(), blob_stride,
                                 timeout_ms);
    if (status != D41F_OK) {
        backend->segment_free(base, segment_bytes);
        std::memset(out, 0, sizeof(*out));
        return status;
    }

    bool opened[D41F_EP_MAX_RANKS];
    for (int32_t r = 0; r < ranks; ++r) {
        opened[r] = false;
    }
    for (int32_t r = 0; r < ranks; ++r) {
        if (r == config->rank) {
            out->ptrs[r] = (int64_t)(uintptr_t)base;
        } else {
            const uint8_t *peer_blob = blobs.data() + (size_t)r * blob_stride;
            int32_t peer_len = 0;
            std::memcpy(&peer_len, peer_blob, sizeof(int32_t));
            if (peer_len <= 0 || peer_len > blob_stride - (int32_t)sizeof(int32_t)) {
                status = fail(D41F_ERR_INVALID,
                              "peer create: rank %d published a %d-byte handle, outside 1..%d",
                              (int32_t)r, (int32_t)peer_len,
                              (int32_t)(blob_stride - sizeof(int32_t)));
                break;
            }
            void *peer = nullptr;
            status = backend->handle_open(session_dir, peer_blob + sizeof(int32_t), peer_len,
                                          segment_bytes, &peer);
            if (status != D41F_OK) {
                break;
            }
            out->ptrs[r] = (int64_t)(uintptr_t)peer;
            opened[r] = true;
            d41f_ep_segment_header header;
            status = read_header(backend, out->ptrs[r], layout, &header);
            if (status == D41F_OK) {
                status = verify_header(header, out, session_hash, r);
            }
            if (status != D41F_OK) {
                break;
            }
        }
    }
    if (status == D41F_OK) {
        /* The array itself, before any payload uses it: eight distinct
         * non-null addresses whose own entry is the local base. Today's
         * one-element array passes none of these three checks for num_ranks >
         * 1, which is why they are asserted rather than assumed. */
        for (int32_t a = 0; a < ranks && status == D41F_OK; ++a) {
            if (out->ptrs[a] == 0) {
                status = fail(D41F_ERR_INVALID, "peer create: ptrs[%d] is null", (int32_t)a);
                break;
            }
            if (out->ptrs[a] != out->base && out->ptrs[a] == (int64_t)(uintptr_t)base) {
                status = fail(D41F_ERR_INVALID,
                              "peer create: ptrs[%d] aliases this rank's own segment", (int32_t)a);
                break;
            }
            for (int32_t b = a + 1; b < ranks; ++b) {
                if (out->ptrs[a] == out->ptrs[b]) {
                    status = fail(D41F_ERR_INVALID,
                                  "peer create: ptrs[%d] and ptrs[%d] are the same address %lld; a "
                                  "shared pointer array is the failure mode this group exists to "
                                  "make impossible",
                                  (int32_t)a, (int32_t)b, (long long)out->ptrs[a]);
                    break;
                }
            }
        }
        if (status == D41F_OK && out->ptrs[config->rank] != out->base) {
            status = fail(D41F_ERR_INVALID,
                          "peer create: ptrs[%d] = %lld is not this rank's base %lld, which is the "
                          "invariant d41f_mega_moe enforces on sym_buffer_ptrs",
                          (int32_t)config->rank, (long long)out->ptrs[config->rank],
                          (long long)out->base);
        }
    }
    if (status != D41F_OK) {
        for (int32_t r = 0; r < ranks; ++r) {
            if (opened[r]) {
                backend->handle_close((void *)(uintptr_t)out->ptrs[r], segment_bytes);
            }
        }
        backend->segment_free(base, segment_bytes);
        std::memset(out, 0, sizeof(*out));
        return status;
    }

    out->session_cookie =
        register_session(session_dir, config->session_tag, session_hash, ranks, config->rank,
                         timeout_ms);
    if (out->session_cookie == 0) {
        for (int32_t r = 0; r < ranks; ++r) {
            if (opened[r]) {
                backend->handle_close((void *)(uintptr_t)out->ptrs[r], segment_bytes);
            }
        }
        backend->segment_free(base, segment_bytes);
        std::memset(out, 0, sizeof(*out));
        return fail(D41F_ERR_INVALID, "peer create: no free session slot (limit %d)",
                    (int32_t)kMaxSessions);
    }
    out->is_open = 1;

    /* Every rank must have opened every peer before any of them hands the
     * pointer array to a caller: a rank that starts writing while a peer is
     * still mapping would write into a segment the peer has not opened yet,
     * which is fine, but the reverse -- destroying or freeing before a peer
     * mapped -- is not. One barrier here makes the whole handle symmetric. */
    status = d41f_ep_int_barrier(backend, out, "ep.create");
    if (status != D41F_OK) {
        return status; /* the set stays open: freeing now could pull memory from a peer */
    }
    return D41F_OK;
}

int32_t d41f_ep_int_peer_destroy(const d41f_ep_backend *backend, d41f_ep_peer_set *set) {
    if (backend == nullptr || set == nullptr) {
        return fail(D41F_ERR_INVALID, "peer destroy: null argument");
    }
    if (set->is_open == 0 && set->base == 0) {
        return D41F_OK;
    }
    int32_t status = validate_set(set, backend);
    if (status != D41F_OK) {
        return status;
    }
    /* Every rank still holds a mapping of every peer, so the barrier comes
     * before the first free. Without it a rank can free its segment while a
     * peer is still reading rows out of it. */
    status = d41f_ep_int_barrier(backend, set, "ep.destroy");
    if (status != D41F_OK) {
        return status;
    }
    for (int32_t r = 0; r < set->num_ranks; ++r) {
        if (r != set->rank) {
            backend->handle_close((void *)(uintptr_t)set->ptrs[r], set->segment_bytes);
        }
    }
    status = backend->segment_free((void *)(uintptr_t)set->base, set->segment_bytes);
    unregister_session(set->session_cookie);
    std::memset(set, 0, sizeof(*set));
    return status;
}

int32_t d41f_ep_int_barrier(const d41f_ep_backend *backend, d41f_ep_peer_set *set,
                            const char *phase) {
    if (backend == nullptr || set == nullptr || phase == nullptr) {
        return fail(D41F_ERR_INVALID, "barrier: null argument");
    }
    const int32_t status = validate_set(set, backend);
    if (status != D41F_OK) {
        return status;
    }
    SessionState session;
    if (!load_session(set->session_cookie, &session)) {
        return fail(D41F_ERR_INVALID, "barrier: the peer set's session is not registered");
    }
    int32_t seq = 0;
    if (!next_barrier_seq(set->session_cookie, &seq)) {
        return fail(D41F_ERR_INVALID, "barrier: the peer set's session disappeared");
    }
    return d41f_ep_xch_barrier(session.dir, seq, phase, session.num_ranks, session.rank,
                               session.timeout_ms);
}

int32_t d41f_ep_int_selftest(const d41f_ep_backend *backend, d41f_ep_peer_set *set,
                             int32_t rounds) {
    if (backend == nullptr || set == nullptr) {
        return fail(D41F_ERR_INVALID, "peer selftest: null argument");
    }
    int32_t status = validate_set(set, backend);
    if (status != D41F_OK) {
        return status;
    }
    if (rounds < 1 || rounds > kMaxSelftestRounds) {
        return fail(D41F_ERR_INVALID, "peer selftest: rounds %d is outside 1..%d", (int)rounds,
                    (int32_t)kMaxSelftestRounds);
    }
    for (int32_t a = 0; a < set->num_ranks && status == D41F_OK; ++a) {
        if (set->ptrs[a] == 0) {
            status = fail(D41F_ERR_INVALID, "peer selftest: ptrs[%d] is null", (int32_t)a);
            break;
        }
        for (int32_t b = a + 1; b < set->num_ranks; ++b) {
            if (set->ptrs[a] == set->ptrs[b]) {
                status = fail(D41F_ERR_INVALID,
                              "peer selftest: ptrs[%d] and ptrs[%d] are both %lld", (int32_t)a,
                              (int32_t)b, (long long)set->ptrs[a]);
                break;
            }
        }
    }
    if (status != D41F_OK) {
        return status;
    }
    if (set->ptrs[set->rank] != set->base) {
        return fail(D41F_ERR_INVALID,
                    "peer selftest: ptrs[%d] = %lld is not the local base %lld", (int32_t)set->rank,
                    (long long)set->ptrs[set->rank], (long long)set->base);
    }

    for (int32_t round = 0; round < rounds; ++round) {
        status = backend->pattern_fill((void *)(uintptr_t)set->base, set->segment_bytes, set->rank,
                                       round);
        if (status != D41F_OK) {
            return status;
        }
        status = d41f_ep_int_barrier(backend, set, "ep.selftest.fill");
        if (status != D41F_OK) {
            return status;
        }
        int32_t bad_rank = -1;
        int64_t bad_offset = -1;
        uint64_t expected = 0;
        uint64_t actual = 0;
        status = backend->pattern_check(set->ptrs, set->num_ranks, set->segment_bytes, round,
                                        &bad_rank, &bad_offset, &expected, &actual);
        if (status != D41F_OK) {
            if (bad_rank >= 0) {
                return fail(D41F_ERR_BACKEND,
                            "peer selftest: round %d, rank %d's segment differs at byte %lld: "
                            "expected 0x%016llx, read 0x%016llx. Either ptrs[%d] does not point at "
                            "rank %d's segment or the peer is not the rank it claims",
                            (int)round, (int)bad_rank, (long long)bad_offset,
                            (unsigned long long)expected, (unsigned long long)actual, (int)bad_rank,
                            (int)bad_rank);
            }
            return status;
        }
        /* A second barrier: rank A must not start the next round's fill while
         * rank B is still reading the current round, or B reports a pattern
         * that was already overwritten as a mismatch. */
        status = d41f_ep_int_barrier(backend, set, "ep.selftest.check");
        if (status != D41F_OK) {
            return status;
        }
    }
    return D41F_OK;
}

int32_t d41f_ep_int_dispatch(const d41f_ep_backend *backend, d41f_ep_dispatch_args *args,
                             void *stream) {
    if (backend == nullptr || args == nullptr || args->peers == nullptr) {
        return fail(D41F_ERR_INVALID, "dispatch: null argument");
    }
    if (args->reserved != 0) {
        return fail(D41F_ERR_INVALID, "dispatch: args.reserved is %d, must be 0",
                    (int)args->reserved);
    }
    d41f_ep_peer_set *set = args->peers;
    int32_t status = validate_set(set, backend);
    if (status != D41F_OK) {
        return status;
    }
    const d41f_ep_geometry &geometry = set->geometry;
    d41f_ep_layout layout;
    status = d41f_ep_layout_compute(&geometry, &layout);
    if (status != D41F_OK) {
        return status;
    }
    const int32_t num_tokens = args->num_tokens;
    if (num_tokens < 1 || num_tokens > geometry.max_tokens_per_rank) {
        return fail(D41F_ERR_SHAPE, "dispatch: num_tokens %d is outside 1..%d", (int)num_tokens,
                    (int)geometry.max_tokens_per_rank);
    }
    if (!require_2d(args->x, "x", D41F_DTYPE_F32, num_tokens, geometry.hidden) ||
        !require_2d(args->topk_idx, "topk_idx", D41F_DTYPE_I64, num_tokens, geometry.num_topk) ||
        !require_2d(args->topk_weights, "topk_weights", D41F_DTYPE_F32, num_tokens,
                    geometry.num_topk)) {
        return D41F_ERR_SHAPE;
    }
    SessionState session;
    if (!load_session(set->session_cookie, &session)) {
        return fail(D41F_ERR_INVALID, "dispatch: the peer set's session is not registered");
    }

    /* This rank's routing table, on the host: the counts and the sender's plan
     * are host arithmetic, and the table is small (tokens * topk). */
    const int32_t topk = geometry.num_topk;
    const int64_t routing_values = (int64_t)num_tokens * topk;
    std::vector<int64_t> local_routing((size_t)routing_values, 0);
    status = backend->read_i64(args->topk_idx->data, routing_values, local_routing.data());
    if (status != D41F_OK) {
        return status;
    }
    for (int64_t i = 0; i < routing_values; ++i) {
        const int64_t expert = local_routing[(size_t)i];
        if (expert < -1 || expert >= (int64_t)geometry.num_experts) {
            return fail(D41F_ERR_SHAPE,
                        "dispatch: topk_idx[%lld] = %lld is outside -1..%d (token %lld, slot %lld)",
                        (long long)i, (long long)expert, (int32_t)geometry.num_experts - 1,
                        (long long)(i / topk), (long long)(i % topk));
        }
    }

    /* Exchange the whole routing table. Fixed-size record: the header plus the
     * full max_tokens_per_rank * num_topk table, zero padded past this rank's
     * token count, so a rank with fewer tokens still publishes a complete
     * record and the collect needs no length negotiation. */
    int32_t route_seq = 0;
    if (!next_routing_seq(set->session_cookie, &route_seq)) {
        return fail(D41F_ERR_INVALID, "dispatch: the peer set's session is not registered");
    }
    char route_kind[32];
    std::snprintf(route_kind, sizeof(route_kind), "route%08d.", route_seq);
    const int32_t table_values = geometry.max_tokens_per_rank * topk;
    const int32_t record_bytes = (int32_t)(sizeof(d41f_ep_routing_header) + table_values * 8);
    std::vector<uint8_t> record((size_t)record_bytes, 0);
    d41f_ep_routing_header routing_header;
    std::memset(&routing_header, 0, sizeof(routing_header));
    routing_header.num_tokens = num_tokens;
    routing_header.num_topk = topk;
    std::memcpy(record.data(), &routing_header, sizeof(routing_header));
    std::memcpy(record.data() + sizeof(routing_header), local_routing.data(),
                (size_t)(routing_values * 8));
    status = d41f_ep_xch_publish(session.dir, route_kind, session.rank, session.num_ranks,
                                 record.data(), record_bytes);
    if (status != D41F_OK) {
        return status;
    }
    std::vector<uint8_t> routing((size_t)session.num_ranks * record_bytes, 0);
    status = d41f_ep_xch_collect(session.dir, route_kind, session.num_ranks, routing.data(),
                                 record_bytes, session.timeout_ms);
    if (status != D41F_OK) {
        return status;
    }

    /* Validate every peer's table and build the global count matrix
     * counts[src][dst][local_expert]. */
    const int32_t ranks = geometry.num_ranks;
    const int32_t local_experts = (int32_t)layout.num_local_experts;
    std::vector<int32_t> counts((size_t)ranks * ranks * local_experts, 0);
    for (int32_t src = 0; src < ranks; ++src) {
        const uint8_t *peer = routing.data() + (size_t)src * record_bytes;
        d41f_ep_routing_header header;
        std::memcpy(&header, peer, sizeof(header));
        if (header.num_topk != topk) {
            return fail(D41F_ERR_SHAPE,
                        "dispatch: rank %d publishes num_topk %d, this rank's geometry is %d",
                        (int32_t)src, (int32_t)header.num_topk, (int32_t)topk);
        }
        if (header.num_tokens < 1 || header.num_tokens > geometry.max_tokens_per_rank) {
            return fail(D41F_ERR_SHAPE,
                        "dispatch: rank %d publishes num_tokens %d, outside 1..%d", (int32_t)src,
                        (int32_t)header.num_tokens, (int32_t)geometry.max_tokens_per_rank);
        }
        const int64_t *table = reinterpret_cast<const int64_t *>(
            peer + sizeof(d41f_ep_routing_header));
        for (int64_t i = 0; i < (int64_t)header.num_tokens * topk; ++i) {
            const int64_t expert = table[(size_t)i];
            if (expert < 0) {
                continue;
            }
            if (expert >= (int64_t)geometry.num_experts) {
                return fail(D41F_ERR_SHAPE,
                            "dispatch: rank %d token %lld slot %lld selects expert %lld, outside "
                            "0..%d",
                            (int32_t)src, (long long)(i / topk), (long long)(i % topk),
                            (long long)expert, (int32_t)geometry.num_experts - 1);
            }
            const int32_t dst = (int32_t)(expert / local_experts);
            const int32_t local = (int32_t)(expert % local_experts);
            counts[((size_t)src * ranks + dst) * local_experts + local] += 1;
        }
    }

    /* This rank's receive layout, and the block base this rank's rows occupy on
     * every destination rank. Both come from the same global matrix, so the
     * sender and the receiver cannot disagree. */
    std::vector<int32_t> recv_counts((size_t)ranks * local_experts, 0);
    std::vector<int32_t> my_block_base((size_t)ranks * local_experts, 0);
    int32_t total_rows = 0;
    status = d41f_ep_int_plan(&geometry, session.rank, counts.data(), recv_counts.data(),
                              my_block_base.data(), &total_rows);
    if (status != D41F_OK) {
        return status;
    }
    std::vector<int32_t> send_base((size_t)ranks * local_experts, 0);
    std::vector<int32_t> scratch_counts((size_t)ranks * local_experts, 0);
    std::vector<int32_t> scratch_base((size_t)ranks * local_experts, 0);
    for (int32_t dst = 0; dst < ranks; ++dst) {
        int32_t dst_total = 0;
        status = d41f_ep_int_plan(&geometry, dst, counts.data(), scratch_counts.data(),
                                  scratch_base.data(), &dst_total);
        if (status != D41F_OK) {
            return status;
        }
        for (int32_t le = 0; le < local_experts; ++le) {
            send_base[(size_t)dst * local_experts + le] =
                scratch_base[(size_t)session.rank * local_experts + le];
        }
    }

    /* The per-(token, slot) plan. A slot's ordinal inside its (dst, local
     * expert) block is its position in ascending (token, slot) order, which is
     * the receive order the reference defines for one source rank's block. */
    std::vector<int32_t> plan_dst((size_t)table_values, -1);
    std::vector<int32_t> plan_row((size_t)table_values, -1);
    std::vector<int32_t> cursor((size_t)ranks * local_experts, 0);
    for (int32_t token = 0; token < num_tokens; ++token) {
        for (int32_t slot = 0; slot < topk; ++slot) {
            const int64_t item = (int64_t)token * topk + slot;
            const int64_t expert = local_routing[(size_t)item];
            if (expert < 0) {
                continue;
            }
            const int32_t dst = (int32_t)(expert / local_experts);
            const int32_t local = (int32_t)(expert % local_experts);
            const int32_t ordinal = cursor[(size_t)dst * local_experts + local]++;
            if (ordinal >= counts[((size_t)session.rank * ranks + dst) * local_experts + local]) {
                return fail(D41F_ERR_INVALID,
                            "dispatch: internal plan error: token %d slot %d overflows its "
                            "(%d, %d) block",
                            (int)token, (int)slot, (int32_t)dst, (int32_t)local);
            }
            plan_dst[(size_t)item] = dst;
            plan_row[(size_t)item] = send_base[(size_t)dst * local_experts + local] + ordinal;
        }
    }

    /* The header and the plan travel to the segment before the kernel reads
     * them: the receiver's counts/offsets are what combine later trusts, and
     * the plan is what the kernel scatters by. */
    d41f_ep_segment_header header;
    std::memset(&header, 0, sizeof(header));
    status = read_header(backend, set->base, layout, &header);
    if (status != D41F_OK) {
        return status;
    }
    header.magic = D41F_EP_HEADER_MAGIC;
    header.session_hash = session.hash;
    header.segment_bytes = set->segment_bytes;
    header.total_rows = total_rows;
    header.num_ranks = geometry.num_ranks;
    header.rank = session.rank;
    header.num_experts = geometry.num_experts;
    header.num_local_experts = local_experts;
    header.num_topk = topk;
    header.hidden = geometry.hidden;
    header.max_tokens_per_rank = geometry.max_tokens_per_rank;
    header.expert_alignment = geometry.expert_alignment;
    header.capacity_rows = (int32_t)layout.capacity_rows;
    header.local_num_tokens = num_tokens;

    std::vector<int32_t> expert_offsets((size_t)local_experts, 0);
    std::vector<int32_t> expert_counts((size_t)local_experts, 0);
    for (int32_t le = 0; le < local_experts; ++le) {
        /* block_base[src=0] is the expert's aligned start. */
        expert_offsets[(size_t)le] = my_block_base[(size_t)le];
        int32_t total = 0;
        for (int32_t src = 0; src < ranks; ++src) {
            total += recv_counts[(size_t)src * local_experts + le];
        }
        expert_counts[(size_t)le] = total;
    }
    status = backend->copy_to_segment((void *)(uintptr_t)(set->base + layout.header_offset),
                                      &header, (int64_t)sizeof(header));
    if (status == D41F_OK) {
        status = backend->copy_to_segment(
            (void *)(uintptr_t)(set->base + layout.offsets_offset), expert_offsets.data(),
            (int64_t)local_experts * 4);
    }
    if (status == D41F_OK) {
        status = backend->copy_to_segment(
            (void *)(uintptr_t)(set->base + layout.counts_offset), expert_counts.data(),
            (int64_t)local_experts * 4);
    }
    if (status == D41F_OK) {
        status = backend->copy_to_segment(
            (void *)(uintptr_t)(set->base + layout.plan_dst_offset), plan_dst.data(),
            (int64_t)table_values * 4);
    }
    if (status == D41F_OK) {
        status = backend->copy_to_segment(
            (void *)(uintptr_t)(set->base + layout.plan_row_offset), plan_row.data(),
            (int64_t)table_values * 4);
    }
    if (status != D41F_OK) {
        return status;
    }

    d41f_ep_dispatch_job job;
    std::memset(&job, 0, sizeof(job));
    job.ptrs = set->ptrs;
    job.layout = layout;
    job.num_ranks = ranks;
    job.rank = session.rank;
    job.num_tokens = num_tokens;
    job.num_topk = topk;
    job.x = static_cast<const float *>(args->x->data);
    job.topk_idx = static_cast<const int64_t *>(args->topk_idx->data);
    job.topk_weights = static_cast<const float *>(args->topk_weights->data);
    status = backend->dispatch_rows(backend, &job, stream);
    if (status == D41F_OK) {
        status = backend->sync(stream);
    }
    if (status != D41F_OK) {
        return status;
    }
    status = d41f_ep_int_barrier(backend, set, "ep.dispatch");
    if (status != D41F_OK) {
        return status;
    }
    if (args->num_expanded_rows != nullptr) {
        *args->num_expanded_rows = total_rows;
    }
    return D41F_OK;
}

int32_t d41f_ep_int_combine(const d41f_ep_backend *backend, d41f_ep_combine_args *args,
                            void *stream) {
    if (backend == nullptr || args == nullptr || args->peers == nullptr) {
        return fail(D41F_ERR_INVALID, "combine: null argument");
    }
    if (args->reserved != 0) {
        return fail(D41F_ERR_INVALID, "combine: args.reserved is %d, must be 0",
                    (int)args->reserved);
    }
    d41f_ep_peer_set *set = args->peers;
    int32_t status = validate_set(set, backend);
    if (status != D41F_OK) {
        return status;
    }
    const d41f_ep_geometry &geometry = set->geometry;
    d41f_ep_layout layout;
    status = d41f_ep_layout_compute(&geometry, &layout);
    if (status != D41F_OK) {
        return status;
    }
    SessionState session;
    if (!load_session(set->session_cookie, &session)) {
        return fail(D41F_ERR_INVALID, "combine: the peer set's session is not registered");
    }
    const int32_t num_tokens = args->num_tokens;
    if (num_tokens < 1 || num_tokens > geometry.max_tokens_per_rank) {
        return fail(D41F_ERR_SHAPE, "combine: num_tokens %d is outside 1..%d", (int)num_tokens,
                    (int)geometry.max_tokens_per_rank);
    }
    if (!require_2d(args->y, "y", D41F_DTYPE_F32, num_tokens, geometry.hidden)) {
        return D41F_ERR_SHAPE;
    }
    if (args->bias != nullptr &&
        !require_2d(args->bias, "bias", D41F_DTYPE_F32, num_tokens, geometry.hidden)) {
        return D41F_ERR_SHAPE;
    }
    d41f_ep_segment_header header;
    status = read_header(backend, set->base, layout, &header);
    if (status != D41F_OK) {
        return status;
    }
    status = verify_header(header, set, session.hash, session.rank);
    if (status != D41F_OK) {
        return status;
    }
    if (header.local_num_tokens != num_tokens) {
        return fail(D41F_ERR_SHAPE,
                    "combine: this rank dispatched %d tokens, combine was given %d",
                    (int32_t)header.local_num_tokens, (int)num_tokens);
    }
    if (header.total_rows < 0 || header.total_rows > layout.capacity_rows) {
        return fail(D41F_ERR_INVALID, "combine: the segment header's total_rows %lld is outside "
                                      "0..%lld",
                    (long long)header.total_rows, (long long)layout.capacity_rows);
    }
    if (args->expert_out != nullptr &&
        !require_2d_at_least(args->expert_out, "expert_out", D41F_DTYPE_F32, header.total_rows,
                             geometry.hidden)) {
        return D41F_ERR_SHAPE;
    }

    d41f_ep_combine_job job;
    std::memset(&job, 0, sizeof(job));
    job.ptrs = set->ptrs;
    job.layout = layout;
    job.num_ranks = set->num_ranks;
    job.rank = session.rank;
    job.num_tokens = num_tokens;
    job.total_rows = (int32_t)header.total_rows;
    job.header = &header;
    job.expert_out = args->expert_out == nullptr
                         ? nullptr
                         : static_cast<const float *>(args->expert_out->data);
    job.bias = args->bias == nullptr ? nullptr : static_cast<const float *>(args->bias->data);
    job.y = static_cast<float *>(args->y->data);

    /* Clear this rank's combine flags before any peer can set one: a flag left
     * from the previous step would add a stale partial. */
    status = backend->combine_clear(backend, &job);
    if (status != D41F_OK) {
        return status;
    }
    status = d41f_ep_int_barrier(backend, set, "ep.combine.clear");
    if (status != D41F_OK) {
        return status;
    }
    status = backend->combine_scatter(backend, &job, stream);
    if (status == D41F_OK) {
        status = backend->sync(stream);
    }
    if (status != D41F_OK) {
        return status;
    }
    status = d41f_ep_int_barrier(backend, set, "ep.combine.scatter");
    if (status != D41F_OK) {
        return status;
    }
    status = backend->combine_reduce(backend, &job, stream);
    if (status == D41F_OK) {
        status = backend->sync(stream);
    }
    return status;
}

/* ========================================================================= *
 * Device rules of the cudaIpc handle (declared in d41f_ep_internal.h)
 * ========================================================================= */

/* These two functions exist because the first device execution of this
 * transport died in the check they replace. That check compared the device a
 * peer had published in its handle against the device cudaPointerGetAttributes
 * reported for the pointer cudaIpcOpenMemHandle returned, and the two are
 * different quantities: the publication is the exporter's device, while an
 * IPC-mapped pointer is attributed to the context that mapped it, i.e. the
 * importer's device. On one node the numbers differ for every peer a rank does
 * not own, so all eight ranks refused their first non-self handle.
 *
 * The invariant that matters is the one the failed check was reaching for, and
 * it is measurable on the exporting side: the device written into a handle must
 * be the device the segment was allocated on. Both rules are pure functions of
 * the numbers, defined in every build, so the CPU tests can drive them with the
 * pair the node produced (peer 0, importer 4) instead of waiting for a device run. */

extern "C" int32_t d41f_ep_handle_device_check(int32_t recorded, int32_t allocation) {
    if (recorded != allocation) {
        return fail(D41F_ERR_BACKEND,
                    "EP transport: the handle would record device %d but its segment was "
                    "allocated on device %d; the peer would enable peer access to a device that "
                    "does not own the memory",
                    (int)recorded, (int)allocation);
    }
    return D41F_OK;
}

extern "C" int32_t d41f_ep_mapping_device_check(int32_t attributed, int32_t peer, int32_t current) {
    if (attributed != peer && attributed != current) {
        return fail(D41F_ERR_BACKEND,
                    "EP transport: a peer handle names device %d and this process maps it on "
                    "device %d, but cudaPointerGetAttributes attributes the pointer to device %d",
                    (int)peer, (int)current, (int)attributed);
    }
    return D41F_OK;
}

/* ========================================================================= *
 * Entry bodies: exactly one set per build
 * ========================================================================= */

#if defined(D41F_EP_DEVICE)

/* A device build that compiled csrc/cuda/d41f_ep_cuda.cu: the entries, the
 * cudaIpc backend and the kernels are defined there. Defining any of them here
 * would put two bodies of one entry in one archive, which is the ambiguity this
 * split refuses to create. */

#elif defined(DS41F_WITH_CUDA_OPS) || defined(D41F_WITH_VENDOR)

/* A device build with no compiled EP transport. Refuse by name: the host body
 * would treat device addresses as host addresses and write through them, and
 * the failure would be data corruption rather than a status code. */

extern "C" int32_t d41f_ep_peer_mode(void) { return D41F_EP_MODE_NONE; }

extern "C" int32_t d41f_ep_peer_create(const d41f_ep_peer_config *config,
                                       d41f_ep_peer_set *out) {
    (void)config;
    if (out != nullptr) {
        std::memset(out, 0, sizeof(*out));
    }
    return fail(D41F_ERR_BACKEND,
                "d41f_ep_peer_create: this is a device build with no compiled EP transport "
                "(csrc/cuda/d41f_ep_cuda.cu is absent). The host body is not a legal fallback: it "
                "would write host addresses through a kernel and device addresses from the CPU");
}

extern "C" int32_t d41f_ep_peer_create_sized(const d41f_ep_peer_config *config,
                                             int64_t segment_bytes, d41f_ep_peer_set *out) {
    (void)config;
    (void)segment_bytes;
    if (out != nullptr) {
        std::memset(out, 0, sizeof(*out));
    }
    return fail(D41F_ERR_BACKEND,
                "d41f_ep_peer_create_sized: this is a device build with no compiled EP transport "
                "(csrc/cuda/d41f_ep_cuda.cu is absent). The host body is not a legal fallback: it "
                "would write host addresses through a kernel and device addresses from the CPU");
}

extern "C" int32_t d41f_ep_peer_destroy(d41f_ep_peer_set *set) {
    if (set != nullptr) {
        std::memset(set, 0, sizeof(*set));
    }
    return fail(D41F_ERR_BACKEND, "d41f_ep_peer_destroy: no compiled EP transport in this device "
                                  "build");
}

extern "C" int32_t d41f_ep_peer_barrier(d41f_ep_peer_set *set, const char *phase) {
    (void)set;
    (void)phase;
    return fail(D41F_ERR_BACKEND, "d41f_ep_peer_barrier: no compiled EP transport in this device "
                                  "build");
}

extern "C" int32_t d41f_ep_peer_selftest(d41f_ep_peer_set *set, int32_t rounds) {
    (void)set;
    (void)rounds;
    return fail(D41F_ERR_BACKEND, "d41f_ep_peer_selftest: no compiled EP transport in this device "
                                  "build");
}

extern "C" int32_t d41f_ep_dispatch(const d41f_ep_dispatch_args *args, void *stream) {
    (void)args;
    (void)stream;
    return fail(D41F_ERR_BACKEND, "d41f_ep_dispatch: no compiled EP transport in this device "
                                  "build");
}

extern "C" int32_t d41f_ep_combine(const d41f_ep_combine_args *args, void *stream) {
    (void)args;
    (void)stream;
    return fail(D41F_ERR_BACKEND, "d41f_ep_combine: no compiled EP transport in this device "
                                  "build");
}

#else

/* The mock build: every entry runs the shared orchestration over the
 * file-mapped host transport. This is the only build in which a peer set's
 * pointers are host addresses, which is what makes the eight-thread test
 * possible; a device build cannot reach this body at all (the guard above). */

extern "C" int32_t d41f_ep_peer_mode(void) { return d41f_ep_host_backend()->mode; }

extern "C" int32_t d41f_ep_peer_create(const d41f_ep_peer_config *config,
                                       d41f_ep_peer_set *out) {
    return d41f_ep_int_peer_create(d41f_ep_host_backend(), config, 0, out);
}

extern "C" int32_t d41f_ep_peer_create_sized(const d41f_ep_peer_config *config,
                                             int64_t segment_bytes, d41f_ep_peer_set *out) {
    return d41f_ep_int_peer_create(d41f_ep_host_backend(), config, segment_bytes, out);
}

extern "C" int32_t d41f_ep_peer_destroy(d41f_ep_peer_set *set) {
    return d41f_ep_int_peer_destroy(d41f_ep_host_backend(), set);
}

extern "C" int32_t d41f_ep_peer_barrier(d41f_ep_peer_set *set, const char *phase) {
    return d41f_ep_int_barrier(d41f_ep_host_backend(), set, phase);
}

extern "C" int32_t d41f_ep_peer_selftest(d41f_ep_peer_set *set, int32_t rounds) {
    return d41f_ep_int_selftest(d41f_ep_host_backend(), set, rounds);
}

extern "C" int32_t d41f_ep_dispatch(const d41f_ep_dispatch_args *args, void *stream) {
    return d41f_ep_int_dispatch(d41f_ep_host_backend(),
                                const_cast<d41f_ep_dispatch_args *>(args), stream);
}

extern "C" int32_t d41f_ep_combine(const d41f_ep_combine_args *args, void *stream) {
    return d41f_ep_int_combine(d41f_ep_host_backend(),
                               const_cast<d41f_ep_combine_args *>(args), stream);
}

#endif
