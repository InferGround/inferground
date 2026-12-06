/* d41f_ep_host.cpp - the file-mapped host body of the EP transport.
 *
 * Compiled only in a build with no device backend (see the guard at the bottom
 * of this comment block and `#if` at the top of the body). In a device build
 * this translation unit is empty, so a host body that would treat device
 * addresses as host addresses is not merely unused -- it is not in the archive.
 * That is the arrangement the Engram gate's e5_engram_gate SIGSEGV asked for.
 *
 * What it is for
 * --------------
 * The dispatch/combine layout, the pointer array, the exchange protocol and the
 * orchestration are the same code in both bodies; this file supplies only the
 * six operations that differ: allocate a segment, produce/open/release a peer
 * handle, copy host <-> segment, and run the row loops. The mock build maps one
 * file per rank (MAP_SHARED), so eight threads of one process get eight
 * distinct addresses and real shared memory -- which is enough to prove the
 * eight-pointer path, the row ordering and the combine reverse without a GPU,
 * while the cudaIpc body keeps only the CUDA calls unproven.
 *
 * Segment files are left in the session directory on destroy: the session
 * directory belongs to the caller (the records are evidence after a failure),
 * and a second run uses a fresh tag.
 */
#include "d41f_abi.h"
#include "d41f_abi_ep.h"
#include "d41f_ep_internal.h"
#include "d41f_internal.h"

#if !defined(D41F_EP_DEVICE) && !defined(DS41F_WITH_CUDA_OPS) && !defined(D41F_WITH_VENDOR)

#include <algorithm>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace {

constexpr int32_t kBlobPayloadBytes = 16;
constexpr int32_t kMaxPathBytes = 512;

int32_t fail(int32_t code, const char *format, ...) {
    char message[256];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

bool segment_path(char *out, size_t cap, const char *session_dir, int32_t rank) {
    const int written = std::snprintf(out, cap, "%s/seg%d", session_dir, rank);
    return written > 0 && (size_t)written < cap;
}

/* The handle payload. `length` is stored as the first four bytes of the blob
 * because the peer-set create path does not know a backend's blob size; the
 * payload follows it. */
typedef struct host_handle {
    int32_t rank;
    int32_t reserved;
    int64_t bytes;
} host_handle;

int32_t host_select_device(int32_t device) {
    if (device >= 0) {
        return fail(D41F_ERR_UNSUPPORTED,
                    "the host transport has no device to select (device %d); a host build maps "
                    "files, so a caller that asks for a device is not running the body it thinks "
                    "it is",
                    (int)device);
    }
    return D41F_OK;
}

int32_t host_segment_alloc(const char *session_dir, int32_t rank, int64_t bytes, void **base) {
    if (session_dir == nullptr || base == nullptr || bytes <= 0) {
        return fail(D41F_ERR_INVALID, "host segment_alloc: invalid argument");
    }
    char path[kMaxPathBytes];
    if (!segment_path(path, sizeof(path), session_dir, rank)) {
        return fail(D41F_ERR_INVALID, "host segment_alloc: path for %s is too long", session_dir);
    }
    const int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        return fail(D41F_ERR_BACKEND, "host segment_alloc: open(%s) failed: %s", path,
                    std::strerror(errno));
    }
    if (ftruncate(fd, (off_t)bytes) != 0) {
        const int saved = errno;
        close(fd);
        return fail(D41F_ERR_BACKEND, "host segment_alloc: ftruncate(%s, %lld) failed: %s", path,
                    (long long)bytes, std::strerror(saved));
    }
    void *mapped = mmap(nullptr, (size_t)bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) {
        return fail(D41F_ERR_BACKEND, "host segment_alloc: mmap(%s, %lld) failed: %s", path,
                    (long long)bytes, std::strerror(errno));
    }
    *base = mapped;
    return D41F_OK;
}

int32_t host_segment_free(void *base, int64_t bytes) {
    if (base == nullptr) {
        return D41F_OK;
    }
    if (munmap(base, (size_t)bytes) != 0) {
        return fail(D41F_ERR_BACKEND, "host segment_free: munmap failed: %s", std::strerror(errno));
    }
    return D41F_OK;
}

int32_t host_handle_get(const void *base, int64_t bytes, int32_t rank, uint8_t *blob,
                        int32_t blob_cap, int32_t *blob_len) {
    if (base == nullptr || blob == nullptr || blob_len == nullptr ||
        blob_cap < (int32_t)sizeof(host_handle) + 4) {
        return fail(D41F_ERR_INVALID, "host handle_get: invalid argument");
    }
    host_handle payload;
    payload.rank = rank;
    payload.reserved = 0;
    payload.bytes = bytes;
    const int32_t length = (int32_t)sizeof(payload);
    std::memcpy(blob, &length, sizeof(length));
    std::memcpy(blob + sizeof(length), &payload, sizeof(payload));
    *blob_len = length;
    return D41F_OK;
}

int32_t host_handle_open(const char *session_dir, const uint8_t *blob, int32_t blob_len,
                         int64_t bytes, void **ptr) {
    if (session_dir == nullptr || blob == nullptr || ptr == nullptr ||
        blob_len != (int32_t)sizeof(host_handle)) {
        return fail(D41F_ERR_INVALID,
                    "host handle_open: blob is %d bytes, expected %d (a handle from another "
                    "transport?)",
                    (int)blob_len, (int32_t)sizeof(host_handle));
    }
    host_handle payload;
    std::memcpy(&payload, blob, sizeof(payload));
    if (payload.bytes != bytes) {
        return fail(D41F_ERR_INVALID,
                    "host handle_open: rank %d's segment is %lld bytes, this rank's is %lld",
                    (int)payload.rank, (long long)payload.bytes, (long long)bytes);
    }
    char path[kMaxPathBytes];
    if (!segment_path(path, sizeof(path), session_dir, payload.rank)) {
        return fail(D41F_ERR_INVALID, "host handle_open: path for %s is too long", session_dir);
    }
    const int fd = open(path, O_RDWR);
    if (fd < 0) {
        return fail(D41F_ERR_BACKEND, "host handle_open: open(%s) failed: %s", path,
                    std::strerror(errno));
    }
    struct stat info;
    const int stat_status = fstat(fd, &info);
    const int64_t found_bytes = stat_status == 0 ? (int64_t)info.st_size : -1;
    if (stat_status != 0 || info.st_size != (off_t)bytes) {
        const int saved = errno;
        close(fd);
        return fail(D41F_ERR_BACKEND, "host handle_open: %s is %lld bytes, expected %lld (%s)",
                    path, (long long)found_bytes, (long long)bytes,
                    stat_status == 0 ? "size mismatch" : std::strerror(saved));
    }
    void *mapped = mmap(nullptr, (size_t)bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) {
        return fail(D41F_ERR_BACKEND, "host handle_open: mmap(%s) failed: %s", path,
                    std::strerror(errno));
    }
    *ptr = mapped;
    return D41F_OK;
}

int32_t host_handle_close(void *ptr, int64_t bytes) {
    if (ptr == nullptr) {
        return D41F_OK;
    }
    if (munmap(ptr, (size_t)bytes) != 0) {
        return fail(D41F_ERR_BACKEND, "host handle_close: munmap failed: %s", std::strerror(errno));
    }
    return D41F_OK;
}

int32_t host_read_i64(const void *src, int64_t count, int64_t *dst) {
    if (src == nullptr || dst == nullptr || count < 0) {
        return fail(D41F_ERR_INVALID, "host read_i64: invalid argument");
    }
    std::memcpy(dst, src, (size_t)count * sizeof(int64_t));
    return D41F_OK;
}

int32_t host_copy_to_segment(void *dst, const void *src, int64_t bytes) {
    if (src == nullptr || bytes < 0 || (dst == nullptr && bytes > 0)) {
        return fail(D41F_ERR_INVALID, "host copy_to_segment: invalid argument");
    }
    std::memcpy(dst, src, (size_t)bytes);
    return D41F_OK;
}

int32_t host_copy_from_segment(void *dst, const void *src, int64_t bytes) {
    if (dst == nullptr || src == nullptr || bytes < 0) {
        return fail(D41F_ERR_INVALID, "host copy_from_segment: invalid argument");
    }
    std::memcpy(dst, src, (size_t)bytes);
    return D41F_OK;
}

int32_t host_sync(void *stream) {
    (void)stream;
    return D41F_OK;
}

int32_t host_pattern_fill(void *base, int64_t bytes, int32_t rank, int32_t round) {
    if (base == nullptr || bytes <= 0 || bytes % 8 != 0) {
        return fail(D41F_ERR_INVALID,
                    "host pattern_fill: segment of %lld bytes is not a whole number of 8-byte "
                    "words",
                    (long long)bytes);
    }
    uint64_t *words = static_cast<uint64_t *>(base);
    for (int64_t i = 0; i < bytes / 8; ++i) {
        words[i] = d41f_ep_pattern_word(rank, round, i);
    }
    return D41F_OK;
}

int32_t host_pattern_check(const int64_t *ptrs, int32_t num_ranks, int64_t bytes, int32_t round,
                           int32_t *bad_rank, int64_t *bad_offset, uint64_t *expected,
                           uint64_t *actual) {
    if (ptrs == nullptr || bad_rank == nullptr || bad_offset == nullptr || expected == nullptr ||
        actual == nullptr) {
        return fail(D41F_ERR_INVALID, "host pattern_check: invalid argument");
    }
    *bad_rank = -1;
    *bad_offset = -1;
    for (int32_t rank = 0; rank < num_ranks; ++rank) {
        const uint64_t *words = (const uint64_t *)(uintptr_t)ptrs[rank];
        for (int64_t i = 0; i < bytes / 8; ++i) {
            const uint64_t want = d41f_ep_pattern_word(rank, round, i);
            if (words[i] != want) {
                *bad_rank = rank;
                *bad_offset = i * 8;
                *expected = want;
                *actual = words[i];
                return D41F_ERR_BACKEND;
            }
        }
    }
    return D41F_OK;
}

int32_t host_dispatch_rows(const d41f_ep_backend *self, const d41f_ep_dispatch_job *job,
                           void *stream) {
    (void)self;
    (void)stream;
    const d41f_ep_layout &layout = job->layout;
    const int64_t my_base = job->ptrs[job->rank];
    const int32_t *plan_dst =
        (const int32_t *)(uintptr_t)(my_base + layout.plan_dst_offset);
    const int32_t *plan_row =
        (const int32_t *)(uintptr_t)(my_base + layout.plan_row_offset);
    const int32_t items = job->num_tokens * job->num_topk;
    for (int32_t item = 0; item < items; ++item) {
        const int32_t dst = plan_dst[item];
        if (dst < 0) {
            continue;
        }
        const int32_t row = plan_row[item];
        if (dst >= job->num_ranks || row < 0 || row >= (int32_t)layout.capacity_rows) {
            return fail(D41F_ERR_INVALID,
                        "host dispatch: plan item %d has dst %d row %d, outside rank 0..%d and row "
                        "0..%lld",
                        (int)item, (int)dst, (int)row, (int)job->num_ranks - 1,
                        (long long)layout.capacity_rows - 1);
        }
        const int32_t token = item / job->num_topk;
        const int32_t slot = item % job->num_topk;
        const int64_t dst_base = job->ptrs[dst];
        d41f_ep_row_meta *meta =
            (d41f_ep_row_meta *)(uintptr_t)d41f_ep_meta_ptr(dst_base, &layout, row);
        d41f_ep_meta_store(meta, &layout, job->rank, token, slot,
                           (int32_t)job->topk_idx[item], job->topk_weights[item]);
        float *dst_row = (float *)(uintptr_t)d41f_ep_row_ptr(dst_base, &layout, row);
        std::memcpy(dst_row, job->x + (int64_t)token * layout.hidden, (size_t)layout.row_stride);
    }
    return D41F_OK;
}

int32_t host_combine_clear(const d41f_ep_backend *self, const d41f_ep_combine_job *job) {
    (void)self;
    const d41f_ep_layout &layout = job->layout;
    void *flags = (void *)(uintptr_t)(job->ptrs[job->rank] + layout.combine_flags_offset);
    std::memset(flags, 0,
                (size_t)(layout.max_tokens_per_rank * layout.num_ranks * (int64_t)sizeof(int32_t)));
    return D41F_OK;
}

int32_t host_combine_scatter(const d41f_ep_backend *self, const d41f_ep_combine_job *job,
                             void *stream) {
    (void)self;
    (void)stream;
    const d41f_ep_layout &layout = job->layout;
    const int64_t my_base = job->ptrs[job->rank];
    const int32_t *counts = (const int32_t *)(uintptr_t)(my_base + layout.counts_offset);
    const int32_t *offsets = (const int32_t *)(uintptr_t)(my_base + layout.offsets_offset);
    const int32_t local_experts = (int32_t)layout.num_local_experts;
    const int32_t hidden = (int32_t)layout.hidden;

    /* One key per (source rank, source token). A key's partial is the sum of
     * its rows on THIS rank in ascending row order -- the reference's expanded
     * order -- and is written into the source rank's slot for this rank. Only
     * one rank writes a given slot, so no atomics and no ordering race. */
    std::vector<float> partial((size_t)hidden, 0.0f);
    for (int32_t src = 0; src < job->num_ranks; ++src) {
        for (int32_t token = 0; token < (int32_t)layout.max_tokens_per_rank; ++token) {
            bool has_rows = false;
            std::fill(partial.begin(), partial.end(), 0.0f);
            for (int32_t expert = 0; expert < local_experts; ++expert) {
                const int32_t count = counts[expert];
                const int32_t start = offsets[expert];
                for (int32_t slot = 0; slot < count; ++slot) {
                    const int32_t row = start + slot;
                    const d41f_ep_row_meta *meta =
                        (const d41f_ep_row_meta *)(uintptr_t)d41f_ep_meta_ptr(my_base, &layout, row);
                    if ((int32_t)meta->src_rank != src || (int32_t)meta->token != token) {
                        continue;
                    }
                    const float *values;
                    if (job->expert_out != nullptr) {
                        values = job->expert_out + (int64_t)row * hidden;
                    } else {
                        values = (const float *)(uintptr_t)d41f_ep_row_ptr(my_base, &layout, row);
                    }
                    for (int32_t h = 0; h < hidden; ++h) {
                        partial[(size_t)h] = D41F_EP_ADD(partial[(size_t)h], values[h]);
                    }
                    has_rows = true;
                }
            }
            if (!has_rows) {
                continue;
            }
            float *dst = (float *)(uintptr_t)d41f_ep_combine_ptr(job->ptrs[src], &layout, token,
                                                                 job->rank);
            std::memcpy(dst, partial.data(), (size_t)hidden * sizeof(float));
            int32_t *flag = (int32_t *)(uintptr_t)d41f_ep_combine_flag_ptr(job->ptrs[src], &layout,
                                                                           token, job->rank);
            *flag = 1;
        }
    }
    return D41F_OK;
}

int32_t host_combine_reduce(const d41f_ep_backend *self, const d41f_ep_combine_job *job,
                            void *stream) {
    (void)self;
    (void)stream;
    const d41f_ep_layout &layout = job->layout;
    const int64_t my_base = job->ptrs[job->rank];
    const int32_t *flags = (const int32_t *)(uintptr_t)(my_base + layout.combine_flags_offset);
    const int32_t hidden = (int32_t)layout.hidden;
    for (int32_t token = 0; token < job->num_tokens; ++token) {
        for (int32_t h = 0; h < hidden; ++h) {
            job->y[(int64_t)token * hidden + h] =
                d41f_ep_reduce_element(my_base, &layout, flags, job->bias, token, h);
        }
    }
    return D41F_OK;
}

const d41f_ep_backend kHostBackend = {
    D41F_EP_MODE_HOST,
    host_select_device,
    host_segment_alloc,
    host_segment_free,
    host_handle_get,
    host_handle_open,
    host_handle_close,
    host_read_i64,
    host_copy_to_segment,
    host_copy_from_segment,
    host_sync,
    host_pattern_fill,
    host_pattern_check,
    host_dispatch_rows,
    host_combine_clear,
    host_combine_scatter,
    host_combine_reduce,
};

} // namespace

const d41f_ep_backend *d41f_ep_host_backend(void) { return &kHostBackend; }

#endif /* mock build only */
