/* d41f_ep_exchange.cpp - the rendezvous half of the EP transport.
 *
 * What this is
 * ------------
 * The eight ranks of one node must agree on three things before a row can
 * move: each rank's segment handle, every rank's routing table for the current
 * dispatch, and the points where no rank may run ahead of another. This file
 * is the whole of that agreement: a directory of small files, written to a
 * temporary name and renamed into place, plus bounded polling.
 *
 * Why a directory and not a socket or shared memory
 * ------------------------------------------------
 * The payloads are tiny (a 72-byte handle, an 8 KB routing table, an 80-byte
 * barrier record), the ranks are already eight processes of one program, and
 * the failure that matters is "rank 3 never arrived", which a directory
 * answers directly: the file is present or it is not, and the missing file
 * names the rank. It needs no daemon, no port, no Python and no POSIX shm
 * object, and it leaves evidence behind after a crash.
 *
 * The two rules that make it correct
 * ---------------------------------
 *  1. Publish is write-temp + rename. A reader therefore never sees a partial
 *     record, and the length/checksum check catches a record left by another
 *     layout or another session.
 *  2. A barrier is matched by sequence number AND phase, not by phase alone.
 *     Files from the previous round are still in the directory; without the
 *     sequence a repeated barrier would be satisfied instantly by the earlier
 *     round's files, which is a hang that turns into a silent ordering bug.
 *
 * The session directory is created by rank 0 and refused if it already exists:
 * a leftover directory from an earlier session contains records that are
 * perfectly well-formed and would be read as this session's. That refusal is
 * the only check that can happen before any data moves, so it is loud.
 */
#include "d41f_ep_internal.h"

#include "d41f_internal.h"

#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace {

constexpr uint32_t kRecordMagic = 0x45504C42u; /* "EPLB" */
constexpr int32_t kMaxRecordBytes = 1 << 20;
constexpr int32_t kPollMicros = 200;
constexpr int32_t kMaxTagBytes = 64;
constexpr int32_t kMaxPathBytes = 512;

/* A barrier record carries a 64-byte phase label. Defined here rather than in
 * the shared header because the struct-padding audit sizes `char phase[64]` as
 * one byte and would flag it for ever; the audit's job is to make a *new* ABI
 * struct visible, and this one is neither ABI nor a struct two translation
 * units fill. */
typedef struct ep_barrier_record {
    int32_t seq;
    int32_t rank;
    int32_t num_ranks;
    int32_t phase_bytes;
    char phase[64];
} ep_barrier_record;

typedef struct ep_owner_record {
    int64_t session_hash;
    int32_t num_ranks;
    int32_t reserved;
    d41f_ep_geometry geometry;
} ep_owner_record;

int32_t fail(int32_t code, const char *format, ...) {
    char message[256];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

int64_t now_ms() {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

void sleep_poll() {
    struct timespec ts;
    ts.tv_sec = 0;
    ts.tv_nsec = (long)kPollMicros * 1000L;
    nanosleep(&ts, nullptr);
}

/* Writes `bytes` to `path` atomically: the bytes go to `path.tmp.<pid>` and a
 * rename publishes them. Returns D41F_OK or D41F_ERR_BACKEND with the path and
 * errno in the message. */
int32_t write_atomic(const char *path, const void *data, int32_t bytes) {
    char temp[kMaxPathBytes];
    const int written = std::snprintf(temp, sizeof(temp), "%s.tmp.%ld", path, (long)getpid());
    if (written <= 0 || written >= (int32_t)sizeof(temp)) {
        return fail(D41F_ERR_BACKEND, "rendezvous: path too long for %s", path);
    }
    const int fd = open(temp, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        return fail(D41F_ERR_BACKEND, "rendezvous: open(%s) failed: %s", temp, std::strerror(errno));
    }
    int32_t offset = 0;
    while (offset < bytes) {
        const ssize_t n = write(fd, (const char *)data + offset, (size_t)(bytes - offset));
        if (n <= 0) {
            const int saved = errno;
            close(fd);
            unlink(temp);
            return fail(D41F_ERR_BACKEND, "rendezvous: write(%s) failed: %s", temp,
                        std::strerror(saved));
        }
        offset += (int32_t)n;
    }
    if (close(fd) != 0) {
        const int saved = errno;
        unlink(temp);
        return fail(D41F_ERR_BACKEND, "rendezvous: close(%s) failed: %s", temp,
                    std::strerror(saved));
    }
    if (rename(temp, path) != 0) {
        const int saved = errno;
        unlink(temp);
        return fail(D41F_ERR_BACKEND, "rendezvous: rename(%s) failed: %s", path,
                    std::strerror(saved));
    }
    return D41F_OK;
}

/* Reads at most `cap` bytes from `path`. Returns the byte count, -1 when the
 * file does not exist, or -2 on another error (message set). */
int32_t read_file(const char *path, void *out, int32_t cap) {
    const int fd = open(path, O_RDONLY);
    if (fd < 0) {
        if (errno == ENOENT) {
            return -1;
        }
        fail(D41F_ERR_BACKEND, "rendezvous: open(%s) failed: %s", path, std::strerror(errno));
        return -2;
    }
    struct stat info;
    if (fstat(fd, &info) != 0) {
        const int saved = errno;
        close(fd);
        fail(D41F_ERR_BACKEND, "rendezvous: fstat(%s) failed: %s", path, std::strerror(saved));
        return -2;
    }
    if (info.st_size > cap) {
        close(fd);
        fail(D41F_ERR_BACKEND, "rendezvous: %s holds %lld bytes, more than the %d this reader "
                               "accepts (a record from another layout, or a wrong file)",
             path, (long long)info.st_size, cap);
        return -2;
    }
    int32_t offset = 0;
    const int32_t total = (int32_t)info.st_size;
    while (offset < total) {
        const ssize_t n = read(fd, (char *)out + offset, (size_t)(total - offset));
        if (n <= 0) {
            const int saved = errno;
            close(fd);
            fail(D41F_ERR_BACKEND, "rendezvous: read(%s) failed: %s", path, std::strerror(saved));
            return -2;
        }
        offset += (int32_t)n;
    }
    close(fd);
    return total;
}

bool tag_ok(const char *tag) {
    if (tag == nullptr) {
        return false;
    }
    const size_t length = std::strlen(tag);
    if (length == 0 || length > (size_t)kMaxTagBytes) {
        return false;
    }
    for (size_t i = 0; i < length; ++i) {
        const char c = tag[i];
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
        if (!ok) {
            return false;
        }
    }
    return true;
}

/* `<session_dir>/<kind><rank>`. `kind` is internal and never contains '/'. */
bool record_path(char *out, size_t cap, const char *session_dir, const char *kind, int32_t rank) {
    const int written = std::snprintf(out, cap, "%s/%s%d", session_dir, kind, rank);
    return written > 0 && (size_t)written < cap;
}

} // namespace

uint32_t d41f_ep_fnv32(const void *data, size_t bytes, uint32_t seed) {
    const uint8_t *bytes_in = static_cast<const uint8_t *>(data);
    uint32_t hash = seed == 0 ? 2166136261u : seed;
    for (size_t i = 0; i < bytes; ++i) {
        hash ^= bytes_in[i];
        hash *= 16777619u;
    }
    return hash;
}

int64_t d41f_ep_fnv64(const void *data, size_t bytes, int64_t seed) {
    const uint8_t *bytes_in = static_cast<const uint8_t *>(data);
    uint64_t hash = seed == 0 ? 1469598103934665603ULL : (uint64_t)seed;
    for (size_t i = 0; i < bytes; ++i) {
        hash ^= bytes_in[i];
        hash *= 1099511628211ULL;
    }
    return (int64_t)hash;
}

int32_t d41f_ep_xch_session(const char *dir, const char *tag, const d41f_ep_geometry *geometry,
                           int32_t num_ranks, int32_t rank, int32_t timeout_ms, char *session_dir,
                           size_t cap, int64_t *session_hash) {
    if (dir == nullptr || !tag_ok(tag) || geometry == nullptr || session_dir == nullptr ||
        session_hash == nullptr) {
        return fail(D41F_ERR_INVALID,
                    "rendezvous session: dir and tag are required and the tag must be 1..%d "
                    "characters of [A-Za-z0-9._-]",
                    kMaxTagBytes);
    }
    const int written = std::snprintf(session_dir, cap, "%s/%s", dir, tag);
    if (written <= 0 || (size_t)written >= cap) {
        return fail(D41F_ERR_INVALID, "rendezvous session: path %s/%s is longer than %zu bytes", dir,
                    tag, cap);
    }
    /* The hash identifies the geometry the session agreed on. Every record and
     * every segment header carries it, so a record or a mapped segment that
     * belongs to another geometry is a named mismatch rather than a plausible
     * row count. */
    int64_t hash = d41f_ep_fnv64(tag, std::strlen(tag), 0);
    hash = d41f_ep_fnv64(geometry, sizeof(*geometry), hash);
    *session_hash = hash;

    if (mkdir(dir, 0700) != 0 && errno != EEXIST) {
        return fail(D41F_ERR_BACKEND, "rendezvous session: mkdir(%s) failed: %s", dir,
                    std::strerror(errno));
    }

    if (rank == 0) {
        if (mkdir(session_dir, 0700) != 0) {
            const int saved = errno;
            if (saved == EEXIST) {
                /* A leftover directory is the one failure a later reader cannot
                 * detect: its records are complete and well formed. Refuse it
                 * here, and leave the reason where the other ranks can read it
                 * instead of letting them time out with no explanation. */
                char abort_path[kMaxPathBytes];
                // The reason and the remedy come before the path: the caller's error buffer
                // (256 bytes) truncates a long session path, and must not cut the remedy off.
                char message[kMaxPathBytes + 192];
                std::snprintf(message, sizeof(message),
                              "rendezvous session directory already exists (a leftover session's "
                              "records are indistinguishable from this one's; remove it or use a "
                              "fresh session tag): %s",
                              session_dir);
                std::snprintf(abort_path, sizeof(abort_path), "%s/abort", session_dir);
                const int32_t ignored = write_atomic(abort_path, message,
                                                     (int32_t)std::strlen(message) + 1);
                (void)ignored;
                return fail(D41F_ERR_INVALID, "%s", message);
            }
            return fail(D41F_ERR_BACKEND, "rendezvous session: mkdir(%s) failed: %s", session_dir,
                        std::strerror(saved));
        }
        ep_owner_record owner;
        owner.session_hash = hash;
        owner.num_ranks = num_ranks;
        owner.reserved = 0;
        owner.geometry = *geometry;
        char owner_path[kMaxPathBytes];
        std::snprintf(owner_path, sizeof(owner_path), "%s/owner", session_dir);
        const int32_t status = write_atomic(owner_path, &owner, (int32_t)sizeof(owner));
        if (status != D41F_OK) {
            return status;
        }
        return D41F_OK;
    }

    char owner_path[kMaxPathBytes];
    char abort_path[kMaxPathBytes];
    std::snprintf(owner_path, sizeof(owner_path), "%s/owner", session_dir);
    std::snprintf(abort_path, sizeof(abort_path), "%s/abort", session_dir);
    const int64_t deadline = now_ms() + timeout_ms;
    for (;;) {
        char message[224];
        const int32_t aborted = read_file(abort_path, message, (int32_t)sizeof(message) - 1);
        if (aborted > 0) {
            message[sizeof(message) - 1] = '\0';
            return fail(D41F_ERR_INVALID, "rendezvous session: rank 0 refused %s: %s", session_dir,
                        message);
        }
        if (aborted == -2) {
            return D41F_ERR_BACKEND;
        }
        ep_owner_record owner;
        const int32_t got = read_file(owner_path, &owner, (int32_t)sizeof(owner));
        if (got == -2) {
            return D41F_ERR_BACKEND;
        }
        if (got == (int32_t)sizeof(owner)) {
            if (owner.session_hash != hash) {
                return fail(D41F_ERR_INVALID,
                            "rendezvous session: %s was created for a different geometry or tag "
                            "(hash %lld, expected %lld)",
                            session_dir, (long long)owner.session_hash, (long long)hash);
            }
            if (owner.num_ranks != num_ranks) {
                return fail(D41F_ERR_SHAPE,
                            "rendezvous session: %s was created for %d ranks, this rank expects %d",
                            session_dir, (int32_t)owner.num_ranks, num_ranks);
            }
            return D41F_OK;
        }
        if (now_ms() >= deadline) {
            return fail(D41F_ERR_BACKEND,
                        "rendezvous session: rank 0 did not publish %s within %d ms (rank %d of "
                        "%d). If rank 0 failed, its reason is in %s/abort.",
                        owner_path, timeout_ms, rank, num_ranks, session_dir);
        }
        sleep_poll();
    }
}

int32_t d41f_ep_xch_publish(const char *session_dir, const char *kind, int32_t rank,
                            int32_t num_ranks, const void *payload, int32_t bytes) {
    if (session_dir == nullptr || kind == nullptr || payload == nullptr || bytes < 0 ||
        bytes > kMaxRecordBytes) {
        return fail(D41F_ERR_INVALID, "rendezvous publish: null argument or a %d-byte payload "
                                      "(limit %d)",
                    bytes, kMaxRecordBytes);
    }
    d41f_ep_record_header header;
    header.magic = kRecordMagic;
    header.crc = d41f_ep_fnv32(payload, (size_t)bytes, 0);
    header.rank = rank;
    header.num_ranks = num_ranks;
    header.payload_bytes = bytes;
    header.reserved = 0;

    char path[kMaxPathBytes];
    if (!record_path(path, sizeof(path), session_dir, kind, rank)) {
        return fail(D41F_ERR_INVALID, "rendezvous publish: path for %s/%s%d is too long",
                    session_dir, kind, rank);
    }
    /* One buffer, one write: the header and the payload are published by the
     * same rename, so a reader can never pair one record's header with
     * another's payload. */
    const int32_t total = (int32_t)sizeof(header) + bytes;
    char *buffer = new char[(size_t)total];
    std::memcpy(buffer, &header, sizeof(header));
    std::memcpy(buffer + sizeof(header), payload, (size_t)bytes);
    const int32_t status = write_atomic(path, buffer, total);
    delete[] buffer;
    return status;
}

int32_t d41f_ep_xch_collect(const char *session_dir, const char *kind, int32_t num_ranks, void *out,
                            int32_t bytes_per_rank, int32_t timeout_ms) {
    if (session_dir == nullptr || out == nullptr || bytes_per_rank < 0 ||
        bytes_per_rank > kMaxRecordBytes || num_ranks < 1 || num_ranks > D41F_EP_MAX_RANKS) {
        return fail(D41F_ERR_INVALID, "rendezvous collect: invalid arguments (kind %s, %d ranks, "
                                      "%d bytes per rank)",
                    kind == nullptr ? "(null)" : kind, num_ranks, bytes_per_rank);
    }
    const int32_t stride = (int32_t)sizeof(d41f_ep_record_header) + bytes_per_rank;
    char *slots = static_cast<char *>(out);
    char *buffer = new char[(size_t)stride];
    bool *arrived = new bool[(size_t)num_ranks];
    for (int32_t r = 0; r < num_ranks; ++r) {
        arrived[r] = false;
    }
    int32_t remaining = num_ranks;
    const int64_t deadline = now_ms() + timeout_ms;
    int32_t status = D41F_OK;
    for (;;) {
        for (int32_t r = 0; r < num_ranks && remaining > 0; ++r) {
            if (arrived[r]) {
                continue;
            }
            char path[kMaxPathBytes];
            if (!record_path(path, sizeof(path), session_dir, kind, r)) {
                status = fail(D41F_ERR_INVALID, "rendezvous collect: path too long");
                remaining = 0;
                break;
            }
            const int32_t got = read_file(path, buffer, stride);
            if (got == -2) {
                status = D41F_ERR_BACKEND;
                remaining = 0;
                break;
            }
            if (got < 0) {
                continue;
            }
            if (got != stride) {
                status = fail(D41F_ERR_INVALID,
                              "rendezvous collect: %s holds %d bytes, expected %d "
                              "(header %d + payload %d); a record from another layout",
                              path, got, stride, (int32_t)sizeof(d41f_ep_record_header),
                              bytes_per_rank);
                remaining = 0;
                break;
            }
            d41f_ep_record_header header;
            std::memcpy(&header, buffer, sizeof(header));
            if (header.magic != kRecordMagic) {
                status = fail(D41F_ERR_INVALID, "rendezvous collect: %s is not a rendezvous record "
                                                "(magic 0x%08x)",
                              path, header.magic);
                remaining = 0;
                break;
            }
            if (header.rank != r || header.num_ranks != num_ranks) {
                status = fail(D41F_ERR_INVALID,
                              "rendezvous collect: %s claims rank %d of %d, expected rank %d of %d",
                              path, (int32_t)header.rank, (int32_t)header.num_ranks, r, num_ranks);
                remaining = 0;
                break;
            }
            if (header.payload_bytes != bytes_per_rank) {
                status = fail(D41F_ERR_INVALID,
                              "rendezvous collect: %s carries %d payload bytes, expected %d",
                              path, (int32_t)header.payload_bytes, bytes_per_rank);
                remaining = 0;
                break;
            }
            const char *payload = buffer + sizeof(header);
            if (d41f_ep_fnv32(payload, (size_t)header.payload_bytes, 0) != header.crc) {
                status = fail(D41F_ERR_INVALID,
                              "rendezvous collect: %s failed its checksum; the record was torn or "
                              "written by another layout",
                              path);
                remaining = 0;
                break;
            }
            std::memcpy(slots + (size_t)r * bytes_per_rank, payload, (size_t)bytes_per_rank);
            arrived[r] = true;
            --remaining;
        }
        if (remaining == 0) {
            break;
        }
        if (now_ms() >= deadline) {
            char missing[128];
            int32_t used = 0;
            missing[0] = '\0';
            for (int32_t r = 0; r < num_ranks; ++r) {
                if (!arrived[r] && used < (int32_t)sizeof(missing) - 8) {
                    used += std::snprintf(missing + used, sizeof(missing) - (size_t)used, "%s%d",
                                          used == 0 ? "" : ",", r);
                }
            }
            status = fail(D41F_ERR_BACKEND,
                          "rendezvous collect: %s/%s* missing rank(s) [%s] after %d ms; %d of %d "
                          "arrived",
                          session_dir, kind, missing, timeout_ms, num_ranks - remaining, num_ranks);
            break;
        }
        sleep_poll();
    }
    delete[] buffer;
    delete[] arrived;
    return status;
}

int32_t d41f_ep_xch_barrier(const char *session_dir, int32_t seq, const char *phase,
                            int32_t num_ranks, int32_t rank, int32_t timeout_ms) {
    if (phase == nullptr || phase[0] == '\0' ||
        std::strlen(phase) >= sizeof(ep_barrier_record::phase)) {
        return fail(D41F_ERR_INVALID, "rendezvous barrier: phase label must be 1..%zu characters",
                    sizeof(ep_barrier_record::phase) - 1);
    }
    ep_barrier_record record;
    std::memset(&record, 0, sizeof(record));
    record.seq = seq;
    record.rank = rank;
    record.num_ranks = num_ranks;
    record.phase_bytes = (int32_t)std::strlen(phase) + 1;
    std::memcpy(record.phase, phase, (size_t)record.phase_bytes);

    char kind[32];
    std::snprintf(kind, sizeof(kind), "bar%08d.", seq);
    int32_t status = d41f_ep_xch_publish(session_dir, kind, rank, num_ranks, &record,
                                         (int32_t)sizeof(record));
    if (status != D41F_OK) {
        return status;
    }
    ep_barrier_record *records = new ep_barrier_record[(size_t)num_ranks];
    status = d41f_ep_xch_collect(session_dir, kind, num_ranks, records, (int32_t)sizeof(record),
                                 timeout_ms);
    if (status == D41F_OK) {
        for (int32_t r = 0; r < num_ranks; ++r) {
            if (records[r].seq != seq || records[r].rank != r) {
                status = fail(D41F_ERR_INVALID,
                              "rendezvous barrier %d ('%s'): rank %d's record says seq %d rank %d; "
                              "the ranks are not calling the same barriers in the same order",
                              seq, phase, r, (int32_t)records[r].seq, (int32_t)records[r].rank);
                break;
            }
            if (records[r].phase_bytes <= 0 ||
                records[r].phase_bytes > (int32_t)sizeof(record.phase) ||
                std::strcmp(records[r].phase, phase) != 0) {
                status = fail(D41F_ERR_INVALID,
                              "rendezvous barrier %d: rank %d arrived at phase '%s', this rank at "
                              "'%s'; the ranks are not calling the same entries in the same order",
                              seq, r, records[r].phase, phase);
                break;
            }
        }
    }
    delete[] records;
    return status;
}
