/* Reuses the native POSIX pidfd transport for one eight-rank MegaMoE workspace. */
#include "native-megamoe-abi.h"

#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/types.h>
#include <thread>
#include <unistd.h>

extern "C" int ds_vmm_exchange_pidfd(int rank, int npes, const char* directory,
                                     pid_t own_pid, int own_fd, int* out_fds);

namespace {
using Clock = std::chrono::steady_clock;
constexpr int ranks = DS_MM_EP_RANKS;
thread_local char error[512];

class Fd {
public:
    explicit Fd(int descriptor) : fd_(descriptor) {}
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    ~Fd() { if (fd_ >= 0) close(fd_); }
    int get() const { return fd_; }

private:
    int fd_;
};

class PeerFds {
public:
    explicit PeerFds(int own_fd) : own_fd_(own_fd) { fds.fill(-1); }
    PeerFds(const PeerFds&) = delete;
    PeerFds& operator=(const PeerFds&) = delete;
    ~PeerFds() {
        for (int rank = 0; rank < ranks; ++rank) {
            const int fd = fds[rank];
            if (fd < 0 || fd == own_fd_) continue;
            close(fd);
            for (int later = rank + 1; later < ranks; ++later)
                if (fds[later] == fd) fds[later] = -1;
        }
    }
    std::array<int, ranks> fds;

private:
    int own_fd_;
};

struct State {
    uint64_t plan_bytes, mapped_bytes;
    int32_t mode, requested, aligned, sms, shared, rank, failed;
    std::array<int32_t, ranks> devices;
};

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

void validate_dir(int fd) {
    struct stat info{};
    check(fd >= 0 && fstat(fd, &info) == 0 && S_ISDIR(info.st_mode)
          && info.st_uid == geteuid() && (info.st_mode & 0777) == 0700,
          "MegaMoE rendezvous requires a fresh mode-0700 directory owned by this uid");
}

void state_name(char (&name)[40], const char* phase, int rank) {
    std::snprintf(name, sizeof(name), "megamoe-%s-%d", phase, rank);
}

void publish(int dir, const char* phase, const State& state) {
    char final_name[40], temp_name[80];
    state_name(final_name, phase, state.rank);
    std::snprintf(temp_name, sizeof(temp_name), "%s.tmp.%ld", final_name, long(getpid()));
    Fd output(openat(dir, temp_name, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600));
    check(output.get() >= 0, "Open exclusive MegaMoE readiness record");
    const bool written = write(output.get(), &state, sizeof(state)) == sizeof(state);
    const bool linked = written && linkat(dir, temp_name, dir, final_name, 0) == 0;
    unlinkat(dir, temp_name, 0);
    check(linked, "Publish MegaMoE readiness record. Each startup needs a fresh directory");
}

void await_peers(int dir, const char* phase, const State& own, Clock::time_point deadline,
                 bool drain_failed_exchange = false) {
    std::array<bool, ranks> done{};
    int waiting = ranks;
    int failed_rank = -1;
    while (waiting) {
        for (int rank = 0; rank < ranks; ++rank) {
            if (done[rank]) continue;
            char name[40];
            state_name(name, phase, rank);
            const int raw = openat(dir, name, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
            if (raw < 0 && errno == ENOENT) continue;
            Fd peer(raw);
            struct stat info{};
            State state{};
            check(raw >= 0 && fstat(raw, &info) == 0 && S_ISREG(info.st_mode)
                  && info.st_uid == geteuid() && info.st_size == sizeof(state)
                  && read(raw, &state, sizeof(state)) == sizeof(state),
                  "Invalid MegaMoE readiness record");
            if (state.failed) failed_rank = rank;
            if (failed_rank >= 0 && !drain_failed_exchange) break;
            check(state.rank == rank && state.plan_bytes == own.plan_bytes
                  && state.mapped_bytes == own.mapped_bytes && state.mode == own.mode
                  && state.requested == own.requested && state.aligned == own.aligned
                  && state.sms == own.sms && state.shared == own.shared && state.devices == own.devices,
                  "MegaMoE ranks disagree on workspace, precision, or device order");
            done[rank] = true;
            --waiting;
        }
        if (!waiting || (failed_rank >= 0 && !drain_failed_exchange)) break;
        check(Clock::now() < deadline, "Timed out waiting for MegaMoE peer readiness");
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (failed_rank >= 0) {
        char reason[100];
        std::snprintf(reason, sizeof(reason), "MegaMoE rank %d failed during %s", failed_rank, phase);
        throw std::runtime_error(reason);
    }
}

const char* map_peers(ds_mm_vmm* owner, const State& state, int own_fd, const PeerFds& peers,
                      void* stream, ds_mm_peer_map* result) {
    if (peers.fds[state.rank] != own_fd) return "Native pidfd transport returned the wrong local FD";
    for (int peer = 0; peer < ranks; ++peer) {
        const int fd = peers.fds[peer];
        if (fd < 0 || fcntl(fd, F_GETFD) < 0) return "Native pidfd transport returned an invalid FD";
        for (int prev = 0; prev < peer; ++prev)
            if (peers.fds[prev] == fd) return "Native pidfd transport returned duplicate FDs";
        if (peer != state.rank &&
            ds_mm_vmm_map_peer(owner, peer, state.devices[peer], fd, state.mapped_bytes))
            return ds_mm_vmm_last_error();
    }
    if (ds_mm_vmm_zero_local(owner, stream) || ds_mm_vmm_complete_zero(owner) ||
        ds_mm_vmm_ready(owner, result))
        return ds_mm_vmm_last_error();
    return nullptr;
}
}  // namespace

extern "C" const char* ds_mm_vmm_join_last_error(void) { return error; }

extern "C" int ds_mm_vmm_join(const ds_mm_plan* plan, int32_t rank, const int32_t* devices,
                               const char* directory, void* stream, int32_t timeout_ms,
                               ds_mm_vmm** owner, ds_mm_peer_map* result) {
    ds_mm_vmm* local = nullptr;
    if (owner) *owner = nullptr;
    if (result) *result = {};
    try {
        check(plan && devices && directory && directory[0] == '/' && std::strlen(directory) < 470
              && stream && owner && result && rank >= 0 && rank < ranks
              && timeout_ms > 0 && timeout_ms <= 300000 && plan->workspace_bytes > 0,
              "Invalid MegaMoE rendezvous arguments");
        const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
        Fd dir(open(directory, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW));
        validate_dir(dir.get());
        State state{plan->workspace_bytes, 0, plan->mode, plan->requested_tokens,
                    plan->aligned_tokens, plan->num_sms, plan->num_shared, rank, 0, {}};
        for (int peer = 0; peer < ranks; ++peer) {
            check(devices[peer] >= 0, "Invalid MegaMoE peer device");
            for (int prev = 0; prev < peer; ++prev)
                check(devices[prev] != devices[peer], "Duplicate MegaMoE peer device");
            state.devices[peer] = devices[peer];
        }
        check(devices[rank] == plan->device, "Local device differs from the ordered EP map");
        int raw_fd = -1;
        state.failed = ds_mm_vmm_create(plan->device, rank, plan->workspace_bytes, &local, &raw_fd,
                                         &state.mapped_bytes);
        Fd own_fd(raw_fd);
        publish(dir.get(), "prepared", state);
        check(!state.failed, ds_mm_vmm_last_error());
        await_peers(dir.get(), "prepared", state, deadline);
        PeerFds peers(own_fd.get());
        state.failed = !ds_vmm_exchange_pidfd(rank, ranks, directory, getpid(), own_fd.get(),
                                             peers.fds.data());
        publish(dir.get(), "exchanged", state);
        // Keep every exporting FD live until every peer has finished pidfd_getfd.
        await_peers(dir.get(), "exchanged", state, deadline, true);
        ds_mm_peer_map map{};
        const char* failure = map_peers(local, state, own_fd.get(), peers, stream, &map);
        state.failed = failure != nullptr;
        publish(dir.get(), "mapped", state);
        check(!failure, failure);
        await_peers(dir.get(), "mapped", state, deadline);
        *owner = local;
        *result = map;
        return 0;
    } catch (const std::exception& exception) {
        std::snprintf(error, sizeof(error), "%s", exception.what());
    } catch (...) {
        std::snprintf(error, sizeof(error), "Unknown MegaMoE workspace rendezvous failure");
    }
    if (local && ds_mm_vmm_close(local)) *owner = local;
    return 1;
}
