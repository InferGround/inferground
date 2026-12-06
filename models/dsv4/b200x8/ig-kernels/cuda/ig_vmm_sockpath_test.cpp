/* ig_vmm_sockpath_test.cpp -- CPU-only host unit test for the VMM pidfd
 * rendezvous path mapping (cuda/ds_vmm_sockpath.h).
 *
 * Regression gate for the P0 world8 shipping-default hang (job
 * a measured run): a 101 B IG_EP_DIR made "<dir>/sock_<rank>" 108 B, so
 * the old bare snprintf into sun_path[108] dropped the rank suffix and all 8
 * ranks collided on one socket.
 *
 * Checks:
 *   - the raw (unmapped) 101 B dir overflows sun_path and truncates to one path;
 *   - the mapped /tmp/ig-vmm-<fnv> path fits, keeps the rank suffix, and gives
 *     the 8 ranks of one run 8 distinct paths;
 *   - the mapping is deterministic (same dir -> same short dir) and distinct
 *     across dir lengths;
 *   - a 100 B dir still works;
 *   - ds_vmm_sock_path / ds_vmm_short_sock_dir fail loud (return 0) instead of
 *     silently truncating when the output buffer is too small.
 *
 * Exit code 0 and the final line "VMM_SOCKPATH_CPU_OK" mean every check passed.
 */
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <unistd.h>

#include "ds_vmm_sockpath.h"

namespace {

constexpr int kNpes = 8;
constexpr size_t kSunPath = 108;         /* sizeof(sockaddr_un::sun_path) */
constexpr size_t kMaxPathStr = kSunPath - 1;

int g_checks = 0;
int g_failures = 0;

void check(bool condition, const char *what) {
    ++g_checks;
    if (condition) {
        printf("  ok   %s\n", what);
    } else {
        ++g_failures;
        printf("  FAIL %s\n", what);
    }
}

/* A dir whose total string length is exactly total_len and ends in "/epdir". */
std::string make_dir(size_t total_len) {
    const std::string head = "/tmp";
    const std::string tail = "/epdir";
    const size_t fill = total_len - head.size() - 1 - tail.size();
    return head + "/" + std::string(fill, 'a') + tail;
}

/* Old code semantics: snprintf(dst, 108, "%s/sock_%d", dir, rank). */
std::string raw_sock_path(const std::string &dir, int rank) {
    char buf[kSunPath];
    snprintf(buf, sizeof(buf), "%s/sock_%d", dir.c_str(), rank);
    return std::string(buf);
}

void test_trigger_and_fix_101() {
    printf("[dir=101 trigger + fix]\n");
    const std::string dir = make_dir(101);
    check(dir.size() == 101, "constructed dir is 101 bytes");

    /* The pre-fix behavior: every rank truncates to the same ".../sock_" path. */
    std::set<std::string> raw_owners;
    for (int r = 0; r < kNpes; ++r) {
        const std::string raw = raw_sock_path(dir, r);
        check(raw.size() == kMaxPathStr, "raw 101 B path is truncated to 107 bytes");
        raw_owners.insert(raw);
    }
    check(raw_owners.size() == 1, "raw 101 B path collapses all 8 ranks onto one socket");

    /* The fix: one short dir, 8 distinct rank sockets. */
    char sdir[64];
    check(ds_vmm_short_sock_dir(dir.c_str(), sdir, sizeof(sdir)) == 1,
          "short sock dir mapping succeeds");
    check(std::strncmp(sdir, "/tmp/ig-vmm-", 12) == 0, "short dir has the /tmp/ig-vmm- prefix");

    std::set<std::string> fixed_owners;
    for (int r = 0; r < kNpes; ++r) {
        char p[kSunPath];
        check(ds_vmm_sock_path(sdir, r, p, sizeof(p)) == 1, "mapped rank path builds");
        check(std::strlen(p) < kSunPath, "mapped rank path fits sun_path");
        const std::string want = std::string(sdir) + "/sock_" + std::to_string(r);
        check(std::string(p) == want, "mapped rank path keeps the rank suffix");
        fixed_owners.insert(std::string(p));
    }
    check(fixed_owners.size() == kNpes, "mapped 101 B dir gives 8 distinct rank sockets");

    /* Deterministic rendezvous: same dir -> same short dir. */
    char again[64];
    check(ds_vmm_short_sock_dir(dir.c_str(), again, sizeof(again)) == 1,
          "short dir mapping is repeatable");
    check(std::strcmp(sdir, again) == 0, "same dir maps to the same short dir");
    check(rmdir(sdir) == 0 || errno == ENOTEMPTY, "short dir is a real directory");
}

void test_control_100() {
    printf("[dir=100 control]\n");
    const std::string dir = make_dir(100);
    check(dir.size() == 100, "constructed dir is 100 bytes");

    char sdir[64];
    check(ds_vmm_short_sock_dir(dir.c_str(), sdir, sizeof(sdir)) == 1,
          "control short sock dir mapping succeeds");

    std::set<std::string> owners;
    for (int r = 0; r < kNpes; ++r) {
        char p[kSunPath];
        check(ds_vmm_sock_path(sdir, r, p, sizeof(p)) == 1, "control rank path builds");
        owners.insert(std::string(p));
    }
    check(owners.size() == kNpes, "control 100 B dir gives 8 distinct rank sockets");

    /* The mapping is length-sensitive: 100 B and 101 B dirs differ. */
    char sdir101[64];
    check(ds_vmm_short_sock_dir(make_dir(101).c_str(), sdir101, sizeof(sdir101)) == 1,
          "101 B short dir builds for the distinctness check");
    check(std::strcmp(sdir, sdir101) != 0, "100 B and 101 B dirs map to different short dirs");
    check(rmdir(sdir) == 0 || errno == ENOTEMPTY, "control short dir is a real directory");
    check(rmdir(sdir101) == 0 || errno == ENOTEMPTY, "101 B short dir is a real directory");
}

void test_fail_loud() {
    printf("[fail loud, no silent truncation]\n");

    /* A short output buffer must be refused, not truncated. */
    char tiny[8];
    check(ds_vmm_short_sock_dir(make_dir(101).c_str(), tiny, sizeof(tiny)) == 0,
          "short dir fails loud when outlen is too small");
    check(ds_vmm_sock_path("/tmp/ig-vmm-12345678", 7, tiny, sizeof(tiny)) == 0,
          "rank path fails loud when outlen is too small");

    /* The sun_path guard: even a valid 108 B buffer refuses an over-long path. */
    char sdir_long[160];
    std::memset(sdir_long, 'b', sizeof(sdir_long) - 1);
    sdir_long[sizeof(sdir_long) - 1] = 0;
    char p[kSunPath];
    check(ds_vmm_sock_path(sdir_long, 7, p, sizeof(p)) == 0,
          "rank path fails loud when it would overflow sun_path");

    /* Rank suffix is kept for the largest supported rank digit width. */
    char wide[kSunPath];
    check(ds_vmm_sock_path("/tmp/ig-vmm-12345678", 31, wide, sizeof(wide)) == 1,
          "two-digit rank path builds");
    check(std::strcmp(wide, "/tmp/ig-vmm-12345678/sock_31") == 0, "two-digit rank suffix intact");
}

void test_hash() {
    printf("[fnv]\n");
    check(ds_vmm_fnv1a("") == 2166136261u, "empty string is the FNV offset basis");
    check(ds_vmm_fnv1a("a") == ds_vmm_fnv1a("a"), "FNV is deterministic");
    check(ds_vmm_fnv1a("a") != ds_vmm_fnv1a("b"), "different inputs hash differently");
}

} // namespace

int main() {
    printf("ds_vmm_sockpath host unit test\n");
    test_trigger_and_fix_101();
    test_control_100();
    test_fail_loud();
    test_hash();
    printf("checks=%d failures=%d\n", g_checks, g_failures);
    if (g_failures == 0) {
        printf("VMM_SOCKPATH_CPU_OK\n");
        return 0;
    }
    printf("VMM_SOCKPATH_CPU_FAIL\n");
    return 1;
}
