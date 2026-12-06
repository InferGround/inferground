/* ds_vmm_sockpath.h -- host-only AF_UNIX rendezvous path mapping for the VMM
 * pidfd exchange.
 *
 * sun_path holds 108 bytes including the NUL terminator. The A2.4 arm tree
 * (job id + arm + rep + epdir + deepep) makes "<dir>/sock_<rank>" overflow it,
 * and snprintf then silently drops the rank suffix, so every rank binds and
 * connects to the SAME socket path and the fd exchange crosses wires. That is
 * the P0 world8 shipping-default hang (a measured run): the
 * ep8_deepe_default arm's IG_EP_DIR is 101 bytes, the raw path is 108 > 107, and
 * the highest rank blocks forever in accept().
 *
 * Map the rendezvous dir to a fixed short /tmp path that every rank of the same
 * run derives identically, then fail loud if the final path still does not fit.
 * This mirrors DeepEP A1's short_sock_dir
 * (cuda/deepep_a1/deep_ep_host_container.cpp).
 *
 * This header is deliberately free of CUDA so a CPU-only host test can compile
 * and exercise exactly the logic ig_kernels.cu uses.
 */
#ifndef DS_VMM_SOCKPATH_H
#define DS_VMM_SOCKPATH_H

#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>

/* FNV-1a over the rendezvous dir; stable across the ranks of one run. */
static inline uint32_t ds_vmm_fnv1a(const char *s) {
    uint32_t h = 2166136261u;
    for (const unsigned char *p = (const unsigned char *)s; *p != 0; ++p) {
        h = (h ^ (uint32_t)*p) * 16777619u;
    }
    return h;
}

/* Map "dir" to "/tmp/ig-vmm-<fnv8>" (the same for every rank of the run) and
 * create that directory idempotently. Returns 0 after a loud error if the path
 * does not fit outlen or the directory cannot be created. */
static inline int ds_vmm_short_sock_dir(const char *dir, char *out, size_t outlen) {
    if (dir == NULL || out == NULL || outlen == 0) return 0;
    int n = snprintf(out, outlen, "/tmp/ig-vmm-%08x", ds_vmm_fnv1a(dir));
    if (n < 0 || (size_t)n >= outlen) {
        fprintf(stderr, "ig-kernels: ds_vmm_exchange_pidfd: short socket dir too long (%d >= %zu)\n",
                n, outlen);
        return 0;
    }
    if (mkdir(out, 0700) != 0 && errno != EEXIST) {
        fprintf(stderr, "ig-kernels: ds_vmm_exchange_pidfd: mkdir %s: %s\n", out, strerror(errno));
        return 0;
    }
    return 1;
}

/* Build "<sdir>/sock_<rank>" into out (normally sun_path[108]). Returns 0 and
 * prints a loud error instead of silently truncating the rank suffix. */
static inline int ds_vmm_sock_path(const char *sdir, int rank, char *out, size_t outlen) {
    if (sdir == NULL || out == NULL || outlen == 0) return 0;
    int n = snprintf(out, outlen, "%s/sock_%d", sdir, rank);
    if (n < 0 || (size_t)n >= outlen) {
        fprintf(stderr, "ig-kernels: ds_vmm_exchange_pidfd: unix socket path too long (%d >= %zu)\n",
                n, outlen);
        return 0;
    }
    return 1;
}

#endif /* DS_VMM_SOCKPATH_H */
