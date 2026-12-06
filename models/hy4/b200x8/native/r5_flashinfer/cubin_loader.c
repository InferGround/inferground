#include <stddef.h>
#include <stdio.h>
#include <string.h>

typedef void (*r5_fmha_cubin_callback)(const char *, const char *);
typedef void (*r5_fmha_set_callback)(r5_fmha_cubin_callback);
typedef void (*r5_fmha_set_current)(const char *, int);

struct r5_fmha_cubin {
    const char *path;
    const char *sha256;
    const char *data;
    int bytes;
};

static const struct r5_fmha_cubin *cubin_images;
static size_t cubin_count;
static r5_fmha_set_current set_cubin;
static _Thread_local int is_owner;
static _Thread_local unsigned cubin_hits;
static _Thread_local unsigned cubin_misses;

static void supply_cubin(const char *path, const char *sha256) {
    if (is_owner && path && sha256) {
        for (size_t i = 0; i < cubin_count; ++i) {
            const struct r5_fmha_cubin *image = &cubin_images[i];
            if (!strcmp(path, image->path) && !strcmp(sha256, image->sha256)) {
                ++cubin_hits;
                set_cubin(image->data, image->bytes);
                return;
            }
        }
    }
    ++cubin_misses;
    fprintf(stderr, "R5_FLASHINFER_CUBIN_MISS path=%.512s sha256=%.64s\n",
            path ? path : "(null)", sha256 ? sha256 : "(null)");
    /* Clear the upstream thread-local cubin so a miss cannot replay a prior image. */
    set_cubin("", 0);
}

/* Bind once before use, with process-lifetime, SHA-256 checked image storage. */
int r5_fmha_register_cubins(r5_fmha_set_callback set_callback, r5_fmha_set_current set_current,
                            const struct r5_fmha_cubin *images, size_t count) {
    if (set_cubin || !set_callback || !set_current || !images || !count) return -1;
    for (size_t i = 0; i < count; ++i) {
        const struct r5_fmha_cubin *image = &images[i];
        if (!image->path || !*image->path || !image->sha256 || strlen(image->sha256) != 64 ||
            !image->data || image->bytes <= 0) {
            return -1;
        }
    }
    cubin_images = images;
    cubin_count = count;
    set_cubin = set_current;
    is_owner = 1;
    set_callback(supply_cubin);
    return 0;
}

unsigned r5_fmha_cubin_hits(void) { return cubin_hits; }
unsigned r5_fmha_cubin_misses(void) { return cubin_misses; }
