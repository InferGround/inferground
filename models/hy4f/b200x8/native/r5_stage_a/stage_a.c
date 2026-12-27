// SPDX-License-Identifier: Apache-2.0
// Hy4f stage A kernel group: the host launch wrapper (stage_a.h). Host code only. The module
// handling is the router group's (native/r5_router/topk.c: cuModuleLoadData, cuModuleGetFunction,
// cuFuncLoad, cuLaunchKernelEx); the launch layout is the one Triton's own launcher uses for these
// cubins, as the export manifest records it. The group's internal build script checks every row of
// PINS, and the image set the export is, against that manifest and the exported files before it builds.
#define _POSIX_C_SOURCE 200809L
#include "stage_a.h"

#include <cuda.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { PRE1, PRE2, POST, SIGMOID, KERNELS };

struct pin {
    const char *file;
    const char *function;
    unsigned grid_y, block_x, shared_bytes;
    int pdl;
    unsigned params; /* runtime parameters; Triton's global and profile scratch pointers follow */
};

/* One row per exported kernel: file, function, grid y, blockDim x (32 * num_warps), shared_bytes,
 * launch_pdl, the number of runtime parameters. */
static const struct pin PINS[KERNELS] = {
    {"ihc_pre_stage1.cubin", "_hy4_ihc_pre_stage1", 24, 256, 128, 0, 3},
    {"ihc_pre_stage2.cubin", "_hy4_ihc_pre_stage2", 6, 128, 0, 0, 6},
    {"ihc_post.cubin", "_hy4_ihc_post_kernel", 6, 128, 0, 0, 4},
    {"sigmoid_mul.cubin", "_fused_sigmoid_mul_kernel", 16, 128, 0, 1, 5},
};

/* The cubin images open accepts: two sets of the same four kernels, one row per kernel in PINS
 * order (file, cubin_bytes, the fnv1a64 of the cubin). The four files of a group must all be one
 * set's. Two sets exist because the line tables changed, not the code:
 *   MEASURED  the export the measured runs loaded: its line tables name the build host's source
 *             paths; the internal stage trees still hold it;
 *   RELEASE   the same kernels exported with their sources named by import path (the release
 *             asset): every section except the debug sections is byte-identical to MEASURED's.
 * The engine pins the same two sets (r5_native_stage_a.rs CUBINS_MEASURED and CUBINS_RELEASE). */
enum { MEASURED, RELEASE, IMAGE_SETS };
static const char *const IMAGE_SET[IMAGE_SETS] = {"MEASURED", "RELEASE"};

struct image {
    const char *file;
    size_t bytes;
    uint64_t fnv1a64;
};

static const struct image IMAGES[IMAGE_SETS][KERNELS] = {
    [MEASURED] = {
        {"ihc_pre_stage1.cubin", 36424, 0x26508fc2f194c36bULL},
        {"ihc_pre_stage2.cubin", 38840, 0x64c0bc2bfce70ed8ULL},
        {"ihc_post.cubin", 21064, 0x596165d98e63785cULL},
        {"sigmoid_mul.cubin", 17816, 0x81b02e2006963d39ULL},
    },
    [RELEASE] = {
        {"ihc_pre_stage1.cubin", 36064, 0x83b2169f0f162365ULL},
        {"ihc_pre_stage2.cubin", 38608, 0x7afbb53d4a141d93ULL},
        {"ihc_post.cubin", 20824, 0x5cd4dfddea3bcfa0ULL},
        {"sigmoid_mul.cubin", 17584, 0x97f9fd28a03d89ebULL},
    },
};

/* Bytes per row (or in total) of every operand. */
#define X_ROW ((size_t)HY4F_STAGE_A_HC_MULT * HY4F_STAGE_A_HIDDEN * 2)
#define HIDDEN_ROW ((size_t)HY4F_STAGE_A_HIDDEN * 2)
#define PART_ROW ((size_t)HY4F_STAGE_A_NSPLIT * HY4F_STAGE_A_PART_STRIDE * 4)
#define POST_ROW ((size_t)HY4F_STAGE_A_HC_MULT * 4)
#define GATE_ROW ((size_t)HY4F_STAGE_A_GATE_WIDTH * 2)
#define HC_FN_BYTES ((size_t)2 * HY4F_STAGE_A_HC_MULT * HY4F_STAGE_A_HC_MULT * HY4F_STAGE_A_HIDDEN * 4)
#define HC_SCALE_BYTES ((size_t)2 * 4)
#define HC_BASE_BYTES ((size_t)2 * HY4F_STAGE_A_HC_MULT * 4)

/* The constexprs the kernels were compiled with: BLOCK_K 1024 over K = 4 * 6144 (NSPLIT tiles),
 * BLOCK_D 1024 over the hidden size, BLOCK_H 1024 over the gate width, PART_STRIDE 1 + 2 * 4. */
_Static_assert(HY4F_STAGE_A_HC_MULT * HY4F_STAGE_A_HIDDEN == HY4F_STAGE_A_NSPLIT * 1024, "NSPLIT");
_Static_assert(HY4F_STAGE_A_HIDDEN % 1024 == 0 && HY4F_STAGE_A_GATE_WIDTH % 1024 == 0, "blocks");
_Static_assert(HY4F_STAGE_A_PART_STRIDE == 1 + 2 * HY4F_STAGE_A_HC_MULT, "PART_STRIDE");

struct hy4f_stage_a {
    CUmodule module[KERNELS];
    CUfunction kernel[KERNELS];
};

static _Thread_local char last_error[512];
/* The image set of the group the calling thread is opening, or opened last (-1: none yet); the
 * host ABI test's stand-in driver checks the images it is handed against it. */
static _Thread_local int open_set = -1;

__attribute__((format(printf, 2, 3))) static int fail(int code, const char *format, ...) {
    va_list args;
    va_start(args, format);
    vsnprintf(last_error, sizeof(last_error), format, args);
    va_end(args);
    return code;
}

static int driver(CUresult rc, const char *what) {
    const char *name = NULL;
    if (cuGetErrorName(rc, &name) != CUDA_SUCCESS || !name) name = "an unknown CUresult";
    return fail((int)rc, "%s returned %d (%s)", what, (int)rc, name);
}

static void release(struct hy4f_stage_a *owner, int count) {
    for (int i = count; i > 0; --i) {
        if (cuModuleUnload(owner->module[i - 1]) != CUDA_SUCCESS) abort();
    }
    free(owner);
}

static uint64_t fnv1a64(const unsigned char *data, size_t bytes) {
    uint64_t hash = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < bytes; ++i) {
        hash ^= data[i];
        hash *= 0x100000001b3ULL;
    }
    return hash;
}

/* Kernel k's cubin, read once from <directory>/<file>: the bytes checked are the bytes loaded. *set
 * is the image set of the group's files read before (-1 for the first): the file must be that set's
 * image of kernel k, or for the first file either set's, and *set becomes the set it is. */
static int read_image(const char *directory, int k, int *set, unsigned char **out) {
    const char *file = PINS[k].file;
    char path[4096];
    const int length = snprintf(path, sizeof(path), "%s/%s", directory, file);
    if (length < 0 || (size_t)length >= sizeof(path))
        return fail(HY4F_STAGE_A_E_ARGUMENT, "the path of %s is too long", file);
    const int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return fail(HY4F_STAGE_A_E_FILE, "%s cannot be opened (errno %d)", path, errno);
    struct stat info;
    unsigned sized = 0; /* the sets whose image of kernel k has the file's size */
    if (fstat(fd, &info) == 0 && S_ISREG(info.st_mode))
        for (int s = 0; s < IMAGE_SETS; ++s)
            if ((*set < 0 || *set == s) && (uint64_t)info.st_size == IMAGES[s][k].bytes) sized |= 1u << s;
    if (!sized) {
        close(fd);
        if (*set >= 0)
            return fail(HY4F_STAGE_A_E_FILE, "%s is not a regular file of %zu bytes (the %s image, the set of the "
                        "group's other cubins)", path, IMAGES[*set][k].bytes, IMAGE_SET[*set]);
        return fail(HY4F_STAGE_A_E_FILE, "%s is not a regular file of %zu (%s) or %zu (%s) bytes", path,
                    IMAGES[MEASURED][k].bytes, IMAGE_SET[MEASURED], IMAGES[RELEASE][k].bytes, IMAGE_SET[RELEASE]);
    }
    const size_t bytes = (size_t)info.st_size;
    unsigned char *image = malloc(bytes);
    if (!image) {
        close(fd);
        return fail(CUDA_ERROR_OUT_OF_MEMORY, "no host memory for %s", path);
    }
    size_t done = 0;
    while (done < bytes) {
        const ssize_t got = read(fd, image + done, bytes - done);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) break;
        done += (size_t)got;
    }
    unsigned char extra;
    const int grew = done == bytes && read(fd, &extra, 1) > 0;
    close(fd);
    if (done != bytes || grew) {
        free(image);
        return fail(HY4F_STAGE_A_E_FILE, "%s changed size while it was read", path);
    }
    const uint64_t hash = fnv1a64(image, bytes);
    for (int s = 0; s < IMAGE_SETS; ++s) {
        if ((sized & (1u << s)) && hash == IMAGES[s][k].fnv1a64) {
            *set = s;
            *out = image;
            return HY4F_STAGE_A_OK;
        }
    }
    free(image);
    return fail(HY4F_STAGE_A_E_IMAGE, "%s has fnv1a64 %016llx, not a pinned image (%s %016llx, %s %016llx)", path,
                (unsigned long long)hash, IMAGE_SET[MEASURED], (unsigned long long)IMAGES[MEASURED][k].fnv1a64,
                IMAGE_SET[RELEASE], (unsigned long long)IMAGES[RELEASE][k].fnv1a64);
}

int hy4f_stage_a_abi(void) { return HY4F_STAGE_A_ABI; }

int hy4f_stage_a_max_rows(void) { return HY4F_STAGE_A_MAX_ROWS; }

const char *hy4f_stage_a_last_error(void) { return last_error; }

int hy4f_stage_a_open(const char *directory, struct hy4f_stage_a **out) {
    last_error[0] = '\0';
    if (!out) return fail(HY4F_STAGE_A_E_ARGUMENT, "a null output slot");
    *out = NULL;
    if (!directory || directory[0] != '/')
        return fail(HY4F_STAGE_A_E_ARGUMENT, "the cubin directory must be an absolute path");
    struct hy4f_stage_a *owner = calloc(1, sizeof(*owner));
    if (!owner) return fail(CUDA_ERROR_OUT_OF_MEMORY, "no host memory for the module table");
    open_set = -1;
    for (int i = 0; i < KERNELS; ++i) {
        unsigned char *image = NULL;
        int rc = read_image(directory, i, &open_set, &image);
        if (rc != HY4F_STAGE_A_OK) {
            release(owner, i);
            return rc;
        }
        CUresult cu = cuModuleLoadData(&owner->module[i], image);
        free(image);
        if (cu != CUDA_SUCCESS) {
            rc = driver(cu, "cuModuleLoadData");
            release(owner, i);
            return rc;
        }
        int threads = 0;
        cu = cuModuleGetFunction(&owner->kernel[i], owner->module[i], PINS[i].function);
        if (cu == CUDA_SUCCESS) cu = cuFuncLoad(owner->kernel[i]);
        if (cu == CUDA_SUCCESS)
            cu = cuFuncGetAttribute(&threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, owner->kernel[i]);
        if (cu != CUDA_SUCCESS) {
            rc = driver(cu, PINS[i].function);
            release(owner, i + 1);
            return rc;
        }
        if (threads < (int)PINS[i].block_x) {
            rc = fail(HY4F_STAGE_A_E_KERNEL, "%s runs at most %d threads per block, not %u",
                      PINS[i].function, threads, PINS[i].block_x);
            release(owner, i + 1);
            return rc;
        }
    }
    *out = owner;
    return HY4F_STAGE_A_OK;
}

void hy4f_stage_a_close(struct hy4f_stage_a *owner) {
    if (owner) release(owner, KERNELS);
}

struct operand {
    const char *name;
    uintptr_t address;
    size_t bytes;
};

static int overlap(const struct operand *a, const struct operand *b) {
    return a->address >= b->address ? a->address - b->address < b->bytes
                                    : b->address - a->address < a->bytes;
}

static int check_call(const struct hy4f_stage_a *owner, const void *stream, int rows) {
    last_error[0] = '\0';
    if (!owner) return fail(HY4F_STAGE_A_E_ARGUMENT, "a null stage A handle");
    if (!stream) return fail(HY4F_STAGE_A_E_STREAM, "a null stream");
    if (rows < 1 || rows > HY4F_STAGE_A_MAX_ROWS)
        return fail(HY4F_STAGE_A_E_ROWS, "rows %d outside 1..%d", rows, HY4F_STAGE_A_MAX_ROWS);
    return HY4F_STAGE_A_OK;
}

/* Non-null, 16-byte aligned, and every output (the operands from first_output on) disjoint from
 * every other operand, except the one in-place pair when both name the same span. */
static int check_operands(const struct operand *ops, int count, int first_output, int inplace_out,
                          int inplace_in) {
    for (int i = 0; i < count; ++i) {
        if (!ops[i].address) return fail(HY4F_STAGE_A_E_NULL, "%s is null", ops[i].name);
        if (ops[i].address % 16)
            return fail(HY4F_STAGE_A_E_ALIGN, "%s is not 16-byte aligned", ops[i].name);
    }
    for (int o = first_output; o < count; ++o) {
        for (int j = 0; j < count; ++j) {
            if (j == o || !overlap(&ops[o], &ops[j])) continue;
            if (o == inplace_out && j == inplace_in && ops[o].address == ops[j].address &&
                ops[o].bytes == ops[j].bytes)
                continue;
            return fail(HY4F_STAGE_A_E_OVERLAP, "%s overlaps %s", ops[o].name, ops[j].name);
        }
    }
    return HY4F_STAGE_A_OK;
}

static int launch(const struct hy4f_stage_a *owner, int k, void *stream, int rows, void **args, unsigned count) {
    const struct pin *pin = &PINS[k];
    if (count != pin->params + 2)
        return fail(HY4F_STAGE_A_E_KERNEL, "%s takes %u parameters, not %u", pin->function, pin->params + 2, count);
    CUlaunchAttribute pdl;
    memset(&pdl, 0, sizeof(pdl));
    pdl.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    pdl.value.programmaticStreamSerializationAllowed = 1;
    CUlaunchConfig config = {
        .gridDimX = (unsigned)rows, .gridDimY = pin->grid_y, .gridDimZ = 1,
        .blockDimX = pin->block_x, .blockDimY = 1, .blockDimZ = 1,
        .sharedMemBytes = pin->shared_bytes, .hStream = (CUstream)stream,
        .attrs = pin->pdl ? &pdl : NULL, .numAttrs = pin->pdl ? 1 : 0,
    };
    const CUresult rc = cuLaunchKernelEx(&config, owner->kernel[k], args, NULL);
    return rc == CUDA_SUCCESS ? HY4F_STAGE_A_OK : driver(rc, pin->function);
}

#define COUNT(a) ((unsigned)(sizeof(a) / sizeof((a)[0])))

int hy4f_stage_a_ihc_pre(const struct hy4f_stage_a *owner, void *stream, const void *x, const void *hc_fn,
                        const void *hc_scale, const void *hc_base, void *part, void *y, void *post, int rows) {
    int rc = check_call(owner, stream, rows);
    if (rc != HY4F_STAGE_A_OK) return rc;
    const size_t n = (size_t)rows;
    const struct operand ops[] = {
        {"x", (uintptr_t)x, n * X_ROW},
        {"hc_fn", (uintptr_t)hc_fn, HC_FN_BYTES},
        {"hc_scale", (uintptr_t)hc_scale, HC_SCALE_BYTES},
        {"hc_base", (uintptr_t)hc_base, HC_BASE_BYTES},
        {"part", (uintptr_t)part, n * PART_ROW},
        {"y", (uintptr_t)y, n * HIDDEN_ROW},
        {"post", (uintptr_t)post, n * POST_ROW},
    };
    rc = check_operands(ops, (int)COUNT(ops), 4, -1, -1);
    if (rc != HY4F_STAGE_A_OK) return rc;
    CUdeviceptr x_ptr = (CUdeviceptr)(uintptr_t)x, fn_ptr = (CUdeviceptr)(uintptr_t)hc_fn;
    CUdeviceptr scale_ptr = (CUdeviceptr)(uintptr_t)hc_scale, base_ptr = (CUdeviceptr)(uintptr_t)hc_base;
    CUdeviceptr part_ptr = (CUdeviceptr)(uintptr_t)part, y_ptr = (CUdeviceptr)(uintptr_t)y;
    CUdeviceptr post_ptr = (CUdeviceptr)(uintptr_t)post, global_scratch = 0, profile_scratch = 0;
    void *stage1[] = {&x_ptr, &fn_ptr, &part_ptr, &global_scratch, &profile_scratch};
    rc = launch(owner, PRE1, stream, rows, stage1, COUNT(stage1));
    if (rc != HY4F_STAGE_A_OK) return rc;
    void *stage2[] = {&x_ptr, &part_ptr, &scale_ptr, &base_ptr, &y_ptr, &post_ptr, &global_scratch, &profile_scratch};
    return launch(owner, PRE2, stream, rows, stage2, COUNT(stage2));
}

int hy4f_stage_a_ihc_post(const struct hy4f_stage_a *owner, void *stream, const void *output,
                         const void *residual, const void *post, void *y, int rows) {
    int rc = check_call(owner, stream, rows);
    if (rc != HY4F_STAGE_A_OK) return rc;
    const size_t n = (size_t)rows;
    const struct operand ops[] = {
        {"output", (uintptr_t)output, n * HIDDEN_ROW},
        {"residual", (uintptr_t)residual, n * X_ROW},
        {"post", (uintptr_t)post, n * POST_ROW},
        {"y", (uintptr_t)y, n * X_ROW},
    };
    rc = check_operands(ops, (int)COUNT(ops), 3, 3, 1);
    if (rc != HY4F_STAGE_A_OK) return rc;
    CUdeviceptr out_ptr = (CUdeviceptr)(uintptr_t)output, res_ptr = (CUdeviceptr)(uintptr_t)residual;
    CUdeviceptr post_ptr = (CUdeviceptr)(uintptr_t)post, y_ptr = (CUdeviceptr)(uintptr_t)y;
    CUdeviceptr global_scratch = 0, profile_scratch = 0;
    void *args[] = {&out_ptr, &res_ptr, &post_ptr, &y_ptr, &global_scratch, &profile_scratch};
    return launch(owner, POST, stream, rows, args, COUNT(args));
}

int hy4f_stage_a_sigmoid_mul(const struct hy4f_stage_a *owner, void *stream, void *out, const void *attn,
                            const void *gate, int rows) {
    int rc = check_call(owner, stream, rows);
    if (rc != HY4F_STAGE_A_OK) return rc;
    const size_t n = (size_t)rows;
    const struct operand ops[] = {
        {"attn", (uintptr_t)attn, n * GATE_ROW},
        {"gate", (uintptr_t)gate, n * GATE_ROW},
        {"out", (uintptr_t)out, n * GATE_ROW},
    };
    rc = check_operands(ops, (int)COUNT(ops), 2, 2, 0);
    if (rc != HY4F_STAGE_A_OK) return rc;
    CUdeviceptr output_ptr = (CUdeviceptr)(uintptr_t)out, attn_ptr = (CUdeviceptr)(uintptr_t)attn;
    CUdeviceptr gate_ptr = (CUdeviceptr)(uintptr_t)gate, global_scratch = 0, profile_scratch = 0;
    /* The flat path of fused_sigmoid_mul: a contiguous gate, row stride and head stride the width. */
    int32_t gate_stride_row = HY4F_STAGE_A_GATE_WIDTH, gate_stride_head = HY4F_STAGE_A_GATE_WIDTH;
    void *args[] = {&output_ptr, &attn_ptr, &gate_ptr, &gate_stride_row, &gate_stride_head,
                    &global_scratch, &profile_scratch};
    return launch(owner, SIGMOID, stream, rows, args, COUNT(args));
}
