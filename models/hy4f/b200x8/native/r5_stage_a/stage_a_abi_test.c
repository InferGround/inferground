// SPDX-License-Identifier: Apache-2.0
// Host test of stage_a.c against stand-in driver entries (no GPU, nothing launched): the launch
// configuration and parameter values of every kernel, Triton's two NULL scratch pointers, the PDL
// attribute on sigmoid_mul only, every refusal with its named code and no launch, and the cubin
// checks of open (absolute directory, missing, symbolic link, wrong size, wrong bytes, a file of the
// other image set).
// Usage: stage_a_abi_test WORK [EXPORT]
//   WORK    an existing, writable directory; the test writes its fixtures under WORK/abi-fixtures
//   EXPORT  the directory of the four exported cubins (either image set): open then runs on the real
//           images, and on corrupted copies of them (one byte flipped, one byte short, a symbolic
//           link, a file of the other set's size)
// Prints HY4F_STAGE_A_ABI PASS. English-only code (gate: scripts/check-code-english.sh).
#include "stage_a.c"

#include <sys/stat.h>

#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) {                                                               \
            fprintf(stderr, "stage_a_abi_test:%d: CHECK failed: %s\n", __LINE__, #c); \
            exit(1);                                                              \
        }                                                                         \
    } while (0)

/* Stand-in driver. Modules are handles 0x10 + k, kernels 0x100 + k. */
static int loads, unloads, func_loads, max_threads = 1024, fail_load_at = -1, fail_launch;

struct launch_record {
    int kernel;
    CUlaunchConfig config;
    CUlaunchAttribute attr;
    uint64_t pointer[8];
    int32_t integer[8];
};
static struct launch_record seen[8];
static int launches;

CUresult CUDAAPI cuModuleLoadData(CUmodule *module, const void *image) {
    const int k = loads % KERNELS;
    if (fail_load_at == k) return CUDA_ERROR_INVALID_IMAGE;
    /* The bytes handed to the driver are the pinned image of the set open settled on. */
    CHECK(open_set >= 0 && open_set < IMAGE_SETS);
    CHECK(fnv1a64(image, IMAGES[open_set][k].bytes) == IMAGES[open_set][k].fnv1a64);
    *module = (CUmodule)(uintptr_t)(0x10 + k);
    ++loads;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name) {
    const int k = (int)((uintptr_t)hmod - 0x10);
    CHECK(k >= 0 && k < KERNELS && strcmp(name, PINS[k].function) == 0);
    *hfunc = (CUfunction)(uintptr_t)(0x100 + k);
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuFuncLoad(CUfunction function) {
    CHECK((uintptr_t)function >= 0x100 && (uintptr_t)function < 0x100 + KERNELS);
    ++func_loads;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuFuncGetAttribute(int *pi, CUfunction_attribute attrib, CUfunction hfunc) {
    CHECK(attrib == CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK && hfunc);
    *pi = max_threads;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuModuleUnload(CUmodule hmod) {
    CHECK((uintptr_t)hmod >= 0x10 && (uintptr_t)hmod < 0x10 + KERNELS);
    ++unloads;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuGetErrorName(CUresult error, const char **pStr) {
    (void)error;
    *pStr = "CUDA_ERROR_STANDIN";
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLaunchKernelEx(const CUlaunchConfig *config, CUfunction f, void **kernelParams, void **extra) {
    CHECK(launches < 8 && !extra && kernelParams);
    if (fail_launch) return CUDA_ERROR_LAUNCH_FAILED;
    struct launch_record *r = &seen[launches++];
    memset(r, 0, sizeof(*r));
    r->kernel = (int)((uintptr_t)f - 0x100);
    CHECK(r->kernel >= 0 && r->kernel < KERNELS);
    r->config = *config;
    if (config->numAttrs) {
        CHECK(config->numAttrs == 1 && config->attrs);
        r->attr = config->attrs[0];
    }
    /* Values are copied now: the caller's argument slots live on its stack. */
    for (unsigned i = 0; i < PINS[r->kernel].params + 2; ++i) {
        if (r->kernel == SIGMOID && (i == 3 || i == 4))
            r->integer[i] = *(const int32_t *)kernelParams[i];
        else
            r->pointer[i] = *(const CUdeviceptr *)kernelParams[i];
    }
    return CUDA_SUCCESS;
}

static void expect_launch(const struct launch_record *r, int kernel, int rows, void *stream) {
    const struct pin *p = &PINS[kernel];
    CHECK(r->kernel == kernel);
    CHECK(r->config.gridDimX == (unsigned)rows && r->config.gridDimY == p->grid_y && r->config.gridDimZ == 1);
    CHECK(r->config.blockDimX == p->block_x && r->config.blockDimY == 1 && r->config.blockDimZ == 1);
    CHECK(r->config.sharedMemBytes == p->shared_bytes && r->config.hStream == (CUstream)stream);
    if (p->pdl) {
        CHECK(r->config.numAttrs == 1);
        CHECK(r->attr.id == CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION);
        CHECK(r->attr.value.programmaticStreamSerializationAllowed == 1);
    } else {
        CHECK(r->config.numAttrs == 0);
    }
    /* Triton's global_scratch and profile_scratch: NULL. */
    CHECK(r->pointer[p->params] == 0 && r->pointer[p->params + 1] == 0);
}

#define A(x) ((void *)(uintptr_t)(x))

static void launches_and_refusals(void) {
    struct hy4f_stage_a owner;
    memset(&owner, 0, sizeof(owner));
    for (int k = 0; k < KERNELS; ++k) owner.kernel[k] = (CUfunction)(uintptr_t)(0x100 + k);
    void *const stream = A(0x7000);
    const int rows_cases[] = {1, 3, 64, HY4F_STAGE_A_MAX_ROWS};
    /* Disjoint spans far apart: 1 GiB each. */
    const uintptr_t G = (uintptr_t)1 << 30;

    for (unsigned c = 0; c < sizeof(rows_cases) / sizeof(rows_cases[0]); ++c) {
        const int rows = rows_cases[c];
        launches = 0;
        CHECK(hy4f_stage_a_ihc_pre(&owner, stream, A(1 * G), A(2 * G), A(3 * G), A(4 * G), A(5 * G), A(6 * G),
                                  A(7 * G), rows) == HY4F_STAGE_A_OK);
        CHECK(launches == 2 && last_error[0] == '\0');
        expect_launch(&seen[0], PRE1, rows, stream);
        CHECK(seen[0].pointer[0] == 1 * G && seen[0].pointer[1] == 2 * G && seen[0].pointer[2] == 5 * G);
        expect_launch(&seen[1], PRE2, rows, stream);
        CHECK(seen[1].pointer[0] == 1 * G && seen[1].pointer[1] == 5 * G && seen[1].pointer[2] == 3 * G &&
              seen[1].pointer[3] == 4 * G && seen[1].pointer[4] == 6 * G && seen[1].pointer[5] == 7 * G);

        launches = 0;
        CHECK(hy4f_stage_a_ihc_post(&owner, stream, A(1 * G), A(2 * G), A(3 * G), A(4 * G), rows) == HY4F_STAGE_A_OK);
        CHECK(launches == 1);
        expect_launch(&seen[0], POST, rows, stream);
        CHECK(seen[0].pointer[0] == 1 * G && seen[0].pointer[1] == 2 * G && seen[0].pointer[2] == 3 * G &&
              seen[0].pointer[3] == 4 * G);
        /* In place: y is the residual itself. */
        CHECK(hy4f_stage_a_ihc_post(&owner, stream, A(1 * G), A(2 * G), A(3 * G), A(2 * G), rows) == HY4F_STAGE_A_OK);

        launches = 0;
        CHECK(hy4f_stage_a_sigmoid_mul(&owner, stream, A(1 * G), A(2 * G), A(3 * G), rows) == HY4F_STAGE_A_OK);
        CHECK(launches == 1);
        expect_launch(&seen[0], SIGMOID, rows, stream);
        CHECK(seen[0].pointer[0] == 1 * G && seen[0].pointer[1] == 2 * G && seen[0].pointer[2] == 3 * G);
        CHECK(seen[0].integer[3] == HY4F_STAGE_A_GATE_WIDTH && seen[0].integer[4] == HY4F_STAGE_A_GATE_WIDTH);
        /* In place: out is attn itself. */
        CHECK(hy4f_stage_a_sigmoid_mul(&owner, stream, A(2 * G), A(2 * G), A(3 * G), rows) == HY4F_STAGE_A_OK);
    }

    /* Refusals: the named code, the text set, nothing launched. */
    launches = 0;
#define REFUSED(call, code)                                       \
    do {                                                          \
        CHECK((call) == (code));                                  \
        CHECK(launches == 0 && last_error[0] != '\0');            \
    } while (0)
    REFUSED(hy4f_stage_a_ihc_pre(NULL, stream, A(G), A(2 * G), A(3 * G), A(4 * G), A(5 * G), A(6 * G), A(7 * G), 1),
            HY4F_STAGE_A_E_ARGUMENT);
    REFUSED(hy4f_stage_a_ihc_pre(&owner, NULL, A(G), A(2 * G), A(3 * G), A(4 * G), A(5 * G), A(6 * G), A(7 * G), 1),
            HY4F_STAGE_A_E_STREAM);
    REFUSED(hy4f_stage_a_ihc_pre(&owner, stream, A(G), A(2 * G), A(3 * G), A(4 * G), A(5 * G), A(6 * G), A(7 * G), 0),
            HY4F_STAGE_A_E_ROWS);
    REFUSED(hy4f_stage_a_ihc_pre(&owner, stream, A(G), A(2 * G), A(3 * G), A(4 * G), A(5 * G), A(6 * G), A(7 * G),
                                HY4F_STAGE_A_MAX_ROWS + 1),
            HY4F_STAGE_A_E_ROWS);
    REFUSED(hy4f_stage_a_ihc_pre(&owner, stream, A(G), A(2 * G), A(3 * G), A(4 * G), A(5 * G), A(6 * G), A(7 * G), -1),
            HY4F_STAGE_A_E_ROWS);
    REFUSED(hy4f_stage_a_ihc_pre(&owner, stream, A(G), NULL, A(3 * G), A(4 * G), A(5 * G), A(6 * G), A(7 * G), 1),
            HY4F_STAGE_A_E_NULL);
    REFUSED(hy4f_stage_a_ihc_pre(&owner, stream, A(G), A(2 * G), A(3 * G), A(4 * G), A(5 * G), A(6 * G), NULL, 1),
            HY4F_STAGE_A_E_NULL);
    REFUSED(hy4f_stage_a_ihc_pre(&owner, stream, A(G + 8), A(2 * G), A(3 * G), A(4 * G), A(5 * G), A(6 * G), A(7 * G), 1),
            HY4F_STAGE_A_E_ALIGN);
    REFUSED(hy4f_stage_a_ihc_pre(&owner, stream, A(G), A(2 * G), A(3 * G + 4), A(4 * G), A(5 * G), A(6 * G), A(7 * G), 1),
            HY4F_STAGE_A_E_ALIGN);
    /* part over the end of x: x of 2 rows is 98304 bytes. */
    REFUSED(hy4f_stage_a_ihc_pre(&owner, stream, A(G), A(2 * G), A(3 * G), A(4 * G), A(G + 98288), A(6 * G), A(7 * G), 2),
            HY4F_STAGE_A_E_OVERLAP);
    /* part just past x: accepted. */
    CHECK(hy4f_stage_a_ihc_pre(&owner, stream, A(G), A(2 * G), A(3 * G), A(4 * G), A(G + 98304), A(6 * G), A(7 * G), 2) ==
          HY4F_STAGE_A_OK);
    launches = 0;
    /* y onto post, y onto hc_fn, post inside part: refused. */
    REFUSED(hy4f_stage_a_ihc_pre(&owner, stream, A(G), A(2 * G), A(3 * G), A(4 * G), A(5 * G), A(7 * G), A(7 * G), 1),
            HY4F_STAGE_A_E_OVERLAP);
    REFUSED(hy4f_stage_a_ihc_pre(&owner, stream, A(G), A(2 * G), A(3 * G), A(4 * G), A(5 * G), A(2 * G), A(7 * G), 1),
            HY4F_STAGE_A_E_OVERLAP);
    REFUSED(hy4f_stage_a_ihc_pre(&owner, stream, A(G), A(2 * G), A(3 * G), A(4 * G), A(5 * G), A(6 * G), A(5 * G + 16), 1),
            HY4F_STAGE_A_E_OVERLAP);
    REFUSED(hy4f_stage_a_ihc_post(&owner, stream, A(G), A(2 * G), A(3 * G), A(4 * G), 0), HY4F_STAGE_A_E_ROWS);
    REFUSED(hy4f_stage_a_ihc_post(&owner, NULL, A(G), A(2 * G), A(3 * G), A(4 * G), 1), HY4F_STAGE_A_E_STREAM);
    REFUSED(hy4f_stage_a_ihc_post(&owner, stream, A(G), A(2 * G), A(3 * G + 1), A(4 * G), 1), HY4F_STAGE_A_E_ALIGN);
    REFUSED(hy4f_stage_a_ihc_post(&owner, stream, A(G), NULL, A(3 * G), A(4 * G), 1), HY4F_STAGE_A_E_NULL);
    /* y onto the sublayer output, onto post, or shifted against the residual: refused. */
    REFUSED(hy4f_stage_a_ihc_post(&owner, stream, A(G), A(2 * G), A(3 * G), A(G), 1), HY4F_STAGE_A_E_OVERLAP);
    REFUSED(hy4f_stage_a_ihc_post(&owner, stream, A(G), A(2 * G), A(3 * G), A(3 * G - 16), 1), HY4F_STAGE_A_E_OVERLAP);
    REFUSED(hy4f_stage_a_ihc_post(&owner, stream, A(G), A(2 * G), A(3 * G), A(2 * G + 16), 1), HY4F_STAGE_A_E_OVERLAP);
    REFUSED(hy4f_stage_a_sigmoid_mul(&owner, stream, A(G), A(2 * G), A(3 * G), HY4F_STAGE_A_MAX_ROWS + 1),
            HY4F_STAGE_A_E_ROWS);
    REFUSED(hy4f_stage_a_sigmoid_mul(&owner, NULL, A(G), A(2 * G), A(3 * G), 1), HY4F_STAGE_A_E_STREAM);
    REFUSED(hy4f_stage_a_sigmoid_mul(&owner, stream, A(G), A(2 * G), NULL, 1), HY4F_STAGE_A_E_NULL);
    REFUSED(hy4f_stage_a_sigmoid_mul(&owner, stream, A(G + 2), A(2 * G), A(3 * G), 1), HY4F_STAGE_A_E_ALIGN);
    /* out onto the gate, or shifted against attn: refused. */
    REFUSED(hy4f_stage_a_sigmoid_mul(&owner, stream, A(3 * G), A(2 * G), A(3 * G), 1), HY4F_STAGE_A_E_OVERLAP);
    REFUSED(hy4f_stage_a_sigmoid_mul(&owner, stream, A(2 * G + 32), A(2 * G), A(3 * G), 1), HY4F_STAGE_A_E_OVERLAP);
    REFUSED(hy4f_stage_a_sigmoid_mul(NULL, stream, A(G), A(2 * G), A(3 * G), 1), HY4F_STAGE_A_E_ARGUMENT);
    /* A launch error is the driver's code with the kernel named; stage 2 does not follow a failed
     * stage 1. */
    fail_launch = 1;
    CHECK(hy4f_stage_a_ihc_pre(&owner, stream, A(G), A(2 * G), A(3 * G), A(4 * G), A(5 * G), A(6 * G), A(7 * G), 1) ==
          CUDA_ERROR_LAUNCH_FAILED);
    CHECK(launches == 0 && strstr(last_error, "_hy4_ihc_pre_stage1") && strstr(last_error, "CUDA_ERROR_STANDIN"));
    CHECK(hy4f_stage_a_sigmoid_mul(&owner, stream, A(G), A(2 * G), A(3 * G), 1) == CUDA_ERROR_LAUNCH_FAILED);
    CHECK(launches == 0 && strstr(last_error, "_fused_sigmoid_mul_kernel"));
    fail_launch = 0;
    CHECK(hy4f_stage_a_sigmoid_mul(&owner, stream, A(G), A(2 * G), A(3 * G), 1) == HY4F_STAGE_A_OK);
    CHECK(launches == 1 && last_error[0] == '\0');
}

static void write_file(const char *path, const unsigned char *data, size_t bytes) {
    FILE *f = fopen(path, "wb");
    CHECK(f && fwrite(data, 1, bytes, f) == bytes && fclose(f) == 0);
}

static unsigned char *read_file(const char *path, size_t bytes) {
    unsigned char *data = malloc(bytes + 1);
    FILE *f = fopen(path, "rb");
    CHECK(data && f && fread(data, 1, bytes + 1, f) == bytes && fclose(f) == 0);
    return data;
}

static void join(char *out, size_t size, const char *dir, const char *name) {
    const int n = snprintf(out, size, "%s/%s", dir, name);
    CHECK(n > 0 && (size_t)n < size);
}

/* A fresh fixture directory: every pinned file name removed. */
static void fixture(const char *dir) {
    CHECK(mkdir(dir, 0755) == 0 || errno == EEXIST);
    char path[4096];
    for (int k = 0; k < KERNELS; ++k) {
        join(path, sizeof(path), dir, PINS[k].file);
        CHECK(unlink(path) == 0 || errno == ENOENT);
    }
}

static void expect_open(const char *dir, int code) {
    struct hy4f_stage_a *owner = (struct hy4f_stage_a *)(uintptr_t)1;
    loads = unloads = 0;
    CHECK(hy4f_stage_a_open(dir, &owner) == code);
    CHECK(!owner && last_error[0] != '\0');
    /* Every module loaded before the refusal is unloaded again. */
    CHECK(unloads == loads);
}

static void open_checks(const char *work, const char *export_dir) {
    char dir[4096], path[4096];
    struct hy4f_stage_a *owner = NULL;
    CHECK(hy4f_stage_a_open(NULL, &owner) == HY4F_STAGE_A_E_ARGUMENT && !owner);
    CHECK(hy4f_stage_a_open("relative/dir", &owner) == HY4F_STAGE_A_E_ARGUMENT && !owner);
    CHECK(hy4f_stage_a_open("/", NULL) == HY4F_STAGE_A_E_ARGUMENT);
    join(dir, sizeof(dir), work, "abi-fixtures");
    fixture(dir);
    /* Missing files. */
    expect_open(dir, HY4F_STAGE_A_E_FILE);
    /* A file of another size. */
    join(path, sizeof(path), dir, PINS[PRE1].file);
    write_file(path, (const unsigned char *)"not a cubin", 11);
    expect_open(dir, HY4F_STAGE_A_E_FILE);
    /* A directory in place of a file. */
    CHECK(unlink(path) == 0 && mkdir(path, 0755) == 0);
    expect_open(dir, HY4F_STAGE_A_E_FILE);
    CHECK(rmdir(path) == 0);
    if (!export_dir) return;

    /* The real images: open loads all four and resolves the pinned entries. */
    loads = unloads = func_loads = 0;
    max_threads = 1024;
    CHECK(hy4f_stage_a_open(export_dir, &owner) == HY4F_STAGE_A_OK && owner);
    CHECK(loads == KERNELS && func_loads == KERNELS && unloads == 0 && last_error[0] == '\0');
    const int set = open_set, other = set == MEASURED ? RELEASE : MEASURED;
    CHECK(set == MEASURED || set == RELEASE);
    printf("HY4F_STAGE_A_ABI image set %s\n", IMAGE_SET[set]);
    for (int k = 0; k < KERNELS; ++k)
        CHECK(owner->module[k] == (CUmodule)(uintptr_t)(0x10 + k) && owner->kernel[k] == (CUfunction)(uintptr_t)(0x100 + k));
    hy4f_stage_a_close(owner);
    CHECK(unloads == KERNELS);

    /* A kernel that cannot run its block (stage 1 needs 256 threads). */
    max_threads = 128;
    expect_open(export_dir, HY4F_STAGE_A_E_KERNEL);
    max_threads = 1024;
    /* A driver failure on the third module: its code, the first two unloaded. */
    fail_load_at = POST;
    expect_open(export_dir, CUDA_ERROR_INVALID_IMAGE);
    CHECK(loads == 2);
    fail_load_at = -1;

    /* Copies: the first three intact, sigmoid_mul altered. */
    unsigned char *image[KERNELS];
    for (int k = 0; k < KERNELS; ++k) {
        char from[4096];
        join(from, sizeof(from), export_dir, PINS[k].file);
        image[k] = read_file(from, IMAGES[set][k].bytes);
        join(path, sizeof(path), dir, PINS[k].file);
        write_file(path, image[k], IMAGES[set][k].bytes);
    }
    loads = 0;
    CHECK(hy4f_stage_a_open(dir, &owner) == HY4F_STAGE_A_OK);
    hy4f_stage_a_close(owner);
    join(path, sizeof(path), dir, PINS[SIGMOID].file);
    const size_t sigmoid_bytes = IMAGES[set][SIGMOID].bytes;
    image[SIGMOID][sigmoid_bytes / 2] ^= 1;
    write_file(path, image[SIGMOID], sigmoid_bytes);
    expect_open(dir, HY4F_STAGE_A_E_IMAGE);
    CHECK(loads == SIGMOID);
    image[SIGMOID][sigmoid_bytes / 2] ^= 1;
    write_file(path, image[SIGMOID], sigmoid_bytes - 1);
    expect_open(dir, HY4F_STAGE_A_E_FILE);
    /* A file of the other set's size among this set's files: one set per group. */
    unsigned char *foreign = calloc(1, IMAGES[other][SIGMOID].bytes);
    CHECK(foreign);
    write_file(path, foreign, IMAGES[other][SIGMOID].bytes);
    expect_open(dir, HY4F_STAGE_A_E_FILE);
    CHECK(loads == SIGMOID);
    free(foreign);
    /* A symbolic link to the real file is refused. */
    char target[4096];
    join(target, sizeof(target), export_dir, PINS[SIGMOID].file);
    CHECK(unlink(path) == 0 && symlink(target, path) == 0);
    expect_open(dir, HY4F_STAGE_A_E_FILE);
    for (int k = 0; k < KERNELS; ++k) free(image[k]);
    fixture(dir);
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3) {
        fprintf(stderr, "usage: stage_a_abi_test WORK [EXPORT]\n");
        return 2;
    }
    CHECK(hy4f_stage_a_abi() == HY4F_STAGE_A_ABI && hy4f_stage_a_max_rows() == HY4F_STAGE_A_MAX_ROWS);
    launches_and_refusals();
    open_checks(argv[1], argc == 3 ? argv[2] : NULL);
    printf("HY4F_STAGE_A_ABI PASS%s\n", argc == 3 ? " (with the exported cubins)" : " (refusals only)");
    return 0;
}
