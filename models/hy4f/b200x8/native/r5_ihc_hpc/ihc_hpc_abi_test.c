// SPDX-License-Identifier: Apache-2.0
// Host ABI test of the iHC shell (ihc_hpc.h, ihc_hpc.cc) against stand-ins for hpc-ops' launch
// functions and the CUDA runtime (ihc_hpc_abi_standin.cc). No GPU: the test links no CUDA library
// and the device pointers are plain addresses that nothing dereferences. Written in C, so it also
// checks that ihc_hpc.h is a C header.
// Checked: every entry's arguments as hpc::iHC receives them (pointer order, hc_mult 4, hidden
// 3072, no RMSNorm weight, rms_eps 0, cast off, use_pdl as given, the stream); post_pre passes
// its scratch at every T, across hpc-ops' own switch at T = 2 x SM count; every refusal with its
// named code and no call (null stream and the implicit default streams, rows 0, -1 and 4097,
// use_pdl 2 and -1, non-finite scalars, each pointer null, misaligned below the kernels' access
// width, overlapping outputs, the in-place forms allowed and their near misses, a pending CUDA
// error left in place); a launch error returned as its positive code and consumed; the SM count
// queried for post only, per device, cached, and its failure returned before any launch;
// hpc::get_sm_count resolving to the shell's definition.
// Prints HY4F_IHC_HPC_ABI PASS. English-only code (gate: scripts/check-code-english.sh).
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ihc_hpc.h"
#include "ihc_hpc_abi_standin.h"

#define CHECK(c)                                                                     \
    do {                                                                             \
        if (!(c)) {                                                                  \
            fprintf(stderr, "ihc_hpc_abi_test:%d: CHECK failed: %s\n", __LINE__, #c); \
            exit(1);                                                                 \
        }                                                                            \
    } while (0)

/* Plain addresses 256 MiB apart (more than the largest operand at 4096 rows), 64-byte aligned. */
#define SLOT(i) ((void *)(uintptr_t)(0x100000000ULL + (uint64_t)(i) * 0x10000000ULL))
#define STREAM ((void *)(uintptr_t)0x7f0000001000ULL)
#define LEGACY ((void *)(uintptr_t)0x1)
#define PER_THREAD ((void *)(uintptr_t)0x2)
#define ROWS 8

static const size_t STREAM_ROW = 4u * 3072u * 2u, HIDDEN_ROW = 3072u * 2u;
static int checks;

static void reset(void) {
    memset(&standin, 0, sizeof(standin));
    standin.attribute_error_device = -1;
    for (int d = 0; d < 8; ++d) standin.sm_count[d] = 148 + d;
}

/* A refusal: the code, a reason, nothing called, no runtime error consumed. */
static void refused(int rc, int code) {
    if (rc != code) fprintf(stderr, "ihc_hpc_abi_test: rc %d, expected %d (%s)\n", rc, code, hy4f_ihc_hpc_last_error());
    CHECK(rc == code);
    CHECK(hy4f_ihc_hpc_last_error()[0] != '\0');
    CHECK(standin.calls == 0);
    CHECK(standin.get_last_calls == 0);
    ++checks;
}

static void succeeded(int rc, int entry) {
    if (rc != 0) fprintf(stderr, "ihc_hpc_abi_test: rc %d (%s)\n", rc, hy4f_ihc_hpc_last_error());
    CHECK(rc == HY4F_IHC_HPC_OK);
    CHECK(hy4f_ihc_hpc_last_error()[0] == '\0');
    CHECK(standin.calls == 1 && standin.last.entry == entry);
    CHECK(standin.get_last_calls == 1);
    CHECK(standin.last.hc_mult == 4 && standin.last.hidden_dim == 3072);
    CHECK(standin.last.stream == STREAM);
    ++checks;
}

/* The operands of each entry, in its argument order: inputs, then outputs. */
enum { PRE_OPS = 6, POST_OPS = 4, PP_OPS = 10, HEAD_OPS = 5 };
static void *pre_ops[PRE_OPS];   /* x, hc_fn, hc_scale, hc_base | y, post */
static void *post_ops[POST_OPS]; /* output, residual, post | y */
static void *pp_ops[PP_OPS];     /* xa, residual, post_in, hc_fn, hc_scale, hc_base | scratch, y, z, post_out */
static void *head_ops[HEAD_OPS]; /* x, hc_fn, hc_scale, hc_base | out */

/* The access width the kernels use for each operand (16: vector, 4: single float). */
static const int PRE_ALIGN[PRE_OPS] = {16, 16, 4, 4, 16, 4};
static const int POST_ALIGN[POST_OPS] = {16, 16, 16, 16};
static const int PP_ALIGN[PP_OPS] = {16, 16, 16, 16, 4, 4, 4, 16, 16, 4};
static const int HEAD_ALIGN[HEAD_OPS] = {16, 16, 4, 4, 16};

static void fill(void) {
    for (int i = 0; i < PRE_OPS; ++i) pre_ops[i] = SLOT(i);
    for (int i = 0; i < POST_OPS; ++i) post_ops[i] = SLOT(i);
    for (int i = 0; i < PP_OPS; ++i) pp_ops[i] = SLOT(i);
    for (int i = 0; i < HEAD_OPS; ++i) head_ops[i] = SLOT(i);
}

static void **ops_of(int entry) {
    switch (entry) {
    case STANDIN_PRE: return pre_ops;
    case STANDIN_POST: return post_ops;
    case STANDIN_POST_PRE: return pp_ops;
    default: return head_ops;
    }
}

/* Calls an entry with the current operands. */
static int invoke(int entry, void *stream, int rows, int pdl) {
    switch (entry) {
    case STANDIN_PRE:
        return hy4f_ihc_hpc_pre(stream, pre_ops[0], pre_ops[1], pre_ops[2], pre_ops[3], pre_ops[4], pre_ops[5], rows,
                               1e-6f, 1e-6f, 2.f, pdl);
    case STANDIN_POST:
        return hy4f_ihc_hpc_post(stream, post_ops[0], post_ops[1], post_ops[2], post_ops[3], rows, pdl);
    case STANDIN_POST_PRE:
        return hy4f_ihc_hpc_post_pre(stream, pp_ops[0], pp_ops[1], pp_ops[2], pp_ops[3], pp_ops[4], pp_ops[5],
                                    pp_ops[6], pp_ops[7], pp_ops[8], pp_ops[9], rows, 1e-6f, 1e-6f, 2.f, pdl);
    default:
        return hy4f_ihc_hpc_head(stream, head_ops[0], head_ops[1], head_ops[2], head_ops[3], head_ops[4], rows, 1e-6f,
                                1e-6f, pdl);
    }
}

static void *at(void *base, size_t bytes) { return (void *)((uintptr_t)base + bytes); }

static void test_constants(void) {
    CHECK(hy4f_ihc_hpc_abi() == HY4F_IHC_HPC_ABI && HY4F_IHC_HPC_ABI == 1);
    CHECK(hy4f_ihc_hpc_max_rows() == 4096);
    CHECK(HY4F_IHC_HPC_SCRATCH_ROW_FLOATS == 27);
    CHECK(hy4f_ihc_hpc_post_pre_scratch_bytes(1) == 108);
    CHECK(hy4f_ihc_hpc_post_pre_scratch_bytes(4096) == (size_t)4096 * 108);
    CHECK(hy4f_ihc_hpc_post_pre_scratch_bytes(0) == 0);
    CHECK(hy4f_ihc_hpc_post_pre_scratch_bytes(-1) == 0);
    CHECK(hy4f_ihc_hpc_post_pre_scratch_bytes(4097) == 0);
    checks += 8;
}

/* The SM count: the shell's hpc::get_sm_count, per device and cached; post queries it before the
 * launch and returns a failed query's error without launching. Runs before any other post call. */
static void test_sm_count(void) {
    reset();
    standin.device = 3;
    CHECK(standin_hpc_get_sm_count() == 151 && standin.attribute_queries == 1);
    CHECK(standin_hpc_get_sm_count() == 151 && standin.attribute_queries == 1); /* cached */
    standin.device = 4;
    fill();
    succeeded(invoke(STANDIN_POST, STREAM, ROWS, 1), STANDIN_POST);
    CHECK(standin.attribute_queries == 2); /* device 4 queried once: the stand-in launch_post hit the cache */
    reset();
    standin.device = 4;
    succeeded(invoke(STANDIN_POST, STREAM, ROWS, 1), STANDIN_POST);
    CHECK(standin.attribute_queries == 0);
    standin.device = 3;
    CHECK(standin_hpc_get_sm_count() == 151 && standin.attribute_queries == 0);
    /* A failing attribute query: the error is returned and consumed, nothing launched. */
    reset();
    standin.device = 5;
    standin.attribute_error_device = 5;
    int rc = invoke(STANDIN_POST, STREAM, ROWS, 1);
    CHECK(rc == 101 /* cudaErrorInvalidDevice */ && standin.calls == 0 && standin.last_error == 0);
    CHECK(hy4f_ihc_hpc_last_error()[0] != '\0');
    /* hpc::get_sm_count itself falls back to 1 (the same results, one block per row). */
    CHECK(standin_hpc_get_sm_count() == 1 && standin.last_error == 101);
    /* A failing cudaGetDevice. */
    reset();
    standin.get_device_error = 100; /* cudaErrorNoDevice */
    rc = invoke(STANDIN_POST, STREAM, ROWS, 1);
    CHECK(rc == 100 && standin.calls == 0 && standin.last_error == 0);
    /* pre, post_pre and head never query. */
    reset();
    standin.device = 6;
    CHECK(invoke(STANDIN_PRE, STREAM, ROWS, 1) == 0 && invoke(STANDIN_POST_PRE, STREAM, ROWS, 1) == 0 &&
          invoke(STANDIN_HEAD, STREAM, ROWS, 1) == 0);
    CHECK(standin.attribute_queries == 0 && standin.calls == 3);
    checks += 12;
}

static void test_calls(void) {
    static const int rows[] = {1, 32, 295, 296, 297, 2048, 4096};
    for (size_t r = 0; r < sizeof(rows) / sizeof(rows[0]); ++r) {
        for (int pdl = 0; pdl <= 1; ++pdl) {
            const int t = rows[r];
            reset();
            fill();
            succeeded(invoke(STANDIN_PRE, STREAM, t, pdl), STANDIN_PRE);
            /* iHC.h order: output_y, output_H_post, x, w, hc_scale, hc_base. */
            CHECK(standin.last.pointers == 6);
            CHECK(standin.last.pointer[0] == SLOT(4) && standin.last.pointer[1] == SLOT(5));
            CHECK(standin.last.pointer[2] == SLOT(0) && standin.last.pointer[3] == SLOT(1));
            CHECK(standin.last.pointer[4] == SLOT(2) && standin.last.pointer[5] == SLOT(3));
            CHECK(standin.last.num_batch == t && standin.last.use_pdl == pdl);
            CHECK(standin.last.norm_eps == 1e-6f && standin.last.hc_eps == 1e-6f && standin.last.magnitude == 2.f);
            CHECK(standin.last.rms_weight == NULL && standin.last.rms_eps == 0.f && !standin.last.cast_bfloat_for_norm);

            reset();
            fill();
            succeeded(invoke(STANDIN_POST, STREAM, t, pdl), STANDIN_POST);
            /* output_ptr (y), x_ptr (the sublayer output), residual, H_post. */
            CHECK(standin.last.pointers == 4);
            CHECK(standin.last.pointer[0] == SLOT(3) && standin.last.pointer[1] == SLOT(0));
            CHECK(standin.last.pointer[2] == SLOT(1) && standin.last.pointer[3] == SLOT(2));
            CHECK(standin.last.num_batch == t && standin.last.use_pdl == pdl);

            reset();
            fill();
            succeeded(invoke(STANDIN_POST_PRE, STREAM, t, pdl), STANDIN_POST_PRE);
            /* y, z, H_post_out, xa, residual, H_post_in, w, hc_scale, hc_base; scratch on its own. */
            CHECK(standin.last.pointers == 9);
            CHECK(standin.last.pointer[0] == SLOT(7) && standin.last.pointer[1] == SLOT(8));
            CHECK(standin.last.pointer[2] == SLOT(9) && standin.last.pointer[3] == SLOT(0));
            CHECK(standin.last.pointer[4] == SLOT(1) && standin.last.pointer[5] == SLOT(2));
            CHECK(standin.last.pointer[6] == SLOT(3) && standin.last.pointer[7] == SLOT(4));
            CHECK(standin.last.pointer[8] == SLOT(5));
            CHECK(standin.last.scratch == SLOT(6)); /* the two-stage path at every T */
            CHECK(standin.last.num_batch == t && standin.last.use_pdl == pdl);
            CHECK(standin.last.norm_eps == 1e-6f && standin.last.hc_eps == 1e-6f && standin.last.magnitude == 2.f);
            CHECK(standin.last.rms_weight == NULL && standin.last.rms_eps == 0.f && !standin.last.cast_bfloat_for_norm);

            reset();
            fill();
            succeeded(invoke(STANDIN_HEAD, STREAM, t, pdl), STANDIN_HEAD);
            /* output, x, w, hc_scale, hc_base. */
            CHECK(standin.last.pointers == 5);
            CHECK(standin.last.pointer[0] == SLOT(4) && standin.last.pointer[1] == SLOT(0));
            CHECK(standin.last.pointer[2] == SLOT(1) && standin.last.pointer[3] == SLOT(2));
            CHECK(standin.last.pointer[4] == SLOT(3));
            CHECK(standin.last.num_batch == t && standin.last.use_pdl == pdl);
            CHECK(standin.last.norm_eps == 1e-6f && standin.last.hc_eps == 1e-6f);
            CHECK(standin.last.rms_weight == NULL && standin.last.rms_eps == 0.f && !standin.last.cast_bfloat_for_norm);
        }
    }
}

/* Refusals every entry shares: stream, rows, use_pdl, a pending error. */
static void test_common_refusals(void) {
    for (int e = STANDIN_PRE; e <= STANDIN_HEAD; ++e) {
        void *streams[] = {NULL, LEGACY, PER_THREAD};
        for (int s = 0; s < 3; ++s) {
            reset();
            fill();
            refused(invoke(e, streams[s], ROWS, 1), HY4F_IHC_HPC_E_STREAM);
        }
        const int bad_rows[] = {0, -1, 4097};
        for (int r = 0; r < 3; ++r) {
            reset();
            fill();
            refused(invoke(e, STREAM, bad_rows[r], 1), HY4F_IHC_HPC_E_ROWS);
        }
        reset();
        fill();
        refused(invoke(e, STREAM, ROWS, 2), HY4F_IHC_HPC_E_ARGUMENT);
        reset();
        fill();
        refused(invoke(e, STREAM, ROWS, -1), HY4F_IHC_HPC_E_ARGUMENT);
        /* A pending error: refused and left in place; once its owner consumed it, the call runs. */
        reset();
        fill();
        standin.last_error = 700; /* cudaErrorIllegalAddress */
        refused(invoke(e, STREAM, ROWS, 1), HY4F_IHC_HPC_E_PENDING);
        CHECK(standin.last_error == 700);
        standin.last_error = 0;
        CHECK(invoke(e, STREAM, ROWS, 1) == HY4F_IHC_HPC_OK && standin.calls == 1);
        /* A launch error: returned as its positive code and consumed. */
        reset();
        fill();
        standin.launch_error = 209; /* cudaErrorNoKernelImageForDevice */
        CHECK(invoke(e, STREAM, ROWS, 1) == 209 && standin.calls == 1 && standin.last_error == 0);
        CHECK(strstr(hy4f_ihc_hpc_last_error(), "209") != NULL);
        standin.launch_error = 0;
        CHECK(invoke(e, STREAM, ROWS, 1) == HY4F_IHC_HPC_OK && hy4f_ihc_hpc_last_error()[0] == '\0');
        checks += 4;
    }
    /* Non-finite scalars. */
    const float bad[] = {NAN, INFINITY, -INFINITY};
    for (int b = 0; b < 3; ++b) {
        reset();
        fill();
        refused(hy4f_ihc_hpc_pre(STREAM, SLOT(0), SLOT(1), SLOT(2), SLOT(3), SLOT(4), SLOT(5), ROWS, bad[b], 1e-6f, 2.f, 1),
                HY4F_IHC_HPC_E_ARGUMENT);
        refused(hy4f_ihc_hpc_pre(STREAM, SLOT(0), SLOT(1), SLOT(2), SLOT(3), SLOT(4), SLOT(5), ROWS, 1e-6f, bad[b], 2.f, 1),
                HY4F_IHC_HPC_E_ARGUMENT);
        refused(hy4f_ihc_hpc_pre(STREAM, SLOT(0), SLOT(1), SLOT(2), SLOT(3), SLOT(4), SLOT(5), ROWS, 1e-6f, 1e-6f, bad[b], 1),
                HY4F_IHC_HPC_E_ARGUMENT);
        refused(hy4f_ihc_hpc_post_pre(STREAM, SLOT(0), SLOT(1), SLOT(2), SLOT(3), SLOT(4), SLOT(5), SLOT(6), SLOT(7),
                                     SLOT(8), SLOT(9), ROWS, bad[b], 1e-6f, 2.f, 1),
                HY4F_IHC_HPC_E_ARGUMENT);
        refused(hy4f_ihc_hpc_post_pre(STREAM, SLOT(0), SLOT(1), SLOT(2), SLOT(3), SLOT(4), SLOT(5), SLOT(6), SLOT(7),
                                     SLOT(8), SLOT(9), ROWS, 1e-6f, bad[b], 2.f, 1),
                HY4F_IHC_HPC_E_ARGUMENT);
        refused(hy4f_ihc_hpc_post_pre(STREAM, SLOT(0), SLOT(1), SLOT(2), SLOT(3), SLOT(4), SLOT(5), SLOT(6), SLOT(7),
                                     SLOT(8), SLOT(9), ROWS, 1e-6f, 1e-6f, bad[b], 1),
                HY4F_IHC_HPC_E_ARGUMENT);
        refused(hy4f_ihc_hpc_head(STREAM, SLOT(0), SLOT(1), SLOT(2), SLOT(3), SLOT(4), ROWS, bad[b], 1e-6f, 1),
                HY4F_IHC_HPC_E_ARGUMENT);
        refused(hy4f_ihc_hpc_head(STREAM, SLOT(0), SLOT(1), SLOT(2), SLOT(3), SLOT(4), ROWS, 1e-6f, bad[b], 1),
                HY4F_IHC_HPC_E_ARGUMENT);
    }
}

/* Each pointer null; misaligned below its access width; a single-float operand accepted at a
 * 4-byte address. */
static void test_pointers(int entry, int count, const int *align) {
    void **ops = ops_of(entry);
    for (int i = 0; i < count; ++i) {
        reset();
        fill();
        ops[i] = NULL;
        refused(invoke(entry, STREAM, ROWS, 1), HY4F_IHC_HPC_E_NULL);
        const int offsets[] = {2, align[i] / 2};
        for (int k = 0; k < 2; ++k) {
            reset();
            fill();
            ops[i] = at(ops[i], (size_t)offsets[k]);
            refused(invoke(entry, STREAM, ROWS, 1), HY4F_IHC_HPC_E_ALIGN);
        }
        if (align[i] == 4) {
            reset();
            fill();
            ops[i] = at(ops[i], 4);
            CHECK(invoke(entry, STREAM, ROWS, 1) == HY4F_IHC_HPC_OK && standin.calls == 1);
            ++checks;
        }
    }
}

static void expect_overlap(int entry) {
    reset();
    refused(invoke(entry, STREAM, ROWS, 1), HY4F_IHC_HPC_E_OVERLAP);
}

static void expect_ok(int entry) {
    reset();
    const int rc = invoke(entry, STREAM, ROWS, 1);
    if (rc != 0) fprintf(stderr, "ihc_hpc_abi_test: rc %d (%s)\n", rc, hy4f_ihc_hpc_last_error());
    CHECK(rc == HY4F_IHC_HPC_OK && standin.calls == 1);
    ++checks;
}

static void test_overlaps(void) {
    const size_t n = ROWS;
    /* pre: y and post overlap nothing. */
    fill();
    pre_ops[4] = at(pre_ops[0], 16); /* y inside x */
    expect_overlap(STANDIN_PRE);
    fill();
    pre_ops[4] = pre_ops[1]; /* y on hc_fn */
    expect_overlap(STANDIN_PRE);
    fill();
    pre_ops[5] = at(pre_ops[4], n * HIDDEN_ROW - 4); /* post's first float on y's last */
    expect_overlap(STANDIN_PRE);
    fill();
    pre_ops[5] = pre_ops[3]; /* post on hc_base */
    expect_overlap(STANDIN_PRE);
    fill();
    pre_ops[4] = at(pre_ops[0], n * STREAM_ROW); /* y right after x: disjoint */
    pre_ops[5] = at(pre_ops[4], n * HIDDEN_ROW); /* post right after y: disjoint */
    expect_ok(STANDIN_PRE);

    /* post: y is residual in place, or overlaps nothing. */
    fill();
    post_ops[3] = post_ops[1];
    expect_ok(STANDIN_POST);
    CHECK(standin.last.pointer[0] == standin.last.pointer[2]);
    fill();
    post_ops[3] = at(post_ops[1], 16); /* shifted in place */
    expect_overlap(STANDIN_POST);
    fill();
    post_ops[3] = post_ops[0]; /* y on output */
    expect_overlap(STANDIN_POST);
    fill();
    post_ops[3] = at(post_ops[2], 0); /* y on post */
    expect_overlap(STANDIN_POST);

    /* post_pre: y may be residual and post_out may be post_in (same spans). */
    fill();
    pp_ops[7] = pp_ops[1];
    expect_ok(STANDIN_POST_PRE);
    fill();
    pp_ops[9] = pp_ops[2];
    expect_ok(STANDIN_POST_PRE);
    fill();
    pp_ops[7] = pp_ops[1];
    pp_ops[9] = pp_ops[2];
    expect_ok(STANDIN_POST_PRE);
    fill();
    pp_ops[9] = at(pp_ops[2], 4); /* post_out shifted against post_in */
    expect_overlap(STANDIN_POST_PRE);
    fill();
    pp_ops[8] = pp_ops[0]; /* z on xa: not an allowed in-place form */
    expect_overlap(STANDIN_POST_PRE);
    fill();
    pp_ops[7] = pp_ops[1];
    pp_ops[6] = at(pp_ops[1], n * STREAM_ROW - 4); /* scratch inside y (= residual) */
    expect_overlap(STANDIN_POST_PRE);
    fill();
    pp_ops[6] = at(pp_ops[8], 16); /* scratch inside z */
    expect_overlap(STANDIN_POST_PRE);
    fill();
    pp_ops[9] = pp_ops[6]; /* post_out on scratch */
    expect_overlap(STANDIN_POST_PRE);
    fill();
    pp_ops[7] = pp_ops[3]; /* y on hc_fn */
    expect_overlap(STANDIN_POST_PRE);
    fill();
    pp_ops[6] = at(pp_ops[7], n * STREAM_ROW); /* scratch right after y: disjoint */
    pp_ops[9] = at(pp_ops[8], n * HIDDEN_ROW); /* post_out right after z: disjoint */
    expect_ok(STANDIN_POST_PRE);

    /* head: out overlaps nothing. */
    fill();
    head_ops[4] = head_ops[0];
    expect_overlap(STANDIN_HEAD);
    fill();
    head_ops[4] = at(head_ops[1], 4 * 24576 * 4 - 16); /* out's start on hc_fn's last 16 bytes */
    expect_overlap(STANDIN_HEAD);
    fill();
    head_ops[4] = at(head_ops[1], 4 * 24576 * 4); /* out right after the [4, 24576] hc_fn: disjoint */
    expect_ok(STANDIN_HEAD);
}

int main(void) {
    test_sm_count();
    test_constants();
    test_calls();
    test_common_refusals();
    test_pointers(STANDIN_PRE, PRE_OPS, PRE_ALIGN);
    test_pointers(STANDIN_POST, POST_OPS, POST_ALIGN);
    test_pointers(STANDIN_POST_PRE, PP_OPS, PP_ALIGN);
    test_pointers(STANDIN_HEAD, HEAD_OPS, HEAD_ALIGN);
    test_overlaps();
    printf("HY4F_IHC_HPC_ABI PASS (%d checks)\n", checks);
    return 0;
}
