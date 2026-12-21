/* The GLM-5.3 workers' compiler-refusal guard (LD_PRELOAD, first in the list).
 *
 * The workers run precompiled CUDA images only: DeepGEMM and DeepEP find every kernel in
 * their frozen JIT caches. This library
 *   - refuses compiler processes (seccomp: no execve/execveat) once the worker asks for it;
 *   - refuses NVRTC compilation;
 *   - answers the only commands the two JIT runtimes still issue with a frozen cache:
 *     `<cuda>/bin/nvcc --version 2>&1` (the frozen compiler identity below, part of every
 *     DeepGEMM cache key) and DeepEP's `<cuda>/bin/cuobjdump -symbols <cubin> 2>&1` (the
 *     kernel's entry symbol). Every other command fails with EPERM and is counted.
 *
 * Ported from the guard of the official GLM-5.3 stage 655b018f: guard.c sha256
 * 72c7aa3d29dd917ce0df63d70237b199be535e6c0e10ede26fc12e677b826fef, built as no-compile.so
 * sha256 8d0132bd70c0bf101275ec941eda899f566de754d30d6c55f169918e88607403; r5-nvcc-version.inc
 * is that guard's file, unchanged.
 * Same behaviour as that guard, with one change: the
 * accepted commands are not compiled in but read at load time from the table file named by
 * IG_MIMO26F_GUARD_TABLE, which the launcher writes for the installed paths (DeepEP's cache keys
 * and cubin paths depend on where the build is installed). Table lines, tab-separated:
 *   version<TAB><command>
 *   symbols<TAB><command><TAB><reply line, without its newline>
 */
#define _GNU_SOURCE
#include <stddef.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

int r5_refuse_compiler_processes(void) {
    struct sock_filter policy[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_execve, 2, 0),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_execveat, 1, 0),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM)
    };
    struct sock_fprog program = {
        .len = (unsigned short)(sizeof(policy) / sizeof(policy[0])), .filter = policy
    };
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)) return -1;
    return (int)syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, SECCOMP_FILTER_FLAG_TSYNC, &program);
}

/* NVRTC_ERROR_COMPILATION is 6. This function is intentionally never forwarded. */
int nvrtcCompileProgram(void *program, int count, const char *const *options) {
    (void)program; (void)count; (void)options;
    static const char message[] = "R5_NVRTC_COMPILATION_REFUSED\n";
    ssize_t wrote = write(STDERR_FILENO, message, sizeof(message) - 1);
    (void)wrote;
    return 6;
}

/* Serve the frozen compiler identity without allowing a compiler process. */
#include "r5-nvcc-version.inc"

static _Thread_local FILE *version_pipe;
static _Atomic unsigned served_count;
static _Atomic unsigned denied_count;
static _Atomic unsigned symbol_count;

unsigned r5_nvcc_versions_served(void) {
    return atomic_load_explicit(&served_count, memory_order_relaxed);
}

unsigned r5_nonversion_commands_denied(void) {
    return atomic_load_explicit(&denied_count, memory_order_relaxed);
}

unsigned r5_cuobjdump_symbols_served(void) {
    return atomic_load_explicit(&symbol_count, memory_order_relaxed);
}

/* The accepted commands: read once, before any thread or seccomp filter exists. */
struct row { const char *command; const char *reply; size_t reply_len; int version; };
static struct row *rows;
static size_t row_count;
static char *table_text;
static int table_error;

int r5_guard_table_rows(void) {
    return table_error ? -1 : (int)row_count;
}

static int parse_table(char *text) {
    size_t capacity = 0;
    for (char *line = text; line && *line;) {
        char *next = strchr(line, '\n');
        if (next) *next++ = '\0';
        char *tab = strchr(line, '\t');
        if (!tab) return -1;
        *tab = '\0';
        char *command = tab + 1;
        int version = strcmp(line, "version") == 0;
        char *reply = NULL;
        if (!version) {
            if (strcmp(line, "symbols") != 0) return -1;
            char *second = strchr(command, '\t');
            if (!second) return -1;
            *second = '\0';
            /* The reply is the line `cuobjdump -symbols` prints, newline included. */
            size_t length = strlen(second + 1);
            reply = malloc(length + 2);
            if (!reply) return -1;
            memcpy(reply, second + 1, length);
            reply[length] = '\n';
            reply[length + 1] = '\0';
        }
        if (row_count == capacity) {
            capacity = capacity ? capacity * 2 : 32;
            struct row *grown = realloc(rows, capacity * sizeof(*rows));
            if (!grown) return -1;
            rows = grown;
        }
        rows[row_count].command = command;
        rows[row_count].reply = reply;
        rows[row_count].reply_len = reply ? strlen(reply) : 0;
        rows[row_count].version = version;
        ++row_count;
        line = next;
    }
    return 0;
}

__attribute__((constructor)) static void load_table(void) {
    const char *path = getenv("IG_MIMO26F_GUARD_TABLE");
    if (!path || !*path) return;  /* no table: every command is refused */
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0 || st.st_size <= 0 || st.st_size > (1 << 20)) {
        table_error = 1;
        if (fd >= 0) close(fd);
        return;
    }
    table_text = malloc((size_t)st.st_size + 1);
    ssize_t got = table_text ? read(fd, table_text, (size_t)st.st_size) : -1;
    close(fd);
    if (got != st.st_size) {
        table_error = 1;
        return;
    }
    table_text[got] = '\0';
    if (parse_table(table_text) != 0) {
        table_error = 1;
        row_count = 0;
    }
}

FILE *popen(const char *command, const char *mode) {
    if (command && mode && !version_pipe && strcmp(mode, "r") == 0) {
        for (size_t i = 0; i < row_count; ++i) {
            if (strcmp(command, rows[i].command) != 0) continue;
            if (rows[i].version) {
                version_pipe = fmemopen((void *)r5_version, sizeof(r5_version), "r");
                if (version_pipe) atomic_fetch_add_explicit(&served_count, 1, memory_order_relaxed);
            } else {
                version_pipe = fmemopen((void *)rows[i].reply, rows[i].reply_len, "r");
                if (version_pipe) atomic_fetch_add_explicit(&symbol_count, 1, memory_order_relaxed);
            }
            return version_pipe;
        }
    }
    atomic_fetch_add_explicit(&denied_count, 1, memory_order_relaxed);
    if (command) fprintf(stderr, "R5_UNEXPECTED_NATIVE_COMMAND: %s\n", command);
    errno = EPERM;
    return NULL;
}

int pclose(FILE *stream) {
    if (version_pipe != NULL && stream == version_pipe) {
        version_pipe = NULL;
        return fclose(stream);
    }
    errno = EINVAL;
    return -1;
}
