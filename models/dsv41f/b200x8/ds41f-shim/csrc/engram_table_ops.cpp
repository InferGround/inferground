/* engram_table_ops.cpp - the resident Engram table and its fetch, host side.
 *
 * Contract: csrc/d41f_abi_engram_table.h (the layout and the reference mapping
 * are documented there). This file owns the four host-side operations: create/
 * map the shared segment, pin it for the device, release it, and the CPU body of
 * the fetch. A device build routes the fetch to csrc/cuda/w6_engram_fetch_cuda
 * .cu; the CPU body stays in the archive for host builds, where it is the only
 * body, and is exactly what the boundary tests run.
 *
 * No torch, no pybind, no DeepEP comm: the segment is a POSIX mapping, so a
 * mock build can exercise the whole table lifecycle and the owner-resolution
 * arithmetic without a GPU.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
#include "d41f_abi.h"
#include "d41f_abi_engram_table.h"
#include "d41f_internal.h"

#include <cerrno>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(DS41F_WITH_CUDA_OPS)
#include <cuda_runtime.h>
#endif

/* The device launcher, defined only when the CUDA translation unit is in the
 * build. The marker comes from build.rs, exactly like the Engram gate's
 * D41F_ENGRAM_DEVICE: the host body must not exist in a device build, or a
 * device pointer could reach it as a host address. */
#if defined(D41F_ENGRAM_FETCH_DEVICE)
extern "C" int32_t d41f_engram_fetch_launch(const d41f_engram_fetch_args *args, void *stream);
#endif

namespace {

void set_error(const char *format, ...) {
    char message[512];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
}

int32_t fail(int32_t code, const char *format, ...) {
    char message[512];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

/* One ue8m0 byte -> the f32 power of two it denotes. The byte *is* the
 * exponent, so this is exact: 2^(b - 127), and 0xff is NaN, the one value with
 * no finite power (the same rule as Weights::gemm_weight's Rust twin). */
float ue8m0_to_f32(unsigned char byte) {
    if (byte == 0xff) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return std::exp2(static_cast<float>(byte) - 127.0f);
}

bool range_ok(int64_t bytes) {
    return bytes > 0 && bytes <= (int64_t)PTRDIFF_MAX;
}

/* Creates or attaches `path` with exactly `bytes` bytes. Every rank calls this
 * with the same arguments; the first one truncates, the rest see the final size.
 * A file that exists with another size is an error, not a resize: resizing a
 * live table under another rank is a corruption bug, not a recovery. */
int32_t open_mapping(const char *path, int64_t bytes, d41f_engram_table *out) {
    const int fd = open(path, O_RDWR | O_CREAT, 0600);
    if (fd < 0) {
        return fail(D41F_ERR_BACKEND, "engram table open(%s): %s", path, std::strerror(errno));
    }
    struct stat info;
    if (fstat(fd, &info) != 0) {
        const int saved = errno;
        close(fd);
        return fail(D41F_ERR_BACKEND, "engram table fstat(%s): %s", path, std::strerror(saved));
    }
    if (info.st_size != (off_t)bytes) {
        if (info.st_size != 0) {
            close(fd);
            return fail(D41F_ERR_INVALID,
                        "engram table %s is %lld bytes, expected %lld (another rank created a "
                        "different geometry)",
                        path, (long long)info.st_size, (long long)bytes);
        }
        if (ftruncate(fd, (off_t)bytes) != 0) {
            const int saved = errno;
            close(fd);
            return fail(D41F_ERR_BACKEND, "engram table ftruncate(%s, %lld): %s", path,
                        (long long)bytes, std::strerror(saved));
        }
    }
    void *mapped = mmap(nullptr, (size_t)bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) {
        return fail(D41F_ERR_BACKEND, "engram table mmap(%s, %lld): %s", path, (long long)bytes,
                    std::strerror(errno));
    }
    out->host = mapped;
    out->device = nullptr;
    out->bytes = bytes;
    out->pinned = 0;
    out->reserved = 0;
    return D41F_OK;
}

}  // namespace

extern "C" int32_t d41f_engram_table_open(const char *path, int64_t bytes,
                                          d41f_engram_table *out) {
    if (path == nullptr || out == nullptr) {
        return fail(D41F_ERR_INVALID, "engram table open: null path or output");
    }
    if (!range_ok(bytes)) {
        return fail(D41F_ERR_INVALID, "engram table open: %lld bytes is not a positive mapping",
                    (long long)bytes);
    }
    if (out->host != nullptr) {
        return fail(D41F_ERR_INVALID, "engram table open: the handle already owns a mapping");
    }
    return open_mapping(path, bytes, out);
}

extern "C" int32_t d41f_engram_table_pin(d41f_engram_table *table) {
    if (table == nullptr || table->host == nullptr) {
        return fail(D41F_ERR_INVALID, "engram table pin: no mapping");
    }
#if defined(DS41F_WITH_CUDA_OPS)
    const cudaError_t registered =
        cudaHostRegister(table->host, (size_t)table->bytes, cudaHostRegisterMapped);
    if (registered != cudaSuccess) {
        return fail(D41F_ERR_BACKEND,
                    "engram table pin: cudaHostRegister(%lld bytes): %s (a shared host mapping "
                    "the device cannot reach would make every fetch a CPU copy)",
                    (long long)table->bytes, cudaGetErrorString(registered));
    }
    void *device = nullptr;
    const cudaError_t pointer = cudaHostGetDevicePointer(&device, table->host, 0);
    if (pointer != cudaSuccess || device == nullptr) {
        cudaHostUnregister(table->host);
        return fail(D41F_ERR_BACKEND, "engram table pin: cudaHostGetDevicePointer: %s",
                    cudaGetErrorString(pointer));
    }
    table->device = device;
    table->pinned = 1;
    return D41F_OK;
#else
    /* Host build: there is no device, so the fetch's CPU body reads the same
     * mapping. Saying `pinned = 0` keeps the manifest honest about which body
     * ran instead of letting a host address look like a device one. */
    table->device = table->host;
    table->pinned = 0;
    return D41F_OK;
#endif
}

extern "C" int32_t d41f_engram_table_release(d41f_engram_table *table) {
    if (table == nullptr || table->host == nullptr) {
        return D41F_OK;
    }
#if defined(DS41F_WITH_CUDA_OPS)
    if (table->pinned != 0) {
        const cudaError_t unregistered = cudaHostUnregister(table->host);
        if (unregistered != cudaSuccess) {
            return fail(D41F_ERR_BACKEND, "engram table release: cudaHostUnregister: %s",
                        cudaGetErrorString(unregistered));
        }
    }
#endif
    if (munmap(table->host, (size_t)table->bytes) != 0) {
        return fail(D41F_ERR_BACKEND, "engram table release: munmap: %s", std::strerror(errno));
    }
    table->host = nullptr;
    table->device = nullptr;
    table->bytes = 0;
    table->pinned = 0;
    return D41F_OK;
}

namespace {

/* Refuses an index outside the layer's master rows. `master_rows` is the first
 * alignment row; it exists in the padded space but is not data, and no hash
 * produces it (`engram_parameters.py:26-34`, `hugging_face/weights.py:379-382`).
 * Refusing it keeps the port's old rule instead of returning the zero weights
 * and unit scales the padding holds. */
int32_t check_row(const d41f_engram_fetch_args *args, int layer, int slot, int32_t row) {
    const d41f_engram_layer &spec = args->layers[layer];
    if (row < 0 || (int64_t)row >= spec.master_rows) {
        return fail(D41F_ERR_INVALID,
                    "engram fetch: layer %d entry %d is row %d, outside the %lld master rows "
                    "(rows [%lld, ...) are alignment padding and not data)",
                    layer, slot, row, (long long)spec.master_rows, (long long)spec.master_rows);
    }
    const int64_t owner = (int64_t)row / spec.rows_per_rank;
    if (owner >= D41F_ENGRAM_MAX_RANKS || spec.weight_window[owner] == nullptr ||
        spec.scale_window[owner] == nullptr) {
        return fail(D41F_ERR_INVALID,
                    "engram fetch: layer %d row %d resolves to owner %lld, which has no window "
                    "in this call",
                    layer, (int)row, (long long)owner);
    }
    return D41F_OK;
}

/* Whether the driver calls this pointer device memory. This is the one check
 * that separates the two bodies' index classes without reading the buffer; it
 * is what turns "the host body got device indices" from a SIGSEGV into a
 * refusal that names itself. A CPU-only build has no driver and no such
 * class. */
#if defined(DS41F_WITH_CUDA_OPS)
bool pointer_is_device(const void *pointer) {
    cudaPointerAttributes attributes;
    std::memset(&attributes, 0, sizeof(attributes));
    const cudaError_t queried = cudaPointerGetAttributes(&attributes, pointer);
    if (queried != cudaSuccess) {
        /* Unregistered host memory answers with an error here; that is the
         * host body's expected class, so clear the error and say host. */
        cudaGetLastError();
        return false;
    }
    return attributes.type == cudaMemoryTypeDevice;
}
#endif

/* Shape validation: everything both bodies can decide without reading the
 * index buffer. This is the half of the old validate() that is true of both
 * entries, and the device body stops here. In a device run `args->indices` is
 * cudaMalloc memory, so walking it on the CPU is a load of a device address:
 * a SIGSEGV with no CUDA error and no backtrace. */
int32_t validate_shape(const d41f_engram_fetch_args *args, int64_t *entries) {
    if (args == nullptr || args->indices == nullptr) {
        return fail(D41F_ERR_INVALID, "engram fetch: null arguments");
    }
    if (args->num_layers <= 0 || args->num_layers > D41F_ENGRAM_MAX_LAYERS ||
        args->num_tokens <= 0 || args->entries_per_token <= 0) {
        return fail(D41F_ERR_INVALID,
                    "engram fetch: %d layers, %d tokens, %d entries per token is not a fetch",
                    args->num_layers, args->num_tokens, args->entries_per_token);
    }
    if (args->row_bytes != 256 || args->sf_cols != 8) {
        return fail(D41F_ERR_INVALID,
                    "engram fetch: row %d bytes and %d scale columns; the table is 256 and 8",
                    args->row_bytes, args->sf_cols);
    }
    *entries = (int64_t)args->num_tokens * args->entries_per_token;
    /* Validate every layer before writing one byte: a refusal must not leave a
     * half-filled receive region that a later layer reads as fetched rows. */
    for (int layer = 0; layer < args->num_layers; ++layer) {
        const d41f_engram_layer &spec = args->layers[layer];
        if (spec.fetched == nullptr || spec.fetched_sf == nullptr) {
            return fail(D41F_ERR_INVALID, "engram fetch: layer %d has no receive region", layer);
        }
        if (spec.rows_per_rank <= 0 || spec.master_rows <= 0) {
            return fail(D41F_ERR_INVALID, "engram fetch: layer %d geometry is empty", layer);
        }
    }
    return D41F_OK;
}

/* The per-index walk: the half of the old validate() that reads
 * `args->indices`, and therefore the half only the host body may run. It still
 * runs to completion before host_fetch writes one byte, so a refusal cannot
 * leave a half-filled receive region that a later layer reads as fetched rows. */
int32_t validate_indices(const d41f_engram_fetch_args *args, int64_t entries) {
    for (int layer = 0; layer < args->num_layers; ++layer) {
        for (int64_t slot = 0; slot < entries; ++slot) {
            const int32_t status =
                check_row(args, layer, (int)slot, args->indices[layer * entries + slot]);
            if (status != D41F_OK) {
                return status;
            }
        }
    }
    return D41F_OK;
}

int32_t host_fetch(const d41f_engram_fetch_args *args, int64_t entries) {
    for (int layer = 0; layer < args->num_layers; ++layer) {
        const d41f_engram_layer &spec = args->layers[layer];
        for (int64_t slot = 0; slot < entries; ++slot) {
            const int32_t row = args->indices[layer * entries + slot];
            const int64_t owner = (int64_t)row / spec.rows_per_rank;
            const int64_t local = (int64_t)row - owner * spec.rows_per_rank;
            const unsigned char *weight =
                (const unsigned char *)spec.weight_window[owner] + (size_t)local * 256;
            std::memcpy((unsigned char *)spec.fetched + (size_t)slot * 256, weight, 256);
            const unsigned char *scale =
                (const unsigned char *)spec.scale_window[owner] + (size_t)local * 8;
            float *out_sf = spec.fetched_sf + (size_t)slot * 8;
            for (int column = 0; column < 8; ++column) {
                out_sf[column] = ue8m0_to_f32(scale[column]);
            }
        }
    }
    return D41F_OK;
}

}  // namespace

extern "C" int32_t d41f_engram_fetch_host(const d41f_engram_fetch_args *args) {
    int64_t entries = 0;
    int32_t status = validate_shape(args, &entries);
    if (status != D41F_OK) {
        return status;
    }
#if defined(DS41F_WITH_CUDA_OPS)
    if (pointer_is_device(args->indices)) {
        return fail(D41F_ERR_INVALID,
                    "engram fetch: the host body received a device index buffer; reading it on "
                    "the CPU is a SIGSEGV with no CUDA error. Use the device entry.");
    }
#endif
    status = validate_indices(args, entries);
    if (status != D41F_OK) {
        return status;
    }
    return host_fetch(args, entries);
}

extern "C" int32_t d41f_engram_fetch(const d41f_engram_fetch_args *args, void *stream) {
    int64_t entries = 0;
    int32_t status = validate_shape(args, &entries);
    if (status != D41F_OK) {
        return status;
    }
#if defined(D41F_ENGRAM_FETCH_DEVICE)
    (void)entries;
#if defined(DS41F_WITH_CUDA_OPS)
    if (!pointer_is_device(args->indices)) {
        return fail(D41F_ERR_INVALID,
                    "engram fetch: the device entry received a host index buffer; the kernel "
                    "reads indices as device memory, so a host buffer belongs to the host body");
    }
#endif
    return d41f_engram_fetch_launch(args, stream);
#else
    (void)stream;
    status = validate_indices(args, entries);
    if (status != D41F_OK) {
        return status;
    }
    return host_fetch(args, entries);
#endif
}
