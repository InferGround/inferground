/* d41f_abi_engram_table.h - the resident Engram row table and its device fetch.
 *
 * What this replaces
 * ------------------
 * Before this entry the prefill read the two Engram tables from the checkpoint
 * once per forward: `model40::gather_rows` opened the shard and issued one
 * positioned read per row (49,152 reads at 512 tokens, 48,943 file pages,
 * 200.47 MB of page traffic for 6.49 MB of rows). The reference does not touch
 * a filesystem in the forward at all. At init it writes each rank's shard into
 * a resident buffer and every forward hashes on the device and calls the
 * buffer's fetch before the layer loop:
 *
 *   DeepInfer  deepinfer/model_executor/models/v4_modules/engram.py:195-212
 *              `EngramRuntime.initialize` -> `EngramBuffer.write`
 *   DeepInfer  deepinfer/model_executor/models/v4_modules/engram.py:214-219
 *              `fetch` -> one hook per layer, consumed at layer 1/14
 *   vendor     csrc/buffers/engram.hpp:109-155   `write`
 *              csrc/buffers/engram.hpp:157-249   `fetch`
 *              csrc/kernels/engram/engram.hpp:20-88  `launch_engram_fetch`
 *              deep_ep/include/deep_ep/impls/engram/engram_fetch.cuh:48-96
 *              deep_ep/include/deep_ep/impls/engram/engram_fetch_wait.cuh:11-29
 *
 * What this port keeps, and what it changes
 * -----------------------------------------
 * Kept: the padded sharded layout (`engram_parameters.py:26-34`), the one-time
 * write of each rank's `[rows_per_rank, 256]` weight shard and `[rows_per_rank,
 * 8]` scale shard, the per-rank storage windows the fetch resolves an owner
 * through (`engram_fetch.cuh:105-126`), one fetch launch for all layers, and a
 * per-layer receive region the layers consume.
 *
 * Changed: the transport. The reference's storage is CPU RDMA memory and its
 * fetch issues `gin.get` through NCCL GIN (`engram_fetch.cuh:124-129`) with a
 * wait kernel (`engram_fetch_wait.cuh:11-29`). This port has no DeepEP comm
 * context and no NCCL communicator: DeepEP's EngramBuffer is a pybind object
 * whose `comm::Context` needs an NCCL device communicator and DeepJIT, and this
 * port deliberately links neither. The eight ranks run on one host, so the same sharded bytes live
 * in one POSIX shared mapping that every rank maps; `cudaHostRegister` makes it
 * device-visible and the fetch kernel reads the owner's window over PCIe. The
 * addressing, the layout and the lifecycle are the reference's; the link is the
 * port's. The wait is not a kernel: a copy kernel is stream-ordered, so the
 * layer that consumes a receive region is ordered after the fetch that filled
 * it. That difference is recorded in the run manifest, not hidden.
 *
 * Layout (one mapping, all offsets in bytes)
 * ------------------------------------------
 *   for each layer l, in the checkpoint's layer order:
 *     weight windows: num_ranks blocks of rows_per_rank[l] * 256 bytes
 *     scale  windows: num_ranks blocks of rows_per_rank[l] * 8 bytes
 * A block's base is the rank's storage window; row `master` lives at
 * `window[owner] + local * row_bytes`, `owner = master / rows_per_rank`,
 * `local = master % rows_per_rank` (engram_fetch.cuh:118-126). Row
 * `master_rows[l]` is the first alignment row: it exists in the padded space but
 * is not data, and `d41f_engram_fetch` refuses it (`master_rows` bound).
 *
 * The table's own extent is `2 * (weight_bytes + scale_bytes)` at most; the
 * caller passes the layer descriptors, not a layout. Every pointer is the
 * caller's and stays alive for the call.
 *
 * Status codes are d41f_abi.h's; a refusal leaves a message in
 * `d41f_last_error`.
 */
#ifndef D41F_ABI_ENGRAM_TABLE_H
#define D41F_ABI_ENGRAM_TABLE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* One shared mapping. `host` is the CPU address all ranks see; `device` is the
 * device-visible address after `d41f_engram_table_pin` (equal to `host` on a
 * unified-addressing device). A host build leaves `device` null and `pinned` 0,
 * and its fetch copies from `host` on the CPU. */
typedef struct d41f_engram_table {
    void *host;
    void *device;
    int64_t bytes;
    int32_t pinned;
    int32_t reserved;
} d41f_engram_table;

/* The largest rank count the fetch can address (DeepEP's workspace allows more,
 * but this port's Engram group is the EP world, at most eight). */
#define D41F_ENGRAM_MAX_RANKS 8

/* The largest number of Engram layers one fetch can cover (the pinned config
 * mounts two; DeepEP's EngramWorkspace reserves eight). */
#define D41F_ENGRAM_MAX_LAYERS 8

/* One layer's descriptors inside the resident table.
 *
 * `weight_window[r]` / `scale_window[r]` are rank r's storage window bases for
 * this layer: `table + weight_offset + r * rows_per_rank * 256` and
 * `table + scale_offset + r * rows_per_rank * 8`. They are passed explicitly
 * because the owner resolution is the part a monolithic `row * row_bytes`
 * address would silently skip.
 */
typedef struct d41f_engram_layer {
    const void *weight_window[D41F_ENGRAM_MAX_RANKS];
    const void *scale_window[D41F_ENGRAM_MAX_RANKS];
    void *fetched;      /* [num_tokens * entries_per_token, 256] fp8 rows */
    float *fetched_sf;  /* [num_tokens * entries_per_token, 8] f32 scales */
    int64_t rows_per_rank;
    int64_t master_rows;
} d41f_engram_layer;

typedef struct d41f_engram_fetch_args {
    const int32_t *indices; /* [num_layers, num_tokens, entries_per_token] i32 */
    int32_t num_layers;
    int32_t num_tokens;
    int32_t entries_per_token;
    int32_t row_bytes; /* 256 */
    int32_t sf_cols;   /* 8 */
    d41f_engram_layer layers[D41F_ENGRAM_MAX_LAYERS];
} d41f_engram_fetch_args;

/* Opens or creates `path` with exactly `bytes` bytes and maps it MAP_SHARED.
 * The file is created when absent and truncated when short, so the first rank
 * to arrive allocates and the others attach; a size mismatch after truncation
 * is an error. On success `out->host` is non-null and `out->bytes == bytes`. */
int32_t d41f_engram_table_open(const char *path, int64_t bytes, d41f_engram_table *out);

/* Makes the mapping device-visible. Device build: cudaHostRegister with
 * cudaHostRegisterMapped plus cudaHostGetDevicePointer. Host build: no-op with
 * `device = host`, `pinned = 0`, so the CPU fetch path is exercised. */
int32_t d41f_engram_table_pin(d41f_engram_table *table);

/* Unregisters and unmaps. Safe on a zeroed handle and idempotent. */
int32_t d41f_engram_table_release(d41f_engram_table *table);

/* Gathers the rows `indices` names for every layer into that layer's receive
 * region. Device build: one kernel over all layers (the reference's one launch),
 * reading each row from its owner's window. Host build (and every CPU test):
 * the same addressing and the same ue8m0 -> f32 conversion on the CPU.
 *
 * `master_rows` bounds the index: a row at or past it is the first alignment row
 * and is refused before any copy. `stream` is the caller's CUDA stream
 * (`NULL` = the default stream) and is ignored by the host body. */
int32_t d41f_engram_fetch(const d41f_engram_fetch_args *args, void *stream);

/* The CPU body of the same fetch, always compiled and never entering CUDA.
 *
 * The forward uses `d41f_engram_fetch`: device build -> one kernel, host build
 * -> this body. The load-time boundary self-check uses this entry *before* the
 * mapping is pinned, so the same addressing and the same ue8m0 conversion are
 * compared against the checkpoint without a device. Keeping it a separate
 * symbol rather than a runtime flag is deliberate: a flag would put a CPU body
 * behind a device-build entry that a wrong flag could reach with device
 * pointers. */
int32_t d41f_engram_fetch_host(const d41f_engram_fetch_args *args);

#ifdef __cplusplus
}
#endif

#endif /* D41F_ABI_ENGRAM_TABLE_H */
