#ifndef DEEP_EP_CABI_H
#define DEEP_EP_CABI_H
/* deep_ep_cabi.h -- InferGround C ABI over vendored DeepEP v1.2.1 intranode kernels.
 *
 * This header is OUR adapter surface, not upstream code. It lets our engine
 * call the upstream device-side dispatch/combine kernels without PyTorch,
 * NVSHMEM or NCCL-Gin. The opaque buffer owns a self-written host container
 * built on CUDA VMM (POSIX_FD shareable handles) + pidfd_getfd, mirroring the
 * already-validated ig-ep-cli path, because legacy cudaIpc* is unusable on
 * B200.
 *
 * Design notes:
 *   - Every tensor is a raw pointer with explicit shape/dtype. Nothing here
 *     allocates the big variable-size tensors; the caller preallocates them.
 *   - The handle owns the cached batch metadata (rank/channel prefix matrices
 *     and send_head) so dispatch -> combine can replay it without the caller
 *     carrying C++ types.
 *   - All failure modes are returned as deep_ep_status; the human-readable
 *     detail is available from deep_ep_last_error() (thread-local).
 *   - Default OFF: nothing links this unless the EP lane build enables it.
 *
 * Upstream pin: DeepEP tag v1.2.1, commit
 * 9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee (MIT).
 */
#include <stddef.h>
#include <stdint.h>

#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Per-rank switch bitmap exchanged in the peer handshake (deep_ep_buffer_flags).
 * Bit 0 = IG_EP_AGRS; bit 1 = IG_EP_CFT_COUNTED (Q1 sub-item (iv) P-B counted
 * completion, default off); bit 2 = IG_DETERMINISTIC (N4-b canonical dispatch
 * order, default off). Every rank of the group must report the same word. */
#define DEEP_EP_FLAG_AGRS 0x1
#define DEEP_EP_FLAG_CFT_COUNTED 0x2
#define DEEP_EP_FLAG_DETERMINISTIC 0x4

/* Opaque host container: local VMM buffer + peer mappings + workspace +
 * mapped counters + communication stream. */
typedef struct deep_ep_buffer deep_ep_buffer;

/* Opaque cached dispatch metadata: rank/channel prefix matrices and send_head. */
typedef struct deep_ep_handle deep_ep_handle;

typedef enum deep_ep_status {
    DEEP_EP_OK                     = 0,
    DEEP_EP_ERR_INVALID_ARG        = 1,  /* bad rank/ranks/hidden/topk/alignment/null */
    DEEP_EP_ERR_CUDA               = 2,  /* any CUDA/driver error; see last_error */
    DEEP_EP_ERR_UNSUPPORTED_RANKS  = 3,  /* not in {2,4,8} */
    DEEP_EP_ERR_UNSUPPORTED_DTYPE  = 4,  /* combine is bf16-only */
    DEEP_EP_ERR_UNSUPPORTED_HIDDEN = 5,  /* hidden_int4 odd, or hidden not multiple of 8 */
    DEEP_EP_ERR_LAYOUT             = 6,  /* buffers/topk shape mismatch */
    DEEP_EP_ERR_NOT_READY          = 7,  /* sync() not completed / peer unmapped */
    DEEP_EP_ERR_TIMEOUT            = 8,  /* moe_recv_counter poll timeout */
    DEEP_EP_ERR_INTERNAL           = 9
} deep_ep_status;

typedef struct deep_ep_init_args {
    int32_t rank;             /* 0..num_ranks-1 */
    int32_t num_ranks;        /* 2, 4 or 8 (single-node NVLink) */
    int32_t device_id;        /* CUDA device for this rank */
    int32_t num_sms;          /* even; 0 -> default 20; channels = num_sms/2 */
    int32_t num_experts;      /* global expert count, e.g. 256 */
    int32_t num_topk;         /* per-token top-k, e.g. 6; 1..32 */
    int32_t hidden;           /* bf16 element count, e.g. 4096 */
    int32_t expert_alignment; /* >= 1; default 1 */
    int32_t num_max_nvl_chunked_send_tokens; /* 0 -> default 6 */
    int32_t num_max_nvl_chunked_recv_tokens; /* 0 -> default 256 */
    int64_t num_nvl_bytes;    /* 0 => auto via deep_ep_nvl_size_hint() */
    /* Optional rank->expert placement, length num_experts. NULL uses the
     * upstream contiguous default (expert / (num_experts/num_ranks)). The
     * vendored intranode kernels assume contiguous placement, so a non-NULL
     * map is validated and recorded but must be contiguous for A2. */
    const int32_t* expert_to_rank;
    /* N4-b deterministic carrier (default 0, IG_DETERMINISTIC=1): canonical
     * sort of the dispatch outputs, a contrasting port of upstream DeepEP's
     * deterministic_sort (see deep_ep_deterministic.h for the port record and
     * what the wrapper passes through unchanged). The engine routes this from
     * its validated IG_DETERMINISTIC startup check; the value must be 0 or 1
     * (anything else is refused), and it joins the peer handshake flag word,
     * so a per-rank disagreement fails loud at sync(). Unset keeps every path
     * bit-identical to the default build. */
    int32_t deterministic;
} deep_ep_init_args;

/* --- size helper (mirrors upstream Config::get_nvl_buffer_size_hint) --- */
deep_ep_status deep_ep_nvl_size_hint(int32_t num_ranks,
                                     int32_t hidden,
                                     int32_t num_sms,
                                     int32_t num_max_nvl_chunked_send_tokens,
                                     int32_t num_max_nvl_chunked_recv_tokens,
                                     int64_t* out_num_nvl_bytes);

/* --- peer rendezvous: shell exchanges {pid, fd} via VMM/POSIX_FD + pidfd_getfd --- */
deep_ep_status deep_ep_buffer_create(const deep_ep_init_args* args,
                                     const char* rendezvous_dir,
                                     deep_ep_buffer** out);
/* Exchange and map every peer buffer. Must be called by all ranks. */
deep_ep_status deep_ep_buffer_sync(deep_ep_buffer* buf);
/* Device barrier across the local node, then release every mapping. */
deep_ep_status deep_ep_buffer_destroy(deep_ep_buffer* buf);
/* Standalone device barrier (used before reusing the buffer across batches). */
deep_ep_status deep_ep_buffer_barrier(deep_ep_buffer* buf, cudaStream_t stream);

/* --- Stage-1.4 S4-lite-EP3 AgRs carrier (default off, IG_EP_AGRS=1) ---
 * 1 when this buffer was created with the AgRs all-gather/reduce-scatter
 * transport armed. Unset keeps every call on the vendored DeepEP kernels and
 * allocates nothing extra. The switch word joins the peer handshake, so a
 * per-rank disagreement is refused at sync() instead of deadlocking. */
int deep_ep_buffer_agrs_active(const deep_ep_buffer* buf);
int32_t deep_ep_buffer_flags(const deep_ep_buffer* buf);
/* --- Stage-2 round-6 V6b trace (default off, IG_AGRS_WAIT_TRACE=1) ---
 * Print this rank's device-side AgRs combine wait trace to stderr: one
 * AGRS_TRACE_PUB line per recorded invocation (capped by
 * IG_AGRS_WAIT_TRACE_LINES, default 200) carrying t_publish_ns, wait_us,
 * work_us, last_ready_us_after_publish, already_ready_mask and the round-6
 * transport split prep_us (partial copy + memory_fence + pre-flag barrier),
 * flag_us (the released rs_ready store) and kernel_total_us (kernel start -> all
 * peers ready); an optional AGRS_TRACE_ELIDED / AGRS_TRACE_OVERFLOW line; then
 * the always-printed AGRS_TRACE_SUMMARY line (calls / wait median / p90 / min /
 * max / work median), AGRS_TRACE_ARRIVAL (publish_to_last_ready_us median / p90
 * / min / max, the median count of peers already ready at the first poll, the
 * prep / flag / kernel_total medians, and launch_gap_us_median) and
 * AGRS_TRACE_PEERLAG (median lag after publish for p0..p7, `na` when a peer was
 * always already ready). AGRS_TRACE_CLOCK states the timebase
 * (source=globaltimer ns=1; CUDA 13 removed the cudaDeviceProp clock-rate
 * field, so the device records %globaltimer nanoseconds directly and no clock
 * rate is read).
 *
 * The engine-side launch gap is not a device record: the engine times the
 * interval between the local expert chain's last op and the RS kernel launch
 * with one CUDA event pair per layer and hands the run-wide median to the dump
 * with deep_ep_agrs_trace_note_launch_gap() before calling the dump.
 * launch_gap_us_median then prints that median, or `na` when no engine sample
 * reached the dump (a pure C-ABI driver / no decode step) -- never a
 * misleading 0.00.
 *
 * The same switch arms the cross-rank clock comparability probe at
 * buffer_sync: AGRS_TRACE_XRANK_CLOCK lines print this rank's own
 * {globaltimer, clock64, seq} samples (one per probe round, taken immediately
 * after a device-wide barrier on every rank) and
 * AGRS_TRACE_XRANK_CLOCK_VERDICT states whether the per-GPU %globaltimer is a
 * common timebase (spread within a few us => absolute t_publish_ns values are
 * comparable across rank logs; >= 100 us => they are not, compare durations
 * only). The probe samples are also written to
 * <rendezvous_dir>/agrs_clock_rank<N>.txt in the same line format.
 *
 * Host-side and outside every graph: one device drain plus one cudaMemcpy at
 * process exit. Returns DEEP_EP_ERR_INVALID_ARG when the switch was not armed
 * for this buffer, DEEP_EP_ERR_CUDA when a CUDA call fails, and DEEP_EP_OK
 * otherwise; a second call on the same buffer is a no-op. */
deep_ep_status deep_ep_agrs_trace_dump(deep_ep_buffer* buf);
/* Stage-2 round-6 transport split (same switch, engine side): hand the dump the
 * engine-measured launch gap -- the median of the per-layer CUDA-event intervals
 * from the local expert chain's last op to just before the RS kernel launch --
 * and the number of samples that median covers. Host-only bookkeeping (no CUDA
 * call, no allocation, no device access); call it once before the dump. A
 * samples == 0 call is legal and leaves the field unset, so the dump prints
 * launch_gap_us_median=na instead of a misleading 0.00. Returns
 * DEEP_EP_ERR_INVALID_ARG on a null buffer, an unarmed trace, or a negative/NaN
 * median. */
deep_ep_status deep_ep_agrs_trace_note_launch_gap(deep_ep_buffer* buf, double median_us,
                                                  uint32_t samples);
/* Stage-2 round-6 (default off): dump the device-side trace of the VENDORED
 * intranode::combine the short lane runs (deep_ep_combine -> intranode::combine,
 * armed at create by IG_INTRANODE_COMBINE_TRACE=1). Host-side and outside every
 * graph: one device drain plus one cudaMemcpy of the whole ring at process exit.
 *
 * Prints, per rank, the named overflow / bad-group / per-peer-lag lines and always
 * the summary line
 *   INTRANODE_COMBINE_SUMMARY rank=N calls=.. pushed_us_median=.. p90=..
 *       ready_after_push_us_median=.. p90=.. min=.. max=..
 *       kernel_total_us_median=.. peers_already_at_first_poll_median=..
 * and copies that same summary into `out` (when out != NULL and cap is large
 * enough), so the caller can append it to the profiler sink: the collector drops
 * *.log, so a stderr-only line is not guaranteed to survive. A figure with no
 * sample prints `na`, never a misleading 0.00.
 *
 * Returns 1 when a summary was produced, 0 when the switch is not armed for this
 * buffer (nothing is printed or read), and -1 on a CUDA/internal error (see
 * deep_ep_last_error()). A second call on the same buffer is a no-op.
 *
 * The traced kernel itself is compiled only into a build made with
 * scripts/dsv4/deepep-a1-build.sh --combine-trace (which applies
 * scripts/dsv4/patches/intranode-combine-trace.patch); asking for the switch on a
 * build without that support fails at create, by name. */
int deep_ep_intranode_combine_trace_dump(deep_ep_buffer* buf, char* out, size_t cap);

/* --- Q1 sub-item (iv) P-B counted-completion carrier (default off,
 * IG_EP_CFT_COUNTED=1). 1 when this buffer appended the counted block
 * (payload parity double bank + cumulative u64 counters + baselines +
 * shadows) at the NVL region tail. Unset allocates nothing extra and leaves
 * every existing path bit-identical. Requires IG_EP_AGRS=1 as well, so the
 * phase table has exactly one owner per call width. */
int deep_ep_buffer_cft_counted_active(const deep_ep_buffer* buf);
/* Phase selection for one call width, the counted analogue of
 * deep_ep_buffer_agrs_phase: 2 = counted carrier (IG_EP_CFT_COUNTED=1 AND
 * num_tokens == 1), 0 = anything else. Host-only; the engine marker and the
 * dispatch branch read the same predicate (one source of truth). */
int32_t deep_ep_buffer_cft_phase(const deep_ep_buffer* buf, int32_t num_tokens);
/* N4-b deterministic carrier (default off, IG_DETERMINISTIC=1): 1 when this
 * buffer was created with deterministic=1, so the dispatch outputs are
 * canonical-sorted and combine restores the original order (contrasting port
 * of upstream deterministic_sort; see deep_ep_deterministic.h). Unset launches
 * nothing and allocates nothing extra. */
int deep_ep_buffer_deterministic_active(const deep_ep_buffer* buf);
/* S2-2 counter producer: render this rank's counted observables (O-1..O-8 and
 * O-11 of the preparation document) into the caller's buffer as the frozen KV
 * block (ep_ctr_snapshot / ep_ctr_expect / ep_tag_snapshot / ep_ctr_short /
 * ep_payload_poison_hits / ep_stale_hits / ep_slot_mismatch / ep_poll_reason /
 * ep_epoch / ep_bank / ep_ctr_pub). Byte counters are bytes, the rest are
 * counts. Returns the byte count (excluding NUL) or -1 when the carrier is not
 * armed, a capture is active, the copy failed, or the output does not fit --
 * never a truncated block. Host-side, one D2H per field; call outside capture. */
int32_t deep_ep_buffer_cft_format_kv(deep_ep_buffer* buf, char* out, int32_t capacity);
/* S2-3 dual run: render this buffer's launch census as the arm's kernel-name set
 * ("name:count,..."; the empty string when nothing launched; -1 on a null or too
 * small output). Criterion 4 reads the kernels that really ran instead of the
 * switch that was set, so an armed-but-unused carrier cannot be reported as the
 * new path. Host-only, no CUDA call, legal inside a capture region. */
int32_t deep_ep_buffer_launch_census_names(const deep_ep_buffer* buf, char* out, int32_t capacity);
/* Stage-1.4 S4-lite-EP3 W2b: phase selection for one call width. Returns 1 when
 * this call runs on the AgRs carrier (IG_EP_AGRS=1 AND num_tokens == 1, the R=1
 * decode step) and 0 when it runs on the vendored DeepEP normal transport (any
 * prefill chunk, or IG_EP_AGRS unset). Host-only; the engine prints its
 * EP_AGRS_PHASE marker from this same predicate. */
int deep_ep_buffer_agrs_phase(const deep_ep_buffer* buf, int32_t num_tokens);

/* --- C2.0 adoption lane (default off, IG_EP_NCCL_AG_RS=1) ---
 * 1 when this buffer attached the NCCL all-gather / reduce-scatter-sum lane at
 * sync(). Unset allocates nothing, links nothing and leaves every call on the
 * vendored DeepEP path. The lane serves decode-width calls only
 * (num_tokens <= IG_EP_NCCL_AG_RS_MAX_TOKENS, default 32); wider calls stay on
 * DeepEP as an explicit phase rule, never as a silent mid-call fallback. */
int deep_ep_buffer_nccl_agrs_active(const deep_ep_buffer* buf);
/* 1 when THIS call runs on the adoption lane. The engine marker and the
 * dispatch/combine branches read this same predicate (one source of truth). */
int deep_ep_buffer_nccl_agrs_phase(const deep_ep_buffer* buf, int32_t num_tokens);

/* --- layout (writes into caller-provided device buffers) --- */
deep_ep_status deep_ep_get_dispatch_layout(deep_ep_buffer* buf,
                                           const int64_t* topk_idx,   /* [num_tokens, num_topk] dev */
                                           int32_t num_tokens,
                                           int32_t* num_tokens_per_rank,   /* [num_ranks] dev */
                                           int32_t* num_tokens_per_expert, /* [num_experts] dev */
                                           uint8_t* is_token_in_rank,      /* [num_tokens, num_ranks] dev */
                                           cudaStream_t stream);

/* --- dispatch: every recv_* buffer is preallocated by the caller --- */
typedef struct deep_ep_dispatch_out {
    /* caller preallocates, ABI writes: */
    void*    recv_x;                     /* bf16 [num_worst_tokens or probed, hidden] dev */
    int64_t* recv_topk_idx;              /* [same, num_topk] dev, may be NULL if no topk */
    float*   recv_topk_weights;          /* [same, num_topk] dev, may be NULL if no topk */
    int32_t* recv_src_idx;               /* [same] dev */
    int32_t* recv_channel_prefix_matrix; /* [num_ranks, num_channels] dev */
    int32_t* num_recv_tokens_per_expert; /* [num_local_experts] dev, optional */
    /* handle-owned, read-only to the caller: */
    const int32_t* rank_prefix_matrix;    /* [num_ranks, num_ranks] dev */
    const int32_t* channel_prefix_matrix; /* [num_ranks, num_channels] dev */
    const int32_t* send_head;             /* [num_tokens, num_ranks] dev */
    /* outputs: */
    int32_t num_recv_tokens;
    int32_t num_local_experts;
    int32_t num_channels;
} deep_ep_dispatch_out;

/* Dispatch computes the layout internally on the same stream, so topk_idx and
 * topk_weights are required. When num_worst_tokens == 0 the ABI probes the
 * received-token count; the caller must then size every recv_* output for the
 * safe upper bound num_ranks * num_tokens. */
deep_ep_status deep_ep_dispatch(deep_ep_buffer* buf,
                                const void* x,             /* bf16 [num_tokens, hidden] dev */
                                const int64_t* topk_idx,   /* [num_tokens, num_topk] dev */
                                const float* topk_weights,
                                int32_t num_tokens,
                                int32_t expert_alignment,
                                int32_t num_worst_tokens,  /* 0 => probe moe_recv_counter */
                                deep_ep_handle** handle,   /* created on first use */
                                deep_ep_dispatch_out* out,
                                cudaStream_t stream);
/* A2.7 B2: split entry points. issue() launches the layout, notify and dispatch
 * kernels and returns without polling; wait() polls the recv counters and
 * persists the combine-side metadata. issue() then wait() is exactly equivalent
 * to the monolithic deep_ep_dispatch(). */
deep_ep_status deep_ep_dispatch_issue(deep_ep_buffer* buf,
                                      const void* x, const int64_t* topk_idx,
                                      const float* topk_weights, int32_t num_tokens,
                                      int32_t expert_alignment, int32_t num_worst_tokens,
                                      deep_ep_handle** handle, deep_ep_dispatch_out* out,
                                      cudaStream_t stream);
deep_ep_status deep_ep_dispatch_wait(deep_ep_buffer* buf, deep_ep_handle* handle,
                                     deep_ep_dispatch_out* out, cudaStream_t stream);

/* --- combine: x = expert outputs in dispatch slot order (bf16, unweighted) --- */
typedef struct deep_ep_combine_out {
    void*  combined_x;             /* caller preallocates bf16 [num_tokens, hidden] dev */
    float* combined_topk_weights;  /* optional [num_tokens, num_topk] dev */
} deep_ep_combine_out;

deep_ep_status deep_ep_combine(deep_ep_buffer* buf,
                               const void* x,              /* bf16 [num_recv_tokens, hidden] dev */
                               const deep_ep_handle* handle,
                               const void* bias_0,         /* optional [num_recv_tokens, hidden] bf16 */
                               const void* bias_1,         /* optional, same shape */
                               deep_ep_combine_out* out,
                               cudaStream_t stream);

/* Stage-1.4 T1 desync (default off, engine gate IG_PREFILL_BARRIER_OVERLAP):
 * split deep_ep_combine() into the combine-side notify (cached_notify_combine:
 * the cross-rank rendezvous plus the channel-metadata clean) and the combine
 * kernel, so a caller can issue the notify as soon as its own dispatch kernel
 * has completed and let the rendezvous overlap the local expert chain. Data
 * visibility does not change: the notify only zeroes this rank's own channel
 * metadata, and the barrier inside it makes "every peer's dispatch senders have
 * stopped writing that metadata" the precondition, exactly as before. The
 * decode carrier (AGRS) keeps the monolithic entry point; skip_notify on a
 * decode step is refused, never silently downgraded. */
deep_ep_status deep_ep_combine_prepare(deep_ep_buffer* buf,
                                       const deep_ep_handle* handle,
                                       cudaStream_t stream);

deep_ep_status deep_ep_combine_go(deep_ep_buffer* buf,
                                  const void* x,
                                  const deep_ep_handle* handle,
                                  const void* bias_0,
                                  const void* bias_1,
                                  deep_ep_combine_out* out,
                                  int skip_notify,
                                  cudaStream_t stream);

/* A2.10 5-3 P0-5: preallocate the per-handle device scratch outside the CUDA
 * graph capture region. deep_ep_dispatch_issue lazily cudaMallocs through
 * ensure_device(), which is illegal while capturing; calling this once with the
 * decode upper bound (num_tokens, recv_capacity) turns those into no-ops in the
 * recorded region. The handle is created on first use, like dispatch(). */
deep_ep_status deep_ep_handle_prewarm(deep_ep_buffer* buf,
                                      deep_ep_handle** handle,
                                      int32_t num_tokens,
                                      int64_t recv_capacity);

/* Cached shapes for the caller's combine-side allocations. */
deep_ep_status deep_ep_handle_get_shapes(const deep_ep_handle* handle,
                                         int32_t* num_tokens,
                                         int32_t* num_recv_tokens,
                                         int32_t* hidden,
                                         int32_t* num_topk,
                                         int32_t* num_channels);

void deep_ep_handle_destroy(deep_ep_handle* handle);

/* ========================================================================
 * A2.11 low-latency (LL) extension -- default OFF.
 *
 * The LL path is a separate world from the NVL container above: it owns an
 * NVSHMEM symmetric RDMA buffer laid out by upstream LowLatencyLayout, uses
 * the upstream internode_ll kernels (cooperative + cluster launch), returns
 * device-side packed_recv_count (no host poll) and combines with weights.
 * These entry points are only built when IG_EP_LL=1; the default build and
 * run are byte-for-byte unchanged. Upstream v1.2.1 is compiled verbatim.
 * ===================================================================== */

/* Opaque LL buffer: NVSHMEM symmetric RDMA region + workspace + ping-pong. */
typedef struct deep_ep_ll_buffer deep_ep_ll_buffer;

/* Opaque per-dispatch LL handle: shapes plus the src_info/layout_range the
 * combine phase reads back. */
typedef struct deep_ep_ll_handle deep_ep_ll_handle;

typedef struct deep_ep_ll_init_args {
    int32_t rank;             /* 0..num_ranks-1 */
    int32_t num_ranks;        /* world size; >= 2 */
    int32_t device_id;        /* CUDA device for this rank */
    int32_t num_experts;      /* global expert count, e.g. 256 */
    int32_t hidden;           /* one of 2048/2560/4096/5120/6144/7168/8192 */
    int32_t num_max_dispatch_tokens_per_rank; /* fixed upper bound, all ranks equal */
    int32_t num_qps_per_rank; /* 0 => num_experts/num_ranks; else must equal it */
    int64_t num_rdma_bytes;   /* 0 => deep_ep_ll_rdma_size_hint() */
    /* 1 (default) keeps NVSHMEM P2P enabled for a NVLink-only single node. */
    int32_t allow_nvlink_for_low_latency_mode;
    int32_t num_device_sms;   /* 0 => device multiProcessorCount */
} deep_ep_ll_init_args;

/* Caller preallocates every device buffer; the ABI only writes into them.
 * packed_recv_x: bf16 [E_local, world*num_max, hidden]
 * packed_recv_count: int [E_local] (device, no host read on the hot path)
 * packed_recv_src_info: int [E_local, world*num_max]
 * packed_recv_layout_range: int64 [E_local, world] */
typedef struct deep_ep_ll_dispatch_out {
    void*    packed_recv_x;
    float*   packed_recv_x_scales;    /* optional; bf16 path leaves this NULL */
    int32_t* packed_recv_count;
    int32_t* packed_recv_src_info;
    int64_t* packed_recv_layout_range;
    int32_t  num_local_experts;
    int32_t  num_max_dispatch_tokens_per_rank;
} deep_ep_ll_dispatch_out;

/* Pure host math; mirrors upstream get_low_latency_rdma_size_hint(). */
deep_ep_status deep_ep_ll_rdma_size_hint(int32_t num_max_dispatch_tokens_per_rank,
                                         int32_t hidden,
                                         int32_t num_ranks,
                                         int32_t num_experts,
                                         int64_t* out_num_rdma_bytes);

/* Create the LL buffer: NVSHMEM unique-id rendezvous via rendezvous_dir,
 * nvshmemx_init_attr, symmetric RDMA allocation and workspace. All ranks must
 * call it concurrently. */
deep_ep_status deep_ep_ll_buffer_create(const deep_ep_ll_init_args* args,
                                        const char* rendezvous_dir,
                                        deep_ep_ll_buffer** out);
/* Collective device barrier (all ranks already synchronised by create). */
deep_ep_status deep_ep_ll_buffer_sync(deep_ep_ll_buffer* buf);
/* Barrier, release the symmetric buffer and finalize NVSHMEM. */
deep_ep_status deep_ep_ll_buffer_destroy(deep_ep_ll_buffer* buf);

/* Zero both ping-pong metadata regions before the first LL use (upstream
 * buffer.py:515-527). Launched on stream; stream-ordered with dispatch. */
deep_ep_status deep_ep_ll_clean_buffer(deep_ep_ll_buffer* buf, cudaStream_t stream);

/* Single synchronous default: use_fp8=0 (bf16), async_finish=0,
 * return_recv_hook=0. return_recv_hook=1 is rejected (unsupported in this
 * step, see A2.11 R4). */
deep_ep_status deep_ep_ll_dispatch(deep_ep_ll_buffer* buf,
                                   const void* x,           /* bf16 [num_tokens, hidden] dev */
                                   const int64_t* topk_idx, /* [num_tokens, num_topk] dev */
                                   int32_t num_tokens,
                                   int32_t num_topk,
                                   int32_t use_fp8,
                                   int32_t async_finish,
                                   int32_t return_recv_hook,
                                   deep_ep_ll_handle** handle,
                                   deep_ep_ll_dispatch_out* out,
                                   cudaStream_t stream);

/* Weighted reduction: out = sum_k topk_weights[t,k] * x[slot(t,k)].
 * x is packed_recv_x from the matching dispatch (bf16, unweighted). */
deep_ep_status deep_ep_ll_combine(deep_ep_ll_buffer* buf,
                                  const void* x,           /* bf16 [E_local, world*num_max, hidden] dev */
                                  const int64_t* topk_idx,
                                  const float* topk_weights,
                                  const deep_ep_ll_handle* handle,
                                  int32_t num_tokens,
                                  int32_t num_topk,
                                  int32_t use_logfmt,
                                  int32_t zero_copy,
                                  int32_t async_finish,
                                  int32_t return_recv_hook,
                                  void* out_combined_x,    /* bf16 [num_tokens, hidden] dev */
                                  cudaStream_t stream);

deep_ep_status deep_ep_ll_handle_get_shapes(const deep_ep_ll_handle* handle,
                                            int32_t* num_tokens,
                                            int32_t* hidden,
                                            int32_t* num_topk,
                                            int32_t* num_local_experts);
void deep_ep_ll_handle_destroy(deep_ep_ll_handle* handle);

/* Device diagnostic for the IBGDA state (internode_ll.cu:181 precondition):
 * out4 = {num_rc_per_pe, npes, peer_p2p[0], peer_p2p[1]}, copied to host. */
deep_ep_status deep_ep_ll_ibgda_diag(deep_ep_ll_buffer* buf, int32_t* out4);

/* Result of the last combine pre-launch guard:
 * {optin_smem_bytes, num_threads, blocks_per_sm, grid, device_sms, rc}. */
deep_ep_status deep_ep_ll_combine_guard_info(int32_t* optin_smem,
                                             int32_t* num_threads,
                                             int32_t* blocks_per_sm,
                                             int32_t* grid,
                                             int32_t* device_sms,
                                             int32_t* rc);

const char* deep_ep_ll_last_error(void); /* thread-local LL detail */
const char* deep_ep_ll_version(void);    /* upstream pin + LL adapter version */

const char* deep_ep_last_error(void); /* thread-local human-readable detail */
const char* deep_ep_version(void);    /* pinned upstream commit + adapter version */

#ifdef __cplusplus
}
#endif
#endif /* DEEP_EP_CABI_H */
