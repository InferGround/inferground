//! Rust FFI declarations for the DeepEP A1 C ABI (A2.5a).
//!
//! Compiled only when the build script sets `ig_ep_deepe_cabi` (i.e.
//! `IG_EP_DEEPE_CABI=1`), which also links `libdeep_ep_cabi.so` produced by
//! `scripts/dsv4/deepep-a1-build.sh`. The default build never references any
//! symbol here, so the switch being unset is a no-op at compile and run time.
#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_int, c_void, CStr};

/// Mirrors `deep_ep_status`.
pub type deep_ep_status = c_int;
/// Mirrors `DEEP_EP_OK`.
pub const DEEP_EP_OK: deep_ep_status = 0;

/// Opaque host container handle.
#[repr(C)]
pub struct deep_ep_buffer {
    _private: [u8; 0],
}
/// Opaque cached dispatch metadata handle.
#[repr(C)]
pub struct deep_ep_handle {
    _private: [u8; 0],
}

/// Mirrors `deep_ep_init_args`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct deep_ep_init_args {
    pub rank: i32,
    pub num_ranks: i32,
    pub device_id: i32,
    pub num_sms: i32,
    pub num_experts: i32,
    pub num_topk: i32,
    pub hidden: i32,
    pub expert_alignment: i32,
    pub num_max_nvl_chunked_send_tokens: i32,
    pub num_max_nvl_chunked_recv_tokens: i32,
    pub num_nvl_bytes: i64,
    pub expert_to_rank: *const i32,
    /// N4-b deterministic carrier (0/1, default 0): canonical sort of the
    /// dispatch outputs (contrasting port of upstream `deterministic_sort`;
    /// see `deep_ep_deterministic.h`). Routed by the engine from its validated
    /// `IG_DETERMINISTIC` startup check.
    pub deterministic: i32,
}

/// Mirrors `deep_ep_dispatch_out`.
#[repr(C)]
pub struct deep_ep_dispatch_out {
    pub recv_x: *mut c_void,
    pub recv_topk_idx: *mut i64,
    pub recv_topk_weights: *mut f32,
    pub recv_src_idx: *mut i32,
    pub recv_channel_prefix_matrix: *mut i32,
    pub num_recv_tokens_per_expert: *mut i32,
    pub rank_prefix_matrix: *const i32,
    pub channel_prefix_matrix: *const i32,
    pub send_head: *const i32,
    pub num_recv_tokens: i32,
    pub num_local_experts: i32,
    pub num_channels: i32,
}

/// Mirrors `deep_ep_combine_out`.
#[repr(C)]
pub struct deep_ep_combine_out {
    pub combined_x: *mut c_void,
    pub combined_topk_weights: *mut f32,
}

/// Mirrors `deep_ep_ll_init_args` (A2.11, default OFF).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct deep_ep_ll_init_args {
    pub rank: i32,
    pub num_ranks: i32,
    pub device_id: i32,
    pub num_experts: i32,
    pub hidden: i32,
    pub num_max_dispatch_tokens_per_rank: i32,
    pub num_qps_per_rank: i32,
    pub num_rdma_bytes: i64,
    pub allow_nvlink_for_low_latency_mode: i32,
    pub num_device_sms: i32,
}

/// Mirrors `deep_ep_ll_dispatch_out`.
#[repr(C)]
pub struct deep_ep_ll_dispatch_out {
    pub packed_recv_x: *mut c_void,
    pub packed_recv_x_scales: *mut f32,
    pub packed_recv_count: *mut i32,
    pub packed_recv_src_info: *mut i32,
    pub packed_recv_layout_range: *mut i64,
    pub num_local_experts: i32,
    pub num_max_dispatch_tokens_per_rank: i32,
}

/// Opaque LL buffer handle.
#[repr(C)]
pub struct deep_ep_ll_buffer {
    _private: [u8; 0],
}
/// Opaque LL per-dispatch handle.
#[repr(C)]
pub struct deep_ep_ll_handle {
    _private: [u8; 0],
}

extern "C" {
    pub fn deep_ep_nvl_size_hint(
        num_ranks: i32,
        hidden: i32,
        num_sms: i32,
        num_max_nvl_chunked_send_tokens: i32,
        num_max_nvl_chunked_recv_tokens: i32,
        out_num_nvl_bytes: *mut i64,
    ) -> deep_ep_status;
    pub fn deep_ep_buffer_create(
        args: *const deep_ep_init_args,
        rendezvous_dir: *const c_char,
        out: *mut *mut deep_ep_buffer,
    ) -> deep_ep_status;
    pub fn deep_ep_buffer_sync(buf: *mut deep_ep_buffer) -> deep_ep_status;
    pub fn deep_ep_buffer_destroy(buf: *mut deep_ep_buffer) -> deep_ep_status;
    /// Stage-1.4 S4-lite-EP3 W2: 1 when the buffer was created with the AgRs
    /// transport armed (IG_EP_AGRS=1 read once at create, exchanged and
    /// asserted 8/8 by the peer handshake). Default off: 0 everywhere else.
    pub fn deep_ep_buffer_agrs_active(buf: *const deep_ep_buffer) -> c_int;
    /// Stage-2 round-6 V6b (default off): print this rank's device-side AgRs
    /// combine wait trace to stderr and return OK. Arming happens at create via
    /// `IG_AGRS_WAIT_TRACE=1`; when the switch is off the C ABI refuses the call
    /// with `DEEP_EP_ERR_INVALID_ARG` (the engine only calls it while armed).
    /// Host-side and outside every graph: one device drain plus one cudaMemcpy
    /// at process exit. A second call on the same buffer is a no-op.
    pub fn deep_ep_agrs_trace_dump(buf: *mut deep_ep_buffer) -> deep_ep_status;
    /// Stage-2 round-6 transport split (same switch, engine side): hand the
    /// dump the engine-measured launch-gap median (one CUDA event pair per
    /// layer, expert chain end -> just before the RS kernel launch) and the
    /// number of per-layer samples it covers. Host-only bookkeeping; call it
    /// once before `deep_ep_agrs_trace_dump`. `samples == 0` is legal and makes
    /// the dump print `launch_gap_us_median=na` (never a misleading 0.00).
    pub fn deep_ep_agrs_trace_note_launch_gap(
        buf: *mut deep_ep_buffer,
        median_us: f64,
        samples: u32,
    ) -> deep_ep_status;
    /// Stage-2 round-6 (default off): dump the device-side trace of the VENDORED
    /// `intranode::combine` that the short lane runs (`deep_ep_combine` ->
    /// `intranode::combine`), armed at create by `IG_INTRANODE_COMBINE_TRACE=1`.
    /// Host-side and outside every graph: one device drain plus one cudaMemcpy of
    /// the whole ring, once, at process exit. The per-rank lines go to stderr and
    /// the `INTRANODE_COMBINE_SUMMARY` line is also copied into `out` (NUL
    /// terminated, at most `cap` bytes) so the caller can append the identical
    /// line to the profiler sink: the collector drops `*.log`, so a stderr-only
    /// line is not guaranteed to survive.
    ///
    /// Returns 1 when a summary was produced, 0 when the switch is not armed for
    /// this buffer (nothing printed or read), and -1 on a CUDA/internal error
    /// (`last_error()` carries the detail). A second call is a no-op.
    pub fn deep_ep_intranode_combine_trace_dump(
        buf: *mut deep_ep_buffer,
        out: *mut c_char,
        cap: usize,
    ) -> c_int;
    /// Stage-1.4 S4-lite-EP3 W2b: 1 when THIS call width runs on the AgRs
    /// carrier (IG_EP_AGRS=1 and num_tokens == 1, the R=1 decode step), 0 when
    /// it runs on the vendored DeepEP normal transport (any prefill chunk, or
    /// IG_EP_AGRS unset). Host-only predicate, identical to the one the C ABI
    /// dispatch/wait/combine branches on.
    pub fn deep_ep_buffer_agrs_phase(buf: *const deep_ep_buffer, num_tokens: i32) -> c_int;
    /// Q1 sub-item (iv) P-B: 1 when the buffer was created with the counted
    /// completion carrier armed (IG_EP_CFT_COUNTED=1 read once at create and
    /// exchanged 8/8 in the same handshake word as IG_EP_AGRS). Default off:
    /// 0 everywhere else, and the region tail is then byte for byte unchanged.
    pub fn deep_ep_buffer_cft_counted_active(buf: *const deep_ep_buffer) -> c_int;
    /// Q1 sub-item (iv) P-B: 2 when THIS call width runs on the counted carrier
    /// (IG_EP_CFT_COUNTED=1 and num_tokens == 1), 0 otherwise. Host-only
    /// predicate, identical to the one the C ABI branches on; the EP_CFT_PHASE
    /// marker is printed from it (criterion 4 read point).
    pub fn deep_ep_buffer_cft_phase(buf: *const deep_ep_buffer, num_tokens: i32) -> c_int;
    /// C2.0 adoption lane (default off, IG_EP_NCCL_AG_RS=1, only in a build made
    /// with `--lane-agrs`): 1 when THIS call width runs on the NCCL all-gather /
    /// reduce-scatter lane (armed and `0 < num_tokens <= max_tokens`, default
    /// 32), 0 otherwise. Host-only predicate, identical to the one the C ABI
    /// dispatch/combine branches on. Defined in every build: the default build
    /// reports 0 without touching any state.
    pub fn deep_ep_buffer_nccl_agrs_phase(buf: *const deep_ep_buffer, num_tokens: i32) -> c_int;
    /// N4-b: 1 when the buffer was created with the deterministic carrier armed
    /// (init arg routed from the engine's validated IG_DETERMINISTIC startup
    /// check and exchanged in the same handshake word as IG_EP_AGRS). Default
    /// off: 0 everywhere else, and every path then stays bit-identical.
    pub fn deep_ep_buffer_deterministic_active(buf: *const deep_ep_buffer) -> c_int;
    /// S2-2 counter producer: render this rank's counted observables (O-1..O-8,
    /// O-11) as the frozen KV block into out; returns the byte count (excluding
    /// NUL) or -1 when the carrier is not armed, a capture is active, a D2H
    /// failed, or the output does not fit (a truncated block is never written).
    pub fn deep_ep_buffer_cft_format_kv(
        buf: *mut deep_ep_buffer,
        out: *mut c_char,
        capacity: i32,
    ) -> i32;
    /// S2-3 dual run: the launch census of this buffer rendered as the arm's
    /// kernel-name set ("name:count,..."; empty when nothing launched; -1 on a
    /// null or too small output). Host-only, no CUDA call: criterion 4 reads the
    /// kernels that really ran, not the switch that was set.
    pub fn deep_ep_buffer_launch_census_names(
        buf: *const deep_ep_buffer,
        out: *mut c_char,
        capacity: i32,
    ) -> i32;
    /// The handshake switch word this buffer was created with (IG_EP_AGRS and
    /// IG_EP_CFT_COUNTED joined at create; peers must agree, W1 C9).
    pub fn deep_ep_buffer_flags(buf: *const deep_ep_buffer) -> i32;
    pub fn deep_ep_buffer_barrier(
        buf: *mut deep_ep_buffer,
        stream: *mut c_void,
    ) -> deep_ep_status;
    pub fn deep_ep_get_dispatch_layout(
        buf: *mut deep_ep_buffer,
        topk_idx: *const i64,
        num_tokens: i32,
        num_tokens_per_rank: *mut i32,
        num_tokens_per_expert: *mut i32,
        is_token_in_rank: *mut u8,
        stream: *mut c_void,
    ) -> deep_ep_status;
    pub fn deep_ep_dispatch(
        buf: *mut deep_ep_buffer,
        x: *const c_void,
        topk_idx: *const i64,
        topk_weights: *const f32,
        num_tokens: i32,
        expert_alignment: i32,
        num_worst_tokens: i32,
        handle: *mut *mut deep_ep_handle,
        out: *mut deep_ep_dispatch_out,
        stream: *mut c_void,
    ) -> deep_ep_status;
    pub fn deep_ep_dispatch_issue(
        buf: *mut deep_ep_buffer,
        x: *const c_void,
        topk_idx: *const i64,
        topk_weights: *const f32,
        num_tokens: i32,
        expert_alignment: i32,
        num_worst_tokens: i32,
        handle: *mut *mut deep_ep_handle,
        out: *mut deep_ep_dispatch_out,
        stream: *mut c_void,
    ) -> deep_ep_status;
    pub fn deep_ep_dispatch_wait(
        buf: *mut deep_ep_buffer,
        handle: *mut deep_ep_handle,
        out: *mut deep_ep_dispatch_out,
        stream: *mut c_void,
    ) -> deep_ep_status;
    // Stage-1.4 T1 desync (default off): the combine-side notify (rendezvous +
    // channel-metadata clean) can be issued on its own, as soon as this rank's
    // dispatch kernel completed, so it overlaps the local expert chain.
    pub fn deep_ep_combine_prepare(
        buf: *mut deep_ep_buffer,
        handle: *const deep_ep_handle,
        stream: *mut c_void,
    ) -> deep_ep_status;
    pub fn deep_ep_combine_go(
        buf: *mut deep_ep_buffer,
        x: *const c_void,
        handle: *const deep_ep_handle,
        bias_0: *const c_void,
        bias_1: *const c_void,
        out: *mut deep_ep_combine_out,
        skip_notify: i32,
        stream: *mut c_void,
    ) -> deep_ep_status;
    pub fn deep_ep_combine(
        buf: *mut deep_ep_buffer,
        x: *const c_void,
        handle: *const deep_ep_handle,
        bias_0: *const c_void,
        bias_1: *const c_void,
        out: *mut deep_ep_combine_out,
        stream: *mut c_void,
    ) -> deep_ep_status;
    pub fn deep_ep_handle_prewarm(
        buf: *mut deep_ep_buffer,
        handle: *mut *mut deep_ep_handle,
        num_tokens: i32,
        recv_capacity: i64,
    ) -> deep_ep_status;
    pub fn deep_ep_handle_get_shapes(
        handle: *const deep_ep_handle,
        num_tokens: *mut i32,
        num_recv_tokens: *mut i32,
        hidden: *mut i32,
        num_topk: *mut i32,
        num_channels: *mut i32,
    ) -> deep_ep_status;
    pub fn deep_ep_handle_destroy(handle: *mut deep_ep_handle);

    // --- A2.11 low-latency extension (linked only in an LL build) ---
    pub fn deep_ep_ll_rdma_size_hint(
        num_max_dispatch_tokens_per_rank: i32,
        hidden: i32,
        num_ranks: i32,
        num_experts: i32,
        out_num_rdma_bytes: *mut i64,
    ) -> deep_ep_status;
    pub fn deep_ep_ll_buffer_create(
        args: *const deep_ep_ll_init_args,
        rendezvous_dir: *const c_char,
        out: *mut *mut deep_ep_ll_buffer,
    ) -> deep_ep_status;
    pub fn deep_ep_ll_buffer_sync(buf: *mut deep_ep_ll_buffer) -> deep_ep_status;
    pub fn deep_ep_ll_buffer_destroy(buf: *mut deep_ep_ll_buffer) -> deep_ep_status;
    pub fn deep_ep_ll_clean_buffer(
        buf: *mut deep_ep_ll_buffer,
        stream: *mut c_void,
    ) -> deep_ep_status;
    pub fn deep_ep_ll_dispatch(
        buf: *mut deep_ep_ll_buffer,
        x: *const c_void,
        topk_idx: *const i64,
        num_tokens: i32,
        num_topk: i32,
        use_fp8: i32,
        async_finish: i32,
        return_recv_hook: i32,
        handle: *mut *mut deep_ep_ll_handle,
        out: *mut deep_ep_ll_dispatch_out,
        stream: *mut c_void,
    ) -> deep_ep_status;
    pub fn deep_ep_ll_combine(
        buf: *mut deep_ep_ll_buffer,
        x: *const c_void,
        topk_idx: *const i64,
        topk_weights: *const f32,
        handle: *const deep_ep_ll_handle,
        num_tokens: i32,
        num_topk: i32,
        use_logfmt: i32,
        zero_copy: i32,
        async_finish: i32,
        return_recv_hook: i32,
        out_combined_x: *mut c_void,
        stream: *mut c_void,
    ) -> deep_ep_status;
    pub fn deep_ep_ll_handle_get_shapes(
        handle: *const deep_ep_ll_handle,
        num_tokens: *mut i32,
        hidden: *mut i32,
        num_topk: *mut i32,
        num_local_experts: *mut i32,
    ) -> deep_ep_status;
    pub fn deep_ep_ll_handle_destroy(handle: *mut deep_ep_ll_handle);
    pub fn deep_ep_ll_ibgda_diag(buf: *mut deep_ep_ll_buffer, out4: *mut i32) -> deep_ep_status;
    pub fn deep_ep_ll_combine_guard_info(
        optin_smem: *mut i32,
        num_threads: *mut i32,
        blocks_per_sm: *mut i32,
        grid: *mut i32,
        device_sms: *mut i32,
        rc: *mut i32,
    ) -> deep_ep_status;
    pub fn deep_ep_ll_last_error() -> *const c_char;
    pub fn deep_ep_ll_version() -> *const c_char;

    pub fn deep_ep_last_error() -> *const c_char;
    pub fn deep_ep_version() -> *const c_char;
}

/// The thread-local human-readable detail after a failed call.
pub fn last_error() -> &'static str {
    unsafe {
        let p = deep_ep_last_error();
        if p.is_null() {
            return "deep_ep: unknown";
        }
        CStr::from_ptr(p).to_str().unwrap_or("deep_ep: non-utf8")
    }
}

/// The pinned adapter version string (used by the A2.5a self-check gate).
pub fn version() -> &'static str {
    unsafe {
        let p = deep_ep_version();
        if p.is_null() {
            return "deep_ep: unknown";
        }
        CStr::from_ptr(p).to_str().unwrap_or("deep_ep: non-utf8")
    }
}
