//! The streams of a device: the one stream every launch of the engine goes to, how each library finds it,
//! and the rules a launch must keep while a graph is captured.
//!
//! SGLang runs a forward on a torch stream (`torch.cuda.Stream()`: c10's stream pool, created with
//! `cudaStreamNonBlocking`) made current with `torch.cuda.stream(...)`, and captures its decode graph on
//! another pool stream made current the same way (`graph_capture(stream=...)`, `torch.cuda.graph(...,
//! stream=...)`, capture error mode global). Every library then reaches that one stream:
//!   - TVM-FFI functions (FlashInfer's CuTe DSL kernels, the JIT kernels, FA4, the fused MoE, the custom
//!     all-reduce) read `TVMFFIEnvGetStream`, which TVM-FFI's torch integration sets to the current stream;
//!   - the DeepGEMM runtime launches on `c10::cuda::getCurrentCUDAStream`;
//!   - cuBLAS gets the current stream on its handle, NCCL (pynccl) and the TGV GEMM take it as an argument
//!     (`current_stream().cuda_stream`), Triton's launcher passes it.
//! The engine has no torch, so it does the same by hand ([`ENGINE_STREAMS`]): one non-blocking stream,
//! made TVM-FFI's environment stream and torch's current stream, and passed to every call that takes one.
//! [`stream_source`] says which of the three ways each library of the kit takes its stream (checked
//! against the libraries' own imports by `p3-s3-checks.py stream-sources`); the fake device resolves the
//! stream of every launch the same way and keeps the capture rules ([`capture_violation`]).
//!
//! Some libraries also allocate through TVM-FFI's environment allocator ([`env_alloc_role`]); under
//! SGLang that is torch's caching allocator, which serves the current stream. The engine's allocator
//! allocates stream-ordered on TVM-FFI's environment stream, so its allocations and frees are ordered with
//! the launches that use them and, under a capture, are the graph's own; the fake device holds every such
//! allocation to the same rules as a launch.

use serde_json::{json, Value};

/// `cudaStreamCaptureModeGlobal` (driver_types.h): any thread's unsafe call (cudaMalloc, a synchronous copy)
/// during the capture is an error, as under `torch.cuda.graph`'s default `capture_error_mode="global"`.
pub const CAPTURE_MODE_GLOBAL: u32 = 0;

/// How a launch finds its stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StreamSource {
    /// The caller passes the stream (cuBLAS through its handle, NCCL, the TGV GEMM, the router cubin, the
    /// line's `v * 0.707` kernel, copies and memsets).
    Explicit,
    /// TVM-FFI's environment stream of the device (`TVMFFIEnvGetStream`).
    TvmFfiEnv,
    /// torch's current stream of the device (`c10::cuda::getCurrentCUDAStream`).
    TorchCurrent,
}

impl StreamSource {
    pub fn name(self) -> &'static str {
        match self {
            StreamSource::Explicit => "explicit",
            StreamSource::TvmFfiEnv => "tvm_ffi_env",
            StreamSource::TorchCurrent => "torch_current",
        }
    }
}

/// How each kit library role takes its stream: the DeepGEMM runtime from torch, every other TVM-FFI
/// library from TVM-FFI's environment, the TGV GEMM (a CuTe DSL function with a stream parameter) from
/// its argument. `communicator` launches nothing.
pub fn stream_source(role: &str) -> Option<StreamSource> {
    match role {
        "deepgemm" | "sampler" => Some(StreamSource::TorchCurrent),
        "tgv" => Some(StreamSource::Explicit),
        "communicator" | "cute_runtime" => None,
        r if r.starts_with("fa4_fwd_") || r.starts_with("fa4_combine_") || r.starts_with("mxfp8_") => Some(StreamSource::TvmFfiEnv),
        "rmsnorm" | "fused_add_rmsnorm" | "act_quant" | "rope" | "kv_store_ga" | "kv_store_swa" | "silu_and_mul"
        | "custom_all_reduce" | "fused_moe" | "rope_scale_store" | "speculative_tree" | "speculative_sampling"
        | "flashinfer_sampling" => {
            Some(StreamSource::TvmFfiEnv)
        }
        _ => None,
    }
}

/// The kit library roles that allocate through TVM-FFI's environment allocator (`TVMFFIEnvTensorAlloc`;
/// checked against the libraries' own imports by `p3-s3-checks.py stream-sources`): the custom all-reduce
/// (its out-of-place result, `ffi::empty_like`) and the fused MoE.
pub fn env_alloc_role(role: &str) -> bool {
    matches!(role, "custom_all_reduce" | "fused_moe")
}

/// The stream table for the host check: every role with its source (None: launches nothing).
pub fn stream_sources_json(roles: &[String]) -> Value {
    let m: serde_json::Map<String, Value> =
        roles.iter().map(|r| (r.clone(), stream_source(r).map_or(Value::Null, |s| json!(s.name())))).collect();
    Value::Object(m)
}

/// How a device sets up its stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamPlan {
    /// The device's stream is created with `cudaStreamNonBlocking` (else it is the calling thread's
    /// per-thread default stream, which is blocking: it synchronizes with the legacy default stream).
    pub nonblocking: bool,
    /// The device's stream is TVM-FFI's environment stream.
    pub tvm_ffi_env: bool,
    /// The device's stream is torch's current stream (else torch's current stream stays its default, the
    /// legacy default stream).
    pub torch_current: bool,
    /// The environment allocator allocates on TVM-FFI's environment stream (else on the per-thread default
    /// stream).
    pub allocator_env: bool,
}

/// The engine's streams: as the competitor's capture stream and forward stream.
pub const ENGINE_STREAMS: StreamPlan = StreamPlan { nonblocking: true, tvm_ffi_env: true, torch_current: true, allocator_env: true };

/// The stream setup of the first S3 job's binary (a rehearsal control): the per-thread default stream as
/// TVM-FFI's environment stream, torch's current stream left at the legacy default stream, the allocator
/// on the per-thread default stream.
pub const CONTROL_PER_THREAD_STREAMS: StreamPlan =
    StreamPlan { nonblocking: false, tvm_ffi_env: true, torch_current: false, allocator_env: false };

/// The stream setup of the second S3 job's binary (a rehearsal control): the engine's non-blocking stream,
/// but the environment allocator still on the per-thread default stream.
pub const CONTROL_ALLOCATOR_STREAMS: StreamPlan =
    StreamPlan { nonblocking: true, tvm_ffi_env: true, torch_current: true, allocator_env: false };

impl StreamPlan {
    /// `engine`, `control-per-thread` or `control-allocator`.
    pub fn parse(s: &str) -> Option<StreamPlan> {
        match s {
            "engine" => Some(ENGINE_STREAMS),
            "control-per-thread" => Some(CONTROL_PER_THREAD_STREAMS),
            "control-allocator" => Some(CONTROL_ALLOCATOR_STREAMS),
            _ => None,
        }
    }

    pub fn to_json(self) -> Value {
        json!({"nonblocking": self.nonblocking, "tvm_ffi_env": self.tvm_ffi_env, "torch_current": self.torch_current,
               "allocator_env": self.allocator_env})
    }
}

/// A stream as the capture rules see it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamKind {
    /// The legacy default stream (handle 0).
    Legacy,
    /// The calling thread's per-thread default stream (blocking).
    PerThread,
    /// The device's created stream (non-blocking).
    Created,
}

impl StreamKind {
    pub fn name(self) -> &'static str {
        match self {
            StreamKind::Legacy => "the legacy default stream",
            StreamKind::PerThread => "the per-thread default stream",
            StreamKind::Created => "the device's non-blocking stream",
        }
    }

    /// Blocking streams synchronize with the legacy default stream.
    pub fn blocking(self) -> bool {
        self != StreamKind::Created
    }
}

/// The streams of a device under a plan: its own stream, TVM-FFI's environment stream, torch's current one,
/// and the environment allocator's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Streams {
    pub plan: StreamPlan,
    pub device: StreamKind,
    pub tvm_ffi_env: StreamKind,
    pub torch_current: StreamKind,
    pub allocator: StreamKind,
}

impl Streams {
    pub fn of(plan: StreamPlan) -> Streams {
        let device = if plan.nonblocking { StreamKind::Created } else { StreamKind::PerThread };
        // TVM-FFI's environment stream defaults to null (the legacy default stream).
        let tvm_ffi_env = if plan.tvm_ffi_env { device } else { StreamKind::Legacy };
        Streams {
            plan,
            device,
            tvm_ffi_env,
            torch_current: if plan.torch_current { device } else { StreamKind::Legacy },
            allocator: if plan.allocator_env { tvm_ffi_env } else { StreamKind::PerThread },
        }
    }

    /// The stream a launch from `source` goes to.
    pub fn resolve(&self, source: StreamSource) -> StreamKind {
        match source {
            StreamSource::Explicit => self.device,
            StreamSource::TvmFfiEnv => self.tvm_ffi_env,
            StreamSource::TorchCurrent => self.torch_current,
        }
    }
}

/// CUDA's rules for a launch on `on` while `capturing` (the device's stream) is captured in global mode,
/// plus the engine's own: every launch of the capture must go to the capturing stream. A launch on the
/// legacy stream while a blocking stream captures is CUDA's error 906; any other stream is either the same
/// error class (a stream that would join the capture implicitly) or a launch that escapes the graph.
pub fn capture_violation(on: StreamKind, capturing: StreamKind) -> Option<String> {
    if on == capturing {
        return None;
    }
    if on == StreamKind::Legacy && capturing.blocking() {
        return Some(format!(
            "CUDA_ERROR_STREAM_CAPTURE_IMPLICIT (906): operation would make the legacy stream depend on a capturing \
             blocking stream ({} captures)",
            capturing.name()
        ));
    }
    Some(format!("a launch on {} while {} captures: it would not be in the graph", on.name(), capturing.name()))
}

/// Outside a capture: a launch on another stream than the device's must be ordered with it by CUDA itself
/// (the legacy default stream and a blocking stream synchronize implicitly); otherwise it races.
pub fn eager_violation(on: StreamKind, device: StreamKind) -> Option<String> {
    if on == device || (on.blocking() && device.blocking()) {
        return None;
    }
    Some(format!("a launch on {} is not ordered with {}", on.name(), device.name()))
}

/// The engine's policy for the capturing stream itself: a non-blocking stream, as torch's pool streams.
pub fn capture_stream_violation(capturing: StreamKind) -> Option<String> {
    match capturing {
        StreamKind::Legacy => Some("the legacy default stream cannot be captured".into()),
        StreamKind::PerThread => Some(
            "the capture stream is blocking (the per-thread default stream); the competitor captures on a \
             non-blocking torch stream"
                .into(),
        ),
        StreamKind::Created => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_engine_plan_puts_every_source_on_its_non_blocking_stream() {
        let s = Streams::of(ENGINE_STREAMS);
        for src in [StreamSource::Explicit, StreamSource::TvmFfiEnv, StreamSource::TorchCurrent] {
            assert_eq!(s.resolve(src), StreamKind::Created);
            assert_eq!(capture_violation(s.resolve(src), s.device), None);
        }
        assert_eq!(capture_stream_violation(s.device), None);
    }

    #[test]
    fn the_control_plan_is_the_906_of_the_first_job() {
        let s = Streams::of(CONTROL_PER_THREAD_STREAMS);
        assert_eq!(s.resolve(StreamSource::TorchCurrent), StreamKind::Legacy);
        let v = capture_violation(s.resolve(StreamSource::TorchCurrent), s.device).unwrap();
        assert!(v.contains("906") && v.contains("legacy stream depend on a capturing blocking stream"), "{v}");
        // Eagerly the legacy stream and the blocking per-thread stream are ordered (why S2 passed).
        assert_eq!(eager_violation(StreamKind::Legacy, s.device), None);
        assert!(capture_stream_violation(s.device).unwrap().contains("blocking"));
    }

    #[test]
    fn a_non_blocking_device_without_torch_bound_races_and_escapes_the_graph() {
        let s = Streams::of(StreamPlan { nonblocking: true, tvm_ffi_env: true, torch_current: false, allocator_env: true });
        assert!(eager_violation(s.resolve(StreamSource::TorchCurrent), s.device).unwrap().contains("not ordered"));
        assert!(capture_violation(s.resolve(StreamSource::TorchCurrent), s.device).unwrap().contains("not be in the graph"));
    }

    #[test]
    fn the_allocator_control_is_the_second_job() {
        let s = Streams::of(CONTROL_ALLOCATOR_STREAMS);
        assert_eq!(s.allocator, StreamKind::PerThread);
        for src in [StreamSource::Explicit, StreamSource::TvmFfiEnv, StreamSource::TorchCurrent] {
            assert_eq!(s.resolve(src), StreamKind::Created);
        }
        // Allocations on the per-thread stream are not ordered with the launches that use them, and under
        // the capture they are not in the graph.
        assert!(eager_violation(s.allocator, s.device).unwrap().contains("not ordered"));
        assert!(capture_violation(s.allocator, s.device).unwrap().contains("not be in the graph"));
        let e = Streams::of(ENGINE_STREAMS);
        assert_eq!(e.allocator, StreamKind::Created);
        assert_eq!(StreamPlan::parse("control-allocator"), Some(CONTROL_ALLOCATOR_STREAMS));
        assert!(env_alloc_role("custom_all_reduce") && env_alloc_role("fused_moe") && !env_alloc_role("deepgemm"));
    }

    #[test]
    fn every_kit_role_has_a_source_or_launches_nothing() {
        assert_eq!(stream_source("deepgemm"), Some(StreamSource::TorchCurrent));
        assert_eq!(stream_source("fa4_fwd_e91f90fd"), Some(StreamSource::TvmFfiEnv));
        assert_eq!(stream_source("tgv"), Some(StreamSource::Explicit));
        assert_eq!(stream_source("communicator"), None);
        for e in super::super::Entry::of_stage(super::super::Stage::S3).into_iter().chain(super::super::Entry::optional()) {
            assert_eq!(stream_source(&e.role()).is_none(), e.role() == "communicator", "{}", e.role());
        }
    }
}
