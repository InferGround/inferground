//! The captured decode step and its device-resident parameters.
//!
//! The design rules that the graph is captured for the `S = 1` decode step only, and that the
//! history length `T` must reach the kernels as **data**, not as a shape: a captured graph
//! replays the same launches with the same pointers, so anything that varies per step
//! (`valid_len`, the request id, the position) is written into a small device buffer that
//! the recorded kernels read. That keeps one graph per *bucket* (`ceil(log2(valid_len))`,
//! see the engine's `graph::bucket_for`) while the mask and top-k thresholds follow the
//! real length.
//!
//! Capture itself is [`Graph::capture_on`]: the closure runs once under the capture
//! window (nothing executes), and [`DecodeStep::replay`] re-launches what it recorded. The
//! closure should report failures as `Err`; the primitive closes capture before
//! propagating an unexpected panic with its original payload.
//!
//! The declarations-only build gets a stub that refuses both calls loudly.

use super::{Fp8Error, Fp8Result};

/// Device layout of the per-step parameters: four u32 slots so the buffer stays 16-byte
/// aligned. `reserved` is documented rather than implicit so a future field does not
/// silently reinterpret an old buffer.
pub const DECODE_PARAM_WORDS: usize = 4;
/// `[request, position, valid_len, reserved]`
pub const DECODE_PARAM_BYTES: usize = DECODE_PARAM_WORDS * 4;

/// The parameters one decode step varies.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct StepParams {
    pub request: u32,
    pub position: u32,
    /// Number of keys visible to this step (the mask and top-k threshold follow it).
    pub valid_len: u32,
}

impl StepParams {
    /// Validate against the model's maximum context. `valid_len` is a real length here,
    /// not a bucket: the bucket only selects which graph runs.
    pub fn validate(&self, max_tokens: u32) -> Fp8Result<()> {
        if self.valid_len == 0 || self.valid_len > max_tokens {
            return Err(Fp8Error::InvalidArgument(
                "decode: valid_len outside 1..=max_tokens",
            ));
        }
        if self.position >= self.valid_len {
            return Err(Fp8Error::InvalidArgument(
                "decode: position must be below valid_len",
            ));
        }
        Ok(())
    }

    /// The little-endian bytes written into the parameter buffer before a replay.
    pub fn to_le_bytes(&self) -> [u8; DECODE_PARAM_BYTES] {
        let mut out = [0u8; DECODE_PARAM_BYTES];
        out[0..4].copy_from_slice(&self.request.to_le_bytes());
        out[4..8].copy_from_slice(&self.position.to_le_bytes());
        out[8..12].copy_from_slice(&self.valid_len.to_le_bytes());
        out
    }
}

#[cfg(not(mimo26f_no_cuda))]
mod device {
    use super::*;
    use crate::host::{DeviceBuf, Graph, Stream};
    use crate::error::Error;

    /// One bounded leak per distinct failure site, the crate's documented pattern for its
    /// `&'static str` error type.
    fn leak(msg: String) -> Error {
        Error(Box::leak(msg.into_boxed_str()))
    }

    /// A captured decode step: the recorded launches plus the parameter slot they read.
    pub struct DecodeStep {
        graph: Graph,
        params: DeviceBuf,
    }

    impl DecodeStep {
        /// Record `body` on `stream`. The body receives the stream and the parameter
        /// buffer; it must enqueue launches only (capture forbids synchronisation, the
        /// default stream and the pinned pool -- [`crate::host::CaptureGuard`] refuses
        /// them loudly).
        pub fn capture<F>(stream: &Stream, body: F) -> Fp8Result<Self>
        where
            F: FnOnce(&Stream, &DeviceBuf) -> Fp8Result<()>,
        {
            let mut params = DeviceBuf::alloc(DECODE_PARAM_BYTES)?;
            params.write(0, &[0u8; DECODE_PARAM_BYTES])?;
            let graph = Graph::capture_on(stream, || {
                body(stream, &params).map_err(|e| leak(format!("decode body: {e}")))
            })
            .map_err(Fp8Error::from)?;
            Ok(Self { graph, params })
        }

        /// The parameter buffer the recorded kernels read (its address is baked into the
        /// graph, so callers must not reallocate it).
        pub fn params(&self) -> &DeviceBuf {
            &self.params
        }

        /// Write this step's parameters and re-launch the captured graph.
        pub fn replay(&mut self, stream: &Stream, params: StepParams) -> Fp8Result<()> {
            self.params.write(0, &params.to_le_bytes())?;
            self.graph.launch(stream).map_err(Fp8Error::from)
        }

        /// Re-launch with the parameters already in place (the caller wrote them).
        pub fn replay_unchanged(&self, stream: &Stream) -> Fp8Result<()> {
            self.graph.launch(stream).map_err(Fp8Error::from)
        }

        /// Read the parameter slot back, for a lane check.
        pub fn read_params(&self) -> Fp8Result<StepParams> {
            let mut bytes = [0u8; DECODE_PARAM_BYTES];
            self.params.read(0, &mut bytes)?;
            let word = |i: usize| u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
            Ok(StepParams {
                request: word(0),
                position: word(4),
                valid_len: word(8),
            })
        }

        /// Record `event` on `stream` and wait for it: a convenience for gates, which must
        /// not synchronise *inside* a capture window (the guard refuses it).
        pub fn sync(&self, event: &crate::host::Event, stream: &Stream) -> Fp8Result<()> {
            event.record(stream).map_err(Fp8Error::from)?;
            event.sync().map_err(Fp8Error::from)
        }
    }
}

#[cfg(mimo26f_no_cuda)]
mod device_stub {
    use super::*;

    /// Declarations-only build: there is no device to capture on.
    pub struct DecodeStep;

    impl DecodeStep {
        pub fn capture<F>(_stream: &crate::host::Stream, _body: F) -> Fp8Result<Self>
        where
            F: FnOnce(&crate::host::Stream, &crate::host::DeviceBuf) -> Fp8Result<()>,
        {
            Err(Fp8Error::Unsupported("decode capture requires a CUDA build"))
        }

        pub fn params(&self) -> &crate::host::DeviceBuf {
            unreachable!("no decode step exists in a declarations-only build")
        }

        pub fn replay(
            &mut self,
            _stream: &crate::host::Stream,
            _params: StepParams,
        ) -> Fp8Result<()> {
            Err(Fp8Error::Unsupported("decode replay requires a CUDA build"))
        }

        pub fn replay_unchanged(&self, _stream: &crate::host::Stream) -> Fp8Result<()> {
            Err(Fp8Error::Unsupported("decode replay requires a CUDA build"))
        }

        pub fn read_params(&self) -> Fp8Result<StepParams> {
            Err(Fp8Error::Unsupported("decode capture requires a CUDA build"))
        }

        pub fn sync(
            &self,
            _event: &crate::host::Event,
            _stream: &crate::host::Stream,
        ) -> Fp8Result<()> {
            Err(Fp8Error::Unsupported("decode capture requires a CUDA build"))
        }
    }
}

#[cfg(not(mimo26f_no_cuda))]
pub use device::DecodeStep;
#[cfg(mimo26f_no_cuda)]
pub use device_stub::DecodeStep;
