//! Error type and CUDA return-code checking.
//!
//! Ported from the V4-Flash sibling crate's `Error` / `check_rt` pair (read-only
//! reference; this crate may not depend on it - cross-model references are barred
//! by the isolation gate). Deliberate deviations from a naive port:
//!
//!   * `check_rt` keeps the CUDA error code *and* `cudaGetErrorString` text in the
//!     message. Returning only the operation name cost real debugging time on a
//!     handle-open failure whose cause was invisible.
//!   * `check` (the kernel-wrapper convention, `1` = success) does the same: it
//!     reads the code latched in the calling thread's last-error slot and names it
//!     next to the operation. An operation name alone cannot separate "this call
//!     failed" from "an earlier call left a sticky error that this call is the
//!     first to observe" - the failure mode that blamed `mimo26f_rms_norm`,
//!     `mimo26f_kv_write_mla_params` and `mimo26f_grouped_gemm` in turn for one
//!     unresolved device symbol (observed 2026-09-28, see `cuda/sym.cu`).
//!   * the message is spliced with `Box::leak`, i.e. one bounded leak per distinct
//!     error site, which is how the reference keeps `Error` a `&'static str`
//!     without allocating on a hot path.
//!
//! # Latched-error attribution (the `check` discipline)
//!
//! The CUDA runtime keeps one sticky last-error value per host thread. Two rules
//! make that value attributable instead of a moving blame target:
//!
//!   1. every `.cu` wrapper *peeks* (`cudaPeekAtLastError`) instead of consuming
//!      (`cudaGetLastError`), so the code survives the boolean `1`/`0` return
//!      convention into this module;
//!   2. [`check`] is the single consumer: it reads (and therefore clears) the code
//!      exactly once and prints it. [`clear_latched`] is the named drain used right
//!      after the context and its first stream exist, so an error latched before
//!      the leg cannot be re-reported as the leg's first unrelated launch.

use std::ffi::{c_char, CStr};

pub type Result<T = ()> = std::result::Result<T, Error>;

#[derive(Debug)]
pub struct Error(pub &'static str);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "mimo26f kernel op failed: {}", self.0)
    }
}

impl std::error::Error for Error {}

extern "C" {
    fn cudaGetErrorString(err: i32) -> *const c_char;
    /// Reads *and clears* the calling thread's sticky last error.
    fn cudaGetLastError() -> i32;
    /// The ordinal of the device the calling thread currently targets.
    fn cudaGetDevice(dev: *mut i32) -> i32;
}

/// The calling thread's device ordinal, or `None` when the runtime cannot answer
/// (a device is not required to name an error code, so this never fails the call).
fn device_ordinal() -> Option<i32> {
    let mut dev = 0i32;
    if unsafe { cudaGetDevice(&mut dev) } == 0 {
        Some(dev)
    } else {
        None
    }
}

/// The text `cudaGetErrorString` gives for `code`, lossily decoded.
fn error_name(code: i32) -> String {
    unsafe { CStr::from_ptr(cudaGetErrorString(code)) }
        .to_string_lossy()
        .into_owned()
}

/// The one message shape both `check` and `clear_latched` share: the operation
/// name *and* the CUDA code, its text and (when cheap) the device ordinal. The
/// code is what makes a failure self-locating: `cuda error 719` says the fault
/// happened earlier, whatever operation happens to observe it.
fn failure_message(op: &str, code: i32, prefix: &str) -> String {
    match device_ordinal() {
        Some(dev) => format!("{op} ({prefix}cuda error {code}: {}, device={dev})", error_name(code)),
        None => format!("{op} ({prefix}cuda error {code}: {})", error_name(code)),
    }
}

fn leak(msg: String) -> Error {
    Error(Box::leak(msg.into_boxed_str()))
}

/// Wrapper convention of the kernel library: `1` means success, `0` means failure
/// (the kernels report through a boolean-style convention rather than a CUDA code).
///
/// On failure the wrapper's boolean is not enough to name the cause, so the code
/// latched in the thread's last-error slot is read (and thereby cleared) and
/// printed with the operation: `mimo26f_rms_norm (cuda error 719: unspecified launch
/// failure, device=0)`. Clearing matters: a sticky error can be reported once, by
/// the operation that first observes it, and never again by an innocent successor.
pub fn check(ret: i32, op: &'static str) -> Result {
    if ret != 0 {
        Ok(())
    } else {
        let code = unsafe { cudaGetLastError() };
        Err(leak(failure_message(op, code, "")))
    }
}

/// Drain the thread's sticky last error at a named point, failing if one was
/// latched.
///
/// Call this once, right after the context and its first stream exist. From that
/// point on a nonzero last error is attributable to the leg's own calls: an error
/// that predates the drain is named here, by the drain, instead of being charged
/// to the first unrelated kernel launch that later observes it. Like [`check`] it
/// consumes the code, so the drain cannot fire twice for one fault.
pub fn clear_latched(op: &'static str) -> Result {
    let code = unsafe { cudaGetLastError() };
    if code == 0 {
        Ok(())
    } else {
        Err(leak(failure_message(op, code, "latched ")))
    }
}

/// CUDA runtime convention: `0` means success, anything else is a `cudaError_t`.
pub fn check_rt(ret: i32, op: &'static str) -> Result {
    if ret == 0 {
        Ok(())
    } else {
        Err(leak(format!("{op} (cudaError {ret}: {})", error_name(ret))))
    }
}

/// Read (and clear) the calling thread's sticky last-error code **without
/// judging** it.
///
/// A runtime call records its own return code in that slot, and a kernel wrapper
/// can only *peek* at it ([`check`] is the single consumer). A wrapper whose call
/// may legitimately return a benign non-success code therefore has to consume the
/// code it just caused, or the next kernel launch is the first to observe it and
/// takes the blame. [`take_latched_code`] is that consume; the caller decides
/// whether the code is its own.
pub(crate) fn take_latched_code() -> i32 {
    unsafe { cudaGetLastError() }
}

/// The named, self-locating message for a code already read by
/// [`take_latched_code`]; same shape as [`check`]'s failure.
pub(crate) fn named_code(op: &str, code: i32) -> Error {
    leak(failure_message(op, code, ""))
}

// Host stubs used when the crate is built declarations-only (`mimo26f_no_cuda`): the
// sandbox has no CUDA driver, but a linked test binary still needs every symbol the
// crate references. Signatures must match the `extern "C"` declarations exactly -
// the ABI matches by symbol name. Every symbol is defined here or in the module
// that declares it, never twice.
#[cfg(mimo26f_no_cuda)]
mod host_stubs {
    use std::cell::Cell;
    use std::ffi::c_char;

    thread_local! {
        /// The declarations-only stand-in for the CUDA per-thread last-error slot.
        /// `cudaGetLastError` reads *and clears* it, matching the runtime contract,
        /// so a sandbox test can inject a known-stale code and watch it be named
        /// exactly once - by the operation that first observes it.
        static LATCHED: Cell<i32> = const { Cell::new(0) };
    }

    /// Pin the code the declarations-only `cudaGetLastError` reports.
    pub fn set_latched_code(code: i32) {
        LATCHED.with(|c| c.set(code));
    }

    /// The code currently latched on this thread, without clearing it.
    pub fn peek_latched_code() -> i32 {
        LATCHED.with(|c| c.get())
    }

    #[no_mangle]
    pub extern "C" fn cudaGetLastError() -> i32 {
        LATCHED.with(|c| c.replace(0))
    }

    #[no_mangle]
    pub extern "C" fn cudaGetErrorString(_err: i32) -> *const c_char {
        c"cuda unavailable (mimo26f_no_cuda host stub)".as_ptr()
    }
}

/// Sandbox seam (see `crate::test_hooks`): inject the code the declarations-only
/// `cudaGetLastError` will report. A no-op on a CUDA build, where the real runtime
/// owns the slot.
#[cfg(mimo26f_no_cuda)]
pub fn stub_set_latched_code(code: i32) {
    host_stubs::set_latched_code(code);
}

/// Sandbox seam: the code still latched on this thread (inert on a CUDA build).
#[cfg(mimo26f_no_cuda)]
pub fn stub_peek_latched_code() -> i32 {
    host_stubs::peek_latched_code()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_rt_accepts_success() {
        assert!(check_rt(0, "cudaMalloc").is_ok());
    }

    #[test]
    fn check_rt_reports_operation_and_code() {
        let e = check_rt(1, "cudaMalloc").unwrap_err();
        assert!(e.0.contains("cudaMalloc"), "message lost the operation: {}", e.0);
        assert!(e.0.contains("cudaError 1"), "message lost the code: {}", e.0);
    }

    #[test]
    fn kernel_convention_treats_nonzero_as_success() {
        assert!(check(1, "ig_kernel_op").is_ok());
        assert!(check(0, "ig_kernel_op").is_err());
    }

    #[test]
    fn display_prefixes_the_crate() {
        let e = check(0, "ig_kernel_op").unwrap_err();
        assert!(format!("{e}").starts_with("mimo26f kernel op failed: "));
    }

    /// Constructive negative: a stale code injected by an earlier unchecked call
    /// must be named *by its code* on the first operation that observes it, not
    /// silently blamed on the operation name alone.
    #[test]
    fn check_names_the_latched_code_next_to_the_operation() {
        #[cfg(mimo26f_no_cuda)]
        {
            stub_set_latched_code(719);
            let e = check(0, "mimo26f_rms_norm").unwrap_err();
            assert!(
                e.0.contains("cuda error 719"),
                "the latched code must be named: {}",
                e.0
            );
            assert!(
                e.0.contains("mimo26f_rms_norm"),
                "the operation must still be named: {}",
                e.0
            );
            assert_ne!(
                e.0, "mimo26f_rms_norm",
                "the bare operation name is exactly the old, unattributable shape"
            );
        }
    }

    /// Attribution is single-shot: the consumer clears the slot, so an innocent
    /// successor cannot be charged with the same fault.
    #[test]
    fn check_consumes_the_latched_code_once() {
        #[cfg(mimo26f_no_cuda)]
        {
            stub_set_latched_code(719);
            let first = check(0, "mimo26f_rms_norm").unwrap_err();
            assert!(first.0.contains("cuda error 719"), "{}", first.0);
            let second = check(0, "mimo26f_kv_write_mla_params").unwrap_err();
            assert!(
                !second.0.contains("cuda error 719"),
                "the code was already consumed and must not be charged twice: {}",
                second.0
            );
            assert_eq!(stub_peek_latched_code(), 0, "the slot is drained");
        }
    }

    /// The drain names a stale error at a defensible point and clears it.
    #[test]
    fn clear_latched_names_and_drains() {
        #[cfg(mimo26f_no_cuda)]
        {
            assert!(
                clear_latched("stream/context bring-up").is_ok(),
                "a clean slot must not fail the drain"
            );
            stub_set_latched_code(100);
            let e = clear_latched("stream/context bring-up").unwrap_err();
            assert!(e.0.contains("latched cuda error 100"), "{}", e.0);
            assert_eq!(stub_peek_latched_code(), 0, "the drain consumed the code");
            assert!(clear_latched("stream/context bring-up").is_ok());
        }
    }
}
