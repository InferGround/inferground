//! Host-side binding to the H3-authored FMHA glue (`cuda/h3-fmha-glue.cpp`).
//!
//! This is the only FFI surface this crate owns. The closure itself exports C++
//! symbols (`tensorrt_llm::kernels::TllmGenFmhaRunner`), so `cuda/h3-fmha-glue.cpp`
//! is the ABI boundary: it owns the C++ -> C conversion, the three driving rules
//! and the kernel-faithful host reference, and this module only declares and
//! calls its `extern "C"` entry points ([`attention_f32`] for the forward path,
//! [`selftest`] for the on-machine numeric gate).
//!
//! # Build-mode gating
//!
//! The FFI declarations live behind `cfg(not(ig_no_cuda))` -- the cfg `build.rs`
//! sets in declarations-only mode. On a CUDA-free host the module still compiles
//! (that is what keeps `models/mxh3/b200x8/model` buildable without CUDA) but
//! [`attention_f32`] returns [`FmhaOutcome::Unavailable`] without touching any
//! device, so the consumer's switch degrades to a no-op.
//!
//! # Why `attention_f32` is a high-level call
//!
//! Packing PackedQkv is a device-side layout operation and the closure's
//! driver is C++; keeping the packing, the allocation and the BF16 conversion on
//! the C++ side means the Rust side has no CUDA runtime vocabulary at all, and
//! the driving rules stay in one reviewed place (the glue's header comment).

/// What one closure call produced.
///
/// The variants are deliberately separated so the consumer can tell "the
/// closure is not in this build" (a no-op, fall back) from "the closure ran and
/// failed" (a real error, do not hide).
#[derive(Debug)]
pub enum FmhaOutcome {
    /// The closure is compiled out of this build (`ig_no_cuda`): no device
    /// library exists and no call was made. A consumer must fall back.
    Unavailable,
    /// The closure was consulted and refused the configuration (no cubin in the
    /// H3 set matches, or the arguments were refused before any device work).
    /// The string is the glue's reason.
    Unsupported(String),
    /// The closure was attempted and failed at the device boundary. The string
    /// is the glue's reason.
    Failed(String),
    /// The closure ran; the output is `[rows, heads, head_dim]` row-major f32.
    Ok(Vec<f32>),
}

/// True when this build can actually drive the closure.
///
/// This is read from the build-time mode, so a declarations-only build never
/// claims the device path exists.
/// Which attention mask the closure runs (P6.1 step 3).
///
/// The closure family carries both masks at H128 on kSM_100 (the P6.0 survey measured 12
/// Dense and 20 Causal variants there); this enum is the only thing the glue accepts, and the
/// glue REFUSES any other code by name. `Dense` is the non-causal mask the DiT uses and is
/// what every pre-step-3 caller gets; `Causal` is the text tower's mask and must be gated on
/// the machine before it is relied on (the closure's causal cubins are a different
/// configuration from the dense ones the P3.2-p gate proved).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FmhaMask {
    /// Non-causal (`MXH3_FMHA_MASK_DENSE`).
    Dense,
    /// Causal (`MXH3_FMHA_MASK_CAUSAL`).
    Causal,
}

impl FmhaMask {
    /// The code the glue's C ABI expects.
    pub const fn code(self) -> i32 {
        match self {
            FmhaMask::Dense => 0,
            FmhaMask::Causal => 1,
        }
    }

    /// Parse a code, refusing anything the glue would refuse. Pure, so it is testable on a
    /// host with no device -- which is where the refusal must be decided anyway.
    pub fn from_code(code: i32) -> Result<FmhaMask, String> {
        match code {
            0 => Ok(FmhaMask::Dense),
            1 => Ok(FmhaMask::Causal),
            other => Err(format!(
                "mxh3 fmha: unsupported mask code {other} (0 = dense, 1 = causal)"
            )),
        }
    }
}

pub const fn is_available() -> bool {
    !cfg!(ig_no_cuda)
}

#[cfg(not(ig_no_cuda))]
mod ffi {
    use std::os::raw::c_char;

    extern "C" {
        /// `cuda/h3-fmha-glue.cpp`. Returns 1 ran, 0 refused, -1 failed.
        #[allow(clippy::too_many_arguments)]
        pub fn mxh3_fmha_attention_f32(
            q: *const f32,
            k: *const f32,
            v: *const f32,
            rows: i32,
            heads: i32,
            head_dim: i32,
            cu_seqlens: *const i64,
            num_seqs: i32,
            scale_q: f32,
            mask_type: i32,
            out: *mut f32,
            info: *mut c_char,
            info_len: usize,
        ) -> i32;

        /// The glue's on-machine numeric gate (probe Case A shape, compared
        /// against the kernel-faithful host reference at the Dense bound
        /// `kAtolDense = 1e-5`). Returns 1 on PASS, 0 otherwise; writes the
        /// measured max_abs.
        ///
        /// Kept as the dense entry point of the C ABI; the Rust side now goes through
        /// [`mxh3_fmha_selftest_mask`] (with `FmhaMask::Dense`, which is the same call), so this
        /// declaration is unreferenced here on purpose rather than removed: it is part of the
        /// glue's published surface and the P3.2-p evidence names it.
        #[allow(dead_code)]
        pub fn mxh3_fmha_selftest(
            heads: i32,
            head_dim: i32,
            out_max_abs: *mut f32,
            info: *mut c_char,
            info_len: usize,
        ) -> i32;

        /// The same gate for an explicit mask, so the machine step can run BOTH masks.
        pub fn mxh3_fmha_selftest_mask(
            heads: i32,
            head_dim: i32,
            mask_type: i32,
            out_max_abs: *mut f32,
            info: *mut c_char,
            info_len: usize,
        ) -> i32;

        /// The same gate plus the measured distribution (P6.2 step 3a): how many of the
        /// compared elements exceeded the per-`(head_dim, mask)` bound, out of how many.
        /// Additive: the entry above is unchanged.
        pub fn mxh3_fmha_selftest_mask_report(
            heads: i32,
            head_dim: i32,
            mask_type: i32,
            out_max_abs: *mut f32,
            out_over_atol: *mut u64,
            out_elements: *mut u64,
            info: *mut c_char,
            info_len: usize,
        ) -> i32;
    }
}

/// Drive the FMHA closure over f32 host `q`/`k`/`v` of shape
/// `[rows, heads, head_dim]` row-major, with a varlen `cu_seqlens` table.
///
/// `scale_q` is NOT a plain softmax scale: it is the closure's `mScaleQ`, a
/// DIVISOR multiplier. The runner forms
/// `softmaxScale = 1 / (sqrt(head_dim) * mScaleQ) * log2(e)`
/// (`cuda/fmha-kernels/fmhaKernels.h:999-1000`), and the glue maps its own
/// `scale_q` straight onto `mScaleQ` (`cuda/h3-fmha-glue.cpp:175`). Plain
/// `1/sqrt(head_dim)` attention therefore passes `1.0` -- which is what the
/// glue's self-test does (`:492-498`). A caller whose seam carries the plain
/// softmax scale must convert: `m_scale_q = 1/(sqrt(head_dim) * scale)`.
///
/// Panics when the arguments cannot describe the geometry (a caller bug, not a
/// closure outcome); otherwise the failure is reported through [`FmhaOutcome`].
#[allow(clippy::too_many_arguments)]
pub fn attention_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
    cu_seqlens: &[i64],
    scale_q: f32,
) -> FmhaOutcome {
    // The pre-step-3 entry point, kept bit-for-bit: it always asks for the dense mask.
    attention_f32_with_mask(
        q,
        k,
        v,
        rows,
        heads,
        head_dim,
        cu_seqlens,
        scale_q,
        FmhaMask::Dense,
    )
}

/// [`attention_f32`] with an explicit mask.
#[allow(clippy::too_many_arguments)]
pub fn attention_f32_with_mask(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
    cu_seqlens: &[i64],
    scale_q: f32,
    mask: FmhaMask,
) -> FmhaOutcome {
    assert!(
        rows > 0 && heads > 0 && head_dim > 0,
        "mxh3 fmha: empty geometry"
    );
    assert!(
        cu_seqlens.len() >= 2,
        "mxh3 fmha: cu_seqlens needs >= 2 offsets"
    );
    let elems = rows * heads * head_dim;
    assert!(
        q.len() >= elems && k.len() >= elems && v.len() >= elems,
        "mxh3 fmha: q/k/v must hold rows * heads * head_dim elements"
    );

    #[cfg(not(ig_no_cuda))]
    {
        use std::ffi::CStr;
        use std::os::raw::c_char;

        let num_seqs = cu_seqlens.len() - 1;
        let mut out = vec![0.0f32; elems];
        let mut info = [0 as c_char; 512];
        // SAFETY: the slices above are validated to hold the geometry the glue
        // reads, `cu_seqlens` holds num_seqs + 1 offsets, and the glue only
        // writes `elems` values into `out`.
        let rc = unsafe {
            ffi::mxh3_fmha_attention_f32(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                rows as i32,
                heads as i32,
                head_dim as i32,
                cu_seqlens.as_ptr(),
                num_seqs as i32,
                scale_q,
                mask.code(),
                out.as_mut_ptr(),
                info.as_mut_ptr(),
                info.len(),
            )
        };
        let reason = unsafe { CStr::from_ptr(info.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        match rc {
            1 => FmhaOutcome::Ok(out),
            0 => FmhaOutcome::Unsupported(reason),
            _ => FmhaOutcome::Failed(reason),
        }
    }
    #[cfg(ig_no_cuda)]
    {
        // Declarations-only build: no FFI, no device work.
        let _ = (
            q, k, v, rows, heads, head_dim, cu_seqlens, scale_q, elems, mask,
        );
        FmhaOutcome::Unavailable
    }
}

/// One execution of the glue's on-machine numeric gate, with the distribution that proves
/// the measurement is a real one rather than a single pass/fail bit (P6.2 step 3a).
///
/// `over_atol`/`elements` are produced by the glue's `mxh3_fmha_selftest_mask_report`; the
/// pre-P6.2 `selftest_with_mask` throws them away, which is why the new arm has its own
/// entry. `info` is the glue's summary string, including the `PROVISIONAL_BOUND` marker
/// when the `(head_dim, mask)` pair has only a placeholder bound.
#[derive(Debug, Clone)]
pub struct FmhaSelftestReport {
    /// The measured `max |closure - kernel-faithful reference|`.
    pub max_abs: f32,
    /// How many compared elements exceeded the bound for this `(head_dim, mask)`.
    pub over_atol: u64,
    /// How many elements were compared (`rows * heads * head_dim`).
    pub elements: u64,
    /// The glue's one-line summary, `PROVISIONAL_BOUND`-marked when applicable.
    pub info: String,
}

/// Run the glue's on-machine numeric gate.
///
/// The glue fills the P3.1 probe's Case A shape (2 documents of 128 and 64
/// tokens), runs the closure with `heads` / `head_dim` (`<= 0` selects the
/// probe's 56 / 128), and compares the result against its kernel-faithful host
/// reference at the bound for the mask: `kAtolDense = 1e-5` (measured on the
/// Dense probe, unchanged) or `kAtolCausal = 1e-3` (measured separately on a
/// real B200 on 2026-09-27; see the glue for the derivation). Returns the
/// measured `max_abs` when the gate PASSes, or the glue's reason when it does
/// not run or does not pass.
///
/// This is the entry the machine step (B200 via the broker) calls. It needs a
/// real SM100 device, so a CPU host cannot exercise it.
#[cfg(not(ig_no_cuda))]
pub fn selftest(heads: i32, head_dim: i32) -> Result<f32, String> {
    // The P3.2-p gate is dense; this entry point stays dense so its machine evidence stays
    // reproducible, and `selftest_with_mask` is what runs the causal configuration.
    selftest_with_mask(heads, head_dim, FmhaMask::Dense)
}

#[cfg(not(ig_no_cuda))]
pub fn selftest_with_mask(heads: i32, head_dim: i32, mask: FmhaMask) -> Result<f32, String> {
    use std::ffi::CStr;
    use std::os::raw::c_char;

    let mut max_abs = 0.0f32;
    let mut info = [0 as c_char; 512];
    // SAFETY: both out-parameters point at valid, correctly sized locals.
    let rc = unsafe {
        ffi::mxh3_fmha_selftest_mask(
            heads,
            head_dim,
            mask.code(),
            &mut max_abs,
            info.as_mut_ptr(),
            info.len(),
        )
    };
    let reason = unsafe { CStr::from_ptr(info.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    if rc == 1 {
        Ok(max_abs)
    } else {
        Err(reason)
    }
}

/// [`selftest_with_mask`] plus the measured distribution (P6.2 step 3a).
///
/// The `(64, Dense)` machine arm uses this so the lease log carries `max_abs` AND the
/// `over_atol / elements` count, and so the glue's `PROVISIONAL_BOUND` marker reaches the
/// log. The bound itself lives in the glue, where it is per `(head_dim, mask)`; a pair with
/// no configured bound is REFUSED there (never judged against another pair's tolerance), and
/// that refusal arrives here as `Err`.
///
/// This needs a real SM100 device, like every other entry in this module.
#[cfg(not(ig_no_cuda))]
pub fn selftest_report_with_mask(
    heads: i32,
    head_dim: i32,
    mask: FmhaMask,
) -> Result<FmhaSelftestReport, String> {
    use std::ffi::CStr;
    use std::os::raw::c_char;

    let mut max_abs = 0.0f32;
    let mut over_atol = 0u64;
    let mut elements = 0u64;
    let mut info = [0 as c_char; 512];
    // SAFETY: the three out-parameters point at valid, correctly sized locals.
    let rc = unsafe {
        ffi::mxh3_fmha_selftest_mask_report(
            heads,
            head_dim,
            mask.code(),
            &mut max_abs,
            &mut over_atol,
            &mut elements,
            info.as_mut_ptr(),
            info.len(),
        )
    };
    let reason = unsafe { CStr::from_ptr(info.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    if rc == 1 {
        Ok(FmhaSelftestReport {
            max_abs,
            over_atol,
            elements,
            info: reason,
        })
    } else {
        Err(reason)
    }
}

/// Declarations-only build: there is no device path to test.
#[cfg(ig_no_cuda)]
pub fn selftest_report_with_mask(
    _heads: i32,
    _head_dim: i32,
    _mask: FmhaMask,
) -> Result<FmhaSelftestReport, String> {
    Err("mxh3 fmha: declarations-only build has no device path".to_string())
}

/// Declarations-only build: there is no device path to test.
#[cfg(ig_no_cuda)]
pub fn selftest(_heads: i32, _head_dim: i32) -> Result<f32, String> {
    Err("mxh3 fmha: declarations-only build has no device path".to_string())
}

/// Declarations-only build: there is no device path to test.
#[cfg(ig_no_cuda)]
pub fn selftest_with_mask(_heads: i32, _head_dim: i32, _mask: FmhaMask) -> Result<f32, String> {
    Err("mxh3 fmha: declarations-only build has no device path".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mask_codes_round_trip_and_refuse_unknown_values() {
        for mask in [FmhaMask::Dense, FmhaMask::Causal] {
            assert_eq!(FmhaMask::from_code(mask.code()).unwrap(), mask);
        }
        assert_eq!(FmhaMask::Dense.code(), 0);
        assert_eq!(FmhaMask::Causal.code(), 1);
        let error = FmhaMask::from_code(7).expect_err("7 is not a mask this glue accepts");
        assert!(error.contains("unsupported mask code 7"), "{error}");
        assert!(FmhaMask::from_code(-1).is_err());
    }

    #[test]
    fn availability_matches_the_build_mode() {
        assert_eq!(is_available(), !cfg!(ig_no_cuda));
    }

    #[test]
    fn a_declarations_only_build_reports_unavailable_without_a_device() {
        // This test must hold in BOTH modes without a GPU: in a CUDA build the
        // call is real and is allowed to return any outcome (there is no device
        // here), but it must never pretend the closure is absent. In a
        // declarations-only build it must be exactly `Unavailable`.
        if cfg!(ig_no_cuda) {
            let out = attention_f32(&[0.0; 4], &[0.0; 4], &[0.0; 4], 1, 1, 4, &[0, 1], 1.0);
            assert!(matches!(out, FmhaOutcome::Unavailable));
        }
    }
}
