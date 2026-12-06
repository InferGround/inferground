//! test_util - shared test utilities for the d41f shim.
//!
//! Two things every parity/oracle test in this crate needs and nobody should
//! re-invent per group (the mHC and prenorm-GEMM ports wrote a 1-ulp comparison on
//! the same day, which is the signal):
//!
//! * [`ulp`] - compare an f32 tensor against an oracle with a **documented**
//!   tolerance: per-element distance in the monotone integer space of the f32
//!   encoding, a hard gate at the caller's ulp budget, a systematic-ratio
//!   ceiling, and a printed distribution line (`MHC-ULP <role>: total=...
//!   differing=... ratio=... max_ulp=...`) so the log carries the numbers even
//!   when every assertion passes (run the tests with `--nocapture`).
//! * [`bytes`] - descriptor bytes vs fixture bytes, so a fixture that shrinks
//!   while the descriptor keeps its shape is a red CPU test instead of a device
//!   fault (that is what the third mHC device run hit).
//!
//! Interface, stable enough to import from another group's test module:
//!
//! ```ignore
//! use crate::test_util::{bytes, ulp};
//!
//! // tier A: no tolerance at all (compare the byte images yourself)
//! // tier B: every element within 1 ulp, distribution printed
//! let report = ulp::assert_within_one_ulp("gelu", &device, &oracle);
//! assert!(report.differing as f64 / report.total as f64 <= 1e-3, "systematic");
//!
//! // a fixture/descriptor size mismatch is its own failure
//! bytes::check("reduce.out_mul_splitted", &[16, n, 1, 24], 0, buffer.len() * 4);
//! ```
//!
//! A group that wants a different budget calls `ulp::compare` and gates on
//! `report.max_ulp` itself; the printed line and the ratio ceiling come for free.
//! Deliberately not folded into `d41f_lib` (the vendor-facing module): this is
//! test-only code, and `#[cfg(test)]` keeps it out of every production object.

// ---------------------------------------------------------------------------
// ULP comparison (used by the two transcendental entries, and by the sandbox
// negative cases that prove a semantic error is still caught)
// ---------------------------------------------------------------------------

/// Distance between two f32 values in units in the last place, measured in the
/// monotone integer space of their IEEE-754 encodings (the standard ulp metric:
/// adjacent representable values are 1 apart, regardless of magnitude).
///
/// Rules: equal values are 0 (`+0.0` and `-0.0` are equal), non-finite values
/// must be bit identical (a NaN that turns into a number is a semantic failure,
/// not a rounding difference), and values of different sign are far apart.
pub mod ulp {
    pub fn distance(a: f32, b: f32) -> i64 {
        if a == b {
            return 0;
        }
        if !a.is_finite() || !b.is_finite() {
            return i64::MAX;
        }
        let ia = a.to_bits() as i32 as i64;
        let ib = b.to_bits() as i32 as i64;
        (ia - ib).abs()
    }

    /// One element that differs by more than the allowed distance.
    pub struct Mismatch {
        pub index: usize,
        pub device: f32,
        pub oracle: f32,
        pub ulps: i64,
    }

    pub struct Report {
        pub role: String,
        pub total: usize,
        pub differing: usize,
        pub max_ulp: i64,
        pub first: Vec<Mismatch>,
    }

    impl Report {
        pub fn ratio(&self) -> f64 {
            if self.total == 0 {
                0.0
            } else {
                self.differing as f64 / self.total as f64
            }
        }

        /// One line, always printed, so the device run's log carries the numbers even
        /// when every assertion passes (run the tests with `--nocapture`).
        pub fn line(&self) -> String {
            self.line_with_budget(1)
        }

        /// Same line with the caller's per-element budget in it (tier B for a
        /// chain with a derived budget prints e.g. `gate=4ulp`).
        pub fn line_with_budget(&self, budget: i64) -> String {
            let audit = if self.ratio() > 1e-3 { " REVIEW-ratio-above-1e-3" } else { "" };
            let mut details = String::new();
            for mismatch in self.first.iter().take(5) {
                details.push_str(&format!(
                    " [{}] device=0x{:08x} oracle=0x{:08x} {}ulp",
                    mismatch.index,
                    mismatch.device.to_bits(),
                    mismatch.oracle.to_bits(),
                    mismatch.ulps
                ));
            }
            format!(
                "MHC-ULP {}: total={} differing={} ratio={:.3e} max_ulp={} gate={}ulp{}{}",
                self.role,
                self.total,
                self.differing,
                self.ratio(),
                self.max_ulp,
                budget,
                audit,
                details
            )
        }
    }

    pub fn compare(role: &str, device: &[f32], oracle: &[f32]) -> Report {
        assert_eq!(
            device.len(),
            oracle.len(),
            "{role}: compared buffers have different lengths"
        );
        let mut report = Report {
            role: role.to_string(),
            total: device.len(),
            differing: 0,
            max_ulp: 0,
            first: Vec::new(),
        };
        for (index, (&d, &o)) in device.iter().zip(oracle.iter()).enumerate() {
            let ulps = distance(d, o);
            if ulps > 0 {
                report.differing += 1;
                report.max_ulp = report.max_ulp.max(ulps);
                if report.first.len() < 8 {
                    report.first.push(Mismatch {
                        index,
                        device: d,
                        oracle: o,
                        ulps,
                    });
                }
            }
        }
        report
    }

    /// Tier B with a **derived** per-element budget instead of the constant 1.
    ///
    /// A kernel whose value passes through `n` correctly rounded operations can
    /// legitimately move by more than one ulp: each rounding contributes up to
    /// half an ulp, and the errors of a chain add. The budget is therefore a
    /// property of the operation chain (see the call sites),
    /// never a number chosen to make a test pass:
    ///
    ///   sinkhorn    20 iterations x one row and one column divide  -> 4 ulp
    ///   pre_split   expf (CUDA documents 2 ulp) + one divide        -> 3 ulp
    ///
    /// No ratio ceiling is applied here, and that is deliberate: a 60 % fraction
    /// of moved elements is the *expected* shape of last-bit drift on a chain
    /// where every division rounds (the sinkhorn case measured 29 of 48). The
    /// discriminator between drift and a defect is the magnitude, and the sandbox
    /// negative cases show the margin: removing `+1e-6` from the sinkhorn moves
    /// the same tensor by 1117 ulp, 279x the 4-ulp budget.
    pub fn assert_within(role: &str, device: &[f32], oracle: &[f32], budget: i64) -> Report {
        let report = compare(role, device, oracle);
        println!("{}", report.line_with_budget(budget));
        let mut details = String::new();
        for mismatch in report.first.iter().take(5) {
            details.push_str(&format!(
                " [{}] device={:.9e} (0x{:08x}) oracle={:.9e} (0x{:08x}) {} ulp",
                mismatch.index,
                mismatch.device,
                mismatch.device.to_bits(),
                mismatch.oracle,
                mismatch.oracle.to_bits(),
                mismatch.ulps
            ));
        }
        assert!(
            report.max_ulp <= budget,
            "{role}: {} of {} elements exceed the {budget} ulp chain budget (max {} ulp). \
             Mismatches:{details}",
            report.differing,
            report.total,
            report.max_ulp
        );
        report
    }

    /// The PLAN's tier-B gate for a pure-rounding output: every element within
    /// one ulp, with the observed distribution reported.
    ///
    /// The aggregate ratio is printed but is NOT the gate, because at this
    /// fixture size it cannot be: one last-bit difference in the 12-element
    /// `pre_layer_mix` is `8.3e-2`, three orders of magnitude above the PLAN's
    /// `1e-3` review trigger, so a ratio gate would reject any single libm hit.
    /// What the gate does enforce is the shape of the difference: no element may
    /// move more than one ulp, and the whole-tensor fraction of moved elements is
    /// capped at [`SYSTEMATIC_RATIO`], above which the difference is not a
    /// last-bit libm effect but a different formula (the sandbox negative cases
    /// in `mod tolerance` show what a real formula error looks like: tens to
    /// thousands of ulp, not one).
    pub const SYSTEMATIC_RATIO: f64 = 0.25;

    pub fn assert_within_one_ulp(role: &str, device: &[f32], oracle: &[f32]) -> Report {
        let report = compare(role, device, oracle);
        println!("{}", report.line());
        let mut details = String::new();
        for mismatch in report.first.iter().take(5) {
            details.push_str(&format!(
                " [{}] device={:.9e} (0x{:08x}) oracle={:.9e} (0x{:08x}) {} ulp",
                mismatch.index,
                mismatch.device,
                mismatch.device.to_bits(),
                mismatch.oracle,
                mismatch.oracle.to_bits(),
                mismatch.ulps
            ));
        }
        assert!(
            report.max_ulp <= 1,
            "{role}: {} of {} elements differ by more than 1 ulp (max {} ulp); the \
             tier-B allowance is a last-bit difference only. Mismatches:{details}",
            report.differing,
            report.total,
            report.max_ulp
        );
        assert!(
            report.ratio() <= SYSTEMATIC_RATIO,
            "{role}: {:.3e} of the elements moved ({} of {}), above the {:.2} systematic \
             ceiling - that is a different formula, not a last-bit libm difference. \
             Mismatches:{details}",
            report.ratio(),
            report.differing,
            report.total,
            SYSTEMATIC_RATIO
        );
        report
    }
}

// ---------------------------------------------------------------------------
// Byte accounting (fixture size vs descriptor size)
// ---------------------------------------------------------------------------

/// Bytes a dense descriptor of `dims`/`dtype` addresses, checked against what the
/// fixture actually allocated.
///
/// Why this exists: the third device run reported `Invalid __global__ read of size
/// 4` in the reduce kernel, 75 MB away from the nearest allocation. The first
/// thing a fault like that has to rule out is the fixture and the descriptor
/// disagreeing about size, so every buffer of the reduce case (and, through the
/// same helper, the other five) is printed and asserted element by element:
///
///   MHC-BYTES <role>: dims=[16, 2, 1, 24] required=3072 fixture=3072 OK
///
/// A fixture that shrinks while the descriptor keeps its shape turns this into a
/// red sandbox test instead of a device fault.
pub mod bytes {
    fn element_bytes(dtype_code: i32) -> i64 {
        match dtype_code {
            0 => 4, // f32
            1 => 2, // bf16
            _ => 1,
        }
    }

    pub fn required(dims: &[i64], dtype_code: i32) -> i64 {
        dims.iter().product::<i64>() * element_bytes(dtype_code)
    }

    /// Prints the row and asserts the fixture holds exactly those bytes.
    pub fn check(role: &str, dims: &[i64], dtype_code: i32, fixture_bytes: usize) -> i64 {
        let required = required(dims, dtype_code);
        println!(
            "MHC-BYTES {role}: dims={dims:?} required={required} fixture={fixture_bytes} {}",
            if required == fixture_bytes as i64 { "OK" } else { "MISMATCH" }
        );
        assert_eq!(
            required, fixture_bytes as i64,
            "{role}: the descriptor's shape needs {required} bytes but the fixture allocated \
             {fixture_bytes}; a device launch would read outside the buffer"
        );
        required
    }
}
