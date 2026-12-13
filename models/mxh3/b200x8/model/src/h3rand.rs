//! Bit-exact Rust port of the MiniMax-H3 deterministic input generator.
//!
//! The H3 oracle harness draws every synthetic tensor from one named stream:
//! `scripts/mxh3/h3rand.py` (`fnv1a64` / `splitmix64` / `h3_rand`), which is
//! itself a port of the upstream golden generator
//! (`scripts/mxh3/upstream/gen-minimax-h3-goldens.py`) and is pinned bit-for-bit
//! against the `kH3RandProbe` golden (see `scripts/mxh3/selfcheck.py`). Case
//! definitions, probes and the C++ reference all reconstruct their inputs from
//! this stream instead of shipping weight bytes, so the Rust side must reproduce
//! it exactly: a generator that is merely close would silently invalidate every
//! downstream golden.
//!
//! # Contract
//!
//! * A tensor's contents depend on its name alone (a per-tensor FNV-1a seed plus
//!   a splitmix64 counter), so tensors are order-independent.
//! * [`h3_rand`] returns `count` doubles uniform in `[-1, 1)`, bit-identical to
//!   the Python oracle for the same name.
//! * [`h3_rand_f32`] is the `numpy .astype(np.float32)` store the oracle's
//!   `make_param` performs (round-to-nearest-even).
//!
//! Bit-exactness is enforced by `tests/h3rand_bit_exact.rs`, which regenerates
//! committed fixtures produced by the Python implementation.

/// FNV-1a 64-bit offset basis.
const FNV1A64_OFFSET_BASIS: u64 = 0xCBF2_9CE4_8422_2325;
/// FNV-1a 64-bit prime.
const FNV1A64_PRIME: u64 = 0x0000_0100_0000_01B3;
/// SplitMix64 increment (the golden-ratio odd constant).
const SPLITMIX64_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
/// `2^53`, used as the exact scale that turns the top 53 bits into `[0, 1)`.
const TWO_POW_53: u64 = 1 << 53;

/// FNV-1a 64-bit hash of the UTF-8 bytes of `name`.
///
/// This is the per-tensor seed. The oracle encodes the name as UTF-8
/// (`name.encode("utf-8")`); `str::as_bytes` is the same byte sequence.
pub fn fnv1a64(name: &str) -> u64 {
    let mut h = FNV1A64_OFFSET_BASIS;
    for byte in name.as_bytes() {
        h ^= u64::from(*byte);
        h = h.wrapping_mul(FNV1A64_PRIME);
    }
    h
}

/// SplitMix64 mixer: one counter value in, one 64-bit draw out.
pub fn splitmix64(x: u64) -> u64 {
    let x = x.wrapping_add(SPLITMIX64_GAMMA);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// `count` values uniform in `[-1, 1)`, reproducible from `name` alone.
///
/// The 64-bit draw is split into a 53-bit mantissa the same way the oracle does:
/// `(u >> 11)` is exactly representable as `f64`, and dividing by the exactly
/// representable `2^53` is the oracle's `* (2.0 ** -53)`. The final
/// `unit * 2.0 - 1.0` then follows the same IEEE-754 double operations, so every
/// output is bit-identical to Python.
pub fn h3_rand(name: &str, count: usize) -> Vec<f64> {
    let seed = fnv1a64(name);
    (0..count)
        .map(|i| {
            let u = splitmix64(seed.wrapping_add(i as u64));
            let unit = ((u >> 11) as f64) / (TWO_POW_53 as f64);
            unit * 2.0 - 1.0
        })
        .collect()
}

/// [`h3_rand`] stored as `f32` (the oracle's `numpy .astype(np.float32)`).
///
/// Rust's `f64 as f32` and NumPy's cast both round to nearest, ties to even, so
/// the two agree bit-for-bit; `tests/h3rand_bit_exact.rs` checks the `f32` bit
/// patterns directly rather than assuming it.
pub fn h3_rand_f32(name: &str, count: usize) -> Vec<f32> {
    h3_rand(name, count).into_iter().map(|v| v as f32).collect()
}

/// Reshape-free convenience: the oracle's `make_param` affine store, i.e.
/// `(h3_rand(name, count) * scale + offset).astype(np.float32)`, evaluated in
/// `f64` before the `f32` store exactly as the oracle does.
///
/// Kept here (not in `h3rand.py`, which has no such helper) because the oracle
/// uses this shape for every synthetic weight; it reuses [`h3_rand`] so the
/// stream stays the single source of truth.
pub fn make_param_f32(name: &str, count: usize, scale: f64, offset: f64) -> Vec<f32> {
    h3_rand(name, count)
        .into_iter()
        .map(|v| (v * scale + offset) as f32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv1a64_probe_seed_matches_oracle() {
        // Printed by scripts/mxh3/selfcheck.py:
        // PRNG fnv1a64("h3.probe") = 0xb72424bc6b1b9888
        assert_eq!(fnv1a64("h3.probe"), 0xB724_24BC_6B1B_9888);
    }

    #[test]
    fn splitmix64_is_its_own_inverse_shape() {
        // Structural sanity: the mixer must not be a constant or the identity.
        let a = splitmix64(0);
        let b = splitmix64(1);
        assert_ne!(a, b);
        assert_ne!(a, 0);
        assert_ne!(a, 1);
    }

    #[test]
    fn empty_stream_is_empty_for_any_name() {
        assert!(h3_rand("", 0).is_empty());
        assert!(h3_rand("empty.stream", 0).is_empty());
        assert!(h3_rand_f32("empty.stream", 0).is_empty());
    }

    #[test]
    fn values_stay_in_half_open_unit_interval() {
        for name in ["h3.probe", "sched.xt", "adaln_t_table"] {
            for v in h3_rand(name, 257) {
                assert!((-1.0..1.0).contains(&v), "{name}: {v} outside [-1, 1)");
            }
        }
    }
}
