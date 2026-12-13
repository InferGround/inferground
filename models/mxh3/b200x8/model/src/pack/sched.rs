//! Euler-ancestral (eta = 0) scheduler primitives.
//!
//! # What this is
//!
//! Slice P4.2-c1 of the H3 Phase 4 construction plan. Two functions from
//! `scheduling_minimax_h3_euler_ancestral.py`, ported from the vendored C++
//! reference `scripts/mxh3/upstream/cpp/minimax_h3_packing.cpp:606-650`, with
//! the Python host twin `scripts/mxh3/h3_ref_pack.py:510-515 (rf_v_to_x0)`,
//! `:518-525 (euler_eta0_step)` as the executable
//! cross-check. `l1.scheduler.euler_ancestral_eta0` pins the values for
//! `t in {0.02, 0.5, 0.97}` at `sigma_next = sigma_curr / 2`.
//!
//! # The dtype is the arithmetic
//!
//! The state stays f32 (`compute_dtype == f32`, `packing.cpp:626`, which attributes it to the upstream `scheduling:93-100`), and both
//! the `(1 - t)` sigma and the `sigma_next / sigma_curr` ratio are rounded to
//! f32 *before* they multiply the state. Evaluating either in f64 and casting
//! the product narrows differently; the port keeps the reference's rounding
//! points exactly.
//!
//! [`rf_v_to_x0`] is the rectified-flow conversion `x0 = xt + (1 - t) * v`.
//! [`euler_eta0_step`] is the eta = 0 update
//! `x_next = r * state + (1 - r) * denoised` with `r = sigma_next / sigma_curr`;
//! at `sigma_curr == 0` it is the identity on `state` (and requires
//! `sigma_next == 0`, matching the reference's `VT_CHECK`).

/// `x0 = xt + (1 - t) * v`, evaluated at the f32 state dtype.
///
/// Ported from `minimax_h3_packing.cpp:606-615`; twin `h3_ref_pack.py:510-515 (rf_v_to_x0)`.
///
/// `1.0 - timestep` is a f64 subtraction (the Python side computes
/// `np.float32(1.0 - timestep)`, i.e. the subtraction itself is a Python float
/// operation) and only its result is narrowed to f32.
pub fn rf_v_to_x0(xt: &[f32], v: &[f32], timestep: f64) -> Vec<f32> {
    assert!(
        xt.len() == v.len(),
        "minimax_h3 rf_v_to_x0: xt and v must match"
    );
    assert!(
        (0.0..=1.0).contains(&timestep),
        "minimax_h3 rf_v_to_x0: timestep must be in [0,1]"
    );
    let sigma = (1.0 - timestep) as f32;
    let mut out = vec![0.0f32; xt.len()];
    for i in 0..xt.len() {
        out[i] = xt[i] + sigma * v[i];
    }
    out
}

/// Euler-ancestral eta = 0 step:
/// `r * state + (1 - r) * denoised`, `r = sigma_next / sigma_curr` (f32).
///
/// Ported from `minimax_h3_packing.cpp:617-631`; twin `h3_ref_pack.py:518-525 (euler_eta0_step)`.
///
/// `sigma_curr == 0` returns a copy of `state` and requires `sigma_next == 0`
/// (the reference's `VT_CHECK`); the two sigmas must be finite and non-negative.
pub fn euler_eta0_step(
    state: &[f32],
    denoised: &[f32],
    sigma_curr: f64,
    sigma_next: f64,
) -> Vec<f32> {
    assert!(
        state.len() == denoised.len(),
        "minimax_h3 euler step: shapes must match"
    );
    assert!(
        sigma_curr >= 0.0 && sigma_next >= 0.0,
        "minimax_h3 euler step: sigmas must be >= 0"
    );
    if sigma_curr == 0.0 {
        assert!(
            sigma_next == 0.0,
            "minimax_h3 euler step: sigma_next must be 0 when sigma_curr is 0"
        );
        return state.to_vec();
    }
    let ratio = (sigma_next as f32) / (sigma_curr as f32);
    let mut out = vec![0.0f32; state.len()];
    for i in 0..state.len() {
        out[i] = ratio * state[i] + (1.0f32 - ratio) * denoised[i];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h3rand::h3_rand_f32;

    /// The pinned scheduler inputs: `n = 24`, streams `sched.xt` / `sched.v`.
    fn pinned_inputs() -> (Vec<f32>, Vec<f32>) {
        (h3_rand_f32("sched.xt", 24), h3_rand_f32("sched.v", 24))
    }

    /// `t = 0.5` is the easiest anchor: `sigma = 0.5`, so
    /// `x0 = xt + 0.5 * v` and `step = 0.5 * xt + 0.5 * x0`.
    #[test]
    fn half_timestep_matches_the_hand_computed_anchor() {
        let (xt, v) = pinned_inputs();
        let x0 = rf_v_to_x0(&xt, &v, 0.5);
        for i in 0..24 {
            let want = xt[i] + 0.5f32 * v[i];
            assert_eq!(x0[i], want);
        }
        let step = euler_eta0_step(&xt, &x0, 0.5, 0.25);
        for i in 0..24 {
            let want = 0.5f32 * xt[i] + 0.5f32 * x0[i];
            assert_eq!(step[i], want);
        }
    }

    /// The ratio is `sigma_next / sigma_curr`, not its inverse: with
    /// `sigma_next = sigma_curr / 2` the state keeps twice the weight of the
    /// denoised value.
    #[test]
    fn step_weights_are_ratio_and_one_minus_ratio() {
        let state = vec![1.0f32, -2.0, 4.0];
        let denoised = vec![3.0f32, 6.0, -8.0];
        let step = euler_eta0_step(&state, &denoised, 1.0, 0.5);
        // r = 0.5 -> 0.5*state + 0.5*denoised.
        for i in 0..3 {
            assert_eq!(step[i], 0.5f32 * state[i] + 0.5f32 * denoised[i]);
        }
        // r = 0.25 -> 0.25*state + 0.75*denoised.
        let quarter = euler_eta0_step(&state, &denoised, 1.0, 0.25);
        for i in 0..3 {
            assert_eq!(quarter[i], 0.25f32 * state[i] + 0.75f32 * denoised[i]);
        }
    }

    /// `sigma_curr == 0` is the identity on `state`, NOT
    /// `0 * state + 1 * denoised`.
    #[test]
    fn zero_sigma_current_is_the_state_identity() {
        let state = vec![0.25f32, -1.5];
        let denoised = vec![9.0f32, 9.0];
        let step = euler_eta0_step(&state, &denoised, 0.0, 0.0);
        assert_eq!(step, state);
        assert_ne!(step, denoised);
    }

    /// `(1 - t)` is computed in f64 and then narrowed, exactly as the Python
    /// twin's `np.float32(1.0 - timestep)` does.
    #[test]
    fn sigma_narrows_from_the_f64_difference() {
        let (xt, v) = pinned_inputs();
        let x0 = rf_v_to_x0(&xt, &v, 0.02);
        let sigma = (1.0f64 - 0.02) as f32;
        for i in 0..24 {
            assert_eq!(x0[i], xt[i] + sigma * v[i]);
        }
    }

    #[test]
    #[should_panic(expected = "shapes must match")]
    fn step_rejects_a_length_mismatch() {
        let _ = euler_eta0_step(&[0.0], &[0.0, 1.0], 1.0, 0.5);
    }

    #[test]
    #[should_panic(expected = "sigma_next must be 0 when sigma_curr is 0")]
    fn step_rejects_a_nonzero_next_sigma_at_zero() {
        let _ = euler_eta0_step(&[0.0], &[0.0], 0.0, 0.5);
    }

    #[test]
    #[should_panic(expected = "sigmas must be >= 0")]
    fn step_rejects_a_negative_sigma() {
        let _ = euler_eta0_step(&[0.0], &[0.0], -1.0, 0.0);
    }

    #[test]
    #[should_panic(expected = "timestep must be in [0,1]")]
    fn rf_rejects_an_out_of_range_timestep() {
        let _ = rf_v_to_x0(&[0.0], &[0.0], 1.01);
    }

    #[test]
    #[should_panic(expected = "xt and v must match")]
    fn rf_rejects_a_length_mismatch() {
        let _ = rf_v_to_x0(&[0.0], &[], 0.5);
    }
}
