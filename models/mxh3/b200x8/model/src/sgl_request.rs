//! R1 S4a: per-request host computations of a MiniMax-H3 t2va request, bit for bit as SGLang 0.5.23
//! does them before the denoise loop. English-only code.

/// `minimax_h3_time_shift_sigmas` (time_request.py) without distilled steps:
///   base = torch.linspace(1.0, 0.0, steps + 1, float32, CPU)
///   shifted = s * base / (1 + (s - 1) * base)            (float32 tensor ops)
///   unique_consecutive, append 0.0 if the last value is > 0, then Python floats.
/// torch 2.14.1's CPU linspace (RangeFactoriesKernel.cpp) is `start + step * i` below the halfway
/// point and `end - step * (steps - i - 1)` above it, with step = (end - start) / (steps - 1) in float;
/// the build contracts both into FMA (pinned against the refpack's schedules).
pub fn time_shift_sigmas(num_steps: usize, shift: f64) -> Vec<f32> {
    let n = num_steps + 1;
    let step = (0.0f32 - 1.0f32) / (num_steps as f32);
    let half = n / 2;
    let base: Vec<f32> = (0..n)
        .map(|i| if i < half { step.mul_add(i as f32, 1.0) } else { (-step).mul_add((n - i - 1) as f32, 0.0) })
        .collect();
    let s = shift as f32;
    let sm1 = (shift - 1.0) as f32;
    let mut out: Vec<f32> = Vec::with_capacity(n + 1);
    for b in base {
        let v = (s * b) / (1.0f32 + sm1 * b);
        if out.last() != Some(&v) {
            out.push(v);
        }
    }
    if *out.last().unwrap() > 0.0 {
        out.push(0.0);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigmas_match_the_refpack() {
        // req2 lossless meta.json: sigmas_video (shift 12) / sigmas_audio (shift 3), 51 values each
        let v = time_shift_sigmas(50, 12.0);
        let a = time_shift_sigmas(50, 3.0);
        assert_eq!((v.len(), a.len()), (51, 51));
        assert_eq!((v[0], v[50], a[0], a[50]), (1.0, 0.0, 1.0, 0.0));
        assert_eq!([v[1].to_bits(), v[25].to_bits(), v[49].to_bits()], [0x3f7f90bb, 0x3f6c4ec5, 0x3e49714f]);
        assert_eq!([a[1].to_bits(), a[25].to_bits(), a[49].to_bits()], [0x3f7e4531, 0x3f400000, 0x3d6c4ec5]);
    }
}
