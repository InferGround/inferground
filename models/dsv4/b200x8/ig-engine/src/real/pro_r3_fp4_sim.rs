//! R3 FP4 weights and activations, accuracy simulation (`IG_PRO_R3_FP4_SIM`, default off; "1"
//! means `wq_b,wo_a,wo_b`, or a comma list of `wq_b`, `wo_a`, `wo_b`, `wqkv`, `shared`;
//! `IG_PRO_R3_FP4_ACT_SIM=1` adds the prefill activation rewrite at the end of this file).
//!
//! At load, every selected FP8 block-128 projection is requantized exactly as a FP8 x MXFP4
//! deployment would store it (DeepGEMM `per_token_cast_to_fp4`: per row, per 32 columns along K,
//! UE8M0 scale = ceil(amax / 6), E2M1 codes with its rounding), and the FP4 values are written
//! back into the existing format: E4M3 codes with one UE8M0 scale per row and 128-column block,
//! the block's largest per-32 exponent minus 6. Every E2M1 value times a per-32 scale within 14
//! octaves of the block's largest is exactly an E4M3 value at that block scale, so the current
//! FP8 kernels compute with exactly the FP4 weights (activations stay per-128). The device
//! scale layouts already hold one scale per row (the checkpoint's 128x128 block scales are
//! broadcast per row), so changing them per row needs no kernel change.

use super::Result;

const GRID: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
// Exponent shifts (per-32 scale exponent minus block exponent) that stay exact.
const SHIFT_MIN: i32 = -14;
const SHIFT_MAX: i32 = 6;

/// Roles stored with one scale per 128x128 block (their consumers read block scales: the
/// MegaMoE shared requant, the fused WQKV loader); the other roles keep one scale per row.
const BLOCK_ROLES: [&str; 2] = ["wqkv", "shared"];

fn roles() -> &'static [String] {
    static ROLES: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    ROLES.get_or_init(|| match std::env::var("IG_PRO_R3_FP4_SIM").as_deref() {
        Ok("1") => vec!["wq_b".into(), "wo_a".into(), "wo_b".into()],
        Ok(list) if !list.is_empty() && list != "0" => list.split(',').map(|s| s.trim().to_string()).collect(),
        _ => Vec::new(),
    })
}

/// The simulation covers this attention role (`wq_b`, `wo_a` or `wo_b`).
pub(in crate::real) fn wants(role: &str) -> bool {
    roles().iter().any(|r| r == role)
}

/// `IG_PRO_R3_FP4_SIM_MAIN_ONLY=1`: leave the NextN (MTP draft) layer in FP8.
pub(in crate::real) fn covers_layer(layer: usize) -> bool {
    layer != crate::real::pro_native::PRO_NEXTN_LAYER
        || std::env::var("IG_PRO_R3_FP4_SIM_MAIN_ONLY").as_deref() != Ok("1")
}

/// The role of a checkpoint matrix name (`<prefix>attn.wq_b.weight` -> `wq_b`), main attention
/// projections only (not the indexer's).
pub(in crate::real) fn role_of(name: &str) -> Option<&'static str> {
    if name.starts_with("mtp.") && !covers_layer(crate::real::pro_native::PRO_NEXTN_LAYER) {
        return None;
    }
    if ["w1", "w2", "w3"].iter().any(|w| name.ends_with(&format!(".ffn.shared_experts.{w}.weight"))) {
        return Some("shared");
    }
    ["wq_b", "wo_a", "wo_b"].into_iter().find(|role| name.ends_with(&format!(".attn.{role}.weight")))
}

/// Simulate `role` on a host FP8 layout (`scale(row, block)` as in [`simulate`]), with the
/// block-uniform variant for the roles whose consumers read 128x128 block scales.
pub(in crate::real) fn simulate_role(
    role: &str, weight: &mut [u8], scales: &mut [u32], rows: usize, cols: usize,
    scale: impl Fn(usize, usize) -> usize,
) -> Result<SimStats> {
    if BLOCK_ROLES.contains(&role) {
        simulate_block(weight, scales, rows, cols, scale)
    } else {
        simulate(weight, scales, rows, cols, scale)
    }
}

fn e4m3(code: u8) -> f32 {
    let (sign, e, m) = (code >> 7, ((code >> 3) & 0xf) as i32, (code & 7) as f32);
    let magnitude = if e == 0 { m / 8.0 * 2f32.powi(-6) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
    if sign == 1 { -magnitude } else { magnitude }
}

struct Tables {
    decode: [f32; 256],
    // encode[grid index][shift - SHIFT_MIN]: E4M3 code (positive) of GRID[i] * 2^shift, or 0xff if inexact.
    encode: [[u8; (SHIFT_MAX - SHIFT_MIN + 1) as usize]; 8],
}

fn tables() -> &'static Tables {
    static T: std::sync::OnceLock<Tables> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut decode = [0f32; 256];
        for code in 0..256 {
            decode[code] = e4m3(code as u8);
        }
        let mut encode = [[0xffu8; (SHIFT_MAX - SHIFT_MIN + 1) as usize]; 8];
        for (i, &g) in GRID.iter().enumerate() {
            for shift in SHIFT_MIN..=SHIFT_MAX {
                let target = g * 2f32.powi(shift);
                if let Some(code) = (0u8..0x7f).find(|&c| decode[c as usize] == target) {
                    encode[i][(shift - SHIFT_MIN) as usize] = code;
                }
            }
        }
        Tables { decode, encode }
    })
}

/// DeepGEMM `ceil_to_ue8m0(max(amax, 1e-4) / 6)` as a biased exponent.
fn ue8m0_exponent(amax: f32) -> i32 {
    let bits = (amax.max(1e-4) / 6.0).to_bits();
    (((bits >> 23) & 0xff) as i32 + i32::from(bits & 0x7f_ffff != 0)).clamp(1, 254)
}

/// DeepGEMM `_quantize_to_fp4_e2m1` magnitude index for |x| (already scaled).
fn e2m1_index(ax: f32) -> usize {
    let mut code = 0;
    for (boundary, round_up) in [(0.25, false), (0.75, true), (1.25, false), (1.75, true), (2.5, false), (3.5, true), (5.0, false)] {
        if if round_up { ax >= boundary } else { ax > boundary } {
            code += 1;
        }
    }
    code
}

#[derive(Default, Debug, Clone, Copy)]
pub(in crate::real) struct SimStats {
    pub values: u64,
    pub inexact: u64,
    pub err2: f64,
    pub ref2: f64,
}

/// Requantize `weight` (`rows x cols` E4M3) in place; `scale(row, block)` is the index of the
/// u32 word holding the UE8M0 byte of (row, 128-column block) at byte `block % 4`.
pub(in crate::real) fn simulate(
    weight: &mut [u8], scales: &mut [u32], rows: usize, cols: usize, scale: impl Fn(usize, usize) -> usize,
) -> Result<SimStats> {
    if cols % 128 != 0 || weight.len() != rows * cols {
        return Err("R3 FP4 simulation needs 128-aligned rows".into());
    }
    let t = tables();
    let mut stats = SimStats::default();
    let mut values = [0f32; 128];
    for row in 0..rows {
        for block in 0..cols / 128 {
            let word = scale(row, block);
            let byte = (scales[word] >> (8 * (block % 4))) & 0xff;
            let s = 2f32.powi(byte as i32 - 127);
            let codes = &mut weight[row * cols + block * 128..row * cols + block * 128 + 128];
            for (v, &c) in values.iter_mut().zip(codes.iter()) {
                *v = t.decode[c as usize] * s;
            }
            let mut exps = [0i32; 4];
            for (chunk, e) in exps.iter_mut().enumerate() {
                let amax = values[chunk * 32..chunk * 32 + 32].iter().fold(0f32, |m, v| m.max(v.abs()));
                *e = ue8m0_exponent(amax);
            }
            let block_exp = (exps.iter().copied().max().unwrap() - 6).max(1);
            for chunk in 0..4 {
                let s32 = 2f32.powi(exps[chunk] - 127);
                let shift = exps[chunk] - block_exp;
                for i in chunk * 32..chunk * 32 + 32 {
                    let v = values[i];
                    let index = e2m1_index((v / s32).abs());
                    let q = GRID[index] * s32 * v.signum();
                    stats.values += 1;
                    stats.err2 += f64::from(q - v).powi(2);
                    stats.ref2 += f64::from(v).powi(2);
                    let code = if index == 0 {
                        0
                    } else if (SHIFT_MIN..=SHIFT_MAX).contains(&shift) {
                        t.encode[index][(shift - SHIFT_MIN) as usize]
                    } else {
                        0xff
                    };
                    codes[i] = if code == 0xff {
                        stats.inexact += 1;
                        0
                    } else if v < 0.0 && code != 0 {
                        code | 0x80
                    } else {
                        code
                    };
                }
            }
            let mask = !(0xffu32 << (8 * (block % 4)));
            scales[word] = (scales[word] & mask) | ((block_exp as u32) << (8 * (block % 4)));
        }
    }
    Ok(stats)
}

/// As [`simulate`], but every 128-row x 128-column block keeps ONE scale (the block's largest
/// per-32 exponent minus 6, written to all its rows). A value whose per-32 chunk is too far
/// below the block's largest to be an exact E4M3 code becomes 0 and counts as inexact.
pub(in crate::real) fn simulate_block(
    weight: &mut [u8], scales: &mut [u32], rows: usize, cols: usize, scale: impl Fn(usize, usize) -> usize,
) -> Result<SimStats> {
    if cols % 128 != 0 || rows % 128 != 0 || weight.len() != rows * cols {
        return Err("R3 FP4 block simulation needs 128-aligned rows and columns".into());
    }
    let t = tables();
    let mut stats = SimStats::default();
    let mut values = vec![0f32; 128 * 128];
    let mut exps = vec![0i32; 128 * 4];
    for row_block in 0..rows / 128 {
        for block in 0..cols / 128 {
            for r in 0..128 {
                let row = row_block * 128 + r;
                let byte = (scales[scale(row, block)] >> (8 * (block % 4))) & 0xff;
                let s = 2f32.powi(byte as i32 - 127);
                let codes = &weight[row * cols + block * 128..row * cols + block * 128 + 128];
                for (i, &c) in codes.iter().enumerate() {
                    values[r * 128 + i] = t.decode[c as usize] * s;
                }
                for chunk in 0..4 {
                    let amax = values[r * 128 + chunk * 32..r * 128 + chunk * 32 + 32].iter().fold(0f32, |m, v| m.max(v.abs()));
                    exps[r * 4 + chunk] = ue8m0_exponent(amax);
                }
            }
            let block_exp = (exps.iter().copied().max().unwrap() - 6).max(1);
            for r in 0..128 {
                let row = row_block * 128 + r;
                let codes = &mut weight[row * cols + block * 128..row * cols + block * 128 + 128];
                for chunk in 0..4 {
                    let e = exps[r * 4 + chunk];
                    let (s32, shift) = (2f32.powi(e - 127), e - block_exp);
                    for i in chunk * 32..chunk * 32 + 32 {
                        let v = values[r * 128 + i];
                        let index = e2m1_index((v / s32).abs());
                        let q = GRID[index] * s32 * v.signum();
                        stats.values += 1;
                        stats.ref2 += f64::from(v).powi(2);
                        let code = if index == 0 {
                            0
                        } else if (SHIFT_MIN..=SHIFT_MAX).contains(&shift) {
                            t.encode[index][(shift - SHIFT_MIN) as usize]
                        } else {
                            0xff
                        };
                        codes[i] = if code == 0xff {
                            stats.inexact += 1;
                            stats.err2 += f64::from(v).powi(2);
                            0
                        } else {
                            stats.err2 += f64::from(q - v).powi(2);
                            if v < 0.0 && code != 0 { code | 0x80 } else { code }
                        };
                    }
                }
                let word = scale(row, block);
                let mask = !(0xffu32 << (8 * (block % 4)));
                scales[word] = (scales[word] & mask) | ((block_exp as u32) << (8 * (block % 4)));
            }
        }
    }
    Ok(stats)
}

// ---- Activations (prefill FP4 x FP4 simulation) ----

thread_local! {
    static ACT_STEP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static ACT_CHECKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static ACT_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// `IG_PRO_R3_FP4_ACT_SIM=1`: in steps where every rank runs the M8192 full prefill, the FP8
/// activations feeding the dense GEMMs (WQKV_A, WQ_B, WO_B inputs and both inputs of the
/// separate shared expert) are rewritten to FP4-representable values right after their quant.
pub(in crate::real) fn act_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_PRO_R3_FP4_ACT_SIM").as_deref() == Ok("1"))
}

pub(in crate::real) fn set_act_step(all_full_prefill: bool) {
    ACT_STEP.with(|flag| flag.set(act_enabled() && all_full_prefill));
}

pub(in crate::real) fn act_active() -> bool {
    ACT_STEP.with(std::cell::Cell::get)
}

/// One-time device self-check: the kernel on random codes and scales equals [`simulate`].
fn check_device_kernel() -> Result<()> {
    use super::DeviceBuf;
    let (rows, cols) = (64usize, 512usize);
    let (code_bytes, scale_bytes) = ig_kernels::pro_r3_fp4_sim::bytes(rows, cols);
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut codes: Vec<u8> = (0..code_bytes).map(|_| {
        let c = (next() % 0x7f) as u8;
        if next() % 3 == 0 { c | 0x80 } else { c }
    }).collect();
    // Scale bytes 100..140; some rows tiny values (codes < 8) to exercise the subnormal range.
    for (i, c) in codes.iter_mut().enumerate() {
        if (i / 32) % 7 == 3 { *c &= 0x87; }
    }
    let mut scales: Vec<u32> = (0..scale_bytes / 4).map(|_| {
        (0..4).fold(0u32, |w, b| w | ((100 + (next() % 41) as u32) << (8 * b)))
    }).collect();
    let tma = rows.div_ceil(4) * 4;
    let mut device_codes = DeviceBuf::alloc(code_bytes)?;
    let mut device_scales = DeviceBuf::alloc(scale_bytes)?;
    device_codes.write(0, &codes)?;
    let scale_host: Vec<u8> = scales.iter().flat_map(|w| w.to_le_bytes()).collect();
    device_scales.write(0, &scale_host)?;
    unsafe {
        ig_kernels::pro_r3_fp4_sim::enqueue_rows(
            &mut device_codes, &mut device_scales, rows, cols, super::pro_megamoe_abi::pt_stream(),
        )?;
    }
    ig_kernels::sync_per_thread()?;
    simulate(&mut codes, &mut scales, rows, cols, |row, block| (block / 4) * tma + row)?;
    let (mut got_codes, mut got_scales) = (vec![0u8; code_bytes], vec![0u8; scale_bytes]);
    device_codes.read(0, &mut got_codes)?;
    device_scales.read(0, &mut got_scales)?;
    let want_scales: Vec<u8> = scales.iter().flat_map(|w| w.to_le_bytes()).collect();
    if got_codes != codes || got_scales != want_scales {
        let first = got_codes.iter().zip(&codes).position(|(a, b)| a != b);
        return Err(format!("R3 FP4 activation kernel differs from the host reference (first code {first:?})").into());
    }
    Ok(())
}

/// Enqueue the in-place FP4 rewrite of one quantized activation on the per-thread stream.
///
/// # Safety
/// The buffers stay resident until the per-thread stream has executed the launch.
pub(in crate::real) unsafe fn simulate_activation(
    codes: &mut super::DeviceBuf, scales: &mut super::DeviceBuf, rows: usize, cols: usize,
) -> Result<()> {
    if !ACT_CHECKED.with(std::cell::Cell::get) {
        check_device_kernel()?;
        ACT_CHECKED.with(|flag| flag.set(true));
        eprintln!("PRO_R3_FP4_ACT_SIM {{\"self_check\":\"ok\"}}");
    }
    ACT_CALLS.with(|n| n.set(n.get() + 1));
    unsafe {
        ig_kernels::pro_r3_fp4_sim::enqueue_rows(codes, scales, rows, cols, super::pro_megamoe_abi::pt_stream())?;
    }
    Ok(())
}

/// Activation rewrites enqueued by this worker (teardown report).
pub(in crate::real) fn report_activations() {
    let calls = ACT_CALLS.with(std::cell::Cell::get);
    if calls > 0 {
        eprintln!("PRO_R3_FP4_ACT_SIM {{\"rewrites\":{calls}}}");
    }
}

static TOTAL: std::sync::Mutex<(SimStats, usize)> = std::sync::Mutex::new((
    SimStats { values: 0, inexact: 0, err2: 0.0, ref2: 0.0 }, 0,
));

/// Adds one simulated matrix to the per-process totals.
pub(in crate::real) fn record(stats: SimStats) {
    let mut total = TOTAL.lock().unwrap();
    total.0.values += stats.values;
    total.0.inexact += stats.inexact;
    total.0.err2 += stats.err2;
    total.0.ref2 += stats.ref2;
    total.1 += 1;
}

/// One line per rank after load: matrices, values, inexact count and relative weight error.
pub(in crate::real) fn report() {
    let (total, matrices) = *TOTAL.lock().unwrap();
    if matrices > 0 {
        eprintln!(
            "PRO_R3_FP4_SIM {{\"roles\":{:?},\"nextn\":{},\"matrices\":{},\"values\":{},\"inexact\":{},\"rel_err\":{:.4}}}",
            roles(), covers_layer(crate::real::pro_native::PRO_NEXTN_LAYER), matrices, total.values, total.inexact, (total.err2 / total.ref2.max(1e-30)).sqrt()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp4_values_reencode_exactly_and_match_the_reference_rounding() {
        // One row, two blocks with mixed magnitudes; block scale byte 120 (2^-7).
        let cols = 256;
        let mut weight: Vec<u8> = (0..cols).map(|i| ((i * 37 + 11) % 0x7e) as u8 | if i % 3 == 0 { 0x80 } else { 0 }).collect();
        let original = weight.clone();
        let mut scales = vec![120u32 | (120 << 8)];
        let stats = simulate(&mut weight, &mut scales, 1, cols, |_, _| 0).unwrap();
        assert_eq!(stats.inexact, 0);
        let t = tables();
        for block in 0..2 {
            let s_old = 2f32.powi(120 - 127);
            let s_new = 2f32.powi(((scales[0] >> (8 * block)) & 0xff) as i32 - 127);
            for chunk in 0..4 {
                let range = block * 128 + chunk * 32..block * 128 + chunk * 32 + 32;
                let vals: Vec<f32> = original[range.clone()].iter().map(|&c| t.decode[c as usize] * s_old).collect();
                let s32 = 2f32.powi(ue8m0_exponent(vals.iter().fold(0f32, |m, v| m.max(v.abs()))) - 127);
                for (k, i) in range.enumerate() {
                    let expected = GRID[e2m1_index((vals[k] / s32).abs())] * s32 * vals[k].signum();
                    assert_eq!(t.decode[weight[i] as usize] * s_new, expected, "value {i}");
                }
            }
        }
    }

    #[test]
    fn block_variant_keeps_one_scale_per_block_and_exact_values() {
        let (rows, cols) = (128usize, 128usize);
        let mut weight: Vec<u8> = (0..rows * cols).map(|i| ((i * 29 + 5) % 0x70 + 8) as u8 | if i % 5 == 0 { 0x80 } else { 0 }).collect();
        let original = weight.clone();
        // Per-row scale words (one block per row here): all 121 as a 128x128 block scale would be.
        let mut scales = vec![121u32; rows];
        let stats = simulate_block(&mut weight, &mut scales, rows, cols, |row, _| row).unwrap();
        assert_eq!(stats.inexact, 0);
        assert!(scales.iter().all(|&w| w & 0xff == scales[0] & 0xff));
        let t = tables();
        let s_new = 2f32.powi((scales[0] & 0xff) as i32 - 127);
        for row in [0usize, 77, 127] {
            for chunk in 0..4 {
                let range = row * cols + chunk * 32..row * cols + chunk * 32 + 32;
                let vals: Vec<f32> = original[range.clone()].iter().map(|&c| t.decode[c as usize] * 2f32.powi(121 - 127)).collect();
                let s32 = 2f32.powi(ue8m0_exponent(vals.iter().fold(0f32, |m, v| m.max(v.abs()))) - 127);
                for (k, i) in range.enumerate() {
                    let expected = GRID[e2m1_index((vals[k] / s32).abs())] * s32 * vals[k].signum();
                    assert_eq!(t.decode[weight[i] as usize] * s_new, expected, "value {i}");
                }
            }
        }
    }

    #[test]
    fn roles_parse_from_names() {
        assert_eq!(role_of("layers.9.ffn.shared_experts.w2.weight"), Some("shared"));
        assert_eq!(role_of("layers.3.attn.wq_b.weight"), Some("wq_b"));
        assert_eq!(role_of("layers.3.attn.indexer.wq_b.weight"), None);
        assert_eq!(role_of("mtp.0.attn.wo_b.weight"), Some("wo_b"));
    }
}
