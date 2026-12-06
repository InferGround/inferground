//! MXFP4 attention projections (`IG_PRO_R3_FP4_WEIGHTS=1`, default off and not adopted: +5.8% on
//! the official benchmark, but next-line continuation of 4,000 lines of code lost 0.67 +- 0.16
//! points of edit similarity): the main layers' WQ_B, WO_B and fused WQ_A / WKV projections are
//! stored as MXFP4 (E2M1 codes two per byte, one UE8M0 scale per row and 32 columns),
//! requantized at load from the FP8 block-128 checkpoint with DeepGEMM's `per_token_cast_to_fp4`
//! rule. The M8192 full prefill quantizes their inputs to
//! MXFP4 as well and runs E2M1 x E2M1 (prefill is power capped; at M 8192 one GEMM measured -38%
//! time and energy for WQ_B and -49% for WO_B); every other path keeps FP8 activations and runs
//! E4M3 x E2M1 through the same pinned DeepGEMM C ABI entry. The NextN layer keeps FP8 weights:
//! with an FP4 draft layer the official benchmark took 4.1% more decode steps (MTP acceptance
//! about 4% lower) and lost 2.6% of its throughput.

use super::{native_layout::NativeFp8Layout, DeviceBuf, Result};
use ig_kernels::pro_r3_fp4_quant as quant;

pub(in crate::real) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_PRO_R3_FP4_WEIGHTS").as_deref() == Ok("1"))
}

/// A role list from the environment (comma separated `wq_b`, `wo_b`, `wqkv`); unset: every role.
fn listed(variable: &'static str, cell: &'static std::sync::OnceLock<Option<Vec<String>>>, role: &str) -> bool {
    cell.get_or_init(|| std::env::var(variable).ok().map(|v| v.split(',').map(|r| r.trim().to_owned()).collect()))
        .as_ref()
        .map_or(true, |roles| roles.iter().any(|r| r == role))
}

/// Measurement switch `IG_PRO_R3_FP4_WEIGHT_ROLES`: which of the three weights become MXFP4.
fn weight_role(role: &str) -> bool {
    static ROLES: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
    listed("IG_PRO_R3_FP4_WEIGHT_ROLES", &ROLES, role)
}

/// Measurement switch `IG_PRO_R3_FP4_ACT`: which MXFP4 weights also take MXFP4 activations in
/// the M8192 full prefill (`none`: FP8 activations everywhere, E4M3 x E2M1). The weight is
/// identified by its geometry.
pub(in crate::real) fn fp4_activation(n: usize, k: usize) -> bool {
    static ROLES: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
    let role = match (n, k) {
        (65536, 1536) => "wq_b",
        (7168, 16384) => "wo_b",
        _ => "wqkv",
    };
    listed("IG_PRO_R3_FP4_ACT", &ROLES, role)
}

/// A main-layer `attn.wq_b` / `attn.wo_b` checkpoint name (not the indexer's, not NextN).
pub(in crate::real) fn dense_role(name: &str) -> bool {
    enabled() && name.starts_with("layers.") && !name.contains(".indexer.")
        && ((name.ends_with(".attn.wq_b.weight") && weight_role("wq_b"))
            || (name.ends_with(".attn.wo_b.weight") && weight_role("wo_b")))
}

/// The fused WQ_A / WKV projection of a main layer.
pub(in crate::real) fn fused_role(layer: usize) -> bool {
    enabled() && layer < crate::real::pro_native::PRO_NEXTN_LAYER && weight_role("wqkv")
}

fn e4m3(code: u8) -> f32 {
    let (e, m) = (((code >> 3) & 0xf) as i32, (code & 7) as f32);
    let magnitude = if e == 0 { m / 8.0 * 2f32.powi(-6) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
    if code & 0x80 != 0 { -magnitude } else { magnitude }
}

/// MXFP4 form of a FP8 block-128 matrix: (codes `rows * cols / 2` bytes row-major, scales as
/// MN-major packed words `[cols / 128][tma_mn]`, byte `chunk % 4` of word `chunk / 4`).
///
/// Rows are independent, so the conversion runs on up to [`CONVERT_THREADS`] threads (the
/// 183 matrices of a rank are 14 G values: one thread added 58 s to every start).
pub(in crate::real) fn convert(layout: &NativeFp8Layout) -> Result<(Vec<u8>, Vec<u32>)> {
    let threads = std::thread::available_parallelism().map_or(1, usize::from).min(CONVERT_THREADS);
    convert_with(layout, threads)
}

const CONVERT_THREADS: usize = 12;

fn convert_with(layout: &NativeFp8Layout, threads: usize) -> Result<(Vec<u8>, Vec<u32>)> {
    let (rows, cols, tma) = (layout.rows, layout.cols, layout.tma_mn);
    if rows == 0 || cols % 128 != 0 || layout.gran_k != 128 || layout.weight.len() != rows * cols
        || layout.sf_packed.len() != tma * (cols / 128).div_ceil(4)
    {
        return Err("R3 FP4 conversion needs a FP8 block-128 layout".into());
    }
    let mut decode = [0f32; 256];
    for (code, value) in decode.iter_mut().enumerate() {
        *value = e4m3(code as u8);
    }
    let (weight, sf_packed, decode) = (&layout.weight[..], &layout.sf_packed[..], &decode);
    let mut codes = vec![0u8; rows * cols / 2];
    // One packed word per row and 128-column block, row-major here; MN-major below.
    let mut words = vec![0u32; rows * (cols / 128)];
    let rows_per = rows.div_ceil(threads.clamp(1, rows));
    let convert_rows = |first: usize, codes: &mut [u8], words: &mut [u32]| {
        let mut values = [0f32; 128];
        for (local, (code_row, word_row)) in codes.chunks_exact_mut(cols / 2).zip(words.chunks_exact_mut(cols / 128)).enumerate() {
            let row = first + local;
            for block in 0..cols / 128 {
                let byte = (sf_packed[(block / 4) * tma + row] >> (8 * (block % 4))) & 0xff;
                let s = 2f32.powi(byte as i32 - 127);
                let source = &weight[row * cols + block * 128..row * cols + block * 128 + 128];
                for (value, &code) in values.iter_mut().zip(source) {
                    *value = decode[code as usize] * s;
                }
                let mut word = 0u32;
                for chunk in 0..4 {
                    let part = &values[chunk * 32..chunk * 32 + 32];
                    let exponent = quant::ue8m0_exponent(part.iter().fold(0f32, |m, v| m.max(v.abs())));
                    word |= (exponent as u32) << (8 * chunk);
                    let out = &mut code_row[block * 64 + chunk * 16..block * 64 + chunk * 16 + 16];
                    for (byte, pair) in out.iter_mut().zip(part.chunks_exact(2)) {
                        *byte = quant::e2m1_code(pair[0], exponent) | (quant::e2m1_code(pair[1], exponent) << 4);
                    }
                }
                word_row[block] = word;
            }
        }
    };
    std::thread::scope(|scope| {
        let parts = codes.chunks_mut(rows_per * cols / 2).zip(words.chunks_mut(rows_per * (cols / 128)));
        for (index, (code_part, word_part)) in parts.enumerate() {
            let convert_rows = &convert_rows;
            scope.spawn(move || convert_rows(index * rows_per, code_part, word_part));
        }
    });
    let mut scales = vec![0u32; tma * (cols / 128)];
    for (row, word_row) in words.chunks_exact(cols / 128).enumerate() {
        for (block, &word) in word_row.iter().enumerate() {
            scales[block * tma + row] = word;
        }
    }
    Ok((codes, scales))
}

thread_local! {
    static QUANT_CHECKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// One-time device self-check of the activation quant against the host reference.
pub(in crate::real) fn check_quant_kernel() -> Result<()> {
    if QUANT_CHECKED.with(std::cell::Cell::get) {
        return Ok(());
    }
    let (rows, cols) = (12usize, 384usize);
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    // BF16 values over several magnitudes, exact ties and zeros included.
    let values: Vec<f32> = (0..rows * cols).map(|i| {
        let r = next();
        let base = match r % 9 { 0 => 0.0, 1 => 0.25, 2 => 0.75, 3 => 1.25, 4 => 2.5, 5 => 3.5, 6 => 5.0,
            _ => ((r >> 8) % 4096) as f32 / 512.0 };
        let scaled = base * 2f32.powi(((i / 32) % 11) as i32 - 6);
        let bf16 = f32::from_bits(scaled.to_bits() & 0xffff_0000);
        if (r >> 40) & 1 == 1 { -bf16 } else { bf16 }
    }).collect();
    let host: Vec<u8> = values.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
    let (code_bytes, scale_bytes) = quant::bytes(rows, cols);
    let mut input = DeviceBuf::alloc(host.len())?;
    input.write(0, &host)?;
    let mut codes = DeviceBuf::alloc(code_bytes)?;
    let mut scales = DeviceBuf::alloc(scale_bytes)?;
    unsafe { quant::enqueue(&input, &mut codes, &mut scales, rows, cols, super::pro_megamoe_abi::pt_stream())? };
    ig_kernels::sync_per_thread()?;
    let (mut got_codes, mut got_scales) = (vec![0u8; code_bytes], vec![0u8; scale_bytes]);
    codes.read(0, &mut got_codes)?;
    scales.read(0, &mut got_scales)?;
    let tma = rows.div_ceil(4) * 4;
    for row in 0..rows {
        let (want_codes, want_exponents) = quant::reference_row(&values[row * cols..(row + 1) * cols]);
        if got_codes[row * cols / 2..(row + 1) * cols / 2] != want_codes[..] {
            return Err(format!("R3 FP4 activation quant codes differ from the host reference (row {row})").into());
        }
        for (chunk, &exponent) in want_exponents.iter().enumerate() {
            if got_scales[((chunk / 4) * tma + row) * 4 + chunk % 4] != exponent {
                return Err(format!("R3 FP4 activation quant scale differs (row {row}, chunk {chunk})").into());
            }
        }
    }
    QUANT_CHECKED.with(|flag| flag.set(true));
    eprintln!("PRO_R3_FP4 {{\"quant_self_check\":\"ok\"}}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Any thread count gives the same bytes (row splits that do and do not divide the rows).
    #[test]
    fn conversion_is_the_same_on_any_thread_count() {
        let (rows, cols) = (37usize, 384usize);
        let tma = rows.div_ceil(4) * 4;
        let weight: Vec<u8> = (0..rows * cols).map(|i| ((i * 131 + 7 * (i / cols)) % 0x7e) as u8 | if i % 3 == 0 { 0x80 } else { 0 }).collect();
        let sf_packed: Vec<u32> = (0..tma).map(|i| 0x7c7a_7876u32.rotate_left((i % 4) as u32 * 8)).collect();
        let layout = NativeFp8Layout {
            name: "layers.0.attn.wo_b.weight".into(), rows, cols, gran_mn: 128, gran_k: 128, sf_k: cols / 128,
            tma_mn: tma, packed_sf_k: 1, weight, sf_packed,
        };
        let one = convert_with(&layout, 1).unwrap();
        assert!(one.0.iter().any(|&b| b != 0) && one.1.iter().any(|&w| w != 0));
        for threads in [2, 5, 12, 37, 64] {
            assert_eq!(convert_with(&layout, threads).unwrap(), one, "{threads} threads");
        }
        assert_eq!(convert(&layout).unwrap(), one);
    }

    /// The MXFP4 conversion decodes to the same values the accuracy simulation stored
    /// (`pro_r3_fp4_sim::simulate`). With the simulation GSM8K-1000 showed no measurable
    /// difference: FP4 weights, and FP4 weights plus FP4 prefill activations at 0.952 against
    /// 0.957 (McNemar p = 0.33).
    #[test]
    fn conversion_matches_the_validated_simulation() {
        let (rows, cols) = (8usize, 256usize);
        let tma = rows.div_ceil(4) * 4;
        let weight: Vec<u8> = (0..rows * cols).map(|i| ((i * 53 + 17) % 0x7e) as u8 | if i % 4 == 1 { 0x80 } else { 0 }).collect();
        let sf_packed: Vec<u32> = (0..tma * 1).map(|i| 0x7a79_7877u32.rotate_left((i % 4) as u32 * 8)).collect();
        let layout = NativeFp8Layout {
            name: "layers.0.attn.wq_b.weight".into(), rows, cols, gran_mn: 128, gran_k: 128, sf_k: cols / 128,
            tma_mn: tma, packed_sf_k: 1, weight: weight.clone(), sf_packed: sf_packed.clone(),
        };
        let (codes, scales) = convert(&layout).unwrap();
        let (mut sim_weight, mut sim_scales) = (weight, sf_packed);
        let stats = crate::real::pro_r3_fp4_sim::simulate(&mut sim_weight, &mut sim_scales, rows, cols, |row, block| (block / 4) * tma + row).unwrap();
        assert_eq!(stats.inexact, 0);
        let grid = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        for row in 0..rows {
            for col in 0..cols {
                let nibble = (codes[row * cols / 2 + col / 2] >> (4 * (col % 2))) & 0xf;
                let chunk = col / 32;
                let exponent = (scales[(chunk / 4) * tma + row] >> (8 * (chunk % 4))) & 0xff;
                let magnitude = grid[(nibble & 7) as usize] * 2f32.powi(exponent as i32 - 127);
                let fp4 = if nibble & 8 != 0 { -magnitude } else { magnitude };
                let block = col / 128;
                let sim_scale = 2f32.powi(((sim_scales[(block / 4) * tma + row] >> (8 * (block % 4))) & 0xff) as i32 - 127);
                assert_eq!(fp4, e4m3(sim_weight[row * cols + col]) * sim_scale, "row {row} col {col}");
            }
        }
    }
}
