//! Command-line driver of the host FP8 conversion, for the gate 2 weight oracle
//! (an internal script), which compares its output with the
//! competitor's Python on the checkpoint's tensors.
//!
//! All files are raw little-endian arrays, row-major:
//!
//! ```text
//! hy4_fp8_convert cast    N K IN.bf16 OUT.e4m3 OUT.scale.f32 OUT.packed.u32
//! hy4_fp8_convert requant N K IN.e4m3 IN.scale.f32 OUT.e4m3 OUT.scale.f32 OUT.packed.u32
//! ```
//!
//! `cast` quantizes a BF16 weight (`per_block_cast_to_fp8`, UE8M0); `requant` takes a
//! checkpoint FP8 weight with F32 block scales through BF16 to UE8M0
//! (`requant_weight_ue8m0`). The packed file is the MN-major DeepGEMM scale layout in
//! memory order. Prints `HY4_FP8_CONVERT_OK` and the shapes on success.

use hy4_kernels::fp8::{
    pack_ue8m0_mn_major, per_block_cast_to_fp8_ue8m0_host, requant_fp8_ue8m0_via_bf16_host, scale_grid,
};
use std::path::Path;
use std::process::ExitCode;

fn read(path: &str, elem: usize, count: usize) -> Result<Vec<u8>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    if bytes.len() != elem * count {
        return Err(format!("{path}: {} bytes, expected {} ({count} x {elem})", bytes.len(), elem * count));
    }
    Ok(bytes)
}

fn u16s(bytes: &[u8]) -> Vec<u16> {
    bytes.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect()
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

fn write(path: &str, bytes: &[u8]) -> Result<(), String> {
    std::fs::write(Path::new(path), bytes).map_err(|e| format!("write {path}: {e}"))
}

fn dim(s: &str) -> Result<usize, String> {
    s.parse().map_err(|_| format!("{s}: not a dimension"))
}

fn run(args: &[String]) -> Result<String, String> {
    let usage = "usage: hy4_fp8_convert cast N K IN.bf16 OUT.e4m3 OUT.scale OUT.packed | \
                 requant N K IN.e4m3 IN.scale OUT.e4m3 OUT.scale OUT.packed";
    let (mode, rest) = args.split_first().ok_or(usage)?;
    let (n, k) = match rest {
        [n, k, ..] => (dim(n)?, dim(k)?),
        _ => return Err(usage.into()),
    };
    let (nb, kb) = scale_grid(n, k);
    let mut q = vec![0u8; n * k];
    let mut scale = vec![0f32; nb * kb];
    let outs = match (mode.as_str(), &rest[2..]) {
        ("cast", [input, oq, os, op]) => {
            let x = u16s(&read(input, 2, n * k)?);
            per_block_cast_to_fp8_ue8m0_host(&x, n, k, &mut q, &mut scale).map_err(|e| e.to_string())?;
            (oq, os, op)
        }
        ("requant", [iq, is, oq, os, op]) => {
            let q_in = read(iq, 1, n * k)?;
            let s_in = f32s(&read(is, 4, nb * kb)?);
            requant_fp8_ue8m0_via_bf16_host(&q_in, &s_in, n, k, &mut q, &mut scale).map_err(|e| e.to_string())?;
            (oq, os, op)
        }
        _ => return Err(usage.into()),
    };
    let packed = pack_ue8m0_mn_major(&scale, n, k).map_err(|e| e.to_string())?;
    write(outs.0, &q)?;
    write(outs.1, &scale.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
    write(outs.2, &packed.words.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
    Ok(format!(
        "HY4_FP8_CONVERT_OK mode={mode} n={n} k={k} grid={nb}x{kb} mn_aligned={} k_words={}",
        packed.mn_aligned, packed.k_words
    ))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(line) => {
            println!("{line}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("hy4_fp8_convert: {e}");
            ExitCode::FAILURE
        }
    }
}
