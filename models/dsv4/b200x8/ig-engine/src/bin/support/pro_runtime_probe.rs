//! Raw native ABI and persistent-state qualification, never a performance path.
use ig_engine::*;
use ig_kernels::DeviceBuf;
use serde_json::json;
use std::{path::Path, sync::Arc};
type R<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn upload(b: &[u8]) -> R<DeviceBuf> {
    let mut out = DeviceBuf::alloc(b.len().max(4))?;
    if !b.is_empty() {
        out.write(0, b)?;
    }
    Ok(out)
}
fn read(b: &DeviceBuf, n: usize) -> R<Vec<u8>> {
    let mut bytes = vec![0; n];
    b.read(0, &mut bytes)?;
    Ok(bytes)
}
fn bf16(x: f32) -> [u8; 2] {
    let bits = x.to_bits();
    ((bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16).to_le_bytes()
}
fn equal(name: &str, actual: &[u8], expected: &[u8]) -> R<()> {
    if actual != expected {
        return Err(format!(
            "{name}: byte mismatch {:?}, lengths {}/{}",
            actual.iter().zip(expected).position(|(a, b)| a != b),
            actual.len(),
            expected.len()
        )
        .into());
    }
    Ok(())
}
pub fn collective(library: &Path, uid: &[u8], rank: ProRank, out: &Path) -> R<()> {
    let mut nccl = ProNccl::new(library, uid, rank, rank.rank() as i32, 16u64 << 30)?;
    let mut cases = Vec::new();
    let h = 7168;
    let mut shapes = Vec::new();
    for m in [1, 8, 64, 128] {
        shapes.push([m; 8]);
    }
    for m in [1, 8, 64, 128] {
        let mut s = [0; 8];
        s[0] = m;
        shapes.push(s);
    }
    shapes.push([0, 1, 8, 64, 128, 1, 0, 8]);
    for sizes in shapes {
        let p = ProCollectivePlan::new(sizes, rank, h, ProCollectiveDtype::Bf16)?;
        let n = sizes[rank.rank()];
        for (dtype, cols) in [
            (ProCollectiveDtype::Bf16, h),
            (ProCollectiveDtype::I32, 6),
            (ProCollectiveDtype::F32, 6),
        ] {
            let source = |r: usize, rows: usize| -> Vec<u8> {
                let mut b = Vec::new();
                for i in 0..rows * cols {
                    match dtype {
                        ProCollectiveDtype::Bf16 => {
                            b.extend_from_slice(&bf16((i % 13) as f32 / 16. + r as f32 * 2.))
                        }
                        ProCollectiveDtype::I32 => {
                            b.extend_from_slice(&((r * 48 + i % 48) as i32).to_le_bytes())
                        }
                        ProCollectiveDtype::F32 => {
                            b.extend_from_slice(&((i % 17 + r * 19) as f32 / 128.).to_le_bytes())
                        }
                    }
                }
                b
            };
            let expected = (0..8).flat_map(|r| source(r, sizes[r])).collect::<Vec<_>>();
            let send = upload(&source(rank.rank(), n))?;
            let mut recv = DeviceBuf::alloc(expected.len())?;
            nccl.all_gatherv(&send, &mut recv, sizes, cols, dtype)?;
            equal("native dispatch", &read(&recv, expected.len())?, &expected)?;
        }
        let input = (0..p.total * h)
            .flat_map(|i| ((i % 17 + rank.rank() * 19) as f32 / 128.).to_le_bytes())
            .collect::<Vec<_>>();
        let input = upload(&input)?;
        let mut output = DeviceBuf::alloc((n * h * 4).max(4))?;
        nccl.reduce_scatter_f32(&input, &mut output, sizes, h)?;
        let offset = p.offsets[rank.rank()];
        let expected = (offset * h..(offset + n) * h)
            .flat_map(|i| ((i % 17 * 8 + 19 * 28) as f32 / 128.).to_le_bytes())
            .collect::<Vec<_>>();
        equal(
            "native F32 combine",
            &read(&output, expected.len())?,
            &expected,
        )?;
        cases.push(json!({"sizes":sizes,"owned_rows":n,"dispatch_dtypes":["BF16","I32","F32"],"dispatch_exact":true,"combine_f32_exact":true}));
    }
    let mut rejected = 0;
    for (s, c) in [([0; 8], h), ([129; 8], h), ([1; 8], 0)] {
        if ProCollectivePlan::new(s, rank, c, ProCollectiveDtype::F32).is_ok() {
            return Err("native invalid collective plan accepted".into());
        }
        rejected += 1;
    }
    if ProNccl::new(library, &uid[..127], rank, rank.rank() as i32, 16u64 << 30).is_ok() {
        return Err("invalid native UID accepted".into());
    }
    rejected += 1;
    if ProNccl::new(
        library,
        uid,
        rank,
        ((rank.rank() + 1) % 8) as i32,
        16u64 << 30,
    )
    .is_ok()
    {
        return Err("cross-owner NCCL device accepted".into());
    }
    rejected += 1;
    let report = json!({"verdict":"P3_PRO_NATIVE_NCCL_ABI_QUALIFIED","rank":rank.rank(),"device":ig_kernels::get_device(),
        "nccl_version":nccl.version,"cases":cases,"dispatch_calls":nccl.dispatch_calls,"combine_calls":nccl.combine_calls,"rejections":rejected});
    std::fs::write(out, serde_json::to_vec(&report)?)?;
    Ok(())
}
#[allow(clippy::too_many_arguments)]
pub fn state(
    checkpoint: &Path,
    runtime: &Path,
    frequencies: &Path,
    rank: ProRank,
    max_context: usize,
    fixtures: &Path,
    out: &Path,
) -> R<()> {
    let source = Arc::new(ProCheckpoint::open(checkpoint)?);
    let device = rank.rank() as i32;
    let reserve = 16u64 << 30;
    let context = ProDeepGemmContext::new(runtime, rank, device, reserve)?;
    let rotary = Arc::new(ProRotaryCache::load(&source, frequencies, max_context)?);
    let mut residual = std::fs::read(fixtures.join("residual.bin"))?;
    if residual.len() != 128 * 28672 * 2 {
        return Err("state probe residual extent differs".into());
    }
    for b in residual.chunks_exact_mut(2) {
        let x = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)
            * 2f32.powi(rank.rank() as i32 - 3);
        b.copy_from_slice(&bf16(x));
    }
    let mut cases = Vec::new();
    let mut rejects = 0;
    for layer in [0, 2, 3, 4] {
        let mut attention = ProAttentionRuntime::load(
            Arc::clone(&source),
            &context,
            rank,
            layer,
            device,
            reserve,
            max_context,
            Arc::clone(&rotary),
        )?;
        for m in [1, 8, 64, 128] {
            for zero in [true, false] {
                attention.reset()?;
                let bytes = if zero {
                    vec![0; m * 28672 * 2]
                } else {
                    residual[..m * 28672 * 2].to_vec()
                };
                let input = ProBf16Activation::upload(&bytes, m, 28672, device, reserve)?;
                let reference = attention.prefix_reference(&context, &input)?;
                let actual = attention.run(&context, &input, 0)?;
                let actual = actual.read_bytes()?;
                let expected = reference.residual.read_bytes()?;
                if actual != expected {
                    std::fs::write(out.with_extension("actual.bin"), &actual)?;
                    std::fs::write(out.with_extension("reference.bin"), &expected)?;
                }
                equal(
                    &format!("persistent/prefix layer{layer} M{m} zero{zero}"),
                    &actual,
                    &expected,
                )?;
                if attention.run(&context, &input, m + 1).is_ok() {
                    return Err("noncontiguous attention append accepted".into());
                }
                rejects += 1;
                if m == 128 && !zero {
                    let one = ProBf16Activation::upload(
                        &residual[..28672 * 2],
                        1,
                        28672,
                        device,
                        reserve,
                    )?;
                    attention.run(&context, &one, 128)?;
                    if attention.next_position() != 129 {
                        return Err("decode append cursor differs".into());
                    }
                    attention.reset()?;
                    let repeated = attention.run(&context, &input, 0)?.read_bytes()?;
                    equal("reset removes all prior KV", &repeated, &expected)?;
                }
                cases.push(json!({"layer":layer,"m":m,"zero":zero,"same_m_prefix_byte_equal":true,"discontinuous_append_rejected":true}));
            }
        }
        attention.reset()?;
        let full = ProBf16Activation::upload(&residual, 128, 28672, device, reserve)?;
        for pos in (0..8192).step_by(128) {
            attention.run(&context, &full, pos)?;
        }
        let one = ProBf16Activation::upload(&residual[..28672 * 2], 1, 28672, device, reserve)?;
        attention.run(&context, &one, 8192)?;
        let ratio = source.config.compress_ratios[layer] as usize;
        if attention.next_position() != 8193 || attention.compressed_rows() != 8193 / ratio {
            return Err("long-context persistent state counters differ".into());
        }
    }
    let report = json!({"verdict":"P3_PRO_PERSISTENT_ATTENTION_PREFIX_AND_LONG_STATE_QUALIFIED","rank":rank.rank(),"device":device,
        "cases":cases,"long_context_cases":4,"decode_reset_cases":4,"interface_rejections":rejects,"max_position_exercised":8192});
    std::fs::write(out, serde_json::to_vec(&report)?)?;
    Ok(())
}
