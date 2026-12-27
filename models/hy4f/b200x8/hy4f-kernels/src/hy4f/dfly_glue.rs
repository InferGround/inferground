//! DFly2 draft glue kernels (`cuda/hy4f_dfly_glue.cu`) and their CPU references.
//!
//! Two kernels the speculative drafter needs and no existing kernel provides, both
//! elementwise or pure assembly:
//!
//! * [`gated_add_bf16`]: `out = e + gate * f` on BF16 rows with a per-channel BF16 gate (the
//!   slot-0 fusion of the draft block), each op in F32 rounded to BF16 as PyTorch computes
//!   `anchors + gate * fused`;
//! * [`index_rows`]: the sparse attention index rows of every draft row and draft layer: the
//!   first `hist` entries of the snapshot row of the target layer's top-k slots, then the
//!   `block` physical slots of the row's causal block, then -1 up to the row width.
//!
//! The references [`gated_add_bf16_reference`] and [`index_rows_reference`] define the
//! kernels' results bit for bit; the device check is an ignored GPU test (run on a lease).
use crate::error::{Error, Result};
use crate::host::{current_device_index, DeviceBuf, Stream};

/// Width of a target top-k snapshot row (the DSA's top-k).
pub const SNAPSHOT_WIDTH: usize = 2048;
/// Block slots per draft row the index assembly takes (`slots` rows are this wide).
pub const MAX_BLOCK: usize = 8;
/// Rows one launch takes, for either kernel.
pub const MAX_ROWS: usize = 8192;

/// One draft row's index metadata, as the kernel reads it (`int4`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IndexMeta {
    /// The snapshot row (the target head row of the request's last accepted token).
    pub src: i32,
    /// Leading snapshot entries the row keeps.
    pub hist: i32,
    /// Block slots after them (the row's causal block, itself included).
    pub block: i32,
    pub unused: i32,
}

/// BF16 bits to F32 (exact).
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// F32 to BF16 bits, round to nearest even; NaN becomes the canonical 0x7fff
/// (`__float2bfloat16_rn`).
pub fn f32_to_bf16(value: f32) -> u16 {
    if value.is_nan() {
        return 0x7fff;
    }
    let bits = value.to_bits();
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    (rounded >> 16) as u16
}

/// `out[r][c] = bf16(e[r][c] + bf16(gate[c] * f[r][c]))`, all values BF16 bits.
pub fn gated_add_bf16_reference(e: &[u16], gate: &[u16], f: &[u16], rows: usize, width: usize) -> Vec<u16> {
    assert!(e.len() == rows * width && f.len() == rows * width && gate.len() == width);
    (0..rows * width)
        .map(|i| {
            let product = f32_to_bf16(bf16_to_f32(gate[i % width]) * bf16_to_f32(f[i]));
            f32_to_bf16(bf16_to_f32(e[i]) + bf16_to_f32(product))
        })
        .collect()
}

/// Whether a row's metadata is inside the snapshot and the row width (the kernel writes a
/// row that is not as all -1).
pub fn meta_valid(meta: &IndexMeta, snapshot_rows: usize, width: usize) -> bool {
    meta.src >= 0
        && (meta.src as usize) < snapshot_rows
        && (0..=SNAPSHOT_WIDTH as i32).contains(&meta.hist)
        && (0..=MAX_BLOCK as i32).contains(&meta.block)
        && (meta.hist + meta.block) as usize <= width
}

/// The index rows `[layers][rows][width]`: row `r` of layer `l` is
/// `snapshot[l][meta[r].src][..hist] ++ slots[r][..block] ++ [-1; ..]`.
/// `snapshot` is `[layers][snapshot_rows][SNAPSHOT_WIDTH]`.
pub fn index_rows_reference(
    snapshot: &[i32],
    snapshot_rows: usize,
    layers: usize,
    meta: &[IndexMeta],
    slots: &[[i32; MAX_BLOCK]],
    width: usize,
) -> Vec<i32> {
    assert!(snapshot.len() == layers * snapshot_rows * SNAPSHOT_WIDTH && slots.len() == meta.len());
    let rows = meta.len();
    let mut out = vec![-1; layers * rows * width];
    for layer in 0..layers {
        for (row, m) in meta.iter().enumerate() {
            if !meta_valid(m, snapshot_rows, width) {
                continue;
            }
            let target = &mut out[(layer * rows + row) * width..][..width];
            let source = &snapshot[(layer * snapshot_rows + m.src as usize) * SNAPSHOT_WIDTH..][..SNAPSHOT_WIDTH];
            let hist = m.hist as usize;
            target[..hist].copy_from_slice(&source[..hist]);
            target[hist..hist + m.block as usize].copy_from_slice(&slots[row][..m.block as usize]);
        }
    }
    out
}

fn span(buffer: &DeviceBuf, bytes: usize) -> Result<(usize, usize)> {
    let start = buffer.ptr() as usize;
    if start == 0 || !start.is_multiple_of(16) || buffer.bytes() < bytes {
        return Err(Error("dfly-glue: buffer is null, unaligned or short"));
    }
    Ok((start, start + bytes))
}

fn apart(output: (usize, usize), inputs: &[(usize, usize)]) -> Result {
    if inputs.iter().any(|input| output.0 < input.1 && input.0 < output.1) {
        return Err(Error("dfly-glue: the output aliases an input"));
    }
    Ok(())
}

/// [`gated_add_bf16_reference`] on the device: `e`, `f`, `out` are `[rows, width]` BF16,
/// `gate` is `[width]` BF16; `out` may not overlap an input.
pub fn gated_add_bf16(
    stream: &Stream,
    e: &DeviceBuf,
    gate: &DeviceBuf,
    f: &DeviceBuf,
    out: &mut DeviceBuf,
    rows: usize,
    width: usize,
) -> Result {
    if rows == 0 {
        return Ok(());
    }
    if rows > MAX_ROWS || !(1..=65536).contains(&width) || !width.is_multiple_of(8) {
        return Err(Error("dfly-glue: gated add geometry refused"));
    }
    let bytes = rows * width * 2;
    let inputs = [span(e, bytes)?, span(gate, width * 2)?, span(f, bytes)?];
    apart(span(out, bytes)?, &inputs)?;
    let device = current_device_index();
    if stream.as_raw().is_null() || [e.device(), gate.device(), f.device(), out.device()] != [device; 4] {
        return Err(Error("dfly-glue: gated add owner mismatch"));
    }
    #[cfg(not(hy4f_no_cuda))]
    {
        crate::error::check(
            unsafe {
                hy4f_dfly_gated_add_bf16(stream.as_raw(), e.ptr(), gate.ptr(), f.ptr(), out.ptr_mut(), rows as u32, width as u32)
            },
            "dfly-glue gated add",
        )
    }
    #[cfg(hy4f_no_cuda)]
    Err(Error("dfly-glue: CUDA build required"))
}

/// [`index_rows_reference`] on the device: `snapshot` is `[layers][snapshot_rows][2048]` i32,
/// `meta` is `[rows]` [`IndexMeta`], `slots` is `[rows][MAX_BLOCK]` i32 and `out` is
/// `[layers][rows][width]` i32 (`width` a multiple of 4, at least `MAX_BLOCK`).
#[allow(clippy::too_many_arguments)]
pub fn index_rows(
    stream: &Stream,
    snapshot: &DeviceBuf,
    snapshot_rows: usize,
    layers: usize,
    meta: &DeviceBuf,
    slots: &DeviceBuf,
    out: &mut DeviceBuf,
    rows: usize,
    width: usize,
) -> Result {
    if rows == 0 {
        return Ok(());
    }
    if rows > MAX_ROWS
        || snapshot_rows == 0
        || snapshot_rows > MAX_ROWS
        || !(1..=64).contains(&layers)
        || !(MAX_BLOCK..=16384).contains(&width)
        || !width.is_multiple_of(4)
    {
        return Err(Error("dfly-glue: index row geometry refused"));
    }
    let inputs = [
        span(snapshot, layers * snapshot_rows * SNAPSHOT_WIDTH * 4)?,
        span(meta, rows * std::mem::size_of::<IndexMeta>())?,
        span(slots, rows * MAX_BLOCK * 4)?,
    ];
    apart(span(out, layers * rows * width * 4)?, &inputs)?;
    let device = current_device_index();
    if stream.as_raw().is_null() || [snapshot.device(), meta.device(), slots.device(), out.device()] != [device; 4] {
        return Err(Error("dfly-glue: index row owner mismatch"));
    }
    #[cfg(not(hy4f_no_cuda))]
    {
        crate::error::check(
            unsafe {
                hy4f_dfly_index_rows(
                    stream.as_raw(),
                    snapshot.ptr(),
                    snapshot_rows as u32,
                    layers as u32,
                    meta.ptr(),
                    slots.ptr(),
                    out.ptr_mut(),
                    rows as u32,
                    width as u32,
                )
            },
            "dfly-glue index rows",
        )
    }
    #[cfg(hy4f_no_cuda)]
    Err(Error("dfly-glue: CUDA build required"))
}

#[cfg(not(hy4f_no_cuda))]
extern "C" {
    fn hy4f_dfly_gated_add_bf16(
        stream: *mut core::ffi::c_void,
        e: *const core::ffi::c_void,
        gate: *const core::ffi::c_void,
        f: *const core::ffi::c_void,
        out: *mut core::ffi::c_void,
        rows: u32,
        width: u32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn hy4f_dfly_index_rows(
        stream: *mut core::ffi::c_void,
        snapshot: *const core::ffi::c_void,
        snapshot_rows: u32,
        layers: u32,
        meta: *const core::ffi::c_void,
        slots: *const core::ffi::c_void,
        out: *mut core::ffi::c_void,
        rows: u32,
        width: u32,
    ) -> i32;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic spread of finite BF16 values: both signs, many exponents, subnormals.
    fn values(count: usize, seed: u32) -> Vec<u16> {
        let mut state = seed.wrapping_mul(0x9e37_79b9) | 1;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let bits = (state >> 16) as u16;
                // Keep finite values only (exponent field below all ones).
                if bits & 0x7f80 == 0x7f80 { bits & 0xbfff } else { bits }
            })
            .collect()
    }

    #[test]
    fn bf16_rounding_is_round_to_nearest_even() {
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        // 1 + 2^-8 is halfway between 1 and 1 + 2^-7: ties to the even mantissa (1.0).
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f80_8000)), 0x3f80);
        // 1 + 3 * 2^-8 is halfway between 1 + 2^-7 and 1 + 2^-6: ties up to the even one.
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f81_8000)), 0x3f82);
        // Above the half rounds up, below it rounds down.
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f80_8001)), 0x3f81);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f80_7fff)), 0x3f80);
        // Rounding may carry into the exponent and up to infinity.
        assert_eq!(f32_to_bf16(f32::from_bits(0x3fff_ffff)), 0x4000);
        assert_eq!(f32_to_bf16(f32::MAX), 0x7f80);
        assert_eq!(f32_to_bf16(f32::NAN), 0x7fff);
        assert_eq!(f32_to_bf16(-0.0), 0x8000);
        for bits in 0..=u16::MAX {
            if bits & 0x7f80 != 0x7f80 {
                assert_eq!(f32_to_bf16(bf16_to_f32(bits)), bits, "{bits:#06x}");
            }
        }
    }

    #[test]
    fn gated_add_reference_rounds_the_product_before_the_add() {
        let bf = |x: f32| f32_to_bf16(x);
        // gate 1, f 1: e + 1.
        assert_eq!(gated_add_bf16_reference(&[bf(2.0)], &[bf(1.0)], &[bf(1.0)], 1, 1), vec![bf(3.0)]);
        // A zero gate leaves e as it is, whatever f is.
        let e = values(64, 1);
        let f = values(64, 2);
        assert_eq!(gated_add_bf16_reference(&e, &[0; 8], &f, 8, 8)
            .iter().zip(&e).filter(|(o, e)| o != e && !(bf16_to_f32(**o) == 0.0 && bf16_to_f32(**e) == 0.0)).count(), 0);
        // gate * f is rounded to BF16 before the add: (1 + 2^-7)^2 = 1 + 2^-6 + 2^-14 rounds to
        // 1 + 2^-6, and 2^-8 + that is a tie, which goes to the even 1 + 2^-6 (0x3f82). One
        // rounding of the exact 1 + 2^-6 + 2^-8 + 2^-14 would give 0x3f83 instead.
        assert_eq!(gated_add_bf16_reference(&[0x3b80], &[0x3f81], &[0x3f81], 1, 1), vec![0x3f82]);
        // The per-channel gate: channel c uses gate[c].
        let out = gated_add_bf16_reference(&[bf(1.0); 4], &[bf(0.0), bf(1.0), bf(2.0), bf(-1.0)], &[bf(4.0); 4], 1, 4);
        assert_eq!(out, vec![bf(1.0), bf(5.0), bf(9.0), bf(-3.0)]);
        // Each element is the two-rounding formula, computed independently in f64.
        let (rows, width) = (4, 64);
        let (e, g, f) = (values(rows * width, 3), values(width, 4), values(rows * width, 5));
        let out = gated_add_bf16_reference(&e, &g, &f, rows, width);
        for i in 0..rows * width {
            let product = (f64::from(bf16_to_f32(g[i % width])) * f64::from(bf16_to_f32(f[i]))) as f32;
            let sum = f64::from(bf16_to_f32(e[i])) + f64::from(bf16_to_f32(f32_to_bf16(product)));
            assert_eq!(out[i], f32_to_bf16(sum as f32), "element {i}");
        }
    }

    #[test]
    fn index_rows_put_the_history_prefix_then_the_causal_block_then_minus_one() {
        let (layers, snapshot_rows, width) = (2, 3, 2176);
        let snapshot: Vec<i32> = (0..layers * snapshot_rows * SNAPSHOT_WIDTH).map(|i| i as i32 * 7 + 1).collect();
        let mut slot_rows = vec![[0i32; MAX_BLOCK]; 4];
        for (row, slots) in slot_rows.iter_mut().enumerate() {
            for (j, slot) in slots.iter_mut().enumerate() {
                *slot = 1_000_000 + 10 * row as i32 + j as i32;
            }
        }
        let meta = [
            IndexMeta { src: 2, hist: 2048, block: 1, unused: 0 },
            IndexMeta { src: 0, hist: 5, block: 6, unused: 0 },
            IndexMeta { src: 1, hist: 0, block: 3, unused: 0 },
            // Out of the snapshot: the whole row is -1.
            IndexMeta { src: 3, hist: 4, block: 2, unused: 0 },
        ];
        let out = index_rows_reference(&snapshot, snapshot_rows, layers, &meta, &slot_rows, width);
        assert_eq!(out.len(), layers * meta.len() * width);
        for layer in 0..layers {
            let row = |r: usize| &out[(layer * meta.len() + r) * width..][..width];
            let snap = |s: usize, c: usize| snapshot[(layer * snapshot_rows + s) * SNAPSHOT_WIDTH + c];
            // Row 0: the full snapshot row 2, one block slot, then -1.
            assert!((0..2048).all(|c| row(0)[c] == snap(2, c)));
            assert_eq!(row(0)[2048], 1_000_000);
            assert!(row(0)[2049..].iter().all(|&v| v == -1));
            // Row 1: five history entries, six block slots packed right after them.
            assert_eq!(&row(1)[..5], &(0..5).map(|c| snap(0, c)).collect::<Vec<_>>()[..]);
            assert_eq!(&row(1)[5..11], &[1_000_010, 1_000_011, 1_000_012, 1_000_013, 1_000_014, 1_000_015]);
            assert!(row(1)[11..].iter().all(|&v| v == -1));
            // Row 2: no history (a draft right at position zero), the block only.
            assert_eq!(&row(2)[..3], &[1_000_020, 1_000_021, 1_000_022]);
            assert!(row(2)[3..].iter().all(|&v| v == -1));
            assert!(row(3).iter().all(|&v| v == -1));
        }
        // Metadata validity: the row width bounds history plus block.
        assert!(meta_valid(&IndexMeta { src: 0, hist: 2042, block: 6, unused: 0 }, 1, 2048));
        assert!(!meta_valid(&IndexMeta { src: 0, hist: 2043, block: 6, unused: 0 }, 1, 2048));
        assert!(!meta_valid(&IndexMeta { src: 0, hist: 2049, block: 0, unused: 0 }, 1, 4096));
        assert!(!meta_valid(&IndexMeta { src: 0, hist: 0, block: 9, unused: 0 }, 1, 2048));
        assert!(!meta_valid(&IndexMeta { src: -1, hist: 0, block: 1, unused: 0 }, 1, 2048));
        assert_eq!(std::mem::size_of::<IndexMeta>(), 16);
    }

    #[test]
    fn launches_refuse_bad_geometry_and_aliasing_before_any_device_call() {
        let stream = Stream::from_raw(std::ptr::null_mut());
        let at = |address: usize, bytes: usize| DeviceBuf::from_dev_ptr(address as *mut _, bytes);
        let message = |r: Result| format!("{:?}", r.unwrap_err());
        let (e, g, f) = (at(0x1000_0000, 2 * 6144 * 2), at(0x2000_0000, 6144 * 2), at(0x3000_0000, 2 * 6144 * 2));
        let mut out = at(0x4000_0000, 2 * 6144 * 2);
        assert!(message(gated_add_bf16(&stream, &e, &g, &f, &mut out, 2, 6143)).contains("geometry"));
        assert!(message(gated_add_bf16(&stream, &e, &g, &f, &mut out, 3, 6144)).contains("short"));
        let mut alias = at(0x3000_0000 + 16, 2 * 6144 * 2);
        assert!(message(gated_add_bf16(&stream, &e, &g, &f, &mut alias, 2, 6144)).contains("aliases"));
        assert!(message(gated_add_bf16(&stream, &e, &g, &f, &mut out, 2, 6144)).contains("owner"));
        let (snap, meta, slots) = (at(0x1000_0000, 5 * 4 * 2048 * 4), at(0x2000_0000, 24 * 16), at(0x3000_0000, 24 * 32));
        let mut rows = at(0x4000_0000, 5 * 24 * 2176 * 4);
        assert!(message(index_rows(&stream, &snap, 4, 5, &meta, &slots, &mut rows, 24, 2174)).contains("geometry"));
        assert!(message(index_rows(&stream, &snap, 5, 5, &meta, &slots, &mut rows, 24, 2176)).contains("short"));
        assert!(message(index_rows(&stream, &snap, 4, 5, &meta, &slots, &mut rows, 24, 2176)).contains("owner"));
    }

    /// The device kernels against their references, bit for bit (GPU only: run on a lease with
    /// `--ignored`).
    #[test]
    #[ignore]
    fn device_kernels_match_their_references_bit_for_bit() {
        if crate::is_stub_build() {
            return;
        }
        let stream = Stream::new_nonblocking().unwrap();
        let drain = |stream: &Stream| {
            let done = crate::host::Event::new_disable_timing().unwrap();
            done.record(stream).unwrap();
            done.sync().unwrap();
        };
        let upload = |bytes: &[u8]| {
            let mut buffer = DeviceBuf::alloc(bytes.len().max(16)).unwrap();
            buffer.write(0, bytes).unwrap();
            buffer
        };
        let u16s = |values: &[u16]| values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let i32s = |values: &[i32]| values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        // Gated add over 32 rows of 6,144 channels.
        let (rows, width) = (32, 6144);
        let (e, g, f) = (values(rows * width, 11), values(width, 12), values(rows * width, 13));
        let (de, dg, df) = (upload(&u16s(&e)), upload(&u16s(&g)), upload(&u16s(&f)));
        let mut dout = DeviceBuf::alloc(rows * width * 2).unwrap();
        gated_add_bf16(&stream, &de, &dg, &df, &mut dout, rows, width).unwrap();
        drain(&stream);
        let mut bytes = vec![0u8; rows * width * 2];
        dout.read(0, &mut bytes).unwrap();
        let device: Vec<u16> = bytes.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect();
        assert_eq!(device, gated_add_bf16_reference(&e, &g, &f, rows, width));
        // Index rows: five layers, 24 snapshot rows, 32 x 6 draft rows at both widths.
        let (layers, snapshot_rows) = (5, 24);
        let snapshot: Vec<i32> = (0..layers * snapshot_rows * SNAPSHOT_WIDTH).map(|i| (i as i32).wrapping_mul(31) - 5).collect();
        let draft_rows = 192;
        let meta: Vec<IndexMeta> = (0..draft_rows)
            .map(|r| IndexMeta {
                src: (r / 6 % snapshot_rows) as i32,
                hist: [0, 1, 700, 2042, 2048][r % 5],
                block: (r % 6 + 1) as i32,
                unused: 0,
            })
            .collect();
        let slots: Vec<[i32; MAX_BLOCK]> = (0..draft_rows).map(|r| std::array::from_fn(|j| (r * 100 + j) as i32)).collect();
        let meta_bytes: Vec<u8> = meta.iter().flat_map(|m| [m.src, m.hist, m.block, m.unused]).flat_map(i32::to_le_bytes).collect();
        let slot_bytes: Vec<u8> = slots.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        let (dsnap, dmeta, dslots) = (upload(&i32s(&snapshot)), upload(&meta_bytes), upload(&slot_bytes));
        for width in [2048, 2176] {
            let mut dout = DeviceBuf::alloc(layers * draft_rows * width * 4).unwrap();
            index_rows(&stream, &dsnap, snapshot_rows, layers, &dmeta, &dslots, &mut dout, draft_rows, width).unwrap();
            drain(&stream);
            let mut bytes = vec![0u8; layers * draft_rows * width * 4];
            dout.read(0, &mut bytes).unwrap();
            let device: Vec<i32> = bytes.as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b)).collect();
            assert_eq!(device, index_rows_reference(&snapshot, snapshot_rows, layers, &meta, &slots, width), "width {width}");
        }
    }
}
