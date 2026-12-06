//! Load-time lossless repack of a q8_0 weight matrix for the one head GEMM
//! (matmul_q8_0_preq8_kernel / ig_q8_0_matmul_preq8), plus the CPU twin of both
//! bodies and the audit that proves the repack is a bijection.
//!
//! Why the layout exists: a q8_0 block is 34 bytes (fp16 d then int8 qs[32]),
//! so no block payload is 4-byte aligned and the shipped body reads it through a
//! 4-byte window plus funnel shifts (mmq/vecdotq.cuh:18-24,
//! load_i8x4_i32_unaligned). Splitting the block into two planes removes the
//! 2-byte skew without touching a single decoded value: the qs plane is byte for
//! byte the qs payload of the same block, the scale plane is the same fp16 bits.
//! Every consumer of the layout is in this file:
//!
//!   source (shipped q8_0, rows x blocks x 34 B, row-major):
//!     block (r, b) at (r * blocks + b) * 34
//!       +0   fp16 d       (block scale, 2 B, little endian)
//!       +2   int8 qs[32]  (block payload)
//!
//!   repacked (two row-major planes):
//!     qs plane    rows x blocks*32 int8   block (r, b) at r*blocks*32 + b*32
//!     scale plane rows x blocks    fp16   block (r, b) at r*blocks    + b
//!
//! Both offset maps are injective, their union is exactly the source byte
//! multiset (34 bytes per block in, 32 + 2 bytes per block out, same bytes), and
//! read_block inverts the emit; audit() checks all three on the real tensor at
//! load. The row strides (blocks*32 = K bytes and blocks*2) are multiples of 16
//! for every K the entry accepts (K = blocks*32), so a row, and every 32-byte
//! block inside it, is 16-byte aligned inside a 256-byte-aligned allocation.
//!
//! The arithmetic is untouched: both bodies compute, per 32-weight block,
//! dot = sum_k qs[k]*xq[k] (integer, __dp4a in the kernel), then
//! p = d * xscale (one f32 rounding), term = fma(p, dot, 0) (one rounding) and
//! acc += term (one rounding), per lane over blocks lane, lane+32, ... in
//! ascending order, followed by the __shfl_down_sync tree of warp_sum_f32.
//! row_shipped_bits and row_repacked_bits are the CPU twins of the two kernels
//! at that exact arithmetic, and the test below requires bit equality on the
//! head shape.
#![allow(dead_code)] // the device path and the lease gate reference these; the
                     // declarations-only (IG_NO_CUDA) lane only runs the tests.

/// Size of one shipped q8_0 block: 2-byte fp16 scale + 32 int8 weights.
pub const BLOCK_BYTES: usize = 34;
/// Quantized elements per q8_0 block.
pub const BLOCK_ELEMS: usize = 32;
/// Head GEMM warp width: one warp per output row, one lane per 32-K block.
pub const LANES: usize = 32;

/// What the load-time audit proved, for the startup line and the CPU gate.
/// Every field is a count or a hash of the emitted planes, never a device read
/// (same shape as the DgTrtllmFp4Audit block that carries sf_bijection_errors,
/// spot_rows/spot_bytes and the *_fnv hashes, cuda/dg_trtllm_fp4.h:184-205).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RepackAudit {
    pub rows: usize,
    pub blocks: usize,
    pub source_bytes: usize,
    pub qs_bytes: usize,
    pub scale_bytes: usize,
    /// Blocks the inverse map was evaluated on (rows * blocks on success).
    pub blocks_checked: u64,
    /// Blocks whose 34 read-back bytes differ from the source block.
    pub block_errors: u64,
    /// 256-bin byte histograms that differ between source and the two planes.
    pub multiset_mismatch_bins: u32,
    /// Sum over the 256 bins of |source count - plane count|.
    pub multiset_errors: u64,
    pub qs_fnv: u64,
    pub sf_fnv: u64,
}

impl RepackAudit {
    /// True only when the planes are the source: byte multiset fresh and every
    /// block recovered through the published offset map.
    pub fn ok(&self) -> bool {
        self.block_errors == 0
            && self.multiset_mismatch_bins == 0
            && self.multiset_errors == 0
            && self.blocks_checked == (self.rows as u64) * (self.blocks as u64)
    }
}

/// The two planes plus the audit of the transformation that produced them.
pub struct Split {
    pub qs: Vec<i8>,
    pub scale: Vec<u16>,
    pub audit: RepackAudit,
}

/// FNV-1a over a byte slice (the plane identity in the startup line).
pub fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Bytes of the qs plane for a rows x blocks matrix.
pub fn qs_len(rows: usize, blocks: usize) -> usize {
    rows * blocks * BLOCK_ELEMS
}

/// Bytes of the scale plane for a rows x blocks matrix.
pub fn scale_len(rows: usize, blocks: usize) -> usize {
    rows * blocks * 2
}

/// Bytes of the shipped q8_0 layout for a rows x blocks matrix.
pub fn source_len(rows: usize, blocks: usize) -> usize {
    rows * blocks * BLOCK_BYTES
}

/// Split one shipped q8_0 matrix into the two planes and audit the result.
///
/// Returns None when src is not exactly rows * blocks * 34 bytes, i.e. when the
/// caller's shape does not describe the tensor it handed in; the caller keeps
/// the shipped layout in that case.
pub fn repack(src: &[u8], rows: usize, blocks: usize) -> Option<Split> {
    if rows == 0 || blocks == 0 || src.len() != source_len(rows, blocks) {
        return None;
    }
    let mut qs = vec![0i8; qs_len(rows, blocks)];
    let mut scale = vec![0u16; rows * blocks];
    for r in 0..rows {
        let src_row = &src[r * blocks * BLOCK_BYTES..(r + 1) * blocks * BLOCK_BYTES];
        let qs_row = &mut qs[r * blocks * BLOCK_ELEMS..(r + 1) * blocks * BLOCK_ELEMS];
        let sf_row = &mut scale[r * blocks..(r + 1) * blocks];
        for b in 0..blocks {
            let blk = &src_row[b * BLOCK_BYTES..(b + 1) * BLOCK_BYTES];
            sf_row[b] = u16::from_le_bytes([blk[0], blk[1]]);
            for k in 0..BLOCK_ELEMS {
                qs_row[b * BLOCK_ELEMS + k] = blk[2 + k] as i8;
            }
        }
    }
    let audit = audit(src, &qs, &scale, rows, blocks);
    Some(Split { qs, scale, audit })
}

/// Inverse of the emit: the 34 source bytes of block (row, block), decoded from
/// the two planes through the published offset maps. This is the function the
/// audit evaluates on every block; the device reader agrees with it by
/// construction (cuda/q8_preq8_repack.cuh uses the same two offsets).
pub fn read_block(
    qs: &[i8],
    scale: &[u16],
    row: usize,
    block: usize,
    blocks: usize,
    out: &mut [u8; BLOCK_BYTES],
) {
    let bits = scale[row * blocks + block];
    out[0..2].copy_from_slice(&bits.to_le_bytes());
    let base = row * blocks * BLOCK_ELEMS + block * BLOCK_ELEMS;
    for k in 0..BLOCK_ELEMS {
        out[2 + k] = qs[base + k] as u8;
    }
}

/// Prove the emit is lossless: byte-multiset equality, per-block (d, qs) round
/// trip through read_block, and the plane hashes.
pub fn audit(src: &[u8], qs: &[i8], scale: &[u16], rows: usize, blocks: usize) -> RepackAudit {
    let mut a = RepackAudit {
        rows,
        blocks,
        source_bytes: src.len(),
        qs_bytes: qs.len(),
        scale_bytes: scale.len() * 2,
        ..RepackAudit::default()
    };
    // 1. byte multiset: the split moves bytes, it never changes them.
    let mut hs = [0u64; 256];
    let mut hp = [0u64; 256];
    for &b in src {
        hs[b as usize] += 1;
    }
    for &b in qs {
        hp[b as u8 as usize] += 1;
    }
    for &s in scale {
        for b in s.to_le_bytes() {
            hp[b as usize] += 1;
        }
    }
    for i in 0..256 {
        if hs[i] != hp[i] {
            a.multiset_mismatch_bins += 1;
            a.multiset_errors += hs[i].abs_diff(hp[i]);
        }
    }
    // 2. per-block (d, qs) bijection: every source block must come back.
    if qs.len() == qs_len(rows, blocks) && scale.len() == rows * blocks {
        let mut got = [0u8; BLOCK_BYTES];
        for r in 0..rows {
            for b in 0..blocks {
                read_block(qs, scale, r, b, blocks, &mut got);
                let off = (r * blocks + b) * BLOCK_BYTES;
                if got != src[off..off + BLOCK_BYTES] {
                    a.block_errors += 1;
                }
                a.blocks_checked += 1;
            }
        }
    }
    a.qs_fnv = fnv1a(as_bytes_i8(qs));
    a.sf_fnv = fnv1a(as_bytes_u16(scale));
    a
}

/// Byte view of a qs plane (the upload path hands exactly these bytes to the
/// device; no conversion, no copy through a different element type).
pub fn qs_as_bytes(v: &[i8]) -> &[u8] {
    as_bytes_i8(v)
}

/// Byte view of a scale plane (little-endian fp16 pairs, as read_block writes
/// them).
pub fn scale_as_bytes(v: &[u16]) -> &[u8] {
    as_bytes_u16(v)
}

fn as_bytes_i8(v: &[i8]) -> &[u8] {
    // SAFETY: i8 and u8 are the same size and alignment; the slice is only read.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len()) }
}

fn as_bytes_u16(v: &[u16]) -> &[u8] {
    // SAFETY: u16 is 2 bytes with no padding; the slice is only read. The hash
    // is host-endianness dependent, and so is the emit it is compared against
    // (read_block writes the same little-endian pair).
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) }
}

/// IEEE fp16 -> f32, exact for every bit pattern (__half2float).
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let man = (bits & 0x3ff) as u32;
    if exp == 0 {
        // subnormal (or zero): man * 2^-24, exact in f32
        let v = (man as f32) * (1.0 / 16_777_216.0);
        return if sign == 1 { -v } else { v };
    }
    if exp == 0x1f {
        let v = f32::from_bits(0x7f80_0000 | (man << 13));
        return if sign == 1 { -v } else { v };
    }
    f32::from_bits((sign << 31) | ((exp + 112) << 23) | (man << 13))
}

/// __dp4a(a, b, 0): four signed byte products per word, summed in i32 (exact
/// here: |dot| <= 32*127*127 < 2^31).
pub fn dp4a32(qs: &[i8], xq: &[i8]) -> i32 {
    let mut acc = 0i32;
    for k in 0..BLOCK_ELEMS {
        acc += (qs[k] as i32) * (xq[k] as i32);
    }
    acc
}

/// One block's contribution to the accumulator, both bodies:
/// p = __fmul_rn(half2float(d), xs); term = __fmaf_rn(p, dot, 0).
pub fn block_term(d_bits: u16, qs: &[i8], xq: &[i8], xs: f32) -> f32 {
    let p = f16_bits_to_f32(d_bits) * xs;
    p.mul_add(dp4a32(qs, xq) as f32, 0.0)
}

/// warp_sum_f32 (__shfl_down_sync) applied to 32 lane values; returns lane 0's
/// result. Out-of-range shuffles return the lane's own value, which is what the
/// hardware does for __shfl_down_sync and what the tail lanes need.
pub fn warp_sum_tree(v: &[f32; LANES]) -> f32 {
    let mut cur = *v;
    let mut off = LANES / 2;
    while off > 0 {
        let mut next = cur;
        for l in 0..LANES {
            if l + off < LANES {
                next[l] = cur[l] + cur[l + off];
            }
        }
        cur = next;
        off /= 2;
    }
    cur[0]
}

/// CPU twin of the SHIPPED body (matmul_q8_0_preq8_kernel<TOK,true,false>): one
/// row's TOK outputs, reading the 34-byte layout. w_row is that row's
/// blocks * 34 bytes; xq is [TOK][blocks*32]; xscale is [TOK][blocks].
pub fn row_shipped_bits(
    w_row: &[u8],
    blocks: usize,
    xq: &[i8],
    xscale: &[f32],
    tok: usize,
) -> Vec<f32> {
    let mut acc = vec![0f32; tok];
    let mut lane = [0f32; LANES];
    for (t, out) in acc.iter_mut().enumerate() {
        for (l, slot) in lane.iter_mut().enumerate() {
            let mut a = 0f32;
            let mut b = l;
            while b < blocks {
                let blk = &w_row[b * BLOCK_BYTES..(b + 1) * BLOCK_BYTES];
                let d = u16::from_le_bytes([blk[0], blk[1]]);
                let mut qs = [0i8; BLOCK_ELEMS];
                for k in 0..BLOCK_ELEMS {
                    qs[k] = blk[2 + k] as i8;
                }
                let xs = xscale[t * blocks + b];
                let x = &xq[t * blocks * BLOCK_ELEMS + b * BLOCK_ELEMS..];
                a += block_term(d, &qs, x, xs);
                b += LANES;
            }
            *slot = a;
        }
        *out = warp_sum_tree(&lane);
    }
    acc
}

/// CPU twin of the REPACKED body: same arithmetic, same lane -> block order,
/// same warp_sum_f32 tree; only the byte source changes (the two planes).
pub fn row_repacked_bits(
    qs_row: &[i8],
    scale_row: &[u16],
    blocks: usize,
    xq: &[i8],
    xscale: &[f32],
    tok: usize,
) -> Vec<f32> {
    let mut acc = vec![0f32; tok];
    let mut lane = [0f32; LANES];
    for (t, out) in acc.iter_mut().enumerate() {
        for (l, slot) in lane.iter_mut().enumerate() {
            let mut a = 0f32;
            let mut b = l;
            while b < blocks {
                let qs = &qs_row[b * BLOCK_ELEMS..(b + 1) * BLOCK_ELEMS];
                let mut q8 = [0i8; BLOCK_ELEMS];
                q8.copy_from_slice(qs);
                let xs = xscale[t * blocks + b];
                let x = &xq[t * blocks * BLOCK_ELEMS + b * BLOCK_ELEMS..];
                a += block_term(scale_row[b], &q8, x, xs);
                b += LANES;
            }
            *slot = a;
        }
        *out = warp_sum_tree(&lane);
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic LCG so the gate is reproducible without a rand dependency.
    struct Rng(u64);

    impl Rng {
        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn i8(&mut self) -> i8 {
            (self.next_u32() & 0xff) as u8 as i8
        }
        /// A finite normal fp16: exponent 1..=20, arbitrary mantissa and sign.
        fn f16_bits(&mut self) -> u16 {
            let exp = 1 + (self.next_u32() % 20) as u16;
            let man = (self.next_u32() & 0x3ff) as u16;
            let sign = ((self.next_u32() >> 7) & 1) as u16;
            (sign << 15) | (exp << 10) | man
        }
        fn f32_small(&mut self) -> f32 {
            let v = (self.next_u32() % 1000) as f32 / 100_000.0;
            v + 0.001
        }
    }

    fn q8_0_tensor(rows: usize, blocks: usize, rng: &mut Rng) -> Vec<u8> {
        let mut src = vec![0u8; source_len(rows, blocks)];
        for r in 0..rows {
            for b in 0..blocks {
                let off = (r * blocks + b) * BLOCK_BYTES;
                let bits = rng.f16_bits();
                src[off..off + 2].copy_from_slice(&bits.to_le_bytes());
                for k in 0..BLOCK_ELEMS {
                    src[off + 2 + k] = rng.i8() as u8;
                }
            }
        }
        src
    }

    fn tok_lane(tok: usize, blocks: usize, rng: &mut Rng) -> (Vec<i8>, Vec<f32>) {
        let mut xq = vec![0i8; tok * blocks * BLOCK_ELEMS];
        for v in xq.iter_mut() {
            *v = rng.i8();
        }
        let mut xs = vec![0f32; tok * blocks];
        for v in xs.iter_mut() {
            *v = rng.f32_small();
        }
        (xq, xs)
    }

    #[test]
    fn repack_is_lossless_and_the_offset_maps_are_bijections() {
        for (rows, blocks) in [(8usize, 128usize), (13, 133), (1, 1), (3, 32)] {
            let mut rng = Rng(0x1234_5678_9abc_def0 ^ ((rows * 1000 + blocks) as u64));
            let src = q8_0_tensor(rows, blocks, &mut rng);
            let split = repack(&src, rows, blocks).expect("shape accepted");
            assert_eq!(split.qs.len(), qs_len(rows, blocks), "qs plane {rows}x{blocks}");
            assert_eq!(split.scale.len(), rows * blocks, "scale plane {rows}x{blocks}");
            assert_eq!(
                split.qs.len() + split.scale.len() * 2,
                src.len(),
                "the two planes are the source bytes ({rows}x{blocks})"
            );
            let a = split.audit;
            assert_eq!(a.block_errors, 0, "per-block (d, qs) bijection {rows}x{blocks}");
            assert_eq!(a.multiset_mismatch_bins, 0, "byte multiset {rows}x{blocks}");
            assert_eq!(a.multiset_errors, 0);
            assert_eq!(a.blocks_checked, (rows * blocks) as u64);
            assert!(a.ok(), "audit ok {rows}x{blocks}: {a:?}");
            // The inverse map is published, so the audit must not depend on the
            // emit order: re-read every block in reverse.
            let mut got = [0u8; BLOCK_BYTES];
            for r in (0..rows).rev() {
                for b in (0..blocks).rev() {
                    read_block(&split.qs, &split.scale, r, b, blocks, &mut got);
                    let off = (r * blocks + b) * BLOCK_BYTES;
                    assert_eq!(got[..], src[off..off + BLOCK_BYTES], "block ({r},{b})");
                }
            }
        }
    }

    #[test]
    fn audit_rejects_a_corrupted_scale_plane() {
        let (rows, blocks) = (8usize, 128usize);
        let mut rng = Rng(7);
        let src = q8_0_tensor(rows, blocks, &mut rng);
        let mut split = repack(&src, rows, blocks).expect("shape accepted");
        // Swapping two scales keeps the byte multiset fresh (it is a byte
        // permutation) and breaks exactly the per-block (d, qs) bijection, so
        // the round-trip check is the one that catches a mis-paired scale.
        split.scale.swap(0, 1);
        let aud = audit(&src, &split.qs, &split.scale, rows, blocks);
        assert_eq!(aud.multiset_mismatch_bins, 0, "a swap preserves the multiset");
        assert_eq!(aud.block_errors, 2, "both swapped blocks must be reported");
        assert!(!aud.ok());
        // A changed qs byte breaks the multiset and the round trip. Start from
        // a clean emit: the swapped scales above would add two more blocks.
        let clean = repack(&src, rows, blocks).expect("shape accepted");
        let mut qs = clean.qs.clone();
        let at = 5 * BLOCK_ELEMS + 3;
        qs[at] = qs[at].wrapping_add(1);
        let aud = audit(&src, &qs, &clean.scale, rows, blocks);
        assert!(aud.multiset_mismatch_bins > 0, "a changed byte shifts the multiset");
        assert_eq!(aud.block_errors, 1);
        assert!(!aud.ok());
    }

    #[test]
    fn repack_refuses_a_size_mismatch() {
        assert!(repack(&[0u8; 33], 1, 1).is_none());
        assert!(repack(&[], 0, 1).is_none());
        assert!(repack(&[0u8; 34], 1, 1).is_some());
    }

    /// The gate the task names: the repacked body must be EXACTLY equal (f32
    /// bits) to the shipped body on the same input, at the head shape
    /// (TOK = 8, blocks = 128) and at a partial block count.
    #[test]
    fn repacked_body_is_bit_identical_to_the_shipped_body() {
        let mut rng = Rng(0xfeed_beef);
        for (rows, blocks, tok) in [
            (8usize, 128usize, 8usize), // head block: one CTA, full block count
            (13, 133, 8),               // partial warp row + partial stage
            (8, 128, 3),                // lowest armed row count
            (5, 128, 6),
        ] {
            let src = q8_0_tensor(rows, blocks, &mut rng);
            let split = repack(&src, rows, blocks).expect("shape accepted");
            assert!(split.audit.ok(), "repack audit before the arithmetic gate");
            let (xq, xs) = tok_lane(tok, blocks, &mut rng);
            for r in 0..rows {
                let w_row = &src[r * blocks * BLOCK_BYTES..(r + 1) * blocks * BLOCK_BYTES];
                let want = row_shipped_bits(w_row, blocks, &xq, &xs, tok);
                let got = row_repacked_bits(
                    &split.qs[r * blocks * BLOCK_ELEMS..(r + 1) * blocks * BLOCK_ELEMS],
                    &split.scale[r * blocks..(r + 1) * blocks],
                    blocks,
                    &xq,
                    &xs,
                    tok,
                );
                for t in 0..tok {
                    assert_eq!(
                        want[t].to_bits(),
                        got[t].to_bits(),
                        "row {r} token {t} blocks {blocks}: shipped {} repacked {}",
                        want[t],
                        got[t]
                    );
                }
            }
        }
    }

    /// The block term is the shipped expression, so a scale mis-pairing shows up
    /// as a different f32 even when both are finite (guards against a gate that
    /// would pass with the scale applied to the wrong block).
    #[test]
    fn block_term_uses_this_block_scale() {
        let qs = [1i8; BLOCK_ELEMS];
        let xq = [1i8; BLOCK_ELEMS];
        let a = block_term(0x3800, &qs, &xq, 1.0); // 0.5
        let b = block_term(0x3c00, &qs, &xq, 1.0); // 1.0
        assert_eq!(a.to_bits(), (0.5f32 * 32.0 * 1.0).to_bits());
        assert_eq!(b.to_bits(), (1.0f32 * 32.0 * 1.0).to_bits());
        assert_ne!(a.to_bits(), b.to_bits());
    }

    /// Full head shape audit: 129280 x 128 blocks = 562.63 MB of q8_0 weights,
    /// the exact tensor the switch repacks at load. Not part of the default
    /// gate (562 MB + 562 MB); run explicitly for the lease record:
    ///
    ///   IG_NO_CUDA=1 cargo test -p ig-kernels --release --lib head_shape --
    ///     --ignored --nocapture
    #[test]
    #[ignore = "562 MB audit; run explicitly for the head-shape record"]
    fn head_shape_repack_audit() {
        let (rows, blocks) = (129_280usize, 128usize);
        let mut rng = Rng(0x5eed_1234_abcd_0001);
        let src = q8_0_tensor(rows, blocks, &mut rng);
        let t0 = std::time::Instant::now();
        let split = repack(&src, rows, blocks).expect("head shape accepted");
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let a = split.audit;
        eprintln!(
            "q8-repack head-shape audit rows={} blocks={} src={}B qs={}B sf={}B blocks_checked={} block_errors={} multiset_bins={} multiset_errors={} qs_fnv={:016x} sf_fnv={:016x} repack_ms={:.0} {}",
            a.rows,
            a.blocks,
            a.source_bytes,
            a.qs_bytes,
            a.scale_bytes,
            a.blocks_checked,
            a.block_errors,
            a.multiset_mismatch_bins,
            a.multiset_errors,
            a.qs_fnv,
            a.sf_fnv,
            ms,
            if a.ok() { "PASS" } else { "FAIL" }
        );
        assert!(a.ok(), "head-shape audit: {a:?}");
        assert_eq!(a.qs_bytes, rows * blocks * 32);
        assert_eq!(a.scale_bytes, rows * blocks * 2);
        assert_eq!(a.qs_bytes + a.scale_bytes, a.source_bytes);
    }

    #[test]
    fn f16_decode_matches_the_cuda_conversions_this_engine_uses() {
        // Spot values: 1.0, -1.0, 0.5, min normal, min subnormal, zero.
        assert_eq!(f16_bits_to_f32(0x3c00), 1.0);
        assert_eq!(f16_bits_to_f32(0xbc00), -1.0);
        assert_eq!(f16_bits_to_f32(0x3800), 0.5);
        assert_eq!(f16_bits_to_f32(0x0400), 6.103_515_6e-5);
        assert_eq!(f16_bits_to_f32(0x0001), 5.960_464_5e-8);
        assert_eq!(f16_bits_to_f32(0x0000), 0.0);
    }
}
