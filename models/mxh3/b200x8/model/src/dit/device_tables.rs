//! Pure host-side table builders shared by the P6.1 device DiT assembly (step 4b/4c).
//!
//! The design draws the host/device boundary as one rule: anything indexed by the
//! packed-stream ROW lands on the device, anything indexed by the timestep or by a position
//! table is built on the host ONCE and uploaded. This module is the "built on the host" half
//! that is pure arithmetic -- it touches no device, no `Ops` and no `DeviceBuf`, so every
//! off-by-one that would otherwise silently corrupt a device run is a plain unit test here.
//!
//! The builders below correspond, one for one, to the places the design says a sign
//! or an offset can be flipped without an error:
//!
//! * [`rope_cos_sin_tables`] -- seam 2: the device op wants a cos/sin CACHE, while
//!   [`crate::dit::rope::rope_freqs`] returns angles. The conversion is the same f32
//!   `cos`/`sin` the host [`crate::dit::rope::apply_rope`] evaluates in its loop, so the two
//!   tables are identical by construction and the pairing is the same on both sides.
//! * [`scatter_gather_tables`] -- seam 8: the device replaces the host's three-way
//!   `hidden[pos] = src[r]` assignment with `row_gather` + `row_mask_zero`. `perm` is the
//!   INVERSE of the host scatter (`perm[packed_row] = source_row`) and `keep` is the
//!   padding-row mask; the order (gather first, mask zero second) is what the design
//!   fixes, so a row the mask zeroes must never be the source of a later gather.
//! * [`fmha_tables`] -- the int32 `cu_seqlens` / `seq_lens_kv` the FMHA device entry wants,
//!   with the "must start at 0 and end at rows" precondition made a NAMED error instead of
//!   an out-of-bounds read.
//! * [`closure_supports_head_dim`] -- the DOMAIN guard of the device attention path. The
//!   device attention IS the vendored FMHA closure, which is a table of prebuilt cubins
//!   for a FIXED set of head dimensions, so an arch outside that set cannot run at all.
//!   The honest place to say so is before 66 GB of weights go up, not from inside the
//!   first attention call; see [`CLOSURE_HEAD_DIMS`] for where the set comes from.
//! * [`host_bf16_bytes`] -- the C4 boundary: a bf16-STORED host tensor is rounded with
//!   [`round_bf16`] before it is narrowed, so the device sees exactly the values the host
//!   path uses, and the narrowing itself is the top 16 bits of that pattern.
//!
//! Nothing here is a device implementation: the device path uploads these bytes and never
//! downloads them ("no host fallback").
//!
//! With `cuda-exec` off the builders are used only by this module's tests, so the module
//! allows dead code exactly in that configuration; with the feature on, every one of them is
//! called by `forward_device.rs` / `weights_device.rs`.
#![cfg_attr(not(feature = "cuda-exec"), allow(dead_code))]

use crate::dit::dtype::round_bf16;

/// The head dimensions the vendored FMHA closure family has kSM_100 cubins for.
///
/// From the P6.0 GPU compute-path selection decision (the row that rules on the causal/GQA
/// attention): the upstream cubin
/// table carries `Context`
/// variants with BOTH `Dense` and `Causal` masks at head_dim **64, 128 and 256**. Head_dim 72
/// (the vision tower) is the documented exception with ZERO rows, which is why it was ruled to
/// be hand-written separately.
///
/// This list is a NECESSARY condition for the DiT device path, not a sufficient one:
/// `is_supported` weighs several more fields and its false positives are exactly why the
/// design keeps a real-device gate. It exists so an arch outside the family is refused
/// BEFORE the weight table is uploaded, instead of after a 66 GB transfer.
pub const CLOSURE_HEAD_DIMS: [i64; 3] = [64, 128, 256];

/// Whether the device attention path can serve `head_dim` at all (see [`CLOSURE_HEAD_DIMS`]).
///
/// Pure on purpose: the caller is `DeviceSession::open`, which must be able to refuse an
/// unsupported geometry on a host with no GPU, so this cannot depend on a device query.
pub fn closure_supports_head_dim(head_dim: i64) -> bool {
    CLOSURE_HEAD_DIMS.contains(&head_dim)
}

/// Which of the three fused-qkv sections a view addresses.
///
/// `allow(dead_code)` for exactly one slice: this addressing is pinned by a unit test BEFORE the
/// assembly consumes it (that is the point of writing the check first), and the consuming change
/// -- the strided `per_head_norm` / `rope` variants -- lands next.
#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PackedQkvSection {
    /// The query section (per-head norm + RoPE apply to it).
    Q,
    /// The key section (per-head norm + RoPE apply to it).
    K,
    /// The value section (NOTHING applies to it; upstream rotates and normalises q and k only).
    V,
}

/// Addressing for one section of the fused PackedQkv buffer.
///
/// The fused qkv GEMM writes `[rows, 3*inner]` row-major, so row `r` holds `[q | k | v]`
/// contiguously and head `h` of row `r` starts at `r * 3*inner + h * head_dim` (+ the section's
/// base). That is **not** a contiguous range and **not** a single constant stride: within a row
/// the step between heads is `head_dim`, but across a row boundary it jumps by
/// `3*inner - (heads-1)*head_dim`.
///
/// P6.1 step 6j found the device attention treating q and k as the buffer's first and middle
/// thirds. Because `DeviceView` is a CONTIGUOUS range, `view(0, rows*inner)` covers only the
/// first `rows/3` packed rows: q and k were never correctly normalised or rotated, and the
/// closure attended over a buffer whose prefix had been touched (evidence:
/// `logs/step6j-root-cause-qkv-views.log`, first host-vs-device numbers in
/// `logs/step6g-first-host-vs-device-numbers.log`).
///
/// This type exists so the addressing is computed in ONE place and asserted against the
/// documented layout by a unit test that runs with no GPU. The operator gate could not catch
/// that defect (it feeds contiguous inputs) and neither could the closure self-test (it drives
/// the host-packing entry), which is why the check is stated here instead.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(dead_code)]
pub(crate) struct PackedQkvView {
    /// Element offset of this section's head 0 of row 0: `0`, `inner` or `2*inner`.
    pub base: i64,
    /// Element step between consecutive heads of the SAME row (always `head_dim`).
    pub head_stride: i64,
    /// Element step between consecutive packed rows (always `3*inner`).
    pub row_stride: i64,
}

impl PackedQkvView {
    /// Element offset of head `head` of row `row`, exactly as the operators must address it.
    #[allow(dead_code)]
    pub(crate) fn offset(&self, row: i64, head: i64) -> i64 {
        self.base + row * self.row_stride + head * self.head_stride
    }
}

/// The [`PackedQkvView`] for one section of a `[rows, 3*inner]` fused-qkv buffer.
#[allow(dead_code)]
pub(crate) fn packed_qkv_view(
    heads: i64,
    head_dim: i64,
    section: PackedQkvSection,
) -> Result<PackedQkvView, String> {
    if heads <= 0 || head_dim <= 0 {
        return Err(format!(
            "mxh3 device forward: packed qkv view needs positive heads/head_dim, got {heads}/{head_dim}"
        ));
    }
    let inner = heads * head_dim;
    let base = match section {
        PackedQkvSection::Q => 0,
        PackedQkvSection::K => inner,
        PackedQkvSection::V => 2 * inner,
    };
    Ok(PackedQkvView {
        base,
        head_stride: head_dim,
        row_stride: 3 * inner,
    })
}

/// One `f32` slice as the little-endian byte string `Ops::upload` consumes.
pub(crate) fn host_f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

/// The bf16 STORED encoding of a host tensor (contract C4).
///
/// [`round_bf16`] is applied FIRST, exactly as `DitWeights::round_stored_bf16` does, so a
/// bf16-STORED tensor reaches the device with the same values the host path computes with.
/// The bf16 pattern is then the top 16 bits of the rounded f32 pattern: `round_bf16` already
/// zeroed the low mantissa half, so the narrowing is exact and is the round-to-nearest-even
/// the host performs, not a second, different rounding.
pub(crate) fn host_bf16_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for value in values {
        let rounded = round_bf16(*value);
        let bits = (rounded.to_bits() >> 16) as u16;
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

/// One `i64` slice as little-endian bytes (the modulation / gather index tables).
pub(crate) fn host_i64_bytes(values: &[i64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 8);
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

/// One `i32` slice as little-endian bytes (the FMHA length tables).
pub(crate) fn host_i32_bytes(values: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

/// Decode a device download back to `f32` values. Panics on a byte count that is not a whole
/// number of `f32` values, which would be an internal bug rather than a device error.
pub(crate) fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    assert!(
        bytes.len().is_multiple_of(4),
        "device download: {} bytes is not a whole number of f32 values",
        bytes.len()
    );
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

/// Seam 2: the device RoPE takes a `[rows, rot_dim]` cos/sin CACHE, while
/// [`crate::dit::rope::rope_freqs`] returns the `[rows, rot_dim]` ANGLES (`pos * inv_freq`,
/// with the second half a block copy of the first).
///
/// The host [`crate::dit::rope::apply_rope`] evaluates `f[i].cos()` / `f[i].sin()` in f32
/// inside its loop; this is the same elementwise f32 evaluation lifted out of the loop, so
/// the device table and the host transcendental are the same numbers. The layout is copied
/// verbatim, so the `(i, i + half)` pairing is also the same on both sides.
pub(crate) fn rope_cos_sin_tables(freqs: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let cos = freqs.iter().map(|value| value.cos()).collect();
    let sin = freqs.iter().map(|value| value.sin()).collect();
    (cos, sin)
}

/// The `row_gather` inverse-index table and the padding-row mask.
///
/// The host scatter is `hidden[position] = source[row]` over the three modality tables, with
/// every other packed row left at zero. The device replaces it with:
///
/// 1. a source buffer concatenated `[text | video | audio]` (the order the offsets below
///    assume), so `source_rows = text_pos.len() + img_pos.len() + audio_pos.len()`;
/// 2. `row_gather(hidden, source, perm, rows, hidden)`, where `perm[packed_row]` is the
///    source row that must land on that packed row -- the INVERSE of the host assignment;
/// 3. `row_mask_zero(hidden, keep, rows, hidden)`, where `keep[packed_row] == 0` for a row no
///    modality covers.
///
/// `perm` entries for uncovered rows are the harmless default `0`; step 3 zeroes those rows
/// after the gather has filled them. The ORDER is load-bearing: the
/// gather writes every row, so a mask zero applied first would simply be overwritten and the
/// padding rows would take the value of whatever row `perm` happens to name.
///
/// Every index is validated here, because the device kernels deliberately do not re-check
/// per row (`checked_row_indices` states the same contract); a negative or out-of-range
/// position and two modalities sharing a packed row are both named errors.
#[derive(Debug)]
pub(crate) struct ScatterTables {
    /// `perm[packed_row] = source_row` (source order `[text | video | audio]`).
    pub perm: Vec<i64>,
    /// `keep[packed_row] = 1` when a modality covers the row, `0` for padding.
    pub keep: Vec<i64>,
    /// `text_pos.len() + img_pos.len() + audio_pos.len()`.
    pub source_rows: i64,
}

/// Place one modality's rows into the inverse-index table.
fn place_modality(
    positions: &[i64],
    offset: i64,
    rows: usize,
    what: &str,
    perm: &mut [i64],
    keep: &mut [i64],
    covered: &mut [bool],
) -> Result<(), String> {
    for (row, &position) in positions.iter().enumerate() {
        if position < 0 || position as usize >= rows {
            return Err(format!(
                "device scatter tables: {what} row {row} names packed row {position}, \
                 outside [0, {rows})"
            ));
        }
        let packed = position as usize;
        if covered[packed] {
            return Err(format!(
                "device scatter tables: {what} row {row} shares packed row {position} with \
                 another modality; the host scatter is an assignment only because the three \
                 tables are disjoint"
            ));
        }
        covered[packed] = true;
        perm[packed] = offset + row as i64;
        keep[packed] = 1;
    }
    Ok(())
}

/// Build the scatter's inverse-index and keep tables (see [`ScatterTables`]).
pub(crate) fn scatter_gather_tables(
    text_pos: &[i64],
    img_pos: &[i64],
    audio_pos: &[i64],
    rows: usize,
) -> Result<ScatterTables, String> {
    let mut perm = vec![0i64; rows];
    let mut keep = vec![0i64; rows];
    let mut covered = vec![false; rows];
    let num_text = text_pos.len() as i64;
    let num_img = img_pos.len() as i64;
    place_modality(
        text_pos,
        0,
        rows,
        "text_pos",
        &mut perm,
        &mut keep,
        &mut covered,
    )?;
    place_modality(
        img_pos,
        num_text,
        rows,
        "img_pos",
        &mut perm,
        &mut keep,
        &mut covered,
    )?;
    place_modality(
        audio_pos,
        num_text + num_img,
        rows,
        "audio_pos",
        &mut perm,
        &mut keep,
        &mut covered,
    )?;
    Ok(ScatterTables {
        perm,
        keep,
        source_rows: num_text + num_img + audio_pos.len() as i64,
    })
}

/// The int32 length tables the FMHA device entry needs (`cum_seq_lens_q`, `cum_seq_lens_kv`
/// and `seq_lens_kv`).
///
/// `cum` is the `[batch + 1]` device-length prefix (`cum_seq_lens_q` == `cum_seq_lens_kv`
/// for H3's MHA packed sequence), `lens` the `[batch]` per-document lengths, and the three
/// scalars are the geometry `checked_packed_attention_geometry` validates.
#[derive(Debug)]
pub(crate) struct FmhaHostTables {
    /// `cu_seqlens` narrowed to int32 (`batch + 1` entries).
    pub cum: Vec<i32>,
    /// Per-document lengths (`batch` entries).
    pub lens: Vec<i32>,
    /// `cu_seqlens.len() - 1`.
    pub batch: i32,
    /// The longest document.
    pub max_seq: i32,
    /// `rows` (`cum[batch]`); Q and KV are the same packed sequence.
    pub sum_seq: i32,
}

/// Convert a host `cu_seqlens` table into the int32 FMHA tables.
///
/// The host `sdpa_varlen` tolerates a table that stops before `rows` (the trailing rows then
/// get a zero attention output). The device entry cannot: its PackedQkv buffer holds exactly
/// `sum_seq` rows and the glue forwards `sum_seq` verbatim, so a table that does not end at
/// `rows` would read past the qkv buffer. That precondition -- and the int32 fit -- are named
/// errors here rather than a silent truncation.
pub(crate) fn fmha_tables(
    cu_seqlens: &[i64],
    rows: usize,
    what: &str,
) -> Result<FmhaHostTables, String> {
    if cu_seqlens.len() < 2 {
        return Err(format!(
            "device FMHA tables: {what} holds {} entries, need at least two for one document",
            cu_seqlens.len()
        ));
    }
    if rows == 0 {
        return Err(format!(
            "device FMHA tables: {what} is asked for zero packed rows"
        ));
    }
    if cu_seqlens[0] != 0 {
        return Err(format!(
            "device FMHA tables: {what} starts at {}, not 0 (the closure requires it)",
            cu_seqlens[0]
        ));
    }
    let last = cu_seqlens[cu_seqlens.len() - 1];
    if last != rows as i64 {
        return Err(format!(
            "device FMHA tables: {what} ends at {last}, but the packed stream has {rows} rows; \
             the device PackedQkv buffer is exactly `sum_seq` rows, so a table that stops early \
             would read past it (the host sdpa_varlen tolerates this, the FMHA entry cannot)"
        ));
    }
    let mut cum = Vec::with_capacity(cu_seqlens.len());
    for (index, &bound) in cu_seqlens.iter().enumerate() {
        if bound < 0 || bound > rows as i64 {
            return Err(format!(
                "device FMHA tables: {what}[{index}] = {bound} is outside [0, {rows}]"
            ));
        }
        if index > 0 && bound < cu_seqlens[index - 1] {
            return Err(format!(
                "device FMHA tables: {what}[{index}] = {bound} is smaller than its predecessor {}",
                cu_seqlens[index - 1]
            ));
        }
        cum.push(i32::try_from(bound).map_err(|_| {
            format!("device FMHA tables: {what}[{index}] = {bound} does not fit in an int32")
        })?);
    }
    let batch = i32::try_from(cum.len() - 1)
        .map_err(|_| format!("device FMHA tables: {what} has too many documents for an int32"))?;
    let mut lens = Vec::with_capacity(cum.len() - 1);
    let mut max_seq = 0i32;
    for pair in cum.windows(2) {
        let length = pair[1] - pair[0];
        max_seq = max_seq.max(length);
        lens.push(length);
    }
    Ok(FmhaHostTables {
        cum,
        lens,
        batch,
        max_seq,
        sum_seq: rows as i32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_and_i64_and_i32_uploads_are_little_endian() {
        assert_eq!(host_f32_bytes(&[1.0f32]), 1.0f32.to_le_bytes().to_vec());
        assert_eq!(host_i64_bytes(&[-2i64]), (-2i64).to_le_bytes().to_vec());
        assert_eq!(host_i32_bytes(&[258i32]), 258i32.to_le_bytes().to_vec());
        let values = [0.0f32, -0.0, 1.5, -3.25];
        assert_eq!(bytes_to_f32(&host_f32_bytes(&values)), values.to_vec());
    }

    #[test]
    fn bf16_upload_rounds_then_narrows_the_top_half() {
        // Every value must be exactly `round_bf16`, which is a bf16 pattern: the decoded
        // f32 keeps the high half and has a zero low half.
        let values: Vec<f32> = [
            0x3F80_8000u32, // RNE tie, round down
            0x3F81_8000,    // RNE tie, round up
            0x3F80_FFFF,    // carry into the next bf16
            0x3F7F_FFFF,    // carry across the exponent boundary
            0xBF80_8000,    // negative tie
            0x0000_0001,    // smallest positive denormal
            0x4049_0FDB,    // pi
        ]
        .iter()
        .map(|bits| f32::from_bits(*bits))
        .collect();
        let bytes = host_bf16_bytes(&values);
        assert_eq!(bytes.len(), values.len() * 2);
        for (index, value) in values.iter().enumerate() {
            let narrowed = u16::from_le_bytes([bytes[index * 2], bytes[index * 2 + 1]]);
            let widened = f32::from_bits((narrowed as u32) << 16);
            let rounded = round_bf16(*value);
            assert_eq!(
                widened.to_bits(),
                rounded.to_bits(),
                "element {index} must narrow to round_bf16(value)"
            );
            assert_eq!(widened.to_bits() & 0x0000_ffff, 0, "low half must be zero");
        }
    }

    #[test]
    fn bf16_upload_passes_infinities_and_nan_through_like_round_bf16() {
        let values = [f32::INFINITY, f32::NEG_INFINITY];
        let bytes = host_bf16_bytes(&values);
        let widened: Vec<f32> = bytes
            .chunks_exact(2)
            .map(|chunk| f32::from_bits((u16::from_le_bytes([chunk[0], chunk[1]]) as u32) << 16))
            .collect();
        assert_eq!(widened, values.to_vec());
        let nan_bits = 0x7FC0_1234u32;
        let narrowed = host_bf16_bytes(&[f32::from_bits(nan_bits)]);
        assert_eq!(u16::from_le_bytes([narrowed[0], narrowed[1]]), 0x7FC0);
    }

    /// The addressing that P6.1 step 6j got wrong, pinned against the documented layout.
    ///
    /// The check is constructive: build a FLAT buffer exactly as the fused qkv GEMM would
    /// (`[rows, 3*inner]` row-major, `inner = heads*head_dim`), tag every element with a value
    /// that encodes which section/row/head/dim it belongs to, then read the elements back
    /// THROUGH the (base, head_stride, row_stride) addressing. Every read must land on the
    /// element the tag says it should. The buggy "contiguous thirds" addressing is computed too
    /// and asserted to FAIL the same test, so the check is proven load-bearing rather than
    /// merely present.
    #[test]
    fn packed_qkv_addressing_matches_the_documented_row_layout() {
        let (rows, heads, head_dim) = (3i64, 2i64, 2i64);
        let inner = heads * head_dim; // 4
        let row_stride = 3 * inner; // 12
        let mut flat = vec![0i64; (rows * row_stride) as usize];
        for r in 0..rows {
            for h in 0..heads {
                for d in 0..head_dim {
                    flat[(r * row_stride + h * head_dim + d) as usize] =
                        100 + r * 1000 + h * 100 + d;
                    flat[(r * row_stride + inner + h * head_dim + d) as usize] =
                        200 + r * 1000 + h * 100 + d;
                    flat[(r * row_stride + 2 * inner + h * head_dim + d) as usize] =
                        300 + r * 1000 + h * 100 + d;
                }
            }
        }
        for (section, tag) in [
            (PackedQkvSection::Q, 100),
            (PackedQkvSection::K, 200),
            (PackedQkvSection::V, 300),
        ] {
            let view = packed_qkv_view(heads, head_dim, section).expect("view");
            for r in 0..rows {
                for h in 0..heads {
                    let at = view.offset(r, h);
                    assert_eq!(
                        flat[at as usize],
                        tag + r * 1000 + h * 100,
                        "{section:?} row {r} head {h} addressed the wrong element"
                    );
                }
            }
        }
        // The read the buggy code performed, reproduced: a CONTIGUOUS rows*inner range cannot
        // be q for all rows unless the buffer is contiguous per section.
        let contiguous = packed_qkv_view(heads, head_dim, PackedQkvSection::Q).expect("view");
        let mut wrong = 0;
        for r in 0..rows {
            for h in 0..heads {
                // what `view(0, rows*inner)` would give for this (row, head)
                let buggy = r * inner + h * head_dim;
                if flat[buggy as usize] != 100 + r * 1000 + h * 100 {
                    wrong += 1;
                }
            }
        }
        assert!(
            wrong > 0,
            "the contiguous-third addressing must NOT satisfy the layout, or this test proves nothing \
             (contiguous base={} row_stride={})",
            contiguous.base,
            contiguous.row_stride
        );
        // And the section bases are the three contiguous thirds of ONE row, not of the buffer.
        assert_eq!(
            packed_qkv_view(heads, head_dim, PackedQkvSection::K)
                .expect("k")
                .base,
            inner
        );
        assert_eq!(
            packed_qkv_view(heads, head_dim, PackedQkvSection::V)
                .expect("v")
                .base,
            2 * inner
        );
        assert!(packed_qkv_view(0, head_dim, PackedQkvSection::Q).is_err());
    }

    /// The device attention path is the closure, so its domain is the closure's table.
    ///
    /// This is the guard that keeps `DeviceSession::open` from uploading a 66 GB weight table
    /// for a geometry the attention core cannot serve at all -- in particular the REDUCED
    /// geometry (`attention_head_dim = 16`), which is why step 6 cannot use a reduced fixture
    /// for the device arm the way the design originally assumed.
    #[test]
    fn the_device_attention_domain_is_the_closure_cubin_table() {
        for head_dim in CLOSURE_HEAD_DIMS {
            assert!(
                closure_supports_head_dim(head_dim),
                "the closure table has rows at head_dim {head_dim}"
            );
        }
        // The real DiT (128) and the two other table entries are in; the reduced fixture (16)
        // and the vision tower (72) are out.
        assert!(
            closure_supports_head_dim(128),
            "the shipped DiT is head_dim 128"
        );
        assert!(
            !closure_supports_head_dim(16),
            "the reduced geometry cannot run the closure"
        );
        assert!(
            !closure_supports_head_dim(72),
            "the vision tower is the documented zero-row exception"
        );
        assert!(!closure_supports_head_dim(0));
        assert!(!closure_supports_head_dim(-128));
    }

    #[test]
    fn cos_sin_tables_are_the_elementwise_host_transcendentals() {
        // `freqs` = the `[rows, rot_dim]` angle table of `rope::rope_freqs`, whose second
        // half is a block copy of the first. The cache must be elementwise cos/sin of it.
        let freqs = [0.0f32, 0.5, 1.0, 2.0, 0.0, 0.5, 1.0, 2.0];
        let (cos, sin) = rope_cos_sin_tables(&freqs);
        assert_eq!(cos.len(), freqs.len());
        assert_eq!(sin.len(), freqs.len());
        for (index, &angle) in freqs.iter().enumerate() {
            assert_eq!(cos[index], angle.cos(), "cos at {index}");
            assert_eq!(sin[index], angle.sin(), "sin at {index}");
        }
        // A wrong pairing (angles used directly as cos) would be caught: 1.0.cos() != 1.0.
        assert_ne!(cos[2], freqs[2]);
    }

    #[test]
    fn scatter_tables_invert_the_host_assignment() {
        // 2 text, 2 video, 2 audio rows over 8 packed rows with 2 padding rows.
        let text = [0i64, 1];
        let img = [2i64, 3];
        let audio = [4i64, 5];
        let tables = scatter_gather_tables(&text, &img, &audio, 8).expect("disjoint");
        assert_eq!(tables.source_rows, 6);
        // Source order is [text | video | audio].
        assert_eq!(tables.perm, vec![0, 1, 2, 3, 4, 5, 0, 0]);
        // The padding rows are the only ones the mask zeroes.
        assert_eq!(tables.keep, vec![1, 1, 1, 1, 1, 1, 0, 0]);
        // The source row each packed row names really is the one the host scatter put there.
        for (packed, &source) in tables.perm.iter().enumerate() {
            if tables.keep[packed] == 1 {
                assert!(source < tables.source_rows);
            }
        }
    }

    #[test]
    fn scatter_tables_place_each_modality_at_its_own_offset() {
        // Reversed position order: the inverse table must follow the POSITION, not the row.
        let text = [5i64];
        let img = [0i64, 3];
        let audio = [7i64];
        let tables = scatter_gather_tables(&text, &img, &audio, 8).expect("disjoint");
        assert_eq!(tables.perm[5], 0, "text row 0 -> source row 0");
        assert_eq!(tables.perm[0], 1, "img row 0 -> source row 1");
        assert_eq!(tables.perm[3], 2, "img row 1 -> source row 2");
        assert_eq!(tables.perm[7], 3, "audio row 0 -> source row 3");
        assert_eq!(tables.keep.iter().sum::<i64>(), 4);
        // Padding rows keep the harmless default.
        assert_eq!(tables.perm[1], 0);
        assert_eq!(tables.keep[1], 0);
    }

    #[test]
    fn scatter_tables_reject_an_out_of_range_position_by_name() {
        let error = scatter_gather_tables(&[0], &[8], &[], 8).expect_err("row 8 is outside");
        assert!(
            error.contains("img_pos row 0 names packed row 8"),
            "{error}"
        );
        assert!(scatter_gather_tables(&[-1], &[], &[], 8).is_err());
    }

    #[test]
    fn scatter_tables_reject_an_overlap_by_name() {
        let error = scatter_gather_tables(&[0, 1], &[1], &[], 4)
            .expect_err("packed row 1 is claimed twice");
        assert!(error.contains("shares packed row 1"), "{error}");
    }

    #[test]
    fn fmha_tables_narrow_the_fixture_table() {
        // `forward.rs`'s synthetic fixture: two documents, 6 + 2 rows over 8 packed rows.
        let tables = fmha_tables(&[0, 6, 8], 8, "cu_seqlens").expect("valid");
        assert_eq!(tables.cum, vec![0, 6, 8]);
        assert_eq!(tables.lens, vec![6, 2]);
        assert_eq!(tables.batch, 2);
        assert_eq!(tables.max_seq, 6);
        assert_eq!(tables.sum_seq, 8);
    }

    #[test]
    fn fmha_tables_keep_zero_length_documents() {
        // The refiner fixture is [0, 2, 2]: the second document is empty.
        let tables = fmha_tables(&[0, 2, 2], 2, "refiner_cu_seqlens").expect("valid");
        assert_eq!(tables.cum, vec![0, 2, 2]);
        assert_eq!(tables.lens, vec![2, 0]);
        assert_eq!(tables.batch, 2);
        assert_eq!(tables.max_seq, 2);
        assert_eq!(tables.sum_seq, 2);
    }

    #[test]
    fn fmha_tables_refuse_a_table_that_does_not_span_the_rows() {
        // The exact precondition the FMHA device entry needs and the host seam does not.
        let error = fmha_tables(&[0, 6], 8, "cu_seqlens").expect_err("ends at 6, not 8");
        assert!(error.contains("ends at 6"), "{error}");
        assert!(error.contains("8 rows"), "{error}");
    }

    #[test]
    fn fmha_tables_refuse_a_malformed_table() {
        assert!(
            fmha_tables(&[1, 8], 8, "cu_seqlens").is_err(),
            "starts at 1"
        );
        assert!(fmha_tables(&[0], 8, "cu_seqlens").is_err(), "one entry");
        assert!(
            fmha_tables(&[0, 8, 4], 8, "cu_seqlens").is_err(),
            "decreasing"
        );
        assert!(
            fmha_tables(&[0, 9], 8, "cu_seqlens").is_err(),
            "past the rows"
        );
        assert!(fmha_tables(&[-1, 8], 8, "cu_seqlens").is_err(), "negative");
        assert!(
            fmha_tables(&[], 0, "cu_seqlens").is_err(),
            "empty and zero rows"
        );
    }
}
