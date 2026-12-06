//! Load-time layout transforms the layer consumes.
//!
//! Three transforms sit between the checkpoint's tensor layout and what the
//! layer's kernels index, plus the FP4 expert packing that the mega-MoE path
//! expects. Every transform is a *pure regrouping of elements*: no arithmetic,
//! so each one is exactly reversible and carries an invariant that a wrong
//! layout breaks (see the tests at the bottom and `slice::run`).
//!
//! ## 1. `q_b` row permutation (`S8` of the layer contract)
//!
//! Upstream: `vendor/FlashMLA/csrc/cuda_kernels/sm100/prefill/sparse/
//! fused_norm_rope_attn_rope_cast_fwd/permute_q_b_proj/kernel.cu:33-38`, called
//! from `deepinfer/model_executor/models/v4_modules/attn.py:111-120`. With
//! `P = h_q` heads and `D = d_q` head dim, source row `r = h*D + d` moves to
//!
//! ```text
//! dest = (d % 16) + h*16 + (d/16)*(P*16)
//! ```
//!
//! i.e. the triple `(head, d/16, d%16)` with strides `(D, 16, 1)` is re-strided
//! to `(d%16, head, d/16)` with strides `(1, 16, P*16)`. It is a bijection but
//! not an involution, so the loader stores both directions
//! ([`q_b_permutation`] / [`invert_permutation`]) and the check asserts the
//! inverse restores the bytes exactly. The scale-factor rows move identically
//! (`kernel.cu:48-51`).
//!
//! ## 2. `Wv` einsum view + channel permutation (`S13`)
//!
//! Upstream: `attn.py:143-147` views `Wv.weight` as
//! `(o_groups, o_lora_rank, (heads/o_groups)*head_dim)` = `(8, 1024, 4096)`,
//! then `permute_wv_proj` (`.../permute_wv_proj/kernel.cu:88-99`) re-interleaves
//! 32-value channel chunks: input chunk `(head, chunk)` of one group row becomes
//! output chunk `chunk*wv_group_size + head`. On the `(8, 16)` chunk grid this is
//! a transpose (a bijection with its own inverse, not an involution because the
//! grid shape swaps); the per-32 scale bytes move with their chunk
//! (`kernel.cu:74-84`). [`wv_chunk_forward`] and [`wv_chunk_inverse`] are the two
//! directions.
//!
//! ## 3. Packed-FP4 expert layout (mega-MoE destination)
//!
//! Upstream: `deepinfer/model_executor/models/v4_modules/containers.py:88-96`
//! (`materialize_hf_parameter(..., packed_fp4=True)`). Per expert the runtime
//! destination is
//!
//! * weight `[n, k/2]` `int8` (two E2M1 values per byte along `k`), and
//! * scales `[k/128, n]` `int32`, i.e. the `.mT` view of `(E, k/128, n)`:
//!   `n` contiguous, four UE8M0 bytes per `int32`, byte `j` of the word holding
//!   the `j`-th 32-value group (little-endian, exactly how FlashMLA reads its
//!   packed scale factors: `uint8_t*` cast at
//!   `.../permute_wv_proj/kernel.cu:75-77` and `:96-98`).
//!
//! `linear1` (`gate_up`) stacks `w1` and `w3` along `n`; `linear2` (`down`) is
//! `w2` alone. Only this regrouping is load-time; the further UTCCP / 128x4
//! SF transpose of `deep_gemm.transform_weights_for_mega_moe`
//! (`mlp.py:93-98`) runs later and is out of scope here.

use crate::fp4::{pow2, ue8m0_to_f32};

/// Row permutation of `q_b`: `dest_row_of[source] = dest`.
///
/// Source row `r = head*d_q + d`; destination row is
/// `(d % 16) + head*16 + (d/16)*(h_q*16)`.
pub fn q_b_permutation(h_q: usize, d_q: usize) -> Vec<usize> {
    let rows = h_q * d_q;
    let mut dest = vec![0usize; rows];
    for head in 0..h_q {
        for d in 0..d_q {
            let source = head * d_q + d;
            dest[source] = (d % 16) + head * 16 + (d / 16) * (h_q * 16);
        }
    }
    dest
}

/// Inverse of a row permutation: `source_row_of[dest] = source`.
pub fn invert_permutation(dest_row_of: &[usize]) -> Vec<usize> {
    let mut source = vec![usize::MAX; dest_row_of.len()];
    for (from, to) in dest_row_of.iter().copied().enumerate() {
        assert!(to < source.len(), "permutation target {to} out of range");
        assert!(source[to] == usize::MAX, "permutation target {to} hit twice");
        source[to] = from;
    }
    assert!(source.iter().all(|value| *value != usize::MAX), "permutation is not a bijection");
    source
}

/// Applies `dest_row_of` to a row-major matrix of `cols` elements per row.
pub fn permute_rows<T: Copy>(data: &[T], cols: usize, dest_row_of: &[usize]) -> Vec<T> {
    assert_eq!(data.len(), cols * dest_row_of.len(), "row-major length mismatch");
    let mut out = vec![data[0]; data.len()];
    for (source, dest) in dest_row_of.iter().copied().enumerate() {
        out[dest * cols..(dest + 1) * cols].copy_from_slice(&data[source * cols..(source + 1) * cols]);
    }
    out
}

/// Applies the inverse `q_b` row permutation to a row-major matrix.
pub fn q_b_unpermute<T: Copy>(data: &[T], cols: usize, h_q: usize, d_q: usize) -> Vec<T> {
    let inverse = invert_permutation(&q_b_permutation(h_q, d_q));
    permute_rows(data, cols, &inverse)
}

/// Applies the `q_b` row permutation to `[tokens, h_q, d_q]` BF16 bytes in
/// 32-byte segments instead of two-byte elements.
///
/// The row map `dest = (d % 16) + head*16 + (d/16)*(h_q*16)` sends the 16
/// consecutive rows `d in [16*c, 16*c+16)` of one head to 16 consecutive
/// destination rows: 16 BF16 elements are 32 bytes on both sides, so one
/// `copy_from_slice` of a segment replaces sixteen two-byte copies. The
/// segment order is the load-time Wv precedent (`permute_wv_proj`): the
/// destination chunk is the outer loop, so each 32-byte destination segment
/// follows the previous one contiguously.
///
/// This is a pure regrouping: the result is the same bytes the row map defines,
/// in the same `[tokens, h_q*d_q]` row-major order. It does not allocate the
/// permutation table (the map is arithmetic) and it does not touch the source.
pub fn permute_q_b_segments(bytes: &[u8], h_q: usize, d_q: usize) -> Result<Vec<u8>, String> {
    if h_q == 0 || d_q == 0 {
        return Err(format!("q_b geometry is empty: h_q={h_q} d_q={d_q}"));
    }
    if d_q % 16 != 0 {
        return Err(format!("q_b head dim {d_q} is not a multiple of the 16-row segment"));
    }
    let rows = h_q
        .checked_mul(d_q)
        .ok_or_else(|| format!("q_b row count overflows: {h_q} x {d_q}"))?;
    let per_token = rows
        .checked_mul(2)
        .ok_or_else(|| format!("q_b token bytes overflow: {rows} rows"))?;
    if bytes.len() % per_token != 0 {
        return Err(format!(
            "q_b is {} bytes, not a whole number of {per_token}-byte tokens ({h_q} x {d_q} bf16)",
            bytes.len()
        ));
    }
    let mut out = vec![0u8; bytes.len()];
    let chunks = d_q / 16;
    for token in 0..bytes.len() / per_token {
        let base = token * per_token;
        let source = &bytes[base..base + per_token];
        let destination = &mut out[base..base + per_token];
        for chunk in 0..chunks {
            // 16 destination rows of one head are 32 bytes, and the chunk's
            // h_q heads are consecutive in the permuted layout.
            let to_chunk = chunk * h_q * 32;
            for head in 0..h_q {
                let from = (head * d_q + chunk * 16) * 2;
                let to = to_chunk + head * 32;
                destination[to..to + 32].copy_from_slice(&source[from..from + 32]);
            }
        }
    }
    Ok(out)
}

/// Inverse of [`permute_q_b_segments`]: restores the HF row order from the
/// permuted `[tokens, h_q, d_q]` bf16 bytes.
///
/// The tap contract (`t08_q_b`, read by O0) is in HF order, so a path whose GEMM
/// already writes the permuted layout pays this move only on the layers whose
/// taps it records. The same 32-byte segment rule applies: the 16 consecutive
/// destination rows of one head are contiguous on both sides.
pub fn unpermute_q_b_segments(bytes: &[u8], h_q: usize, d_q: usize) -> Result<Vec<u8>, String> {
    if h_q == 0 || d_q == 0 {
        return Err(format!("q_b geometry is empty: h_q={h_q} d_q={d_q}"));
    }
    if d_q % 16 != 0 {
        return Err(format!("q_b head dim {d_q} is not a multiple of the 16-row segment"));
    }
    let rows = h_q
        .checked_mul(d_q)
        .ok_or_else(|| format!("q_b row count overflows: {h_q} x {d_q}"))?;
    let per_token = rows
        .checked_mul(2)
        .ok_or_else(|| format!("q_b token bytes overflow: {rows} rows"))?;
    if bytes.len() % per_token != 0 {
        return Err(format!(
            "q_b is {} bytes, not a whole number of {per_token}-byte tokens ({h_q} x {d_q} bf16)",
            bytes.len()
        ));
    }
    let mut out = vec![0u8; bytes.len()];
    let chunks = d_q / 16;
    for token in 0..bytes.len() / per_token {
        let base = token * per_token;
        let source = &bytes[base..base + per_token];
        let destination = &mut out[base..base + per_token];
        for chunk in 0..chunks {
            let from_chunk = chunk * h_q * 32;
            for head in 0..h_q {
                let from = from_chunk + head * 32;
                let to = (head * d_q + chunk * 16) * 2;
                destination[to..to + 32].copy_from_slice(&source[from..from + 32]);
            }
        }
    }
    Ok(out)
}

/// The scalar geometry checks the two q_b layout entry points share.
fn q_b_layout_geometry(h_q: usize, d_q: usize, q_lora: usize) -> Result<usize, String> {
    if h_q == 0 || d_q == 0 || q_lora == 0 {
        return Err(format!(
            "q_b layout geometry is empty: h_q={h_q} d_q={d_q} q_lora={q_lora}"
        ));
    }
    if d_q % 16 != 0 {
        return Err(format!("q_b head dim {d_q} is not a multiple of the 16-row segment"));
    }
    h_q.checked_mul(d_q)
        .ok_or_else(|| format!("q_b row count overflows: {h_q} x {d_q}"))
}

/// `q_lora` must cover whole `int32` words of four 32-value groups.
fn q_b_word_cover(q_lora: usize) -> Result<usize, String> {
    if q_lora % 128 != 0 {
        return Err(format!(
            "q_b K {q_lora} is not a multiple of 128, so a word would not cover four 32-value groups"
        ));
    }
    Ok(q_lora / 128)
}

/// Packs the expanded per-row block table into the MN-major word table.
///
/// `dest_row_of == None` writes source row order, which is the form the device
/// permute kernel takes; `Some(map)` writes destination order, which is the
/// load-time layout. The two differ only in which row each word lands on: the
/// word content is the same expansion of the checkpoint's 32-row blocks.
fn q_b_pack_words(
    expanded: &crate::moe_layout::SharedBlockSf,
    rows: usize,
    q_lora: usize,
    dest_row_of: Option<&[usize]>,
) -> Vec<u8> {
    let words = q_lora / 128;
    let aligned_rows = crate::moe_layout::align(rows, 4);
    let mut packed = vec![0u8; words * aligned_rows * 4];
    for source in 0..rows {
        let dest = dest_row_of.map_or(source, |map| map[source]);
        for word in 0..words {
            let at = (word * aligned_rows + dest) * 4;
            packed[at..at + 4]
                .copy_from_slice(&expanded.rows[source * words + word].to_le_bytes());
        }
    }
    packed
}

/// The checkpoint's block table expanded onto every row, in **source** row
/// order: the scale input of the device permute kernel.
///
/// The vendor kernel (`permute_q_b_proj/kernel.cu:48-51`) reads one `int32` word
/// per `(row, q_lora/128)` at `row + word * stride[1]` - i.e. the MN-major,
/// per-row form, not the checkpoint's `[rows/32, q_lora/32]` block table. This
/// function produces that source-order table on the host; the device kernel
/// moves each row to `(d % 16) + h * 16 + (d / 16) * (h_q * 16)`, which is what
/// [`q_b_proj_layout`] does to the same rows on the host.
///
/// Pure regrouping, no arithmetic: every destination word is one source word.
pub fn q_b_word_table(
    sf_block_bytes: &[u8],
    h_q: usize,
    d_q: usize,
    q_lora: usize,
) -> Result<Vec<u8>, String> {
    let rows = q_b_layout_geometry(h_q, d_q, q_lora)?;
    q_b_word_cover(q_lora)?;
    let expanded = crate::moe_layout::SharedBlockSf::expand_rows(rows, q_lora, sf_block_bytes)?;
    Ok(q_b_pack_words(&expanded, rows, q_lora, None))
}

/// Load-time `q_b` weight layout: the row permutation plus the per-row packed
/// ue8m0 word table the per-row GEMM entry reads.
///
/// Source: checkpoint `wq_b.weight` `[h_q*d_q, q_lora]` fp8 and
/// `wq_b.scale` `[h_q*d_q/32, q_lora/32]` ue8m0 bytes. Destination, in the
/// order the fused MLA entry consumes:
///
/// * the weight rows permuted by [`q_b_permutation`] (the same map
///   `permute_q_b_segments` applies to the activation, and the one
///   `permute_q_b_proj` applies to the reference's weight), and
/// * one int32 word per `(row, q_lora/128)` holding four ue8m0 bytes
///   (little group first), stored MN-major: word `w` is contiguous in the row
///   axis and row `d` sits at `(w * align_up(rows, 4) + d) * 4`.
///
/// The expansion is `SharedBlockSf::expand_rows` on the checkpoint's
/// `[rows/32, q_lora/32]` table; because the permutation moves whole rows, each
/// destination row carries exactly the block scales of its source row. That is
/// what a 32-row block table cannot express after the 16-row-group permutation:
/// a destination 32-row block draws from two source blocks, and this table
/// stores the resolved scale on every row instead.
///
/// Pure regrouping, no arithmetic: the dequantised weight is unchanged. The
/// return is the permuted weight `[rows*q_lora]` fp8 and the packed words
/// `[q_lora/128][align_up(rows, 4)]` as bytes.
pub fn q_b_proj_layout(
    weight_bytes: &[u8],
    sf_block_bytes: &[u8],
    h_q: usize,
    d_q: usize,
    q_lora: usize,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    let rows = q_b_layout_geometry(h_q, d_q, q_lora)?;
    if weight_bytes.len() != rows * q_lora {
        return Err(format!(
            "wq_b.weight is {} bytes, expected {rows} x {q_lora} = {}",
            weight_bytes.len(),
            rows * q_lora
        ));
    }
    q_b_word_cover(q_lora)?;
    // expand_rows enforces rows % 32 and the block-table length.
    let expanded = crate::moe_layout::SharedBlockSf::expand_rows(rows, q_lora, sf_block_bytes)?;

    let dest_row_of = q_b_permutation(h_q, d_q);
    let permuted = permute_rows(weight_bytes, q_lora, &dest_row_of);
    let packed = q_b_pack_words(&expanded, rows, q_lora, Some(&dest_row_of));
    Ok((permuted, packed))
}

/// `Wv` einsum view: `[o_groups * o_lora_rank, group_channels]` ->
/// `(o_groups, o_lora_rank, group_channels)`.
///
/// `group_channels == (heads / o_groups) * head_dim`; the returned triple is the
/// `einsum_info` the layer passes to `deep_gemm.fp8_einsum("bhr,hdr->bhd")`.
pub fn wv_einsum_view(
    rows: usize,
    cols: usize,
    o_groups: usize,
    o_lora_rank: usize,
    heads: usize,
    head_dim: usize,
) -> Result<(usize, usize, usize), String> {
    let group_channels = (heads / o_groups) * head_dim;
    if rows != o_groups * o_lora_rank {
        return Err(format!("Wv rows {rows} != o_groups*o_lora_rank {}", o_groups * o_lora_rank));
    }
    if cols != group_channels {
        return Err(format!("Wv cols {cols} != (heads/o_groups)*head_dim {group_channels}"));
    }
    Ok((o_groups, o_lora_rank, group_channels))
}

/// Channel-chunk transpose of `permute_wv_proj` on one group row (scatter form).
///
/// The row is `wv_group_size * d_o` values long: `d_o/32` chunks per head, input
/// order `(head, chunk)`, output order `(chunk, head)`. Returns
/// `dest_chunk_of[source_chunk]` for the scatter direction.
pub fn wv_chunk_forward(wv_group_size: usize, d_o: usize) -> Vec<usize> {
    assert_eq!(d_o % 32, 0, "d_o must be a multiple of the 32-value chunk");
    let chunks_per_head = d_o / 32;
    let chunks = wv_group_size * chunks_per_head;
    let mut dest = vec![0usize; chunks];
    for head in 0..wv_group_size {
        for chunk in 0..chunks_per_head {
            dest[head * chunks_per_head + chunk] = chunk * wv_group_size + head;
        }
    }
    dest
}

/// Gather form of [`wv_chunk_forward`]: `source_chunk_of[dest_chunk]`.
pub fn wv_chunk_inverse(wv_group_size: usize, d_o: usize) -> Vec<usize> {
    let chunks_per_head = d_o / 32;
    let mut source = vec![0usize; wv_group_size * chunks_per_head];
    for head in 0..wv_group_size {
        for chunk in 0..chunks_per_head {
            source[chunk * wv_group_size + head] = head * chunks_per_head + chunk;
        }
    }
    source
}

/// Applies a 32-value chunk permutation to every row of a row-major matrix.
pub fn permute_chunks<T: Copy>(data: &[T], cols: usize, dest_chunk_of: &[usize]) -> Vec<T> {
    assert_eq!(cols % 32, 0, "row width must be a multiple of the chunk size");
    assert_eq!(cols / 32, dest_chunk_of.len(), "chunk count mismatch");
    assert_eq!(data.len() % cols, 0, "data is not row-aligned");
    let rows = data.len() / cols;
    let mut out = vec![data[0]; data.len()];
    for row in 0..rows {
        let base = row * cols;
        for (source, dest) in dest_chunk_of.iter().copied().enumerate() {
            let from = base + source * 32;
            let to = base + dest * 32;
            out[to..to + 32].copy_from_slice(&data[from..from + 32]);
        }
    }
    out
}

/// Packs four consecutive UE8M0 bytes into one `int32` word, little-endian.
#[inline]
pub fn pack_ue8m0_word(bytes: [u8; 4]) -> u32 {
    (bytes[0] as u32) | ((bytes[1] as u32) << 8) | ((bytes[2] as u32) << 16) | ((bytes[3] as u32) << 24)
}

/// Inverse of [`pack_ue8m0_word`].
#[inline]
pub fn unpack_ue8m0_word(word: u32) -> [u8; 4] {
    [word as u8, (word >> 8) as u8, (word >> 16) as u8, (word >> 24) as u8]
}

/// One expert's packed FP4 weight plus its `1 x 32` scales.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertWeight {
    /// Row count `n` (output features of this projection).
    pub rows: usize,
    /// Logical `k` (input features); the stored width is `k/2` bytes.
    pub cols: usize,
    /// `rows * cols/2` packed E2M1 bytes.
    pub packed: Vec<u8>,
    /// `rows * cols/32` UE8M0 bytes, row-major with `k` contiguous.
    pub scales: Vec<u8>,
}

impl ExpertWeight {
    /// Validates the header shape against the logical shape.
    pub fn from_parts(rows: usize, cols: usize, packed: Vec<u8>, scales: Vec<u8>) -> Result<Self, String> {
        if cols % 64 != 0 {
            return Err(format!("fp4 k={cols} must be a multiple of 64"));
        }
        if packed.len() != rows * cols / 2 {
            return Err(format!(
                "packed bytes {} != rows*k/2 {}",
                packed.len(),
                rows * cols / 2
            ));
        }
        if scales.len() != rows * cols / 32 {
            return Err(format!(
                "scale bytes {} != rows*k/32 {}",
                scales.len(),
                rows * cols / 32
            ));
        }
        Ok(Self { rows, cols, packed, scales })
    }

    /// Decoded value of `(row, col)`.
    pub fn value(&self, row: usize, col: usize) -> f32 {
        let byte = self.packed[row * (self.cols / 2) + col / 2];
        let code = if col % 2 == 0 {
            crate::fp4::e2m1_low(byte)
        } else {
            crate::fp4::e2m1_high(byte)
        };
        crate::fp4::e2m1_to_f32(code) * ue8m0_to_f32(self.scales[row * (self.cols / 32) + col / 32])
    }

    /// Packs the scale bytes into the runtime word layout: `[k/128][rows]` words,
    /// `rows` contiguous, byte `j` of a word = group `4*word + j`.
    pub fn mega_moe_scales(&self) -> Vec<u32> {
        let groups = self.cols / 32;
        let words = groups / 4;
        let mut out = vec![0u32; words * self.rows];
        for row in 0..self.rows {
            for word in 0..words {
                let base = row * groups + word * 4;
                let packed = pack_ue8m0_word([
                    self.scales[base],
                    self.scales[base + 1],
                    self.scales[base + 2],
                    self.scales[base + 3],
                ]);
                out[word * self.rows + row] = packed;
            }
        }
        out
    }

    /// Inverse of [`Self::mega_moe_scales`]: rebuilds the checkpoint byte order.
    pub fn scales_from_mega_moe(&self, words: &[u32]) -> Result<Vec<u8>, String> {
        let groups = self.cols / 32;
        let word_count = groups / 4;
        if words.len() != word_count * self.rows {
            return Err("mega-moe scale word count mismatch".to_string());
        }
        let mut out = vec![0u8; groups * self.rows];
        for row in 0..self.rows {
            for word in 0..word_count {
                let bytes = unpack_ue8m0_word(words[word * self.rows + row]);
                out[row * groups + word * 4..row * groups + word * 4 + 4].copy_from_slice(&bytes);
            }
        }
        Ok(out)
    }
}

/// Stacks expert parts along the row axis, as `linear1` stacks `w1` and `w3`.
///
/// All parts must share `cols` (the `k` dim); the result's `rows` is the sum, so
/// `[2304, 5120] + [2304, 5120] -> [4608, 5120]`, which is the `n` of
/// `experts.linear1` (`containers.py:88-96`).
pub fn stack_rows(parts: &[&ExpertWeight]) -> Result<ExpertWeight, String> {
    let Some(first) = parts.first() else {
        return Err("no expert part to stack".to_string());
    };
    let cols = first.cols;
    let mut packed = Vec::new();
    let mut scales = Vec::new();
    let mut rows = 0usize;
    for part in parts {
        if part.cols != cols {
            return Err(format!("stack column mismatch: {} vs {cols}", part.cols));
        }
        rows += part.rows;
        packed.extend_from_slice(&part.packed);
        scales.extend_from_slice(&part.scales);
    }
    ExpertWeight::from_parts(rows, cols, packed, scales)
}

/// Decoded E2M1 magnitude threshold used by the block-tightness invariant:
/// with `round_sf` the block amax maps to a code in `(max/2, max]`.
pub fn tight_code_range(max_value: f32) -> (f32, f32) {
    (max_value / 2.0, max_value)
}

/// Largest power-of-two scale that keeps a block inside the E2M1 range.
pub fn expert_scale_for_amax(amax: f32) -> u8 {
    crate::fp4::ue8m0_ceil(amax / crate::fp4::E2M1_MAX)
}

/// `2^e` re-export so callers do not depend on `fp4::pow2` directly.
pub fn scale_value(byte: u8) -> f32 {
    pow2(byte as i32 - 127)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn synthetic_matrix(rows: usize, cols: usize) -> Vec<u8> {
        (0..rows * cols).map(|index| (index % 251) as u8).collect()
    }

    #[test]
    fn q_b_permutation_is_a_bijection_with_an_exact_inverse() {
        let (h_q, d_q) = (64usize, 512usize);
        let perm = q_b_permutation(h_q, d_q);
        assert_eq!(perm.len(), 32768);
        let unique: BTreeSet<usize> = perm.iter().copied().collect();
        assert_eq!(unique.len(), 32768, "not a bijection");
        let inverse = invert_permutation(&perm);
        // The first 16 rows of head 0 stay first: d in 0..16 -> dest d.
        assert_eq!(&perm[0..16], &(0..16).collect::<Vec<_>>()[..]);
        // d = 16 (chunk 1, within 0) moves to the start of chunk-1's block.
        assert_eq!(perm[16], 1024);
        // head 1, d = 0 -> dest 16.
        assert_eq!(perm[512], 16);
        // Round trip on a real-shaped matrix.
        let cols = 1280usize;
        let data = synthetic_matrix(32768, cols);
        let permuted = permute_rows(&data, cols, &perm);
        let restored = permute_rows(&permuted, cols, &inverse);
        assert_eq!(restored, data);
        assert_ne!(permuted, data, "permutation did nothing");
    }

    /// Deterministic bytes with no short period: a permutation that copied the
    /// wrong segment must change them.
    fn synthetic_bytes(len: usize) -> Vec<u8> {
        let mut state = 0x1234_5678u32;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u8
            })
            .collect()
    }

    /// The reference is the shipped definition, element by element: the row map
    /// applied to one two-byte row at a time. The new function must reproduce it
    /// byte for byte on the real geometry (512 tokens, 64 heads, 512 head dim,
    /// 33,554,432 bytes), not on a small stand-in.
    #[test]
    fn segment_q_b_permutation_matches_the_elementwise_definition_on_the_real_layout() {
        let (h_q, d_q, tokens) = (64usize, 512usize, 512usize);
        let bytes = synthetic_bytes(tokens * h_q * d_q * 2);
        assert_eq!(bytes.len(), 33_554_432, "the real prefill layout is 32 MiB");
        let segments = permute_q_b_segments(&bytes, h_q, d_q).expect("the real geometry is valid");

        let row_map = q_b_permutation(h_q, d_q);
        let mut elementwise = vec![0u8; bytes.len()];
        for token in 0..tokens {
            let base = token * h_q * d_q * 2;
            for (from, to) in row_map.iter().copied().enumerate() {
                let from = base + from * 2;
                let to = base + to * 2;
                elementwise[to..to + 2].copy_from_slice(&bytes[from..from + 2]);
            }
        }

        let mut differing = 0usize;
        let mut first_mismatch: Option<usize> = None;
        for (offset, (new, old)) in segments.iter().zip(elementwise.iter()).enumerate() {
            if new != old {
                differing += 1;
                if first_mismatch.is_none() {
                    first_mismatch = Some(offset);
                }
            }
        }
        println!(
            "Q-B-PERMUTE tokens={tokens} heads={h_q} head_dim={d_q} bytes={} segments={} \
             differing_bytes={differing} first_mismatch={first_mismatch:?}",
            bytes.len(),
            tokens * h_q * (d_q / 16)
        );
        assert_eq!(
            differing, 0,
            "the 32-byte segment permutation differs from the element-wise definition at \
             {differing} bytes, first at {first_mismatch:?}"
        );
        assert_eq!(segments.len(), elementwise.len(), "the permutation changed the byte count");
    }

    #[test]
    fn segment_q_b_permutation_refuses_a_partial_token() {
        let err = permute_q_b_segments(&[0u8; 30], 64, 512).expect_err("30 bytes is not a token");
        assert!(err.contains("not a whole number"), "unexpected: {err}");
        let err = permute_q_b_segments(&[0u8; 64], 64, 500).expect_err("500 is not 16-aligned");
        assert!(err.contains("multiple of the 16-row segment"), "unexpected: {err}");
    }

    #[test]
    fn q_b_segment_inverse_restores_the_forward_bytes() {
        // The tap path runs this inverse on the two tap layers; a wrong index
        // would make O0 compare a permuted tap against an HF-order reference.
        for (h_q, d_q, tokens) in [(2usize, 32usize, 3usize), (4, 64, 2), (64, 512, 2)] {
            let bytes: Vec<u8> = (0..tokens * h_q * d_q * 2)
                .map(|index| ((index * 37 + index / 32) % 251) as u8)
                .collect();
            let permuted =
                permute_q_b_segments(&bytes, h_q, d_q).expect("the geometry is valid");
            let restored =
                unpermute_q_b_segments(&permuted, h_q, d_q).expect("the geometry is valid");
            assert_eq!(restored, bytes, "{h_q}x{d_q} x {tokens} tokens");
            assert_ne!(permuted, bytes, "the permutation must change the bytes");
        }
    }

    #[test]
    fn wv_chunk_transpose_inverts_itself() {
        let (group_size, d_o) = (8usize, 512usize);
        let forward = wv_chunk_forward(group_size, d_o);
        let inverse = wv_chunk_inverse(group_size, d_o);
        assert_eq!(forward.len(), 128);
        assert_eq!(invert_permutation(&forward), inverse);
        let cols = 4096usize;
        let data = synthetic_matrix(8192, cols);
        let permuted = permute_chunks(&data, cols, &forward);
        let restored = permute_chunks(&permuted, cols, &inverse);
        assert_eq!(restored, data);
        assert_ne!(permuted, data);
        // chunk 1 of head 0 (offset 32) -> chunk 0 of head 1 (offset 8*32).
        assert_eq!(forward[1], 8);
    }

    #[test]
    fn wv_einsum_view_matches_the_contract_triple() {
        let view = wv_einsum_view(8192, 4096, 8, 1024, 64, 512).unwrap();
        assert_eq!(view, (8, 1024, 4096));
        assert_eq!(view.0 * view.1 * view.2, 8192 * 4096, "view must be lossless");
        assert!(wv_einsum_view(8192, 4095, 8, 1024, 64, 512).is_err());
        assert!(wv_einsum_view(8191, 4096, 8, 1024, 64, 512).is_err());
    }

    #[test]
    fn mega_moe_scale_packing_round_trips() {
        let rows = 3usize;
        let cols = 256usize;
        let packed: Vec<u8> = (0..rows * cols / 2).map(|index| (index % 256) as u8).collect();
        let scales: Vec<u8> = (0..rows * cols / 32).map(|index| (120 + index % 8) as u8).collect();
        let weight = ExpertWeight::from_parts(rows, cols, packed.clone(), scales.clone()).unwrap();
        let words = weight.mega_moe_scales();
        assert_eq!(words.len(), (cols / 128) * rows);
        assert_eq!(weight.scales_from_mega_moe(&words).unwrap(), scales);
        // Byte j of the word is group 4*word + j: check the first word by hand.
        let first = words[0];
        assert_eq!(unpack_ue8m0_word(first), [scales[0], scales[1], scales[2], scales[3]]);
        // `rows` is the contiguous axis: word `rows` holds groups 4..8 of row 0.
        assert_eq!(unpack_ue8m0_word(words[rows])[0], scales[4]);
        // w1 || w3 stacking doubles the row count and keeps `k`.
        let mut other = weight.clone();
        other.packed = vec![1u8; rows * cols / 2];
        other.scales = vec![121u8; rows * cols / 32];
        let stacked = stack_rows(&[&weight, &other]).unwrap();
        assert_eq!((stacked.rows, stacked.cols), (2 * rows, cols));
        assert_eq!(stacked.packed.len(), 2 * rows * cols / 2);
        assert_eq!(&stacked.packed[rows * cols / 2..rows * cols / 2 + 4], &[1u8; 4]);
    }

    #[test]
    fn expert_weight_validates_its_header_shape() {
        // The real expert slices: w1/w3 [2304, 2560] I8 + [2304,160]; w2 [5120,1152] + [5120,72].
        let gate = ExpertWeight::from_parts(
            2304,
            5120,
            vec![0u8; 2304 * 2560],
            vec![127u8; 2304 * 160],
        )
        .unwrap();
        assert_eq!(gate.value(0, 0), 0.0);
        let down = ExpertWeight::from_parts(
            5120,
            2304,
            vec![0u8; 5120 * 1152],
            vec![127u8; 5120 * 72],
        )
        .unwrap();
        assert_eq!(down.packed.len(), 5120 * 1152);
        assert!(ExpertWeight::from_parts(2304, 5120, vec![0; 10], vec![0; 2304 * 160]).is_err());
        assert!(ExpertWeight::from_parts(2304, 5120, vec![0; 2304 * 2560], vec![0; 10]).is_err());
    }

    #[test]
    fn q_b_proj_layout_matches_the_row_map_and_the_block_table() {
        for (h_q, d_q, k) in [(64usize, 512usize, 1280usize), (2, 32, 128), (4, 64, 256)] {
            let rows = h_q * d_q;
            let groups = k / 32;
            let blocks = rows / 32;
            let mut weight = vec![0u8; rows * k];
            for row in 0..rows {
                for col in 0..k {
                    weight[row * k + col] = ((row * 31 + col * 7) % 251) as u8;
                }
            }
            // Distinct block scales, so a word copied from the wrong source
            // block cannot coincide with the right one.
            let sf: Vec<u8> = (0..blocks * groups)
                .map(|index| (100 + (index * 3) % 100) as u8)
                .collect();
            let (permuted, words) =
                q_b_proj_layout(&weight, &sf, h_q, d_q, k).expect("the geometry is valid");

            let map = q_b_permutation(h_q, d_q);
            assert_eq!(permuted, permute_rows(&weight, k, &map), "weight rows {h_q}x{d_q}");

            // The destination word table is the source block table expanded and
            // then moved by the same row map. Check every byte, not a sample.
            let expanded =
                crate::moe_layout::SharedBlockSf::expand_rows(rows, k, &sf).expect("expansion");
            let aligned = crate::moe_layout::align(rows, 4);
            let words_per_row = k / 128;
            assert_eq!(words.len(), words_per_row * aligned * 4);
            for source in 0..rows {
                let dest = map[source];
                for word in 0..words_per_row {
                    let at = (word * aligned + dest) * 4;
                    let packed = u32::from_le_bytes([
                        words[at],
                        words[at + 1],
                        words[at + 2],
                        words[at + 3],
                    ]);
                    assert_eq!(
                        packed, expanded.rows[source * words_per_row + word],
                        "word {word} of source row {source} -> dest {dest}"
                    );
                    for group in 0..4 {
                        let got = ((packed >> (8 * group)) & 0xff) as u8;
                        assert_eq!(
                            got,
                            sf[(source / 32) * groups + word * 4 + group],
                            "scale byte {group} of word {word}, source row {source}, dest {dest}"
                        );
                    }
                }
            }

            // The boundary this item is about: every destination 32-row block
            // draws from more than one source 32-row block. If the row map were
            // applied to the block table instead of to the expanded rows, this
            // is the assertion that would fail.
            let mut split_blocks = 0usize;
            let inverse = invert_permutation(&map);
            for dest_block in 0..blocks {
                let sources: BTreeSet<usize> = (dest_block * 32..(dest_block + 1) * 32)
                    .map(|dest| inverse[dest] / 32)
                    .collect();
                if sources.len() > 1 {
                    split_blocks += 1;
                }
            }
            assert_eq!(
                split_blocks, blocks,
                "every destination block should draw from two source blocks at {h_q}x{d_q}"
            );
        }
    }

    #[test]
    fn q_b_layout_row_map_is_the_shipped_segment_permutation() {
        // The per-layer activation permutation the load-time weight move
        // replaces is `permute_q_b_segments`; the two must be the same map on
        // the same bytes. A one-token bf16 row is 2*rows bytes, so the test
        // also covers the 16-row boundary where d/16 changes the destination
        // block.
        for (h_q, d_q) in [(2usize, 32usize), (4, 64), (64, 512)] {
            let rows = h_q * d_q;
            let bytes: Vec<u8> = (0..rows * 2)
                .map(|index| ((index * 37 + index / 32) % 251) as u8)
                .collect();
            let segments = permute_q_b_segments(&bytes, h_q, d_q).expect("valid segments");
            let rows_permuted = permute_rows(&bytes, 2, &q_b_permutation(h_q, d_q));
            assert_eq!(segments, rows_permuted, "{h_q}x{d_q}");
            assert_eq!(
                q_b_unpermute(&segments, 2, h_q, d_q),
                bytes,
                "the inverse row map must restore {h_q}x{d_q}"
            );
        }
    }

    #[test]
    fn q_b_proj_layout_refuses_a_mismatched_source() {
        let sf = vec![127u8; (64 / 32) * (128 / 32)];
        let err = q_b_proj_layout(&vec![0u8; 64 * 128 - 1], &sf, 2, 32, 128)
            .expect_err("a short weight is not a weight");
        assert!(err.contains("expected"), "unexpected: {err}");
        let err = q_b_proj_layout(&vec![0u8; 64 * 160], &sf, 2, 32, 160)
            .expect_err("160 is not 128-aligned");
        assert!(err.contains("multiple of 128"), "unexpected: {err}");
        let err = q_b_proj_layout(&vec![0u8; 64 * 128], &sf, 2, 30, 128)
            .expect_err("30 is not a 16-row multiple");
        assert!(err.contains("16-row"), "unexpected: {err}");
        let err = q_b_proj_layout(&vec![0u8; 64 * 128], &sf[..1], 2, 32, 128)
            .expect_err("a truncated block table is not a block table");
        assert!(err.contains("block scale bytes"), "unexpected: {err}");
    }

    /// The vendor kernel's index recipe, transcribed from
    /// `permute_q_b_proj/kernel.cu:25-27`: source row `r = h*d_q + d` lands at
    /// `(d % 16) + h*16 + (d/16)*(h_q*16)`.
    fn vendor_permuted_row(source: usize, h_q: usize, d_q: usize) -> usize {
        let head = source / d_q;
        let dim = source % d_q;
        (dim % 16) + head * 16 + (dim / 16) * (h_q * 16)
    }

    /// The device permute's recipe against the host layout, on both tables.
    ///
    /// The kernel is not run here (no device in this build): this applies its
    /// two copies - a whole weight row and one `int32` word per K-word - to host
    /// memory and compares every byte with [`q_b_proj_layout`]. The device run
    /// repeats the comparison with the compiled kernel; this test is what makes
    /// the index recipe and the host map agree before that run.
    #[test]
    #[ignore = "one-off cost measurement for the D3b load prediction"]
    fn q_b_layout_cost_measurement() {
        let (h_q, d_q, k) = (64usize, 512usize, 1280usize);
        let rows = h_q * d_q;
        let weight: Vec<u8> = (0..rows * k).map(|i| (i % 251) as u8).collect();
        let sf: Vec<u8> = (0..(rows / 32) * (k / 32)).map(|i| (i % 200 + 1) as u8).collect();
        let layers = 40usize;
        let map = q_b_permutation(h_q, d_q);
        let _ = q_b_proj_layout(&weight, &sf, h_q, d_q, k).unwrap();
        let _ = q_b_word_table(&sf, h_q, d_q, k).unwrap();
        let _ = permute_rows(&weight, k, &map);

        let t = std::time::Instant::now();
        for _ in 0..layers {
            let _ = q_b_proj_layout(&weight, &sf, h_q, d_q, k).unwrap();
        }
        let full = t.elapsed();

        let t = std::time::Instant::now();
        for _ in 0..layers {
            let _ = q_b_word_table(&sf, h_q, d_q, k).unwrap();
        }
        let expand = t.elapsed();

        let t = std::time::Instant::now();
        for _ in 0..layers {
            let _ = permute_rows(&weight, k, &map);
        }
        let row_move = t.elapsed();

        println!(
            "QB-COST layers={layers} full_ms={:.1} word_table_ms={:.1} row_move_ms={:.1} \
             row_move_share={:.1}%",
            full.as_secs_f64() * 1e3,
            expand.as_secs_f64() * 1e3,
            row_move.as_secs_f64() * 1e3,
            row_move.as_secs_f64() / full.as_secs_f64() * 100.0
        );
    }

    #[test]
    fn the_vendor_kernel_recipe_reproduces_the_host_layout_bytes() {
        for (h_q, d_q, k) in [(8usize, 32usize, 256usize), (2, 32, 128), (4, 64, 256)] {
            let rows = h_q * d_q;
            let weight: Vec<u8> =
                (0..rows * k).map(|i| ((i * 17 + i / 32) % 251) as u8).collect();
            let sf: Vec<u8> = (0..(rows / 32) * (k / 32))
                .map(|i| (100 + (i * 7) % 100) as u8)
                .collect();
            let (layout_weight, layout_words) =
                q_b_proj_layout(&weight, &sf, h_q, d_q, k).expect("the layout");
            let source_words = q_b_word_table(&sf, h_q, d_q, k).expect("the source word table");

            let mut kernel_weight = vec![0u8; weight.len()];
            for source in 0..rows {
                let dest = vendor_permuted_row(source, h_q, d_q);
                kernel_weight[dest * k..(dest + 1) * k]
                    .copy_from_slice(&weight[source * k..(source + 1) * k]);
            }
            assert_eq!(kernel_weight, layout_weight, "weight rows at {h_q}x{d_q}");

            let aligned = crate::moe_layout::align(rows, 4);
            let words = k / 128;
            assert_eq!(source_words.len(), words * aligned * 4);
            let mut kernel_words = vec![0u8; source_words.len()];
            for source in 0..rows {
                let dest = vendor_permuted_row(source, h_q, d_q);
                for word in 0..words {
                    let from = (word * aligned + source) * 4;
                    let to = (word * aligned + dest) * 4;
                    kernel_words[to..to + 4].copy_from_slice(&source_words[from..from + 4]);
                }
            }
            assert_eq!(kernel_words, layout_words, "word rows at {h_q}x{d_q}");

            let map = q_b_permutation(h_q, d_q);
            let recipe: Vec<usize> = (0..rows).map(|r| vendor_permuted_row(r, h_q, d_q)).collect();
            assert_eq!(map, recipe, "the host map is the kernel recipe at {h_q}x{d_q}");
        }
    }

    /// The kernel's scale input is the source-order expansion; the layout is
    /// that table with the row map applied.
    #[test]
    fn the_word_table_is_the_source_order_expansion_the_kernel_moves() {
        let (h_q, d_q, k) = (4usize, 64usize, 256usize);
        let rows = h_q * d_q;
        let weight = vec![0u8; rows * k];
        let sf: Vec<u8> = (0..(rows / 32) * (k / 32)).map(|i| (90 + i % 30) as u8).collect();
        let source = q_b_word_table(&sf, h_q, d_q, k).expect("the source word table");
        let (_, moved) = q_b_proj_layout(&weight, &sf, h_q, d_q, k).expect("the layout");
        let aligned = crate::moe_layout::align(rows, 4);
        let words = k / 128;
        let map = q_b_permutation(h_q, d_q);
        for row in 0..rows {
            let dest = map[row];
            for word in 0..words {
                let from = (word * aligned + row) * 4;
                let to = (word * aligned + dest) * 4;
                assert_eq!(
                    &source[from..from + 4],
                    &moved[to..to + 4],
                    "row {row} -> {dest}, word {word}"
                );
            }
        }
        assert_ne!(source, moved, "the permutation must actually move rows");

        assert!(q_b_word_table(&sf, 2, 30, 128).unwrap_err().contains("16-row"));
        assert!(q_b_word_table(&sf, 2, 32, 160).unwrap_err().contains("multiple of 128"));
        assert!(q_b_word_table(&sf[..1], 2, 32, 128)
            .unwrap_err()
            .contains("block scale bytes"));
    }
}

/// MN-major, TMA-aligned, `int32`-packed block-scale tensor for a dense weight.
///
/// The layer's GEMM reads the `B`-operand scale factors `MN`-major with stride 1
/// over `mn` and four UE8M0 bytes per `int32`
/// (`vendor/FlashMLA/.../permute_q_b_proj/kernel.cu:44-51` copies one `int32`
/// per four 32-value groups, and the API asserts `stride(0) == 1` at
/// `csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp:448-450`). This is the same
/// `get_mn_major_tma_aligned_packed_ue8m0_tensor` shape DeepGEMM builds
/// (`vendor/DeepGEMM/csrc/apis/layout.hpp:59-70`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MnMajorPackedSf {
    /// Row count rounded up so `16`-byte TMA rows are integral.
    pub padded_rows: usize,
    /// Words per row: `cols / 32 / 4`.
    pub words_per_row: usize,
    /// `words_per_row * padded_rows` little-endian words.
    pub words: Vec<u32>,
}

impl MnMajorPackedSf {
    /// Regroups a row-major `[mn, groups]` UE8M0 tensor.
    ///
    /// `mn` is the *scale tensor's* row count, i.e. `weight_rows / gran_mn`
    /// (`gran_mn` is 32 for a dense `32x32` weight and 1 for an expert's `1x32`
    /// scales), and `groups == weight_cols / gran_k`.
    pub fn from_row_major(mn: usize, groups: usize, sf: &[u8]) -> Result<Self, String> {
        if groups % 4 != 0 {
            return Err(format!("{groups} 32-value groups, need a multiple of 4 for int32 words"));
        }
        if sf.len() != mn * groups {
            return Err(format!("sf bytes {} != mn*groups {}", sf.len(), mn * groups));
        }
        let padded_rows = mn.div_ceil(4) * 4;
        let words_per_row = groups / 4;
        let mut words = vec![0u32; words_per_row * padded_rows];
        for row in 0..mn {
            for word in 0..words_per_row {
                let base = row * groups + word * 4;
                words[word * padded_rows + row] = pack_ue8m0_word([
                    sf[base],
                    sf[base + 1],
                    sf[base + 2],
                    sf[base + 3],
                ]);
            }
        }
        Ok(Self { padded_rows, words_per_row, words })
    }

    /// Rebuilds the row-major checkpoint order (padding rows are dropped).
    pub fn to_row_major(&self, mn: usize, groups: usize) -> Vec<u8> {
        let mut out = vec![0u8; mn * groups];
        for row in 0..mn {
            for word in 0..self.words_per_row {
                let bytes = unpack_ue8m0_word(self.words[word * self.padded_rows + row]);
                out[row * groups + word * 4..row * groups + word * 4 + 4].copy_from_slice(&bytes);
            }
        }
        out
    }

    /// Bytes the layer must hold for this scale tensor.
    pub fn bytes(&self) -> usize {
        self.words.len() * 4
    }
}

/// Expands `mn`-blocked scales to one scale per row (`repeat_interleave` over `mn`).
///
/// The layer's per-row layouts need this before a row permutation can move
/// scales with their weights: `_init_wv_o_proj` does
/// `wv_sf.repeat_interleave(gran, dim=1)`
/// (`deepinfer/model_executor/models/v4_modules/attn.py:143-146`), and the
/// `q_b` permutation kernel indexes one scale per source *row*
/// (`.../permute_q_b_proj/kernel.cu:48-51`), which only exists after the same
/// expansion. Rows are replicated, so the transform loses no information about
/// the block scales; the inverse check is "every block of `gran` rows is
/// constant and equals the stored block scale".
pub fn expand_mn_block_scales(mn_blocks: usize, gran_mn: usize, groups: usize, sf: &[u8]) -> Vec<u8> {
    assert_eq!(sf.len(), mn_blocks * groups, "scale tensor length mismatch");
    let mut out = Vec::with_capacity(mn_blocks * gran_mn * groups);
    for block in 0..mn_blocks {
        for _ in 0..gran_mn {
            out.extend_from_slice(&sf[block * groups..(block + 1) * groups]);
        }
    }
    out
}

/// Inverse of [`expand_mn_block_scales`]: keeps the first row of each block and
/// reports whether every block was constant.
pub fn collapse_mn_block_scales(
    rows: usize,
    gran_mn: usize,
    groups: usize,
    sf: &[u8],
) -> Result<Vec<u8>, String> {
    if sf.len() != rows * groups {
        return Err(format!("expanded scale bytes {} != rows*groups {}", sf.len(), rows * groups));
    }
    if rows % gran_mn != 0 {
        return Err(format!("{rows} rows is not a multiple of gran_mn={gran_mn}"));
    }
    let mut out = Vec::with_capacity((rows / gran_mn) * groups);
    for block in 0..rows / gran_mn {
        let first = &sf[block * gran_mn * groups..(block * gran_mn + 1) * groups];
        for row in 1..gran_mn {
            let other = &sf[(block * gran_mn + row) * groups..(block * gran_mn + row + 1) * groups];
            if other != first {
                return Err(format!("row {} of block {block} is not a repeat of the block scale", row));
            }
        }
        out.extend_from_slice(first);
    }
    Ok(out)
}
