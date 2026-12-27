//! The DSA indexer heads' RoPE half, moved to the front at load.
//!
//! Hy4f's checkpoint stores each 128-dim head of the indexer as `[content (64) | rope (64)]`, the
//! rope half in interleaved pairs. This holds for the query projection `indexer.wq_b` (one head per
//! `index_head_dim` rows, `index_n_heads` heads), the key projection `indexer.wk` (one head) and the
//! key LayerNorm `indexer.k_norm` (weight and bias, one head). The indexer kernels this engine runs
//! rotate the **first** `qk_rope_head_dim` dims of each head (rope-first), as do SGLang's.
//!
//! SGLang reconciles the two at load: `permute_hyv4_indexer_weight`
//! (python/sglang/srt/models/hunyuan_v4.py, applied to every checkpoint tensor it loads) puts, per
//! head, the last `qk_rope_head_dim` rows before the others, so its rope-first kernels rotate the
//! checkpoint's dims 64..127. vLLM rotates dims 64..127 in place instead. The loader does what SGLang
//! does ([`IndexerLayout::apply`], called by `Model`'s readers), for every layer with an indexer,
//! the MTP layer's included: the rule is by tensor name, as SGLang's is.
//!
//! The permutation stays inside each head, and LayerNorm is invariant under it (mean and variance
//! over the head, and the weight and bias move with their dims), so only the RoPE placement
//! changes. A block-scale tensor whose rows each cover whole heads is unchanged (SGLang returns it
//! as is, after the same alignment check). The load-time BF16 -> FP8 cast (`weights::cast`) commutes
//! with the permutation: its blocks are 128 x 128 (`hy4f_kernels::fp8::FP8_BLOCK`), so each 128-row
//! head is exactly one row block, whose amax, and so whose scale, the permutation does not change,
//! and every element is quantized on its own against that scale. The loader still permutes the BF16
//! rows before the cast, as SGLang permutes the checkpoint tensor, so the equivalence is not relied
//! on; the tests below check it.
//!
//! English-only code (gate: scripts/check-code-english.sh).

use crate::{Error, Result};

/// How many indexer heads of rows the tensor `name` holds, by SGLang's name test: every head for
/// the query projection `wq_b`, one for the key projection `wk` and the key LayerNorm `k_norm`
/// (weight and bias); `None` for any other tensor. A `.weight_scale` sibling matches with its
/// weight, as in SGLang.
pub fn rope_groups(name: &str, heads: usize) -> Option<usize> {
    if name.contains(".self_attn.indexer.wq_b.") {
        Some(heads)
    } else if name.contains(".self_attn.indexer.wk.") || name.contains(".self_attn.indexer.k_norm.") {
        Some(1)
    } else {
        None
    }
}

/// The indexer's head geometry, from config.json (`index_n_heads`, `index_head_dim`,
/// `qk_rope_head_dim`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexerLayout {
    heads: usize,
    head_dim: usize,
    rope_dim: usize,
}

impl IndexerLayout {
    pub fn new(heads: u32, head_dim: u32, rope_dim: u32) -> Result<Self> {
        if heads == 0 || rope_dim == 0 || rope_dim >= head_dim {
            return Err(Error::new(format!(
                "indexer layout: index_n_heads={heads}, index_head_dim={head_dim} and \
                 qk_rope_head_dim={rope_dim} do not describe heads with a rope part and a content part"
            )));
        }
        Ok(Self { heads: heads as usize, head_dim: head_dim as usize, rope_dim: rope_dim as usize })
    }

    /// See [`rope_groups`].
    pub fn groups(&self, name: &str) -> Option<usize> {
        rope_groups(name, self.heads)
    }

    /// `raw`, the bytes of the checkpoint tensor `name` (row-major, `rows` = its first dimension),
    /// as the indexer kernels read them. For a tensor [`rope_groups`] names with `rows` equal to its
    /// heads times `index_head_dim`: per head, the last `qk_rope_head_dim` rows, then the others (each
    /// row moves whole, whatever its element type). For such a tensor with fewer rows (a block
    /// scale): unchanged when each of its rows covers whole heads, refused otherwise. Any other
    /// tensor: unchanged.
    pub fn apply(&self, name: &str, rows: usize, raw: Vec<u8>) -> Result<Vec<u8>> {
        let Some(groups) = self.groups(name) else {
            return Ok(raw);
        };
        let want = groups * self.head_dim;
        if rows != want {
            if rows == 0 || !want.is_multiple_of(rows) || !(want / rows).is_multiple_of(self.head_dim) {
                return Err(Error::new(format!(
                    "indexer layout: {name}: {rows} scale rows for {want} indexer rows do not align \
                     with index_head_dim={}",
                    self.head_dim
                )));
            }
            return Ok(raw);
        }
        if raw.is_empty() || !raw.len().is_multiple_of(rows) {
            return Err(Error::new(format!(
                "indexer layout: {name}: {} bytes are not {rows} whole rows",
                raw.len()
            )));
        }
        let row = raw.len() / rows;
        let content = (self.head_dim - self.rope_dim) * row;
        let mut out = Vec::with_capacity(raw.len());
        for head in raw.chunks_exact(self.head_dim * row) {
            out.extend_from_slice(&head[content..]);
            out.extend_from_slice(&head[..content]);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::cast::cast_bf16_to_fp8;
    use hy4f_kernels::dequant::f32_to_bf16_rne;

    /// The golden orders below are SGLang's own: `permute_hyv4_indexer_weight` of
    /// python/sglang/srt/models/hunyuan_v4.py at the pinned SGLang commit (source sha256
    /// b4774e916ab0b483...), executed by scripts/hy4f/indexer-layout-oracle.py on tensors whose row
    /// r holds the number r; each list names, for each output row, the input row it came from.
    const SMALL_HEADS: [u32; 3] = [3, 8, 3]; // index_n_heads, index_head_dim, qk_rope_head_dim
    const SMALL_WQ_B: [usize; 24] =
        [5, 6, 7, 0, 1, 2, 3, 4, 13, 14, 15, 8, 9, 10, 11, 12, 21, 22, 23, 16, 17, 18, 19, 20];
    const SMALL_ONE_HEAD: [usize; 8] = [5, 6, 7, 0, 1, 2, 3, 4];
    /// SGLang's order for Hy4f's own query projection (32 heads of 128, rope 64; 4096 rows): FNV-1a 64
    /// of the u32 list, little endian.
    const HY4F_WQ_B_ORDER_FNV: u64 = 1_479_106_099_558_798_117;
    const P: &str = "model.layers.5.self_attn.indexer";

    fn layout(g: [u32; 3]) -> IndexerLayout {
        IndexerLayout::new(g[0], g[1], g[2]).unwrap()
    }

    /// A tensor of `rows` rows of `row_bytes` bytes, every byte of row r encoding r (u32, little
    /// endian, repeated), so the output names its source rows.
    fn numbered(rows: usize, row_bytes: usize) -> Vec<u8> {
        (0..rows)
            .flat_map(|r| (r as u32).to_le_bytes().into_iter().cycle().take(row_bytes))
            .collect()
    }

    fn order(raw: &[u8], rows: usize) -> Vec<usize> {
        let row = raw.len() / rows;
        raw.chunks_exact(row)
            .map(|r| {
                assert!(row < 4 || r.chunks(4).all(|c| c == &r[..c.len()]), "a row moved whole");
                let mut b = [0u8; 4];
                let n = row.min(4);
                b[..n].copy_from_slice(&r[..n]);
                u32::from_le_bytes(b) as usize
            })
            .collect()
    }

    fn fnv1a64_u32(values: &[usize]) -> u64 {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for v in values {
            for b in (*v as u32).to_le_bytes() {
                h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3);
            }
        }
        h
    }

    #[test]
    fn bf16_rows_move_like_sglangs_permutation() {
        let l = layout(SMALL_HEADS);
        // BF16 rows: wq_b [24, 2] (4 bytes a row), wk [8, 2], k_norm weight and bias [8] (2 bytes).
        for (name, rows, row_bytes, want) in [
            (format!("{P}.wq_b.weight"), 24, 4, &SMALL_WQ_B[..]),
            (format!("{P}.wk.weight"), 8, 4, &SMALL_ONE_HEAD[..]),
            (format!("{P}.k_norm.weight"), 8, 2, &SMALL_ONE_HEAD[..]),
            (format!("{P}.k_norm.bias"), 8, 2, &SMALL_ONE_HEAD[..]),
            // The rule is by name: the MTP layer's indexer is covered as well.
            ("model.layers.78.self_attn.indexer.wk.weight".to_string(), 8, 4, &SMALL_ONE_HEAD[..]),
        ] {
            let out = l.apply(&name, rows, numbered(rows, row_bytes)).unwrap();
            assert_eq!(order(&out, rows), want, "{name}");
        }
        // A tensor the rule does not name is returned as it is.
        let gate = numbered(3, 4);
        assert_eq!(l.apply(&format!("{P}.weights_proj.weight"), 3, gate.clone()).unwrap(), gate);
        let q = numbered(24, 4);
        assert_eq!(l.apply("model.layers.5.self_attn.q_b_proj.weight", 24, q.clone()).unwrap(), q);
    }

    #[test]
    fn hy4f_geometry_matches_sglangs_order() {
        let l = IndexerLayout::new(32, 128, 64).unwrap();
        let out = l.apply(&format!("{P}.wq_b.weight"), 4096, numbered(4096, 4)).unwrap();
        let got = order(&out, 4096);
        assert_eq!(fnv1a64_u32(&got), HY4F_WQ_B_ORDER_FNV);
        let one_head: Vec<usize> = (64..128).chain(0..64).collect();
        assert_eq!(got[..128], one_head[..]);
        assert_eq!(&got[4094..], &[4030, 4031]);
        for name in [format!("{P}.wk.weight"), format!("{P}.k_norm.bias")] {
            let out = l.apply(&name, 128, numbered(128, 2)).unwrap();
            assert_eq!(order(&out, 128), one_head, "{name}");
        }
    }

    #[test]
    fn fp8_rows_move_and_head_aligned_block_scales_stay() {
        let l = layout(SMALL_HEADS);
        // FP8 weight rows (1 byte an element, 2 columns).
        let w = numbered(24, 2);
        assert_eq!(order(&l.apply(&format!("{P}.wq_b.weight"), 24, w).unwrap(), 24), SMALL_WQ_B);
        // A scale row per head: unchanged (SGLang returns the same tensor).
        let s = numbered(3, 4);
        assert_eq!(l.apply(&format!("{P}.wq_b.weight_scale"), 3, s.clone()).unwrap(), s);
        // A scale per weight row is permuted with the rows.
        let s = numbered(24, 4);
        assert_eq!(order(&l.apply(&format!("{P}.wq_b.weight_scale"), 24, s).unwrap(), 24), SMALL_WQ_B);
        // Hy4f's [32, 16] block grid of wq_b: unchanged.
        let hy4f = IndexerLayout::new(32, 128, 64).unwrap();
        let grid = numbered(32, 64);
        assert_eq!(hy4f.apply(&format!("{P}.wq_b.weight_scale"), 32, grid.clone()).unwrap(), grid);
        // Scale rows that split a head are refused, with SGLang's wording.
        let e = l.apply(&format!("{P}.wq_b.weight_scale"), 2, numbered(2, 4)).unwrap_err().to_string();
        assert!(
            e.contains("2 scale rows for 24 indexer rows do not align with index_head_dim=8"),
            "{e}"
        );
        let e = l.apply(&format!("{P}.wk.weight_scale"), 3, numbered(3, 4)).unwrap_err().to_string();
        assert!(e.contains("3 scale rows for 8 indexer rows do not align with index_head_dim=8"), "{e}");
    }

    /// BF16 `[rows, k]` bytes whose magnitude grows with the row (every 32 rows) and the column
    /// block, so the 128 x 128 blocks of the cast have different scales and a row that moves to
    /// another block changes that block's scale.
    fn bf16_rows(rows: usize, k: usize) -> Vec<u8> {
        (0..rows * k)
            .flat_map(|i| {
                let (r, c) = (i / k, i % k);
                let mag = 2f32.powi((r / 32) as i32 - 6 + (c / 128) as i32);
                let v = mag * (((i * 2_654_435_761) >> 7) % 257) as f32 / 257.0 - mag / 2.0;
                f32_to_bf16_rne(v).to_le_bytes()
            })
            .collect()
    }

    /// The FP8 path: permuting the BF16 rows before the load-time cast (what the loader does) gives
    /// the bytes SGLang's rule gives on the cast weight and its block scales (rows permuted, the
    /// head-aligned scale grid unchanged), because each 128-row head is one 128-row scale block.
    #[test]
    fn the_cast_commutes_with_the_permutation_on_128_row_heads() {
        let (heads, k) = (3usize, 320usize);
        let l = IndexerLayout::new(heads as u32, 128, 64).unwrap();
        let name = format!("{P}.wq_b.weight");
        let scale_name = format!("{P}.wq_b.weight_scale");
        let raw = bf16_rows(heads * 128, k);
        let before = cast_bf16_to_fp8(&name, &l.apply(&name, heads * 128, raw.clone()).unwrap(), heads * 128, k)
            .unwrap();
        let cast = cast_bf16_to_fp8(&name, &raw, heads * 128, k).unwrap();
        let after_weight = l.apply(&name, heads * 128, cast.weight.clone()).unwrap();
        let after_scale = l.apply(&scale_name, heads, cast.scale.clone()).unwrap();
        assert_eq!(before.weight, after_weight);
        assert_eq!(before.scale, after_scale);
        assert_eq!(before.scale, cast.scale, "the grid of a head-aligned permutation is unchanged");
        assert_ne!(before.weight, cast.weight, "the rows did move");
        // The control: heads of 96 rows straddle the 128-row blocks, and there the order matters.
        let l96 = IndexerLayout::new(4, 96, 48).unwrap();
        let raw = bf16_rows(4 * 96, k);
        let before = cast_bf16_to_fp8(&name, &l96.apply(&name, 384, raw.clone()).unwrap(), 384, k).unwrap();
        let cast = cast_bf16_to_fp8(&name, &raw, 384, k).unwrap();
        assert_ne!(before.scale, cast.scale, "a head that straddles a block moves rows across scales");
    }

    #[test]
    fn a_geometry_without_both_halves_and_a_short_tensor_are_refused() {
        assert!(IndexerLayout::new(32, 128, 128).is_err());
        assert!(IndexerLayout::new(32, 128, 0).is_err());
        assert!(IndexerLayout::new(0, 128, 64).is_err());
        let l = layout(SMALL_HEADS);
        let e = l.apply(&format!("{P}.wk.weight"), 8, vec![0u8; 7]).unwrap_err().to_string();
        assert!(e.contains("7 bytes are not 8 whole rows"), "{e}");
    }
}
