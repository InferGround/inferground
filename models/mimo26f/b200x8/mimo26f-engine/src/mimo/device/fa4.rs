//! Which FA4 forward (and combine) object SGLang 0.5.23 runs for a full-attention prefill, and with how
//! many KV splits.
//!
//! The rule is the vendored FA4 interface's `_flash_attn_fwd` (`num_splits_heuristic` and the
//! split / tile choice that follows it) for MiMo-V2.6-Flash's full-attention call: 64 query heads over 4
//! KV heads (pack GQA, G 16), head dims 192 / 128, causal, paged KV with page 128, `num_splits=0`
//! (deterministic inference off), 148 SMs, `cu_seqlens_q` set, `seqused_k` set, LSE always returned.
//! The KV length the heuristic sees is the whole paged pool (`num_pages * page_size`), because
//! `max_seqlen_k` is not passed through; the count depends on the pool, the batch and the longest query,
//! never on the context.
//!
//! The compile keys are the files of the competitor's cute_aot cache (directory
//! `27ac62400d03794341d19765b69f25c6ecd642107fe2b21facda87d92e57161a`), first 8 hex digits.

/// SMs of a B200.
pub const NUM_SMS: i64 = 148;
const TILE_M: i64 = 128;
const MAX_SPLITS: i64 = 128;

/// The forward object of a full-attention call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FwdKey {
    /// q_stage 1, tile_n 128, split.
    Ga9f634a1d,
    /// q_stage 1, tile_n 128, no split.
    Ga7e752f2e,
    /// q_stage 2, tile_n 64, split, non-TMA paged loads.
    Ga5b891df4,
    /// q_stage 2, tile_n 128, no split.
    Ga3a0449aa,
    /// Sliding window (128, 0) with the learnable sink, 64 query heads over 8 KV heads, q_stage 2, no split.
    Swa262c3e50,
    /// Sliding window (128, 0) with the learnable sink, 64 query heads over 8 KV heads, q_stage 1, no split
    /// (decode, and prefills of at most 16 tokens).
    SwaE91f90fd,
}

impl FwdKey {
    /// The object's file name in the competitor cache (`fwd/<this>.o`).
    pub fn file(self) -> &'static str {
        match self {
            FwdKey::Ga9f634a1d => "9f634a1d6d20e89b071339b32982d1f9928a1a340cafbfbc60bdabfeb1974dde",
            FwdKey::Ga7e752f2e => "7e752f2e5560aa89425b88b67602f3a187485216b730dc52e26a3561b7d4ce07",
            FwdKey::Ga5b891df4 => "5b891df4815d6815c534b9141e1f4c3a80ee866fef7d035cae10abd1cb75a647",
            FwdKey::Ga3a0449aa => "3a0449aaf159e743bb1d7c60b16c49a669c6ad014f2cfa868d0284ec4527ad80",
            FwdKey::Swa262c3e50 => "262c3e50e02e028e77f8b3a3614f18a6f3e1cf6dc02aaf7cdd2c63537b2dce8d",
            FwdKey::SwaE91f90fd => "e91f90fdc54ec802e76e3468687cd01e9ced0128b1dfc1a660a4f23a0808ec9f",
        }
    }

    pub fn split(self) -> bool {
        matches!(self, FwdKey::Ga9f634a1d | FwdKey::Ga5b891df4)
    }
}

/// The combine object (`fwd_combine/<this>.o`), chosen by `log_max_splits = max(ceil(log2 s), 5)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CombineKey {
    /// 2..=32 splits.
    C354c4977,
    /// 33..=64 splits.
    C7094b0ad,
}

impl CombineKey {
    pub fn file(self) -> &'static str {
        match self {
            CombineKey::C354c4977 => "354c4977c6ae62940db2da53267653109741b2c73c15d91a473a208c0f34f531",
            CombineKey::C7094b0ad => "7094b0ad6b14de1877389d88bfb47fd379606540b9c86cd6d80f9d8723709c8c",
        }
    }
}

/// The plan of one full-attention call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fa4Plan {
    pub fwd: FwdKey,
    pub splits: i64,
    pub combine: Option<CombineKey>,
    pub q_stage: i64,
    pub tile_n: i64,
}

fn ceil_div(a: i64, b: i64) -> i64 {
    (a + b - 1) / b
}

fn heuristic(total_mblocks: i64, n_blocks: i64) -> i64 {
    if n_blocks <= 4 || total_mblocks == 0 {
        return 1;
    }
    (NUM_SMS / total_mblocks).min(MAX_SPLITS).min(n_blocks)
}

/// The FA4 plan for a full-attention call of `batch` requests whose longest query has `max_q` tokens, over
/// a KV pool of `pool_pages` pages of 128 slots (the pool tensor's first dimension).
pub fn plan_full_attention(batch: i64, max_q: i64, pool_pages: i64) -> Fa4Plan {
    assert!(batch >= 1 && max_q >= 1 && pool_pages >= 1, "a non-empty call");
    let (q_heads, kv_heads, page) = (64i64, 4i64, 128i64);
    let g = q_heads / kv_heads;
    let packed = max_q * g;
    let q_stage = if packed > TILE_M { 2 } else { 1 };
    let m_eff = q_stage * TILE_M;
    let seqlen_k = pool_pages * page;
    let total_mblocks = batch * kv_heads * ceil_div(packed, m_eff);
    let mut tile_n = 128;
    let mut n_blocks = ceil_div(seqlen_k, tile_n);
    let mut splits = heuristic(total_mblocks, n_blocks);
    // Split KV keeps an fp32 partial output; with head dims 192 / 128 that does not fit unless the KV is
    // paged at q_stage 1, so the tile shrinks to 64 (long pools) or the split is dropped.
    if splits > 1 && q_stage != 1 {
        if n_blocks >= 64 {
            tile_n = 64;
            n_blocks = ceil_div(seqlen_k, tile_n);
            splits = heuristic(total_mblocks, n_blocks);
        } else {
            splits = 1;
        }
    }
    // The heuristic returns 0 when the m-blocks alone fill the SMs; the call then runs unsplit.
    let splits = splits.max(1);
    let fwd = match (q_stage, splits > 1) {
        (1, true) => FwdKey::Ga9f634a1d,
        (1, false) => FwdKey::Ga7e752f2e,
        (_, true) => FwdKey::Ga5b891df4,
        (_, false) => FwdKey::Ga3a0449aa,
    };
    assert!(!(fwd == FwdKey::Ga5b891df4 && tile_n != 64), "the split q_stage 2 object is the tile 64 one");
    let combine = if splits <= 1 {
        None
    } else if splits <= 32 {
        Some(CombineKey::C354c4977)
    } else {
        Some(CombineKey::C7094b0ad)
    };
    Fa4Plan { fwd, splits, combine, q_stage, tile_n }
}

/// The FA4 plan for a sliding-window call (window (128, 0), sink) of `batch` requests whose longest query
/// has `max_q` tokens, over a pool of `pool_pages` pages. The interface loads at most
/// `min(seqlen_k, 0 + 128 + 1 + tile_m)` keys per tile row on a local call, so the KV side has at most
/// three 128-key blocks and the split heuristic always returns 1; the object depends on q_stage only
/// (8 query heads per KV head, so q_stage 2 from 17 query rows, object 262c3e50; q_stage 1 below, object
/// e91f90fd, the decode object).
pub fn plan_sliding_window(batch: i64, max_q: i64, pool_pages: i64) -> Option<Fa4Plan> {
    assert!(batch >= 1 && max_q >= 1 && pool_pages >= 1, "a non-empty call");
    let (q_heads, kv_heads, page) = (64i64, 8i64, 128i64);
    let packed = max_q * (q_heads / kv_heads);
    let q_stage = if packed > TILE_M { 2 } else { 1 };
    let seqlen_k_loaded = (pool_pages * page).min(128 + 1 + TILE_M);
    let tile_n = 128;
    let total_mblocks = batch * kv_heads * ceil_div(packed, q_stage * TILE_M);
    let splits = heuristic(total_mblocks, ceil_div(seqlen_k_loaded, tile_n)).max(1);
    assert_eq!(splits, 1, "a sliding-window call never splits");
    let fwd = if q_stage == 2 { FwdKey::Swa262c3e50 } else { FwdKey::SwaE91f90fd };
    Some(Fa4Plan { fwd, splits: 1, combine: None, q_stage, tile_n })
}

/// `head_dim ** -0.5` as Python computes it for head dim 192 (`MiMoV2Attention.scaling`): the double the
/// call passes as `softmax_scale`.
pub fn softmax_scale() -> f64 {
    192f64.powf(-0.5)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The competitor's full-attention pool of the dense TP-1 reference run: 489,600 tokens plus one page.
    const POOL: i64 = (489_600 + 128) / 128;

    #[test]
    fn decode_splits_follow_the_batch_size() {
        // One request over the dense TP-1 reference pool: 148 SMs / (1 x 4 KV heads x 1 m-block) = 37.
        let p = plan_full_attention(1, 1, POOL);
        assert_eq!((p.fwd, p.splits, p.combine, p.q_stage, p.tile_n), (FwdKey::Ga9f634a1d, 37, Some(CombineKey::C7094b0ad), 1, 128));
        // The recorded decode table (q = 1): {1:37, 2:18, 4:9, 8:4, 12:3, 16:2, 24:1, 32:1}.
        for (b, s) in [(1, 37), (2, 18), (4, 9), (8, 4), (12, 3), (16, 2), (24, 1), (32, 1)] {
            let p = plan_full_attention(b, 1, 3830);
            assert_eq!(p.splits, s, "batch {b}");
            assert_eq!(p.fwd, if s > 1 { FwdKey::Ga9f634a1d } else { FwdKey::Ga7e752f2e });
        }
        assert_eq!(plan_full_attention(18, 1, 3830).splits, 2);
        assert_eq!(plan_full_attention(19, 1, 3830).splits, 1);
    }

    #[test]
    fn single_request_prefill_switches_at_289_tokens() {
        for q in [9, 67, 120, 288] {
            let p = plan_full_attention(1, q, POOL);
            assert_eq!((p.fwd, p.q_stage, p.tile_n), (FwdKey::Ga5b891df4, 2, 64), "q {q}");
            assert_eq!(p.splits, 148 / (4 * ceil_div(q, 16)));
            assert!(p.splits > 1);
        }
        assert_eq!(plan_full_attention(1, 67, POOL).splits, 7);
        assert_eq!(plan_full_attention(1, 9, POOL).combine, Some(CombineKey::C7094b0ad));
        assert_eq!(plan_full_attention(1, 67, POOL).combine, Some(CombineKey::C354c4977));
        for q in [289, 750, 2048] {
            let p = plan_full_attention(1, q, POOL);
            assert_eq!((p.fwd, p.splits, p.combine), (FwdKey::Ga3a0449aa, 1, None), "q {q}");
        }
        // Short queries pack into one 128-row tile.
        assert_eq!(plan_full_attention(1, 8, POOL).fwd, FwdKey::Ga9f634a1d);
    }

    #[test]
    fn the_pool_that_holds_every_position_changes_no_plan() {
        for batch in 1..=32 {
            for q in [1, 8, 9, 16, 17, 64, 288, 289, 750, 2048] {
                assert_eq!(plan_full_attention(batch, q, 8193), plan_full_attention(batch, q, POOL), "batch {batch}, q {q}");
            }
        }
    }

    #[test]
    fn a_short_pool_drops_the_split_at_q_stage_2() {
        let p = plan_full_attention(1, 67, 40);
        assert_eq!((p.fwd, p.splits), (FwdKey::Ga3a0449aa, 1));
    }

    #[test]
    fn sliding_window_calls_never_split() {
        for q in [17, 67, 750, 2048] {
            let p = plan_sliding_window(1, q, 3064).expect("q_stage 2");
            assert_eq!((p.fwd, p.splits, p.combine, p.q_stage), (FwdKey::Swa262c3e50, 1, None, 2), "q {q}");
        }
        for q in [1, 16] {
            let p = plan_sliding_window(1, q, 3064).expect("q_stage 1");
            assert_eq!((p.fwd, p.splits, p.combine, p.q_stage), (FwdKey::SwaE91f90fd, 1, None, 1), "q {q}");
        }
        assert!(!FwdKey::Swa262c3e50.split() && !FwdKey::SwaE91f90fd.split());
    }

    #[test]
    fn softmax_scale_is_the_python_double() {
        // Python 3.12: (192 ** -0.5).hex bits; 1 / sqrt(192) is one ulp above (0x3fb279a74590331d).
        assert_eq!(softmax_scale().to_bits(), 0x3fb2_79a7_4590_331c);
    }
}
