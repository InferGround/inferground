//! Hy4-Flash Engram N-gram compressed-vocabulary lookup and rolling XOR hashing.
//!
//! Verified against upstream vLLM (`common/engram.py`, `common/engram_ops.py`), SGLang
//! (`hunyuan_v4_flash.py`), Transformers PR #50903 (`modeling_hy_v4_flash.py`), and the
//! published `Hy4-flash-FP8` checkpoint headers:
//!
//!   * `config.json` lists **1-based** `engram_layer_ids = [2, 12, 22, 32]`; safetensors
//!     weights live on **0-based** decoder layers `[1, 11, 21, 31]`;
//!   * The 1-based layer IDs seed NumPy PCG64 (`seed = 0 + 10007 * layer_id`) to generate
//!     3 odd `i64` multipliers per Engram layer;
//!   * `lookup_table` is `I32[120818]` (`max = 92619`, `compressed_vocab = 92620`,
//!     `pad 120002 -> 91804`); tokens `< 0` or `>= 120818` map to `91804`;
//!   * Current token in `{120002 (pad), 120120 (image), 120124 (video)}` skips hashing (all
//!     16 columns set to `-1`); history tokens `t-1, t-2` are NOT blocked by visual/pad
//!     tokens and fall back to `91804` only past sequence start (`pos - shift < 0`);
//!   * Speculative DFly2 6-token verification performs intra-block lookback and defers
//!     committing the 2-token history until rejection sampling selects accepted index `a`.

use std::fmt;

/// Number of Engram layers in Hy4-Flash.
pub const ENGRAM_NUM_LAYERS: usize = 4;

/// 1-based layer IDs declared in `text_config.engram_layer_ids` (used as RNG seed keys).
pub const ENGRAM_CONFIG_LAYER_IDS: [u32; ENGRAM_NUM_LAYERS] = [2, 12, 22, 32];

/// 0-based decoder layer indices holding `model.layers.<idx>.engram_layer.*` weights.
pub const ENGRAM_WEIGHT_LAYER_INDICES: [usize; ENGRAM_NUM_LAYERS] = [1, 11, 21, 31];

/// Maximum N-gram order (`engram_max_ngram_size = 3`: bigrams + trigrams).
pub const ENGRAM_MAX_NGRAM: usize = 3;

/// Number of hash heads per N-gram order (`engram_n_head_per_ngram = 8`).
pub const ENGRAM_HEADS_PER_NGRAM: usize = 8;

/// Total hash columns per Engram layer (`(3 - 1) * 8 = 16`).
pub const ENGRAM_TOTAL_HEADS: usize = (ENGRAM_MAX_NGRAM - 1) * ENGRAM_HEADS_PER_NGRAM;

/// Embedding dimension per head (`768 / 8 = 96`).
pub const ENGRAM_HEAD_DIM: usize = 96;

/// Concatenated lookup width per layer (`16 * 96 = 1536`).
pub const ENGRAM_CONCAT_DIM: usize = ENGRAM_TOTAL_HEADS * ENGRAM_HEAD_DIM;

/// History lookback depth (`ENGRAM_MAX_NGRAM - 1 = 2`).
pub const ENGRAM_LOOKBACK: usize = ENGRAM_MAX_NGRAM - 1;

/// Raw pad token ID (`engram_pad_id`).
pub const ENGRAM_PAD_TOKEN_ID: i32 = 120_002;

/// Raw image placeholder token ID (`image_token_id`).
pub const ENGRAM_IMAGE_TOKEN_ID: i32 = 120_120;

/// Raw video placeholder token ID (`video_token_id`).
pub const ENGRAM_VIDEO_TOKEN_ID: i32 = 120_124;

/// Expected length of `engram_layer.lookup_table` in `Hy4-flash-FP8`.
pub const ENGRAM_LOOKUP_TABLE_LEN: usize = 120_818;

/// Expected compressed vocabulary size (`max(lookup_table) + 1`).
pub const ENGRAM_COMPRESSED_VOCAB: i64 = 92_620;

/// Expected compressed pad ID (`lookup_table[120002]`).
pub const ENGRAM_COMPRESSED_PAD_ID: i64 = 91_804;

/// Verified NumPy PCG64 odd multipliers `(seed = 0 + 10007 * layer_id, bound = (i64::MAX / 92620) / 2)`.
pub const ENGRAM_MULTIPLIERS: [[i64; ENGRAM_MAX_NGRAM]; ENGRAM_NUM_LAYERS] = [
    // layer_id = 2 (decoder layer 1, seed 20014)
    [81_853_575_799_317, 39_690_085_502_883, 24_229_915_018_165],
    // layer_id = 12 (decoder layer 11, seed 120084)
    [19_457_948_045_719, 44_729_556_510_419, 84_779_352_922_315],
    // layer_id = 22 (decoder layer 21, seed 220154)
    [72_974_230_057_307, 21_530_602_121_221, 55_998_057_243_097],
    // layer_id = 32 (decoder layer 31, seed 320224)
    [29_128_509_562_787, 16_745_155_128_523, 22_474_588_302_733],
];

/// Verified per-layer head prime moduli (bigram 8 primes, then trigram 8 primes) from `config.json`.
pub const ENGRAM_HEAD_PRIMES: [[i64; ENGRAM_TOTAL_HEADS]; ENGRAM_NUM_LAYERS] = [
    // layer_id = 2 (L1), sum = 164_994_380
    [
        10_312_007, 10_312_021, 10_312_039, 10_312_069, 10_312_091, 10_312_121, 10_312_123, 10_312_147,
        10_312_177, 10_312_187, 10_312_207, 10_312_213, 10_312_229, 10_312_241, 10_312_249, 10_312_259,
    ],
    // layer_id = 12 (L11), sum = 164_999_008
    [
        10_312_277, 10_312_283, 10_312_301, 10_312_343, 10_312_373, 10_312_397, 10_312_409, 10_312_453,
        10_312_457, 10_312_483, 10_312_507, 10_312_513, 10_312_531, 10_312_543, 10_312_567, 10_312_571,
    ],
    // layer_id = 22 (L21), sum = 165_004_086
    [
        10_312_613, 10_312_619, 10_312_633, 10_312_657, 10_312_681, 10_312_699, 10_312_723, 10_312_747,
        10_312_759, 10_312_789, 10_312_811, 10_312_823, 10_312_867, 10_312_873, 10_312_889, 10_312_903,
    ],
    // layer_id = 32 (L31), sum = 165_008_942
    [
        10_312_909, 10_312_919, 10_312_927, 10_312_957, 10_312_979, 10_312_011 + 1000, 10_313_021, 10_313_057,
        10_313_063, 10_313_117, 10_313_123, 10_313_129, 10_313_161, 10_313_179, 10_313_189, 10_313_201,
    ],
];

/// Verified total embedding table row counts per Engram layer (`sum(ENGRAM_HEAD_PRIMES[i])`).
pub const ENGRAM_TABLE_ROWS: [usize; ENGRAM_NUM_LAYERS] = [
    164_994_380,
    164_999_008,
    165_004_086,
    165_008_942,
];

/// Errors returned by Engram lookup table validation or hashing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngramError {
    /// Invalid layer slot or lookup table dimension/value.
    Invalid(String),
}

impl fmt::Display for EngramError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngramError::Invalid(m) => write!(f, "engram: {m}"),
        }
    }
}

impl std::error::Error for EngramError {}

/// Precomputed per-layer hash metadata (multipliers, primes, exclusive prefix offsets).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerHashSpec {
    /// 1-based config layer ID (`2, 12, 22, 32`).
    pub config_layer_id: u32,
    /// 0-based decoder layer index (`1, 11, 21, 31`).
    pub weight_layer_index: usize,
    /// Odd `i64` rolling multipliers `[m0, m1, m2]`.
    pub multipliers: [i64; ENGRAM_MAX_NGRAM],
    /// Head prime moduli `[bigram 0..8, trigram 0..8]`.
    pub primes: [i64; ENGRAM_TOTAL_HEADS],
    /// Exclusive prefix sums into the flattened `[rows, 96]` embedding table.
    pub offsets: [i64; ENGRAM_TOTAL_HEADS],
    /// Total rows in `multi_head_embedding.embedding.weight`.
    pub total_rows: i64,
}

/// Host Engram hasher built from the checkpoint's `lookup_table` (`I32[120818]`).
#[derive(Debug, Clone)]
pub struct EngramHasher {
    lookup_table: Vec<i32>,
    compressed_pad_id: i64,
    layers: [LayerHashSpec; ENGRAM_NUM_LAYERS],
}

/// Per-request 2-token raw history window (`[prev_1, prev_2]` where `None` means before seq start).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RequestLookback {
    /// Immediately preceding raw token ID (`t - 1`), or `None` at position 0.
    pub prev1: Option<i32>,
    /// Second preceding raw token ID (`t - 2`), or `None` at positions 0 and 1.
    pub prev2: Option<i32>,
}

impl RequestLookback {
    /// Advance committed history after accepting a single token.
    pub fn push(&mut self, raw_token_id: i32) {
        self.prev2 = self.prev1;
        self.prev1 = Some(raw_token_id);
    }

    /// Commit history after DFly2 speculative verification accepts `accepted_count` tokens
    /// (`1 <= accepted_count <= block.len()`, i.e. `accepted_offset = accepted_count - 1`).
    pub fn commit_verify(&mut self, verify_block: &[i32], accepted_count: usize) -> Result<(), EngramError> {
        if accepted_count == 0 || accepted_count > verify_block.len() {
            return Err(EngramError::Invalid(format!(
                "accepted_count={accepted_count} out of bounds for verify block len={}",
                verify_block.len()
            )));
        }
        for &tok in &verify_block[..accepted_count] {
            self.push(tok);
        }
        Ok(())
    }
}

/// True when `raw_token_id` as the *current* token disables Engram update (outputs all `-1`).
#[inline]
pub const fn is_skip_current_token(raw_token_id: i32) -> bool {
    raw_token_id < 0
        || raw_token_id == ENGRAM_PAD_TOKEN_ID
        || raw_token_id == ENGRAM_IMAGE_TOKEN_ID
        || raw_token_id == ENGRAM_VIDEO_TOKEN_ID
}

impl EngramHasher {
    /// Construct and validate the hasher from the checkpoint's `lookup_table` (`I32[120818]`).
    pub fn new(lookup_table: Vec<i32>) -> Result<Self, EngramError> {
        if lookup_table.len() != ENGRAM_LOOKUP_TABLE_LEN {
            return Err(EngramError::Invalid(format!(
                "lookup_table length is {}, expected {ENGRAM_LOOKUP_TABLE_LEN}",
                lookup_table.len()
            )));
        }
        let pad_idx = ENGRAM_PAD_TOKEN_ID as usize;
        let compressed_pad_id = lookup_table[pad_idx] as i64;
        if compressed_pad_id != ENGRAM_COMPRESSED_PAD_ID {
            return Err(EngramError::Invalid(format!(
                "lookup_table[{ENGRAM_PAD_TOKEN_ID}] = {compressed_pad_id}, expected {ENGRAM_COMPRESSED_PAD_ID}"
            )));
        }
        let max_val = lookup_table.iter().copied().max().unwrap_or(-1) as i64;
        if max_val + 1 != ENGRAM_COMPRESSED_VOCAB {
            return Err(EngramError::Invalid(format!(
                "compressed vocab size is {}, expected {ENGRAM_COMPRESSED_VOCAB}",
                max_val + 1
            )));
        }
        let layers = std::array::from_fn(|slot| {
            let primes = ENGRAM_HEAD_PRIMES[slot];
            let mut offsets = [0i64; ENGRAM_TOTAL_HEADS];
            let mut acc = 0i64;
            for col in 0..ENGRAM_TOTAL_HEADS {
                offsets[col] = acc;
                acc += primes[col];
            }
            debug_assert_eq!(acc as usize, ENGRAM_TABLE_ROWS[slot]);
            LayerHashSpec {
                config_layer_id: ENGRAM_CONFIG_LAYER_IDS[slot],
                weight_layer_index: ENGRAM_WEIGHT_LAYER_INDICES[slot],
                multipliers: ENGRAM_MULTIPLIERS[slot],
                primes,
                offsets,
                total_rows: acc,
            }
        });
        Ok(Self { lookup_table, compressed_pad_id, layers })
    }

    /// Map a raw token ID to its compressed vocabulary ID (`<0` or `>= 120818` -> `compressed_pad_id`).
    #[inline]
    pub fn compress_token(&self, raw_token_id: i32) -> i64 {
        if raw_token_id < 0 || (raw_token_id as usize) >= self.lookup_table.len() {
            self.compressed_pad_id
        } else {
            self.lookup_table[raw_token_id as usize] as i64
        }
    }

    /// Return the precomputed hash specification for Engram slot `0..4`.
    pub fn layer(&self, slot: usize) -> &LayerHashSpec {
        &self.layers[slot]
    }

    /// Compute the 16 flat embedding row indices for one token `(cur, prev1, prev2)` on Engram slot `0..4`.
    ///
    /// Returns `[-1; 16]` when `cur` is a skipped token (`pad`, `image`, `video`, or `< 0`).
    pub fn hash_token(&self, slot: usize, cur: i32, prev1: Option<i32>, prev2: Option<i32>) -> [i64; ENGRAM_TOTAL_HEADS] {
        if is_skip_current_token(cur) {
            return [-1; ENGRAM_TOTAL_HEADS];
        }
        let spec = &self.layers[slot];
        let c0 = self.compress_token(cur);
        let c1 = prev1.map_or(self.compressed_pad_id, |t| self.compress_token(t));
        let c2 = prev2.map_or(self.compressed_pad_id, |t| self.compress_token(t));

        let m = spec.multipliers;
        let h2 = (c0 * m[0]) ^ (c1 * m[1]);
        let h3 = h2 ^ (c2 * m[2]);

        let mut out = [0i64; ENGRAM_TOTAL_HEADS];
        for head in 0..ENGRAM_HEADS_PER_NGRAM {
            let p2 = spec.primes[head];
            out[head] = h2.rem_euclid(p2) + spec.offsets[head];

            let col3 = ENGRAM_HEADS_PER_NGRAM + head;
            let p3 = spec.primes[col3];
            out[col3] = h3.rem_euclid(p3) + spec.offsets[col3];
        }
        out
    }

    /// Hash a contiguous chunk (prefill chunk or DFly2 6-token verify block) using `lookback`
    /// for tokens at offsets 0 and 1 without mutating `lookback`.
    pub fn hash_block(
        &self,
        slot: usize,
        tokens: &[i32],
        lookback: RequestLookback,
    ) -> Vec<[i64; ENGRAM_TOTAL_HEADS]> {
        let mut out = Vec::with_capacity(tokens.len());
        for (i, &cur) in tokens.iter().enumerate() {
            let prev1 = if i >= 1 { Some(tokens[i - 1]) } else { lookback.prev1 };
            let prev2 = if i >= 2 {
                Some(tokens[i - 2])
            } else if i == 1 {
                lookback.prev1
            } else {
                lookback.prev2
            };
            out.push(self.hash_token(slot, cur, prev1, prev2));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_lookup_table() -> Vec<i32> {
        let mut t = vec![0i32; ENGRAM_LOOKUP_TABLE_LEN];
        for (i, v) in t.iter_mut().enumerate() {
            *v = (i as i32) % (ENGRAM_COMPRESSED_VOCAB as i32);
        }
        t[ENGRAM_PAD_TOKEN_ID as usize] = ENGRAM_COMPRESSED_PAD_ID as i32;
        t[ENGRAM_LOOKUP_TABLE_LEN - 1] = (ENGRAM_COMPRESSED_VOCAB - 1) as i32;
        t
    }

    #[test]
    fn head_primes_sum_to_exact_checkpoint_table_rows() {
        for slot in 0..ENGRAM_NUM_LAYERS {
            let sum: i64 = ENGRAM_HEAD_PRIMES[slot].iter().sum();
            assert_eq!(sum as usize, ENGRAM_TABLE_ROWS[slot], "slot {slot} row mismatch");
            assert_eq!(ENGRAM_CONFIG_LAYER_IDS[slot] as usize, ENGRAM_WEIGHT_LAYER_INDICES[slot] + 1);
        }
    }

    #[test]
    fn skip_tokens_yield_minus_one_and_history_is_not_blocked_by_image() {
        let hasher = EngramHasher::new(synthetic_lookup_table()).unwrap();
        assert_eq!(hasher.hash_token(0, ENGRAM_PAD_TOKEN_ID, Some(10), Some(20)), [-1; ENGRAM_TOTAL_HEADS]);
        assert_eq!(hasher.hash_token(0, ENGRAM_IMAGE_TOKEN_ID, Some(10), Some(20)), [-1; ENGRAM_TOTAL_HEADS]);
        assert_eq!(hasher.hash_token(0, ENGRAM_VIDEO_TOKEN_ID, Some(10), Some(20)), [-1; ENGRAM_TOTAL_HEADS]);

        // Text token immediately after image token still hashes the image token via lookup_table.
        let after_img = hasher.hash_token(0, 42, Some(ENGRAM_IMAGE_TOKEN_ID), Some(10));
        let after_pad = hasher.hash_token(0, 42, None, Some(10));
        assert!(after_img.iter().all(|&x| x >= 0 && x < ENGRAM_TABLE_ROWS[0] as i64));
        assert_ne!(after_img, after_pad);
    }

    #[test]
    fn dfly_verify_block_intra_lookback_and_deferred_commit() {
        let hasher = EngramHasher::new(synthetic_lookup_table()).unwrap();
        let mut lb = RequestLookback { prev1: Some(100), prev2: Some(99) };
        let block = [200, 201, 202, 203, 204, 205];
        let hashes = hasher.hash_block(1, &block, lb);
        assert_eq!(hashes.len(), 6);
        assert_eq!(hashes[0], hasher.hash_token(1, 200, Some(100), Some(99)));
        assert_eq!(hashes[1], hasher.hash_token(1, 201, Some(200), Some(100)));
        assert_eq!(hashes[2], hasher.hash_token(1, 202, Some(201), Some(200)));
        // Lookback unchanged until explicit commit_verify!
        assert_eq!(lb, RequestLookback { prev1: Some(100), prev2: Some(99) });
        // Suppose 3 tokens (bonus + 2 drafts: 200, 201, 202) are accepted.
        lb.commit_verify(&block, 3).unwrap();
        assert_eq!(lb, RequestLookback { prev1: Some(202), prev2: Some(201) });
    }

    #[test]
    fn oov_tokens_map_to_compressed_pad() {
        let hasher = EngramHasher::new(synthetic_lookup_table()).unwrap();
        assert_eq!(hasher.compress_token(120_831), ENGRAM_COMPRESSED_PAD_ID);
        assert_eq!(hasher.compress_token(-5), ENGRAM_COMPRESSED_PAD_ID);
    }
}
