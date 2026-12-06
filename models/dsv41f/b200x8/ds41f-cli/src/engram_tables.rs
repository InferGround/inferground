//! The Engram n-gram hash constants: the per-layer multipliers, the per-slot
//! prime vocabularies, and the table offsets.
//!
//! These are **initialization constants, not learned weights**. DeepInfer builds
//! them when the model is constructed:
//!
//! * `EngramLayout.from_cfg` walks `engram_layer_ids` in order and, for every
//!   n-gram slot and every head, takes `nextprime(start)` - strictly greater,
//!   globally unique across all layers and heads - starting from
//!   `engram.vocab_size[slot] - 1` (`engram_metadata.py:74-93`). The compressed
//!   vocabulary (99,092 ids) selects the RNG bound, so it is recorded here.
//! * `NgramHashMapping` draws the multipliers from
//!   `np.random.default_rng(seed + 10007 * layer_id)` with
//!   `bound = (int64::MAX // 99092) // 2`, `size=max_ngram_size`,
//!   `dtype=int64`, then forces them odd (`* 2 + 1`)
//!   (`engram_metadata.py:95-104`). The comment there says changing either the
//!   RNG or the bound changes the table IDs, so both are pinned below.
//! * `make_offsets` is the exclusive prefix sum over the flattened
//!   `[slot][head]` sizes (`tile_kernels/torch/engram.py:99-115`).
//!
//! Provenance of this file (one-shot generator, kept outside the tree):
//!   seed = 0, numpy = 1.24.4, token_vocab = 99092,
//!   bound = 46539438283891, max_ngram_size = 4,
//!   engram.vocab_size = [16000000, 16000000, 16000000],
//!   n_head_per_ngram = [8, 8, 8], n_embed_per_ngram = [2048, 2048, 2048],
//!   pad_token_id = 2.
//! Constructive check (why the shape is not a guess): the 24 primes sum to
//! exactly the checkpoint's `engram_num_embeddings` - 384,006,168 for layer 1
//! and 384,016,682 for layer 14.
//! sha256 of the (multipliers | vocab_sizes | offsets) byte product:
//!   873923fa72a6a431d3b9061760d1306408f4a99549e891a506b0257c30c514d3
//! The hash test vectors below are the `engram_hash_ref` formula
//! (`tile_kernels/torch/engram.py:118-175`) evaluated offline with these
//! constants; a wrong seed, bound, prime or offset changes them.

/// The layers that mount the hook (`text_config.engram_layer_ids`).
pub const LAYERS: [usize; 2] = [1, 14];
/// `text_config.engram_max_ngram_size`.
pub const MAX_NGRAM: usize = 4;
/// Fetched entries per token: `(max_ngram - 1) * n_heads` = 3 * 8.
pub const ENTRIES_PER_TOKEN: usize = 24;
/// Table rows per layer, the checkpoint's own `engram_num_embeddings`.
#[cfg(test)]
pub const NUM_EMBEDDINGS: [u64; 2] = [384006168, 384016682];
/// Table row width (`engram_head_dim`).
pub const ROW_DIM: usize = 256;
/// The compressed vocabulary size the RNG bound is derived from.
pub const TOKEN_VOCAB: usize = 99092;
/// The bound `NgramHashMapping` passes to `rng.integers`.
#[cfg(test)]
pub const MULTIPLIER_BOUND: i64 = 46539438283891;

/// Four one-token n-gram windows (`[current, -1, -2, -3]`); the last differs
/// from the first by one id, which is the negative control.
#[cfg(test)]
pub const HASH_TEST_WINDOWS: [[i64; MAX_NGRAM]; 4] = [
    [7, 11, 13, 12345],
    [99091, 3, 42, 0],
    [1, 2, 3, 4],
    [7, 11, 13, 12346],
];

/// `ngram_multipliers[layer][slot]`, layer 1 of `engram_layer_ids`.
pub const MULTIPLIERS_1: [i64; MAX_NGRAM] = [76632096046245, 4839876093313, 35959672319349, 73987337458391];

/// `ngram_vocab_sizes[layer][slot][head]`, layer 1: unique primes in
/// configuration order across all layers and heads.
pub const VOCAB_SIZES_1: [[i32; 8]; MAX_NGRAM - 1] = [
    [16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183],
    [16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321],
    [16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463],
];

/// `ngram_offsets[layer][slot * 8 + head]`, layer 1: exclusive prefix sums.
pub const OFFSETS_1: [i32; ENTRIES_PER_TOKEN] = [0, 16000057, 32000136, 48000217, 64000314, 80000435, 96000564, 112000697, 128000880, 144001069, 160001276, 176001487, 192001740, 208002017, 224002306, 240002613, 256002934, 272003273, 288003654, 304004047, 320004446, 336004849, 352005258, 368005705];

/// The offline `engram_hash_ref` rows for layer 1, four one-token windows.
#[cfg(test)]
pub const HASH_TEST_ROWS_1: [[i32; ENTRIES_PER_TOKEN]; 4] = [
    [7345815, 30456653, 45648712, 55185209, 77491971, 90261460, 104646369, 116461835, 134689709, 154059496, 167252949, 185783715, 200945113, 208526052, 227897911, 250076426, 263750492, 272721775, 291311195, 316991570, 334254516, 344362570, 355676483, 382891294],
    [14043735, 18689005, 33626056, 49664569, 78197713, 95302225, 105278253, 118063757, 131224228, 155998441, 169447756, 183975875, 200409140, 213440842, 233007080, 247292564, 269031896, 282509255, 289582120, 304322503, 331336404, 349636521, 355131798, 370443539],
    [12185977, 23020615, 44369337, 55158415, 71342368, 92737236, 103434690, 125152884, 128597150, 149986387, 168961981, 176203606, 194056516, 218983356, 224373164, 242787830, 263748631, 273966852, 290601772, 314919769, 331131823, 339449579, 365463480, 382312707],
    [7345815, 30456653, 45648712, 55185209, 77491971, 90261460, 104646369, 116461835, 134689709, 154059496, 167252949, 185783715, 200945113, 208526052, 227897911, 250076426, 269481392, 286370004, 291221665, 318033441, 330717220, 341956773, 365771722, 374671225],
];

/// `ngram_multipliers[layer][slot]`, layer 14 of `engram_layer_ids`.
pub const MULTIPLIERS_14: [i64; MAX_NGRAM] = [67716810739261, 51510806800915, 30921347202721, 82619226485591];

/// `ngram_vocab_sizes[layer][slot][head]`, layer 14: unique primes in
/// configuration order across all layers and heads.
pub const VOCAB_SIZES_14: [[i32; 8]; MAX_NGRAM - 1] = [
    [16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627],
    [16000667, 16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769],
    [16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889],
];

/// `ngram_offsets[layer][slot * 8 + head]`, layer 14: exclusive prefix sums.
pub const OFFSETS_14: [i32; ENTRIES_PER_TOKEN] = [0, 16000477, 32000964, 48001463, 64001970, 80002481, 96003054, 112003663, 128004290, 144004957, 160005626, 176006319, 192007016, 208007727, 224008456, 240009215, 256009984, 272010765, 288011564, 304012377, 320013196, 336014037, 352014914, 368015793];

/// The offline `engram_hash_ref` rows for layer 14, four one-token windows.
#[cfg(test)]
pub const HASH_TEST_ROWS_14: [[i32; ENTRIES_PER_TOKEN]; 4] = [
    [13064405, 22936752, 47585038, 58684385, 72234508, 82271581, 108243604, 113233253, 135352478, 150353317, 170358615, 184360304, 193365243, 216373865, 233391673, 244399082, 265132704, 272330479, 297491028, 306466046, 320492470, 338666035, 363979569, 379018846],
    [10359234, 28441039, 41058266, 48329907, 77224588, 80326702, 111111169, 127978645, 130514541, 149074436, 164135682, 190915099, 203242857, 211328627, 225204656, 240311869, 258958241, 285077502, 292241981, 314457825, 321386540, 343800452, 352370823, 382366319],
    [10505031, 24441816, 41166078, 52315658, 73890979, 80299715, 98474523, 123562968, 129916739, 154705873, 164163607, 181740617, 195258131, 210352120, 230175552, 242117049, 258495453, 279046942, 296809860, 308994350, 332337158, 341444598, 366840914, 381816501],
    [13064405, 22936752, 47585038, 58684385, 72234508, 82271581, 108243604, 113233253, 135352478, 150353317, 170358615, 184360304, 193365243, 216373865, 233391673, 244399082, 263148087, 285865717, 296429168, 310577409, 322237760, 339448345, 355818986, 374146405],
];

/// The multipliers of the layer at `layer_pos` in `LAYERS` order.
pub fn multipliers(layer_pos: usize) -> &'static [i64; MAX_NGRAM] {
    match layer_pos {
        0 => &MULTIPLIERS_1,
        1 => &MULTIPLIERS_14,
        _ => panic!("engram layer position {layer_pos} is outside LAYERS"),
    }
}

/// The prime vocabularies of the layer at `layer_pos` in `LAYERS` order.
pub fn vocab_sizes(layer_pos: usize) -> &'static [[i32; 8]; MAX_NGRAM - 1] {
    match layer_pos {
        0 => &VOCAB_SIZES_1,
        1 => &VOCAB_SIZES_14,
        _ => panic!("engram layer position {layer_pos} is outside LAYERS"),
    }
}

/// The table offsets of the layer at `layer_pos` in `LAYERS` order.
pub fn offsets(layer_pos: usize) -> &'static [i32; ENTRIES_PER_TOKEN] {
    match layer_pos {
        0 => &OFFSETS_1,
        1 => &OFFSETS_14,
        _ => panic!("engram layer position {layer_pos} is outside LAYERS"),
    }
}

/// The offline `engram_hash_ref` rows of the layer at `layer_pos`.
#[cfg(test)]
pub fn hash_test_rows(layer_pos: usize) -> &'static [[i32; ENTRIES_PER_TOKEN]; 4] {
    match layer_pos {
        0 => &HASH_TEST_ROWS_1,
        1 => &HASH_TEST_ROWS_14,
        _ => panic!("engram layer position {layer_pos} is outside LAYERS"),
    }
}
