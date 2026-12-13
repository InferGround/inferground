//! Qwen3-VL TEXT tower (H3 domain D7), slice P4.2-c4.
//!
//! Ported from the vendored upstream `scripts/mxh3/upstream/cpp/minimax_h3_encoder.cpp`
//! (the text half) with the Python host twin `scripts/mxh3/h3_ref_encoder.py` as the
//! executable cross-check. Verified source boundaries (self-checked with `grep -n`
//! against the real files, not copied from a brief):
//!
//! * `RmsNormRowsEnc` `:33-43` -- fp64 sum of squares, `x * (1/sqrt(mean + eps)) * w`
//!   evaluated in double and narrowed once;
//! * `SiluEnc` `:45` -- `x / (1 + exp(-x))` in f32;
//! * `LinearSlice` `:49-65` -- `y = x @ W^T` with a f64 accumulator, optional row
//!   slice of a fused weight;
//! * `MiniMaxH3EncoderMrope` `:71-104` -- the interleaved `[THW THW ...]` reshuffle;
//! * `MiniMaxH3EncoderNumLayers` `:107-111` -- `min(config, selected)`;
//! * `MiniMaxH3EncoderTextForward` `:113-244` -- the layer stack.
//!
//! Twin: `rms_norm_rows` `h3_ref_encoder.py:179-184 (rms_norm_rows)`, `encoder_mrope` `:187-209`,
//! `vision_rope` `:53-74` (the rotary the text tower shares), `text_forward`
//! `:212-286`, reduced config `TEXT_TOWER` `:174-176`.
//!
//! # The three H3 deltas a stock Qwen3-VL port gets wrong
//!
//! 1. LAYER TRUNCATION: only `min(config_layers, selected_layer)` layers RUN, while
//!    the weights of every config layer still exist (`:134-135`, `:139`);
//! 2. the output is the UNNORMALIZED last hidden state -- there is no final norm
//!    (`:242-243`, twin `:285-286`);
//! 3. DeepStack adds per-layer visual features into the VISUAL rows only, for the
//!    FIRST `deepstack_layers` layers (`:225-240`, twin `:273-284`).
//!
//! The two `l2.encoder.text_tower` golden keys exist to pin exactly these.
//!
//! [`ForwardOptions`] carries deliberately-wrong switches. [`Default`] is the
//! reference behaviour; the emitter's `--mutation` arms and the unit tests use the
//! switches to show each rule is load-bearing (or, for the registered
//! non-discriminating ones, that this geometry cannot see it).

use crate::h3rand::{h3_rand_f32, make_param_f32};
use crate::parallel;

/// The reduced Qwen3-VL text-tower model spec.
///
/// MODEL SPEC, not a fixture knob: `cases.py` reads the same values from the twin's
/// `TEXT_TOWER` (`h3_ref_encoder.py:174-176 (TEXT_TOWER)`), and the case's scalar keys
/// (`kH3EncHidden`, `kH3EncHeads`, ...) cross-check this table against the golden.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextConfig {
    pub hidden: i64,
    pub heads: i64,
    pub kv_heads: i64,
    pub head_dim: i64,
    pub intermediate: i64,
    pub seq: i64,
    /// The upstream `selected_layer`: how many of the encoder's layers H3 keeps.
    pub selected_layer: i64,
    /// The checkpoint's own depth; weights exist for all of them.
    pub config_layers: i64,
    pub mrope_section: [i64; 3],
    pub rope_theta: f64,
    pub rms_norm_eps: f64,
    pub vocab: i64,
    pub deepstack_layers: i64,
}

/// Reduced geometry: 3 of 4 layers kept (mirrors the shipped 50-of-64), GQA 2:1,
/// `head_dim` 8, mrope `[2,1,1]`, seq 5, hidden 16 (`h3_ref_encoder.py:174-176 (TEXT_TOWER)`).
pub const TEXT_TOWER: TextConfig = TextConfig {
    hidden: 16,
    heads: 2,
    kv_heads: 1,
    head_dim: 8,
    intermediate: 32,
    seq: 5,
    selected_layer: 3,
    config_layers: 4,
    mrope_section: [2, 1, 1],
    rope_theta: 10_000.0,
    rms_norm_eps: 1e-6,
    vocab: 32,
    deepstack_layers: 2,
};

/// The SHIPPED Qwen3-VL text tower, transcribed from the checkpoint's own
/// `FL2VA/text_encoder/config.json` (repo `MiniMaxAI/MiniMax-H3`, revision
/// `42ed227ee7df40d41602854ae760620d6eb651fe`, file sha256
/// `d2dd0c60...` -- the full digest is recorded in the slice's logs and README):
///
/// ```text
/// hidden_size 5120 | num_attention_heads 64 | num_key_value_heads 8 | head_dim 128
/// intermediate_size 25600 | num_hidden_layers 64 | rms_norm_eps 1e-6
/// rope_theta 5000000 | rope_scaling.mrope_section [24, 20, 20] | vocab_size 151936
/// ```
///
/// `selected_layer` is H3's own budget, not the config's: the vendored C++ fixes it
/// (`scripts/mxh3/upstream/cpp/minimax_h3.h:978` `kMiniMaxH3EncoderSelectedLayer = 50`,
/// applied by `MiniMaxH3EncoderNumLayers` at `minimax_h3_encoder.cpp:107-110`), so the
/// tower runs `min(64, 50) = 50` layers. `deepstack_layers` is the count of
/// `vision_config.deepstack_visual_indexes` ([8, 16, 24] -> 3).
///
/// `seq` is NOT a config value: the checkpoint's config.json does not carry the prompt
/// length, and the tower needs it for the mRoPE position grid, so it is the CALLER's
/// per-request token count. This is why the shipped geometry is a constructor and not
/// a `const` -- a constant would have to invent a prompt length.
pub fn text_tower_shipped(seq: i64) -> TextConfig {
    TextConfig {
        hidden: 5120,
        heads: 64,
        kv_heads: 8,
        head_dim: 128,
        intermediate: 25600,
        seq,
        selected_layer: 50,
        config_layers: 64,
        mrope_section: [24, 20, 20],
        rope_theta: 5_000_000.0,
        rms_norm_eps: 1e-6,
        vocab: 151936,
        deepstack_layers: 3,
    }
}

/// Deliberately-wrong forward switches. `Default` is the reference behaviour.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ForwardOptions {
    /// Apply a final RMSNorm (the checkpoint has none): `:242-243`.
    pub final_norm: bool,
    /// Run every config layer instead of `min(config, selected)`: `:134-135`.
    pub untruncated_layers: bool,
    /// Add DeepStack in every layer (cyclically) instead of the first N: `:227`.
    pub deepstack_all_layers: bool,
    /// Drop the DeepStack add entirely.
    pub deepstack_dropped: bool,
    /// `gate * up` without the SiLU gate: `:219`.
    pub ungated_mlp: bool,
    /// Attend to every position instead of `j <= i`: `:180-190`.
    pub non_causal: bool,
    /// Skip the per-head q/k RMSNorm: `:150-155`.
    pub no_qk_norm: bool,
    /// Skip RoPE: `:171-172`.
    pub no_rope: bool,
    /// Evaluate the gating SiLU in f64 (registered non-discriminating).
    pub silu_f64: bool,
    /// Accumulate the attention scores in f32 (registered non-discriminating).
    pub attn_f32_scores: bool,
    /// `kv_head = head % kv_heads` instead of `head / groups` (non-discriminating
    /// at `heads=2, kv_heads=1`, where both are 0).
    pub gqa_head_mod: bool,
    /// Take every mrope slot from the temporal axis (non-discriminating while all
    /// three position axes are the same `arange`, as this case pins them).
    pub mrope_temporal_only: bool,
}

impl ForwardOptions {
    /// True for the switches this geometry provably cannot distinguish.
    pub fn is_nondisc(&self) -> bool {
        self.silu_f64 || self.attn_f32_scores || self.gqa_head_mod || self.mrope_temporal_only
    }
}

impl TextConfig {
    pub fn q_width(&self) -> i64 {
        self.heads * self.head_dim
    }

    pub fn kv_width(&self) -> i64 {
        self.kv_heads * self.head_dim
    }

    /// `MiniMaxH3EncoderNumLayers` (`minimax_h3_encoder.cpp:107-111`).
    pub fn num_layers(&self) -> i64 {
        self.config_layers.min(self.selected_layer)
    }
}

/// A named tensor bag, mirroring the checkpoint's flat key space.
pub struct WeightBag {
    names: Vec<String>,
    shapes: Vec<Vec<i64>>,
    data: Vec<Vec<f32>>,
}

impl WeightBag {
    /// Build a bag from an explicit `(name, shape, data)` list.
    ///
    /// The loader (P4.4-d) assembles the checkpoint's tensors itself, so it needs a
    /// public constructor; `push` keeps its own element-count assertion.
    pub fn from_slots(slots: Vec<(String, Vec<i64>, Vec<f32>)>) -> WeightBag {
        let mut bag = WeightBag::new();
        for (name, shape, data) in slots {
            bag.push(&name, shape, data);
        }
        bag
    }

    fn new() -> WeightBag {
        WeightBag {
            names: Vec::new(),
            shapes: Vec::new(),
            data: Vec::new(),
        }
    }

    fn push(&mut self, name: &str, shape: Vec<i64>, data: Vec<f32>) {
        let elements: i64 = shape.iter().product();
        assert!(
            elements == data.len() as i64,
            "minimax_h3 encoder: {name} declares {shape:?} ({elements}) but carries {}",
            data.len()
        );
        self.names.push(name.to_string());
        self.shapes.push(shape);
        self.data.push(data);
    }

    pub fn get(&self, name: &str) -> &[f32] {
        match self.names.iter().position(|entry| entry == name) {
            Some(index) => &self.data[index],
            None => panic!("minimax_h3 encoder: no weight named {name}"),
        }
    }

    pub fn shape(&self, name: &str) -> &[i64] {
        match self.names.iter().position(|entry| entry == name) {
            Some(index) => &self.shapes[index],
            None => panic!("minimax_h3 encoder: no weight named {name}"),
        }
    }

    pub fn keys(&self) -> &[String] {
        &self.names
    }

    /// Whether the bag declares `name` (the shape lookups below panic, so a caller
    /// that wants to REPORT a missing slot by name needs this).
    pub fn contains(&self, name: &str) -> bool {
        self.names.iter().any(|entry| entry == name)
    }

    /// Overwrite a tensor's payload (unit tests build zero-weight variants).
    #[cfg(test)]
    fn replace(&mut self, name: &str, data: Vec<f32>) {
        let index = self
            .names
            .iter()
            .position(|entry| entry == name)
            .unwrap_or_else(|| panic!("minimax_h3 encoder: no weight named {name}"));
        let elements: i64 = self.shapes[index].iter().product();
        assert!(
            elements == data.len() as i64,
            "minimax_h3 encoder: {name} declares {elements} elements"
        );
        self.data[index] = data;
    }
}

/// Draw one synthetic weight exactly like the oracle:
/// `(h3_rand("encoder." + name, count) * 0.1 + offset).astype(np.float32)`
/// (`cases.py:_text_tower_weights`, via the lane's `make_param_f32`).
fn draw(name: &str, count: i64, offset: f64) -> Vec<f32> {
    make_param_f32(&format!("encoder.{name}"), count as usize, 0.1, offset)
}

/// The text tower's slot declarations, WITHOUT materialising any payload.
///
/// `(name, shape, H3Rand offset)`, in the order `build_weights` pushes them. This
/// exists so a loader can compare the checkpoint's shapes against the port's
/// declarations without allocating the tower (at the shipped geometry a real
/// `build_weights` is ~52 GB of `f32`, which is not something a plan may do).
pub fn declared_slots(config: &TextConfig) -> Vec<(String, Vec<i64>, f64)> {
    let hidden = config.hidden;
    let inter = config.intermediate;
    let q_width = config.q_width();
    let kv_width = config.kv_width();
    let mut slots = vec![(
        "embed_tokens.weight".to_string(),
        vec![config.vocab, hidden],
        0.0,
    )];
    for layer in 0..config.config_layers {
        let p = format!("layers.{layer}.");
        slots.push((
            format!("{p}self_attn.qkv_proj.weight"),
            vec![q_width + 2 * kv_width, hidden],
            0.0,
        ));
        slots.push((
            format!("{p}self_attn.o_proj.weight"),
            vec![hidden, q_width],
            0.0,
        ));
        for (name, width, offset) in [
            ("self_attn.q_norm.weight", config.head_dim, 1.0),
            ("self_attn.k_norm.weight", config.head_dim, 1.0),
            ("input_layernorm.weight", hidden, 1.0),
            ("post_attention_layernorm.weight", hidden, 1.0),
        ] {
            slots.push((format!("{p}{name}"), vec![width], offset));
        }
        slots.push((
            format!("{p}mlp.gate_up_proj.weight"),
            vec![2 * inter, hidden],
            0.0,
        ));
        slots.push((format!("{p}mlp.down_proj.weight"), vec![hidden, inter], 0.0));
    }
    slots
}

/// The declared shape of one slot, or `None` when the tower has no such slot.
///
/// Deliberately cheap: a loader asks this per checkpoint tensor, so it must not
/// build the tower.
pub fn declared_shape(config: &TextConfig, name: &str) -> Option<Vec<i64>> {
    declared_slots(config)
        .into_iter()
        .find(|(slot, _, _)| slot == name)
        .map(|(_, shape, _)| shape)
}

/// Build the text tower's weights from the shared H3Rand streams.
///
/// Mirrors `_text_tower_weights` (`cases.py:5057-5117 (_tower_weights)`): stream = `"encoder." + key`,
/// norms centred on 1, everything else on 0, and weights for ALL `config_layers`
/// layers even though only `num_layers()` run (the truncation delta needs layer 3
/// to exist). The names and shapes come from [`declared_slots`], so the two cannot
/// drift.
pub fn build_weights(config: &TextConfig) -> WeightBag {
    let mut bag = WeightBag::new();
    for (name, shape, offset) in declared_slots(config) {
        let elements: i64 = shape.iter().product();
        bag.push(&name, shape, draw(&name, elements, offset));
    }
    bag
}

/// The pinned text-tower inputs.
pub struct TextInputs {
    /// `[seq, hidden]` row-major.
    pub embeds: Vec<f32>,
    /// `[3][seq]`: temporal / height / width. The oracle broadcasts `arange(seq)`
    /// across all three (`cases.py:5090 (_tower_weights)`).
    pub positions: [Vec<i64>; 3],
    /// `[seq]`, true on the two visual token positions.
    pub visual_mask: Vec<bool>,
    /// One `[num_visual, hidden]` block per DeepStack layer.
    pub deepstack: Vec<Vec<f32>>,
}

impl TextInputs {
    pub fn num_visual(&self) -> i64 {
        self.visual_mask.iter().filter(|flag| **flag).count() as i64
    }
}

/// Build the pinned inputs exactly like `_text_tower_inputs`
/// (`cases.py:5083-5097 (_tower_weights)`): embeds from `encoder.inputs_embeds`, `arange(seq)` on all
/// three position axes, visual positions 1 and 3, and DeepStack blocks from
/// `encoder.deepstack.<i>` scaled by 0.1 in f32.
pub fn build_inputs(config: &TextConfig) -> TextInputs {
    assert!(
        config.seq > 3,
        "minimax_h3 encoder: the pinned inputs set visual positions 1 and 3, so seq must exceed 3"
    );
    let seq = config.seq;
    let embeds = h3_rand_f32("encoder.inputs_embeds", (seq * config.hidden) as usize);
    let axis: Vec<i64> = (0..seq).collect();
    let mut visual_mask = vec![false; seq as usize];
    visual_mask[1] = true;
    visual_mask[3] = true;
    let num_visual = visual_mask.iter().filter(|flag| **flag).count() as i64;
    let deepstack = (0..config.deepstack_layers)
        .map(|layer| {
            h3_rand_f32(
                &format!("encoder.deepstack.{layer}"),
                (num_visual * config.hidden) as usize,
            )
            .into_iter()
            .map(|value| value * 0.1f32)
            .collect()
        })
        .collect();
    TextInputs {
        embeds,
        positions: [axis.clone(), axis.clone(), axis],
        visual_mask,
        deepstack,
    }
}

/// `nn.RMSNorm` over the last dim, fp64 accumulation (`encoder.cpp:33-43`).
pub fn rms_norm_rows(x: &[f32], rows: i64, width: i64, weight: &[f32], eps: f64) -> Vec<f32> {
    assert!(
        rows >= 0 && width > 0 && x.len() as i64 == rows * width,
        "minimax_h3 encoder: rms norm input is not [{rows}, {width}]"
    );
    assert!(
        weight.len() as i64 == width,
        "minimax_h3 encoder: rms norm weight is not [{width}]"
    );
    let mut out = vec![0.0f32; x.len()];
    for r in 0..rows {
        let mut sum = 0.0f64;
        for i in 0..width {
            let value = x[(r * width + i) as usize] as f64;
            sum += value * value;
        }
        let inv = 1.0 / (sum / width as f64 + eps).sqrt();
        for i in 0..width {
            let value = x[(r * width + i) as usize] as f64;
            out[(r * width + i) as usize] = (value * inv * weight[i as usize] as f64) as f32;
        }
    }
    out
}

/// `y = x @ W^T` over an optional row slice of a fused weight
/// (`LinearSlice`, `encoder.cpp:49-65`).
pub fn linear(
    x: &[f32],
    rows: i64,
    in_features: i64,
    weight: &[f32],
    row_offset: i64,
    out_features: i64,
) -> Vec<f32> {
    assert!(
        rows >= 0 && in_features > 0 && out_features > 0,
        "minimax_h3 encoder: linear dimensions must be positive"
    );
    assert!(
        x.len() as i64 == rows * in_features,
        "minimax_h3 encoder: linear input is not [{rows}, {in_features}]"
    );
    assert!(
        weight.len() as i64 >= (row_offset + out_features) * in_features,
        "minimax_h3 encoder: linear weight slice runs past the fused tensor"
    );
    // Every output element is an INDEPENDENT dot product: its accumulator runs
    // over `i in 0..in_features` in the same order as before, so splitting the
    // output index space across cores cannot change a single byte. This is the
    // stage the host-parallelism slice measured as dominant (the shipped text
    // tower at `seq=7` is ~6.5 minutes of ONE core; see the slice's log), and
    // `crate::parallel` is the knob (`MXH3_HOST_THREADS`).
    let out_features_usize = out_features as usize;
    let total = (rows * out_features) as usize;
    parallel::map_ranges(total, |start, end| {
        let mut block = Vec::with_capacity(end - start);
        for index in start..end {
            let r = (index / out_features_usize) as i64;
            let o = (index % out_features_usize) as i64;
            let mut acc = 0.0f64;
            let base = (row_offset + o) * in_features;
            for i in 0..in_features {
                acc +=
                    x[(r * in_features + i) as usize] as f64 * weight[(base + i) as usize] as f64;
            }
            block.push(acc as f32);
        }
        block
    })
}

/// Interleaved M-RoPE (`MiniMaxH3EncoderMrope`, `encoder.cpp:71-104`).
///
/// Returns `(cos, sin)`, each `[seq, head_dim]`; the second half of every row
/// repeats the first (`emb = cat(freqs, freqs)`).
pub fn encoder_mrope(
    positions: &[Vec<i64>; 3],
    seq: i64,
    head_dim: i64,
    rope_theta: f64,
    mrope_section: [i64; 3],
    temporal_only: bool,
) -> (Vec<f32>, Vec<f32>) {
    assert!(
        head_dim % 2 == 0,
        "minimax_h3 encoder: head_dim must be even"
    );
    for axis in positions.iter() {
        assert!(
            axis.len() as i64 == seq,
            "minimax_h3 encoder: every position axis must have seq entries"
        );
    }
    let half = head_dim / 2;
    let mut cos = vec![0.0f32; (seq * head_dim) as usize];
    let mut sin = vec![0.0f32; (seq * head_dim) as usize];
    for s in 0..seq {
        for i in 0..half {
            // Slots at (1, 4, 7, ...) below 3*section[1] take HEIGHT, slots at
            // (2, 5, 8, ...) below 3*section[2] take WIDTH, everything else
            // temporal: the "chunked [TTT HHH WWW] -> interleaved [THW THW ...]"
            // reshuffle (`encoder.cpp:82-91`).
            let mut axis = 0usize;
            if !temporal_only {
                if i % 3 == 1 && i < 3 * mrope_section[1] {
                    axis = 1;
                } else if i % 3 == 2 && i < 3 * mrope_section[2] {
                    axis = 2;
                }
            }
            let inv_freq = 1.0 / rope_theta.powf((2 * i) as f64 / head_dim as f64);
            let angle = positions[axis][s as usize] as f64 * inv_freq;
            let c = angle.cos() as f32;
            let sn = angle.sin() as f32;
            cos[(s * head_dim + i) as usize] = c;
            cos[(s * head_dim + half + i) as usize] = c;
            sin[(s * head_dim + i) as usize] = sn;
            sin[(s * head_dim + half + i) as usize] = sn;
        }
    }
    (cos, sin)
}

/// Rotary shared across heads (`encoder.cpp:156-172`; twin `vision_rope:53-74`).
fn apply_rope(values: &mut [f32], seq: i64, heads: i64, head_dim: i64, cos: &[f32], sin: &[f32]) {
    let half = head_dim / 2;
    for s in 0..seq {
        let c = &cos[(s * head_dim) as usize..((s + 1) * head_dim) as usize];
        let sn = &sin[(s * head_dim) as usize..((s + 1) * head_dim) as usize];
        for head in 0..heads {
            let base = ((s * heads + head) * head_dim) as usize;
            for i in 0..half as usize {
                let lo = values[base + i];
                let hi = values[base + half as usize + i];
                values[base + i] = lo * c[i] - hi * sn[i];
                values[base + half as usize + i] =
                    hi * c[half as usize + i] + lo * sn[half as usize + i];
            }
        }
    }
}

/// Causal grouped-query attention (`encoder.cpp:174-206`).
#[allow(clippy::too_many_arguments)]
fn causal_gqa(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: i64,
    heads: i64,
    kv_heads: i64,
    head_dim: i64,
    options: &ForwardOptions,
) -> Vec<f32> {
    let groups = heads / kv_heads;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut attn = vec![0.0f32; (seq * heads * head_dim) as usize];
    let mut probs = vec![0.0f64; seq as usize];
    for head in 0..heads {
        let kv_head = if options.gqa_head_mod {
            head % kv_heads
        } else {
            head / groups
        };
        for i in 0..seq {
            let last = if options.non_causal { seq - 1 } else { i };
            let mut max_score = -1e30f64;
            for j in 0..=last {
                let dot = if options.attn_f32_scores {
                    let mut acc = 0.0f32;
                    for d in 0..head_dim {
                        let qi = ((i * heads + head) * head_dim + d) as usize;
                        let kj = ((j * kv_heads + kv_head) * head_dim + d) as usize;
                        acc += q[qi] * k[kj];
                    }
                    acc as f64
                } else {
                    let mut acc = 0.0f64;
                    for d in 0..head_dim {
                        let qi = ((i * heads + head) * head_dim + d) as usize;
                        let kj = ((j * kv_heads + kv_head) * head_dim + d) as usize;
                        acc += q[qi] as f64 * k[kj] as f64;
                    }
                    acc
                };
                probs[j as usize] = dot * scale;
                max_score = max_score.max(probs[j as usize]);
            }
            let mut denom = 0.0f64;
            for j in 0..=last {
                probs[j as usize] = (probs[j as usize] - max_score).exp();
                denom += probs[j as usize];
            }
            for d in 0..head_dim {
                let mut acc = 0.0f64;
                for j in 0..=last {
                    let vj = ((j * kv_heads + kv_head) * head_dim + d) as usize;
                    acc += probs[j as usize] * v[vj] as f64;
                }
                attn[((i * heads + head) * head_dim + d) as usize] = (acc / denom) as f32;
            }
        }
    }
    attn
}

/// The text forward (`MiniMaxH3EncoderTextForward`, `encoder.cpp:113-244`).
/// The mRoPE tables both forward paths share.
fn rope_tables(
    config: &TextConfig,
    positions: &[Vec<i64>; 3],
    options: &ForwardOptions,
) -> (Vec<f32>, Vec<f32>) {
    encoder_mrope(
        positions,
        config.seq,
        config.head_dim,
        config.rope_theta,
        config.mrope_section,
        options.mrope_temporal_only,
    )
}

/// ONE tower layer over the residual stream (`[seq, hidden]`, in place).
///
/// This is the body of [`text_forward_with`]'s layer loop, made callable so the layers
/// can be run from a holder that only ever HAS one layer: at the shipped geometry the
/// whole tower is 100.63 GB in f32 at the shipped geometry, which is why a caller
/// may stream it. Streaming must not change the arithmetic, so this function is the
/// single implementation both paths call.
///
/// `weights` holds that layer's slots under their port names (`layers.<i>....`).
#[allow(clippy::too_many_arguments)]
pub fn text_layer(
    config: &TextConfig,
    options: &ForwardOptions,
    weights: &WeightBag,
    h: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    layer: i64,
    visual_mask: Option<&[bool]>,
    deepstack: &[Vec<f32>],
) {
    let seq = config.seq;
    let hidden = config.hidden;
    let heads = config.heads;
    let kv_heads = config.kv_heads;
    let head_dim = config.head_dim;
    let q_width = config.q_width();
    let kv_width = config.kv_width();
    let eps = config.rms_norm_eps;
    let p = format!("layers.{layer}.");
    let normed = rms_norm_rows(
        h,
        seq,
        hidden,
        weights.get(&format!("{p}input_layernorm.weight")),
        eps,
    );

    // Fused qkv rows are [q_all | k_all | v_all] (`encoder.cpp:144-148`).
    let qkv_w = weights.get(&format!("{p}self_attn.qkv_proj.weight"));
    let q = linear(&normed, seq, hidden, qkv_w, 0, q_width);
    let k = linear(&normed, seq, hidden, qkv_w, q_width, kv_width);
    let v = linear(&normed, seq, hidden, qkv_w, q_width + kv_width, kv_width);

    // Per-head q/k RMSNorm, THEN RoPE (`encoder.cpp:150-172`).
    let mut qn = if options.no_qk_norm {
        q
    } else {
        rms_norm_rows(
            &q,
            seq * heads,
            head_dim,
            weights.get(&format!("{p}self_attn.q_norm.weight")),
            eps,
        )
    };
    let mut kn = if options.no_qk_norm {
        k
    } else {
        rms_norm_rows(
            &k,
            seq * kv_heads,
            head_dim,
            weights.get(&format!("{p}self_attn.k_norm.weight")),
            eps,
        )
    };
    if !options.no_rope {
        apply_rope(&mut qn, seq, heads, head_dim, cos, sin);
        apply_rope(&mut kn, seq, kv_heads, head_dim, cos, sin);
    }

    let attn = causal_gqa(&qn, &kn, &v, seq, heads, kv_heads, head_dim, options);
    let projected = linear(
        &attn,
        seq,
        q_width,
        weights.get(&format!("{p}self_attn.o_proj.weight")),
        0,
        hidden,
    );
    for (slot, value) in h.iter_mut().zip(&projected) {
        *slot += *value;
    }

    // Gated-SiLU MLP; gate_up rows are [gate | up] (`encoder.cpp:211-223`).
    let normed = rms_norm_rows(
        h,
        seq,
        hidden,
        weights.get(&format!("{p}post_attention_layernorm.weight")),
        eps,
    );
    let gate_up = weights.get(&format!("{p}mlp.gate_up_proj.weight"));
    let inter = config.intermediate;
    let gate = linear(&normed, seq, hidden, gate_up, 0, inter);
    let up = linear(&normed, seq, hidden, gate_up, inter, inter);
    let act: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(g, u)| {
            if options.ungated_mlp {
                return *g * *u;
            }
            let silu = if options.silu_f64 {
                let x = *g as f64;
                (x / (1.0 + (-x).exp())) as f32
            } else {
                *g / (1.0f32 + (-*g).exp())
            };
            silu * *u
        })
        .collect();
    let down = linear(
        &act,
        seq,
        inter,
        weights.get(&format!("{p}mlp.down_proj.weight")),
        0,
        hidden,
    );
    for (slot, value) in h.iter_mut().zip(&down) {
        *slot += *value;
    }

    // DeepStack: visual rows only, first `deepstack_layers` layers
    // (`encoder.cpp:225-240`).
    let use_deepstack = if options.deepstack_dropped {
        false
    } else if options.deepstack_all_layers {
        !deepstack.is_empty()
    } else {
        layer < deepstack.len() as i64
    };
    if use_deepstack {
        let index = if options.deepstack_all_layers {
            (layer as usize) % deepstack.len()
        } else {
            layer as usize
        };
        let embeds = &deepstack[index];
        assert!(
            visual_mask.is_some(),
            "minimax_h3 encoder: deepstack embeds require a visual position mask"
        );
        let mask = visual_mask.expect("checked above");
        assert!(
            mask.len() as i64 == seq
                && embeds.len() as i64 == mask.iter().filter(|m| **m).count() as i64 * hidden,
            "minimax_h3 encoder: deepstack block does not match the visual row count"
        );
        let mut visual_index = 0usize;
        for s in 0..seq as usize {
            if !mask[s] {
                continue;
            }
            for i in 0..hidden as usize {
                h[s * hidden as usize + i] += embeds[visual_index * hidden as usize + i];
            }
            visual_index += 1;
        }
    }
}

/// [`text_forward_with`] with the layers supplied ON DEMAND.
///
/// `layer_weights(layer)` must return that layer's slots; the caller is free to decode
/// them from a quantised artifact and drop them again, which is the only way the
/// shipped tower fits. The arithmetic is [`text_layer`], so a streamed run and an eager
/// run over the same weights are the same sequence of operations.
pub fn text_forward_streamed<F>(
    config: &TextConfig,
    inputs_embeds: &[f32],
    positions: &[Vec<i64>; 3],
    visual_mask: Option<&[bool]>,
    deepstack: &[Vec<f32>],
    options: &ForwardOptions,
    mut layer_weights: F,
) -> Vec<f32>
where
    F: FnMut(i64) -> WeightBag,
{
    let seq = config.seq;
    let hidden = config.hidden;
    assert!(
        inputs_embeds.len() as i64 == seq * hidden,
        "minimax_h3 encoder: inputs_embeds size does not match [seq, hidden]"
    );
    let num_layers = if options.untruncated_layers {
        config.config_layers
    } else {
        config.num_layers()
    };
    let (cos, sin) = rope_tables(config, positions, options);
    let mut h = inputs_embeds.to_vec();
    for layer in 0..num_layers {
        let weights = layer_weights(layer);
        text_layer(
            config,
            options,
            &weights,
            &mut h,
            &cos,
            &sin,
            layer,
            visual_mask,
            deepstack,
        );
    }

    if options.final_norm {
        // The checkpoint has NO final norm; the mutation reuses the last layer's
        // post-attention norm, so that layer has to be fetched a second time.
        let last = num_layers - 1;
        let weights = layer_weights(last);
        let weight = weights.get(&format!("layers.{last}.post_attention_layernorm.weight"));
        rms_norm_rows(&h, seq, hidden, weight, config.rms_norm_eps)
    } else {
        h
    }
}

pub fn text_forward(
    config: &TextConfig,
    weights: &WeightBag,
    inputs_embeds: &[f32],
    positions: &[Vec<i64>; 3],
    visual_mask: Option<&[bool]>,
    deepstack: &[Vec<f32>],
) -> Vec<f32> {
    text_forward_with(
        config,
        weights,
        inputs_embeds,
        positions,
        visual_mask,
        deepstack,
        &ForwardOptions::default(),
    )
}

/// [`text_forward`] with the deliberately-wrong switches spelled out.
pub fn text_forward_with(
    config: &TextConfig,
    weights: &WeightBag,
    inputs_embeds: &[f32],
    positions: &[Vec<i64>; 3],
    visual_mask: Option<&[bool]>,
    deepstack: &[Vec<f32>],
    options: &ForwardOptions,
) -> Vec<f32> {
    let seq = config.seq;
    let hidden = config.hidden;
    // The layer body lives in `text_layer` (the streaming path calls the same function),
    // so this wrapper only needs what the loop and the final norm use.
    assert!(
        inputs_embeds.len() as i64 == seq * hidden,
        "minimax_h3 encoder: inputs_embeds size does not match [seq, hidden]"
    );
    assert!(
        config.heads % config.kv_heads == 0,
        "minimax_h3 encoder: heads must be a multiple of kv_heads"
    );
    let num_layers = if options.untruncated_layers {
        config.config_layers
    } else {
        config.num_layers()
    };

    let (cos, sin) = rope_tables(config, positions, options);

    let mut h = inputs_embeds.to_vec();
    for layer in 0..num_layers {
        text_layer(
            config,
            options,
            weights,
            &mut h,
            &cos,
            &sin,
            layer,
            visual_mask,
            deepstack,
        );
    }
    if options.final_norm {
        // The checkpoint has NO final norm; the mutation stands in the last
        // executed layer's post-attention norm as the "stock Qwen3-VL" op.
        let last = num_layers - 1;
        let weight = weights.get(&format!("layers.{last}.post_attention_layernorm.weight"));
        rms_norm_rows(&h, seq, hidden, weight, config.rms_norm_eps)
    } else {
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shipped constructor carries the checkpoint's own `config.json` values.
    ///
    /// The authority is `FL2VA/text_encoder/config.json` (documented on
    /// [`text_tower_shipped`]); this test pins the transcription so a silent edit to
    /// the geometry cannot pass.
    #[test]
    fn text_tower_shipped_carries_the_checkpoint_config() {
        let config = text_tower_shipped(7);
        assert_eq!(config.hidden, 5120);
        assert_eq!(config.heads, 64);
        assert_eq!(config.kv_heads, 8);
        assert_eq!(config.head_dim, 128);
        assert_eq!(config.intermediate, 25_600);
        assert_eq!(config.selected_layer, 50);
        assert_eq!(config.config_layers, 64);
        assert_eq!(config.mrope_section, [24, 20, 20]);
        assert_eq!(config.rope_theta, 5_000_000.0);
        assert_eq!(config.rms_norm_eps, 1e-6);
        assert_eq!(config.vocab, 151_936);
        assert_eq!(config.deepstack_layers, 3);
        assert_eq!(config.seq, 7);
        // The derived widths the qkv / gate-up folds must produce.
        assert_eq!(config.q_width(), 8192);
        assert_eq!(config.kv_width(), 1024);
        assert_eq!(config.num_layers(), 50);
        // The declarations carry all 64 layers the checkpoint stores; the tower runs
        // only `selected_layer` of them.
        let slots = declared_slots(&config);
        assert_eq!(slots.len(), 64 * 8 + 1);
        assert_eq!(
            declared_shape(&config, "layers.0.self_attn.qkv_proj.weight"),
            Some(vec![10_240, 5120])
        );
    }

    fn config() -> TextConfig {
        TEXT_TOWER
    }

    #[test]
    fn reduced_config_matches_the_twin_and_truncates_to_the_selected_layer() {
        let cfg = config();
        // `h3_ref_encoder.py:174-176 (TEXT_TOWER)`.
        assert_eq!(
            (
                cfg.hidden,
                cfg.heads,
                cfg.kv_heads,
                cfg.head_dim,
                cfg.intermediate
            ),
            (16, 2, 1, 8, 32)
        );
        assert_eq!((cfg.seq, cfg.selected_layer, cfg.config_layers), (5, 3, 4));
        assert_eq!(cfg.mrope_section, [2, 1, 1]);
        assert_eq!((cfg.vocab, cfg.deepstack_layers), (32, 2));
        assert_eq!(cfg.num_layers(), 3);
        // The truncation is a min, so a config shallower than the selection wins.
        let shallow = TextConfig {
            config_layers: 2,
            ..cfg
        };
        assert_eq!(shallow.num_layers(), 2);
    }

    #[test]
    fn rms_norm_matches_the_fp64_formula_and_does_not_subtract_the_mean() {
        // x = [3, 4], unit weight, eps = 0 -> inv = 1/sqrt(12.5).
        let out = rms_norm_rows(&[3.0, 4.0], 1, 2, &[1.0, 1.0], 0.0);
        let inv = 1.0f64 / 12.5f64.sqrt();
        assert_eq!(out, vec![(3.0 * inv) as f32, (4.0 * inv) as f32]);
        // A mean-subtracting (LayerNorm) port would produce a different row here:
        // the mean is 3.5, so the centred row is [-0.5, 0.5].
        let mean = 3.5f64;
        let centered = [3.0 - mean, 4.0 - mean];
        let var = (centered[0] * centered[0] + centered[1] * centered[1]) / 2.0;
        let layer_norm = [
            (centered[0] / var.sqrt()) as f32,
            (centered[1] / var.sqrt()) as f32,
        ];
        assert_ne!(out, layer_norm.to_vec());
        // The weight multiplies in fp64 before the single narrowing.
        let scaled = rms_norm_rows(&[3.0, 4.0], 1, 2, &[0.5, 2.0], 0.0);
        assert_eq!(
            scaled,
            vec![(3.0 * inv * 0.5) as f32, (4.0 * inv * 2.0) as f32]
        );
    }

    #[test]
    fn mrope_duplicates_the_first_half_and_picks_the_twin_axis_slots() {
        let seq = 5i64;
        let head_dim = 8i64;
        // Distinct per-axis positions so the axis choice is observable.
        let positions = [
            vec![0, 1, 2, 3, 4],
            vec![100, 101, 102, 103, 104],
            vec![200, 201, 202, 203, 204],
        ];
        let (cos, sin) = encoder_mrope(&positions, seq, head_dim, 10_000.0, [2, 1, 1], false);
        // Slots: i=0 temporal, i=1 height (i%3==1 and 1 < 3*1), i=2 width, i=3
        // temporal (i%3==0). Only the first half is generated; the second repeats.
        for s in 0..seq as usize {
            let stride = head_dim as usize;
            for i in 0..4usize {
                assert_eq!(cos[s * stride + i], cos[s * stride + 4 + i]);
                assert_eq!(sin[s * stride + i], sin[s * stride + 4 + i]);
            }
            let axis = [0usize, 1, 2, 0];
            for i in 0..4usize {
                let inv = 1.0 / 10_000f64.powf((2 * i) as f64 / head_dim as f64);
                let angle = positions[axis[i]][s] as f64 * inv;
                assert_eq!(cos[s * stride + i], angle.cos() as f32);
                assert_eq!(sin[s * stride + i], angle.sin() as f32);
            }
        }
        // With all three axes identical (the pinned inputs) every axis assignment
        // gives the same tables -- which is why the temporal-only rewrite is
        // registered as non-discriminating.
        let flat = [
            vec![0, 1, 2, 3, 4],
            vec![0, 1, 2, 3, 4],
            vec![0, 1, 2, 3, 4],
        ];
        let reference = encoder_mrope(&flat, seq, head_dim, 10_000.0, [2, 1, 1], false);
        let temporal = encoder_mrope(&flat, seq, head_dim, 10_000.0, [2, 1, 1], true);
        assert_eq!(reference.0, temporal.0);
        assert_eq!(reference.1, temporal.1);
    }

    #[test]
    fn linear_reads_a_row_slice_of_a_fused_weight() {
        // Fused [4, 3] holding two [2, 3] slices; the offset must select the rows.
        let weight: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let x = vec![1.0f32, 0.0, 0.0]; // picks column 0 of each row
        let first = linear(&x, 1, 3, &weight, 0, 2);
        let second = linear(&x, 1, 3, &weight, 2, 2);
        assert_eq!(first, vec![0.0, 3.0]);
        assert_eq!(second, vec![6.0, 9.0]);
        // f64 accumulation then one narrowing.
        let wide: Vec<f32> = vec![1e8, 1.0, -1e8];
        let w: Vec<f32> = vec![1.0, 1.0, 1.0];
        assert_eq!(linear(&wide, 1, 3, &w, 0, 1), vec![1.0]);
    }

    #[test]
    fn attention_is_causal_and_repeats_the_kv_head_across_the_gqa_group() {
        let cfg = config();
        let seq = cfg.seq;
        let heads = cfg.heads;
        let kv_heads = cfg.kv_heads;
        let head_dim = cfg.head_dim;
        // v is a ramp per position, so attending to future tokens is visible.
        let v: Vec<f32> = (0..seq * kv_heads * head_dim).map(|i| i as f32).collect();
        let q = vec![1.0f32; (seq * heads * head_dim) as usize];
        let k = vec![1.0f32; (seq * kv_heads * head_dim) as usize];
        let attn = causal_gqa(
            &q,
            &k,
            &v,
            seq,
            heads,
            kv_heads,
            head_dim,
            &ForwardOptions::default(),
        );
        // Row 0 can only see position 0, so its output is v[position 0] exactly.
        for head in 0..heads as usize {
            for d in 0..head_dim as usize {
                assert_eq!(
                    attn[head * head_dim as usize + d],
                    v[d],
                    "head {head} dim {d}"
                );
            }
        }
        // Row seq-1 sees everything, so it is not v[seq-1].
        let last = ((seq - 1) * heads * head_dim) as usize;
        assert_ne!(
            &attn[last..last + head_dim as usize],
            &v[..head_dim as usize]
        );
        // Both heads read kv head 0 (heads / kv_heads == 2), so with identical q
        // rows their outputs agree.
        let h0 = &attn[last..last + head_dim as usize];
        let h1 = &attn[last + head_dim as usize..last + 2 * head_dim as usize];
        assert_eq!(h0, h1);
        // The non-causal rewrite changes row 0 -- unless seq == 1.
        let open = causal_gqa(
            &q,
            &k,
            &v,
            seq,
            heads,
            kv_heads,
            head_dim,
            &ForwardOptions {
                non_causal: true,
                ..ForwardOptions::default()
            },
        );
        assert_ne!(open[..head_dim as usize], attn[..head_dim as usize]);
    }

    #[test]
    fn zero_projections_leave_the_residual_stream_unnormalized() {
        // With zero qkv/o/mlp weights the only surviving path is the residual, so
        // the output is the input embeddings EXACTLY -- which is only true because
        // there is no final norm (`encoder.cpp:242-243`).
        let cfg = config();
        let mut weights = build_weights(&cfg);
        for layer in 0..cfg.config_layers {
            let p = format!("layers.{layer}.");
            for name in [
                "self_attn.qkv_proj.weight",
                "self_attn.o_proj.weight",
                "mlp.gate_up_proj.weight",
                "mlp.down_proj.weight",
            ] {
                let full = format!("{p}{name}");
                let shape = weights.shape(&full).to_vec();
                let zeros = vec![0.0f32; shape.iter().product::<i64>() as usize];
                weights.replace(&full, zeros);
            }
        }
        let inputs = build_inputs(&cfg);
        let out = text_forward(&cfg, &weights, &inputs.embeds, &inputs.positions, None, &[]);
        assert_eq!(out, inputs.embeds);
        // A final norm of the same tensor would not be the identity here.
        let normed = rms_norm_rows(
            &out,
            cfg.seq,
            cfg.hidden,
            weights.get("layers.2.post_attention_layernorm.weight"),
            cfg.rms_norm_eps,
        );
        assert_ne!(normed, out);
        let mutated = text_forward_with(
            &cfg,
            &weights,
            &inputs.embeds,
            &inputs.positions,
            None,
            &[],
            &ForwardOptions {
                final_norm: true,
                ..ForwardOptions::default()
            },
        );
        assert_eq!(mutated, normed);
    }

    #[test]
    fn deepstack_is_additive_on_visual_rows_and_only_the_first_layers() {
        let cfg = config();
        let weights = build_weights(&cfg);
        let inputs = build_inputs(&cfg);
        let plain = text_forward(&cfg, &weights, &inputs.embeds, &inputs.positions, None, &[]);
        let zeroed: Vec<Vec<f32>> = inputs
            .deepstack
            .iter()
            .map(|block| vec![0.0f32; block.len()])
            .collect();
        let with_zero = text_forward(
            &cfg,
            &weights,
            &inputs.embeds,
            &inputs.positions,
            Some(&inputs.visual_mask),
            &zeroed,
        );
        // Zero DeepStack == plain, exactly (the add is additive, not a rewrite).
        assert_eq!(plain, with_zero);
        let with_ds = text_forward(
            &cfg,
            &weights,
            &inputs.embeds,
            &inputs.positions,
            Some(&inputs.visual_mask),
            &inputs.deepstack,
        );
        assert_ne!(with_ds, plain);
        // Row locality holds for the layer that ADDS the block: with a single
        // executed layer only rows 1 and 3 (the visual ones) move. With the full
        // 3-layer stack the add propagates through the later layers' attention,
        // which is why the registry's property only pins the zero-DeepStack case.
        let one_layer = TextConfig {
            selected_layer: 1,
            ..cfg
        };
        let one_plain = text_forward(
            &one_layer,
            &weights,
            &inputs.embeds,
            &inputs.positions,
            None,
            &[],
        );
        let one_ds = text_forward(
            &one_layer,
            &weights,
            &inputs.embeds,
            &inputs.positions,
            Some(&inputs.visual_mask),
            &inputs.deepstack,
        );
        for s in 0..cfg.seq as usize {
            let moved = (0..cfg.hidden as usize).any(|i| {
                one_ds[s * cfg.hidden as usize + i] != one_plain[s * cfg.hidden as usize + i]
            });
            assert_eq!(moved, inputs.visual_mask[s], "row {s}");
        }
        // The add is exactly DeepStack block 0 on those rows (layer 0 only).
        let mut expected = one_plain.clone();
        let mut visual_index = 0usize;
        for s in 0..cfg.seq as usize {
            if !inputs.visual_mask[s] {
                continue;
            }
            for i in 0..cfg.hidden as usize {
                expected[s * cfg.hidden as usize + i] +=
                    inputs.deepstack[0][visual_index * cfg.hidden as usize + i];
            }
            visual_index += 1;
        }
        assert_eq!(one_ds, expected);
        // The forward consumes as many blocks as the LIST carries, up to the
        // number of executed layers (`:227`): a third block lands in layer 2, and a
        // fourth is ignored, because only 3 layers run.
        let mut three = inputs.deepstack.clone();
        three.push(vec![1.0f32; inputs.deepstack[0].len()]);
        let with_three = text_forward(
            &cfg,
            &weights,
            &inputs.embeds,
            &inputs.positions,
            Some(&inputs.visual_mask),
            &three,
        );
        assert_ne!(with_three, with_ds);
        let mut four = three.clone();
        four.push(vec![2.0f32; inputs.deepstack[0].len()]);
        let with_four = text_forward(
            &cfg,
            &weights,
            &inputs.embeds,
            &inputs.positions,
            Some(&inputs.visual_mask),
            &four,
        );
        assert_eq!(with_four, with_three);
    }

    /// Max absolute departure of `candidate` from `baseline`.
    fn max_abs(candidate: &[f32], baseline: &[f32]) -> f32 {
        candidate
            .iter()
            .zip(baseline)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn forward_options_are_constructive() {
        let cfg = config();
        let weights = build_weights(&cfg);
        let inputs = build_inputs(&cfg);
        let baseline = text_forward(
            &cfg,
            &weights,
            &inputs.embeds,
            &inputs.positions,
            Some(&inputs.visual_mask),
            &inputs.deepstack,
        );
        let mutations = [
            (
                "final_norm",
                ForwardOptions {
                    final_norm: true,
                    ..Default::default()
                },
            ),
            (
                "untruncated_layers",
                ForwardOptions {
                    untruncated_layers: true,
                    ..Default::default()
                },
            ),
            (
                "deepstack_all_layers",
                ForwardOptions {
                    deepstack_all_layers: true,
                    ..Default::default()
                },
            ),
            (
                "deepstack_dropped",
                ForwardOptions {
                    deepstack_dropped: true,
                    ..Default::default()
                },
            ),
            (
                "ungated_mlp",
                ForwardOptions {
                    ungated_mlp: true,
                    ..Default::default()
                },
            ),
            (
                "non_causal",
                ForwardOptions {
                    non_causal: true,
                    ..Default::default()
                },
            ),
            (
                "no_qk_norm",
                ForwardOptions {
                    no_qk_norm: true,
                    ..Default::default()
                },
            ),
            (
                "no_rope",
                ForwardOptions {
                    no_rope: true,
                    ..Default::default()
                },
            ),
        ];
        for (name, options) in mutations {
            let out = text_forward_with(
                &cfg,
                &weights,
                &inputs.embeds,
                &inputs.positions,
                Some(&inputs.visual_mask),
                &inputs.deepstack,
                &options,
            );
            assert!(
                !options.is_nondisc(),
                "{name} must not be registered as non-discriminating"
            );
            // Discriminating means LEAVING THE CASE GATE, not just moving a byte:
            // the `l2.encoder.text_tower` keys are compared at f32_block (1e-5).
            let delta = max_abs(&out, &baseline);
            assert!(
                delta > 1e-5,
                "{name} must leave the case gate, moved {delta}"
            );
        }
        let nondisc = [
            (
                "silu_f64",
                ForwardOptions {
                    silu_f64: true,
                    ..Default::default()
                },
            ),
            (
                "attn_f32_scores",
                ForwardOptions {
                    attn_f32_scores: true,
                    ..Default::default()
                },
            ),
            (
                "gqa_head_mod",
                ForwardOptions {
                    gqa_head_mod: true,
                    ..Default::default()
                },
            ),
            (
                "mrope_temporal_only",
                ForwardOptions {
                    mrope_temporal_only: true,
                    ..Default::default()
                },
            ),
        ];
        for (name, options) in nondisc {
            let out = text_forward_with(
                &cfg,
                &weights,
                &inputs.embeds,
                &inputs.positions,
                Some(&inputs.visual_mask),
                &inputs.deepstack,
                &options,
            );
            assert!(options.is_nondisc(), "{name} must be registered");
            let delta = max_abs(&out, &baseline);
            assert!(
                delta <= 1e-5,
                "{name} must stay inside the case gate, moved {delta}"
            );
        }
    }

    #[test]
    fn weight_bag_declares_every_config_layer_and_checks_its_shape() {
        let cfg = config();
        let weights = build_weights(&cfg);
        // 1 embedding + 4 config layers x 8 tensors.
        assert_eq!(weights.keys().len(), 1 + 4 * 8);
        assert_eq!(
            weights.shape("layers.3.self_attn.qkv_proj.weight"),
            [32, 16]
        );
        assert_eq!(weights.shape("layers.3.self_attn.q_norm.weight"), [8]);
        assert_eq!(weights.shape("layers.3.mlp.gate_up_proj.weight"), [64, 16]);
        assert_eq!(weights.shape("layers.3.mlp.down_proj.weight"), [16, 32]);
        assert_eq!(weights.shape("embed_tokens.weight"), [32, 16]);
        assert_eq!(weights.get("layers.0.self_attn.q_norm.weight").len(), 8);
    }

    #[test]
    fn inputs_follow_the_twin_and_count_the_visual_rows() {
        let cfg = config();
        let inputs = build_inputs(&cfg);
        assert_eq!(inputs.embeds.len(), (cfg.seq * cfg.hidden) as usize);
        assert_eq!(inputs.visual_mask, vec![false, true, false, true, false]);
        assert_eq!(inputs.num_visual(), 2);
        assert_eq!(inputs.positions[0], inputs.positions[1]);
        assert_eq!(inputs.positions[1], inputs.positions[2]);
        assert_eq!(inputs.deepstack.len(), cfg.deepstack_layers as usize);
        assert_eq!(inputs.deepstack[0].len(), (2 * cfg.hidden) as usize);
    }

    #[test]
    #[should_panic(expected = "require a visual position mask")]
    fn deepstack_without_a_visual_mask_is_rejected() {
        let cfg = config();
        let weights = build_weights(&cfg);
        let inputs = build_inputs(&cfg);
        let _ = text_forward(
            &cfg,
            &weights,
            &inputs.embeds,
            &inputs.positions,
            None,
            &inputs.deepstack,
        );
    }

    #[test]
    #[should_panic(expected = "head_dim must be even")]
    fn mrope_rejects_an_odd_head_dim() {
        let positions = [vec![0i64], vec![0], vec![0]];
        let _ = encoder_mrope(&positions, 1, 7, 10_000.0, [2, 1, 1], false);
    }
}
