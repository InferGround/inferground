//! Qwen3-VL vision-tower surround (slice P4.2-c5b): patch embedding, bilinearly
//! interpolated position embeddings, the 2D rotary table, the block stack with
//! per-frame `cu_seqlens`, and the patch mergers.
//!
//! Ported from `scripts/mxh3/upstream/cpp/minimax_h3_encoder.cpp`
//! (`MiniMaxH3VisionPosEmbedInterpolate :430-496`, `MiniMaxH3VisionRotary :500-538`,
//! `PatchMerger :545-568`, `MiniMaxH3VisionTowerForward :572-641`) with the twin
//! `scripts/mxh3/h3_ref_encoder.py` (`vision_pos_embed_interpolate :303-339`,
//! `vision_rotary :342-362`, `patch_merger :365-386`, `vision_tower_forward :389-443`)
//! as the executable cross-check.
//!
//! # Why this file duplicates three helpers from `encoder::vision`
//!
//! The P4.2-c5a module keeps `split_qkv`, `segmented_attention` and its exact-erf
//! GELU private, and its `VisionWeightBag` has no public constructor, so the tower
//! cannot call `vision::vision_block` with `blocks.<layer>.` keys. This module
//! therefore re-implements those three helpers locally with the same recipes and
//! citations, and reuses the PUBLIC primitives ([`vision::layer_norm_last_dim`],
//! [`vision::linear_bias`], [`vision::vision_rope`], [`vision::gelu_tanh`]).
//! Exporting the three private items from `vision.rs` would let both slices share
//! one copy; that is a follow-up refactor, not a behaviour change.
//!
//! # The two GELU variants are not interchangeable
//!
//! The block MLP uses the tanh approximation; BOTH mergers use exact-erf GELU
//! (`PatchMerger :545-546`, twin `:365-368`). And the two merger norm widths
//! differ: the final merger norms the PRE-shuffle width `dim`, the DeepStack
//! mergers the POST-shuffle width `dim * merge * merge` (`:552-559`).

use crate::encoder::vision::{
    self, layer_norm_last_dim, linear_bias, vision_rope, VisionBlockConfig,
};
use crate::h3rand::{h3_rand_f32, make_param_f32};

/// The reduced vision-tower geometry (`h3_ref_encoder.py:297-300 (VISION_TOWER)`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisionTowerConfig {
    pub dim: i64,
    pub heads: i64,
    pub intermediate: i64,
    pub depth: i64,
    pub patch: i64,
    pub temporal_patch: i64,
    pub in_channels: i64,
    pub merge: i64,
    pub out_hidden: i64,
    pub num_position_embeddings: i64,
    pub rope_theta: f64,
    pub deepstack_indexes: &'static [i64],
    pub grid_thw: &'static [[i64; 3]],
    pub eps: f64,
}

/// The case's reduced config. `cases.py` reads the same table from the twin
/// (`enc.VISION_TOWER`), and the emitted scalars cross-check it against the golden.
pub const VISION_TOWER: VisionTowerConfig = VisionTowerConfig {
    dim: 16,
    heads: 2,
    intermediate: 32,
    depth: 2,
    patch: 2,
    temporal_patch: 2,
    in_channels: 3,
    merge: 2,
    out_hidden: 16,
    num_position_embeddings: 16,
    rope_theta: 10_000.0,
    deepstack_indexes: &[0],
    grid_thw: &[[1, 4, 4], [1, 2, 2]],
    eps: 1e-6,
};

impl VisionTowerConfig {
    pub fn patch_elems(&self) -> i64 {
        self.in_channels * self.temporal_patch * self.patch * self.patch
    }

    pub fn tokens(&self) -> i64 {
        self.grid_thw
            .iter()
            .map(|grid| grid[0] * grid[1] * grid[2])
            .sum()
    }

    pub fn head_dim(&self) -> i64 {
        self.dim / self.heads
    }

    pub fn merged_width(&self) -> i64 {
        self.dim * self.merge * self.merge
    }

    pub fn block_config(&self) -> VisionBlockConfig {
        VisionBlockConfig {
            dim: self.dim,
            heads: self.heads,
            intermediate: self.intermediate,
            seq: self.tokens(),
            eps: self.eps,
        }
    }
}

/// The deliberately-wrong switches (plus the registered non-discriminating ones).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TowerOptions {
    /// `hf = round(idx)` instead of the reference's `.int()` truncation.
    pub pos_embed_round: bool,
    /// Take the bilinear corners as `(wc, hf)` / `(wf, hc)` instead of `(hf, wc)`.
    pub pos_embed_hw_swapped: bool,
    /// Skip the spatial-merge permutation and emit the plane row-major.
    pub no_merge_permute: bool,
    /// Give BOTH mergers the DeepStack (post-shuffle) norm width.
    pub merger_norms_swapped: bool,
    /// Use the block's tanh GELU in the mergers instead of exact-erf.
    pub merger_erf_to_tanh: bool,
    /// Feed the DeepStack mergers the LAST layer instead of the pinned index.
    pub deepstack_layer_offset: bool,
    /// Emit the rotary ids column-first.
    pub rotary_col_row_swapped: bool,
    /// One `cu_seqlens` segment per token instead of per frame.
    pub cu_seqlens_per_token: bool,
    /// Drop the patch-embedding bias.
    pub patch_embed_no_bias: bool,
    /// Registered: fp32 LayerNorm accumulation (the block switch, re-used here).
    pub layernorm_f32: bool,
    /// Registered: rotate in f64 instead of f32 (the block switch, re-used here).
    pub rope_f64: bool,
}

impl TowerOptions {
    pub fn is_nondisc(&self) -> bool {
        self.layernorm_f32 || self.rope_f64
    }
}

/// A named tensor bag for the tower, keyed exactly as the C++ suite keys it.
pub struct TowerWeightBag {
    names: Vec<String>,
    shapes: Vec<Vec<i64>>,
    data: Vec<Vec<f32>>,
}

impl TowerWeightBag {
    fn new() -> TowerWeightBag {
        TowerWeightBag {
            names: Vec::new(),
            shapes: Vec::new(),
            data: Vec::new(),
        }
    }

    fn push(&mut self, name: &str, shape: Vec<i64>, data: Vec<f32>) {
        let elements: i64 = shape.iter().product();
        assert!(
            elements == data.len() as i64,
            "minimax_h3 tower: {name} declares {shape:?} ({elements}) but carries {}",
            data.len()
        );
        self.names.push(name.to_string());
        self.shapes.push(shape);
        self.data.push(data);
    }

    pub fn get(&self, name: &str) -> &[f32] {
        match self.names.iter().position(|entry| entry == name) {
            Some(index) => &self.data[index],
            None => panic!("minimax_h3 tower: no weight named {name}"),
        }
    }

    pub fn shape(&self, name: &str) -> &[i64] {
        match self.names.iter().position(|entry| entry == name) {
            Some(index) => &self.shapes[index],
            None => panic!("minimax_h3 tower: no weight named {name}"),
        }
    }

    pub fn keys(&self) -> &[String] {
        &self.names
    }

    pub fn len(&self) -> usize {
        self.names.len()
    }

    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }
}

/// Draw one tensor exactly like the oracle: stream `"encoder.tower." + name`,
/// `(h3_rand(stream, count) * scale + offset)` stored as f32
/// (`cases.py:_tower_weights`).
fn draw(name: &str, count: i64, scale: f64, offset: f64) -> Vec<f32> {
    make_param_f32(
        &format!("encoder.tower.{name}"),
        count as usize,
        scale,
        offset,
    )
}

/// Build the tower's weights from the shared H3Rand streams (no weight bytes are
/// checked in). Mirrors `cases.py:_tower_weights`: norms are `(0.1, 1.0)` for the
/// weight and `(0.05, 0.0)` for the bias, everything else `0.1` / `0.05`.
pub fn build_weights(config: &VisionTowerConfig) -> TowerWeightBag {
    let dim = config.dim;
    let inter = config.intermediate;
    let merged = config.merged_width();
    let patch_elems = config.patch_elems();
    let mut bag = TowerWeightBag::new();

    // `norm()` in cases.py first draws `patch_embed.proj.weight` at width `dim`,
    // then the explicit matrix draw OVERWRITES it with the `[dim, patch_elems]`
    // map. The h3_rand stream is a pure function of (name, count), so the
    // discarded draw has no side effect; the kept values are the matrix draw.
    bag.push(
        "patch_embed.proj.bias",
        vec![dim],
        draw("patch_embed.proj.bias", dim, 0.05, 0.0),
    );
    bag.push(
        "patch_embed.proj.weight",
        vec![dim, patch_elems],
        draw("patch_embed.proj.weight", dim * patch_elems, 0.1, 0.0),
    );
    bag.push(
        "pos_embed.weight",
        vec![config.num_position_embeddings, dim],
        draw(
            "pos_embed.weight",
            config.num_position_embeddings * dim,
            0.1,
            0.0,
        ),
    );

    for layer in 0..config.depth {
        let b = format!("blocks.{layer}.");
        for (suffix, width) in [("norm1", dim), ("norm2", dim)] {
            bag.push(
                &format!("{b}{suffix}.weight"),
                vec![width],
                draw(&format!("{b}{suffix}.weight"), width, 0.1, 1.0),
            );
            bag.push(
                &format!("{b}{suffix}.bias"),
                vec![width],
                draw(&format!("{b}{suffix}.bias"), width, 0.05, 0.0),
            );
        }
        bag.push(
            &format!("{b}attn.qkv.weight"),
            vec![3 * dim, dim],
            draw(&format!("{b}attn.qkv.weight"), 3 * dim * dim, 0.1, 0.0),
        );
        bag.push(
            &format!("{b}attn.qkv.bias"),
            vec![3 * dim],
            draw(&format!("{b}attn.qkv.bias"), 3 * dim, 0.05, 0.0),
        );
        bag.push(
            &format!("{b}attn.proj.weight"),
            vec![dim, dim],
            draw(&format!("{b}attn.proj.weight"), dim * dim, 0.1, 0.0),
        );
        bag.push(
            &format!("{b}attn.proj.bias"),
            vec![dim],
            draw(&format!("{b}attn.proj.bias"), dim, 0.05, 0.0),
        );
        bag.push(
            &format!("{b}mlp.linear_fc1.weight"),
            vec![inter, dim],
            draw(&format!("{b}mlp.linear_fc1.weight"), inter * dim, 0.1, 0.0),
        );
        bag.push(
            &format!("{b}mlp.linear_fc1.bias"),
            vec![inter],
            draw(&format!("{b}mlp.linear_fc1.bias"), inter, 0.05, 0.0),
        );
        bag.push(
            &format!("{b}mlp.linear_fc2.weight"),
            vec![dim, inter],
            draw(&format!("{b}mlp.linear_fc2.weight"), dim * inter, 0.1, 0.0),
        );
        bag.push(
            &format!("{b}mlp.linear_fc2.bias"),
            vec![dim],
            draw(&format!("{b}mlp.linear_fc2.bias"), dim, 0.05, 0.0),
        );
    }

    // The final merger norms the PRE-shuffle width `dim`; the DeepStack mergers
    // norm the POST-shuffle width `merged` (`cases.py:_tower_weights` comments).
    for (prefix, norm_width) in [("merger".to_string(), dim)].into_iter().chain(
        (0..config.deepstack_indexes.len()).map(|d| (format!("deepstack_merger_list.{d}"), merged)),
    ) {
        bag.push(
            &format!("{prefix}.norm.weight"),
            vec![norm_width],
            draw(&format!("{prefix}.norm.weight"), norm_width, 0.1, 1.0),
        );
        bag.push(
            &format!("{prefix}.norm.bias"),
            vec![norm_width],
            draw(&format!("{prefix}.norm.bias"), norm_width, 0.05, 0.0),
        );
        bag.push(
            &format!("{prefix}.linear_fc1.weight"),
            vec![merged, merged],
            draw(
                &format!("{prefix}.linear_fc1.weight"),
                merged * merged,
                0.1,
                0.0,
            ),
        );
        bag.push(
            &format!("{prefix}.linear_fc1.bias"),
            vec![merged],
            draw(&format!("{prefix}.linear_fc1.bias"), merged, 0.05, 0.0),
        );
        bag.push(
            &format!("{prefix}.linear_fc2.weight"),
            vec![config.out_hidden, merged],
            draw(
                &format!("{prefix}.linear_fc2.weight"),
                config.out_hidden * merged,
                0.1,
                0.0,
            ),
        );
        bag.push(
            &format!("{prefix}.linear_fc2.bias"),
            vec![config.out_hidden],
            draw(
                &format!("{prefix}.linear_fc2.bias"),
                config.out_hidden,
                0.05,
                0.0,
            ),
        );
    }
    bag
}

/// The patch input: `[tokens, patch_elems]` from `encoder.tower.pixels`
/// (`cases.py:_tower_patches`).
pub fn build_patches(config: &VisionTowerConfig) -> Vec<f32> {
    let values = h3_rand_f32(
        "encoder.tower.pixels",
        (config.tokens() * config.patch_elems()) as usize,
    );
    assert_eq!(values.len() as i64, config.tokens() * config.patch_elems());
    values
}

/// The per-frame `cu_seqlens` (`MiniMaxH3VisionTowerForward :625-630`;
/// twin `:422-427`): `h * w` tokens repeated `t` times per image, cumulative.
pub fn frame_cu_seqlens(config: &VisionTowerConfig, per_token: bool) -> Vec<i64> {
    let mut cu = vec![0i64];
    for grid in config.grid_thw {
        let (t, h, w) = (grid[0], grid[1], grid[2]);
        let frame_tokens = h * w;
        if per_token {
            for _ in 0..(t * frame_tokens) {
                cu.push(cu.last().copied().unwrap_or(0) + 1);
            }
        } else {
            for _ in 0..t {
                cu.push(cu.last().copied().unwrap_or(0) + frame_tokens);
            }
        }
    }
    cu
}

/// Bilinearly interpolate the learned position grid onto each image's patch grid,
/// then permute into SPATIAL-MERGE order (`:430-496`; twin `:303-339`).
pub fn pos_embed_interpolate(
    table: &[f32],
    num_grid_per_side: i64,
    dim: i64,
    grid_thw: &[[i64; 3]],
    merge: i64,
    options: &TowerOptions,
) -> Vec<f32> {
    assert!(
        num_grid_per_side > 0 && dim > 0 && merge > 0,
        "minimax_h3 tower: position-embed dimensions must be positive"
    );
    assert_eq!(
        table.len() as i64,
        num_grid_per_side * num_grid_per_side * dim,
        "minimax_h3 tower: position-embed table is not [n*n, dim]"
    );
    let linspace = |count: i64| -> Vec<f64> {
        if count == 1 {
            return vec![0.0];
        }
        let step = (num_grid_per_side - 1) as f64 / (count - 1) as f64;
        (0..count).map(|i| i as f64 * step).collect()
    };

    let mut out: Vec<f32> = Vec::new();
    for grid in grid_thw {
        let (t, h, w) = (grid[0], grid[1], grid[2]);
        assert!(
            h % merge == 0 && w % merge == 0,
            "minimax_h3 tower: the patch grid must divide by the merge size"
        );
        let h_idxs = linspace(h);
        let w_idxs = linspace(w);
        let mut plane = vec![0f32; (h * w * dim) as usize];
        for i in 0..h {
            // `.int()` TRUNCATES; the indices are non-negative here, so truncation
            // and floor agree, but the mutation arm rounds instead.
            let hf = if options.pos_embed_round {
                h_idxs[i as usize].round() as i64
            } else {
                h_idxs[i as usize] as i64
            };
            let hc = (hf + 1).min(num_grid_per_side - 1);
            let dh = h_idxs[i as usize] - hf as f64;
            for j in 0..w {
                let wf = if options.pos_embed_round {
                    w_idxs[j as usize].round() as i64
                } else {
                    w_idxs[j as usize] as i64
                };
                let wc = (wf + 1).min(num_grid_per_side - 1);
                let dw = w_idxs[j as usize] - wf as f64;
                // (hf, wf), (hf, wc), (hc, wf), (hc, wc) in that order (twin
                // `:324-326`); the swap arm crosses the two axes.
                let (r0, r1) = if options.pos_embed_hw_swapped {
                    (wf, wc)
                } else {
                    (hf, hc)
                };
                let (c0, c1) = if options.pos_embed_hw_swapped {
                    (hf, hc)
                } else {
                    (wf, wc)
                };
                let idx = [
                    r0 * num_grid_per_side + c0,
                    r0 * num_grid_per_side + c1,
                    r1 * num_grid_per_side + c0,
                    r1 * num_grid_per_side + c1,
                ];
                let wt = [
                    (1.0 - dh) * (1.0 - dw),
                    (1.0 - dh) * dw,
                    dh * (1.0 - dw),
                    dh * dw,
                ];
                let base = ((i * w + j) * dim) as usize;
                for c in 0..dim as usize {
                    let mut acc = 0f64;
                    for k in 0..4 {
                        let at = (idx[k] * dim) as usize + c;
                        acc += table[at] as f64 * wt[k];
                    }
                    plane[base + c] = acc as f32;
                }
            }
        }

        if options.no_merge_permute {
            out.extend_from_slice(&plane);
            continue;
        }
        // repeat over t, then view(t, h/m, m, w/m, m, -1).permute(...).flatten:
        // the spatial-merge order the rotary ids and the merger both assume.
        let (mh, mw) = (h / merge, w / merge);
        for _frame in 0..t {
            for bh in 0..mh {
                for bw in 0..mw {
                    for ih in 0..merge {
                        for iw in 0..merge {
                            let row = (bh * merge + ih) * w + (bw * merge + iw);
                            let at = (row * dim) as usize;
                            out.extend_from_slice(&plane[at..at + dim as usize]);
                        }
                    }
                }
            }
        }
    }
    out
}

/// 2D rotary ids in spatial-merge order (`:500-538`; twin `:342-362`).
///
/// Returns `tokens * (2 * (rotary_dim / 2))` values: per token, the row ids then
/// the column ids, each run multiplied by `inv[f] = theta^(-2f/rotary_dim)`.
pub fn vision_rotary(
    grid_thw: &[[i64; 3]],
    merge: i64,
    rotary_dim: i64,
    theta: f64,
    options: &TowerOptions,
) -> Vec<f32> {
    assert!(
        rotary_dim > 0 && rotary_dim % 2 == 0 && merge > 0,
        "minimax_h3 tower: rotary_dim must be even and merge positive"
    );
    let freqs = rotary_dim / 2;
    let inv: Vec<f64> = (0..freqs)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / rotary_dim as f64))
        .collect();

    let mut out: Vec<f32> = Vec::new();
    for grid in grid_thw {
        let (t, h, w) = (grid[0], grid[1], grid[2]);
        let (mh, mw) = (h / merge, w / merge);
        let mut one: Vec<f32> = Vec::new();
        for bh in 0..mh {
            for bw in 0..mw {
                for ih in 0..merge {
                    for iw in 0..merge {
                        let row = bh * merge + ih;
                        let col = bw * merge + iw;
                        let (first, second) = if options.rotary_col_row_swapped {
                            (col, row)
                        } else {
                            (row, col)
                        };
                        for f in 0..freqs {
                            one.push((first as f64 * inv[f as usize]) as f32);
                        }
                        for f in 0..freqs {
                            one.push((second as f64 * inv[f as usize]) as f32);
                        }
                    }
                }
            }
        }
        for _frame in 0..t {
            out.extend_from_slice(&one);
        }
    }
    out
}

/// Build the `[tokens, head_dim]` cos/sin tables from the rotary ids
/// (`:611-623`; twin `:411-420`): the first `head_dim/2` dims are duplicated into
/// the second half.
pub fn tower_cos_sin(
    grid_thw: &[[i64; 3]],
    merge: i64,
    head_dim: i64,
    theta: f64,
    options: &TowerOptions,
) -> (Vec<f32>, Vec<f32>) {
    let tokens: i64 = grid_thw.iter().map(|g| g[0] * g[1] * g[2]).sum();
    let rot = head_dim / 2;
    let axes = vision_rotary(grid_thw, merge, rot, theta, options);
    assert_eq!(axes.len() as i64, tokens * rot);
    let mut cos = vec![0f32; (tokens * head_dim) as usize];
    let mut sin = vec![0f32; (tokens * head_dim) as usize];
    for s in 0..tokens {
        for i in 0..rot {
            let angle = axes[(s * rot + i) as usize] as f64;
            let c = angle.cos() as f32;
            let sn = angle.sin() as f32;
            let base = (s * head_dim) as usize;
            cos[base + i as usize] = c;
            cos[base + (rot + i) as usize] = c;
            sin[base + i as usize] = sn;
            sin[base + (rot + i) as usize] = sn;
        }
    }
    (cos, sin)
}

/// Exact-erf GELU, used by BOTH mergers (`PatchMerger :545-546`).
///
/// `erf` is the Abramowitz & Stegun 7.1.26 approximation (|error| < 1.5e-7), the
/// same recipe as `encoder::vision`'s private `erf_approx`; see the module docs
/// for why it is duplicated rather than shared.
fn gelu_erf(x: f32) -> f32 {
    let xd = x as f64;
    // nn.GELU() is `0.5 * x * (1 + erf(x / sqrt(2)))`; the `/ sqrt(2)` is inside the
    // erf, and leaving it out is a ~7-abs-units error on the summed activation.
    let scaled = xd / std::f64::consts::SQRT_2;
    let sign = if scaled < 0.0 { -1.0 } else { 1.0 };
    let ax = scaled.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erf = sign * (1.0 - poly * (-ax * ax).exp());
    (0.5 * xd * (1.0 + erf)) as f32
}

/// Copy the q/k/v slices out of the fused qkv projection
/// (`:335-344`; twin `:99-107`): the fused row is `[q_all | k_all | v_all]`.
fn split_qkv(
    qkv: &[f32],
    seq: i64,
    dim: i64,
    heads: i64,
    head_dim: i64,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut q = vec![0f32; (seq * dim) as usize];
    let mut k = vec![0f32; (seq * dim) as usize];
    let mut v = vec![0f32; (seq * dim) as usize];
    assert_eq!(heads * head_dim, dim, "minimax_h3 tower: heads * head_dim");
    for s in 0..seq {
        let row = &qkv[(s * 3 * dim) as usize..((s + 1) * 3 * dim) as usize];
        for i in 0..dim as usize {
            let index = (s * dim) as usize + i;
            q[index] = row[i];
            k[index] = row[i + dim as usize];
            v[index] = row[i + 2 * dim as usize];
        }
    }
    (q, k, v)
}

/// Non-causal attention segmented by `cu_seqlens`
/// (`:363-402`; twin `:109-125`), fp64 scores and softmax.
fn segmented_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    heads: i64,
    head_dim: i64,
    cu_seqlens: &[i64],
) -> Vec<f32> {
    assert!(
        heads > 0 && head_dim > 0 && q.len().is_multiple_of((heads * head_dim) as usize),
        "minimax_h3 tower: attention states are not [seq, heads, head_dim]"
    );
    let seq = q.len() as i64 / (heads * head_dim);
    assert_eq!(k.len(), q.len(), "minimax_h3 tower: attention k/q length");
    assert_eq!(v.len(), q.len(), "minimax_h3 tower: attention v/q length");
    let mut attn = vec![0f32; (seq * heads * head_dim) as usize];
    let scale = 1.0 / (head_dim as f64).sqrt();
    let segments: Vec<(i64, i64)> = cu_seqlens.windows(2).map(|w| (w[0], w[1])).collect();
    for (begin, end) in segments {
        assert!(
            begin >= 0 && end <= seq && end >= begin,
            "minimax_h3 tower: cu_seqlens must be monotonic within [0, seq]"
        );
        if end <= begin {
            continue;
        }
        for head in 0..heads {
            for i in begin..end {
                let mut scores = vec![0f64; (end - begin) as usize];
                let mut max_score = f64::NEG_INFINITY;
                for j in begin..end {
                    let mut dot = 0f64;
                    for d in 0..head_dim {
                        let qi = q[((i * heads + head) * head_dim + d) as usize] as f64;
                        let kj = k[((j * heads + head) * head_dim + d) as usize] as f64;
                        dot += qi * kj;
                    }
                    let score = dot * scale;
                    scores[(j - begin) as usize] = score;
                    if score > max_score {
                        max_score = score;
                    }
                }
                let mut denom = 0f64;
                for value in scores.iter_mut() {
                    *value = (*value - max_score).exp();
                    denom += *value;
                }
                assert!(denom > 0.0, "minimax_h3 tower: empty softmax row");
                for d in 0..head_dim {
                    let mut acc = 0f64;
                    for j in 0..(end - begin) as usize {
                        acc += scores[j]
                            * v[(((begin + j as i64) * heads + head) * head_dim + d) as usize]
                                as f64;
                    }
                    attn[((i * heads + head) * head_dim + d) as usize] = (acc / denom) as f32;
                }
            }
        }
    }
    attn
}

/// One vision block with a weight-name prefix (`blocks.<layer>.`).
///
/// The eight positional parameters mirror the ported signature (hidden, config,
/// weights, cos, sin, cu_seqlens, prefix, options); bundling them into a struct
/// would only move the same data around.
#[allow(clippy::too_many_arguments)]
fn tower_block(
    hidden: &[f32],
    config: &VisionTowerConfig,
    weights: &TowerWeightBag,
    cos: &[f32],
    sin: &[f32],
    cu_seqlens: &[i64],
    prefix: &str,
    options: &TowerOptions,
) -> Vec<f32> {
    let seq = config.tokens();
    let dim = config.dim;
    let heads = config.heads;
    let head_dim = config.head_dim();
    let mut h = hidden.to_vec();

    let normed = layer_norm_last_dim(
        &h,
        seq,
        dim,
        weights.get(&format!("{prefix}.norm1.weight")),
        Some(weights.get(&format!("{prefix}.norm1.bias"))),
        config.eps,
        options.layernorm_f32,
    );
    let qkv = linear_bias(
        &normed,
        seq,
        dim,
        weights.get(&format!("{prefix}.attn.qkv.weight")),
        Some(weights.get(&format!("{prefix}.attn.qkv.bias"))),
        3 * dim,
    );
    let (mut q, mut k, v) = split_qkv(&qkv, seq, dim, heads, head_dim);
    vision_rope(&mut q, head_dim, cos, sin, false, options.rope_f64);
    vision_rope(&mut k, head_dim, cos, sin, false, options.rope_f64);

    let attn = segmented_attention(&q, &k, &v, heads, head_dim, cu_seqlens);
    let projected = linear_bias(
        &attn,
        seq,
        dim,
        weights.get(&format!("{prefix}.attn.proj.weight")),
        Some(weights.get(&format!("{prefix}.attn.proj.bias"))),
        dim,
    );
    for i in 0..h.len() {
        h[i] += projected[i];
    }

    let normed = layer_norm_last_dim(
        &h,
        seq,
        dim,
        weights.get(&format!("{prefix}.norm2.weight")),
        Some(weights.get(&format!("{prefix}.norm2.bias"))),
        config.eps,
        options.layernorm_f32,
    );
    let mut mid = linear_bias(
        &normed,
        seq,
        dim,
        weights.get(&format!("{prefix}.mlp.linear_fc1.weight")),
        Some(weights.get(&format!("{prefix}.mlp.linear_fc1.bias"))),
        config.intermediate,
    );
    for value in mid.iter_mut() {
        *value = vision::gelu_tanh(*value);
    }
    let down = linear_bias(
        &mid,
        seq,
        config.intermediate,
        weights.get(&format!("{prefix}.mlp.linear_fc2.weight")),
        Some(weights.get(&format!("{prefix}.mlp.linear_fc2.bias"))),
        dim,
    );
    for i in 0..h.len() {
        h[i] += down[i];
    }
    h
}

/// `PatchMerger` (`:545-568`; twin `:365-386`): LayerNorm -> fc1 -> exact-erf
/// GELU -> fc2, where `postshuffle` picks the norm width.
#[allow(clippy::too_many_arguments)]
pub fn patch_merger(
    weights: &TowerWeightBag,
    prefix: &str,
    x: &[f32],
    rows: i64,
    dim: i64,
    merged_width: i64,
    out_hidden: i64,
    postshuffle: bool,
    eps: f64,
    options: &TowerOptions,
) -> Vec<f32> {
    assert_eq!(
        x.len() as i64,
        rows * dim,
        "minimax_h3 tower: merger input is not [rows, dim]"
    );
    let groups = rows / (merged_width / dim);
    let normed = if postshuffle {
        layer_norm_last_dim(
            x,
            groups,
            merged_width,
            weights.get(&format!("{prefix}.norm.weight")),
            Some(weights.get(&format!("{prefix}.norm.bias"))),
            eps,
            options.layernorm_f32,
        )
    } else {
        layer_norm_last_dim(
            x,
            rows,
            dim,
            weights.get(&format!("{prefix}.norm.weight")),
            Some(weights.get(&format!("{prefix}.norm.bias"))),
            eps,
            options.layernorm_f32,
        )
    };
    let mut mid = linear_bias(
        &normed,
        groups,
        merged_width,
        weights.get(&format!("{prefix}.linear_fc1.weight")),
        Some(weights.get(&format!("{prefix}.linear_fc1.bias"))),
        merged_width,
    );
    for value in mid.iter_mut() {
        *value = if options.merger_erf_to_tanh {
            vision::gelu_tanh(*value)
        } else {
            gelu_erf(*value)
        };
    }
    linear_bias(
        &mid,
        groups,
        merged_width,
        weights.get(&format!("{prefix}.linear_fc2.weight")),
        Some(weights.get(&format!("{prefix}.linear_fc2.bias"))),
        out_hidden,
    )
}

/// The forwarded tower (`:572-641`; twin `:389-443`).
#[derive(Clone, Debug, PartialEq)]
pub struct TowerResult {
    /// `[tokens / merge^2, out_hidden]`, flattened.
    pub merged: Vec<f32>,
    /// One `[rows, out_hidden]` block per fired DeepStack merger.
    pub deepstack: Vec<Vec<f32>>,
    /// The per-frame segment boundaries actually used.
    pub cu_seqlens: Vec<i64>,
    /// `h * w * t` summed over the images.
    pub tokens: i64,
    /// `round(sqrt(num_position_embeddings))`.
    pub num_grid_per_side: i64,
}

pub fn vision_tower_forward(
    config: &VisionTowerConfig,
    weights: &TowerWeightBag,
    patches: &[f32],
    options: &TowerOptions,
) -> TowerResult {
    let tokens = config.tokens();
    let patch_elems = config.patch_elems();
    assert_eq!(
        patches.len() as i64,
        tokens * patch_elems,
        "minimax_h3 tower: patch input does not match the grid"
    );
    let num_grid_per_side = (config.num_position_embeddings as f64).sqrt().round() as i64;
    assert_eq!(
        num_grid_per_side * num_grid_per_side,
        config.num_position_embeddings,
        "minimax_h3 tower: num_position_embeddings must be a perfect square"
    );

    // patch_embed: a Conv3d whose kernel equals its stride is a linear map over the
    // flattened patch (`:589-594`; twin `:399-401`).
    let bias = if options.patch_embed_no_bias {
        None
    } else {
        Some(weights.get("patch_embed.proj.bias"))
    };
    let mut h = linear_bias(
        patches,
        tokens,
        patch_elems,
        weights.get("patch_embed.proj.weight"),
        bias,
        config.dim,
    );
    let pos = pos_embed_interpolate(
        weights.get("pos_embed.weight"),
        num_grid_per_side,
        config.dim,
        config.grid_thw,
        config.merge,
        options,
    );
    assert_eq!(
        pos.len(),
        h.len(),
        "minimax_h3 tower: position embedding size mismatch"
    );
    for (slot, value) in h.iter_mut().zip(&pos) {
        *slot += *value;
    }

    let (cos, sin) = tower_cos_sin(
        config.grid_thw,
        config.merge,
        config.head_dim(),
        config.rope_theta,
        options,
    );
    let cu_seqlens = frame_cu_seqlens(config, options.cu_seqlens_per_token);

    let merged_width = config.merged_width();
    let mut deepstack = Vec::new();
    for layer in 0..config.depth {
        h = tower_block(
            &h,
            config,
            weights,
            &cos,
            &sin,
            &cu_seqlens,
            &format!("blocks.{layer}"),
            options,
        );
        for (d, index) in config.deepstack_indexes.iter().enumerate() {
            let index = if options.deepstack_layer_offset {
                (index + 1) % config.depth
            } else {
                *index
            };
            if index != layer {
                continue;
            }
            deepstack.push(patch_merger(
                weights,
                &format!("deepstack_merger_list.{d}"),
                &h,
                tokens,
                config.dim,
                merged_width,
                config.out_hidden,
                true,
                config.eps,
                options,
            ));
        }
    }
    // The final merger norms the PRE-shuffle width with its own 16-wide norm; the
    // mutation feeds it the DeepStack merger's POST-shuffle norm instead (both the
    // weights and the flag move, so the widths stay consistent).
    let (final_prefix, final_postshuffle) = if options.merger_norms_swapped {
        ("deepstack_merger_list.0", true)
    } else {
        ("merger", false)
    };
    let merged = patch_merger(
        weights,
        final_prefix,
        &h,
        tokens,
        config.dim,
        merged_width,
        config.out_hidden,
        final_postshuffle,
        config.eps,
        options,
    );
    TowerResult {
        merged,
        deepstack,
        cu_seqlens,
        tokens,
        num_grid_per_side,
    }
}

/// Convenience wrapper: the clean forward with default options.
pub fn run_tower(config: &VisionTowerConfig) -> TowerResult {
    let weights = build_weights(config);
    let patches = build_patches(config);
    vision_tower_forward(config, &weights, &patches, &TowerOptions::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The clean forward over the pinned geometry, reused by the shape test.
    fn clean() -> (TowerWeightBag, Vec<f32>, TowerResult) {
        let config = VISION_TOWER;
        let weights = build_weights(&config);
        let patches = build_patches(&config);
        let result = vision_tower_forward(&config, &weights, &patches, &TowerOptions::default());
        (weights, patches, result)
    }

    #[test]
    fn perfect_square_is_required() {
        let mut config = VISION_TOWER;
        config.num_position_embeddings = 15;
        let weights = build_weights(&config);
        let patches = build_patches(&config);
        let error = std::panic::catch_unwind(|| {
            vision_tower_forward(&config, &weights, &patches, &TowerOptions::default());
        })
        .expect_err("15 is not a perfect square");
        let message = error
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_else(String::new);
        assert!(message.contains("perfect square"), "{message}");
    }

    #[test]
    fn shape_contract_is_rows_times_out_hidden() {
        let (_, _, result) = clean();
        let config = VISION_TOWER;
        assert_eq!(result.tokens, 20);
        assert_eq!(result.num_grid_per_side, 4);
        let rows = result.tokens / (config.merge * config.merge);
        assert_eq!(rows, 5);
        assert_eq!(result.merged.len() as i64, rows * config.out_hidden);
        assert_eq!(result.deepstack.len(), config.deepstack_indexes.len());
        for block in &result.deepstack {
            assert_eq!(block.len() as i64, rows * config.out_hidden);
        }
    }

    #[test]
    fn cu_seqlens_is_per_frame_not_per_token() {
        let cu = frame_cu_seqlens(&VISION_TOWER, false);
        // grids [[1,4,4],[1,2,2]] -> one frame of 16 tokens, then one of 4.
        assert_eq!(cu, vec![0, 16, 20]);
        let per_token = frame_cu_seqlens(&VISION_TOWER, true);
        assert_eq!(per_token.len(), 21);
        assert_eq!(per_token[1], 1);
        assert_eq!(*per_token.last().expect("last"), 20);
    }

    #[test]
    fn rotary_ids_are_row_then_col_in_merge_order() {
        let ids = vision_rotary(&[[1, 4, 4]], 2, 4, 10_000.0, &TowerOptions::default());
        // head_dim/2 = 4 -> rotary_dim 2 -> freqs 2 -> 4 values per token.
        assert_eq!(ids.len(), 16 * 4);
        // First merge block: (row, col) = (0,0), (0,1), (1,0), (1,1) and
        // inv = [1, 10000^(-2/4) = 0.01].
        let inv1 = 0.01f32;
        // Token 0 is (row 0, col 0): row ids [0, 0] then column ids [0, 0].
        assert_eq!(&ids[0..4], &[0.0, 0.0, 0.0, 0.0]);
        // Token 1 is (row 0, col 1): row ids [0, 0] then column ids [1, 0.01].
        assert!((ids[4]).abs() < 1e-12 && (ids[5]).abs() < 1e-12);
        assert!((ids[6] - 1.0).abs() < 1e-12 && (ids[7] - inv1).abs() < 1e-7);
        // The (bh=1, bw=0) merge block is the third one, so it starts at token 8,
        // where row = 2.
        let at = (8 * 4) as usize;
        assert!((ids[at] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn cos_sin_duplicate_the_first_half_and_are_not_symmetric_in_angle() {
        let (cos, sin) = tower_cos_sin(
            VISION_TOWER.grid_thw,
            VISION_TOWER.merge,
            VISION_TOWER.head_dim(),
            VISION_TOWER.rope_theta,
            &TowerOptions::default(),
        );
        let head_dim = VISION_TOWER.head_dim() as usize;
        let rot = head_dim / 2;
        assert_eq!(cos.len(), 20 * head_dim);
        // Token 16 is image 1's first token: row = 0, col = 0.
        let token = 16usize;
        for i in 0..rot {
            assert_eq!(cos[token * head_dim + i], cos[token * head_dim + rot + i]);
            assert_eq!(sin[token * head_dim + i], sin[token * head_dim + rot + i]);
        }
        // Token 1 has row 0, col 1 (4x4 grid, merge 2). Its rotary ids are
        // [row f0, row f1, col f0, col f1] = [0, 0, 1, 0.01], so the non-zero angle
        // sits at rotary index 2 (the column axis), not at index 0.
        assert_eq!(cos[head_dim], 1.0f32);
        assert!(sin[head_dim + 2] > 0.0, "the column axis must rotate");
        assert_eq!(sin[head_dim], 0.0f32);
    }

    #[test]
    fn merger_norm_width_asymmetry_is_pinned() {
        let config = VISION_TOWER;
        let weights = build_weights(&config);
        let input: Vec<f32> = (0..config.tokens() * config.dim)
            .map(|i| (i as f32 * 0.37).sin())
            .collect();
        let pre = patch_merger(
            &weights,
            "merger",
            &input,
            config.tokens(),
            config.dim,
            config.merged_width(),
            config.out_hidden,
            false,
            config.eps,
            &TowerOptions::default(),
        );
        let swapped = patch_merger(
            &weights,
            "deepstack_merger_list.0",
            &input,
            config.tokens(),
            config.dim,
            config.merged_width(),
            config.out_hidden,
            true,
            config.eps,
            &TowerOptions::default(),
        );
        assert_eq!(pre.len(), swapped.len());
        assert_ne!(pre, swapped, "the two norm widths must differ");
    }

    #[test]
    fn exact_erf_gelu_differs_from_the_tanh_approximation() {
        // The mergers use exact-erf; the block uses tanh. A unit test that pins the
        // difference, so a future refactor cannot silently unify them.
        let mut differs = 0usize;
        for i in -40..=40 {
            let x = i as f32 * 0.25;
            let erf = gelu_erf(x);
            let tanh = vision::gelu_tanh(x);
            if (erf - tanh).abs() > 1e-6 {
                differs += 1;
            }
        }
        assert!(differs > 20, "only {differs} samples distinguish the GELUs");
    }

    #[test]
    fn segmentation_keeps_frames_apart() {
        let config = VISION_TOWER;
        let weights = build_weights(&config);
        let patches = build_patches(&config);
        let clean = vision_tower_forward(&config, &weights, &patches, &TowerOptions::default());
        let single = vision_tower_forward(
            &config,
            &weights,
            &patches,
            &TowerOptions {
                cu_seqlens_per_token: true,
                ..TowerOptions::default()
            },
        );
        assert_eq!(clean.merged.len(), single.merged.len());
        assert_ne!(
            clean.merged, single.merged,
            "per-token segments must change the attention"
        );
    }

    #[test]
    fn registered_non_discriminating_switches_stay_inside_the_gate() {
        let config = VISION_TOWER;
        let weights = build_weights(&config);
        let patches = build_patches(&config);
        let reference = vision_tower_forward(&config, &weights, &patches, &TowerOptions::default());
        for options in [
            TowerOptions {
                layernorm_f32: true,
                ..TowerOptions::default()
            },
            TowerOptions {
                rope_f64: true,
                ..TowerOptions::default()
            },
        ] {
            let other = vision_tower_forward(&config, &weights, &patches, &options);
            let worst = reference
                .merged
                .iter()
                .zip(&other.merged)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(worst <= 1e-5, "{options:?} left the gate: {worst}");
        }
    }
}
