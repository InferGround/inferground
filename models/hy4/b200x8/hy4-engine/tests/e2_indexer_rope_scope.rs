//! The DSA indexer's RoPE placement, pinned against the checkpoint's own layout.
//!
//! Hy4's checkpoint stores each 128-dim indexer head as `[content 0..64 | rope 64..128]`, the rope
//! half in interleaved pairs: per head in `wq_b`, and in `wk` and `k_norm` (weight and bias). The
//! engine's indexer kernels rotate the first 64 dims of each head they are given, so the loader
//! must hand them every head with its rope half first, as SGLang's loader does
//! (`permute_hyv4_indexer_weight`, python/sglang/srt/models/hunyuan_v4.py); vLLM rotates dims
//! 64..128 of the stored layout in place, which is the same thing. Rotating dims 0..64 of the stored
//! layout instead scrambles the content match by position and leaves the trained positional half
//! unrotated. That cannot show while the top-k keeps every key (2048 keys on Hy4), and a reference
//! that reads its weights back through the engine shares the engine's layout, so neither a short
//! prompt nor such a reference can see it.
//!
//! The references here therefore never read a weight back through the engine: they take the
//! fixture's checkpoint values from the generators that wrote its shards and place the RoPE as
//! SGLang does (permute, then rotate the first 64 dims of every head), cross-checked against
//! vLLM's form (rotate dims 64..128 of the stored layout).
//!
//! * `the_loader_serves_each_indexer_head_rope_half_first`: `wq_b`, `wk` and `k_norm` (weight and
//!   bias) as the engine serves them equal SGLang's permutation of the checkpoint values;
//!   `weights_proj` is unchanged.
//! * `indexer_selection_follows_the_checkpoints_rope_half`: the engine indexer's top-k at every
//!   position from INDEX_TOPK to POS equals the reference's, and rotating dims 0..64 of the stored
//!   layout selects a different set (so the comparison can fail).
//! * `fused_indexer_rope_rotates_every_head_like_the_split`: the kernel twins' own contract on the
//!   layout they are given: every head is rotated, and the fused form equals the split one bit for
//!   bit (with a head-0-only control).
//! * `real_checkpoint_rope_half_is_what_the_kernels_rotate`: on the real checkpoint
//!   (`IG_HY4_WEIGHTS_DIR`; a loud SKIP without it, a failure with `IG_HY4_REQUIRE_REAL=1`), the rows
//!   the kernels rotate, as the engine serves them, are the rows with RoPE's pair structure: in a
//!   trained interleaved RoPE half the row norms of each pair (2i, 2i+1) match, while a content
//!   half has no such pairs.
//!
//! Named lines: `hy4-e2-indexer-rope-placement OK detail=...`, `hy4-e2-indexer-rope-scope OK
//! detail=...`, `hy4-e2-indexer-rope-half OK|SKIP ...`.

#[path = "support/temp_tree.rs"]
mod temp_tree;
use std::fs;

use hy4_engine::forward::{self, ForwardShape};
use hy4_engine::kv::{KvDtype, KvHost};
use hy4_engine::weights::SCALE_SUFFIX;
use hy4_engine::Model;
use hy4_kernels::dequant::{
    bf16_to_f32, dequant_block_f32_host, e4m3_to_f32, f32_to_bf16_rne, f32_to_e4m3_rne,
};
use hy4_kernels::fp8_layout::scale_shape;
use hy4_kernels::indexer::{
    causal_mask, indexer_prepare_host, indexer_scores_host, indexer_scores_only_host,
    topk_indices_host, INDEX_HEAD_DIM, INDEX_N_HEADS,
};
use hy4_kernels::indexer_k::{decode_row_bf16, encode_row_bf16};
use hy4_kernels::rope::{apply_rope_interleaved_host, RopeLayout, RopeTable, ROPE_DIM};

// ---------------------------------------------------------------------------
// fixture geometry: the same synthetic checkpoint tests/e2_decode.rs builds (shrunk, but
// every width relation the real model has)
// ---------------------------------------------------------------------------

const H: u32 = 128;
const Q_LORA: u32 = 128;
const KV_LORA: u32 = 512;
const QK_NOPE: u32 = 64;
const QK_ROPE: u32 = 64;
const V_HEAD: u32 = 64;
const HEADS: u32 = 2;
const IDX_HEADS: u32 = 32;
const IDX_DIM: u32 = 128;
const DENSE_INTER: u32 = 256;
const MOE_INTER: u32 = 128;
const N_EXPERTS: u32 = 8;
const VOCAB: u32 = 16;
const LAYERS: u32 = 2;
const INDEX_TOPK: u32 = 4;

const ROWS_QB: u32 = HEADS * (QK_NOPE + QK_ROPE);
const ROWS_KVB: u32 = HEADS * (QK_NOPE + V_HEAD);
const ROWS_KVA: u32 = KV_LORA + QK_ROPE;

type Ent = (String, String, Vec<u64>, Vec<u8>);

/// The last position the engine indexer runs at: keys 0..=POS, so every position from INDEX_TOPK
/// on selects a strict subset of its keys.
const POS: u32 = 63;

// ---------------------------------------------------------------------------
// safetensors fixture (Ok variant only; the negative variants live in e2_decode.rs)
// ---------------------------------------------------------------------------

fn shard_bytes(entries: &[Ent]) -> Vec<u8> {
    let mut header = String::from("{");
    let mut blob: Vec<u8> = Vec::new();
    for (i, (name, dtype, shape, data)) in entries.iter().enumerate() {
        if i > 0 {
            header.push(',');
        }
        let shape_json: Vec<String> = shape.iter().map(|v| v.to_string()).collect();
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            shape_json.join(","),
            blob.len(),
            blob.len() + data.len()
        ));
        blob.extend_from_slice(data);
    }
    header.push('}');
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&blob);
    out
}

fn small(i: usize, seed: u32) -> f32 {
    let h = (i as u32)
        .wrapping_mul(2_654_435_761)
        .wrapping_add(seed.wrapping_mul(40_503));
    ((h >> 9) % 31) as f32 * 0.006 - 0.09
}

fn unit_norm(i: usize, seed: u32) -> f32 {
    0.9 + ((i as u32).wrapping_add(seed) % 5) as f32 * 0.05
}

fn fp8_ent(name: &str, out_dim: u32, in_dim: u32, seed: u32) -> Vec<Ent> {
    let n = out_dim as usize * in_dim as usize;
    let weight: Vec<u8> = (0..n).map(|i| f32_to_e4m3_rne(small(i, seed))).collect();
    let (sr, sc) = scale_shape(out_dim, in_dim);
    let scale: Vec<u8> = std::iter::repeat_n(1.0f32.to_le_bytes(), (sr * sc) as usize)
        .flatten()
        .collect();
    vec![
        (
            name.to_string(),
            "F8_E4M3".to_string(),
            vec![out_dim as u64, in_dim as u64],
            weight,
        ),
        (
            format!("{name}{SCALE_SUFFIX}"),
            "F32".to_string(),
            vec![sr as u64, sc as u64],
            scale,
        ),
    ]
}

/// A BF16 linear the loader casts to FP8 (Hy4's layout): the values are
/// exactly the e4m3 codes `fp8_ent` writes with its block scale of 1, so the cast's dequantized
/// weight is the same.
fn cast_ent(name: &str, out_dim: u32, in_dim: u32, seed: u32) -> Ent {
    bf16_ent(name, vec![out_dim as u64, in_dim as u64], seed, |i, seed| {
        hy4_kernels::dequant::e4m3_to_f32(f32_to_e4m3_rne(small(i, seed)))
    })
}

/// `self_attn.o_proj`: BF16 (cast at load) on layer 0, whose self_attn the checkpoint keeps
/// unquantized, FP8 with its block scale on the other layers.
fn attn_out_ent(layer: u32, name: &str, out_dim: u32, in_dim: u32, seed: u32) -> Vec<Ent> {
    if layer == 0 {
        vec![cast_ent(name, out_dim, in_dim, seed)]
    } else {
        fp8_ent(name, out_dim, in_dim, seed)
    }
}

fn bf16_ent(name: &str, shape: Vec<u64>, seed: u32, f: fn(usize, u32) -> f32) -> Ent {
    let n: usize = shape.iter().product::<u64>() as usize;
    let mut data = Vec::with_capacity(n * 2);
    for i in 0..n {
        data.extend_from_slice(&f32_to_bf16_rne(f(i, seed)).to_le_bytes());
    }
    (name.to_string(), "BF16".to_string(), shape, data)
}

fn f32_bias_ent(name: &str, n: u64) -> Ent {
    let data: Vec<u8> = std::iter::repeat_n(0.0f32.to_le_bytes(), n as usize)
        .flatten()
        .collect();
    (name.to_string(), "F32".to_string(), vec![n], data)
}

fn config_json() -> String {
    format!(
        r#"{{
          "num_hidden_layers": {LAYERS},
          "num_nextn_predict_layers": 0,
          "hidden_size": {H},
          "vocab_size": {VOCAB},
          "rms_norm_eps": 1e-5,
          "first_k_dense_replace": 1,
          "num_experts_per_tok": {N_EXPERTS},
          "norm_topk_prob": true,
          "routed_scaling_factor": 2.5,
          "max_position_embeddings": 4096,
          "mlp_layer_types": ["dense", "sparse"],
          "indexer_types": ["full", "shared"],
          "rope_parameters": {{"rope_theta": 8000000, "rope_type": "default"}},
          "rope_interleave": true,
          "qk_rope_head_dim": {QK_ROPE},
          "qk_nope_head_dim": {QK_NOPE},
          "v_head_dim": {V_HEAD},
          "kv_lora_rank": {KV_LORA},
          "q_lora_rank": {Q_LORA},
          "indexer_rope_interleave": true,
          "index_head_dim": {IDX_DIM},
          "index_n_heads": {IDX_HEADS},
          "index_topk": {INDEX_TOPK}
        }}"#
    )
}

fn fixture_entries() -> Vec<Ent> {
    let mut e: Vec<Ent> = Vec::new();
    for layer in 0..LAYERS {
        let p = format!("model.layers.{layer}");
        e.push(bf16_ent(
            &format!("{p}.input_layernorm.weight"),
            vec![H as u64],
            1 + layer,
            unit_norm,
        ));
        e.push(bf16_ent(
            &format!("{p}.post_attention_layernorm.weight"),
            vec![H as u64],
            3 + layer,
            unit_norm,
        ));
        e.push(bf16_ent(
            &format!("{p}.self_attn.q_a_layernorm.weight"),
            vec![Q_LORA as u64],
            5 + layer,
            unit_norm,
        ));
        e.push(bf16_ent(
            &format!("{p}.self_attn.kv_a_layernorm.weight"),
            vec![KV_LORA as u64],
            7 + layer,
            unit_norm,
        ));
        e.push(cast_ent(
            &format!("{p}.self_attn.q_a_proj.weight"),
            Q_LORA,
            H,
            10 + layer,
        ));
        e.push(cast_ent(
            &format!("{p}.self_attn.q_b_proj.weight"),
            ROWS_QB,
            Q_LORA,
            20 + layer,
        ));
        e.push(cast_ent(
            &format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
            ROWS_KVA,
            H,
            30 + layer,
        ));
        e.push(cast_ent(
            &format!("{p}.self_attn.kv_b_proj.weight"),
            ROWS_KVB,
            KV_LORA,
            40 + layer,
        ));
        e.extend(attn_out_ent(
            layer,
            &format!("{p}.self_attn.o_proj.weight"),
            H,
            HEADS * V_HEAD,
            50 + layer,
        ));
        if layer == 0 {
            e.push(cast_ent(
                &format!("{p}.mlp.gate_proj.weight"),
                DENSE_INTER,
                H,
                60,
            ));
            e.push(cast_ent(&format!("{p}.mlp.up_proj.weight"), DENSE_INTER, H, 61));
            e.push(cast_ent(
                &format!("{p}.mlp.down_proj.weight"),
                H,
                DENSE_INTER,
                62,
            ));
            e.push(cast_ent(
                &format!("{p}.self_attn.indexer.wk.weight"),
                IDX_DIM,
                H,
                70,
            ));
            e.push(cast_ent(
                &format!("{p}.self_attn.indexer.wq_b.weight"),
                IDX_HEADS * IDX_DIM,
                Q_LORA,
                71,
            ));
            e.push(bf16_ent(
                &format!("{p}.self_attn.indexer.k_norm.weight"),
                vec![IDX_DIM as u64],
                72,
                unit_norm,
            ));
            e.push(bf16_ent(
                &format!("{p}.self_attn.indexer.k_norm.bias"),
                vec![IDX_DIM as u64],
                73,
                // Not zero: a bias left in the checkpoint's order must change the keys.
                small,
            ));
            e.push(bf16_ent(
                &format!("{p}.self_attn.indexer.weights_proj.weight"),
                vec![IDX_HEADS as u64, H as u64],
                74,
                small,
            ));
        } else {
            e.push(bf16_ent(
                &format!("{p}.mlp.gate.weight"),
                vec![N_EXPERTS as u64, H as u64],
                80,
                small,
            ));
            e.push(f32_bias_ent(
                &format!("{p}.mlp.gate.e_score_correction_bias"),
                N_EXPERTS as u64,
            ));
            e.push(cast_ent(
                &format!("{p}.mlp.shared_experts.gate_proj.weight"),
                MOE_INTER,
                H,
                81,
            ));
            e.push(cast_ent(
                &format!("{p}.mlp.shared_experts.up_proj.weight"),
                MOE_INTER,
                H,
                82,
            ));
            e.push(cast_ent(
                &format!("{p}.mlp.shared_experts.down_proj.weight"),
                H,
                MOE_INTER,
                83,
            ));
            for expert in 0..N_EXPERTS {
                let q = format!("{p}.mlp.experts.{expert}");
                let seed = 100 + expert * 3;
                e.extend(fp8_ent(&format!("{q}.gate_proj.weight"), MOE_INTER, H, seed));
                e.extend(fp8_ent(
                    &format!("{q}.up_proj.weight"),
                    MOE_INTER,
                    H,
                    seed + 1,
                ));
                e.extend(fp8_ent(
                    &format!("{q}.down_proj.weight"),
                    H,
                    MOE_INTER,
                    seed + 2,
                ));
            }
        }
    }
    e.push(bf16_ent(
        "model.embed_tokens.weight",
        vec![VOCAB as u64, H as u64],
        200,
        small,
    ));
    e.push(bf16_ent(
        "lm_head.weight",
        vec![VOCAB as u64, H as u64],
        201,
        small,
    ));
    e.push(bf16_ent(
        "model.norm.weight",
        vec![H as u64],
        202,
        unit_norm,
    ));
    e
}

fn write_checkpoint(tag: &str) -> temp_tree::TempTree {
    let dir = temp_tree::TempTree::new(&format!("hy4-e2-rope-scope-{}-{tag}", std::process::id()));
    fs::write(dir.join("config.json"), config_json()).expect("config");
    let entries = fixture_entries();
    let shard = "model-00001-of-00001.safetensors";
    fs::write(dir.join(shard), shard_bytes(&entries)).expect("shard");
    let mut map = String::from("{");
    for (i, (name, _, _, _)) in entries.iter().enumerate() {
        if i > 0 {
            map.push(',');
        }
        map.push_str(&format!("\"{name}\":\"{shard}\""));
    }
    map.push('}');
    let total: u64 = entries.iter().map(|(_, _, _, d)| d.len() as u64).sum();
    let index = format!("{{\"metadata\":{{\"total_size\":{total}}},\"weight_map\":{map}}}");
    fs::write(dir.join("model.safetensors.index.json"), index).expect("index");
    dir
}

fn loaded(tag: &str) -> (temp_tree::TempTree, Model) {
    let dir = write_checkpoint(tag);
    let model = Model::try_load(dir.to_str().unwrap()).expect("fixture must load");
    (dir, model)
}

fn boot(model: &mut Model) -> u32 {
    let cfg = model
        .kv_config(KvDtype::Bf16, 256, forward::E2_BLOCK_TOKENS)
        .expect("kv config");
    let kv = KvHost::with_blocks(cfg, 2).expect("arena");
    model.init_decode(kv).expect("decode state");
    model.attach_request(vec![0, 1]).expect("attach")
}

// ---------------------------------------------------------------------------
// the checkpoint's own values and SGLang's placement
// ---------------------------------------------------------------------------

/// Layer 0's indexer tensors as the fixture's shards store them, recomputed from the generators
/// that wrote them (`cast_ent` for `wk` (seed 70) and `wq_b` (71), `bf16_ent` for `k_norm` (72, 73)
/// and `weights_proj` (74)); never read back through the engine.
struct Stored {
    wq_b: Vec<f32>,
    wk: Vec<f32>,
    kn_w: Vec<f32>,
    kn_b: Vec<f32>,
    wp: Vec<f32>,
}

fn stored() -> Stored {
    let cast = |n: u32, seed: u32| -> Vec<f32> {
        (0..n as usize).map(|i| e4m3_to_f32(f32_to_e4m3_rne(small(i, seed)))).collect()
    };
    let bf16 = |n: u32, seed: u32, f: fn(usize, u32) -> f32| -> Vec<f32> {
        (0..n as usize).map(|i| bf16_to_f32(f32_to_bf16_rne(f(i, seed)))).collect()
    };
    Stored {
        wq_b: cast(IDX_HEADS * IDX_DIM * Q_LORA, 71),
        wk: cast(IDX_DIM * H, 70),
        kn_w: bf16(IDX_DIM, 72, unit_norm),
        kn_b: bf16(IDX_DIM, 73, small),
        wp: bf16(IDX_HEADS * H, 74, small),
    }
}

/// SGLang's `permute_hyv4_indexer_weight` (python/sglang/srt/models/hunyuan_v4.py), written out on
/// its own: the tensor is viewed as `[groups, index_head_dim, rest]` and each head's last
/// `qk_rope_head_dim` rows are concatenated before its first ones (`groups` is `index_n_heads` for
/// `wq_b`, 1 for `wk` and `k_norm`).
fn sglang_permute(w: &[f32], groups: u32, rest: u32) -> Vec<f32> {
    let (dim, rope, rest) = (IDX_DIM as usize, QK_ROPE as usize, rest as usize);
    assert_eq!(w.len(), groups as usize * dim * rest);
    let mut out = Vec::with_capacity(w.len());
    for head in w.chunks_exact(dim * rest) {
        out.extend_from_slice(&head[(dim - rope) * rest..]);
        out.extend_from_slice(&head[..(dim - rope) * rest]);
    }
    out
}

/// Where a reference puts the indexer RoPE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Placement {
    /// SGLang: the weights permuted (rope half first), then the first 64 dims of every head rotated.
    SglangPermuted,
    /// vLLM's form: the stored layout, dims 64..128 of every head rotated.
    StoredLastHalf,
    /// The stored layout with dims 0..64 rotated: the content half, not the RoPE half.
    StoredFirstHalf,
}

/// Expand a `[positions, 64]` table to one 64-value row per `(position, head)` pair: row `r`
/// belongs to position `r / heads`, the broadcast of one position's angles over the head axis.
fn expand_per_head(cos: &[f32], sin: &[f32], positions: usize, heads: usize) -> (Vec<f32>, Vec<f32>) {
    let rope = ROPE_DIM as usize;
    let mut ec = Vec::with_capacity(positions * heads * rope);
    let mut es = Vec::with_capacity(positions * heads * rope);
    for r in 0..positions * heads {
        let p = r / heads;
        ec.extend_from_slice(&cos[p * rope..(p + 1) * rope]);
        es.extend_from_slice(&sin[p * rope..(p + 1) * rope]);
    }
    (ec, es)
}

/// Rotate 64 dims of every head of a `[positions * heads, dim]` buffer, at the end of the head
/// `layout` names.
fn rope_heads(
    x: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    positions: usize,
    heads: usize,
    dim: usize,
    layout: RopeLayout,
) {
    let (ec, es) = expand_per_head(cos, sin, positions, heads);
    apply_rope_interleaved_host(x, &ec, &es, (positions * heads) as u32, dim as u32, layout)
        .expect("per-head indexer rope");
}

/// Rotate the first 64 dims of every head (the kernel twins' contract).
fn rope_every_head(q: &mut [f32], cos: &[f32], sin: &[f32], positions: usize, heads: usize, dim: usize) {
    rope_heads(q, cos, sin, positions, heads, dim, RopeLayout::IndexerRopeFirst);
}

/// The wrong scope of the kernel-twin control: one `rows = positions` call over
/// `rows * heads * dim`, which rotates only the first 64 floats of each query row (head 0).
fn rope_head_zero_only(q: &mut [f32], cos: &[f32], sin: &[f32], positions: usize, heads: usize, dim: usize) {
    apply_rope_interleaved_host(
        q,
        cos,
        sin,
        positions as u32,
        (heads * dim) as u32,
        RopeLayout::IndexerRopeFirst,
    )
    .expect("head-0-only indexer rope");
}

/// The indexer's per-position inputs the test drives: `h1` (the layer input after input_layernorm,
/// which feeds `wk` and `weights_proj`) and `q_resid` (q_a after q_a_layernorm, which feeds `wq_b`).
fn inputs(p: u32) -> (Vec<f32>, Vec<f32>) {
    let h1 = (0..H as usize).map(|i| small(i, 500 + p) * 10.0).collect();
    let q_resid = (0..Q_LORA as usize).map(|i| small(i, 700 + p) * 10.0).collect();
    (h1, q_resid)
}

/// A reference indexer under one placement: its weights and its keys at positions `0..=POS`
/// (each key through the BF16 indexer cache row, as the engine's BF16 arena stores it).
struct Reference {
    wq_b: Vec<f32>,
    wk: Vec<f32>,
    kn_w: Vec<f32>,
    kn_b: Vec<f32>,
    layout: RopeLayout,
    keys: Vec<f32>,
}

impl Reference {
    fn new(ck: &Stored, placement: Placement) -> Self {
        let (wq_b, wk, kn_w, kn_b) = match placement {
            Placement::SglangPermuted => (
                sglang_permute(&ck.wq_b, IDX_HEADS, Q_LORA),
                sglang_permute(&ck.wk, 1, H),
                sglang_permute(&ck.kn_w, 1, 1),
                sglang_permute(&ck.kn_b, 1, 1),
            ),
            _ => (ck.wq_b.clone(), ck.wk.clone(), ck.kn_w.clone(), ck.kn_b.clone()),
        };
        let layout = match placement {
            Placement::StoredLastHalf => RopeLayout::MlaRopeLast,
            _ => RopeLayout::IndexerRopeFirst,
        };
        let dim = IDX_DIM as usize;
        let table = RopeTable::model().unwrap();
        let mut keys = vec![0.0f32; (POS as usize + 1) * dim];
        for p in 0..=POS {
            let (h1, q_resid) = inputs(p);
            let (_, mut k) =
                indexer_prepare_host(&h1, &q_resid, &wq_b, &wk, &kn_w, &kn_b, 1, 1, H, Q_LORA).unwrap();
            let (cos, sin) = table.cos_sin(&[p]).unwrap();
            rope_heads(&mut k, &cos, &sin, 1, 1, dim, layout);
            let mut row = vec![0u8; KvDtype::Bf16.indexer_row_bytes() as usize];
            encode_row_bf16(&k, &mut row).unwrap();
            let p = p as usize;
            decode_row_bf16(&row, &mut keys[p * dim..(p + 1) * dim]).unwrap();
        }
        Self { wq_b, wk, kn_w, kn_b, layout, keys }
    }

    /// The query at `pos` over keys `0..=pos`: its f32 scores and its top-k.
    fn select(&self, ck: &Stored, pos: u32) -> (Vec<f32>, Vec<u32>) {
        let (heads, dim) = (IDX_HEADS as usize, IDX_DIM as usize);
        let t = pos + 1;
        let (h1, q_resid) = inputs(pos);
        let (mut q, _) = indexer_prepare_host(
            &h1, &q_resid, &self.wq_b, &self.wk, &self.kn_w, &self.kn_b, 1, 1, H, Q_LORA,
        )
        .unwrap();
        let (cos, sin) = RopeTable::model().unwrap().cos_sin(&[pos]).unwrap();
        rope_heads(&mut q, &cos, &sin, 1, heads, dim, self.layout);
        let keys = &self.keys[..t as usize * dim];
        let scores = indexer_scores_only_host(&h1, &ck.wp, &q, keys, 1, t, H).unwrap();
        let topk = topk_indices_host(&scores, &causal_mask(1, t, pos), 1, t, INDEX_TOPK.min(t)).unwrap();
        (scores, topk)
    }
}

// ---------------------------------------------------------------------------
// the loader and the engine path
// ---------------------------------------------------------------------------

/// The engine serves `wq_b` (each head), `wk` and `k_norm` (weight and bias) with each head's
/// RoPE half first, exactly SGLang's permutation of the stored tensors, and `weights_proj` as
/// stored.
#[test]
fn the_loader_serves_each_indexer_head_rope_half_first() {
    let (_dir, model) = loaded("loader");
    let bytes = model.read_layer(0).expect("layer 0");
    let ck = stored();
    let p = "model.layers.0.self_attn.indexer";
    let served = |name: &str| forward::dequant_weight_f32(&model, &bytes, &format!("{p}.{name}")).unwrap();
    let bf16 = |name: &str| forward::bf16_tensor(&model, &bytes, &format!("{p}.{name}")).unwrap();
    // Sanity: the head the test permutes is not symmetric, so a permutation shows.
    assert_ne!(sglang_permute(&ck.wk, 1, H), ck.wk);
    for (name, got, want, stored) in [
        ("wq_b.weight", served("wq_b.weight"), sglang_permute(&ck.wq_b, IDX_HEADS, Q_LORA), &ck.wq_b),
        ("wk.weight", served("wk.weight"), sglang_permute(&ck.wk, 1, H), &ck.wk),
        ("k_norm.weight", bf16("k_norm.weight"), sglang_permute(&ck.kn_w, 1, 1), &ck.kn_w),
        ("k_norm.bias", bf16("k_norm.bias"), sglang_permute(&ck.kn_b, 1, 1), &ck.kn_b),
        ("weights_proj.weight", bf16("weights_proj.weight"), ck.wp.clone(), &ck.wp),
    ] {
        assert!(
            got == want,
            "{p}.{name}: the engine must serve SGLang's permutation of the checkpoint (each head's \
             rope half, dims 64..128, first); served in the stored order: {}",
            got == *stored
        );
    }
    eprintln!("hy4-e2-indexer-rope-placement OK detail=loader wq_b,wk,k_norm.weight,k_norm.bias permuted");
}

/// The engine indexer's top-k must be the one of the checkpoint's own RoPE half.
///
/// At every position from INDEX_TOPK to POS (keys 0..=p, more than the top-k keeps) the engine's
/// selected set is compared with SGLang's placement computed from the stored values, and vLLM's
/// form must agree with it. The stored layout rotated on dims 0..64 must select differently at a
/// quarter of the positions or more, and at half or more of the last 16, so a placement error
/// cannot pass. (At small positions most RoPE pairs have barely turned, so the two placements
/// agree more often there; the difference grows with the position, and Hy4's long prompts are far
/// beyond this fixture's.)
#[test]
fn indexer_selection_follows_the_checkpoints_rope_half() {
    let (_dir, mut model) = loaded("engine");
    let req = boot(&mut model);
    let shape = ForwardShape::resolve(&model).expect("shape");
    assert_eq!((shape.index_heads, shape.index_dim), (IDX_HEADS, IDX_DIM), "fixture indexer geometry");
    assert_eq!(shape.index_topk, INDEX_TOPK);
    let mut engine = Vec::new();
    for p in 0..=POS {
        let (h1, q_resid) = inputs(p);
        engine.push(
            model
                .indexer_topk(0, req, p, &h1, &q_resid, true)
                .unwrap_or_else(|e| panic!("engine indexer at {p}: {e}")),
        );
    }
    let ck = stored();
    let sglang = Reference::new(&ck, Placement::SglangPermuted);
    let vllm = Reference::new(&ck, Placement::StoredLastHalf);
    let content = Reference::new(&ck, Placement::StoredFirstHalf);
    let mut differs = Vec::new();
    for p in INDEX_TOPK..=POS {
        let (s_ref, want) = sglang.select(&ck, p);
        let (s_vllm, vllm_set) = vllm.select(&ck, p);
        let (_, wrong) = content.select(&ck, p);
        let scale = s_ref.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let diff = s_ref.iter().zip(&s_vllm).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(diff <= 1e-4 * scale, "position {p}: SGLang's and vLLM's placements disagree ({diff} of {scale})");
        assert_eq!(vllm_set, want, "position {p}: SGLang's and vLLM's placements select differently");
        if wrong != want {
            differs.push(p);
        }
        assert_eq!(
            engine[p as usize], want,
            "position {p}: the engine's indexer must rotate each head's checkpoint dims 64..128 \
             (SGLang's permutation, then the first 64 dims); the set of the stored layout rotated on \
             dims 0..64 is {wrong:?}"
        );
    }
    let checked = (POS - INDEX_TOPK + 1) as usize;
    let late = differs.iter().filter(|&&p| p + 16 > POS).count();
    assert!(
        differs.len() * 4 >= checked && late * 2 >= 16,
        "the content-half placement must select differently at a quarter of the positions and half \
         of the last 16, or this test could not see a placement error (differs at {differs:?} of \
         {checked})"
    );
    eprintln!(
        "hy4-e2-indexer-rope-placement OK detail=engine positions={INDEX_TOPK}..={POS} \
         content_half_differs_at={differs:?}"
    );
}

// ---------------------------------------------------------------------------
// the fused kernel twin
// ---------------------------------------------------------------------------

/// The kernel twins' contract on the layout they are given (the loader's, rope half first):
/// `indexer_scores_host` equals the split form with the first 64 dims of every head rotated. A
/// fused form that rotated only head 0 of each query row differs from the split form, which the
/// control below shows.
#[test]
fn fused_indexer_rope_rotates_every_head_like_the_split() {
    let (s, t, hidden_dim, q_lora) = (2u32, 5u32, 8u32, 4u32);
    let fill = |seed: u32, n: usize| -> Vec<f32> { (0..n).map(|i| small(i, seed)).collect() };
    let nh = INDEX_N_HEADS as usize;
    let d = INDEX_HEAD_DIM as usize;
    let hidden = fill(1, ((s + t) * hidden_dim) as usize);
    let q_resid = fill(2, (s * q_lora) as usize);
    let wq_b = fill(3, nh * d * q_lora as usize);
    let wk = fill(4, d * hidden_dim as usize);
    let kn_w = vec![1.0f32; d];
    let kn_b = vec![0.0f32; d];
    let wp = fill(5, nh * hidden_dim as usize);
    let (cos, sin) = RopeTable::model()
        .unwrap()
        .cos_sin(&[0, 1, 2, 3, 4])
        .unwrap();

    let fused = indexer_scores_host(
        &hidden,
        &q_resid,
        &wq_b,
        &wk,
        &kn_w,
        &kn_b,
        &wp,
        s,
        t,
        Some((&cos, &sin)),
    )
    .expect("fused");

    let (mut q, mut k) = indexer_prepare_host(
        &hidden,
        &q_resid,
        &wq_b,
        &wk,
        &kn_w,
        &kn_b,
        s,
        t,
        hidden_dim,
        q_lora,
    )
    .expect("prepare");
    let q_before = q.clone();
    rope_every_head(&mut q, &cos, &sin, s as usize, nh, d);
    for head in 0..nh {
        for row in 0..s as usize {
            let base = (row * nh + head) * d;
            assert_eq!(
                &q[base + ROPE_DIM as usize..base + d],
                &q_before[base + ROPE_DIM as usize..base + d],
                "row {row} head {head}: the rotation must not touch dims 64..128"
            );
        }
    }
    // Head 3 of the last query row (position `s - 1`, a non-identity table row) must move.
    let base3 = (((s - 1) as usize) * nh + 3) * d;
    assert_ne!(
        q[base3..base3 + ROPE_DIM as usize],
        q_before[base3..base3 + ROPE_DIM as usize],
        "head 3 must have its first 64 channels rotated"
    );
    apply_rope_interleaved_host(
        &mut k,
        &cos,
        &sin,
        t,
        d as u32,
        RopeLayout::IndexerRopeFirst,
    )
    .unwrap();
    let split =
        indexer_scores_only_host(&hidden, &wp, &q, &k, s, t, hidden_dim).expect("split scores");
    assert_eq!(
        fused.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
        split.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
        "the fused indexer must rotate every head exactly like the per-head split"
    );

    // Discriminating power at the kernel seam: the head-0-only scope gives different scores, so
    // a fused form that regressed to it cannot pass the equality above.
    let mut q_head0 = q_before.clone();
    rope_head_zero_only(&mut q_head0, &cos, &sin, s as usize, nh, d);
    let head0 =
        indexer_scores_only_host(&hidden, &wp, &q_head0, &k, s, t, hidden_dim).expect("head0 scores");
    assert_ne!(
        fused.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
        head0.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
        "the fused scores must differ from the head-0-only scope"
    );
    eprintln!("hy4-e2-indexer-rope-scope OK detail=kernel_fused_split_bit_exact rows={s}");
}

// ---------------------------------------------------------------------------
// the real checkpoint: which half carries RoPE's pair structure
// ---------------------------------------------------------------------------

/// Mean `|ln(n_a / n_b)|` over the interleaved pairs (2i, 2i+1) of a 64-row half, and over every
/// other pair of its rows, pooled over the heads in `norms` (`[heads * 64]`, one half per head).
fn pair_means(norms: &[f64]) -> (f64, f64) {
    let (mut adjacent, mut na, mut other, mut no) = (0.0f64, 0usize, 0.0f64, 0usize);
    for half in norms.as_chunks::<64>().0 {
        for i in 0..64 {
            for j in i + 1..64 {
                let d = (half[i].ln() - half[j].ln()).abs();
                if j == (i ^ 1) {
                    adjacent += d;
                    na += 1;
                } else {
                    other += d;
                    no += 1;
                }
            }
        }
    }
    (adjacent / na as f64, other / no as f64)
}

/// On the real checkpoint, the dims the engine's indexer kernels rotate (the first 64 of every head
/// as the engine serves `wk` and `wq_b`) must be the RoPE half.
///
/// A trained interleaved RoPE half rotates each pair (2i, 2i+1) together, and the projection rows
/// of a pair end up with matching norms; a content half has no such pairs. The statistic per half
/// is `ratio = adjacent / other` of [`pair_means`]: far below 1 for a RoPE half, about 1 for a
/// content half. Measured on Hy4's BF16 checkpoint (21 indexer layers): the stored dims 64..128
/// give 0.10..0.35 (`wk`) and 0.15..0.76 (`wq_b`), the stored dims 0..64 give 0.80..1.23 and
/// 0.91..1.13, and in every layer the RoPE half's ratio is at most 0.69 times the content half's.
/// The test reads both tensors through the engine (FP8 cast, dequantized) and requires, per layer
/// and tensor, the rotated half's ratio below 0.8 times the other half's, and over all layers a
/// mean rotated-half ratio below 0.5 and a mean other-half ratio above 0.85.
#[test]
fn real_checkpoint_rope_half_is_what_the_kernels_rotate() {
    let name = "hy4-e2-indexer-rope-half";
    let skip = |reason: &str| {
        if std::env::var("IG_HY4_REQUIRE_REAL").as_deref() == Ok("1") {
            panic!("{name} SKIP reason={reason} (IG_HY4_REQUIRE_REAL=1 demands the real checkpoint)");
        }
        eprintln!("{name} SKIP reason={reason}");
    };
    let Ok(dir) = std::env::var("IG_HY4_WEIGHTS_DIR") else {
        skip("IG_HY4_WEIGHTS_DIR unset (no real checkpoint on this host)");
        return;
    };
    if !std::path::Path::new(&dir).join("model.safetensors.index.json").is_file() {
        skip(&format!("no index under IG_HY4_WEIGHTS_DIR={dir}"));
        return;
    }
    let model = Model::try_load(&dir).expect("real checkpoint must load");
    let layers = model.config().full_layers();
    assert!(!layers.is_empty(), "the checkpoint has indexer layers");
    let (mut rotated_sum, mut other_sum, mut n) = (0.0f64, 0.0f64, 0usize);
    let mut rows = Vec::new();
    for layer in &layers {
        for (tensor, heads) in [("wk", 1usize), ("wq_b", INDEX_N_HEADS as usize)] {
            let w = format!("model.layers.{layer}.self_attn.indexer.{tensor}.weight");
            let entry = model.planned_entry(&w).unwrap_or_else(|| panic!("{w} is planned"));
            let (out_dim, in_dim) = (entry.shape[0] as u32, entry.shape[1] as u32);
            assert_eq!(out_dim as usize, heads * INDEX_HEAD_DIM as usize, "{w} rows");
            let raw = model.read_entry(&w).unwrap();
            let scale: Vec<f32> = model
                .read_entry(&format!("{w}{SCALE_SUFFIX}"))
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let mut values = vec![0.0f32; out_dim as usize * in_dim as usize];
            dequant_block_f32_host(&raw, &scale, out_dim, in_dim, scale_shape(out_dim, in_dim), &mut values)
                .unwrap();
            let norms: Vec<f64> = values
                .chunks_exact(in_dim as usize)
                .map(|r| r.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt())
                .collect();
            let dim = INDEX_HEAD_DIM as usize;
            let rope = ROPE_DIM as usize;
            let rotated: Vec<f64> = norms.chunks_exact(dim).flat_map(|h| h[..rope].to_vec()).collect();
            let other: Vec<f64> = norms.chunks_exact(dim).flat_map(|h| h[rope..].to_vec()).collect();
            let (ra, ro) = pair_means(&rotated);
            let (oa, oo) = pair_means(&other);
            let (r_ratio, o_ratio) = (ra / ro, oa / oo);
            rows.push(format!("{layer}:{tensor}:{r_ratio:.3}/{o_ratio:.3}"));
            assert!(
                r_ratio < 0.8 * o_ratio,
                "layer {layer} {tensor}: the first 64 dims of each head as served (the dims the \
                 kernels rotate) have pair ratio {r_ratio:.3}, the other half {o_ratio:.3}; the \
                 rotated half must be the RoPE half (adjacent pairs matched), not the content half"
            );
            rotated_sum += r_ratio;
            other_sum += o_ratio;
            n += 1;
        }
    }
    let (rotated_mean, other_mean) = (rotated_sum / n as f64, other_sum / n as f64);
    assert!(
        rotated_mean < 0.5 && other_mean > 0.85,
        "mean pair ratio of the rotated half {rotated_mean:.3} (must be below 0.5) and of the other \
         half {other_mean:.3} (must be above 0.85)"
    );
    eprintln!(
        "{name} OK detail=layers={} rotated_mean={rotated_mean:.3} other_mean={other_mean:.3} \
         rows={}",
        layers.len(),
        rows.join(",")
    );
}
