//! Regression: the DSA indexer's query RoPE must rotate the first 64 channels of **every**
//! index head, not only head 0.
//!
//! The engine lays the indexer query out as `[seq_len, index_heads * index_dim]`, and
//! upstream rotates `q.view(B, S, H, D)[..., :qk_rope_head_dim]` with cos/sin broadcast
//! over the head axis (`refs/tf_glm_moe_dsa.py:226-234`). A single call to
//! `apply_rope_interleaved_host` with `rows = seq_len` and `row_len = index_heads *
//! index_dim` rotates only the first 64 floats of each query row -- head 0 -- and leaves
//! heads 1..index_heads at their un-roped projection. Rotating head 0 alone still moves the
//! selected set at a position above zero, so the existing "rope vs no rope" negative
//! (`mimo26f-e2-indexer-rope`) cannot see the wrong scope; this file pins the scope itself.
//!
//! Two arms:
//!   * the **engine path** (`Model::indexer_topk`) is compared against an explicit
//!     per-head reference, and the same position is shown to distinguish the old
//!     head-0-only scope from the per-head one;
//!   * the **fused kernel twin** (`indexer_scores_host`) is compared bit for bit against
//!     the split form rotated with the per-head expansion.
//!
//! Named line: `mimo26f-e2-indexer-rope-scope OK detail=...`.

#[path = "support/temp_tree.rs"]
mod temp_tree;
use std::fs;

use mimo26f_engine::forward::{self, ForwardShape};
use mimo26f_engine::kv::{KvDtype, KvHost};
use mimo26f_engine::weights::SCALE_SUFFIX;
use mimo26f_engine::Model;
use mimo26f_kernels::dequant::{f32_to_bf16_rne, f32_to_e4m3_rne};
use mimo26f_kernels::fp8_layout::scale_shape;
use mimo26f_kernels::indexer::{
    causal_mask, indexer_prepare_host, indexer_scores_host, indexer_scores_only_host,
    topk_indices_host, INDEX_HEAD_DIM, INDEX_N_HEADS,
};
use mimo26f_kernels::indexer_k::decode_row_bf16;
use mimo26f_kernels::norm::rms_norm_host;
use mimo26f_kernels::rope::{apply_rope_interleaved_host, RopeLayout, RopeTable, ROPE_DIM};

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

/// The position whose top-k set must separate the head-0-only scope from the per-head scope.
const POS: u32 = 7;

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
          "num_nextn_predict_layers": 1,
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
        e.extend(fp8_ent(
            &format!("{p}.self_attn.q_a_proj.weight"),
            Q_LORA,
            H,
            10 + layer,
        ));
        e.extend(fp8_ent(
            &format!("{p}.self_attn.q_b_proj.weight"),
            ROWS_QB,
            Q_LORA,
            20 + layer,
        ));
        e.extend(fp8_ent(
            &format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
            ROWS_KVA,
            H,
            30 + layer,
        ));
        e.extend(fp8_ent(
            &format!("{p}.self_attn.kv_b_proj.weight"),
            ROWS_KVB,
            KV_LORA,
            40 + layer,
        ));
        e.extend(fp8_ent(
            &format!("{p}.self_attn.o_proj.weight"),
            H,
            HEADS * V_HEAD,
            50 + layer,
        ));
        if layer == 0 {
            e.extend(fp8_ent(
                &format!("{p}.mlp.gate_proj.weight"),
                DENSE_INTER,
                H,
                60,
            ));
            e.extend(fp8_ent(&format!("{p}.mlp.up_proj.weight"), DENSE_INTER, H, 61));
            e.extend(fp8_ent(
                &format!("{p}.mlp.down_proj.weight"),
                H,
                DENSE_INTER,
                62,
            ));
            e.extend(fp8_ent(
                &format!("{p}.self_attn.indexer.wk.weight"),
                IDX_DIM,
                H,
                70,
            ));
            e.extend(fp8_ent(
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
                |_, _| 0.0,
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
            e.extend(fp8_ent(
                &format!("{p}.mlp.shared_experts.gate_proj.weight"),
                MOE_INTER,
                H,
                81,
            ));
            e.extend(fp8_ent(
                &format!("{p}.mlp.shared_experts.up_proj.weight"),
                MOE_INTER,
                H,
                82,
            ));
            e.extend(fp8_ent(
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
    let dir = temp_tree::TempTree::new(&format!("mimo26f-e2-rope-scope-{}-{tag}", std::process::id()));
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

/// `(h1, q_resid)` for layer 0, computed with the engine's own public helpers.
fn layer_inputs(model: &Model, bytes: &mimo26f_engine::LayerBytes, h: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let p = "model.layers.0";
    let norm_w = forward::bf16_tensor(model, bytes, &format!("{p}.input_layernorm.weight")).unwrap();
    let mut h1 = vec![0.0f32; H as usize];
    rms_norm_host(h, &norm_w, 1, H, 1e-5, &mut h1).unwrap();
    let qa = forward::fp8_linear(
        model,
        bytes,
        &format!("{p}.self_attn.q_a_proj.weight"),
        &h1,
        Q_LORA,
        H,
    )
    .unwrap();
    let norm_qa =
        forward::bf16_tensor(model, bytes, &format!("{p}.self_attn.q_a_layernorm.weight")).unwrap();
    let mut q_resid = vec![0.0f32; Q_LORA as usize];
    rms_norm_host(
        &qa,
        &norm_qa,
        1,
        Q_LORA,
        forward::QKV_A_LAYERNORM_EPS,
        &mut q_resid,
    )
    .unwrap();
    (h1, q_resid)
}

// ---------------------------------------------------------------------------
// per-head RoPE reference
// ---------------------------------------------------------------------------

/// Expand a `[positions, 64]` table to one 64-value row per `(position, head)` pair: row
/// `r` belongs to position `r / heads`, exactly the broadcast upstream applies over the
/// head axis.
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

/// Rotate the first 64 dims of every head of a `[positions * heads, dim]` query buffer,
/// the upstream semantics (`refs/tf_glm_moe_dsa.py:226-234`). This is the reference the
/// engine's per-head scope is compared against.
fn rope_every_head(q: &mut [f32], cos: &[f32], sin: &[f32], positions: usize, heads: usize, dim: usize) {
    let (ec, es) = expand_per_head(cos, sin, positions, heads);
    apply_rope_interleaved_host(
        q,
        &ec,
        &es,
        (positions * heads) as u32,
        dim as u32,
        RopeLayout::IndexerRopeFirst,
    )
    .expect("per-head indexer rope");
}

/// The old, wrong scope: one `rows = positions` call over `rows * heads * dim`, which
/// rotates only the first 64 floats of each query row (head 0). Kept here so the test can
/// prove the chosen position actually tells the two scopes apart.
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

// ---------------------------------------------------------------------------
// the engine path
// ---------------------------------------------------------------------------

/// The engine's indexer query RoPE must rotate the first 64 channels of all 32 index heads.
///
/// The engine's selected set at `POS` is compared against an explicit per-head reference;
/// the same position is also shown to separate the per-head scope from the old
/// head-0-only scope, so the equality assertion is not vacuous.
#[test]
fn indexer_query_rope_rotates_every_head() {
    let (_dir, mut model) = loaded("engine");
    let req = boot(&mut model);
    let bytes = model.read_layer(0).expect("layer 0");
    let shape = ForwardShape::resolve(&model).expect("shape");
    let h = forward::embedding_row(&model, 3, &shape).expect("embedding");
    let (h1, q_resid) = layer_inputs(&model, &bytes, &h);

    let heads = shape.index_heads as usize;
    let dim = shape.index_dim as usize;
    assert_eq!(heads, IDX_HEADS as usize, "fixture index head count");
    assert_eq!(dim, IDX_DIM as usize, "fixture index head dim");

    // Drive the engine through positions 0..=POS so the indexer K cache is populated, and
    // keep the last position's selected set.
    let mut engine_topk = Vec::new();
    for p in 0..=POS {
        engine_topk = model
            .indexer_topk(0, req, p, &h1, &q_resid, true)
            .unwrap_or_else(|e| panic!("engine indexer at {p}: {e}"));
    }

    // The reference reads the same cached (already roped) K rows.
    let row_bytes = KvDtype::Bf16.indexer_row_bytes() as usize;
    let t = (POS + 1) as usize;
    let mut k_scratch = vec![0.0f32; t * dim];
    for p in 0..t {
        let mut cached = vec![0u8; row_bytes];
        model
            .decode_state()
            .unwrap()
            .kv()
            .read_indexer_k(req, 0, p as u32, &mut cached)
            .expect("read indexer k");
        decode_row_bf16(&cached, &mut k_scratch[p * dim..(p + 1) * dim])
            .expect("decode indexer k");
    }

    let wk = forward::dequant_weight_f32(
        &model,
        &bytes,
        "model.layers.0.self_attn.indexer.wk.weight",
    )
    .unwrap();
    let wq_b = forward::dequant_weight_f32(
        &model,
        &bytes,
        "model.layers.0.self_attn.indexer.wq_b.weight",
    )
    .unwrap();
    let kn_w = forward::bf16_tensor(
        &model,
        &bytes,
        "model.layers.0.self_attn.indexer.k_norm.weight",
    )
    .unwrap();
    let kn_b = forward::bf16_tensor(
        &model,
        &bytes,
        "model.layers.0.self_attn.indexer.k_norm.bias",
    )
    .unwrap();
    let wp = forward::bf16_tensor(
        &model,
        &bytes,
        "model.layers.0.self_attn.indexer.weights_proj.weight",
    )
    .unwrap();

    let (q_pre, _k_unused) = indexer_prepare_host(
        &h1,
        &q_resid,
        &wq_b,
        &wk,
        &kn_w,
        &kn_b,
        1,
        1,
        shape.hidden,
        shape.q_lora,
    )
    .expect("prepare");
    assert_eq!(q_pre.len(), heads * dim);

    let (cos, sin) = RopeTable::model()
        .unwrap()
        .cos_sin(&[POS])
        .expect("rope table");

    // Every head, including the non-zero ones, must move on its first 64 channels.
    let mut q_ref = q_pre.clone();
    rope_every_head(&mut q_ref, &cos, &sin, 1, heads, dim);
    let rope = ROPE_DIM as usize;
    for h_idx in 0..heads {
        let lo = h_idx * dim;
        assert!(
            q_ref[lo..lo + rope] != q_pre[lo..lo + rope],
            "index head {h_idx} of {heads} must have its first {rope} channels rotated; \
             only head 0 moving is the per-head scope bug"
        );
        assert_eq!(
            &q_ref[lo + rope..lo + dim],
            &q_pre[lo + rope..lo + dim],
            "head {h_idx}: the rotation must not touch dims {rope}..{dim}"
        );
    }
    // The brief's explicit non-zero-head assertion.
    let h7 = 7usize;
    assert!(
        q_ref[h7 * dim..h7 * dim + rope] != q_pre[h7 * dim..h7 * dim + rope],
        "index head {h7} (a non-zero head) must have its first {rope} channels rotated"
    );
    eprintln!(
        "mimo26f-e2-indexer-rope-scope detail=engine_reference heads={heads} dim={dim} pos={POS} \
         head7_moved=1"
    );

    let mask = causal_mask(1, t as u32, POS);
    let k_sel = shape.index_topk.min(t as u32);
    let ref_scores = indexer_scores_only_host(&h1, &wp, &q_ref, &k_scratch, 1, t as u32, shape.hidden)
        .expect("reference scores");
    let ref_topk = topk_indices_host(&ref_scores, &mask, 1, t as u32, k_sel).expect("reference topk");

    // Discriminating power: rotating only head 0 must select a different set at POS.
    let mut q_head0 = q_pre.clone();
    rope_head_zero_only(&mut q_head0, &cos, &sin, 1, heads, dim);
    let head0_scores = indexer_scores_only_host(&h1, &wp, &q_head0, &k_scratch, 1, t as u32, shape.hidden)
        .expect("head-0-only scores");
    let head0_topk =
        topk_indices_host(&head0_scores, &mask, 1, t as u32, k_sel).expect("head-0-only topk");
    assert_ne!(
        head0_topk, ref_topk,
        "position {POS} must tell the head-0-only scope from the per-head scope, otherwise this \
         test cannot detect the scope bug (head0={head0_topk:?} per_head={ref_topk:?})"
    );

    assert_eq!(
        engine_topk, ref_topk,
        "the engine's indexer q-RoPE must rotate every index head's first {rope} channels; \
         the selected set matches the head-0-only scope instead (engine={engine_topk:?} \
         per_head={ref_topk:?} head0={head0_topk:?})"
    );
    eprintln!(
        "mimo26f-e2-indexer-rope-scope OK detail=engine_head0={head0_topk:?} \
         engine_per_head={engine_topk:?}"
    );
}

// ---------------------------------------------------------------------------
// the fused kernel twin
// ---------------------------------------------------------------------------

/// `indexer_scores_host` must equal the split form rotated per head. Under the old scope the
/// fused form rotated only head 0 while the split form rotates all heads, so the two diverge
/// (this is the indexer.rs call site).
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

    // Discriminating power at the kernel seam: the old head-0-only scope gives different
    // scores, so a fused form that regressed to it cannot pass the equality above.
    let mut q_head0 = q_before.clone();
    rope_head_zero_only(&mut q_head0, &cos, &sin, s as usize, nh, d);
    let head0 =
        indexer_scores_only_host(&hidden, &wp, &q_head0, &k, s, t, hidden_dim).expect("head0 scores");
    assert_ne!(
        fused.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
        head0.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
        "the fused scores must differ from the old head-0-only scope"
    );
    eprintln!("mimo26f-e2-indexer-rope-scope OK detail=kernel_fused_split_bit_exact rows={s}");
}
