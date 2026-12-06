//! Tests for the host decode step (`Model::forward_decode` / `forward::forward_token_host`).
//!
//! # What runs where
//!
//! Most of this file runs on a **synthetic but well-formed** checkpoint: real safetensors
//! headers, real tensor bytes, an official-shaped `config.json` shrunk to two trunk layers
//! (one dense + full, one sparse + shared), eight experts and a 16-token vocabulary. That
//! exercises the whole 27-step dataflow without the 693 GiB artifact. The negative cases live
//! there too, because the step's job is to refuse loudly.
//!
//! The real-checkpoint tests are gated on `IG_HY4_WEIGHTS_DIR` and print a parseable
//! `hy4-e2-*` line either way; `IG_HY4_REQUIRE_REAL=1` turns a SKIP into a failure, so a
//! lane that demands real weights cannot go green on a machine without them.
//!
//! # Failure-mode inventory
//!
//! | case | test |
//! | -- | -- |
//! | `pos` out of range | `f1_position_outside_the_arena_is_named` |
//! | request not attached | `f2_forward_without_attach_is_named` |
//! | device not ready | `f3_the_stub_build_says_so_and_the_split_entries_are_the_device_seam` |
//! | layer table vs config | `f4_short_indexer_types_is_named` |
//! | shared/full set mismatch | `f5_kv_full_set_must_match_indexer_types` |
//! | shared layer with no live set | `f6_shared_layer_without_a_full_index_set_is_named` |
//! | shape mismatch | `f7_projection_width_mismatch_is_named` |
//! | FP8 KV before the FP8 KV arena landed | `f8_fp8_kv_is_refused_by_name` |
//! | `lm_head` rows vs vocab | `f9_vocab_size_mismatch_is_named` |
//! | indexer weight missing | `f10_a_missing_indexer_weight_is_named` |
//! | `index_topk` above the kernel ceiling | `f11_index_topk_above_the_kernel_ceiling_is_named` |
//! | host round trip inside a capture window | **not constructible in the host step**: there
//!   is no capture and no device step yet, so the gate belongs to the device step, not
//!   faked here |
//!
//! Plus the judgement gates this file can carry offline: the indexer's split equals its
//! fused twin, KV write/read byte-exactness, mask + fixed-width top-k, `full`/`shared`
//! chaining, and the indexer-RoPE discriminating negative (the indexer RoPE
//! changes the selected set at a position above zero).

// clippy 1.98 added `chunks_exact_to_as_chunks`; later work touched no test here, so the new
// lint is allowed here (with `unknown_lints` so an older clippy still passes).
#![allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]

#[path = "support/temp_tree.rs"]
mod temp_tree;
use std::fs;

use hy4_engine::forward::{self, ForwardShape};
use hy4_engine::kv::{KvDtype, KvHost};
use hy4_engine::weights::SCALE_SUFFIX;
use hy4_engine::Model;
use hy4_kernels::act_quant::act_quant_dynamic_host;
use hy4_kernels::dequant::{
    bf16_to_f32, dequant_block_f32_host, f32_to_bf16_rne, f32_to_e4m3_rne,
};
use hy4_kernels::fp8_layout::scale_shape;
use hy4_kernels::indexer::{
    indexer_prepare_host, indexer_scores_host, indexer_scores_only_host,
};
use hy4_kernels::Fp8ScaleFmt;
use hy4_kernels::kv_dev::KvGeometry;
use hy4_kernels::norm::rms_norm_host;
use hy4_kernels::rope::{apply_rope_interleaved_host, RopeLayout, RopeTable, ROPE_DIM};

// ---------------------------------------------------------------------------
// fixture geometry (shrunk, but every width relation the real model has)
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

const QK_HEAD: u32 = QK_NOPE + QK_ROPE;
const ROWS_QB: u32 = HEADS * QK_HEAD;
const ROWS_KVB: u32 = HEADS * (QK_NOPE + V_HEAD);
const ROWS_KVA: u32 = KV_LORA + QK_ROPE;

/// Which single thing a fixture gets wrong (or `Ok` for the well-formed one).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Variant {
    Ok,
    /// `q_b_proj` is twice as wide as the other attention tensors imply.
    WideQB,
    /// `kv_a_proj_with_mqa` declares an input that is not the hidden width.
    BadKvAIn,
    /// `config.vocab_size` disagrees with `lm_head`'s rows.
    VocabMismatch,
    /// `index_topk` is above the kernel's ceiling.
    IndexTopkTooBig,
    /// `indexer.wk.weight` (and its scale) are absent from the checkpoint.
    NoIndexerWk,
    /// `indexer_types` has one entry for two layers.
    ShortIndexerTypes,
}

type Ent = (String, String, Vec<u64>, Vec<u8>);

/// Little-endian u64 header length + JSON header + data, exactly as safetensors lays it out.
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

/// A deterministic FP8 weight value of order 1e-2 (e4m3 has codes down to 2^-9).
fn small(i: usize, seed: u32) -> f32 {
    let h = (i as u32)
        .wrapping_mul(2_654_435_761)
        .wrapping_add(seed.wrapping_mul(40_503));
    ((h >> 9) % 31) as f32 * 0.006 - 0.09
}

/// A norm weight near 1, so the norm does not crush its input.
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

fn config_json(variant: Variant) -> String {
    let indexer_types = match variant {
        Variant::ShortIndexerTypes => "\"full\"".to_string(),
        _ => "\"full\",\"shared\"".to_string(),
    };
    let index_topk = match variant {
        Variant::IndexTopkTooBig => 4096,
        _ => INDEX_TOPK,
    };
    let vocab_size = match variant {
        Variant::VocabMismatch => 32,
        _ => VOCAB,
    };
    format!(
        r#"{{
          "num_hidden_layers": {LAYERS},
          "num_nextn_predict_layers": 0,
          "hidden_size": {H},
          "vocab_size": {vocab_size},
          "rms_norm_eps": 1e-5,
          "first_k_dense_replace": 1,
          "num_experts_per_tok": {N_EXPERTS},
          "norm_topk_prob": true,
          "routed_scaling_factor": 2.5,
          "max_position_embeddings": 4096,
          "mlp_layer_types": ["dense", "sparse"],
          "indexer_types": [{indexer_types}],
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
          "index_topk": {index_topk}
        }}"#
    )
}

fn fixture_entries(variant: Variant) -> Vec<Ent> {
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
        let rows_qb = if variant == Variant::WideQB {
            ROWS_QB * 2
        } else {
            ROWS_QB
        };
        e.push(cast_ent(
            &format!("{p}.self_attn.q_b_proj.weight"),
            rows_qb,
            Q_LORA,
            20 + layer,
        ));
        let (kva_out, kva_in) = if variant == Variant::BadKvAIn {
            (ROWS_KVA, 192)
        } else {
            (ROWS_KVA, H)
        };
        e.push(cast_ent(
            &format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
            kva_out,
            kva_in,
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
            // The dense layer, with the only `full` indexer of the fixture.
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
            if variant != Variant::NoIndexerWk {
                e.push(cast_ent(
                    &format!("{p}.self_attn.indexer.wk.weight"),
                    IDX_DIM,
                    H,
                    70,
                ));
            }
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
                |_, _| 0.0,
            ));
            e.push(bf16_ent(
                &format!("{p}.self_attn.indexer.weights_proj.weight"),
                vec![IDX_HEADS as u64, H as u64],
                74,
                small,
            ));
        } else {
            // The sparse layer: router, shared expert and the routed experts.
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

fn write_checkpoint(tag: &str, variant: Variant) -> temp_tree::TempTree {
    let dir = temp_tree::TempTree::new(&format!("hy4-e2-{}-{tag}", std::process::id()));
    fs::write(dir.join("config.json"), config_json(variant)).expect("config");
    let entries = fixture_entries(variant);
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

/// Write the fixture and load it. Two `Model`s over one directory are independent engines,
/// which the indexer-rope negative needs (one arena per arm).
fn loaded(tag: &str, variant: Variant) -> (temp_tree::TempTree, Model) {
    let dir = write_checkpoint(tag, variant);
    let model = Model::try_load(dir.to_str().unwrap()).expect("fixture must load");
    (dir, model)
}

/// Install a BF16 arena and attach one request that can address `max_tokens` positions.
fn boot(model: &mut Model, max_tokens: u32, blocks: u32) -> u32 {
    let cfg = model
        .kv_config(KvDtype::Bf16, max_tokens, forward::E2_BLOCK_TOKENS)
        .expect("kv config");
    let kv = KvHost::with_blocks(cfg, blocks).expect("arena");
    model.init_decode(kv).expect("decode state");
    let table: Vec<u32> = (0..blocks).collect();
    model.attach_request(table).expect("attach")
}

// ---------------------------------------------------------------------------
// positives
// ---------------------------------------------------------------------------

/// Run the three-step sequence on one arena layout and hand the model back.
fn run_three_tokens(tag: &str, dtype: KvDtype) -> (temp_tree::TempTree, Model, u32) {
    let (dir, mut model) = loaded(tag, Variant::Ok);
    let cfg = model
        .kv_config(dtype, 256, forward::E2_BLOCK_TOKENS)
        .expect("kv config");
    let kv = KvHost::with_blocks(cfg, 2).expect("arena");
    model.init_decode(kv).expect("decode state");
    let req = model.attach_request(vec![0, 1]).expect("attach");
    for (token, pos) in [(3u32, 0u32), (5, 1), (7, 2)] {
        let logits = model
            .forward_decode(req, token, pos)
            .unwrap_or_else(|e| panic!("{tag} forward at {pos}: {e}"));
        assert_eq!(logits.len(), VOCAB as usize);
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "logits at {pos} must be finite"
        );
    }
    (dir, model, req)
}

#[test]
fn forward_decode_runs_the_whole_trunk_on_both_arena_layouts() {
    for dtype in [KvDtype::Bf16, KvDtype::Fp8E4M3] {
        let tag = match dtype {
            KvDtype::Bf16 => "ok-bf16",
            KvDtype::Fp8E4M3 => "ok-fp8",
        };
        let (_dir, model, req) = run_three_tokens(tag, dtype);
        let shape = model.decode_state().unwrap().shape().clone();
        assert_eq!(shape.layers, LAYERS);
        assert_eq!(shape.hidden, H);
        assert_eq!(shape.num_heads, HEADS);
        assert_eq!(shape.vocab, VOCAB);
        assert_eq!(shape.index_topk, INDEX_TOPK);
        assert_eq!(shape.top_k, N_EXPERTS);
        assert_eq!(shape.kv_lora, KV_LORA);

        // G-E2-5: one `full` layer publishes and one `shared` layer consumes per forward.
        let (published, consumed) = model.decode_state().unwrap().topk_stats();
        assert_eq!((published, consumed), (3, 3));

        // The MLA rows of both layers were written, and the FP8 arena carries the four NoPE
        // scales the FP8 KV producer side must emit (512 NoPE values / 128 = 4).
        let mut kp = vec![0u8; dtype.k_pass_bytes() as usize];
        let mut ks = vec![0u8; dtype.mla_scale_bytes() as usize];
        let mut kr = vec![0u8; dtype.k_rot_bytes() as usize];
        for layer in 0..LAYERS {
            for pos in 0..3u32 {
                model
                    .decode_state()
                    .unwrap()
                    .kv()
                    .read_mla(req, layer, pos, &mut kp, &mut ks, &mut kr)
                    .unwrap_or_else(|e| panic!("read layer {layer} pos {pos}: {e}"));
                assert!(
                    kp.iter().any(|b| *b != 0) && kr.iter().any(|b| *b != 0),
                    "layer {layer} pos {pos} must have been written"
                );
            }
        }
        if dtype == KvDtype::Fp8E4M3 {
            assert_eq!(ks.len(), 16, "the FP8 row carries 4 x f32 NoPE scales");
            let scales = le_f32(&ks);
            assert!(
                scales.iter().all(|s| s.is_finite() && *s > 0.0),
                "every NoPE block scale must be a positive finite number: {scales:?}"
            );
            // The slot is four *f32* values, which is what upstream's dynamic per-block
            // scale needs; a UE8M0 (power-of-two) scale would carry no mantissa bits.
            assert!(
                scales.iter().any(|s| s.to_bits() & 0x007F_FFFF != 0),
                "the NoPE scales must be f32 dynamic scales, not UE8M0: {scales:?}"
            );
        }

        // The indexer cache: layer 0 (full) only, one row per written position.
        let row_bytes = dtype.indexer_row_bytes() as usize;
        let mut row = vec![0u8; row_bytes];
        for pos in 0..3u32 {
            model
                .decode_state()
                .unwrap()
                .kv()
                .read_indexer_k(req, 0, pos, &mut row)
                .expect("indexer row");
            assert!(row.iter().any(|b| *b != 0), "indexer row at {pos}");
        }
        // A shared layer has no indexer cache at all.
        assert!(model
            .decode_state()
            .unwrap()
            .kv()
            .read_indexer_k(req, 1, 0, &mut row)
            .is_err());
        eprintln!(
            "hy4-e2-forward OK detail=dtype={dtype:?} mla_bytes={} indexer_row={row_bytes} \
             tokens=3",
            dtype.mla_bytes()
        );
    }
}

#[test]
fn detach_returns_the_block_table() {
    let (_dir, mut model) = loaded("detach", Variant::Ok);
    let req = boot(&mut model, 256, 2);
    let table = model.detach_request(req).expect("detach");
    assert_eq!(table, vec![0, 1]);
    // A detached request is no longer usable.
    let err = model.forward_decode(req, 1, 0).expect_err("must fail");
    assert!(format!("{err}").contains(&format!("request {req}")));
}

#[test]
fn indexer_topk_is_the_visible_set_and_is_fixed_width() {
    let (_dir, mut model) = loaded("topk", Variant::Ok);
    let req = boot(&mut model, 256, 2);
    let bytes = model.read_layer(0).expect("layer 0");
    let shape = model.decode_state().unwrap().shape().clone();
    let h = forward::embedding_row(&model, 3, &shape).expect("embedding");
    let (h1, q_resid) = layer_inputs(&model, &bytes, &h);
    for pos in 0..8u32 {
        let idx = model
            .indexer_topk(0, req, pos, &h1, &q_resid, true)
            .unwrap_or_else(|e| panic!("indexer at {pos}: {e}"));
        let want = INDEX_TOPK.min(pos + 1) as usize;
        assert_eq!(idx.len(), want, "top-k width at {pos}");
        assert!(
            idx.windows(2).all(|w| w[0] < w[1]),
            "the set must be ascending and duplicate-free at {pos}: {idx:?}"
        );
        assert!(
            idx.iter().all(|i| *i <= pos),
            "a future key must never be selected at {pos}: {idx:?}"
        );
    }
}

/// The indexer's RoPE is not decoration: above position zero, rotating the query/key
/// scratch and skipping the rotation must select **different** key sets.
///
/// The positions 1..=31 are scanned for the first one that separates the two arms, rather
/// than one fixed position: which position does depends on the fixture's values in the
/// rotated half. Position 7 did while the rotated half was the stored dims 0..64 of each
/// head; the loader now serves each head with the checkpoint's RoPE half (stored dims
/// 64..128) first, and with those values both arms select [0, 1, 2, 3] at position 7.
#[test]
fn indexer_rope_changes_the_selected_set_above_position_zero() {
    let (_dir, model) = loaded("rope", Variant::Ok);
    let bytes = model.read_layer(0).expect("layer 0");
    let shape = ForwardShape::resolve(&model).expect("shape");
    let h = forward::embedding_row(&model, 3, &shape).expect("embedding");
    let (h1, q_resid) = layer_inputs(&model, &bytes, &h);
    const SCAN: u32 = 31;

    let arm = |tag: &str, apply_rope: bool| -> Vec<Vec<u32>> {
        let dir = write_checkpoint(tag, Variant::Ok);
        let mut m = Model::try_load(dir.to_str().expect("path")).expect("fixture must load");
        let req = boot(&mut m, 256, 2);
        (0..=SCAN)
            .map(|p| {
                m.indexer_topk(0, req, p, &h1, &q_resid, apply_rope)
                    .unwrap_or_else(|e| panic!("arm {tag} at {p}: {e}"))
            })
            .collect()
    };
    let with = arm("rope-with", true);
    let without = arm("rope-without", false);
    let pos = (1..=SCAN as usize).find(|&p| with[p] != without[p]).unwrap_or_else(|| {
        panic!(
            "the indexer RoPE must change the top-k set at some position in 1..={SCAN}; if it \
             does not, the gate cannot detect a missing rotation"
        )
    });
    let (with, without) = (&with[pos], &without[pos]);
    assert_eq!(with.len(), INDEX_TOPK as usize);
    assert_eq!(without.len(), INDEX_TOPK as usize);
    eprintln!("hy4-e2-indexer-rope OK detail=pos={pos} with={with:?} without={without:?}");
}

#[test]
fn kv_mla_write_read_is_byte_exact() {
    let (_dir, mut model) = loaded("kv-rt", Variant::Ok);
    let req = boot(&mut model, 256, 2);
    let dtype = KvDtype::Bf16;
    let mut pass = vec![0u8; dtype.k_pass_bytes() as usize];
    let scale = vec![0u8; dtype.mla_scale_bytes() as usize];
    let mut rot = vec![0u8; dtype.k_rot_bytes() as usize];
    for (i, b) in pass.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(7).wrapping_add(3);
    }
    for (i, b) in rot.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(11).wrapping_add(5);
    }
    model
        .decode_state_mut()
        .unwrap()
        .kv_mut()
        .write_mla(req, 1, 4, &pass, &scale, &rot)
        .expect("write");
    let mut got_pass = vec![0u8; pass.len()];
    let mut got_scale = vec![0u8; scale.len()];
    let mut got_rot = vec![0u8; rot.len()];
    model
        .decode_state()
        .unwrap()
        .kv()
        .read_mla(req, 1, 4, &mut got_pass, &mut got_scale, &mut got_rot)
        .expect("read");
    assert_eq!(got_pass, pass);
    assert_eq!(got_rot, rot);
}

/// The indexer-RoPE regression: the fused twin and the two-stage split must agree bit for bit, so
/// splitting the device entry cannot have changed the sparse gate's reference.
#[test]
fn indexer_split_matches_the_fused_twin_bit_for_bit() {
    let (s, t, hidden_dim, q_lora) = (2u32, 5u32, 8u32, 4u32);
    let fill = |seed: u32, n: usize| -> Vec<f32> {
        (0..n).map(|i| small(i, seed)).collect()
    };
    let hidden = fill(1, ((s + t) * hidden_dim) as usize);
    let q_resid = fill(2, (s * q_lora) as usize);
    let wq_b = fill(3, (IDX_HEADS * IDX_DIM * q_lora) as usize);
    let wk = fill(4, (IDX_DIM * hidden_dim) as usize);
    let kn_w = vec![1.0f32; IDX_DIM as usize];
    let kn_b = vec![0.0f32; IDX_DIM as usize];
    let wp = fill(5, (IDX_HEADS * hidden_dim) as usize);
    let (cos, sin) = RopeTable::model().unwrap().cos_sin(&[0, 1, 2, 3, 4]).unwrap();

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
    let (mut q, k) = indexer_prepare_host(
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
    // The split arm expands the table per head because upstream broadcasts cos/sin over the
    // heads (`refs/tf_glm_moe_dsa.py:226-234`); the previous single-row form rotated head 0 only.
    let rope = ROPE_DIM as usize;
    let q_rows = s as usize * IDX_HEADS as usize;
    let mut q_cos = Vec::with_capacity(q_rows * rope);
    let mut q_sin = Vec::with_capacity(q_rows * rope);
    for r in 0..q_rows {
        let p = r / IDX_HEADS as usize;
        q_cos.extend_from_slice(&cos[p * rope..(p + 1) * rope]);
        q_sin.extend_from_slice(&sin[p * rope..(p + 1) * rope]);
    }
    apply_rope_interleaved_host(
        &mut q,
        &q_cos,
        &q_sin,
        s * IDX_HEADS,
        IDX_DIM,
        RopeLayout::IndexerRopeFirst,
    )
    .unwrap();
    let mut k = k;
    apply_rope_interleaved_host(&mut k, &cos, &sin, t, IDX_DIM, RopeLayout::IndexerRopeFirst)
        .unwrap();
    let split = indexer_scores_only_host(&hidden, &wp, &q, &k, s, t, hidden_dim).expect("split");
    assert_eq!(
        fused
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<u32>>(),
        split.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
        "the split must reproduce the fused twin exactly"
    );
}

#[test]
fn f3_the_stub_build_says_so_and_the_split_entries_are_the_device_seam() {
    let stub = hy4_engine::kernels_are_stub();
    // A named line either way: a lane must be able to tell which build it ran.
    eprintln!("hy4-e2-stub OK detail=stub_build={stub}");
    // The indexer-RoPE device seam exists with the split names; in a stub build it cannot run,
    // and that is the device-not-ready shape (a refusal, not a silent skip).
    assert!(
        hy4_kernels::is_stub_build() == stub,
        "the engine and the kernel crate must agree on the build"
    );
    if stub {
        // The device is genuinely absent, and asking for it fails loudly: no silent success
        // of a "device" allocation, which is what the device-not-ready case is about.
        let err = match hy4_kernels::DeviceBuf::alloc(64) {
            Ok(_) => panic!("a stub build has no device memory to allocate"),
            Err(e) => e,
        };
        assert!(
            !format!("{err}").is_empty(),
            "the device refusal must carry a message"
        );
    }
}

/// Little-endian f32 decode, for the scale-segment assertions.
fn le_f32(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// The FP8 KV producer/consumer pair on its own: quantize a 512-wide NoPE row per 128-block
/// block, dequantize it back with the same calls the engine uses, and check the error
/// against the block scale rather than against a number pulled from the air.
#[test]
fn fp8_nope_row_round_trip_is_within_the_e4m3_block_band() {
    let n = KV_LORA as usize; // 512 -> four 128-wide blocks
    let values: Vec<f32> = (0..n).map(|i| small(i, 9)).collect();
    let as_bf16: Vec<u16> = values.iter().map(|v| f32_to_bf16_rne(*v)).collect();
    let mut payload = vec![0u8; n];
    let groups = n / 128;
    let mut scales = vec![0.0f32; groups];
    act_quant_dynamic_host(
        &as_bf16,
        &mut payload,
        &mut scales,
        1,
        KV_LORA,
        Fp8ScaleFmt::F32,
    )
    .expect("quantize");
    let mut back = vec![0.0f32; n];
    dequant_block_f32_host(
        &payload,
        &scales,
        1,
        KV_LORA,
        scale_shape(1, KV_LORA),
        &mut back,
    )
    .expect("dequantize");
    // The quantizer's input is the *bf16* activation, so the band is judged against the
    // bf16 reference; the f32-to-bf16 narrowing before it is a separate, expected step and
    // is reported next to it rather than folded into the bound.
    let reference: Vec<f32> = as_bf16.iter().map(|b| bf16_to_f32(*b)).collect();
    let mut worst = 0.0f32;
    let mut worst_over_scale = 0.0f32;
    let mut worst_narrowing = 0.0f32;
    for (block, &scale) in scales.iter().enumerate().take(groups) {
        for i in block * 128..(block + 1) * 128 {
            let err = (back[i] - reference[i]).abs();
            // E4M3 carries three mantissa bits, so rounding costs at most 2^-4 of the
            // value's own magnitude; the additive floor is one subnormal step (2^-9), which
            // is the grid a block whose scale is smaller than that lands on.
            let band = reference[i].abs() / 16.0 + 2.0f32.powi(-9);
            assert!(
                err <= band,
                "element {i}: error {err} exceeds the e4m3 band {band} (value {})",
                reference[i]
            );
            worst = worst.max(err);
            worst_over_scale = worst_over_scale.max(err / scale);
            worst_narrowing = worst_narrowing.max((reference[i] - values[i]).abs());
        }
    }
    assert!(scales.iter().all(|s| *s > 0.0));
    eprintln!(
        "hy4-e2-fp8-nope OK detail=values={n} blocks={groups} worst_abs={worst:.7} \
         worst_over_scale={worst_over_scale:.1} worst_bf16_narrowing={worst_narrowing:.7}"
    );
}

// ---------------------------------------------------------------------------
// negatives
// ---------------------------------------------------------------------------

#[test]
fn f1_position_outside_the_arena_is_named() {
    let (_dir, mut model) = loaded("f1", Variant::Ok);
    let req = boot(&mut model, 256, 2);
    let err = model.forward_decode(req, 1, 256).expect_err("must fail");
    let text = format!("{err}");
    assert!(
        text.contains("position 256") && text.contains("max_tokens=256"),
        "the out-of-range refusal must name the position and the limit: {text}"
    );
}

#[test]
fn f2_forward_without_attach_is_named() {
    let (_dir, mut model) = loaded("f2", Variant::Ok);
    let cfg = model
        .kv_config(KvDtype::Bf16, 256, forward::E2_BLOCK_TOKENS)
        .unwrap();
    let kv = KvHost::with_blocks(cfg, 2).unwrap();
    model.init_decode(kv).unwrap();
    let err = model.forward_decode(9, 1, 0).expect_err("must fail");
    let text = format!("{err}");
    assert!(
        text.contains("request 9") && text.contains("attach_request"),
        "the not-attached refusal must name the request and the remedy: {text}"
    );
}

#[test]
fn f4_short_indexer_types_is_named() {
    let (_dir, mut model) = loaded("f4", Variant::ShortIndexerTypes);
    let cfg = model
        .kv_config(KvDtype::Bf16, 256, forward::E2_BLOCK_TOKENS)
        .unwrap();
    let kv = KvHost::with_blocks(cfg, 2).unwrap();
    let err = model.init_decode(kv).expect_err("must fail");
    let text = format!("{err}");
    assert!(
        text.contains("indexer_types has 1 entries") && text.contains("num_hidden_layers is 2"),
        "the layer-table refusal must name both sides: {text}"
    );
}

#[test]
fn f5_kv_full_set_must_match_indexer_types() {
    let (_dir, mut model) = loaded("f5", Variant::Ok);
    let mut cfg = model
        .kv_config(KvDtype::Bf16, 256, forward::E2_BLOCK_TOKENS)
        .unwrap();
    cfg.full_layers = vec![0, 1];
    let kv = KvHost::with_blocks(cfg, 2).unwrap();
    let err = model.init_decode(kv).expect_err("must fail");
    let text = format!("{err}");
    assert!(
        text.contains("full-layer set disagrees") && text.contains("extra [1]"),
        "the full-set refusal must name the extra full layer: {text}"
    );
}

#[test]
fn f6_shared_layer_without_a_full_index_set_is_named() {
    let (_dir, mut model) = loaded("f6", Variant::Ok);
    boot(&mut model, 256, 2);
    let err = model
        .decode_state_mut()
        .unwrap()
        .begin_layer(1, 0)
        .expect_err("a shared layer must refuse");
    let text = format!("{err}");
    assert!(
        text.contains("shared layer 1") && text.contains("sequence 0") && text.contains("reuse_from 0"),
        "the no-live-set refusal must name the layer, its sequence and its full layer: {text}"
    );
}

#[test]
fn f7_projection_width_mismatch_is_named() {
    // Arm one: q_b_proj is twice as wide, which the head count and o_proj expose.
    let (_dir, mut model) = loaded("f7-wide", Variant::WideQB);
    let cfg = model
        .kv_config(KvDtype::Bf16, 256, forward::E2_BLOCK_TOKENS)
        .unwrap();
    let err = model
        .init_decode(KvHost::with_blocks(cfg, 2).unwrap())
        .expect_err("must fail");
    let text = format!("{err}");
    assert!(
        text.contains("o_proj.weight") && text.contains("num_heads * v_head_dim"),
        "the shape refusal (arm one) must name the projection and the relation: {text}"
    );

    // Arm two: a projection whose declared input is not the contract's width.
    let (_dir, mut model) = loaded("f7-kva", Variant::BadKvAIn);
    boot(&mut model, 256, 2);
    let shape = model.decode_state().unwrap().shape().clone();
    let bytes = model.read_layer(0).expect("layer 0");
    let h = forward::embedding_row(&model, 1, &shape).expect("embedding");
    let err = forward::fp8_linear(
        &model,
        &bytes,
        "model.layers.0.self_attn.kv_a_proj_with_mqa.weight",
        &h,
        ROWS_KVA,
        H,
    )
    .expect_err("must fail");
    let text = format!("{err}");
    assert!(
        text.contains("kv_a_proj_with_mqa.weight") && text.contains("[576, 128]"),
        "the shape refusal (arm two) must name the tensor and the expected shape: {text}"
    );

    // Arm three: the block-128 rule itself, which the FP8 GEMM enforces on `in_dim`.
    let weight = vec![0u8; 192 * 128];
    let scale = vec![1.0f32; (scale_shape(192, 128).0 * scale_shape(192, 128).1) as usize];
    let mut out = vec![0.0f32; 192];
    let err = hy4_kernels::grouped_gemm::grouped_gemm_host(
        &[&vec![0.5f32; 192]],
        &[hy4_kernels::grouped_gemm::GroupedWeight {
            weight: &weight,
            scale: &scale,
            out_dim: 192,
            in_dim: 192,
        }],
        &mut out,
        &[1],
        hy4_kernels::grouped_gemm::GroupedGemmKind::Plain,
    )
    .expect_err("in_dim 192 is not a multiple of 128");
    assert!(
        format!("{err}").contains("multiple of 128"),
        "the shape refusal (arm three) must name the block rule: {err}"
    );
}

/// The FP8 KV case, re-pointed: FP8 KV has landed, so a 656-byte FP8 row is now **accepted**
/// (see `forward_decode_runs_the_whole_trunk_on_both_arena_layouts`). What must still be
/// refused is the legacy row the defect described: 512 B NoPE with no scale slot.
#[test]
fn f8_a_legacy_fp8_row_without_a_scale_slot_is_refused() {
    let legacy = KvGeometry {
        blocks: 1,
        table_stride: 1,
        block_bytes: 128 * 78 * 576 + 128 * 21 * 132,
        mla_region_bytes: 128 * 78 * 576,
        per_token_mla: 576,
        pass_bytes: 512,
        scale_bytes: 0,
        rot_bytes: 64,
        row_bytes: 132,
        layers: 78,
        block_tokens: 128,
        full_layers: 21,
    };
    let err = legacy.validate().expect_err("the legacy row must be refused");
    let text = format!("{err}");
    assert!(
        text.contains("4 x f32 NoPE block scales"),
        "F8 must name the missing scale slot: {text}"
    );
    // ... and the reason the FP8 path is now runnable: the FP8 KV geometry passes.
    let real = KvGeometry {
        per_token_mla: 656,
        pass_bytes: 512,
        scale_bytes: 16,
        rot_bytes: 128,
        mla_region_bytes: 128 * 78 * 656,
        block_bytes: 128 * 78 * 656 + 128 * 21 * 132,
        ..legacy
    };
    real.validate().expect("the FP8 KV geometry must be accepted");
}

#[test]
fn f9_vocab_size_mismatch_is_named() {
    let (_dir, mut model) = loaded("f9", Variant::VocabMismatch);
    let cfg = model
        .kv_config(KvDtype::Bf16, 256, forward::E2_BLOCK_TOKENS)
        .unwrap();
    let err = model
        .init_decode(KvHost::with_blocks(cfg, 2).unwrap())
        .expect_err("must fail");
    let text = format!("{err}");
    assert!(
        text.contains("lm_head.weight has 16 rows") && text.contains("vocab_size is 32"),
        "the vocab refusal must name both numbers: {text}"
    );
}

#[test]
fn f10_a_missing_indexer_weight_is_named() {
    let (_dir, mut model) = loaded("f10", Variant::NoIndexerWk);
    let req = boot(&mut model, 256, 2);
    let bytes = model.read_layer(0).expect("layer 0");
    let shape = model.decode_state().unwrap().shape().clone();
    let h = forward::embedding_row(&model, 3, &shape).expect("embedding");
    let (h1, q_resid) = layer_inputs(&model, &bytes, &h);
    let err = model
        .indexer_topk(0, req, 0, &h1, &q_resid, true)
        .expect_err("must fail");
    let text = format!("{err}");
    assert!(
        text.contains("indexer.wk.weight"),
        "the missing-indexer refusal must name the missing tensor: {text}"
    );
}

#[test]
fn f11_index_topk_above_the_kernel_ceiling_is_named() {
    let (_dir, mut model) = loaded("f11", Variant::IndexTopkTooBig);
    let cfg = model
        .kv_config(KvDtype::Bf16, 256, forward::E2_BLOCK_TOKENS)
        .unwrap();
    let err = model
        .init_decode(KvHost::with_blocks(cfg, 2).unwrap())
        .expect_err("must fail");
    let text = format!("{err}");
    assert!(
        text.contains("index_topk is 4096") && text.contains("2048"),
        "the top-k ceiling refusal must name the value and the ceiling: {text}"
    );
}

/// A shape check on the *fixture itself*: the synthetic checkpoint must keep the invariant
/// that makes the fixed-width top-k buffer safe, or the positive tests would be vacuous.
#[test]
fn fixture_geometry_is_self_consistent() {
    assert_eq!(ROWS_QB, HEADS * QK_HEAD);
    assert_eq!(ROWS_KVB, HEADS * (QK_NOPE + V_HEAD));
    assert_eq!(ROWS_KVA, KV_LORA + QK_ROPE);
    for (out_dim, in_dim) in [
        (Q_LORA, H),
        (ROWS_QB, Q_LORA),
        (ROWS_KVA, H),
        (ROWS_KVB, KV_LORA),
        (H, HEADS * V_HEAD),
        (DENSE_INTER, H),
        (H, DENSE_INTER),
        (MOE_INTER, H),
        (H, MOE_INTER),
        (IDX_DIM, H),
        (IDX_HEADS * IDX_DIM, Q_LORA),
    ] {
        assert_eq!(
            in_dim % 128,
            0,
            "every FP8 projection input must satisfy the block-128 rule ({out_dim}, {in_dim})"
        );
    }
}

// ---------------------------------------------------------------------------
// helpers used by the indexer tests
// ---------------------------------------------------------------------------

/// `(h1, q_resid)` for one layer and one hidden row, computed with the engine's own public
/// helpers (the indexer tests need the same inputs `forward_layer_host` feeds the indexer).
fn layer_inputs(model: &Model, bytes: &hy4_engine::LayerBytes, h: &[f32]) -> (Vec<f32>, Vec<f32>) {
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
    rms_norm_host(&qa, &norm_qa, 1, Q_LORA, forward::QKV_A_LAYERNORM_EPS, &mut q_resid).unwrap();
    (h1, q_resid)
}

// ---------------------------------------------------------------------------
// the real checkpoint (gated; a missing checkpoint is a loud SKIP, never a pass)
// ---------------------------------------------------------------------------

fn real_skip(name: &str, reason: &str) {
    if std::env::var("IG_HY4_REQUIRE_REAL").as_deref() == Ok("1") {
        panic!("{name} SKIP reason={reason} (IG_HY4_REQUIRE_REAL=1 demands the real checkpoint)");
    }
    eprintln!("{name} SKIP reason={reason}");
}

fn real_ok(name: &str, detail: &str) {
    eprintln!("{name} OK detail={detail}");
}

fn real_model(name: &str) -> Option<Model> {
    let dir = match std::env::var("IG_HY4_WEIGHTS_DIR") {
        Ok(d) => d,
        Err(_) => {
            real_skip(name, "IG_HY4_WEIGHTS_DIR unset (no real checkpoint on this host)");
            return None;
        }
    };
    if !std::path::Path::new(&dir)
        .join("model.safetensors.index.json")
        .is_file()
    {
        real_skip(name, &format!("no index under IG_HY4_WEIGHTS_DIR={dir}"));
        return None;
    }
    match Model::try_load(&dir) {
        Ok(m) => Some(m),
        Err(e) => {
            real_skip(name, &format!("checkpoint not loadable here: {e}"));
            None
        }
    }
}

/// The config/tensor contract of the decode step against the real checkpoint: 78 layers, the
/// official widths, and the head count derived from `q_b_proj` rather than remembered.
#[test]
fn real_forward_shape_contract() {
    let name = "hy4-e2-shape";
    let model = match real_model(name) {
        Some(m) => m,
        None => return,
    };
    let shape = ForwardShape::resolve(&model).expect("the official checkpoint must satisfy the contract");
    assert_eq!(shape.layers, 78);
    assert_eq!(shape.hidden, 6144);
    assert_eq!(shape.vocab, 154880);
    assert_eq!(shape.num_heads, 64);
    assert_eq!(shape.qk_nope, 192);
    assert_eq!(shape.qk_rope, 64);
    assert_eq!(shape.v_head, 256);
    assert_eq!(shape.kv_lora, 512);
    assert_eq!(shape.q_lora, 2048);
    assert_eq!(shape.index_heads, 32);
    assert_eq!(shape.index_dim, 128);
    assert_eq!(shape.index_topk, 2048);
    assert_eq!(shape.top_k, 8);
    assert_eq!(shape.eps, 1e-5);
    assert!(shape.norm_topk_prob);
    assert_eq!(shape.dense_layers.iter().filter(|d| **d).count(), 3);
    real_ok(
        name,
        &format!(
            "layers={} hidden={} heads={} qk_head={} vocab={} index_topk={} top_k={} \
             dense_layers=3 eps={}",
            shape.layers,
            shape.hidden,
            shape.num_heads,
            shape.qk_head(),
            shape.vocab,
            shape.index_topk,
            shape.top_k,
            shape.eps
        ),
    );
}

/// One real layer end to end: a dense `full` layer and a sparse `full` layer, each
/// with a deterministic synthetic input. Bounded work, and it proves the layer reads, the
/// projections, the indexer and the MoE branch all run on real weights.
#[test]
fn real_layer_runs_on_real_weights() {
    let name = "hy4-e2-layer";
    let mut model = match real_model(name) {
        Some(m) => m,
        None => return,
    };
    boot(&mut model, 256, 2);
    let shape = model.decode_state().unwrap().shape().clone();
    let h: Vec<f32> = (0..shape.hidden as usize)
        .map(|i| small(i, 11))
        .collect();
    for layer in [0u16, 6] {
        let bytes = model
            .read_layer(layer)
            .unwrap_or_else(|e| panic!("read layer {layer}: {e}"));
        let out = model
            .forward_layer(layer, 0, 0, &h)
            .unwrap_or_else(|e| panic!("layer {layer}: {e}"));
        assert_eq!(out.len(), shape.hidden as usize);
        assert!(
            out.iter().all(|v| v.is_finite()),
            "layer {layer} produced a non-finite value"
        );
        let rms = (out.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>()
            / out.len() as f64)
            .sqrt();
        real_ok(
            name,
            &format!(
                "layer={layer} out_rms={rms:.6} finite=1 tensors={} bytes={}",
                bytes.tensors.len(),
                bytes.bytes
            ),
        );
    }
}

/// The full 78-layer step. Off by default: it is minutes of CPU work in release and much
/// more in a debug build, so a lane opts in explicitly. There is no independent reference
/// yet (the O4 `forward_logits.py` script is a separate work item), so this records the
/// top-1 and the logits statistics rather than claiming a drift verdict.
#[test]
fn real_full_decode_records_logits() {
    let name = "hy4-e2-logits";
    if std::env::var("IG_HY4_E2_FULL").as_deref() != Ok("1") {
        real_skip(name, "set IG_HY4_E2_FULL=1 (the 78-layer host step is minutes of CPU)");
        return;
    }
    let mut model = match real_model(name) {
        Some(m) => m,
        None => return,
    };
    let req = boot(&mut model, 256, 2);
    let token = 9_707u32;
    let logits = model
        .forward_decode(req, token, 0)
        .unwrap_or_else(|e| panic!("full decode: {e}"));
    assert_eq!(logits.len(), 154_880);
    assert!(logits.iter().all(|v| v.is_finite()));
    let (top1, _) = logits
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, v)| {
            if *v > bv {
                (i, *v)
            } else {
                (bi, bv)
            }
        });
    real_ok(
        name,
        &format!(
            "prompt_token={token} top1={top1} logits_len={} \
             (no reference yet: the O4 script is a separate work item)",
            logits.len()
        ),
    );
}
