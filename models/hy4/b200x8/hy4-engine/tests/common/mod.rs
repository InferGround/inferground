//! Lifecycle test fixture: a synthetic but well-formed Hy4 checkpoint, shrunk to two trunk
//! layers (one dense + full, one sparse + shared), eight experts and a 16-token vocabulary.
//!
//! The layout is Hy4's: the BF16 linears the loader casts to FP8 at load
//! (q_a, q_b, kv_a, layer 0's o_proj and linear_gate, the dense MLP, the indexer's wk and
//! wq_b, the shared experts) are BF16 here, holding exactly the e4m3 values a block scale of
//! 1 gives, so the cast reproduces the same dequantized weights; kv_b is BF16 and stays BF16;
//! layer 1's o_proj and linear_gate and the routed experts are FP8 with `.weight_scale`; the
//! iHC sets, the head set and the attention sinks are F32. Only the widths are small, so
//! `Model::try_load` exercises the real loader and plan without the real checkpoint. This is the same
//! fixture family `tests/e2_decode.rs` uses, kept here as a module because the lifecycle
//! tests need the exact same load path and only read the state machine and the named
//! refusals.
#![allow(dead_code)]

use std::fs;
use std::path::Path;

use hy4_engine::forward::{self, ForwardShape};
use hy4_engine::kv::{KvDtype, KvHost};
use hy4_engine::weights::SCALE_SUFFIX;
use hy4_engine::Model;
use hy4_kernels::dequant::{e4m3_to_f32, f32_to_bf16_rne, f32_to_e4m3_rne};
use hy4_kernels::fp8_layout::scale_shape;
use hy4_kernels::norm::rms_norm_host;

pub const H: u32 = 128;
pub const Q_LORA: u32 = 128;
pub const KV_LORA: u32 = 512;
pub const QK_NOPE: u32 = 64;
pub const QK_ROPE: u32 = 64;
pub const V_HEAD: u32 = 64;
pub const HEADS: u32 = 2;
pub const IDX_HEADS: u32 = 32;
pub const IDX_DIM: u32 = 128;
pub const DENSE_INTER: u32 = 256;
pub const MOE_INTER: u32 = 128;
pub const N_EXPERTS: u32 = 8;
pub const VOCAB: u32 = 16;
pub const LAYERS: u32 = 2;
pub const INDEX_TOPK: u32 = 4;

pub const QK_HEAD: u32 = QK_NOPE + QK_ROPE;
pub const ROWS_QB: u32 = HEADS * QK_HEAD;
pub const ROWS_KVB: u32 = HEADS * (QK_NOPE + V_HEAD);
pub const ROWS_KVA: u32 = KV_LORA + QK_ROPE;

pub const SHARD_1: &str = "model-00001-of-00001.safetensors";
pub const SHARD_2: &str = "model-00002-of-00002.safetensors";

/// Which single thing a fixture gets wrong (or `Ok` for the well-formed one).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Variant {
    Ok,
    /// `indexer.wk.weight` (and its scale) are absent from the checkpoint.
    NoIndexerWk,
    /// The checkpoint carries the four MTP artifacts of the head layer, so
    /// `Model::has_mtp_tensors` is true and the E5 refusal branch is reachable.
    MtpArtifacts,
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

/// A BF16 linear the loader casts to FP8: the values are exactly the e4m3 codes `fp8_ent`
/// writes (with its block scale of 1), so the cast's dequantized weight is the same.
fn cast_ent(name: &str, out_dim: u32, in_dim: u32, seed: u32) -> Ent {
    bf16_ent(name, vec![out_dim as u64, in_dim as u64], seed, |i, seed| {
        e4m3_to_f32(f32_to_e4m3_rne(small(i, seed)))
    })
}

/// An F32 tensor (the iHC sets, the head set, the sinks).
fn f32_ent(name: &str, shape: Vec<u64>, seed: u32, f: fn(usize, u32) -> f32) -> Ent {
    let n: usize = shape.iter().product::<u64>() as usize;
    let data: Vec<u8> = (0..n).flat_map(|i| f(i, seed).to_le_bytes()).collect();
    (name.to_string(), "F32".to_string(), shape, data)
}

/// The iHC streams (`hc_mult`) the fixture's sets are shaped for.
pub const HC_MULT: u32 = 4;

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
          "routed_scaling_factor": 2.827,
          "max_position_embeddings": 4096,
          "mlp_layer_types": ["dense", "sparse"],
          "indexer_types": ["full", "shared"],
          "rope_parameters": {{"rope_theta": 10000000, "rope_type": "default"}},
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
        if layer == 0 {
            // The checkpoint's ignore list keeps layer 0's self_attn in BF16.
            e.push(cast_ent(&format!("{p}.self_attn.o_proj.weight"), H, HEADS * V_HEAD, 50 + layer));
            e.push(cast_ent(&format!("{p}.self_attn.linear_gate.weight"), HEADS * V_HEAD, H, 55 + layer));
        } else {
            e.extend(fp8_ent(&format!("{p}.self_attn.o_proj.weight"), H, HEADS * V_HEAD, 50 + layer));
            e.extend(fp8_ent(&format!("{p}.self_attn.linear_gate.weight"), HEADS * V_HEAD, H, 55 + layer));
        }
        e.push(f32_ent(
            &format!("{p}.self_attn.learnable_sink_param"),
            vec![HEADS as u64],
            57 + layer,
            |i, seed| (i as f32 + seed as f32) * 0.01,
        ));
        for part in ["hc_attn_layer", "hc_mlp_layer"] {
            let q = format!("{p}.{part}.hc_pre");
            e.push(f32_ent(&format!("{q}.hc_fn"), vec![2 * HC_MULT as u64, (HC_MULT * H) as u64], 58 + layer, small));
            e.push(f32_ent(&format!("{q}.hc_base"), vec![2 * HC_MULT as u64], 59 + layer, small));
            e.push(f32_ent(&format!("{q}.hc_scale"), vec![2], 59 + layer, |_, _| 0.5));
        }
        if layer == 0 {
            // The dense layer, with the only `full` indexer of the fixture.
            e.push(cast_ent(&format!("{p}.mlp.gate_proj.weight"), DENSE_INTER, H, 60));
            e.push(cast_ent(&format!("{p}.mlp.up_proj.weight"), DENSE_INTER, H, 61));
            e.push(cast_ent(&format!("{p}.mlp.down_proj.weight"), H, DENSE_INTER, 62));
            if variant != Variant::NoIndexerWk {
                e.push(cast_ent(&format!("{p}.self_attn.indexer.wk.weight"), IDX_DIM, H, 70));
            }
            e.push(cast_ent(&format!("{p}.self_attn.indexer.wq_b.weight"), IDX_HEADS * IDX_DIM, Q_LORA, 71));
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
            e.push(cast_ent(&format!("{p}.mlp.shared_experts.gate_proj.weight"), MOE_INTER, H, 81));
            e.push(cast_ent(&format!("{p}.mlp.shared_experts.up_proj.weight"), MOE_INTER, H, 82));
            e.push(cast_ent(&format!("{p}.mlp.shared_experts.down_proj.weight"), H, MOE_INTER, 83));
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
    if variant == Variant::MtpArtifacts {
        // Only the four MTP artifacts: enough for `has_mtp_tensors`, not a runnable head
        // (E5 owns the head's tensors). It makes the "MTP present but E5 unlanded" branch
        // of the refusal matrix reachable.
        let p = format!("model.layers.{LAYERS}");
        e.push(bf16_ent(&format!("{p}.hnorm.weight"), vec![H as u64], 90, unit_norm));
        e.push(bf16_ent(&format!("{p}.enorm.weight"), vec![H as u64], 91, unit_norm));
        e.push(bf16_ent(
            &format!("{p}.eh_proj.weight"),
            vec![H as u64, (2 * H) as u64],
            92,
            small,
        ));
        e.push(bf16_ent(
            &format!("{p}.shared_head.norm.weight"),
            vec![H as u64],
            93,
            unit_norm,
        ));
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
    e.push(f32_ent("model.hc_head.hc_head_fn", vec![HC_MULT as u64, (HC_MULT * H) as u64], 203, small));
    e.push(f32_ent("model.hc_head.hc_head_base", vec![HC_MULT as u64], 204, small));
    e.push(f32_ent("model.hc_head.hc_head_scale", vec![1], 205, |_, _| 0.25));
    e
}

fn write_index(dir: &Path, entries: &[Ent]) {
    let mut map = String::from("{");
    for (i, (name, _, _, _)) in entries.iter().enumerate() {
        if i > 0 {
            map.push(',');
        }
        map.push_str(&format!("\"{name}\":\"{SHARD_1}\""));
    }
    map.push('}');
    let total: u64 = entries.iter().map(|(_, _, _, d)| d.len() as u64).sum();
    let index = format!("{{\"metadata\":{{\"total_size\":{total}}},\"weight_map\":{map}}}");
    fs::write(dir.join("model.safetensors.index.json"), index).expect("index");
}

#[path = "../support/temp_tree.rs"]
mod temp_tree;
pub use temp_tree::TempTree;

/// Write a complete one-shard checkpoint; its directory is removed when the returned guard
/// is dropped.
pub fn write_checkpoint(tag: &str, variant: Variant) -> TempTree {
    let dir = TempTree::new(&format!("hy4-e7-{}-{tag}", std::process::id()));
    fs::write(dir.join("config.json"), config_json()).expect("config");
    let entries = fixture_entries(variant);
    fs::write(dir.join(SHARD_1), shard_bytes(&entries)).expect("shard");
    write_index(&dir, &entries);
    dir
}

/// Write a checkpoint whose index references a second shard that is **not** on disk: the
/// first weight's mapping is moved to `SHARD_2` while the shard file is never written. This
/// is the fixture the dual-track switch is judged on: strict load must refuse it, and
/// `LoadMode::AllowPartial` loads it as an incomplete model.
pub fn write_checkpoint_with_a_missing_shard(tag: &str) -> TempTree {
    let dir = write_checkpoint(tag, Variant::Ok);
    let index_path = dir.join("model.safetensors.index.json");
    let text = fs::read_to_string(&index_path).expect("index text");
    let patched = text.replacen(
        &format!("\"{SHARD_1}\""),
        &format!("\"{SHARD_2}\""),
        1,
    );
    assert_ne!(patched, text, "the index must reference the first shard");
    fs::write(&index_path, patched).expect("patched index");
    assert!(!dir.join(SHARD_2).exists(), "the second shard must stay absent");
    dir
}

/// Write the fixture and load it with the strict default.
pub fn loaded(tag: &str, variant: Variant) -> (TempTree, Model) {
    let dir = write_checkpoint(tag, variant);
    let model = Model::try_load(dir.to_str().unwrap()).expect("fixture must load");
    (dir, model)
}

/// Install a BF16 arena and attach one request that can address `max_tokens` positions.
///
/// The identity table `(0..blocks)` is the pool-less fixture convention this package's
/// host tests have always used; KV table row reuse changes the **id** `attach_request`
/// returns (the smallest empty table row, not a monotonic counter) and this fixture
/// explicitly accepts the returned row id: it attaches once to a fresh arena, so the id
/// is row 0 both before and after the change.
pub fn boot(model: &mut Model, max_tokens: u32, blocks: u32) -> u32 {
    let cfg = model
        .kv_config(KvDtype::Bf16, max_tokens, forward::E2_BLOCK_TOKENS)
        .expect("kv config");
    let kv = KvHost::with_blocks(cfg, blocks).expect("arena");
    model.init_decode(kv).expect("decode state");
    let table: Vec<u32> = (0..blocks).collect();
    model.attach_request(table).expect("attach")
}

/// The `h1` / `q_resid` inputs layer 0's indexer needs, derived as the host decode tests do.
pub fn layer0_inputs(model: &Model, bytes: &hy4_engine::LayerBytes, h: &[f32]) -> (Vec<f32>, Vec<f32>) {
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

/// `h1` / `q_resid` for the well-formed fixture's layer 0.
pub fn well_formed_layer0_inputs(model: &Model) -> (Vec<f32>, Vec<f32>) {
    let bytes = model.read_layer(0).expect("layer 0");
    let shape = ForwardShape::resolve(model).expect("shape");
    let h = forward::embedding_row(model, 3, &shape).expect("embedding");
    layer0_inputs(model, &bytes, &h)
}
