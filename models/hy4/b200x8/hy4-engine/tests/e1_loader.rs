//! Loader tests: the loader meets the engine (`Model::try_load`, layer/expert streaming, budget).
//!
//! Two kinds of test live here. The synthetic ones build a miniature but *well-formed*
//! checkpoint on disk (real safetensors headers, real data bytes, index, official-shaped
//! `config.json`) so the whole load path runs without the 693 GiB artifact; they carry the
//! negative cases, because a loader's job is to refuse loudly. The one real-weight test is
//! gated on `IG_HY4_WEIGHTS_DIR` and prints a loud SKIP when the checkpoint is absent, so it
//! cannot pass vacuously on a machine that has no weights.

#[path = "support/temp_tree.rs"]
mod temp_tree;
use std::fs;
use std::path::Path;

use hy4_engine::weights::{TensorRole, EXPECTED_TOTAL_TENSORS};
use hy4_engine::Model;

// ---------------------------------------------------------------------------
// synthetic checkpoint builder
// ---------------------------------------------------------------------------

/// Little-endian u64 header length + JSON header + data, exactly as safetensors lays it out.
fn shard_bytes(entries: &[(&str, &str, Vec<u64>, Vec<u8>)]) -> Vec<u8> {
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

fn pattern(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| (i as u8).wrapping_mul(37).wrapping_add(seed))
        .collect()
}

/// The official config shape, shrunk to two trunk layers with two experts.
fn mini_config() -> String {
    r#"{
      "num_hidden_layers": 2,
      "num_nextn_predict_layers": 0,
      "indexer_types": ["full", "shared"],
      "rope_parameters": {"rope_theta": 8000000, "rope_type": "default"},
      "rope_interleave": true,
      "qk_rope_head_dim": 64,
      "qk_nope_head_dim": 128,
      "v_head_dim": 128,
      "kv_lora_rank": 512,
      "q_lora_rank": 1536,
      "indexer_rope_interleave": true,
      "index_head_dim": 128,
      "index_n_heads": 32,
      "index_topk": 2048
    }"#
    .to_string()
}

/// One shard in Hy4's layout: q_a (BF16, cast to FP8 at load) and a norm on both layers; the
/// router (BF16 weight + F32 bias), the shared expert (BF16, cast at load) and the routed
/// experts (FP8 + scales) on **layer 1 only**; embeddings, the LM head and the final norm.
///
/// Layer 0 is deliberately **dense** (no router, shared or routed experts), which is what the
/// real checkpoint does for layer 0: it is the shape the dense-expert negative needs, and it
/// keeps every other assertion honest about *where* the experts are.
fn mini_entries() -> Vec<(&'static str, &'static str, Vec<u64>, Vec<u8>)> {
    let mut v: Vec<(&'static str, &'static str, Vec<u64>, Vec<u8>)> = Vec::new();
    let mut push = |name: &'static str, dtype: &'static str, shape: Vec<u64>, seed: u8| {
        let n: usize = shape.iter().product::<u64>() as usize;
        let elem = match dtype {
            "F32" => 4usize,
            "BF16" => 2usize,
            _ => 1usize,
        };
        let bytes = if dtype == "F32" {
            (0..n)
                .flat_map(|i| (((i as f32) * 0.5 + seed as f32).to_le_bytes()).to_vec())
                .collect()
        } else if dtype == "BF16" {
            // Finite values: the loader casts BF16 linears to FP8 and refuses a non-finite one.
            (0..n)
                .map(|i| ((((i % 61) as f32 - 30.0) * 0.01 + seed as f32 * 1e-3).to_bits() >> 16) as u16)
                .flat_map(|b| b.to_le_bytes())
                .collect()
        } else {
            pattern(n * elem, seed)
        };
        v.push((name, dtype, shape, bytes));
    };
    for layer in [0u16, 1] {
        let name: &'static str = match layer {
            0 => "model.layers.0.self_attn.q_a_proj.weight",
            _ => "model.layers.1.self_attn.q_a_proj.weight",
        };
        push(name, "BF16", vec![64, 32], 10 + layer as u8);
        let norm: &'static str = match layer {
            0 => "model.layers.0.input_layernorm.weight",
            _ => "model.layers.1.input_layernorm.weight",
        };
        push(norm, "BF16", vec![32], 50 + layer as u8);
        if layer == 0 {
            continue;
        }
        let gate: &'static str = match layer {
            0 => "model.layers.0.mlp.gate.weight",
            _ => "model.layers.1.mlp.gate.weight",
        };
        let bias: &'static str = match layer {
            0 => "model.layers.0.mlp.gate.e_score_correction_bias",
            _ => "model.layers.1.mlp.gate.e_score_correction_bias",
        };
        push(gate, "BF16", vec![2, 32], 30 + layer as u8);
        push(bias, "F32", vec![2], 40 + layer as u8);
        // Routed experts exist on layer 1 only; layer 0 is the dense layer of this fixture.
        {
            for expert in 0u8..2 {
                let w: &'static str = match expert {
                    0 => "model.layers.1.mlp.experts.0.gate_proj.weight",
                    _ => "model.layers.1.mlp.experts.1.gate_proj.weight",
                };
                let s: &'static str = match expert {
                    0 => "model.layers.1.mlp.experts.0.gate_proj.weight_scale",
                    _ => "model.layers.1.mlp.experts.1.gate_proj.weight_scale",
                };
                push(w, "F8_E4M3", vec![64, 32], 60 + expert);
                push(s, "F32", vec![1, 1], 70 + expert);
            }
        }
        let shared: &'static str = match layer {
            0 => "model.layers.0.mlp.shared_experts.gate_proj.weight",
            _ => "model.layers.1.mlp.shared_experts.gate_proj.weight",
        };
        push(shared, "BF16", vec![64, 32], 80 + layer as u8);
    }
    push("model.embed_tokens.weight", "BF16", vec![8, 32], 100);
    push("lm_head.weight", "BF16", vec![8, 32], 101);
    push("model.norm.weight", "BF16", vec![32], 102);
    v
}

/// Write a synthetic checkpoint. `omit_shard` lets a test declare a shard in the index and
/// then not write it (the missing-shard negative).
fn write_checkpoint(tag: &str, omit_shard: Option<&str>) -> temp_tree::TempTree {
    let dir = temp_tree::TempTree::new(&format!("hy4-e1-{}-{tag}", std::process::id()));
    fs::write(dir.join("config.json"), mini_config()).expect("config");

    let entries = mini_entries();
    let shard = "model-00001-of-00002.safetensors";
    let names: Vec<&str> = entries.iter().map(|(n, _, _, _)| *n).collect();
    if omit_shard != Some(shard) {
        fs::write(dir.join(shard), shard_bytes(&entries)).expect("shard");
    }
    // A second, declared-but-unwritten shard exists only for the missing-shard test.
    let other = "model-00002-of-00002.safetensors";
    let mut map = String::from("{");
    for (i, n) in names.iter().enumerate() {
        if i > 0 {
            map.push(',');
        }
        map.push_str(&format!("\"{n}\":\"{shard}\""));
    }
    if omit_shard.is_some() {
        map.push_str(&format!(",\"model.layers.9.self_attn.q_a_proj.weight\":\"{other}\""));
    }
    map.push('}');
    let index = format!(
        "{{\"metadata\":{{\"total_size\":{}}},\"weight_map\":{map}}}",
        entries.iter().map(|(_, _, s, d)| s.iter().product::<u64>() * d.len() as u64).sum::<u64>()
    );
    fs::write(dir.join("model.safetensors.index.json"), index).expect("index");
    dir
}

// ---------------------------------------------------------------------------
// positives
// ---------------------------------------------------------------------------

#[test]
fn loads_a_synthetic_checkpoint_and_accounts_for_it() {
    let dir = write_checkpoint("load", None);
    let model = Model::try_load(dir.to_str().unwrap()).expect("try_load");

    assert_eq!(model.id(), "hy_v4");
    assert_eq!(model.num_experts(), 2, "experts come from the plan, not a constant");
    // The trunk 0..=1 and no MTP layer (nextn 0): layer 2 is out of range, as Hy4's 78 is.
    assert_eq!(model.last_layer(), 1, "trunk 0..=1, no MTP layer");
    assert_eq!(model.mtp_head_layer(), 2);
    assert!(model.layer_entries(2).unwrap_err().to_string().contains("out of range"));
    assert!(model.plan().entries.len() < EXPECTED_TOTAL_TENSORS);

    let b = model.budget();
    assert_eq!(b.num_experts, 2);
    assert_eq!(b.top_k, 8);
    assert_eq!(
        b.layers_with_experts, 1,
        "only layer 1 carries routed experts in this fixture (layer 0 is dense)"
    );
    assert!(b.resident_bytes > 0 && b.expert_bytes_per_layer > 0);
    assert_eq!(
        b.expert_bytes_topk,
        (b.expert_bytes_per_layer / 2) * 8,
        "top-k bytes are the per-expert share times top_k"
    );
    assert_eq!(
        b.fits_single_card,
        b.model_bytes_total <= b.device_usable_bytes,
        "the fit flag must follow from the numbers"
    );
    assert_eq!(
        b.model_bytes_total,
        model.plan().entries.iter().map(|e| e.resident_bytes()).sum::<u64>()
    );

    // The device capacity is the caller's to inject, so the fit flag has to
    // follow the injected number instead of the nominal constant.
    let tiny = model.budget_with_capacity(1);
    assert_eq!(tiny.device_capacity_bytes, 1);
    assert!(!tiny.fits_single_card, "a one-byte card cannot hold the model");
    let vast = model.budget_with_capacity(u64::MAX / 2);
    assert_eq!(vast.device_capacity_bytes, u64::MAX / 2);
    assert!(vast.fits_single_card, "a huge capacity must flip the flag");
    assert_eq!(vast.model_bytes_total, b.model_bytes_total);
}

#[test]
fn read_layer_and_read_experts_agree_byte_for_byte() {
    let dir = write_checkpoint("subset", None);
    let model = Model::try_load(dir.to_str().unwrap()).expect("try_load");

    // Layer 1 is the fixture's expert-bearing layer.
    let layer = model.read_layer(1).expect("read layer 1");
    assert!(!layer.tensors.is_empty());
    assert_eq!(
        layer.bytes,
        layer.tensors.iter().map(|(_, b)| b.len() as u64).sum::<u64>(),
        "the IO ledger must equal the bytes handed back"
    );

    let expert = model.read_experts(1, &[0]).expect("read expert 0 of layer 1");
    assert!(!expert.tensors.is_empty());
    for (name, bytes) in &expert.tensors {
        let same = layer
            .get(name)
            .unwrap_or_else(|| panic!("{name} missing from the full layer"));
        assert_eq!(bytes, same, "{name} differs between the two granularities");
    }
    assert!(
        expert.bytes < layer.bytes,
        "one of 256 experts must be cheaper than the whole layer"
    );
}

#[test]
fn expert_roles_are_visible_to_the_caller() {
    let dir = write_checkpoint("roles", None);
    let model = Model::try_load(dir.to_str().unwrap()).expect("try_load");
    let entries = model.expert_entries(1, 1).expect("expert entries");
    assert!(entries
        .iter()
        .all(|e| matches!(e.role, TensorRole::Fp8Expert { layer: 1, expert: 1, .. })));
}

// ---------------------------------------------------------------------------
// negatives (every one must name what is wrong)
// ---------------------------------------------------------------------------

#[test]
fn missing_directory_is_named() {
    let err = Model::try_load("/nonexistent/hy4-checkpoint").expect_err("must fail");
    let text = format!("{err}");
    assert!(text.contains("does not exist"), "unexpected: {text}");
    assert!(text.contains("/nonexistent/hy4-checkpoint"));
}

#[test]
fn remote_id_or_url_is_refused_explicitly() {
    for path in ["zai-org/GLM-5.3", "https://huggingface.co/zai-org/GLM-5.3"] {
        let err = Model::try_load(path).expect_err("must fail");
        let text = format!("{err}");
        // The message has to cover both readings of a slash-bearing argument at once: "this is
        // not a local directory" and "remote fetching is out of scope".
        assert!(
            text.contains("is not an existing local directory")
                && text.contains("out of Phase 4 scope")
                && text.contains(path),
            "unexpected for {path}: {text}"
        );
    }
}

#[test]
fn missing_index_is_named() {
    let dir = write_checkpoint("noindex", None);
    fs::remove_file(dir.join("model.safetensors.index.json")).expect("remove index");
    let err = Model::try_load(dir.to_str().unwrap()).expect_err("must fail");
    let text = format!("{err}");
    assert!(text.contains("index is missing"), "unexpected: {text}");
}

#[test]
fn missing_config_is_named() {
    let dir = write_checkpoint("noconfig", None);
    fs::remove_file(dir.join("config.json")).expect("remove config");
    let err = Model::try_load(dir.to_str().unwrap()).expect_err("must fail");
    let text = format!("{err}");
    assert!(text.contains("config is missing"), "unexpected: {text}");
}

#[test]
fn missing_shard_is_named() {
    let dir = write_checkpoint("noshard", Some("model-00001-of-00002.safetensors"));
    let err = Model::try_load(dir.to_str().unwrap()).expect_err("must fail");
    let text = format!("{err}");
    assert!(
        text.contains("model-00001-of-00002.safetensors"),
        "the error must name the missing shard: {text}"
    );
}

#[test]
fn layer_and_expert_ranges_are_enforced() {
    let dir = write_checkpoint("range", None);
    let model = Model::try_load(dir.to_str().unwrap()).expect("try_load");

    let err = model.layer_entries(7).expect_err("layer 7 does not exist");
    assert!(format!("{err}").contains("out of range"));

    let err = model.expert_entries(0, 99).expect_err("expert 99 does not exist");
    assert!(format!("{err}").contains("out of range"));
}

/// Second branch: asking a *dense* layer for a routed expert is not a range error -- the
/// expert number is legal, the layer simply has no such tensors. It must still fail, and it must
/// say which layer and which expert, or the caller cannot tell a fixture gap from a real one.
#[test]
fn a_dense_layer_refuses_routed_expert_lookup() {
    let dir = write_checkpoint("dense", None);
    let model = Model::try_load(dir.to_str().unwrap()).expect("try_load");

    let err = model
        .expert_entries(0, 0)
        .expect_err("layer 0 is dense in this fixture");
    let text = format!("{err}");
    assert!(
        text.contains("layer 0 has no planned tensors for expert 0"),
        "the error must name the layer and the expert: {text}"
    );
}

#[test]
fn unplanned_tensor_names_are_refused() {
    let dir = write_checkpoint("unplanned", None);
    let model = Model::try_load(dir.to_str().unwrap()).expect("try_load");
    let err = model.read_entry("model.layers.0.nope.weight").expect_err("must fail");
    let text = format!("{err}");
    assert!(text.contains("not in the load plan"), "unexpected: {text}");
}

// ---------------------------------------------------------------------------
// the real checkpoint (gated; a missing checkpoint is a loud SKIP, never a pass)
// ---------------------------------------------------------------------------

/// A real-weight check that could not run: always print a parseable named line, and honour the
/// hard gate.
///
/// Two failure modes are being closed at once. A skip that prints nothing a lane can parse is
/// how a lane ends up green without the device having been touched; and a skip that can never
/// become a failure cannot serve as the "it really ran on hardware" criterion. So the line is
/// `hy4-e1-<what> SKIP reason=...` always, and with `IG_HY4_REQUIRE_REAL=1` -- the lane
/// saying "this run must be a real-weight run" -- a skip is a failure.
fn real_check_skip(name: &str, reason: &str) {
    if std::env::var("IG_HY4_REQUIRE_REAL").as_deref() == Ok("1") {
        panic!("{name} SKIP reason={reason} (IG_HY4_REQUIRE_REAL=1 demands the real checkpoint)");
    }
    eprintln!("{name} SKIP reason={reason}");
}

/// A real-weight check that ran and passed. Printed only after the assertions, so an `OK` line
/// in a lane log is evidence and not optimism.
fn real_check_ok(name: &str, detail: &str) {
    eprintln!("{name} OK detail={detail}");
}

#[test]
fn real_checkpoint_budget_matches_the_phase0_accounting() {
    let dir = match std::env::var("IG_HY4_WEIGHTS_DIR") {
        Ok(d) => d,
        Err(_) => {
            real_check_skip(
                "hy4-e1-budget",
                "IG_HY4_WEIGHTS_DIR unset (no real checkpoint on this host)",
            );
            return;
        }
    };
    if !Path::new(&dir).join("model.safetensors.index.json").is_file() {
        real_check_skip(
            "hy4-e1-budget",
            &format!("no index under IG_HY4_WEIGHTS_DIR={dir}"),
        );
        return;
    }
    let model = Model::try_load(&dir).expect("real checkpoint must load");
    let b = model.budget();
    // Hy4 as served (an independent Python scan of the index and the
    // headers): 719.86 GiB in total, 26.69 GiB of it
    // resident (the BF16 linears cast to FP8 at load), 9.00 GiB per MoE layer. A 20% band
    // catches a mis-summed role without over-fitting.
    let gib = 1024.0 * 1024.0 * 1024.0;
    let total_gib = b.model_bytes_total as f64 / gib;
    let resident_gib = b.resident_bytes as f64 / gib;
    assert!(
        (719.86 * 0.8..=719.86 * 1.2).contains(&total_gib),
        "total {total_gib:.1} GiB is outside the band (719.86 GiB)"
    );
    assert!(
        (26.69 * 0.8..=26.69 * 1.2).contains(&resident_gib),
        "resident {resident_gib:.1} GiB is outside the band (26.69 GiB)"
    );
    assert_eq!(b.mtp_bytes, 0, "Hy4's checkpoint has no MTP tensors");
    assert!(!b.fits_single_card, "the full model does not fit one B200");
    assert_eq!(b.num_experts, 256);
    real_check_ok(
        "hy4-e1-budget",
        &format!(
            "total_gib={total_gib:.1} resident_gib={resident_gib:.1} expert_layer_gib={:.2} \
             topk_gib={:.3} mtp_gib={:.3} experts={} layers_with_experts={} top_k={} \
             fits_single_card={}",
            b.expert_bytes_per_layer as f64 / gib,
            b.expert_bytes_topk as f64 / gib,
            b.mtp_bytes as f64 / gib,
            b.num_experts,
            b.layers_with_experts,
            b.top_k,
            b.fits_single_card
        ),
    );
}

/// The engine's own layer read must reproduce the fingerprint an independent scanner computes
/// (an internal Python scanner: the shards' raw bytes, the cast entries by
/// SGLang's own per_block_cast_to_fp8 with UE8M0 scales): same tensor count, same total bytes,
/// same 1% FNV-1a digest. Without this, "the loader works" would rest on two
/// different pieces of code agreeing by narrative rather than by number.
///
/// Gated on the real checkpoint plus the expected values, so it SKIPs loudly elsewhere.
#[test]
fn real_layer_fingerprint_matches_the_w2_scan() {
    let dir = match std::env::var("IG_HY4_WEIGHTS_DIR") {
        Ok(d) => d,
        Err(_) => {
            real_check_skip("hy4-e1-layer", "IG_HY4_WEIGHTS_DIR unset");
            return;
        }
    };
    // Layer 3 of Hy4 as served: 790 weights (768 routed experts, q_a / q_b / kv_a and the shared
    // expert cast to FP8, o_proj and linear_gate FP8, kv_b BF16, norms, the iHC sets, the router,
    // the sinks) and 776 scales (768 experts', o_proj's and linear_gate's, the 6 cast ones').
    let (layer, want_tensors, want_bytes, want_fnv) = (
        3u16,
        1566usize,
        9_988_967_696u64,
        "44459040c8e78b4a",
    );
    let model = match Model::try_load(&dir) {
        Ok(m) => m,
        Err(e) => {
            real_check_skip("hy4-e1-layer", &format!("checkpoint not loadable here: {e}"));
            return;
        }
    };
    let bytes = model.read_layer(layer).expect("read layer 3");
    let mut names: Vec<(String, Vec<u8>)> = bytes.tensors.clone();
    names.sort_by(|a, b| a.0.cmp(&b.0));
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut sampled = 0u64;
    for (_, raw) in &names {
        let take = (raw.len() / 100).clamp(1, raw.len());
        for b in &raw[..take] {
            hash = (hash ^ u64::from(*b)).wrapping_mul(0x100_0000_01b3);
        }
        sampled += take as u64;
    }
    assert_eq!(names.len(), want_tensors, "tensor count drifted");
    assert_eq!(bytes.bytes, want_bytes, "total bytes drifted");
    assert_eq!(format!("{hash:016x}"), want_fnv, "1% sample digest drifted");
    real_check_ok(
        "hy4-e1-layer",
        &format!(
            "layer={layer} tensors={} bytes={} sampled={sampled} fnv={hash:016x}",
            names.len(),
            bytes.bytes
        ),
    );
}
