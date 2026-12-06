//! Contract tests for the weight loader: safetensors parsing, the GLM-5.3
//! key registry and the load plan.
//!
//! Most tests build a synthetic checkpoint on disk (headers plus zero-filled data
//! of exactly the declared length), which is enough because the loader's job is
//! to agree with the *header claims*. One test is gated on a real checkpoint being
//! available through `IG_HY4_WEIGHTS_DIR` (and its config through
//! `IG_HY4_CONFIG`); it prints a loud SKIP line when unset rather than passing
//! vacuously.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use hy4_engine::weights::{
    build_plan, classify, is_scale_name, load_index, merge_shards,
    parse_index, parse_sha_manifest, plan::PlanFilter, verify_index_count, Dtype,
    ExpertProj, IndexerProj, LoadPlan, MtpKind, NormKind, PlanOptions, TensorRole,
    skipped_family, EXPECTED_CAST_WEIGHTS, EXPECTED_CHECKPOINT_SCALES, EXPECTED_INDEX_ENTRIES,
    EXPECTED_SKIPPED_ENTRIES, EXPECTED_QUANTIZED_WEIGHTS, EXPECTED_TOTAL_TENSORS, EXPECTED_UNQUANTIZED_WEIGHTS,
    EXPECTED_WEIGHTS,
};

// ---------------------------------------------------------------------------
// synthetic checkpoint builder
// ---------------------------------------------------------------------------

fn element_size(token: &str) -> u64 {
    match token {
        "F32" | "U32" => 4,
        "F16" | "BF16" => 2,
        "F8_E4M3" | "F8_E8M0" | "I8" | "U8" | "BOOL" => 1,
        "I64" => 8,
        other => panic!("unknown dtype token {other}"),
    }
}

fn numel(shape: &[u64]) -> u64 {
    shape.iter().product()
}

/// One synthetic shard: header JSON + zero data of exactly the declared size.
pub fn synth_shard(entries: &[(&str, &str, Vec<u64>)]) -> Vec<u8> {
    let mut header = String::from("{");
    let mut offset = 0u64;
    for (i, (name, dtype, shape)) in entries.iter().enumerate() {
        if i > 0 {
            header.push(',');
        }
        let len = element_size(dtype) * numel(shape);
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":{:?},\"data_offsets\":[{offset},{}]}}",
            shape,
            offset + len
        ));
        offset += len;
    }
    header.push('}');
    let mut bytes = Vec::with_capacity(8 + header.len() + offset as usize);
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&vec![0u8; offset as usize]);
    bytes
}

struct Fixture {
    dir: PathBuf,
    weight_map: BTreeMap<String, String>,
}

/// The fixture's directory goes with it: test runs leave nothing in the temporary directory.
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl Fixture {
    fn new(tag: &str) -> Fixture {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "hy4-w2-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create fixture dir");
        Fixture {
            dir,
            weight_map: BTreeMap::new(),
        }
    }

    fn shard(&mut self, file: &str, entries: &[(&str, &str, Vec<u64>)]) {
        std::fs::write(self.dir.join(file), synth_shard(entries)).expect("write shard");
        for (name, _, _) in entries {
            self.weight_map
                .insert((*name).to_string(), file.to_string());
        }
    }

    fn finish(&self) -> PathBuf {
        let index = serde_json::json!({
            "metadata": {"total_size": 123},
            "weight_map": self.weight_map,
        });
        let path = self.dir.join("model.safetensors.index.json");
        std::fs::write(&path, serde_json::to_vec(&index).unwrap()).expect("write index");
        path
    }

    fn plan(&self, options: &PlanOptions) -> hy4_engine::Result<LoadPlan> {
        let index = load_index(&self.finish())?;
        let store = merge_shards(&self.dir, &index, options.require_all_shards)?;
        verify_index_count(&index, &store)?;
        build_plan(&index, &store, options)
    }
}

/// A consistent checkpoint-FP8 pair (Hy4 quantizes layer 1's o_proj): a `[576, 6144]` weight
/// with the *ceil* scale `[5, 48]` (576 rows are 4.5 blocks, the partial-grid case).
fn fp8_pair() -> Vec<(&'static str, &'static str, Vec<u64>)> {
    vec![
        ("model.layers.1.self_attn.o_proj.weight", "F8_E4M3", vec![576, 6144]),
        ("model.layers.1.self_attn.o_proj.weight_scale", "F32", vec![5, 48]),
    ]
}

// ---------------------------------------------------------------------------
// safetensors parsing (ported behaviour, still asserted here)
// ---------------------------------------------------------------------------

#[test]
fn header_offsets_and_data_start() {
    let shard = synth_shard(&[("a.weight", "F32", vec![2, 3])]);
    let parsed = hy4_engine::weights::parse_shard_header(&shard).expect("parse");
    let info = &parsed.tensors["a.weight"];
    assert_eq!(info.dtype, Dtype::F32);
    assert_eq!(info.shape, vec![2, 3]);
    assert_eq!(info.data_offsets, (0, 24));
    assert_eq!(info.numel(), 6);
    assert_eq!(info.byte_len(), 24);
    assert_eq!(info.expected_byte_len(), Some(24));
    assert_eq!(parsed.data_start, 8 + (shard.len() - 8 - 24) as u64);
}

#[test]
fn rejects_malformed_headers() {
    // shorter than the length field
    assert!(hy4_engine::weights::parse_shard_header(&[1, 2, 3]).is_err());
    // length field runs past the buffer
    let mut bytes = 1_000_000u64.to_le_bytes().to_vec();
    bytes.extend_from_slice(b"{}");
    let err = hy4_engine::weights::parse_shard_header(&bytes).unwrap_err();
    assert!(err.to_string().contains("runs past"), "{err}");
    // zero length
    let err = hy4_engine::weights::parse_shard_header(&0u64.to_le_bytes()).unwrap_err();
    assert!(err.to_string().contains("zero"), "{err}");
    // not an object
    let mut json = b"[]".to_vec();
    let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
    bytes.append(&mut json);
    assert!(hy4_engine::weights::parse_shard_header(&bytes).is_err());
}

#[test]
fn skips_metadata_and_keeps_unknown_dtypes_verbatim() {
    let mut json = br#"{"__metadata__":{"format":"pt"},"x":{"dtype":"F64","shape":[1],"data_offsets":[0,8]}}"#.to_vec();
    let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
    bytes.append(&mut json);
    let parsed = hy4_engine::weights::parse_shard_header(&bytes).expect("parse");
    assert_eq!(parsed.tensors.len(), 1);
    assert_eq!(parsed.tensors["x"].dtype, Dtype::Other("F64".into()));
    assert_eq!(parsed.tensors["x"].dtype.element_size(), None);
}

#[test]
fn index_parsing_reads_weight_map_and_total_size() {
    // Hy4-FP8's index `total_size` (bytes on disk; the served total is
    // `ep8::EP8_MODEL_BYTES_TOTAL`, BF16 linears cast to FP8 at load except layer 0's).
    let index = parse_index(
        br#"{"metadata":{"total_size":786294748086},"weight_map":{"a":"s1.safetensors","b":"s2.safetensors","c":"s1.safetensors"}}"#,
    )
    .expect("parse index");
    assert_eq!(index.total_size, 786_294_748_086);
    assert_eq!(index.weight_map.len(), 3);
    assert_eq!(
        index.shard_files(),
        vec!["s1.safetensors", "s2.safetensors"],
        "shard list must be deduplicated and sorted"
    );
    assert!(parse_index(b"{}").is_err(), "a missing weight_map must fail");
}

// ---------------------------------------------------------------------------
// registry
// ---------------------------------------------------------------------------

#[test]
fn registry_maps_every_role_family() {
    let cases: Vec<(&str, TensorRole)> = vec![
        (
            "model.layers.7.self_attn.q_a_proj.weight",
            TensorRole::Fp8Linear {
                layer: 7,
                proj: hy4_engine::weights::LinearProj::QA,
            },
        ),
        (
            "model.layers.7.self_attn.kv_a_proj_with_mqa.weight",
            TensorRole::Fp8Linear {
                layer: 7,
                proj: hy4_engine::weights::LinearProj::KvA,
            },
        ),
        (
            "model.layers.2.mlp.down_proj.weight",
            TensorRole::Fp8Linear {
                layer: 2,
                proj: hy4_engine::weights::LinearProj::DenseMlpDown,
            },
        ),
        (
            "model.layers.21.self_attn.indexer.wk.weight",
            TensorRole::Fp8Indexer {
                layer: 21,
                proj: IndexerProj::Wk,
            },
        ),
        (
            "model.layers.21.self_attn.indexer.wq_b.weight",
            TensorRole::Fp8Indexer {
                layer: 21,
                proj: IndexerProj::WqB,
            },
        ),
        (
            "model.layers.21.self_attn.indexer.weights_proj.weight",
            TensorRole::Bf16IndexerWeightsProj { layer: 21 },
        ),
        (
            "model.layers.21.self_attn.indexer.k_norm.weight",
            TensorRole::Bf16Norm {
                layer: Some(21),
                kind: NormKind::IndexerKNorm,
            },
        ),
        (
            "model.layers.21.self_attn.indexer.k_norm.bias",
            TensorRole::Bf16Norm {
                layer: Some(21),
                kind: NormKind::IndexerKNorm,
            },
        ),
        (
            "model.layers.5.mlp.experts.255.down_proj.weight",
            TensorRole::Fp8Expert {
                layer: 5,
                expert: 255,
                proj: ExpertProj::Down,
            },
        ),
        (
            "model.layers.5.mlp.shared_experts.gate_proj.weight",
            TensorRole::Bf16SharedExpert {
                layer: 5,
                proj: ExpertProj::Gate,
            },
        ),
        (
            "model.layers.5.mlp.gate.weight",
            TensorRole::Bf16RouterWeight { layer: 5 },
        ),
        (
            "model.layers.5.mlp.gate.e_score_correction_bias",
            TensorRole::Fp32RouterBias { layer: 5 },
        ),
        (
            "model.layers.78.eh_proj.weight",
            TensorRole::Bf16MtpArtifact {
                kind: MtpKind::EhProj,
            },
        ),
        (
            "model.layers.78.shared_head.norm.weight",
            TensorRole::Bf16MtpArtifact {
                kind: MtpKind::SharedHeadNorm,
            },
        ),
        ("model.embed_tokens.weight", TensorRole::Embedding),
        ("lm_head.weight", TensorRole::LmHead),
        (
            "model.norm.weight",
            TensorRole::Bf16Norm {
                layer: None,
                kind: NormKind::Final,
            },
        ),
    ];
    for (name, want) in cases {
        assert_eq!(classify(name), want, "classify({name})");
    }
    // FP8-ness drives the loader's two decisions (keep FP8 / keep high precision).
    use hy4_engine::weights::{reverted, Bf16Family};
    assert!(classify("model.layers.1.self_attn.q_a_proj.weight").is_fp8());
    assert_eq!(
        classify("model.layers.0.self_attn.q_a_proj.weight").is_fp8(),
        !reverted(0, Bf16Family::QkvA),
        "layer 0's q_a is cast unless the revert table serves it at BF16"
    );
    assert!(!classify("model.layers.0.self_attn.indexer.weights_proj.weight").is_fp8());
    // Hy4's checkpoint: which roles carry a block scale and which are cast at load
    // (gate 2's decision table).
    // A checkpoint BF16 linear is cast unless the revert table serves it at BF16.
    let cast_unless = |layer, family| !reverted(layer, family);
    for (name, carries_scale, cast) in [
        ("model.layers.3.self_attn.q_a_proj.weight", false, cast_unless(3, Bf16Family::QkvA)),
        ("model.layers.3.self_attn.q_b_proj.weight", false, cast_unless(3, Bf16Family::QueryB)),
        ("model.layers.3.self_attn.kv_a_proj_with_mqa.weight", false, cast_unless(3, Bf16Family::QkvA)),
        ("model.layers.3.self_attn.kv_b_proj.weight", false, false),
        ("model.layers.0.self_attn.o_proj.weight", false, cast_unless(0, Bf16Family::OutGate)),
        ("model.layers.1.self_attn.o_proj.weight", true, false),
        ("model.layers.0.self_attn.linear_gate.weight", false, cast_unless(0, Bf16Family::OutGate)),
        ("model.layers.77.self_attn.linear_gate.weight", true, false),
        ("model.layers.0.mlp.down_proj.weight", false, cast_unless(0, Bf16Family::DenseMlp)),
        ("model.layers.0.self_attn.q_b_proj.weight", false, cast_unless(0, Bf16Family::QueryB)),
        ("model.layers.0.self_attn.indexer.wk.weight", false, cast_unless(0, Bf16Family::Indexer)),
        ("model.layers.5.mlp.shared_experts.up_proj.weight", false, cast_unless(5, Bf16Family::SharedExperts)),
        ("model.layers.5.self_attn.indexer.wq_b.weight", false, true),
        ("model.layers.5.mlp.experts.7.up_proj.weight", true, false),
        ("model.layers.5.self_attn.indexer.weights_proj.weight", false, false),
        ("model.layers.5.hc_attn_layer.hc_pre.hc_fn", false, false),
    ] {
        let role = classify(name);
        assert_eq!((role.carries_block_scale(), role.cast_at_load()), (carries_scale, cast), "{name}");
    }
    // Hy4's own tensors.
    use hy4_engine::weights::{IhcField, IhcPart};
    for (name, want) in [
        ("model.layers.4.self_attn.linear_gate.weight", TensorRole::Fp8Linear { layer: 4, proj: hy4_engine::weights::LinearProj::Gate }),
        ("model.layers.4.self_attn.learnable_sink_param", TensorRole::Fp32AttentionSink { layer: 4 }),
        ("model.layers.4.hc_attn_layer.hc_pre.hc_fn", TensorRole::Fp32Ihc { layer: 4, part: IhcPart::Attn, field: IhcField::Fn }),
        ("model.layers.4.hc_mlp_layer.hc_pre.hc_scale", TensorRole::Fp32Ihc { layer: 4, part: IhcPart::Mlp, field: IhcField::Scale }),
        ("model.hc_head.hc_head_base", TensorRole::Fp32IhcHead { field: IhcField::Base }),
    ] {
        assert_eq!(classify(name), want, "classify({name})");
    }
    for name in ["model.layers.4.hc_attn_layer.hc_pre.hc_bias", "model.layers.4.hc_other.hc_pre.hc_fn", "model.hc_head.hc_fn"] {
        assert!(matches!(classify(name), TensorRole::Unknown(_)), "{name}");
    }
    assert!(hy4_engine::weights::skipped_family("vit.blocks.0.attn.qkv.weight"));
    assert!(hy4_engine::weights::skipped_family("model.dfly_layers.1.mlp.down_proj.weight_scale"));
    assert!(!hy4_engine::weights::skipped_family("model.vit.x"));
    // Unknown names are represented, not guessed.
    assert!(matches!(
        classify("model.layers.0.self_attn.indexers_proj.weight"),
        TensorRole::Unknown(_)
    ));
    assert!(matches!(classify("model.layers.0.bogus"), TensorRole::Unknown(_)));
    // A bad layer index must not panic.
    assert!(matches!(
        classify("model.layers.abc.self_attn.q_a_proj.weight"),
        TensorRole::Unknown(_)
    ));
}

#[test]
fn scale_name_helpers_round_trip() {
    assert!(is_scale_name("a.weight_scale"));
    assert!(!is_scale_name("a.weight"));
    assert_eq!(
        hy4_engine::weights::scale_base_name("a.b.weight_scale"),
        Some("a.b.weight")
    );
    // 157 Hy4 tensors that are not block scales end in `_scale` too: the iHC
    // `hc_pre.hc_scale` of both sets on every layer and `model.hc_head.hc_head_scale`.
    for name in [
        "model.layers.0.hc_attn_layer.hc_pre.hc_scale",
        "model.layers.77.hc_mlp_layer.hc_pre.hc_scale",
        "model.hc_head.hc_head_scale",
    ] {
        assert!(!is_scale_name(name), "{name}");
        assert_eq!(hy4_engine::weights::scale_base_name(name), None, "{name}");
    }
    assert_eq!(
        format!("a.weight{}", hy4_engine::weights::SCALE_SUFFIX),
        "a.weight_scale"
    );
}

// ---------------------------------------------------------------------------
// plan: the contract gate
// ---------------------------------------------------------------------------

#[test]
fn plan_accepts_the_measured_shapes_and_checks_the_ceil_rule() {
    let mut fx = Fixture::new("plan-ok");
    fx.shard("s0.safetensors", &fp8_pair());
    // Two BF16 linears Hy4 casts to FP8 at load: kv_a (576 rows, a partial grid) and wk;
    // and kv_b, BF16 kept as BF16.
    fx.shard(
        "s1.safetensors",
        &[
            ("model.layers.1.self_attn.kv_a_proj_with_mqa.weight", "BF16", vec![576, 6144]),
            ("model.layers.1.self_attn.indexer.wk.weight", "BF16", vec![128, 6144]),
            ("model.layers.0.self_attn.kv_b_proj.weight", "BF16", vec![28672, 512]),
        ],
    );
    let plan = fx.plan(&PlanOptions::default()).expect("plan");
    assert_eq!(plan.counters.fp8_weights, 3, "o_proj plus the two cast weights");
    assert_eq!(plan.counters.scales, 3);
    assert_eq!(plan.counters.cast_weights, 2);
    assert_eq!(plan.counters.unquantized_weights, 1, "kv_b");
    let o = plan
        .entries
        .iter()
        .find(|e| e.name.ends_with("o_proj.weight"))
        .expect("o_proj entry");
    assert_eq!(o.shape_2d(), Some((576, 6144)));
    assert_eq!(o.scale.as_ref().unwrap().shape, vec![5, 48]);
    assert_eq!(o.role, TensorRole::Fp8Linear { layer: 1, proj: hy4_engine::weights::LinearProj::O });
    assert_eq!(o.resident_bytes(), 576 * 6144 + 5 * 48 * 4);
    assert!(o.cast_from.is_none());
    // A cast entry: the plan describes what the loader serves, the ceil grid included.
    let kv = plan
        .entries
        .iter()
        .find(|e| e.name.ends_with("kv_a_proj_with_mqa.weight"))
        .expect("kv_a entry");
    assert_eq!(kv.role, TensorRole::Fp8Linear { layer: 1, proj: hy4_engine::weights::LinearProj::KvA });
    assert_eq!(kv.dtype, Dtype::F8E4M3);
    assert_eq!(kv.bytes, 576 * 6144);
    let scale = kv.scale.as_ref().expect("a cast entry is served with a scale");
    assert_eq!((scale.dtype.clone(), scale.shape.clone(), scale.bytes), (Dtype::F32, vec![5, 48], 5 * 48 * 4));
    let from = kv.cast_from.as_ref().expect("cast_from");
    assert_eq!((from.dtype.clone(), from.bytes), (Dtype::BF16, 576 * 6144 * 2));
    let wk = plan.entries.iter().find(|e| e.name.ends_with("indexer.wk.weight")).expect("wk");
    assert_eq!(wk.scale.as_ref().unwrap().shape, vec![1, 48]);
    let kvb = plan.entries.iter().find(|e| e.name.ends_with("kv_b_proj.weight")).expect("kv_b");
    assert_eq!((kvb.dtype.clone(), kvb.scale.is_none(), kvb.cast_from.is_none()), (Dtype::BF16, true, true));
    assert_eq!(kvb.role.label(), "bf16.kv_b");
}

/// A checkpoint BF16 linear the revert table (`weights::BF16_REVERT`) names is planned at the
/// checkpoint's BF16: no cast, no scale, the high-precision count; any other is cast at load; an
/// FP8-declared projection the checkpoint ships in BF16 is refused.
#[test]
fn plan_serves_the_revert_tables_bf16_linears_without_a_cast() {
    let mut fx = Fixture::new("plan-layer0");
    fx.shard(
        "s0.safetensors",
        &[
            ("model.layers.0.self_attn.q_a_proj.weight", "BF16", vec![128, 512]),
            ("model.layers.0.mlp.down_proj.weight", "BF16", vec![256, 512]),
            ("model.layers.0.self_attn.indexer.wq_b.weight", "BF16", vec![256, 128]),
            ("model.layers.1.self_attn.q_a_proj.weight", "BF16", vec![128, 512]),
            ("model.layers.1.mlp.shared_experts.gate_proj.weight", "BF16", vec![256, 512]),
        ],
    );
    let plan = fx.plan(&PlanOptions::default()).expect("plan");
    use hy4_engine::weights::{reverted, Bf16Family};
    let tensors = [
        ("layers.0.self_attn.q_a_proj.weight", reverted(0, Bf16Family::QkvA), "bf16.linear", 128 * 512 * 2),
        ("layers.0.mlp.down_proj.weight", reverted(0, Bf16Family::DenseMlp), "bf16.linear", 256 * 512 * 2),
        ("layers.0.self_attn.indexer.wq_b.weight", reverted(0, Bf16Family::Indexer), "bf16.indexer", 256 * 128 * 2),
        ("layers.1.self_attn.q_a_proj.weight", reverted(1, Bf16Family::QkvA), "bf16.linear", 128 * 512 * 2),
        (
            "layers.1.mlp.shared_experts.gate_proj.weight",
            reverted(1, Bf16Family::SharedExperts),
            "bf16.shared_expert",
            256 * 512 * 2,
        ),
    ];
    let served = tensors.iter().filter(|t| t.1).count();
    assert!(served > 0 && served < tensors.len(), "the fixture runs both branches with the shipped table");
    assert_eq!(plan.counters.cast_weights, tensors.len() - served);
    assert_eq!(plan.counters.unquantized_weights, served);
    for (suffix, bf16, label, bytes) in tensors {
        let entry = plan.entries.iter().find(|e| e.name.ends_with(suffix)).expect(suffix);
        if bf16 {
            assert_eq!((entry.dtype.clone(), entry.bytes), (Dtype::BF16, bytes), "{suffix}");
            assert!(entry.scale.is_none() && entry.cast_from.is_none() && !entry.role.is_fp8(), "{suffix}");
            assert_eq!(entry.role.label(), label, "{suffix}");
        } else {
            assert_eq!((entry.dtype.clone(), entry.cast_from.is_some()), (Dtype::F8E4M3, true), "{suffix}");
        }
    }

    let mut fx = Fixture::new("plan-layer0-fp8");
    fx.shard(
        "s0.safetensors",
        &[
            ("model.layers.0.self_attn.o_proj.weight", "F8_E4M3", vec![256, 512]),
            ("model.layers.0.self_attn.o_proj.weight_scale", "F32", vec![2, 4]),
        ],
    );
    assert!(fx.plan(&PlanOptions::default()).is_err(), "layer 0's o_proj is the checkpoint's BF16");
}

#[test]
fn plan_skips_the_vision_and_dfly_families_only() {
    let mut fx = Fixture::new("plan-skip");
    fx.shard("s0.safetensors", &fp8_pair());
    fx.shard(
        "s1.safetensors",
        &[
            ("vit.blocks.0.attn.qkv.weight", "BF16", vec![8, 8]),
            ("model.dfly_layers.0.self_attn.o_proj.weight", "F8_E4M3", vec![128, 128]),
            ("model.dfly_layers.0.self_attn.o_proj.weight_scale", "F32", vec![1, 1]),
        ],
    );
    let plan = fx.plan(&PlanOptions::default()).expect("plan");
    assert_eq!(plan.counters.skipped, 3, "the vision tensor, the DFly weight and its scale");
    assert_eq!(plan.entries.len(), 1, "only o_proj is planned");
    for near_miss in ["model.vit.blocks.0.weight", "visual.blocks.0.weight", "model.dfly_layersX.0.weight"] {
        let mut fx = Fixture::new("plan-near-miss");
        fx.shard("s0.safetensors", &[(near_miss, "BF16", vec![4])]);
        let err = fx.plan(&PlanOptions::default()).unwrap_err();
        assert!(err.to_string().contains("registry rule"), "{near_miss}: {err}");
    }
}

#[test]
fn plan_rejects_floor_division_scale_shape() {
    // The tempting `out / 128` = 4 rows for a 576-row weight. This is the loader
    // spec's hard counterexample; a loader that accepts it misaligns every block.
    let mut fx = Fixture::new("plan-floor");
    fx.shard(
        "s0.safetensors",
        &[
            ("model.layers.1.self_attn.o_proj.weight", "F8_E4M3", vec![576, 6144]),
            ("model.layers.1.self_attn.o_proj.weight_scale", "F32", vec![4, 48]),
        ],
    );
    let err = fx.plan(&PlanOptions::default()).unwrap_err();
    assert!(err.to_string().contains("contract"), "{err}");
}

#[test]
fn plan_rejects_a_quantized_weight_without_its_scale() {
    let mut fx = Fixture::new("plan-noscale");
    fx.shard(
        "s0.safetensors",
        &[("model.layers.1.self_attn.linear_gate.weight", "F8_E4M3", vec![16384, 6144])],
    );
    let err = fx.plan(&PlanOptions::default()).unwrap_err();
    assert!(err.to_string().contains("has no"), "{err}");
    // A BF16 linear cast at load carries no block scale in the checkpoint.
    let mut fx = Fixture::new("plan-cast-scale");
    fx.shard(
        "s0.safetensors",
        &[
            ("model.layers.1.self_attn.q_a_proj.weight", "BF16", vec![2048, 6144]),
            ("model.layers.1.self_attn.q_a_proj.weight_scale", "F32", vec![16, 48]),
        ],
    );
    let err = fx.plan(&PlanOptions::default()).unwrap_err();
    assert!(err.to_string().contains("carries a block scale"), "{err}");
}

#[test]
fn plan_rejects_a_high_precision_tensor_that_carries_a_scale() {
    let mut fx = Fixture::new("plan-extra-scale");
    fx.shard(
        "s0.safetensors",
        &[
            (
                "model.layers.0.self_attn.indexer.weights_proj.weight",
                "BF16",
                vec![32, 6144],
            ),
            (
                "model.layers.0.self_attn.indexer.weights_proj.weight_scale",
                "F32",
                vec![1, 48],
            ),
        ],
    );
    let err = fx.plan(&PlanOptions::default()).unwrap_err();
    assert!(err.to_string().contains("carries a block scale"), "{err}");
}

#[test]
fn plan_rejects_an_orphan_scale_tensor() {
    let mut fx = Fixture::new("plan-orphan");
    fx.shard(
        "s0.safetensors",
        &[(
            "model.layers.0.self_attn.o_proj.weight_scale",
            "F32",
            vec![48, 128],
        )],
    );
    let err = fx.plan(&PlanOptions::default()).unwrap_err();
    assert!(err.to_string().contains("no matching weight"), "{err}");
}

#[test]
fn plan_rejects_unknown_names_and_wrong_dtypes() {
    let mut fx = Fixture::new("plan-unknown");
    fx.shard("s0.safetensors", &[("model.layers.0.mystery.weight", "BF16", vec![4])]);
    let err = fx.plan(&PlanOptions::default()).unwrap_err();
    assert!(err.to_string().contains("registry rule"), "{err}");
    let plan = fx
        .plan(&PlanOptions {
            allow_unknown: true,
            ..Default::default()
        })
        .expect("unknown allowed");
    assert_eq!(plan.counters.unknown, 1);
    assert!(plan.entries.is_empty(), "an allowed unknown name is counted, not planned");

    // A role declared in another dtype than Hy4's checkpoint stores it is refused by name
    // at classification time, in both directions: q_a is BF16 in Hy4 (cast at load), layer
    // 1's o_proj is FP8.
    for (name, declared, want) in [
        ("model.layers.0.self_attn.q_a_proj.weight", "F8_E4M3", "BF16"),
        ("model.layers.1.self_attn.o_proj.weight", "BF16", "F8_E4M3"),
    ] {
        let mut fx = Fixture::new("plan-dtype");
        fx.shard("s0.safetensors", &[(name, declared, vec![256, 256])]);
        let err = fx.plan(&PlanOptions::default()).unwrap_err();
        let text = err.to_string();
        assert!(
            text.contains(name) && text.contains(&format!("stores as {want}")) && text.contains("refusing to reinterpret"),
            "{name} declared {declared} must be refused by name at classification time: {text}"
        );
    }
}

#[test]
fn plan_rejects_byte_length_that_contradicts_dtype_and_shape() {
    // Build a shard by hand whose data_offsets lie about the size.
    let fixture = Fixture::new("plan-bytes");
    let dir = fixture.dir.clone();
    let header = r#"{"model.layers.0.self_attn.q_a_proj.weight":{"dtype":"BF16","shape":[4],"data_offsets":[0,4]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&[0u8; 4]);
    std::fs::write(dir.join("s0.safetensors"), bytes).unwrap();
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        br#"{"weight_map":{"model.layers.0.self_attn.q_a_proj.weight":"s0.safetensors"}}"#,
    )
    .unwrap();
    let index = load_index(&dir.join("model.safetensors.index.json")).unwrap();
    let store = merge_shards(&dir, &index, true).unwrap();
    let err = build_plan(&index, &store, &PlanOptions::default()).unwrap_err();
    assert!(err.to_string().contains("declares"), "{err}");
}

#[test]
fn plan_filters_by_layer_and_expert_rank() {
    let mut fx = Fixture::new("plan-filter");
    fx.shard("s0.safetensors", &fp8_pair());
    fx.shard(
        "s1.safetensors",
        &[
            (
                "model.layers.3.mlp.experts.0.gate_proj.weight",
                "F8_E4M3",
                vec![2048, 6144],
            ),
            (
                "model.layers.3.mlp.experts.0.gate_proj.weight_scale",
                "F32",
                vec![16, 48],
            ),
            (
                "model.layers.3.mlp.experts.1.gate_proj.weight",
                "F8_E4M3",
                vec![2048, 6144],
            ),
            (
                "model.layers.3.mlp.experts.1.gate_proj.weight_scale",
                "F32",
                vec![16, 48],
            ),
        ],
    );
    let plan = fx
        .plan(&PlanOptions {
            filter: PlanFilter {
                layers: Some((3, 3)),
                ..Default::default()
            },
            ..Default::default()
        })
        .expect("layer filter");
    assert_eq!(plan.entries.len(), 2, "only layer 3 survives");
    let plan = fx
        .plan(&PlanOptions {
            filter: PlanFilter {
                ep_rank: Some(1),
                ep_world: Some(2),
                ..Default::default()
            },
            ..Default::default()
        })
        .expect("ep filter");
    assert!(plan
        .entries
        .iter()
        .filter(|e| matches!(e.role, TensorRole::Fp8Expert { .. }))
        .all(|e| matches!(e.role, TensorRole::Fp8Expert { expert: 1, .. })));
}

#[test]
fn a_partial_checkpoint_plans_only_what_is_on_disk() {
    let mut fx = Fixture::new("plan-partial");
    // One shard holds the complete o_proj pair plus a linear_gate weight whose scale the
    // index places in a shard that has not been downloaded yet.
    let mut entries = fp8_pair();
    entries.push(("model.layers.1.self_attn.linear_gate.weight", "F8_E4M3", vec![16384, 6144]));
    fx.shard("s0.safetensors", &entries);
    fx.weight_map.insert(
        "model.layers.1.self_attn.linear_gate.weight_scale".into(),
        "s1.safetensors".into(),
    );
    let plan = fx.plan(&PlanOptions::default()).expect("partial plan");
    assert!(!plan.is_complete());
    assert_eq!(plan.counters.fp8_weights, 1, "only the complete o_proj pair");
    assert_eq!(plan.counters.pending_entries, 1);

    let err = fx
        .plan(&PlanOptions {
            require_all_shards: true,
            ..Default::default()
        })
        .unwrap_err();
    assert!(err.to_string().contains("absent"), "{err}");
}

// ---------------------------------------------------------------------------
// SHA manifest
// ---------------------------------------------------------------------------

#[test]
fn sha_manifest_parsing_accepts_sha256sum_layout_and_rejects_junk() {
    let digest = "a".repeat(64);
    let text = format!("{digest}  model-00001-of-00141.safetensors\n");
    let entries = parse_sha_manifest(&text).expect("parse");
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].path, "model-00001-of-00141.safetensors");
    assert_eq!(entries[0].sha256, digest);

    assert!(parse_sha_manifest("").is_err(), "empty manifest");
    assert!(
        parse_sha_manifest("nonsense\n").is_err(),
        "no double-space separator"
    );
    assert!(
        parse_sha_manifest(&format!("{}  f\n", "z".repeat(64))).is_err(),
        "non-hex digest"
    );
    assert!(
        parse_sha_manifest(&format!("{}  f\n", "a".repeat(63))).is_err(),
        "short digest"
    );
}

// ---------------------------------------------------------------------------
// real checkpoint (environment-gated; prints SKIP when unavailable)
// ---------------------------------------------------------------------------

fn real_dir() -> Option<PathBuf> {
    match std::env::var("IG_HY4_WEIGHTS_DIR") {
        Ok(dir) if Path::new(&dir).join("model.safetensors.index.json").is_file() => {
            Some(PathBuf::from(dir))
        }
        _ => None,
    }
}

#[test]
fn real_checkpoint_counts_match_the_measured_inventory() {
    let Some(dir) = real_dir() else {
        println!("SKIP real_checkpoint_counts_match_the_measured_inventory: IG_HY4_WEIGHTS_DIR unset");
        return;
    };
    let index = load_index(&dir.join("model.safetensors.index.json")).expect("index");
    assert_eq!(index.weight_map.len(), EXPECTED_INDEX_ENTRIES);
    let skipped = index.weight_map.keys().filter(|n| skipped_family(n)).count();
    assert_eq!(skipped, EXPECTED_SKIPPED_ENTRIES, "649 vit.* + 130 model.dfly_layers.*");
    let text: Vec<&String> = index.weight_map.keys().filter(|n| !skipped_family(n)).collect();
    assert_eq!(text.len(), EXPECTED_TOTAL_TENSORS);
    let weights = text.iter().filter(|n| !is_scale_name(n)).count();
    assert_eq!(weights, EXPECTED_WEIGHTS);
    assert_eq!(text.len() - weights, EXPECTED_CHECKPOINT_SCALES);
    let without_scale = text
        .iter()
        .filter(|n| !is_scale_name(n))
        .filter(|n| !index.weight_map.contains_key(&format!("{n}_scale")))
        .count();
    assert_eq!(without_scale, EXPECTED_WEIGHTS - EXPECTED_CHECKPOINT_SCALES);
    assert_eq!(index.total_size, 786_294_748_086);

    // Structural plan over whatever shards are present (headers only).
    let store = merge_shards(&dir, &index, false).expect("merge present shards");
    verify_index_count(&index, &store).expect("index/shard coverage");
    let plan = build_plan(&index, &store, &PlanOptions::default()).expect("plan");
    println!(
        "real plan: shards_read={} missing={} entries={} fp8={} scales={} high_precision={} pending={}",
        store.read_shards.len(),
        store.missing_shards.len(),
        plan.entries.len(),
        plan.counters.fp8_weights,
        plan.counters.scales,
        plan.counters.unquantized_weights,
        plan.counters.pending_entries
    );
    assert!(plan.counters.fp8_weights > 0);
    // Every planned FP8 entry carries a scale (the checkpoint's or the cast's): the invariant
    // the device upload relies on.
    for entry in &plan.entries {
        if entry.role.is_fp8() {
            assert!(entry.scale.is_some(), "{} planned without a scale", entry.name);
            assert_eq!(entry.cast_from.is_some(), entry.role.cast_at_load(), "{}", entry.name);
        } else {
            assert!(entry.scale.is_none(), "{} planned with a scale", entry.name);
        }
    }
    if plan.is_complete() {
        assert_eq!(plan.counters.unknown, 0);
        assert_eq!(plan.counters.skipped, EXPECTED_SKIPPED_ENTRIES);
        assert_eq!(plan.counters.cast_weights, EXPECTED_CAST_WEIGHTS);
        assert_eq!(plan.counters.fp8_weights, EXPECTED_QUANTIZED_WEIGHTS);
        assert_eq!(plan.counters.unquantized_weights, EXPECTED_UNQUANTIZED_WEIGHTS);
        hy4_engine::resident::check_by_label(&plan.counters).expect("by-label table");
    }
}
