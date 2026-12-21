//! Contract tests for the weight loader: safetensors parsing, the GLM-5.3
//! key registry, the load plan and the `modules_to_not_convert` cross-check.
//!
//! Most tests build a synthetic checkpoint on disk (headers plus zero-filled data
//! of exactly the declared length), which is enough because the loader's job is
//! to agree with the *header claims*. One test is gated on a real checkpoint being
//! available through `IG_MIMO26F_WEIGHTS_DIR` (and its config through
//! `IG_MIMO26F_CONFIG`); it prints a loud SKIP line when unset rather than passing
//! vacuously.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use mimo26f_engine::weights::{
    build_plan, classify, cross_check_not_convert, is_scale_name, load_index, merge_shards,
    parse_index, parse_sha_manifest, plan::PlanFilter, verify_index_count, Dtype,
    ExpertProj, IndexerProj, LoadPlan, MtpKind, NormKind, PlanOptions, TensorRole,
    EXPECTED_QUANTIZED_WEIGHTS, EXPECTED_TOTAL_TENSORS, EXPECTED_UNQUANTIZED_WEIGHTS,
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
            "mimo26f-w2-{tag}-{}-{nanos}",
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

    fn plan(&self, options: &PlanOptions) -> mimo26f_engine::Result<LoadPlan> {
        let index = load_index(&self.finish())?;
        let store = merge_shards(&self.dir, &index, options.require_all_shards)?;
        verify_index_count(&index, &store)?;
        build_plan(&index, &store, options)
    }
}

/// A consistent FP8 pair: `[576, 6144]` weight with the *ceil* scale `[5, 48]`.
fn kv_a_pair() -> Vec<(&'static str, &'static str, Vec<u64>)> {
    vec![
        (
            "model.layers.0.self_attn.kv_a_proj_with_mqa.weight",
            "F8_E4M3",
            vec![576, 6144],
        ),
        (
            "model.layers.0.self_attn.kv_a_proj_with_mqa.weight_scale_inv",
            "F32",
            vec![5, 48],
        ),
    ]
}

// ---------------------------------------------------------------------------
// safetensors parsing (ported behaviour, still asserted here)
// ---------------------------------------------------------------------------

#[test]
fn header_offsets_and_data_start() {
    let shard = synth_shard(&[("a.weight", "F32", vec![2, 3])]);
    let parsed = mimo26f_engine::weights::parse_shard_header(&shard).expect("parse");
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
    assert!(mimo26f_engine::weights::parse_shard_header(&[1, 2, 3]).is_err());
    // length field runs past the buffer
    let mut bytes = 1_000_000u64.to_le_bytes().to_vec();
    bytes.extend_from_slice(b"{}");
    let err = mimo26f_engine::weights::parse_shard_header(&bytes).unwrap_err();
    assert!(err.to_string().contains("runs past"), "{err}");
    // zero length
    let err = mimo26f_engine::weights::parse_shard_header(&0u64.to_le_bytes()).unwrap_err();
    assert!(err.to_string().contains("zero"), "{err}");
    // not an object
    let mut json = b"[]".to_vec();
    let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
    bytes.append(&mut json);
    assert!(mimo26f_engine::weights::parse_shard_header(&bytes).is_err());
}

#[test]
fn skips_metadata_and_keeps_unknown_dtypes_verbatim() {
    let mut json = br#"{"__metadata__":{"format":"pt"},"x":{"dtype":"F64","shape":[1],"data_offsets":[0,8]}}"#.to_vec();
    let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
    bytes.append(&mut json);
    let parsed = mimo26f_engine::weights::parse_shard_header(&bytes).expect("parse");
    assert_eq!(parsed.tensors.len(), 1);
    assert_eq!(parsed.tensors["x"].dtype, Dtype::Other("F64".into()));
    assert_eq!(parsed.tensors["x"].dtype.element_size(), None);
}

#[test]
fn index_parsing_reads_weight_map_and_total_size() {
    let index = parse_index(
        br#"{"metadata":{"total_size":755617140416},"weight_map":{"a":"s1.safetensors","b":"s2.safetensors","c":"s1.safetensors"}}"#,
    )
    .expect("parse index");
    assert_eq!(index.total_size, 755_617_140_416);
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
                proj: mimo26f_engine::weights::LinearProj::QA,
            },
        ),
        (
            "model.layers.7.self_attn.kv_a_proj_with_mqa.weight",
            TensorRole::Fp8Linear {
                layer: 7,
                proj: mimo26f_engine::weights::LinearProj::KvA,
            },
        ),
        (
            "model.layers.2.mlp.down_proj.weight",
            TensorRole::Fp8Linear {
                layer: 2,
                proj: mimo26f_engine::weights::LinearProj::DenseMlpDown,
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
            TensorRole::Fp8SharedExpert {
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
    assert!(classify("model.layers.0.self_attn.q_a_proj.weight").is_fp8());
    assert!(!classify("model.layers.0.self_attn.indexer.weights_proj.weight").is_fp8());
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
    assert!(is_scale_name("a.weight_scale_inv"));
    assert!(!is_scale_name("a.weight"));
    assert_eq!(
        mimo26f_engine::weights::scale_base_name("a.b.weight_scale_inv"),
        Some("a.b.weight")
    );
}

// ---------------------------------------------------------------------------
// plan: the contract gate
// ---------------------------------------------------------------------------

#[test]
fn plan_accepts_the_measured_shapes_and_checks_the_ceil_rule() {
    let mut fx = Fixture::new("plan-ok");
    fx.shard("s0.safetensors", &kv_a_pair());
    fx.shard(
        "s1.safetensors",
        &[
            (
                "model.layers.0.self_attn.indexer.wk.weight",
                "F8_E4M3",
                vec![128, 6144],
            ),
            (
                "model.layers.0.self_attn.indexer.wk.weight_scale_inv",
                "F32",
                vec![1, 48],
            ),
        ],
    );
    let plan = fx.plan(&PlanOptions::default()).expect("plan");
    assert_eq!(plan.counters.fp8_weights, 2);
    assert_eq!(plan.counters.scales, 2);
    assert_eq!(plan.counters.unquantized_weights, 0);
    let kv = plan
        .entries
        .iter()
        .find(|e| e.name.ends_with("kv_a_proj_with_mqa.weight"))
        .expect("kv_a entry");
    assert_eq!(kv.shape_2d(), Some((576, 6144)));
    assert_eq!(kv.scale.as_ref().unwrap().shape, vec![5, 48]);
    assert_eq!(kv.role, TensorRole::Fp8Linear { layer: 0, proj: mimo26f_engine::weights::LinearProj::KvA });
    assert_eq!(kv.resident_bytes(), 576 * 6144 + 5 * 48 * 4);
}

#[test]
fn plan_rejects_floor_division_scale_shape() {
    // The tempting `out / 128` = 4 rows for a 576-row weight. This is the loader
    // spec's hard counterexample; a loader that accepts it misaligns every block.
    let mut fx = Fixture::new("plan-floor");
    fx.shard(
        "s0.safetensors",
        &[
            (
                "model.layers.0.self_attn.kv_a_proj_with_mqa.weight",
                "F8_E4M3",
                vec![576, 6144],
            ),
            (
                "model.layers.0.self_attn.kv_a_proj_with_mqa.weight_scale_inv",
                "F32",
                vec![4, 48],
            ),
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
        &[(
            "model.layers.0.self_attn.q_a_proj.weight",
            "F8_E4M3",
            vec![2048, 6144],
        )],
    );
    let err = fx.plan(&PlanOptions::default()).unwrap_err();
    assert!(err.to_string().contains("has no"), "{err}");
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
                "model.layers.0.self_attn.indexer.weights_proj.weight_scale_inv",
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
            "model.layers.0.self_attn.o_proj.weight_scale_inv",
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

    // An FP8 role whose weight is declared BF16 must not be silently kept. Since the
    // dtype contract landed (the e5 layer-4 NaN-gate blocker) this is refused by the
    // role/dtype check *before* the block-scale pair is even examined, so the message
    // names the tensor, the role and the declared dtype instead of only "not F8_E4M3".
    let mut fx = Fixture::new("plan-dtype");
    fx.shard(
        "s0.safetensors",
        &[
            ("model.layers.0.self_attn.q_a_proj.weight", "BF16", vec![2048, 6144]),
            (
                "model.layers.0.self_attn.q_a_proj.weight_scale_inv",
                "F32",
                vec![16, 48],
            ),
        ],
    );
    let err = fx.plan(&PlanOptions::default()).unwrap_err();
    let text = err.to_string();
    assert!(
        text.contains("model.layers.0.self_attn.q_a_proj.weight")
            && text.contains("F8_E4M3")
            && (text.contains("refusing to reinterpret") || text.contains("not F8_E4M3")),
        "an FP8 role declared BF16 must be refused by name at classification time: {text}"
    );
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
    fx.shard("s0.safetensors", &kv_a_pair());
    fx.shard(
        "s1.safetensors",
        &[
            (
                "model.layers.3.mlp.experts.0.gate_proj.weight",
                "F8_E4M3",
                vec![2048, 6144],
            ),
            (
                "model.layers.3.mlp.experts.0.gate_proj.weight_scale_inv",
                "F32",
                vec![16, 48],
            ),
            (
                "model.layers.3.mlp.experts.1.gate_proj.weight",
                "F8_E4M3",
                vec![2048, 6144],
            ),
            (
                "model.layers.3.mlp.experts.1.gate_proj.weight_scale_inv",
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
    // One shard holds the complete kv_a pair plus a q_a weight whose scale the
    // index places in a shard that has not been downloaded yet.
    let mut entries = kv_a_pair();
    entries.push((
        "model.layers.0.self_attn.q_a_proj.weight",
        "F8_E4M3",
        vec![2048, 6144],
    ));
    fx.shard("s0.safetensors", &entries);
    fx.weight_map.insert(
        "model.layers.0.self_attn.q_a_proj.weight_scale_inv".into(),
        "s1.safetensors".into(),
    );
    let plan = fx.plan(&PlanOptions::default()).expect("partial plan");
    assert!(!plan.is_complete());
    assert_eq!(plan.counters.fp8_weights, 1, "only the complete kv_a pair");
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
// modules_to_not_convert cross-check
// ---------------------------------------------------------------------------

#[test]
fn not_convert_report_reproduces_the_measured_gap() {
    // One layer with the two entry shapes that matter: a real unquantized
    // `indexer.weights_proj` (missing from the table) and a `mlp.gate` (covered).
    let mut fx = Fixture::new("nc-gap");
    fx.shard(
        "s0.safetensors",
        &[
            (
                "model.layers.0.self_attn.indexer.weights_proj.weight",
                "BF16",
                vec![32, 6144],
            ),
            ("model.layers.0.mlp.gate.weight", "BF16", vec![256, 6144]),
            (
                "model.layers.0.mlp.gate.e_score_correction_bias",
                "F32",
                vec![256],
            ),
        ],
    );
    let config = serde_json::json!({
        "quantization_config": {
            "modules_to_not_convert": [
                // module path prefix: covers weight *and* bias
                "model.layers.0.mlp.gate",
                // full tensor name, as the official config writes these two
                "model.layers.0.mlp.gate.e_score_correction_bias",
                "model.layers.0.self_attn.indexers_proj",
            ]
        }
    });
    let dir = fx.finish();
    let index = load_index(&dir).unwrap();
    let store = merge_shards(&fx.dir, &index, true).unwrap();
    let report = cross_check_not_convert(&serde_json::to_vec(&config).unwrap(), &store).unwrap();
    assert_eq!(report.total_unquantized, 3);
    // Two tensors are covered (gate weight + gate bias). The third entry -- the
    // full name of the bias -- adds no coverage here; what it proves is that the
    // full-name form is *recognised*, which the dead-prefix count below shows: had
    // it matched nothing it would be dead as well.
    assert_eq!(report.covered, 2);
    assert_eq!(report.uncovered.len(), 1);
    assert!(report.uncovered[0].ends_with("indexer.weights_proj.weight"));
    assert_eq!(report.dead_prefixes.len(), 1, "only indexers_proj is dead");
    assert!(report.dead_prefixes[0].ends_with("indexers_proj"));
    // With a single-layer fixture the *count* cannot match the measured 22, so the
    // gap predicate is false here -- the negative direction. The positive
    // direction is the real-checkpoint test below.
    assert!(!report.matches_measured_gap());
}

#[test]
fn not_convert_prefix_matches_on_module_boundaries_only() {
    // `mlp.gate` must not cover `mlp.gate_proj` (the dense MLP projection).
    let mut fx = Fixture::new("nc-boundary");
    fx.shard(
        "s0.safetensors",
        &[("model.layers.1.mlp.gate_proj.weight", "F8_E4M3", vec![2048, 6144])],
    );
    fx.shard(
        "s1.safetensors",
        &[(
            "model.layers.1.mlp.gate_proj.weight_scale_inv",
            "F32",
            vec![16, 48],
        )],
    );
    let config = serde_json::json!({
        "quantization_config": {"modules_to_not_convert": ["model.layers.1.mlp.gate"]}
    });
    let dir = fx.finish();
    let index = load_index(&dir).unwrap();
    let store = merge_shards(&fx.dir, &index, true).unwrap();
    let report = cross_check_not_convert(&serde_json::to_vec(&config).unwrap(), &store).unwrap();
    assert_eq!(report.total_unquantized, 0, "gate_proj is quantized");
    // ... and because `mlp.gate` must not match `mlp.gate_proj`, the prefix is
    // dead in this fixture. That is the boundary behaviour under test: a
    // substring matcher would have covered gate_proj and reported zero dead
    // prefixes instead.
    assert_eq!(report.dead_prefixes, vec!["model.layers.1.mlp.gate".to_string()]);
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
    match std::env::var("IG_MIMO26F_WEIGHTS_DIR") {
        Ok(dir) if Path::new(&dir).join("model.safetensors.index.json").is_file() => {
            Some(PathBuf::from(dir))
        }
        _ => None,
    }
}

#[test]
fn real_checkpoint_counts_match_the_measured_inventory() {
    let Some(dir) = real_dir() else {
        println!("SKIP real_checkpoint_counts_match_the_measured_inventory: IG_MIMO26F_WEIGHTS_DIR unset");
        return;
    };
    let index = load_index(&dir.join("model.safetensors.index.json")).expect("index");
    let weights = index
        .weight_map
        .keys()
        .filter(|n| !is_scale_name(n))
        .count();
    let scales = index.weight_map.len() - weights;
    assert_eq!(index.weight_map.len(), EXPECTED_TOTAL_TENSORS);
    assert_eq!(weights, EXPECTED_WEIGHTS);
    assert_eq!(scales, EXPECTED_QUANTIZED_WEIGHTS);
    let unquantized = index
        .weight_map
        .keys()
        .filter(|n| !is_scale_name(n))
        .filter(|n| !index.weight_map.contains_key(&format!("{n}_scale_inv")))
        .count();
    assert_eq!(unquantized, EXPECTED_UNQUANTIZED_WEIGHTS);
    assert_eq!(index.total_size, 755_617_140_416);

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
    // Every planned FP8 entry carries a scale: the invariant the device upload relies on.
    for entry in &plan.entries {
        if entry.role.is_fp8() {
            assert!(entry.scale.is_some(), "{} planned without a scale", entry.name);
        } else {
            assert!(entry.scale.is_none(), "{} planned with a scale", entry.name);
        }
    }
}

#[test]
fn real_config_cross_check_reproduces_the_22_dead_and_22_uncovered() {
    let (Some(dir), Ok(config)) = (
        real_dir(),
        std::env::var("IG_MIMO26F_CONFIG").map(std::fs::read),
    ) else {
        println!("SKIP real_config_cross_check...: IG_MIMO26F_CONFIG unset");
        return;
    };
    let config = config.expect("read config");
    let index = load_index(&dir.join("model.safetensors.index.json")).expect("index");
    // The 22/22 gap is decidable from index.json + config.json alone (both the
    // names and the scale presence are in the index), so this check does not wait
    // for the 755 GB download.
    let names: std::collections::BTreeSet<String> = index.weight_map.keys().cloned().collect();
    let report =
        mimo26f_engine::weights::cross_check_not_convert_names(&names, &config).expect("cross check");
    println!(
        "not_convert: unquantized={} covered={} uncovered={} dead={}",
        report.total_unquantized,
        report.covered,
        report.uncovered.len(),
        report.dead_prefixes.len()
    );
    assert!(
        report.matches_measured_gap(),
        "the config's dead/missing entries must reproduce the measured 22/22 gap"
    );
}
