//! Broker-only complete dense layer arithmetic over the qualified attention fixture.
use super::*;
use crate::forward_device::r4_dense3_device_qualification::Probe;
use crate::Model;
use std::path::{Path, PathBuf};

pub(in crate::forward_device) fn reference_dump(
    stream: &Stream,
    tag: &str,
    buffer: &DeviceBuf,
    suffix: &str,
) -> Result<()> {
    let Some(root) = std::env::var_os("IG_MIMO26F_R4_ATTENTION_REFERENCE_OUTPUT") else {
        return Ok(());
    };
    let root = PathBuf::from(root);
    if !root.is_absolute()
        || !root.is_dir()
        || std::env::var_os("IG_MIMO26F_RUN_ID").is_none()
        || !tag.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-')
        || !matches!(suffix, "f32" | "u32" | "u8")
        || buffer.bytes() == 0
        || buffer.bytes() > 3 * 65536
    {
        return Err(Error::new(
            "prefill attention observation requires a bounded broker output",
        ));
    }
    finish_measurement(stream);
    std::fs::write(root.join(format!("{tag}.{suffix}")), read(buffer))
        .map_err(|e| Error::new(e.to_string()))
}

fn attention_reference(matrix: &FirstAttention<'_>, root: &Path, name: &str) -> Vec<u8> {
    match name {
        "cos-heads" | "sin-heads" => {
            let source = if name == "cos-heads" {
                matrix.kv.qkv.forward.rope.cos()
            } else {
                matrix.kv.qkv.forward.rope.sin()
            };
            let raw = read(source);
            (0..3)
                .flat_map(|position| {
                    (0..64)
                        .flat_map(|_| raw[position * 256..(position + 1) * 256].to_vec())
                        .collect::<Vec<_>>()
                })
                .collect()
        }
        "keys-causal-scratch" => std::fs::read(root.join("position-2-keys.f32")).unwrap(),
        "values-causal-scratch" => std::fs::read(root.join("position-2-values.f32")).unwrap(),
        "attention" => reference(root, "attention"),
        "output-projection" => reference(root, "output-projection"),
        "all-selected-indices" => std::fs::read(root.join("position-2-indices.u32")).unwrap(),
        "valid-lengths" => [1u32, 2, 3]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect(),
        _ => panic!("unknown attention role"),
    }
}

fn finish_measurement(stream: &Stream) {
    if sync_kernel_writes(stream, "full KV measurement drain").is_err() {
        eprintln!("KV measurement completion unknown; aborting with all resources live");
        std::process::abort();
    }
}

fn cache_rows(forward: &EagerForwardDevice, root: &Path, prefix: &str) -> [Vec<u8>; 2] {
    let stream = Stream::new_nonblocking().unwrap();
    let mut rows: Vec<_> = (0..3)
        .map(|_| {
            (
                DeviceBuf::alloc(1024).unwrap(),
                DeviceBuf::alloc(16).unwrap(),
                DeviceBuf::alloc(128).unwrap(),
            )
        })
        .collect();
    let mut accepted = true;
    for (position, (pass, scale, rot)) in rows.iter_mut().enumerate() {
        if forward
            .owned_device_kv()
            .unwrap()
            .read_mla(&stream, 0, 0, position as u32, pass, scale, rot)
            .is_err()
        {
            accepted = false;
            break;
        }
    }
    finish_measurement(&stream);
    assert!(accepted, "original ownership-gated cache read failed");
    let mut combined = [Vec::new(), Vec::new()];
    for (position, (pass, _, rot)) in rows.iter().enumerate() {
        for (index, role, buffer) in [(0, "payload", pass), (1, "rot", rot)] {
            let raw = read(buffer);
            std::fs::write(
                root.join(format!("{prefix}position-{position}-{role}.u16")),
                &raw,
            )
            .unwrap();
            combined[index].extend(raw);
        }
    }
    combined
}

fn past_references(forward: &EagerForwardDevice, root: &Path) {
    let stream = Stream::new_nonblocking().unwrap();
    let staged = forward.cached_mla_rows_f32(&stream, 0, &[0, 1, 2]).unwrap();
    assert_eq!(staged.len(), 3);
    for (position, (latent, rot)) in staged.iter().enumerate() {
        let mut expanded = DeviceBuf::alloc(28672 * 4).unwrap();
        let result = forward.fp8_linear_device(
            &stream,
            0,
            "self_attn.kv_b_proj.weight",
            latent,
            1,
            28672,
            512,
            &mut expanded,
        );
        finish_measurement(&stream);
        result.unwrap();
        for (role, buffer) in [
            ("latent", &**latent),
            ("rot", &**rot),
            ("expanded", &expanded),
        ] {
            std::fs::write(
                root.join(format!("past-position-{position}-{role}.f32")),
                read(buffer),
            )
            .unwrap();
        }
        if position < 2 {
            for query in position + 1..3 {
                assert_eq!(
                    read(&expanded),
                    std::fs::read(
                        root.join(format!("query-{query}-expanded-visible-{position}.f32"))
                    )
                    .unwrap()
                );
            }
        }
    }
}

fn poison_cache(forward: &mut EagerForwardDevice, input: &BatchInput, root: &Path) -> [Vec<u8>; 2] {
    let stream = Stream::new_nonblocking().unwrap();
    let mut params = DeviceBuf::alloc(48).unwrap();
    let mut pass = DeviceBuf::alloc(1024).unwrap();
    let mut rot = DeviceBuf::alloc(128).unwrap();
    let scale = DeviceBuf::alloc(16).unwrap();
    let pass_raw: Vec<u8> = (0..512).flat_map(|_| 0x3f00u16.to_le_bytes()).collect();
    let rot_raw: Vec<u8> = (0..64).flat_map(|_| 0x3f80u16.to_le_bytes()).collect();
    let params_raw = input.params_bytes();
    if params.write(0, &params_raw).is_err()
        || pass.write(0, &pass_raw).is_err()
        || rot.write(0, &rot_raw).is_err()
    {
        eprintln!("KV sentinel upload failed; aborting with sources live");
        std::process::abort();
    }
    let arena = forward.kv.as_mut().unwrap();
    let KvBacking::Plain(device) = &mut arena.dev else {
        panic!("plain BF16 required")
    };
    assert_eq!(device.geometry().scale_bytes, 0);
    let mut accepted = true;
    for position in 0..3 {
        let view = DeviceBuf::from_dev_ptr(params.ptr_at(position * 16).cast_mut(), 16);
        if device
            .write_mla_params(&stream, &view, 0, &pass, &scale, &rot)
            .is_err()
        {
            accepted = false;
            break;
        }
    }
    finish_measurement(&stream);
    assert!(accepted, "cache sentinel write failed");
    let observed = cache_rows(forward, root, "poison-cache-");
    assert_eq!(observed[0], pass_raw.repeat(3));
    assert_eq!(observed[1], rot_raw.repeat(3));
    observed
}

fn tail_reference(root: &Path, name: &str, input: &BatchInput) -> Vec<u8> {
    let read_all = |prefix: &str, role: &str, suffix: &str| -> Vec<u8> {
        (0..3)
            .flat_map(|p| {
                std::fs::read(root.join(format!("{prefix}position-{p}-{role}.{suffix}"))).unwrap()
            })
            .collect()
    };
    let rotated = || read_all("", "kva-rotated", "f32");
    match name {
        "rot-current-f32" => rotated()
            .chunks_exact(576 * 4)
            .flat_map(|row| row[512 * 4..].to_vec())
            .collect(),
        "payload-bf16" => read_all("cache-", "payload", "u16"),
        "rot-bf16" => read_all("cache-", "rot", "u16"),
        "latent-past-f32" => read_all("past-", "latent", "f32"),
        "rot-past-f32" => read_all("past-", "rot", "f32"),
        "expanded-past-f32" => read_all("past-", "expanded", "f32"),
        "expanded-current-f32" => (0..3)
            .flat_map(|p| {
                std::fs::read(root.join(format!("query-{p}-expanded-visible-{p}.f32"))).unwrap()
            })
            .collect(),
        "immutable-params" => input.params_bytes().to_vec(),
        _ => panic!("unknown KV tail role"),
    }
}

struct Checkpoint<'a>(&'a Model);
impl HostBytes for Checkpoint<'_> {
    fn bytes_for(&self, name: &str, len: usize) -> Result<Vec<u8>> {
        let raw = self.0.read_entry(name)?;
        if raw.len() != len {
            return Err(Error::new("QKV checkpoint extent mismatch"));
        }
        Ok(raw)
    }
    fn bytes_at(&self, name: &str, offset: u64, len: usize) -> Result<Vec<u8>> {
        self.0.read_entry_range(name, offset, len as u64)
    }
}
fn read(buffer: &DeviceBuf) -> Vec<u8> {
    let mut raw = vec![0; buffer.bytes()];
    buffer.read(0, &mut raw).unwrap();
    raw
}
fn reference(root: &Path, name: &str) -> Vec<u8> {
    (0..3)
        .flat_map(|position| {
            std::fs::read(root.join(format!("position-{position}-{name}.f32"))).unwrap()
        })
        .collect()
}

#[test]
fn r4_real_three_row_indexer_cache_device_qualification() {
    if mimo26f_kernels::is_stub_build()
        || std::env::var("IG_MIMO26F_R4_INDEXER_CACHE_QUALIFY").as_deref() != Ok("1")
    {
        return;
    }
    let job = std::env::var("IG_MIMO26F_RUN_ID").expect("IG_MIMO26F_RUN_ID: the qualification run id");
    assert!(!job.is_empty());
    assert_eq!(
        std::env::var("CUDA_VISIBLE_DEVICES").unwrap(),
        "0,1,2,3,4,5,6,7"
    );
    let rank: i32 = std::env::var("IG_MIMO26F_R4_QUALIFY_RANK")
        .unwrap()
        .parse()
        .unwrap();
    assert!((0..8).contains(&rank));
    let root = PathBuf::from(std::env::var_os("IG_MIMO26F_R4_QUALIFY_OUTPUT").unwrap());
    assert!(root.is_absolute());
    std::fs::create_dir_all(&root).unwrap();
    mimo26f_kernels::set_device(rank).unwrap();
    let model = Model::try_load(&std::env::var("IG_MIMO26F_CHECKPOINT").expect("IG_MIMO26F_CHECKPOINT: the GLM-5.3 checkpoint directory")).unwrap();
    assert_eq!(model.config().num_hidden_layers, 78);
    assert!(model.plan().is_complete());
    let mut selected = model.plan().clone();
    selected
        .entries
        .retain(|entry| matches!(entry.role.layer(), None | Some(0)));
    assert!(selected
        .entries
        .iter()
        .all(|entry| !entry.role.is_streamed()));
    let selected_names: Vec<_> = selected
        .entries
        .iter()
        .map(|entry| entry.name.clone())
        .collect();
    let plan = ResidencyPlan::build(&selected).unwrap();
    let shapes = ShapeIndex::from_load_plan(&selected).unwrap();
    let model_cfg = model.config().forward_config().unwrap();
    let mut cfg = ForwardDeviceConfig::for_plan(&plan);
    cfg.layers = 1;
    cfg.mtp_head = false;
    cfg.prompt_ids = vec![3, 5, 7];
    cfg.eps = model_cfg.rms_norm_eps;
    cfg.index_topk = model.config().index_topk;
    cfg.top_k = model_cfg.top_k;
    cfg.norm_topk_prob = model_cfg.norm_topk_prob;
    cfg.routed_scaling = model_cfg.routed_scaling;
    let mut forward = EagerForwardDevice::new(plan, shapes, cfg).unwrap();
    forward
        .set_all_selected_order(indexer::AllSelectedOrder::Ascending)
        .unwrap();
    forward
        .install_kv_arena(
            &KvConfig {
                layers: 1,
                full_layers: vec![0],
                block_tokens: 128,
                max_tokens: 128,
                dtype: KvDtype::Bf16,
            },
            0,
        )
        .unwrap();
    let mut source = Checkpoint(&model);
    forward.cold_start(&mut source).unwrap();
    assert!(forward.configure_r4_dense().unwrap());
    let probe = Probe::new();
    {
        let _range = probe.range("R4_INDEXER_CACHE_COLD_PREPARE".to_owned());
        assert!(forward.configure_r4_dense3().unwrap());
    }
    forward.capture_layer_rows(true);
    let mut cases = Vec::new();
    let mut first: Option<std::collections::BTreeMap<String, Vec<u8>>> = None;
    for (variant, tokens) in [
        ("A", [3u32, 5, 7]),
        ("B", [3, 5, 9]),
        ("A-after", [3, 5, 7]),
    ] {
        let old = root.join(format!("reference-{variant}"));
        std::fs::create_dir(&old).unwrap();
        std::env::set_var("IG_MIMO26F_R4_KV_REFERENCE_OUTPUT", &old);
        std::env::set_var("IG_MIMO26F_R4_ATTENTION_REFERENCE_OUTPUT", &old);
        std::env::set_var("IG_MIMO26F_R4_QKV_REFERENCE_OUTPUT", &old);
        for (position, token) in tokens.into_iter().enumerate() {
            forward
                .stage_prompt_position(token, position as u32)
                .unwrap();
            let report = forward.run(&mut source, None).unwrap();
            assert_eq!(report.layers.len(), 1);
            let captured = forward.take_captured_rows();
            assert_eq!(captured.len(), 1);
            assert_eq!(captured[0].0, 0);
            assert_eq!(captured[0].1.len(), 6144);
            let raw: Vec<u8> = captured[0]
                .1
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            std::fs::write(
                old.join(format!("position-{position}-final-hidden.f32")),
                raw,
            )
            .unwrap();
        }
        std::env::remove_var("IG_MIMO26F_R4_KV_REFERENCE_OUTPUT");
        std::env::remove_var("IG_MIMO26F_R4_ATTENTION_REFERENCE_OUTPUT");
        std::env::remove_var("IG_MIMO26F_R4_QKV_REFERENCE_OUTPUT");
        let reference_cache = cache_rows(&forward, &old, "cache-");
        past_references(&forward, &old);
        for (row, raw) in indexer_cache_rows(&forward).iter().enumerate() {
            assert_eq!(
                *raw,
                std::fs::read(old.join(format!("position-{row}-indexer-encoded.u8"))).unwrap()
            );
        }
        for (name, table) in [("cos", forward.rope.cos()), ("sin", forward.rope.sin())] {
            let prefix = view(table, 0, 3 * 64 * 4).unwrap();
            std::fs::write(old.join(format!("rope-{name}.f32")), read(&prefix)).unwrap();
        }

        let folder = root.join(format!("matrix-{variant}"));
        std::fs::create_dir(&folder).unwrap();
        let mut ledger = crate::r3_request::RequestLedger::default();
        ledger.begin().unwrap();
        let input =
            BatchInput::prepare(&ledger, forward.forward_id, 0, 0, tokens, 154880, 128).unwrap();
        let expected_input = input.clone();
        let poisoned = poison_cache(&mut forward, &input, &folder);
        for i in 0..2 {
            assert_ne!(poisoned[i], reference_cache[i]);
        }
        let legacy_forward_id = forward.forward_id;
        let legacy_carry = forward
            .index_carry
            .as_ref()
            .map(|(layer, buffer)| (*layer, read(buffer)));
        let legacy_stamp = forward
            .index_carry_stamp
            .as_ref()
            .map(|stamp| (stamp.forward_id, stamp.owner_rank));
        let legacy_position = forward.kv.as_ref().unwrap().position;
        let legacy_params = read(&forward.kv.as_ref().unwrap().params);
        let sparse_plan = SparsePlan::from_full_layers(
            u16::try_from(model.config().num_hidden_layers).unwrap(),
            &model.config().full_layers(),
        )
        .unwrap();
        let mut matrix = FirstIndexerCache::new(&mut forward, input, sparse_plan).unwrap();
        matrix.before_rope_snapshot = Some((
            CopyPlan::new(1536, 1536, 0, 0, 1536, 1536, 1536, 1).unwrap(),
            alloc(1536).unwrap(),
        ));
        poison_indexer(&mut matrix, &folder);
        matrix.dense.qualification_snapshot = Some((
            CopyPlan::new(73728, 73728, 0, 0, 73728, 73728, 73728, 1).unwrap(),
            alloc(73728).unwrap(),
        ));
        matrix.dense.attention.snapshots = Some(crate::forward_device::r4_prefill_qkv::r4_prefill_kv::attention::qualification::Snapshots::new().unwrap());
        let begin = unsafe { (probe.begin)(matrix.stream().as_raw(), 1) };
        assert_eq!(begin, 0);
        let refusal = {
            let _range = probe.range(format!("R4_INDEXER_CACHE_REFUSED:{variant}"));
            matrix.enqueue()
        };
        let mut graph = std::ptr::null_mut();
        let end = unsafe { (probe.end)(matrix.stream().as_raw(), &mut graph) };
        let mut nodes = 0usize;
        let node_status = if end == 0 && !graph.is_null() {
            unsafe { (probe.nodes)(graph, std::ptr::null_mut(), &mut nodes) }
        } else {
            0
        };
        let destroy = if graph.is_null() {
            0
        } else {
            unsafe { (probe.destroy)(graph) }
        };
        let inactive = matches!(matrix.stream().is_capturing(), Ok(false));
        if end != 0 || node_status != 0 || destroy != 0 || !inactive {
            eprintln!("QKV capture cleanup failed: end={end} nodes_status={node_status} destroy={destroy} inactive={inactive}");
            std::process::abort();
        }
        assert_eq!(nodes, 0);
        assert!(refusal
            .unwrap_err()
            .to_string()
            .contains("explicit eager caller stream"));
        let marker = Event::new_disable_timing().unwrap();
        assert_eq!(
            unsafe { (probe.delay)(matrix.stream().as_raw(), 750000000) },
            0
        );
        marker.record(matrix.stream()).unwrap();
        let pending_before_enqueue = !marker.query().unwrap();
        let enqueue_started = std::time::Instant::now();
        {
            let _range = probe.range(format!("R4_INDEXER_CACHE_HOT:{variant}"));
            matrix.enqueue().unwrap();
        }
        let enqueue_ns = enqueue_started.elapsed().as_nanos();
        let pending_before_finish = !marker.query().unwrap();
        matrix.finish().unwrap();
        let complete_after_finish = marker.query().unwrap();
        // Persist accepted work only after the unchanged complete owner drain.
        // The original pending assertion still fails below; no retry or warmup.
        let mut captured = std::collections::BTreeMap::new();
        for (name, buffer) in matrix.dense.attention.kv.qkv.buffers() {
            let raw = read(buffer);
            let suffix = if name == "embedding-bf16" {
                "u16"
            } else {
                "f32"
            };
            std::fs::write(folder.join(format!("{name}.{suffix}")), &raw).unwrap();
            captured.insert(name, raw);
        }
        std::fs::write(
            folder.join("cold-observation.json"),
            serde_json::to_vec_pretty(
                &serde_json::json!({"job_id":job,"rank":rank,"variant":variant,
                "pending_before_enqueue":pending_before_enqueue,
                "pending_before_finish":pending_before_finish,
                "complete_after_finish":complete_after_finish,"enqueue_ns":enqueue_ns,
                "all_nine_outputs_saved_after_drain":true,"gate_relaxed":false,
                "warmup_added":false,"delay_cycles":750000000u64}),
            )
            .unwrap(),
        )
        .unwrap();
        assert!(complete_after_finish);
        single_row_k_probe(&matrix, &folder, &old, &probe, variant);
        let mut observed = std::collections::BTreeMap::new();
        let mut rows = Vec::new();
        for (name, _) in matrix.dense.attention.kv.qkv.buffers() {
            let raw = captured.remove(name).unwrap();
            let expected = if name == "embedding-bf16" {
                tokens
                    .into_iter()
                    .flat_map(|token| {
                        model
                            .read_entry_range(
                                "model.embed_tokens.weight",
                                token as u64 * 6144 * 2,
                                6144 * 2,
                            )
                            .unwrap()
                    })
                    .collect()
            } else if name == "kva-prefix" {
                let kva = reference(&old, "kva");
                (0..3)
                    .flat_map(|row| kva[row * 576 * 4..(row * 576 + 512) * 4].to_vec())
                    .collect()
            } else if name == "hidden" {
                reference(&old, "final-hidden")
            } else if name == "q" {
                reference(&old, "q-rotated")
            } else if name == "kva" {
                reference(&old, "kva-rotated")
            } else {
                reference(&old, name)
            };
            assert_eq!(
                raw, expected,
                "real original M1 reference mismatch: {variant} {name}"
            );
            let suffix = if name == "embedding-bf16" {
                "u16"
            } else {
                "f32"
            };
            let file = format!("{name}.{suffix}");
            std::fs::write(folder.join(&file), &raw).unwrap();
            if let Some(first) = &first {
                if variant == "A-after" {
                    assert_eq!(raw, first[name]);
                } else {
                    let prefix = raw.len() / 3 * 2;
                    assert_eq!(&raw[..prefix], &first[name][..prefix]);
                    assert_ne!(&raw[prefix..], &first[name][prefix..]);
                }
            }
            rows.push(serde_json::json!({"role":name,"file":file,"bytes":raw.len(),"original_m1_byte_exact":true}));
            observed.insert(name.to_owned(), raw);
        }
        for (name, buffer) in matrix.dense.attention.kv.buffers() {
            let raw = read(buffer);
            assert_eq!(
                raw,
                tail_reference(&old, name, &expected_input),
                "KV tail mismatch: {variant} {name}"
            );
            let suffix = if matches!(name, "payload-bf16" | "rot-bf16") {
                "u16"
            } else if name == "immutable-params" {
                "u8"
            } else {
                "f32"
            };
            let file = format!("{name}.{suffix}");
            std::fs::write(folder.join(&file), &raw).unwrap();
            if let Some(first) = &first {
                if variant == "A-after" || name == "immutable-params" {
                    assert_eq!(raw, first[name]);
                } else {
                    let boundary = raw.len() / 3 * 2;
                    assert_eq!(&raw[..boundary], &first[name][..boundary]);
                    assert_ne!(&raw[boundary..], &first[name][boundary..]);
                }
            }
            rows.push(serde_json::json!({"role":name,"file":file,"bytes":raw.len(),"original_m1_byte_exact":true}));
            observed.insert(name.to_owned(), raw);
        }
        for (name, buffer) in matrix.dense.attention.buffers() {
            let raw = read(buffer);
            assert_eq!(
                raw,
                attention_reference(&matrix.dense.attention, &old, name),
                "Attention role mismatch: {variant} {name}"
            );
            let fixed = matches!(
                name,
                "cos-heads" | "sin-heads" | "all-selected-indices" | "valid-lengths"
            );
            let suffix = if matches!(name, "all-selected-indices" | "valid-lengths") {
                "u32"
            } else {
                "f32"
            };
            let file = format!("{name}.{suffix}");
            std::fs::write(folder.join(&file), &raw).unwrap();
            if let Some(first) = &first {
                if variant == "A-after" || fixed {
                    assert_eq!(raw, first[name]);
                } else {
                    let boundary = raw.len() / 3 * 2;
                    assert_eq!(&raw[..boundary], &first[name][..boundary]);
                    assert_ne!(&raw[boundary..], &first[name][boundary..]);
                }
            }
            rows.push(serde_json::json!({"role":name,"file":file,"bytes":raw.len(),"original_m1_byte_exact":true}));
            observed.insert(name.to_owned(), raw);
        }
        for (name, buffer) in matrix.dense.attention.snapshots.as_ref().unwrap().buffers() {
            let raw = read(buffer);
            let parts: Vec<_> = name.split('-').collect();
            let query: usize = parts[1].parse().unwrap();
            let expected =
                std::fs::read(old.join(format!("position-{query}-{}.f32", parts[2]))).unwrap();
            assert_eq!(
                raw, expected,
                "Actual causal snapshot differs: {variant} {name}"
            );
            let file = format!("{name}.f32");
            std::fs::write(folder.join(&file), &raw).unwrap();
            if let Some(first) = &first {
                if variant == "A-after" || query < 2 {
                    assert_eq!(raw, first[&name]);
                } else {
                    let boundary = 2 * ATTN_ROW_BYTES;
                    assert_eq!(&raw[..boundary], &first[&name][..boundary]);
                    assert_ne!(&raw[boundary..], &first[&name][boundary..]);
                }
            }
            rows.push(serde_json::json!({"role":name,"file":file,"bytes":raw.len(),"original_m1_byte_exact":true}));
            observed.insert(name, raw);
        }
        for (name, buffer) in matrix.dense.buffers().into_iter().chain([(
            "dense-input-residual",
            &matrix.dense.qualification_snapshot.as_ref().unwrap().1,
        )]) {
            let raw = read(buffer);
            let expected = reference(
                &old,
                if name == "dense-input-residual" {
                    "hidden-after-attention"
                } else {
                    name
                },
            );
            assert_eq!(
                raw, expected,
                "Dense arithmetic role differs: {variant} {name}"
            );
            let file = format!("{name}.f32");
            std::fs::write(folder.join(&file), &raw).unwrap();
            if let Some(first) = &first {
                if variant == "A-after" {
                    assert_eq!(raw, first[name]);
                } else {
                    let boundary = raw.len() / 3 * 2;
                    assert_eq!(&raw[..boundary], &first[name][..boundary]);
                    assert_ne!(&raw[boundary..], &first[name][boundary..]);
                }
            }
            rows.push(serde_json::json!({"role":name,"file":file,"bytes":raw.len(),"original_m1_byte_exact":true}));
            observed.insert(name.to_owned(), raw);
        }
        for (name, buffer, suffix, reference_role) in [
            ("indexer-k", &matrix.keys, "f32", "indexer-k-after-rope"),
            (
                "indexer-k-pre-rope",
                &matrix.before_rope_snapshot.as_ref().unwrap().1,
                "f32",
                "indexer-k-before-rope",
            ),
            ("indexer-encoded", &matrix.rows, "u8", "indexer-encoded"),
        ] {
            let raw = read(buffer);
            let expected: Vec<u8> = (0..3)
                .flat_map(|p| {
                    std::fs::read(old.join(format!("position-{p}-{reference_role}.{suffix}")))
                        .unwrap()
                })
                .collect();
            assert_eq!(
                raw, expected,
                "Indexer matrix role differs: {variant} {name}"
            );
            let file = format!("{name}.{suffix}");
            std::fs::write(folder.join(&file), &raw).unwrap();
            if let Some(first) = &first {
                if variant == "A-after" {
                    assert_eq!(raw, first[name]);
                } else {
                    let boundary = raw.len() / 3 * 2;
                    assert_eq!(&raw[..boundary], &first[name][..boundary]);
                    assert_ne!(&raw[boundary..], &first[name][boundary..]);
                }
            }
            rows.push(serde_json::json!({"role":name,"file":file,"bytes":raw.len(),"original_m1_byte_exact":true}));
            observed.insert(name.to_owned(), raw);
        }
        let actual_indexer = indexer_cache_rows(matrix.dense.attention.kv.qkv.forward);
        for (row, raw) in actual_indexer.iter().enumerate() {
            assert_eq!(
                *raw,
                std::fs::read(old.join(format!("position-{row}-indexer-encoded.u8"))).unwrap()
            );
            std::fs::write(folder.join(format!("indexer-cache-position-{row}.u8")), raw).unwrap();
        }
        for row in 0..3 {
            let (from, buffer) = matrix.carry(expected_input.frame(row).unwrap()).unwrap();
            assert_eq!(from, 0);
            assert_eq!(buffer.bytes(), (row + 1) * 4);
            let raw = read(buffer);
            let expected: Vec<u8> = (0..=row as u32).flat_map(u32::to_le_bytes).collect();
            assert_eq!(raw, expected);
            let name = format!("indexer-carry-row-{row}");
            let file = format!("{name}.u32");
            std::fs::write(folder.join(&file), &raw).unwrap();
            rows.push(serde_json::json!({"role":name,"file":file,"bytes":raw.len(),"original_m1_byte_exact":true}));
            observed.insert(name, raw);
        }
        carry_identity_negatives(&matrix, &expected_input);
        assert_eq!(
            matrix.dense.attention.kv.qkv.forward.forward_id,
            legacy_forward_id
        );
        assert_eq!(
            matrix
                .dense
                .attention
                .kv
                .qkv
                .forward
                .index_carry
                .as_ref()
                .map(|(layer, buffer)| (*layer, read(buffer))),
            legacy_carry
        );
        assert_eq!(
            matrix
                .dense
                .attention
                .kv
                .qkv
                .forward
                .index_carry_stamp
                .as_ref()
                .map(|stamp| (stamp.forward_id, stamp.owner_rank)),
            legacy_stamp
        );

        let actual_cache = cache_rows(matrix.dense.attention.kv.qkv.forward, &folder, "cache-");
        assert_eq!(
            actual_cache, reference_cache,
            "KV write did not restore the actual poisoned cache"
        );
        assert_eq!(
            matrix
                .dense
                .attention
                .kv
                .qkv
                .forward
                .kv
                .as_ref()
                .unwrap()
                .position,
            legacy_position
        );
        assert_eq!(
            read(
                &matrix
                    .dense
                    .attention
                    .kv
                    .qkv
                    .forward
                    .kv
                    .as_ref()
                    .unwrap()
                    .params
            ),
            legacy_params
        );
        if first.is_none() {
            first = Some(observed);
        }
        {
            let _range = probe.range(format!("R4_INDEXER_CACHE_REPEAT:{variant}"));
            assert!(matrix.enqueue().is_err());
        }
        assert!(
            pending_before_enqueue,
            "QKV predecessor must be pending before enqueue"
        );
        assert!(
            pending_before_finish,
            "QKV predecessor must remain pending before the explicit owner drain"
        );
        drop(matrix);
        cases.push(serde_json::json!({"variant":variant,"tokens":tokens,"matrix_dir":folder.file_name().unwrap().to_str().unwrap(),"reference_dir":old.file_name().unwrap().to_str().unwrap(),"outputs":rows,
            "legacy_forward_id":legacy_forward_id,"row_frames":frame_metadata(&expected_input),"legacy_forward_unchanged":true,"legacy_carry_unchanged":true,"legacy_stamp_unchanged":true,"carry_identity_negatives":21,"capture_begin":begin,"capture_end":end,"capture_nodes_status":node_status,"capture_destroy":destroy,"capture_nodes":nodes,"capture_inactive":inactive,"capture_refused":true,"repeat_refused":true,"predecessor_pending_before_finish":pending_before_finish,"predecessor_complete_after_finish":true}));
    }
    let witness = forward.r4_dense3_line().unwrap().unwrap();
    assert!(
        witness.contains("calls=27 ")
            && witness.contains("pack_launches=27 gemm_launches=27 total_launches=54")
    );
    let m1_witness = forward.r4_dense_line().unwrap().unwrap();
    assert!(m1_witness.contains("calls=90 "));
    let lane = forward.w8a8_lane.get();
    assert_eq!(lane.arm(), w8a8::ArmState::Unrecorded);
    let report = serde_json::json!({"job_id":job,"rank":rank,"cases":cases,"witness":witness,"m1_witness":m1_witness,"lane_witness":lane.line(w8a8::switches().unwrap()),
        "component_device_bytes":TOTAL_ATTENTION_DATA_BYTES+589824+3146752+2572,"owned_indexer_constant_bytes":3146752,"activation_device_bytes":TOTAL_ATTENTION_DATA_BYTES+589824+2572,"diagnostic_snapshot_bytes":861696,"single_row_k_probe_bytes":1536,"actual_k_only_calls":cases.len()*4,"carry_identity_negatives":cases.len()*3*7,"selected_original_weights":selected_names,"executed_reference_layers":[0],"matrix_rows":3,
        "scope":"real three-row layer-zero K cache, published frame carries consumed by attention, complete dense arithmetic; no global batch commit, MoE or model output","quality":"UNJUDGED","performance_eligible":false});
    std::fs::write(
        root.join("report.json"),
        serde_json::to_vec_pretty(&report).unwrap(),
    )
    .unwrap();
    println!("R4_REAL_MATRIX_INDEXER_CACHE {}", report);
}

fn indexer_cache_rows(forward: &EagerForwardDevice) -> Vec<Vec<u8>> {
    let stream = Stream::new_nonblocking().unwrap();
    let mut buffers: Vec<_> = (0..3).map(|_| alloc(260).unwrap()).collect();
    let mut accepted = true;
    for (position, row) in buffers.iter_mut().enumerate() {
        if forward
            .owned_device_kv()
            .unwrap()
            .read_indexer_k(&stream, 0, 0, position as u32, row)
            .is_err()
        {
            accepted = false;
            break;
        }
    }
    finish_measurement(&stream);
    assert!(accepted, "Original indexer cache read failed");
    buffers.iter().map(read).collect()
}

fn poison_indexer(matrix: &mut FirstIndexerCache<'_>, root: &Path) {
    let mut bytes: Vec<u8> = (0..128).flat_map(|_| 0x3fc0u16.to_le_bytes()).collect();
    bytes.extend(1.0f32.to_le_bytes());
    let mut source = alloc(260).unwrap();
    if source.write(0, &bytes).is_err() {
        eprintln!("Indexer poison upload completion unknown; aborting with all buffers live");
        std::process::abort();
    }
    let stream = Stream::new_nonblocking().unwrap();
    let mut accepted = true;
    let kv = &mut matrix.dense.attention.kv;
    let arena = kv.qkv.forward.kv.as_mut().unwrap();
    let KvBacking::Plain(device) = &mut arena.dev else {
        panic!("Plain cache required");
    };
    for row in 0..3 {
        let params = view(&kv.params, row * 16, 16).unwrap();
        if device
            .write_indexer_k_params(&stream, &params, matrix.full_index, &source)
            .is_err()
        {
            accepted = false;
            break;
        }
    }
    finish_measurement(&stream);
    assert!(accepted, "Actual indexer poison write failed");
    let observed = indexer_cache_rows(matrix.dense.attention.kv.qkv.forward);
    for (row, raw) in observed.into_iter().enumerate() {
        assert_eq!(raw, bytes, "Actual indexer poison was not written");
        std::fs::write(root.join(format!("indexer-poison-position-{row}.u8")), raw).unwrap();
    }
}

fn single_row_k_probe(
    matrix: &FirstIndexerCache<'_>,
    root: &Path,
    reference_root: &Path,
    probe: &Probe,
    variant: &str,
) {
    let stream = matrix.stream();
    let mut outputs: Vec<_> = (0..3).map(|_| alloc(512).unwrap()).collect();
    let mut accepted = true;
    {
        let _range = probe.range(format!("R4_INDEXER_CACHE_K1:{variant}"));
        for (row, out) in outputs.iter_mut().enumerate() {
            let hidden = view(&matrix.dense.attention.kv.qkv.h1, row * 6144 * 4, 6144 * 4).unwrap();
            if indexer::indexer_prepare_k_device(
                stream,
                &hidden,
                &matrix.weights.wk,
                &matrix.weights.norm,
                &matrix.weights.bias,
                out,
                1,
                H,
            )
            .is_err()
            {
                accepted = false;
                break;
            }
        }
    }
    finish_measurement(stream);
    assert!(accepted, "Single-row K-only probe failed");
    for (row, out) in outputs.iter().enumerate() {
        let raw = read(out);
        assert_eq!(
            raw,
            std::fs::read(reference_root.join(format!("position-{row}-indexer-k-before-rope.f32")))
                .unwrap()
        );
        std::fs::write(
            root.join(format!("single-indexer-k-position-{row}.f32")),
            raw,
        )
        .unwrap();
    }
}

fn carry_identity_negatives(matrix: &FirstIndexerCache<'_>, input: &BatchInput) {
    for row in 0..3 {
        let frame = input.frame(row).unwrap();
        let mut cases = [frame; 7];
        cases[0].forward_id += 1;
        cases[1].generation += 1;
        cases[2].owner = 1;
        cases[3].request = 1;
        cases[4].position += 1;
        cases[5].local_row = 3;
        cases[6].local_row = ((row + 1) % 3) as u8;
        for bad in cases {
            assert!(
                matrix.carry(bad).is_err(),
                "Accepted a foreign row carry identity"
            );
        }
    }
}

fn frame_metadata(input: &BatchInput) -> Vec<serde_json::Value> {
    (0..3).map(|row| { let frame=input.frame(row).unwrap();serde_json::json!({"forward_id":frame.forward_id,"generation":frame.generation,"owner":frame.owner,"request":frame.request,"local_row":frame.local_row,"position":frame.position}) }).collect()
}
