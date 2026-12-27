//! Real-pool main/DSA/SDK composition; sampled complete frames go to original SDK reference.
use super::qualification::{absorbed, identity, leaf, pattern, read, upload};
use super::*;
use crate::config::Hy4fConfig;
use crate::r5_native_mla::packed::Decoder;
use crate::r5_native_mla::projection::{self, PathKind};
use crate::serving_batch::{BatchLimits, CollectiveMode, RequestPhase, SequenceInput};
use crate::serving_dsa::{self, qualification::Fixture};
use hy4f_kernels::host::set_device;
use serde_json::{json, Value};
const TOKENS: u32 = 8192;

/// Execute all 78 native DSA/main/SDK layers over three real two-request steps.
///
/// # Safety
/// The process exclusively owns its leased device throughout this call.
pub unsafe fn run(
    directory: &Path,
    sdk: &Path,
    rope_directory: &Path,
    checkpoint: &Path,
    rank: u8,
    out: &Path,
) -> Result<Value> {
    unsafe { run_profile(directory, sdk, rope_directory, checkpoint, rank, out, None) }
}
/// # Safety
/// This process owns its exclusive leased rank and all actual GPU owners for the call.
#[allow(clippy::too_many_arguments)]
pub unsafe fn run_fp8_weighted(
    directory: &Path,
    sdk: &Path,
    rope_directory: &Path,
    checkpoint: &Path,
    rank: u8,
    out: &Path,
    fp8_directory: &Path,
    projection_directory: &Path,
) -> Result<Value> {
    unsafe {
        run_profile(
            directory,
            sdk,
            rope_directory,
            checkpoint,
            rank,
            out,
            Some((fp8_directory, projection_directory)),
        )
    }
}
unsafe fn run_profile(
    directory: &Path,
    sdk: &Path,
    rope_directory: &Path,
    checkpoint: &Path,
    rank: u8,
    out: &Path,
    weighted: Option<(&Path, &Path)>,
) -> Result<Value> {
    let element = if weighted.is_some() { 1 } else { 2 };
    set_device(i32::from(rank)).map_err(error)?;
    std::fs::create_dir_all(out).map_err(error)?;
    type Lock = unsafe extern "C" fn() -> i32;
    let lock = unsafe {
        std::mem::transmute::<Raw, Lock>(Module::process_symbol(b"r5_refuse_compiler_processes\0")?)
    };
    if unsafe { lock() } != 0 {
        return Err(error("unable to enforce no compiler processes"));
    }
    let cfg = Hy4fConfig::from_json(&std::fs::read(checkpoint).map_err(error)?)?;
    let limits = BatchLimits::from_config(&cfg, 16, 1024)?;
    let mut fixture = Fixture::new(rank)?;
    let stream = Arc::new(Mutex::new(Stream::new_nonblocking().map_err(error)?));
    let mut dsa = unsafe {
        serving_dsa::Runtime::open(
            serving_dsa::Assets {
                qk: leaf(
                    directory,
                    "libpacked_dsa.so",
                    "41363f3f16a98d63dfbf79d5962063f5b04b6fed67fe1f60a9d50b63ed9c15d2",
                )?,
                score: leaf(
                    directory,
                    "libmqa_score.so",
                    "34b99721c5b7f1aed820e534f6944b94e66980b6fb67aeff3370d76d8a4c30f5",
                )?,
                exact: leaf(
                    directory,
                    "libdsa_exact.so",
                    "79a40fe1e8318e3b16a822ae694f2bbf8a59b8d66081ff8dbcaa173a3d3f4d3d",
                )?,
                paged: None,
            },
            rope_directory,
            checkpoint,
            stream.clone(),
            rank,
            TOKENS,
            8 << 20,
        )?
    };
    let rope = dsa.full_rope();
    let id = identity(
        directory,
        "libmain_mla.so",
        "81d6c6e2b8d7480a2b4ce9afa70cd3ed56659583ff94e4e636dd11e65ee4f446",
    )?;
    let mut main = unsafe {
        match weighted {
            Some((fp8, _)) => Runtime::open_fp8(
                directory,
                id.bytes,
                id.fnv1a64,
                stream.clone(),
                Rc::clone(&rope),
                rank,
                TOKENS,
                1024,
                1 << 30,
                fp8,
            )?,
            None => Runtime::open(
                directory,
                id.bytes,
                id.fnv1a64,
                stream.clone(),
                Rc::clone(&rope),
                rank,
                TOKENS,
                1024,
                1 << 30,
            )?,
        }
    };
    let mut decoder = unsafe {
        if weighted.is_some() {
            Decoder::open_fp8(sdk, stream.clone(), i32::from(rank), 1024, 0.0625)?
        } else {
            Decoder::open(sdk, stream.clone(), i32::from(rank), 1024, 0.0625)?
        }
    };
    let mut bank = match weighted {
        Some((_, directory)) => Some(unsafe {
            projection::qualification::checkpoint_bank(
                directory,
                checkpoint
                    .parent()
                    .ok_or_else(|| error("checkpoint config has no parent"))?,
                stream.clone(),
                rank,
                out,
            )?
        }),
        None => None,
    };
    let guard = stream.lock().map_err(error)?;
    // The checkpoint's attention sinks, as the serving runtime hands them over (P3 S1).
    decoder.set_sinks(
        &guard,
        &crate::attention_sinks::load(
            checkpoint.parent().ok_or_else(|| error("checkpoint config has no parent"))?,
        )?,
    )?;
    type Memset = unsafe extern "C" fn(Raw, i32, usize, Raw) -> i32;
    let memset = unsafe {
        std::mem::transmute::<Raw, Memset>(Module::process_symbol(b"cudaMemsetAsync\0")?)
    };
    for layer in &main.layers {
        let code = unsafe {
            memset(
                layer.cache.ptr().cast_mut().cast(),
                0xa5,
                layer.cache.bytes(),
                guard.as_raw(),
            )
        };
        if code != 0 {
            main.drain(&guard);
            return Err(error(format!("qualification cache initialization {code}")));
        }
    }
    main.drain(&guard);
    let stage = DeviceBuf::alloc_pinned(1024 * 64 * 512 * 2).map_err(error)?;
    let mut q = alloc(1024 * 64 * 256 * 2)?;
    let mut kv = alloc(1024 * 576 * 2)?;
    let mut latent = alloc(1024 * 512 * 2)?;
    let mut absorb = alloc(1024 * 64 * 512 * 2)?;
    let mut iq = alloc(1024 * 32 * 128 * 2)?;
    let mut ik = alloc(1024 * 160 * 2)?;
    let mut gamma = alloc(128 * 4)?;
    let mut beta = alloc(128 * 4)?;
    let gamma_bytes: Vec<_> = (0..128)
        .flat_map(|i| (1.0_f32 + (i % 7) as f32 / 64.0).to_le_bytes())
        .collect();
    let beta_bytes: Vec<_> = (0..128)
        .flat_map(|i| ((i % 9) as f32 / 128.0).to_le_bytes())
        .collect();
    upload(&guard, &stage, &mut gamma, &gamma_bytes)?;
    upload(&guard, &stage, &mut beta, &beta_bytes)?;
    let mut frames = Vec::new();
    let mut calls = 0;
    let mut full = 0;
    let mut shared = 0;
    let mut query_rows = 0;
    let mut negatives = 0;
    let foreign = Stream::new_nonblocking().map_err(error)?;
    for (step_index, counts) in [[64, 56], [64, 72], [1, 1]].into_iter().enumerate() {
        let ids: [Vec<u32>; 2] = std::array::from_fn(|s| vec![3; counts[s]]);
        let phase = if counts == [1, 1] {
            RequestPhase::Decode
        } else {
            RequestPhase::Extend
        };
        let inputs: Vec<_> = (0..2)
            .map(|s| SequenceInput {
                request_id: u32::from(rank) + s as u32 * 8,
                rank,
                handle: &fixture.handles[s],
                prefix_len: fixture.prefix[s],
                token_ids: &ids[s],
                phase,
                draft_offset: 0,
                rope: Default::default(),
            })
            .collect();
        let mode = if phase == RequestPhase::Decode {
            CollectiveMode::Decode
        } else {
            CollectiveMode::Extend
        };
        let make_plan = || {
            if weighted.is_some() {
                PackedBatch::build_rank(
                    &fixture.ownership,
                    &fixture.arenas[usize::from(rank)],
                    limits,
                    &inputs,
                    mode,
                )
            } else {
                PackedBatch::build(
                    &fixture.ownership,
                    std::array::from_fn(|i| &fixture.arenas[i]),
                    limits,
                    &inputs,
                )
            }
        };
        let plan = make_plan()?;
        let other_plan = make_plan()?;
        let rows = fixture.rows(counts);
        let n = rows.len();
        query_rows += n;
        let maximum = plan.rows()[plan.rank_rows()[usize::from(rank)].clone()]
            .iter()
            .map(|r| r.causal_len)
            .max()
            .ok_or_else(|| error("missing actual rows"))?;
        let mut main_step = unsafe { main.begin(&guard, &plan)? };
        let mut dsa_step = unsafe { dsa.begin(&guard, &plan)? };
        for layer in 0..78 {
            std::fs::write(out.join("current-case.json"),serde_json::to_vec(&json!({"layer":layer,"step":step_index,"rows":n,"prefix":fixture.prefix,"counts":counts})).map_err(error)?).map_err(error)?;
            let qb = pattern(&rows, 64 * 256, layer, 5);
            let kb = pattern(&rows, 576, layer, 31);
            let lb = pattern(&rows, 512, layer, 97);
            let mut ab = if bank.is_none() {
                absorbed(&rows, layer)
            } else {
                Vec::new()
            };
            for pair in ab.chunks_exact_mut(2) {
                let value = u16::from_le_bytes([pair[0], pair[1]]);
                let finite = (0x3d80 + value % 384) | if value % 3 == 0 { 0x8000 } else { 0 };
                pair.copy_from_slice(&finite.to_le_bytes());
            }
            for (target, body) in [(&mut q, &qb), (&mut kv, &kb), (&mut latent, &lb)] {
                upload(&guard, &stage, target, body)?;
            }
            if bank.is_none() {
                upload(&guard, &stage, &mut absorb, &ab)?;
            }
            let query_projection = match &mut bank {
                Some(bank) => {
                    Some(unsafe { bank.project(&guard, layer as u16, n, &q, PathKind::Query)? })
                }
                None => None,
            };
            let absorbed_input = match &query_projection {
                Some(view) => unsafe { view.buffer(&guard, layer as u16, n, PathKind::Query)? },
                None => &absorb,
            };
            let absorbed_frame = if [0, 39, 77].contains(&layer) && query_projection.is_some() {
                Some(read(absorbed_input, n * 64 * 512 * 2)?)
            } else {
                None
            };
            let mut view = unsafe {
                main_step.layer(
                    layer as u16,
                    Projection {
                        query: &mut q,
                        kv_projection: &mut kv,
                        normalized_latent: &latent,
                        absorbed_nope: absorbed_input,
                    },
                )?
            };
            drop(query_projection);
            let selected = if cfg.indexer_types[layer] == "full" {
                upload(
                    &guard,
                    &stage,
                    &mut iq,
                    &pattern(&rows, 32 * 128, layer, 19),
                )?;
                upload(&guard, &stage, &mut ik, &pattern(&rows, 160, layer, 43))?;
                full += 1;
                unsafe {
                    dsa_step.full(
                        layer as u16,
                        serving_dsa::Projection {
                            query: &iq,
                            key_and_gates: &ik,
                            token_key_norm: &gamma,
                            w_val: &beta,
                            w_gate: &beta,
                            ape: &beta,
                            key_norm: &beta,
                        },
                    )?
                }
            } else {
                shared += 1;
                dsa_step.shared(layer as u16)?
            };
            if step_index == 0 && layer == 0 {
                if unsafe { decoder.attend(&foreign, &plan, &view, &selected) }.is_ok() {
                    return Err(error("foreign SDK stream was accepted"));
                }
                if unsafe { decoder.attend(&guard, &other_plan, &view, &selected) }.is_ok() {
                    return Err(error("a different actual packed plan was accepted"));
                }
                view.layer = 1;
                if unsafe { decoder.attend(&guard, &plan, &view, &selected) }.is_ok() {
                    return Err(error("a different main layer was accepted"));
                }
                view.layer = 0;
                negatives += 3;
            }
            let output = unsafe { decoder.attend(&guard, &plan, &view, &selected)? };
            if output.rows() != n {
                return Err(error("SDK output row count differs from actual plan"));
            }
            calls += 1;
            let value_projection = match &mut bank {
                Some(bank) => Some(unsafe {
                    bank.project(
                        &guard,
                        layer as u16,
                        n,
                        output.buffer(&guard)?,
                        PathKind::Value,
                    )?
                }),
                None => None,
            };
            if [0, 39, 77].contains(&layer) {
                let (cache, query) = unsafe { view.buffers(&guard)? };
                let (_, physical, lengths) = unsafe { selected.buffers(&guard)? };
                let result = unsafe { output.buffer(&guard)? };
                let mut files = serde_json::Map::new();
                for (label, b, bytes) in [
                    ("query", query, n * 64 * 576 * element),
                    ("cache", cache, cache.bytes()),
                    ("physical", physical, n * 2048 * 4),
                    ("lengths", lengths, n * 4),
                    ("actual", result, n * 64 * 512 * 2),
                ] {
                    let data = read(b, bytes)?;
                    let name = format!("s{step_index}-l{layer}-{label}.bin");
                    std::fs::write(out.join(&name), &data).map_err(error)?;
                    files.insert(label.into(),json!({"name":name,"bytes":data.len(),"sha256":crate::mtp_head::sha256_hex(&data)}));
                }
                if let (Some(absorbed), Some(value)) = (&absorbed_frame, &value_projection) {
                    let value = read(
                        unsafe { value.buffer(&guard, layer as u16, n, PathKind::Value)? },
                        n * 64 * 256 * 2,
                    )?;
                    for (label, data) in [
                        ("raw_query", read(&q, n * 64 * 256 * 2)?),
                        ("absorbed", absorbed.clone()),
                        ("value", value),
                    ] {
                        let name = format!("s{step_index}-l{layer}-{label}.bin");
                        std::fs::write(out.join(&name), &data).map_err(error)?;
                        files.insert(label.into(),json!({"name":name,"bytes":data.len(),"sha256":crate::mtp_head::sha256_hex(&data)}));
                    }
                }
                frames.push(json!({"step":step_index,"layer":layer,"rows":n,"cache_tokens":TOKENS,"max_context":maximum,
                    "scale":0.0625,"page_size":64,"topk":2048,"element_bytes":element,"real_kvb_weights":weighted.is_some(),"files":files}));
            }
        }
        main_step.finish()?;
        dsa_step.finish()?;
        drop(plan);
        drop(other_plan);
        drop(inputs);
        for (prefix, count) in fixture.prefix.iter_mut().zip(counts) {
            *prefix += count as u32;
        }
    }
    main.drain(&guard);
    std::fs::write(
        out.join("frames.json"),
        serde_json::to_vec_pretty(&frames).map_err(error)?,
    )
    .map_err(error)?;
    Ok(
        json!({"verdict":if weighted.is_some() {"PASS_NATIVE_FP8_WEIGHTED_MLA_SUBMISSIONS"} else {"PASS_NATIVE_PACKED_MLA_SUBMISSIONS"},"rank":rank,"steps":3,"native_attention_calls":calls,
        "dsa_full_calls":full,"dsa_shared_calls":shared,"query_rows":query_rows,"frames":frames.len(),
        "final_prefix":fixture.prefix,"negative_gates":negatives,"reference_comparison_complete":false,"weights_loaded":false,"real_kvb_weights_loaded":weighted.is_some(),"rank_local_plan":weighted.is_some(),"element_bytes":element,"full_model_weights_loaded":false,"full_model_qualified":false}),
    )
}
