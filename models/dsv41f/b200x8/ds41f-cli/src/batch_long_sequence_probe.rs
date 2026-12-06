//! Exercise repeated request reset on the same rank-local batch and KV pools.

use super::{
    BATCH_OUTPUT_TOKENS, BatchDecodeRequest, BatchProbeRequest, GenerationModel, NativeDecodeBatch,
    PackedPrefillProgress, PackedPrefillRequest, Plan, finish_sample, first_output_since_begin_ns,
    packed_wave_geometry, resident_session,
};
use crate::cudamem::{self, MemSampler};
use crate::decode40::decode_native_sampler::{Fp32LogitsBatch, NativeSampler, SamplingRow, VOCAB};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::time::Instant;

pub(super) const OUTPUT_TOKENS: usize = 128;
const ROLES: [&str; 3] = ["A", "B", "A"];

fn width(plan: &Plan) -> Result<usize, String> {
    match plan.requests.len() {
        3 => Ok(1),
        24 => Ok(8),
        96 => Ok(32),
        _ => Err("Batch long run requires three complete waves of width 1, 8 or 32".into()),
    }
}

pub(super) fn check_plan(plan: &Plan) -> Result<(), String> {
    let width = width(plan)?;
    packed_wave_geometry(width, plan.prompt_tokens)?;
    for (role, wave) in ROLES.into_iter().zip(plan.requests.chunks_exact(width)) {
        if wave
            .iter()
            .any(|request| request.role != role || request.sample_seed.is_none())
            || (width > 1
                && wave
                    .iter()
                    .map(|r| &r.prompt_sha256)
                    .collect::<BTreeSet<_>>()
                    .len()
                    < 2)
        {
            return Err(
                "Batch long run requires independent sampled A/B/A waves in slot order".into(),
            );
        }
    }
    for slot in 0..width {
        let a = &plan.requests[slot];
        let b = &plan.requests[width + slot];
        let reset = &plan.requests[2 * width + slot];
        if a.prompt_sha256 != reset.prompt_sha256
            || a.sample_seed != reset.sample_seed
            || a.expected_ids != reset.expected_ids
            || a.prompt_sha256 == b.prompt_sha256
            || a.expected_ids[..BATCH_OUTPUT_TOKENS] == b.expected_ids[..BATCH_OUTPUT_TOKENS]
        {
            return Err(format!(
                "Batch long run slot {slot} requires identical A requests and a distinct B"
            ));
        }
    }
    Ok(())
}

struct Fp32FinitenessReceipt {
    batches: usize,
    rows: usize,
    bytes: usize,
    nonfinite: usize,
}

impl Fp32FinitenessReceipt {
    fn json(&self) -> Value {
        json!({
            "batches": self.batches, "rows": self.rows, "d2h_bytes": self.bytes,
            "nonfinite_elements": self.nonfinite,
        })
    }
}

fn verify_finiteness_wave(
    batches: &[Fp32LogitsBatch], prompt: usize, width: usize, prefill_width: usize,
) -> Result<Fp32FinitenessReceipt, String> {
    let prefill_batches = width.div_ceil(prefill_width);
    let expected = (0..prefill_batches)
        .map(|batch| (prompt, (width - batch * prefill_width).min(prefill_width)))
        .chain((1..OUTPUT_TOKENS).map(|prediction| (prompt + prediction, width)));
    if batches.len() != prefill_batches + OUTPUT_TOKENS - 1 {
        return Err("FP32 finiteness audit omitted or duplicated a sampling batch".into());
    }
    let mut receipt = Fp32FinitenessReceipt { batches: batches.len(), rows: 0, bytes: 0, nonfinite: 0 };
    for (got, (context_len, rows)) in batches.iter().zip(expected) {
        if got.context_len != context_len || got.rows != rows
            || got.bytes != rows * VOCAB * size_of::<f32>()
        {
            return Err(format!("FP32 finiteness audit does not cover the original rows at context {context_len}"));
        }
        receipt.rows += got.rows;
        receipt.bytes += got.bytes;
        receipt.nonfinite += got.nonfinite;
    }
    if receipt.rows != width * OUTPUT_TOKENS || receipt.bytes != width * OUTPUT_TOKENS * VOCAB * size_of::<f32>() {
        return Err("FP32 finiteness audit has incomplete vocabulary coverage".into());
    }
    Ok(receipt)
}

pub(super) fn run(
    model: &mut GenerationModel,
    plan: &Plan,
    inputs: Vec<Vec<usize>>,
    plan_bytes: &[u8],
    load_ns: u64,
    load_memory: Value,
) -> Result<Value, String> {
    let width = width(plan)?;
    let graph = std::env::var("DS41F_R10_BATCH_GRAPH").as_deref() == Ok("1");
    let direct_moe = std::env::var("DS41F_R10_MOE_DIRECT_SYM_INPUTS").as_deref() == Ok("1");
    if direct_moe && (!graph || width != 1 || plan.prompt_tokens != 16) {
        return Err("Direct MegaMoE inputs require a width-one N16 long-run graph".into());
    }
    if [
        "DS41F_R10_BATCH_PACKED_PREFILL",
        "DS41F_R10_BATCH_DIRECT_K",
        "DS41F_R10_NATIVE_DECODE_KV",
    ]
    .iter()
    .any(|name| std::env::var(name).as_deref() != Ok("1"))
        || [
            "DS41F_R10_BATCH_GRAPH_COMPARE",
            "DS41F_R10_BATCH_FIRST_DIFF",
            "DS41F_R10_DISPATCH_LEDGER",
        ]
        .iter()
        .any(|name| std::env::var(name).as_deref() == Ok("1"))
        || crate::decode40::batch_decode::packed_prefill_baseline_enabled()
        || !crate::layer0::head_f32_enabled()?
        || !crate::layer0::tail_handoff_enabled()
    {
        return Err(
            "Batch long run requires packed direct-K prefill, native KV and sampled FP32 output"
                .into(),
        );
    }

    let request_memory = MemSampler::start_on(Some(plan.rank as i32));
    let context = plan.prompt_tokens + OUTPUT_TOKENS;
    let mut engine = NativeDecodeBatch::new(&model.geo, &model.topo, width, context)?;
    if graph {
        engine.enable_graph(plan.rank as i32)?;
    }
    let audit_fp32 = std::env::var("DS41F_R10_LONG_FP32_FINITE").as_deref() == Ok("1");
    let report_aten_pool = std::env::var("DS41F_R10_LONG_ATEN_GRAPH_POOL").as_deref() == Ok("1");
    let report_resources = report_aten_pool
        || std::env::var("DS41F_R10_LONG_RESOURCES").as_deref() == Ok("1");
    let sampler = NativeSampler::load(width)?;
    let sampler = if audit_fp32 {
        if model.geo.vocab != VOCAB {
            return Err("FP32 finiteness audit requires the pinned 129280-entry vocabulary".into());
        }
        sampler.with_fp32_finiteness_audit()
    } else {
        sampler
    };
    let (prefill_width, _) = packed_wave_geometry(width, plan.prompt_tokens)?;
    let mut fp32 = Fp32FinitenessReceipt { batches: 0, rows: 0, bytes: 0, nonfinite: 0 };
    let mut session = None;
    let mut graph_identity = None;
    let pool_identity = engine.kv_storage_identity();
    let mut a_histories: Vec<Vec<usize>> = Vec::new();
    let mut a_reset_exact = true;
    let mut teacher_exact = true;
    let mut reports = Vec::with_capacity(inputs.len());
    let mut waves = Vec::with_capacity(ROLES.len());
    let mut input = inputs.into_iter().enumerate();
    for (wave, role) in ROLES.into_iter().enumerate() {
        let memory = MemSampler::start_on(Some(plan.rank as i32));
        let started = Instant::now();
        let mut requests: Vec<_> = input
            .by_ref()
            .take(width)
            .map(|(index, mut ids)| {
                ids.reserve(OUTPUT_TOKENS);
                BatchProbeRequest {
                    index,
                    ids,
                    logits: Vec::new(),
                    token_ready_ns: Vec::with_capacity(OUTPUT_TOKENS),
                    nonfinite_rows: 0,
                    submitted_ns: 0,
                    prefill_ns: 0,
                }
            })
            .collect();
        let seeds = requests
            .iter()
            .map(|r| {
                plan.requests[r.index]
                    .sample_seed
                    .ok_or("Batch long run is missing a sampler seed")
            })
            .collect::<Result<Vec<_>, _>>()?;
        let prefill = prefill_wave(
            &mut engine,
            model,
            &sampler,
            &mut requests,
            &seeds,
            plan.prompt_tokens,
            started,
        )?;
        for _ in 1..OUTPUT_TOKENS {
            let scheduled: Vec<_> = requests
                .iter()
                .enumerate()
                .map(|(slot, request)| BatchDecodeRequest {
                    slot,
                    ids: &request.ids,
                })
                .collect();
            let tokens = engine.step_sampled(
                &model.geo,
                &model.topo,
                &mut model.weights,
                &scheduled,
                &sampler,
                &seeds,
            )?;
            if tokens.len() != width {
                return Err("Batch long run decode did not return one token per live slot".into());
            }
            for (request, token) in requests.iter_mut().zip(tokens) {
                request.push_token(token, started)?;
            }
        }
        let wave_ns = first_output_since_begin_ns(started, Instant::now())?;

        let current = resident_session(
            &model
                .weights
                .ep_session_json()
                .ok_or("Batch long run did not run EP")?,
            plan.rank,
        )?;
        if session
            .as_ref()
            .is_some_and(|expected| *expected != current)
            || engine.kv_storage_identity() != pool_identity
        {
            return Err("Batch long run changed its resident EP or KV owner".into());
        }
        session = Some(current);
        let owner = engine.graph_owner_info()?;
        let replay_count = (wave + 1) * (OUTPUT_TOKENS - 1) - 1;
        if graph {
            let value = owner
                .as_ref()
                .ok_or("Batch long run did not capture its graph")?;
            let identity = json!([value["owner_id"], value["pool"], value["nodes"]]);
            if value["real_replays"] != replay_count
                || value["owner_id"].as_u64().is_none_or(|id| id == 0)
                || graph_identity
                    .as_ref()
                    .is_some_and(|original| *original != identity)
            {
                return Err(
                    "Batch long run graph was recaptured or did not replay every subsequent step"
                        .into(),
                );
            }
            graph_identity = Some(identity);
        }
        let (total, free) = cudamem::mem_info()?;
        let after = total
            .checked_sub(free)
            .ok_or("CUDA memory free exceeds total")?;
        let sampled = finish_sample(Some(memory))?;
        let mut wave_report = json!({
            "index": wave, "role": role, "duration_ns": wave_ns, "requests": width,
            "prefill_dispatches": prefill, "decode_calls": OUTPUT_TOKENS - 1,
            "decode_rows": width * (OUTPUT_TOKENS - 1), "graph_owner": owner,
            "kv_storage_sha256": pool_identity,
            "device_memory": { "after_wave_used_bytes": after, "sampled": sampled },
            "alloc_pool": crate::allocpool::stats_json(),
        });
        if let Some(batches) = sampler.take_fp32_finiteness_batches() {
            let receipt = verify_finiteness_wave(&batches, plan.prompt_tokens, width, prefill_width)?;
            wave_report["fp32_logits_finiteness"] = receipt.json();
            fp32.batches += receipt.batches;
            fp32.rows += receipt.rows;
            fp32.bytes += receipt.bytes;
            fp32.nonfinite += receipt.nonfinite;
        }
        if report_resources {
            wave_report["resources"] = engine.long_resource_receipt(context - 1, report_aten_pool)?;
        }
        waves.push(wave_report);
        for (slot, request) in requests.into_iter().enumerate() {
            let expected = &plan.requests[request.index];
            let generated = &request.ids[plan.prompt_tokens..];
            if generated.len() != OUTPUT_TOKENS || request.token_ready_ns.len() != OUTPUT_TOKENS {
                return Err("Batch long run has an incomplete sampled history".into());
            }
            if wave == 0 {
                a_histories.push(generated.to_vec());
            } else if wave == 2 {
                a_reset_exact &= a_histories[slot] == generated;
            }
            let first_difference = generated
                .iter()
                .zip(&expected.expected_ids)
                .position(|(got, want)| got != want);
            teacher_exact &= first_difference.is_none();
            let sequence = generated
                .iter()
                .flat_map(|&id| (id as u32).to_le_bytes())
                .collect::<Vec<_>>();
            reports.push(json!({
                "index": request.index, "slot": slot, "role": role,
                "input_sha256": expected.prompt_sha256, "generated_token_ids": generated,
                "sequence_sha256": crate::tapio::sha256_hex(&sequence),
                "sample_seed_sha256": crate::tapio::sha256_hex(&seeds[slot].to_le_bytes()),
                "teacher_rows": expected.expected_ids.len(), "first_difference": first_difference,
                "token_ready_ns": request.token_ready_ns,
            }));
        }
    }
    let graph_receipt = engine.finish_graph()?;
    if graph
        && graph_receipt
            .as_ref()
            .is_none_or(|receipt| receipt["real_replays"] != ROLES.len() * (OUTPUT_TOKENS - 1) - 1)
    {
        return Err("Batch long run graph teardown lost replay evidence".into());
    }
    if direct_moe {
        let receipt = graph_receipt.as_ref().ok_or("Missing long-run MegaMoE graph receipt")?;
        let direct = &receipt["direct_moe_inputs"];
        if direct["completed_layers"] != model.topo.layers
            || direct["staging_copies_skipped"] != 4 * model.topo.layers
            || direct["token_rows"] != width
            || direct["capacity"] != crate::layer0::ENGINE_MAX_TOKENS
        {
            return Err("Long-run graph did not execute the original direct MegaMoE input path".into());
        }
    }
    let request_memory = finish_sample(Some(request_memory))?;
    let mut report = json!({
        "state": if a_reset_exact && teacher_exact && fp32.nonfinite == 0 { "BATCH_LONG_RUN_PASS" } else { "BATCH_LONG_RUN_MISMATCH" },
        "purpose": plan.purpose, "rank": plan.rank, "prompt_tokens": plan.prompt_tokens,
        "batch_width": width, "output_tokens": OUTPUT_TOKENS, "loaded_once": true,
        "ep_session_stable": true, "kv_storage_stable": true, "index_k_handoff": "shared_pool",
        "a_reset_exact": a_reset_exact, "teacher_exact": teacher_exact,
        "plan_sha256": crate::tapio::sha256_hex(plan_bytes), "load_ns": load_ns,
        "load_memory": load_memory, "request_memory": request_memory, "waves": waves,
        "requests": reports, "batch_graph": graph_receipt, "output_d2h_bytes": reports.len() * OUTPUT_TOKENS * size_of::<i32>(),
        "logits_d2h_bytes": fp32.bytes, "formal_performance_qualification": false,
    });
    if audit_fp32 {
        if fp32.rows != reports.len() * OUTPUT_TOKENS
            || fp32.bytes != reports.len() * OUTPUT_TOKENS * VOCAB * size_of::<f32>()
        {
            return Err("FP32 finiteness audit does not cover all completed requests".into());
        }
        report["fp32_logits_finiteness"] = fp32.json();
    }
    Ok(report)
}

fn prefill_wave(
    engine: &mut NativeDecodeBatch,
    model: &mut GenerationModel,
    sampler: &NativeSampler,
    requests: &mut [BatchProbeRequest],
    seeds: &[u64],
    prompt: usize,
    started: Instant,
) -> Result<Vec<Value>, String> {
    let (per_dispatch, chunk) = packed_wave_geometry(requests.len(), prompt)?;
    let mut progress = PackedPrefillProgress::default();
    let mut dispatches = Vec::new();
    for (group, requests) in requests.chunks_mut(per_dispatch).enumerate() {
        let first_slot = group * per_dispatch;
        for begin in (0..prompt).step_by(chunk) {
            let end = (begin + chunk).min(prompt);
            let scheduled: Vec<_> = requests
                .iter()
                .enumerate()
                .map(|(offset, request)| PackedPrefillRequest {
                    request: request.index,
                    slot: first_slot + offset,
                    prompt: &request.ids,
                    tokens: begin..end,
                })
                .collect();
            let sampling: Vec<_> = if end == prompt {
                seeds[first_slot..first_slot + requests.len()]
                    .iter()
                    .map(|&seed| SamplingRow {
                        seed,
                        context_len: prompt,
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let (tokens, _, work) = engine.prefill_packed_sampled(
                model,
                &scheduled,
                &mut progress,
                sampler,
                &sampling,
            )?;
            if tokens.len() != sampling.len() {
                return Err(
                    "Batch long run prefill did not sample the completed request rows".into(),
                );
            }
            dispatches.push(work);
            for (request, token) in requests.iter_mut().zip(tokens) {
                request.push_token(token, started)?;
            }
        }
    }
    Ok(dispatches)
}

#[cfg(test)]
mod tests {
    use super::super::{BATCH_LONG_PURPOSE, Request};
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn fp32_finiteness_wave_checks_prefill_grouping_and_each_decode_position() {
        let batch = |context_len, rows| Fp32LogitsBatch {
            context_len, rows, bytes: rows * VOCAB * size_of::<f32>(), nonfinite: 0,
        };
        for (width, prefill_width) in [(1usize, 1usize), (8, 2), (32, 1)] {
            let prompt = 512;
            let mut batches = (0..width.div_ceil(prefill_width)).map(|_| batch(prompt, prefill_width))
                .chain((1..OUTPUT_TOKENS).map(|prediction| batch(prompt + prediction, width)))
                .collect::<Vec<_>>();
            let receipt = verify_finiteness_wave(&batches, prompt, width, prefill_width).unwrap();
            assert_eq!(receipt.rows, width * OUTPUT_TOKENS);
            assert_eq!(receipt.nonfinite, 0);
            assert_eq!(receipt.bytes, width * OUTPUT_TOKENS * VOCAB * size_of::<f32>());
            let last = batches.last_mut().unwrap();
            last.nonfinite = 2;
            assert_eq!(verify_finiteness_wave(&batches, prompt, width, prefill_width).unwrap().nonfinite, 2);
            batches.last_mut().unwrap().context_len -= 1;
            assert!(verify_finiteness_wave(&batches, prompt, width, prefill_width).is_err());
            batches.pop();
            assert!(verify_finiteness_wave(&batches, prompt, width, prefill_width).is_err());
        }
    }

    #[test]
    fn long_waves_require_the_same_prompt_seed_and_teacher_on_reset() {
        for width in [1, 8, 32] {
            check_waves(width);
        }
    }

    fn check_waves(width: usize) {
        let make = |role: &str, slot: usize, different: bool| {
            let case = 2 * usize::from(different) + slot % 2;
            Request {
                role: role.into(),
                prompt: PathBuf::from("fake"),
                prompt_sha256: format!("{case:064x}"),
                expected_ids: vec![
                    case;
                    if case == 0 {
                        OUTPUT_TOKENS
                    } else {
                        BATCH_OUTPUT_TOKENS
                    }
                ],
                sample_seed: Some(case as u64),
                output_tokens: None,
                prompt_tokens: None,
                oracle: None,
                image: None,
            }
        };
        let requests = ROLES
            .into_iter()
            .flat_map(|role| (0..width).map(move |slot| make(role, slot, role == "B")))
            .collect();
        let mut plan = Plan {
            rank: 0,
            prompt_tokens: 16,
            purpose: BATCH_LONG_PURPOSE.into(),
            requests,
        };
        assert!(super::super::check_plan(&plan).is_ok());
        plan.requests[2 * width].sample_seed = Some(5);
        assert!(super::super::check_plan(&plan).is_err());
        plan.requests[2 * width].sample_seed = Some(0);
        plan.requests[width] = make("B", 0, false);
        assert!(super::super::check_plan(&plan).is_err());
        plan.requests[width] = make("B", 0, true);
        plan.requests[2 * width].expected_ids.pop();
        assert!(super::super::check_plan(&plan).is_err());
    }
}
