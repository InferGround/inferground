//! Prepare one independent request for the native decode batch.

use super::{
    build_caches, chunked_prefill_admitted,
    decode_native_sampler::{NativeSampler, SamplingRow},
    run_prompt_forward, DecodeCaches, GenerationModel, SeedProbeOptions,
};
use crate::layer0::{self, Buffer, SwaGeometry};
use crate::model40::{self, PrefillCapture, TapSink};
use std::collections::BTreeMap;

pub(super) enum PrefillOutput {
    Logits(Vec<u8>),
    Sampled(usize),
}

/// Materialize request-owned state on the resident engine. The initial batch
/// probe prefills each slot independently and hands its actual cache to decode.
pub(super) fn prefill_batch_request(
    model: &mut GenerationModel,
    ids: &[usize],
    lookahead: usize,
    index_page_targets: BTreeMap<usize, Buffer>,
) -> Result<(DecodeCaches, Vec<u8>), String> {
    let (cache, output) = prefill_batch_output(model, ids, lookahead, index_page_targets, None)?;
    match output {
        PrefillOutput::Logits(logits) => Ok((cache, logits)),
        PrefillOutput::Sampled(_) => Err("Expected prefill logits".into()),
    }
}

pub(super) fn prefill_batch_output(
    model: &mut GenerationModel,
    ids: &[usize],
    lookahead: usize,
    index_page_targets: BTreeMap<usize, Buffer>,
    sampler: Option<(&NativeSampler, u64)>,
) -> Result<(DecodeCaches, PrefillOutput), String> {
    let geo = &model.geo;
    let topo = &model.topo;
    let prompt_len = ids.len();
    let chunked = chunked_prefill_admitted(prompt_len);
    if sampler.is_some() && prompt_len != 16 {
        return Err("Native prompt sampling requires eager N16 prefill".into());
    }
    let capacity = prompt_len
        .checked_add(lookahead)
        .ok_or("Batch context length overflow")?;
    if lookahead == 0 || capacity > 16384 || (!matches!(prompt_len, 16 | 512 | 1024) && !chunked) {
        return Err(
            "Batch prefill requires an admitted prompt and decode lookahead within 16384 tokens"
                .into(),
        );
    }
    if ids.iter().any(|&id| id >= geo.vocab) {
        return Err("Batch prefill token is outside the model vocabulary".into());
    }
    if model.retained_graph.is_some()
        || !crate::cudamem::device_mode()
        || !model40::native_decode_index_k_enabled()
        || std::env::var("DS41F_R10_NATIVE_INDEX_K_ALL").as_deref() != Ok("1")
        || std::env::var("DS41F_R10_NATIVE_PAGED_INDEX").as_deref() != Ok("1")
    {
        return Err(
            "Batch prefill requires a fresh decode batch and the original paged index K path"
                .into(),
        );
    }

    let mut capture = PrefillCapture::new(prompt_len, prompt_len - 1);
    capture.last_logits_only = true;
    capture.capture_device_last_hidden = sampler.is_some();
    capture.seed_and_fingerprint_only = true;
    capture.last_context_row = true;
    capture.last_bf16_rows = true;
    capture.native_index_page_targets = index_page_targets;
    capture.swa_seed_first_row = Some(prompt_len.saturating_sub(SwaGeometry::from_env(geo).ring));
    if !chunked {
        capture.native_index_capacity = Some(capacity);
    }

    crate::decbuf::set_decode_path();
    let weights = &mut model.weights;
    weights.set_decode_mode(true);
    let mut sink = TapSink::collect();
    let full_logits = layer0::logits_full();
    layer0::set_logits_full(false);
    let prefill = crate::decbuf::in_resident_prefill(|| {
        if chunked {
            model40::walk_chunked_prompt(
                geo,
                topo,
                ids,
                weights,
                &mut sink,
                &model.tap_layers,
                false,
                &mut capture,
                lookahead,
            )
        } else {
            run_prompt_forward(
                geo,
                topo,
                ids,
                weights,
                &model.tap_layers,
                &mut capture,
                &mut sink,
                false,
                "batch request prefill",
            )
            .map(|_| ())
        }
    });
    layer0::set_logits_full(full_logits);
    prefill?;

    let output = if let Some((sampler, seed)) = sampler {
        let hidden = capture
            .device_last_hidden
            .take()
            .ok_or("Missing final device hidden row")?;
        let sampled = sampler.sample_prompt_rows(
            geo,
            weights,
            &hidden,
            &[SamplingRow {
                seed,
                context_len: prompt_len,
            }],
        )?;
        let [token] = sampled.as_slice() else {
            return Err("Native prefill sampler did not return exactly one token".into());
        };
        PrefillOutput::Sampled(*token)
    } else {
        let logits = capture
            .logits
            .take()
            .ok_or("Batch prefill did not produce a final logits row")?;
        if logits.len() != geo.vocab * size_of::<f32>() {
            return Err("Batch prefill did not return exactly one full vocabulary row".into());
        }
        PrefillOutput::Logits(logits)
    };
    let swa_records = std::mem::take(&mut capture.device_swa_records);
    let index_pages = std::mem::take(&mut capture.native_index_pages);
    let options = SeedProbeOptions {
        swa_tail_check: Some(true),
        reuse_completed_pages: true,
        direct_swa_scales: false,
        batch_swa_scales: true,
        bound_tables: true,
    };
    let (caches, _, _, _) = crate::decbuf::in_resident_prefill(|| {
        crate::allocpool::outside_slots(|| {
            build_caches(
                geo,
                topo,
                &capture,
                swa_records,
                index_pages,
                prompt_len,
                lookahead,
                weights,
                false,
                &options,
            )
        })
    })?;
    Ok((caches, output))
}
