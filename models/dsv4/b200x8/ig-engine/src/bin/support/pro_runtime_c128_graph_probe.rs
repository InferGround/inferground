//! Owned B200 witness for the real resident C128 attention implementation.
use super::{arg, PackedArtifacts, R};
use ig_engine::{
    pro_paged_kv::{Config as KvConfig, PagedKv},
    pro_schedule::{
        Config, Phase, ProScheduler, RankCompletion, RankLocalStepPlan, SequenceCompletion,
        DP_OWNERS,
    },
    ProCheckpoint, ProPackedAttentionRank, ProPackedLayerInputs, ProPackedSequence, ProRank,
    ProRmsNorm, ProRotaryCache,
};
use ig_kernels::{DeviceBuf, SideStream};
use serde_json::json;
use std::{path::Path, sync::Arc};

const ROWS: usize = 2;
const CONTEXT: usize = 512;
const OWNER: usize = 0;
const EPOCH: u64 = 1;
const STEPS: usize = 4;

fn bf16(elements: usize, salt: usize) -> R<DeviceBuf> {
    let bytes: Vec<_> = (0..elements)
        .flat_map(|index| {
            let value = ((index * 17 + index / 128 * 3 + salt * 13) % 89) as f32 / 128.0 - 0.34375;
            ((value.to_bits() >> 16) as u16).to_le_bytes()
        })
        .collect();
    let mut buffer = DeviceBuf::alloc(bytes.len())?;
    buffer.write(0, &bytes)?;
    Ok(buffer)
}

fn hex_digest(path: &Path, data: &[u8]) -> R<String> {
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .and_then(|mut file| std::io::Write::write_all(&mut file, data))?;
    ig_engine::pro_file_sha256(path)
}

fn commit(pages: &mut PagedKv, scheduler: &mut ProScheduler, plan: &RankLocalStepPlan) -> R<()> {
    let completions = std::array::from_fn(|owner| RankCompletion {
        step: plan.id,
        owner,
        sequences: plan.ranks[owner]
            .sequences
            .iter()
            .map(|span| SequenceCompletion { logprobs: Vec::new(), accepted: Vec::new(), draft: None,
                request: span.request,
                slot: span.slot,
                positions: span.positions.clone(),
                sampled_token: span.sample.then_some(17),
            })
            .collect(),
    });
    scheduler.complete_step(plan.id, &completions)?;
    pages.commit_drained(&completions[OWNER])?;
    Ok(())
}

pub(super) fn run(args: &[String]) -> R<()> {
    let gpu = std::env::var("CUDA_VISIBLE_DEVICES").unwrap_or_default();
    if gpu.is_empty() || !gpu.bytes().all(|byte| byte.is_ascii_digit()) || ig_kernels::device_count() != 1 {
        return Err("C128 resident graph probe requires exactly one visible device".into());
    }
    ig_kernels::set_device(0)?;
    let output = Path::new(arg(args, "--out")?);
    let manifest: PackedArtifacts =
        serde_json::from_slice(&std::fs::read(arg(args, "--packed-slot-artifacts")?)?)?;
    let source = Arc::new(ProCheckpoint::open(Path::new(arg(args, "--model")?))?);
    if source.config.compress_ratios.first() != Some(&128) {
        return Err("Official Pro layer zero is not C128".into());
    }
    let rotary =
        ProRotaryCache::load(&source, Path::new(arg(args, "--frequency-cache")?), CONTEXT)?;
    let rank = ProRank::new(OWNER, DP_OWNERS)?;
    let norm = ProRmsNorm::load(source.clone(), rank, "layers.0.attn.kv_norm.weight", 0, 0)?;
    let runtime = ProPackedAttentionRank::load(rank, CONTEXT, 0, &rotary, manifest.borrow()?)?;
    let mut pages = PagedKv::new(KvConfig {
        owner: OWNER,
        epoch: EPOCH,
        slots: ROWS,
        max_context: CONTEXT,
        prefill_tokens_per_owner: 1,
    })?;
    let mut scheduler = ProScheduler::new(
        Config {
            slots_per_owner: ROWS,
            max_waiting_per_owner: ROWS,
            max_context: CONTEXT,
            prefill_tokens_per_owner: 1,
        },
        EPOCH,
    )?;
    let mut control = runtime.allocate_layer(0, &pages, &norm)?;
    let mut candidate = runtime.allocate_layer(0, &pages, &norm)?;
    // Reserve all causal pages with the normal scheduler. Cache arenas are
    // zero-initialized synthetic histories, with actual writes starting at decode.
    for prompt in [127, 255] {
        scheduler.submit(OWNER, vec![9; prompt], STEPS + 2)?;
    }
    let stream = SideStream::new()?;
    let mut graph = candidate.capture_c128_attention(&runtime, &pages, ROWS, &stream)?;
    let mut replay_receipts = Vec::with_capacity(STEPS);
    let mut previous = None;
    loop {
        let plan = scheduler
            .prepare_rank_local_step([true; DP_OWNERS])?
            .ok_or("C128 probe ran out of scheduled rows")?;
        pages.prepare(&plan)?;
        pages.mark_dispatched(plan.id)?;
        scheduler.mark_dispatched(plan.id)?;
        if plan.rank_modes[OWNER] == Some(Phase::Prefill) {
            commit(&mut pages, &mut scheduler, &plan)?;
            continue;
        }
        let replay = replay_receipts.len();
        let spans = &plan.ranks[OWNER].sequences;
        let sequence: Vec<_> = spans
            .iter()
            .map(|span| ProPackedSequence {
                span,
                c4_selection: &[],
            })
            .collect();
        let eager_plan = control.plan(&runtime, &pages, plan.id, &sequence)?;
        let q = bf16(ROWS * 128 * 512, replay + 1)?;
        let projection = bf16(ROWS * 512, replay + 7)?;
        let mut sink = DeviceBuf::alloc(128 * 4)?;
        sink.write(0, &vec![0; 128 * 4])?;
        let write_rows = eager_plan.compressed_writes().len();
        let compressed = (write_rows != 0)
            .then(|| bf16(write_rows * 512, replay + 17))
            .transpose()?;
        let rollover: Vec<_> = eager_plan
            .compressed_writes()
            .iter()
            .map(|write| write.batch_row)
            .collect();
        let input = || ProPackedLayerInputs {
            query_bf16: &q,
            swa_projection_bf16: &projection,
            attention_sink_f32: &sink,
            compressed_bf16: compressed.as_ref(),
        };
        let eager = control.execute(&runtime, &eager_plan, input())?;
        let candidate_out = graph.execute(&pages, &plan, input())?;
        let mut observed = vec![0; candidate_out.bytes()];
        let mut expected = vec![0; eager.bytes()];
        candidate_out.read(0, &mut observed)?;
        eager.read(0, &mut expected)?;
        let pointer = candidate_out.ptr() as usize;
        if observed != expected
            || observed.iter().all(|byte| *byte == 0)
            || previous.as_ref().is_some_and(|bytes| *bytes == observed)
        {
            return Err(format!("C128 probe output mismatch or stale replay {replay}").into());
        }
        let (observed_swa, observed_c128) = graph.read_cache_witness()?;
        let (expected_swa, expected_c128) = control.read_c128_cache_witness()?;
        if observed_swa != expected_swa
            || observed_c128 != expected_c128
            || observed_swa.iter().all(|byte| *byte == 0)
            || observed_c128.iter().all(|byte| *byte == 0)
        {
            return Err(format!("C128 probe packed cache mismatch at replay {replay}").into());
        }
        let seal = |variant: &str, kind: &str, bytes: &[u8], keep: bool| -> R<String> {
            let name = format!("replay-{replay}-{variant}-{kind}.bin");
            let path = output.join(if keep { name } else { format!(".{name}") });
            let sha = hex_digest(&path, bytes)?;
            if !keep {
                std::fs::remove_file(path)?;
            }
            Ok(sha)
        };
        let output_sha = seal("candidate", "output", &observed, true)?;
        let eager_output_sha = seal("eager", "output", &expected, true)?;
        let swa_sha = seal("candidate", "swa", &observed_swa, false)?;
        let eager_swa_sha = seal("eager", "swa", &expected_swa, false)?;
        let c128_sha = seal("candidate", "c128", &observed_c128, false)?;
        let eager_c128_sha = seal("eager", "c128", &expected_c128, false)?;
        replay_receipts.push(json!({
            "step": replay, "positions": spans.iter().map(|span| span.positions.start).collect::<Vec<_>>(),
            "rollover": rollover,
            "output_bytes": observed.len(), "swa_bytes": observed_swa.len(), "c128_bytes": observed_c128.len(),
            "output_sha256": output_sha, "eager_output_sha256": eager_output_sha,
            "swa_sha256": swa_sha, "eager_swa_sha256": eager_swa_sha,
            "c128_sha256": c128_sha, "eager_c128_sha256": eager_c128_sha,
            "output_address": pointer, "output_exact": true, "swa_exact": true, "c128_exact": true,
        }));
        previous = Some(observed);
        commit(&mut pages, &mut scheduler, &plan)?;
        if replay_receipts.len() == STEPS {
            break;
        }
    }
    drop(graph);
    let receipt = json!({"status":"NATIVE_C128_RESIDENT_GRAPH_RUST_PASS", "visible_device":gpu,
        "device":0, "layer":0, "context":CONTEXT, "batch":ROWS,
        "graph_destroyed":true, "synthetic_history":true, "replays":replay_receipts});
    println!("{}", serde_json::to_string(&receipt)?);
    Ok(())
}
