//! Bounded first-divergence trace for the frozen C256 W4A4 short fixture.
use super::{DeviceBuf, Result};
use crate::pro_schedule::{SequenceSpan, StepId};
use ring::digest::{digest, SHA256};
use serde_json::{json, Value};
use std::{
    cell::RefCell,
    fs::{File, OpenOptions},
    io::Write,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};

const DIAGNOSTIC_ENV: &str = "PRO_R1_NATIVE_W4A4_PARITY_TRACE";
const LAYERS: usize = 61;
const STEPS_PER_ARM: usize = 4;
const EARLY_DETAIL_LAYERS: usize = 4;
const FIRST_STEP_DETAIL_LAYERS: [usize; 2] = [6, 54];
const DETAILED_LAYER_CAPTURES: usize =
    STEPS_PER_ARM * EARLY_DETAIL_LAYERS + FIRST_STEP_DETAIL_LAYERS.len();
const MAX_EXTRA_STAGES_PER_DETAILED_LAYER: usize = 26;
const FINAL_STAGES: usize = 2;
const MAX_RECORDS_PER_ARM: usize =
    STEPS_PER_ARM * LAYERS * 2
    + DETAILED_LAYER_CAPTURES * MAX_EXTRA_STAGES_PER_DETAILED_LAYER
    + FINAL_STAGES;
const MAX_RECORDS: usize = 2 * MAX_RECORDS_PER_ARM;
const MAX_ROW_BYTES: usize = 129280 * 4;
const MAX_LINE_BYTES: usize = 1536;
const MAX_SIDECAR_BYTES: usize = MAX_RECORDS * MAX_LINE_BYTES;
// The frozen prefix is at most four positions. A fully detailed layer retains
// up to 699343 bytes, including both boundaries, three Q rows and its cache.
const MAX_DETAILED_LAYER_BYTES: usize = 700_000;
const MAX_RETAINED_BYTES: usize =
    DETAILED_LAYER_CAPTURES * MAX_DETAILED_LAYER_BYTES + 7168 * 2 + MAX_ROW_BYTES;
const MAX_DIFF_BYTES: usize = 16;
static ENABLED: AtomicBool = AtomicBool::new(false);

thread_local! {
    static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

struct Trace {
    output: File,
    rank: usize,
    step: Option<StepId>,
    layer: usize,
    row: usize,
    identity: Value,
    records: usize,
    output_bytes: usize,
    retained_bytes: usize,
    baseline: std::collections::BTreeMap<(u64, usize, &'static str), (String, Option<Vec<u8>>)>,
}

pub(super) fn open(root: &Path, rank: usize) -> Result<()> {
    if !matches!(rank, 5 | 6) {
        return Ok(());
    }
    if !root.is_absolute() || !root.is_dir() {
        return Err("Pro parity trace requires the existing absolute worker directory".into());
    }
    let output = OpenOptions::new().write(true).create_new(true)
        .open(root.join(format!("rank-{rank}-parity.jsonl")))?;
    TRACE.with_borrow_mut(|slot| {
        *slot = Some(Trace {
            output, rank, step: None, layer: 0, row: 0, identity: Value::Null,
            records: 0, output_bytes: 0, retained_bytes: 0,
            baseline: Default::default(),
        });
    });
    ENABLED.store(true, Ordering::Relaxed);
    Ok(())
}

pub(super) fn requested() -> Result<bool> {
    match std::env::var(DIAGNOSTIC_ENV).as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("0") => Ok(false),
        Ok("1") => Ok(true),
        _ => Err("Invalid Pro W4A4 parity trace selector".into()),
    }
}

pub(super) fn begin(
    step: StepId, tokens: &[i32], span: Option<&SequenceSpan>, untimed_common: bool,
) -> Result<()> {
    if !ENABLED.load(Ordering::Relaxed) {
        return Ok(());
    }
    TRACE.with_borrow_mut(|trace| -> Result<()> {
        let trace = trace.as_mut().ok_or("Pro parity trace has another thread owner")?;
        trace.step = None;
        if matches!(step.epoch, 1 | 4) && (1..=STEPS_PER_ARM as u64).contains(&step.ordinal) {
            let span = span.ok_or("Pro parity trace target span is absent")?;
            let position = (step.ordinal - 1) as usize;
            let first_token = 1200 + trace.rank as i32 * 16;
            if !untimed_common || tokens.len() != if step.epoch == 1 { 1 } else { 32 }
                || span.slot.index != 0 || span.slot.owner != trace.rank || span.slot.generation != 1
                || span.positions != (position..position + 1) || span.tokens != (0..1)
                || span.sample != (position == 3) || tokens.first() != Some(&(first_token + position as i32))
            {
                return Err("Pro parity trace work differs from the frozen B1/B32 fixture".into());
            }
            trace.step = Some(step);
            trace.identity = json!({"rank":trace.rank,"request":span.request,"slot":span.slot,
                "position":position,"token":tokens[0],"local_rows":tokens.len()});
        }
        Ok(())
    })
}

pub(super) fn layer(layer: usize) {
    if ENABLED.load(Ordering::Relaxed) {
        TRACE.with_borrow_mut(|trace| {
            if let Some(trace) = trace.as_mut() {
                trace.layer = layer;
                trace.row = 0;
            }
        });
    }
}

pub(super) fn select_row(row: usize) {
    if ENABLED.load(Ordering::Relaxed) {
        TRACE.with_borrow_mut(|trace| {
            if let Some(trace) = trace.as_mut() {
                trace.row = row;
            }
        });
    }
}

fn detail_layer(step: StepId, layer: usize) -> bool {
    layer < EARLY_DETAIL_LAYERS
        || (step.ordinal == 1 && FIRST_STEP_DETAIL_LAYERS.contains(&layer))
}

fn selected(trace: &Trace, detailed: bool) -> bool {
    trace.step.is_some_and(|step| trace.row == 0 && (!detailed || detail_layer(step, trace.layer)))
}

pub(super) fn detailed() -> bool {
    ENABLED.load(Ordering::Relaxed)
        && TRACE.with_borrow(|trace| trace.as_ref().is_some_and(|trace| selected(trace, true)))
}

fn diff(base: &[u8], bytes: &[u8]) -> Value {
    let mut count = 0;
    let mut first = Vec::new();
    for (index, (&left, &right)) in base.iter().zip(bytes).enumerate() {
        if left != right {
            count += 1;
            if first.len() < MAX_DIFF_BYTES {
                first.push((index, left, right));
            }
        }
    }
    json!({"count":count + base.len().abs_diff(bytes.len()),"first":first})
}

fn top8(bytes: &[u8]) -> Result<Vec<(usize, u32)>> {
    let mut top = Vec::<(usize, u32)>::with_capacity(8);
    for (id, word) in bytes.chunks_exact(4).enumerate() {
        let bits = u32::from_le_bytes(word.try_into()?);
        let value = f32::from_bits(bits);
        if !value.is_finite() {
            return Err("Pro parity trace found nonfinite logits".into());
        }
        let index = top.partition_point(|&(_, prior)| f32::from_bits(prior) >= value);
        if index < 8 {
            if top.len() == 8 {
                top.pop();
            }
            top.insert(index, (id, bits));
        }
    }
    Ok(top)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn record(trace: &mut Trace, name: &'static str, bytes: Vec<u8>, metadata: Value) -> Result<()> {
    if bytes.len() > MAX_ROW_BYTES {
        return Err("Pro parity trace exceeded its row byte budget".into());
    }
    if trace.records >= MAX_RECORDS {
        return Err("Pro parity trace exceeded its paired record budget".into());
    }
    let step = trace.step.ok_or("Pro parity trace has no active step")?;
    let key = (step.ordinal, trace.layer, name);
    let sha = hex(digest(&SHA256, &bytes).as_ref());
    let mut row = json!({
        "step":step,"layer":trace.layer,"stage":name,"bytes":bytes.len(),
        "sha256":sha,"identity":trace.identity,"metadata":metadata,
    });
    let ranked = (name == "logits").then(|| top8(&bytes)).transpose()?;
    if let Some(top) = &ranked {
        row["top8"] = json!(top);
    }
    if matches!(name, "route_ids" | "route_weights") {
        let words = bytes.chunks_exact(4)
            .map(|word| word.try_into().map(u32::from_le_bytes))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        row["words"] = json!(words);
    }
    if step.epoch == 1 {
        if trace.baseline.len() >= MAX_RECORDS_PER_ARM {
            return Err("Pro parity trace exceeded its baseline record budget".into());
        }
        let retain = (detail_layer(step, trace.layer) || matches!(name, "logits" | "head_input"))
            .then_some(bytes);
        trace.retained_bytes += retain.as_ref().map_or(0, Vec::len);
        if trace.retained_bytes > MAX_RETAINED_BYTES {
            return Err("Pro parity trace exceeded its bounded in-memory baseline".into());
        }
        if trace.baseline.insert(key, (sha, retain)).is_some() {
            return Err("Pro parity trace stage was captured twice".into());
        }
    } else {
        let (base_sha, base) = trace.baseline.remove(&key).ok_or("Pro parity trace baseline stage is absent")?;
        row["baseline_match"] = json!(base_sha == sha);
        if let Some(base) = base {
            trace.retained_bytes -= base.len();
            row["byte_diff"] = diff(&base, &bytes);
            if let Some(top) = &ranked {
                let cross = |ids: &[(usize, u32)], values: &[u8]| -> Result<Vec<(usize, u32)>> {
                    ids.iter().map(|&(id, _)| Ok((id,
                        u32::from_le_bytes(values[id * 4..id * 4 + 4].try_into()?),
                    ))).collect()
                };
                row["baseline_top8_in_candidate"] = json!(cross(&top8(&base)?, &bytes)?);
                row["candidate_top8_in_baseline"] = json!(cross(top, &base)?);
            }
        }
    }
    let mut line = serde_json::to_vec(&row)?;
    line.push(b'\n');
    if line.len() > MAX_LINE_BYTES || trace.output_bytes + line.len() > MAX_SIDECAR_BYTES {
        return Err("Pro parity trace exceeded its serialized byte budget".into());
    }
    trace.output.write_all(&line)?;
    trace.records += 1;
    trace.output_bytes += line.len();
    Ok(())
}

pub(super) fn row(name: &'static str, source: &DeviceBuf, bytes: usize, detail: bool) -> Result<()> {
    if !ENABLED.load(Ordering::Relaxed) {
        return Ok(());
    }
    TRACE.with_borrow_mut(|trace| {
        let Some(trace) = trace.as_mut().filter(|trace| selected(trace, detail)) else {
            return Ok(());
        };
        if bytes > MAX_ROW_BYTES || bytes > source.bytes() {
            return Err("Pro parity row exceeds its device owner".into());
        }
        let mut data = vec![0; bytes];
        source.read(0, &mut data)?;
        record(trace, name, data, Value::Null)
    })
}

pub(super) fn host(name: &'static str, bytes: Vec<u8>, metadata: Value) -> Result<()> {
    TRACE.with_borrow_mut(|trace| {
        let Some(trace) = trace.as_mut().filter(|trace| selected(trace, true)) else {
            return Ok(());
        };
        record(trace, name, bytes, metadata)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_differences_are_capped_and_count_all_changes() {
        let row = diff(&[0; 25], &[2; 27]);
        assert_eq!(row["count"], 27);
        assert_eq!(row["first"].as_array().unwrap().len(), 16);
    }

    #[test]
    fn top8_preserves_exact_bits_and_lowest_id_ties() {
        let logits = [0.0f32, -0.0, 2.0, -1.0, 2.0, 1.0, 1.0, 1.0, 1.0];
        let bytes: Vec<_> = logits.iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(top8(&bytes).unwrap(), vec![
            (2, 2.0f32.to_bits()), (4, 2.0f32.to_bits()),
            (5, 1.0f32.to_bits()), (6, 1.0f32.to_bits()), (7, 1.0f32.to_bits()), (8, 1.0f32.to_bits()),
            (0, 0.0f32.to_bits()), (1, (-0.0f32).to_bits()),
        ]);
    }

    #[test]
    fn complete_two_arm_capture_fits_all_bounds() -> Result<()> {
        // Optional projection and extra-cache stages are included on every
        // detailed layer to exercise the upper bound, even at short positions.
        let details = [
            ("attn_pre", 14336), ("attn_hidden", 14336), ("query", 131072),
            ("swa_projection", 1024), ("compressed_projection", 1024),
            ("c4_logical_ids", 4), ("packed_query", 131072),
            ("packed_swa_projection", 1024), ("swa_cache", 4 * 583),
            ("extra_cache", 583), ("flashmla_lse", 512), ("flashmla_bf16", 131072),
            ("attention_residual", 57344), ("ffn_pre", 14336), ("ffn_hidden", 14336),
            ("route_logits", 1536), ("route_ids", 24), ("route_weights", 24),
            ("routed_bf16", 14336), ("shared_quant_scales", 56), ("shared_quant_codes", 7168),
            ("shared_gate", 6144), ("shared_up", 6144), ("shared_swiglu", 6144),
            ("shared_bf16", 14336), ("combined_bf16", 14336),
        ];
        assert_eq!(details.len(), MAX_EXTRA_STAGES_PER_DETAILED_LAYER);
        let layer_bytes = details.iter().map(|&(_, bytes)| bytes).sum::<usize>() + 2 * 57344;
        assert_eq!(layer_bytes, 699343);
        assert!(layer_bytes <= MAX_DETAILED_LAYER_BYTES);

        let rank = 5;
        let root = std::env::temp_dir().join(format!("dsv4-parity-budget-{}", std::process::id()));
        std::fs::create_dir(&root)?;
        let path = root.join(format!("rank-{rank}-parity.jsonl"));
        let tested = std::thread::spawn(move || {
            let result = (|| -> Result<()> {
                open(&root, rank)?;
                let fixture: Value = serde_json::from_str(include_str!(
                    "../../tests/fixtures/native-w4a4-parity-replay.json"
                ))?;
                let plans = fixture["plans"].as_array().ok_or("fixture plans are absent")?;
                assert_eq!(plans.len(), STEPS_PER_ARM * 2);
                for entry in plans {
                    let step: StepId = serde_json::from_value(entry["plan"]["id"].clone())?;
                    let batch = &entry["plan"]["ranks"][rank];
                    let tokens: Vec<i32> = serde_json::from_value(batch["tokens"].clone())?;
                    let span: SequenceSpan = serde_json::from_value(batch["sequences"][0].clone())?;
                    begin(step, &tokens, Some(&span), true)?;
                    let capture = |stage, size| {
                        TRACE.with_borrow_mut(|trace| {
                            let trace = trace.as_mut().expect("parity trace");
                            let mut bytes = vec![0; size];
                            if step.epoch == 4 {
                                for byte in bytes.iter_mut().rev().take(MAX_DIFF_BYTES) {
                                    *byte = 254;
                                }
                            }
                            let metadata = match stage {
                                "swa_cache" => json!({"physical_ids":[100000,100001,100002,100003]}),
                                "extra_cache" => json!({"physical_ids":[100000]}),
                                "c4_logical_ids" => json!({"ids":[0]}),
                                "shared_quant_scales" => json!({"bucket":32}),
                                _ => Value::Null,
                            };
                            record(trace, stage, bytes, metadata)
                        })
                    };
                    for block in 0..LAYERS {
                        layer(block);
                        capture("layer_in", 57344)?;
                        if detailed() {
                            for (stage, bytes) in details {
                                capture(stage, bytes)?;
                            }
                        }
                        capture("layer_out", 57344)?;
                    }
                    if step.ordinal == STEPS_PER_ARM as u64 {
                        layer(LAYERS);
                        capture("head_input", 14336)?;
                        capture("logits", MAX_ROW_BYTES)?;
                    }
                    TRACE.with_borrow(|trace| {
                        let trace = trace.as_ref().expect("parity trace");
                        if step.epoch == 1 && step.ordinal == STEPS_PER_ARM as u64 {
                            assert_eq!(trace.records, MAX_RECORDS_PER_ARM);
                            assert_eq!(trace.retained_bytes, 13_119_630);
                        } else if step.epoch == 4 && step.ordinal == STEPS_PER_ARM as u64 {
                            assert_eq!(trace.records, MAX_RECORDS);
                            assert!(trace.baseline.is_empty());
                            assert_eq!(trace.retained_bytes, 0);
                            assert!(trace.output_bytes <= MAX_SIDECAR_BYTES);
                        }
                    });
                }
                Ok(())
            })();
            TRACE.with_borrow_mut(|trace| *trace = None);
            ENABLED.store(false, Ordering::Relaxed);
            result.map_err(|error| error.to_string())
        }).join().expect("fake capture worker should finish");
        let observed = std::fs::read(&path)?;
        std::fs::remove_file(&path)?;
        std::fs::remove_dir(path.parent().expect("trace directory"))?;
        tested?;
        assert_eq!(observed.iter().filter(|&&byte| byte == b'\n').count(), MAX_RECORDS);
        assert_eq!(MAX_RECORDS, 1916);
        Ok(())
    }
}
