//! One excluded warm-up observation of the existing width-32 sampler owners.

use super::super::BatchProbeRequest;
use crate::decode40::decode_scheduler::DecodeRow;
use crate::layer0::Buffer;
use serde_json::{Value, json};
use std::cell::RefCell;
use std::io::Write;
use std::path::Path;

const WIDTH: usize = 32;
const PROMPT: usize = 8192;
const VOCAB: usize = 129_280;
const PARAMETER_BYTES: usize = 4 + 8 + 4 + 4 + 4;

struct Row {
    row: usize,
    request: usize,
    slot: usize,
    prediction: usize,
    previous_token: usize,
    prefix_sha256: String,
    seed: u64,
}

#[derive(Default)]
struct Capture {
    selection: Vec<Row>,
    captured: Vec<(Value, Vec<u8>)>,
    first_error: Option<String>,
    observed_d2h_bytes: u64,
    trajectory: Trajectory,
}

thread_local! { static CAPTURE: RefCell<Option<Capture>> = const { RefCell::new(None) }; }

pub(super) struct WarmScope(bool);

impl WarmScope {
    pub(super) fn start(enabled: bool) -> Self {
        if enabled {
            let mut capture = Capture::default();
            capture.trajectory.allocate();
            CAPTURE.with(|slot| assert!(slot.replace(Some(capture)).is_none()));
        }
        Self(enabled)
    }

    pub(super) fn finish(mut self) -> Option<Samples> {
        if !self.0 { return None; }
        self.0 = false;
        CAPTURE.with(|slot| slot.take()).map(|capture| Samples { capture })
    }
}

impl Drop for WarmScope {
    fn drop(&mut self) {
        if self.0 { CAPTURE.with(|slot| { slot.take(); }); }
    }
}

fn target(request: usize, position: usize) -> Option<usize> {
    let prediction = position.checked_sub(PROMPT)?.checked_add(1)?;
    (request < 2 && matches!(prediction, 862 | 863)).then_some(prediction)
}

pub(super) fn select(rows: &[DecodeRow], requests: &[BatchProbeRequest], seeds: &[u64]) {
    CAPTURE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(capture) = slot.as_mut() else { return; };
        capture.selection.clear();
        capture.trajectory.selected.clear();
        for (row, (decoded, &seed)) in rows.iter().zip(seeds).enumerate() {
            let Some(prediction) = decoded.position.checked_sub(PROMPT).and_then(|value| value.checked_add(1)) else { continue; };
            if decoded.request >= 2 || (!matches!(prediction, 171 | 172)
                && target(decoded.request, decoded.position).is_none()) { continue; }
            let ids = &requests[decoded.request].ids;
            if rows.len() != WIDTH || ids.len() != decoded.position + 1 || ids.len() != PROMPT + prediction {
                capture.first_error.get_or_insert("Observed target does not have its original width-32 consumed history".into());
                continue;
            }
            let prefix: Vec<u8> = ids[PROMPT..].iter().flat_map(|&id| (id as u32).to_le_bytes()).collect();
            let item = Row { row, request: decoded.request, slot: decoded.slot, prediction,
                seed, previous_token: ids[decoded.position], prefix_sha256: crate::tapio::sha256_hex(&prefix) };
            if target(item.request, decoded.position).is_some() {
                capture.selection.push(item);
            } else {
                capture.trajectory.selected.push(item);
            }
        }
    });
}

fn word<const SIZE: usize>(buffer: &Buffer, row: usize) -> Result<[u8; SIZE], String> {
    buffer.download_at(row * SIZE, SIZE)?.try_into().map_err(|_| "Sampler parameter D2H length changed".into())
}

pub(in crate::decode40) fn record_after_id_barrier(
    logits: &Buffer, positions: &Buffer, seeds: &Buffer, temperatures: &Buffer,
    top_ps: &Buffer, top_ks: &Buffer, sampled: &[usize],
) {
    CAPTURE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(capture) = slot.as_mut() else { return; };
        let rows = std::mem::take(&mut capture.selection);
        for row in rows {
            let before = crate::cudamem::transfer_stats().d2h_bytes;
            let result = (|| -> Result<(Value, Vec<u8>), String> {
                if crate::cudamem::capture_active() || logits.shape != [WIDTH, VOCAB] || sampled.len() != WIDTH {
                    return Err("The diagnostic cannot read an active capture or different sampler geometry".into());
                }
                if [logits, positions, seeds, temperatures, top_ps, top_ks].iter().any(|buffer| !buffer.is_device()) {
                    return Err("The diagnostic requires the actual device sampler input owners".into());
                }
                let position = i32::from_le_bytes(word(positions, row.row)?);
                let device_seed = u64::from_le_bytes(word(seeds, row.row)?);
                let temperature_bits = u32::from_le_bytes(word(temperatures, row.row)?);
                let top_p_bits = u32::from_le_bytes(word(top_ps, row.row)?);
                let top_k = i32::from_le_bytes(word(top_ks, row.row)?);
                let bytes = logits.download_at(row.row * VOCAB * 4, VOCAB * 4)?;
                let detail = json!({
                    "request": row.request, "prediction": row.prediction, "metadata_row": row.row,
                    "sampler_row": row.row, "physical_slot": row.slot, "previous_token": row.previous_token,
                    "consumed_generated_prefix_le_i32_sha256": row.prefix_sha256,
                    "original_seed": row.seed, "sample_position": position, "sample_seed": device_seed,
                    "temperature_f32_bits": temperature_bits, "top_p_f32_bits": top_p_bits, "top_k": top_k,
                    "seed_offset": 0, "native_sampled_token": sampled[row.row],
                    "capture_boundary": "after_original_native_sampler_id_download_outside_graph",
                    "sampler_parameter_d2h_bytes": PARAMETER_BYTES,
                    "seed_offset_basis": "original_native_sampler_literal",
                    "logits_dtype": "float32", "logits_shape": [WIDTH, VOCAB],
                    "logits_stride": [VOCAB, 1], "logits_sha256": crate::tapio::sha256_hex(&bytes),
                    "completion": "original_sampler_id_barrier_then_owned_buffer_readback",
                });
                Ok((detail, bytes))
            })();
            let observed_d2h = crate::cudamem::transfer_stats().d2h_bytes.saturating_sub(before);
            capture.observed_d2h_bytes = capture.observed_d2h_bytes.saturating_add(observed_d2h);
            match result {
                Ok((mut detail, bytes)) => {
                    detail["diagnostic_d2h_bytes"] = json!(observed_d2h);
                    if observed_d2h != (bytes.len() + PARAMETER_BYTES) as u64 {
                        capture.first_error.get_or_insert("Diagnostic transfer census differs from actual logits and parameter owners".into());
                    }
                    capture.captured.push((detail, bytes));
                }
                Err(error) => { capture.first_error.get_or_insert(error); }
            }
        }
    });
}

pub(super) struct Samples { capture: Capture }

impl Samples {
    // Called after both original cycles and the existing phase barrier. Any
    // observer failure is evidence for the diagnostic, not a new collective error.
    pub(super) fn persist(self, out: &Path) -> Result<Value, String> {
        let mut report = json!({"schema":"g1024-sampler-first-divergence-v1", "arm":"A", "rank":4,
            "cycle":0, "warmup_excluded":true, "wave":0, "pid":std::process::id(),
            "job_id":std::env::var("DS41F_RUN_ID").ok(), "status":"CAPTURED",
            "observer_error":self.capture.first_error, "rows":[]});
        match self.capture.trajectory.persist(out) {
            Ok(rows) => { report["persistent_head_rows"] = json!(rows); }
            Err(error) => { report["persistent_head_error"] = json!(error); }
        }
        let captured = self.capture.captured;
        report["diagnostic_d2h"] = json!({
            "logits_bytes_of_completed_rows": captured.iter().map(|(_, bytes)| bytes.len()).sum::<usize>(),
            "sampler_parameter_bytes_of_completed_rows": PARAMETER_BYTES * captured.len(),
            "observed_total_bytes": self.capture.observed_d2h_bytes,
            "scope": "extra_after_the_original_id_barrier_in_the_excluded_warmup",
        });
        let keys: std::collections::BTreeSet<_> = captured.iter().map(|(row, _)| {
            (row["request"].as_u64(), row["prediction"].as_u64())
        }).collect();
        if report["observer_error"] != Value::Null || report.get("persistent_head_error").is_some()
            || captured.len() != 4 || keys.len() != 4 {
            report["status"] = json!("NO_READING");
        }
        for (mut row, bytes) in captured {
            let name = format!("g1024-sampler-r{}-p{}.f32", row["request"], row["prediction"]);
            let path = out.join(&name);
            let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(path).map_err(|e| e.to_string())?;
            file.write_all(&bytes).map_err(|e| e.to_string())?;
            row["logits_file"] = json!(name);
            row["logits_bytes"] = json!(bytes.len());
            report["rows"].as_array_mut().expect("diagnostic rows").push(row);
        }
        Ok(report)
    }
}

// Copy the four nearby head rows asynchronously before the existing sampled-ID barrier.
const TRAJECTORY_RING: usize = 2;
const FP32_ROW_BYTES: usize = VOCAB * size_of::<f32>();
const OPERAND_BYTES: [usize; 6] = [FP32_ROW_BYTES, 4, 8, 4, 4, 4];

fn operand_offset(row: usize, row_bytes: usize, total_bytes: usize) -> Option<usize> {
    let offset = row.checked_mul(row_bytes)?;
    (offset.checked_add(row_bytes)? <= total_bytes).then_some(offset)
}

struct PinnedRow {
    host: [*mut std::ffi::c_void; 6],
    event: *mut std::ffi::c_void,
    pending: Option<Row>,
    complete_copy_enqueued: bool,
}

impl PinnedRow {
    fn allocate() -> Result<Self, String> {
        let mut slot = Self { host: [std::ptr::null_mut(); 6], event: crate::cudamem::event_new()?,
            pending: None, complete_copy_enqueued: false };
        for (pointer, size) in slot.host.iter_mut().zip(OPERAND_BYTES) {
            *pointer = crate::cudamem::host_alloc(size)?;
        }
        Ok(slot)
    }

    fn enqueue(&mut self, row: Row, operands: [&Buffer; 6], stream: *mut std::ffi::c_void) -> Result<(), String> {
        self.complete_copy_enqueued = false;
        self.pending = Some(row);
        let index = self.pending.as_ref().ok_or("Missing queued sampler row")?.row;
        for ((operand, size), destination) in operands.into_iter().zip(OPERAND_BYTES).zip(self.host) {
            let source_offset = operand_offset(index, size, operand.bytes_len())
                .ok_or("Sampler operand row offset is outside the device owner")?;
            if !operand.is_device() || !operand.is_contiguous() || operand.tensor.data.is_null() {
                return Err("Selected sampler operand is outside its real device owner".into());
            }
            crate::cudamem::d2h_async(
                destination,
                operand.tensor.data.cast::<u8>().wrapping_add(source_offset).cast(),
                size,
                stream,
            )?;
        }
        crate::cudamem::event_record(self.event, stream)?;
        self.complete_copy_enqueued = true;
        Ok(())
    }

    fn complete(&mut self, sampled: &[usize]) -> Result<(Value, &[u8]), String> {
        if !self.complete_copy_enqueued || !crate::cudamem::event_query(self.event)? {
            return Err("Sampler trajectory event was not proven complete by the original ID barrier".into());
        }
        let row = self.pending.take().ok_or("Missing pending sampler trajectory row")?;
        let token = sampled.get(row.row).ok_or("Missing original sampler ID for observed row")?;
        // The same-stream CUDA event proves every byte was delivered to this allocation.
        let bytes = |index: usize| unsafe { std::slice::from_raw_parts(self.host[index].cast::<u8>(), OPERAND_BYTES[index]) };
        let position = i32::from_le_bytes(bytes(1).try_into().unwrap());
        let seed = u64::from_le_bytes(bytes(2).try_into().unwrap());
        let temperature = u32::from_le_bytes(bytes(3).try_into().unwrap());
        let top_p = u32::from_le_bytes(bytes(4).try_into().unwrap());
        let top_k = i32::from_le_bytes(bytes(5).try_into().unwrap());
        if (position, seed, temperature, top_p, top_k) != (
            (PROMPT + row.prediction) as i32, row.seed, 1e-5_f32.to_bits(), 1.0_f32.to_bits(), -1,
        ) {
            return Err("Actual sampler trajectory arguments disagree with the selected request".into());
        }
        Ok((json!({"request":row.request, "prediction":row.prediction, "metadata_row":row.row,
            "physical_slot":row.slot, "previous_token":row.previous_token,
            "consumed_generated_prefix_le_i32_sha256":row.prefix_sha256,
            "sample_seed":seed, "sample_position":position, "temperature_f32_bits":temperature,
            "top_p_f32_bits":top_p, "top_k":top_k, "seed_offset":0, "native_sampled_token":token,
            "logits_bytes":FP32_ROW_BYTES, "logits_sha256":crate::tapio::sha256_hex(bytes(0)),
            "completion":"same_stream_event_query_after_original_id_download"}), bytes(0)))
    }
}

impl Drop for PinnedRow {
    fn drop(&mut self) {
        // On an original ID error there is no completion witness. The bounded
        // pinned allocation and event then remain owned by the rank process.
        if self.pending.is_none() {
            crate::cudamem::event_free(self.event);
            for pointer in self.host.into_iter().filter(|pointer| !pointer.is_null()) {
                let _ = crate::cudamem::host_free(pointer);
            }
        }
    }
}

#[derive(Default)]
struct Trajectory {
    selected: Vec<Row>,
    ring: Vec<PinnedRow>,
    rows: std::collections::BTreeMap<(usize, usize), (Value, Vec<u8>)>,
    error: Option<String>,
    original_id_barrier_pending: bool,
}

impl Trajectory {
    fn allocate(&mut self) {
        for _ in 0..TRAJECTORY_RING {
            match PinnedRow::allocate() {
                Ok(slot) => self.ring.push(slot),
                Err(error) => { self.error = Some(error); break; }
            }
        }
    }

    fn enqueue(&mut self, operands: [&Buffer; 6]) {
        let selected = std::mem::take(&mut self.selected);
        if selected.is_empty() || self.error.is_some() { return; }
        let stream = crate::cudamem::copy_stream();
        if stream.is_null() || stream != ds41f_shim::stream::current()
            || crate::cudamem::capture_active() || self.ring.iter().any(|slot| slot.pending.is_some())
            || operands[0].dtype != ds41f_sys::abi::dtype::F32 || operands[0].shape.len() != 2
            || operands[0].shape != [WIDTH, VOCAB]
            || selected.iter().any(|row| row.row >= WIDTH || !matches!(row.prediction, 171 | 172))
            || selected.len() > self.ring.len()
        {
            self.error = Some("Sampler trajectory did not reach the bounded original stream and row geometry".into());
            return;
        }
        self.original_id_barrier_pending = true;
        for (slot, row) in self.ring.iter_mut().zip(selected) {
            if let Err(error) = slot.enqueue(row, operands, stream) {
                self.error = Some(error);
                break;
            }
        }
    }

    fn complete(&mut self, sampled: &[usize]) {
        if !std::mem::take(&mut self.original_id_barrier_pending) { return; }
        for slot in self.ring.iter_mut().filter(|slot| slot.pending.is_some()) {
            match slot.complete(sampled) {
                Ok((row, bytes)) => {
                    let key = (row["request"].as_u64().unwrap() as usize, row["prediction"].as_u64().unwrap() as usize);
                    if self.error.is_some() { continue; }
                    if self.rows.len() >= 4 || self.rows.contains_key(&key) {
                        self.error = Some("Duplicate or excess persistent-observation head row".into());
                    } else {
                        self.rows.insert(key, (row,bytes.to_vec()));
                    }
                }
                Err(error) => { self.error.get_or_insert(error); }
            }
        }
    }

    fn persist(self, out: &Path) -> Result<Vec<Value>, String> {
        let exact = self.rows.keys().copied().eq((0..2).flat_map(|request| [171,172].map(move |p| (request,p))));
        if let Some(error) = self.error.as_deref() {
            return Err(error.into());
        }
        if !exact || self.ring.iter().any(|slot| slot.pending.is_some()) {
            return Err("The original paired p171/p172 FP32 rows did not pass the ID barrier".into());
        }
        let mut report = Vec::new();
        for ((request, prediction), (row, bytes)) in self.rows.iter() {
            let name = format!("g1024-sampler-r{request}-p{prediction}.f32");
            let mut file = std::fs::OpenOptions::new().write(true).create_new(true)
                .open(out.join(&name)).map_err(|e| e.to_string())?;
            file.write_all(bytes).map_err(|e| e.to_string())?;
            let mut row = row.clone();
            row["logits_file"] = json!(name);
            report.push(row);
        }
        Ok(report)
    }
}

pub(in crate::decode40) fn enqueue_prior_trajectory(operands: [&Buffer; 6]) {
    CAPTURE.with(|slot| {
        if let Some(capture) = slot.borrow_mut().as_mut() { capture.trajectory.enqueue(operands); }
    });
}

pub(in crate::decode40) fn complete_prior_trajectory(sampled: &[usize]) {
    CAPTURE.with(|slot| {
        if let Some(capture) = slot.borrow_mut().as_mut() { capture.trajectory.complete(sampled); }
    });
}

#[cfg(test)]
mod trajectory_tests {
    use super::*;
    use crate::cudamem::fake;
    use ds41f_sys::abi::dtype;

    #[test]
    fn g1024_observer_never_rebinds_a_late_event() {
        let _guard = fake::enter_device();
        let _stream = ds41f_shim::stream::install(std::ptr::dangling_mut()).unwrap();
        let mut slot = PinnedRow::allocate().unwrap();
        let logits = Buffer::from_bytes(&[1,VOCAB], dtype::F32, vec![7;FP32_ROW_BYTES]);
        let position = Buffer::from_bytes(&[1], dtype::I32, 8363_i32.to_le_bytes());
        let seed = Buffer::from_bytes(&[1,8], dtype::U8, 555_u64.to_le_bytes());
        let temp = Buffer::from_bytes(&[1], dtype::F32, 1e-5_f32.to_le_bytes());
        let top_p = Buffer::from_bytes(&[1], dtype::F32, 1.0_f32.to_le_bytes());
        let top_k = Buffer::from_bytes(&[1], dtype::I32, (-1_i32).to_le_bytes());
        let row = Row { row:0, request:1, slot:4, prediction:171, previous_token:539,
                        prefix_sha256:crate::tapio::sha256_hex(&[]), seed:555 };
        let operands = [&logits,&position,&seed,&temp,&top_p,&top_k];
        assert_eq!(operand_offset(32, FP32_ROW_BYTES, 32 * FP32_ROW_BYTES), None);
        fake::defer_events(true);
        slot.enqueue(row,operands,crate::cudamem::copy_stream()).unwrap();
        assert!(slot.complete(&[77]).unwrap_err().contains("not proven complete"));
        assert!(slot.pending.is_some());
        fake::complete_events();
        let (captured, bytes) = slot.complete(&[77]).unwrap();
        assert_eq!(captured["prediction"],171);
        assert_eq!(captured["native_sampled_token"],77);
        assert!(bytes.iter().all(|byte| *byte == 7));
        fake::defer_events(false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1024_observer_targets_exactly_two_first_wave_requests_at_two_predictions() {
        for request in 0..64 {
            for prediction in 0..1024 {
                assert_eq!(target(request, PROMPT - 1 + prediction),
                           (request < 2 && matches!(prediction, 862 | 863)).then_some(prediction));
            }
        }
        let scope = WarmScope::start(true);
        assert!(std::thread::spawn(|| CAPTURE.with(|slot| slot.borrow().is_none())).join().unwrap());
        assert!(scope.finish().is_some());
        assert!(CAPTURE.with(|slot| slot.borrow().is_none()));
        drop(WarmScope::start(true));
        assert!(CAPTURE.with(|slot| slot.borrow().is_none()));
        assert!(WarmScope::start(false).finish().is_none());
    }
}
