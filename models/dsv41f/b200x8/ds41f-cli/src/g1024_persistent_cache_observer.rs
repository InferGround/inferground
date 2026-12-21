//! Read original graph-owned cache bytes at the excluded width-32 warmup tail.
use super::{BatchMetadata, BatchPosition, Buffer, DecodeBatchOutput, NativeDecodeBatch, cudamem};
use crate::decode40::decode_scheduler::DecodeRow;
use crate::layer0::StepGeometry;
use crate::tapio::sha256_hex;
use ds41f_sys::abi::dtype;
use serde_json::{Value, json};
use std::cell::RefCell;
use std::ffi::c_void;
use std::path::{Path, PathBuf};

const WIDTH: usize = 32;
const PROMPT: usize = 8192;
const PREDICTIONS: [usize; 2] = [171, 172];
const CACHE_BYTES: [usize; 2] = [20_316_368, 20_343_792];
const METADATA_BYTES: usize = 16_384;
const CAP: usize = 48 * 1024 * 1024;
const LOGITS_BYTES: usize = 8 * 129_280 * 4;
/// The original CA page stride of the main KV pages this observer reads (the index-K pages have
/// their own stride, `BatchSource::index_stride`).
const PAGE_STRIDE: usize = 114_048;

struct Target {
    row: usize,
    request: usize,
    slot: usize,
    position: usize,
    previous_token: usize,
    input_sha256: String,
    prefix_sha256: String,
    seed: u64,
}

struct Segment {
    source: *const c_void,
    destination: usize,
    bytes: usize,
}

struct Piece {
    source: usize,
    bytes: usize,
}

struct Group {
    family: &'static str,
    layer: usize,
    plane: &'static str,
    logical_start: usize,
    count: usize,
    row_bytes: usize,
}

struct MetadataCheck {
    destination: usize,
    bytes: Vec<u8>,
}

#[derive(Default)]
struct CopyPlan {
    segments: Vec<Segment>,
    groups: Vec<Value>,
    checks: Vec<MetadataCheck>,
    steps: Vec<Value>,
    bytes: usize,
}

impl CopyPlan {
    fn span(&mut self, buffer: &Buffer, offset: usize, bytes: usize) -> Result<(), String> {
        if !buffer.is_device() || !buffer.is_contiguous() || buffer.tensor.data.is_null()
            || bytes == 0 || offset.checked_add(bytes).is_none_or(|end| end > buffer.bytes_len())
        {
            return Err("Persistent observation exceeds the real device buffer".into());
        }
        let next = self.bytes.checked_add(bytes).ok_or("Persistent observation byte overflow")?;
        let source = buffer.address().checked_add(offset).ok_or("Persistent observation address overflow")?;
        self.segments.push(Segment { source: source as *const c_void, destination: self.bytes, bytes });
        self.bytes = next;
        Ok(())
    }

    fn group(
        &mut self, target: &Target, prediction: usize, group: Group,
        buffer: &Buffer, pieces: impl IntoIterator<Item = Piece>,
    ) -> Result<(), String> {
        let offset = self.bytes;
        for piece in pieces {
            self.span(buffer, piece.source, piece.bytes)?;
        }
        let bytes = self.bytes - offset;
        if bytes != group.count * group.row_bytes {
            return Err("Persistent observation group does not cover its full logical range".into());
        }
        self.groups.push(json!({
            "request":target.request, "prediction":prediction, "family":group.family, "layer":group.layer,
            "plane":group.plane, "logical_start":group.logical_start, "count":group.count,
            "row_bytes":group.row_bytes, "offset":offset, "bytes":bytes,
        }));
        Ok(())
    }

    fn i32_array(
        &mut self, buffer: &Buffer, row: usize, pitch: usize, expected: &[i32],
    ) -> Result<(), String> {
        if buffer.dtype != dtype::I32 || expected.len() > pitch {
            return Err("Unexpected original graph metadata descriptor".into());
        }
        let bytes: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
        let destination = self.bytes;
        self.span(buffer, row * pitch * size_of::<i32>(), bytes.len())?;
        self.checks.push(MetadataCheck { destination, bytes });
        Ok(())
    }

    fn input_token(&mut self, base: usize, row: usize, expected: usize) -> Result<(), String> {
        if row >= WIDTH || base == 0 || !base.is_multiple_of(size_of::<i32>()) {
            return Err("Missing original captured text input IDs binding".into());
        }
        let token = i32::try_from(expected).map_err(|_| "Original graph input token exceeds I32")?;
        let source = base.checked_add(row * size_of::<i32>()).ok_or("Original input token address overflow")?;
        self.segments.push(Segment {source:source as *const c_void,destination:self.bytes,bytes:size_of::<i32>()});
        self.checks.push(MetadataCheck {destination:self.bytes,bytes:token.to_le_bytes().to_vec()});
        self.bytes += size_of::<i32>();
        Ok(())
    }
}

fn ring_pieces(base: usize, pitch: usize, ring: usize, first: usize, count: usize) -> [Piece; 2] {
    let begin = first % ring;
    let leading = count.min(ring - begin);
    [
        Piece { source:base + begin * pitch, bytes:leading * pitch },
        Piece { source:base, bytes:(count - leading) * pitch },
    ]
}

fn page_pieces(
    pages: &[i32], page_rows: usize, stride: usize, count: usize, plane_offset: usize, row_bytes: usize,
) -> impl Iterator<Item = Piece> + '_ {
    pages.iter().enumerate().map(move |(logical, &physical)| Piece {
        source: physical as usize * stride + plane_offset,
        bytes: (count - logical * page_rows).min(page_rows) * row_bytes,
    })
}

fn prepare_plan(
    engine: &NativeDecodeBatch, metadata: &BatchMetadata, rows: &[BatchPosition],
    targets: &[Target], prediction: usize, owner: u64, sequence: u64, input_tokens: usize,
) -> Result<CopyPlan, String> {
    let context = PROMPT + prediction;
    let position = context - 1;
    let geometry = &engine.swa_geo;
    if rows.len() != WIDTH || targets.len() != 2 || owner == 0 || sequence == 0
        || engine.native_kv.is_none() || engine.placeholder_mask.is_some() || engine.historical.is_some()
        || engine.pages_per_slot != 72 || geometry.ring != 129 || geometry.window != 128
        || geometry.token_bytes != 528 || geometry.block_stride != 68_640 || engine.swa.len() != 40
        || engine.sources.keys().copied().ne([2, 8, 14, 20])
        || rows.iter().any(|r| r.position != position)
        || targets.iter().map(|r| r.request).ne([0, 1])
    {
        return Err("Original width-32 persistent cache owners do not match the approved geometry".into());
    }
    let roster: Vec<_> = rows.iter().map(|r| r.slot).collect();
    let mut plan = CopyPlan::default();
    // Device witness descriptors are added after the whole contiguous cache payload.
    let mut witnesses: Vec<(&Buffer, usize, usize, Vec<i32>)> = Vec::new();
    let swa_index = metadata.swa_index.indices();
    for target in targets {
        let row = rows.get(target.row).ok_or("Invalid selected original graph row")?;
        if (row.slot, row.position) != (target.slot, target.position) || row.slot >= WIDTH
            || metadata.positions.get(target.row).copied() != Some(position as i32)
        {
            return Err("Persistent observation request disagrees with original graph staging".into());
        }
        let state = row.slot;
        let swa_state = super::super::resident_graph::swa_seed_state_slot(geometry, state)?;
        let swa_first = context - geometry.window;
        let swa_indices = StepGeometry { seqlen_q: 1, seqlen_k:context }
            .index_row(swa_state, geometry.ring, geometry.window, 0);
        let swa_slot = (swa_state * geometry.ring + position % geometry.ring) as i32;
        if metadata.swa_slots.get(target.row) != Some(&swa_slot) {
            return Err("Persistent observation expected SWA store slot not staged".into());
        }
        for (layer, cache) in engine.swa.iter().enumerate() {
            if &cache.geo != geometry {
                return Err("Persistent observation SWA owner descriptor changed".into());
            }
            let pieces = ring_pieces(swa_state * geometry.block_stride, geometry.token_bytes,
                geometry.ring, swa_first, geometry.window);
            plan.group(target, prediction, Group { family:"swa", layer, plane:"record",
                logical_start:swa_first, count:geometry.window, row_bytes:528 },
                &cache.bytes, pieces.into_iter().filter(|p| p.bytes != 0))?;
        }
        let page_count = context.div_ceil(128);
        let first_page = row.slot * engine.pages_per_slot;
        let pages: Vec<_> = (first_page..first_page + page_count).map(|p| p as i32).collect();
        let mut ratios = serde_json::Map::new();
        for ratio in [1, 2] {
            let data = metadata.ratios.get(&ratio).ok_or("Original graph lacks its ratio metadata")?;
            let page_rows = 128 / ratio;
            let valid = context / ratio;
            let closing = context % ratio == 0;
            let row_index = position / ratio;
            let store_position = if closing { (row_index * ratio) as i32 } else { 0 };
            let store_slot = if closing { (first_page * page_rows + row_index) as i32 } else { -1 };
            let table_width = *data.paged.block_table.shape.get(1).ok_or("Original block table size missing")?;
            witnesses.extend([
                (&data.valid_lengths, target.row, 1, vec![valid as i32]),
                (&data.positions, target.row, 1, vec![store_position]),
                (&data.slots, target.row, 1, vec![store_slot]),
                (&data.paged.block_table, target.row, table_width, pages.clone()),
            ]);
            ratios.insert(ratio.to_string(), json!({"position":store_position,"slot":store_slot,"length":valid}));
        }
        for (&layer, source) in &engine.sources {
            let page_rows = 128 / source.ratio;
            let valid = context / source.ratio;
            if source.main.ratio != source.ratio || source.main.page != page_rows
                || source.main.block_stride != PAGE_STRIDE || source.main.num_blocks != 72 * WIDTH
                || source.index.shape != [source.main.num_blocks, source.index_stride()]
                || pages.len() != valid.div_ceil(page_rows)
            {
                return Err("Original CA/index-K owner has a different live page layout".into());
            }
            plan.group(target, prediction, Group {family:"ca",layer,plane:"record",
                logical_start:0,count:valid,row_bytes:288},
                &source.main.bytes, page_pieces(&pages, page_rows, PAGE_STRIDE, valid, 0, 288))?;
            for (plane, plane_offset, row_bytes) in [("values", 0, 64), ("scales", page_rows * 64, 4)] {
                plan.group(target, prediction, Group {family:"index_k",layer,plane,
                    logical_start:0,count:valid,row_bytes},
                    &source.index, page_pieces(&pages, page_rows, source.index_stride(), valid, plane_offset, row_bytes))?;
            }
            if source.ratio == 2 {
                let buffer = source.compressor.as_ref().ok_or("Original C2 persistent state missing")?;
                if buffer.shape != [WIDTH, 2, 2, 512] || buffer.dtype != dtype::F32 {
                    return Err("Original C2 persistent state shape changed".into());
                }
                for (plane_offset, plane) in ["score", "latent"].into_iter().enumerate() {
                    let pieces = (8362..=position).map(|absolute| Piece {
                        source:state * 8192 + absolute % 2 * 4096 + plane_offset * 2048,
                        bytes:2048,
                    });
                    plan.group(target, prediction, Group {family:"c2_state",layer,plane,
                        logical_start:8362,count:position - 8362 + 1,row_bytes:2048},buffer,pieces)?;
                }
            }
        }
        witnesses.extend([
            (&metadata.positions_device,target.row,1,vec![position as i32]),
            (&metadata.context_lengths,target.row,1,vec![context as i32]),
            (&metadata.state_ids,target.row,1,vec![state as i32]),
            (&metadata.swa_slots_device,target.row,1,vec![swa_slot]),
            (&swa_index,target.row,geometry.window,swa_indices),
        ]);
        let host_metadata = json!({
            "position":position, "context":context, "state_id":state, "swa_state_id":swa_state,
            "input_token":target.previous_token,
            "swa_store_slot":swa_slot,
            "swa_offset_len":[swa_state * geometry.ring + swa_first % geometry.ring,geometry.window],
            "block_table":pages, "ca":ratios,
        });
        plan.steps.push(json!({
            "request":target.request,"prediction":prediction,"position":position,"context":context,
            "request_id":target.request,"metadata_row":target.row,"previous_token":target.previous_token,
            "input_sha256":target.input_sha256,"original_seed":target.seed,"graph_owner":owner,
            "replay_sequence":sequence,"roster_slots":roster,"host_metadata":host_metadata,
            "consumed_generated_prefix_length":prediction,
            "consumed_generated_prefix_le_i32_sha256": target.prefix_sha256,
        }));
    }
    let frame = usize::from(prediction == 172);
    if plan.bytes != CACHE_BYTES[frame] || plan.groups.len() != 116 {
        return Err("Persistent observation live group census changed".into());
    }
    for (source, row, pitch, values) in witnesses {
        plan.i32_array(source,row,pitch,&values)?;
    }
    for target in targets {
        // CapturedText::copy_input stages exactly WIDTH i32 IDs starting at
        // device binding[1]. The original graph still owns it at this tail.
        plan.input_token(input_tokens,target.row,target.previous_token)?;
    }
    if plan.bytes - CACHE_BYTES[frame] > METADATA_BYTES {
        return Err("Persistent observation original metadata exceeds its bound".into());
    }
    Ok(plan)
}

struct Frame {
    host: *mut c_void,
    event: *mut c_void,
    plan: Option<CopyPlan>,
    in_flight: bool,
    event_enqueued: bool,
    complete: bool,
}

impl Frame {
    fn new(bytes: usize) -> Result<Self, String> {
        let event = cudamem::event_new()?;
        let mut frame = Self { host:std::ptr::null_mut(),event,plan:None,in_flight:false,
            event_enqueued:false,complete:false };
        frame.host = cudamem::host_alloc(bytes + METADATA_BYTES)?;
        Ok(frame)
    }

    fn enqueue(&mut self, stream: *mut c_void, plan: CopyPlan) -> Result<(), String> {
        if self.plan.is_some() || self.in_flight || self.complete {
            return Err("Repeated persistent observation frame".into());
        }
        self.plan = Some(plan);
        self.in_flight = true;
        for segment in &self.plan.as_ref().unwrap().segments {
            cudamem::d2h_async(self.host.cast::<u8>().wrapping_add(segment.destination).cast(),
                segment.source, segment.bytes, stream)?;
        }
        cudamem::event_record(self.event, stream)?;
        self.event_enqueued = true;
        Ok(())
    }

    fn acknowledge_original_barrier(&mut self) -> Result<(), String> {
        self.in_flight = false;
        if !self.event_enqueued || !cudamem::event_query(self.event)? {
            return Err("Persistent observation event was not proven complete at the original token barrier".into());
        }
        let plan = self.plan.as_mut().ok_or("Missing persistent observation copy plan")?;
        // SAFETY: allocated for this validated plan and the same-stream event has completed.
        let bytes = unsafe { std::slice::from_raw_parts(self.host.cast::<u8>(), plan.bytes) };
        for check in &plan.checks {
            if bytes[check.destination..check.destination + check.bytes.len()] != check.bytes {
                return Err(format!("Persistent observation original device metadata mismatch at byte {}", check.destination));
            }
        }
        for step in &mut plan.steps {
            step["device_metadata"] = step["host_metadata"].clone();
            step["device_metadata_d2h_verified"] = json!(true);
            step["completion_event_query"] = json!(true);
        }
        self.complete = true;
        Ok(())
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        if !self.in_flight {
            cudamem::event_free(self.event);
            if !self.host.is_null() {
                let _ = cudamem::host_free(self.host);
            }
        }
    }
}

#[derive(Default)]
struct Observation {
    out: PathBuf,
    targets: Vec<Target>,
    frames: Vec<Frame>,
    error: Option<String>,
}

thread_local! { static OBSERVATION: RefCell<Option<Observation>> = const { RefCell::new(None) }; }

pub(in crate::decode40) struct WarmScope(bool);

impl WarmScope {
    pub(in crate::decode40) fn start(enabled: bool, out: &Path) -> Self {
        if enabled {
            let mut state = Observation { out:out.to_owned(), ..Observation::default() };
            for bytes in CACHE_BYTES {
                match Frame::new(bytes) {
                    Ok(frame) => state.frames.push(frame),
                    Err(error) => { state.error = Some(error); break; }
                }
            }
            OBSERVATION.with(|cell| assert!(cell.replace(Some(state)).is_none()));
        }
        Self(enabled)
    }

    pub(in crate::decode40) fn finish(mut self) -> Option<Value> {
        if !self.0 { return None; }
        self.0 = false;
        OBSERVATION.with(|cell| cell.take()).map(|state| {
            state.persist().unwrap_or_else(|error| json!({"state":"NO_READING","error":error}))
        })
    }
}

impl Drop for WarmScope {
    fn drop(&mut self) {
        if self.0 { OBSERVATION.with(|cell| { cell.take(); }); }
    }
}

pub(in crate::decode40) fn select(
    rows: &[DecodeRow], seeds: &[u64],
    mut identity: impl FnMut(usize, usize) -> (usize, String, String),
) {
    OBSERVATION.with(|cell| {
        let mut cell = cell.borrow_mut();
        let Some(state) = cell.as_mut().filter(|state| state.error.is_none()) else { return; };
        state.targets.clear();
        for (row, (decoded, &seed)) in rows.iter().zip(seeds).enumerate() {
            if decoded.request >= 2 || !PREDICTIONS.contains(&(decoded.position + 1).saturating_sub(PROMPT)) {
                continue;
            }
            let (previous_token,input_sha256,prefix_sha256) = identity(decoded.request,decoded.position);
            state.targets.push(Target { row, request:decoded.request, slot:decoded.slot,
                position:decoded.position, previous_token,input_sha256,prefix_sha256,seed });
        }
        state.targets.sort_by_key(|target| target.request);
    });
}

/// Created after enqueue, while the original graph borrows every device source.
/// If the original fatal sampler path unwinds without acknowledging the barrier,
/// exit the rank without dropping any of those source owners or pinned buffers.
pub(super) struct PendingDma(Option<usize>);

pub(super) fn enqueue(
    engine: &NativeDecodeBatch, metadata: &BatchMetadata, rows: &[BatchPosition],
    witness: Option<super::GraphLaunchWitness>, sampler_present: bool, input_tokens: Option<usize>,
) -> PendingDma {
    OBSERVATION.with(|cell| {
        let mut cell = cell.borrow_mut();
        let Some(state) = cell.as_mut().filter(|state| state.error.is_none() && !state.targets.is_empty())
        else { return PendingDma(None); };
        let prediction = state.targets[0].position + 1 - PROMPT;
        let index = usize::from(prediction == 172);
        let stream = cudamem::copy_stream();
        let plan = (|| {
            let witness = witness.filter(|w| w.width == WIDTH).ok_or("Original width-32 graph witness is missing")?;
            if !sampler_present || stream.is_null() || stream != ds41f_shim::stream::current()
                || cudamem::capture_active()
            {
                return Err("Persistent observation must be outside capture on the original sampled stream".into());
            }
            prepare_plan(engine,metadata,rows,&state.targets,prediction,witness.owner,witness.sequence,
                input_tokens.ok_or("Missing original captured width-32 token owner")?)
        })();
        state.targets.clear();
        let frame = &mut state.frames[index];
        if let Err(error) = plan.and_then(|plan| frame.enqueue(stream,plan)) {
            state.error = Some(error);
        }
        PendingDma(frame.in_flight.then_some(index))
    })
}

impl PendingDma {
    pub(super) fn original_barrier(mut self, output: &DecodeBatchOutput) {
        let Some(index) = self.0.take() else { return; };
        OBSERVATION.with(|cell| {
            let mut cell = cell.borrow_mut();
            let state = cell.as_mut().expect("Active persistent observation state");
            let frame = &mut state.frames[index];
            let observed = frame.acknowledge_original_barrier().and_then(|()| {
                let DecodeBatchOutput::Tokens(tokens) = output else {
                    return Err("Original cache observation did not reach width-32 native sampler IDs".into());
                };
                if tokens.len() != WIDTH {
                    return Err("Original cache observation sampled ID width changed".into());
                }
                for step in &mut frame.plan.as_mut().unwrap().steps {
                    let row = step["metadata_row"].as_u64().ok_or("Missing original observation row")? as usize;
                    step["sampled_token"] = json!(tokens[row]);
                }
                Ok(())
            });
            if let Err(error) = observed {
                state.error.get_or_insert(error);
            }
        });
    }
}

impl Drop for PendingDma {
    fn drop(&mut self) {
        let Some(index) = self.0.take() else { return; };
        OBSERVATION.with(|cell| {
            let cell = cell.borrow();
            let state = cell.as_ref().expect("Original barrier failed during pending cache observation");
            let detail = json!({
                "state":"NO_READING","prediction":PREDICTIONS[index],
                "error":"Original sampler ID barrier failed with same-stream observation DMA possibly in flight",
                "enqueue_error":state.error,"owners_retired_at_rank_exit":true,
            });
            let outcome = write_new(&state.out.join("persistent-cache-fatal.json"), &detail.to_string().into_bytes());
            eprintln!("Persistent cache observation fatal: {detail}; failure receipt result: {outcome:?}");
        });
        std::process::exit(1);
    }
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<(), String> {
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(path)
        .map_err(|e| e.to_string())?;
    file.write_all(bytes).and_then(|()| file.flush()).map_err(|e| e.to_string())
}

impl Observation {
    fn persist(&self) -> Result<Value, String> {
        if let Some(error) = &self.error { return Err(error.clone()); }
        let cache_bytes = CACHE_BYTES.iter().sum::<usize>();
        if self.frames.len() != 2 || self.frames.iter().any(|frame| !frame.complete || frame.in_flight)
            || cache_bytes + LOGITS_BYTES + 2 * METADATA_BYTES > CAP
        {
            return Err("Persistent observation did not finish both original ID-barrier snapshots".into());
        }
        let mut contents = Vec::with_capacity(cache_bytes);
        let mut groups = Vec::new();
        let mut steps = Vec::new();
        for (frame, bytes) in self.frames.iter().zip(CACHE_BYTES) {
            let start = contents.len();
            // SAFETY: the bounded allocation was proven complete at the original barrier.
            let data = unsafe { std::slice::from_raw_parts(frame.host.cast::<u8>(), bytes) };
            let plan = frame.plan.as_ref().ok_or("Completed frame is missing its original copy plan")?;
            for mut group in plan.groups.iter().cloned() {
                let offset = group["offset"].as_u64().ok_or("Missing persistent logical group offset")? as usize;
                let bytes = group["bytes"].as_u64().ok_or("Missing persistent logical group length")? as usize;
                group["offset"] = json!(offset + start);
                group["sha256"] = json!(sha256_hex(&data[offset..offset + bytes]));
                groups.push(group);
            }
            contents.extend_from_slice(data);
            steps.extend(plan.steps.iter().cloned());
        }
        let evidence = json!({
            "state":"PERSISTENT_CACHE_OBSERVATION_CAPTURED","format_version":1,
            "job_id":std::env::var("DS41F_RUN_ID").ok(),"arm":"A","cycle":0,"wave":0,"warmup_excluded":true,
            "rank":4,"prompt":PROMPT,"output_tokens":1024,"width":WIDTH,"observer_error":Value::Null,
            "cache":{"file":"persistent-cache.bin","bytes":contents.len(),"sha256":sha256_hex(&contents)},
            "spans":groups,"steps":steps,
        });
        let manifest = serde_json::to_vec(&evidence).map_err(|e| e.to_string())?;
        if manifest.len() > 512 * 1024 || contents.len() + manifest.len() + LOGITS_BYTES > CAP {
            return Err("Persistent observation serialized evidence exceeds its fixed limit".into());
        }
        write_new(&self.out.join("persistent-cache.bin"), &contents)?;
        write_new(&self.out.join("persistent-cache.json"), &manifest)?;
        Ok(json!({
            "state":evidence["state"], "cache":{"bytes":contents.len(),"sha256":evidence["cache"]["sha256"]},
            "manifest":{"bytes":manifest.len(),"sha256":sha256_hex(&manifest)},
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1024_persistent_cache_active_geometry() {
        for (index, prediction) in PREDICTIONS.into_iter().enumerate() {
            let context = PROMPT + prediction;
            let sw = 2 * 40 * 128 * 528;
            let state = 2 * 3 * (context - 8362) * 2 * 2048;
            let pages = 2 * (context + 3 * (context / 2)) * (288 + 68);
            assert_eq!(CACHE_BYTES[index], sw + state + pages);
            let pieces = ring_pieces(68_640,528,129,context-128,128);
            assert_eq!(pieces[0].bytes + pieces[1].bytes, 128 * 528);
            let pages: Vec<i32> = (0..66).map(|n| n * 2).collect();
            for stride in [PAGE_STRIDE, crate::model40::index_k_page_stride_of(64, true)] {
                let c2 = page_pieces(&pages,64,stride,context/2,64*64,4).collect::<Vec<_>>();
                assert_eq!(c2.last().unwrap().source,130 * stride + 4096);
                assert_eq!(c2.last().unwrap().bytes, (context / 2 - 65 * 64) * 4);
            }
        }
    }

    #[test]
    fn g1024_persistent_cache_fake_dma_checks_actual_witness_bytes() {
        let _backend = crate::cudamem::fake::enter_device();
        let _stream = ds41f_shim::stream::install(std::ptr::dangling_mut()).unwrap();
        let source = Buffer::from_bytes(&[4],dtype::I32,[19_i32,21,7,17].into_iter()
            .flat_map(|val| val.to_le_bytes()).collect::<Vec<_>>());
        let mut plan = CopyPlan::default();
        assert!(plan.span(&source, source.bytes_len() - 1, 4).is_err());
        // The fake backend only accepts base pointers. Test interior pointer
        // planning separately, then execute the same copy operation at byte 0.
        plan.i32_array(&source,1,2,&[7,17]).unwrap();
        assert_eq!(plan.segments[0].source as usize, source.address() + 8);
        let mut plan = CopyPlan::default();
        plan.i32_array(&source,0,2,&[19,21]).unwrap();
        let mut frame = Frame::new(plan.bytes).unwrap();
        frame.enqueue(cudamem::copy_stream(),plan).unwrap();
        assert!(frame.in_flight && !frame.complete);
        frame.acknowledge_original_barrier().unwrap();
        assert!(!frame.in_flight && frame.complete);
        let mut plan = CopyPlan::default();
        plan.i32_array(&source,0,2,&[19,22]).unwrap();
        let mut wrong = Frame::new(plan.bytes).unwrap();
        wrong.enqueue(cudamem::copy_stream(),plan).unwrap();
        assert!(wrong.acknowledge_original_barrier().unwrap_err().contains("metadata mismatch"));
        assert!(!wrong.in_flight && !wrong.complete);
    }

    #[test]
    fn g1024_persistent_cache_missing_id_barrier_exits_with_evidence() {
        const CHILD: &str = "DS41F_G1024_CACHE_FATAL_FIXTURE";
        if let Some(dir) = std::env::var_os(CHILD) {
            OBSERVATION.with(|cell| cell.replace(Some(Observation {
                out:PathBuf::from(dir), error:Some("simulated partial enqueue".into()),
                ..Observation::default()
            })));
            drop(PendingDma(Some(0)));
            panic!("Dropping the armed guard must terminate this rank process");
        }
        let dir = std::env::temp_dir().join(format!("ds41f-persistent-cache-fatal-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["g1024_persistent_cache_missing_id_barrier_exits_with_evidence","--test-threads=1"])
            .env(CHILD,&dir).output().unwrap();
        assert_eq!(output.status.code(),Some(1),"{output:?}");
        let failure = dir.join("persistent-cache-fatal.json");
        let raw = std::fs::read(&failure).unwrap();
        let parsed: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(parsed["prediction"],171);
        assert_eq!(parsed["enqueue_error"],"simulated partial enqueue");
        assert_eq!(parsed["owners_retired_at_rank_exit"],true);
        std::fs::remove_file(failure).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }
}
