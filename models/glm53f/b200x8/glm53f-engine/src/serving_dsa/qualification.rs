//! Read-only full-chain qualification with independently encoded request metadata.
use super::*;
use crate::dp_attn::ReqOwnership;
use crate::kv::{KvConfig, KvDtype};
use crate::ownership::BlockSet;
use crate::rank_arena::{RankArena, RankGeometry};
use crate::serving_batch::{BatchLimits, RequestPhase, SequenceInput};
use glm53f_kernels::host::{set_device, Event, Graph};
use serde_json::json;
use std::io::Write;

const BLOCKS: u32 = 64;
const CACHE: u32 = BLOCKS * 128;
const BUDGET: u64 = 8 << 20;
fn checked(status: i32, label: &str) {
    if status != 0 {
        eprintln!("DSA_CHAIN_REFERENCE_API_FAIL {label} status={status}");
        std::process::abort();
    }
}
fn host_write(stage: &DeviceBuf, stream: &Stream, b: &mut DeviceBuf, bytes: &[u8]) {
    let copied = h2d_async(b, 0, bytes, stage, 0, stream);
    let completed = sync_kernel_writes(stream, "explicit-stream qualification input");
    if copied.is_err() || completed.is_err() {
        eprintln!("DSA_CHAIN_UPLOAD_FAIL copy={copied:?} completion={completed:?}");
        std::process::abort();
    }
}

fn read(b: &DeviceBuf, bytes: usize) -> Vec<u8> {
    let mut result = vec![0; bytes];
    if let Err(e) = b.read(0, &mut result) {
        eprintln!("DSA_CHAIN_DOWNLOAD_FAIL {e}");
        std::process::abort();
    }
    result
}
fn compare(actual: &[u8], expected: &[u8], label: &str, out: &Path) -> Result<()> {
    if actual != expected {
        let first = actual
            .iter()
            .zip(expected)
            .position(|(a, b)| a != b)
            .unwrap_or(actual.len().min(expected.len()));
        std::fs::write(out.join("first-actual.bin"), actual).map_err(error)?;
        std::fs::write(out.join("first-reference.bin"), expected).map_err(error)?;
        std::fs::write(
            out.join("first-failure.txt"),
            format!(
                "{label} first={first} actual={} reference={}\n",
                actual.len(),
                expected.len()
            ),
        )
        .map_err(error)?;
        return Err(error(format!(
            "complete matrix mismatch: {label} at {first}"
        )));
    }
    Ok(())
}
fn identity(directory: &Path, file: &'static str, sha: &str) -> Result<Library> {
    let b = std::fs::read(directory.join(file)).map_err(error)?;
    if crate::mtp_head::sha256_hex(&b) != sha {
        return Err(error(format!("pinned leaf SHA changed: {file}")));
    }
    Ok(Library {
        directory: directory.to_owned(),
        bytes: b.len(),
        fnv1a64: fnv1a64_bytes(&b),
    })
}
use crate::forward_device::fnv1a64_bytes;
pub(crate) struct DirectLocations;
impl ArenaDevice for DirectLocations {
    fn attach_request_at(&mut self, _: u32, _: &[u32]) -> glm53f_kernels::Fp8Result<()> {
        Ok(())
    }
}
pub(crate) struct Fixture {
    pub(crate) arenas: [RankArena<DirectLocations>; 8],
    pub(crate) ownership: ReqOwnership,
    pub(crate) handles: [BlockSet; 2],
    pub(crate) rank: u8,
    pub(crate) prefix: [u32; 2],
}
impl Fixture {
    pub(crate) fn new(rank: u8) -> Result<Box<Self>> {
        let cfg = KvConfig {
            layers: 1,
            full_layers: vec![0],
            block_tokens: 128,
            max_tokens: 17 * 128,
            dtype: KvDtype::Bf16,
        };
        let arenas = (0..8)
            .map(|r| {
                let g = RankGeometry::derive(r, 8, BLOCKS, 17, 128).map_err(error)?;
                RankArena::new(r, g.local_geometry(&cfg).map_err(error)?, DirectLocations)
                    .map_err(error)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut arenas: [RankArena<DirectLocations>; 8] =
            arenas.try_into().map_err(|_| error("missing arenas"))?;
        let mut ownership = ReqOwnership::new(8).map_err(error)?;
        for id in 0..128 {
            ownership.admit(id, u64::from(id)).map_err(error)?;
        }
        let mut handles = Vec::new();
        for request in [u32::from(rank), u32::from(rank) + 8] {
            let arena = &mut arenas[usize::from(rank)];
            arena.alloc(request, 17, &ownership).map_err(error)?;
            let slot = arena
                .bridge()
                .slot_of(request)
                .ok_or_else(|| error("missing request slot"))?;
            handles.push(
                arena
                    .pool()
                    .owned(slot)
                    .ok_or_else(|| error("missing real handle"))?
                    .clone(),
            );
        }
        Ok(Box::new(Self {
            arenas,
            ownership,
            handles: handles.try_into().map_err(|_| error("missing handles"))?,
            rank,
            prefix: [0, 0],
        }))
    }
    pub(crate) fn rows(&self, counts: [usize; 2]) -> Vec<(usize, u32, u32)> {
        let mut result = Vec::new();
        for (sequence, &count) in counts.iter().enumerate() {
            for offset in 0..count {
                let position = self.prefix[sequence] + offset as u32;
                let physical =
                    self.handles[sequence].blocks[position as usize / 128] * 128 + position % 128;
                result.push((sequence, position, physical));
            }
        }
        result
    }
}
struct Reference {
    upload_stage: DeviceBuf,
    _modules: [Module; 3],
    k: K,
    q: Q,
    score: Score,
    select: Select,
    stride: unsafe extern "C" fn(u32) -> u32,
    caches: Vec<DeviceBuf>,
    query: DeviceBuf,
    weights: DeviceBuf,
    keys: DeviceBuf,
    scales: DeviceBuf,
    positions: DeviceBuf,
    locations: DeviceBuf,
    starts: DeviceBuf,
    ends: DeviceBuf,
    lengths: DeviceBuf,
    zero: DeviceBuf,
    schedule: DeviceBuf,
    logits: DeviceBuf,
    raw: DeviceBuf,
    score_bytes: Vec<u8>,
    raw_bytes: Vec<u8>,
    query_bytes: Vec<u8>,
    weight_bytes: Vec<u8>,
    key_bytes: Vec<u8>,
    scale_bytes: Vec<u8>,
    score_stride: usize,
}
impl Reference {
    fn open(directory: &Path) -> Result<Self> {
        let qk = identity(
            directory,
            "libpacked_dsa_reference.so",
            "7b35ad9a646d38b562b4345e0e4deb743f407dddba2ef7906edadadcb89a36ad",
        )?;
        let mqa = identity(
            directory,
            "libmqa_score_reference.so",
            "0de44a87f7aa467f78f0a2c63161c86dddf8f98c8d9ff6021764d99ce018e00a",
        )?;
        let exact = identity(
            directory,
            "libdsa_exact_reference.so",
            "66382138726e35b3ef2efbd9b6fb9396bfa5ab73fb24b6b3ed5255b7204fa14e",
        )?;
        let modules = [
            module(&qk, "libpacked_dsa_reference.so")?,
            module(&mqa, "libmqa_score_reference.so")?,
            module(&exact, "libdsa_exact_reference.so")?,
        ];
        let (k, q, score, select, stride) = unsafe {
            (
                std::mem::transmute::<Raw, K>(modules[0].symbol(b"glm53f_reference_dsa_k\0")?),
                std::mem::transmute::<Raw, Q>(modules[0].symbol(b"glm53f_reference_dsa_q\0")?),
                std::mem::transmute::<Raw, Score>(
                    modules[1].symbol(b"glm53f_reference_mqa_score\0")?,
                ),
                std::mem::transmute::<Raw, Select>(
                    modules[2].symbol(b"glm53f_reference_dsa_select_exact\0")?,
                ),
                std::mem::transmute::<Raw, unsafe extern "C" fn(u32) -> u32>(
                    modules[1].symbol(b"glm53f_reference_mqa_logits_stride\0")?,
                ),
            )
        };
        let pre = unsafe {
            std::mem::transmute::<Raw, Preload>(
                modules[1].symbol(b"glm53f_reference_mqa_preload\0")?,
            )
        };
        checked(
            unsafe { pre(current_device_index()) },
            "preload reference score",
        );
        type ExactPre = unsafe extern "C" fn() -> i32;
        let pre = unsafe {
            std::mem::transmute::<Raw, ExactPre>(
                modules[2].symbol(b"glm53f_reference_exact_select_preload\0")?,
            )
        };
        checked(unsafe { pre() }, "preload reference exact selector");
        let caches = (0..21)
            .map(|_| alloc(CACHE as usize * 132))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            _modules: modules,
            upload_stage: DeviceBuf::alloc_pinned(MAX_ROWS * 32 * 128 * 2).map_err(error)?,
            k,
            q,
            score,
            select,
            stride,
            caches,
            query: alloc(MAX_ROWS * 32 * 128)?,
            weights: alloc(MAX_ROWS * 32 * 4)?,
            keys: alloc(CACHE as usize * 128)?,
            scales: alloc(CACHE as usize * 4)?,
            positions: alloc(MAX_ROWS * 8)?,
            locations: alloc(MAX_ROWS * 8)?,
            starts: alloc(MAX_ROWS * 4)?,
            ends: alloc(MAX_ROWS * 4)?,
            lengths: alloc(MAX_ROWS * 4)?,
            zero: alloc(MAX_ROWS * 4)?,
            schedule: alloc(4096)?,
            logits: alloc(64 << 20)?,
            raw: alloc(MAX_ROWS * TOPK * 4)?,
            score_bytes: Vec::new(),
            raw_bytes: Vec::new(),
            query_bytes: Vec::new(),
            weight_bytes: Vec::new(),
            key_bytes: Vec::new(),
            scale_bytes: Vec::new(),
            score_stride: 0,
        })
    }
    fn prepare(
        &mut self,
        stream: &Stream,
        rope: &DeviceBuf,
        index: usize,
        fixture: &Fixture,
        counts: [usize; 2],
        input: &Projection<'_>,
    ) -> Result<()> {
        let rows = fixture.rows(counts);
        let n = rows.len();
        let final_lengths = [
            fixture.prefix[0] + counts[0] as u32,
            fixture.prefix[1] + counts[1] as u32,
        ];
        let starts: Vec<i32> = rows
            .iter()
            .map(|&(s, _, _)| if s == 0 { 0 } else { final_lengths[0] as i32 })
            .collect();
        let lengths: Vec<i32> = rows.iter().map(|&(_, p, _)| (p + 1) as i32).collect();
        let ends: Vec<i32> = starts.iter().zip(&lengths).map(|(s, l)| s + l).collect();
        let encode = |values: &[i32]| {
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        };
        host_write(
            &self.upload_stage,
            stream,
            &mut self.positions,
            &rows
                .iter()
                .flat_map(|&(_, p, _)| i64::from(p).to_le_bytes())
                .collect::<Vec<_>>(),
        );
        host_write(
            &self.upload_stage,
            stream,
            &mut self.locations,
            &rows
                .iter()
                .flat_map(|&(_, _, p)| i64::from(p).to_le_bytes())
                .collect::<Vec<_>>(),
        );
        host_write(
            &self.upload_stage,
            stream,
            &mut self.starts,
            &encode(&starts),
        );
        host_write(&self.upload_stage, stream, &mut self.ends, &encode(&ends));
        host_write(
            &self.upload_stage,
            stream,
            &mut self.lengths,
            &encode(&lengths),
        );
        host_write(&self.upload_stage, stream, &mut self.zero, &vec![0; n * 4]);
        let k = KArgs {
            stream: stream.as_raw(),
            rows: n as u32,
            context: 1_048_576,
            cache_tokens: CACHE,
            reserved: 0,
            projection: buffer(input.key_and_gates),
            cache: buffer(&self.caches[index]),
            locations: buffer(&self.locations),
            positions: buffer(&self.positions),
            gamma: buffer(input.gamma),
            beta: buffer(input.beta),
            rope: buffer(rope),
        };
        let q = QArgs {
            stream: stream.as_raw(),
            rows: n as u32,
            context: 1_048_576,
            query: buffer(input.query),
            gates: slice(input.key_and_gates, 256),
            positions: buffer(&self.positions),
            rope: buffer(rope),
            query_fp8: buffer(&self.query),
            weights_f32: buffer(&self.weights),
        };
        checked(unsafe { (self.k)(&k) }, "direct K");
        checked(unsafe { (self.q)(&q) }, "direct Q");
        if sync_kernel_writes(stream, "direct Q/K reference").is_err() {
            std::process::abort();
        }
        let cache = read(&self.caches[index], CACHE as usize * 132);
        self.key_bytes.clear();
        self.scale_bytes.clear();
        for (sequence, &length) in final_lengths.iter().enumerate() {
            for token in 0..length {
                let physical =
                    fixture.handles[sequence].blocks[token as usize / 128] * 128 + token % 128;
                let page = physical as usize / 64;
                let offset = physical as usize % 64;
                self.key_bytes.extend_from_slice(
                    &cache[page * 8448 + offset * 128..page * 8448 + (offset + 1) * 128],
                );
                self.scale_bytes.extend_from_slice(
                    &cache[page * 8448 + 8192 + offset * 4..page * 8448 + 8192 + (offset + 1) * 4],
                );
            }
        }
        host_write(&self.upload_stage, stream, &mut self.keys, &self.key_bytes);
        host_write(
            &self.upload_stage,
            stream,
            &mut self.scales,
            &self.scale_bytes,
        );
        let key_tokens = final_lengths.iter().sum::<u32>();
        self.score_stride = unsafe { (self.stride)(key_tokens) } as usize;
        let score = ScoreArgs {
            stream: stream.as_raw(),
            rows: n as u32,
            key_tokens,
            budget: 64 << 20,
            query: buffer(&self.query),
            keys: buffer(&self.keys),
            scales: buffer(&self.scales),
            weights: buffer(&self.weights),
            starts: buffer(&self.starts),
            ends: buffer(&self.ends),
            schedule: buffer(&self.schedule),
            logits: buffer(&self.logits),
        };
        checked(
            unsafe { (self.score)(&score) },
            "independent full score tile256",
        );
        // An ordinary stream fence is required before the reference selector and host observation.
        if sync_kernel_writes(stream, "direct score reference").is_err() {
            std::process::abort();
        }
        self.score_bytes = read(&self.logits, n.next_multiple_of(4) * self.score_stride * 4);
        let select = SelectArgs {
            stream: stream.as_raw(),
            rows: n as u32,
            key_tokens,
            score_stride: self.score_stride as u32,
            sequences: 2,
            page_stride: 33,
            cache_tokens: CACHE,
            scores: buffer(&self.logits),
            lengths: buffer(&self.lengths),
            starts: buffer(&self.starts),
            zero: buffer(&self.zero),
            row_to_sequence: buffer(&self.zero),
            pages: buffer(&self.zero),
            raw: buffer(&self.raw),
            physical: buffer(&self.raw),
            status: buffer(&self.zero),
        };
        checked(
            unsafe { (self.select)(&select) },
            "independent exact raw selector",
        );
        if sync_kernel_writes(stream, "direct exact reference").is_err() {
            std::process::abort();
        }
        self.raw_bytes = read(&self.raw, n * TOPK * 4);
        self.query_bytes = read(&self.query, n * 32 * 128);
        self.weight_bytes = read(&self.weights, n * 32 * 4);
        Ok(())
    }
}

/// Standalone component qualification, not a model inference or performance entry.
///
/// # Safety
/// Must run inside its eight-rank broker qualification, with verified artifacts.
pub unsafe fn run(
    directory: &Path,
    rope_directory: &Path,
    checkpoint: &Path,
    rank: u8,
    out: &Path,
) -> Result<serde_json::Value> {
    if glm53f_kernels::is_stub_build() {
        return Err(error("qualification requires CUDA"));
    }
    set_device(i32::from(rank)).map_err(error)?;
    let stream = Arc::new(Mutex::new(Stream::new_nonblocking().map_err(error)?));
    let assets = Assets {
        qk: identity(
            directory,
            "libpacked_dsa.so",
            "6b5bfc18ebf0951d6cce474b02b38ef9a0aaafb520221249ac19df527a032b16",
        )?,
        score: identity(
            directory,
            "libmqa_score.so",
            "34b99721c5b7f1aed820e534f6944b94e66980b6fb67aeff3370d76d8a4c30f5",
        )?,
        exact: identity(
            directory,
            "libdsa_exact.so",
            "17063a064c16f0447857b6489b3df0458182172f068c0de51e3dbd59d1733494",
        )?,
        paged: None,
    };
    // The heap-bound fixture outlives the runtime and every asynchronous reader.
    let mut fixture = Fixture::new(rank)?;
    let mut runtime = unsafe {
        Runtime::open(
            assets,
            rope_directory,
            checkpoint,
            stream.clone(),
            rank,
            CACHE,
            BUDGET,
        )?
    };
    let mut reference = Reference::open(directory)?;
    let config = Glm53fConfig::load(checkpoint)?;
    let limits = BatchLimits::from_config(&config, 16, 1024)?;
    let guard = stream.lock().map_err(error)?;
    let mut query = alloc(MAX_ROWS * 32 * 128 * 2)?;
    let mut kw = alloc(MAX_ROWS * 160 * 2)?;
    let upload_stage = DeviceBuf::alloc_pinned(MAX_ROWS * 32 * 128 * 2).map_err(error)?;
    let mut gamma = alloc(128 * 4)?;
    let mut beta = alloc(128 * 4)?;
    host_write(
        &upload_stage,
        &guard,
        &mut gamma,
        &(0..128)
            .flat_map(|_| 1_f32.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    host_write(&upload_stage, &guard, &mut beta, &vec![0; 128 * 4]);
    let mut score_cells = 0_u64;
    let mut raw_slots = 0_u64;
    let mut full_calls = 0;
    let mut shared_calls = 0;
    let mut chunks = 0;
    let mut tensors = 0;
    let mut ledger = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(out.join("matrix-ledger.jsonl"))
        .map_err(error)?;
    for (step_id, counts) in [
        [512, 504],
        [512, 512],
        [512, 512],
        [512, 512],
        [1, 9],
        [1, 1],
    ]
    .into_iter()
    .enumerate()
    {
        let ids: Vec<Vec<u32>> = (0..2)
            .map(|s| {
                (0..counts[s])
                    .map(|p| 3 + ((fixture.prefix[s] + p as u32 + s as u32 * 7919) % 150000))
                    .collect()
            })
            .collect();
        let phase = if step_id == 5 {
            RequestPhase::Decode
        } else {
            RequestPhase::Extend
        };
        let mut inputs: Vec<_> = (0..2)
            .map(|s| SequenceInput {
                request_id: u32::from(rank) + 8 * s as u32,
                rank,
                handle: &fixture.handles[s],
                prefix_len: fixture.prefix[s],
                token_ids: &ids[s],
                phase,
                draft_offset: 0,
            })
            .collect();
        if step_id % 2 == 1 {
            inputs.reverse();
        }
        let plan = PackedBatch::build(
            &fixture.ownership,
            std::array::from_fn(|r| &fixture.arenas[r]),
            limits,
            &inputs,
        )?;
        let expected_rows = fixture.rows(counts);
        let n = expected_rows.len();
        if step_id == 0 {
            let foreign = Stream::new_nonblocking().map_err(error)?;
            if unsafe { runtime.begin(&foreign, &plan) }.is_ok() {
                return Err(error("foreign stream was accepted"));
            }
            let marker = Event::new_disable_timing().map_err(error)?;
            let mut refused = false;
            let graph = Graph::capture_on(&guard, || {
                refused = unsafe { runtime.begin(&guard, &plan) }.is_err();
                marker.record(&guard)?;
                Ok(())
            })
            .map_err(error)?;
            drop(graph);
            if !refused {
                return Err(error("captured metadata update was accepted"));
            }
        }
        let mut step = unsafe { runtime.begin(&guard, &plan)? };
        if step_id == 0 && step.shared(0).is_ok() {
            return Err(error("shared layer was accepted before its producer"));
        }
        let schedule = step.runtime.schedule.clone();
        for (layer, kind) in schedule.into_iter().enumerate() {
            if let Some(index) = kind {
                let mut query_bytes = Vec::with_capacity(n * 32 * 128 * 2);
                let mut kw_bytes = Vec::with_capacity(n * 160 * 2);
                for &(sequence, position, _) in &expected_rows {
                    for head in 0..32 {
                        for dim in 0..128 {
                            let value = (((position as usize * 13
                                + sequence * 19
                                + layer * 7
                                + head * 3
                                + dim * 5)
                                % 31) as f32
                                - 15.0)
                                * 0.125;
                            query_bytes
                                .extend_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
                        }
                    }
                    for dim in 0..160 {
                        let value = if dim < 128 {
                            (((position as usize * 11 + sequence * 23 + layer * 17 + dim * 7) % 29)
                                as f32
                                - 14.0)
                                * 0.125
                        } else {
                            0.125 + ((dim + sequence + layer) % 8) as f32 * 0.125
                        };
                        kw_bytes.extend_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
                    }
                }
                host_write(&upload_stage, &guard, &mut query, &query_bytes);
                host_write(&upload_stage, &guard, &mut kw, &kw_bytes);
                let input = Projection {
                    query: &query,
                    key_and_gates: &kw,
                    gamma: &gamma,
                    beta: &beta,
                };
                let rope = unsafe { step.runtime.rope.device_table(&guard)? };
                reference.prepare(&guard, rope, index, &fixture, counts, &input)?;
                let mut observe = |range: std::ops::Range<usize>,
                                   stride: u32,
                                   first_key: u32,
                                   logits: &DeviceBuf|
                 -> Result<()> {
                    let actual = read(
                        logits,
                        range.len().next_multiple_of(4) * stride as usize * 4,
                    );
                    for (local, row) in range.clone().enumerate() {
                        let (sequence, position, _) = expected_rows[row];
                        let start = if sequence == 0 {
                            0
                        } else {
                            (fixture.prefix[0] + counts[0] as u32) as usize
                        };
                        let end = start + position as usize + 1;
                        // The chunk's logits column 0 is gathered key `first_key`.
                        let row_base = local * stride as usize;
                        let (from, to) = (start - first_key as usize, end - first_key as usize);
                        let actual_row = &actual[(row_base + from) * 4..(row_base + to) * 4];
                        let reference_row =
                            &reference.score_bytes[(row * reference.score_stride + start) * 4
                                ..(row * reference.score_stride + end) * 4];
                        if actual_row != reference_row {
                            std::fs::write(out.join("first-full-score-chunk.bin"), &actual)
                                .map_err(error)?;
                            std::fs::write(
                                out.join("first-full-reference-scores.bin"),
                                &reference.score_bytes,
                            )
                            .map_err(error)?;
                            std::fs::write(out.join("first-score-window.json"),json!({"chunk_start":range.start,"chunk_end":range.end,
                                "actual_stride":stride,"first_key":first_key,"reference_stride":reference.score_stride,"row":row,"ks":start,"ke":end}).to_string()).map_err(error)?;
                        }
                        compare(actual_row, reference_row, "all semantic score bits", out)?;
                        score_cells += (end - start) as u64;
                    }
                    chunks += 1;
                    Ok(())
                };
                std::fs::write(
                    out.join("current-case.json"),
                    json!({"step":step_id,"layer":layer,"counts":counts,
                    "prefix":fixture.prefix,"requests":[rank,u32::from(rank)+8],
                    "blocks":[fixture.handles[0].blocks,fixture.handles[1].blocks],
                    "query_bf16_sha256":crate::mtp_head::sha256_hex(&query_bytes),
                    "key_gates_bf16_sha256":crate::mtp_head::sha256_hex(&kw_bytes)})
                    .to_string(),
                )
                .map_err(error)?;
                if step_id == 0 && layer == 0 {
                    let short = DeviceBuf::from_dev_ptr(query.ptr().cast_mut(), 1);
                    let bad = Projection {
                        query: &short,
                        key_and_gates: &kw,
                        gamma: &gamma,
                        beta: &beta,
                    };
                    if unsafe { step.full(layer as u16, bad) }.is_ok() {
                        return Err(error("short projection was accepted"));
                    }
                }
                let selection =
                    match unsafe { step.full_observed(layer as u16, input, Some(&mut observe)) } {
                        Ok(value) => value,
                        Err(e) => {
                            std::fs::write(out.join("first-query-input.bin"), &query_bytes)
                                .map_err(error)?;
                            std::fs::write(out.join("first-key-gates-input.bin"), &kw_bytes)
                                .map_err(error)?;
                            return Err(e);
                        }
                    };
                // The selection kernels run on the step's non-blocking stream and the host
                // reads below copy on another stream: wait for the selection before reading.
                if sync_kernel_writes(&guard, "actual selection").is_err() {
                    std::process::abort();
                }
                let (raw, physical, _) = unsafe { selection.buffers(&guard)? };
                compare(
                    &read(raw, n * TOPK * 4),
                    &reference.raw_bytes,
                    "all raw top-k indices",
                    out,
                )?;
                let physical = read(physical, n * TOPK * 4);
                let mut expected = Vec::with_capacity(physical.len());
                for (row, &(sequence, _, _)) in expected_rows.iter().enumerate() {
                    for col in 0..TOPK {
                        let offset = (row * TOPK + col) * 4;
                        let local = i32::from_le_bytes(
                            reference.raw_bytes[offset..offset + 4]
                                .try_into()
                                .expect("I32"),
                        );
                        let value = if local < 0 {
                            -1
                        } else {
                            (fixture.handles[sequence].blocks[local as usize / 128] * 128
                                + local as u32 % 128) as i32
                        };
                        expected.extend_from_slice(&value.to_le_bytes());
                    }
                }
                compare(&physical, &expected, "all actual physical indices", out)?;
                let w = &selection.runtime.work;
                compare(
                    &read(&w.query, n * 32 * 128),
                    &reference.query_bytes,
                    "all FP8 Q",
                    out,
                )?;
                compare(
                    &read(&w.weights, n * 32 * 4),
                    &reference.weight_bytes,
                    "all F32 Q gates",
                    out,
                )?;
                compare(
                    &read(&w.keys, reference.key_bytes.len()),
                    &reference.key_bytes,
                    "all gathered historical K bytes",
                    out,
                )?;
                compare(
                    &read(&w.scales, reference.scale_bytes.len()),
                    &reference.scale_bytes,
                    "all gathered historical scale bits",
                    out,
                )?;
                tensors += 6;
                raw_slots += (n * TOPK) as u64;
                full_calls += 1;
                writeln!(ledger,"{}",json!({"step":step_id,"layer":layer,"rows":n,"prefix":fixture.prefix,"counts":counts,
                    "serial":selection.serial(),"raw_sha256":crate::mtp_head::sha256_hex(&reference.raw_bytes),"complete_matrices_exact":6})).map_err(error)?;
            } else {
                let selected = step.shared(layer as u16)?;
                if selected.layer() != layer as u16
                    || selected.full_layer() >= layer as u16
                    || selected.rows() != n
                {
                    return Err(error("shared selection stamp changed"));
                }
                shared_calls += 1;
            }
        }
        step.finish()?;
        ledger.flush().map_err(error)?;
        drop(plan);
        drop(inputs);
        for (sequence, &count) in counts.iter().enumerate() {
            fixture.prefix[sequence] += count as u32;
        }
    }
    runtime.drain(&guard);
    if full_calls != 126
        || shared_calls != 342
        || fixture.prefix != [2050, 2050]
        || chunks <= full_calls
    {
        return Err(error(
            "incomplete full/shared, prefix or score-chunk coverage",
        ));
    }
    drop(reference);
    drop(runtime);
    Ok(
        json!({"verdict":"PASS_NATIVE_DSA_CHAIN","rank":rank,"full_calls":full_calls,"shared_calls":shared_calls,
        "complete_tensor_comparisons":tensors,"semantic_score_values_exact":score_cells,"raw_indices_exact":raw_slots,
        "score_chunks_observed":chunks,"requests_per_rank":2,"negative_gates":4,"max_query_rows":1024,"prefixes":fixture.prefix,
        "rope_positions":1_048_576,"native_full_model_qualified":false,"long_context_service_qualified":false,"performance_sample":false}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn actual_fixture_geometry_covers_all_committed_prefixes_on_eight_ranks() {
        for rank in 0..8 {
            let mut fixture = Fixture::new(rank).expect("actual arena geometry must be admissible");
            assert_eq!(fixture.rank, rank);
            for counts in [
                [512, 504],
                [512, 512],
                [512, 512],
                [512, 512],
                [1, 9],
                [1, 1],
            ] {
                let rows = fixture.rows(counts);
                assert_eq!(rows.len(), counts.iter().sum::<usize>());
                for &(sequence, position, physical) in &rows {
                    assert!(position < 17 * 128 && physical < CACHE);
                    assert_eq!(
                        physical / 128,
                        fixture.handles[sequence].blocks[position as usize / 128]
                    );
                }
                for (sequence, &count) in counts.iter().enumerate() {
                    fixture.prefix[sequence] += count as u32;
                }
            }
            assert_eq!(fixture.prefix, [2050, 2050]);
        }
    }
}
