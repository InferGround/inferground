//! Fixed-address capture and replay for an admitted native decode epoch.
use super::*;
use crate::r5_native_graph::{Api, Graph};
use std::path::{Path, PathBuf};

pub(super) struct Io {
    pub(super) hidden: DeviceBuf,
    pub(super) norm: DeviceBuf,
    pub(super) logits: DeviceBuf,
    pub(super) kv_table: DeviceBuf,
    complete: Event,
    decode_pair: Option<DeviceBuf>,
    pipeline: Option<Pipeline>,
}

const PARAM_OFFSET: usize = 0;
const INDEX_POSITION_OFFSET: usize = 16;
const GREEDY_OFFSET: usize = 24;
const MLA_OFFSET: usize = 32;
const MLA_BYTES: usize = 78 * 8;
const INDEX_FLAG_OFFSET: usize = MLA_OFFSET + MLA_BYTES;
const MOE_FLAG_OFFSET: usize = INDEX_FLAG_OFFSET + 4;
const LOGITS_OFFSET: usize = MOE_FLAG_OFFSET + 4;

struct PipelineSlot {
    stage: DeviceBuf,
    ready: Event,
    active: bool,
    observe_logits: bool,
}

struct Pipeline {
    slots: [PipelineSlot; 2],
    head: usize,
    len: usize,
}

impl Pipeline {
    fn new(logit_bytes: usize) -> Result<Self> {
        let make_slot = || -> Result<PipelineSlot> {
            Ok(PipelineSlot {
                stage: DeviceBuf::alloc_pinned(LOGITS_OFFSET + logit_bytes).map_err(host_error)?,
                ready: Event::new_disable_timing().map_err(host_error)?,
                active: false,
                observe_logits: false,
            })
        };
        Ok(Self { slots: [make_slot()?, make_slot()?], head: 0, len: 0 })
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        if self.len != 0 {
            eprintln!("decode pipeline still owns outstanding CUDA buffers; aborting");
            std::process::abort();
        }
    }
}

pub struct DecodeStep {
    pub token: Option<u32>,
    pub logits: Option<Vec<u8>>,
}

/// Two ordered decode results from one diagnostic frame.
pub struct DecodePair {
    pub tokens: [Option<u32>; 2],
    pub logits: Option<[Vec<u8>; 2]>,
}

pub(super) struct Pair {
    active: Graph,
    idle: Graph,
}

fn view(buffer: &DeviceBuf) -> DeviceBuf {
    DeviceBuf::from_dev_ptr(buffer.ptr().cast_mut(), buffer.bytes())
}

fn directory() -> Option<PathBuf> {
    std::env::var_os("IG_MIMO26F_R5_NATIVE_GRAPH_DIR").map(PathBuf::from)
}

impl Drop for EagerForwardDevice {
    fn drop(&mut self) {
        if self.r5_graph_io.as_ref().and_then(|io| io.pipeline.as_ref())
            .is_some_and(|pipeline| pipeline.len != 0)
        {
            eprintln!("pipelined forward owner is retiring with pending CUDA graphs; aborting");
            std::process::abort();
        }
    }
}

impl EagerForwardDevice {
    /// Capture both sides of an EP8 decode epoch before announcing rank readiness.
    pub fn prepare_r5_native_decode_graph(
        &mut self,
        source: &mut impl HostBytes,
    ) -> Result<Option<(usize, usize)>> {
        let Some(path) = directory() else {
            return Ok(None);
        };
        let result = self.capture_r5_native_decode_graph(&path, source);
        if result.is_err() {
            self.r2_poisoned.set(true);
            if let Some(request) = self.r3_request.as_mut() {
                request.poison();
            }
        }
        result.map(Some)
    }

    fn capture_r5_native_decode_graph(
        &mut self,
        path: &Path,
        source: &mut impl HostBytes,
    ) -> Result<(usize, usize)> {
        if self.r5_decode_graphs.is_some()
            || self.r5_graph_io.is_some()
            || self.forward_id != 0
            || self.r2_poisoned.get()
            || self.r5_native_moe.is_none()
            || !self
                .r3_workspace
                .borrow()
                .as_ref()
                .is_some_and(|pool| pool.ordered_enabled())
            || !self
                .r2_weight_views
                .borrow()
                .as_ref()
                .is_some_and(|views| views.sealed())
            || !self.r5_native_prefill.contains_key(&3)
        {
            return Err(Error::new("native decode graph requires a fresh native rank with sealed views and ordered scratch"));
        }
        let rank = self.r2_validate_device()?;
        let owner = self
            .r5_native_mla
            .as_ref()
            .expect("admitted native MLA owner")
            .stream
            .clone();
        let api = Api::open(path)?;

        // Warm the actual trunk and establish a bitwise control at the same causal prefix.
        self.prepare_r5_graph_witness(source)?;
        self.run(source, None)?;
        let expected_token = self.read_r5_device_greedy()?;
        let expected_logits = self
            .read_logits_bytes()?
            .ok_or_else(|| Error::new("native decode graph eager witness has no logits"))?;
        self.finish_r5_device_greedy();
        self.finish_r3_request()?;

        self.prepare_r5_graph_witness(source)?;
        let hidden = head_hidden_width(&self.shapes)? as usize * 4;
        let kv = self
            .kv
            .as_ref()
            .ok_or_else(|| Error::new("native decode graph requires bound KV storage"))?;
        // The fixed rank keeps the actual KV allocation and table through graph
        // retirement. A new request updates only the live DecodeParams slot.
        let (_, table) = unsafe { kv.dev.layer_graph_backing() }.map_err(kernel)?;
        let kv_table = view(table);
        self.r5_graph_io = Some(Io {
            kv_table,
            hidden: DeviceBuf::alloc(hidden).map_err(host_error)?,
            norm: DeviceBuf::alloc(hidden).map_err(host_error)?,
            logits: DeviceBuf::alloc(expected_logits.len()).map_err(host_error)?,
            complete: Event::new_disable_timing().map_err(host_error)?,
            decode_pair: if std::env::var("IG_MIMO26F_R6_DECODE_PAIR").as_deref() == Ok("1") {
                Some(DeviceBuf::alloc_pinned(LOGITS_OFFSET + expected_logits.len()).map_err(host_error)?)
            } else {
                None
            },
            pipeline: if std::env::var("IG_MIMO26F_R6_DECODE_PIPELINE").as_deref() == Ok("1") {
                let logit_bytes = if std::env::var("IG_MIMO26F_R5_DIAGNOSTIC_LOGITS").as_deref() == Ok("1") {
                    expected_logits.len()
                } else {
                    0
                };
                Some(Pipeline::new(logit_bytes)?)
            } else {
                None
            },
        });
        let stream = owner
            .lock()
            .map_err(|_| Error::new("native decode graph stream ownership poisoned"))?;
        mimo26f_kernels::mimo26f::r4_group_rows::validate_eager_stream(&stream).map_err(host_error)?;
        let forward_id = self.forward_id;
        // The eager witness owns its logits allocation. Replacing it with the
        // fixed graph view in compute_head would call cudaFree during capture.
        let eager_logits = self.logits.take();
        self.logits_rows = 0;
        let active = api.capture(rank, &stream, || {
            self.forward_id = forward_id
                .checked_add(1)
                .ok_or_else(|| Error::new("native decode graph forward ID overflow"))?;
            self.layer_epoch = 0;
            self.index_carry = None;
            self.index_carry_stamp = None;
            api.audit_phase(&stream, 1, u32::MAX);
            self.ensure_hidden(&stream)?;
            for layer in 0..78 {
                api.audit_phase(&stream, 2, u32::from(layer));
                self.compute_layer_with_source(layer, &stream, None)?;
                api.audit_phase(&stream, 3, u32::from(layer));
            }
            api.audit_phase(&stream, 4, u32::MAX);
            let result = self.compute_head(&stream);
            api.audit_phase(&stream, 5, u32::MAX);
            result
        });
        drop(eager_logits);
        let active = active?;
        self.r5_native_mla
            .as_mut()
            .expect("admitted native MLA owner")
            .finish_decode_submission()?;
        self.forward_id = forward_id;
        self.r5_greedy_forward = None;
        self.run_r5_graph_on_stream(&active, &stream, true)?;
        if self.read_r5_device_greedy()? != expected_token
            || self.read_logits_bytes()?.as_deref() != Some(expected_logits.as_slice())
        {
            return Err(Error::new(
                "whole-trunk decode graph differs from its eager logits witness",
            ));
        }
        self.finish_r5_device_greedy();
        self.finish_r3_request()?;
        drop(stream);

        self.run_r5_native_idle()?;
        let stream = owner
            .lock()
            .map_err(|_| Error::new("native decode graph stream ownership poisoned"))?;
        let idle = api.capture(rank, &stream, || {
            api.audit_phase(&stream, 6, u32::MAX);
            let result = self.submit_r5_idle(&stream);
            api.audit_phase(&stream, 7, u32::MAX);
            result
        })?;
        self.run_r5_graph_on_stream(&idle, &stream, false)?;
        let topology = (active.nodes, idle.nodes);
        self.r5_decode_graphs = Some(Pair { active, idle });
        Ok(topology)
    }

    fn prepare_r5_graph_witness(&mut self, source: &mut impl HostBytes) -> Result<()> {
        self.prepare_r5_device_greedy()?;
        self.set_r5_native_moe_extend(true)?;
        self.run_r5_native_prefill(&[3, 5, 7])?;
        self.set_r5_native_moe_extend(false)?;
        self.read_r5_device_greedy()?;
        self.stage_r5_device_feedback(3)?;
        self.run(source, None)?;
        self.read_r5_device_greedy()?;
        self.stage_r5_device_feedback(4)
    }

    pub(super) fn submit_r5_idle(&mut self, stream: &Stream) -> Result<()> {
        let moe = self
            .r5_native_moe
            .as_mut()
            .ok_or_else(|| Error::new("idle decode graph rank requires native MoE"))?;
        (3..78).try_for_each(|layer| moe.run(stream, layer, None))
    }

    /// A controller may select replay only for decode-only epochs on every rank.
    pub fn replay_r5_native_decode_graph(&mut self, active: bool) -> Result<()> {
        if self.r2_poisoned.get() || (active && !self.r5_feedback_step) {
            return Err(Error::new(
                "native decode graph replay requires a healthy rank and staged active input",
            ));
        }
        let graphs = self
            .r5_decode_graphs
            .take()
            .ok_or_else(|| Error::new("native decode graphs were not prepared"))?;
        let owner = self
            .r5_native_mla
            .as_ref()
            .expect("admitted native MLA owner")
            .stream
            .clone();
        let result = owner
            .lock()
            .map_err(|_| Error::new("native decode graph stream ownership poisoned"))
            .and_then(|stream| {
                self.run_r5_graph_on_stream(
                    if active { &graphs.active } else { &graphs.idle },
                    &stream,
                    active,
                )
            });
        self.r5_decode_graphs = Some(graphs);
        if result.is_err() {
            self.r2_poisoned.set(true);
            self.r5_greedy_forward = None;
            if let Some(request) = self.r3_request.as_mut() {
                request.poison();
            }
        }
        result
    }

    pub fn r6_pipeline_ready(&self) -> Result<bool> {
        let pipeline = self.r5_graph_io.as_ref().and_then(|io| io.pipeline.as_ref())
            .ok_or_else(|| Error::new("decode pipeline is not admitted"))?;
        if pipeline.len == 0 {
            return Err(Error::new("decode pipeline has no outstanding step"));
        }
        pipeline.slots[pipeline.head].ready.query().map_err(host_error)
    }

    pub fn r6_pipeline_submit(
        &mut self, position: Option<u32>, observe_logits: bool, teacher: Option<u32>,
    ) -> Result<()> {
        self.with_r6_pipeline(|this, pipeline, stream| {
            if pipeline.len == pipeline.slots.len() || ((observe_logits || teacher.is_some()) && position.is_none()) {
                return Err(Error::new("decode pipeline submission exceeds its admitted extent"));
            }
            let tail = (pipeline.head + pipeline.len) % pipeline.slots.len();
            let slot = &mut pipeline.slots[tail];
            if observe_logits && slot.stage.bytes() <= LOGITS_OFFSET {
                return Err(Error::new("decode pipeline logits were not admitted"));
            }
            let active = position.is_some();
            let next = this.forward_id.checked_add(1)
                .ok_or_else(|| Error::new("decode pipeline forward ID overflow"))?;
            let has_input = this.r5_greedy_forward == Some(this.forward_id)
                && (pipeline.len != 0 || this.r5_greedy_delivered.get() == Some(this.forward_id));
            if active && !has_input {
                return Err(Error::new("decode pipeline requires the immediately preceding device token"));
            }

            // Mark the slot before any operation that can enqueue GPU work.
            pipeline.len += 1;
            slot.active = active;
            slot.observe_logits = observe_logits;
            if let Some(position) = position {
                this.stage_r6_pair_position(&slot.stage, stream, position)?;
                this.pending_token = None;
                if let Some(token) = teacher {
                    let workspace = this.r5_greedy.as_mut().expect("admitted device greedy owner");
                    workspace.queue_teacher(token, &slot.stage, GREEDY_OFFSET, stream).map_err(kernel)?;
                }
            }
            this.r6_graph(active)?.replay()?;
            this.snapshot_r6_pair_first(&slot.stage, stream, active, observe_logits)?;
            slot.ready.record(stream).map_err(host_error)?;
            if active {
                this.forward_id = next;
                this.r5_greedy_forward = Some(next);
                this.r5_greedy_delivered.set(None);
                this.r5_feedback_step = false;
            }
            Ok(())
        })
    }

    pub fn r6_pipeline_retire(&mut self) -> Result<DecodeStep> {
        self.with_r6_pipeline(|this, pipeline, _| {
            if pipeline.len == 0 {
                return Err(Error::new("decode pipeline retirement has no outstanding step"));
            }
            let slot = &pipeline.slots[pipeline.head];
            slot.ready.sync().map_err(host_error)?;
            let output = this.read_r6_pipeline_slot(slot)?;
            pipeline.head = (pipeline.head + 1) % pipeline.slots.len();
            pipeline.len -= 1;
            if pipeline.len == 0 && slot.active {
                let io = this.r5_graph_io.as_ref().expect("admitted graph I/O");
                this.hidden = Some(view(&io.hidden));
                this.logits = Some(view(&io.logits));
                this.r5_greedy_delivered.set(Some(this.forward_id));
            }
            Ok(output)
        })
    }

    fn with_r6_pipeline<T>(
        &mut self,
        operation: impl FnOnce(&mut Self, &mut Pipeline, &Stream) -> Result<T>,
    ) -> Result<T> {
        if self.r2_poisoned.get() {
            return Err(Error::new("decode pipeline requires a healthy graph owner"));
        }
        let owner = self.r5_native_mla.as_ref().expect("admitted native MLA owner").stream.clone();
        let stream = owner.lock().map_err(|_| Error::new("decode pipeline stream ownership poisoned"))?;
        let mut pipeline = self.r5_graph_io.as_mut().and_then(|io| io.pipeline.take())
            .ok_or_else(|| Error::new("decode pipeline is not admitted"))?;
        let result = operation(self, &mut pipeline, &stream);
        let io = self.r5_graph_io.as_mut().expect("admitted graph I/O");
        if result.is_err() {
            // A peer can already be waiting in the next collective. Keep every
            // outstanding owner live and return the original error to the rank
            // controller before any GPU teardown. The existing Drop guard aborts
            // if a caller attempts to release these uncompleted owners.
            self.r2_poisoned.set(true);
            self.r5_greedy_forward = None;
            if let Some(request) = self.r3_request.as_mut() {
                request.poison();
            }
        }
        io.pipeline = Some(pipeline);
        result
    }

    fn read_r6_pipeline_slot(&self, slot: &PipelineSlot) -> Result<DecodeStep> {
        let moe = self.r5_native_moe.as_ref().expect("admitted native MoE owner");
        moe.check_host_sequence()?;
        let mut word = [0; 4];
        slot.stage.read(MOE_FLAG_OFFSET, &mut word).map_err(host_error)?;
        if word != [0; 4] {
            return Err(Error::new("decode pipeline reported invalid expert routing"));
        }
        if !slot.active {
            return Ok(DecodeStep { token: None, logits: None });
        }
        let mla = self.r5_native_mla.as_ref().expect("admitted native MLA owner");
        let mut flags = [0; MLA_BYTES];
        slot.stage.read(MLA_OFFSET, &mut flags).map_err(host_error)?;
        mla.check_decode_snapshot(&flags)?;
        if self.r5_native_indexer.is_some() {
            slot.stage.read(INDEX_FLAG_OFFSET, &mut word).map_err(host_error)?;
            if word != [0; 4] {
                return Err(Error::new("decode pipeline reported invalid indexer history"));
            }
        }
        use mimo26f_kernels::mimo26f::r5_greedy::Reduced;
        let workspace = self.r5_greedy.as_ref().expect("admitted device greedy owner");
        let token = match workspace.read_snapshot(&slot.stage, GREEDY_OFFSET).map_err(kernel)? {
            Reduced::Token(token) => token,
            Reduced::NonFinite(token) => {
                return Err(Error::new(format!("sampling: logits[{token}] is non-finite")));
            }
        };
        let logits = if slot.observe_logits {
            let mut bytes = vec![0; slot.stage.bytes() - LOGITS_OFFSET];
            slot.stage.read(LOGITS_OFFSET, &mut bytes).map_err(host_error)?;
            Some(bytes)
        } else {
            None
        };
        Ok(DecodeStep { token: Some(token), logits })
    }

    /// Submit exactly two adjacent decode graphs before waiting for completion.
    pub fn replay_r6_decode_pair(&mut self, position: Option<u32>, observe_logits: bool) -> Result<DecodePair> {
        if self.r2_poisoned.get() || (observe_logits && position.is_none()) {
            return Err(Error::new("decode graph pair requires a healthy graph owner"));
        }
        let stage = self.r5_graph_io.as_mut().and_then(|io| io.decode_pair.take())
            .ok_or_else(|| Error::new("decode graph pair was not prepared"))?;
        let result = self.run_r6_decode_pair(&stage, position, observe_logits);
        self.r5_graph_io.as_mut().expect("admitted graph I/O").decode_pair = Some(stage);
        if result.is_err() {
            self.r2_poisoned.set(true);
            self.r5_greedy_forward = None;
            if let Some(request) = self.r3_request.as_mut() {
                request.poison();
            }
        }
        result
    }

    fn run_r6_decode_pair(
        &mut self,
        stage: &DeviceBuf,
        position: Option<u32>,
        observe_logits: bool,
    ) -> Result<DecodePair> {
        let active = position.is_some();
        let next_id = self.forward_id.checked_add(2)
            .ok_or_else(|| Error::new("paired decode graph forward ID overflow"))?;
        let second_position = position
            .map(|value| value.checked_add(1).ok_or_else(|| Error::new("paired decode graph position overflow")))
            .transpose()?;
        if let Some(position) = position {
            self.stage_r5_device_feedback(position)?;
        }
        let owner = self.r5_native_mla.as_ref().expect("admitted native MLA owner").stream.clone();
        let stream = owner.lock().map_err(|_| Error::new("paired decode graph stream ownership poisoned"))?;
        let submitted = (|| {
            self.r6_graph(active)?.replay()?;
            self.snapshot_r6_pair_first(stage, &stream, active, observe_logits)?;
            if let Some(position) = second_position {
                self.stage_r6_pair_position(stage, &stream, position)?;
            }
            self.r6_graph(active)?.replay()
        })();
        let io = self.r5_graph_io.as_ref().expect("admitted graph I/O");
        if fence_kernel_writes(&stream, &io.complete, "decode graph pair completion").is_err() {
            eprintln!("decode graph pair completion unknown; aborting with owners alive");
            std::process::abort();
        }
        submitted?;
        let moe = self.r5_native_moe.as_ref().expect("admitted native MoE owner");
        moe.check_after_drain()?;
        let mut flags = [0; 4];
        stage.read(MOE_FLAG_OFFSET, &mut flags).map_err(host_error)?;
        if flags != [0; 4] {
            return Err(Error::new("first decode graph reported invalid expert routing"));
        }
        if !active {
            return Ok(DecodePair { tokens: [None, None], logits: None });
        }

        let mla = self.r5_native_mla.as_ref().expect("admitted native MLA owner");
        let mut first_flags = [0; MLA_BYTES];
        stage.read(MLA_OFFSET, &mut first_flags).map_err(host_error)?;
        mla.check_decode_snapshot(&first_flags)?;
        mla.check_decode_flags()?;
        if let Some(indexer) = self.r5_native_indexer.as_ref() {
            stage.read(INDEX_FLAG_OFFSET, &mut flags).map_err(host_error)?;
            if flags != [0; 4] {
                return Err(Error::new("first decode graph reported invalid indexer history"));
            }
            indexer.check_after_drain()?;
        }
        use mimo26f_kernels::mimo26f::r5_greedy::Reduced;
        let workspace = self.r5_greedy.as_ref().expect("admitted device greedy owner");
        let first = match workspace.read_snapshot(stage, GREEDY_OFFSET).map_err(kernel)? {
            Reduced::Token(token) => token,
            Reduced::NonFinite(token) => {
                return Err(Error::new(format!("sampling: logits[{token}] is non-finite")));
            }
        };
        self.hidden = Some(view(&io.hidden));
        self.logits = Some(view(&io.logits));
        self.forward_id = next_id;
        self.r5_greedy_forward = Some(next_id);
        self.r5_feedback_step = false;
        let second = self.read_r5_device_greedy()?;
        let logits = if observe_logits {
            let mut first = vec![0; io.logits.bytes()];
            stage.read(LOGITS_OFFSET, &mut first).map_err(host_error)?;
            let second = self.read_logits_bytes()?.ok_or_else(|| Error::new("second decode graph logits are absent"))?;
            Some([first, second])
        } else {
            None
        };
        Ok(DecodePair { tokens: [Some(first), Some(second)], logits })
    }

    fn r6_graph(&self, active: bool) -> Result<&Graph> {
        let pair = self.r5_decode_graphs.as_ref().ok_or_else(|| Error::new("paired decode graphs were not prepared"))?;
        Ok(if active { &pair.active } else { &pair.idle })
    }

    fn snapshot_r6_pair_first(
        &self,
        stage: &DeviceBuf,
        stream: &Stream,
        active: bool,
        observe_logits: bool,
    ) -> Result<()> {
        let copy = |offset, buffer: &DeviceBuf| {
            mimo26f_kernels::host::d2h_async(stage, offset, buffer, 0, buffer.bytes(), stream)
                .map_err(host_error)
        };
        copy(MOE_FLAG_OFFSET, self.r5_native_moe.as_ref().expect("admitted native MoE owner").decode_flags())?;
        if active {
            let workspace = self.r5_greedy.as_ref().expect("admitted device greedy owner");
            workspace.queue_readback(stage, GREEDY_OFFSET, stream).map_err(kernel)?;
            copy(MLA_OFFSET, self.r5_native_mla.as_ref().expect("admitted native MLA owner").decode_flags())?;
            if let Some(indexer) = self.r5_native_indexer.as_ref() {
                copy(INDEX_FLAG_OFFSET, indexer.decode_flags())?;
            }
            if observe_logits {
                copy(LOGITS_OFFSET, &self.r5_graph_io.as_ref().expect("admitted graph I/O").logits)?;
            }
        }
        Ok(())
    }

    fn stage_r6_pair_position(&mut self, stage: &DeviceBuf, stream: &Stream, position: u32) -> Result<()> {
        let arena = self.kv.as_mut().ok_or_else(|| Error::new("paired decode graph requires the live KV arena"))?;
        if arena.position.checked_add(1) != Some(position) || position >= arena.max_tokens {
            return Err(Error::new("second decode graph must advance exactly one KV position"));
        }
        if let Some(request) = self.r3_request.as_mut() {
            request.stage(position)?;
        }
        let bytes = step_param_bytes(&DecodeParams { request: arena.request, position, valid_len: position + 1 });
        assert!(bytes.len() <= INDEX_POSITION_OFFSET - PARAM_OFFSET);
        mimo26f_kernels::host::h2d_async(&mut arena.params, 0, &bytes, stage, PARAM_OFFSET, stream)
            .map_err(host_error)?;
        if let Some(indexer) = self.r5_sglang_indexer_k.as_mut() {
            indexer.stage_position_async(position, stage, INDEX_POSITION_OFFSET, stream)?;
        }
        arena.position = position;
        self.hidden = None;
        self.embedded_token = None;
        Ok(())
    }

    fn run_r5_graph_on_stream(
        &mut self,
        graph: &Graph,
        stream: &Stream,
        active: bool,
    ) -> Result<()> {
        let io = self.r5_graph_io.as_ref().expect("native decode graph fixed I/O owner");
        let next = if active {
            Some(
                self.forward_id
                    .checked_add(1)
                    .ok_or_else(|| Error::new("native decode graph forward ID overflow"))?,
            )
        } else {
            None
        };
        let submitted = graph.replay();
        if fence_kernel_writes(stream, &io.complete, "native decode graph completion").is_err() {
            eprintln!("native decode graph completion unknown; aborting with owners alive");
            std::process::abort();
        }
        submitted?;
        if let Some(next) = next {
            self.r5_native_mla
                .as_ref()
                .expect("admitted native MLA owner")
                .check_decode_flags()?;
            if let Some(indexer) = self.r5_native_indexer.as_ref() {
                indexer.check_after_drain()?;
            }
            self.hidden = Some(view(&io.hidden));
            self.logits = Some(view(&io.logits));
            self.forward_id = next;
            self.r5_greedy_forward = Some(next);
            self.r5_feedback_step = false;
        }
        self.r5_native_moe
            .as_ref()
            .expect("admitted native MoE owner")
            .check_after_drain()
    }
}
