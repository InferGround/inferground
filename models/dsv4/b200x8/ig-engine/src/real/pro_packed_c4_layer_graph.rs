//! One production C4 layer with the same packed writers and FlashMLA kernel.
use super::*;
use super::super::pro_flashmla_v4_bridge::ResidentFlashMlaV4Graph;
use ig_kernels::{SideStream, XEvent};

pub(super) const LAYER: usize = 2;
pub(super) const BATCH: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GraphMode {
    Replay,
    Verify,
}

impl GraphMode {
    pub(super) fn requested() -> Result<Option<Self>> {
        match std::env::var("IG_PRO_PACKED_C4_LAYER_GRAPH").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("0") => Ok(None),
            Ok("1") => Ok(Some(Self::Replay)),
            Ok("verify") => Ok(Some(Self::Verify)),
            _ => Err("Invalid Pro packed C4 layer graph mode".into()),
        }
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Replay => "replay",
            Self::Verify => "verify",
        }
    }
}

pub(super) fn eligible(layer: usize, ratio: Compression, batch: usize, resident_c4: bool) -> bool {
    layer == LAYER && ratio == Compression::C4 && batch == BATCH && resident_c4
}

struct JoinEvent(Option<XEvent>);

impl JoinEvent {
    fn new() -> Result<Self> {
        Ok(Self(Some(XEvent::new()?)))
    }

    fn event(&self) -> &XEvent {
        self.0.as_ref().expect("live C4 stream event")
    }
}

impl Drop for JoinEvent {
    fn drop(&mut self) {
        if let Some(event) = self.0.take() {
            if let Err(error) = event.destroy() {
                eprintln!("Pro C4 layer graph event release failed: {error}");
                std::process::abort();
            }
        }
    }
}

struct Workspace {
    query: DeviceBuf,
    projection: DeviceBuf,
    output: DeviceBuf,
    positions: DeviceBuf,
    swa_slots: DeviceBuf,
    swa_indices: DeviceBuf,
    swa_lengths: DeviceBuf,
    compact_slots: DeviceBuf,
    host: DeviceBuf,
}

impl Workspace {
    fn allocate(owner: &ProOperatorOwner, layout: DecodeLayout) -> Result<Self> {
        let rows = layout.batch as usize;
        let query = rows * Q_HEADS * HEAD_DIM * 2;
        let projection = rows * HEAD_DIM * 2;
        let positions = rows * 8;
        let indices = rows * layout.swa_width as usize * 4;
        let scalar = rows * 4;
        let staging_bytes = positions + indices + scalar * 3;
        owner.budget((query * 2 + projection + staging_bytes) as u64)?;
        let mut w = Self {
            query: DeviceBuf::alloc(query)?,
            projection: DeviceBuf::alloc(projection)?,
            output: DeviceBuf::alloc(query)?,
            positions: DeviceBuf::alloc(positions)?,
            swa_slots: DeviceBuf::alloc(scalar)?,
            swa_indices: DeviceBuf::alloc(indices)?,
            swa_lengths: DeviceBuf::alloc(scalar)?,
            compact_slots: DeviceBuf::alloc(scalar)?,
            host: DeviceBuf::alloc_pinned(staging_bytes)?,
        };
        // Warmup can read existing compressed KV, but writes no SWA slots.
        w.query.write(0, &vec![0; query])?;
        w.projection.write(0, &vec![0; projection])?;
        w.positions.write(0, &vec![0; positions])?;
        w.swa_slots.write(0, &vec![0xff; scalar])?;
        w.swa_indices.write(0, &vec![0xff; indices])?;
        w.swa_lengths.write(0, ig_kernels::as_bytes(&[1i32; BATCH]))?;
        Ok(w)
    }

    fn stage(
        &mut self,
        plan: &ProPackedLayerPlan<'_>,
        input: &ProPackedLayerInputs<'_>,
        compact_slots: &[i32],
    ) -> Result<()> {
        let mut offset = 0;
        for (dst, bytes) in [
            (&mut self.positions, ig_kernels::as_bytes(&plan.positions)),
            (&mut self.swa_slots, ig_kernels::as_bytes(&plan.swa_writes)),
            (&mut self.swa_indices, ig_kernels::as_bytes(&plan.metadata.swa_indices)),
            (&mut self.swa_lengths, ig_kernels::as_bytes(&plan.metadata.swa_lengths)),
            (&mut self.compact_slots, ig_kernels::as_bytes(compact_slots)),
        ] {
            if bytes.len() > dst.bytes() || offset + bytes.len() > self.host.bytes() {
                return Err("Pro C4 layer graph staging extent differs".into());
            }
            if !bytes.is_empty() {
                ig_kernels::h2d_async(dst, 0, bytes, &self.host, offset)?;
            }
            offset += bytes.len();
        }
        ig_kernels::copy_d2d_async(&mut self.query, 0, input.query_bf16, 0, input.query_bf16.bytes())?;
        ig_kernels::copy_d2d_async(
            &mut self.projection, 0, input.swa_projection_bf16, 0, input.swa_projection_bf16.bytes(),
        )?;
        Ok(())
    }
}

/// Drop order releases the captured graph before its fixed buffers, stream,
/// and the writer/rotary owners. The enclosing layer drops us before its KV.
pub(super) struct C4LayerGraph {
    graph: ResidentFlashMlaV4Graph,
    workspace: Workspace,
    stream: SideStream,
    inputs_ready: JoinEvent,
    output_ready: JoinEvent,
    _writers: Rc<Writers>,
    _rope: Rc<DeviceBuf>,
    sink: DeviceBuf,
    sink_source: usize,
    layout: DecodeLayout,
    replays: u64,
    verified: u64,
}

impl C4LayerGraph {
    pub(super) fn counts(&self) -> (u64, u64) {
        (self.replays, self.verified)
    }

    fn capture(
        layer: &mut ProPackedAttentionLayer,
        runtime: &ProPackedAttentionRank,
        layout: DecodeLayout,
        input: &ProPackedLayerInputs<'_>,
    ) -> Result<Self> {
        let mut workspace = Workspace::allocate(&layer.owner, layout)?;
        let stream = SideStream::new()?;
        let inputs_ready = JoinEvent::new()?;
        let output_ready = JoinEvent::new()?;
        let sink = {
            let mut sink = allocate_staging(&layer.owner, Q_HEADS * 4)?;
            let copied = ig_kernels::copy_d2d_async(&mut sink, 0, input.attention_sink_f32, 0, Q_HEADS * 4);
            drain_chunk_copies();
            copied?;
            sink
        };
        let cache = layer.extra.as_ref().ok_or("Pro C4 graph extra pool is absent")?;
        let (indices, lengths) = layer.c4_index.as_ref()
            .ok_or("Pro C4 graph index cache is absent")?.physical_metadata()?;
        let buffers = BorrowedDecode {
            q_bf16: &workspace.query,
            swa_u8: &layer.swa.bytes,
            swa_indices_i32: &workspace.swa_indices,
            swa_lengths_i32: &workspace.swa_lengths,
            attn_sink_f32: &sink,
            extra: Some(ExtraKv { cache: &cache.bytes, indices, lengths }),
            output_bf16: &mut workspace.output,
            output_lse_f32: None,
        }.raw();
        let swa = SwaWrite {
            projection: Buffer::read(&workspace.projection),
            norm_weight: Buffer::read(&layer.norm_bf16),
            rotary: Buffer::read(&runtime.compressed_rope),
            positions: Buffer::read(&workspace.positions),
            slots: Buffer::read(&workspace.swa_slots),
            pages: Buffer::write(&mut layer.swa.bytes),
            rows: i64::from(layout.batch),
            projection_row_stride: HEAD_DIM as i64,
            rotary_rows: runtime.max_context as i64,
            page_count: i64::from(layout.swa.pages),
        };
        let writer = &runtime.writers.swa;
        let device = layer.owner.device;
        let graph = unsafe {
            runtime.flash.capture_resident_graph(&layout, buffers, device, stream.raw(), |stream| {
                writer_status((writer.launch)(writer.handle.as_ptr(), &swa, device, stream, layer.epsilon),
                              runtime.writers.last_error)
            })
        }?;
        Ok(Self {
            graph, workspace, stream, inputs_ready, output_ready,
            _writers: Rc::clone(&runtime.writers), _rope: Rc::clone(&runtime.compressed_rope),
            sink, sink_source: input.attention_sink_f32.ptr() as usize,
            layout, replays: 0, verified: 0,
        })
    }

    fn run(
        &mut self,
        layer: &mut ProPackedAttentionLayer,
        runtime: &ProPackedAttentionRank,
        plan: &ProPackedLayerPlan<'_>,
        input: &ProPackedLayerInputs<'_>,
        output: &mut DeviceBuf,
    ) -> Result<()> {
        if self.layout != plan.layout() || self.sink_source != input.attention_sink_f32.ptr() as usize {
            return Err("Pro C4 layer graph layout or sink address changed".into());
        }
        let compact_slots: Vec<_> = plan.compressed.iter().map(|row| row.physical_row).collect();
        match (compact_slots.len(), input.compressed_bf16) {
            (0, None) => (),
            (0, Some(_)) | (_, None) => return Err("Pro C4 graph rollover values differ".into()),
            (count, Some(values)) if count <= BATCH => {
                device_span(&layer.owner, values, count * HEAD_DIM * 2)?;
            }
            _ => return Err("Pro C4 graph rollover exceeds fixed decode rows".into()),
        }
        let enqueue = (|| -> Result<()> {
            self.workspace.stage(plan, input, &compact_slots)?;
            if let Some(values) = input.compressed_bf16 {
                let writer = runtime.writers.c4.as_ref().ok_or("Pro C4 packed writer is absent")?;
                let cache = layer.extra.as_mut().ok_or("Pro C4 graph extra pool is absent")?;
                let write = ExtraWrite {
                    values: Buffer::read(values),
                    slots: Buffer::read(&self.workspace.compact_slots),
                    pages: Buffer::write(&mut cache.bytes),
                    rows: compact_slots.len() as i64,
                    page_count: i64::from(self.layout.extra.pages),
                };
                let status = unsafe {
                    (writer.launch)(writer.handle.as_ptr(), &write, layer.owner.device, PER_THREAD_STREAM)
                };
                writer_status(status, runtime.writers.last_error)?;
            }
            self.inputs_ready.event().record()?;
            self.inputs_ready.event().wait_on(&self.stream)?;
            unsafe { self.graph.replay()? };
            self.output_ready.event().record_on(&self.stream)?;
            self.output_ready.event().wait()?;
            ig_kernels::copy_d2d_async(output, 0, &self.workspace.output, 0, output.bytes())?;
            Ok(())
        })();
        if enqueue.is_err() {
            // Event submission can fail before a join. Drain both streams
            // before any temporary input or output owner can be released.
            drain_chunk_copies();
            if let Err(error) = self.stream.synchronize() {
                eprintln!("Pro C4 graph stream could not drain: {error}");
                std::process::abort();
            }
            return enqueue;
        }
        drain_chunk_copies();
        self.replays += 1;
        Ok(())
    }
}

impl ProPackedAttentionLayer {
    pub(super) fn execute_c4_layer_graph(
        &mut self,
        runtime: &ProPackedAttentionRank,
        plan: &ProPackedLayerPlan<'_>,
        input: &ProPackedLayerInputs<'_>,
        output: &mut DeviceBuf,
        mode: GraphMode,
    ) -> Result<()> {
        self.check_execute(runtime, plan, input)?;
        self.poisoned = true;
        let mut graph = match self.c4_graph.take() {
            Some(graph) => graph,
            None => C4LayerGraph::capture(self, runtime, plan.layout(), input)?,
        };
        let result = (|| -> Result<()> {
            graph.run(self, runtime, plan, input, output)?;
            if mode == GraphMode::Verify {
                let bytes = output.bytes();
                let mut control = allocate_staging(&self.owner, bytes)?;
                // Both attention caches already contain the graph step's writes.
                self.decode_paged(runtime, &plan.layout(), plan, input, &mut control)?;
                let mut candidate = vec![0; bytes];
                let mut reference = vec![0; bytes];
                output.read(0, &mut candidate)?;
                control.read(0, &mut reference)?;
                if candidate != reference {
                    return Err("Pro C4 layer graph output differs from same-cache eager".into());
                }
                graph.verified += 1;
            }
            Ok(())
        })();
        self.c4_graph = Some(graph);
        result?;
        self.last_step = Some(plan.step);
        self.poisoned = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_admits_only_the_exact_real_c4_decode_layer_and_bucket() {
        assert!(eligible(2, Compression::C4, 32, true));
        assert!(!eligible(0, Compression::C128, 32, true));
        assert!(!eligible(6, Compression::C4, 32, true));
        assert!(!eligible(2, Compression::C4, 31, true));
        assert!(!eligible(2, Compression::C4, 32, false));
    }
}
