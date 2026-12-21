//! An opt-in fixed-width graph of the decode body. The head and sampler run
//! after the replay, on the same stream as the graph and its input staging.

use super::*;
use crate::graphprobe::{ReplayGraph, TorchModelOwner};
use crate::native_engram::CapturedText;
use super::decode_batch_graph_profile::ReplayProfile;
#[cfg(feature = "cuda-mem")]
use super::decode_batch_graph_profile::ReplayEventProfile;
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static NEXT_WORKSPACE: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// One tick per model dispatch of this rank (decode, verify, placeholder or
    /// prefill; not the draft, whose allocations stay in its own workspace's step scope).
    static DISPATCH_EPOCH: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Advance the dispatch epoch at the start of a model dispatch.
pub(in crate::decode40) fn bump_dispatch_epoch() {
    DISPATCH_EPOCH.with(|epoch| epoch.set(epoch.get() + 1));
}

fn dispatch_epoch() -> u64 {
    DISPATCH_EPOCH.with(std::cell::Cell::get)
}

/// A private allocation workspace for an owner outside the graphs (the eager
/// DSpark draft), so its step buffers never alias another owner's.
pub(super) fn next_workspace() -> u64 {
    NEXT_WORKSPACE.fetch_add(1, Ordering::Relaxed)
}

thread_local! {
    static LAUNCH_SEQUENCE: Cell<u64> = const { Cell::new(0) };
}

#[derive(Clone, Copy)]
pub(in crate::decode40) struct GraphLaunchWitness {
    pub sequence: u64,
    pub owner: u64,
    pub width: usize,
}

impl GraphLaunchWitness {
    pub(in crate::decode40) fn record(owner: u64, width: usize) -> Result<Self, String> {
        if owner == 0 || !(matches!(width, 1 | 8 | 32 | 192) || verify_bucket(width)) {
            return Err("Native graph launch has an invalid owner or width".into());
        }
        LAUNCH_SEQUENCE.with(|next| {
            let sequence = next.get().checked_add(1).ok_or("Native graph launch sequence exhausted")?;
            next.set(sequence);
            Ok(Self { sequence, owner, width })
        })
    }
}

/// A verify bucket's rows (`decode_scheduler::r11_verify_buckets`).
pub(in crate::decode40) fn verify_bucket(width: usize) -> bool {
    crate::decode40::decode_scheduler::r11_verify_buckets().contains(&width)
}

pub(super) struct BatchGraph {
    // Destroy the graph before the external allocations it references.
    replay: Option<ReplayGraph>,
    captured_scratch: Option<Scratch>,
    captured_model_output: Option<Buffer>,
    captured_text: Option<CapturedText>,
    protected_captured_text: Vec<[usize; 5]>,
    capture_text: bool,
    capture_metadata: bool,
    metadata_binding: Option<Vec<(usize, usize, usize)>>,
    protected_metadata_binding: Option<Vec<(usize, usize, usize)>>,
    metadata_capture_receipt: Option<Value>,
    metadata_completed_replays: usize,
    captured_text_replays: u64,
    rank: i32,
    workspace: u64,
    width: usize,
    placeholder: bool,
    warm_owner: Option<TorchModelOwner>,
    /// The dispatch epoch of the warm walk. A capture reuses blocks the warm walk
    /// released to the shared pool, so it runs only in the very next dispatch; a warm
    /// followed by any other dispatch (another bucket, a prefill) is discarded and redone.
    warm_epoch: u64,
    /// Warms discarded because another dispatch ran before the capture.
    rewarms: u64,
    copy_plan: Vec<(usize, usize, u64)>,
    binds: Vec<crate::copystage::CaptureBind>,
    existing_uploads: Vec<crate::copystage::CaptureBind>,
    historical_real_owner: Option<u64>,
    signature: Option<GraphSignature>,
    comparison: Option<GraphComparison>,
    compare_enabled: bool,
    pinned_io: bool,
    capture_memsets: Option<Value>,
    direct_moe_input_layers: usize,
    profile: Option<ReplayProfile>,
    /// The last profiled replay's segments, until the step log takes them (`take_last_replay`).
    last_replay: Option<ReplayDurations>,
    #[cfg(feature = "cuda-mem")]
    event_profile: Option<ReplayEventProfile>,
    engram_cpu_prefetch: bool,
    engram_workers: Option<model40::EngramCheckpointWorkers>,
    witness_enabled: bool,
    witness: Option<GraphLaunchWitness>,
    wait14_in_graph: bool,
    wait14_captured: bool,
    wait14_replays: usize,
    policy_refill: bool,
    policy_refills: u64,
    policy_refilled_pages: u64,
    sampler_prestage: Option<SamplerPrestage>,
}

#[derive(Default)]
struct SamplerPrestage {
    // The graph owner is dropped first, so these addresses stay live even
    // when an error interrupts a replay before the token barrier.
    inputs: Option<PrestagedSamplerInputs>,
    replays: u64,
    total: Duration,
    max: Duration,
}

#[derive(PartialEq)]
struct GraphSignature {
    role_addresses: String,
    slot_addresses: Vec<(usize, usize)>,
    rope_addresses: String,
    engram_addresses: Vec<(usize, usize, usize)>,
    native_engram_addresses: Option<[[usize; 4]; et::LAYERS.len()]>,
    engram_wait14_binding: Option<(usize, usize)>,
    captured_text_binding: Option<[usize; 5]>,
    captured_model_output: Option<usize>,
    historical_addresses: Option<Vec<usize>>,
}

impl GraphSignature {
    fn read(
        weights: &Weights,
        engram_addresses: Vec<(usize, usize, usize)>,
        native_engram_addresses: Option<[[usize; 4]; et::LAYERS.len()]>,
        engram_wait14_binding: Option<(usize, usize)>,
        captured_text_binding: Option<[usize; 5]>,
        captured_model_output: Option<usize>,
        historical_addresses: Option<Vec<usize>>,
    ) -> Result<Self, String> {
        Ok(Self {
            role_addresses: crate::decbuf::graph_role_identity(),
            slot_addresses: crate::allocpool::graph_slot_identity(),
            rope_addresses: weights.kv_norm_graph_rope_identity()?,
            engram_addresses,
            native_engram_addresses,
            engram_wait14_binding,
            captured_text_binding,
            captured_model_output,
            historical_addresses,
        })
    }
}

impl BatchGraph {
    pub(super) fn new(rank: i32, width: usize, placeholder: bool) -> Result<Self, String> {
        if !(matches!(width, 1 | 8 | 32 | 192) || (!placeholder && verify_bucket(width)))
            || (placeholder && width != 1)
            || !crate::allocpool::enabled()
            || !crate::allocpool::slots_enabled()
            || !super::super::native_mhc_decode::admit(false)?
            || first_diff::enabled()
            || !layer0::tail_handoff_enabled()
        {
            return Err("Batched graph requires device slots, native mHC and trace-free tail handoff".into());
        }
        let engram_cpu_prefetch = !placeholder
            && std::env::var("DS41F_R10_ENGRAM_CPU_PREFETCH").as_deref() == Ok("1");
        let compare_enabled = std::env::var("DS41F_R10_BATCH_GRAPH_COMPARE").as_deref() == Ok("1");
        if engram_cpu_prefetch && (width < 8 || compare_enabled) {
            return Err("Engram CPU prefetch requires a real width-8/32 graph without comparison".into());
        }
        let policy_refill = !placeholder && packed_prefill_post_publication_reset_enabled();
        if policy_refill && layer0::resident_capture_constants_enabled() {
            return Err("Packed replay-refill diagnostic requires the captured constant upload path".into());
        }
        let sampler_prestage = !placeholder
            && std::env::var("DS41F_R10_SAMPLER_PRESTAGE").as_deref() == Ok("1");
        if sampler_prestage && (width != 1 || compare_enabled || policy_refill) {
            return Err("Sampler prestaging requires real width-one native-sampled replay".into());
        }
        let capture_text = std::env::var("DS41F_R10_CAPTURE_TEXT_ENGRAM").as_deref() == Ok("1");
        let wait14_in_graph = std::env::var("DS41F_R10_ENGRAM_WAIT14_IN_GRAPH").as_deref() == Ok("1");
        if capture_text && (compare_enabled || policy_refill || engram_cpu_prefetch
            || wait14_in_graph || !cudamem::device_mode())
        {
            return Err("Captured text Engram requires an isolated, trace-free device graph".into());
        }
        let capture_metadata = decode_batch_metadata::original_graph_metadata_enabled()?;
        if capture_metadata && !capture_text {
            return Err("Original graph metadata requires the original captured text/model path".into());
        }
        crate::copystage::force_async(true);
        Ok(Self {
            replay: None,
            captured_scratch: None,
            captured_model_output: None,
            captured_text: None,
            protected_captured_text: Vec::new(),
            capture_text,
            capture_metadata,
            metadata_binding: None,
            protected_metadata_binding: None,
            metadata_capture_receipt: None,
            metadata_completed_replays: 0,
            captured_text_replays: 0,
            rank,
            workspace: NEXT_WORKSPACE.fetch_add(1, Ordering::Relaxed),
            width,
            placeholder,
            warm_owner: None,
            warm_epoch: 0,
            rewarms: 0,
            copy_plan: Vec::new(),
            binds: Vec::new(),
            existing_uploads: Vec::new(),
            historical_real_owner: None,
            signature: None,
            comparison: None,
            compare_enabled,
            pinned_io: std::env::var("DS41F_R10_BATCH_GRAPH_PINNED_IO").as_deref() == Ok("1"),
            capture_memsets: None,
            direct_moe_input_layers: 0,
            profile: (std::env::var("DS41F_R10_BATCH_GRAPH_PROFILE").as_deref() == Ok("1"))
                .then(ReplayProfile::default),
            last_replay: None,
            #[cfg(feature = "cuda-mem")]
            event_profile: None,
            engram_cpu_prefetch,
            engram_workers: None,
            witness_enabled: std::env::var("DS41F_R10_DISPATCH_LEDGER").as_deref() == Ok("1"),
            witness: None,
            wait14_in_graph,
            wait14_captured: false,
            wait14_replays: 0,
            policy_refill,
            policy_refills: 0,
            policy_refilled_pages: 0,
            sampler_prestage: sampler_prestage.then(SamplerPrestage::default),
        })
    }

    pub(super) fn workspace(&self) -> u64 {
        self.workspace
    }

    pub(super) fn captures_text(&self) -> bool {
        self.capture_text
    }

    pub(super) fn captures_metadata(&self) -> bool {
        self.capture_metadata
    }

    pub(super) fn pinned_io(&self) -> bool {
        self.pinned_io
    }

    pub(super) fn profiling(&self) -> bool {
        self.profile.is_some() && self.replay.is_some()
    }

    /// The last profiled replay's host segments (`DS41F_R10_BATCH_GRAPH_PROFILE=1`), once.
    pub(super) fn take_last_replay(&mut self) -> Option<ReplayDurations> {
        self.last_replay.take()
    }

    #[cfg(feature = "cuda-mem")]
    pub(super) fn prepare_event_profile(&mut self, count: usize) -> Result<(), String> {
        if self.rank != 0 || self.replay.is_none() || self.event_profile.is_some() {
            return Err("Replay events require rank zero's warmed graph owner".into());
        }
        self.event_profile = Some(ReplayEventProfile::new(count)?);
        Ok(())
    }

    #[cfg(feature = "cuda-mem")]
    pub(super) fn stop_event_profile(&mut self) -> Result<(), String> {
        self.event_profile.as_mut().ok_or("Graph replay event profile is missing")?.stop()
    }

    pub(super) fn take_witness(&mut self) -> Option<GraphLaunchWitness> {
        self.witness.take()
    }

    /// The placeholder keeps its uploads, metadata and captured text away from every
    /// already captured real graph (one per verify bucket, the active one and the
    /// parked ones). At least one real graph must be captured.
    pub(super) fn protect_existing_uploads(&mut self, existing: &[&Self]) -> Result<(), String> {
        let captured: Vec<&Self> = existing.iter().copied().filter(|graph| graph.replay.is_some()).collect();
        if !self.placeholder || captured.is_empty()
            || existing.iter().any(|graph| graph.placeholder || graph.workspace == self.workspace)
        {
            return Err("Placeholder capture requires an independent, already captured real graph".into());
        }
        self.existing_uploads.clear();
        self.protected_captured_text.clear();
        let mut metadata = Vec::new();
        for graph in captured {
            self.existing_uploads.extend_from_slice(&graph.binds);
            if let Some(binding) = &graph.metadata_binding {
                metadata.extend_from_slice(binding);
            }
            if let Some(text) = graph.captured_text.as_ref() {
                self.protected_captured_text.push(text.binding()?);
            }
        }
        self.protected_metadata_binding = (!metadata.is_empty()).then_some(metadata);
        Ok(())
    }

    pub(super) fn protect_historical_uploads(
        &mut self,
        owner: u64,
        binds: &[crate::copystage::CaptureBind],
    ) -> Result<(), String> {
        if !self.placeholder || self.width != 1 || self.warm_owner.is_some() || self.replay.is_some()
            || self.historical_real_owner.is_some() || !self.existing_uploads.is_empty()
            || self.compare_enabled || self.wait14_in_graph || owner == 0 || binds.is_empty()
        {
            return Err("Historical C8 placeholder needs an independent fresh width-one owner".into());
        }
        require_disjoint_uploads(&[], binds)?;
        self.existing_uploads.extend_from_slice(binds);
        self.historical_real_owner = Some(owner);
        self.witness_enabled = true;
        Ok(())
    }

    pub(super) fn historical_live_bindings(&self) -> Result<(u64, &[crate::copystage::CaptureBind]), String> {
        let owner = self.replay.as_ref().and_then(ReplayGraph::torch_model_owner_id)
            .filter(|_| !self.placeholder)
            .ok_or("Historical real graph must already be captured")?;
        Ok((owner, &self.binds))
    }

    pub(super) fn set_historical_idle_owner(&mut self, owner: u64) -> Result<(), String> {
        if !self.placeholder || self.width != 1 || self.warm_owner.is_some() || self.replay.is_some()
            || self.historical_real_owner.is_some() || self.compare_enabled || self.wait14_in_graph
            || owner == 0 || !self.witness_enabled
        {
            return Err("Historical N16 idle graph requires private width one and launch witnesses".into());
        }
        self.historical_real_owner = Some(owner);
        Ok(())
    }

    pub(super) fn historical_idle_protects(&self, owner: u64) -> bool {
        self.placeholder && self.historical_real_owner == Some(owner)
    }

    pub(super) fn historical_real_owner(&self) -> Option<u64> {
        self.historical_real_owner
    }

    pub(super) fn start_engram_cpu_prefetch(
        &mut self,
        max_context: usize,
        topo: &Topology,
        weights: &mut Weights,
        requests: &[BatchDecodeRequest<'_>],
    ) -> Result<(), String> {
        if !self.engram_cpu_prefetch {
            return Ok(());
        }
        if max_context != 32 || topo.engram != et::LAYERS || weights.engram_resident().is_some()
            || weights.native_engram().is_some() || requests.len() != self.width
        {
            return Err("Engram CPU prefetch requires the N16 graph and checkpoint Engram path".into());
        }
        let [first, second] = et::LAYERS.map(|layer| graph_engram_rows(layer, requests, false));
        let rows = [first?, second?];
        if self.engram_workers.is_none() {
            self.engram_workers = Some(model40::EngramCheckpointWorkers::open(weights)?);
        }
        self.engram_workers.as_mut().unwrap().start(rows)
    }

    pub(super) fn forward(
        &mut self,
        engine: &mut NativeDecodeBatch,
        geo: &Geo,
        topo: &Topology,
        weights: &mut Weights,
        requests: &[BatchDecodeRequest<'_>],
        rows: &[BatchPosition],
        ids: &[usize],
        metadata: &mut BatchMetadata,
        sampler: Option<(&NativeSampler, &[SamplingRow])>,
        metadata_duration: Duration,
    ) -> Result<DecodeBatchOutput, String> {
        if rows.len() != self.width || weights.engram_resident().is_some() {
            return Err("Batched graph requires its fixed width and the existing staged Engram receive path".into());
        }
        if self.witness.is_some() {
            return Err("Previous graph dispatch witness was not consumed".into());
        }
        let profile_this_replay = self.profiling();
        let mut elapsed = ReplayDurations {
            metadata: metadata_duration,
            ..ReplayDurations::default()
        };
        if self.capture_metadata {
            let binding = metadata.graph_input_binding().ok_or("Original graph metadata has no source tensors")?;
            if let Some(previous) = &self.metadata_binding {
                if previous != &binding {
                    return Err("Original graph metadata addresses changed before replay".into());
                }
            } else {
                if let Some(real) = &self.protected_metadata_binding {
                    require_disjoint_metadata(&binding, real)?;
                }
                self.metadata_binding = Some(binding);
            }
        }
        let placeholder = engine.placeholder_mask.is_some();
        let native_owner = weights.native_engram();
        if self.capture_text {
            if !(3..=native_index_max_context()).contains(&engine.max_context)
                || topo.engram.as_slice() != et::LAYERS.as_slice()
                || topo.layers != 40 || !weights.has_native_token_embedding() || engine.historical.is_some()
                || (geo.vocab, geo.hidden) != (129_280, 5120)
                || ids.len() != self.width || requests.len() != self.width
                || rows.iter().any(|row| row.position >= engine.max_context)
                || weights.ep().is_none_or(|ep| ep.world != 8 || ep.rank as i32 != self.rank)
            {
                return Err("Captured text Engram requires the admitted EP8 DSV41F model and native vocabulary".into());
            }
            let owner = native_owner.as_ref().ok_or("Missing captured text Engram owner")?;
            if self.captured_text.is_none() {
                let state = CapturedText::new(owner.clone(), self.width)?;
                let binding = state.binding()?;
                if self.protected_captured_text.iter().any(|real| binding.iter().any(|addr| real.contains(addr))) {
                    return Err("Placeholder and real captured text storage alias".into());
                }
                self.captured_text = Some(state);
            }
            let state = self.captured_text.as_mut().unwrap();
            if !state.belongs_to(owner) {
                return Err("Captured text Engram owner or forward stream changed".into());
            }
            let windows = native_engram_windows(requests, placeholder)?;
            state.refill(ids, geo.vocab, &windows)?;
            if self.captured_model_output.is_none() {
                self.captured_model_output = Some(crate::allocpool::outside_slots(|| {
                    Buffer::overwritten(&[self.width, geo.hidden], dtype::BF16)
                }));
            }
        }
        if engine.historical.is_some()
            && (self.compare_enabled || self.policy_refill || self.sampler_prestage.is_some()
                || native_owner.is_some() || self.engram_cpu_prefetch || self.wait14_in_graph
                || weights.ep().is_none_or(|ep| ep.world != 8 || ep.rank as i32 != self.rank))
        {
            return Err("Historical N16 graph requires its original EP8 policy and seed owner".into());
        }
        let historical_addresses = engine.historical_addresses(metadata);
        if native_owner.is_some() && self.compare_enabled {
            return Err("Native Engram graph requires one forward per dispatch".into());
        }
        if placeholder != self.placeholder || (placeholder && self.compare_enabled) {
            return Err("Batched graph role does not match its decode owner".into());
        }
        let prestage_sampler = self.sampler_prestage.as_ref().map(|_| {
            sampler.ok_or("Sampler prestaging requires native sampling")
        }).transpose()?;
        if self.compare_enabled && self.comparison.is_none() {
            self.comparison = Some(GraphComparison {
                eager: Box::new(engine.copy_graph_probe_caches(geo, topo)?),
                evidence: Vec::new(),
            });
        }
        let compare = self
            .comparison
            .as_mut()
            .filter(|probe| probe.evidence.len() < 3);
        let expected = if let Some(probe) = compare {
            Some(probe.expected(geo, topo, weights, requests)?)
        } else {
            None
        };
        // The placeholder has a fixed n-gram and reads the same bytes for
        // every replay. A real request's changing history must be restaged.
        let engram_started = start_if(profile_this_replay);
        let mut native_owner = native_owner.as_ref().filter(|_| !self.capture_text)
            .map(|owner| owner.borrow_mut());
        if self.wait14_in_graph && native_owner.is_none() {
            return Err("Captured layer 14 wait requires the original DeepEP Engram owner".into());
        }
        let mut native_engram = native_owner.as_deref_mut().map(|owner| {
            begin_native_engram(owner, requests, placeholder)?.wait_for_graph(self.wait14_in_graph)
        }).transpose()?;
        let native_addresses = native_engram.as_ref().map(crate::native_engram::GraphEngram::identity);
        let wait14_binding = native_engram.as_ref().and_then(crate::native_engram::GraphEngram::wait14_binding);
        let mut engram = if !self.capture_text && native_engram.is_none() && (!placeholder || self.replay.is_none()) {
            Some(stage_engram(topo, weights, requests, placeholder, self.engram_workers.as_mut())?)
        } else {
            None
        };
        let engram_addresses: Vec<_> = engram
            .iter().flatten()
            .map(|(&layer, (weight, scale))| (layer, weight.address(), scale.address()))
            .collect();
        elapsed.engram = since(engram_started);
        if self.replay.is_none() && self.warm_owner.is_some() && dispatch_epoch() != self.warm_epoch + 1 {
            self.warm_owner = None;
            self.rewarms += 1;
            metadata.reset_graph_warm();
        }
        let mut walk = |engine: &mut NativeDecodeBatch, weights: &mut Weights,
                        text: Option<&mut CapturedText>, model_output: Option<&mut Buffer>,
                        direct_moe: Option<&mut usize>| {
            if self.capture_metadata {
                metadata.copy_graph_inputs()?;
            }
            if let Some(text) = text {
                let device_ids = text.copy_input()?;
                weights.gather_graph_token_embedding(geo, device_ids, rows.len(), &metadata.residual)?;
                let mut scratch = text.with_fetch(|fetch| engine.device_body(
                    geo, topo, weights, requests, rows, ids, metadata, None,
                    Some(NativeEngramForward::Eager(fetch)), direct_moe,
                ))?;
                let output = model_output.ok_or("Missing captured model output slot")?;
                NativeDecodeBatch::hand_off_captured_output(geo, rows.len(), weights, &mut scratch, output)?;
                Ok(scratch)
            } else {
                engine.device_body(geo, topo, weights, requests, rows, ids, metadata,
                    engram.as_mut(), native_engram.as_mut().map(NativeEngramForward::Graph), direct_moe)
            }
        };
        if self.replay.is_none() && self.warm_owner.is_none() {
            self.warm_epoch = dispatch_epoch();
            let owner = TorchModelOwner::new(self.rank)?;
            owner.warm_begin()?;
            crate::copystage::begin_pin_plan();
            let mut run = || {
                if let Some(text) = &mut self.captured_text {
                    text.mark_submitted();
                }
                let scratch = walk(engine, weights, self.captured_text.as_mut(),
                    self.captured_model_output.as_mut(), None);
                crate::copystage::end_pin_plan();
                let mut scratch = scratch?;
                owner.warm_end()?;
                engine.output_tail(geo, topo, weights, self.width, &mut scratch,
                    self.capture_text, sampler, None, None)
            };
            let warm = if expected.is_some() {
                first_diff::run(run).map(|(output, trace)| (output, Some(trace)))
            } else {
                run().map(|output| (output, None))
            };
            let (output, trace) =
                warm.map_err(|error| format!("Batched graph warm walk: {error}"))?;
            if let Some(native) = native_engram {
                native.finish()?;
            }
            if let Some(text) = &mut self.captured_text {
                text.mark_completed();
            }
            if self.capture_metadata {
                metadata.graph_inputs_completed();
            }
            self.copy_plan = crate::copystage::pin_plan_entries_with_calls();
            if self.historical_real_owner.is_some() {
                require_disjoint_uploads(&self.copy_plan, &self.existing_uploads)?;
            }
            self.warm_owner = Some(owner);
            if let Some(expected) = expected {
                self.comparison
                    .as_mut()
                    .unwrap()
                    .record("warm_eager", expected, &output, trace)?;
            }
            return Ok(output);
        }

        if let Some(owner) = self.warm_owner.take() {
            // The pinned arena indexes graph H2D pages by destination. Keep
            // existing captured pages out of the placeholder's bind plan.
            require_disjoint_uploads(&self.copy_plan, &self.existing_uploads)?;
            let pinned = crate::graphprobe::prebind_pages(&self.copy_plan, 1);
            if pinned["failed"] != 0 {
                return Err(format!("Batched graph copy binding: {pinned}"));
            }
            let mut scratch = None;
            let census = self.rank == 0
                && std::env::var("DS41F_R10_CAPTURE_MEMSET_CENSUS").as_deref() == Ok("1");
            if census {
                ds41f_shim::stream::audit_reset();
            }
            let mut direct_moe_input_layers = 0;
            let replay = ReplayGraph::capture_on_torch(&self.copy_plan, owner, |_| {
                scratch = Some(walk(engine, weights, self.captured_text.as_mut(),
                    self.captured_model_output.as_mut(), Some(&mut direct_moe_input_layers))?);
                Ok(())
            })
            .map_err(|error| format!("Batched graph capture width {}: {error}", self.width))?;
            if census {
                let snapshot = ds41f_shim::stream::audit_snapshot();
                if !snapshot.enabled {
                    return Err("Graph capture memset census requires the stream audit".into());
                }
                self.capture_memsets = Some(json!({
                    "decbuf_enabled": crate::decbuf::enabled(),
                    "memsets": crate::streamaudit::memsets(&snapshot.all),
                }));
            }
            self.binds = crate::copystage::take_capture_binds();
            let captured = self.binds.iter().map(|b| (b.dst, b.len, 1)).collect::<Vec<_>>();
            require_disjoint_uploads(&captured, &self.existing_uploads)?;
            self.wait14_captured = native_engram.as_ref().is_some_and(|engram| engram.wait14_recorded());
            if self.wait14_in_graph != self.wait14_captured {
                return Err("Batched graph capture did not record the requested layer 14 wait".into());
            }
            let text_binding = self.captured_text.as_ref().map(CapturedText::binding).transpose()?;
            self.signature = Some(GraphSignature::read(
                weights, engram_addresses.clone(), native_addresses, wait14_binding, text_binding,
                self.captured_model_output.as_ref().map(Buffer::address), historical_addresses.clone(),
            )?);
            if self.capture_metadata {
                self.metadata_capture_receipt = metadata.graph_input_receipt();
            }
            self.captured_scratch = scratch;
            self.direct_moe_input_layers = direct_moe_input_layers;
            self.replay = Some(replay);
        }
        let launch_started = start_if(profile_this_replay);
        let replay = self.replay.as_mut().ok_or("Missing batch graph owner")?;
        let engram_addresses = if !self.capture_text && native_engram.is_none()
            && placeholder && engram_addresses.is_empty()
        {
            // Unlike real requests, the private placeholder stages fixed
            // values once. Another width may subsequently use Engram, so
            // its receive pages must belong to this graph's workspace.
            placeholder_engram_addresses(topo, weights)?
        } else {
            engram_addresses
        };
        let text_binding = self.captured_text.as_ref().map(CapturedText::binding).transpose()?;
        if self.signature.as_ref() != Some(&GraphSignature::read(
            weights, engram_addresses, native_addresses, wait14_binding, text_binding,
            self.captured_model_output.as_ref().map(Buffer::address), historical_addresses,
        )?) {
            return Err("Batched graph resident workspace changed before replay".into());
        }
        elapsed.graph_signature = since(launch_started);
        let prestage_started = start_if(profile_this_replay && prestage_sampler.is_some());
        let prestaged = if let Some((native_sampler, sampling_rows)) = prestage_sampler {
            let stage = self.sampler_prestage.as_mut().unwrap();
            native_sampler.prestage(sampling_rows, &mut stage.inputs)?;
            stage.inputs.as_ref()
        } else {
            None
        };
        let prestage_wall = since(prestage_started);
        let enqueue_started = start_if(profile_this_replay);
        if self.policy_refill {
            if self.binds.is_empty() {
                return Err("Packed policy diagnostic requires captured host upload pages".into());
            }
            for bind in &self.binds {
                let dst = bind.dst as *mut core::ffi::c_void;
                let bytes = crate::copystage::read_page_slot(dst, bind.page, bind.len)?;
                crate::copystage::write_page_slot(dst, bind.page, &bytes)?;
            }
        }
        if self.capture_metadata {
            metadata.graph_inputs_submitted()?;
        }
        if let Some(text) = &mut self.captured_text {
            text.mark_submitted();
        }
        #[cfg(feature = "cuda-mem")]
        let event_start = self.event_profile.as_ref().map(ReplayEventProfile::start)
            .transpose()?.flatten();
        #[cfg(feature = "cuda-mem")]
        let mut replay_times = None;
        #[cfg(feature = "cuda-mem")]
        let launched = if event_start.is_some() {
            replay.launch_ordered_model_observed().map(|times| replay_times = Some(times))
        } else {
            replay.launch_ordered_model()
        };
        #[cfg(not(feature = "cuda-mem"))]
        let launched = replay.launch_ordered_model();
        if self.wait14_captured {
            // Mark the wait as queued before any fallible output work. On an
            // ambiguous launch failure the fetch must not issue a second wait.
            native_engram.as_mut().expect("captured wait has a live fetch")
                .note_wait14_replay_launch(launched.is_ok());
        }
        launched?;
        #[cfg(feature = "cuda-mem")]
        if let (Some(started), Some(times)) = (event_start, replay_times) {
            self.event_profile.as_mut().unwrap().end(started, times)?;
        }
        self.wait14_replays += usize::from(self.wait14_captured);
        if self.policy_refill {
            cudamem::device_sync()?;
            self.policy_refills += 1;
            self.policy_refilled_pages += self.binds.len() as u64;
        }
        if self.witness_enabled {
            let owner = replay.torch_model_owner_id().ok_or("Missing native graph launch owner")?;
            if self.historical_real_owner == Some(owner) {
                return Err("Historical real and placeholder graph owner IDs alias".into());
            }
            self.witness = Some(GraphLaunchWitness::record(owner, self.width)?);
        }
        elapsed.graph_enqueue = since(enqueue_started);
        elapsed.validate_and_enqueue = since(launch_started);
        weights.set_layer(topo.layers - 1);
        let scratch = self
            .captured_scratch
            .as_mut()
            .ok_or("Missing batched graph output")?;
        let pending_observation = g1024_persistent_cache_observer::enqueue(
            engine, metadata, rows, self.witness, sampler.is_some(), text_binding.map(|binding| binding[1]),
        );
        let output = engine.output_tail(geo, topo, weights, self.width, scratch, self.capture_text,
            sampler, prestaged, profile_this_replay.then_some(&mut elapsed))?;
        replay.tail_barrier_completed()?;
        pending_observation.original_barrier(&output);
        if self.capture_metadata {
            metadata.graph_inputs_completed();
            self.metadata_completed_replays += 1;
        }
        if let Some(text) = &mut self.captured_text {
            text.mark_completed();
            self.captured_text_replays += 1;
        }
        if let Some(stage) = &mut self.sampler_prestage {
            stage.replays += 1;
            stage.total += prestage_wall;
            stage.max = stage.max.max(prestage_wall);
        }
        if let Some(native) = native_engram {
            native.finish()?;
        }
        if profile_this_replay {
            self.last_replay = Some(elapsed);
            self.profile.as_mut().unwrap().add(elapsed);
        }
        if let Some(expected) = expected {
            let probe = self.comparison.as_mut().unwrap();
            let phase = if probe.evidence.len() == 1 {
                "first_replay"
            } else {
                "next_replay"
            };
            probe.record(phase, expected, &output, None)?;
        }
        Ok(output)
    }

    pub(super) fn owner_info(&self) -> Result<Option<Value>, String> {
        match &self.replay {
            Some(graph) => graph.torch_model_info(),
            None => Ok(None),
        }
    }

    pub(super) fn torch_private_pool_receipt(&self) -> Result<Value, String> {
        self.replay.as_ref().ok_or("Batched graph never recorded")?.torch_private_pool_receipt()
    }

    /// A verify bucket that was warmed (perhaps more than once) but never captured
    /// has no owner; its receipt only counts the eager warm walks it ran.
    pub(super) fn uncaptured_receipt(&self) -> Option<Value> {
        self.replay.is_none().then(|| json!({
            "width": self.width, "placeholder": self.placeholder,
            "warm_eager_steps": self.rewarms + u64::from(self.warm_owner.is_some()),
            "rewarms": self.rewarms, "owner": {"owner_id": 0, "real_replays": 0},
        }))
    }

    pub(super) fn finish(&mut self) -> Result<Value, String> {
        let graph = self.replay.as_mut().ok_or("Batched graph never recorded")?;
        let nodes = graph.nodes();
        #[cfg(feature = "cuda-mem")]
        let topology = self.event_profile.as_ref().map(|_| graph.graph_topology()).transpose()?;
        let owner = graph
            .finish_torch_model()?
            .ok_or("Missing native Torch graph receipt")?;
        if self.wait14_in_graph && (!self.wait14_captured || owner["real_replays"] != self.wait14_replays) {
            return Err("Batched graph layer 14 wait replay count differs from graph owner".into());
        }
        let mut receipt = json!({
            "width": self.width, "warm_eager_steps": 1 + self.rewarms, "rewarms": self.rewarms, "workspace_isolated": true,
            "pinned_io": self.pinned_io,
            "replay_wall_profile": self.profile.as_ref().map(ReplayProfile::receipt),
            "graph_nodes": nodes, "real_replays": owner["real_replays"],
            "placeholder": self.placeholder,
            "engram_cpu_prefetch": self.engram_workers.is_some(),
            "engram_cpu_workers": if self.engram_workers.is_some() { et::LAYERS.len() } else { 0 },
            "other_graph_upload_bindings": self.existing_uploads.len(),
            "captured_constant_uploads": self.binds.len(),
            "policy_replay_refill": self.policy_refill.then(|| json!({
                "actual_replays": self.policy_refills,
                "refilled_pages": self.policy_refilled_pages,
                "pages_per_replay": self.binds.len(),
                "from_external_source": 0,
                "synchronized_before_tail": true,
            })),
            "owner": owner,
            "comparison": self.comparison.as_ref().map(|probe| &probe.evidence),
        });
        if self.capture_metadata {
            let mut metadata = self.metadata_capture_receipt.take()
                .ok_or("Missing original graph metadata capture receipt")?;
            if owner["real_replays"] != self.metadata_completed_replays
                || metadata["warm_h2d_enqueues"] != metadata["tensor_count"]
                || metadata["capture_h2d_enqueues"] != metadata["tensor_count"]
                || metadata["pending"] != false
            {
                return Err("Original metadata did not execute one warm/capture and every completed replay".into());
            }
            metadata["completed_replays"] = json!(self.metadata_completed_replays);
            metadata["protected_real_binding"] = json!(self.protected_metadata_binding.is_some());
            receipt["captured_input_metadata"] = metadata;
        }
        if self.capture_text {
            let text = self.captured_text.take().ok_or("Captured text owner is missing")?;
            if !text.recorded() || owner["real_replays"] != self.captured_text_replays {
                return Err("Captured text replay count differs from the native graph".into());
            }
            let [host_input, device_input, receive_indices, receive_scales, receive_requests] = text.binding()?;
            let output = self.captured_model_output.as_ref().ok_or("Missing captured model output slot")?;
            receipt["captured_model_output"] = json!({
                "shape": output.shape, "bf16_address": output.address(),
                "final_norm_and_copy_in_graph": true,
                "normalized_copy_bytes": output.bytes_len(),
                "head_and_sampler_outside_graph": true,
            });
            receipt["captured_text_engram"] = json!({
                "token_rows": self.width,
                "pinned_input_h2d_bytes": text.copied_input_bytes(),
                "pinned_input_h2d_enqueues": 2,
                "pinned_input_allocation_bytes": text.input_bytes(),
                "ngram_offset_bytes": text.window_offset(),
                "resident_fetch_capacity": layer0::ENGINE_MAX_TOKENS,
                "graph_receive_capacity": self.width,
                "binding": {
                    "host_input": host_input, "device_input": device_input,
                    "receive_indices": receive_indices, "receive_scales": receive_scales,
                    "receive_requests": receive_requests,
                },
                "protected_real_binding": !self.protected_captured_text.is_empty(),
                "captured_embedding": 1,
                "captured_hash": 1,
                "captured_fetch": 1,
                "wait_layers": et::LAYERS,
                "completed_replays": self.captured_text_replays,
            });
            drop(text);
        }
        if let Some(census) = &self.capture_memsets {
            receipt["capture_memset_census"] = census.clone();
        }
        if self.direct_moe_input_layers > 0 {
            receipt["direct_moe_inputs"] = json!({
                "completed_layers": self.direct_moe_input_layers,
                "staging_copies_skipped": 4 * self.direct_moe_input_layers,
                "token_rows": 1,
                "capacity": layer0::ENGINE_MAX_TOKENS,
            });
        }
        if layer0::resident_capture_constants_enabled() {
            let mut sites = BTreeMap::<&str, (usize, usize)>::new();
            for bind in &self.binds {
                let site = sites.entry(bind.site).or_default();
                site.0 += 1;
                site.1 += bind.len;
            }
            receipt["resident_capture_constants"] = json!({
                "enabled": true,
                "remaining_upload_sites": sites.into_iter().map(|(site, (calls, bytes))|
                    json!({ "site": site, "calls": calls, "bytes": bytes })).collect::<Vec<_>>(),
            });
        }
        #[cfg(feature = "cuda-mem")]
        if let Some(events) = &self.event_profile {
            receipt["replay_event_profile"] = events.receipt()?;
            receipt["graph_topology"] = topology.ok_or("Missing replay event graph topology")?;
        }
        if self.wait14_in_graph {
            receipt["engram_wait14_in_graph"] = json!({
                "layer": et::LAYERS[1],
                "captured_waits": 1,
                "replay_enqueues": self.wait14_replays,
            });
        }
        if let Some(stage) = &self.sampler_prestage {
            receipt["sampler_prestage"] = json!({
                "completed_replays": stage.replays,
                "host_wall": self.profile.is_some().then(|| json!({
                    "included_in": "graph_validation_and_enqueue",
                    "total_ns": stage.total.as_nanos(),
                    "max_ns": stage.max.as_nanos(),
                })),
            });
        }
        Ok(receipt)
    }
}

fn require_disjoint_uploads(
    uploads: &[(usize, usize, u64)],
    existing: &[crate::copystage::CaptureBind],
) -> Result<(), String> {
    if existing.is_empty() {
        return Ok(());
    }
    let checked_span = |dst: usize, len: usize| {
        if dst == 0 || len == 0 {
            return Err("Graph upload destination has an empty span");
        }
        Ok(dst..dst.checked_add(len).ok_or("Graph upload destination span overflow")?)
    };
    let protected = existing.iter().map(|bind| Ok((bind, checked_span(bind.dst, bind.len)?)))
        .collect::<Result<Vec<_>, &str>>()?;
    for &(dst, len, _) in uploads {
        let upload = checked_span(dst, len)?;
        if let Some((bind, _)) = protected.iter().find(|(_, span)| {
            upload.start < span.end && span.start < upload.end
        }) {
            return Err(format!("Placeholder and real graph upload destinations overlap at {}", bind.site));
        }
    }
    Ok(())
}

struct GraphComparison {
    eager: Box<NativeDecodeBatch>,
    evidence: Vec<Value>,
}

impl GraphComparison {
    fn expected(
        &mut self,
        geo: &Geo,
        topo: &Topology,
        weights: &mut Weights,
        requests: &[BatchDecodeRequest<'_>],
    ) -> Result<(Vec<u8>, Option<first_diff::Trace>), String> {
        // Compare against the actual eager body with its original scratch
        // allocation, using the exact same externally scheduled token history.
        crate::allocpool::in_graph_workspace(0, || {
            if self.evidence.is_empty() {
                first_diff::run(|| self.eager.step(geo, topo, weights, requests))
                    .map(|(bytes, trace)| (bytes, Some(trace)))
            } else {
                self.eager
                    .step(geo, topo, weights, requests)
                    .map(|bytes| (bytes, None))
            }
        })
    }

    fn record(
        &mut self,
        phase: &str,
        (expected, expected_trace): (Vec<u8>, Option<first_diff::Trace>),
        output: &DecodeBatchOutput,
        trace: Option<first_diff::Trace>,
    ) -> Result<(), String> {
        let DecodeBatchOutput::Logits(actual) = output else {
            return Err("Batched graph comparison requires vocabulary rows".into());
        };
        let first_differing_row = expected
            .chunks_exact(129_280 * 4)
            .zip(actual.chunks_exact(129_280 * 4))
            .position(|(left, right)| left != right);
        let warm = expected_trace
            .as_ref()
            .zip(trace.as_ref())
            .map(|(reference, graph)| reference.compare(graph))
            .transpose()?;
        self.evidence.push(json!({
            "phase": phase, "bytes_equal": expected == *actual,
            "first_differing_row": first_differing_row,
            "eager_sha256": crate::tapio::sha256_hex(&expected),
            "graph_sha256": crate::tapio::sha256_hex(actual),
            "warm_boundaries": warm.as_ref().map(|report| json!({
                "compared": report["compared"], "both_present": report["both_present"],
                "first_difference": report["first_difference"], "first_missing": report["first_missing"],
            })),
        }));
        Ok(())
    }
}

fn stage_engram(
    topo: &Topology,
    weights: &mut Weights,
    requests: &[BatchDecodeRequest<'_>],
    placeholder: bool,
    workers: Option<&mut model40::EngramCheckpointWorkers>,
) -> Result<BTreeMap<usize, (Buffer, Buffer)>, String> {
    let pages = if let Some(workers) = workers {
        et::LAYERS.into_iter().zip(workers.stage(weights, requests.len())?).collect()
    } else {
        topo.engram.iter().map(|&layer| {
            let rows = graph_engram_rows(layer, requests, placeholder)?;
            weights.set_layer(layer);
            let pair = model40::stage_engram_fetch(weights, layer, &rows, requests.len())?
                .ok_or("Missing reusable Engram receive pages")?;
            Ok((layer, pair))
        }).collect::<Result<BTreeMap<_, _>, String>>()?
    };
    let mut addresses = BTreeSet::new();
    for (&layer, (weight, scale)) in &pages {
        if !addresses.insert(weight.address()) || !addresses.insert(scale.address()) {
            return Err(format!("Batched graph Engram receive pages alias at layer {layer}"));
        }
    }
    Ok(pages)
}

fn graph_engram_rows(
    layer: usize,
    requests: &[BatchDecodeRequest<'_>],
    placeholder: bool,
) -> Result<Vec<i32>, String> {
    if placeholder {
        return placeholder_engram_rows(layer);
    }
    let mut rows = Vec::with_capacity(requests.len() * et::ENTRIES_PER_TOKEN);
    for request in requests {
        rows.extend(decode_engram_rows(layer, request.ids, request.ids.len() - 1)?);
    }
    Ok(rows)
}

fn placeholder_engram_addresses(
    topo: &Topology,
    weights: &mut Weights,
) -> Result<Vec<(usize, usize, usize)>, String> {
    let per_token = et::ENTRIES_PER_TOKEN * et::ROW_DIM;
    topo.engram
        .iter()
        .map(|&layer| {
            let pages = weights.engram_fetch_pages_mut(layer, 1, per_token, per_token / 32)?;
            Ok((layer, pages.weight.address(), pages.scale.address()))
        })
        .collect()
}

pub(super) fn take_engram_pages(
    pages: &mut BTreeMap<usize, (Buffer, Buffer)>,
    layer: usize,
    scratch: &mut Scratch,
) -> Result<(), String> {
    let (fetched, fetched_sf) = pages
        .remove(&layer)
        .ok_or("Missing staged graph Engram receive pages")?;
    scratch.insert("engram_fetched", fetched);
    scratch.insert("engram_fetched_sf", fetched_sf);
    Ok(())
}

fn require_disjoint_metadata(
    incoming: &[(usize, usize, usize)], existing: &[(usize, usize, usize)],
) -> Result<(), String> {
    for &(host, device, bytes) in incoming {
        if bytes == 0 || host == 0 || device == 0 {
            return Err("Original graph metadata has an empty source or destination".into());
        }
        for address in [host, device] {
            let end = address.checked_add(bytes).ok_or("Original graph metadata span overflow")?;
            for &(old_host, old_device, old_bytes) in existing {
                for old_address in [old_host, old_device] {
                    let old_end = old_address.checked_add(old_bytes).ok_or("Original graph metadata span overflow")?;
                    if address < old_end && old_address < end {
                        return Err("Real and placeholder metadata storage overlaps".into());
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_graph_metadata_checks_host_and_device_spans() {
        let real = [(0x1000, 0x3000, 32), (0x5000, 0x7000, 64)];
        assert!(require_disjoint_metadata(&[(0x1020, 0x3020, 16)], &real).is_ok());
        assert!(require_disjoint_metadata(&[(0x101f, 0x9000, 4)], &real).is_err());
        assert!(require_disjoint_metadata(&[(0x9000, 0x703f, 4)], &real).is_err());
        assert!(require_disjoint_metadata(&[(0x9000, usize::MAX, 4)], &real).is_err());
        assert!(require_disjoint_metadata(&[(0, 0x9000, 4)], &real).is_err());
    }

    #[test]
    fn placeholder_cannot_bind_a_real_graph_upload_page() {
        let real = crate::copystage::CaptureBind { dst: 1024, page: 0, len: 64, site: "gate bias" };
        assert!(require_disjoint_uploads(&[(1088, 32, 1)], &[real]).is_ok());
        assert!(require_disjoint_uploads(&[(1056, 32, 1)], &[real]).is_err());
        assert!(require_disjoint_uploads(&[(1024, 1, 1)], &[real]).is_err());
        assert!(require_disjoint_uploads(&[(usize::MAX, 2, 1)], &[real]).is_err());
        assert!(require_disjoint_uploads(&[(0, 32, 1)], &[real]).is_err());
        assert!(require_disjoint_uploads(&[(1088, 0, 1)], &[real]).is_err());
        let malformed = crate::copystage::CaptureBind { dst: usize::MAX, len: 2, ..real };
        assert!(require_disjoint_uploads(&[], &[malformed]).is_err());
    }

    #[test]
    fn launch_witness_sequences_are_shared_across_native_owners() {
        let real = GraphLaunchWitness::record(17, 1).unwrap();
        assert!(GraphLaunchWitness::record(0, 1).is_err());
        assert!(GraphLaunchWitness::record(18, 2).is_err());
        let placeholder = GraphLaunchWitness::record(18, 1).unwrap();
        let next = GraphLaunchWitness::record(17, 1).unwrap();
        assert_eq!((real.owner, placeholder.owner, next.owner), (17, 18, 17));
        assert_eq!(placeholder.sequence, real.sequence + 1);
        assert_eq!(next.sequence, placeholder.sequence + 1);
    }

    #[test]
    fn staged_engram_prefixes_move_into_scratch_without_reborrowing() {
        let weights = Buffer::host(&[1024], dtype::FP8_E4M3);
        let scales = Buffer::host(&[64], dtype::F32);
        let mut pages = BTreeMap::from([(
            1,
            (
                Buffer::prefix(&weights, &[2, 256]),
                Buffer::prefix(&scales, &[2, 16]),
            ),
        )]);
        let mut scratch = Scratch::new();
        take_engram_pages(&mut pages, 1, &mut scratch).unwrap();
        assert!(pages.is_empty());
        assert_eq!(scratch["engram_fetched"].address(), weights.address());
        assert_eq!(scratch["engram_fetched_sf"].address(), scales.address());
        assert_eq!(scratch["engram_fetched"].shape, [2, 256]);
        assert_eq!(scratch["engram_fetched_sf"].shape, [2, 16]);
        assert!(take_engram_pages(&mut pages, 1, &mut scratch).is_err());
    }
}
