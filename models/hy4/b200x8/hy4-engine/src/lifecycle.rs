//! The explicit engine lifecycle, the fail-fast refusal matrix and the one narrow
//! dual-track switch.
//!
//! # Why this module exists
//!
//! Before this module the legal order `Model::try_load` -> `Model::init_decode` ->
//! `Model::attach_request` -> `Model::forward_decode` was a convention enforced by guards
//! scattered through `forward.rs`, and an unsupported combination (speculative decoding,
//! `S > 1`, the device backend, FP8 KV on the device) had no owner at all: a caller could
//! ask for one and the engine would happily run the nearest supported path. E-R7 names the
//! danger: a fallback switch that swallows a real defect. So the lifecycle is a small state
//! machine here, every transition is checked by name, and every unsupported combination
//! returns an `Err` that says **what state the model is in** and **which step is missing**.
//!
//! # The state machine
//!
//! ```text
//!                  Model::try_load
//!                         |
//!                   WeightsLoaded
//!                         |  Model::init_decode  (refused a second time)
//!                         v
//!                    DecodeReady
//!                         |  Model::attach_request
//!                         v
//!                  RequestAttached
//!                         |  Model::detach_request (last request)
//!                         v
//!                    DecodeReady
//! ```
//!
//! `forward_decode` / `forward_layer` are legal only while a request is attached;
//! `attach_request` and `detach_request` are legal only after `init_decode`. A second
//! `init_decode` is refused instead of silently replacing the arena.
//!
//! # The refusal matrix
//!
//! Each entry below is a named error with a negative test:
//!
//! | trigger | entrance | named |
//! | -- | -- | -- |
//! | `forward_decode` before `init_decode` | [`Model::forward_decode`] | state + missing step |
//! | `attach_request` before `init_decode` | [`Model::attach_request`] | state + missing step |
//! | a second `init_decode` | [`Model::init_decode`] | state + `init_decode` |
//! | MTP tensors absent, speculation asked for | [`Model::request_speculative`] | MTP + layer |
//! | a draft depth outside `1..=MAX_DRAFT_STEPS` | [`Model::request_speculative`] | the bound |
//!
//! E5 landed the multi-step draft loop, so a valid speculative request is a **real path**
//! ([`Model::forward_speculative`]) rather than the old "E5 not implemented" refusal.
//! | `forward_prefill` with an empty batch / a row outside the arena | [`Model::forward_prefill`] | `S=0` / the sequence and row |
//! | the device decode backend | [`Model::select_decode_backend`] | device weight residency (E4 step exists) |
//! | FP8 KV on the device backend | [`Model::check_kv_dtype_on_backend`] | **accepted** (E4 landed the pair) |
//! | bf16 KV on the device backend | [`Model::check_kv_dtype_on_backend`] | no bf16 widening entry |
//! | context past the official 1M | `Model::kv_config` | 1 048 576 |
//! | the chat constructs the text subset refuses | [`Model::render_chat`] | the construct name |
//! | the legacy indexer track on the normal path | [`Model::forward_decode`] | evidence-only |
//!
//! # The dual-track switch
//!
//! The switch is [`LoadMode`], not a second forward path. `Strict` is the default and the
//! new (strict loader) behaviour; `AllowPartial` is the explicitly-requested legacy behaviour whose
//! documented reason is the download lane inventorying a checkpoint that is still arriving.
//! A partial `Model` is loadable but its decode entrances refuse to run, because a forward
//! over a checkpoint with a missing shard would read the wrong tensors and is exactly the
//! silent degradation the engine contract forbids.
//!
//! The other legacy artifact is the indexer score entry that never applied the indexer RoPE
//! (the fused `indexer_scores_device` call). The host decode step fixed the engine path to
//! always rotate, so that entry is *known wrong* for a numeric judgement. It is exposed only
//! through [`IndexerTrack`] and only consumed by [`Model::indexer_topk_for_evidence`], whose
//! result carries `equivalent_to_engine = false`; the normal decode entrances refuse to run
//! while the legacy track is selected. No switch in this module can make the normal path
//! silently take it.

use std::collections::BTreeSet;

use serde_json::Value;

use crate::kv::KvDtype;
use crate::mtp::SpeculativeConfig;
use crate::weights::TensorRole;
use crate::{Error, Result};

/// The official context length of GLM-5.3 (`max_position_embeddings` = 1 048 576).
///
/// The config carries the same number; this constant is the contract ceiling the
/// lifecycle refuses to exceed even when a caller injects a larger arena, so "1M" cannot be
/// lost behind a per-checkpoint number.
pub const MAX_CONTEXT_TOKENS: u32 = 1_048_576;

/// The state the engine is in, in the legal order.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum LifecycleState {
    /// Weights, config, index and load plan are present; no decode state yet.
    #[default]
    WeightsLoaded,
    /// `init_decode` succeeded; the arena exists but no request is attached.
    DecodeReady,
    /// At least one request is attached; the decode entrances are legal.
    RequestAttached,
}

impl LifecycleState {
    /// Stable name used in error text and in tests.
    pub fn name(self) -> &'static str {
        match self {
            LifecycleState::WeightsLoaded => "WeightsLoaded",
            LifecycleState::DecodeReady => "DecodeReady",
            LifecycleState::RequestAttached => "RequestAttached",
        }
    }
}

/// The dual-track switch: how an absent shard is treated at load time.
///
/// `Strict` is the default (the loader contract). `AllowPartial` is the legacy opt-in the
/// download lane uses; see the module docs for why it cannot silently trigger.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum LoadMode {
    /// New path (default): a shard the index references but disk does not carry is a
    /// named error.
    #[default]
    Strict,
    /// Legacy path (explicit opt-in): tolerate absent shards and produce a plan with
    /// `missing_shards` recorded. The resulting model is *incomplete* and its decode
    /// entrances refuse to run.
    AllowPartial,
}

/// Which decode backend a caller asks for.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum DecodeBackend {
    /// The host decode step. The default and the only complete forward path.
    #[default]
    Host,
    /// The device step ([`crate::device_step`]): one captured graph for the KV/indexer
    /// core, replayed with the visible length in the device parameter slot. The step
    /// exists; what is still missing is a **device forward entrance**, because the
    /// projection/MoE/lm_head chain needs device-resident weights.
    Device,
}

/// Which indexer scoring track a caller selects.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum IndexerTrack {
    /// New path (default): q and k are rotated by the indexer RoPE before scoring.
    #[default]
    RopeApplied,
    /// Legacy path: the older fused score entry that never rotated q/k. It is known wrong
    /// for a numeric judgement and is only reachable through
    /// [`Model::indexer_topk_for_evidence`], never through the decode entrances.
    LegacyFusedNoRope,
}

impl IndexerTrack {
    /// Stable name used in error text and in tests.
    pub fn name(self) -> &'static str {
        match self {
            IndexerTrack::RopeApplied => "RopeApplied",
            IndexerTrack::LegacyFusedNoRope => "LegacyFusedNoRope",
        }
    }
}

/// The result of an evidence-only indexer run, annotated with which track produced it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexerEvidence {
    pub track: IndexerTrack,
    pub indices: Vec<u32>,
    /// `false` for the legacy track: the set did not come from the engine path, so it must
    /// not be compared against a numeric reference as if it had.
    pub equivalent_to_engine: bool,
}

/// The lifecycle bookkeeping attached to one [`Model`](crate::Model).
#[derive(Debug, Default)]
pub(crate) struct Lifecycle {
    decode_ready: bool,
    attached: BTreeSet<u32>,
    backend: DecodeBackend,
    indexer_track: IndexerTrack,
    load_mode: LoadMode,
    /// The multi-step speculative configuration E5 accepted, if any. `None` until
    /// `request_speculative` succeeds.
    speculative: Option<SpeculativeConfig>,
}

impl Lifecycle {
    pub(crate) fn new(load_mode: LoadMode) -> Self {
        Self {
            load_mode,
            ..Default::default()
        }
    }

    pub(crate) fn state(&self) -> LifecycleState {
        if !self.decode_ready {
            LifecycleState::WeightsLoaded
        } else if self.attached.is_empty() {
            LifecycleState::DecodeReady
        } else {
            LifecycleState::RequestAttached
        }
    }

    pub(crate) fn backend(&self) -> DecodeBackend {
        self.backend
    }

    pub(crate) fn indexer_track(&self) -> IndexerTrack {
        self.indexer_track
    }

    pub(crate) fn load_mode(&self) -> LoadMode {
        self.load_mode
    }

    pub(crate) fn record_speculative(&mut self, cfg: SpeculativeConfig) {
        self.speculative = Some(cfg);
    }

    pub(crate) fn speculative_config(&self) -> Option<SpeculativeConfig> {
        self.speculative
    }

    /// Refuse a second `init_decode` rather than replacing the arena in place.
    pub(crate) fn check_init_decode(&self) -> Result<()> {
        if self.decode_ready {
            return Err(Error::new(format!(
                "lifecycle: init_decode is illegal in state {} (a decode state already exists); \
                 a second init_decode is refused instead of silently replacing the arena - \
                 detach every request and build a new Model::try_load for a new arena",
                self.state().name()
            )));
        }
        Ok(())
    }

    pub(crate) fn mark_decode_ready(&mut self) {
        self.decode_ready = true;
    }

    pub(crate) fn check_attach_request(&self) -> Result<()> {
        if !self.decode_ready {
            return Err(Error::new(format!(
                "lifecycle: attach_request requires state {}; this model is in state {}; \
                 missing step: Model::init_decode",
                LifecycleState::DecodeReady.name(),
                self.state().name()
            )));
        }
        Ok(())
    }

    pub(crate) fn mark_request_attached(&mut self, req: u32) {
        self.attached.insert(req);
    }

    pub(crate) fn check_detach_request(&self, req: u32) -> Result<()> {
        if !self.attached.contains(&req) {
            return Err(Error::new(format!(
                "lifecycle: detach_request: request {req} is not attached; this model is in \
                 state {}; missing step: Model::attach_request",
                self.state().name()
            )));
        }
        Ok(())
    }

    pub(crate) fn mark_request_detached(&mut self, req: u32) {
        self.attached.remove(&req);
    }

    /// The decode entrances' guard: legal state, an attached request, and the new indexer
    /// track. (A partial checkpoint cannot reach this point: `init_decode` refuses it, so the
    /// state stays `WeightsLoaded`.)
    pub(crate) fn check_forward(&self, req: u32) -> Result<()> {
        match self.state() {
            LifecycleState::WeightsLoaded => {
                return Err(Error::new(
                    "lifecycle: forward_decode requires state RequestAttached; this model is in \
                     state WeightsLoaded; missing steps: Model::init_decode, Model::attach_request",
                ));
            }
            LifecycleState::DecodeReady => {
                return Err(Error::new(format!(
                    "lifecycle: forward_decode: request {req} is not attached; this model is in \
                     state DecodeReady; missing step: Model::attach_request"
                )));
            }
            LifecycleState::RequestAttached => {}
        }
        if !self.attached.contains(&req) {
            return Err(Error::new(format!(
                "lifecycle: forward_decode: request {req} is not attached (attached: {:?}); \
                 missing step: Model::attach_request",
                self.attached
            )));
        }
        if self.indexer_track != IndexerTrack::RopeApplied {
            return Err(Error::new(format!(
                "lifecycle: forward_decode refuses to run while the indexer track is {}: that is \
                 the pre-E2 evidence path which never applied the indexer RoPE and is not \
                 equivalent to the engine path; select IndexerTrack::RopeApplied, or use \
                 Model::indexer_topk_for_evidence for evidence reproduction",
                self.indexer_track.name()
            )));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Model entrances
// ---------------------------------------------------------------------------

impl crate::Model {
    /// The state this model is in. Machine-checkable version of the legal order.
    pub fn lifecycle_state(&self) -> LifecycleState {
        self.lifecycle.state()
    }

    /// The load-time switch value this model was built with.
    pub fn load_mode(&self) -> LoadMode {
        self.lifecycle.load_mode()
    }

    /// Whether every shard the index references is on disk.
    pub fn is_complete(&self) -> bool {
        self.plan.is_complete()
    }

    /// The shards the index references that are not on disk (empty for a strict load).
    pub fn missing_shards(&self) -> &[String] {
        &self.plan.missing_shards
    }

    /// The decode backend currently selected.
    pub fn decode_backend(&self) -> DecodeBackend {
        self.lifecycle.backend()
    }

    /// The indexer track currently selected.
    pub fn indexer_track(&self) -> IndexerTrack {
        self.lifecycle.indexer_track()
    }

    /// Select the decode backend. The host backend is the only complete forward path.
    ///
    /// The **device step** has landed ([`crate::device_step::EngineDeviceStep`]): a captured
    /// KV/indexer graph with the parameters in the device slot, and the FP8 NoPE
    /// producer/consumer pair. What still has no owner is a device **forward entrance**:
    /// the projection/MoE/lm_head chain needs device-resident weights, and the loader
    /// streams per-layer FP8 bytes to host (the whole model is 703.7 GiB against one 180 GB
    /// card). So selecting `Device` here is refused with *that* reason, not with a
    /// "the kernels do not exist" claim that the device primitives and the device step retired.
    pub fn select_decode_backend(&mut self, backend: DecodeBackend) -> Result<()> {
        match backend {
            DecodeBackend::Host => {
                self.lifecycle.backend = DecodeBackend::Host;
                Ok(())
            }
            DecodeBackend::Device => Err(Error::new(
                "lifecycle: the device decode backend is refused as a full forward: the E4 \
                 device step (crate::device_step::EngineDeviceStep) is implemented for the \
                 KV/indexer core, but the projection/MoE/lm_head chain needs device-resident \
                 weights and this tree has no device weight plan (the loader streams per-layer FP8 \
                 bytes to host; the model is 703.7 GiB against one 180 GB card), so there is \
                 no device forward entrance to select; the host backend is the only complete \
                 forward path",
            )),
        }
    }

    /// The dual-track switch itself: selecting the legacy indexer track does **not** enable a
    /// legacy decode path. It only steers [`Model::indexer_topk_for_evidence`]; the normal
    /// decode entrances refuse to run while it is selected.
    pub fn select_indexer_track(&mut self, track: IndexerTrack) {
        self.lifecycle.indexer_track = track;
    }

    /// FP8 KV needs a producer and a consumer for the packed NoPE block scales. The host
    /// path has them and the device path now has them too (`act_quant_dynamic`
    /// on write, `dequant_block_f32` on read, both through the device step), so the FP8
    /// pair is **accepted on both backends**. What remains refused is a *complete* device
    /// forward, for the weight-residency reason named by [`Model::select_decode_backend`].
    pub fn check_kv_dtype_on_backend(
        &self,
        dtype: KvDtype,
        backend: DecodeBackend,
    ) -> Result<()> {
        match (backend, dtype) {
            (DecodeBackend::Host, _) => Ok(()),
            // The device step closed the gap: the device NoPE producer/consumer pair exists
            // (`device_step` + `dequant::dequant_block_f32`), so the row can be written and
            // read on device without a bf16 detour.
            (DecodeBackend::Device, KvDtype::Fp8E4M3) => Ok(()),
            (DecodeBackend::Device, KvDtype::Bf16) => Err(Error::new(
                "lifecycle: a bf16 KV arena on the device backend is refused: E4 landed the \
                 FP8 NoPE producer/consumer pair, but bf16 k_pass widening to f32 has no device \
                 entry in this tree (the bf16 KV read side is producer-only), and no device \
                 forward entrance exists for the weight-residency reason in \
                 Model::select_decode_backend",
            )),
        }
    }

    /// Whether the load plan carries any MTP tensor (the four artifacts or any tensor of the
    /// head layer). Derived from the plan, never assumed.
    pub fn has_mtp_tensors(&self) -> bool {
        let head = self.mtp_head_layer();
        self.plan.entries.iter().any(|e| {
            matches!(e.role, TensorRole::Bf16MtpArtifact { .. }) || e.role.layer() == Some(head)
        })
    }

    /// Ask for MTP speculative decoding and record the multi-step configuration (E5).
    ///
    /// The old "E5 not implemented" refusal is **retired**: [`Model::forward_speculative`] is
    /// the real multi-step path. What remains refused by name is a depth outside
    /// `1..=MAX_DRAFT_STEPS` (0 is not a synonym for the plain path) and a checkpoint whose
    /// plan carries no MTP tensor.
    pub fn request_speculative(&mut self, draft_steps: u32) -> Result<SpeculativeConfig> {
        let cfg = SpeculativeConfig::chain(draft_steps);
        self.request_speculative_with(cfg)?;
        Ok(cfg)
    }

    /// The same request with an explicit [`SpeculativeConfig`], so the balanced `1-1-2`
    /// profile and an unsupported eagle-topk can be asked for by name.
    pub fn request_speculative_with(&mut self, cfg: SpeculativeConfig) -> Result<()> {
        // The chain contract is checked before the head, so `draft_steps` 0 and the ceiling
        // are named the same way on every checkpoint.
        cfg.validate()?;
        if !self.has_mtp_tensors() {
            let head = self.mtp_head_layer();
            return Err(Error::new(format!(
                "lifecycle: speculative decoding (draft_steps={}) was requested but the MTP \
                 tensors are absent: the load plan has no model.layers.{head}.* tensor and no \
                 MTP artifact; refusing rather than drafting through the trunk",
                cfg.draft_steps
            )));
        }
        self.lifecycle.record_speculative(cfg);
        Ok(())
    }

    /// The speculative configuration this model accepted, if `request_speculative` was
    /// called successfully.
    pub fn speculative_config(&self) -> Option<SpeculativeConfig> {
        self.lifecycle.speculative_config()
    }

    // The batch/prefill entrance is `Model::forward_prefill` (implemented in
    // `forward.rs`). It walks the same per-request lifecycle checks as the decode step; the
    // previous `S > 1` refusal named the missing batch path and was retired when it landed.

    /// The lifecycle-level chat entrance. Every construct the chat text subset refuses (a
    /// non-empty `tools` list, the `tool`/`observation` roles, `tool_calls`, multi-part
    /// content) surfaces here as one named error, never a mis-render.
    pub fn render_chat(&self, request: &Value) -> Result<String> {
        crate::chat::render_request(request)
    }

    /// Run the indexer's `full`-layer top-k through the selected track, annotated so a caller
    /// cannot mistake the legacy set for the engine's.
    ///
    /// The new track ([`IndexerTrack::RopeApplied`]) has exactly one code path: the engine
    /// entrance with the rotation applied. There is no branch here that retries the legacy
    /// entry when the new one fails, which is what makes a silent fallback structurally
    /// impossible.
    pub fn indexer_topk_for_evidence(
        &mut self,
        layer: u16,
        req: u32,
        pos: u32,
        h1: &[f32],
        q_resid: &[f32],
    ) -> Result<IndexerEvidence> {
        let track = self.lifecycle.indexer_track();
        match track {
            IndexerTrack::RopeApplied => {
                let indices = self.indexer_topk(layer, req, pos, h1, q_resid, true)?;
                Ok(IndexerEvidence {
                    track,
                    indices,
                    equivalent_to_engine: true,
                })
            }
            IndexerTrack::LegacyFusedNoRope => {
                let indices = self.indexer_topk(layer, req, pos, h1, q_resid, false)?;
                Ok(IndexerEvidence {
                    track,
                    indices,
                    equivalent_to_engine: false,
                })
            }
        }
    }
}
