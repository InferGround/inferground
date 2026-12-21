//! MTP speculation (layer 78): the tensor contract, the `index_share` state machine and
//! a greedy-equivalence harness.
//!
//! Facts this module is built on (all measured):
//!
//! * layer 78 is an **independent head**: the base model ignores `model.layers.78.*`
//!   (`tf:648`), so it never enters the trunk schedule;
//! * its contract is one full DSA+MoE decoder layer plus four specific tensors --
//!   `hnorm`, `enorm`, `eh_proj`, `shared_head.norm` -- with **`shared_head.head` absent**,
//!   i.e. the output head is the trunk `lm_head`;
//! * `index_share_for_mtp_iteration = true` means **draft step 0 computes** the DSA top-k and
//!   **steps 1..N-1 reuse it**, and it is only effective at `--speculative-eagle-topk 1`.
//!
//! What can be judged here without weights is the **mechanism**: the tensor plan, the sharing rule
//! (with a fail-fast when the set is missing), and the property that a correct verify makes
//! speculative greedy decoding produce exactly the non-speculative token sequence. The last
//! point is what [`decode_greedy`] exercises; acceptance *rates* are a chaotic-domain
//! observation and are deliberately not part of any judgement.

use crate::Error;

/// Layer index of the MTP head.
pub const MTP_LAYER: u16 = 78;

/// The **single** `rms_norm_eps` constant of the layer-78 forward.
///
/// The official `config.json` carries `rms_norm_eps = 1e-05`; all three of the head's
/// norms (`hnorm`, `enorm`, `shared_head.norm`) read this one value, and a config that
/// omits the key is a named refusal ([`crate::config::Mimo26fConfig::rms_norm_eps_required`])
/// rather than a silent default here.
pub const MTP78_EPS: f32 = 1e-5;

/// The number of **non-routed** layer-78 tensors.
///
/// The official 141-shard index measures `model.layers.78.*` as 1569 names:
/// 33 non-routed + 1536 routed-expert names. The 33 = 4 MTP artifacts + 2 norms +
/// 13 attention + 7 indexer + 2 router + 6 shared experts. This is the **single
/// constant** the plan, the chain and the gates all read; the local
/// `_scratch/mimo26f/w2-fixtures/model.safetensors.index.json` is the authority.
pub const MTP78_NON_ROUTED_TENSORS: usize = 33;

/// The number of routed-expert layer-78 names: 256 experts x 3
/// leaves x {weight, weight_scale_inv} = 1536.
pub const MTP78_ROUTED_EXPERT_TENSORS: usize = 1536;

/// The whole layer-78 surface: 33 non-routed + 1536 routed = the 1569 names the
/// official index carries.
pub const MTP78_TOTAL_TENSORS: usize = MTP78_NON_ROUTED_TENSORS + MTP78_ROUTED_EXPERT_TENSORS;

/// The number of routed experts the checkpoint carries (`n_routed_experts = 256`).
pub const MTP78_N_ROUTED_EXPERTS: u32 = 256;

/// The `weight_scale_inv` suffix of the block-FP8 family (re-exported by name so the
/// layer-78 inventory and the loader spell it once).
pub const MTP78_SCALE_SUFFIX: &str = ".weight_scale_inv";

/// The MTP configuration, taken from the checkpoint's `config.json`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MtpConfig {
    pub layer: u16,
    /// `index_share_for_mtp_iteration`.
    pub share_index: bool,
    /// `--speculative-eagle-topk`; only `1` is implemented.
    pub eagle_topk: u32,
}

impl MtpConfig {
    /// The checkpoint's configuration (`num_nextn_predict_layers = 1`).
    pub const fn model() -> Self {
        Self {
            layer: MTP_LAYER,
            share_index: true,
            eagle_topk: 1,
        }
    }

    /// Every rejection is loud, and each has a negative case in the tests.
    pub fn validate(&self) -> Result<(), Error> {
        if self.layer != MTP_LAYER {
            return Err(Error::new(format!(
                "mtp: the head is layer {MTP_LAYER}, got {}",
                self.layer
            )));
        }
        if self.eagle_topk != 1 {
            return Err(Error::new(format!(
                "mtp: only eagle-topk 1 is implemented (index_share is effective only there), got {}",
                self.eagle_topk
            )));
        }
        Ok(())
    }
}

/// Storage dtype of one MTP tensor, as measured in the shard headers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MtpDtype {
    /// `F8_E4M3` weight (always accompanied by a `weight_scale_inv`).
    Fp8E4M3,
    /// The f32 block scales (`weight_scale_inv`) and the router bias.
    F32,
    Bf16,
}

/// One tensor the loader must find for the MTP head.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MtpTensor {
    pub name: String,
    pub dtype: MtpDtype,
    pub shape: Vec<u32>,
}

impl MtpTensor {
    fn new(name: &str, dtype: MtpDtype, shape: &[u32]) -> Self {
        Self {
            name: name.to_string(),
            dtype,
            shape: shape.to_vec(),
        }
    }

    /// True when this tensor is one of the four MTP-specific ones.
    pub fn is_specific(&self) -> bool {
        ["hnorm", "enorm", "eh_proj", "shared_head.norm"]
            .iter()
            .any(|suffix| self.name == format!("model.layers.{MTP_LAYER}.{suffix}.weight"))
    }
}

/// The MTP tensor plan: the measured shapes from the checkpoint headers. The expert
/// tensors are the same 256-entry family as the trunk, so the plan states the pattern once
/// instead of listing 256 x 3 tensors.
pub fn mtp_plan(cfg: &MtpConfig) -> Result<Vec<MtpTensor>, Error> {
    cfg.validate()?;
    use MtpDtype::*;
    let p = |n: &str| format!("model.layers.{}.{n}", cfg.layer);
    let mut plan = vec![
        // the four MTP-specific tensors
        MtpTensor::new(&p("hnorm.weight"), Bf16, &[6144]),
        MtpTensor::new(&p("enorm.weight"), Bf16, &[6144]),
        MtpTensor::new(&p("eh_proj.weight"), Bf16, &[6144, 12288]),
        MtpTensor::new(&p("shared_head.norm.weight"), Bf16, &[6144]),
        // the decoder layer's norms
        MtpTensor::new(&p("input_layernorm.weight"), Bf16, &[6144]),
        MtpTensor::new(&p("post_attention_layernorm.weight"), Bf16, &[6144]),
        // attention
        MtpTensor::new(&p("self_attn.q_a_proj.weight"), Fp8E4M3, &[2048, 6144]),
        MtpTensor::new(&p("self_attn.q_a_proj.weight_scale_inv"), F32, &[16, 48]),
        MtpTensor::new(&p("self_attn.q_a_layernorm.weight"), Bf16, &[2048]),
        MtpTensor::new(&p("self_attn.q_b_proj.weight"), Fp8E4M3, &[16384, 2048]),
        MtpTensor::new(&p("self_attn.q_b_proj.weight_scale_inv"), F32, &[128, 16]),
        MtpTensor::new(&p("self_attn.kv_a_proj_with_mqa.weight"), Fp8E4M3, &[576, 6144]),
        MtpTensor::new(&p("self_attn.kv_a_proj_with_mqa.weight_scale_inv"), F32, &[5, 48]),
        MtpTensor::new(&p("self_attn.kv_a_layernorm.weight"), Bf16, &[512]),
        MtpTensor::new(&p("self_attn.kv_b_proj.weight"), Fp8E4M3, &[28672, 512]),
        MtpTensor::new(&p("self_attn.kv_b_proj.weight_scale_inv"), F32, &[224, 4]),
        MtpTensor::new(&p("self_attn.o_proj.weight"), Fp8E4M3, &[6144, 16384]),
        MtpTensor::new(&p("self_attn.o_proj.weight_scale_inv"), F32, &[48, 128]),
        // the DSA indexer (layer 78 owns one, even though it is not in indexer_types)
        MtpTensor::new(&p("self_attn.indexer.wk.weight"), Fp8E4M3, &[128, 6144]),
        MtpTensor::new(&p("self_attn.indexer.wk.weight_scale_inv"), F32, &[1, 48]),
        MtpTensor::new(&p("self_attn.indexer.wq_b.weight"), Fp8E4M3, &[4096, 2048]),
        MtpTensor::new(&p("self_attn.indexer.wq_b.weight_scale_inv"), F32, &[32, 16]),
        MtpTensor::new(&p("self_attn.indexer.weights_proj.weight"), Bf16, &[32, 6144]),
        MtpTensor::new(&p("self_attn.indexer.k_norm.weight"), Bf16, &[128]),
        MtpTensor::new(&p("self_attn.indexer.k_norm.bias"), Bf16, &[128]),
        // the router (its bias is the one genuinely f32 tensor in the layer)
        MtpTensor::new(&p("mlp.gate.weight"), Bf16, &[256, 6144]),
        MtpTensor::new(&p("mlp.gate.e_score_correction_bias"), F32, &[256]),
        // the shared-expert family (`n_shared_experts = 1`): the six names the
        // first version of this plan missed. `glm4_moe.py` builds the block's MLP as a
        // MoE **including** the shared experts, so the layer-78 MoE consumes them and
        // the checkpoint measures them with the routed experts' geometry.
        MtpTensor::new(&p("mlp.shared_experts.gate_proj.weight"), Fp8E4M3, &[2048, 6144]),
        MtpTensor::new(&p("mlp.shared_experts.gate_proj.weight_scale_inv"), F32, &[16, 48]),
        MtpTensor::new(&p("mlp.shared_experts.up_proj.weight"), Fp8E4M3, &[2048, 6144]),
        MtpTensor::new(&p("mlp.shared_experts.up_proj.weight_scale_inv"), F32, &[16, 48]),
        MtpTensor::new(&p("mlp.shared_experts.down_proj.weight"), Fp8E4M3, &[6144, 2048]),
        MtpTensor::new(&p("mlp.shared_experts.down_proj.weight_scale_inv"), F32, &[48, 16]),
    ];
    plan.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(plan)
}

/// The per-expert MTP tensor names of **both** families: `weight` and
/// `weight_scale_inv`.
///
/// [`mtp_expert_names`] gives the 768 weight names (kept for the loader that pairs each
/// weight with its sibling); this function gives the full 1536-name routed-expert
/// family, which is the set [`crate::mtp_device::DraftChainPlan::role_inventory`]
/// declares. The two families are stated once here so the inventory is parsed from the
/// same pattern the loader walks.
pub fn mtp_expert_family_names(cfg: &MtpConfig) -> Result<Vec<String>, Error> {
    cfg.validate()?;
    let mut out = Vec::with_capacity(MTP78_ROUTED_EXPERT_TENSORS);
    for e in 0..MTP78_N_ROUTED_EXPERTS {
        for leaf in ["gate_proj", "up_proj", "down_proj"] {
            let base = format!(
                "model.layers.{}.mlp.experts.{e}.{leaf}.weight",
                cfg.layer
            );
            out.push(base.clone());
            out.push(format!("{base}_scale_inv"));
        }
    }
    Ok(out)
}

/// The per-expert MTP tensor names, spelled out so a loader can iterate them without
/// duplicating the pattern (the trunk's weight registry owns the shapes).
///
/// This is the **weight** family (768 names). The full routed-expert family adds each
/// weight's `weight_scale_inv` sibling and is [`mtp_expert_family_names`] (1536 names);
/// both are stated here so "two families" is a code fact, not a note.
pub fn mtp_expert_names(cfg: &MtpConfig) -> Result<Vec<String>, Error> {
    cfg.validate()?;
    let mut out = Vec::with_capacity(256 * 3);
    for e in 0..256u32 {
        for leaf in ["gate_proj", "up_proj", "down_proj"] {
            out.push(format!(
                "model.layers.{}.mlp.experts.{e}.{leaf}.weight",
                cfg.layer
            ));
        }
    }
    Ok(out)
}

/// How a draft step obtained its index set -- the observable that makes `index_share`
/// judgeable instead of a comment.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IndexShare {
    /// Draft step 0: the head computed its own top-k.
    Computed { step: u32 },
    /// Draft steps 1..N-1: the set came from the previous step, unchanged.
    Reused { from_step: u32 },
    /// `share_index` is off: every step computes its own set.
    Independent { step: u32 },
}

/// The MTP draft/verify state machine (host twin).
///
/// It owns no weights: a real draft step needs the head's projections, which arrive with
/// the weights (Phase 4). What it owns is the *rule*: which step computes the index set and
/// which steps reuse it, and what a verify must do when the draft is wrong.
#[derive(Clone, Debug)]
pub struct MtpState {
    cfg: MtpConfig,
    step: u32,
    /// The set produced or first reused by this draft sequence.
    live_index: Option<Vec<u32>>,
    /// The step that produced `live_index` (None until step 0 runs).
    producer_step: Option<u32>,
    accepted: u32,
    replayed: u32,
}

/// What a draft step did, for reporting and for the lane's discrimination check.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DraftStep {
    pub share: IndexShare,
    pub index_len: usize,
}

impl MtpState {
    pub fn new(cfg: MtpConfig) -> Result<Self, Error> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            step: 0,
            live_index: None,
            producer_step: None,
            accepted: 0,
            replayed: 0,
        })
    }

    /// Start a new draft sequence (a new forward): the index set is forgotten, so the next
    /// step 0 must compute one.
    pub fn begin_sequence(&mut self) {
        self.step = 0;
        self.live_index = None;
        self.producer_step = None;
    }

    /// One draft step. With `share_index` on, step 0 supplies the computed set (the caller
    /// passes what its indexer produced) and steps 1+ must reuse it -- passing a fresh set
    /// then is refused, because "recomputing anyway" is exactly the semantic index sharing forbids.
    pub fn draft_step(&mut self, computed_index: Option<&[u32]>) -> Result<DraftStep, Error> {
        if self.cfg.share_index {
            if self.step == 0 {
                let idx = computed_index.ok_or_else(|| {
                    Error::new("mtp: draft step 0 must supply the index set it computed")
                })?;
                if idx.is_empty() {
                    return Err(Error::new("mtp: the index set must not be empty"));
                }
                self.live_index = Some(idx.to_vec());
                self.producer_step = Some(0);
                self.step += 1;
                return Ok(DraftStep {
                    share: IndexShare::Computed { step: 0 },
                    index_len: idx.len(),
                });
            }
            let producer = self.producer_step.ok_or_else(|| {
                Error::new("mtp: draft step N>0 has no index set in this sequence")
            })?;
            if computed_index.is_some() {
                return Err(Error::new(
                    "mtp: index_share forbids recomputing the set on steps after step 0",
                ));
            }
            let live = self
                .live_index
                .as_ref()
                .ok_or_else(|| Error::new("mtp: no live index set"))?;
            let out = DraftStep {
                share: IndexShare::Reused { from_step: producer },
                index_len: live.len(),
            };
            self.step += 1;
            Ok(out)
        } else {
            let idx = computed_index
                .ok_or_else(|| Error::new("mtp: share_index off requires a computed set"))?;
            if idx.is_empty() {
                return Err(Error::new("mtp: the index set must not be empty"));
            }
            let step = self.step;
            self.live_index = Some(idx.to_vec());
            self.step += 1;
            Ok(DraftStep {
                share: IndexShare::Independent { step },
                index_len: idx.len(),
            })
        }
    }

    /// Verify a draft token against the target's greedy choice.
    pub fn verify(&mut self, draft: u32, target_greedy: u32) -> VerifyOutcome {
        if draft == target_greedy {
            self.accepted += 1;
            VerifyOutcome {
                accepted: true,
                token: draft,
                replayed: false,
            }
        } else {
            self.replayed += 1;
            VerifyOutcome {
                accepted: false,
                token: target_greedy,
                replayed: true,
            }
        }
    }

    /// The live index set, if any.
    pub fn live_index(&self) -> Option<&[u32]> {
        self.live_index.as_deref()
    }

    /// `(accepted, replayed)` -- an observation for the report, never a gate.
    pub fn acceptance(&self) -> (u32, u32) {
        (self.accepted, self.replayed)
    }
}

/// Result of a verify: the token the sequence must take next, and whether the draft was
/// replayed by the target.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct VerifyOutcome {
    pub accepted: bool,
    pub token: u32,
    pub replayed: bool,
}

/// A deterministic stand-in for one decode step: what the target would emit greedily, and
/// what the MTP head would draft. Used by [`decode_greedy`] and by the tests; Phase 4
/// replaces it with the real step.
pub trait StepModel {
    fn target_greedy(&self, tokens: &[u32], position: usize) -> u32;
    fn draft(&self, tokens: &[u32], position: usize) -> u32;
}

/// How a verify behaves. `AcceptAlways` exists so the greedy-equivalence gate can be shown
/// to *go red*: a verify that takes the draft unconditionally must diverge from the
/// non-speculative path.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VerifyPolicy {
    Correct,
    /// The negative injection: accept the draft no matter what the target said.
    AcceptAlways,
}

/// Greedy decoding, speculative or not. With [`VerifyPolicy::Correct`] the two modes are
/// **token for token identical** (temperature 0 does not change the output); with
/// `AcceptAlways` they diverge as soon as the draft is wrong.
pub fn decode_greedy<M: StepModel>(
    model: &M,
    prompt: &[u32],
    steps: u32,
    speculative: bool,
    policy: VerifyPolicy,
) -> Vec<u32> {
    let mut tokens = prompt.to_vec();
    for _ in 0..steps {
        let position = tokens.len();
        let target = model.target_greedy(&tokens, position);
        let next = if speculative {
            let draft = model.draft(&tokens, position);
            match policy {
                VerifyPolicy::Correct => {
                    if draft == target {
                        draft
                    } else {
                        target
                    }
                }
                VerifyPolicy::AcceptAlways => draft,
            }
        } else {
            target
        };
        tokens.push(next);
    }
    tokens
}

// ---------------------------------------------------------------------------
// The multi-step draft loop wired into the engine
// ---------------------------------------------------------------------------
//
// The head contract above built the state machine for steps `0..N-1` but exercised it with
// `N = 1`. This section is the parameter/loop extension: the draft depth becomes a
// validated configuration, one iteration runs exactly `N` draft steps with step 0 computing
// the index set and steps 1+ reusing it, and the verify is the real host target.
// The two upstream workpoints this aligns to are the vLLM recipe
// (`--speculative-config.num_speculative_tokens 5`) and the SGLang cookbook
// (`--speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6`;
// the balanced profile is recorded there as `1-1-2`). Acceptance length stays a
// chaotic-domain **observation**: recorded, never a gate.

/// Upstream default draft depth: vLLM `--speculative-config.num_speculative_tokens 5` and
/// SGLang `--speculative-num-steps 5`.
pub const UPSTREAM_DRAFT_STEPS: u32 = 5;
/// Upstream default verify width: SGLang `--speculative-num-draft-tokens 6`, i.e. one root
/// token plus one token per draft step (same citation).
pub const UPSTREAM_DRAFT_TOKENS: u32 = 6;
/// The balanced workpoint label from the same cookbook entry (the low-latency one is 5/6;
/// the balanced one is recorded as `1-1-2`). This engine stores it as the chain
/// interpretation (3 steps, 4 tokens); the upstream tree topology is not modelled and is
/// deliberately out of scope.
pub const BALANCED_DRAFT_PROFILE: &str = "1-1-2";
/// The deepest draft chain this engine accepts. The upstream workpoint (5) sits well inside
/// it; the ceiling bounds one iteration's verify window and the head's chained scratch, and a
/// caller that asks for more is refused by name rather than truncated.
pub const MAX_DRAFT_STEPS: u32 = 16;

/// The multi-step configuration: the MTP head contract plus the draft depth and the verify
/// width.
///
/// `draft_tokens == draft_steps + 1` is the chain contract: every draft step proposes one
/// token and the target contributes the last (bonus) token, which is exactly the upstream
/// 5-step / 6-token shape. The upstream balanced `1-1-2` allocation sums to the same
/// `steps + 1` shape.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SpeculativeConfig {
    /// The MTP head contract (layer 78, `index_share_for_mtp_iteration`, eagle-topk).
    pub head: MtpConfig,
    /// Draft steps per iteration (`N`).
    pub draft_steps: u32,
    /// Verify width; always `draft_steps + 1`.
    pub draft_tokens: u32,
}

impl SpeculativeConfig {
    /// The upstream default workpoint: 5 steps / 6 draft tokens / eagle-topk 1 / index
    /// sharing on.
    pub const fn upstream_default() -> Self {
        Self {
            head: MtpConfig::model(),
            draft_steps: UPSTREAM_DRAFT_STEPS,
            draft_tokens: UPSTREAM_DRAFT_TOKENS,
        }
    }

    /// The upstream balanced profile recorded as `1-1-2`, carried as its chain equivalent
    /// (3 steps, 4 tokens).
    pub const fn balanced_profile() -> Self {
        Self {
            head: MtpConfig::model(),
            draft_steps: 3,
            draft_tokens: 4,
        }
    }

    /// The chain configuration at one depth, with the checkpoint's head contract.
    pub const fn chain(draft_steps: u32) -> Self {
        Self {
            head: MtpConfig::model(),
            draft_steps,
            draft_tokens: draft_steps + 1,
        }
    }

    /// Every rejection is loud and has a negative case in `tests/e5_mtp.rs`.
    pub fn validate(&self) -> Result<(), Error> {
        self.head.validate()?;
        if self.draft_steps == 0 {
            return Err(Error::new(
                "mtp: draft_steps must be >= 1 (0 is not the plain path; call \
                 Model::forward_decode instead)",
            ));
        }
        if self.draft_steps > MAX_DRAFT_STEPS {
            return Err(Error::new(format!(
                "mtp: draft_steps {} exceeds the {MAX_DRAFT_STEPS}-step ceiling this head's \
                 chained draft step supports",
                self.draft_steps
            )));
        }
        let want = self.draft_steps + 1;
        if self.draft_tokens != want {
            return Err(Error::new(format!(
                "mtp: draft_tokens {} must be draft_steps + 1 = {want} (one token per draft \
                 step plus the target's bonus token)",
                self.draft_tokens
            )));
        }
        Ok(())
    }

    /// `index_share_for_mtp_iteration` is effective only at eagle-topk 1 (the SGLang
    /// cookbook note); the head validation refuses any other top-k, and this states the
    /// condition where the flag is read.
    pub fn index_sharing_effective(&self) -> bool {
        self.head.share_index && self.head.eagle_topk == 1
    }
}

/// Where one draft iteration's tokens come from.
///
/// The engine loop is deliberately agnostic: the real MTP head's layer-78 projections are a
/// device-resident-weight problem (E4's `STEP_GAPS`), so the host path proves the verify's
/// token identity with any source and the head stays a node-only leg. A source that returns
/// the target's own greedy token drafts correctly; a source that returns a wrong token
/// exercises the replay.
pub trait DraftSource {
    /// The index set step 0 of this iteration computed from the head's own indexer. An empty
    /// set is refused by the state machine.
    fn index_set(&mut self) -> Result<Vec<u32>, Error>;
    /// The token proposed for draft `step` (0-based) at logical position `pos`.
    fn propose(&mut self, step: u32, pos: u32) -> Result<u32, Error>;
}

/// The multi-step draft loop (host twin, engine level).
///
/// One iteration runs exactly `draft_steps` steps: step 0 supplies the index set it computed
/// and steps 1..N-1 reuse it when `share_index` is on; with sharing off every step supplies
/// its own. The loop is the only writer of the sequence, so a step that would reuse the
/// previous iteration's set -- no `begin_iteration`, or a second `draft_iteration` inside one
/// iteration -- is refused instead of silently reusing a stale set.
#[derive(Clone, Debug)]
pub struct SpecLoop {
    cfg: SpeculativeConfig,
    state: MtpState,
    open: bool,
    drafted: bool,
    iterations: u32,
}

impl SpecLoop {
    pub fn new(cfg: SpeculativeConfig) -> Result<Self, Error> {
        cfg.validate()?;
        Ok(Self {
            state: MtpState::new(cfg.head)?,
            cfg,
            open: false,
            drafted: false,
            iterations: 0,
        })
    }

    pub fn config(&self) -> &SpeculativeConfig {
        &self.cfg
    }

    /// Begin one draft iteration, forgetting the previous set. Refused while an earlier
    /// iteration is still open.
    pub fn begin_iteration(&mut self) -> Result<(), Error> {
        if self.open {
            return Err(Error::new(
                "mtp: begin_iteration while the previous iteration is still open; call \
                 close_iteration first (a second sequence would reuse the live index set)",
            ));
        }
        self.state.begin_sequence();
        self.open = true;
        self.drafted = false;
        self.iterations += 1;
        Ok(())
    }

    /// Run the iteration's draft steps. `index_sets[i]` is what step `i` supplies: with
    /// sharing on, only step 0 may be `Some`; with sharing off every step must be `Some`.
    pub fn draft_iteration(
        &mut self,
        index_sets: &[Option<&[u32]>],
    ) -> Result<Vec<DraftStep>, Error> {
        if !self.open {
            return Err(Error::new(
                "mtp: draft_iteration without begin_iteration: the previous iteration's index \
                 set is stale and must not be reused across the iteration boundary",
            ));
        }
        if self.drafted {
            return Err(Error::new(
                "mtp: this iteration already ran its draft steps; call close_iteration and \
                 then begin_iteration for the next iteration",
            ));
        }
        if index_sets.len() != self.cfg.draft_steps as usize {
            return Err(Error::new(format!(
                "mtp: draft_iteration got {} index-set entries but draft_steps is {}",
                index_sets.len(),
                self.cfg.draft_steps
            )));
        }
        let mut out = Vec::with_capacity(index_sets.len());
        for set in index_sets {
            out.push(self.state.draft_step(*set)?);
        }
        self.drafted = true;
        Ok(out)
    }

    /// Close the iteration after its verify. The next iteration must call
    /// [`SpecLoop::begin_iteration`], which forgets the index set.
    pub fn close_iteration(&mut self) -> Result<(), Error> {
        if !self.open || !self.drafted {
            return Err(Error::new(
                "mtp: close_iteration without a completed draft iteration",
            ));
        }
        self.open = false;
        Ok(())
    }

    pub fn verify(&mut self, draft: u32, target_greedy: u32) -> VerifyOutcome {
        self.state.verify(draft, target_greedy)
    }

    /// `(accepted, replayed)` -- an observation for the report, never a gate.
    pub fn acceptance(&self) -> (u32, u32) {
        self.state.acceptance()
    }

    pub fn iterations(&self) -> u32 {
        self.iterations
    }

    pub fn live_index(&self) -> Option<&[u32]> {
        self.state.live_index()
    }
}

/// What one speculative generation run emitted, plus the observations the draft loop records
/// and never to gate.
#[derive(Clone, PartialEq, Debug)]
pub struct SpeculationOutcome {
    /// The generated tokens (prompt excluded): token for token the non-speculative greedy
    /// sequence when the verify is correct.
    pub tokens: Vec<u32>,
    /// The configuration that ran.
    pub config: SpeculativeConfig,
    /// Draft iterations the loop ran.
    pub iterations: u32,
    /// Accepted drafts and replayed corrections (observations).
    pub accepted: u32,
    pub replayed: u32,
    /// Accepted drafts per iteration, in order (observation).
    pub accept_lengths: Vec<u32>,
    /// The sharing record of every draft step, in order (the `IndexShare` accounting).
    pub shares: Vec<IndexShare>,
}

impl SpeculationOutcome {
    /// Mean accepted drafts per iteration: the accept length. This is an **observation**, not
    /// a gate -- MTP acceptance is a chaotic quantity.
    pub fn accept_length(&self) -> f64 {
        if self.iterations == 0 {
            0.0
        } else {
            self.accepted as f64 / self.iterations as f64
        }
    }
}
