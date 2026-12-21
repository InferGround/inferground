//! The layer-78 MTP **device execution step**: the orchestration that chains the eight
//! chain ops through the existing device entries, the host leg it is compared against, and
//! the evidence line the `e5` lease judge consumes.
//!
//! # What this module owns
//!
//! 1. **The device step plan** ([`MTP78_DEVICE_STEP`], [`check_mtp78_device_step`]): the
//!    eight ops in the frozen order, each bound to the **existing** device entry it
//!    launches through ([`crate::mtp_device::DraftChainOp::kernel`]). A permuted chain (the
//!    attention/indexer halves swapped), a dropped op or a replaced entry is a named
//!    refusal before anything is launched, so the device leg cannot run a different chain
//!    than the contract states. No new kernel is introduced.
//! 2. **The forced `Publish` pin** ([`check_mtp78_device_indexer_owner`]): the device step's
//!    indexer runs under the layer-78 predicate, which is unconditional `Publish` (the
//!    layer-78 design decision). A `Reuse { from: 77 }` role is refused by name, never a silent trunk top-k.
//! 3. **The evidence contract** ([`Mtp78Evidence`], [`Mtp78Evidence::check`],
//!    [`Mtp78Evidence::line`]): the judged criterion is the **bitwise** equality of the
//!    two `DeviceOrderExact` pairs (`layer_input_sha`, `prev_hidden_sha`) plus the `normed`
//!    pair under the documented MATH-EQ tolerance; `cat=` / `residual=` / `pos0_masked=` /
//!    `recycle=` / `indexer=` / `tensors=` are evidence only and a contradictory
//!    value is a refusal.
//! 3b. **The body face** ([`Mtp78BodyFacePair`], [`MTP78_BODY_FACE_COMPONENTS`]): the ten
//!    sub-witnesses *inside* the one `compute_layer(78)` call -- the attention op's output,
//!    the indexer's top-k set, the MoE half's own pieces (`moe_input` / `routing` / `routed`
//!    / `shared` / `moe_out`), the residual sum, the vector handed to `shared_head.norm` and
//!    `normed`. The judged `normed` pair crosses the whole body, so a single digest can only
//!    say that the two legs disagree; the body face names the first component that produced
//!    the disagreement (in the canonical order the line prints `first_diverging=`), and
//!    [`Mtp78Evidence::check`] puts that name in the refusal.
//! 4. **The host leg** ([`run_mtp78_host_leg`]): the host twin run over the **device leg's
//!    own weight source** ([`crate::mtp_device::DeviceDraftWeights`]), so the two legs
//!    differ only in execution location.
//! 5. **The device leg** ([`run_mtp78_device_launch`], [`run_mtp78_device_step_with_entries`]):
//!    the staged token row and post-final-norm hidden ([`Mtp78StepInputs`]) walked through the
//!    eight ops in the frozen order, with the witness read back and the judged line rendered
//!    only after [`Mtp78Evidence::check`] ([`mtp78_evidence_line`]). The device entries are
//!    the launch's seam ([`Mtp78DeviceEntries`]); in a declarations-only build
//!    [`UnlaunchedMtp78Entries`] refuses by name at the first op instead of fabricating a
//!    digest. Nothing here invents a digest.
//!
//! # Finding (updated): the bitwise digest pair needs a device-order host leg
//!
//! The frozen chain's [`crate::mtp_device::DraftChainOp::EhProj`] and
//! [`crate::mtp_device::DraftChainOp::DraftHead`] ops reuse
//! `mimo26f_kernels::lm_head::lm_head_gemv_device`. Its kernel
//! (`mimo26f-kernels/cuda/mimo26f_lm_head.cu`) accumulates in **f32 with `fmaf`**, strides the
//! row by 32 lanes and reduces with a warp-shuffle tree; its own header states that kernel
//! contract O10 is **MATH-EQ, not bit-exact**. The landed host twin's
//! [`crate::mtp_head::gemv`] accumulated in **f64 sequentially**. Two such legs can never
//! produce equal digests, so a device-vs-host-twin digest pair could not be established by
//! construction.
//!
//! **Resolution.** The judged comparison is
//! now against a **device-order-exact host leg**, not the f64 twin:
//!
//! * [`crate::mtp_head::gemv_device_order_f32`] mirrors the GEMV (32-lane stride, single-
//!   rounding fused multiply-add, the same shuffle-down tree);
//! * [`crate::mtp_head::rms_norm_device_order`] mirrors `mimo26f_norm.cu` (256-slot f32
//!   tree, `sum / width`, `sqrt(mean + eps)`, `x / denom * w`);
//! * [`crate::mtp_head::ArithOrder`] is the parameter that selects the order, and
//!   [`Mtp78Evidence::check`] refuses a pair built from [`ArithOrder::F64Twin`] by name.
//!
//! The five ops whose arithmetic is the norm/GEMV entry are
//! [`crate::mtp_head::OrderClass::DeviceOrderExact`] and their digests stay **bitwise**.
//! The three `compute_layer` ops (attention, indexer, moe) run the sparse-MLA / DSA
//! indexer / router / FP8 grouped-GEMM / SiLU kernel suite; re-porting that whole suite's
//! order on the host is out of scope, so they are [`crate::mtp_head::OrderClass::MathEq`]
//! and the numeric body witnesses stay under [`crate::mtp_head::MTP78_MATH_EQ_TOL`].
//! The aggregated `normed` face carries **no band**: since the swiglu/router kernels
//! were rebuilt without fast math it is judged bitwise against a same-flag device reference; the
//! host leg's residue is reported as `normed_host_rel_err=`.
//! [`gemv_device_order`] (bf16 patterns) remains the fixture-level literal mirror.

use crate::ep8_moe::{stage_keys_parallel, MULTI_CARD_HOST_RULE};
use crate::forward_device::{
    check_mtp78_carry_role, index_carry_role, ComputeMode, EagerForwardDevice,
    ForwardDeviceConfig, HostBytes, IndexCarryRole, IndexerCachePin, ShapeIndex,
};
use crate::kv::KvConfig;
use crate::mtp::{
    mtp_plan, MtpConfig, MtpDtype, MtpTensor, MTP78_EPS, MTP78_NON_ROUTED_TENSORS,
    MTP78_N_ROUTED_EXPERTS, MTP78_ROUTED_EXPERT_TENSORS, MTP_LAYER,
};
use crate::mtp_device::{
    check_expert_family_slots, check_op_order, draft_identity, DeviceDraftWeights, DraftChainOp,
    DraftIdentity, LM_HEAD_NAME, MTP_DRAFT_CHAIN,
};
use crate::mtp_head::{
    check_mtp78_before_dequant, digest16_f32, digest_f32, digest_u32, is_digest16, max_rel_err,
    norm_sum_squares_device_order, op_order_class, read_draft_hidden_device, ArenaMtp78Weights,
    ArithOrder, ConcatOrder, DeviceDraftHidden, Fp8ProjectionStages, Layer78Head, Mtp78EnormOperands,
    Mtp78Shape, Mtp78Step, OrderClass, MTP78_MATH_EQ_TOL, MTP78_ORDER_CLASSES,
};
use crate::resident::{ResidencyPlan, TensorSlot, WeightArena, SLOT_ALIGN};
use crate::{Error, Result};

/// One op of the device step: the frozen op plus the **existing** device entry it launches
/// through.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Mtp78DeviceOp {
    /// The frozen chain op.
    pub op: DraftChainOp,
    /// The existing device entry the op launches through. Derived from
    /// [`DraftChainOp::kernel`], so the two cannot drift.
    pub entry: &'static str,
}

/// The device step: the eight chain ops, in the frozen order, each bound to its existing
/// entry. `EhProj`/`DraftHead` share the lm_head GEMV entry, the three norm ops share the
/// RMSNorm entry and the attention/indexer/MoE half shares the layer body entry -- the
/// chain reuses entries, it adds none.
pub const MTP78_DEVICE_STEP: [Mtp78DeviceOp; 8] = [
    Mtp78DeviceOp {
        op: DraftChainOp::Hnorm,
        entry: "mimo26f_kernels::norm::rms_norm_device",
    },
    Mtp78DeviceOp {
        op: DraftChainOp::Enorm,
        entry: "mimo26f_kernels::norm::rms_norm_device",
    },
    Mtp78DeviceOp {
        op: DraftChainOp::EhProj,
        entry: "mimo26f_kernels::lm_head::lm_head_gemv_device",
    },
    Mtp78DeviceOp {
        op: DraftChainOp::Attention,
        entry: "forward_device::EagerForwardDevice::compute_layer",
    },
    Mtp78DeviceOp {
        op: DraftChainOp::Indexer,
        entry: "forward_device::EagerForwardDevice::compute_layer",
    },
    Mtp78DeviceOp {
        op: DraftChainOp::Moe,
        entry: "forward_device::EagerForwardDevice::compute_layer",
    },
    Mtp78DeviceOp {
        op: DraftChainOp::SharedHeadNorm,
        entry: "mimo26f_kernels::norm::rms_norm_device",
    },
    Mtp78DeviceOp {
        op: DraftChainOp::DraftHead,
        entry: "mimo26f_kernels::lm_head::lm_head_gemv_device",
    },
];

/// Check a device step plan: the op order must be the frozen chain and every op must carry
/// the entry the frozen chain reuses.
///
/// The refusal names the first position that differs and both entries, so a swapped
/// attention/indexer pair or a substituted kernel is judged, not assumed. Public so a gate
/// can inject the permuted plan and watch it go red without editing the frozen step.
pub fn check_mtp78_device_step(step: &[Mtp78DeviceOp]) -> Result<()> {
    if step.len() != MTP78_DEVICE_STEP.len() {
        return Err(Error::new(format!(
            "mtp78-device: the device step has {} op(s), the frozen chain has {}",
            step.len(),
            MTP78_DEVICE_STEP.len()
        )));
    }
    let ops: Vec<DraftChainOp> = step.iter().map(|s| s.op).collect();
    check_op_order(&ops)?;
    for (i, (got, want)) in step.iter().zip(MTP78_DEVICE_STEP.iter()).enumerate() {
        if got.entry != want.entry {
            return Err(Error::new(format!(
                "mtp78-device: the device step op {i} ({}) launches through {} but the chain \
                 may only reuse {}",
                got.op.name(),
                got.entry,
                want.entry
            )));
        }
    }
    Ok(())
}

/// The device step's indexer ownership pin: layer 78 forces `Publish`.
///
/// The role is decided by the same product predicate the layer body uses
/// ([`index_carry_role`]); this is the device step's own entrance to it, so the indexer op
/// cannot be run under a trunk-membership decision.
pub fn check_mtp78_device_indexer_owner(full_layers: &[u16]) -> Result<IndexCarryRole> {
    let role = index_carry_role(full_layers, MTP_LAYER, MTP_LAYER)?;
    check_mtp78_carry_role(role, MTP_LAYER, MTP_LAYER)?;
    Ok(role)
}

/// Pin the per-op order classification of the frozen chain.
///
/// The split is the amendment's whole content: five ops are device-order exact and stay
/// bitwise, three (`compute_layer`) are MATH-EQ. A gate injects a plan whose classes are
/// permuted and watches this refuse, so the split cannot silently drift (e.g. by widening
/// "bitwise" to cover the `compute_layer` half, which is exactly what the original
/// all-bitwise criterion asked for and could not have).
pub fn check_mtp78_op_order_classes() -> Result<Vec<OrderClass>> {
    let classes: Vec<OrderClass> = MTP_DRAFT_CHAIN.iter().map(|op| op_order_class(*op)).collect();
    if classes.len() != MTP78_ORDER_CLASSES.len() {
        return Err(Error::new(format!(
            "mtp78-device: the chain has {} op(s) but the order-class table has {}",
            classes.len(),
            MTP78_ORDER_CLASSES.len()
        )));
    }
    for (i, (got, want)) in classes.iter().zip(MTP78_ORDER_CLASSES.iter()).enumerate() {
        if got != want {
            return Err(Error::new(format!(
                "mtp78-device: chain op {} ({}) is classified {} but the table pins {}",
                i,
                MTP_DRAFT_CHAIN[i].name(),
                got.name(),
                want.name()
            )));
        }
    }
    let exact = classes
        .iter()
        .filter(|c| **c == OrderClass::DeviceOrderExact)
        .count();
    if exact != 5 {
        return Err(Error::new(format!(
            "mtp78-device: the chain has {exact} device-order-exact op(s); the amendment pins 5 \
             (norms + both GEMVs) and leaves the compute_layer triple MATH-EQ"
        )));
    }
    Ok(classes)
}

/// The layer-78 indexer-K cache address decision (the `full_layer_index(78)`
/// question).
///
/// `full_layers` is the checkpoint's `indexer_types` membership (21 `full` layers for the
/// official config) and does **not** contain the MTP layer. `EagerForwardDevice::full_layer_index`
/// therefore answers `None` for 78, so the trunk's cache address must not be reused. The
/// design is that layer 78's indexer-K rows live in their **own** cache slot, appended after
/// the trunk's full-layer slots: `slot == full_layers.len()`. Layer 78 is never inserted
/// into `full_layers` (that is the slot ownership conflict, refused by name), so the trunk's
/// per-full-layer addressing is untouched.
pub fn mtp78_indexer_cache_slot(full_layers: &[u16]) -> Result<u32> {
    if full_layers.contains(&MTP_LAYER) {
        return Err(Error::new(
            "mtp78: layer 78 appears in full_layers (indexer ownership conflict); the trunk \
             owns layers 0..num_hidden_layers-1 only",
        ));
    }
    let slot = full_layers.len() as u32;
    if (slot as usize) < full_layers.len() {
        return Err(Error::new(format!(
            "mtp78: the layer-78 indexer cache slot {slot} overflows the layer count"
        )));
    }
    Ok(slot)
}

/// Check that the layer-78 cache address is distinct from every trunk full-layer address.
///
/// The trunk indexes its cache by the **position** of a layer inside `full_layers`
/// (`full_layer_index`). Layer 78's dedicated slot is `full_layers.len()`, which is one past
/// the last trunk position, so it collides with nothing. Two constructive faults are refused
/// by name: a `full_layers` with a duplicate (two trunk layers sharing one cache position),
/// and a `full_layers` that carries 78 (the slot ownership conflict).
pub fn check_mtp78_indexer_cache_address(full_layers: &[u16]) -> Result<u32> {
    let slot = mtp78_indexer_cache_slot(full_layers)?;
    for (i, layer) in full_layers.iter().enumerate() {
        if full_layers[..i].contains(layer) {
            return Err(Error::new(format!(
                "mtp78: full_layers carries layer {layer} twice, so a trunk cache position is \
                 not unique and the layer-78 slot {slot} cannot be proven distinct"
            )));
        }
    }
    if slot as usize != full_layers.len() {
        return Err(Error::new(format!(
            "mtp78: the layer-78 indexer cache slot {slot} is not the first free position \
             ({})",
            full_layers.len()
        )));
    }
    Ok(slot)
}

// ---------------------------------------------------------------------------
// The eager driver the layer-78 device leg dispatches through
// ---------------------------------------------------------------------------

/// Open the eager driver the layer-78 device leg dispatches through, its paged KV arena
/// already carrying the head's dedicated indexer-K slot.
///
/// This assembles the **landed** single-card machinery the one way the entry table needs it:
/// * the checkpoint's own residency plan ([`ResidencyPlan::build`]) and shape index
///   ([`ShapeIndex::from_load_plan`]), so the weights and shapes come from the loader and not
///   from a second parser;
/// * [`ForwardDeviceConfig::for_plan`] with the checkpoint's RMSNorm eps and MoE routing
///   parameters, `layers` = the trunk count and `mtp_head = true`, so the layer-78 head is in
///   the transfer plan and its streamed window is transferred on demand;
/// * [`EagerForwardDevice::new`], which allocates the resident and streamed arenas (a
///   declarations-only build refuses by name there);
/// * [`EagerForwardDevice::install_kv_arena_reserving`] with **exactly one** reserved
///   indexer-K position, so the head's derived slot `full_layers.len()` is a physical row
///   while the stored full-layer list stays the checkpoint's `indexer_types` set (every trunk
///   address and the `trunk_index_carry_role` predicate are untouched);
/// * [`EagerForwardDevice::cold_start`] over `src`, so every resident slot holds real
///   checkpoint bytes and a missing or short tensor is the loader's own named refusal.
///
/// No forward math and no kernel are added here. Every failure is a named refusal that names
/// the missing fact (no CUDA, no VRAM, a KV config whose full-layer count does not put the
/// head's slot first in line, a missing weight); the caller must not print an OK line over a
/// driver this function did not return. The layer-78 `eager=bound` fact is only true once the
/// caller installs the result through [`Mtp78EntryTable::with_eager`].
pub fn open_mtp78_eager_driver(
    model: &crate::Model,
    full_layers: &[u16],
    kv_cfg: &KvConfig,
    position: u32,
    src: &mut impl HostBytes,
) -> Result<EagerForwardDevice> {
    let slot = check_mtp78_indexer_cache_address(full_layers)?;
    if slot != kv_cfg.full_layers.len() as u32 {
        return Err(Error::new(format!(
            "mtp78-device: the head's indexer-K slot is {slot}, but the KV config carries {} \
             full-layer position(s); the arena reservation would not start at the head's derived \
             address",
            kv_cfg.full_layers.len()
        )));
    }
    let plan = ResidencyPlan::build(model.plan())?;
    let trunk_layers = u16::try_from(model.config().num_hidden_layers).map_err(|_| {
        Error::new(format!(
            "mtp78-device: the checkpoint's {} layers do not fit the trunk layer counter",
            model.config().num_hidden_layers
        ))
    })?;
    let shapes = ShapeIndex::from_load_plan(model.plan())?;
    let mut cfg = ForwardDeviceConfig::for_plan(&plan);
    cfg.layers = trunk_layers;
    cfg.mtp_head = true;
    cfg.index_topk = model.config().index_topk;
    cfg.compute = ComputeMode::Device;
    cfg.async_copy = true;
    // The entry table stages the head's hidden row directly through `stage_hidden_row`, so the
    // embedding prompt is never consumed. One window keeps the default sequential staging
    // (`stage_schedule`), the same default the trunk producers run.
    cfg.prompt_ids = Vec::new();
    cfg.windows = 1;
    let forward_cfg = model.config().forward_config()?;
    cfg.eps = forward_cfg.rms_norm_eps;
    cfg.top_k = forward_cfg.top_k;
    cfg.norm_topk_prob = forward_cfg.norm_topk_prob;
    cfg.routed_scaling = forward_cfg.routed_scaling;
    let mut eager = EagerForwardDevice::new(plan, shapes, cfg)?;
    // Exactly the head's one dedicated slot: the pin's address is `full_layers.len()`, so one
    // reserved position is what makes it addressable. `global_req_bound == 0`: the head's
    // single-card arena takes the no-global-bound no-op, so the stride stays
    // `blocks_per_request()` and the arena is byte-identical to the pre-P5-D5 one.
    eager.install_kv_arena_reserving(kv_cfg, position, 1, 0)?;
    eager.cold_start(src)?;
    // The layer-78 routed-expert family is a **streamed** set (the one `TensorRole` axis the
    // trunk also streams), so the eager plan carries it in `LayerPlan.streamed` and the
    // transfer plan's layer-78 window. The MTP device leg calls
    // `compute_layer_with_indexer_cache(78)` without running a whole pass, so the window must
    // be staged here, through the same per-layer enumeration and the same parallel host
    // entrance the trunk's own pass uses. A plan without the family is the named refusal
    // below, before a byte is read.
    check_mtp78_eager_window(&eager)?;
    eager.stage_layer_window(MTP_LAYER, src).map_err(|e| {
        Error::new(format!(
            "mtp78-device: the layer-{MTP_LAYER} streamed window could not be staged into the \
             eager driver: {e}"
        ))
    })?;
    // This driver exists for the head's one layer-78 body call, so it is the one place the
    // body sub-observation is on: the body-face witness needs the two mid-body rows and the
    // index set, and the readbacks are three small copies per draft step. The trunk's own
    // pass never sets this flag, so its per-layer cost is unchanged.
    eager.set_body_observation(true);
    Ok(eager)
}

/// The layer-78 streamed window the eager driver must carry: the plan's own enumeration
/// (`ForwardTransferPlan` layer 78 / `LayerPlan.streamed`), holding exactly the checkpoint's
/// contiguous routed-expert family (256 experts / 1536 names).
///
/// The ordinal rule is [`check_expert_family_slots`] -- the **same** one the MTP weight view
/// uses -- so a plan that drops the family, truncates it or renumbers an expert is refused by
/// name here, before any window is staged. This is the check that makes "the eager plan
/// carries the layer-78 family" a gate instead of a comment.
pub fn check_mtp78_eager_window(eager: &EagerForwardDevice) -> Result<usize> {
    let slots = eager.streamed_layer_slots(MTP_LAYER)?;
    let experts = check_expert_family_slots(&slots)?;
    if experts != MTP78_N_ROUTED_EXPERTS as usize || slots.len() != MTP78_ROUTED_EXPERT_TENSORS {
        return Err(Error::new(format!(
            "mtp78-device: the eager plan's layer-{MTP_LAYER} streamed window carries {experts} \
             expert(s) / {} slot(s), but the checkpoint's single constant is \
             {MTP78_N_ROUTED_EXPERTS} experts / {MTP78_ROUTED_EXPERT_TENSORS} names; a partial \
             family is refused before it is staged",
            slots.len()
        )));
    }
    Ok(experts)
}

// ---------------------------------------------------------------------------
// The device-order GEMV mirror
// ---------------------------------------------------------------------------

/// One `bf16` pattern widened exactly as the device kernel widens it
/// (`__uint_as_float((uint32_t)w << 16)`): the top half of the f32, so lossless.
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// The device `lm_head_gemv` reduction order, on the host (see the module finding).
///
/// `weight` is the `[out_dim, in_dim]` `bf16` row-major table as its raw 16-bit patterns.
/// The kernel runs one warp per output column with `lane` striding the row by 32 and
/// accumulating with a fused multiply-add, then reduces with `sum += shfl_down(sum, off)`
/// for `off = 16, 8, 4, 2, 1`; only lane 0's value is written. `f32::mul_add` performs the
/// fused multiply-add with one rounding, exactly like `fmaf`, so the mirror's lane
/// partials and tree are the kernel's.
pub fn gemv_device_order(weight: &[u16], x: &[f32], out_dim: usize, in_dim: usize) -> Result<Vec<f32>> {
    if weight.len() != out_dim.saturating_mul(in_dim) {
        return Err(Error::new(format!(
            "mtp78-device: the bf16 gemv weight has {} value(s), expected {out_dim}x{in_dim}",
            weight.len()
        )));
    }
    if x.len() != in_dim {
        return Err(Error::new(format!(
            "mtp78-device: the gemv activation has {} value(s), expected {in_dim}",
            x.len()
        )));
    }
    let mut out = vec![0.0f32; out_dim];
    for col in 0..out_dim {
        let row = &weight[col * in_dim..(col + 1) * in_dim];
        let mut lanes = [0.0f32; 32];
        for (lane, slot) in lanes.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            let mut i = lane;
            while i < in_dim {
                sum = bf16_bits_to_f32(row[i]).mul_add(x[i], sum);
                i += 32;
            }
            *slot = sum;
        }
        let mut off = 16usize;
        while off > 0 {
            for lane in 0..32 {
                let from = lane + off;
                if from < 32 {
                    lanes[lane] += lanes[from];
                }
            }
            off >>= 1;
        }
        out[col] = lanes[0];
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// The two legs' digests, and the evidence contract
// ---------------------------------------------------------------------------

/// One leg's three judged digests: the `eh_proj` output, the post-`shared_head.norm`
/// output, and the `previous_hidden` the step consumed.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Mtp78LegDigests {
    /// `digest_f32(layer_input)` -- the `eh_proj` output.
    pub layer_input_sha: String,
    /// `digest16_f32(normed)` -- `shared_head.norm(moe_out + eh_proj_out)`, the 16-hex
    /// identity fingerprint the judged `normed_dev_sha` / `normed_ref_sha` pair prints.
    pub normed_sha: String,
    /// `digest_f32(previous_hidden)` -- the target step's post-final-norm hidden the leg
    /// consumed (the input face of the staged-hidden check). Both legs must have been given the
    /// same trunk hidden; this is the pair that pins it.
    pub prev_hidden_sha: String,
}

impl Mtp78LegDigests {
    /// The three digests of one host-oracle step.
    pub fn of_step(step: &Mtp78Step) -> Self {
        Self {
            layer_input_sha: digest_f32(&step.layer_input),
            normed_sha: digest16_f32(&step.normed),
            prev_hidden_sha: digest_f32(&step.previous_hidden),
        }
    }
}

/// The ten layer-78 **body** sub-witnesses, in the canonical bisect order the body-face
/// line prints `first_diverging=` in.
///
/// The judged `normed` pair crosses the `compute_layer` half, so a single digest can only
/// say *that* the body and its host twin disagree, never which piece of the eight-op body
/// produced the difference. These ten are the pieces, from the attention op's output to
/// the norm's output, with the MLP half itself bisected into the MoE's own five pieces:
///
/// * `attention` -- the attention op's output including its residual (after `o_proj`);
/// * `indexer` -- the DSA top-k set the indexer published (a set of indices, compared
///   exactly, never under a numeric tolerance);
/// * `moe_input` -- the post-attention RMSNorm's output: the exact row the router and both
///   expert families consume;
/// * `routing` -- the router's selection: the expert ids in selection order (compared
///   exactly) and the weights paired with them (compared numerically). The device reads
///   the ids/weights it launched with; the host leg recomputes them. The selection scores
///   are `sigmoid(gate . x) + e_score_correction_bias`, the weights are the **unbiased**
///   `sigmoid(gate . x)`, normalised and scaled -- so a bias applied to the wrong score or
///   a different top-k order names this component, never a tolerance band;
/// * `routed` -- the routed experts' weighted sum alone (the FP8 expert tensors and their
///   block-scale grid live here, not in `shared`);
/// * `shared` -- the shared expert alone, exactly once; an omitted or doubled
///   shared expert names this component while `routed` still agrees;
/// * `moe_out` -- the MLP half's own output (`routed + shared`) **before** its residual
///   add on both legs. A leg whose "moe" field were post-residual would diverge here with
///   `routed` and `shared` agreeing;
/// * `residual` -- the body's residual sum, i.e. the layer-78 body output the eager driver
///   reads back with `read_hidden_row`;
/// * `norm_input` -- the exact vector handed to `shared_head.norm` (O1's
///   `moe_out + residual`);
/// * `normed` -- `shared_head.norm`'s output (the judged pair itself).
pub const MTP78_BODY_FACE_COMPONENTS: [&str; 10] = [
    "attention",
    "indexer",
    "moe_input",
    "routing",
    "routed",
    "shared",
    "moe_out",
    "residual",
    "norm_input",
    "normed",
];

/// The three MLP-half components the body face also reports a **bitwise** verdict for
/// (`shared_bitwise` / `moe_out_bitwise` / `norm_input_bitwise`).
///
/// The band is the fallback, not the target. The host leg mirrors the device's MoE
/// arithmetic order by construction -- the grouped-GEMM scalar reduction
/// (`mtp_head::gemv_grouped_gemm_device_order_f32`), the separate-multiply-and-add
/// activation (`mtp_head::swiglu_mul_device_order_f32`), the f64 scaled accumulator with a
/// single narrow (`mtp_head::accumulate_scaled_f64_device_order`,
/// `mtp_head::narrow_f64_f32_device_order`) and the shared expert folded in **after** the
/// routed sum (`routed + shared`, `mimo26f_elementwise.cu:20-28`) -- so the digests are
/// expected to be **equal** and a lane that prints `no` is telling the reviewer that one of
/// those three pieces is not the order the kernel ran.
///
/// The one documented reason a pair can be non-bitwise is the activation's transcendental
/// step. The exact-math rebuild removed the flag cause from `mimo26f_swiglu.cu` / `mimo26f_router.cu`
/// (they are now built without `--use_fast_math`, with `__fdiv_rn` / `__fadd_rn` / exact
/// `expf`), but CUDA's exact `expf` is still not the host's `f32::exp`, so the host leg is
/// not promised bit equality. That is the `compute_layer` MATH-EQ boundary of the op-order
/// split, so the gate may fall back to [`crate::mtp_head::MTP78_MATH_EQ_TOL`] for these
/// three -- but only when the upstream `moe_input` row is itself bitwise, i.e. when the
/// deviation really is the MLP half's own arithmetic and not an inherited input
/// difference. That tolerance never applies to the three bitwise verdicts above, and the
/// aggregated `normed` face has no tolerance at all (it is judged bitwise).
pub const MTP78_BODY_FACE_BITWISE_COMPONENTS: [&str; 3] = ["shared", "moe_out", "norm_input"];

/// The band one body-face component is judged under: [`MTP78_MATH_EQ_TOL`] for every
/// numeric component the body face bisects.
///
/// This is the single source of the per-component split, and the body-face line prints it
/// as `body_tol=` so the judge refuses a line that claims another class. The aggregated
/// `normed` face has **no band at all** since the exact-math rebuild: it is judged bitwise
/// against a same-flag device reference (`normed_bitwise=`, `normed_dev_sha` /
/// `normed_ref_sha`), so this function is never the arbiter of that face -- passing
/// `"normed"` here would invent a band that must not exist.
pub fn body_face_tol(name: &str) -> f32 {
    debug_assert_ne!(name, "normed", "the normed face carries no band");
    MTP78_MATH_EQ_TOL
}

/// One leg's ten body sub-witness **values**.
///
/// The values are carried, not only their digests, because the numeric ones cross the
/// MATH-EQ half of the chain: a pair of digests can only say "not bitwise equal", while
/// the documented tolerance needs the two vectors. [`Mtp78BodyFacePair::first_divergence`]
/// computes the deviation from the vectors, never from a self-reported number.
#[derive(Clone, PartialEq, Debug)]
pub struct Mtp78BodyFaceVectors {
    /// The attention op's output including its residual (post `o_proj`).
    pub attention: Vec<f32>,
    /// The indexer's top-k set (the fixed-width DSA index selection).
    pub index_topk: Vec<u32>,
    /// The post-attention RMSNorm's output (the MoE's input row).
    pub moe_input: Vec<f32>,
    /// The router's selected expert ids, in selection order.
    pub routing_indices: Vec<u32>,
    /// The weights paired with [`Self::routing_indices`] (normalised and scaled, the exact
    /// values the routed accumulator consumed).
    pub routing_weights: Vec<f32>,
    /// The routed experts' weighted sum alone.
    pub routed: Vec<f32>,
    /// The shared expert's own output (exactly once).
    pub shared: Vec<f32>,
    /// The MLP half's own output (`routed + shared`), before its residual.
    pub moe_out: Vec<f32>,
    /// The body's residual sum (the layer-78 body output).
    pub residual: Vec<f32>,
    /// The vector handed to `shared_head.norm`.
    pub norm_input: Vec<f32>,
    /// `shared_head.norm`'s output.
    pub normed: Vec<f32>,
}

impl Mtp78BodyFaceVectors {
    /// The ten sub-witness values of one **host-oracle** step.
    ///
    /// Every field is the value the host leg actually produced (the step's own surface), so
    /// the witness cannot be told a quantity the leg did not compute.
    pub fn of_host_step(step: &Mtp78Step) -> Self {
        let trace = &step.moe_trace;
        Self {
            attention: step.attention_out.clone(),
            index_topk: step.index_topk.clone(),
            moe_input: trace.input.clone(),
            routing_indices: trace.indices.clone(),
            routing_weights: trace.weights.clone(),
            routed: trace.routed.clone(),
            shared: trace.shared.clone(),
            moe_out: trace.moe_out.clone(),
            residual: step.residual_sum.clone(),
            norm_input: step.norm_input.clone(),
            normed: step.normed.clone(),
        }
    }

    /// The ten components' digests (the `routing` digest covers the selected ids; the
    /// weights are compared numerically).
    pub fn digests(&self) -> Mtp78BodyFaceDigests {
        Mtp78BodyFaceDigests {
            attention_sha: digest_f32(&self.attention),
            indexer_sha: digest_u32(&self.index_topk),
            moe_input_sha: digest_f32(&self.moe_input),
            routing_sha: digest_u32(&self.routing_indices),
            routed_sha: digest_f32(&self.routed),
            shared_sha: digest_f32(&self.shared),
            moe_out_sha: digest_f32(&self.moe_out),
            residual_sha: digest_f32(&self.residual),
            norm_input_sha: digest_f32(&self.norm_input),
            normed_sha: digest16_f32(&self.normed),
        }
    }
}

/// One leg's ten body sub-witness digests, as the body-face line prints them.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Mtp78BodyFaceDigests {
    pub attention_sha: String,
    pub indexer_sha: String,
    pub moe_input_sha: String,
    pub routing_sha: String,
    pub routed_sha: String,
    pub shared_sha: String,
    pub moe_out_sha: String,
    pub residual_sha: String,
    pub norm_input_sha: String,
    pub normed_sha: String,
}

impl Mtp78BodyFaceDigests {
    /// `(component, digest)` in the canonical bisect order.
    pub fn components(&self) -> [(&'static str, &str); 10] {
        [
            ("attention", &self.attention_sha),
            ("indexer", &self.indexer_sha),
            ("moe_input", &self.moe_input_sha),
            ("routing", &self.routing_sha),
            ("routed", &self.routed_sha),
            ("shared", &self.shared_sha),
            ("moe_out", &self.moe_out_sha),
            ("residual", &self.residual_sha),
            ("norm_input", &self.norm_input_sha),
            ("normed", &self.normed_sha),
        ]
    }
}

/// The **MoE-input face**: where inside `moe_input`'s ancestry the two legs stop agreeing.
///
/// `moe_input` is the post-attention RMSNorm's output (the row the router and both expert
/// families consume). Three pieces produce it from the layer input, in order:
///
/// 1. `attention_proj` -- the MLA body's `o_proj` projection alone (`o_proj(attn)`);
/// 2. `attention`    -- the residual add `layer_input + o_proj(attn)`, the exact row the
///    post-attention norm consumes;
/// 3. `moe_input`    -- `rms_norm(attention, post_attention_layernorm.weight, eps)`.
///
/// The device leg reads all three back from the one `compute_layer(78)` execution (the
/// projection row before its in-place residual add, the post-residual row, the widened
/// norm weight the kernel consumed and the norm's output); the host leg carries the same
/// values from its own `Mtp78Step`. Comparing them in this order assigns a non-bitwise
/// `moe_input` to **one** of `attention_out`, `residual_add` or `post_attn_norm` instead of
/// re-bisecting by hand on the next lease.
///
/// A projection-row difference is never blamed on the residual add (the add is exactly
/// mirrored: one `__fadd_rn` per element, `a + b`), and a weight difference is never blamed
/// on the reduction: the weight digest is the bytes the kernel read, so a different
/// widening/dtype names `post_attn_norm` with `norm_weight_bitwise=no`, while equal weight
/// and input bytes with an unequal output name `post_attn_norm` with
/// `norm_weight_bitwise=yes` (the reduction/denominator is then the only remaining piece).
#[derive(Clone, PartialEq, Debug)]
pub struct Mtp78MoeInputFace {
    pub device_attention_proj: Vec<f32>,
    pub host_attention_proj: Vec<f32>,
    pub device_attention: Vec<f32>,
    pub host_attention: Vec<f32>,
    pub device_norm_weight: Vec<f32>,
    pub host_norm_weight: Vec<f32>,
    pub device_moe_input: Vec<f32>,
    pub host_moe_input: Vec<f32>,
    pub eps: f32,
    /// The five MLA projections' per-stage operand records of the host leg (one
    /// representative row each, in run order). A non-bitwise `attention_proj` pair is then
    /// attributable to a projection *operator class* -- e4m3 conversion, block-scale
    /// application, product rounding, accumulation order or output narrowing -- instead of
    /// only to "the row differs". Empty when the provider handed out no raw FP8 operands.
    pub projection_stages: Vec<(String, Fp8ProjectionStages)>,
}

impl Mtp78MoeInputFace {
    /// The `max_rel_err` of one pair, or `None` when the lengths differ (a length mismatch
    /// is printed as `length_mismatch` by [`Self::rel_err_field`], never as a number).
    fn rel(&self, dev: &[f32], host: &[f32]) -> Option<f32> {
        max_rel_err(dev, host).ok()
    }

    fn rel_field(&self, dev: &[f32], host: &[f32]) -> String {
        match self.rel(dev, host) {
            Some(e) => format!("{e:e}"),
            None => "length_mismatch".to_string(),
        }
    }

    fn bitwise(dev: &[f32], host: &[f32]) -> bool {
        digest_f32(dev) == digest_f32(host)
    }

    /// The first differing piece of `moe_input`'s ancestry, in production order.
    pub fn component(&self) -> &'static str {
        if !Self::bitwise(&self.device_attention_proj, &self.host_attention_proj) {
            "attention_out"
        } else if !Self::bitwise(&self.device_attention, &self.host_attention) {
            "residual_add"
        } else if !Self::bitwise(&self.device_norm_weight, &self.host_norm_weight)
            || !Self::bitwise(&self.device_moe_input, &self.host_moe_input)
        {
            "post_attn_norm"
        } else {
            "none"
        }
    }

    /// The five MLA projections' per-stage digests, as one compact field:
    /// `q_a_proj:<dequant>:<scaled>:<product>:<acc>:<out>|...`, or `none` when the provider
    /// handed out no raw FP8 operands.
    ///
    /// Each record is produced by the kernel-transcribed sequence
    /// ([`crate::mtp_head::fp8_projection_row_stages`]); the classes are defined by
    /// [`crate::mtp_head::projection_stage_class`], so a future edit that changes one
    /// operator's arithmetic is visible as a changed digest *and* as the named class.
    pub fn projection_stages_field(&self) -> String {
        if self.projection_stages.is_empty() {
            return "none".to_string();
        }
        let mut out = String::new();
        for (i, (name, s)) in self.projection_stages.iter().enumerate() {
            if i > 0 {
                out.push('|');
            }
            out.push_str(&format!(
                "{name}:{}:{}:{}:{}:{}",
                s.dequant_sha, s.scaled_weight_sha, s.product_sha, s.acc_sha, s.out_sha
            ));
        }
        out
    }

    /// Whether the stage record really describes the row this face compares: the `o_proj`
    /// record's `out_sha` must be the digest of the host leg's first `attention_proj`
    /// element (the projection's row 0), and the five projections must be present in run
    /// order. `unbound` means the witness would be quoting a row it did not produce, and is
    /// never acceptable evidence.
    pub fn projection_stage_binding(&self) -> &'static str {
        const ORDER: [&str; 5] = ["q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"];
        if self.projection_stages.is_empty() {
            return "absent";
        }
        if self.projection_stages.len() != ORDER.len()
            || self
                .projection_stages
                .iter()
                .zip(ORDER.iter())
                .any(|((name, _), want)| name != want)
        {
            return "unbound";
        }
        let Some((_, o)) = self.projection_stages.iter().find(|(n, _)| n == "o_proj") else {
            return "unbound";
        };
        if self.host_attention_proj.is_empty()
            || o.out_sha != digest_f32(&self.host_attention_proj[..1])
        {
            return "unbound";
        }
        "bound"
    }

    /// The `mimo26f-p5a2-mtp78-moe-input-face` detail line.
    pub fn line(&self) -> String {
        let component = self.component();
        let weight_bitwise = if Self::bitwise(&self.device_norm_weight, &self.host_norm_weight) {
            "yes"
        } else {
            "no"
        };
        let input_bitwise = if Self::bitwise(&self.device_moe_input, &self.host_moe_input) {
            "yes"
        } else {
            "no"
        };
        let host_ss = norm_sum_squares_device_order(&self.host_attention, self.host_attention.len())
            .map(|v| format!("{v:e}"))
            .unwrap_or_else(|_| "n/a".to_string());
        let stages = self.projection_stages_field();
        let stage_binding = self.projection_stage_binding();
        format!(
            "mimo26f-p5a2-mtp78-moe-input-face detail              device_attention_proj_sha={} host_attention_proj_sha={} attention_proj_rel_err={}              device_attention_sha={} host_attention_sha={} residual_add_rel_err={}              device_norm_weight_sha={} host_norm_weight_sha={} norm_weight_rel_err={}              norm_weight_bitwise={weight_bitwise}              device_moe_input_sha={} host_moe_input_sha={} norm_rel_err={}              moe_input_bitwise={input_bitwise} eps={:e} width={} host_norm_ss={}              proj_stages={stages} proj_stage_binding={stage_binding}              first_diverging={component}",
            digest_f32(&self.device_attention_proj),
            digest_f32(&self.host_attention_proj),
            self.rel_field(&self.device_attention_proj, &self.host_attention_proj),
            digest_f32(&self.device_attention),
            digest_f32(&self.host_attention),
            self.rel_field(&self.device_attention, &self.host_attention),
            digest_f32(&self.device_norm_weight),
            digest_f32(&self.host_norm_weight),
            self.rel_field(&self.device_norm_weight, &self.host_norm_weight),
            digest_f32(&self.device_moe_input),
            digest_f32(&self.host_moe_input),
            self.rel_field(&self.device_moe_input, &self.host_moe_input),
            self.eps,
            self.host_attention.len(),
            host_ss,
        )
    }
}

/// The two legs' body sub-witness values: the pair the body-face line reports and
/// [`Mtp78Evidence::check`] judges.
#[derive(Clone, PartialEq, Debug)]
pub struct Mtp78BodyFacePair {
    /// The device leg's ten values, read back from the execution that ran the body.
    pub device: Mtp78BodyFaceVectors,
    /// The device-order-exact host leg's ten values, from its own step surface.
    pub host: Mtp78BodyFaceVectors,
}

impl Mtp78BodyFacePair {
    /// The two legs' digests.
    pub fn digests(&self) -> (Mtp78BodyFaceDigests, Mtp78BodyFaceDigests) {
        (self.device.digests(), self.host.digests())
    }

    /// Whether the two index sets are exactly the same set (never a numeric comparison).
    pub fn indexer_match(&self) -> bool {
        self.device.index_topk == self.host.index_topk
    }

    /// Whether the two router selections name the same experts in the same selection order.
    /// An index list has no numeric tolerance: the ids either match or the routing differs.
    pub fn routing_match(&self) -> bool {
        self.device.routing_indices == self.host.routing_indices
    }

    /// One component's `max_rel_err`, or `Ok(None)` for the exactly-compared `indexer` and
    /// `routing` index lists.
    pub fn rel_err(&self, name: &str) -> Result<Option<f32>> {
        let pair = match name {
            "attention" => (&self.device.attention, &self.host.attention),
            "moe_input" => (&self.device.moe_input, &self.host.moe_input),
            "routing" => (&self.device.routing_weights, &self.host.routing_weights),
            "routed" => (&self.device.routed, &self.host.routed),
            "shared" => (&self.device.shared, &self.host.shared),
            "moe_out" => (&self.device.moe_out, &self.host.moe_out),
            "residual" => (&self.device.residual, &self.host.residual),
            "norm_input" => (&self.device.norm_input, &self.host.norm_input),
            "normed" => (&self.device.normed, &self.host.normed),
            "indexer" => return Ok(None),
            other => {
                return Err(Error::new(format!(
                    "mtp78-device: '{other}' is not a layer-78 body-face component; the ten are \
                     {}",
                    MTP78_BODY_FACE_COMPONENTS.join("/")
                )))
            }
        };
        max_rel_err(pair.0, pair.1).map(Some).map_err(|e| {
            Error::new(format!(
                "mtp78-device: the body-face '{name}' pair cannot be compared: {e}"
            ))
        })
    }

    /// The first component (in the canonical order) whose pair is out of the documented
    /// tolerance, or `None` when all nine are within it.
    ///
    /// `indexer` is compared as a set and `routing`'s ids as a list (both exact); every
    /// numeric component is compared against [`body_face_tol`] -- the single source of the
    /// per-component split. A length mismatch is a named refusal, never a silent skip.
    ///
    /// The aggregated `normed` face is deliberately **not** in this scan: since the
    /// exact-math rebuild it has no band, so an out-of-band `normed` does not exist and a
    /// non-bitwise aggregate is not a hard failure either -- the judge classifies it as
    /// `MIMO26F-E5_TOLERANCE` on the judged pair (`normed_bitwise=`), never as `OK` and
    /// never as a `check()` refusal. Its residue stays visible as `normed_host_rel_err=`.
    pub fn first_divergence(&self) -> Result<Option<&'static str>> {
        for name in MTP78_BODY_FACE_COMPONENTS {
            if name == "normed" {
                continue;
            }
            match name {
                "indexer" => {
                    if !self.indexer_match() {
                        return Ok(Some("indexer"));
                    }
                }
                "routing" => {
                    // The selection is exact on the ids; the weights paired with it are
                    // numeric. Either one out of order names `routing`.
                    if !self.routing_match() {
                        return Ok(Some("routing"));
                    }
                    let err = self.rel_err("routing")?.ok_or_else(|| {
                        Error::new(
                            "mtp78-device: the body-face 'routing' pair has no weights deviation \
                             value",
                        )
                    })?;
                    if err > body_face_tol("routing") {
                        return Ok(Some("routing"));
                    }
                }
                _ => {
                    let err = self.rel_err(name)?.ok_or_else(|| {
                        Error::new(format!(
                            "mtp78-device: the body-face '{name}' pair has no deviation value"
                        ))
                    })?;
                    if err > body_face_tol(name) {
                        return Ok(Some(name));
                    }
                }
            }
        }
        Ok(None)
    }

    /// One component's **bitwise** verdict: whether both legs' digests hash the same bytes.
    ///
    /// This is a fact read off the two digests, never a self-declaration: `digest_f32` is
    /// the SHA-256 of the little-endian bit patterns, so equal digests are equal bytes
    /// (the meaning of "bitwise" here). `Ok(None)` for the components that have
    /// no such field (`indexer` is a set, `routing` pairs ids with numeric weights).
    pub fn bitwise(&self, name: &str) -> Result<Option<bool>> {
        if !MTP78_BODY_FACE_BITWISE_COMPONENTS.contains(&name) {
            return Ok(None);
        }
        let (dev, host) = self.digests();
        let pick = |digests: &Mtp78BodyFaceDigests| -> Option<String> {
            digests
                .components()
                .iter()
                .find(|(c, _)| *c == name)
                .map(|(_, v)| v.to_string())
        };
        let d = pick(&dev).ok_or_else(|| {
            Error::new(format!(
                "mtp78-device: the body face has no '{name}' device digest to compare"
            ))
        })?;
        let h = pick(&host).ok_or_else(|| {
            Error::new(format!(
                "mtp78-device: the body face has no '{name}' host digest to compare"
            ))
        })?;
        Ok(Some(d == h))
    }

    /// The component deviations as the line prints them, in the canonical order.
    fn rel_err_field(&self, name: &str) -> String {
        match self.rel_err(name) {            Ok(Some(err)) => format!("{err:e}"),
            Ok(None) => "n/a".to_string(),
            Err(_) => "length_mismatch".to_string(),
        }
    }

    /// A `yes`/`no` bitwise verdict as the line prints it.
    fn bitwise_field(&self, name: &str) -> &'static str {
        match self.bitwise(name) {
            Ok(Some(true)) => "yes",
            Ok(Some(false)) => "no",
            _ => "n/a",
        }
    }

    /// The `mimo26f-p5a2-mtp78-body-face` detail line: the ten sub-witnesses per leg, the
    /// per-component deviation, the tolerance and the first divergence the deviations
    /// themselves imply.
    ///
    /// The aggregated `normed` face carries **no band** (exact-math rebuild): the line
    /// prints the two device digests (`normed_dev_sha` / `normed_ref_sha`), the bitwise
    /// verdict the two imply (`normed_bitwise=`) and the host leg's residue as a reported
    /// number (`normed_host_rel_err=`). Without a device-reference digest the honest answer
    /// is `normed_ref_sha=none normed_bitwise=no`, which the judge reds: a lane that did not
    /// run the reference arm cannot claim the bitwise verdict.
    pub fn line(&self) -> String {
        self.line_with_ref(None)
    }

    /// [`Self::line`] with the device reference TU's `normed` digest supplied.
    ///
    /// `normed_ref_sha` must be the reference device vector's
    /// [`crate::mtp_head::digest16_f32`] rendering (16 lowercase hex), the same primitive as
    /// `normed_dev_sha`; the judged line's [`Mtp78Evidence::check`] refuses any other width,
    /// and this line's bitwise verdict is the exact string equality of the two.
    pub fn line_with_ref(&self, normed_ref_sha: Option<&str>) -> String {
        let (dev, host) = self.digests();
        let first = match self.first_divergence() {
            Ok(Some(name)) => name,
            Ok(None) => "none",
            Err(_) => "length_mismatch",
        };
        let ref_sha = normed_ref_sha.unwrap_or("none");
        let normed_bitwise = normed_ref_sha.map(|r| r == dev.normed_sha).unwrap_or(false);
        format!(
            "mimo26f-p5a2-mtp78-body-face detail \
             device_attention_sha={} device_indexer_sha={} device_moe_input_sha={} \
             device_routing_sha={} device_routed_sha={} device_shared_sha={} \
             device_moe_out_sha={} device_residual_sha={} device_norm_input_sha={} \
             normed_dev_sha={} normed_ref_sha={} normed_bitwise={} \
             host_attention_sha={} host_indexer_sha={} host_moe_input_sha={} \
             host_routing_sha={} host_routed_sha={} host_shared_sha={} \
             host_moe_out_sha={} host_residual_sha={} host_norm_input_sha={} \
             host_normed_sha={} \
             attention_rel_err={} indexer_match={} moe_input_rel_err={} routing_match={} \
             routing_weights_rel_err={} routed_rel_err={} shared_rel_err={} \
             moe_out_rel_err={} residual_rel_err={} norm_input_rel_err={} \
             normed_host_rel_err={} \
             shared_bitwise={} moe_out_bitwise={} norm_input_bitwise={} \
             body_tol={:e} first_diverging={}",
            dev.attention_sha,
            dev.indexer_sha,
            dev.moe_input_sha,
            dev.routing_sha,
            dev.routed_sha,
            dev.shared_sha,
            dev.moe_out_sha,
            dev.residual_sha,
            dev.norm_input_sha,
            dev.normed_sha,
            ref_sha,
            if normed_bitwise { "yes" } else { "no" },
            host.attention_sha,
            host.indexer_sha,
            host.moe_input_sha,
            host.routing_sha,
            host.routed_sha,
            host.shared_sha,
            host.moe_out_sha,
            host.residual_sha,
            host.norm_input_sha,
            host.normed_sha,
            self.rel_err_field("attention"),
            if self.indexer_match() { "yes" } else { "no" },
            self.rel_err_field("moe_input"),
            if self.routing_match() { "yes" } else { "no" },
            self.rel_err_field("routing"),
            self.rel_err_field("routed"),
            self.rel_err_field("shared"),
            self.rel_err_field("moe_out"),
            self.rel_err_field("residual"),
            self.rel_err_field("norm_input"),
            self.rel_err_field("normed"),
            self.bitwise_field("shared"),
            self.bitwise_field("moe_out"),
            self.bitwise_field("norm_input"),
            MTP78_MATH_EQ_TOL,
            first,
        )
    }

    /// The localisation note a FAIL message appends: which component is first and by how
    /// much, with the two digests of every component so the next lease reads the whole
    /// bisect off one line.
    pub fn divergence_note(&self) -> String {
        let (dev, host) = self.digests();
        let mut parts = Vec::new();
        for (name, dev_sha) in dev.components() {
            let host_sha = host
                .components()
                .iter()
                .find(|(c, _)| *c == name)
                .map(|(_, v)| *v)
                .unwrap_or("");
            let value = match name {
                "indexer" => {
                    if self.indexer_match() {
                        "match".to_string()
                    } else {
                        "differ".to_string()
                    }
                }
                "routing" => {
                    if self.routing_match() {
                        format!("ids=match weights_rel_err={}", self.rel_err_field(name))
                    } else {
                        format!("ids=differ weights_rel_err={}", self.rel_err_field(name))
                    }
                }
                _ => format!("rel_err={}", self.rel_err_field(name)),
            };
            parts.push(format!(
                "{name} {value} (device={dev_sha} host={host_sha})"
            ));
        }
        let first = match self.first_divergence() {
            Ok(Some(name)) => name,
            Ok(None) => "none",
            Err(_) => "length_mismatch",
        };
        format!(
            "first_diverging={first} body_tol={:e}; {} (the normed face has no band: it is \
             judged bitwise against the device reference, with the host residue reported as \
             normed_host_rel_err)",
            MTP78_MATH_EQ_TOL,
            parts.join("; ")
        )
    }

    /// Bind the body face to the judged `normed` pair: the face's `normed` component is the
    /// same quantity as the judged `normed_sha` pair, so a witness paired with an unrelated
    /// digest is refused by name.
    pub fn check_binding(
        &self,
        device_normed_sha: &str,
        host_normed_sha: &str,
    ) -> Result<()> {
        let (dev, host) = self.digests();
        if dev.normed_sha != device_normed_sha || host.normed_sha != host_normed_sha {
            return Err(Error::new(format!(
                "mtp78-device: the body-face normed digests do not hash to the judged pair \
                 (face device={} host={}; judged device={device_normed_sha} \
                 host={host_normed_sha}); the body-face witness cannot be paired with an \
                 unrelated normed digest",
                dev.normed_sha, host.normed_sha
            )));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// The input face's sub-digest witnesses
// ---------------------------------------------------------------------------
//
// The judged `layer_input_sha` pair is a single bit. When it is not bitwise equal the
// one digest says *that* the device order and the device-order host leg disagree, never
// *which* half of the `[enorm(masked embeds), hnorm(prev_hidden)]` input face produced
// the divergence. These six sub-digests are that localisation: the raw embedding row,
// the position-0-masked row the norm was handed, the consumed post-final-norm hidden,
// the two norm outputs and the `eh_proj` concatenation, each digested independently on
// both legs.
//
// Every one of those quantities is on the `DeviceOrderExact` ancestry of `layer_input`:
// the raw row and the hidden are data, the norms are
// `rms_norm_device_order`, and the concatenation is a layout. So the whole face must be
// bitwise equal on an OK lane, and a divergence here is a named refusal, not a tolerance
// band (MATH-EQ does not apply to it).

/// The six input-face quantities, in the order the bisect must read them: the first one
/// that differs is the half that is wrong.
pub const MTP78_INPUT_FACE_COMPONENTS: [&str; 6] = [
    "embeds",
    "masked",
    "prev_hidden",
    "enorm_out",
    "hnorm_out",
    "cat",
];

/// One leg's six input-face sub-digests, each the digest of the exact f32 vector that leg
/// read, masked or computed, plus the finer `enorm` operand witness.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Mtp78InputFaceDigests {
    /// The accepted token's raw embedding row (before the position-0 mask).
    pub embeds_sha: String,
    /// The row the `Enorm` RMSNorm was handed (after the position-0 mask).
    pub masked_sha: String,
    /// The post-final-norm hidden the step consumed (the `prev_hidden` half's input).
    pub prev_hidden_sha: String,
    /// `enorm`'s output (the `e` half of the concatenation).
    pub enorm_out_sha: String,
    /// `hnorm`'s output (the `h` half of the concatenation).
    pub hnorm_out_sha: String,
    /// The concatenation the `eh_proj` GEMV consumed (`e` first).
    pub cat_sha: String,
    /// The operands the `enorm` call actually consumed, one level finer than
    /// `enorm_out_sha`: input row, weight values/dtype/count, eps, width and the pre-sqrt
    /// sum of squares. `enorm_out` differing while `masked` is equal leaves exactly these;
    /// this field names which one is the wrong side.
    pub enorm: Mtp78EnormOperands,
}

impl Mtp78InputFaceDigests {
    /// Digest the six input-face values of one completed host step.
    pub fn of_host_step(step: &Mtp78Step) -> Self {
        Self {
            embeds_sha: digest_f32(&step.embedding_row),
            masked_sha: digest_f32(&step.enorm_input),
            prev_hidden_sha: digest_f32(&step.previous_hidden),
            enorm_out_sha: digest_f32(&step.e_norm),
            hnorm_out_sha: digest_f32(&step.h_norm),
            cat_sha: digest_f32(&step.eh_proj_cat),
            enorm: step.enorm_operands.clone(),
        }
    }

    /// The six digests as `(component name, value)` in [`MTP78_INPUT_FACE_COMPONENTS`]
    /// order.
    pub fn components(&self) -> [(&'static str, &str); 6] {
        [
            ("embeds", self.embeds_sha.as_str()),
            ("masked", self.masked_sha.as_str()),
            ("prev_hidden", self.prev_hidden_sha.as_str()),
            ("enorm_out", self.enorm_out_sha.as_str()),
            ("hnorm_out", self.hnorm_out_sha.as_str()),
            ("cat", self.cat_sha.as_str()),
        ]
    }
}

/// The two legs' input-face sub-digests, side by side.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Mtp78InputFacePair {
    /// The device leg's six sub-digests.
    pub device: Mtp78InputFaceDigests,
    /// The host leg's six sub-digests.
    pub host: Mtp78InputFaceDigests,
}

impl Mtp78InputFacePair {
    /// The first input-face component whose device and host digests differ, in
    /// [`MTP78_INPUT_FACE_COMPONENTS`] order, or `None` when the whole face is bitwise
    /// equal.
    pub fn first_divergence(&self) -> Option<&'static str> {
        let device = self.device.components();
        let host = self.host.components();
        for (i, (name, dev)) in device.iter().enumerate() {
            if *dev != host[i].1 || dev.is_empty() {
                return Some(name);
            }
        }
        None
    }

    /// The first `enorm` **operand** that differs between the legs, or `None` when every
    /// operand (input row, weight values and their source dtype, eps, width, pre-sqrt sum of
    /// squares) is identical. `None` with a differing `enorm_out` means the operands agree
    /// and the divergence is the norm reduction arithmetic itself.
    ///
    /// The dtype is compared first because that is the historical defect class: a BF16 slot
    /// widened on one leg and read as f32 on the other gives exactly "same input, different
    /// output" and would otherwise be invisible in every downstream digest.
    pub fn enorm_operand_divergence(&self) -> Option<&'static str> {
        let device = &self.device.enorm;
        let host = &self.host.enorm;
        if device.weight_source != host.weight_source {
            return Some("enorm_dtype");
        }
        if device.width != host.width || device.weight_elems != host.weight_elems {
            return Some("enorm_width");
        }
        if device.weight_sha != host.weight_sha {
            return Some("enorm_weight");
        }
        if device.eps_bits != host.eps_bits {
            return Some("enorm_eps");
        }
        if device.sum_squares_bits != host.sum_squares_bits {
            return Some("enorm_ss");
        }
        if device.input_sha != host.input_sha {
            return Some("enorm_input");
        }
        None
    }

    /// The operand the `enorm` divergence is localised to: `Some(name)` when the first
    /// differing input-face component is `enorm_out`, `None` when the divergence starts
    /// earlier (so `enorm` is a consequence, not the cause) or there is none. When
    /// `enorm_out` differs and every operand matches, this names `enorm_reduction`: the two
    /// legs ran the same norm arithmetic over the same operands and still disagree, which is
    /// a kernel-vs-mirror reduction issue rather than an operand read.
    pub fn enorm_operand_name(&self) -> Option<&'static str> {
        if self.first_divergence() != Some("enorm_out") {
            return None;
        }
        Some(self.enorm_operand_divergence().unwrap_or("enorm_reduction"))
    }

    /// The `mimo26f-p5a2-mtp78-input-face` detail line the `e5` judge consumes.
    ///
    /// Both legs' six sub-digests are printed verbatim plus `first_diverging=`, the named
    /// first component (or `none`), plus the `enorm` operand witness (`enorm_operand=` names
    /// `enorm_weight` / `enorm_dtype` / `enorm_eps` / `enorm_width` / `enorm_ss` /
    /// `enorm_input` / `enorm_reduction`). The judge recomputes both names from the printed
    /// numbers, so a line that claims a localisation its own numbers contradict goes red.
    /// The sum of squares and mean are printed as exact f32 bit patterns (`ss`/`mean`) so
    /// the comparison is bitwise.
    pub fn line(&self) -> String {
        let first = self.first_divergence().unwrap_or("none");
        let operand = self.enorm_operand_name().unwrap_or("none");
        let d = &self.device.enorm;
        let h = &self.host.enorm;
        format!(
            "mimo26f-p5a2-mtp78-input-face detail \
             device_embeds_sha={} device_masked_sha={} device_prev_hidden_sha={} \
             device_enorm_out_sha={} device_hnorm_out_sha={} device_cat_sha={} \
             host_embeds_sha={} host_masked_sha={} host_prev_hidden_sha={} \
             host_enorm_out_sha={} host_hnorm_out_sha={} host_cat_sha={} \
             device_enorm_input_sha={} device_enorm_weight_sha={} \
             device_enorm_weight_elems={} device_enorm_weight_source={} \
             device_enorm_eps={:e} device_enorm_width={} device_enorm_ss={} \
             device_enorm_mean={} \
             host_enorm_input_sha={} host_enorm_weight_sha={} \
             host_enorm_weight_elems={} host_enorm_weight_source={} \
             host_enorm_eps={:e} host_enorm_width={} host_enorm_ss={} \
             host_enorm_mean={} \
             first_diverging={first} enorm_operand={operand}",
            self.device.embeds_sha,
            self.device.masked_sha,
            self.device.prev_hidden_sha,
            self.device.enorm_out_sha,
            self.device.hnorm_out_sha,
            self.device.cat_sha,
            self.host.embeds_sha,
            self.host.masked_sha,
            self.host.prev_hidden_sha,
            self.host.enorm_out_sha,
            self.host.hnorm_out_sha,
            self.host.cat_sha,
            d.input_sha,
            d.weight_sha,
            d.weight_elems,
            d.weight_source,
            d.eps(),
            d.width,
            f32_hex(d.sum_squares()),
            f32_hex(d.mean()),
            h.input_sha,
            h.weight_sha,
            h.weight_elems,
            h.weight_source,
            h.eps(),
            h.width,
            f32_hex(h.sum_squares()),
            f32_hex(h.mean()),
        )
    }

    /// The bisect sentence a `layer_input` mismatch appends to its refusal: which half is
    /// wrong, or that every half is bitwise equal so the `eh_proj` GEMV itself is the
    /// divergence. An `enorm_out` divergence is refined to the operand the witness names.
    pub fn divergence_note(&self) -> String {
        match self.first_divergence() {
            Some("enorm_out") => {
                let operand = self.enorm_operand_name().unwrap_or("enorm_reduction");
                let d = &self.device.enorm;
                let h = &self.host.enorm;
                let detail = format!(
                    "device(input_sha={} weight_sha={} elems={} source={} eps={:e} width={} ss={} \
                     mean={}) host(input_sha={} weight_sha={} elems={} source={} eps={:e} \
                     width={} ss={} mean={})",
                    d.input_sha,
                    d.weight_sha,
                    d.weight_elems,
                    d.weight_source,
                    d.eps(),
                    d.width,
                    f32_hex(d.sum_squares()),
                    f32_hex(d.mean()),
                    h.input_sha,
                    h.weight_sha,
                    h.weight_elems,
                    h.weight_source,
                    h.eps(),
                    h.width,
                    f32_hex(h.sum_squares()),
                    f32_hex(h.mean()),
                );
                if operand == "enorm_reduction" {
                    format!(
                        "the input face bisect names the first diverging component 'enorm_out' \
                         (order: {}); the enorm operands are identical on both legs (input row, \
                         weight values, weight source dtype, width, eps and pre-sqrt sum of \
                         squares), so the divergence is the norm reduction arithmetic itself \
                         ('enorm_reduction'), not an operand read [{detail}]",
                        MTP78_INPUT_FACE_COMPONENTS.join(">")
                    )
                } else {
                    format!(
                        "the input face bisect names the first diverging component 'enorm_out' \
                         (order: {}); the enorm operand witness names the wrong side \
                         '{operand}' (input row, weight values, weight source dtype, width, eps \
                         and pre-sqrt sum of squares are compared per leg) [{detail}]",
                        MTP78_INPUT_FACE_COMPONENTS.join(">")
                    )
                }
            }
            Some(name) => format!(
                "the input face bisect names the first diverging component '{name}' \
                 (order: {}); that half differs before the eh_proj GEMV, so the divergence is \
                 in the {name} producer, not in the GEMV",
                MTP78_INPUT_FACE_COMPONENTS.join(">")
            ),
            None => format!(
                "every one of the six input-face sub-digests is bitwise equal ({}), so the \
                 divergence is downstream of the concatenation: the eh_proj GEMV itself \
                 (weight bytes, widen, or reduction) is the wrong side",
                MTP78_INPUT_FACE_COMPONENTS.join(">")
            ),
        }
    }

    /// Bind the pair to the judged `prev_hidden` digests it must witness: the sub-digest
    /// of the consumed hidden is the same quantity the judged pair hashes, so a witness
    /// carried with an unrelated hidden is refused rather than read as localisation.
    pub fn check_binding(
        &self,
        device_prev_hidden_sha: &str,
        host_prev_hidden_sha: &str,
    ) -> Result<()> {
        if self.device.prev_hidden_sha != device_prev_hidden_sha
            || self.host.prev_hidden_sha != host_prev_hidden_sha
        {
            return Err(Error::new(format!(
                "mtp78-device: the input-face witness carries prev_hidden digests that do not \
                 match the judged prev_hidden pair (witness device={} host={}, judged device={} \
                 host={}); a witness cannot be paired with an unrelated hidden",
                self.device.prev_hidden_sha,
                self.host.prev_hidden_sha,
                device_prev_hidden_sha,
                host_prev_hidden_sha
            )));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// The `enorm` device probe (additive diagnostic; inert unless requested)
// ---------------------------------------------------------------------------
//
// The input-face operand witness records the operands **handed** to the `enorm` entry,
// recomputed on the host. It therefore cannot distinguish "the kernel ran a different
// reduction" from "the kernel read different bytes": both look identical in a
// host-recomputed witness. This probe adds the missing device side. The input row and the
// output are read back from the very buffers the launch used, and the pre-sqrt sum of
// squares is read back from the kernel itself (the additive `mimo26f_rms_norm_probe` tap in
// `mimo26f-kernels/cuda/mimo26f_norm.cu`). Nothing here runs unless the caller enables it
// ([`Mtp78EntryTable::with_enorm_probe`]), so the product path, the judged lane and its
// traffic are unchanged by this diagnostic.

// ---------------------------------------------------------------------------
// The probe's buffer binding and stream ordering, as a recorded protocol
// ---------------------------------------------------------------------------
//
// The launch goes to the entry's `Stream::new_nonblocking()`, while `DeviceBuf::read` copies
// on the calling thread's per-thread default stream and synchronises only that one. A
// non-blocking stream has no implicit ordering with the per-thread default stream
// (`forward_device::fence_kernel_writes` documents the same defect class from an earlier
// 1M-KV run, where the read copied a stale bit pattern), so a readback issued right after the
// launch can copy the buffer's pre-launch contents -- here the sentinel poison. The protocol
// below is recorded on the real path and judged before the probe is bound, so "the readback
// read the buffer the kernel wrote, after a fence" is an identity the lane checks rather than
// a comment.

/// One recorded step of the `enorm` probe's readback protocol, carrying the device-buffer
/// identity (`DeviceBuf::ptr()`) it acted on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EnormProbeStep {
    /// The output row was sentinel-poisoned, before the launch and on the launch's own buffer.
    Poison { out: usize },
    /// The kernel was launched over the output buffer and the f32 weight buffer.
    Launch { out: usize, weight: usize },
    /// An ordering event recorded on the launching stream was waited for on the host.
    Fence,
    /// The output row and the weight row were read back.
    Readback { out: usize, weight: usize },
}

/// What a recorded protocol log proves about the probe's binding. Every field is derived from
/// the log by [`check_enorm_probe_protocol`], never typed in by hand.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Mtp78EnormProbeBinding {
    /// The poison was applied before the launch and to the launch's own output buffer.
    pub poison_before_launch: bool,
    /// An ordering event for the launching stream was waited for before the D2H copy.
    pub fence_before_readback: bool,
    /// The output readback reads the very buffer the launch was handed.
    pub out_readback_is_launch_buffer: bool,
    /// The weight readback reads the very buffer the launch consumed.
    pub weight_readback_is_launch_buffer: bool,
}

impl Mtp78EnormProbeBinding {
    /// `launch` when the output readback reads the launched buffer, `copy` otherwise.
    pub fn out_binding(&self) -> &'static str {
        if self.out_readback_is_launch_buffer {
            "launch"
        } else {
            "copy"
        }
    }

    /// `launch` when the weight readback reads the launched buffer, `copy` otherwise.
    pub fn weight_binding(&self) -> &'static str {
        if self.weight_readback_is_launch_buffer {
            "launch"
        } else {
            "copy"
        }
    }

    /// `pre_launch` when the poison preceded the launch, `post_launch` otherwise.
    pub fn poison_order(&self) -> &'static str {
        if self.poison_before_launch {
            "pre_launch"
        } else {
            "post_launch"
        }
    }

    /// `pre_readback` when the fence preceded the D2H copy, `post_readback` otherwise.
    pub fn fence_order(&self) -> &'static str {
        if self.fence_before_readback {
            "pre_readback"
        } else {
            "post_readback"
        }
    }
}

/// Judge a recorded `enorm` probe protocol log: the required order is
/// `poison -> launch -> fence -> readback`, the poison and the readback must act on the very
/// output buffer the launch was handed, and the weight readback must read the very buffer the
/// launch consumed.
///
/// Every refusal names the defect, so a tampered or mis-wired probe cannot report numbers:
/// * a poison after the launch cannot separate an unwritten field from a zero one;
/// * a readback from another buffer digests bytes the kernel never wrote;
/// * a D2H copy before the ordering fence races the kernel (the live sentinel reading).
pub fn check_enorm_probe_protocol(
    log: &[EnormProbeStep],
) -> Result<Mtp78EnormProbeBinding> {
    let poison = match log.first() {
        Some(EnormProbeStep::Poison { out }) => *out,
        _ => {
            return Err(Error::new(
                "mtp78-device: the enorm probe's protocol log does not open with the output \
                 poison; a probe that never poisoned the row cannot tell an unwritten field \
                 from a genuine zero",
            ))
        }
    };
    let (launch_out, launch_weight) = match log.get(1) {
        Some(EnormProbeStep::Launch { out, weight }) => (*out, *weight),
        _ => {
            return Err(Error::new(
                "mtp78-device: the enorm probe's protocol log has no launch after the poison; \
                 the poison, the launch and the readback must be the same buffered call",
            ))
        }
    };
    if !matches!(log.get(2), Some(EnormProbeStep::Fence)) {
        return Err(Error::new(
            "mtp78-device: the enorm probe's readback is not preceded by an ordering fence on \
             the launching stream; the D2H copy races the kernel (a non-blocking stream has no \
             implicit ordering with the per-thread default stream), so the readback can copy \
             the pre-launch sentinel instead of the kernel's row",
        ));
    }
    let (read_out, read_weight) = match log.get(3) {
        Some(EnormProbeStep::Readback { out, weight }) => (*out, *weight),
        _ => {
            return Err(Error::new(
                "mtp78-device: the enorm probe's protocol log does not close with one readback \
                 of the output and weight rows",
            ))
        }
    };
    if log.len() != 4 {
        return Err(Error::new(format!(
            "mtp78-device: the enorm probe's protocol log carries {} step(s), but the protocol \
             is exactly poison -> launch -> fence -> readback",
            log.len()
        )));
    }
    if poison != launch_out {
        return Err(Error::new(format!(
            "mtp78-device: the enorm probe poisoned the buffer at 0x{poison:x} but launched \
             over the output buffer at 0x{launch_out:x}; the sentinel is not in the row the \
             kernel overwrites, so it witnesses nothing"
        )));
    }
    if read_out != launch_out {
        return Err(Error::new(format!(
            "mtp78-device: the enorm probe launched over the output buffer at 0x{launch_out:x} \
             but read the row back from 0x{read_out:x}; the readback is not the buffer the \
             kernel wrote, so its digest is not a result"
        )));
    }
    if read_weight != launch_weight {
        return Err(Error::new(format!(
            "mtp78-device: the enorm probe launched over the weight buffer at \
             0x{launch_weight:x} but read the weight back from 0x{read_weight:x}; the weight \
             readback is not the buffer the kernel consumed"
        )));
    }
    Ok(Mtp78EnormProbeBinding {
        poison_before_launch: true,
        fence_before_readback: true,
        out_readback_is_launch_buffer: true,
        weight_readback_is_launch_buffer: true,
    })
}

/// The device-side readbacks one probed `enorm` call produced, before the host side is
/// bound to them.
#[derive(Clone, PartialEq, Debug)]
pub struct Mtp78EnormProbeReadback {
    /// The input row read back from the device buffer the kernel was launched over.
    pub device_in: Vec<f32>,
    /// The output row read back from the device output buffer.
    pub device_out: Vec<f32>,
    /// The pre-sqrt sum of squares the kernel itself reduced (the additive tap).
    pub device_ss: f32,
    /// The weight row read back from the very buffer the kernel was launched over.
    ///
    /// The sum of squares is a function of the input row only, so it cannot witness the
    /// weight operand at all; on an all-zero row it is `+0` on every leg regardless of the
    /// weight. Reading the weight back is what lets the probe attribute a divergence on a
    /// zero row (where the output is the weight's own sign pattern) to the operand instead
    /// of misattributing it to the reduction.
    pub device_weight: Vec<f32>,
    /// The width the kernel was launched with.
    pub device_width: usize,
    /// The eps the kernel was launched with.
    pub device_eps: f32,
    /// The row the entry intended to hand the kernel (the host-built activation).
    pub intended_row: Vec<f32>,
    /// The recorded poison -> launch -> fence -> readback protocol, with the device-buffer
    /// identity each step acted on. [`build_mtp78_enorm_probe`] judges it before binding the
    /// host side, so the readback cannot be reported unless it provably read the launched
    /// buffer after a fence.
    pub protocol: Vec<EnormProbeStep>,
}

/// The judged `enorm` device probe: one probed device call's readbacks paired with the host
/// leg's own operands and output.
///
/// `claim()` is a pure function of the printed numbers, so the judge can recompute it from
/// the line alone. `operand` means the device read data (row / width / eps / sum of squares)
/// that differs from the host's, i.e. the kernel consumed something other than the intended
/// operands. `reduction` means the operands agree yet the outputs differ, i.e. the two
/// reductions genuinely differ. `consistent` means the probed call matched the host leg.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Mtp78EnormProbe {
    /// Digest of the input row read back from the device buffer the kernel consumed.
    pub device_in_sha: String,
    /// Digest of the output row read back from the device output buffer.
    pub device_out_sha: String,
    /// The device-computed pre-sqrt sum of squares, as its exact f32 bit pattern.
    pub device_ss_bits: u32,
    /// The row the entry intended to hand the kernel (the host-built activation).
    pub intended_row_sha: String,
    /// The row the kernel is established to have read (the device input readback). Equal to
    /// `device_in_sha` by construction; a line where they differ is self-contradictory.
    pub effective_row_sha: String,
    /// The width the kernel received.
    pub device_width: usize,
    /// The eps the kernel received, as its exact f32 bit pattern.
    pub device_eps_bits: u32,
    /// The host leg's `enorm` input digest.
    pub host_in_sha: String,
    /// The host leg's `enorm` output digest.
    pub host_out_sha: String,
    /// The host leg's mirror pre-sqrt sum of squares, as its exact f32 bit pattern.
    pub host_ss_bits: u32,
    /// The width the host leg's mirror divided by.
    pub host_width: usize,
    /// The eps the host leg's mirror used, as its exact f32 bit pattern.
    pub host_eps_bits: u32,
    /// The host mirror re-run over the **device-read** row with the device width and eps:
    /// `device_ss_bits != mirror_ss_bits` while the row and geometry agree is the decisive
    /// "the kernel's reduction is not the mirror" reading.
    pub mirror_ss_bits: u32,
    /// Digest of the weight row read back from the device buffer the kernel consumed.
    pub device_weight_sha: String,
    /// Digest of the f32 weight values the host leg's mirror consumed.
    pub host_weight_sha: String,
    /// How many f32 weight values the device consumed.
    pub device_weight_elems: usize,
    /// How many f32 weight values the host leg's mirror consumed.
    pub host_weight_elems: usize,
    /// True when every input-row element is a zero (`+0` or `-0`). A zero row makes the
    /// sum-of-squares comparison vacuous (`+0 == +0` on every leg) and forces the output to
    /// be the weight's sign pattern, so the probe must not read a `reduction` verdict off it.
    pub zero_row: bool,
    /// True when the device output readback still carries the launch NaN sentinel, i.e. the
    /// kernel never wrote (some of) it. A digest taken over such a buffer is an unpopulated
    /// field, not a result, so [`Self::check`] refuses it by name.
    pub device_out_never_written: bool,
    /// What the recorded protocol log proves about the probe's buffer binding and stream
    /// ordering (see [`check_enorm_probe_protocol`]). Printed so the judge can refuse a line
    /// whose readback is not the launched buffer, or whose poison followed the launch, or
    /// whose D2H copy was not fenced behind the kernel.
    pub binding: Mtp78EnormProbeBinding,
}

impl Mtp78EnormProbe {
    /// The device read row and the intended row are the same bytes.
    pub fn row_agrees(&self) -> bool {
        self.effective_row_sha == self.intended_row_sha
    }

    /// The device-read row is the host leg's input row.
    pub fn input_agrees(&self) -> bool {
        self.device_in_sha == self.host_in_sha
    }

    /// The device-computed sum of squares is the host mirror's.
    pub fn ss_agrees(&self) -> bool {
        self.device_ss_bits == self.host_ss_bits
    }

    /// The kernel's width and eps are the host mirror's.
    pub fn geometry_agrees(&self) -> bool {
        self.device_width == self.host_width && self.device_eps_bits == self.host_eps_bits
    }

    /// The kernel's own sum of squares is what the mirror produces over the device-read row.
    pub fn reduction_matches_mirror(&self) -> bool {
        self.device_ss_bits == self.mirror_ss_bits
    }

    /// The weight operand the device consumed is the one the host leg's mirror consumed.
    pub fn weight_agrees(&self) -> bool {
        self.device_weight_elems == self.host_weight_elems
            && self.device_weight_sha == self.host_weight_sha
    }

    /// The comparison is a zero-row one: the sum-of-squares equality is `+0 == +0` on every
    /// leg and the output can only be the weight's sign pattern, so the reduction verdict is
    /// not identifiable from these numbers.
    pub fn degenerate_zero_row(&self) -> bool {
        self.zero_row && self.device_ss_bits == 0 && self.host_ss_bits == 0
    }

    /// The recomputed diagnosis: `operand` / `reduction` / `degenerate` / `consistent`. See
    /// the type docs.
    ///
    /// `operand` now includes the weight: a divergence whose weight digests differ is an
    /// operand divergence, never a reduction one. `degenerate` is the named refusal for the
    /// zero-row case where every leg reduced `+0` and every operand agrees yet the outputs
    /// differ -- with the same zero row and the same weight the kernel and the mirror run the
    /// same expression (`__fmul_rn(__fdiv_rn(x, denom), w)` vs `(x / denom) * w`), so this
    /// can only mean the probe's own operand set is incomplete or a field was never written;
    /// it is never evidence of a different reduction.
    pub fn claim(&self) -> &'static str {
        if !(self.row_agrees()
            && self.input_agrees()
            && self.weight_agrees()
            && self.ss_agrees()
            && self.geometry_agrees())
        {
            "operand"
        } else if self.degenerate_zero_row() && self.device_out_sha != self.host_out_sha {
            "degenerate"
        } else if self.device_out_sha != self.host_out_sha {
            "reduction"
        } else {
            "consistent"
        }
    }

    /// Refuse a probe whose own numbers are self-contradictory before it is rendered.
    ///
    /// An empty digest is not evidence, and `effective_row_sha != device_in_sha` would claim
    /// that the row the kernel read is not the buffer it read, which is exactly the
    /// "probe read the wrong row" defect this diagnostic must not be able to hide.
    pub fn check(&self) -> Result<()> {
        for (name, sha) in [
            ("device_in_sha", self.device_in_sha.as_str()),
            ("device_out_sha", self.device_out_sha.as_str()),
            ("intended_row_sha", self.intended_row_sha.as_str()),
            ("effective_row_sha", self.effective_row_sha.as_str()),
            ("host_in_sha", self.host_in_sha.as_str()),
            ("host_out_sha", self.host_out_sha.as_str()),
            ("device_weight_sha", self.device_weight_sha.as_str()),
            ("host_weight_sha", self.host_weight_sha.as_str()),
        ] {
            if sha.is_empty() {
                return Err(Error::new(format!(
                    "mtp78-device: the enorm probe's {name} is empty; an unread row cannot be \
                     reported as a device readback"
                )));
            }
        }
        if self.effective_row_sha != self.device_in_sha {
            return Err(Error::new(format!(
                "mtp78-device: the enorm probe claims effective_row_sha={} but its device input \
                 readback is device_in_sha={}; the probe is not witnessing the row it read",
                self.effective_row_sha, self.device_in_sha
            )));
        }
        if self.device_width == 0 || self.host_width == 0 {
            return Err(Error::new(
                "mtp78-device: the enorm probe carries a zero width, so its reduction is \
                 undefined",
            ));
        }
        if self.device_weight_elems == 0 || self.host_weight_elems == 0 {
            return Err(Error::new(
                "mtp78-device: the enorm probe carries a zero-length weight operand, so the \
                 output cannot be attributed to an operand it never read",
            ));
        }
        // The two degenerate ways a field can look like evidence while never having been
        // written: the kernel's sum-of-squares tap and its output row. Both device buffers are
        // poisoned with a NaN sentinel before the probe launch, so an unwritten tap reads back
        // NaN (not the `+0` a genuinely zero row would give) and an unwritten output element
        // reads back NaN (not the `+0`/`-0` pattern a zero row would give). Refusing them by
        // name is what separates "genuinely zero" from "field never written".
        if self.device_ss_bits == f32::NAN.to_bits() {
            return Err(Error::new(
                "mtp78-device: the enorm probe's sum-of-squares tap still holds the launch \
                 sentinel, so the kernel never wrote it and its `+0` would be an unpopulated \
                 field rather than a measurement",
            ));
        }
        if self.device_out_never_written {
            return Err(Error::new(
                "mtp78-device: the enorm probe's output row still holds the launch sentinel, so \
                 the kernel never wrote it; an all-zero output digest here would be an \
                 unpopulated field, not a result",
            ));
        }
        // The binding and ordering the recorded protocol log proved. These are derived from
        // the log by `check_enorm_probe_protocol`, so a hand-built probe whose binding says
        // otherwise is refused here rather than rendered as if it had read the launched row.
        if !self.binding.out_readback_is_launch_buffer {
            return Err(Error::new(
                "mtp78-device: the enorm probe's output readback is not the buffer the kernel \
                 was launched over; its digest is bytes the kernel never wrote",
            ));
        }
        if !self.binding.weight_readback_is_launch_buffer {
            return Err(Error::new(
                "mtp78-device: the enorm probe's weight readback is not the buffer the kernel \
                 was launched over; its digest is not the weight operand the kernel consumed",
            ));
        }
        if !self.binding.poison_before_launch {
            return Err(Error::new(
                "mtp78-device: the enorm probe's output poison followed the launch, so the \
                 sentinel cannot separate an unwritten field from a genuine zero",
            ));
        }
        if !self.binding.fence_before_readback {
            return Err(Error::new(
                "mtp78-device: the enorm probe's readback was copied before an ordering event \
                 for the kernel's stream was waited for; the read races the kernel and can copy \
                 the pre-launch sentinel",
            ));
        }
        Ok(())
    }

    /// The `mimo26f-p5a2-mtp78-enorm-probe` detail line the `e5` judge consumes.
    pub fn line(&self) -> String {
        format!(
            "mimo26f-p5a2-mtp78-enorm-probe detail device_in_sha={} device_out_sha={} \
             device_ss_bits={} device_eps={:e} device_width={} effective_row_sha={} \
             intended_row_sha={} host_in_sha={} host_out_sha={} host_ss_bits={} host_eps={:e} \
             host_width={} mirror_ss_bits={} reduction_matches_mirror={} probe_claim={} \
             zero_row={} device_weight_sha={} host_weight_sha={} device_weight_elems={} \
             host_weight_elems={} device_out_written={} out_binding={} weight_binding={} \
             poison_order={} fence_order={}",
            self.device_in_sha,
            self.device_out_sha,
            f32_hex(f32::from_bits(self.device_ss_bits)),
            f32::from_bits(self.device_eps_bits),
            self.device_width,
            self.effective_row_sha,
            self.intended_row_sha,
            self.host_in_sha,
            self.host_out_sha,
            f32_hex(f32::from_bits(self.host_ss_bits)),
            f32::from_bits(self.host_eps_bits),
            self.host_width,
            f32_hex(f32::from_bits(self.mirror_ss_bits)),
            if self.reduction_matches_mirror() {
                "yes"
            } else {
                "no"
            },
            self.claim(),
            if self.zero_row { "yes" } else { "no" },
            self.device_weight_sha,
            self.host_weight_sha,
            self.device_weight_elems,
            self.host_weight_elems,
            if self.device_out_never_written {
                "no"
            } else {
                "yes"
            },
            self.binding.out_binding(),
            self.binding.weight_binding(),
            self.binding.poison_order(),
            self.binding.fence_order(),
        )
    }
}

/// Bind one probed device call to the host leg's operands and output.
///
/// The host side is the **device-order-exact** host leg's own operand witness
/// ([`Mtp78EnormOperands`]) and its `enorm` output, so the two sides are the same quantities
/// the judged input-face line already carries. The mirror re-run over the device-read row is
/// the probe's own cross-check: if the device read what the host intended, it must reproduce
/// the host mirror's sum of squares.
pub fn build_mtp78_enorm_probe(
    device: &Mtp78EnormProbeReadback,
    host: &Mtp78EnormOperands,
    host_out: &[f32],
) -> Result<Mtp78EnormProbe> {
    if device.device_in.len() != device.device_width {
        return Err(Error::new(format!(
            "mtp78-device: the enorm probe read back {} value(s) but the kernel ran at width \
             {}; the readback is not the row the kernel consumed",
            device.device_in.len(),
            device.device_width
        )));
    }
    if device.intended_row.len() != device.device_width {
        return Err(Error::new(format!(
            "mtp78-device: the enorm probe's intended row is {} value(s) wide but the kernel \
             ran at width {}",
            device.intended_row.len(),
            device.device_width
        )));
    }
    if device.device_weight.len() != device.device_width {
        return Err(Error::new(format!(
            "mtp78-device: the enorm probe read back {} weight value(s) but the kernel ran at \
             width {}; the weight readback is not the buffer the kernel consumed",
            device.device_weight.len(),
            device.device_width
        )));
    }
    if host_out.is_empty() {
        return Err(Error::new(
            "mtp78-device: the enorm probe needs the host leg's enorm output, but it is empty",
        ));
    }
    // An all-zero input row forces the output to be the weight's sign pattern and makes the
    // sum-of-squares comparison `+0 == +0` on every leg. The probe records that the row is
    // zero so its `claim` can refuse to read a reduction verdict off a vacuous comparison.
    let zero_row = device
        .device_in
        .iter()
        .all(|v| v.to_bits() & 0x7fff_ffff == 0);
    let device_out_never_written = device.device_out.iter().any(|v| v.is_nan());
    // The binding is judged from the recorded protocol log **before** the host side is bound:
    // a probe whose readback is not the launched buffer, whose poison followed the launch, or
    // whose D2H copy was not fenced behind the kernel is refused here, so none of its numbers
    // can be rendered as a reading.
    let binding = check_enorm_probe_protocol(&device.protocol)?;
    let mirror_ss = norm_sum_squares_device_order(&device.device_in, device.device_width)?;
    let probe = Mtp78EnormProbe {
        device_in_sha: digest_f32(&device.device_in),
        device_out_sha: digest_f32(&device.device_out),
        device_ss_bits: device.device_ss.to_bits(),
        intended_row_sha: digest_f32(&device.intended_row),
        effective_row_sha: digest_f32(&device.device_in),
        device_width: device.device_width,
        device_eps_bits: device.device_eps.to_bits(),
        host_in_sha: host.input_sha.clone(),
        host_out_sha: digest_f32(host_out),
        host_ss_bits: host.sum_squares_bits,
        host_width: host.width,
        host_eps_bits: host.eps_bits,
        mirror_ss_bits: mirror_ss.to_bits(),
        device_weight_sha: digest_f32(&device.device_weight),
        host_weight_sha: host.weight_sha.clone(),
        device_weight_elems: device.device_weight.len(),
        host_weight_elems: host.weight_elems,
        zero_row,
        device_out_never_written,
        binding,
    };
    probe.check()?;
    Ok(probe)
}

/// Refuse a printed probe whose claimed diagnosis its own numbers contradict.
pub fn check_mtp78_enorm_probe_claim(probe: &Mtp78EnormProbe, claimed: &str) -> Result<()> {
    let recomputed = probe.claim();
    if claimed != recomputed {
        return Err(Error::new(format!(
            "mtp78-device: the enorm probe claims probe_claim={claimed} but its own printed \
             numbers recompute to '{recomputed}' (device ss={} host ss={} row {} vs {}, width \
             {} vs {}, eps bits {:08x} vs {:08x}); the diagnosis is contradicted by the numbers",
            f32_hex(f32::from_bits(probe.device_ss_bits)),
            f32_hex(f32::from_bits(probe.host_ss_bits)),
            probe.effective_row_sha,
            probe.intended_row_sha,
            probe.device_width,
            probe.host_width,
            probe.device_eps_bits,
            probe.host_eps_bits
        )));
    }
    Ok(())
}

/// Check first, then render: the caller cannot print an `OK`-looking probe line for a
/// self-contradictory probe.
pub fn mtp78_enorm_probe_line(probe: &Mtp78EnormProbe) -> Result<String> {
    probe.check()?;
    Ok(probe.line())
}
///
/// The `normed` digest pair cannot be compared with a tolerance through its digests, so the
/// two f32 vectors are carried and [`max_rel_err`] is computed by product code from the
/// device leg's read-back, never self-reported. The digests stay in the evidence and are
/// bound to the vectors by [`Mtp78Evidence::check`], so a witness cannot be paired with an
/// unrelated digest.
#[derive(Clone, PartialEq, Debug)]
pub struct Mtp78MathEqWitness {
    /// The device leg's `shared_head.norm` output, read back from the device.
    pub device_normed: Vec<f32>,
    /// The host leg's `shared_head.norm` output.
    pub host_normed: Vec<f32>,
}

/// The layer-78 device step's evidence: what the `mimo26f-p5a2-mtp78` line reports.
///
/// The judged part is the digest pairs; every other field is evidence, but a
/// value that contradicts the design is a named refusal in [`Self::check`]. The pairs split
/// as follows: `layer_input` and `prev_hidden` are bitwise (their ancestry
/// is device-order exact), `normed` is MATH-EQ under the documented tolerance.
#[derive(Clone, PartialEq, Debug)]
pub struct Mtp78Evidence {
    /// The device leg's digests (the `layer_input_sha` / `normed_sha` / `prev_hidden_sha`
    /// fields).
    pub device: Mtp78LegDigests,
    /// The host twin's digests over the same weight source (the `host_*_sha` fields).
    pub host: Mtp78LegDigests,
    /// The arithmetic order the host leg ran. The judged leg requires
    /// [`ArithOrder::DeviceOrder`]; the f64 twin is the retired arm.
    pub host_arith: ArithOrder,
    /// The host leg's `normed` values (required unless the device and host digests are
    /// already equal). This witness backs the **reported** host residue
    /// `normed_host_rel_err=` only; it is never compared against a band.
    pub normed_witness: Option<Mtp78MathEqWitness>,
    /// The device reference TU's `normed` digest (`normed_ref_sha=`), captured by the same-flag
    /// reference arm. This is the **only** reference leg the bitwise verdict uses.
    ///
    /// `None` means the reference arm did not run on this lane: the line prints
    /// `normed_ref_sha=none normed_bitwise=no`, which `scripts/mimo26f/e5-accept.sh` reds
    /// (a lane cannot claim a device-vs-device bitwise face it did not measure).
    pub normed_ref: Option<String>,
    /// The `eh_proj` input layout the production path ran.
    pub cat: ConcatOrder,
    /// True when the position-0 zero mask ran inside `Enorm` (before the norm).
    pub pos0_masked: bool,
    /// True when the residual is fused inside `shared_head.norm`.
    pub residual_in_norm: bool,
    /// True when the recycled hidden is the post-norm value.
    pub recycle_post_norm: bool,
    /// True when layer 78 published its own DSA index set.
    pub indexer_own: bool,
    /// True when this step reused an index set published by step 0.
    pub skip_topk: bool,
    /// The layer-78 indexer-K cache slot ([`check_mtp78_indexer_cache_address`]).
    pub indexer_cache_slot: u32,
    /// The number of non-routed chain tensors (`33`, the single constant).
    pub tensors: usize,
    /// The number of routed-expert names declared on the chain (`1536`).
    pub experts: usize,
    /// The input face's six sub-digests per leg ([`Mtp78InputFacePair`]), when the launch
    /// captured them. They localise a `layer_input` mismatch to the one half that differs;
    /// because the whole face is `DeviceOrderExact` ancestry, the pair is judged bitwise
    /// too, and the first diverging component is named in the refusal.
    pub input_face: Option<Mtp78InputFacePair>,
    /// The layer-78 **body face**'s ten sub-witnesses per leg ([`Mtp78BodyFacePair`]), when
    /// the launch captured them. They localise a `normed` divergence to the one body
    /// component that produced it (attention / indexer / moe_input / routing / routed /
    /// shared / moe_out / residual / norm_input / normed) and are judged under the documented
    /// MATH-EQ tolerance as the `normed` pair, because every numeric component's ancestry
    /// crosses the `compute_layer` half. The aggregated `normed` component has no band
    /// (exact-math rebuild): it is judged bitwise against the device reference, and
    /// this face only localises the nine numeric components plus the reported host
    /// residue. The `indexer` top-k set and the `routing` expert ids are the exceptions: an
    /// index set/list is compared exactly.
    pub body_face: Option<Mtp78BodyFacePair>,
}

impl Mtp78Evidence {
    /// The device reference TU's `normed` digest, or `"none"` when the arm did not run.
    pub fn normed_ref_sha(&self) -> &str {
        self.normed_ref.as_deref().unwrap_or("none")
    }

    /// The `normed` face's **bitwise** verdict: the device digest equals the same-flag
    /// device reference digest, byte for byte.
    ///
    /// This is a fact read off two device digests, never a self-declaration and never a
    /// tolerance: since the exact-math rebuild the face has no band, so there is nothing
    /// between `yes` and `no`. A missing reference is `no` (the judge then reds the line).
    pub fn normed_bitwise(&self) -> bool {
        match &self.normed_ref {
            Some(reference) => !reference.is_empty() && reference == &self.device.normed_sha,
            None => false,
        }
    }

    /// The host leg's `normed` residue: `max_rel_err(device, host)`.
    ///
    /// **Reported, never judged.** There is no band, no threshold and no influence on the
    /// verdict; the number exists so "how far the host leg is" stays
    /// visible instead of being described in prose. `None` means the residue cannot be
    /// computed (a non-bitwise device/host pair with no witness), which [`Self::check`]
    /// refuses by name.
    pub fn normed_host_rel_err(&self) -> Option<f32> {
        if self.device.normed_sha == self.host.normed_sha {
            return Some(0.0);
        }
        match &self.normed_witness {
            Some(w) => max_rel_err(&w.device_normed, &w.host_normed).ok(),
            None => None,
        }
    }

    /// Check the evidence contract.
    ///
    /// The refusals are the constructive negatives of the device step's wiring: a wrong
    /// concat order, a missing pos-0 mask, an unfused residual, a pre-norm recycle, a
    /// trunk or shared indexer, a wrong tensor count, a host leg that is not device-order
    /// exact, and -- the amended judged criterion -- a mismatch in a bitwise pair or a
    /// `normed` pair outside the documented MATH-EQ tolerance.
    pub fn check(&self) -> Result<()> {
        if self.tensors != MTP78_NON_ROUTED_TENSORS {
            return Err(Error::new(format!(
                "mtp78-device: the evidence carries tensors={} but the single constant is {}",
                self.tensors, MTP78_NON_ROUTED_TENSORS
            )));
        }
        if self.cat != ConcatOrder::ENormThenHNorm {
            return Err(Error::new(format!(
                "mtp78: concat order {} is the h-first layout; the upstream layout is \
                 [enorm(e), hnorm(h)]",
                self.cat.name()
            )));
        }
        if !self.pos0_masked {
            return Err(Error::new(
                "mtp78-device: the position-0 zero mask did not run inside Enorm (pos0_masked=no)",
            ));
        }
        if !self.residual_in_norm {
            return Err(Error::new(
                "mtp78-device: the residual is not fused inside shared_head.norm \
                 (residual=post_norm)",
            ));
        }
        if !self.recycle_post_norm {
            return Err(Error::new(
                "mtp78-device: the recycled hidden is not the post-norm value (recycle=pre_norm)",
            ));
        }
        if !self.indexer_own {
            return Err(Error::new(
                "mtp78-device: layer 78 did not publish its own index set (indexer=trunk)",
            ));
        }
        if self.indexer_cache_slot == MTP_LAYER as u32 {
            return Err(Error::new(
                "mtp78-device: the layer-78 indexer cache slot is the layer number 78; the \
                 head's cache address is appended after the trunk's full-layer positions, \
                 never the layer id",
            ));
        }
        // The bitwise pairs require a device-order-exact host leg.
        if self.host_arith != ArithOrder::DeviceOrder {
            return Err(Error::new(format!(
                "mtp78-device: the host leg ran the {} arithmetic; the bitwise digest pairs \
                 require the device-order-exact host leg (gemv_device_order_f32 + \
                 rms_norm_device_order), because the f64 sequential twin can never match the \
                 f32 fmaf warp-tree kernels bit for bit",
                self.host_arith.name()
            )));
        }
        // The two pairs whose whole ancestry is device-order exact stay bitwise.
        for (name, dev, host) in [
            (
                "layer_input",
                &self.device.layer_input_sha,
                &self.host.layer_input_sha,
            ),
            (
                "prev_hidden",
                &self.device.prev_hidden_sha,
                &self.host.prev_hidden_sha,
            ),
        ] {
            if dev.is_empty() || host.is_empty() {
                return Err(Error::new(format!(
                    "mtp78-device: the {name} digest pair is incomplete (device={dev:?} \
                     host={host:?})"
                )));
            }
            if dev != host {
                // The input-face witness, when the launch captured it, names the half that
                // is wrong instead of leaving the single digest to say only "not equal".
                let note = match &self.input_face {
                    Some(face) if name == "layer_input" => {
                        face.check_binding(
                            &self.device.prev_hidden_sha,
                            &self.host.prev_hidden_sha,
                        )?;
                        format!("; {}", face.divergence_note())
                    }
                    _ => String::new(),
                };
                return Err(Error::new(format!(
                    "mtp78-device: the {name} digest pair is not bitwise equal \
                     (device={dev} host={host}); the device leg and the device-order host leg \
                     must run the same weight source byte for byte{note}"
                )));
            }
        }
        // The input face's six sub-digests are the `layer_input` pair's exact ancestry, so
        // they are judged bitwise too: a divergence is named by component rather than left
        // for the next lease to bisect by hand.
        if let Some(face) = &self.input_face {
            face.check_binding(&self.device.prev_hidden_sha, &self.host.prev_hidden_sha)?;
            if let Some(name) = face.first_divergence() {
                let dev = face
                    .device
                    .components()
                    .iter()
                    .find(|(c, _)| *c == name)
                    .map(|(_, v)| *v)
                    .unwrap_or("");
                let host = face
                    .host
                    .components()
                    .iter()
                    .find(|(c, _)| *c == name)
                    .map(|(_, v)| *v)
                    .unwrap_or("");
                return Err(Error::new(format!(
                    "mtp78-device: the input-face sub-digest '{name}' is not bitwise equal \
                     (device={dev} host={host}); the input face is device-order-exact ancestry, \
                     so MATH-EQ does not apply to it. {}",
                    face.divergence_note()
                )));
            }
        }
        // The `normed` pair crosses the MATH-EQ half; its digests may legitimately differ.
        if self.device.normed_sha.is_empty() || self.host.normed_sha.is_empty() {
            return Err(Error::new(format!(
                "mtp78-device: the normed digest pair is incomplete (device={:?} host={:?})",
                self.device.normed_sha, self.host.normed_sha
            )));
        }
        // The body face is the finer localisation of the same `normed` pair: when the launch
        // captured it, the first diverging component is named **before** the single `normed`
        // verdict, so a failing lease names the wrong side instead of leaving the next lease
        // to re-bisect the whole eight-op body by hand.
        if let Some(face) = &self.body_face {
            face.check_binding(&self.device.normed_sha, &self.host.normed_sha)?;
            if let Some(name) = face.first_divergence()? {
                let err = face.rel_err(name)?.map(|e| format!("{e:e}")).unwrap_or_else(|| {
                    "an exact index-set comparison".to_string()
                });
                return Err(Error::new(format!(
                    "mtp78-device: the layer-78 body face's first diverging component is \
                     '{name}' ({err}, tolerance {:e}); the body face bisects the \
                     compute_layer half, so '{name}' is the wrong side. {}",
                    body_face_tol(name),
                    face.divergence_note()
                )));
            }
        }
        // The `normed` face carries NO band (exact-math rebuild). Two things are still
        // required, and neither of them is a tolerance:
        //   1. the host residue must be computable, so `normed_host_rel_err=` always prints
        //      a real number (a non-bitwise device/host pair without a witness is a silent
        //      gap and is refused here);
        //   2. when a witness is carried it must hash to the digests it claims, so the
        //      reported residue cannot belong to an unrelated pair.
        // A non-bitwise device-vs-reference pair is NOT a refusal: the judge classifies it as
        // `MIMO26F-E5_TOLERANCE` at the judge, never `OK` and never a hard failure.
        if self.normed_host_rel_err().is_none() {
            return Err(Error::new(
                "mtp78-device: the normed host residue cannot be computed (the device and \
                 host digests differ and no witness was carried), so normed_host_rel_err= \
                 would have nothing to report; the normed face has no band to fall back on \
                 (it is judged bitwise against the same-flag device reference)",
            ));
        }
        if let Some(w) = &self.normed_witness {
            if digest16_f32(&w.device_normed) != self.device.normed_sha
                || digest16_f32(&w.host_normed) != self.host.normed_sha
            {
                return Err(Error::new(
                    "mtp78-device: the normed witness does not hash to the normed digests it \
                     claims",
                ));
            }
        }
        // The `normed` face is rendered as the 16-hex identity fingerprint
        // (`digest16_f32`), the same primitive `logits_sha` / `device_row_sha` use. The
        // live `20261021-181918` lane printed a 64-hex SHA-256 (`49...`) in both
        // `normed_dev_sha` and the body-face field, which the judge refused by width before
        // it could judge any content. A value that is not that rendering cannot be the value
        // the bitwise verdict compares, so it is refused by name here, at the source.
        for (field, value) in [
            ("normed_dev_sha", self.device.normed_sha.as_str()),
            ("host_normed_sha", self.host.normed_sha.as_str()),
        ] {
            if !is_digest16(value) {
                return Err(Error::new(format!(
                    "mtp78-device: {field}='{value}' is not the 16-hex lowercase digest the \
                     normed face prints (FNV-1a 64 rendered as {{:016x}}); the judged value \
                     and the value the bitwise verdict compares must come from the same \
                     rendering"
                )));
            }
        }
        if let Some(reference) = &self.normed_ref {
            if !is_digest16(reference) {
                return Err(Error::new(format!(
                    "mtp78-device: normed_ref_sha='{reference}' is not the 16-hex lowercase \
                     digest the device reference arm must supply (FNV-1a 64 rendered as \
                     {{:016x}}); a 64-hex SHA-256 or an upper-case value cannot be compared \
                     with the device digest the line prints"
                )));
            }
        }
        Ok(())
    }

    /// The `mimo26f-p5a2-mtp78` evidence line, exactly as `scripts/mimo26f/e5-accept.sh`
    /// consumes it. Only call it after [`Self::check`] succeeded.
    pub fn line(&self) -> String {
        let ops: Vec<&str> = MTP_DRAFT_CHAIN.iter().map(|op| op.name()).collect();
        let host_rel_err = match self.normed_host_rel_err() {
            Some(e) => format!("{e:e}"),
            None => "none".to_string(),
        };
        format!(
            "mimo26f-p5a2-mtp78 OK ops={} tensors={} hnorm_eps={:e} enorm_eps={:e} cat={} \
             residual=in_norm pos0_masked={} recycle={} indexer=own skip_topk={} \
             indexer_cache_slot={} host_arith={} layer_input_sha={} normed_dev_sha={} \
             prev_hidden_sha={} normed_ref_sha={} normed_bitwise={} normed_host_rel_err={} \
             host_layer_input_sha={} host_normed_sha={} host_prev_hidden_sha={}",
            ops.join(">"),
            self.tensors,
            MTP78_EPS,
            MTP78_EPS,
            self.cat.name(),
            yes_no(self.pos0_masked),
            if self.recycle_post_norm { "post_norm" } else { "pre_norm" },
            if self.skip_topk { 1 } else { 0 },
            self.indexer_cache_slot,
            self.host_arith.name(),
            self.device.layer_input_sha,
            self.device.normed_sha,
            self.device.prev_hidden_sha,
            self.normed_ref_sha(),
            yes_no(self.normed_bitwise()),
            host_rel_err,
            self.host.layer_input_sha,
            self.host.normed_sha,
            self.host.prev_hidden_sha,
        )
    }
}

/// `yes` / `no`, the evidence fields' spelling.
fn yes_no(value: bool) -> &'static str {
    if value {
        "yes"
    } else {
        "no"
    }
}

// ---------------------------------------------------------------------------
// The legs
// ---------------------------------------------------------------------------

/// Refuse an incomplete host-leg weight source by name, before any op runs.
///
/// The 8-op chain reads three sources: the 33 non-routed layer-78 names (resident, checked
/// by [`DeviceDraftWeights::from_plan`]), the layer-78 **routed-expert family** (streamed)
/// and the trunk `lm_head.weight` (step 8). The last two are refused here, naming the
/// family and the plan section, so the lease leg never reaches the chain over a source that
/// is missing the very tensors `moe` / `lm_head` consume.
pub fn require_host_leg_weight_source(weights: &DeviceDraftWeights) -> Result<()> {
    weights
        .require_checkpoint_expert_family()
        .map_err(|e| Error::new(format!("mtp78-device: host leg weight source: {e}")))?;
    weights
        .require_trunk_head()
        .map_err(|e| Error::new(format!("mtp78-device: host leg weight source: {e}")))?;
    Ok(())
}

/// The host leg: the **device-order-exact** host mirror run over the **device leg's own
/// weight source**.
///
/// The provider is [`ArenaMtp78Weights`] over the same [`DeviceDraftWeights`] +
/// [`WeightArena`] the device step uses, so the two legs differ only in execution
/// location; there is no second weight path. The arithmetic order is explicit
/// ([`ArithOrder`]): the judged leg is [`ArithOrder::DeviceOrder`], which reproduces the
/// norm/GEMV kernel order bit for bit. This runs in the sandbox (the
/// arena's slots are host-visible pinned memory in the declarations-only build), so the
/// host digests are real values, not fixtures.
#[allow(clippy::too_many_arguments)]
pub fn run_mtp78_host_leg(
    weights: &DeviceDraftWeights,
    arena: &WeightArena,
    shape: Mtp78Shape,
    embeddings: Vec<f32>,
    accepted_token: u32,
    trunk_hidden: &[f32],
    position: u32,
    arith: ArithOrder,
) -> Result<Mtp78LegDigests> {
    let step = run_mtp78_host_leg_step(
        weights,
        arena,
        shape,
        embeddings,
        accepted_token,
        trunk_hidden,
        position,
        arith,
    )?;
    Ok(Mtp78LegDigests::of_step(&step))
}

/// The host leg's full step surface, so the caller can carry the `normed` vector as the
/// MATH-EQ witness of the `compute_layer` half.
#[allow(clippy::too_many_arguments)]
pub fn run_mtp78_host_leg_step(
    weights: &DeviceDraftWeights,
    arena: &WeightArena,
    shape: Mtp78Shape,
    embeddings: Vec<f32>,
    accepted_token: u32,
    trunk_hidden: &[f32],
    position: u32,
    arith: ArithOrder,
) -> Result<Mtp78Step> {
    // Refuse an incomplete weight source **before** the chain starts, naming the family or
    // the source the residency plan is missing rather than the first tensor that happens to
    // be read: the routed-expert family (streamed) and the trunk `lm_head.weight` are the
    // two sources beyond the 33 non-routed names.
    require_host_leg_weight_source(weights)?;
    let provider = ArenaMtp78Weights::from_draft_weights(weights, arena, shape)?
        .with_embeddings(embeddings)?;
    let mut head = Layer78Head::with_order(
        provider,
        shape,
        ConcatOrder::ENormThenHNorm,
        arith,
    )?;
    head.advance_at(accepted_token, trunk_hidden, position)?;
    head.last()
        .cloned()
        .ok_or_else(|| Error::new("mtp78-device: the host leg produced no step"))
}

/// The host leg over an **on-demand embedding row**: the same device-order-exact mirror as
/// [`run_mtp78_host_leg_step`], but the accepted token's row is handed in (read through the
/// [`crate::forward_device::HostBytes`] range entrance by the caller) instead of
/// materialising the full `vocab * hidden` table.
///
/// The row is bound to `accepted_token` inside the provider, so a provider asked for a
/// different token refuses by name rather than reusing the staged row.
#[allow(clippy::too_many_arguments)]
pub fn run_mtp78_host_leg_step_from_row(
    weights: &DeviceDraftWeights,
    arena: &WeightArena,
    shape: Mtp78Shape,
    token_row: Vec<f32>,
    accepted_token: u32,
    trunk_hidden: &[f32],
    position: u32,
    arith: ArithOrder,
) -> Result<Mtp78Step> {
    require_host_leg_weight_source(weights)?;
    let provider = ArenaMtp78Weights::from_draft_weights(weights, arena, shape)?
        .with_embedding_row(accepted_token, token_row)?;
    let mut head = Layer78Head::with_order(
        provider,
        shape,
        ConcatOrder::ENormThenHNorm,
        arith,
    )?;
    head.advance_at(accepted_token, trunk_hidden, position)?;
    head.last()
        .cloned()
        .ok_or_else(|| Error::new("mtp78-device: the host leg produced no step"))
}

/// The digest triple of one on-demand host-leg step ([`run_mtp78_host_leg_step_from_row`]).
#[allow(clippy::too_many_arguments)]
pub fn run_mtp78_host_leg_from_row(
    weights: &DeviceDraftWeights,
    arena: &WeightArena,
    shape: Mtp78Shape,
    token_row: Vec<f32>,
    accepted_token: u32,
    trunk_hidden: &[f32],
    position: u32,
    arith: ArithOrder,
) -> Result<Mtp78LegDigests> {
    let step = run_mtp78_host_leg_step_from_row(
        weights,
        arena,
        shape,
        token_row,
        accepted_token,
        trunk_hidden,
        position,
        arith,
    )?;
    Ok(Mtp78LegDigests::of_step(&step))
}

/// The host leg over an on-demand embedding row **and a staged streamed window**: the same
/// device-order-exact mirror as [`run_mtp78_host_leg_step_from_row`], but the layer-78
/// routed-expert family and the trunk `lm_head.weight` are read from the staged window
/// ([`Mtp78StagedWindow`]) instead of reaching the resident arena with a streamed slot (which
/// is the named "not registered in this arena" refusal the window exists to remove).
///
/// Every other tensor of the eight-op chain is still read from the caller's resident arena,
/// so the two halves keep the two address spaces `ResidencyPlan` declares.
#[allow(clippy::too_many_arguments)]
pub fn run_mtp78_host_leg_step_from_row_with_window(
    weights: &DeviceDraftWeights,
    arena: &WeightArena,
    window: &Mtp78StagedWindow,
    shape: Mtp78Shape,
    token_row: Vec<f32>,
    accepted_token: u32,
    trunk_hidden: &[f32],
    position: u32,
    arith: ArithOrder,
) -> Result<Mtp78Step> {
    require_host_leg_weight_source(weights)?;
    let provider = ArenaMtp78Weights::from_draft_weights(weights, arena, shape)?
        .with_streamed_window(window)
        .with_embedding_row(accepted_token, token_row)?;
    let mut head = Layer78Head::with_order(
        provider,
        shape,
        ConcatOrder::ENormThenHNorm,
        arith,
    )?;
    head.advance_at(accepted_token, trunk_hidden, position)?;
    head.last()
        .cloned()
        .ok_or_else(|| Error::new("mtp78-device: the host leg produced no step"))
}

/// The digest triple of one on-demand host-leg step over a staged window
/// ([`run_mtp78_host_leg_step_from_row_with_window`]).
#[allow(clippy::too_many_arguments)]
pub fn run_mtp78_host_leg_from_row_with_window(
    weights: &DeviceDraftWeights,
    arena: &WeightArena,
    window: &Mtp78StagedWindow,
    shape: Mtp78Shape,
    token_row: Vec<f32>,
    accepted_token: u32,
    trunk_hidden: &[f32],
    position: u32,
    arith: ArithOrder,
) -> Result<Mtp78LegDigests> {
    let step = run_mtp78_host_leg_step_from_row_with_window(
        weights,
        arena,
        window,
        shape,
        token_row,
        accepted_token,
        trunk_hidden,
        position,
        arith,
    )?;
    Ok(Mtp78LegDigests::of_step(&step))
}

/// The device body's plan: everything the step decides **before** a device entry is
/// launched, so it is judgeable without a GPU.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Mtp78DeviceBody {
    /// The indexer ownership role the layer-78 predicate returned (always `Publish`).
    pub role: IndexCarryRole,
    /// The layer-78 indexer-K cache slot ([`check_mtp78_indexer_cache_address`]).
    pub indexer_cache_slot: u32,
    /// The eight ops, in the frozen order, each bound to its existing entry.
    pub ops: Vec<&'static str>,
    /// The eight ops' order classes, in the same order (5 exact + 3 MATH-EQ).
    pub classes: Vec<OrderClass>,
}

/// The device leg's preconditions, runnable without a GPU: the frozen step plan, the
/// forced-`Publish` indexer owner, the order-class split and the resident-slot binding of
/// every chain tensor.
///
/// A caller that is about to stage the step's hidden and token runs this first, so a wrong
/// chain, a trunk-owned indexer, a drifted order class or a tensor the plan does not hold is
/// refused before any device allocation.
pub fn check_mtp78_device_leg(
    full_layers: &[u16],
    weights: &DeviceDraftWeights,
) -> Result<IndexCarryRole> {
    check_mtp78_device_step(&MTP78_DEVICE_STEP)?;
    check_mtp78_op_order_classes()?;
    let role = check_mtp78_device_indexer_owner(full_layers)?;
    // The device path is entered through the device leg's own weight source: every chain
    // tensor must be a planned resident slot before a device entry is launched.
    for op in MTP78_DEVICE_STEP.iter() {
        for name in op.op.tensors() {
            weights.slot_for(&name).map_err(|e| {
                Error::new(format!(
                    "mtp78-device: the device step op {} needs tensor {name}, but {e}",
                    op.op.name()
                ))
            })?;
        }
    }
    Ok(role)
}

/// Prepare the layer-78 device body: the frozen plan, the forced-`Publish` owner, the
/// resident-slot binding and the indexer cache address, all before any launch.
pub fn prepare_mtp78_device_body(
    full_layers: &[u16],
    weights: &DeviceDraftWeights,
) -> Result<Mtp78DeviceBody> {
    let role = check_mtp78_device_leg(full_layers, weights)?;
    let classes = check_mtp78_op_order_classes()?;
    let indexer_cache_slot = check_mtp78_indexer_cache_address(full_layers)?;
    Ok(Mtp78DeviceBody {
        role,
        indexer_cache_slot,
        ops: MTP78_DEVICE_STEP.iter().map(|op| op.entry).collect(),
        classes,
    })
}

// ---------------------------------------------------------------------------
// The staged inputs, the launch driver and the judge-visible line
// ---------------------------------------------------------------------------

/// The staged inputs of one layer-78 device step: the accepted token's embedding row (the
/// `Enorm` input) and the trunk's post-final-norm hidden (the `Hnorm` input).
///
/// The frozen `crate::mtp::DraftSource` seam carries neither, so a step that has
/// not staged them cannot run. Both are values here and [`Mtp78StepInputs::stage`] /
/// [`Mtp78StepInputs::stage_from_device`] are the launch path's only constructors, so a step
/// cannot be driven with an empty or partial input.
#[derive(Clone, PartialEq, Debug)]
pub struct Mtp78StepInputs {
    /// The accepted token whose embedding row the step consumes.
    pub accepted_token: u32,
    /// The step's absolute position (drives the `Enorm` position-0 zero mask).
    pub position: u32,
    /// The accepted token's embedding row (`hidden_size` values).
    pub token_row: Vec<f32>,
    /// The trunk's post-final-norm hidden (`hidden_size` values).
    pub hidden: Vec<f32>,
}

impl Mtp78StepInputs {
    /// Stage the accepted token row plus the **device outlet's** post-final-norm hidden.
    ///
    /// The hidden is read through [`read_draft_hidden_device`] rather than handed in, so a
    /// step that did not stage its hidden -- or staged it for another request -- is the
    /// staged-hidden named refusal. A row whose width is not `hidden_size` is refused too.
    pub fn stage_from_device(
        trunk: &DeviceDraftHidden,
        req: u32,
        accepted_token: u32,
        position: u32,
        token_row: Vec<f32>,
        hidden_size: usize,
    ) -> Result<Self> {
        let hidden = read_draft_hidden_device(trunk, req)?;
        Self::stage(accepted_token, position, token_row, hidden, hidden_size)
    }

    /// Stage the two vectors with the width checks. Both inputs are required: the accepted
    /// token row is the `Enorm` face and the hidden is the `Hnorm` face.
    pub fn stage(
        accepted_token: u32,
        position: u32,
        token_row: Vec<f32>,
        hidden: Vec<f32>,
        hidden_size: usize,
    ) -> Result<Self> {
        if hidden.is_empty() {
            return Err(Error::new(
                "mtp78-device: the layer-78 step was staged without a post-final-norm hidden; \
                 the trunk hidden outlet must run first",
            ));
        }
        if hidden.len() != hidden_size {
            return Err(Error::new(format!(
                "mtp78-device: the staged post-final-norm hidden has {} value(s), hidden_size \
                 is {hidden_size}",
                hidden.len()
            )));
        }
        if token_row.is_empty() {
            return Err(Error::new(
                "mtp78-device: the layer-78 step was staged without the accepted token's \
                 embedding row; the per-step token is a required input",
            ));
        }
        if token_row.len() != hidden_size {
            return Err(Error::new(format!(
                "mtp78-device: the staged accepted-token row has {} value(s), hidden_size is \
                 {hidden_size}",
                token_row.len()
            )));
        }
        Ok(Self {
            accepted_token,
            position,
            token_row,
            hidden,
        })
    }

    /// The width both staged vectors have.
    pub fn hidden_size(&self) -> usize {
        self.hidden.len()
    }
}

/// Check the layer-78 **decode-state KV geometry** by name, **before** any arena is built.
///
/// `max_tokens` is the capacity the accepted-token decode step's arena is sized from and
/// `block_tokens` is that arena's block size. The KV constructor refuses a `max_tokens`
/// smaller than one whole block (`kv: max_tokens must cover at least one block`), but that is
/// an arena property surfacing from deep inside the constructor; the producer runs the same
/// invariant here first so the failure names its own geometry parameters. `block_tokens == 0`
/// is refused too, because the floor [`mtp78_decode_max_tokens`] applies would otherwise be
/// vacuous.
pub fn check_mtp78_decode_kv_geometry(max_tokens: u32, block_tokens: u32) -> Result<()> {
    if block_tokens == 0 {
        return Err(Error::new(
            "mtp78-device: the decode-state KV geometry names block_tokens=0; the arena needs a \
             non-zero block size before it can be constructed",
        ));
    }
    if max_tokens < block_tokens {
        return Err(Error::new(format!(
            "mtp78-device: the decode-state KV geometry names max_tokens={max_tokens}, below one \
             block of block_tokens={block_tokens} (the producer's IG_MIMO26F_E5_POSITION + \
             IG_MIMO26F_E5_DRAFT_STEPS + 2 decode window); refused before construction instead of \
             letting the arena constructor refuse the same invariant from the inside",
        )));
    }
    Ok(())
}

/// The `max_tokens` the layer-78 decode state is established with: the accepted-token decode
/// step at `position` plus the plain path's `draft_steps + 1` addressable steps, **floored at
/// one whole block** ([`check_mtp78_decode_kv_geometry`] then passes by construction).
///
/// The floor is the fix for the live e5 blocker: `position + draft_steps + 2` alone is 7 for
/// the default `position=0, draft_steps=5`, below `block_tokens=128`, so the arena refused by
/// name and the decode state was never established. Flooring at one block matches the e2e
/// lane's known-good `(max_tokens=128, block_tokens=128)` geometry; the position term still
/// grows the arena when the accepted token sits deeper in the context.
pub fn mtp78_decode_max_tokens(position: u32, draft_steps: u32, block_tokens: u32) -> u32 {
    position
        .saturating_add(draft_steps)
        .saturating_add(2)
        .max(block_tokens)
}

/// Stage one device step's inputs from the **trunk model**: the accepted token's embedding
/// row (`crate::forward::embedding_row`, the entrance the trunk step itself uses) and the
/// trunk's post-final-norm hidden (`Model::trunk_hidden`, the outlet).
///
/// Both faces are read through the trunk's own entrances, so the head cannot be fed a row or
/// a hidden the trunk did not produce. A request that has not completed a decode step is the
/// staged-hidden named refusal rather than an empty vector.
pub fn stage_mtp78_step_inputs_from_model(
    model: &crate::Model,
    req: u32,
    accepted_token: u32,
    position: u32,
) -> Result<Mtp78StepInputs> {
    let hidden = model.trunk_hidden(req)?.to_vec();
    let shape = crate::forward::ForwardShape::resolve(model)?;
    let token_row = crate::forward::embedding_row(model, accepted_token, &shape)?;
    Mtp78StepInputs::stage(
        accepted_token,
        position,
        token_row,
        hidden,
        shape.hidden as usize,
    )
}

/// Stage the accepted token's embedding row **on demand** through the [`HostBytes`]
/// entrance: only the one row's bytes are read, never the whole `vocab * hidden` table.
///
/// The embedding table is `vocab * hidden * 2` bytes (~1.9 GiB at the official shape), so
/// materialising it per draft step is exactly the cost this entrance avoids. The source's
/// [`HostBytes::bytes_at`] must be a real range read; a source that cannot read a range
/// refuses by name (its default arm), and a short read or a row outside the table is
/// refused here rather than padded.
pub fn stage_mtp78_embedding_row(
    source: &impl crate::forward_device::HostBytes,
    token: u32,
    hidden: usize,
) -> Result<Vec<f32>> {
    if hidden == 0 {
        return Err(Error::new(
            "mtp78-device: the embedding row needs a non-zero hidden width",
        ));
    }
    let row_bytes = hidden.checked_mul(2).ok_or_else(|| {
        Error::new("mtp78-device: the embedding row width overflows the byte address space")
    })?;
    let offset = (token as u64)
        .checked_mul(row_bytes as u64)
        .ok_or_else(|| {
            Error::new(format!(
                "mtp78-device: embedding token {token} at {row_bytes} byte(s) per row overflows \
                 the byte address space"
            ))
        })?;
    let raw = source.bytes_at("model.embed_tokens.weight", offset, row_bytes)?;
    if raw.len() != row_bytes {
        return Err(Error::new(format!(
            "mtp78-device: the embedding row of token {token} read {} byte(s), the {} wide bf16 \
             row is {row_bytes}",
            raw.len(),
            hidden
        )));
    }
    Ok(raw
        .chunks_exact(2)
        .map(|c| bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect())
}

/// Stage one layer-78 step from the **host byte source**: the accepted token's embedding
/// row is read on demand ([`stage_mtp78_embedding_row`]) and the post-final-norm hidden is
/// handed in (the trunk outlet's value).
pub fn stage_mtp78_step_inputs_from_host_bytes(
    source: &impl crate::forward_device::HostBytes,
    hidden: Vec<f32>,
    accepted_token: u32,
    position: u32,
) -> Result<Mtp78StepInputs> {
    let hidden_size = hidden.len();
    let token_row = stage_mtp78_embedding_row(source, accepted_token, hidden_size)?;
    Mtp78StepInputs::stage(accepted_token, position, token_row, hidden, hidden_size)
}

/// Run the **plain path** -- no speculation -- for `steps` temperature-0 greedy decode
/// steps from `(token, position)` and return the produced token sequence.
///
/// This is the reference the temperature-0 identity compares against: it calls the model's
/// own plain decode ([`crate::Model::forward_decode`], the host trunk) and takes the argmax
/// of each step's logits, so the sequence is produced by the plain path rather than by the
/// draft loop it is compared with. A zero-step request and an empty token source are named
/// refusals (a vacuous run must not look like a delivered one).
pub fn run_mtp78_plain_path(
    model: &mut crate::Model,
    req: u32,
    token: u32,
    position: u32,
    steps: u32,
) -> Result<Vec<u32>> {
    Ok(run_mtp78_plain_path_staged(model, req, token, position, steps)?.tokens)
}

/// One plain-path run's per-step surface: the greedy tokens, the **row the trunk's head
/// saw** at each step (the post-final-norm hidden, [`crate::Model::trunk_hidden`]) and the
/// logits that step produced.
///
/// The rows are what the `mimo26f-e5-mtp78-draft-stages` witness needs to answer "is the
/// draft chain's `norm` stage the one that differs, or is it the head?". They are recorded
/// from the same decode call that produced the token, never recomputed, so a witness cannot
/// compare a head input the plain path did not actually use.
#[derive(Clone, PartialEq, Debug)]
pub struct Mtp78PlainPath {
    /// The greedy token of each step, in order.
    pub tokens: Vec<u32>,
    /// The trunk's post-final-norm hidden each step's head consumed (one row per step).
    pub rows: Vec<Vec<f32>>,
    /// Each step's logits row.
    pub logits: Vec<Vec<f32>>,
}

/// [`run_mtp78_plain_path`] plus the per-step rows and logits the stage witness compares.
pub fn run_mtp78_plain_path_staged(
    model: &mut crate::Model,
    req: u32,
    token: u32,
    position: u32,
    steps: u32,
) -> Result<Mtp78PlainPath> {
    if steps == 0 {
        return Err(Error::new(
            "mtp78-device: the plain path needs at least one step; a zero-step run produces no \
             token to compare",
        ));
    }
    let mut next = token;
    let mut out = Mtp78PlainPath {
        tokens: Vec::with_capacity(steps as usize),
        rows: Vec::with_capacity(steps as usize),
        logits: Vec::with_capacity(steps as usize),
    };
    for step in 0..steps {
        let pos = position + step;
        let logits = model.forward_decode(req, next, pos)?;
        if logits.is_empty() {
            return Err(Error::new(format!(
                "mtp78-device: the plain path's decode step at position {pos} produced no logits"
            )));
        }
        // The row the same call just handed the trunk head; the decode step records it.
        let row = model.trunk_hidden(req)?.to_vec();
        next = crate::mtp_head::argmax(&logits)?;
        out.tokens.push(next);
        out.rows.push(row);
        out.logits.push(logits);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// The draft-head stage witness: norm -> head_weights -> logits -> argmax
// ---------------------------------------------------------------------------

/// One chain's four scoring stages, as digests, so the first differing stage of the device
/// draft chain against the plain path is a **value** rather than a guess.
///
/// The stage order is the order the scoring runs in:
///
/// 1. `norm` -- the weight that normalises the row (`layer78.shared_head.norm.weight` on the
///    draft leg, `model.norm.weight` on the plain leg) and the row it produced (the vector
///    the head sees). This is where the two chains are **expected** to differ: the draft
///    head scores its own post-norm body output, the plain path scores the trunk's
///    post-final-norm hidden (two different functions, by design).
/// 2. `head_weights` -- the head the GEMV read. Both chains must read the checkpoint's
///    `lm_head.weight` (the head is shared; `shared_head.head` is absent from this
///    checkpoint), so a difference here is a wiring defect, not a design one.
/// 3. `logits` -- the logits row the head produced.
/// 4. `argmax` -- the token the argmax picks over those logits. Both chains use the same
///    `argmax`, so a token difference with identical logits is an argmax-rule defect.
///
/// A digest is `SHA-256` over the values' little-endian `f32` bit pattern (exactly
/// [`digest_f32`]), except `head_sha`, which is `SHA-256` over the head's **bf16 bytes** as
/// served: the whole `vocab * hidden` matrix is never widened on a witness path. An empty
/// `head_sha` means "not measured this run" and is printed as `unmeasured`; it is never
/// silently treated as equal.
#[derive(Clone, PartialEq, Debug)]
pub struct DraftHeadStages {
    /// The chain this witness belongs to: `draft` or `plain`.
    pub leg: &'static str,
    /// The norm the row came from: `layer78-shared_head.norm` or `model.norm`.
    pub norm_source: &'static str,
    /// The norm weight's digest.
    pub norm_weight_sha: String,
    /// The row the head sees (the norm output).
    pub norm_sha: String,
    /// The head slot's checkpoint name (both legs: `lm_head.weight`).
    pub head_slot: String,
    /// The head weight's declared bf16 byte length (the same checkpoint fact on both legs).
    pub head_bytes: u64,
    /// The head weight's bf16 digest, or empty when this run did not measure it.
    pub head_sha: String,
    /// The logits row's digest.
    pub logits_sha: String,
    /// The token the argmax over the logits picks (computed here, never supplied).
    pub token: u32,
    /// The logits row's width.
    pub logits_elems: usize,
}

impl DraftHeadStages {
    /// Stage one leg. `head_len` is the head slot's declared byte length (a checkpoint fact,
    /// so both legs carry the same one) and `head_raw` is the head weight's **bf16 bytes
    /// exactly as served** (empty when the caller opted out of the whole-matrix digest).
    #[allow(clippy::too_many_arguments)]
    pub fn of_row(
        leg: &'static str,
        norm_source: &'static str,
        norm_weight: &[f32],
        row: &[f32],
        head_slot: &str,
        head_len: u64,
        head_raw: &[u8],
        logits: &[f32],
    ) -> Result<Self> {
        if row.is_empty() || logits.is_empty() {
            return Err(Error::new(format!(
                "mtp78-device: the {leg} leg's draft-head stage witness needs a non-empty row \
                 and logits (got {} value(s) and {})",
                row.len(),
                logits.len()
            )));
        }
        if norm_weight.len() != row.len() {
            return Err(Error::new(format!(
                "mtp78-device: the {leg} leg's norm weight is {} value(s) but the row the head \
                 sees is {} wide; a norm that did not produce this row is not its stage",
                norm_weight.len(),
                row.len()
            )));
        }
        if head_slot.is_empty() {
            return Err(Error::new(format!(
                "mtp78-device: the {leg} leg's head slot name is empty; the head stage cannot be \
                 named"
            )));
        }
        if !head_raw.is_empty() && head_raw.len() as u64 != head_len {
            return Err(Error::new(format!(
                "mtp78-device: the {leg} leg's head bytes are {} B but the slot declares \
                 {head_len} B; the digest would not cover the tensor the GEMV reads",
                head_raw.len()
            )));
        }
        Ok(Self {
            leg,
            norm_source,
            norm_weight_sha: digest_f32(norm_weight),
            norm_sha: digest_f32(row),
            head_slot: head_slot.to_string(),
            head_bytes: head_len,
            head_sha: if head_raw.is_empty() {
                String::new()
            } else {
                crate::mtp_head::sha256_hex(head_raw)
            },
            logits_sha: digest_f32(logits),
            token: crate::mtp_head::argmax(logits)?,
            logits_elems: logits.len(),
        })
    }

    /// Whether this leg measured the head weight's bytes.
    pub fn head_measured(&self) -> bool {
        !self.head_sha.is_empty()
    }

    fn head_sha_field(&self) -> String {
        if self.head_measured() {
            self.head_sha.clone()
        } else {
            "unmeasured".to_string()
        }
    }
}

/// The two stage witnesses and the **first stage at which they differ**, in the scoring
/// order `norm -> head_weights -> logits -> argmax`.
///
/// `head_weights` is `identical` only when **both** legs measured the head bytes and the
/// digests are equal; when neither measured them it is `shared-slot` (the two legs name the
/// same checkpoint slot and the same byte length, a structural identity, not a byte one).
/// A run that measured the head on one leg only is refused: a half-measured stage cannot be
/// called identical.
#[derive(Clone, PartialEq, Debug)]
pub struct Mtp78DraftStagePair {
    /// The device-order draft chain's stages.
    pub draft: DraftHeadStages,
    /// The plain path's stages.
    pub plain: DraftHeadStages,
    /// `norm`, `head_weights`, `logits`, `argmax` or `none`.
    pub first_diverging: &'static str,
    /// `identical` (byte digests measured and equal) or `shared-slot` (same slot, unmeasured).
    pub head_weights: &'static str,
}

impl Mtp78DraftStagePair {
    /// Pair the two legs and name the first differing stage.
    pub fn new(draft: DraftHeadStages, plain: DraftHeadStages) -> Result<Self> {
        let (first_diverging, head_weights) = draft_stage_divergence(&draft, &plain)?;
        Ok(Self {
            draft,
            plain,
            first_diverging,
            head_weights,
        })
    }

    /// The identity this line claims: the two chains share the **head** (the checkpoint's
    /// `lm_head.weight` and the argmax rule), not the row.
    pub fn identity_basis(&self) -> &'static str {
        "head-shared"
    }

    /// The `mimo26f-e5-mtp78-draft-stages` line: every stage of both legs plus the verdict.
    pub fn line(&self) -> String {
        format!(
            "mimo26f-e5-mtp78-draft-stages detail identity_basis={} first_diverging={} \
             head_weights={} draft_leg={} draft_norm_source={} draft_norm_weight_sha={} \
             draft_norm_sha={} draft_head_slot={} draft_head_bytes={} draft_head_sha={} \
             draft_logits_sha={} draft_logits_elems={} draft_argmax={} plain_leg={} \
             plain_norm_source={} plain_norm_weight_sha={} plain_norm_sha={} plain_head_slot={} \
             plain_head_bytes={} plain_head_sha={} plain_logits_sha={} plain_logits_elems={} \
             plain_argmax={}",
            self.identity_basis(),
            self.first_diverging,
            self.head_weights,
            self.draft.leg,
            self.draft.norm_source,
            self.draft.norm_weight_sha,
            self.draft.norm_sha,
            self.draft.head_slot,
            self.draft.head_bytes,
            self.draft.head_sha_field(),
            self.draft.logits_sha,
            self.draft.logits_elems,
            self.draft.token,
            self.plain.leg,
            self.plain.norm_source,
            self.plain.norm_weight_sha,
            self.plain.norm_sha,
            self.plain.head_slot,
            self.plain.head_bytes,
            self.plain.head_sha_field(),
            self.plain.logits_sha,
            self.plain.logits_elems,
            self.plain.token
        )
    }
}

/// The first stage at which the draft chain and the plain path differ, with the head stage's
/// own verdict.
///
/// The stages are compared **in scoring order**, so the answer names the earliest cause: a
/// different row makes the logits differ, so `norm` outranks `logits` whenever both differ.
/// A head digest measured on one leg only is a named refusal rather than a guessed verdict.
pub fn draft_stage_divergence(
    draft: &DraftHeadStages,
    plain: &DraftHeadStages,
) -> Result<(&'static str, &'static str)> {
    if draft.leg == plain.leg {
        return Err(Error::new(format!(
            "mtp78-device: the draft-head stage witness pairs two {} legs; the comparison needs \
             one draft leg and one plain leg",
            draft.leg
        )));
    }
    if draft.logits_elems != plain.logits_elems {
        return Err(Error::new(format!(
            "mtp78-device: the two legs' logits rows are {} and {} wide; a stage comparison needs \
             the same head geometry on both",
            draft.logits_elems, plain.logits_elems
        )));
    }
    let head_weights = match (draft.head_measured(), plain.head_measured()) {
        (true, true) if draft.head_sha == plain.head_sha => "identical",
        (true, true) => "different",
        (false, false) if draft.head_slot == plain.head_slot && draft.head_bytes == plain.head_bytes => {
            "shared-slot"
        }
        (false, false) => "different",
        _ => {
            return Err(Error::new(format!(
                "mtp78-device: the head weight's digest was measured on one leg only \
                 (draft={} plain={}); a half-measured head stage cannot be called identical",
                draft.head_measured(),
                plain.head_measured()
            )))
        }
    };
    let first = if draft.norm_weight_sha != plain.norm_weight_sha
        || draft.norm_sha != plain.norm_sha
    {
        "norm"
    } else if head_weights != "identical" && head_weights != "shared-slot" {
        "head_weights"
    } else if draft.logits_sha != plain.logits_sha {
        "logits"
    } else if draft.token != plain.token {
        "argmax"
    } else {
        "none"
    };
    Ok((first, head_weights))
}

/// The weights and the head extent the draft-head stage witness reads, all from the **one**
/// device draft weight source ([`DeviceDraftWeights`] + [`WeightArena`] + the staged window).
///
/// `measure_head` asks for the whole head's bf16 bytes (1.9 GiB at the checkpoint's
/// geometry): the digest is exact but reads the matrix, so it is the caller's opt-in (the
/// `IG_MIMO26F_MTP78_DRAFT_STAGES` diagnostic), never the judged path's default.
#[derive(Clone, PartialEq, Debug)]
pub struct Mtp78DraftStageWeights {
    /// `model.layers.78.shared_head.norm.weight` widened to f32.
    pub shared_head_norm: Vec<f32>,
    /// The head slot's checkpoint name (`lm_head.weight`).
    pub head_slot: String,
    /// The head's bf16 byte length.
    pub head_bytes: u64,
    /// The head's bf16 bytes as the draft chain serves them, when `measure_head` was set.
    pub head_raw: Vec<u8>,
}

/// Read the layer-78 head's own norm and the shared trunk head extent through the draft
/// chain's own weight source.
pub fn mtp78_draft_stage_weights(
    weights: &DeviceDraftWeights,
    arena: &WeightArena,
    window: &Mtp78StagedWindow,
    shape: Mtp78Shape,
    measure_head: bool,
) -> Result<Mtp78DraftStageWeights> {
    require_host_leg_weight_source(weights)?;
    let provider = ArenaMtp78Weights::from_draft_weights(weights, arena, shape)?
        .with_streamed_window(window);
    let shared_head_norm =
        crate::mtp_head::Mtp78Tensors::get(&provider, &crate::mtp_head::layer78("shared_head.norm.weight"))?;
    let slot = weights.trunk_head_slot()?.clone();
    let head_raw = if measure_head {
        window.read_name(&slot.name)?
    } else {
        Vec::new()
    };
    if measure_head && head_raw.len() != slot.len {
        return Err(Error::new(format!(
            "mtp78-device: the staged trunk {} reported {} B but its planned slot is {} B; the \
             head digest would not cover the tensor the GEMV reads",
            slot.name,
            head_raw.len(),
            slot.len
        )));
    }
    Ok(Mtp78DraftStageWeights {
        shared_head_norm,
        head_slot: slot.name,
        head_bytes: slot.len as u64,
        head_raw,
    })
}

/// The device entries one layer-78 step launches through: one call per frozen chain op, in
/// order.
///
/// This trait is the launch's device seam. Production supplies the device leg (in a
/// declarations-only build [`UnlaunchedMtp78Entries`], which refuses by name); a sandbox
/// gate supplies a recording implementation, so the launch's op order, staging and read-back
/// wiring are judged without a GPU. No implementation may invent a digest: the device
/// digests are read back from the same execution that ran the ops.
pub trait Mtp78DeviceEntries {
    /// Launch op `index` (0-based) of the frozen step through `op.entry`, consuming `input`.
    fn launch(&mut self, index: usize, op: Mtp78DeviceOp, input: &Mtp78StepInputs) -> Result<()>;
    /// Read the executed step's three judged digests back.
    fn read_digests(&self) -> Result<Mtp78LegDigests>;
    /// Read the executed step's `shared_head.norm` output back (the MATH-EQ witness).
    fn read_normed(&self) -> Result<Vec<f32>>;
}

/// One performed layer-78 launch: the prepared body, the staged inputs and the op indices the
/// driver invoked, in order.
#[derive(Clone, PartialEq, Debug)]
pub struct Mtp78DeviceLaunch {
    /// The body prepared before the launch (frozen step, owner, order classes, cache slot).
    pub body: Mtp78DeviceBody,
    /// The staged inputs the launch consumed.
    pub inputs: Mtp78StepInputs,
    /// The op indices the driver invoked, in order. A completed launch is `0..8`.
    pub launched: Vec<usize>,
}

/// Drive one layer-78 device step: prepare the body, check the frozen step and the staged
/// input, then walk the eight ops in order through `entries`.
///
/// The step and the body are checked **before** any launch, so a permuted chain, a
/// substituted entry, a trunk-owned indexer, a drifted order class, a foreign tensor or an
/// input of the wrong width is refused before a device entry runs. The returned
/// [`Mtp78DeviceLaunch::launched`] is the driver's own record of the order it invoked, so a
/// caller cannot claim an order the driver did not run.
pub fn run_mtp78_device_launch<E: Mtp78DeviceEntries>(
    full_layers: &[u16],
    weights: &DeviceDraftWeights,
    step: &[Mtp78DeviceOp],
    inputs: &Mtp78StepInputs,
    hidden_size: usize,
    entries: &mut E,
) -> Result<Mtp78DeviceLaunch> {
    let body = prepare_mtp78_device_body(full_layers, weights)?;
    check_mtp78_device_step(step)?;
    if inputs.hidden.len() != hidden_size {
        return Err(Error::new(format!(
            "mtp78-device: the launch was handed a {} wide post-final-norm hidden, hidden_size \
             is {hidden_size}",
            inputs.hidden.len()
        )));
    }
    if inputs.token_row.len() != hidden_size {
        return Err(Error::new(format!(
            "mtp78-device: the launch was handed a {} wide accepted-token row, hidden_size is \
             {hidden_size}",
            inputs.token_row.len()
        )));
    }
    let mut launched = Vec::with_capacity(step.len());
    for (index, op) in step.iter().enumerate() {
        entries.launch(index, *op, inputs)?;
        launched.push(index);
    }
    Ok(Mtp78DeviceLaunch {
        body,
        inputs: inputs.clone(),
        launched,
    })
}

/// Build the judged evidence of a **completed** launch.
///
/// `indexer_cache_slot` is not a free parameter: it must be the slot the prepared body
/// pinned ([`check_mtp78_indexer_cache_address`], `full_layers.len()`), so a launch cannot
/// print the layer id or a trunk layer's address in its place. The MATH-EQ witness is
/// attached exactly when the two `normed` digests differ, and it carries the two read-back
/// vectors, so the tolerance pass is bound to the digests it claims.
#[allow(clippy::too_many_arguments)]
pub fn build_mtp78_evidence(
    body: &Mtp78DeviceBody,
    device: Mtp78LegDigests,
    device_normed: Vec<f32>,
    host: Mtp78LegDigests,
    host_normed: Vec<f32>,
    host_arith: ArithOrder,
    indexer_cache_slot: u32,
    skip_topk: bool,
    experts: usize,
) -> Result<Mtp78Evidence> {
    if indexer_cache_slot != body.indexer_cache_slot {
        return Err(Error::new(format!(
            "mtp78-device: the evidence carries indexer_cache_slot={indexer_cache_slot} but the \
             prepared layer-78 body pinned {} (the first free slot after the trunk's full-layer \
             positions); the head's cache address is derived, never chosen",
            body.indexer_cache_slot
        )));
    }
    let witness = if device.normed_sha == host.normed_sha {
        // A bitwise-equal pair is a stronger result than MATH-EQ; no tolerance witness is
        // needed and none is attached.
        None
    } else {
        Some(Mtp78MathEqWitness {
            device_normed,
            host_normed,
        })
    };
    Ok(Mtp78Evidence {
        device,
        host,
        host_arith,
        normed_witness: witness,
        normed_ref: None,
        cat: ConcatOrder::ENormThenHNorm,
        pos0_masked: true,
        residual_in_norm: true,
        recycle_post_norm: true,
        indexer_own: true,
        skip_topk,
        indexer_cache_slot,
        tensors: MTP78_NON_ROUTED_TENSORS,
        experts,
        input_face: None,
        body_face: None,
    })
}

impl Mtp78Evidence {
    /// Attach the input face's six sub-digests per leg, captured by the launch.
    ///
    /// The pair localises a `layer_input` mismatch. It is bound to the judged pair in
    /// [`Mtp78Evidence::check`]: both `prev_hidden` sub-digests must equal the judged
    /// `prev_hidden` digests, so a witness cannot be paired with an unrelated hidden.
    pub fn with_input_face(mut self, input_face: Mtp78InputFacePair) -> Self {
        self.input_face = Some(input_face);
        self
    }

    /// Attach the layer-78 body face's ten sub-witnesses per leg, captured by the launch.
    ///
    /// The pair localises a `normed` divergence to the first body component that produced
    /// it. It is bound to the judged pair in [`Mtp78Evidence::check`]: its `normed` digests
    /// must equal the judged `normed_sha` pair, so a witness cannot be paired with an
    /// unrelated norm output.
    pub fn with_body_face(mut self, body_face: Mtp78BodyFacePair) -> Self {
        self.body_face = Some(body_face);
        self
    }

    /// Attach the device reference TU's `normed` digest (`normed_ref_sha=`), captured by
    /// the same-flag reference arm: the same expressions as the judged units, compiled with the
    /// same (fast-math-free) flags and run on the same device.
    ///
    /// The value must be the reference device vector's
    /// [`crate::mtp_head::digest16_f32`] rendering: 16 lowercase hex, the same primitive as
    /// the target leg's `normed_dev_sha`. A 64-hex SHA-256 or any other width is refused by
    /// name in [`Mtp78Evidence::check`], because it could not be compared with the printed
    /// device digest.
    ///
    /// This is the *only* reference leg of the `normed` bitwise verdict;
    /// the host leg is not one (CUDA's exact `expf` is not `f32::exp`, so a host reference
    /// would be a gate that cannot pass). Without this call the line prints
    /// `normed_ref_sha=none normed_bitwise=no` and the judge reds it.
    pub fn with_normed_ref(mut self, normed_ref_sha: impl Into<String>) -> Self {
        self.normed_ref = Some(normed_ref_sha.into());
        self
    }
}

/// The judge-visible line of a completed launch: **check first, then render**.
///
/// A caller that prints [`Mtp78Evidence::line`] directly has bypassed the judged criterion;
/// this function refuses the same evidence, so an over-tolerance or unbound pair can never
/// become an `OK` line.
pub fn mtp78_evidence_line(evidence: &Mtp78Evidence) -> Result<String> {
    evidence.check()?;
    Ok(evidence.line())
}

// ---------------------------------------------------------------------------
// The same-flag device reference arm of the layer-78 `normed` face
// ---------------------------------------------------------------------------

/// The translation unit of the reference arm. It must be a row of
/// `mimo26f_kernel_flags.tsv` carrying exactly the flags of `mimo26f_norm.cu` (the TU that
/// produces the production `normed` row); `G-P6-3.2` in `scripts/mimo26f/e5-accept.sh`
/// reads the record and refuses the lane when the rows differ.
pub const MTP78_NORMED_REF_TU: &str = "cuda/mimo26f_mtp78_normed_ref.cu";

/// The judged TU whose output the reference arm recomputes. Named here so the judge and
/// the producer share one spelling of the same-flag pair.
pub const MTP78_NORMED_JUDGED_TU: &str = "cuda/mimo26f_norm.cu";

/// One run of the device reference arm over the layer-78 `normed` face.
///
/// This is **provenance**, not an input to the verdict: the verdict is the exact string
/// equality of `normed_dev_sha` and `normed_ref_sha` on the judged line. The fields here
/// make the arm's independence machine-checkable, so a producer that merely echoes the
/// device digest cannot also print a matching provenance line:
///
/// * `ref_tu` / `ref_target` name the compiled reference unit and its build target;
/// * `ref_input_sha` is the 64-hex `digest_f32` of the exact `norm_input` row handed to
///   the production norm, so it must equal the body face's `device_norm_input_sha`;
/// * `ref_normed_sha` is the 16-hex `digest16_f32` of the reference arm's own output and
///   is the value both judged lines print as `normed_ref_sha`;
/// * `ref_dev_sha` is the 16-hex digest of the production readback the arm compared
///   against, so the comparison is bound to the judged `normed_dev_sha`;
/// * `ref_mismatch_elems` / `ref_ulp_max` are recomputed by the producer from the two
///   vectors, element by element (bit equality and f32 ULP distance).
#[derive(Clone, PartialEq, Debug)]
pub struct Mtp78NormedRef {
    pub tu: &'static str,
    pub target: &'static str,
    pub elems: usize,
    pub input_sha: String,
    pub weight_sha: String,
    pub normed_sha: String,
    pub dev_sha: String,
    pub mismatch_elems: usize,
    pub ulp_max: u32,
}

impl Mtp78NormedRef {
    /// The reference arm's output digest, in the only rendering the judged lines accept.
    pub fn normed_sha(&self) -> &str {
        &self.normed_sha
    }

    /// The reference arm's `normed` values bitwise equal the production readback.
    pub fn bitwise(&self) -> bool {
        self.mismatch_elems == 0 && self.ulp_max == 0
    }

    /// The provenance line (`mimo26f-p5a2-mtp78-normed-ref detail ...`). It is printed
    /// **before** the judged lines, so a failing lane always carries the arm's identity.
    pub fn line(&self) -> String {
        format!(
            "mimo26f-p5a2-mtp78-normed-ref detail ref_tu={} ref_target={} ref_elems={} \
             ref_input_sha={} ref_weight_sha={} ref_normed_sha={} ref_dev_sha={} \
             ref_mismatch_elems={} ref_ulp_max={} ref_bitwise={} fence_order=pre_readback",
            self.tu,
            self.target,
            self.elems,
            self.input_sha,
            self.weight_sha,
            self.normed_sha,
            self.dev_sha,
            self.mismatch_elems,
            self.ulp_max,
            if self.bitwise() { "yes" } else { "no" },
        )
    }
}

/// The f32 ULP distance between two finite values, via the usual monotonic bit key.
fn f32_ulp_distance(a: f32, b: f32) -> u32 {
    fn key(value: f32) -> i64 {
        let bits = value.to_bits();
        if bits & 0x8000_0000 != 0 {
            i64::from(!bits)
        } else {
            i64::from(bits | 0x8000_0000)
        }
    }
    key(a).abs_diff(key(b)).min(u64::from(u32::MAX)) as u32
}


/// Run one layer-78 device step end to end and return the launch record, the judged evidence
/// and the `mimo26f-p5a2-mtp78` line: check, launch the eight ops, read the witness back, judge.
///
/// The host leg's digests and `normed` vector are supplied by the caller (they come from
/// [`run_mtp78_host_leg`] over the same weight source), so the device leg and the host leg
/// differ only in execution location.
#[allow(clippy::too_many_arguments)]
pub fn run_mtp78_device_step_with_entries<E: Mtp78DeviceEntries>(
    full_layers: &[u16],
    weights: &DeviceDraftWeights,
    step: &[Mtp78DeviceOp],
    inputs: &Mtp78StepInputs,
    hidden_size: usize,
    host: Mtp78LegDigests,
    host_normed: Vec<f32>,
    host_arith: ArithOrder,
    skip_topk: bool,
    experts: usize,
    entries: &mut E,
) -> Result<(Mtp78DeviceLaunch, Mtp78Evidence, String)> {
    let launch = run_mtp78_device_launch(
        full_layers,
        weights,
        step,
        inputs,
        hidden_size,
        entries,
    )?;
    let device = entries.read_digests()?;
    let device_normed = entries.read_normed()?;
    let evidence = build_mtp78_evidence(
        &launch.body,
        device,
        device_normed,
        host,
        host_normed,
        host_arith,
        launch.body.indexer_cache_slot,
        skip_topk,
        experts,
    )?;
    let line = mtp78_evidence_line(&evidence)?;
    Ok((launch, evidence, line))
}

/// The lease-remainder device entry table: the eight-op orchestration, the staging and the
/// read-back wiring are landed, but a declarations-only build has no layer-78 device
/// executor, so the first launch refuses by name. It never fabricates a digest.
///
/// This is the production table the `ig-cli-mimo26f` producer installs. The lease supplies the
/// real table (the eight ops launched through the entries [`MTP78_DEVICE_STEP`] names), which
/// is the numeric remainder this refusal accounts for.
#[derive(Clone, Copy, Debug, Default)]
pub struct UnlaunchedMtp78Entries;

impl Mtp78DeviceEntries for UnlaunchedMtp78Entries {
    fn launch(&mut self, index: usize, op: Mtp78DeviceOp, input: &Mtp78StepInputs) -> Result<()> {
        Err(Error::new(format!(
            "mtp78-device: the layer-78 device step staged its inputs (accepted_token={} \
             position={} hidden={} row={}) and must launch op {index} ({}) through {}, but this \
             build has no layer-78 device executor: the numeric launch is the lease remainder, \
             and no digest is fabricated",
            input.accepted_token,
            input.position,
            input.hidden.len(),
            input.token_row.len(),
            op.op.name(),
            op.entry
        )))
    }

    fn read_digests(&self) -> Result<Mtp78LegDigests> {
        Err(Error::new(
            "mtp78-device: no layer-78 device execution ran, so there are no digests to read \
             back",
        ))
    }

    fn read_normed(&self) -> Result<Vec<f32>> {
        Err(Error::new(
            "mtp78-device: no layer-78 device execution ran, so there is no normed witness to \
             read back",
        ))
    }
}

// ---------------------------------------------------------------------------
// Piece (i): the resident MTP-half fill
// ---------------------------------------------------------------------------
//
// The producer registers the MTP plan slots but the arena holds no bytes until this
// runs. The fill walks the **single 33 constant** (`mtp_plan`), resolves each name to
// the plan slot `DeviceDraftWeights` bound (never a private buffer), reads the tensor
// through the caller's checkpoint entrance and uploads it into the registered slot. A
// missing plan slot, a missing tensor or a byte-length mismatch is a named refusal, and
// a fill that stops before all 33 are in is refused too, so a partial arena cannot look
// like a filled one.

/// The report of one layer-78 resident-half fill.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Mtp78ResidentFill {
    /// The non-routed plan tensors uploaded (the single `33` constant).
    pub tensors: usize,
    /// How many of them are the DSA indexer's own rows (layer 78 runs its own indexer).
    pub indexer_rows: usize,
    /// The exact bytes uploaded into the arena.
    pub bytes: u64,
}

impl Mtp78ResidentFill {
    /// The `mimo26f-p5a2-mtp78-upload` detail line the `e5` judge consumes.
    pub fn named_line(&self) -> String {
        format!(
            "mimo26f-p5a2-mtp78-upload detail tensors={} indexer_rows={} bytes={} \
             plan=resident private_path=refused",
            self.tensors, self.indexer_rows, self.bytes
        )
    }
}

/// Fill the MTP half of the resident arena: upload the 33 non-routed layer-78 plan
/// tensors into the registered plan slots `weights` bound.
///
/// `read` is the caller's checkpoint entrance (the producer's safetensors reader); there
/// is no private weight path: the slot set is [`DeviceDraftWeights`]' (the residency
/// plan) and every write goes through [`WeightArena::upload`], which refuses an
/// unregistered slot and a length mismatch. Each tensor is read back and compared, so a
/// fill that did not land byte for byte is refused rather than reported.
pub fn fill_mtp78_resident<F>(
    weights: &DeviceDraftWeights,
    arena: &mut WeightArena,
    mut read: F,
) -> Result<Mtp78ResidentFill>
where
    F: FnMut(&str) -> Result<Vec<u8>>,
{
    let plan = mtp_plan(&MtpConfig::model())?;
    if plan.len() != MTP78_NON_ROUTED_TENSORS {
        return Err(Error::new(format!(
            "mtp78-device: the resident fill plan measures {} tensor(s), the single constant is {}",
            plan.len(),
            MTP78_NON_ROUTED_TENSORS
        )));
    }
    let mut indexer_rows = 0usize;
    let mut bytes = 0u64;
    for tensor in &plan {
        let slot = weights.slot_for(&tensor.name).map_err(|e| {
            Error::new(format!(
                "mtp78-device: the resident fill needs the plan slot for {}, but {e}",
                tensor.name
            ))
        })?;
        let source = read(&tensor.name)?;
        if source.len() != slot.len {
            return Err(Error::new(format!(
                "mtp78-device: the resident fill read {} byte(s) for {}, the plan slot is {} B; a \
                 short or long tensor is refused rather than truncated",
                source.len(),
                tensor.name,
                slot.len
            )));
        }
        arena.upload(slot, &source).map_err(|e| {
            Error::new(format!(
                "mtp78-device: the resident fill could not upload {}: {e}",
                tensor.name
            ))
        })?;
        let back = arena.read_slot_bytes(slot)?;
        if back != source {
            return Err(Error::new(format!(
                "mtp78-device: the resident fill of {} did not read back byte for byte",
                tensor.name
            )));
        }
        if tensor.name.contains(".indexer.") {
            indexer_rows += 1;
        }
        bytes += source.len() as u64;
    }
    if indexer_rows != 7 {
        return Err(Error::new(format!(
            "mtp78-device: the resident fill uploaded {indexer_rows} DSA indexer row(s); layer 78 \
             needs its own 7 (a dense-MLA fallback is not permitted)"
        )));
    }
    Ok(Mtp78ResidentFill {
        tensors: plan.len(),
        indexer_rows,
        bytes,
    })
}

// ---------------------------------------------------------------------------
// Piece (i-b): the staged streamed window -- the routed-expert family and the
// trunk head into a host-visible arena the ops read through `read_slot_bytes`
// ---------------------------------------------------------------------------
//
// The eight-op chain reads its weights through `ArenaMtp78Weights`, which reads a
// *registered plan slot* out of a `WeightArena` (never a private buffer). The layer-78
// resident set (33 non-routed tensors) is registered in the caller's resident arena, but
// the checkpoint's routed-expert family is `TensorRole::Fp8Expert`, i.e. `is_streamed()`:
// its slots live in `LayerPlan.streamed` with **layer-local** offsets, and the trunk
// `lm_head.weight` is a global resident slot that is not a layer-78 slot at all. Without a
// staged window the `moe` op therefore reaches `WeightArena::read_slot_bytes` with a slot
// the resident arena never registered, and the `lm_head` op reads unstaged resident bytes.
//
// The reading chosen here is **one staging arena that holds the streamed window**, because
// that is the shape `ResidencyPlan` already declares: `LayerPlan.streamed` addresses a
// reusable layer-local window (`streamed_arena_bytes`), the same window the trunk plumbing
// stages in `EagerForwardDevice::transfer_layer`. The routed experts' offsets are already
// 0-based inside that window, so they register verbatim; the trunk head is the one extra
// tensor, and it is rebased into the window's aligned tail rather than duplicating the
// whole resident arena (which is the entire 79-layer resident set on the real checkpoint).
// The alternative -- a byte cache the provider slices by hand -- would be a second weight
// path next to `WeightArena`, which the weight-source design forbids.
//
// Which experts: the shipped reading is the **whole layer-78 streamed window** (all 256
// experts / 1536 slots), exactly what the trunk plumbing stages for this layer. The draft
// step's router selection is computed *inside* the chain (`Layer78Head::moe` runs
// `top_k_indices` on the post-attention normed input), so no selection exists before the
// staging; a top-k-only window would have to duplicate the chain's router math, which is
// the private path this module exists to avoid. The window is refused by name when the
// family has a gap (naming the expert ordinal) or when the trunk head is absent.

/// The thread cap of one streamed-window staging, matching the trunk and owned-expert host
/// paths (`forward_device::MAX_STAGE_THREADS` / `ep8_moe::EP8_STAGE_THREADS`).
pub const MTP78_WINDOW_THREADS: usize = 8;

/// The worker count of one streamed-window staging: at least two once more than one tensor
/// is staged, however few CPUs the machine reports, because the rule is "do not serialise
/// the host staging" (`ep8_moe::MULTI_CARD_HOST_RULE`), not a speed claim. One key is not a
/// split point at all.
pub fn mtp78_window_workers(keys: usize) -> usize {
    if keys <= 1 {
        return 1;
    }
    let by_machine = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    by_machine.clamp(2, MTP78_WINDOW_THREADS)
}

/// Refuse a streamed-window staging that would read more than one tensor on a single
/// worker: two keys on one worker is the serial host path
/// `ep8_moe::MULTI_CARD_HOST_RULE` forbids. A single key has nothing to split and is
/// exempt.
pub fn check_mtp78_window_parallel(workers: usize, keys: usize) -> Result<()> {
    if keys > 1 && workers < 2 {
        return Err(Error::new(format!(
            "mtp78-device: the layer-{MTP_LAYER} streamed window stages {keys} tensor(s) on \
             {workers} worker(s); {MULTI_CARD_HOST_RULE} (helper: stage_keys_parallel)"
        )));
    }
    Ok(())
}

/// Round `off` up to the next [`SLOT_ALIGN`] boundary.
fn window_align_up(off: usize) -> Result<usize> {
    let rem = off % SLOT_ALIGN;
    if rem == 0 {
        return Ok(off);
    }
    off.checked_add(SLOT_ALIGN - rem)
        .ok_or_else(|| Error::new("mtp78-device: the streamed window offset overflows"))
}

/// The expert ordinal of a routed-expert slot name, for refusal messages.
fn window_expert_ordinal(name: &str) -> Option<u16> {
    name.strip_prefix(&format!("model.layers.{MTP_LAYER}.mlp.experts."))
        .and_then(|rest| rest.split_once('.'))
        .and_then(|(ordinal, _)| ordinal.parse::<u16>().ok())
}

/// The result of one streamed-window staging.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Mtp78WindowFill {
    /// The tensors staged (1536 routed-expert slots + the trunk head).
    pub tensors: usize,
    /// The routed experts staged (the checkpoint's own 256).
    pub experts: usize,
    /// The trunk head tensor staged (step 8).
    pub trunk_head: String,
    /// The exact bytes staged.
    pub bytes: u64,
    /// The host workers the staging was split over.
    pub workers: usize,
}

impl Mtp78WindowFill {
    /// The `mimo26f-p5a2-mtp78-window` detail line the `e5` producer prints.
    pub fn named_line(&self) -> String {
        format!(
            "mimo26f-p5a2-mtp78-window detail tensors={} experts={} trunk_head={} bytes={} \
             workers={} parallel=yes private_path=refused",
            self.tensors, self.experts, self.trunk_head, self.bytes, self.workers
        )
    }
}

// ---------------------------------------------------------------------------
// Piece (i-c): the routed-on-demand window
// ---------------------------------------------------------------------------
//
// A single-token draft step's router selects `top_k` routed experts (8 on the shipped
// checkpoint) plus the one shared expert, and the shared expert is a *resident* slot, so the
// streamed family contributes only `top_k` expert sets (3 weights + 3 block scales each) to
// one step. Staging all 256 experts / 1536 slots (~11.6 GiB) before a step whose selection is
// one line of router math is the whole-window wall-clock defect: the whole window is read from disk
// and uploaded into pinned host memory, and only `top_k/256` of it is ever touched.
//
// The routed-on-demand window keeps the **same** read entrance (`stage_keys_parallel` over
// the caller's checkpoint `read` closure), the same byte rule and the same arena byte
// entrance (`WeightArena::read_slot_bytes`), but fills one expert's six sub-slots only when
// the chain's `moe` op asks for that expert's tensors, and keeps the last `cache_experts`
// expert sets. The staged bytes are therefore the router's own selection, and the
// equivalence gate (`p5a2_mtp78_lazy_window_is_equivalent_and_stages_only_the_selection`)
// proves the lazy window's `routed` / `shared` / `moe_out` digests are the whole window's on
// the same inputs.
//
// The whole-window mode is kept behind `IG_MIMO26F_MTP78_STAGE_MODE=window` as the reference and
// the fallback; the default is `lazy`.

/// The number of expert sets the routed-on-demand window caches.
///
/// One draft step selects `top_k` (8) experts, and the shipped draft loop runs 5 steps, so a
/// 64-set cache covers a whole iteration without re-reading a set while staying about a
/// quarter of the whole window. Override with `IG_MIMO26F_MTP78_LAZY_CACHE_EXPERTS`.
pub const MTP78_LAZY_CACHE_EXPERTS: usize = 64;

/// The environment switch of the staging mode ([`Mtp78StageMode::from_env`]).
pub const MTP78_STAGE_MODE_ENV: &str = "IG_MIMO26F_MTP78_STAGE_MODE";

/// The environment switch of the routed-on-demand cache size.
pub const MTP78_LAZY_CACHE_ENV: &str = "IG_MIMO26F_MTP78_LAZY_CACHE_EXPERTS";

/// How the layer-78 streamed family is staged into the window.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mtp78StageMode {
    /// Read all 256 expert sets (1536 slots) plus the trunk head once, before the chain. The
    /// reference/fallback mode: its staged set is the whole plan window, not the selection.
    WholeWindow,
    /// Read one expert set when the chain first asks for it, into a bounded cache: the staged
    /// set is the router's selection (plus the trunk head), never the whole window.
    RoutedOnDemand,
}

impl Mtp78StageMode {
    /// Parse a mode name. An unknown value is a named refusal, never a silent fallback to the
    /// long run.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim() {
            "window" | "whole" | "whole-window" => Ok(Self::WholeWindow),
            "lazy" | "routed" | "on-demand" => Ok(Self::RoutedOnDemand),
            other => Err(Error::new(format!(
                "mtp78-device: unknown {MTP78_STAGE_MODE_ENV} value '{other}'; the layer-{MTP_LAYER} \
                 streamed window is staged either `window` (whole family, the reference/fallback) \
                 or `lazy` (the router's selection on demand, the default)"
            ))),
        }
    }

    /// The mode named by [`MTP78_STAGE_MODE_ENV`], defaulting to [`Self::RoutedOnDemand`].
    pub fn from_env() -> Result<Self> {
        match std::env::var(MTP78_STAGE_MODE_ENV) {
            Ok(raw) if !raw.trim().is_empty() => Self::parse(&raw),
            _ => Ok(Self::RoutedOnDemand),
        }
    }

    /// The name the evidence line carries.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::WholeWindow => "window",
            Self::RoutedOnDemand => "lazy",
        }
    }
}

/// The measured fill of a routed-on-demand window, printed after the chain ran.
///
/// `bytes` is what was really read and uploaded (the selection plus the trunk head), so the
/// line can be compared with [`Self::full_window_bytes`] without a second measurement.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Mtp78LazyFill {
    /// The cache size in expert sets.
    pub cache_experts: usize,
    /// How many distinct experts were staged (the router's selection count).
    pub experts_staged: usize,
    /// How many tensors (weights + scales) were read for them, plus the trunk head.
    pub tensors: u64,
    /// The exact bytes read and uploaded.
    pub bytes: u64,
    /// Cache hits: a tensor whose expert set was already staged.
    pub hits: u64,
    /// Cache misses: an expert set staged on demand.
    pub misses: u64,
    /// The whole window's byte need, for the before/after comparison.
    pub full_window_bytes: u64,
    /// The staged expert ordinals, ascending (the set the gate compares with the selection).
    pub staged_experts: Vec<u16>,
}

impl Mtp78LazyFill {
    /// The `mimo26f-p5a2-mtp78-window-lazy` detail line the `e5` producer prints.
    ///
    /// `equivalence_gate=` names the sandbox gate that proves the digests are the whole
    /// window's and that the staged set is the router's selection; `scripts/mimo26f/e5-accept.sh`
    /// requires that gate to have run green, so the claim is bound to a re-runnable test.
    pub fn named_line(&self) -> String {
        format!(
            "mimo26f-p5a2-mtp78-window-lazy detail mode=routed cache_experts={} \
             experts_staged={} tensors={} bytes={} hits={} misses={} full_window_bytes={} \
             staged_set=selection equivalence_gate={}",
            self.cache_experts,
            self.experts_staged,
            self.tensors,
            self.bytes,
            self.hits,
            self.misses,
            self.full_window_bytes,
            MTP78_LAZY_EQUIVALENCE_GATE
        )
    }

    /// The fraction of the whole window the lazy path read, as a display string.
    pub fn bytes_ratio(&self) -> String {
        if self.full_window_bytes == 0 {
            return "0".to_string();
        }
        format!("{:.4}", self.bytes as f64 / self.full_window_bytes as f64)
    }
}

/// The name of the sandbox gate that proves the routed-on-demand window equivalent to the
/// whole window (the producer's evidence line names it, the judge requires it green).
pub const MTP78_LAZY_EQUIVALENCE_GATE: &str =
    "p5a2_mtp78_lazy_window_is_equivalent_and_stages_only_the_selection";

/// The uniform per-expert geometry of the routed family, as a cache can address it: the
/// `prefix + <ordinal> + "." + leaf` name form, the six leaves with their offsets relative to
/// the expert's set base, the stride between consecutive experts, and the trunk-head slot.
///
/// A family that is not uniformly laid out (a gap, a reordered leaf, a stride that is not a
/// multiple of [`SLOT_ALIGN`]) is a named refusal at construction: a cache cannot address it,
/// so the caller must use the whole-window mode.
#[derive(Clone, PartialEq, Eq, Debug)]
struct LazyGeometry {
    prefix: String,
    leaves: Vec<String>,
    rel: Vec<usize>,
    len: Vec<usize>,
    stride: usize,
    n_experts: usize,
    head_name: String,
    head_len: usize,
    head_off: usize,
}

impl LazyGeometry {
    fn from_weights(
        weights: &DeviceDraftWeights,
        plan: &ResidencyPlan,
        cache_experts: usize,
    ) -> Result<Self> {
        if cache_experts == 0 {
            return Err(Error::new(
                "mtp78-device: the routed-on-demand window cache is 0 expert sets, so no expert \
                 could ever be staged; a zero cache is refused rather than run as a window that \
                 refuses every read",
            ));
        }
        let slots = weights.expert_slots();
        let per_expert = crate::resident::EXPERT_SUBSLOT_SUFFIXES.len();
        let n_experts = weights.require_checkpoint_expert_family()?;
        if n_experts < 2 || slots.len() != n_experts * per_expert {
            return Err(Error::new(format!(
                "mtp78-device: the routed-on-demand window needs at least two complete expert \
                 sets; the plan carries {n_experts} expert(s) over {} slot(s)",
                slots.len()
            )));
        }
        let first = &slots[0].name;
        let marker = ".experts.";
        let dot = first.find(marker).ok_or_else(|| {
            Error::new(format!(
                "mtp78-device: the routed-on-demand window cannot address {first}: it is not a \
                 layer-{MTP_LAYER} `mlp.experts.<ordinal>.<leaf>` slot"
            ))
        })? + marker.len();
        let prefix = first[..dot].to_string();
        let mut leaves = Vec::with_capacity(per_expert);
        let mut rel = Vec::with_capacity(per_expert);
        let mut len = Vec::with_capacity(per_expert);
        for slot in slots.iter().take(per_expert) {
            let (ordinal, leaf) = slot.name[dot..].split_once('.').ok_or_else(|| {
                Error::new(format!(
                    "mtp78-device: the routed-on-demand window cannot address {}",
                    slot.name
                ))
            })?;
            if ordinal != "0" {
                return Err(Error::new(format!(
                    "mtp78-device: the routed-on-demand window's first expert set starts at {} \
                     (ordinal {ordinal}), not expert 0",
                    slot.name
                )));
            }
            leaves.push(leaf.to_string());
            rel.push(slot.off.checked_sub(slots[0].off).ok_or_else(|| {
                Error::new("mtp78-device: the routed-on-demand window offsets underflow")
            })?);
            len.push(slot.len);
        }
        let stride = slots[per_expert].off.checked_sub(slots[0].off).ok_or_else(|| {
            Error::new("mtp78-device: the routed-on-demand window stride underflows")
        })?;
        if stride == 0 || stride % SLOT_ALIGN != 0 {
            return Err(Error::new(format!(
                "mtp78-device: the routed-expert stride is {stride} B, not a non-zero multiple of \
                 the {SLOT_ALIGN} B slot alignment; a cache cannot address this family, use \
                 {MTP78_STAGE_MODE_ENV}=window"
            )));
        }
        for expert in 0..n_experts {
            for (i, leaf) in leaves.iter().enumerate() {
                let slot = &slots[expert * per_expert + i];
                let want = format!("{prefix}{expert}.{leaf}");
                let want_off = slots[0].off + expert * stride + rel[i];
                if slot.name != want || slot.off != want_off {
                    return Err(Error::new(format!(
                        "mtp78-device: the layer-{MTP_LAYER} routed family is not uniformly laid \
                         out at expert {expert} sub-slot {i}: the plan has {} at offset {} B, the \
                         cache addresses {want} at {want_off} B; use {MTP78_STAGE_MODE_ENV}=window",
                        slot.name, slot.off
                    )));
                }
            }
        }
        let head = weights.trunk_head_slot()?;
        let head_off = cache_experts
            .checked_mul(stride)
            .ok_or_else(|| Error::new("mtp78-device: the routed-on-demand window offset overflows"))?;
        if head_off % SLOT_ALIGN != 0 {
            return Err(Error::new(format!(
                "mtp78-device: the routed-on-demand trunk-head offset {head_off} B is not \
                 {SLOT_ALIGN} B aligned"
            )));
        }
        if plan.streamed_arena_bytes == 0 {
            return Err(Error::new(format!(
                "mtp78-device: the residency plan's streamed window is 0 B, so the layer-{MTP_LAYER} \
                 routed-expert family has no window to stage"
            )));
        }
        Ok(Self {
            prefix,
            leaves,
            rel,
            len,
            stride,
            n_experts,
            head_name: head.name.clone(),
            head_len: head.len,
            head_off,
        })
    }

    /// The tensor names of one expert set, in plan leaf order.
    fn names(&self, expert: u16) -> Vec<String> {
        self.leaves
            .iter()
            .map(|leaf| format!("{}{}.{}", self.prefix, expert, leaf))
            .collect()
    }

    /// The expert ordinal and leaf index of one routed-family name.
    fn split(&self, name: &str) -> Option<(u16, usize)> {
        let rest = name.strip_prefix(&self.prefix)?;
        let (ordinal, leaf) = rest.split_once('.')?;
        let expert = ordinal.parse::<u16>().ok()?;
        if expert as usize >= self.n_experts {
            return None;
        }
        let i = self.leaves.iter().position(|want| want == leaf)?;
        Some((expert, i))
    }

    /// The slot of one routed tensor at cache index `cache_index`.
    fn slot_at(&self, cache_index: usize, expert: u16, sub: usize) -> TensorSlot {
        TensorSlot {
            name: format!("{}{}.{}", self.prefix, expert, self.leaves[sub]),
            off: cache_index * self.stride + self.rel[sub],
            len: self.len[sub],
        }
    }

    /// The whole-window byte need of this family plus the trunk head, for the evidence line.
    fn full_window_bytes(&self, plan: &ResidencyPlan) -> u64 {
        plan.streamed_arena_bytes + self.head_len as u64
    }
}

/// The routed-on-demand fill state: which expert sits in which cache set, the LRU order and
/// the byte/tensor counters.
#[derive(Default)]
struct LazyState {
    cache_of: std::collections::BTreeMap<u16, usize>,
    order: std::collections::VecDeque<u16>,
    head_staged: bool,
    bytes: u64,
    tensors: u64,
    hits: u64,
    misses: u64,
}

/// The caller's checkpoint read closure: the same entrance the whole-window staging uses.
pub type ReadSlotFn = Box<dyn Fn(&str) -> Result<Vec<u8>> + Send + Sync>;

/// One routed-on-demand window: a bounded cache arena, the caller's checkpoint read closure
/// and the fill state. The closure is the **same** entrance the whole-window staging uses, so
/// the lazy path is not a second weight source.
struct LazyWindow {
    arena: std::sync::Mutex<WeightArena>,
    read: ReadSlotFn,
    state: std::sync::Mutex<LazyState>,
    geometry: LazyGeometry,
    cache_experts: usize,
    full_window_bytes: u64,
}

impl LazyWindow {
    fn lock_state(&self) -> Result<std::sync::MutexGuard<'_, LazyState>> {
        self.state.lock().map_err(|_| {
            Error::new(
                "mtp78-device: the routed-on-demand window state lock is poisoned; the staged set \
                 can no longer be trusted, so the read is refused",
            )
        })
    }

    fn lock_arena(&self) -> Result<std::sync::MutexGuard<'_, WeightArena>> {
        self.arena.lock().map_err(|_| {
            Error::new(
                "mtp78-device: the routed-on-demand window arena lock is poisoned; the staged \
                 bytes can no longer be trusted, so the read is refused",
            )
        })
    }

    fn head_slot(&self) -> TensorSlot {
        TensorSlot {
            name: self.geometry.head_name.clone(),
            off: self.geometry.head_off,
            len: self.geometry.head_len,
        }
    }

    /// Every currently cached expert's six slots at its cache set.
    fn cached_slots(&self, state: &LazyState) -> Vec<TensorSlot> {
        let per_expert = self.geometry.leaves.len();
        let mut slots = Vec::with_capacity(state.cache_of.len() * per_expert);
        for (&expert, &cache_index) in state.cache_of.iter() {
            for sub in 0..per_expert {
                slots.push(self.geometry.slot_at(cache_index, expert, sub));
            }
        }
        slots
    }

    /// Stage the trunk head once, on first use.
    fn stage_head(&self) -> Result<()> {
        {
            let state = self.lock_state()?;
            if state.head_staged {
                return Ok(());
            }
        }
        let raw = (self.read)(&self.geometry.head_name)?;
        if raw.len() != self.geometry.head_len {
            return Err(Error::new(format!(
                "mtp78-device: the routed-on-demand window read {} byte(s) for the trunk {}, the \
                 plan slot is {} B; a short or long tensor is refused rather than truncated",
                raw.len(),
                self.geometry.head_name,
                self.geometry.head_len
            )));
        }
        let mut state = self.lock_state()?;
        let mut slots = self.cached_slots(&state);
        slots.push(self.head_slot());
        let mut arena = self.lock_arena()?;
        arena.register(slots)?;
        arena.upload(&self.head_slot(), &raw)?;
        state.head_staged = true;
        state.bytes += raw.len() as u64;
        state.tensors += 1;
        Ok(())
    }

    /// The cache set this miss fills: a free set, else the least-recently-used one.
    fn pick_cache_index(&self, state: &LazyState) -> usize {
        let used: std::collections::BTreeSet<usize> = state.cache_of.values().copied().collect();
        for index in 0..self.cache_experts {
            if !used.contains(&index) {
                return index;
            }
        }
        let evict = state
            .order
            .front()
            .copied()
            .expect("a full cache has an order entry");
        state.cache_of[&evict]
    }

    /// Stage one expert set on demand and return the slot of the tensor `name`.
    fn ensure_expert(&self, expert: u16, sub: usize) -> Result<TensorSlot> {
        {
            let mut state = self.lock_state()?;
            if let Some(&cache_index) = state.cache_of.get(&expert) {
                state.hits += 1;
                if let Some(pos) = state.order.iter().position(|&e| e == expert) {
                    state.order.remove(pos);
                }
                state.order.push_back(expert);
                return Ok(self.geometry.slot_at(cache_index, expert, sub));
            }
        }
        let names = self.geometry.names(expert);
        let workers = mtp78_window_workers(names.len());
        check_mtp78_window_parallel(workers, names.len())?;
        let reads = stage_keys_parallel(&names, workers, |name| (self.read)(name))?;
        if reads.len() != names.len() {
            return Err(Error::new(format!(
                "mtp78-device: the routed-on-demand window asked for {} tensor(s) of expert \
                 {expert} and the staging helper returned {}",
                names.len(),
                reads.len()
            )));
        }
        let mut bytes = 0u64;
        for (i, raw) in reads.iter().enumerate() {
            if raw.len() != self.geometry.len[i] {
                return Err(Error::new(format!(
                    "mtp78-device: the routed-on-demand window read {} byte(s) for {} (expert \
                     ordinal {expert}), the plan slot is {} B; a short or long tensor is refused \
                     rather than truncated",
                    raw.len(),
                    names[i],
                    self.geometry.len[i]
                )));
            }
            bytes += raw.len() as u64;
        }
        let mut state = self.lock_state()?;
        let cache_index = self.pick_cache_index(&state);
        // Drop the evicted expert from the map before the registry is rebuilt: an evicted set
        // must not stay registered over bytes another expert will overwrite.
        if let Some(evicted) = state
            .cache_of
            .iter()
            .find(|(_, &index)| index == cache_index)
            .map(|(&evicted, _)| evicted)
        {
            state.cache_of.remove(&evicted);
            if let Some(pos) = state.order.iter().position(|&e| e == evicted) {
                state.order.remove(pos);
            }
        }
        let mut slots = self.cached_slots(&state);
        for slot in (0..self.geometry.leaves.len())
            .map(|i| self.geometry.slot_at(cache_index, expert, i))
        {
            slots.push(slot);
        }
        if state.head_staged {
            slots.push(self.head_slot());
        }
        let mut arena = self.lock_arena()?;
        arena.register(slots).map_err(|e| {
            Error::new(format!(
                "mtp78-device: the routed-on-demand window's cache registry refused expert \
                 {expert}: {e}"
            ))
        })?;
        for (i, raw) in reads.iter().enumerate() {
            let slot = self.geometry.slot_at(cache_index, expert, i);
            arena.upload(&slot, raw).map_err(|e| {
                Error::new(format!(
                    "mtp78-device: the routed-on-demand window could not upload {}: {e}",
                    slot.name
                ))
            })?;
        }
        state.cache_of.insert(expert, cache_index);
        state.order.push_back(expert);
        state.misses += 1;
        state.bytes += bytes;
        state.tensors += reads.len() as u64;
        Ok(self.geometry.slot_at(cache_index, expert, sub))
    }

    /// Read one routed-family tensor or the trunk head, staging on first use.
    fn read(&self, name: &str) -> Result<Vec<u8>> {
        if name == self.geometry.head_name {
            self.stage_head()?;
            let arena = self.lock_arena()?;
            return arena.read_slot_bytes(&self.head_slot());
        }
        let (expert, sub) = self.geometry.split(name).ok_or_else(|| {
            Error::new(format!(
                "mtp78-device: the routed-on-demand window holds only the layer-{MTP_LAYER} \
                 routed-expert family and the trunk {}; {name} is not one of its slots",
                self.geometry.head_name
            ))
        })?;
        let slot = self.ensure_expert(expert, sub)?;
        let arena = self.lock_arena()?;
        arena.read_slot_bytes(&slot)
    }

    fn fill(&self) -> Result<Mtp78LazyFill> {
        let state = self.lock_state()?;
        let mut staged_experts: Vec<u16> = state.cache_of.keys().copied().collect();
        staged_experts.sort_unstable();
        Ok(Mtp78LazyFill {
            cache_experts: self.cache_experts,
            experts_staged: staged_experts.len(),
            tensors: state.tensors,
            bytes: state.bytes,
            hits: state.hits,
            misses: state.misses,
            full_window_bytes: self.full_window_bytes,
            staged_experts,
        })
    }
}

/// The layer-78 MTP **staged streamed window**: the bytes of the layer's routed-expert
/// family (the `LayerPlan.streamed` set) plus the trunk `lm_head.weight`, staged into one
/// host-visible [`WeightArena`] the eight ops read through
/// [`WeightArena::read_slot_bytes`].
///
/// The arena is addressed exactly as `ResidencyPlan` declares the two spaces: the routed
/// experts keep their layer-local window offsets, and the trunk head is rebased into the
/// window's aligned tail. The resident half stays in the caller's resident arena; this
/// window is the only source the provider routes the streamed half to.
///
/// [`Self::attach`] takes a caller-allocated arena (the sandbox path uses a pinned
/// allocation, which is host-visible); [`Self::alloc_host`] allocates one. Either way the
/// slot set comes from [`DeviceDraftWeights`] -- there is no private weight path.
pub struct Mtp78StagedWindow {
    /// The whole-window arena; `None` in [`Mtp78StageMode::RoutedOnDemand`], whose bounded
    /// cache lives in `lazy` (one arena per window, never two weight paths).
    arena: Option<WeightArena>,
    /// The routed-expert slots (plan window offsets) then the rebased trunk head. This is the
    /// **plan's** slot table (metadata), so a read can be checked and sized in both modes.
    slots: Vec<TensorSlot>,
    trunk_head: TensorSlot,
    workers: usize,
    staged: bool,
    bytes: u64,
    /// The routed-on-demand window, when that mode was selected.
    lazy: Option<LazyWindow>,
}

impl Mtp78StagedWindow {
    /// The bytes one window needs: the layer-local streamed window plus the aligned tail the
    /// rebased trunk head occupies. A zero-byte streamed plan or a missing trunk head is a
    /// named refusal here, before any arena is allocated.
    pub fn needed_bytes(weights: &DeviceDraftWeights, plan: &ResidencyPlan) -> Result<u64> {
        let head = weights.trunk_head_slot()?;
        let streamed = plan.streamed_arena_bytes;
        if streamed == 0 {
            return Err(Error::new(format!(
                "mtp78-device: the residency plan's streamed window is 0 B, so the layer-{MTP_LAYER} \
                 routed-expert family has no window to stage; the plan's streamed set is the one \
                 source of that window (LayerPlan.streamed / ResidencyPlan::streamed_arena_bytes)"
            )));
        }
        let streamed = usize::try_from(streamed).map_err(|_| {
            Error::new(format!(
                "mtp78-device: the streamed window of {streamed} B does not fit this host's \
                 address space"
            ))
        })?;
        let end = streamed.checked_add(head.len).ok_or_else(|| {
            Error::new(format!(
                "mtp78-device: the streamed window plus the {} B trunk {} overflows the byte \
                 address space",
                head.len, head.name
            ))
        })?;
        Ok(window_align_up(end)? as u64)
    }

    /// Build the window over a caller-allocated arena.
    ///
    /// The layer-78 routed-expert family is checked for its contiguous checkpoint count
    /// (a gap or a wrong ordinal is refused by name), the trunk head must be a planned slot,
    /// and the arena must be at least [`Self::needed_bytes`]. The slots are registered in the
    /// arena, so a later read of an unregistered slot is refused exactly as the arena's own
    /// entrance refuses one.
    pub fn attach(
        weights: &DeviceDraftWeights,
        plan: &ResidencyPlan,
        arena: WeightArena,
    ) -> Result<Self> {
        weights.require_checkpoint_expert_family()?;
        let head = weights.trunk_head_slot()?.clone();
        let need = Self::needed_bytes(weights, plan)?;
        if (arena.bytes() as u64) < need {
            return Err(Error::new(format!(
                "mtp78-device: the streamed window arena is {} B, the layer-{MTP_LAYER} window \
                 needs {need} B ({} B of streamed routed experts + the {} B trunk {})",
                arena.bytes(),
                plan.streamed_arena_bytes,
                head.len,
                head.name
            )));
        }
        let streamed = plan.streamed_arena_bytes as usize;
        let trunk_head = TensorSlot {
            name: head.name.clone(),
            off: streamed,
            len: head.len,
        };
        let mut slots: Vec<TensorSlot> = weights.expert_slots().to_vec();
        slots.push(trunk_head.clone());
        let mut arena = arena;
        arena.register(slots.clone()).map_err(|e| {
            Error::new(format!(
                "mtp78-device: the layer-{MTP_LAYER} streamed window slots cannot be registered in \
                 the staging arena: {e}"
            ))
        })?;
        Ok(Self {
            arena: Some(arena),
            slots,
            trunk_head,
            workers: 0,
            staged: false,
            bytes: 0,
            lazy: None,
        })
    }

    /// The routed-on-demand window's byte need: the cache of `cache_experts` expert sets plus
    /// the trunk head, aligned. This is the window's budget: it is `cache_experts / n_experts` of
    /// [`Self::needed_bytes`] for the routed family.
    pub fn needed_bytes_routed(
        weights: &DeviceDraftWeights,
        plan: &ResidencyPlan,
        cache_experts: usize,
    ) -> Result<u64> {
        let geometry = LazyGeometry::from_weights(weights, plan, cache_experts)?;
        let end = geometry
            .head_off
            .checked_add(geometry.head_len)
            .ok_or_else(|| {
                Error::new(format!(
                    "mtp78-device: the routed-on-demand window's {} B cache plus the {} B trunk \
                     {} overflows the byte address space",
                    geometry.head_off, geometry.head_len, geometry.head_name
                ))
            })?;
        Ok(window_align_up(end)? as u64)
    }

    /// Build a **routed-on-demand** window over a caller-allocated arena and the caller's
    /// checkpoint read closure.
    ///
    /// The routed family must be uniformly laid out so a bounded cache can address it; a family
    /// that is not is refused by name and the caller falls back to [`Self::attach`] (the
    /// whole-window mode). Nothing is read here: the trunk head is staged on its first read and
    /// each routed expert set on its first use, through the same parallel helper the whole
    /// window uses.
    pub fn attach_routed<F>(
        weights: &DeviceDraftWeights,
        plan: &ResidencyPlan,
        arena: WeightArena,
        cache_experts: usize,
        read: F,
    ) -> Result<Self>
    where
        F: Fn(&str) -> Result<Vec<u8>> + Send + Sync + 'static,
    {
        let geometry = LazyGeometry::from_weights(weights, plan, cache_experts)?;
        let need = Self::needed_bytes_routed(weights, plan, cache_experts)?;
        if (arena.bytes() as u64) < need {
            return Err(Error::new(format!(
                "mtp78-device: the routed-on-demand window arena is {} B, {cache_experts} expert \
                 set(s) plus the {} B trunk {} need {need} B",
                arena.bytes(),
                geometry.head_len,
                geometry.head_name
            )));
        }
        let full_window_bytes = geometry.full_window_bytes(plan);
        let mut slots: Vec<TensorSlot> = weights.expert_slots().to_vec();
        let trunk_head = TensorSlot {
            name: geometry.head_name.clone(),
            off: geometry.head_off,
            len: geometry.head_len,
        };
        // The head is part of the readable surface in both modes, so a read of it is routed to
        // this window (and staged on first use) rather than refused as "not held".
        slots.push(trunk_head.clone());
        Ok(Self {
            arena: None,
            slots,
            trunk_head,
            workers: 0,
            staged: false,
            bytes: 0,
            lazy: Some(LazyWindow {
                arena: std::sync::Mutex::new(arena),
                read: Box::new(read),
                state: std::sync::Mutex::new(LazyState::default()),
                geometry,
                cache_experts,
                full_window_bytes,
            }),
        })
    }

    /// Allocate a pinned host-visible **routed-on-demand** window.
    pub fn alloc_host_routed<F>(
        weights: &DeviceDraftWeights,
        plan: &ResidencyPlan,
        cache_experts: usize,
        read: F,
    ) -> Result<Self>
    where
        F: Fn(&str) -> Result<Vec<u8>> + Send + Sync + 'static,
    {
        let need = Self::needed_bytes_routed(weights, plan, cache_experts)? as usize;
        let buf = mimo26f_kernels::DeviceBuf::alloc_pinned(need).map_err(|e| {
            Error::new(format!(
                "mtp78-device: the routed-on-demand window could not allocate {need} B of pinned \
                 host memory: {e}"
            ))
        })?;
        Self::attach_routed(weights, plan, WeightArena::attach(buf), cache_experts, read)
    }

    /// The mode this window is in.
    pub fn mode(&self) -> Mtp78StageMode {
        if self.lazy.is_some() {
            Mtp78StageMode::RoutedOnDemand
        } else {
            Mtp78StageMode::WholeWindow
        }
    }

    /// The routed-on-demand read entrance: stage the trunk head / the expert set on first use
    /// and return that tensor's bytes. In the whole-window mode this is [`Self::read_slot`].
    ///
    /// The provider routes every window-held name through here, so both modes share one byte
    /// entrance ([`WeightArena::read_slot_bytes`]) and one weight source (the caller's read
    /// closure); only *when* a tensor is read differs.
    pub fn read_name(&self, name: &str) -> Result<Vec<u8>> {
        if let Some(lazy) = &self.lazy {
            if self.slot(name).is_none() {
                return Err(Error::new(format!(
                    "mtp78-device: the staged streamed window does not hold {name}; only the {} \
                     layer-{MTP_LAYER} streamed slots and the trunk {} are readable here",
                    self.slots.len(),
                    self.trunk_head.name
                )));
            }
            return lazy.read(name);
        }
        self.read_slot(name)
    }

    /// The routed-on-demand fill: the staged experts, the bytes read and the whole-window byte
    /// need. `None` in the whole-window mode.
    pub fn lazy_fill(&self) -> Result<Option<Mtp78LazyFill>> {
        match &self.lazy {
            None => Ok(None),
            Some(lazy) => lazy.fill().map(Some),
        }
    }

    /// The staged routed experts, ascending. Empty in the whole-window mode: that mode's
    /// staged set is the plan's, not a selection (and [`Self::is_staged`] says which mode ran).
    pub fn staged_experts(&self) -> Result<Vec<u16>> {
        match &self.lazy {
            None => Ok(Vec::new()),
            Some(lazy) => Ok(lazy.fill()?.staged_experts),
        }
    }

    /// Allocate a host-visible (pinned, mapped) window and attach it.
    ///
    /// The host leg reads the arena's bytes through its host mapping (no device round trip),
    /// which is why the window is pinned rather than a VRAM allocation: it is the host leg's
    /// weight source, and the device leg's `compute_layer` triple owns its own streamed
    /// arena in the eager driver.
    pub fn alloc_host(weights: &DeviceDraftWeights, plan: &ResidencyPlan) -> Result<Self> {
        let need = Self::needed_bytes(weights, plan)? as usize;
        let buf = mimo26f_kernels::DeviceBuf::alloc_pinned(need).map_err(|e| {
            Error::new(format!(
                "mtp78-device: the layer-{MTP_LAYER} streamed window could not allocate {need} B \
                 of pinned host memory: {e}"
            ))
        })?;
        Self::attach(weights, plan, WeightArena::attach(buf))
    }

    /// Stage the whole window through the project's parallel staging helper
    /// ([`stage_keys_parallel`], `std::thread::scope`, bounded chunks): every routed-expert
    /// slot and the trunk head is read by `read`, and the results are placed back at their
    /// request index, so the order and the bytes are the serial loop's.
    ///
    /// A read that fails, or a read whose length is not the plan slot's, is a named refusal
    /// naming the tensor (and the expert ordinal when the tensor is a routed expert); the
    /// arena is left registered, so the refusal is a staging failure and never a partial
    /// window that looks filled.
    pub fn stage<F>(&mut self, read: F) -> Result<Mtp78WindowFill>
    where
        F: Fn(&str) -> Result<Vec<u8>> + Sync,
    {
        if self.lazy.is_some() {
            return Err(Error::new(
                "mtp78-device: this window is routed-on-demand, so there is no whole \
                 window to stage; its expert sets are staged when the chain selects them. Use \
                 Mtp78StagedWindow::attach (or IG_MIMO26F_MTP78_STAGE_MODE=window) for the \
                 whole-window reference mode",
            ));
        }
        let keys: Vec<String> = self.slots.iter().map(|slot| slot.name.clone()).collect();
        let workers = mtp78_window_workers(keys.len());
        check_mtp78_window_parallel(workers, keys.len())?;
        let reads = stage_keys_parallel(&keys, workers, |name| read(name))?;
        if reads.len() != self.slots.len() {
            return Err(Error::new(format!(
                "mtp78-device: the streamed window asked for {} tensor(s) and the staging helper \
                 returned {}",
                self.slots.len(),
                reads.len()
            )));
        }
        let mut bytes = 0u64;
        let mut arena = self.arena.take().ok_or_else(|| {
            Error::new("mtp78-device: the whole-window staging has no arena to upload into")
        })?;
        for (slot, raw) in self.slots.iter().zip(reads.iter()) {
            if raw.len() != slot.len {
                self.arena = Some(arena);
                let ordinal = window_expert_ordinal(&slot.name)
                    .map(|e| format!(" (expert ordinal {e})"))
                    .unwrap_or_default();
                return Err(Error::new(format!(
                    "mtp78-device: the streamed window read {} byte(s) for {}{ordinal}, the plan \
                     slot is {} B; a short or long tensor is refused rather than truncated",
                    raw.len(),
                    slot.name,
                    slot.len
                )));
            }
            if let Err(e) = arena.upload(slot, raw) {
                self.arena = Some(arena);
                return Err(Error::new(format!(
                    "mtp78-device: the streamed window could not upload {}: {e}",
                    slot.name
                )));
            }
            bytes += raw.len() as u64;
        }
        self.arena = Some(arena);
        self.workers = workers;
        self.staged = true;
        self.bytes = bytes;
        Ok(Mtp78WindowFill {
            tensors: self.slots.len(),
            experts: self.slots.len().saturating_sub(1) / crate::resident::EXPERT_SUBSLOT_SUFFIXES.len(),
            trunk_head: self.trunk_head.name.clone(),
            bytes,
            workers,
        })
    }

    /// The slot this window staged for `name`, or `None` when it did not stage it.
    pub fn slot(&self, name: &str) -> Option<&TensorSlot> {
        self.slots.iter().find(|slot| slot.name == name)
    }

    /// Read one staged slot back through [`WeightArena::read_slot_bytes`]. A slot this
    /// window did not stage is the arena's own named "not registered" refusal, so the private
    /// path is refused here too.
    ///
    /// In the routed-on-demand mode the name is staged on first use through
    /// [`Self::read_name`], so this entrance is mode-agnostic.
    pub fn read_slot(&self, name: &str) -> Result<Vec<u8>> {
        if let Some(lazy) = &self.lazy {
            return lazy.read(name);
        }
        let slot = self.slot(name).ok_or_else(|| {
            Error::new(format!(
                "mtp78-device: the staged streamed window does not hold {name}; only the {} \
                 layer-{MTP_LAYER} streamed slots and the trunk {} are readable here",
                self.slots.len(),
                self.trunk_head.name
            ))
        })?;
        self.arena
            .as_ref()
            .expect("a whole-window window has an arena")
            .read_slot_bytes(slot)
    }

    /// The whole-window arena, `None` in the routed-on-demand mode (whose cache arena is
    /// private to its fill state).
    pub fn arena(&self) -> Option<&WeightArena> {
        self.arena.as_ref()
    }

    /// The trunk head slot, rebased into this window.
    pub fn trunk_head_slot(&self) -> &TensorSlot {
        &self.trunk_head
    }

    /// Whether the window can serve reads: the whole window after [`Self::stage`], or a
    /// routed-on-demand window as soon as it is built (it stages on demand).
    pub fn is_staged(&self) -> bool {
        self.staged || self.lazy.is_some()
    }

    /// The staged bytes: the whole window's fill in the whole-window mode, `0` before
    /// [`Self::stage`] runs; the routed-on-demand mode reports its measured fill through
    /// [`Self::lazy_fill`] instead (the set grows while the chain runs).
    pub fn staged_bytes(&self) -> u64 {
        self.bytes
    }

    /// The worker count of the last staging, `0` before it runs (and in the routed-on-demand
    /// mode, whose per-expert staging is a six-key parallel read).
    pub fn workers(&self) -> usize {
        self.workers
    }
}

// ---------------------------------------------------------------------------
// Piece (ii): the production eight-entry device table
// ---------------------------------------------------------------------------
//
// The table binds each frozen op to the **declared existing entry** it reuses, validates
// the frozen step, the forced-`Publish` owner and the layer-78 indexer-K cache address
// (`full_layers.len()`) before any dispatch, and then walks the ops. The five
// device-order-exact ops dispatch to `mimo26f_kernels::norm::rms_norm_device` /
// `mimo26f_kernels::lm_head::lm_head_gemv_device`; the attention/indexer/moe triple is the
// eager driver's `compute_layer(MTP_LAYER)`. No new kernel enters the chain.
//
// In a declarations-only build the entries' handles cannot be constructed (the kernel
// arguments are `cudaMalloc` VRAM buffers and `EagerForwardDevice::new` refuses), so each
// op keeps a **named refusal** naming the exact lease-time fact instead of fabricating a
// digest. On a lease the table is opened on a CUDA device and the same dispatch runs.
//
// Op 7 (`lm_head`) is the one op whose tensor is not a layer-78 plan slot: it reuses the
// **trunk** head, so it reads `lm_head.weight` out of the eager driver's global resident set
// (`EagerForwardDevice::global_resident_view`, the `GLOBAL_LAYER` slot `cold_start` filled)
// and derives its output dimension from the checkpoint's declared vocabulary. That is the
// table's only device head source: the staged streamed window's rebased head slot serves the
// host leg, not a second device path.

/// The typed kind of the declared entry a frozen op reuses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mtp78EntryKind {
    /// `mimo26f_kernels::norm::rms_norm_device`.
    RmsNorm,
    /// `mimo26f_kernels::lm_head::lm_head_gemv_device`.
    Gemv,
    /// `forward_device::EagerForwardDevice::compute_layer`.
    ComputeLayer,
}

impl Mtp78EntryKind {
    /// The short name the entries detail line carries.
    pub fn name(self) -> &'static str {
        match self {
            Self::RmsNorm => "rms_norm",
            Self::Gemv => "gemv",
            Self::ComputeLayer => "compute_layer",
        }
    }

    /// The one permitted entry string of this kind.
    pub fn entry(self) -> &'static str {
        match self {
            Self::RmsNorm => "mimo26f_kernels::norm::rms_norm_device",
            Self::Gemv => "mimo26f_kernels::lm_head::lm_head_gemv_device",
            Self::ComputeLayer => "forward_device::EagerForwardDevice::compute_layer",
        }
    }
}

/// The typed kind of `op`'s declared entry, derived from the frozen chain.
pub fn mtp78_entry_kind(op: DraftChainOp) -> Mtp78EntryKind {
    match op {
        DraftChainOp::Hnorm | DraftChainOp::Enorm | DraftChainOp::SharedHeadNorm => {
            Mtp78EntryKind::RmsNorm
        }
        DraftChainOp::EhProj | DraftChainOp::DraftHead => Mtp78EntryKind::Gemv,
        DraftChainOp::Attention | DraftChainOp::Indexer | DraftChainOp::Moe => {
            Mtp78EntryKind::ComputeLayer
        }
    }
}

/// One op's binding: the frozen op, its declared entry, its typed kind and its order
/// class, all pinned from the frozen step / the order-class table.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Mtp78EntryBinding {
    pub index: usize,
    pub op: DraftChainOp,
    pub entry: &'static str,
    pub kind: Mtp78EntryKind,
    pub class: OrderClass,
}

/// Derive the `eh_proj` GEMV's output width from the **staged bytes** and the
/// concatenation the op was handed, and pin it to the checkpoint geometry.
///
/// The device GEMV used to carry the output width as a bare literal (`6144`). The host leg
/// derives its width from `Mtp78Shape::checkpoint().hidden`, so a literal that ever
/// disagrees with the checkpoint would make the two legs run different row strides and
/// produce a `layer_input` mismatch with no arithmetic bug. This function removes the
/// literal: the width is `slot_len / 2 / in_dim` (the staged bf16 `[out, in]` rows) and it
/// must equal the checkpoint's `hidden`, otherwise the op refuses **by name before any
/// launch** with both widths and the byte length.
pub fn check_mtp78_eh_proj_geometry(
    slot_len: usize,
    in_dim: usize,
    expected_out: usize,
) -> Result<usize> {
    if in_dim == 0 {
        return Err(Error::new(
            "mtp78-device: the eh_proj GEMV was handed an empty concatenation, so its row \
             stride is undefined",
        ));
    }
    let per_row = in_dim.checked_mul(2).ok_or_else(|| {
        Error::new(format!(
            "mtp78-device: the eh_proj concatenation is {in_dim} value(s) wide, whose bf16 row \
             overflows the byte address space"
        ))
    })?;
    if slot_len == 0 || !slot_len.is_multiple_of(per_row) {
        return Err(Error::new(format!(
            "mtp78-device: the staged eh_proj weight is {slot_len} B, not a whole number of \
             {per_row} B rows of {in_dim} bf16 value(s); the GEMV would read the wrong row \
             stride"
        )));
    }
    let out_dim = slot_len / per_row;
    if out_dim != expected_out {
        return Err(Error::new(format!(
            "mtp78-device: the staged eh_proj weight is {slot_len} B = {out_dim} x {in_dim} \
             bf16, but the checkpoint geometry expects {expected_out} output rows \
             (Mtp78Shape::checkpoint().hidden); the device and host legs would run different \
             row strides"
        )));
    }
    Ok(out_dim)
}

/// Check the trunk head the layer-78 draft-head op is about to run against the checkpoint's
/// own geometry and the activation it consumes.
///
/// `out_dim` is the checkpoint's declared `lm_head.weight` out-dimension -- the checkpoint
/// vocab -- never a literal, and `in_dim` is its row width. The `shared_head.norm` output
/// must be exactly `in_dim` value(s) wide, and the staged BF16 head slot must be exactly
/// `out_dim * in_dim * 2` B. A disagreement is refused by name **before** the GEMV, so a
/// wrong vocabulary dimension cannot surface as the kernel's shape-free buffer error.
pub fn check_mtp78_trunk_head_geometry(
    name: &str,
    in_dim: u32,
    out_dim: u32,
    slot_len: usize,
    normed_width: usize,
) -> Result<()> {
    if in_dim as usize != normed_width {
        return Err(Error::new(format!(
            "mtp78-device: {name} declares in_dim {in_dim}, but the shared_head.norm output is \
             {normed_width} value(s) wide; the draft-head GEMV would read the wrong row stride"
        )));
    }
    if out_dim == 0 {
        return Err(Error::new(format!(
            "mtp78-device: {name} declares out_dim 0, so the draft head has no vocabulary \
             dimension to produce logits over"
        )));
    }
    let expected = (in_dim as usize)
        .checked_mul(out_dim as usize)
        .and_then(|elements| elements.checked_mul(2))
        .ok_or_else(|| {
            Error::new(format!(
                "mtp78-device: {name} geometry out_dim {out_dim} x in_dim {in_dim} overflows the \
                 byte address space"
            ))
        })?;
    if slot_len != expected {
        return Err(Error::new(format!(
            "mtp78-device: {name} declares out_dim {out_dim} x in_dim {in_dim} = {expected} B of \
             bf16, but the global resident slot is {slot_len} B; a wrong vocabulary dimension is \
             refused before the GEMV"
        )));
    }
    Ok(())
}

/// The production layer-78 device entry table: one dispatch arm per frozen op.
pub struct Mtp78EntryTable<'a> {
    arena: &'a WeightArena,
    weights: DeviceDraftWeights,
    body: Mtp78DeviceBody,
    bindings: Vec<Mtp78EntryBinding>,
    stream: Option<mimo26f_kernels::Stream>,
    stream_refusal: Option<String>,
    eager: Option<EagerForwardDevice>,
    eager_refusal: Option<String>,
    prev_hidden: Option<Vec<f32>>,
    h_norm: Option<Vec<f32>>,
    e_norm: Option<Vec<f32>>,
    layer_input: Option<Vec<f32>>,
    mlp_out: Option<Vec<f32>>,
    normed: Option<Vec<f32>>,
    /// The input face's two data halves as the device leg read them: the accepted token's
    /// raw embedding row (before the mask) and the masked row the `Enorm` norm consumed.
    embeds: Option<Vec<f32>>,
    enorm_input: Option<Vec<f32>>,
    /// The operands the `Enorm` entry consumed (weight values/dtype, width, eps, pre-sqrt
    /// sum of squares), captured at the one point that holds them.
    enorm_operands: Option<Mtp78EnormOperands>,
    /// When true, the `Enorm` entry launches the additive probe tap and reads the device
    /// input/output/sum-of-squares back. Default false: the product path and its traffic are
    /// unchanged unless a caller explicitly asks for the diagnostic.
    enorm_probe_enabled: bool,
    /// The device-side readbacks of the probed `Enorm` call, when the probe is enabled.
    enorm_probe: Option<Mtp78EnormProbeReadback>,
    /// The `[e_norm, h_norm]` concatenation the `eh_proj` GEMV consumed.
    eh_proj_cat: Option<Vec<f32>>,
    /// True once the attention op ran the one execution-granularity layer-78 body. The
    /// frozen chain's `attention`/`indexer`/`moe` triple shares that one body (docs O5:
    /// the chain order is plan granularity), so the two later ops are covered by this call
    /// and never re-run it.
    layer_body_ran: bool,
    /// The body's post-layer hidden read back after that call: the residual-fused value the
    /// frozen chain's `moe` op carries as `mlp_out`.
    layer_body_output: Option<Vec<f32>>,
    /// The body-face sub-witnesses the eager driver read back **inside** the one
    /// `compute_layer` call: the attention op's output including its residual
    /// (`attention_out`), the MLP half's own output before its residual (`moe_out`) and the
    /// indexer's published top-k set. A quantity the body did not produce is a named
    /// refusal in [`Mtp78EntryTable::body_face_vectors`], never a fabricated digest.
    body_attention: Option<Vec<f32>>,
    body_moe: Option<Vec<f32>>,
    body_index: Option<Vec<u32>>,
    /// The MoE bisect's own sub-witnesses, read back from the same body execution: the
    /// post-attention normed row the router consumed, the router's selection (ids and
    /// weights), and the routed and shared contributions kept apart.
    body_moe_input: Option<Vec<f32>>,
    body_routed: Option<Vec<f32>>,
    body_shared: Option<Vec<f32>>,
    body_routing: Option<(Vec<u32>, Vec<f32>)>,
    /// The exact vector the `shared_head.norm` entry was handed (the body face's
    /// `norm_input`), captured where the entry builds its activation.
    body_norm_input: Option<Vec<f32>>,
    /// The MoE-input face's extra device rows: the pre-residual `o_proj` projection and the
    /// widened f32 post-attention norm weight the kernel read.
    body_attention_proj: Option<Vec<f32>>,
    body_norm_weight: Option<Vec<f32>>,
    launched: Vec<usize>,
}

impl<'a> Mtp78EntryTable<'a> {
    /// Bind the eight declared entries over `weights`, pin the body and try to open the
    /// device handles.
    ///
    /// Every refusal here happens **before** any dispatch: a permuted step, a renamed or
    /// substituted entry, a wrong order class, a trunk-owned indexer or a wrong
    /// indexer-K cache address is refused by name.
    pub fn open(
        full_layers: &[u16],
        weights: &DeviceDraftWeights,
        arena: &'a WeightArena,
    ) -> Result<Self> {
        let body = prepare_mtp78_device_body(full_layers, weights)?;
        check_mtp78_device_step(&MTP78_DEVICE_STEP)?;
        let classes = check_mtp78_op_order_classes()?;
        let role = check_mtp78_device_indexer_owner(full_layers)?;
        if role != IndexCarryRole::Publish {
            return Err(Error::new(format!(
                "mtp78-device: the entry table's indexer owner is {:?}, the layer-78 predicate \
                 must force Publish",
                role
            )));
        }
        let slot = check_mtp78_indexer_cache_address(full_layers)?;
        if slot != body.indexer_cache_slot {
            return Err(Error::new(format!(
                "mtp78-device: the entry table pinned indexer_cache_slot={} but the body prepared \
                 {slot}",
                body.indexer_cache_slot
            )));
        }
        let mut bindings = Vec::with_capacity(MTP78_DEVICE_STEP.len());
        for (index, op) in MTP78_DEVICE_STEP.iter().enumerate() {
            let kind = mtp78_entry_kind(op.op);
            if op.entry != kind.entry() {
                return Err(Error::new(format!(
                    "mtp78-device: the entry table's op {index} ({}) is {} but its typed kind {} \
                     declares {}; a renamed or substituted entry is refused",
                    op.op.name(),
                    op.entry,
                    kind.name(),
                    kind.entry()
                )));
            }
            bindings.push(Mtp78EntryBinding {
                index,
                op: op.op,
                entry: op.entry,
                kind,
                class: classes[index],
            });
        }
        let (stream, stream_refusal) = match mimo26f_kernels::Stream::new_nonblocking() {
            Ok(stream) => (Some(stream), None),
            Err(e) => (
                None,
                Some(format!(
                    "the device entries need a CUDA stream and this build could not open one: {e}"
                )),
            ),
        };
        let eager_refusal = Some(format!(
            "the attention/indexer/moe triple dispatches through \
             forward_device::EagerForwardDevice::compute_layer_with_indexer_cache({MTP_LAYER}) at \
             indexer_cache_slot={slot} (the forced-Publish pin), but this declarations-only \
             build cannot construct the driver: EagerForwardDevice::new allocates its resident \
             and streamed weight arenas with cudaMalloc VRAM, which the stub build refuses. The \
             lease must open the driver on a CUDA device, install its KV arena with the head's \
             dedicated indexer slot {slot} reserved, and install it through \
             Mtp78EntryTable::with_eager"
        ));
        Ok(Self {
            arena,
            weights: weights.clone(),
            body,
            bindings,
            stream,
            stream_refusal,
            eager: None,
            eager_refusal,
            prev_hidden: None,
            h_norm: None,
            e_norm: None,
            layer_input: None,
            mlp_out: None,
            normed: None,
            embeds: None,
            enorm_input: None,
            enorm_operands: None,
            enorm_probe_enabled: false,
            enorm_probe: None,
            eh_proj_cat: None,
            layer_body_ran: false,
            layer_body_output: None,
            body_attention: None,
            body_moe: None,
            body_index: None,
            body_moe_input: None,
            body_routed: None,
            body_shared: None,
            body_routing: None,
            body_norm_input: None,
            body_attention_proj: None,
            body_norm_weight: None,
            launched: Vec::new(),
        })
    }

    /// Install the lease's eager driver instance, so the compute_layer triple dispatches
    /// through it instead of keeping its named refusal.
    pub fn with_eager(mut self, eager: EagerForwardDevice) -> Self {
        self.eager = Some(eager);
        self.eager_refusal = None;
        self
    }

    /// Enable the additive `enorm` device probe.
    ///
    /// With the probe enabled the `Enorm` entry launches
    /// `mimo26f_kernels::norm::rms_norm_probe_device` (the **same** kernel with the additive
    /// sum-of-squares tap) instead of `rms_norm_device`, and reads the input row, the output
    /// and the tap back from the device. Off by default, so a caller that does not ask for
    /// the diagnostic gets exactly the product path: the same allocations, the same
    /// `rms_norm_device` call and no extra readback traffic.
    pub fn with_enorm_probe(mut self) -> Self {
        self.enorm_probe_enabled = true;
        self
    }

    /// Whether the additive `enorm` device probe is enabled.
    pub fn enorm_probe_enabled(&self) -> bool {
        self.enorm_probe_enabled
    }

    /// The probed `Enorm` call's device-side readbacks, when the probe ran.
    pub fn enorm_probe(&self) -> Option<&Mtp78EnormProbeReadback> {
        self.enorm_probe.as_ref()
    }

    /// The prepared body (frozen plan, owner, order classes, cache slot).
    pub fn body(&self) -> &Mtp78DeviceBody {
        &self.body
    }

    /// The eight bindings, in the frozen order.
    pub fn bindings(&self) -> &[Mtp78EntryBinding] {
        &self.bindings
    }

    /// The pinned layer-78 indexer-K cache slot (`full_layers.len()`).
    pub fn indexer_cache_slot(&self) -> u32 {
        self.body.indexer_cache_slot
    }

    /// The op indices dispatched so far, in order.
    pub fn launched(&self) -> &[usize] {
        &self.launched
    }

    /// The input face's six sub-digests, read back from the values the eight launched ops
    /// actually consumed and produced.
    ///
    /// This is the device leg's half of the bisect: the raw accepted-token row, the masked
    /// row `Enorm` was handed, the consumed post-final-norm hidden, the two norm outputs and
    /// the `eh_proj` concatenation. A quantity this launch never produced is a named
    /// refusal, never a fabricated digest. Only call it after a completed launch.
    pub fn input_face_digests(&self) -> Result<Mtp78InputFaceDigests> {
        let embeds = self.embeds.as_ref().ok_or_else(|| {
            Error::new(
                "mtp78-device: the input-face witness needs the raw embedding row the Enorm op \
                 consumed, but no Enorm op ran",
            )
        })?;
        let masked = self.enorm_input.as_ref().ok_or_else(|| {
            Error::new(
                "mtp78-device: the input-face witness needs the masked embedding row Enorm was \
                 handed, but no Enorm op ran",
            )
        })?;
        let prev_hidden = self.prev_hidden.as_ref().ok_or_else(|| {
            Error::new(
                "mtp78-device: the input-face witness needs the consumed post-final-norm hidden, \
                 but no Hnorm op ran",
            )
        })?;
        let e_norm = self.e_norm.as_ref().ok_or_else(|| {
            Error::new("mtp78-device: the input-face witness needs enorm's output")
        })?;
        let h_norm = self.h_norm.as_ref().ok_or_else(|| {
            Error::new("mtp78-device: the input-face witness needs hnorm's output")
        })?;
        let cat = self.eh_proj_cat.as_ref().ok_or_else(|| {
            Error::new(
                "mtp78-device: the input-face witness needs the concatenation the eh_proj GEMV \
                 consumed",
            )
        })?;
        let enorm = self.enorm_operands.clone().ok_or_else(|| {
            Error::new(
                "mtp78-device: the input-face witness needs the enorm operand witness (the \
                 weight bytes, dtype, width, eps and pre-sqrt sum of squares the Enorm entry \
                 consumed), but no Enorm op ran",
            )
        })?;
        Ok(Mtp78InputFaceDigests {
            embeds_sha: digest_f32(embeds),
            masked_sha: digest_f32(masked),
            prev_hidden_sha: digest_f32(prev_hidden),
            enorm_out_sha: digest_f32(e_norm),
            hnorm_out_sha: digest_f32(h_norm),
            cat_sha: digest_f32(cat),
            enorm,
        })
    }

    /// True when a lease opened the eager driver into the table.
    pub fn eager_bound(&self) -> bool {
        self.eager.is_some()
    }

    /// The layer-78 **body face**'s device-side values, read back from the execution that
    /// ran the body.
    ///
    /// This is the device leg's half of the body bisect. Every value is what the body
    /// actually produced: the attention op's output including its residual, the MLP half's
    /// own output, the index set the indexer published, the body's residual sum
    /// (`read_hidden_row`), the vector the `shared_head.norm` entry was handed and its
    /// output. A quantity this launch never produced is a named refusal, never a fabricated
    /// digest. Only call it after a completed launch.
    pub fn body_face_vectors(&self) -> Result<Mtp78BodyFaceVectors> {
        let attention = self.body_attention.clone().ok_or_else(|| {
            Error::new(
                "mtp78-device: the body-face 'attention' sub-witness needs the post-attention \
                 residual row the layer-78 body produced, but the eager driver read none back; \
                 the body sub-observation must be enabled before the body runs",
            )
        })?;
        let index_topk = self.body_index.clone().ok_or_else(|| {
            Error::new(
                "mtp78-device: the body-face 'indexer' sub-witness needs the top-k set the \
                 layer-78 indexer published, but the eager driver read none back",
            )
        })?;
        let moe_out = self.body_moe.clone().ok_or_else(|| {
            Error::new(
                "mtp78-device: the body-face 'moe_out' sub-witness needs the MLP half's own \
                 output, but the eager driver read none back",
            )
        })?;
        let moe_input = self.body_moe_input.clone().ok_or_else(|| {
            Error::new(
                "mtp78-device: the body-face 'moe_input' sub-witness needs the post-attention \
                 RMSNorm's output the router consumed, but the eager driver read none back; the \
                 body sub-observation must be enabled before the body runs",
            )
        })?;
        let (routing_indices, routing_weights) = self.body_routing.clone().ok_or_else(|| {
            Error::new(
                "mtp78-device: the body-face 'routing' sub-witness needs the expert ids and \
                 weights the router published, but the eager driver read none back",
            )
        })?;
        let routed = self.body_routed.clone().ok_or_else(|| {
            Error::new(
                "mtp78-device: the body-face 'routed' sub-witness needs the routed experts' \
                 weighted sum before the shared expert was added, but the eager driver read none \
                 back",
            )
        })?;
        let shared = self.body_shared.clone().ok_or_else(|| {
            Error::new(
                "mtp78-device: the body-face 'shared' sub-witness needs the shared expert's own \
                 output, but the eager driver read none back",
            )
        })?;
        let residual = self.layer_body_output.clone().ok_or_else(|| {
            Error::new(
                "mtp78-device: the body-face 'residual' sub-witness needs the layer-78 body \
                 output, but no body ran",
            )
        })?;
        let norm_input = self.body_norm_input.clone().ok_or_else(|| {
            Error::new(
                "mtp78-device: the body-face 'norm_input' sub-witness needs the vector the \
                 shared_head.norm entry was handed, but that entry did not run",
            )
        })?;
        let normed = self.normed.clone().ok_or_else(|| {
            Error::new(
                "mtp78-device: the body-face 'normed' sub-witness needs shared_head.norm's \
                 output, but that entry did not run",
            )
        })?;
        Ok(Mtp78BodyFaceVectors {
            attention,
            index_topk,
            moe_input,
            routing_indices,
            routing_weights,
            routed,
            shared,
            moe_out,
            residual,
            norm_input,
            normed,
        })
    }

    /// The layer-78 **MoE-input face**: the three pieces of `moe_input`'s ancestry, device
    /// rows read back from the execution that ran the body and hosted values from the
    /// device-order host step. Refuses by name when the body observation did not produce a
    /// row (never invents one).
    pub fn moe_input_face(&self, host: &Mtp78Step) -> Result<Mtp78MoeInputFace> {
        let need = |v: &Option<Vec<f32>>, what: &str| {
            v.clone().ok_or_else(|| {
                Error::new(format!(
                    "mtp78-device: the MoE-input witness needs {what}, but the body observation                      read none back; enable it before the body runs"
                ))
            })
        };
        Ok(Mtp78MoeInputFace {
            device_attention_proj: need(
                &self.body_attention_proj,
                "the pre-residual o_proj row",
            )?,
            host_attention_proj: host.attention_proj.clone(),
            device_attention: need(&self.body_attention, "the post-residual attention row")?,
            host_attention: host.attention_out.clone(),
            device_norm_weight: need(
                &self.body_norm_weight,
                "the widened post-attention norm weight the kernel read",
            )?,
            host_norm_weight: host.moe_trace.norm_weight.clone(),
            device_moe_input: need(&self.body_moe_input, "the post-attention normed row")?,
            host_moe_input: host.moe_trace.input.clone(),
            eps: MTP78_EPS,
            projection_stages: host.attention_stages.clone(),
        })
    }

    /// The `mimo26f-p5a2-mtp78-entries` detail line the `e5` judge consumes.
    pub fn named_line(&self) -> String {
        let bindings: Vec<&str> = self.bindings.iter().map(|b| b.kind.name()).collect();
        format!(
            "mimo26f-p5a2-mtp78-entries detail ops={} entries=declared bindings={} \
             indexer_cache_slot={} role=publish eager={} unbound=refused renamed=refused \
             substituted=refused",
            self.bindings.len(),
            bindings.join(","),
            self.body.indexer_cache_slot,
            if self.eager.is_some() { "bound" } else { "absent" }
        )
    }

    fn refused(&self, binding: Mtp78EntryBinding, what: &str, why: &str) -> Error {
        Error::new(format!(
            "mtp78-device: op {} ({}) is bound to {} but cannot construct its handles in this \
             build: {what} needs a CUDA device; {why}",
            binding.index,
            binding.op.name(),
            binding.entry
        ))
    }

    fn device_alloc(
        &self,
        bytes: usize,
        binding: Mtp78EntryBinding,
        what: &str,
    ) -> Result<mimo26f_kernels::DeviceBuf> {
        mimo26f_kernels::DeviceBuf::alloc(bytes).map_err(|e| {
            self.refused(
                binding,
                what,
                &format!("cudaMalloc is unavailable ({e}); the lease must open the table on a CUDA device"),
            )
        })
    }

    fn set_output(&mut self, op: DraftChainOp, value: Vec<f32>) {
        match op {
            DraftChainOp::Hnorm => self.h_norm = Some(value),
            DraftChainOp::Enorm => self.e_norm = Some(value),
            DraftChainOp::EhProj => self.layer_input = Some(value),
            DraftChainOp::SharedHeadNorm => self.normed = Some(value),
            _ => {}
        }
    }

    fn activation_for(
        &self,
        op: DraftChainOp,
        input: &Mtp78StepInputs,
    ) -> Result<Vec<f32>> {
        match op {
            DraftChainOp::Hnorm => Ok(input.hidden.clone()),
            // The mask is the one shared helper the host leg's `enorm_input_pair` also
            // runs, so the two legs cannot mask differently.
            DraftChainOp::Enorm => Ok(crate::mtp_head::enorm_mask(&input.token_row, input.position)),
            DraftChainOp::EhProj => {
                let e = self.e_norm.as_ref().ok_or_else(|| {
                    Error::new(
                        "mtp78-device: eh_proj needs enorm's output; the frozen order requires \
                         enorm before eh_proj",
                    )
                })?;
                let h = self.h_norm.as_ref().ok_or_else(|| {
                    Error::new(
                        "mtp78-device: eh_proj needs hnorm's output; the frozen order requires \
                         hnorm before eh_proj",
                    )
                })?;
                // The one production layout function ([`crate::mtp_head::eh_proj_input`] with
                // the pinned order), so the device and host concatenations cannot drift.
                Ok(crate::mtp_head::eh_proj_input(
                    ConcatOrder::ENormThenHNorm,
                    e,
                    h,
                ))
            }
            DraftChainOp::SharedHeadNorm => {
                let layer_input = self.layer_input.as_ref().ok_or_else(|| {
                    Error::new("mtp78-device: shared_head.norm needs eh_proj's output")
                })?;
                let mlp_out = self.mlp_out.as_ref().ok_or_else(|| {
                    Error::new(
                        "mtp78-device: shared_head.norm fuses the moe output as a residual, but the \
                         moe op produced none",
                    )
                })?;
                if layer_input.len() != mlp_out.len() {
                    return Err(Error::new(format!(
                        "mtp78-device: shared_head.norm residual widths differ ({} vs {})",
                        layer_input.len(),
                        mlp_out.len()
                    )));
                }
                Ok(layer_input
                    .iter()
                    .zip(mlp_out.iter())
                    .map(|(a, b)| a + b)
                    .collect())
            }
            other => Err(Error::new(format!(
                "mtp78-device: {} is not an rms_norm entry op",
                other.name()
            ))),
        }
    }

    fn launch_rms_norm(
        &mut self,
        binding: Mtp78EntryBinding,
        input: &Mtp78StepInputs,
    ) -> Result<()> {
        let Some(stream) = self.stream.as_ref() else {
            let why = self
                .stream_refusal
                .clone()
                .unwrap_or_else(|| "no CUDA stream".to_string());
            return Err(self.refused(binding, "the norm weight and its activation buffers", &why));
        };
        let name = match binding.op {
            DraftChainOp::Hnorm => format!("model.layers.{MTP_LAYER}.hnorm.weight"),
            DraftChainOp::Enorm => format!("model.layers.{MTP_LAYER}.enorm.weight"),
            DraftChainOp::SharedHeadNorm => {
                format!("model.layers.{MTP_LAYER}.shared_head.norm.weight")
            }
            other => {
                return Err(Error::new(format!(
                    "mtp78-device: {} is not an rms_norm entry op",
                    other.name()
                )))
            }
        };
        // The norm weight is read through the checkpoint's **declared** geometry, exactly as
        // the host leg's provider reads it: the config-derived dtype/shape is checked against
        // the checkpoint plan and the staged slot's byte length before a single value is
        // widened. This is the historical defect class on this line (`check_norm_weight`):
        // the entry used to assume BF16 and to derive its width from the widened byte count,
        // so a differently-typed slot would have run the kernel over a silently wrong width
        // instead of refusing by name.
        let slot = self.weights.slot_for(&name)?;
        let declared = declared_norm_tensor(&name)?;
        let expected = Mtp78Shape::checkpoint().expected_geometry(&name)?;
        let width = expected.shape[0] as usize;
        // The weight scratch is allocated before the geometry is judged: in a
        // declarations-only build this keeps the named cudaMalloc refusal the gates pin,
        // and on a real device the pre-dequant check below judges a slot whose handle is
        // only filled once its dtype and width are decided.
        let mut weight = self.device_alloc(width * 4, binding, "the f32 norm weight")?;
        check_mtp78_before_dequant(&name, &expected, &declared, slot.len)?;
        let raw = self.arena.read_slot_bytes(slot)?;
        let (weight_values, weight_source) = match declared.dtype {
            MtpDtype::Bf16 => (bf16_widen_bytes(&raw)?, "bf16-widened"),
            MtpDtype::F32 => (f32_from_bytes(&raw), "f32"),
            other => {
                return Err(Error::new(format!(
                    "mtp78-device: the norm weight {name} is declared {other:?}, but \
                     rms_norm_device takes an f32 weight and the MTP norm weights are BF16 or \
                     F32; refusing rather than dequantising a dtype the norm entry cannot run"
                )))
            }
        };
        weight
            .write(0, &f32_to_bytes(&weight_values))
            .map_err(|e| self.refused(binding, "the f32 norm weight upload", &e.to_string()))?;
        let activation = self.activation_for(binding.op, input)?;
        if activation.len() != width {
            return Err(Error::new(format!(
                "mtp78-device: op {} ({}) was handed a {}-value row but the norm weight {name} \
                 is {width} wide; the entry refuses the width mismatch instead of launching the \
                 kernel over a row and weight of different lengths",
                binding.index,
                binding.op.name(),
                activation.len()
            )));
        }
        // The input face's two data halves: `Enorm` consumes the masked embedding row, so
        // both the raw row and the exact masked vector are captured here. The
        // operand witness adds the weight values/dtype, width, eps and the kernel-order
        // pre-sqrt sum of squares, so an `enorm_out` divergence names the operand.
        if binding.op == DraftChainOp::Enorm {
            self.embeds = Some(input.token_row.clone());
            self.enorm_input = Some(activation.clone());
            self.enorm_operands = Some(Mtp78EnormOperands::new(
                &activation,
                &weight_values,
                width,
                MTP78_EPS,
                weight_source,
            )?);
        }
        // The body face's `norm_input`: the exact vector this entry hands
        // `rms_norm_device` for `shared_head.norm`. It is the body's own post-residual
        // hidden (`layer_input + mlp_out`), so the body face can compare it against the host
        // leg's fused vector instead of only against the norm output's digest.
        if binding.op == DraftChainOp::SharedHeadNorm {
            self.body_norm_input = Some(activation.clone());
        }
        let mut x = self.device_alloc(activation.len() * 4, binding, "the activation scratch")?;
        x.write(0, &f32_to_bytes(&activation))
            .map_err(|e| self.refused(binding, "the activation upload", &e.to_string()))?;
        let mut out = self.device_alloc(width * 4, binding, "the output scratch")?;
        // The additive device probe (inert by default): when enabled, the `Enorm` call runs
        // the same kernel with the sum-of-squares tap and its input/output/tap are read back
        // afterwards. When disabled this is exactly the original product launch, with the
        // same allocations and the same `rms_norm_device` call.
        //
        // `protocol` records the poison -> launch -> fence -> readback steps together with the
        // `DeviceBuf` identity each acted on. It is judged by `check_enorm_probe_protocol`
        // before the probe is bound, so the readback cannot be reported unless it provably read
        // the very buffer the kernel was handed, after a fence.
        let mut protocol: Vec<EnormProbeStep> = Vec::new();
        let mut probe_tap = if self.enorm_probe_enabled && binding.op == DraftChainOp::Enorm {
            let mut tap = self.device_alloc(4, binding, "the enorm probe sum-of-squares tap")?;
            // Poison the probe's own scalar with a launch sentinel before the kernel runs. A
            // `+0` the kernel wrote for an all-zero row and a `+0` in a tap it never touched
            // are the same bytes, so without the sentinel the probe cannot tell a genuine zero
            // measurement from an unpopulated field.
            tap.write(0, &f32::NAN.to_le_bytes()).map_err(|e| {
                self.refused(binding, "the enorm probe tap sentinel write", &e.to_string())
            })?;
            Some(tap)
        } else {
            None
        };
        // The output buffer gets the same sentinel treatment under the probe flag only: a
        // full-width write by the kernel leaves no NaN behind, so a NaN in the readback is
        // positive evidence that the output was never written rather than a zero row.
        if probe_tap.is_some() {
            out.write(0, &f32_to_bytes(&vec![f32::NAN; width]))
                .map_err(|e| self.refused(binding, "the enorm probe output sentinel", &e.to_string()))?;
            protocol.push(EnormProbeStep::Poison {
                out: out.ptr() as usize,
            });
        }
        let launch = match probe_tap.as_mut() {
            Some(tap) => mimo26f_kernels::norm::rms_norm_probe_device(
                stream,
                &x,
                &weight,
                &mut out,
                tap,
                1,
                width as u32,
                MTP78_EPS,
            ),
            None => mimo26f_kernels::norm::rms_norm_device(
                stream,
                &x,
                &weight,
                &mut out,
                1,
                width as u32,
                MTP78_EPS,
            ),
        };
        launch.map_err(|e| {
            Error::new(format!(
                "mtp78-device: op {} ({}) invoked {} and it refused: {e}",
                binding.index,
                binding.op.name(),
                binding.entry
            ))
        })?;
        // The handle identity of the two buffers the launch was handed. The readback below is
        // taken from these same `DeviceBuf`s, and the assertion after the fence pins that they
        // are still the same handles, so a future refactor that reads a copy (or re-resolves
        // the handle to another allocation) is refused here instead of digested.
        let launched_out = out.ptr() as usize;
        let launched_weight = weight.ptr() as usize;
        // The kernel went to the entry's non-blocking stream while `DeviceBuf::read` copies on
        // the calling thread's per-thread default stream; the two have no implicit ordering, so
        // without this fence the readback can copy the pre-launch sentinel (the live reading)
        // or any stale bytes. This is the house ordering pattern
        // (`forward_device::fence_kernel_writes`, the lesson of an earlier 1M-KV stale read) and
        // it is unconditional: the production readback below consumes the kernel's row too.
        crate::forward_device::sync_kernel_writes(stream, "the layer-78 norm readback")?;
        if probe_tap.is_some() {
            if out.ptr() as usize != launched_out || weight.ptr() as usize != launched_weight {
                return Err(Error::new(format!(
                    "mtp78-device: the enorm probe's launch buffers changed identity across the \
                     launch (output 0x{launched_out:x} -> 0x{:x}, weight 0x{launched_weight:x} \
                     -> 0x{:x}); the readback would not read the buffers the kernel wrote",
                    out.ptr() as usize,
                    weight.ptr() as usize
                )));
            }
            protocol.push(EnormProbeStep::Launch {
                out: launched_out,
                weight: launched_weight,
            });
            protocol.push(EnormProbeStep::Fence);
        }
        let got = f32_from_bytes(&read_back(&out, width * 4)?);
        if let Some(tap) = probe_tap.as_ref() {
            protocol.push(EnormProbeStep::Readback {
                out: out.ptr() as usize,
                weight: weight.ptr() as usize,
            });
            let device_in = f32_from_bytes(&read_back(&x, width * 4)?);
            let device_weight = f32_from_bytes(&read_back(&weight, width * 4)?);
            let ss_bytes = read_back(tap, 4)?;
            let device_ss =
                f32::from_le_bytes([ss_bytes[0], ss_bytes[1], ss_bytes[2], ss_bytes[3]]);
            self.enorm_probe = Some(Mtp78EnormProbeReadback {
                device_in,
                device_out: got.clone(),
                device_ss,
                device_weight,
                device_width: width,
                device_eps: MTP78_EPS,
                intended_row: activation,
                protocol,
            });
        }
        self.set_output(binding.op, got);
        Ok(())
    }

    fn launch_gemv(&mut self, binding: Mtp78EntryBinding, input: &Mtp78StepInputs) -> Result<()> {
        let name = format!("model.layers.{MTP_LAYER}.eh_proj.weight");
        let slot = self.weights.slot_for(&name)?;
        let activation = self.activation_for(binding.op, input)?;
        // The `eh_proj` input face: the exact concatenation the GEMV consumed, captured so
        // a `layer_input` divergence can be attributed to the GEMV itself or to a half.
        if binding.op == DraftChainOp::EhProj {
            self.eh_proj_cat = Some(activation.clone());
        }
        let in_dim = activation.len();
        // The output width is derived from the staged bytes and pinned to the checkpoint
        // geometry, never a literal (the host leg derives the same width from
        // `Mtp78Shape::checkpoint().hidden`, so the two cannot run different row strides).
        let out_dim =
            check_mtp78_eh_proj_geometry(slot.len, in_dim, Mtp78Shape::checkpoint().hidden)?;
        let Some(stream) = self.stream.as_ref() else {
            let why = self
                .stream_refusal
                .clone()
                .unwrap_or_else(|| "no CUDA stream".to_string());
            return Err(self.refused(binding, "the gemv weight and its activation buffers", &why));
        };
        let weight = self.arena.view(slot);
        let mut hidden = self.device_alloc(in_dim * 4, binding, "the gemv activation")?;
        hidden
            .write(0, &f32_to_bytes(&activation))
            .map_err(|e| self.refused(binding, "the gemv activation upload", &e.to_string()))?;
        let mut out = self.device_alloc(out_dim * 4, binding, "the gemv output")?;
        mimo26f_kernels::lm_head::lm_head_gemv_device(
            stream,
            &weight,
            &hidden,
            &mut out,
            1,
            in_dim as u32,
            out_dim as u32,
        )
        .map_err(|e| {
            Error::new(format!(
                "mtp78-device: op {} ({}) invoked {} and it refused: {e}",
                binding.index,
                binding.op.name(),
                binding.entry
            ))
        })?;
        // Order the readback after the GEMV: same cross-stream race as the norm entry (see
        // `forward_device::fence_kernel_writes`). Without it the `eh_proj` row can be the
        // pre-launch contents of the scratch buffer.
        crate::forward_device::sync_kernel_writes(stream, "the layer-78 eh_proj readback")?;
        let got = f32_from_bytes(&read_back(&out, out_dim * 4)?);
        self.set_output(binding.op, got);
        Ok(())
    }

    /// Op 7 (`lm_head`): the trunk head GEMV over the `shared_head.norm` output.
    ///
    /// The head is the checkpoint's **trunk** `lm_head.weight` (`shared_head.head` is absent
    /// from the checkpoint), and its one device source is the eager driver's global resident
    /// set -- the `GLOBAL_LAYER` plan slot `cold_start` uploaded, which is the same slot the
    /// trunk's own head step reads. The output dimension is the checkpoint's declared vocab
    /// ([`check_mtp78_trunk_head_geometry`]), never a literal. There is no second device head
    /// path: the staged host-leg window's rebased head slot is not read here.
    fn launch_draft_head(&mut self, binding: Mtp78EntryBinding) -> Result<()> {
        let Some(eager) = self.eager.as_ref() else {
            let why = self
                .eager_refusal
                .clone()
                .unwrap_or_else(|| "no eager driver instance".to_string());
            return Err(self.refused(
                binding,
                "the trunk lm_head.weight in the eager driver's global resident set",
                &why,
            ));
        };
        let head = eager.global_resident_view(LM_HEAD_NAME).map_err(|e| {
            Error::new(format!(
                "mtp78-device: op {} ({}) reads the trunk head through \
                 forward_device::EagerForwardDevice::global_resident_view({LM_HEAD_NAME}) and it \
                 refused: {e}",
                binding.index,
                binding.op.name()
            ))
        })?;
        let normed = self.normed.as_ref().ok_or_else(|| {
            Error::new(format!(
                "mtp78-device: op {} ({}) needs shared_head.norm's output as its input; the frozen \
                 order requires shared_head.norm before lm_head",
                binding.index,
                binding.op.name()
            ))
        })?;
        check_mtp78_trunk_head_geometry(
            &head.name,
            head.in_dim,
            head.out_dim,
            head.buf.bytes(),
            normed.len(),
        )?;
        let Some(stream) = self.stream.as_ref() else {
            let why = self
                .stream_refusal
                .clone()
                .unwrap_or_else(|| "no CUDA stream".to_string());
            return Err(self.refused(binding, "the trunk head GEMV and its buffers", &why));
        };
        let out_dim = head.out_dim as usize;
        let in_dim = head.in_dim as usize;
        let mut hidden = self.device_alloc(in_dim * 4, binding, "the draft-head activation")?;
        hidden.write(0, &f32_to_bytes(normed)).map_err(|e| {
            self.refused(binding, "the draft-head activation upload", &e.to_string())
        })?;
        let mut out = self.device_alloc(out_dim * 4, binding, "the draft-head logits")?;
        mimo26f_kernels::lm_head::lm_head_gemv_device(
            stream,
            &head.buf,
            &hidden,
            &mut out,
            1,
            head.in_dim,
            head.out_dim,
        )
        .map_err(|e| {
            Error::new(format!(
                "mtp78-device: op {} ({}) invoked {} and it refused: {e}",
                binding.index,
                binding.op.name(),
                binding.entry
            ))
        })?;
        // Order the readback after the head GEMV: same cross-stream race as the norm entry.
        // Without it the draft logits can be the pre-launch contents of the scratch buffer.
        crate::forward_device::sync_kernel_writes(stream, "the layer-78 draft-head readback")?;
        let got = f32_from_bytes(&read_back(&out, out_dim * 4)?);
        self.set_output(binding.op, got);
        Ok(())
    }

    fn launch_compute_layer(
        &mut self,
        binding: Mtp78EntryBinding,
        input: &Mtp78StepInputs,
    ) -> Result<()> {
        match binding.op {
            DraftChainOp::Attention | DraftChainOp::Indexer | DraftChainOp::Moe => {}
            other => {
                return Err(Error::new(format!(
                    "mtp78-device: {} is not a compute_layer entry op",
                    other.name()
                )))
            }
        }
        if self.eager.is_none() {
            let why = self
                .eager_refusal
                .clone()
                .unwrap_or_else(|| "no eager driver instance".to_string());
            return Err(self.refused(
                binding,
                "the eager driver's resident and streamed arenas",
                &why,
            ));
        }
        // The frozen chain's three compute_layer ops are one execution-granularity layer
        // body (docs section O5: the chain order is plan granularity, not execution
        // granularity). The first op runs the body through the public layer-78 entry; the
        // two later ops are covered by that call and never re-run it.
        if binding.op != DraftChainOp::Attention {
            if !self.layer_body_ran {
                return Err(self.refused(
                    binding,
                    "the layer-78 body this op is covered by",
                    "the frozen order requires the attention op to run the layer body first",
                ));
            }
            if binding.op == DraftChainOp::Moe {
                let layer_input = self.layer_input.as_ref().ok_or_else(|| {
                    Error::new(
                        "mtp78-device: the moe op needs eh_proj's layer_input as the residual \
                         basis, but the gemv produced none",
                    )
                })?;
                let output = self.layer_body_output.as_ref().ok_or_else(|| {
                    Error::new(
                        "mtp78-device: the layer-78 body produced no output to carry as mlp_out",
                    )
                })?;
                if output.len() != layer_input.len() {
                    return Err(Error::new(format!(
                        "mtp78-device: the layer-78 body output is {} value(s) wide but eh_proj's \
                         layer_input is {}",
                        output.len(),
                        layer_input.len()
                    )));
                }
                self.mlp_out = Some(
                    output
                        .iter()
                        .zip(layer_input.iter())
                        .map(|(out, inp)| out - inp)
                        .collect(),
                );
            }
            return Ok(());
        }
        let row = self.layer_input.clone().ok_or_else(|| {
            Error::new(
                "mtp78-device: the layer-78 body needs eh_proj's layer_input; the frozen order \
                 requires eh_proj before attention",
            )
        })?;
        if self.stream.is_none() {
            let why = self
                .stream_refusal
                .clone()
                .unwrap_or_else(|| "no CUDA stream".to_string());
            return Err(self.refused(binding, "the layer-78 body's device buffers", &why));
        }
        let pin = IndexerCachePin {
            layer: MTP_LAYER,
            slot: self.body.indexer_cache_slot,
        };
        let slot = self.body.indexer_cache_slot;
        let stream = self
            .stream
            .as_ref()
            .ok_or_else(|| Error::new("mtp78-device: the layer-78 body's stream disappeared"))?;
        let eager = self.eager.as_mut().ok_or_else(|| {
            Error::new("mtp78-device: the eager driver disappeared inside launch_compute_layer")
        })?;
        eager.stage_hidden_row(&row, input.position).map_err(|e| {
            Error::new(format!(
                "mtp78-device: op {} ({}) could not stage the layer-78 input row: {e}",
                binding.index,
                binding.op.name()
            ))
        })?;
        eager
            .compute_layer_with_indexer_cache(pin, stream)
            .map_err(|e| {
                Error::new(format!(
                    "mtp78-device: op {} ({}) invoked \
                     forward_device::EagerForwardDevice::compute_layer_with_indexer_cache({MTP_LAYER}) \
                     at indexer_cache_slot={slot} and it refused: {e}",
                    binding.index,
                    binding.op.name()
                ))
            })?;
        // The body ran on the entry's non-blocking stream while `read_hidden_row` copies on the
        // calling thread's per-thread default stream: the two have no implicit ordering, so
        // without this fence the body output can be the pre-launch staged row (the layer
        // input) or a partially written row. This is the same ordering rule every other
        // readback in this table already follows (the norm, GEMV and draft-head entries), and
        // the same class the `enorm` probe's `fence_order=pre_readback` gate pins: the body
        // output is what `mlp_out`, the residual sum and the norm input are derived from, so an
        // unfenced copy here would make the whole body face an unordered field.
        crate::forward_device::sync_kernel_writes(stream, "the layer-78 body output readback")?;
        let output = eager.read_hidden_row().map_err(|e| {
            Error::new(format!(
                "mtp78-device: op {} ({}) could not read the layer-78 body output back: {e}",
                binding.index,
                binding.op.name()
            ))
        })?;
        // The body-face sub-witnesses: the two mid-body rows the driver read back inside the
        // one `compute_layer` call (behind their kernels' ordering fences) and the index set
        // the body published. They are observation only; the body's own arithmetic does not
        // read them.
        if let Some((attention, moe)) = eager.take_body_observation() {
            self.body_attention = Some(attention);
            self.body_moe = Some(moe);
        }
        // The MoE bisect's pieces, read back by the same body execution: the normed row the
        // router consumed, the router's selection, and the routed/shared split.
        self.body_moe_input = eager.take_body_moe_input();
        self.body_attention_proj = eager.take_body_attention_proj();
        self.body_norm_weight = eager.take_body_norm_weight();
        self.body_routing = eager.take_body_routing();
        if let Some((routed, shared)) = eager.take_body_moe_split() {
            self.body_routed = Some(routed);
            self.body_shared = Some(shared);
        }
        if let Some(index) = eager.take_body_index() {
            self.body_index = Some(index);
        }
        self.layer_body_ran = true;
        self.layer_body_output = Some(output);
        Ok(())
    }
}

impl Mtp78DeviceEntries for Mtp78EntryTable<'_> {
    fn launch(&mut self, index: usize, op: Mtp78DeviceOp, input: &Mtp78StepInputs) -> Result<()> {
        let binding = *self.bindings.get(index).ok_or_else(|| {
            Error::new(format!(
                "mtp78-device: the entry table has no op at index {index}; an unbound op is refused"
            ))
        })?;
        if binding.op != op.op || binding.entry != op.entry {
            return Err(Error::new(format!(
                "mtp78-device: the entry table's op {index} is {} through {}, but the launch handed \
                 it {} through {}; a renamed or substituted entry is refused",
                binding.op.name(),
                binding.entry,
                op.op.name(),
                op.entry
            )));
        }
        match binding.kind {
            Mtp78EntryKind::RmsNorm => {
                self.launch_rms_norm(binding, input)?;
                if binding.op == DraftChainOp::Hnorm {
                    self.prev_hidden = Some(input.hidden.clone());
                }
            }
            Mtp78EntryKind::Gemv => {
                if binding.op == DraftChainOp::DraftHead {
                    self.launch_draft_head(binding)?;
                } else {
                    self.launch_gemv(binding, input)?;
                }
            }
            Mtp78EntryKind::ComputeLayer => self.launch_compute_layer(binding, input)?,
        }
        self.launched.push(index);
        Ok(())
    }

    fn read_digests(&self) -> Result<Mtp78LegDigests> {
        if self.launched.len() != MTP78_DEVICE_STEP.len() {
            return Err(Error::new(format!(
                "mtp78-device: the entry table dispatched {} of the {} frozen ops, so no digest pair \
                 could be formed",
                self.launched.len(),
                MTP78_DEVICE_STEP.len()
            )));
        }
        let layer_input = self.layer_input.as_ref().ok_or_else(|| {
            Error::new("mtp78-device: the eh_proj output was not produced, so no digest exists")
        })?;
        let normed = self.normed.as_ref().ok_or_else(|| {
            Error::new("mtp78-device: the shared_head.norm output was not produced")
        })?;
        let prev_hidden = self.prev_hidden.as_ref().ok_or_else(|| {
            Error::new("mtp78-device: the consumed post-final-norm hidden was not recorded")
        })?;
        Ok(Mtp78LegDigests {
            layer_input_sha: digest_f32(layer_input),
            normed_sha: digest16_f32(normed),
            prev_hidden_sha: digest_f32(prev_hidden),
        })
    }

    fn read_normed(&self) -> Result<Vec<f32>> {
        self.normed.clone().ok_or_else(|| {
            Error::new("mtp78-device: the shared_head.norm output was not produced")
        })
    }
}

impl Mtp78EntryTable<'_> {
    /// The `shared_head.norm` weight widened exactly as the production norm entry widens
    /// it: the checkpoint's declared dtype/shape is checked against the slot first, then
    /// the bytes are BF16-widened or read as f32. This is the production entry's own
    /// pre-dequant path, reused (not re-derived) so the reference arm cannot run over a
    /// different weight than the judged norm did.
    fn shared_head_norm_weight_values(&self) -> Result<Vec<f32>> {
        let name = format!("model.layers.{MTP_LAYER}.shared_head.norm.weight");
        let slot = self.weights.slot_for(&name)?;
        let declared = declared_norm_tensor(&name)?;
        let expected = Mtp78Shape::checkpoint().expected_geometry(&name)?;
        check_mtp78_before_dequant(&name, &expected, &declared, slot.len)?;
        let raw = self.arena.read_slot_bytes(slot)?;
        match declared.dtype {
            MtpDtype::Bf16 => bf16_widen_bytes(&raw),
            MtpDtype::F32 => Ok(f32_from_bytes(&raw)),
            other => Err(Error::new(format!(
                "mtp78-device: the reference arm's norm weight {name} is declared {other:?}; the \
                 rms_norm reference entry takes an f32 weight and the MTP norm weights are BF16 \
                 or F32, so a different dtype is refused rather than dequantised"
            ))),
        }
    }

    /// Run the same-flag device reference arm over the layer-78 `normed` face.
    ///
    /// `norm_input` is the exact row the production `shared_head.norm` entry was handed
    /// (the body face's `norm_input` readback); `device_normed` is the production
    /// `normed` row. The arm launches `cuda/mimo26f_mtp78_normed_ref.cu` - compiled by the
    /// same `cc::Build` target, with the same flags, as `cuda/mimo26f_norm.cu` - and reads
    /// its output back. The returned provenance carries both digests plus the
    /// element-by-element bit/ULP comparison the producer actually ran, so the judged
    /// `normed_ref_sha` cannot be a copy of `normed_dev_sha`: an echo has no reference
    /// vector, no digest of it and no zero-mismatch scan to report.
    pub fn run_normed_ref_arm(
        &self,
        norm_input: &[f32],
        device_normed: &[f32],
    ) -> Result<Mtp78NormedRef> {
        let stream = self.stream.as_ref().ok_or_else(|| {
            let why = self
                .stream_refusal
                .clone()
                .unwrap_or_else(|| "no CUDA stream".to_string());
            Error::new(format!(
                "mtp78-device: the normed reference arm {} cannot run: {why}",
                MTP78_NORMED_REF_TU
            ))
        })?;
        let width = norm_input.len();
        if width == 0 || device_normed.len() != width {
            return Err(Error::new(format!(
                "mtp78-device: the normed reference arm needs the production norm input and \
                 output of one equal width (input={}, device normed={})",
                norm_input.len(),
                device_normed.len()
            )));
        }
        let weight = self.shared_head_norm_weight_values()?;
        if weight.len() != width {
            return Err(Error::new(format!(
                "mtp78-device: the normed reference arm's weight is {} wide but the \
                 production norm input is {width} wide",
                weight.len()
            )));
        }
        let mut x = mimo26f_kernels::DeviceBuf::alloc(width * 4).map_err(|e| {
            Error::new(format!(
                "mtp78-device: the normed reference input allocation refused: {e}"
            ))
        })?;
        x.write(0, &f32_to_bytes(norm_input)).map_err(|e| {
            Error::new(format!(
                "mtp78-device: the normed reference input upload refused: {e}"
            ))
        })?;
        let mut w = mimo26f_kernels::DeviceBuf::alloc(width * 4).map_err(|e| {
            Error::new(format!(
                "mtp78-device: the normed reference weight allocation refused: {e}"
            ))
        })?;
        w.write(0, &f32_to_bytes(&weight)).map_err(|e| {
            Error::new(format!(
                "mtp78-device: the normed reference weight upload refused: {e}"
            ))
        })?;
        let mut out = mimo26f_kernels::DeviceBuf::alloc(width * 4).map_err(|e| {
            Error::new(format!(
                "mtp78-device: the normed reference output allocation refused: {e}"
            ))
        })?;
        mimo26f_kernels::norm::rms_norm_ref_device(
            stream,
            &x,
            &w,
            &mut out,
            1,
            width as u32,
            MTP78_EPS,
        )
        .map_err(|e| {
            Error::new(format!(
                "mtp78-device: the normed reference arm {} refused: {e}",
                MTP78_NORMED_REF_TU
            ))
        })?;
        // The reference kernel ran on the entry's non-blocking stream; the readback copies
        // on the calling thread's default stream, so the same fence every production
        // readback takes is required here too (an unfenced copy could read stale bytes).
        crate::forward_device::sync_kernel_writes(stream, "the normed reference arm readback")?;
        let reference = f32_from_bytes(&read_back(&out, width * 4)?);
        if reference.len() != width {
            return Err(Error::new(format!(
                "mtp78-device: the normed reference arm read back {} value(s), not {width}",
                reference.len()
            )));
        }
        let mut mismatch_elems = 0usize;
        let mut ulp_max = 0u32;
        for (got, want) in reference.iter().zip(device_normed.iter()) {
            if got.to_bits() != want.to_bits() {
                mismatch_elems += 1;
                ulp_max = ulp_max.max(f32_ulp_distance(*got, *want));
            }
        }
        Ok(Mtp78NormedRef {
            tu: MTP78_NORMED_REF_TU,
            // The fast-math-on target: the reference TU shares it with `mimo26f_norm.cu`,
            // which is the judged TU. `build.rs`'s record carries the same pair, and
            // G-P6-3.2 compares the two rows' flags verbatim.
            target: "mimo26f_kernels",
            elems: width,
            input_sha: digest_f32(norm_input),
            weight_sha: digest_f32(&weight),
            normed_sha: digest16_f32(&reference),
            dev_sha: digest16_f32(device_normed),
            mismatch_elems,
            ulp_max,
        })
    }
}

/// Widen a BF16 slot's bytes to f32 exactly as the eager driver widens its norm weights:
/// the top half of the f32 (`bits << 16`), lossless.
fn bf16_widen_bytes(bytes: &[u8]) -> Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(2) {
        return Err(Error::new(format!(
            "mtp78-device: a bf16 weight slot has {} byte(s), not a whole number of bf16 values",
            bytes.len()
        )));
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|c| bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect())
}

/// The checkpoint plan's declaration for one of the MTP norm weights: the declared half of
/// the pre-dequant check the device entry now runs, mirroring the host provider's
/// `declared_for`. A norm weight the plan does not declare is a named refusal rather than an
/// unchecked widen.
fn declared_norm_tensor(name: &str) -> Result<MtpTensor> {
    mtp_plan(&MtpConfig::model())?
        .into_iter()
        .find(|tensor| tensor.name == name)
        .ok_or_else(|| {
            Error::new(format!(
                "mtp78-device: {name} is not in the layer-{MTP_LAYER} checkpoint plan, so the \
                 norm entry has no declared dtype/shape to check its slot against"
            ))
        })
}

/// The exact f32 bit pattern of `value`, as the operand witness prints `ss` and `mean`.
fn f32_hex(value: f32) -> String {
    format!("{:08x}", value.to_bits())
}

fn f32_to_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

fn f32_from_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_back(buf: &mimo26f_kernels::DeviceBuf, bytes: usize) -> Result<Vec<u8>> {
    let mut out = vec![0u8; bytes];
    buf.read(0, &mut out)
        .map_err(|e| Error::new(format!("mtp78-device: the entry read-back failed: {e}")))?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// The five-step draft loop and the plain-path (temperature-0) identity
// ---------------------------------------------------------------------------

/// The five-step draft loop's observable outcome: the per-step draft tokens, the
/// post-norm hidden each step recycled, and the step count.
#[derive(Clone, PartialEq, Debug)]
pub struct Mtp78DraftLoop {
    /// The draft token each step produced (`draft_steps` of them).
    pub tokens: Vec<u32>,
    /// The post-norm hidden step `i` handed to step `i + 1`.
    pub recycled: Vec<Vec<f32>>,
    /// The hidden each step consumed, bit for bit.
    pub consumed: Vec<Vec<f32>>,
}

/// Run the draft loop: `accepted_tokens.len()` steps through [`Layer78Head`], recycling the
/// post-norm output into the next step's `previous_hidden`.
///
/// The first step is fed `first_hidden`; step `i > 0` is fed step `i - 1`'s post-norm
/// value, so the recycle convention is a value in the returned [`Mtp78DraftLoop`], not a
/// convention. The loop refuses an empty token list (a vacuous loop must not look like a
/// delivered one).
pub fn run_mtp78_draft_loop<W: crate::mtp_head::Mtp78Tensors>(
    head: &mut Layer78Head<W>,
    accepted_tokens: &[u32],
    first_hidden: &[f32],
) -> Result<Mtp78DraftLoop> {
    if accepted_tokens.is_empty() {
        return Err(Error::new(
            "mtp78-device: the draft loop needs at least one accepted token",
        ));
    }
    let mut carried: Vec<f32> = first_hidden.to_vec();
    let mut tokens = Vec::with_capacity(accepted_tokens.len());
    let mut recycled = Vec::with_capacity(accepted_tokens.len());
    let mut consumed = Vec::with_capacity(accepted_tokens.len());
    for (i, &token) in accepted_tokens.iter().enumerate() {
        let position = i as u32;
        consumed.push(carried.clone());
        let normed = head.advance_at(token, &carried, position)?.to_vec();
        let step = head
            .last()
            .ok_or_else(|| Error::new("mtp78-device: the draft loop produced no step"))?;
        tokens.push(step.draft_token);
        recycled.push(normed.clone());
        carried = normed;
    }
    Ok(Mtp78DraftLoop {
        tokens,
        recycled,
        consumed,
    })
}

/// The plain-path (temperature-0) identity: the draft loop's token sequence against the
/// plain path's greedy sequence, judged by the frozen [`draft_identity`].
pub fn mtp78_plain_path_identity(plain: &[u32], draft: &[u32]) -> Result<DraftIdentity> {
    draft_identity(plain, draft)
}

/// The `mimo26f-e5-device-mtp` detail line's judged fields, produced from the **same**
/// five-step device draft loop and the **same** staged stage witnesses.
///
/// **What this line may and may not claim.** It does **not** claim that the draft proposals
/// equal the plain path's greedy tokens. They are two different functions: the draft head is
/// layer 78's own trained block (its own attention/indexer/MoE weights and its own
/// `shared_head.norm`) scoring its own post-norm row, while the plain path runs the 78-layer
/// trunk, `model.norm` and the same head. A draft module's proposal is exactly what the
/// verify loop accepts or replays (the draft only decides whether to
/// continue, not what is emitted), so proposal identity is a model-quality observation,
/// never a numeric identity claim.
///
/// What it **does** claim, as values:
///
/// * `identity_basis=head-shared`: the two chains share the **head** -- the checkpoint's
///   `lm_head.weight` (the same slot, the same byte length, and the same digest when the
///   stage witness measured it) and the same `argmax` rule -- and not the row;
/// * `norm_basis=layer78-shared_head.norm`: each chain scores its own post-norm row, named
///   so the basis cannot be mistaken for `model.norm`;
/// * `first_diverging=<stage>`: the first stage (of `norm`, `head_weights`, `logits`,
///   `argmax`) at which the two chains actually differ, from [`Mtp78DraftStagePair`];
/// * `proposal_match=yes|no first_diff=<none|i> gated=no`: the raw proposal agreement, an
///   observation, computed from the loop's own tokens by the frozen [`draft_identity`].
///
/// The top-1 field is named `draft_top1`, never `top1`: it is the argmax of the last draft
/// step's logits, i.e. the token that step itself produced, one position later than the
/// trunk's own first-token argmax. The trunk anchor (`top1=64`, carried by
/// `mimo26f-e2e-device-forward`) is a different quantity from the trunk's `lm_head`; comparing
/// the two by name is the defect this naming avoids. `draft_last_token` makes the binding
/// checkable from the line alone, and the equality below refuses a logits vector that does
/// not belong to the step whose token it claims to explain.
///
/// Every bindings is a named refusal: the stage witness's first draft token must be the
/// loop's own first token, its logits width must be the loop's, and an empty plain sequence
/// is refused rather than reported as a vacuous match.
pub fn mtp78_device_mtp_line(
    draft: &Mtp78DraftLoop,
    draft_logits: &[f32],
    plain: &[u32],
    stages: &Mtp78DraftStagePair,
) -> Result<String> {
    if draft.tokens.is_empty() {
        return Err(Error::new(
            "mtp78-device: the device MTP detail line needs at least one draft token",
        ));
    }
    let ident = mtp78_plain_path_identity(plain, &draft.tokens)?;
    let last_draft_token = draft.tokens[draft.tokens.len() - 1];
    let draft_top1 = crate::mtp_head::argmax(draft_logits)?;
    if draft_top1 != last_draft_token {
        return Err(Error::new(format!(
            "mtp78-device: the last draft step's greedy top-1 ({draft_top1}) is not the draft \
             token that step produced ({last_draft_token}); the logits and the token vector \
             are inconsistent, so the top-1 is not evidence and the line is not rendered"
        )));
    }
    let sha = digest_f32(draft_logits);
    // The digest is a **SHA-256 over every logit's little-endian bit pattern**, so its hex
    // form is exactly 64 characters. A shortened digest is not evidence (it cannot bind the
    // whole vector), so the line refuses to render one; the judge requires the full length
    // with the same named rationale (`sha_is_full_digest`).
    if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(Error::new(format!(
            "mtp78-device: the device MTP detail line's logits_sha is not a full 64-hex \
             SHA-256 ({sha:?}, {} characters); a truncated digest cannot bind the logit \
             vector, so the line is not rendered",
            sha.len()
        )));
    }
    // The stage witness is bound to this loop: its first-stage token is the loop's first
    // draft token, and its row width is the loop's logits width. A witness from another run
    // would otherwise be paired with these digests without anything noticing.
    if stages.draft.token != draft.tokens[0] {
        return Err(Error::new(format!(
            "mtp78-device: the draft-head stage witness's first-step token ({}) is not the draft \
             loop's first token ({}); the witness does not belong to this loop, so the line is \
             not rendered",
            stages.draft.token, draft.tokens[0]
        )));
    }
    if stages.draft.logits_elems != draft_logits.len() {
        return Err(Error::new(format!(
            "mtp78-device: the draft-head stage witness covers {} logit(s) but the loop's head \
             produced {}; a witness of a different head is not this line's stage evidence",
            stages.draft.logits_elems,
            draft_logits.len()
        )));
    }
    let head_weights = stages.head_weights;
    if head_weights == "different" {
        return Err(Error::new(
            "mtp78-device: the draft chain and the plain path read different head weights; the \
             head is shared (the checkpoint has no `shared_head.head`), so this is a wiring \
             defect and the line is not rendered as an identity",
        ));
    }
    let head_sha_field = if stages.draft.head_measured() {
        stages.draft.head_sha.clone()
    } else {
        "unmeasured".to_string()
    };
    let first_diff = match ident.first_diff {
        Some(i) => i.to_string(),
        None => "none".to_string(),
    };
    let proposal_match = if ident.identical { "yes" } else { "no" };
    Ok(format!(
        "detail=draft_steps={} draft_tokens={} draft_top1={draft_top1} \
         draft_step0={} draft_last_token={last_draft_token} logits_sha={sha} \
         logits_sha_bits=256 logits_elems={} identity_basis={} argmax_rule=shared \
         norm_basis=layer78-shared_head.norm head_weights={head_weights} head_slot={} \
         head_sha={head_sha_field} first_diverging={} draft_norm_sha={} plain_norm_sha={} \
         plain_logits_sha={} proposal_match={proposal_match} first_diff={first_diff} gated=no \
         identity_len={}",
        draft.tokens.len(),
        draft.tokens.len() + 1,
        draft.tokens[0],
        draft_logits.len(),
        stages.identity_basis(),
        stages.draft.head_slot,
        stages.first_diverging,
        stages.draft.norm_sha,
        stages.plain.norm_sha,
        stages.plain.logits_sha,
        ident.len
    ))
}

/// The layer-78 MTP device execution step's **prepared-body** entrance.
///
/// It prepares the body first: the frozen plan, the order-class split, the indexer ownership
/// pin, the resident-slot binding and the **layer-78 indexer-K cache address**
/// ([`check_mtp78_indexer_cache_address`], the design decision that layer 78 owns cache slot
/// `full_layers.len()` instead of being inserted into `full_layers`).
///
/// The step itself no longer needs to be run through this function: the launch driver
/// ([`run_mtp78_device_launch`] / [`run_mtp78_device_step_with_entries`]) stages the two
/// input faces and walks the eight ops. This entrance stays for a caller that only wants the
/// body-and-evidence contract; because it has no staged inputs and no device entry table, it
/// always refuses by name rather than inventing a digest.
pub fn run_mtp78_device_step(
    full_layers: &[u16],
    weights: &DeviceDraftWeights,
) -> Result<Mtp78Evidence> {
    let body = prepare_mtp78_device_body(full_layers, weights)?;
    if crate::kernels_are_stub() {
        return Err(Error::new(format!(
            "mtp78-device: the layer-78 device leg requires a CUDA build (this is \
             declarations-only); the body is prepared (8 ops, indexer_cache_slot={}, 5 \
             device-order-exact + 3 MATH-EQ) but no digest is fabricated",
            body.indexer_cache_slot
        )));
    }
    Err(Error::new(format!(
        "mtp78-device: the layer-78 device body is prepared (indexer_cache_slot={}, \
         host_arith=device_order, body MATH-EQ tol={MTP78_MATH_EQ_TOL:e}, the normed face \
         judged bitwise against a device reference with normed_host_rel_err= reported) but \
         this entrance carries no \
         staged inputs and no device entry table, so no \
         digest is fabricated here: run the launch through \
         `run_mtp78_device_step_with_entries` with the staged token row, the post-final-norm \
         hidden and the device entries.",
        body.indexer_cache_slot
    )))
}
