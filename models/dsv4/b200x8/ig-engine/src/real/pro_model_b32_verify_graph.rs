//! R2 D-3: an MTP verify decode graph built from the B32 graph parts.
//!
//! Each layer runs attention as two 32-row subpasses over the existing B32
//! attention graph (lane 0 = every slot's bonus row at p, lane 1 = every
//! verify slot's draft row at p+1, which reads the KV lane 0 just wrote),
//! then one 64-row FFN `[lane 0 | lane 1]` so every MegaMoE expert weight
//! streams once. Post/pre boundaries bind 32-row halves of the 64-row FFN
//! workspace and branch. See research-a1/d3-verify-graph-design.md.
use super::*;
use crate::real::pro_block_ffn::{VerifyFfnInputs, VerifyMhcHalves, VerifyRouteHalves};
use crate::real::pro_packed_attention::AttentionGeometry;
use crate::real::pro_mhc_post_pre_b32::{Destinations, Verify64Mhc};

/// 32-row lanes of the verify graph, one per row of a verify span (R3 9.38:
/// 2, or 4 in a `IG_PRO_VERIFY_LANES=4` build).
pub(super) const LANES: usize = crate::pro_schedule::MTP_VERIFY_LANES;

#[path = "pro_model_b32_verify_nextn.rs"]
mod nextn_graph;
#[path = "pro_model_b32_verify_state.rs"]
mod device_state;
pub(in crate::real::pro_model) use device_state::DeviceStateReplay;
use device_state::{device_state_enabled, VerifyDeviceState};
#[path = "pro_model_b32_verify_meta.rs"]
mod core_meta;
use core_meta::{c4_bytes, core_bytes, core_meta_mode, CoreGeometry, CoreMetaChecks, CoreMetaMode, CoreShared, VerifyCoreMetadata};
pub(in crate::real::pro_model) use nextn_graph::{host_accept, nextn_graph_enabled, NextnReplay};
use nextn_graph::{lane_map, NextnGlue};
use crate::real::pro_model::device_sampling::{graph_handles, GraphRow, PenaltyState, VerifyGraphSampler, GRAPH_ROWS};

/// Sampled drafts: whether the verify graph is captured in two parts with the
/// sampling stage between them (sampled requests then verify NextN drafts by
/// per-row target draws). It needs the single 64-row head pass and the in-graph
/// NextN draft. Off unless `IG_PRO_SAMPLED_DRAFTS=1`. (The first variant, a second
/// capture of the whole step, left the argmax graph's first replay with invalid
/// routes on 8x B200: two measured runs.) The planner
/// applies the same rule (`pro_slot_planner`), through the same switch table.
pub(in crate::real::pro_model) fn sampled_drafts_enabled() -> bool {
    verify_graph_enabled() && super::super::tp_head::verify_head_single_pass() && nextn_graph_enabled()
        && super::super::nextn::mtp_enabled() && crate::pro_schedule::MTP_VERIFY_LANES == 2
        && std::env::var("IG_PRO_SAMPLED_DRAFTS").as_deref() == Ok("1")
}

/// Which part of the verify forward to enqueue: all of it (one graph, the
/// warm-ups), or, for a split capture (P2.1c), the main part (layers, terminal,
/// head and argmax) or the tail (accept chain, NextN draft, slot state).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ForwardPart {
    All,
    Main,
    Tail,
}

/// The sampling variant's rows of one owner's batch: span i's bonus row is
/// local head row i (lane A), a verify span's draft row is 32 + its row in
/// lane B; each row's token follows it.
fn graph_rows(batch: &crate::pro_schedule::RankBatch, rows: &super::super::verify::VerifyRows) -> Result<Vec<GraphRow>> {
    let (maps, _) = lane_map(rows);
    let mut out = Vec::new();
    for (index, span) in batch.sequences.iter().enumerate() {
        let Some(sampling) = batch.span_sampling(index).filter(|sampling| graph_handles(sampling)) else { continue };
        let start = span.positions.start as u64;
        let (slot, request) = (span.slot.index, span.request);
        out.push(GraphRow { row: index, sampling: sampling.clone(), position: start + 1, slot, request, draft: None });
        if let Some(&draft) = maps.first().and_then(|map| map.get(index)).filter(|&&row| row >= 0) {
            // The draft row reads the span's draft token (its penalties count it).
            let token = *batch.tokens.get(span.tokens.start + 1).ok_or("Pro verify graph draft row lacks its token")?;
            out.push(GraphRow {
                row: LANE_ROWS + draft as usize, sampling: sampling.clone(), position: start + 2, slot, request,
                draft: Some(token),
            });
        }
    }
    out.sort_by_key(|row| row.row);
    Ok(out)
}

/// Profiling only (`IG_PRO_VERIFY_PROFILE=skip-draft-attention`, degenerate
/// mode): capture without the draft lane's attention, to price it.
fn skip_draft_attention() -> bool {
    std::env::var("IG_PRO_VERIFY_PROFILE").as_deref() == Ok("skip-draft-attention")
}

/// Profiling only (`IG_PRO_VERIFY_PROFILE=marks`): timing events captured in
/// the graph at segment boundaries, summarized every 200 replays.
fn profile_marks() -> bool {
    std::env::var("IG_PRO_VERIFY_PROFILE").as_deref() == Ok("marks")
}

const PROFILE_EVERY: u64 = 200;

/// Mark index: 0 start; per layer 1 + 3L after the bonus lane, 2 + 3L after
/// the draft lane, 3 + 3L after the FFN; then after head A, head B and the
/// NextN draft (R2 D-3d; recorded only when captured).
fn mark_count(layers: usize) -> usize {
    3 * layers + 4
}

#[derive(Default)]
struct VerifyProfile {
    replays: u64,
    bonus_us: f64,
    draft_us: f64,
    ffn_us: f64,
    head_us: [f64; LANES],
    nextn_us: f64,
    total_us: f64,
}

/// R2 D-4a-3 (`IG_PRO_VERIFY_SINGLE_PASS=1`): each layer runs one 64-row
/// attention `[bonus 0..31 | draft 0..31]` instead of two 32-row lanes; its
/// 32-row bridges run per half, bonus before draft (design: d4a3-design.md).
fn single_pass() -> bool {
    std::env::var("IG_PRO_VERIFY_SINGLE_PASS").as_deref() == Ok("1")
}

/// R2 D-4a-3 (`IG_PRO_VERIFY_MHC64=1`, single pass only): each mHC boundary
/// runs once over 64 rows on SGLang's >32-row path (verify64) instead of
/// twice on the 32-row FMA path.
fn mhc64() -> bool {
    single_pass() && std::env::var("IG_PRO_VERIFY_MHC64").as_deref() == Ok("1")
}

/// `IG_PRO_VERIFY_GRAPH=1`: decode runs through the MTP verify graph.
pub(in crate::real::pro_model) fn verify_graph_enabled() -> bool {
    std::env::var("IG_PRO_VERIFY_GRAPH").as_deref() == Ok("1")
}

/// Every owner decodes or idles with at most 32 spans of one row per lane at most.
pub(in crate::real::pro_model) fn verify_plan_eligible(plan: &RankLocalStepPlan, context: usize) -> bool {
    plan.mode == crate::pro_schedule::RankLocalMode::Decode
        && plan.ranks.iter().zip(&plan.rank_modes).all(|(batch, phase)| {
            matches!(phase, None | Some(Phase::Decode))
                && batch.sequences.len() <= LANE_ROWS
                && batch.sequences.iter().all(|span| {
                    (1..=LANES).contains(&span.tokens.len()) && span.positions.len() == span.tokens.len()
                        && span.sample && span.positions.start != 0 && span.positions.end <= context
                })
        })
}
const LANE_ROWS: usize = 32;
const HIDDEN: usize = 7168;

/// One verify layer: both attention lanes, their post/pre boundaries, and
/// the 64-row FFN tail.
pub(super) struct VerifyLayerGraph<'model, 'buffers> {
    /// The two 32-row lanes, or the one 64-row single-pass attention.
    pub attention: Vec<&'buffers mut B32Attention<'model>>,
    /// One post/pre per 32-row lane, or one 64-row verify64 boundary.
    pub attention_to_ffn: Vec<ProMhcPostPreB32<'buffers>>,
    /// The single-pass attention's 64-row WoB output, whose halves are the
    /// lanes' bound branches; absent for two lanes.
    pub branch: Option<&'buffers mut DeviceBuf>,
    pub ffn: BorrowedFfnTail<'buffers>,
    pub inputs: VerifyFfnInputs,
    pub routes: &'buffers mut VerifyRouteHalves,
    /// The 64-row branch the next layer's two post/pre halves read.
    pub next_branch: Option<&'buffers mut DeviceBuf>,
    pub ffn_to_attention: Option<Vec<ProMhcPostPreB32<'buffers>>>,
}

/// Fixed allocations of a verify graph, bound before any plan reads them.
pub(super) struct B32VerifyLayerStorage<'model> {
    /// Per attention instance (two 32-row lanes, or one 64-row), per layer.
    attention: Vec<Vec<B32Attention<'model>>>,
    /// 64-row attention input residual of layers 1..61 and its lane views.
    residual: Vec<ProBf16Activation>,
    residual_lanes: Vec<[ProBf16Activation; LANES]>,
    /// 64-row attention output branch of every layer and its lane views.
    attention_branch: Vec<DeviceBuf>,
    attention_branch_lanes: Vec<[DeviceBuf; LANES]>,
    ffn: Vec<ProMhcB32TailWorkspace>,
    mhc_halves: Vec<VerifyMhcHalves>,
    route_halves: Vec<VerifyRouteHalves>,
    /// 64-row FFN-to-attention branch of layers 0..60, its lane views and a
    /// whole view (the verify64 boundary's bound branch).
    ffn_branch: Vec<DeviceBuf>,
    ffn_branch_lanes: Vec<[DeviceBuf; LANES]>,
    ffn_branch_rows: Vec<DeviceBuf>,
}

/// One value per verify lane from a fallible constructor.
fn lane_array<T>(mut make: impl FnMut(usize) -> Result<T>) -> Result<[T; LANES]> {
    let mut values = Vec::with_capacity(LANES);
    for lane in 0..LANES {
        values.push(make(lane)?);
    }
    values.try_into().map_err(|_| "Pro MTP verify lane array differs".into())
}

fn lane_view(buffer: &DeviceBuf, lane: usize) -> DeviceBuf {
    let bytes = buffer.bytes() / LANES;
    DeviceBuf::from_dev_ptr(buffer.ptr_at(lane * bytes).cast_mut(), bytes)
}

impl<'model> B32VerifyLayerStorage<'model> {
    /// # Safety
    /// As [`B32LayerStorage::bind`]. `embedding` is the 64-row embedding
    /// residual `[lane 0 | lane 1]`; lane 1 binds its C4 scores under tag 1.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn bind(
        owner: &ProOperatorOwner,
        blocks: &'model [Block],
        packed: &'model ProPackedAttentionRank,
        cache: &mut [ProPackedAttentionLayer],
        pages: &PagedKv,
        roles: &[u32],
        query: &'model ProPackedFullQuery,
        projection: &PreparedArtifacts,
        streams: &'model AttentionStreams,
        origin: &'model SideStream,
        embedding: &ProBf16Activation,
        experts: &ProMegaMoeRuntime,
        shared_c4: Option<super::super::b32_attention_graph::SharedC4<'_>>,
        geometry: AttentionGeometry,
    ) -> Result<Self> {
        if blocks.len() != crate::PRO_LAYERS {
            return Err("Pro MTP verify graph storage requires every main layer".into());
        }
        let roles = full_b32_layer_roles(roles)?;
        unsafe {
            Self::bind_layers(owner, blocks, packed, cache, pages, &roles, query, projection, streams, origin,
                embedding, experts, shared_c4, geometry)
        }
    }

    /// R2 D-3d: the SWA-only NextN layer as a one-layer verify storage whose
    /// lane inputs are the NextN input combine.
    ///
    /// # Safety
    /// As [`Self::bind`].
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn bind_nextn(
        owner: &ProOperatorOwner,
        block: &'model Block,
        packed: &'model ProPackedAttentionRank,
        layer: &mut ProPackedAttentionLayer,
        pages: &PagedKv,
        query: &'model ProPackedFullQuery,
        projection: &PreparedArtifacts,
        streams: &'model AttentionStreams,
        origin: &'model SideStream,
        input: &ProBf16Activation,
        experts: &ProMegaMoeRuntime,
        geometry: AttentionGeometry,
    ) -> Result<Self> {
        unsafe {
            Self::bind_layers(owner, std::slice::from_ref(block), packed, std::slice::from_mut(layer), pages,
                &[Compression::None], query, projection, streams, origin, input, experts, None, geometry)
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn bind_layers(
        owner: &ProOperatorOwner,
        blocks: &'model [Block],
        packed: &'model ProPackedAttentionRank,
        cache: &mut [ProPackedAttentionLayer],
        pages: &PagedKv,
        roles: &[Compression],
        query: &'model ProPackedFullQuery,
        projection: &PreparedArtifacts,
        streams: &'model AttentionStreams,
        origin: &'model SideStream,
        embedding: &ProBf16Activation,
        experts: &ProMegaMoeRuntime,
        shared_c4: Option<super::super::b32_attention_graph::SharedC4<'_>>,
        geometry: AttentionGeometry,
    ) -> Result<Self> {
        let rows = crate::pro_schedule::MTP_VERIFY_GRAPH_ROWS;
        if blocks.is_empty() || cache.len() != blocks.len() || roles.len() != blocks.len()
            || (embedding.rows, embedding.cols) != (rows, HIDDEN * 4)
        {
            return Err("Pro MTP verify graph storage layers, roles and 64-row input differ".into());
        }
        owner.check()?;
        origin.require_outside_capture()?;
        let instances = if single_pass() { 1 } else { LANES };
        let residual = (1..blocks.len())
            .map(|_| Ok(ProBf16Activation {
                data: allocate(owner, rows * HIDDEN * 8)?,
                rows,
                cols: HIDDEN * 4,
                owner: owner.child(),
            }))
            .collect::<Result<Vec<_>>>()?;
        let residual_lanes = residual.iter()
            .map(|input| std::array::from_fn(|lane| lane_activation(owner, input, lane)))
            .collect();
        let attention_branch = (0..blocks.len())
            .map(|_| allocate(owner, rows * HIDDEN * 2))
            .collect::<Result<Vec<_>>>()?;
        let attention_branch_lanes = attention_branch.iter()
            .map(|branch| std::array::from_fn(|lane| lane_view(branch, lane)))
            .collect();
        let ffn_branch = (1..blocks.len())
            .map(|_| allocate(owner, rows * HIDDEN * 2))
            .collect::<Result<Vec<_>>>()?;
        let ffn_branch_lanes = ffn_branch.iter()
            .map(|branch| std::array::from_fn(|lane| lane_view(branch, lane)))
            .collect();
        let ffn_branch_rows = ffn_branch.iter()
            .map(|branch| DeviceBuf::from_dev_ptr(branch.ptr().cast_mut(), branch.bytes()))
            .collect();
        let mut attention: Vec<Vec<B32Attention<'model>>> =
            (0..instances).map(|_| Vec::with_capacity(blocks.len())).collect();
        let mut ffn = Vec::with_capacity(blocks.len());
        let mut mhc_halves = Vec::with_capacity(blocks.len());
        let mut route_halves = Vec::with_capacity(blocks.len());
        let binding = (|| {
            for (index, (block, arena)) in blocks.iter().zip(&mut *cache).enumerate() {
                let workspace = ProMhcB32TailWorkspace::prepare_resident(&block.ffn, experts, origin, rows)?;
                let (mhc, routes) = workspace.verify_halves()?;
                ffn.push(workspace);
                mhc_halves.push(mhc);
                route_halves.push(routes);
                let input = if index == 0 { embedding } else { &residual[index - 1] };
                for (lane, bound_lane) in attention.iter_mut().enumerate() {
                    // Two lanes bind 32-row views; the single pass binds all 64 rows.
                    let lane_input = (instances == LANES).then(|| lane_activation(owner, input, lane));
                    let bound = unsafe {
                        B32Attention::bind(
                            owner, &block.attention, packed, pages, roles[index], query,
                            projection, streams, lane_input.as_ref().unwrap_or(input), origin, geometry,
                        )?
                    }.with_c4_tag(lane as u8);
                    bound_lane.push(bound);
                    let bound = bound_lane.last_mut().expect("lane attention just bound");
                    // R2 D-5 O-4: the single pass's C4 scores read the shared metadata.
                    if let (Some(shared), Compression::C4) = (shared_c4, roles[index]) {
                        if instances != 1 {
                            return Err("Pro verify shared C4 metadata needs the single-pass attention".into());
                        }
                        bound.use_shared_c4(shared)?;
                    }
                    unsafe { bound.bind_index(packed, arena, pages)? };
                }
            }
            Ok(())
        })();
        if let Err(error) = binding {
            for lane in &attention {
                for (bound, arena) in lane.iter().zip(&mut *cache) {
                    unsafe { bound.release_index(arena)? };
                }
            }
            return Err(error);
        }
        Ok(Self {
            attention, residual, residual_lanes, attention_branch, attention_branch_lanes, ffn, mhc_halves,
            route_halves, ffn_branch, ffn_branch_lanes, ffn_branch_rows,
        })
    }

    /// # Safety
    /// The captured graph has been destroyed and all its streams drained.
    pub(super) unsafe fn release_indexes(&self, cache: &mut [ProPackedAttentionLayer]) -> Result<()> {
        for lane in &self.attention {
            if cache.len() != lane.len() {
                return Err("Pro MTP verify graph release cache length differs".into());
            }
            for (bound, layer) in lane.iter().zip(&mut *cache) {
                unsafe { bound.release_index(layer)? };
            }
        }
        Ok(())
    }

    /// Bind both lanes' post/pre boundaries and call `run` with every layer.
    ///
    /// # Safety
    /// As [`B32LayerStorage::with_bindings`], with the 64-row embedding.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn with_bindings<T>(
        &mut self,
        embedding: &ProBf16Activation,
        blocks: &'model [Block],
        origin: &Rc<SideStream>,
        assets: Artifacts<'_>,
        mhc64: Option<&Rc<Verify64Mhc>>,
        nextn: Option<(&mut B32VerifyLayerStorage<'model>, &ProBf16Activation, &'model Block)>,
        run: impl FnOnce(Vec<VerifyLayerGraph<'model, '_>>, Option<VerifyLayerGraph<'model, '_>>)
            -> Result<(T, Vec<B32PostPrePlan>)>,
    ) -> Result<(T, Vec<B32PostPrePlan>, Vec<DeviceBuf>)> {
        let layers = blocks.len();
        let instances = self.attention.len();
        if !matches!(instances, 1 | LANES) || self.attention.iter().any(|lane| lane.len() != layers)
            || self.ffn.len() != layers
        {
            return Err("Pro MTP verify graph storage and model layer counts differ".into());
        }
        // mHC boundaries per layer: two 32-row lanes, or one 64-row verify64.
        let boundaries = if mhc64.is_some() { 1 } else { LANES };
        if boundaries == 1 && instances != 1 {
            return Err("Pro MTP verify64 mHC needs the single-pass attention".into());
        }
        // The attention-side gates of one boundary: a 32-row lane attention
        // reads its view, the single-pass attention one lane of its 64 rows,
        // or all 64 rows for the verify64 boundary.
        let lane_gates = |attention: &[Vec<B32Attention<'model>>], index: usize, input: &ProBf16Activation, lane: usize| {
            unsafe {
                match attention {
                    [single] if boundaries == 1 => single[index].bind_mhc_gates(input),
                    [single] => single[index].bind_mhc_gates_lane(input, lane),
                    lanes => lanes[lane][index].bind_mhc_gates(&lane_activation(&input.owner, input, lane)),
                }
            }
        };
        // R2 D-3d: the one NextN layer's attention-side gates and weights; it
        // has no next layer, so its FFN tail ends in the 64-row output.
        let nextn_inputs = match &nextn {
            Some((storage, input, _)) => Some((0..boundaries)
                .map(|lane| lane_gates(storage.attention.as_slice(), 0, input, lane))
                .collect::<Result<Vec<_>>>()?),
            None => None,
        };
        let nextn_weights = match (&nextn, &nextn_inputs) {
            (Some((_, _, block)), Some(gates)) => Some(gates.iter()
                .map(|gates| block.ffn.prepare_mhc_b32_weights(gates, origin))
                .collect::<Result<Vec<_>>>()?),
            _ => None,
        };
        // Attention-side gates of every layer and boundary.
        let attn_inputs = (0..boundaries).map(|lane| {
            (0..layers).map(|index| {
                let input = if index == 0 { embedding } else { &self.residual[index - 1] };
                lane_gates(self.attention.as_slice(), index, input, lane)
            }).collect::<Result<Vec<_>>>()
        }).collect::<Result<Vec<_>>>()?;
        // FFN-side gates of layers 0..60 for each boundary.
        let ffn_inputs = (0..boundaries).map(|lane| {
            self.mhc_halves.iter().zip(blocks).take(layers - 1)
                .map(|(halves, block)| unsafe {
                    if boundaries == 1 {
                        halves.post_inputs_rows(&block.ffn, origin)
                    } else {
                        halves.post_inputs(&block.ffn, lane, origin)
                    }
                })
                .collect::<Result<Vec<_>>>()
        }).collect::<Result<Vec<_>>>()?;
        let attn_weights = attn_inputs.iter().map(|lane| {
            blocks.iter().zip(lane)
                .map(|(block, gates)| block.ffn.prepare_mhc_b32_weights(gates, origin))
                .collect::<Result<Vec<_>>>()
        }).collect::<Result<Vec<_>>>()?;
        let ffn_weights = (0..boundaries).map(|lane| {
            blocks.iter().zip(&self.attention[lane.min(instances - 1)]).skip(1).zip(&ffn_inputs[lane])
                .map(|((block, attention), gates)| {
                    block.attention.b32_prefix(attention.compression() as usize)?
                        .prepare_b32_cross_layer_mhc_weights(gates, origin)
                })
                .collect::<Result<Vec<_>>>()
        }).collect::<Result<Vec<_>>>()?;
        let Self {
            attention, residual, residual_lanes, attention_branch, attention_branch_lanes, ffn, mhc_halves,
            route_halves, ffn_branch, ffn_branch_lanes, ffn_branch_rows,
        } = self;
        // Each layer's attention instances, in lane order.
        let mut per_layer: Vec<Vec<&mut B32Attention<'model>>> =
            (0..layers).map(|_| Vec::with_capacity(instances)).collect();
        for lane in attention.iter_mut() {
            for (slot, bound) in per_layer.iter_mut().zip(lane.iter_mut()) {
                slot.push(bound);
            }
        }
        // Next-layer post/pre halves: layer L's 64-row FFN branch feeds layer
        // L+1's attention input of each lane.
        let mut next = Vec::with_capacity(layers - 1);
        if let Some(mhc) = mhc64 {
            for (index, (branch, input)) in ffn_branch_rows.iter_mut().zip(residual.iter_mut()).enumerate() {
                let [single] = per_layer[index + 1].as_mut_slice() else {
                    return Err("Pro MTP verify64 layer needs one attention instance".into());
                };
                let destinations = single.fused_mhc_destinations(input)?;
                next.push(vec![unsafe {
                    ProMhcPostPreB32::bind_next_attention_verify64(
                        &ffn_weights[0][index], &ffn_inputs[0][index], branch, destinations, mhc, origin,
                    )?
                }]);
            }
        }
        for (index, (lanes, residual_pair)) in ffn_branch_lanes.iter_mut().zip(residual_lanes.iter_mut())
            .enumerate().filter(|_| mhc64.is_none())
        {
            let destinations: [Destinations<'_>; LANES] = match per_layer[index + 1].as_mut_slice() {
                [single] => {
                    // The 32-row FMA boundaries of the two-lane single pass (more lanes use verify64).
                    let [residual_b, residual_d] = residual_pair.as_mut_slice() else {
                        return Err("Pro MTP verify lane boundaries need two lanes or IG_PRO_VERIFY_MHC64".into());
                    };
                    Vec::from(single.fused_mhc_destinations_lanes([residual_b, residual_d])?).try_into()
                        .map_err(|_| "Pro MTP verify lane destinations differ")?
                }
                instances if instances.len() == LANES => {
                    let bound = instances.iter_mut().zip(residual_pair.iter_mut())
                        .map(|(attention, residual)| attention.fused_mhc_destinations(residual))
                        .collect::<Result<Vec<_>>>()?;
                    bound.try_into().map_err(|_| "Pro MTP verify lane destinations differ")?
                }
                _ => return Err("Pro MTP verify layer has no attention instance".into()),
            };
            let mut plans = Vec::with_capacity(LANES);
            for (lane, (branch, destination)) in lanes.iter_mut().zip(destinations).enumerate() {
                plans.push(unsafe {
                    ProMhcPostPreB32::bind_next_attention(
                        &ffn_weights[lane][index], &ffn_inputs[lane][index], branch, destination, assets, origin,
                    )?
                });
            }
            next.push(plans);
        }
        let mut next = next.into_iter();
        let mut next_branch = ffn_branch.iter_mut();
        let mut graphs = Vec::with_capacity(layers);
        for (index, ((((attention, branch), branch_lanes), (workspace, mhc)), routes)) in
            per_layer.into_iter()
                .zip(attention_branch.iter_mut())
                .zip(attention_branch_lanes.iter_mut())
                .zip(ffn.iter_mut().zip(mhc_halves.iter_mut()))
                .zip(route_halves.iter_mut())
                .enumerate()
        {
            let (attention_to_ffn, branch) = match mhc64 {
                Some(verify64) => (vec![ProMhcPostPreB32::bind_verify64(&attn_weights[0][index],
                    &attn_inputs[0][index], branch, mhc.destinations_rows(), verify64, origin)?], None),
                None => {
                    let destinations: [Destinations<'_>; LANES] = mhc.destinations();
                    let mut plans = Vec::with_capacity(LANES);
                    for (lane, (lane_branch, destination)) in branch_lanes.iter_mut().zip(destinations).enumerate() {
                        plans.push(ProMhcPostPreB32::bind(&attn_weights[lane][index], &attn_inputs[lane][index],
                            lane_branch, destination, assets, origin)?);
                    }
                    (plans, (attention.len() == 1).then_some(branch))
                }
            };
            let (inputs, tail) = workspace.borrow_for_verify();
            let last = index + 1 == layers;
            graphs.push(VerifyLayerGraph {
                attention,
                attention_to_ffn,
                branch,
                ffn: tail,
                inputs,
                routes,
                next_branch: if last { None } else { next_branch.next() },
                ffn_to_attention: if last {
                    None
                } else {
                    Some(next.next().ok_or("Pro MTP verify next-layer post/pre is absent")?)
                },
            });
        }
        let nextn_graph = match (nextn, &nextn_inputs, &nextn_weights) {
            (Some((storage, _, _)), Some(gates), Some(weights)) => {
                let B32VerifyLayerStorage {
                    attention, attention_branch, attention_branch_lanes, ffn, mhc_halves, route_halves, ..
                } = storage;
                let mhc = mhc_halves.first_mut().ok_or("Pro NextN verify storage lacks its mHC halves")?;
                let whole = attention_branch.first_mut().ok_or("Pro NextN verify branch is absent")?;
                let attention = attention.iter_mut()
                    .map(|lane| lane.first_mut().ok_or("Pro NextN verify attention is absent"))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let (attention_to_ffn, branch) = match mhc64 {
                    Some(verify64) => (vec![ProMhcPostPreB32::bind_verify64(&weights[0], &gates[0], whole,
                        mhc.destinations_rows(), verify64, origin)?], None),
                    None => {
                        let destinations: [Destinations<'_>; LANES] = mhc.destinations();
                        let branches = attention_branch_lanes.first_mut().ok_or("Pro NextN branch")?;
                        let mut plans = Vec::with_capacity(LANES);
                        for (lane, (lane_branch, destination)) in branches.iter_mut().zip(destinations).enumerate() {
                            plans.push(ProMhcPostPreB32::bind(&weights[lane], &gates[lane], lane_branch, destination,
                                assets, origin)?);
                        }
                        (plans, (attention.len() == 1).then_some(whole))
                    }
                };
                let (inputs, tail) = ffn.first_mut().ok_or("Pro NextN verify storage lacks its FFN")?.borrow_for_verify();
                Some(VerifyLayerGraph {
                    attention,
                    attention_to_ffn,
                    branch,
                    ffn: tail,
                    inputs,
                    routes: route_halves.first_mut().ok_or("Pro NextN verify storage lacks its routes")?,
                    next_branch: None,
                    ffn_to_attention: None,
                })
            }
            _ => None,
        };
        let (result, plans) = run(graphs, nextn_graph)?;
        let norms = attn_weights.into_iter().flatten().chain(ffn_weights.into_iter().flatten())
            .chain(nextn_weights.into_iter().flatten())
            .map(|weights| weights.into_original_norm()).collect();
        Ok((result, plans, norms))
    }
}

/// The capture-time owners of one verify graph.
pub(super) struct B32VerifyGraphOps<'model, 'buffers> {
    pub blocks: &'model [Block],
    pub packed: &'model ProPackedAttentionRank,
    pub context: &'model ProDeepGemmContext,
    pub embedding: &'model ProEmbedding,
    pub stream: &'model SideStream,
    pub score: &'model ProB32ScoreModule,
    /// R2 E-15b: the draft lane's router selection stream.
    pub route_lane: Option<&'model crate::real::pro_block_ffn::RouteLane>,
    pub layers: Vec<VerifyLayerGraph<'model, 'buffers>>,
    pub cache: &'buffers mut [ProPackedAttentionLayer],
    pub input: [&'buffers mut B32Input; LANES],
    pub compression: [&'buffers mut ProB32CompressMetadata; LANES],
    /// One per attention instance (two 32-row lanes or one 64-row).
    pub attention_output: Vec<&'buffers mut ProB32AttentionOutput>,
    pub experts: &'buffers mut ProMegaMoeRuntime,
    /// One per lane, or (R2 E-21) one 64-row terminal for both lanes.
    pub terminal: Vec<&'buffers mut B32Terminal<'model, 'model>>,
    /// Per lane; with the 64-row head passes they are views of the passes' pairs.
    pub sampler: [&'buffers mut B32TailSampler; LANES],
    /// R2 E-21: the 64-row sampler of both lanes.
    /// R2 E-21 / R3 9.38: one sampler per 64-row head pass (two lanes each);
    /// empty when every lane runs its own head.
    pub head_sampler: Vec<&'buffers mut B32TailSampler>,
    pub head: &'buffers mut TpHead,
    pub transport: &'buffers mut ProNccl,
    pub rank: ProRank,
    pub barrier_send: &'buffers DeviceBuf,
    pub barrier_receive: &'buffers mut DeviceBuf,
    pub marks: Option<&'buffers [ig_kernels::XTimeEvent]>,
    pub nextn: Option<NextnOps<'model, 'buffers>>,
    /// R2 D-5 O-1: SGLang's accept chain and per-slot device step state.
    pub device_state: Option<&'buffers mut VerifyDeviceState>,
    /// R2 D-5 O-2: SGLang's in-graph core metadata; in shadow mode compared
    /// to the first C128 layer's host-staged metadata, else read by every layer.
    pub core_meta: Option<(&'buffers mut VerifyCoreMetadata, CoreMetaMode)>,
    /// Sampled drafts: the sampling stage; when present the capture splits into
    /// a main and a tail graph.
    pub graph_sampler: Option<&'buffers mut VerifyGraphSampler>,
    /// The instance this graph binds: its FlashMLA bridge captures the decode nodes.
    pub geometry: AttentionGeometry,
}

/// R2 D-3d: the NextN draft's capture-time owners.
pub(super) struct NextnOps<'model, 'buffers> {
    pub nextn: &'model ProNextn,
    pub layer: VerifyLayerGraph<'model, 'buffers>,
    pub cache: &'buffers mut ProPackedAttentionLayer,
    pub glue: &'buffers mut NextnGlue,
    pub terminal: &'buffers mut B32Terminal<'model, 'model>,
    pub sampler: &'buffers mut B32TailSampler,
}

/// A 32-row lane view of a 64-row residual.
fn lane_activation(owner: &ProOperatorOwner, residual: &ProBf16Activation, lane: usize) -> ProBf16Activation {
    ProBf16Activation {
        data: lane_view(residual.buffer(), lane),
        rows: residual.rows / LANES,
        cols: residual.cols,
        owner: owner.child(),
    }
}

impl B32VerifyGraphOps<'_, '_> {
    /// One verify forward on the origin: per layer the bonus lane, then the
    /// draft lane (which reads the KV the bonus lane just wrote), or the one
    /// 64-row single-pass attention, then one 64-row FFN; finally each lane's
    /// terminal, TP head and argmax.
    /// `attention(binding, leading, attention, cache, compression)` enqueues
    /// that attention's prepare (with the leading mHC pre when `leading`) and
    /// FlashMLA decode, with one compressor metadata per 32-row half;
    /// bindings run `instances * layer + instance`, the NextN layer last.
    ///
    /// # Safety
    /// As [`B32GraphOps::forward`].
    pub(super) unsafe fn forward(
        &mut self,
        owner: &ProOperatorOwner,
        mut attention: impl FnMut(
            usize,
            bool,
            &mut B32Attention<'_>,
            &mut ProPackedAttentionLayer,
            &[&ProB32CompressMetadata],
        ) -> Result<()>,
        part: ForwardPart,
    ) -> Result<()> {
        let (main, tail) = (part != ForwardPart::Tail, part != ForwardPart::Main);
        let marks = self.marks;
        let stream = self.stream;
        let mark = |index: usize| -> Result<()> {
            if let Some(marks) = marks {
                marks.get(index).ok_or("Pro MTP verify profile mark is absent")?.record_external_on(stream)?;
            }
            Ok(())
        };
        if main {
            mark(0)?;
            for input in &mut self.input {
                unsafe { input.enqueue(self.embedding, self.stream)? };
            }
            if let Some((core, _)) = self.core_meta.as_mut() {
                unsafe { core.enqueue(self.stream)? };
            }
        }
        let inputs = &self.input;
        let tokens: [&DeviceBuf; LANES] = std::array::from_fn(|lane| inputs[lane].operands().0);
        let bound: [&DeviceBuf; LANES] = std::array::from_fn(|lane| inputs[lane].operands().1);
        let compressions = &self.compression;
        let compression: [&ProB32CompressMetadata; LANES] = std::array::from_fn(|lane| &*compressions[lane]);
        let (context, packed) = (self.context, self.packed);
        let mut bindings = 0;
        let layers = self.layers.len();
        if main {
        for (index, ((layer, block), cache)) in self.layers.iter_mut()
            .zip(self.blocks).zip(&mut *self.cache).enumerate()
        {
            let instances = layer.attention.len();
            let lanes = if skip_draft_attention() { 1 } else { instances };
            for lane in 0..lanes {
                let metadata: &[&ProB32CompressMetadata] =
                    if instances == 1 { &compression } else { &compression[lane..lane + 1] };
                attention(bindings, index == 0, layer.attention[lane], cache, metadata)?;
                bindings += 1;
                unsafe {
                    enqueue_layer_output(context, packed, layer, lane, &mut self.attention_output)?;
                }
                mark(1 + 3 * index + lane)?;
            }
            if lanes == 1 {
                mark(2 + 3 * index)?;
            }
            let weights = block.packed_experts.as_ref().ok_or("Pro MTP verify graph lacks a MegaMoE layer")?;
            let next = match (layer.next_branch.as_deref_mut(), layer.ffn_to_attention.as_mut()) {
                (Some(branch), Some(plans)) => Some((branch, plans.iter_mut().collect())),
                (None, None) => None,
                _ => return Err("Pro MTP verify layer boundary bindings differ".into()),
            };
            unsafe {
                layer.ffn.enqueue_resident_verify(
                    layer.routes, &layer.inputs, &block.ffn, self.context, self.experts, weights,
                    tokens, bound, self.score, self.stream, next,
                    self.route_lane,
                )?;
            }
            mark(3 + 3 * index)?;
        }
        let layers = self.layers.len();
        let residual = self.layers.last().ok_or("Pro MTP verify graph lacks a terminal layer")?.ffn.residual();
        if !self.head_sampler.is_empty() {
            // R2 E-21: two lanes' TP head and argmax in one 64-row pass; the terminal covers
            // every lane at once. R3 9.38: four lanes take two such passes.
            let [terminal] = self.terminal.as_mut_slice() else {
                return Err("Pro MTP verify 64-row head needs exactly one terminal".into());
            };
            let pass_rows = super::super::tp_head::VERIFY_HEAD_ROWS;
            unsafe {
                let hidden = terminal.enqueue(residual)?;
                if hidden.rows != self.head_sampler.len() * pass_rows {
                    return Err("Pro MTP verify head passes differ from the terminal rows".into());
                }
                for (pass, sampler) in self.head_sampler.iter_mut().enumerate() {
                    let bytes = pass_rows * hidden.cols * 2;
                    let rows = ProBf16Activation {
                        data: DeviceBuf::from_dev_ptr(hidden.buffer().ptr_at(pass * bytes).cast_mut(), bytes),
                        rows: pass_rows, cols: hidden.cols, owner: owner.child(),
                    };
                    self.head.enqueue_graph_projection(self.transport, &rows, self.stream.raw())?;
                    sampler.enqueue_pairs_on_graph(self.head, self.rank, self.stream)?;
                }
            }
            mark(3 * layers + 1)?;
            mark(3 * layers + 2)?;
        } else {
            let lanes: [ProBf16Activation; LANES] = std::array::from_fn(|lane| lane_activation(owner, residual, lane));
            for (lane, residual) in lanes.iter().enumerate() {
                unsafe {
                    let hidden = self.terminal[lane].enqueue(residual)?;
                    self.head.enqueue_graph_projection(self.transport, hidden, self.stream.raw())?;
                    self.sampler[lane].enqueue_pairs_on_graph(self.head, self.rank, self.stream)?;
                }
                mark(3 * layers + 1 + lane)?;
            }
        }
        }
        if !tail {
            return Ok(());
        }
        // P2.1c: the tail of a split capture binds only the NextN layer's decodes.
        if part == ForwardPart::Tail {
            bindings = 0;
        }
        if let Some(state) = self.device_state.as_deref_mut() {
            // SGLang's two-row accept chain (wider spans: R3 9.38 W2).
            let ([tokens_bonus, tokens_draft], [bonus, draft]) = (&tokens[..], &self.sampler[..]) else {
                return Err("Pro verify device state needs the two-lane verify graph".into());
            };
            unsafe { state.enqueue([tokens_bonus, tokens_draft], [bonus.pairs(), draft.pairs()], self.stream)? };
        }
        if let Some(nextn) = self.nextn.as_mut() {
            // R2 D-3d: accept, NextN input, the NextN layer, select and head.
            let final_residual = self.layers.last().ok_or("Pro MTP verify graph lacks a terminal layer")?.ffn.residual();
            unsafe {
                let samplers = &self.sampler;
                nextn.glue.enqueue_accept(std::array::from_fn(|lane| samplers[lane].pairs()), &tokens[1..], self.stream)?;
                nextn.glue.enqueue_input(nextn.nextn, self.context, self.embedding, final_residual, self.stream)?;
            }
            let instances = nextn.layer.attention.len();
            for lane in 0..instances {
                let metadata: &[&ProB32CompressMetadata] =
                    if instances == 1 { &compression } else { &compression[lane..lane + 1] };
                attention(bindings, true, nextn.layer.attention[lane], nextn.cache, metadata)?;
                bindings += 1;
                unsafe { enqueue_layer_output(context, packed, &mut nextn.layer, lane, &mut self.attention_output)? };
            }
            let block = &nextn.nextn.block;
            let weights = block.packed_experts.as_ref().ok_or("Pro NextN verify graph lacks its MegaMoE layer")?;
            let nextn_tokens = nextn.glue.tokens();
            unsafe {
                nextn.layer.ffn.enqueue_resident_verify(
                    nextn.layer.routes, &nextn.layer.inputs, &block.ffn, self.context, self.experts, weights,
                    nextn_tokens, bound, self.score, self.stream, None,
                    self.route_lane,
                )?;
                let output = nextn.layer.ffn.residual();
                let selected = nextn.glue.enqueue_select(output, self.stream)?;
                let hidden = nextn.terminal.enqueue(selected)?;
                self.head.enqueue_graph_projection(self.transport, hidden, self.stream.raw())?;
                nextn.sampler.enqueue_pairs_on_graph(self.head, self.rank, self.stream)?;
            }
            mark(3 * layers + 3)?;
            // R2 D-5 O-5a: the next step's slot state.
            if let (Some((core, _)), Some(state)) = (self.core_meta.as_mut(), self.device_state.as_deref()) {
                unsafe { core.enqueue_store_slots(state.outputs(), nextn.sampler.pairs(), self.stream)? };
            }
        }
        Ok(())
    }
}

/// The output projection and post/pre of attention instance `lane` of one
/// verify layer: a 32-row lane feeds its own post/pre, the single-pass
/// attention one 64-row WoB whose halves both lanes' post/pre read.
///
/// # Safety
/// As [`B32Attention::enqueue_output`].
unsafe fn enqueue_layer_output(
    context: &ProDeepGemmContext,
    packed: &ProPackedAttentionRank,
    layer: &mut VerifyLayerGraph<'_, '_>,
    lane: usize,
    outputs: &mut [&mut ProB32AttentionOutput],
) -> Result<()> {
    if layer.attention.len() != outputs.len() {
        return Err("Pro MTP verify attention instances and outputs differ".into());
    }
    unsafe {
        match (layer.attention.as_mut_slice(), layer.branch.as_deref_mut(), layer.attention_to_ffn.as_mut_slice()) {
            // One 64-row attention into one verify64 boundary.
            ([single], None, [plan]) => single.enqueue_output(context, packed, outputs[0], plan).map(|_| ()),
            ([single], Some(branch), [bonus, draft]) => {
                single.enqueue_output_lanes(context, packed, outputs[0], branch, [bonus, draft])
            }
            (lanes, None, plans) if lanes.len() == LANES && plans.len() == LANES => lanes[lane]
                .enqueue_output(context, packed, outputs[lane], &mut plans[lane])
                .map(|_| ()),
            _ => Err("Pro MTP verify layer attention and branch bindings differ".into()),
        }
    }
}

impl B32VerifyGraphOps<'_, '_> {
    fn barrier(&mut self) -> Result<()> {
        self.transport.all_gatherv(
            self.barrier_send, self.barrier_receive, [1; DP_OWNERS], 1, ProCollectiveDtype::I32,
        )
    }

    fn drain(&self) {
        if let Some(layer) = self.layers.iter().find(|layer| layer.attention[0].has_c4()) {
            // The fixed rank streams are shared by every layer and lane.
            layer.attention[0].drain();
        }
        if let Err(error) = self.stream.synchronize() {
            eprintln!("Pro MTP verify graph stream could not drain: {error}");
            std::process::abort();
        }
    }

    /// Every status the replay copies back, in readback order.
    fn verify(&self, mut read: impl FnMut(&DeviceBuf, usize, &mut [u8]) -> Result<()>) -> Result<()> {
        let lanes: [usize; LANES] = std::array::from_fn(|lane| self.input[lane].real_rows());
        for input in &self.input {
            input.verify_status(&mut read)?;
        }
        for layer in &self.layers {
            for attention in &layer.attention {
                attention.verify_status(&mut read)?;
            }
            layer.ffn.check_resident_lanes(lanes, true, &mut read)?;
        }
        if let Some(nextn) = &self.nextn {
            for attention in &nextn.layer.attention {
                attention.verify_status(&mut read)?;
            }
            nextn.layer.ffn.check_resident_lanes(lanes, true, &mut read)?;
            for status in nextn.glue.statuses() {
                let mut word = [0; 4];
                read(status, 0, &mut word)?;
                if word != [0; 4] {
                    return Err("Pro NextN verify graph accept, quantization or embedding status is nonzero".into());
                }
            }
        }
        let layers = self.layers.len() + usize::from(self.nextn.is_some());
        for output in &self.attention_output {
            unsafe { output.check_finite(0..layers, self.stream, &mut read)? };
        }
        Ok(())
    }

    fn bind_readback(&self, owner: &ProOperatorOwner) -> Result<B32Readback> {
        let mut ranges = Vec::new();
        let mut size = 0;
        let mut bind = |buffer: &DeviceBuf, offset: usize, len: usize| -> Result<()> {
            if buffer.device() != owner.device || buffer.is_pinned()
                || len == 0 || offset.checked_add(len).is_none_or(|end| end > buffer.bytes())
            {
                return Err("Pro MTP verify replay status range is outside its resident owner".into());
            }
            ranges.push((buffer.ptr_at(offset).cast::<u8>(), size, len));
            size += len;
            Ok(())
        };
        for sampler in &self.sampler {
            bind(sampler.pairs(), 0, sampler.pairs().bytes())?;
        }
        if let Some(nextn) = &self.nextn {
            bind(nextn.sampler.pairs(), 0, nextn.sampler.pairs().bytes())?;
            for output in nextn.glue.outputs() {
                bind(output, 0, output.bytes())?;
            }
        }
        if let Some(state) = self.device_state.as_deref() {
            for output in state.outputs() {
                bind(output, 0, output.bytes())?;
            }
        }
        if let Some([lengths, tokens]) = self.core_meta.as_ref().and_then(|(core, _)| core.slot_outputs()) {
            let core = &self.core_meta.as_ref().expect("slot state lives in the core metadata").0;
            bind(lengths, 0, lengths.bytes())?;
            bind(tokens, 0, tokens.bytes())?;
            bind(core.staged_lengths(), 0, core.staged_lengths().bytes())?;
            for input in &self.input {
                let (staged, _) = input.operands();
                bind(staged, 0, staged.bytes())?;
            }
        }
        if let Some((core, CoreMetaMode::Shadow)) = self.core_meta.as_ref() {
            let reference = self.layers.iter()
                .filter_map(|layer| layer.attention.first())
                .map(|attention| attention.packed_metadata())
                .find(|metadata| metadata.compression() == crate::pro_flashmla_v4::Compression::C128)
                .ok_or("Pro verify core metadata has no C128 reference layer")?
                .core_outputs()?;
            for (output, (_, row_bytes)) in core.outputs().into_iter().zip(core_meta::CORE_FIELDS) {
                bind(output, 0, 2 * LANE_ROWS * row_bytes)?;
            }
            for (output, (_, row_bytes)) in reference.into_iter().zip(core_meta::CORE_FIELDS) {
                bind(output, 0, 2 * LANE_ROWS * row_bytes)?;
            }
            // O-3a: both lanes' in-graph compressor steps, then the staged ones.
            bind(core.compress_steps(), 0, core_meta::COMPRESS_BYTES)?;
            for compression in &self.compression {
                bind(compression.device(), 0, compression.device().bytes())?;
            }
            // O-4: the in-graph C4 indexer metadata, then the first C4 layer's
            // two host-staged scores field by field.
            for (output, (_, row_bytes)) in core.c4_outputs().into_iter().zip(core_meta::C4_FIELDS) {
                bind(output, 0, 2 * LANE_ROWS * row_bytes)?;
            }
            let c4 = self.layers.iter().zip(&*self.cache)
                .find(|(layer, _)| layer.attention.first().is_some_and(|attention| attention.has_c4()))
                .map(|(_, cache)| cache)
                .ok_or("Pro verify core metadata has no C4 reference layer")?;
            let tags = [c4.c4_graph_metadata(self.stream, 0)?, c4.c4_graph_metadata(self.stream, 1)?];
            for (field, (_, row_bytes)) in core_meta::C4_FIELDS.iter().enumerate() {
                for tag in &tags {
                    bind(tag[field], 0, LANE_ROWS * row_bytes)?;
                }
            }
        }
        self.verify(|buffer, offset, bytes| {
            bytes.fill(0);
            bind(buffer, offset, bytes.len())
        })?;
        B32Readback::new(owner, ranges, size)
    }

    /// Capture at startup with empty lanes: every row uses the read-only SWA
    /// sentinel, disjoint compressor scratch and no compressed stores.
    ///
    /// # Safety
    /// As [`B32GraphOps::capture`] for a startup capture on all eight peers.
    pub(super) unsafe fn capture_startup(
        &mut self, pages: &PagedKv, step: StepId, owner: &ProOperatorOwner,
    ) -> Result<(B32Executable, Option<ResidentFlashMlaV4Graph>)> {
        let readback = self.bind_readback(owner)?;
        let staged = (|| -> Result<()> {
            unsafe {
                for lane in 0..LANES {
                    self.input[lane].stage(&[], self.stream)?;
                    self.compression[lane].stage_empty(pages, self.stream)?;
                }
                for (layer, cache) in self.layers.iter_mut().zip(&mut *self.cache) {
                    for attention in &mut layer.attention {
                        attention.stage_empty(self.packed, cache, pages, step)?;
                    }
                }
                if let Some(nextn) = self.nextn.as_mut() {
                    for attention in &mut nextn.layer.attention {
                        attention.stage_empty(self.packed, nextn.cache, pages, step)?;
                    }
                    nextn.glue.stage(&vec![Vec::new(); LANES - 1], [0; LANES], self.stream)?;
                }
            }
            Ok(())
        })();
        if staged.is_err() {
            self.drain();
        }
        staged?;
        self.drain();
        if let Some((core, CoreMetaMode::Switch)) = self.core_meta.as_ref() {
            for (lane, compression) in self.compression.iter_mut().enumerate() {
                unsafe { core.adopt_compress(compression, lane)? };
            }
            let outputs = core.outputs();
            let nextn = self.nextn.iter_mut().flat_map(|nextn| nextn.layer.attention.iter_mut());
            for attention in self.layers.iter_mut().flat_map(|layer| layer.attention.iter_mut()).chain(nextn) {
                unsafe { attention.adopt_core_metadata(outputs)? };
            }
        }
        let mut bindings = Vec::with_capacity(LANES * self.layers.len());
        // Profiling only: the two-lane graph without its draft lane.
        let take = if skip_draft_attention() { 1 } else { LANES };
        let mut groups = Vec::with_capacity(bindings.capacity());
        for (layer, cache) in self.layers.iter_mut().zip(&*self.cache) {
            for (lane, attention) in layer.attention.iter_mut().take(take).enumerate() {
                bindings.push(unsafe { attention.decode_binding(self.packed, cache)? });
                groups.push(crate::real::pro_flashmla_v4_bridge::schedule_group(attention.compression(), lane));
            }
        }
        if let Some(nextn) = self.nextn.as_mut() {
            if take < nextn.layer.attention.len() {
                return Err("Pro NextN verify graph needs both attention lanes".into());
            }
            for (lane, attention) in nextn.layer.attention.iter_mut().enumerate() {
                bindings.push(unsafe { attention.decode_binding(self.packed, nextn.cache)? });
                groups.push(crate::real::pro_flashmla_v4_bridge::schedule_group(attention.compression(), lane));
            }
        }
        let (context, packed, stream) = (self.context, self.packed, self.stream);
        let device = self.rank.rank() as i32;
        let leaf = packed.flash_for(self.geometry)?;
        for _ in 0..2 {
            self.barrier()?;
            let launched = unsafe {
                self.forward(owner, |binding, leading, attention, cache, compression| {
                    let (layout, raw) = &bindings[binding];
                    attention.enqueue_prepare_lanes(context, packed, cache, compression, stream.raw(), leading)?;
                    leaf.decode_prebound_on_stream(layout, raw, device, stream.raw())?;
                    // Profiling only: the attention segments read the FlashMLA mark.
                    attention.mark_flash()
                }, ForwardPart::All)
            };
            self.drain();
            launched?;
            self.verify(|buffer, offset, bytes| Ok(buffer.read(offset, bytes)?))?;
        }
        unsafe { self.capture_graph(owner, readback, (bindings, groups)) }
    }

    /// The attention decode layouts and schedule groups of every layer.
    #[allow(clippy::type_complexity)]
    unsafe fn decode_bindings(&mut self) -> Result<(
        Vec<(crate::pro_flashmla_v4::DecodeLayout, crate::real::pro_flashmla_v4_bridge::RawBuffers)>,
        Vec<u32>,
    )> {
        let mut bindings = Vec::with_capacity(LANES * self.layers.len());
        let take = if skip_draft_attention() { 1 } else { LANES };
        let mut groups = Vec::with_capacity(bindings.capacity());
        for (layer, cache) in self.layers.iter_mut().zip(&*self.cache) {
            for (lane, attention) in layer.attention.iter_mut().take(take).enumerate() {
                bindings.push(unsafe { attention.decode_binding(self.packed, cache)? });
                groups.push(crate::real::pro_flashmla_v4_bridge::schedule_group(attention.compression(), lane));
            }
        }
        if let Some(nextn) = self.nextn.as_mut() {
            if take < nextn.layer.attention.len() {
                return Err("Pro NextN verify graph needs both attention lanes".into());
            }
            for (lane, attention) in nextn.layer.attention.iter_mut().enumerate() {
                bindings.push(unsafe { attention.decode_binding(self.packed, nextn.cache)? });
                groups.push(crate::real::pro_flashmla_v4_bridge::schedule_group(attention.compression(), lane));
            }
        }
        Ok((bindings, groups))
    }

    /// Capture the forward with these decode layouts.
    #[allow(clippy::type_complexity)]
    unsafe fn capture_graph(
        &mut self, owner: &ProOperatorOwner, readback: B32Readback,
        (bindings, groups): (
            Vec<(crate::pro_flashmla_v4::DecodeLayout, crate::real::pro_flashmla_v4_bridge::RawBuffers)>,
            Vec<u32>,
        ),
    ) -> Result<(B32Executable, Option<ResidentFlashMlaV4Graph>)> {
        let (context, packed, stream) = (self.context, self.packed, self.stream);
        let device = self.rank.rank() as i32;
        let leaf = packed.flash_for(self.geometry)?;
        // P2.1c: with the sampling stage, the forward is captured as two graphs (the
        // main part up to the head's argmax, then the accept chain and the NextN
        // draft), so a sampled step draws between their replays; every object is
        // captured once. Without it, one graph as before.
        let split = self.graph_sampler.is_some() && self.nextn.is_some();
        let parts = if split {
            let tail_count = self.nextn.as_ref().map_or(0, |nextn| nextn.layer.attention.len());
            let (mut bindings, mut groups) = (bindings, groups);
            let at = bindings.len().checked_sub(tail_count).ok_or("Pro MTP verify graph has fewer bindings than lanes")?;
            let tail = (bindings.split_off(at), groups.split_off(at));
            vec![(ForwardPart::Main, (bindings, groups)), (ForwardPart::Tail, tail)]
        } else {
            vec![(ForwardPart::All, (bindings, groups))]
        };
        let mut graphs = Vec::with_capacity(parts.len());
        for (part, (bindings, groups)) in parts {
            self.barrier()?;
            graphs.push(unsafe {
                leaf.capture_block_with_decode(device, stream.raw(), bindings, groups, |capture| {
                    self.forward(owner, |binding, leading, attention, cache, compression| {
                        attention.enqueue_capture_lanes(context, packed, cache, compression, capture, binding, leading)?;
                        attention.mark_flash()
                    }, part)
                })
            }?);
        }
        let mut graphs = graphs.into_iter();
        let graph = graphs.next().ok_or("Pro MTP verify capture produced no graph")?;
        Ok((B32Executable { graph, readback, overlap: None }, graphs.next()))
    }
}

/// A captured MTP verify graph and every owner it borrows.
pub(in crate::real::pro_model) struct B32VerifyBucket {
    executable: B32Executable,
    /// Sampled drafts: the tail graph of a split capture (accept chain and NextN
    /// draft), replayed right after `executable`; a sampled step draws in between.
    tail_graph: Option<ResidentFlashMlaV4Graph>,
    /// R2 E-7f: the SGLang quant module the executable captured; drops after it.
    _sgl_quant: Option<crate::real::pro_d4a::SglFp8Quant>,
    _mhc_plans: Vec<B32PostPrePlan>,
    /// R2 D-4a-3: the rank's verify64 mHC plan the boundaries share.
    _mhc64: Option<Rc<Verify64Mhc>>,
    _mhc_norms: Vec<DeviceBuf>,
    /// Per lane, or (R2 E-21) one 64-row terminal.
    _terminal: Vec<B32TerminalDevicePlan>,
    /// Per attention instance (two 32-row lanes or one 64-row), per layer.
    attention: Vec<Vec<B32AttentionCapture>>,
    /// R2 D-3d: declared before the streams, which its plans close on.
    nextn: Option<NextnBucket>,
    storage: VerifyBuffers,
    input: [B32Input; LANES],
    /// The 64-row layer-0 residual; each lane input embeds into one half.
    _embedding: DeviceBuf,
    compression: [ProB32CompressMetadata; LANES],
    output: Vec<ProB32AttentionOutput>,
    sampler: [B32TailSampler; LANES],
    /// R2 E-21: the 64-row sampler whose halves `sampler` views.
    _head_sampler: Vec<B32TailSampler>,
    /// The head passes' argmax pairs, `[lane 0 | lane 1 | ..]` rows.
    _head_pairs: Option<DeviceBuf>,
    _score: ProB32ScoreModule,
    streams: AttentionStreams,
    origin: Rc<SideStream>,
    pub(in crate::real::pro_model) captured: StepId,
    marks: Option<Vec<ig_kernels::XTimeEvent>>,
    profile: VerifyProfile,
    device_state: Option<VerifyDeviceState>,
    /// R2 D-5 O-2: the in-graph core metadata and, in shadow mode, its
    /// comparison counters.
    core_meta: Option<(VerifyCoreMetadata, Option<CoreMetaChecks>)>,
    /// Profiling only (`IG_PRO_B32_PROFILE=attention`): per-segment sums of
    /// [C4, C128] attention instances, their counts, and the replays.
    attention_profile: ([[f64; super::super::b32_attention_graph::SEGMENTS]; 2], [usize; 2], u64),
    /// P2.1c: the sampling stage and the buffers it reads (the head's gathered
    /// logits) and merges into (the head pass's pairs); declared after the graphs.
    graph_sampler: Option<VerifyGraphSampler>,
    draw: Option<(DeviceBuf, DeviceBuf, usize)>,
    /// The staged step replays the sampling variant.
    sampling_step: bool,
    /// The instance this graph binds (short: the official one; long: long residents).
    geometry: AttentionGeometry,
}

/// The residual, branch and FFN allocations of a captured verify storage.
struct VerifyBuffers {
    _residual: Vec<ProBf16Activation>,
    _residual_lanes: Vec<[ProBf16Activation; LANES]>,
    _attention_branch: Vec<DeviceBuf>,
    _attention_branch_lanes: Vec<[DeviceBuf; LANES]>,
    ffn: Vec<ProMhcB32TailWorkspace>,
    _mhc_halves: Vec<VerifyMhcHalves>,
    _route_halves: Vec<VerifyRouteHalves>,
    _ffn_branch: Vec<DeviceBuf>,
    _ffn_branch_lanes: Vec<[DeviceBuf; LANES]>,
    _ffn_branch_rows: Vec<DeviceBuf>,
}

impl<'model> B32VerifyLayerStorage<'model> {
    /// Split into the attention instances and the remaining allocations.
    fn into_capture(self) -> (Vec<Vec<B32AttentionCapture>>, VerifyBuffers) {
        let Self {
            attention, residual, residual_lanes, attention_branch, attention_branch_lanes, ffn, mhc_halves,
            route_halves, ffn_branch, ffn_branch_lanes, ffn_branch_rows,
        } = self;
        let attention = attention.into_iter()
            .map(|lane| lane.into_iter().map(B32Attention::into_capture).collect())
            .collect();
        (attention, VerifyBuffers {
            _residual: residual,
            _residual_lanes: residual_lanes,
            _attention_branch: attention_branch,
            _attention_branch_lanes: attention_branch_lanes,
            ffn,
            _mhc_halves: mhc_halves,
            _route_halves: route_halves,
            _ffn_branch: ffn_branch,
            _ffn_branch_lanes: ffn_branch_lanes,
            _ffn_branch_rows: ffn_branch_rows,
        })
    }
}

/// R2 D-3d: the NextN draft's captured owners.
struct NextnBucket {
    /// Per attention instance (two 32-row lanes or one 64-row).
    attention: Vec<B32AttentionCapture>,
    storage: VerifyBuffers,
    _mhc_norms: Vec<DeviceBuf>,
    glue: NextnGlue,
    _terminal: B32TerminalDevicePlan,
    sampler: B32TailSampler,
}

/// One verify replay's device results.
pub(in crate::real::pro_model) struct VerifyReplay {
    pub(in crate::real::pro_model) lanes: [[Option<i32>; 32]; LANES],
    /// R2 D-3d: the in-graph accept and NextN drafts, when captured.
    pub(in crate::real::pro_model) nextn: Option<NextnReplay>,
    /// R2 D-5 O-1: the device step state, when captured.
    pub(in crate::real::pro_model) device_state: Option<DeviceStateReplay>,
}

impl B32VerifyBucket {
    pub(in crate::real::pro_model) fn geometry(&self) -> AttentionGeometry {
        self.geometry
    }

    pub(in crate::real::pro_model) fn has_nextn(&self) -> bool {
        self.nextn.is_some()
    }

    /// The last replay's pre-head residual, `[bonus lane | draft lane]`.
    pub(in crate::real::pro_model) fn final_residual(&self) -> Result<&ProBf16Activation> {
        Ok(self.storage.ffn.last().ok_or("Pro MTP verify graph has no layers")?.final_output())
    }

    pub(in crate::real::pro_model) fn streams_drain(&self) {
        self.streams.drain(&self.origin);
    }

    /// Copy the drained replay's completed C4 windows into each slot's F32
    /// journal; `rows` are (lane, lane row, journal row).
    pub(in crate::real::pro_model) fn append_c4_journal(
        &self, journal: &mut [Option<DeviceBuf>], rows: &[(usize, usize, usize)],
    ) -> Result<()> {
        const ROW_BYTES: usize = 128 * size_of::<f32>();
        if journal.len() != self.attention[0].len() || rows.iter().any(|&(lane, _, _)| lane >= LANES) {
            return Err("Pro MTP verify index journal layer or lane differs".into());
        }
        // The single-pass attention keeps each lane's pooled rows in its half.
        let pooled = |lane: usize, index: usize| match self.attention.as_slice() {
            [single] => single[index].pooled_c4_index_half(lane),
            lanes => lanes[lane][index].pooled_c4_index(),
        };
        let queued = (|| -> Result<()> {
            for (index, history) in journal.iter_mut().enumerate() {
                for &(lane, row, target) in rows {
                    match (pooled(lane, index), history.as_mut()) {
                        (Some(pooled), Some(history)) => {
                            ig_kernels::copy_d2d_async(history, target * ROW_BYTES, pooled, row * ROW_BYTES, ROW_BYTES)?;
                        }
                        (None, None) => {}
                        _ => return Err("Pro MTP verify index journal layer differs".into()),
                    }
                }
            }
            Ok(())
        })();
        let drained = ig_kernels::sync_per_thread();
        queued?;
        drained?;
        Ok(())
    }

    /// R2 D-4a-4: [`Self::append_c4_journal`] as one segmented copy queued
    /// on origin after the drained replay and before the next one, without a
    /// host drain (the per-row copies cost about 1.9 ms of host time a step).
    ///
    /// # Safety
    /// `table` is a mapped pinned descriptor table no queued launch still
    /// reads; the caller drains origin before any host-ordered reader of
    /// `journal` and keeps `journal` alive until origin drains.
    pub(in crate::real::pro_model) unsafe fn append_c4_journal_queued(
        &self, journal: &mut [Option<DeviceBuf>], rows: &[(usize, usize, usize)], table: &mut DeviceBuf,
    ) -> Result<()> {
        const ROW_BYTES: usize = 128 * size_of::<f32>();
        if journal.len() != self.attention[0].len() || rows.iter().any(|&(lane, _, _)| lane >= LANES) {
            return Err("Pro MTP verify index journal layer or lane differs".into());
        }
        let pooled = |lane: usize, index: usize| match self.attention.as_slice() {
            [single] => single[index].pooled_c4_index_half(lane),
            lanes => lanes[lane][index].pooled_c4_index(),
        };
        let mut segments = Vec::with_capacity(journal.len() * rows.len());
        for (index, history) in journal.iter_mut().enumerate() {
            for &(lane, row, target) in rows {
                match (pooled(lane, index), history.as_mut()) {
                    (Some(pooled), Some(history)) => {
                        if (row + 1) * ROW_BYTES > pooled.bytes() || (target + 1) * ROW_BYTES > history.bytes() {
                            return Err("Pro MTP verify queued index journal row is out of range".into());
                        }
                        segments.push(ig_kernels::CopySeg {
                            src: unsafe { pooled.ptr().cast::<u8>().add(row * ROW_BYTES) },
                            dst: unsafe { history.ptr_mut().cast::<u8>().add(target * ROW_BYTES) },
                            bytes: ROW_BYTES,
                        });
                    }
                    (None, None) => {}
                    _ => return Err("Pro MTP verify index journal layer differs".into()),
                }
            }
        }
        if !segments.is_empty() {
            table.write(0, ig_kernels::as_bytes(&segments))?;
            unsafe { ig_kernels::copy_segments_pinned_on(table, segments.len(), &self.origin)? };
        }
        Ok(())
    }

    /// Device sampling: the last replay's normalized TP head input of the bonus
    /// lane, `[lane 0 | lane 1]` rows with the single-pass head (lane 0 alone
    /// otherwise). The NextN draft has its own terminal, so it survives the replay.
    pub(in crate::real::pro_model) fn bonus_head_input(&self) -> Result<&ProBf16Activation> {
        Ok(self._terminal.first().ok_or("Pro MTP verify graph has no terminal")?.normalized())
    }

    pub(in crate::real::pro_model) fn origin(&self) -> &SideStream {
        &self.origin
    }

    /// P2.1c: the last replay was the sampling variant.
    pub(in crate::real::pro_model) fn sampling_step(&self) -> bool {
        self.sampling_step
    }

    /// After a drained sampling replay: the head pass's FP32 logits of this
    /// rank's rows (`VerifyGraphSampler::head_logits`).
    pub(in crate::real::pro_model) fn graph_head_logits(&self) -> Result<&DeviceBuf> {
        if !self.sampling_step {
            return Err("Pro verify graph head logits exist only after a sampling replay".into());
        }
        self.graph_sampler.as_ref().ok_or("Pro verify graph sampling variant lacks its sampler")?.head_logits()
    }

    /// P2.1c: after the drained sampling replay, check its draws and give
    /// `wanted` (local row, committed token, top count) their logprobs.
    pub(in crate::real::pro_model) fn graph_logprobs(&mut self, wanted: &[(usize, i32, u8)]) -> Result<Vec<crate::pro_schedule::TokenLogprob>> {
        let sampler = self.graph_sampler.as_mut().ok_or("Pro verify graph sampling variant lacks its sampler")?;
        sampler.after_replay(wanted, &self.origin)
    }

    /// P2.1d after the drained sampling replay: the committed tokens of the
    /// penalized spans join their slots' penalty state.
    pub(in crate::real::pro_model) fn graph_commit_penalties(&mut self, commits: &[(i32, i32, f32, f32, f32)]) -> Result<()> {
        let sampler = self.graph_sampler.as_mut().ok_or("Pro verify graph sampling variant lacks its sampler")?;
        sampler.commit_penalties(commits, &self.origin)
    }

    /// Drain origin so queued journal copies are visible to host-ordered readers.
    pub(in crate::real::pro_model) fn drain_origin(&self) -> Result<()> {
        self.origin.synchronize()?;
        Ok(())
    }

    pub(in crate::real::pro_model) fn destroy(self, cache: &mut [ProPackedAttentionLayer]) -> Result<()> {
        self.streams.drain(&self.origin);
        drop(self.executable);
        for lane in &self.attention {
            if lane.len() != cache.len() {
                return Err("Pro MTP verify graph release cache length differs".into());
            }
            for (attention, layer) in lane.iter().zip(&mut *cache) {
                unsafe { attention.release_index(layer, &self.origin, &self.streams)? };
            }
        }
        Ok(())
    }
}

impl ProModel {
    /// R2 D-3b: capture the 32-row-lane MTP verify graph on empty startup
    /// lanes (W4A8 only; the shared experts run inside MegaMoE).
    ///
    /// `geometry`: the long graph (long residents, to 1,048,576 positions) binds the long
    /// instances: the long FlashMLA bridge, the long leaf metadata adopted from the core
    /// metadata built for 1M request rows over the whole arena, the long C4 graph scores, the
    /// compressors writing the whole arena and the long rotary tables. It needs the in-graph
    /// core metadata (`IG_PRO_VERIFY_CORE_META=1`, single pass).
    pub(super) fn capture_verify_bucket(
        &mut self, pages: &PagedKv, step: StepId, assets: &B32GraphAssets<'_>, geometry: AttentionGeometry,
    ) -> Result<B32VerifyBucket> {
        self.owner.check()?;
        let long = geometry == AttentionGeometry::Long;
        if long && (core_meta_mode()? != Some(CoreMetaMode::Switch) || !single_pass()) {
            return Err("Pro long verify graph needs IG_PRO_VERIFY_CORE_META=1 and the single-pass attention".into());
        }
        if long && !self.packed_backend.as_ref().is_some_and(|backend| backend.runtime.long_geometry_loaded()) {
            return Err("Pro long verify graph needs the loaded long instance".into());
        }
        let core_geometry = if long { CoreGeometry::LONG } else { CoreGeometry::SHORT };
        const ROWS: usize = LANE_ROWS;
        let backend = self.packed_backend.as_mut()
            .filter(|backend| backend.graph_raw_tracking && !backend.graph_raw_state)
            .ok_or("Pro MTP verify capture needs the prefilled compressor rings")?;
        super::bind_compress_prefill(&mut backend.layers, assets)?;
        let query = backend.full_prefill.as_ref()
            .ok_or("Pro MTP verify graph needs the official prefill rotary owner")?
            .query_for_b32();
        let experts = self.packed_experts.as_mut().ok_or("Pro MTP verify graph needs MegaMoE")?;
        if experts.mode() != ProMegaMoeMode::W4A8 {
            return Err("Pro MTP verify graph supports W4A8 MegaMoE only".into());
        }
        let head = self.tp_head.as_mut().ok_or("Pro MTP verify graph needs the TP8 head")?;
        ig_kernels::pro_native_ops::pro_head_warm((ROWS * DP_OWNERS) as u32)?;
        let origin = Rc::new(SideStream::new()?);
        // R2 E-10: the BF16 projections run once over both lanes.
        let projection_rows = if crate::real::pro_compressor::projection_single_pass() { LANES * ROWS } else { ROWS };
        let streams = AttentionStreams::allocate(
            &self.owner, assets.compressor_projection, assets.compressor_reduce, ROWS, projection_rows,
        )?;
        let score = ProB32ScoreModule::load_rows(self.owner.device, 0, assets.score_bridge, assets.score_cubin, ROWS)?;
        let route_lane = crate::real::pro_block_ffn::router_lanes_parallel()
            .then(crate::real::pro_block_ffn::RouteLane::new).transpose()?;
        let projection = assets.projection.verify()?;
        // Each lane input embeds into one half of the 64-row layer-0 residual.
        let embedding_rows = allocate(&self.owner, LANES * ROWS * HIDDEN * 8)?;
        let mut input: [B32Input; LANES] = lane_array(|lane| {
            B32Input::new_rows_into(&self.owner, ROWS, Some(lane_view(&embedding_rows, lane)))
        })?;
        let mut compression: [ProB32CompressMetadata; LANES] =
            lane_array(|_| ProB32CompressMetadata::allocate(&self.owner))?;
        let mut output = if single_pass() {
            vec![ProB32AttentionOutput::allocate_rows(&self.owner, &origin, LANES * ROWS)?]
        } else {
            (0..LANES).map(|_| ProB32AttentionOutput::allocate_rows(&self.owner, &origin, ROWS)).collect::<Result<_>>()?
        };
        let terminal = |owner, rows| B32Terminal::load(
            owner, &self.head_hc, &self.head_norm, self.rank, &origin, rows,
            assets.terminal_bridge, assets.terminal_mhc, assets.terminal_rms,
        );
        // R2 E-21: one 64-row terminal and sampler; the lane samplers view its halves.
        let single_head = super::super::tp_head::verify_head_single_pass();
        let mut terminal = if single_head {
            vec![terminal(&self.owner, LANES * ROWS)?]
        } else {
            (0..LANES).map(|_| terminal(&self.owner, ROWS)).collect::<Result<_>>()?
        };
        let pass_rows = super::super::tp_head::VERIFY_HEAD_ROWS;
        let head_pairs = single_head.then(|| allocate(&self.owner, LANES * ROWS * 8)).transpose()?;
        let mut head_sampler: Vec<B32TailSampler> = match head_pairs.as_ref() {
            Some(pairs) => (0..LANES * ROWS / pass_rows)
                .map(|pass| B32TailSampler::part_of(&self.owner, pairs, pass_rows, pass))
                .collect::<Result<_>>()?,
            None => Vec::new(),
        };
        let mut sampler: [B32TailSampler; LANES] = match head_pairs.as_ref() {
            Some(pairs) => lane_array(|lane| B32TailSampler::part_of(&self.owner, pairs, ROWS, lane))?,
            None => lane_array(|_| B32TailSampler::new(&self.owner, ROWS))?,
        };
        // R2 D-3d: the NextN draft in the same graph.
        let nextn = self.nextn.as_ref()
            .filter(|_| super::super::nextn::mtp_enabled() && nextn_graph_enabled());
        let mut nextn_glue = nextn.map(|_| NextnGlue::allocate(&self.owner)).transpose()?;
        // P2.1c: the sampling variant's buffers (about 66 MB for 64 rows).
        let mut graph_sampler = (sampled_drafts_enabled() && single_head && LANES * ROWS == GRAPH_ROWS)
            .then(|| VerifyGraphSampler::new(&self.owner)).transpose()?;
        let mut nextn_terminal = nextn.map(|nextn| B32Terminal::load(
            &self.owner, &nextn.head_hc, &nextn.head_norm, self.rank, &origin, ROWS,
            assets.terminal_bridge, assets.terminal_mhc, assets.terminal_rms,
        )).transpose()?;
        let mut nextn_sampler = nextn.map(|_| B32TailSampler::new(&self.owner, ROWS)).transpose()?;
        let barrier_send = zero(&self.owner, 4)?;
        let mut barrier_receive = allocate(&self.owner, DP_OWNERS * 4)?;
        let marks = profile_marks().then(|| {
            (0..mark_count(self.blocks.len())).map(|_| ig_kernels::XTimeEvent::new()).collect::<std::result::Result<Vec<_>, _>>()
        }).transpose()?;
        // Views carry the inputs' stable addresses through setup without
        // borrowing the input owners throughout the capture callback.
        let embedding = ProBf16Activation {
            data: DeviceBuf::from_dev_ptr(embedding_rows.ptr().cast_mut(), embedding_rows.bytes()),
            rows: LANES * ROWS, cols: HIDDEN * 4, owner: self.owner.child(),
        };
        // R2 D-5 O-2 / O-4: the core outputs the C4 scores bind exist first.
        let core_mode = core_meta_mode()?;
        if LANES != 2 && (core_mode.is_some() || device_state_enabled()) {
            // SGLang's verify core metadata and accept chain are bound for two-row spans (R3 9.38 W2).
            return Err("IG_PRO_VERIFY_CORE_META / IG_PRO_VERIFY_DEVICE_STATE need the two-lane verify graph".into());
        }
        if LANES != 2 && !(single_pass() && mhc64() && single_head) {
            return Err("The four-lane verify graph needs IG_PRO_VERIFY_SINGLE_PASS, _MHC64 and _HEAD_SINGLE_PASS".into());
        }
        let core_shared = core_mode.map(|_| CoreShared::allocate_for(&self.owner, core_geometry)).transpose()?;
        let shared_c4 = core_shared.as_ref().filter(|_| core_mode == Some(CoreMetaMode::Switch)).map(CoreShared::c4);
        let mut bindings = unsafe {
            B32VerifyLayerStorage::bind(
                &self.owner, &self.blocks, &backend.runtime, &mut backend.layers, pages,
                &self.source.config.compress_ratios, query, &projection, &streams, &origin,
                &embedding, experts, shared_c4, geometry,
            )
        }?;
        // The verify64 bridge resolves libtvm_ffi against the copy the bound
        // B32 bridges loaded, so it opens after them.
        let mhc64 = if mhc64() {
            let opened = crate::real::pro_d4a::D4aManifest::from_env().and_then(|manifest| {
                let manifest = manifest.ok_or("IG_PRO_VERIFY_MHC64 needs IG_PRO_D4A_MANIFEST")?;
                Verify64Mhc::open(&self.owner, &manifest, assets.mhc.tvm_runtime, &origin)
            });
            match opened {
                Ok(mhc) => Some(mhc),
                Err(error) => {
                    unsafe { bindings.release_indexes(&mut backend.layers)? };
                    return Err(error);
                }
            }
        } else {
            None
        };
        // R2 D-5 O-1: SGLang's accept chain, after the bridges loaded tvm_ffi.
        let mut device_state = if device_state_enabled() {
            match VerifyDeviceState::allocate(&self.owner, assets.projection.tvm_ffi.path) {
                Ok(state) => Some(state),
                Err(error) => {
                    unsafe { bindings.release_indexes(&mut backend.layers)? };
                    return Err(error);
                }
            }
        } else {
            None
        };
        // R2 E-7f: SGLang's GEMM-input FP8 quant for the 64-row graph quants.
        let sgl_quant = if crate::real::pro_d4a::sgl_fp8_quant_enabled() {
            match crate::real::pro_d4a::SglFp8Quant::open(self.owner.device, assets.projection.tvm_ffi.path) {
                Ok(quant) => Some(quant),
                Err(error) => {
                    unsafe { bindings.release_indexes(&mut backend.layers)? };
                    return Err(error);
                }
            }
        } else {
            None
        };
        // R2 D-5 O-2: the in-graph core metadata needs the 64-row attention.
        let mut core_meta = if let (Some(mode), Some(shared)) = (core_mode, core_shared) {
            let allocated = if core_meta::slot_state_shadow() && (!device_state_enabled() || nextn.is_none()) {
                Err("IG_PRO_VERIFY_SLOT_STATE needs IG_PRO_VERIFY_DEVICE_STATE=1 and the NextN graph".into())
            } else if single_pass() && long {
                // The long core metadata covers the whole arena: long requests' pages and the padding
                // request's page past them.
                let arena = pages.arena_layout(crate::pro_paged_kv::CachePool::C4).pages as usize;
                VerifyCoreMetadata::allocate_for(&self.owner, pages, assets.projection.tvm_ffi.path, shared,
                    core_geometry, arena)
            } else if single_pass() {
                VerifyCoreMetadata::allocate(&self.owner, pages, assets.projection.tvm_ffi.path, shared)
            } else {
                Err("IG_PRO_VERIFY_CORE_META needs IG_PRO_VERIFY_SINGLE_PASS=1".into())
            };
            match allocated {
                Ok(core) => Some((core, mode)),
                Err(error) => {
                    unsafe { bindings.release_indexes(&mut backend.layers)? };
                    return Err(error);
                }
            }
        } else {
            None
        };
        let nextn_inputs = nextn_glue.as_ref().map(NextnGlue::input_rows);
        let nextn_bind = match (nextn, nextn_inputs.as_ref()) {
            (Some(nextn), Some(inputs)) => {
                let layer = backend.nextn_layer.as_mut().ok_or("Pro NextN verify graph lacks its packed layer")?;
                let bound = unsafe {
                    B32VerifyLayerStorage::bind_nextn(
                        &self.owner, &nextn.block, &backend.runtime, layer, pages, query, &projection, &streams,
                        &origin, inputs, experts, geometry,
                    )
                };
                match bound {
                    Ok(bound) => Some(bound),
                    Err(error) => {
                        unsafe { bindings.release_indexes(&mut backend.layers)? };
                        return Err(error);
                    }
                }
            }
            _ => None,
        };
        let mut nextn_storage = nextn_bind;
        let blocks = &self.blocks;
        let (context, embedding_table, transport, rank, owner) =
            (&self.context, &self.embedding, &mut self.transport, self.rank, &self.owner);
        let (runtime, cache_layers, nextn_layer) = (&backend.runtime, &mut backend.layers, &mut backend.nextn_layer);
        let nextn_pair = match (nextn_storage.as_mut(), nextn, nextn_inputs.as_ref()) {
            (Some(storage), Some(model), Some(inputs)) => Some((storage, inputs, &model.block)),
            _ => None,
        };
        let result = unsafe {
            bindings.with_bindings(&embedding, blocks, &origin, assets.mhc, mhc64.as_ref(), nextn_pair,
                |layers, nextn_layer_graph| {
                let nextn_ops = match (nextn_layer_graph, nextn) {
                    (Some(layer_graph), Some(model)) => Some(NextnOps {
                        nextn: model,
                        layer: layer_graph,
                        cache: nextn_layer.as_mut().ok_or("Pro NextN verify graph lacks its packed layer")?,
                        glue: nextn_glue.as_mut().ok_or("Pro NextN verify graph lacks its glue")?,
                        terminal: nextn_terminal.as_mut().ok_or("Pro NextN verify graph lacks its terminal")?,
                        sampler: nextn_sampler.as_mut().ok_or("Pro NextN verify graph lacks its sampler")?,
                    }),
                    _ => None,
                };
                let mut ops = B32VerifyGraphOps {
                    blocks,
                    packed: runtime,
                    context,
                    embedding: embedding_table,
                    stream: &origin,
                    score: &score,
                    route_lane: route_lane.as_ref(),
                    layers,
                    cache: cache_layers,
                    input: input.each_mut(),
                    compression: compression.each_mut(),
                    attention_output: output.iter_mut().collect(),
                    experts,
                    terminal: terminal.iter_mut().collect(),
                    sampler: sampler.each_mut(),
                    head_sampler: head_sampler.iter_mut().collect(),
                    head,
                    transport,
                    rank,
                    barrier_send: &barrier_send,
                    barrier_receive: &mut barrier_receive,
                    marks: marks.as_deref(),
                    nextn: nextn_ops,
                    device_state: device_state.as_mut(),
                    core_meta: core_meta.as_mut().map(|(core, mode)| (core, *mode)),
                    graph_sampler: graph_sampler.as_mut(),
                    geometry,
                };
                let _quant = sgl_quant.as_ref().map(crate::real::pro_d4a::SglQuantScope::enter);
                let (executable, tail_graph) = ops.capture_startup(pages, step, owner)?;
                // P2.1c: what the sampling stage reads and merges into between the replays.
                let draw = match (tail_graph.is_some(), ops.head_sampler.as_slice()) {
                    (true, [sampler]) => Some((
                        DeviceBuf::from_dev_ptr(ops.head.witness_gathered_logits().ptr_at(0).cast_mut(),
                                                ops.head.witness_gathered_logits().bytes()),
                        DeviceBuf::from_dev_ptr(sampler.pairs().ptr_at(0).cast_mut(), sampler.pairs().bytes()),
                        ops.rank.rank() * GRAPH_ROWS,
                    )),
                    (true, _) => return Err("Pro verify graph sampling needs one 64-row head pass".into()),
                    (false, _) => None,
                };
                let nextn_plans = ops.nextn.into_iter().flat_map(|nextn| {
                    nextn.layer.attention_to_ffn.into_iter().map(ProMhcPostPreB32::into_device_plan)
                });
                let plans = ops.layers.into_iter().flat_map(|layer| {
                    let next = layer.ffn_to_attention.into_iter().flatten();
                    layer.attention_to_ffn.into_iter().chain(next).map(ProMhcPostPreB32::into_device_plan)
                }).chain(nextn_plans).collect();
                Ok(((executable, tail_graph, draw), plans))
            })
        };
        let ((executable, tail_graph, draw), mhc_plans, mhc_norms) = match result {
            Ok(value) => value,
            Err(error) => {
                unsafe { bindings.release_indexes(&mut backend.layers)? };
                return Err(error);
            }
        };
        let (attention, storage) = bindings.into_capture();
        let nextn = match (nextn_storage, nextn_glue, nextn_terminal, nextn_sampler) {
            (Some(bound), Some(glue), Some(terminal), Some(sampler)) => {
                let (attention, storage) = bound.into_capture();
                let attention = attention.into_iter()
                    .map(|lane| lane.into_iter().next().ok_or("Pro NextN verify lane attention is absent"))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                Some(NextnBucket {
                    attention,
                    storage,
                    _mhc_norms: Vec::new(),
                    glue,
                    _terminal: terminal.into_device_plan(),
                    sampler,
                })
            }
            _ => None,
        };
        Ok(B32VerifyBucket {
            executable,
            tail_graph,
            graph_sampler,
            draw,
            sampling_step: false,
            _sgl_quant: sgl_quant,
            _mhc_plans: mhc_plans,
            _mhc64: mhc64,
            _mhc_norms: mhc_norms,
            _terminal: terminal.into_iter().map(B32Terminal::into_device_plan).collect(),
            attention,
            storage,
            input,
            _embedding: embedding_rows,
            compression,
            output,
            sampler,
            _head_sampler: head_sampler,
            _head_pairs: head_pairs,
            _score: score,
            streams,
            origin,
            captured: step,
            marks,
            profile: VerifyProfile::default(),
            attention_profile: Default::default(),
            device_state,
            core_meta: core_meta.map(|(core, mode)| (core, (mode == CoreMetaMode::Shadow).then(CoreMetaChecks::default))),
            nextn,
            geometry,
        })
    }
}

impl B32VerifyBucket {
    /// Stage one verify step: lane 0 reads paged-KV row view 0 (every
    /// span's bonus row), lane 1 view 1 (every verify span's draft row) or
    /// stages no rows. A plan without two-row spans has no views; lane 0
    /// then reads the plan's own one-row spans.
    ///
    /// # Safety
    /// The previous replay has drained; all eight peers stage the same step.
    pub(in crate::real::pro_model) unsafe fn stage(
        &mut self,
        packed: &ProPackedAttentionRank,
        cache: &mut [ProPackedAttentionLayer],
        mut nextn_cache: Option<&mut ProPackedAttentionLayer>,
        pages: &PagedKv,
        plan: &RankLocalStepPlan,
        owner: usize,
        penalty: Option<&mut PenaltyState>,
    ) -> Result<super::super::verify::VerifyRows> {
        let batch = &plan.ranks[owner];
        let phase = plan.rank_modes[owner];
        if !matches!(phase, None | Some(Phase::Decode)) || cache.len() != self.attention[0].len()
            || self.nextn.is_some() != nextn_cache.is_some()
        {
            return Err("Pro MTP verify graph stages decode or idle owners over every layer".into());
        }
        let rows = super::super::verify::VerifyRows::new(batch, Some(Phase::Decode))?;
        if let Some((core, _)) = self.core_meta.as_mut() {
            // O-5a: a uniform verify step has a draft row for every span.
            core.begin_step(plan.id, rows.verify && rows.passes[1].len() == rows.passes[0].len());
        }
        let mut clock = StageClock::start();
        // The single-pass attention stages lane `lane` into its half `lane`.
        let single = self.attention.len() == 1;
        for lane in 0..LANES {
            let (instance, half) = if single { (0, Some(lane)) } else { (lane, None) };
            if rows.passes[lane].len() > LANE_ROWS {
                return Err("Pro MTP verify lane exceeds its 32 graph rows".into());
            }
            let tokens: Vec<i32> = rows.order[lane].iter().map(|&row| batch.tokens[row]).collect();
            let staged = (|| -> Result<()> {
                unsafe { self.input[lane].stage(&tokens, &self.origin)? };
                clock.lap(0);
                let view = if rows.verify { Some(lane) } else { None };
                let nextn = match (self.nextn.as_mut(), nextn_cache.as_deref_mut()) {
                    (Some(nextn), Some(layer)) => Some((&mut nextn.attention[instance], layer)),
                    _ => None,
                };
                // A draft lane without rows this step (lane 1: no verify span at all).
                if lane >= 1 && rows.passes[lane].is_empty() {
                    if let Some((core, _)) = self.core_meta.as_mut() {
                        core.collect(None, lane, &[])?;
                    }
                    unsafe { self.compression[lane].stage_empty(pages, &self.origin)? };
                    let mut memo = super::super::b32_attention_graph::StageMemo::default();
                    let mut idle = |attention: &mut B32AttentionCapture, layer: &mut ProPackedAttentionLayer| unsafe {
                        match half {
                            Some(half) => attention.stage_idle_half(packed, layer, pages, plan.id, &self.origin,
                                &mut memo, half),
                            None => attention.stage_idle(packed, layer, pages, plan.id, &self.origin),
                        }
                    };
                    for (attention, layer) in self.attention[instance].iter_mut().zip(&mut *cache) {
                        idle(attention, layer)?;
                    }
                    if let Some((attention, layer)) = nextn {
                        idle(attention, layer)?;
                    }
                    unsafe { memo.submit(&self.origin)? };
                    return Ok(());
                }
                pages.select_verify_subpass(plan.id, view)?;
                let lane_staged = (|| -> Result<()> {
                    if let Some((core, _)) = self.core_meta.as_mut() {
                        core.collect(Some((pages, plan.id)), lane, &tokens)?;
                    }
                    unsafe { self.compression[lane].stage(pages, plan.id, &self.origin)? };
                    clock.lap(1);
                    // R2 D-3e: the lane's page-derived inputs are gathered once.
                    let mut memo = super::super::b32_attention_graph::StageMemo::default();
                    let reservation = (plan.id, phase, rows.passes[lane].as_slice());
                    let stage = |attention: &mut B32AttentionCapture, layer: &mut ProPackedAttentionLayer,
                                     memo: &mut super::super::b32_attention_graph::StageMemo| unsafe {
                        match half {
                            Some(half) => attention.stage_reserved_memo_half(packed, layer, pages, reservation,
                                &self.origin, memo, half),
                            None => attention.stage_reserved_memo(packed, layer, pages, reservation, &self.origin, memo),
                        }
                    };
                    for (attention, layer) in self.attention[instance].iter_mut().zip(&mut *cache) {
                        stage(attention, layer, &mut memo)?;
                        clock.lap(if attention.has_c4() { 3 } else { 2 });
                    }
                    // R2 D-3d: the NextN layer attends the same rows.
                    if let Some((attention, layer)) = nextn {
                        stage(attention, layer, &mut memo)?;
                    }
                    unsafe { memo.submit(&self.origin)? };
                    clock.lap(4);
                    Ok(())
                })();
                pages.select_verify_subpass(plan.id, None)?;
                lane_staged
            })();
            if let Err(error) = staged {
                self.streams.drain(&self.origin);
                return Err(error);
            }
        }
        if let Some((core, _)) = self.core_meta.as_mut() {
            if let Err(error) = unsafe { core.submit(&self.origin) } {
                self.streams.drain(&self.origin);
                return Err(error);
            }
        }
        if let Some(state) = self.device_state.as_mut() {
            let starts: Vec<usize> = batch.sequences.iter().map(|span| span.positions.start).collect();
            if let Err(error) = unsafe { state.stage(&starts, &self.origin) } {
                self.streams.drain(&self.origin);
                return Err(error);
            }
        }
        if let Some(nextn) = self.nextn.as_mut() {
            let (map, counts) = lane_map(&rows);
            if let Err(error) = unsafe { nextn.glue.stage(&map, counts, &self.origin) } {
                self.streams.drain(&self.origin);
                return Err(error);
            }
        }
        // P2.1c: every rank replays the sampling variant when any rank's batch
        // has a span it draws (the plan is common); this rank stages its rows.
        self.sampling_step = self.tail_graph.is_some() && plan.ranks.iter().any(|batch| {
            batch.sampling.iter().flatten().any(graph_handles)
        });
        if self.sampling_step {
            let staged = graph_rows(batch, &rows).and_then(|graph| match self.graph_sampler.as_mut() {
                Some(sampler) => unsafe { sampler.stage(&graph, penalty, &self.origin) },
                None => Err("Pro verify graph sampling variant lacks its sampler".into()),
            });
            if let Err(error) = staged {
                self.streams.drain(&self.origin);
                return Err(error);
            }
        }
        clock.lap(5);
        clock.finish();
        Ok(rows)
    }

    /// Replay the staged step and return each lane's sampled tokens.
    ///
    /// # Safety
    /// As [`B32Graph::replay`].
    pub(in crate::real::pro_model) unsafe fn replay(&mut self) -> Result<VerifyReplay> {
        unsafe {
            self.launch()?;
            self.collect()
        }
    }

    /// R2 E-20: launch the staged step without waiting for it; `collect`
    /// then reads it back. Host work in between overlaps the replay.
    ///
    /// # Safety
    /// As [`B32Graph::replay`]; every launch is collected before the next
    /// stage, launch or drain.
    pub(in crate::real::pro_model) unsafe fn launch(&mut self) -> Result<()> {
        // R2 E-9: host wall time of the graph launch call itself (one cudaGraphLaunch of
        // ~3.3k nodes); CUPTI shows the GPU idling until the launch finishes submitting.
        let launch = std::time::Instant::now();
        unsafe { self.executable.graph.replay()? };
        if let Some(tail) = self.tail_graph.as_mut() {
            if self.sampling_step {
                // P2.1c: the target draws of the sampled rows, merged into the head
                // pass's pairs before the accept chain reads them.
                let (sampler, (logits, pairs, offset)) = match (self.graph_sampler.as_mut(), self.draw.as_mut()) {
                    (Some(sampler), Some(draw)) => (sampler, draw),
                    _ => return Err("Pro verify graph sampling stage is absent".into()),
                };
                unsafe { sampler.enqueue(logits, DP_OWNERS * GRAPH_ROWS, *offset, pairs, &self.origin)? };
            }
            unsafe { tail.replay()? };
        }
        GRAPH_LAUNCH_NS.with(|cell| cell.set(cell.get() + launch.elapsed().as_nanos() as u64));
        Ok(())
    }

    /// R2 E-20: wait for the launched step and return each lane's sampled tokens.
    ///
    /// # Safety
    /// As [`B32Graph::replay`], after `launch`.
    pub(in crate::real::pro_model) unsafe fn collect(&mut self) -> Result<VerifyReplay> {
        let copied = unsafe { self.executable.readback.copy(&self.origin)? };
        if let Some(marks) = &self.marks {
            let span = |from: usize, to: usize| marks[to].elapsed(&marks[from]);
            let layers = self.storage.ffn.len();
            let profile = &mut self.profile;
            for layer in 0..layers {
                let before = if layer == 0 { 0 } else { 3 * layer };
                profile.bonus_us += span(before, 1 + 3 * layer)?;
                profile.draft_us += span(1 + 3 * layer, 2 + 3 * layer)?;
                profile.ffn_us += span(2 + 3 * layer, 3 + 3 * layer)?;
            }
            profile.head_us[0] += span(3 * layers, 3 * layers + 1)?;
            profile.head_us[1] += span(3 * layers + 1, 3 * layers + 2)?;
            let end = if self.nextn.is_some() {
                profile.nextn_us += span(3 * layers + 2, 3 * layers + 3)?;
                3 * layers + 3
            } else {
                3 * layers + 2
            };
            profile.total_us += span(0, end)?;
            profile.replays += 1;
            if profile.replays % PROFILE_EVERY == 0 {
                let n = profile.replays as f64;
                eprintln!("PRO_VERIFY_PROFILE {}", json!({
                    "replays": profile.replays, "total_ms": profile.total_us / n / 1e3,
                    "bonus_attention_ms": profile.bonus_us / n / 1e3, "draft_attention_ms": profile.draft_us / n / 1e3,
                    "ffn_ms": profile.ffn_us / n / 1e3, "head_bonus_ms": profile.head_us[0] / n / 1e3,
                    "head_draft_ms": profile.head_us[1] / n / 1e3, "nextn_ms": profile.nextn_us / n / 1e3,
                }));
            }
        }
        summarize_attention_segments(&self.attention, &mut self.attention_profile)?;
        let pair_bytes = LANE_ROWS * 8;
        let (pairs, mut status) = copied.split_at_checked(LANES * pair_bytes)
            .ok_or("Pro MTP verify replay sample payload is truncated")?;
        let lanes: [usize; LANES] = std::array::from_fn(|lane| self.input[lane].real_rows());
        let mut tokens = [[None; 32]; LANES];
        for lane in 0..LANES {
            super::super::sampled_head::decode_bucket_pairs(
                &pairs[lane * pair_bytes..(lane + 1) * pair_bytes], &mut tokens[lane], LANE_ROWS, lanes[lane],
            )?;
        }
        let nextn = match &self.nextn {
            Some(_) => {
                let (head, rest) = status.split_at_checked(pair_bytes + 2 * LANE_ROWS * 4)
                    .ok_or("Pro NextN verify replay payload is truncated")?;
                status = rest;
                let mut drafts = [None; 32];
                super::super::sampled_head::decode_bucket_pairs(&head[..pair_bytes], &mut drafts, LANE_ROWS, lanes[0])?;
                Some(NextnReplay::parse(drafts, &head[pair_bytes..], lanes[0])?)
            }
            None => None,
        };
        let device_state = match &self.device_state {
            Some(_) => {
                let (head, rest) = status.split_at_checked(DeviceStateReplay::BYTES)
                    .ok_or("Pro verify device state payload is truncated")?;
                status = rest;
                Some(DeviceStateReplay::parse(head, lanes[0])?)
            }
            None => None,
        };
        if let Some((core, _)) = self.core_meta.as_mut().filter(|(core, _)| core.has_slot_state()) {
            let (payload, rest) = status.split_at_checked(core_meta::SLOT_BYTES)
                .ok_or("Pro verify slot state payload is truncated")?;
            status = rest;
            core.record_slots(payload)?;
        }
        if let Some((core, Some(checks))) = self.core_meta.as_mut() {
            let (theirs, rest) = status.split_at_checked(core_bytes())
                .ok_or("Pro verify core metadata payload is truncated")?;
            let (ours, rest) = rest.split_at_checked(core_bytes())
                .ok_or("Pro verify core metadata reference payload is truncated")?;
            let (compress_theirs, rest) = rest.split_at_checked(core_meta::COMPRESS_BYTES)
                .ok_or("Pro verify compressor step payload is truncated")?;
            let (compress_ours, rest) = rest.split_at_checked(core_meta::COMPRESS_BYTES)
                .ok_or("Pro verify staged compressor step payload is truncated")?;
            let (c4_theirs, rest) = rest.split_at_checked(c4_bytes())
                .ok_or("Pro verify C4 indexer metadata payload is truncated")?;
            let (c4_ours, rest) = rest.split_at_checked(c4_bytes())
                .ok_or("Pro verify staged C4 indexer metadata payload is truncated")?;
            status = rest;
            checks.record_compress(compress_theirs, compress_ours, core.lane_rows())?;
            checks.record_c4(c4_theirs, c4_ours)?;
            checks.record(theirs, ours, core.real_rows())?;
        }
        let mut read = |_: &DeviceBuf, _: usize, target: &mut [u8]| consume_status(&mut status, target);
        for input in &self.input {
            input.verify_status(&mut read)?;
        }
        for (index, ffn) in self.storage.ffn.iter().enumerate() {
            for lane in &self.attention {
                lane[index].verify_status(&mut read)?;
            }
            ffn.check_resident_lanes(lanes, true, &mut read)?;
        }
        if let Some(nextn) = &self.nextn {
            for attention in &nextn.attention {
                attention.verify_status(&mut read)?;
            }
            nextn.storage.ffn.first().ok_or("Pro NextN verify graph has no FFN")?
                .check_resident_lanes(lanes, true, &mut read)?;
            for status in nextn.glue.statuses() {
                let mut word = [0; 4];
                read(status, 0, &mut word)?;
                if word != [0; 4] {
                    return Err("Pro NextN verify graph accept, quantization or embedding status is nonzero".into());
                }
            }
        }
        let layers = self.storage.ffn.len() + usize::from(self.nextn.is_some());
        for output in &self.output {
            unsafe { output.check_finite(0..layers, &self.origin, &mut read)? };
        }
        if !status.is_empty() {
            return Err("Pro MTP verify replay status payload has trailing bytes".into());
        }
        Ok(VerifyReplay { lanes: tokens, nextn, device_state })
    }

    /// Release execution authority over both lanes' C4 scores.
    pub(in crate::real::pro_model) fn park(&mut self, step: StepId, cache: &mut [ProPackedAttentionLayer]) -> Result<()> {
        self.origin.require_outside_capture()?;
        for attention in &self.attention {
            for (bound, layer) in attention.iter().zip(&mut *cache) {
                if bound.has_c4() {
                    for tag in bound.c4_tags() {
                        unsafe { layer.park_c4_graph_score(step, &self.origin, tag)? };
                    }
                }
            }
        }
        Ok(())
    }
}

/// Profiling only (`IG_PRO_VERIFY_HOST_TIMING=1`): verify staging split into
/// [lane input, compression, SWA/C128 layer metadata, C4 layer metadata,
/// NextN layer, NextN glue], summed per step and printed every 200 steps.
struct StageClock {
    at: Option<std::time::Instant>,
    sums: [f64; 6],
}

thread_local! {
    static STAGE_TOTALS: std::cell::Cell<(u64, [f64; 6])> = const { std::cell::Cell::new((0, [0.0; 6])) };
}

impl StageClock {
    fn start() -> Self {
        let enabled = std::env::var("IG_PRO_VERIFY_HOST_TIMING").as_deref() == Ok("1");
        Self { at: enabled.then(std::time::Instant::now), sums: [0.0; 6] }
    }

    fn lap(&mut self, slot: usize) {
        if let Some(at) = self.at.as_mut() {
            let now = std::time::Instant::now();
            self.sums[slot] += (now - *at).as_secs_f64() * 1e3;
            *at = now;
        }
    }

    fn finish(self) {
        if self.at.is_none() {
            return;
        }
        let (steps, mut sums) = STAGE_TOTALS.with(|cell| cell.get());
        for (total, value) in sums.iter_mut().zip(self.sums) {
            *total += value;
        }
        STAGE_TOTALS.with(|cell| cell.set((steps + 1, sums)));
        if (steps + 1) % 200 == 0 {
            let names = ["input", "compression", "layer_metadata", "c4_layer_metadata", "nextn_layer", "glue"];
            let per: serde_json::Map<String, serde_json::Value> = names.iter().zip(sums)
                .map(|(name, total)| (name.to_string(), serde_json::json!(total / (steps + 1) as f64))).collect();
            eprintln!("PRO_VERIFY_STAGE_TIMING {}", serde_json::json!({"steps": steps + 1, "per_step_ms": per}));
        }
    }
}

/// Profiling only (`IG_PRO_B32_PROFILE=attention`): add the drained replay's
/// per-layer attention segments and print their per-instance means every
/// 200 replays.
fn summarize_attention_segments(
    attention: &[Vec<B32AttentionCapture>],
    profile: &mut ([[f64; super::super::b32_attention_graph::SEGMENTS]; 2], [usize; 2], u64),
) -> Result<()> {
    let (sums, counts, replays) = profile;
    let mut marked = false;
    for attention in attention.iter().flatten() {
        if let Some((c4, segments)) = attention.profile()? {
            let role = usize::from(!c4);
            for (sum, value) in sums[role].iter_mut().zip(segments) {
                *sum += value;
            }
            counts[role] += 1;
            marked = true;
        }
    }
    if !marked {
        return Ok(());
    }
    *replays += 1;
    if *replays % PROFILE_EVERY == 0 {
        let names = super::super::b32_attention_graph::SEGMENT_NAMES;
        let roles: Vec<_> = (0..2).map(|role| {
            let per_instance: serde_json::Map<String, serde_json::Value> = names.iter().zip(sums[role])
                .map(|(name, sum)| (name.to_string(), json!(sum / counts[role].max(1) as f64)))
                .collect();
            json!({"role": if role == 0 { "c4" } else { "c128" },
                   "instances_per_replay": counts[role] as f64 / *replays as f64, "per_instance_us": per_instance})
        }).collect();
        eprintln!("PRO_VERIFY_ATTENTION_PROFILE {}", json!({
            "instances": attention.len(), "replays": *replays, "roles": roles,
        }));
    }
    Ok(())
}

thread_local! {
    /// R2 E-9: accumulated host ns inside the verify graph launch call (read by the
    /// `IG_PRO_VERIFY_HOST_TIMING` report).
    pub(in crate::real) static GRAPH_LAUNCH_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}
