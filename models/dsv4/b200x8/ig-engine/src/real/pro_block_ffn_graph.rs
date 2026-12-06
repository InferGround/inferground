//! One official B32 FFN tail. Prepared hidden and mHC inputs are
//! staged outside capture. Existing tail qualification stages routes;
//! the opt-in hash variant computes them by tile GEMM and device HashTopK.

use super::*;
use super::super::{
    pro_flashmla_v4_bridge::{FlashMlaV4Bridge, ResidentFlashMlaV4Graph},
    ProMegaMoeLayer, ProMegaMoeRuntime,
};
use super::super::pro_megamoe_weights::{ProSharedOps, SharedBf16Add};
use super::super::pro_mhc_post_pre_b32::{Destinations, FfnInputs, PostInputs, ProMhcPostPreB32};
use super::super::{pro_routing::ProB32ScoreModule, ProFp8Activation};
use std::ffi::c_void;
use ig_kernels::{SideStream, XEvent};

#[derive(Clone, Copy)]
enum ForkDependency {
    RecordMain,
    WaitRouted,
    RecordRouted,
    WaitMain,
}

fn run_fork_join(
    mut dependency: impl FnMut(ForkDependency) -> Result<()>,
    shared: impl FnOnce() -> Result<()>,
    routed: impl FnOnce() -> Result<()>,
) -> Result<()> {
    dependency(ForkDependency::RecordMain)?;
    dependency(ForkDependency::WaitRouted)?;
    let enqueued = shared().and_then(|()| routed());
    // A failed enqueue can leave work in the capture. Join before propagating
    // the failure so the bridge can end the capture on its origin stream.
    dependency(ForkDependency::RecordRouted)?;
    dependency(ForkDependency::WaitMain)?;
    enqueued
}

fn check_fork_capture(origin: Option<u64>, routed: Option<u64>) -> Result<()> {
    let origin = origin.ok_or("Pro W4A4 graph fork needs an active origin capture")?;
    if routed.is_some_and(|id| id != origin) {
        return Err("Pro W4A4 routed stream belongs to another capture".into());
    }
    Ok(())
}

/// R2 E-15b (`IG_PRO_ROUTER_LANES_PARALLEL=1`): after the single-pass router gate
/// (E-10b) the two verify lanes' score / hash selections are independent; the draft
/// lane's selection runs on its own stream beside the bonus lane's and joins before
/// the MegaMoE tail. The score module has no shared scratch (per-call arguments).
pub(in super::super) struct RouteLane {
    stream: SideStream,
    fork: Option<XEvent>,
    done: Option<XEvent>,
}

impl RouteLane {
    pub(in super::super) fn new() -> Result<Self> {
        Ok(Self { stream: SideStream::new()?, fork: Some(XEvent::new()?), done: Some(XEvent::new()?) })
    }
}

impl Drop for RouteLane {
    fn drop(&mut self) {
        for event in [self.fork.take(), self.done.take()].into_iter().flatten() {
            let _ = event.destroy();
        }
    }
}

pub(in super::super) fn router_lanes_parallel() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_PRO_ROUTER_LANES_PARALLEL").as_deref() == Ok("1"))
}

struct CaptureEvent(Option<XEvent>);

impl CaptureEvent {
    fn new() -> Result<Self> {
        Ok(Self(Some(XEvent::new()?)))
    }

    fn get(&self) -> &XEvent {
        self.0.as_ref().expect("live W4A4 graph event")
    }
}

impl Drop for CaptureEvent {
    fn drop(&mut self) {
        if let Some(event) = self.0.take() {
            if let Err(error) = event.destroy() {
                eprintln!("Could not destroy Pro W4A4 capture event: {error}");
                std::process::abort();
            }
        }
    }
}

pub(in super::super) struct CaptureFork {
    fork: CaptureEvent,
    join: CaptureEvent,
    routed_stream: SideStream,
}

impl CaptureFork {
    pub(in super::super) fn new() -> Result<Self> {
        Ok(Self {
            fork: CaptureEvent::new()?,
            join: CaptureEvent::new()?,
            routed_stream: SideStream::new()?,
        })
    }

    pub(in super::super) fn drain(&self) {
        drain_or_abort(&self.routed_stream);
    }

    fn dependency(&self, main: &SideStream, dependency: ForkDependency) -> Result<()> {
        match dependency {
            ForkDependency::RecordMain => self.fork.get().record_on(main)?,
            ForkDependency::WaitRouted => self.fork.get().wait_on(&self.routed_stream)?,
            ForkDependency::RecordRouted => self.join.get().record_on(&self.routed_stream)?,
            ForkDependency::WaitMain => self.join.get().wait_on(main)?,
        }
        Ok(())
    }
}

const ROWS: usize = 32;
const HC_WIDTH: usize = FFN_HIDDEN * 4;
const HIDDEN_BYTES: usize = ROWS * FFN_HIDDEN * 2;
const ROUTE_BYTES: usize = ROWS * FFN_ROUTES * 4;

// An initial official block uses C4 attention and the same rank's W4A8
// weights. Its attention and FFN preparation stay outside this tail.
const OFFICIAL_LAYER: usize = 2;

const TOKEN_BYTES: usize = ROWS * 4;


struct HashWorkspace {
    tokens: DeviceBuf,
    logits: DeviceBuf,
    proof: DeviceBuf,
    invalid: DeviceBuf,
    /// R2 D-3: the draft halves' flags of an MTP verify workspace, one per
    /// draft lane (empty for the decode buckets).
    invalid_draft: Vec<DeviceBuf>,
}

impl HashWorkspace {
    fn allocate(rows: usize) -> Result<Self> {
        Ok(Self {
            tokens: DeviceBuf::alloc(rows * 4)?,
            logits: DeviceBuf::alloc(rows * 384 * 4)?,
            proof: DeviceBuf::alloc(rows * FFN_ROUTES * 4)?,
            invalid: DeviceBuf::alloc(4)?,
            invalid_draft: (0..if rows == crate::pro_schedule::MTP_VERIFY_GRAPH_ROWS { VERIFY_HALVES - 1 } else { 0 })
                .map(|_| DeviceBuf::alloc(4)).collect::<std::result::Result<_, _>>()?,
        })
    }

    fn stage(&mut self, tokens: &[i32]) -> Result<()> {
        if tokens.len() != ROWS || tokens.iter().any(|token| !(0..129280).contains(token)) {
            return Err("Pro B32 hash graph requires its exact valid token batch".into());
        }
        let mut bytes = [0; TOKEN_BYTES];
        for (dst, token) in bytes.chunks_exact_mut(4).zip(tokens) {
            dst.copy_from_slice(&token.to_le_bytes());
        }
        self.tokens.write(0, &bytes)?;
        Ok(())
    }
}

const SHARED_INTERMEDIATE: usize = 3072;
fn shared_fp8_bytes(rows: usize, columns: usize) -> (usize, usize) {
    let scale_rows = rows.div_ceil(4) * 4;
    (rows * columns, scale_rows * (columns / 128))
}

struct SharedWorkspace {
    add: SharedBf16Add,
    hidden_fp8: ProFp8Activation,
    gate: DeviceBuf,
    middle: DeviceBuf,
    middle_fp8: ProFp8Activation,
    output: DeviceBuf,
}

impl SharedWorkspace {
    fn allocate(owner: &ProOperatorOwner, operators: &ProSharedOps, rows: usize) -> Result<Self> {
        let gate_bytes = rows * SHARED_INTERMEDIATE * 4;
        let middle_bytes = rows * SHARED_INTERMEDIATE * 2;
        let output_bytes = rows * FFN_HIDDEN * 2;
        let storage = [FFN_HIDDEN, SHARED_INTERMEDIATE].into_iter()
            .map(|cols| { let (values, scales) = shared_fp8_bytes(rows, cols); values + scales })
            .sum::<usize>();
        owner.budget((storage + gate_bytes + middle_bytes + output_bytes) as u64)?;
        let fp8 = |columns| -> Result<ProFp8Activation> {
            let (data, scales) = shared_fp8_bytes(rows, columns);
            Ok(ProFp8Activation {
                data: DeviceBuf::alloc(data)?,
                scales: DeviceBuf::alloc(scales)?,
                groups: 1, rows, cols: columns, owner: owner.child(),
            })
        };
        Ok(Self {
            add: operators.graph_add()?,
            hidden_fp8: fp8(FFN_HIDDEN)?,
            gate: DeviceBuf::alloc(gate_bytes)?,
            middle: DeviceBuf::alloc(middle_bytes)?,
            middle_fp8: fp8(SHARED_INTERMEDIATE)?,
            output: DeviceBuf::alloc(output_bytes)?,
        })
    }

    unsafe fn enqueue(
        &mut self, ffn: &ProFfnBoundary, context: &ProDeepGemmContext, hidden: &DeviceBuf,
        stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        let Some(SharedWeights::Upstream { gate_up, down, operators }) = &ffn.shared_weights else {
            return Err("Pro W4A4 B32 graph requires the pinned independent FP8 shared branch".into());
        };
        let device = ffn.owner.device;
        unsafe {
            operators.enqueue_quant(device, hidden, &mut self.hidden_fp8, stream)?;
            gate_up.enqueue_upstream_shared(context, &self.hidden_fp8, &mut self.gate,
                                                 operators, stream)?;
            operators.enqueue_clamp(device, &self.gate, &mut self.middle, self.hidden_fp8.rows, stream)?;
            operators.enqueue_quant(device, &self.middle, &mut self.middle_fp8, stream)?;
            down.enqueue_upstream_shared(context, &self.middle_fp8, &mut self.output,
                                              operators, stream)?;
        }
        Ok(())
    }
}

pub(in super::super) struct TailWorkspace {
    hidden: DeviceBuf,
    ids: DeviceBuf,
    weights: DeviceBuf,
    residual: DeviceBuf,
    post: DeviceBuf,
    mix: DeviceBuf,
    branch: DeviceBuf,
    output: ProBf16Activation,
    hash: Option<HashWorkspace>,
    score: Option<DeviceBuf>,
    shared: Option<SharedWorkspace>,
}

impl TailWorkspace {
    fn allocate(owner: &ProOperatorOwner, route_hash: bool, shared: Option<&ProSharedOps>, rows: usize) -> Result<Self> {
        if !crate::pro_schedule::graph_ffn_rows_supported(rows) {
            return Err("Pro FFN workspace needs a physical decode bucket".into());
        }
        let hidden = rows * FFN_HIDDEN * 2;
        let route = rows * FFN_ROUTES * 4;
        let residual = rows * HC_WIDTH * 2;
        let post = rows * 4 * 4;
        let mix = rows * 16 * 4;
        let hash = usize::from(route_hash) * (rows * 384 * 4 + rows * 4 + route + 4);
        owner.budget((2 * (hidden + route + residual) + post + mix + hash) as u64)?;
        Ok(Self {
            hidden: DeviceBuf::alloc(hidden)?,
            ids: DeviceBuf::alloc(route)?,
            weights: DeviceBuf::alloc(route)?,
            residual: DeviceBuf::alloc(residual)?,
            post: DeviceBuf::alloc(post)?,
            mix: DeviceBuf::alloc(mix)?,
            branch: DeviceBuf::alloc(hidden)?,
            output: ProBf16Activation {
                data: DeviceBuf::alloc(residual)?,
                rows,
                cols: HC_WIDTH,
                owner: owner.child(),
            },
            hash: route_hash.then(|| HashWorkspace::allocate(rows)).transpose()?,
            score: None,
            shared: shared.map(|operators| SharedWorkspace::allocate(owner, operators, rows)).transpose()?,
        })
    }

    fn stage(
        &mut self, ffn: &ProFfnBoundary, prepared: &ProFfnPackedPrepared<'_>, tokens: Option<&[i32]>,
    ) -> Result<()> {
        let input = &prepared.0;
        ffn.prepared(input)?;
        self.output.owner.check()?;
        if input.hidden.rows != ROWS || self.output.owner.device != ffn.owner.device {
            return Err("Pro FFN graph tail requires packed B32 on its owner device".into());
        }
        let mut pairs = vec![
            (&mut self.hidden, input.hidden.buffer()),
            (&mut self.residual, input.gates.residual_buffer()),
            (&mut self.post, input.gates.post_buffer()),
            (&mut self.mix, input.gates.comb_buffer()),
        ];
        match (&mut self.hash, tokens) {
            (Some(hash), Some(tokens)) => hash.stage(tokens)?,
            (None, None) => {
                pairs.push((&mut self.ids, input.routing.ids()));
                pairs.push((&mut self.weights, input.routing.weights().buffer()));
            }
            _ => return Err("Pro B32 graph capture and route staging modes differ".into()),
        }
        for (dst, src) in &pairs {
            if src.bytes() != dst.bytes() || src.device() != ffn.owner.device || src.is_pinned() {
                return Err("Pro FFN graph tail received an incompatible resident span".into());
            }
        }
        let copy = pairs.into_iter().try_for_each(|(dst, src)| {
            let bytes = dst.bytes();
            ig_kernels::copy_d2d_async(dst, 0, src, 0, bytes)
        });
        if let Err(error) = ig_kernels::sync_per_thread() {
            eprintln!("Pro FFN graph staging could not drain: {error}");
            std::process::abort();
        }
        copy?;
        Ok(())
    }

    pub(in super::super) fn prepare_mhc(
        ffn: &ProFfnBoundary, stream: &SideStream, tokens: &[i32],
    ) -> Result<Self> {
        ffn.owner.check()?;
        if ffn.layer != OFFICIAL_LAYER || stream.capture_status() != 0
            || ig_kernels::capture_status() != 0
        {
            return Err("B32 mHC FFN staging requires its eager layer-2 owner stream".into());
        }
        ffn.router.warm_b32_hash_graph()?;
        let mut workspace = Self::allocate(&ffn.owner, true, None, ROWS)?;
        workspace.hash.as_mut().ok_or("B32 mHC FFN has no route workspace")?.stage(tokens)?;
        Ok(workspace)
    }

    pub(in super::super) fn prepare_resident(
        ffn: &ProFfnBoundary,
        runtime: &ProMegaMoeRuntime,
        stream: &SideStream,
        rows: usize,
    ) -> Result<Self> {
        ffn.owner.check()?;
        stream.require_outside_capture()?;
        let shared = match (runtime.output_kind(), &ffn.shared_weights) {
            (ProFfnPackedOutput::RoutedAndShared, None) => None,
            (ProFfnPackedOutput::RoutedOnly, Some(SharedWeights::Upstream { operators, .. }))
                if runtime.uses_upstream_shared() => Some(operators),
            _ => return Err("Pro B32 resident FFN requires the pinned shared expert mode".into()),
        };
        let hash = ffn.router.is_hash();
        let mut workspace = Self::allocate(&ffn.owner, hash, shared, rows)?;
        // R2 D-3: a 64-row MTP verify tail routes each 32-row half separately.
        let route_rows = if rows == crate::pro_schedule::MTP_VERIFY_GRAPH_ROWS { rows / VERIFY_HALVES } else { rows };
        if route_rows != rows && super::super::pro_routing::router_gate_single_pass() {
            ffn.router.warm_verify_gate()?;
        }
        if hash {
            ffn.router.warm_decode_hash_graph(route_rows)?;
        } else {
            ffn.router.warm_decode_score_graph(route_rows)?;
            let bytes = rows * 384 * 4;
            ffn.owner.budget(bytes as u64)?;
            workspace.score = Some(DeviceBuf::alloc(bytes)?);
        }
        Ok(workspace)
    }

    /// # Safety
    /// Retain the workspace through capture destruction. The same-layer
    /// attention post/pre writes these operands before the FFN consumes them.
    pub(in super::super) unsafe fn post_inputs<'a>(
        &self,
        ffn: &'a ProFfnBoundary,
        stream: &SideStream,
    ) -> Result<PostInputs<'a>> {
        self.output.owner.check()?;
        ffn.owner.check()?;
        unsafe {
            PostInputs::resident(
                &ffn.source, ffn.rank, ffn.owner.device,
                super::super::ProHcRole::Ffn(ffn.layer),
                &self.residual, &self.post, &self.mix, stream.raw(),
            )
        }
    }

    pub(in super::super) fn borrow_for_mhc(&mut self) -> (Destinations<'_>, BorrowedFfnTail<'_>) {
        (
            Destinations {
                residual: &mut self.residual, post: &mut self.post,
                comb: &mut self.mix, hidden: &mut self.hidden,
            },
            BorrowedFfnTail {
                hash: &mut self.hash, ids: &mut self.ids, weights: &mut self.weights,
                branch: &mut self.branch, output: &mut self.output,
                score: &mut self.score, shared: &mut self.shared,
            },
        )
    }

    unsafe fn enqueue(
        &mut self,
        ffn: &ProFfnBoundary,
        context: &ProDeepGemmContext,
        runtime: &mut ProMegaMoeRuntime,
        layer: &ProMegaMoeLayer,
        stream: *mut std::ffi::c_void,
        fork: Option<(&CaptureFork, &SideStream)>,
    ) -> Result<()> {
        let shared = self.shared.as_mut().map(|workspace| (workspace, context));
        unsafe {
            enqueue_tail(
                &mut self.hash, &mut self.ids, &mut self.weights, &mut self.branch, &mut self.output,
                &self.hidden, &self.residual, &self.post, &self.mix,
                shared, fork, ffn, runtime, layer, stream,
            )
        }
    }
    fn hash_exact(&self, prepared: &ProFfnPackedPrepared<'_>) -> Result<bool> {
        let Some(hash) = &self.hash else { return Ok(true); };
        let mut flag = [0; 4];
        hash.invalid.read(0, &mut flag)?;
        let is_equal = |result: &DeviceBuf, expected: &DeviceBuf| -> Result<bool> {
            let mut actual = [0; ROUTE_BYTES];
            let mut reference = [0; ROUTE_BYTES];
            result.read(0, &mut actual)?;
            expected.read(0, &mut reference)?;
            Ok(actual == reference)
        };
        Ok(flag == [0; 4]
            && is_equal(&self.ids, prepared.0.routing.ids())?
            && is_equal(&self.weights, prepared.0.routing.weights().buffer())?)
    }
}

/// Split borrowing the initialized FFN-owned slab allows the mHC plan to
/// write directly to these buffers, while the tail retains its own resources.
pub(in super::super) struct BorrowedFfnTail<'a> {
    hash: &'a mut Option<HashWorkspace>,
    ids: &'a mut DeviceBuf,
    weights: &'a mut DeviceBuf,
    branch: &'a mut DeviceBuf,
    output: &'a mut ProBf16Activation,
    score: &'a mut Option<DeviceBuf>,
    shared: &'a mut Option<SharedWorkspace>,
}

impl ProMhcB32TailWorkspace {
    pub(in super::super) fn check_resident(
        &self, real_rows: usize, verify_hash_routes: bool,
        read: &mut impl FnMut(&DeviceBuf, usize, &mut [u8]) -> Result<()>,
    ) -> Result<()> {
        check_resident_status(&self.output, self.hash.as_ref(), &self.ids, &self.weights,
                              real_rows, verify_hash_routes, read)
    }
}

fn check_hash_status(
    hash: &HashWorkspace,
    read: &mut impl FnMut(&DeviceBuf, usize, &mut [u8]) -> Result<()>,
) -> Result<()> {
    for invalid in std::iter::once(&hash.invalid).chain(&hash.invalid_draft) {
        let mut flag = [0; 4];
        read(invalid, 0, &mut flag)?;
        if flag != [0; 4] {
            return Err("B32 mHC FFN hash route detected invalid inputs".into());
        }
    }
    Ok(())
}

fn check_resident_status(
    output: &ProBf16Activation, hash: Option<&HashWorkspace>, ids_device: &DeviceBuf,
    weights_device: &DeviceBuf, real_rows: usize, verify_hash_routes: bool,
    read: &mut impl FnMut(&DeviceBuf, usize, &mut [u8]) -> Result<()>,
) -> Result<()> {
    output.owner.check()?;
    if let Some(hash) = hash {
        check_hash_status(hash, read)?;
        if !verify_hash_routes {
            return Ok(());
        }
    }
    // Sized by the output: a 64-row MTP verify tail exceeds ROUTE_BYTES.
    let bytes = output.rows * FFN_ROUTES * 4;
    let mut ids = vec![0_u8; bytes];
    let mut weights = vec![0_u8; bytes];
    read(ids_device, 0, &mut ids)?;
    read(weights_device, 0, &mut weights)?;
    check_resident_score_routes(&ids, &weights, real_rows)
}

/// R2 D-3: an MTP verify tail has real rows `[32 * k..32 * k + lanes[k])` in
/// half `k` (the bonus half, then the draft halves).
fn check_resident_lanes(
    output: &ProBf16Activation, hash: Option<&HashWorkspace>, ids_device: &DeviceBuf,
    weights_device: &DeviceBuf, lanes: [usize; VERIFY_HALVES], verify_hash_routes: bool,
    read: &mut impl FnMut(&DeviceBuf, usize, &mut [u8]) -> Result<()>,
) -> Result<()> {
    output.owner.check()?;
    if let Some(hash) = hash {
        check_hash_status(hash, read)?;
        if !verify_hash_routes {
            return Ok(());
        }
    }
    let bytes = output.rows * FFN_ROUTES * 4;
    let mut ids = vec![0_u8; bytes];
    let mut weights = vec![0_u8; bytes];
    read(ids_device, 0, &mut ids)?;
    read(weights_device, 0, &mut weights)?;
    let half = bytes / VERIFY_HALVES;
    for (lane, real_rows) in lanes.into_iter().enumerate() {
        let span = lane * half..(lane + 1) * half;
        check_resident_score_routes(&ids[span.clone()], &weights[span], real_rows)?;
    }
    Ok(())
}

impl BorrowedFfnTail<'_> {
    pub(in super::super) fn check_resident_lanes(
        &self, lanes: [usize; VERIFY_HALVES], verify_hash_routes: bool,
        read: &mut impl FnMut(&DeviceBuf, usize, &mut [u8]) -> Result<()>,
    ) -> Result<()> {
        check_resident_lanes(self.output, self.hash.as_ref(), self.ids, self.weights, lanes, verify_hash_routes, read)
    }
}

impl ProMhcB32TailWorkspace {
    pub(in super::super) fn check_resident_lanes(
        &self, lanes: [usize; VERIFY_HALVES], verify_hash_routes: bool,
        read: &mut impl FnMut(&DeviceBuf, usize, &mut [u8]) -> Result<()>,
    ) -> Result<()> {
        check_resident_lanes(&self.output, self.hash.as_ref(), &self.ids, &self.weights, lanes, verify_hash_routes, read)
    }
}

impl BorrowedFfnTail<'_> {
    pub(in super::super) fn checked_output(&self) -> Result<&ProBf16Activation> {
        self.output.owner.check()?;
        let hash = self.hash.as_ref().ok_or("B32 mHC FFN has no hash route proof")?;
        check_hash_status(
            hash, &mut |buffer, offset, bytes| Ok(buffer.read(offset, bytes)?),
        )?;
        Ok(self.output)
    }

    pub(in super::super) fn check_resident(
        &self, real_rows: usize, verify_hash_routes: bool, read: &mut impl FnMut(&DeviceBuf, usize, &mut [u8]) -> Result<()>,
    ) -> Result<()> {
        check_resident_status(self.output, self.hash.as_ref(), self.ids, self.weights,
                              real_rows, verify_hash_routes, read)
    }

    pub(in super::super) fn residual(&self) -> &ProBf16Activation {
        self.output
    }

    /// The caller populates the hash token slab before capture and supplies
    /// inputs returned by the preceding mHC enqueue on this stream.
    pub(in super::super) unsafe fn enqueue_after_mhc(
        &mut self,
        inputs: FfnInputs<'_>,
        ffn: &ProFfnBoundary,
        runtime: &mut ProMegaMoeRuntime,
        layer: &ProMegaMoeLayer,
        stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        inputs.check_owner(&ffn.owner, &ffn.source, ffn.rank, ffn.layer, stream)?;
        self.output.owner.check()?;
        if self.hash.is_none() || ffn.layer != OFFICIAL_LAYER || layer.layer() != OFFICIAL_LAYER
            || runtime.output_kind() != ProFfnPackedOutput::RoutedAndShared
        {
            return Err("B32 mHC join requires the official hash-routed W4A8 FFN tail".into());
        }
        unsafe {
            enqueue_tail(
                self.hash, self.ids, self.weights, self.branch, self.output,
                inputs.hidden, inputs.residual, inputs.post, inputs.comb,
                None, None, ffn, runtime, layer, stream,
            )
        }
    }

    /// # Safety
    /// Keep the resident token slab, route module, output and every capture
    /// buffer alive through graph destruction. Each producer joins the origin.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) unsafe fn enqueue_resident(
        &mut self,
        inputs: FfnInputs<'_>,
        ffn: &ProFfnBoundary,
        context: &ProDeepGemmContext,
        runtime: &mut ProMegaMoeRuntime,
        layer: &ProMegaMoeLayer,
        tokens: &DeviceBuf,
        routing_bound: &DeviceBuf,
        score_module: &ProB32ScoreModule,
        fork: Option<&CaptureFork>,
        stream: &SideStream,
        next_mhc: Option<&mut ProMhcPostPreB32<'_>>,
    ) -> Result<()> {
        let origin = stream.raw();
        inputs.check_owner(&ffn.owner, &ffn.source, ffn.rank, ffn.layer, origin)?;
        self.output.owner.check()?;
        if ffn.layer != layer.layer()
            || self.shared.is_some() != (runtime.output_kind() == ProFfnPackedOutput::RoutedOnly)
        {
            return Err("Pro B32 resident routed and shared bindings differ".into());
        }
        match (self.hash.as_mut(), self.score.as_mut()) {
            (Some(hash), None) => unsafe {
                ffn.router.enqueue_b32_hash_graph(inputs.hidden, tokens, &mut hash.logits,
                    self.ids, self.weights, &mut hash.proof, &mut hash.invalid, Some(routing_bound), origin)?;
            },
            (None, Some(score)) => unsafe {
                ffn.router.enqueue_b32_score_graph(score_module, inputs.hidden, routing_bound,
                    score, self.ids, self.weights, origin)?;
            },
            _ => return Err("Pro B32 resident routing buffers do not match their layer".into()),
        }
        if stream.capture_status() == 1 && self.shared.is_some() && fork.is_none() {
            return Err("Pro W4A4 resident capture requires its routed side stream".into());
        }
        let shared = self.shared.as_mut().map(|workspace| (workspace, context));
        let fork = fork.filter(|_| stream.capture_status() == 1).map(|fork| (fork, stream));
        if let Some(next) = next_mhc {
            unsafe {
                let branch = next.branch_for_ffn(&ffn.source, ffn.rank, ffn.layer, origin)?;
                enqueue_tail_branches(
                    self.ids, self.weights, branch, inputs.hidden, shared, fork,
                    ffn, runtime, layer, origin,
                )?;
                next.enqueue(origin)
            }
        } else {
            unsafe {
                enqueue_tail_routes(self.ids, self.weights, self.branch, self.output,
                    inputs.hidden, inputs.residual, inputs.post, inputs.comb,
                    shared, fork, ffn, runtime, layer, origin)
            }
        }
    }
}

/// 32-row halves of an MTP verify buffer: the bonus rows, then one half per
/// draft lane (R3 9.38).
pub(in super::super) const VERIFY_HALVES: usize = crate::pro_schedule::MTP_VERIFY_LANES;

/// R2 D-3: a 32-row half of an MTP verify buffer.
fn half_view(buffer: &DeviceBuf, half: usize) -> DeviceBuf {
    let bytes = buffer.bytes() / VERIFY_HALVES;
    DeviceBuf::from_dev_ptr(buffer.ptr_at(half * bytes).cast_mut(), bytes)
}

/// R2 D-3: 32-row post/pre views of an MTP verify FFN workspace (half 0 =
/// bonus rows, half k = draft lane k's rows): each attention subpass writes its
/// half, and the half's gates feed the next layer's post/pre. The views own
/// nothing; the workspace keeps every allocation alive through graph teardown.
pub(in super::super) struct VerifyMhcHalves {
    hidden: [DeviceBuf; VERIFY_HALVES],
    residual: [DeviceBuf; VERIFY_HALVES],
    post: [DeviceBuf; VERIFY_HALVES],
    mix: [DeviceBuf; VERIFY_HALVES],
    /// R2 D-4a-3: 64-row views [hidden, residual, post, mix] for one
    /// verify64 boundary over both halves.
    rows: [DeviceBuf; 4],
}

/// R2 D-3: 32-row routing views of the same workspace.
pub(in super::super) struct VerifyRouteHalves {
    hidden: [DeviceBuf; VERIFY_HALVES],
    ids: [DeviceBuf; VERIFY_HALVES],
    weights: [DeviceBuf; VERIFY_HALVES],
    score: Option<[DeviceBuf; VERIFY_HALVES]>,
    logits: Option<[DeviceBuf; VERIFY_HALVES]>,
    proof: Option<[DeviceBuf; VERIFY_HALVES]>,
}

/// R2 D-3: 64-row views of the MegaMoE input and post gates.
pub(in super::super) struct VerifyFfnInputs {
    pub(in super::super) hidden: DeviceBuf,
    pub(in super::super) residual: DeviceBuf,
    pub(in super::super) post: DeviceBuf,
    pub(in super::super) mix: DeviceBuf,
}

impl VerifyMhcHalves {
    /// The attention-to-FFN post/pre destinations of every half.
    pub(in super::super) fn destinations(&mut self) -> [Destinations<'_>; VERIFY_HALVES] {
        let mut halves = self.hidden.iter_mut().zip(&mut self.residual).zip(&mut self.post).zip(&mut self.mix);
        std::array::from_fn(|_| {
            let (((hidden, residual), post), comb) = halves.next().expect("one view per half");
            Destinations { residual, post, comb, hidden }
        })
    }

    /// R2 D-4a-3: the 64-row attention-to-FFN destinations of one verify64
    /// boundary.
    pub(in super::super) fn destinations_rows(&mut self) -> Destinations<'_> {
        let [hidden, residual, post, mix] = &mut self.rows;
        Destinations { residual, post, comb: mix, hidden }
    }

    /// # Safety
    /// As [`TailWorkspace::post_inputs`], for the 64-row gates.
    pub(in super::super) unsafe fn post_inputs_rows<'a>(
        &self, ffn: &'a ProFfnBoundary, stream: &SideStream,
    ) -> Result<PostInputs<'a>> {
        ffn.owner.check()?;
        let [_, residual, post, mix] = &self.rows;
        unsafe {
            PostInputs::resident(
                &ffn.source, ffn.rank, ffn.owner.device,
                super::super::ProHcRole::Ffn(ffn.layer),
                residual, post, mix, stream.raw(),
            )
        }
    }

    /// # Safety
    /// As [`TailWorkspace::post_inputs`], for one half's gates.
    pub(in super::super) unsafe fn post_inputs<'a>(
        &self, ffn: &'a ProFfnBoundary, half: usize, stream: &SideStream,
    ) -> Result<PostInputs<'a>> {
        ffn.owner.check()?;
        unsafe {
            PostInputs::resident(
                &ffn.source, ffn.rank, ffn.owner.device,
                super::super::ProHcRole::Ffn(ffn.layer),
                &self.residual[half], &self.post[half], &self.mix[half], stream.raw(),
            )
        }
    }
}

impl TailWorkspace {
    /// R2 D-3: 32-row views of this 64-row MTP verify workspace.
    pub(in super::super) fn verify_halves(&self) -> Result<(VerifyMhcHalves, VerifyRouteHalves)> {
        if self.output.rows != crate::pro_schedule::MTP_VERIFY_GRAPH_ROWS || self.shared.is_some() {
            return Err("Pro MTP verify FFN halves require a 64-row W4A8 workspace".into());
        }
        let halves = |buffer: &DeviceBuf| -> [DeviceBuf; VERIFY_HALVES] { std::array::from_fn(|half| half_view(buffer, half)) };
        let whole = |buffer: &DeviceBuf| DeviceBuf::from_dev_ptr(buffer.ptr().cast_mut(), buffer.bytes());
        Ok((
            VerifyMhcHalves {
                hidden: halves(&self.hidden),
                residual: halves(&self.residual),
                post: halves(&self.post),
                mix: halves(&self.mix),
                rows: [whole(&self.hidden), whole(&self.residual), whole(&self.post), whole(&self.mix)],
            },
            VerifyRouteHalves {
                hidden: halves(&self.hidden),
                ids: halves(&self.ids),
                weights: halves(&self.weights),
                score: self.score.as_ref().map(halves),
                logits: self.hash.as_ref().map(|hash| halves(&hash.logits)),
                proof: self.hash.as_ref().map(|hash| halves(&hash.proof)),
            },
        ))
    }

    /// R2 D-3: the final layer's post-FFN residual (the pre-head hidden).
    pub(in super::super) fn final_output(&self) -> &ProBf16Activation {
        &self.output
    }

    /// R2 D-3: the 64-row MegaMoE input / gate views and the mutable tail.
    pub(in super::super) fn borrow_for_verify(&mut self) -> (VerifyFfnInputs, BorrowedFfnTail<'_>) {
        let view = |buffer: &DeviceBuf| DeviceBuf::from_dev_ptr(buffer.ptr().cast_mut(), buffer.bytes());
        (
            VerifyFfnInputs {
                hidden: view(&self.hidden), residual: view(&self.residual),
                post: view(&self.post), mix: view(&self.mix),
            },
            BorrowedFfnTail {
                hash: &mut self.hash, ids: &mut self.ids, weights: &mut self.weights,
                branch: &mut self.branch, output: &mut self.output,
                score: &mut self.score, shared: &mut self.shared,
            },
        )
    }
}

impl BorrowedFfnTail<'_> {
    /// R2 D-3: one MTP verify FFN over `[bonus | draft]` rows. Each half is
    /// routed by the 32-row router with its own tokens and live bound; then
    /// MegaMoE runs once over all 64 rows, so every expert weight streams
    /// once. A non-final layer hands each half to its next-layer post/pre.
    ///
    /// # Safety
    /// As [`Self::enqueue_resident`]; `halves` and `inputs` are views of this
    /// workspace and `next` carries the 64-row branch the next post/pre read
    /// (two 32-row halves, or one 64-row verify64 boundary).
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) unsafe fn enqueue_resident_verify(
        &mut self,
        halves: &mut VerifyRouteHalves,
        inputs: &VerifyFfnInputs,
        ffn: &ProFfnBoundary,
        context: &ProDeepGemmContext,
        runtime: &mut ProMegaMoeRuntime,
        layer: &ProMegaMoeLayer,
        tokens: [&DeviceBuf; VERIFY_HALVES],
        routing_bound: [&DeviceBuf; VERIFY_HALVES],
        score_module: &ProB32ScoreModule,
        stream: &SideStream,
        next: Option<(&mut DeviceBuf, Vec<&mut ProMhcPostPreB32<'_>>)>,
        lane: Option<&RouteLane>,
    ) -> Result<()> {
        let origin = stream.raw();
        self.output.owner.check()?;
        if ffn.layer != layer.layer() || self.shared.is_some()
            || self.output.rows != crate::pro_schedule::MTP_VERIFY_GRAPH_ROWS
            || inputs.hidden.bytes() != self.output.rows * FFN_HIDDEN * 2
        {
            return Err("Pro MTP verify FFN requires a 64-row W4A8 layer workspace".into());
        }
        // R2 E-10b: one 64-row gate GEMM over both lanes, then the per-lane selection.
        let single_gate = super::super::pro_routing::router_gate_single_pass();
        if single_gate {
            let lanes = |halves: &[DeviceBuf; VERIFY_HALVES]| -> Result<DeviceBuf> {
                let bytes = halves[0].bytes();
                let contiguous = halves.iter().enumerate().all(|(half, view)| {
                    view.ptr() as usize == halves[0].ptr() as usize + half * bytes && view.bytes() == bytes
                });
                if !contiguous {
                    return Err("Pro MTP verify router lanes are not one contiguous buffer".into());
                }
                Ok(DeviceBuf::from_dev_ptr(halves[0].ptr().cast_mut(), VERIFY_HALVES * bytes))
            };
            let logits = match (halves.score.as_ref(), halves.logits.as_ref()) {
                (Some(score), None) | (None, Some(score)) => lanes(score)?,
                _ => return Err("Pro MTP verify routing buffers do not match their layer".into()),
            };
            let mut logits = logits;
            unsafe { ffn.router.enqueue_verify_gate(&lanes(&halves.hidden)?, &mut logits, origin)? };
        }
        // R2 E-15b: fork the draft lanes' selection after the shared gate.
        let parallel = lane.filter(|_| single_gate);
        if let Some(lane) = parallel {
            let fork = lane.fork.as_ref().expect("route lane event");
            fork.record_on(stream)?;
            fork.wait_on(&lane.stream)?;
        }
        for half in 0..VERIFY_HALVES {
            let select = match (half, parallel) {
                (1.., Some(lane)) => lane.stream.raw(),
                _ => origin,
            };
            match (self.hash.as_mut(), halves.score.as_mut(), halves.logits.as_mut(), halves.proof.as_mut()) {
                (Some(hash), None, Some(logits), Some(proof)) if single_gate => unsafe {
                    let invalid = if half == 0 {
                        &mut hash.invalid
                    } else {
                        hash.invalid_draft.get_mut(half - 1).ok_or("Pro MTP verify hash flag is absent")?
                    };
                    ffn.router.enqueue_b32_hash_select(tokens[half], &logits[half],
                        &mut halves.ids[half], &mut halves.weights[half], &mut proof[half], invalid,
                        Some(routing_bound[half]), select)?;
                },
                (None, Some(score), None, None) if single_gate => unsafe {
                    ffn.router.enqueue_b32_score_select(score_module, &score[half], routing_bound[half],
                        &mut halves.ids[half], &mut halves.weights[half], select)?;
                },
                (Some(hash), None, Some(logits), Some(proof)) => unsafe {
                    let invalid = if half == 0 {
                        &mut hash.invalid
                    } else {
                        hash.invalid_draft.get_mut(half - 1).ok_or("Pro MTP verify hash flag is absent")?
                    };
                    ffn.router.enqueue_b32_hash_graph(&halves.hidden[half], tokens[half], &mut logits[half],
                        &mut halves.ids[half], &mut halves.weights[half], &mut proof[half], invalid,
                        Some(routing_bound[half]), origin)?;
                },
                (None, Some(score), None, None) => unsafe {
                    ffn.router.enqueue_b32_score_graph(score_module, &halves.hidden[half], routing_bound[half],
                        &mut score[half], &mut halves.ids[half], &mut halves.weights[half], origin)?;
                },
                _ => return Err("Pro MTP verify routing buffers do not match their layer".into()),
            }
        }
        if let Some(lane) = parallel {
            let done = lane.done.as_ref().expect("route lane event");
            done.record_on(&lane.stream)?;
            done.wait_on(stream)?;
        }
        match next {
            Some((branch, plans)) => unsafe {
                if plans.len() != 1 && plans.len() != VERIFY_HALVES {
                    return Err("Pro MTP verify FFN needs one next-layer post/pre plan, or one per half".into());
                }
                enqueue_tail_branches(self.ids, self.weights, branch, &inputs.hidden, None, None,
                    ffn, runtime, layer, origin)?;
                for plan in plans {
                    plan.enqueue(origin)?;
                }
                Ok(())
            },
            None => unsafe {
                enqueue_tail_routes(self.ids, self.weights, self.branch, self.output,
                    &inputs.hidden, &inputs.residual, &inputs.post, &inputs.mix, None, None,
                    ffn, runtime, layer, origin)
            },
        }
    }
}

fn check_resident_score_routes(ids: &[u8], weights: &[u8], real_rows: usize) -> Result<()> {
    if ids.len() != weights.len() || ids.len() % (FFN_ROUTES * 4) != 0
        || real_rows > ids.len() / (FFN_ROUTES * 4)
    {
        return Err("Pro resident graph route receipt extent differs".into());
    }
    for (lane, (id, weight)) in ids.as_chunks::<4>().0.iter().zip(weights.as_chunks::<4>().0).enumerate() {
        let id = i32::from_le_bytes(*id);
        let weight = f32::from_le_bytes(*weight);
        let valid = if lane / 6 < real_rows {
            (0..384).contains(&id) && weight.is_finite() && (0.0..=2.5).contains(&weight)
        } else {
            id == -1 && weight == 0.0
        };
        if !valid {
            return Err("Pro B32 resident Score TopK returned an invalid route".into());
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
unsafe fn enqueue_tail(
    hash: &mut Option<HashWorkspace>,
    ids: &mut DeviceBuf,
    weights: &mut DeviceBuf,
    branch: &mut DeviceBuf,
    output: &mut ProBf16Activation,
    hidden: &DeviceBuf,
    residual: &DeviceBuf,
    post: &DeviceBuf,
    mix: &DeviceBuf,
    shared: Option<(&mut SharedWorkspace, &ProDeepGemmContext)>,
    fork: Option<(&CaptureFork, &SideStream)>,
    ffn: &ProFfnBoundary,
    runtime: &mut ProMegaMoeRuntime,
    layer: &ProMegaMoeLayer,
    stream: *mut std::ffi::c_void,
) -> Result<()> {
    if let Some(hash) = hash {
        unsafe {
            ffn.router.enqueue_b32_hash_graph(
                hidden, &hash.tokens, &mut hash.logits, ids, weights,
                &mut hash.proof, &mut hash.invalid, None, stream,
            )?;
        }
    }
    unsafe {
        enqueue_tail_routes(ids, weights, branch, output, hidden, residual, post, mix, shared,
                            fork, ffn, runtime, layer, stream)
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn enqueue_tail_routes(
    ids: &DeviceBuf,
    weights: &DeviceBuf,
    branch: &mut DeviceBuf,
    output: &mut ProBf16Activation,
    hidden: &DeviceBuf,
    residual: &DeviceBuf,
    post: &DeviceBuf,
    mix: &DeviceBuf,
    shared: Option<(&mut SharedWorkspace, &ProDeepGemmContext)>,
    fork: Option<(&CaptureFork, &SideStream)>,
    ffn: &ProFfnBoundary,
    runtime: &mut ProMegaMoeRuntime,
    layer: &ProMegaMoeLayer,
    stream: *mut c_void,
) -> Result<()> {
    unsafe {
        enqueue_tail_branches(ids, weights, branch, hidden, shared, fork, ffn, runtime, layer, stream)?;
        ig_kernels::mhc_post_on_stream(
            &mut output.data, branch, residual, post, mix,
            output.rows as u32, FFN_HIDDEN as u32, stream,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
unsafe fn enqueue_tail_branches(
    ids: &DeviceBuf,
    weights: &DeviceBuf,
    branch: &mut DeviceBuf,
    hidden: &DeviceBuf,
    shared: Option<(&mut SharedWorkspace, &ProDeepGemmContext)>,
    fork: Option<(&CaptureFork, &SideStream)>,
    ffn: &ProFfnBoundary,
    runtime: &mut ProMegaMoeRuntime,
    layer: &ProMegaMoeLayer,
    stream: *mut c_void,
) -> Result<()> {
    let rows = hidden.bytes() / (FFN_HIDDEN * 2);
    if !crate::pro_schedule::graph_ffn_rows_supported(rows) {
        return Err("Pro graph FFN requires a physical decode bucket".into());
    }
    let inputs = ProFfnPackedInputs {
        logical_rows: rows,
        device: ffn.owner.device,
        hidden_bf16: hidden,
        expert_ids_i32: ids,
        route_weights_f32: weights,
    };
    if let Some((shared, context)) = shared {
        let Some(SharedWeights::Upstream { operators, .. }) = &ffn.shared_weights else {
            return Err("Pro B32 graph lost the independent shared operator owner".into());
        };
        if let Some((fork, main)) = fork {
            if stream != main.raw() {
                return Err("Pro W4A4 graph fork changed its origin stream".into());
            }
            check_fork_capture(main.capture_id()?, fork.routed_stream.capture_id()?)?;
            run_fork_join(
                |edge| fork.dependency(main, edge),
                || unsafe { shared.enqueue(ffn, context, hidden, stream) },
                || unsafe { runtime.enqueue_packed_on(layer, inputs, branch, fork.routed_stream.raw()) },
            )?;
        } else {
            // Eager, including warmup, uses the ordered branch sequence.
            unsafe {
                shared.enqueue(ffn, context, hidden, stream)?;
                runtime.enqueue_packed_on(layer, inputs, branch, stream)?;
            }
        }
        unsafe {
            operators.enqueue_graph_add(shared.add, ffn.owner.device, branch, &shared.output, stream)?;
        }
    } else {
        debug_assert!(fork.is_none());
        unsafe { runtime.enqueue_packed_on(layer, inputs, branch, stream)?; }
    }
    Ok(())
}

/// The executable graph drops before its resident spans and side stream.
pub(in super::super) struct ProFfnTailGraph<'a> {
    graph: ResidentFlashMlaV4Graph,
    workspace: TailWorkspace,
    _capture_fork: Option<CaptureFork>,
    stream: SideStream,
    ffn: &'a ProFfnBoundary,
    // No caller may reuse or shut down the symmetric session while this
    // qualification graph is alive. Model-wide capture must own it outside.
    _runtime: &'a mut ProMegaMoeRuntime,
    _context: &'a ProDeepGemmContext,
    _layer: &'a ProMegaMoeLayer,
}

impl<'a> ProFfnTailGraph<'a> {
    /// All EP8 peers must use the same layer, phase and scratch plan. The
    /// barrier is owned by the caller and runs before each warmup and capture.
    pub(in super::super) fn capture(
        ffn: &'a ProFfnBoundary,
        bridge: &'a FlashMlaV4Bridge,
        context: &'a ProDeepGemmContext,
        runtime: &'a mut ProMegaMoeRuntime,
        layer: &'a ProMegaMoeLayer,
        prepared: &ProFfnPackedPrepared<'_>,
        tokens: Option<&[i32]>,
        mut barrier: impl FnMut() -> Result<()>,
    ) -> Result<Self> {
        if ffn.layer != OFFICIAL_LAYER {
            return Err("Pro FFN graph tail requires official layer 2".into());
        }
        let shared = match (runtime.output_kind(), &ffn.shared_weights) {
            (ProFfnPackedOutput::RoutedAndShared, None) => None,
            (ProFfnPackedOutput::RoutedOnly, Some(SharedWeights::Upstream { operators, .. }))
                if runtime.uses_upstream_shared() && tokens.is_none() => Some(operators),
            _ => return Err("Pro B32 FFN graph rejects an unfused or unqualified shared mode".into()),
        };
        let owner = &ffn.owner;
        if tokens.is_some() {
            ffn.router.warm_b32_hash_graph()?;
        }
        // The serial eager controls are drained before this diagnostic uses
        // the process-wide cuBLASLt workspace through graph destruction.
        let mut workspace = TailWorkspace::allocate(owner, tokens.is_some(), shared, ROWS)?;
        let stream = SideStream::new()?;
        let capture_fork = shared.map(|_| CaptureFork::new()).transpose()?;
        workspace.stage(ffn, prepared, tokens)?;
        for _ in 0..2 {
            barrier()?;
            let launched = unsafe { workspace.enqueue(ffn, context, runtime, layer, stream.raw(), None) };
            drain_or_abort(&stream);
            launched?;
        }
        barrier()?;
        let graph = unsafe {
            bridge.capture_block(owner.device, stream.raw(), |origin| {
                workspace.enqueue(
                    ffn, context, runtime, layer, origin,
                    capture_fork.as_ref().map(|fork| (fork, &stream)),
                )
            })
        }?;
        Ok(Self {
            graph, workspace, _capture_fork: capture_fork, stream, ffn,
            _runtime: runtime, _context: context, _layer: layer,
        })
    }

    pub(in super::super) fn combined_branch_exact(&self, expected: &[u8]) -> Result<bool> {
        self.workspace.output.owner.check()?;
        if self.workspace.shared.is_none() || expected.len() != HIDDEN_BYTES {
            return Err("Pro graph shared branch proof requires its exact B32 BF16 image".into());
        }
        let mut actual = vec![0; HIDDEN_BYTES];
        self.workspace.branch.read(0, &mut actual)?;
        Ok(actual == expected)
    }

    /// The caller admits a matching all-rank replay after updating the inputs.
    pub(in super::super) fn replay(
        &mut self,
        prepared: &ProFfnPackedPrepared<'_>,
        tokens: Option<&[i32]>,
        barrier: impl FnOnce() -> Result<()>,
    ) -> Result<(&ProBf16Activation, bool)> {
        self.workspace.stage(self.ffn, prepared, tokens)?;
        barrier()?;
        let launched = unsafe { self.graph.replay() };
        drain_or_abort(&self.stream);
        launched?;
        Ok((&self.workspace.output, self.workspace.hash_exact(prepared)?))
    }
}

fn drain_or_abort(stream: &SideStream) {
    if let Err(error) = stream.synchronize() {
        eprintln!("Pro FFN graph tail stream could not drain: {error}");
        std::process::abort();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn w4a4_capture_reuses_the_routed_stream_across_layers() {
        assert!(check_fork_capture(Some(11), None).is_ok());
        assert!(check_fork_capture(Some(11), Some(11)).is_ok());
        assert!(check_fork_capture(Some(11), Some(12)).is_err());
        assert!(check_fork_capture(None, Some(11)).is_err());
    }

    #[test]
    fn w4a4_capture_fork_joins_before_post_or_failure() {
        use std::cell::RefCell;
        for fail in [None, Some("shared_main"), Some("routed_side")] {
            let result = RefCell::new(Vec::new());
            let work = |name| {
                result.borrow_mut().push(name);
                if fail == Some(name) {
                    Err("test branch enqueue failed".into())
                } else {
                    Ok(())
                }
            };
            let capture = run_fork_join(
                |edge| work(match edge {
                    ForkDependency::RecordMain => "record_main",
                    ForkDependency::WaitRouted => "wait_routed",
                    ForkDependency::RecordRouted => "record_routed",
                    ForkDependency::WaitMain => "wait_main",
                }),
                || work("shared_main"), || work("routed_side"),
            );
            if capture.is_ok() {
                work("combine_main").unwrap();
            }
            assert_eq!(capture.is_err(), fail.is_some());
            match fail {
                None => assert_eq!(*result.borrow(), [
                    "record_main", "wait_routed", "shared_main", "routed_side",
                    "record_routed", "wait_main", "combine_main"]),
                Some("shared_main") => assert_eq!(*result.borrow(), [
                    "record_main", "wait_routed", "shared_main", "record_routed", "wait_main"]),
                Some(_) => assert_eq!(*result.borrow(), [
                    "record_main", "wait_routed", "shared_main", "routed_side",
                    "record_routed", "wait_main"]),
            }
        }
    }

    #[test]
    fn b32_resident_score_rejects_padding_and_invalid_weights() {
        let mut ids = [0_u8; ROUTE_BYTES];
        let mut weights = [0_u8; ROUTE_BYTES];
        assert!(check_resident_score_routes(&ids, &weights, ROWS).is_ok());
        weights[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(check_resident_score_routes(&ids, &weights, ROWS).is_err());
        weights[..4].copy_from_slice(&2.5_f32.to_le_bytes());
        ids[..4].copy_from_slice(&(-1_i32).to_le_bytes());
        assert!(check_resident_score_routes(&ids, &weights, ROWS).is_err());
    }

    #[test]
    fn padded_b32_score_accepts_only_inert_tail_routes() {
        let mut ids = [0_u8; ROUTE_BYTES];
        let mut weights = [0_u8; ROUTE_BYTES];
        for id in ids[31 * FFN_ROUTES * 4..].chunks_exact_mut(4) {
            id.copy_from_slice(&(-1_i32).to_le_bytes());
        }
        assert!(check_resident_score_routes(&ids, &weights, 31).is_ok());
        assert!(check_resident_score_routes(&ids, &weights, 32).is_err());
        assert!(check_resident_score_routes(&[-1_i8 as u8; ROUTE_BYTES], &weights, 0).is_ok());
        weights[ROUTE_BYTES - 4..].copy_from_slice(&1_f32.to_le_bytes());
        assert!(check_resident_score_routes(&ids, &weights, 31).is_err());
    }

    #[test]
    fn packed_b32_graph_tail_keeps_qualified_logical_extents() {
        assert_eq!(packed_buffer_bytes(ROWS).unwrap(), [HIDDEN_BYTES, ROUTE_BYTES, ROUTE_BYTES]);
        assert_eq!(ROWS * HC_WIDTH * 2, 1_835_008);
        assert_eq!(shared_fp8_bytes(32, FFN_HIDDEN), (229_376, 1_792));
        assert_eq!(shared_fp8_bytes(32, SHARED_INTERMEDIATE), (98_304, 768));
        for rows in [1, 2] {
            assert_eq!(shared_fp8_bytes(rows, FFN_HIDDEN), (rows * FFN_HIDDEN, 224));
            assert_eq!(shared_fp8_bytes(rows, SHARED_INTERMEDIATE), (rows * SHARED_INTERMEDIATE, 96));
        }
    }
}
