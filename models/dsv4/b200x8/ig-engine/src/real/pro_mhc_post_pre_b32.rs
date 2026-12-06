//! The pinned B32 TileLang post/pre boundaries between attention and FFN.
use super::pro_block_ffn::BorrowedFfnTail;
use super::pro_flashmla_v4_bridge::{FlashMlaV4Bridge, ResidentFlashMlaV4Graph};
use super::pro_megamoe_abi::{checked, verified_elf, ErrorFn, Library};
use super::{
    DeviceBuf, ProBf16Activation, ProCheckpoint, ProDeepGemmContext, ProFfnBoundary,
    ProFp8Activation, ProHcContext, ProHcRole, ProMegaMoeLayer, ProMegaMoeRuntime, ProOperatorOwner,
    ProPackedArtifact, ProPrefixAttention, ProRank, Result,
};
use ig_kernels::SideStream;
use std::rc::Rc;
use std::{
    ffi::{c_char, c_int, c_void},
    ptr::{null_mut, NonNull},
    sync::Arc,
};

const ROWS: usize = 32;
const HIDDEN: usize = 7168;
const HC: usize = 4;
const MIXES: usize = 24;
const SPLITS: usize = 4;
struct GraphExtents {
    rows: usize,
    hidden: usize,
    residual: usize,
    post: usize,
    comb: usize,
    partials: usize,
    squares: usize,
}

impl GraphExtents {
    fn new(rows: usize) -> Result<Self> {
        // R2 D-4a-3: 64-row gates feed the verify64 boundary only.
        if !crate::pro_schedule::graph_attention_rows_supported(rows) {
            return Err("mHC post/pre requires a physical decode bucket".into());
        }
        let hidden = rows * HIDDEN * 2;
        let post = rows * HC * 4;
        Ok(Self { rows, hidden, residual: hidden * HC, post, comb: post * HC,
                  partials: SPLITS * rows * MIXES * 4, squares: SPLITS * rows * 4 })
    }
}

/// The checkpoint compression of `layer`; the NextN layer (61) is SWA-only.
fn layer_compression(source: &ProCheckpoint, layer: usize) -> Option<u32> {
    crate::real::pro_native::layer_compress_ratio(&source.config, layer)
}

pub(super) fn check_layer(layer: usize, compression: usize) -> Result<()> {
    // R2 D-3d: the NextN layer (61) is SWA-only.
    let nextn = layer == crate::real::pro_native::PRO_NEXTN_LAYER && compression == 0;
    if !nextn && (layer >= crate::PRO_LAYERS || !matches!(compression, 4 | 128)) {
        return Err("B32 fused mHC join requires a Pro C4 or C128 main layer or the SWA NextN layer".into());
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Layer {
    index: usize,
    compression: usize,
}

impl Layer {
    fn new(source: &ProCheckpoint, index: usize, compression: usize) -> Result<Self> {
        let actual = layer_compression(source, index);
        if actual != Some(compression as u32) {
            return Err("B32 mHC compression must match the checkpoint layer".into());
        }
        check_layer(index, compression)?;
        Ok(Self { index, compression })
    }
}

fn next_read(role: ProHcRole) -> Option<ProHcRole> {
    match role {
        ProHcRole::Attention(layer) if layer < crate::PRO_LAYERS
            || layer == crate::real::pro_native::PRO_NEXTN_LAYER => Some(ProHcRole::Ffn(layer)),
        ProHcRole::Ffn(layer) if layer < crate::PRO_LAYERS - 1 => Some(ProHcRole::Attention(layer + 1)),
        _ => None,
    }
}

enum GateBuffers {
    Owned([DeviceBuf; 3]),
    Resident {
        spans: [Span; 3],
        stream: *mut c_void,
    },
}

pub(super) struct PostInputs<'a> {
    pub(super) source: &'a Arc<ProCheckpoint>,
    pub(super) rank: ProRank,
    pub(super) device: i32,
    layer: Layer,
    role: ProHcRole,
    extents: GraphExtents,
    buffers: GateBuffers,
}

impl<'a> PostInputs<'a> {
    pub(super) fn staged(
        source: &'a Arc<ProCheckpoint>,
        rank: ProRank,
        device: i32,
        layer: usize,
        compression: usize,
        buffers: [DeviceBuf; 3],
    ) -> Result<Self> {
        Ok(Self {
            source,
            rank,
            device,
            layer: Layer::new(source, layer, compression)?,
            role: ProHcRole::Attention(layer),
            extents: GraphExtents::new(ROWS)?,
            buffers: GateBuffers::Owned(buffers),
        })
    }

    /// # Safety
    /// The caller retains these allocations at their original addresses
    /// through plan/graph destruction. Only the bound stream may overwrite
    /// the gates and residual, ordered before the post/pre reads.
    pub(super) unsafe fn resident(
        source: &'a Arc<ProCheckpoint>,
        rank: ProRank,
        device: i32,
        role: ProHcRole,
        residual: &DeviceBuf,
        post: &DeviceBuf,
        comb: &DeviceBuf,
        stream: *mut c_void,
    ) -> Result<Self> {
        let layer = match role {
            ProHcRole::Attention(layer) | ProHcRole::Ffn(layer) => layer,
            ProHcRole::Head | ProHcRole::NextnHead => return Err("B32 post/pre requires sublayer gates".into()),
        };
        if stream.addr() <= 2 {
            return Err("B32 mHC resident needs an explicit owner stream".into());
        }
        let compression = layer_compression(source, layer).ok_or("B32 mHC producer layer is outside the checkpoint")?;
        let extents = GraphExtents::new(residual.bytes() / (HIDDEN * HC * 2))?;
        let spans = Self::input_spans(&extents, residual, post, comb, device)?;
        Ok(Self {
            source,
            rank,
            device,
            layer: Layer::new(source, layer, compression as usize)?,
            role,
            buffers: GateBuffers::Resident {
                spans,
                stream,
            },
            extents,
        })
    }

    pub(super) fn matches_layer(&self, source: &ProCheckpoint, layer: usize) -> Result<()> {
        if Layer::new(source, layer, self.layer.compression)? != self.layer
            || self.role != ProHcRole::Attention(layer)
        {
            return Err("B32 mHC attention and FFN layer differ".into());
        }
        Ok(())
    }

    fn spans(&self, stream: *mut c_void) -> Result<[Span; 3]> {
        match &self.buffers {
            GateBuffers::Owned([residual, post, comb]) => {
                Self::input_spans(&self.extents, residual, post, comb, self.device)
            }
            GateBuffers::Resident {
                spans,
                stream: owner,
            } if *owner == stream => Ok(*spans),
            GateBuffers::Resident { .. } => {
                Err("B32 mHC resident producer and consumer streams differ".into())
            }
        }
    }

    fn input_spans(
        extents: &GraphExtents,
        residual: &DeviceBuf,
        post: &DeviceBuf,
        comb: &DeviceBuf,
        device: i32,
    ) -> Result<[Span; 3]> {
        Ok([
            Span::input(residual, extents.residual, device)?,
            Span::input(post, extents.post, device)?,
            Span::input(comb, extents.comb, device)?,
        ])
    }
}

pub(super) struct Weights<'a> {
    hc: &'a ProHcContext,
    original_norm: DeviceBuf,
    owner: &'a ProOperatorOwner,
    source: &'a Arc<ProCheckpoint>,
    rank: ProRank,
    layer: Layer,
}

impl<'a> Weights<'a> {
    pub(super) fn into_original_norm(self) -> DeviceBuf {
        self.original_norm
    }

    pub(super) fn new(
        hc: &'a ProHcContext,
        original_norm: DeviceBuf,
        owner: &'a ProOperatorOwner,
        source: &'a Arc<ProCheckpoint>,
        rank: ProRank,
        producer: &PostInputs<'_>,
    ) -> Result<Self> {
        owner.check()?;
        let params = hc.params();
        let role = hc.role();
        let layer = match role {
            ProHcRole::Attention(layer) | ProHcRole::Ffn(layer) => layer,
            ProHcRole::Head | ProHcRole::NextnHead => return Err("B32 post/pre requires sublayer weights".into()),
        };
        let compression = layer_compression(source, layer).ok_or("B32 mHC consumer layer is outside the checkpoint")?;
        if params.norm_eps != 1e-6
            || params.hc_eps != 1e-6
            || params.hc_iters != 20
            || source
                .config
                .raw
                .get("hc_pre_from_prev_sublayer")
                .is_some_and(|value| value.as_bool() != Some(false))
            || next_read(producer.role) != Some(role)
            || producer.rank != rank
            || producer.device != owner.device
            || !Arc::ptr_eq(producer.source, source)
        {
            return Err("B32 TileLang mHC compile-time model scalars differ".into());
        }
        Ok(Self {
            hc,
            original_norm,
            owner,
            source,
            rank,
            layer: Layer::new(source, layer, compression as usize)?,
        })
    }
}

pub(super) struct Destinations<'a> {
    pub(super) residual: &'a mut DeviceBuf,
    pub(super) post: &'a mut DeviceBuf,
    pub(super) comb: &'a mut DeviceBuf,
    pub(super) hidden: &'a mut DeviceBuf,
}

pub(super) struct FfnInputs<'a> {
    owner: &'a ProOperatorOwner,
    source: &'a Arc<ProCheckpoint>,
    rank: ProRank,
    layer: usize,
    stream: *mut c_void,
    pub(super) residual: &'a DeviceBuf,
    pub(super) post: &'a DeviceBuf,
    pub(super) comb: &'a DeviceBuf,
    pub(super) hidden: &'a DeviceBuf,
}

impl FfnInputs<'_> {
    pub(super) fn check_owner(
        &self,
        owner: &ProOperatorOwner,
        source: &Arc<ProCheckpoint>,
        rank: ProRank,
        layer: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        owner.check()?;
        self.owner.check()?;
        if owner.device != self.owner.device
            || rank != self.rank
            || layer != self.layer
            || !Arc::ptr_eq(source, self.source)
            || stream != self.stream
        {
            return Err("B32 mHC and FFN consumers must share model and stream owners".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub struct Artifacts<'a> {
    pub bridge: ProPackedArtifact<'a>,
    pub tvm_runtime: ProPackedArtifact<'a>,
    pub post_pre: ProPackedArtifact<'a>,
    pub learned_norm: ProPackedArtifact<'a>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Span {
    pointer: *const c_void,
    bytes: u64,
}

impl Span {
    fn input(buf: &DeviceBuf, bytes: usize, device: i32) -> Result<Self> {
        if buf.ptr().is_null() || buf.bytes() != bytes || buf.is_pinned() || buf.device() != device
        {
            return Err("B32 mHC needs exact resident DLTensor extents".into());
        }
        Ok(Self {
            pointer: buf.ptr(),
            bytes: bytes as u64,
        })
    }

    fn disjoint(self, other: Self) -> bool {
        let start = self.pointer.addr();
        let other_start = other.pointer.addr();
        match (
            start.checked_add(self.bytes as usize),
            other_start.checked_add(other.bytes as usize),
        ) {
            (Some(end), Some(other_end)) => end <= other_start || other_end <= start,
            _ => false,
        }
    }

    fn output(buf: &mut DeviceBuf, bytes: usize, device: i32) -> Result<Self> {
        let view = Self::input(buf, bytes, device)?;
        // Derive the raw writer address from an exclusive borrow.
        Ok(Self {
            pointer: buf.ptr_mut().cast_const(),
            ..view
        })
    }
}

type Open = unsafe extern "C" fn(
    *mut *mut c_void,
    c_int,
    *const c_char,
    *const c_char,
    *const c_char,
    *const [Span; 4],
    *const [Span; 10],
) -> c_int;
type OpenRows = unsafe extern "C" fn(
    *mut *mut c_void, c_int, c_int, *const c_char, *const c_char, *const c_char,
    *const [Span; 4], *const [Span; 10],
) -> c_int;
type Enqueue = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type Close = unsafe extern "C" fn(*mut c_void) -> c_int;

/// All addresses are retained for the plan lifetime. The enclosing capture
/// must destroy its executable before releasing the plan.
pub(super) struct ProMhcPostPreB32<'a> {
    device_plan: B32PostPrePlan,
    weights: &'a Weights<'a>,
    _gates: &'a PostInputs<'a>,
    branch: &'a mut DeviceBuf,
    destinations: Option<Destinations<'a>>,
}

/// Native plan and its scratch outlive the temporary capture-time views.
pub(super) struct B32PostPrePlan {
    kernel: PlanKernel,
    stream: Rc<SideStream>,
    owner: ProOperatorOwner,
}

enum PlanKernel {
    /// The <=32-row FMA-fused post/pre (n_splits = 4).
    Native {
        handle: NonNull<c_void>,
        enqueue: Enqueue,
        close: Close,
        error: ErrorFn,
        _scratch: [DeviceBuf; 2],
        _library: Library,
    },
    /// R2 D-4a-3: SGLang's >32-row boundary on 64 rows.
    Verify64(Verify64Call),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct V64Weights {
    function: Span,
    scale: Span,
    base: Span,
    norm: Span,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct V64Destinations {
    partial_mix: Span,
    partial_squares: Span,
    next_post: Span,
    next_comb: Span,
    hidden: Span,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct V64PostInputs {
    previous_comb: Span,
    previous_residual: Span,
    previous_post: Span,
    branch: Span,
}

type V64Open = unsafe extern "C" fn(
    *mut *mut c_void, c_int, *const c_char, *const c_char, *const c_char, *const c_void, u64,
) -> c_int;
type V64OpenRows = unsafe extern "C" fn(
    *mut *mut c_void, u32, c_int, *const c_char, *const c_char, *const c_char, *const c_void, u64,
) -> c_int;
type V64PostPre = unsafe extern "C" fn(
    *mut c_void, *const V64Weights, *const V64PostInputs, *const Span, *const V64Destinations, *mut c_void,
) -> c_int;
type V64Close = unsafe extern "C" fn(*mut c_void);

/// The verify graph's rows and SGLang's split count for them: 112 at 64 rows,
/// 74 at 128 (R3 9.38; `min(SMs / ceil(rows / 64), k / 256)`).
const V64_ROWS: usize = crate::pro_schedule::MTP_VERIFY_GRAPH_ROWS;
const V64_SPLITS: usize = if V64_ROWS == 64 { 112 } else { 74 };

/// R2 D-4a-3: SGLang's large-batch mHC boundary (`libnative-pro-mhc-verify64.so`:
/// TileLang mhc_post + DeepGEMM tf32 hc prenorm 112 splits + TileLang
/// mhc_pre_big_fuse_with_norm 112 splits, as SGLang selects above 32 rows).
/// One plan per rank serves every boundary on its owner stream; the split
/// partials are shared because the boundaries run in stream order.
pub(super) struct Verify64Mhc {
    handle: NonNull<c_void>,
    post_pre: V64PostPre,
    close: V64Close,
    error: ErrorFn,
    partial_mix: DeviceBuf,
    partial_squares: DeviceBuf,
    stream: Rc<SideStream>,
    owner: ProOperatorOwner,
    _library: Library,
}

impl Verify64Mhc {
    /// Open from the D-4a manifest's mHC group; `tvm_runtime` is the TileLang
    /// runtime the B32 mHC modules already load (the same pinned build).
    pub(super) fn open(
        owner: &ProOperatorOwner,
        manifest: &crate::real::pro_d4a::D4aManifest,
        tvm_runtime: ProPackedArtifact<'_>,
        stream: &Rc<SideStream>,
    ) -> Result<Rc<Self>> {
        owner.check()?;
        if stream.raw().addr() <= 2 || stream.capture_status() != 0 || ig_kernels::capture_status() != 0 {
            return Err("verify64 mHC opens on an explicit stream outside capture".into());
        }
        let cstring = |path: std::path::PathBuf| -> Result<std::ffi::CString> {
            Ok(std::ffi::CString::new(path.into_os_string().into_encoded_bytes())?)
        };
        let bridge = cstring(manifest.verified("mhc/libnative-pro-mhc-verify64.so")?)?;
        let post = cstring(manifest.verified("mhc/mhc_post_tilelang.so")?)?;
        let pre = cstring(manifest.verified(&format!("mhc/mhc_pre_big_fuse_with_norm_tilelang-s{V64_SPLITS}.so"))?)?;
        let cubin = std::fs::read(manifest.verified(&format!("mhc/tf32_hc_prenorm_gemm-s{V64_SPLITS}.cubin"))?)?;
        let runtime = verified_elf(tvm_runtime.path, tvm_runtime.sha256)?;
        let library = Library::open(&bridge)?;
        // The two-lane graph keeps the sealed 64-row entry; more lanes need a bridge with the
        // row-count entry (R3 9.38).
        let open_rows: Option<V64OpenRows> = (V64_ROWS != 64)
            .then(|| unsafe { library.symbol(c"ig_pro_mhc_v64_open_rows") }).transpose()?;
        let open: V64Open = unsafe { library.symbol(c"ds_pro_mhc_v64_open")? };
        let post_pre: V64PostPre = unsafe { library.symbol(c"ds_pro_mhc_v64_post_pre")? };
        let close: V64Close = unsafe { library.symbol(c"ds_pro_mhc_v64_close")? };
        let error: ErrorFn = unsafe { library.symbol(c"ds_pro_mhc_v64_last_error")? };
        let mix_bytes = V64_SPLITS * V64_ROWS * MIXES * 4;
        let square_bytes = V64_SPLITS * V64_ROWS * 4;
        owner.budget((mix_bytes + square_bytes) as u64)?;
        let partial_mix = DeviceBuf::alloc(mix_bytes)?;
        let partial_squares = DeviceBuf::alloc(square_bytes)?;
        let mut handle = null_mut();
        checked(
            unsafe {
                match open_rows {
                    Some(open_rows) => open_rows(&mut handle, V64_ROWS as u32, owner.device, runtime.as_ptr(),
                        post.as_ptr(), pre.as_ptr(), cubin.as_ptr().cast(), cubin.len() as u64),
                    None => open(&mut handle, owner.device, runtime.as_ptr(), post.as_ptr(), pre.as_ptr(),
                        cubin.as_ptr().cast(), cubin.len() as u64),
                }
            },
            error,
            "open verify64 mHC",
        )?;
        Ok(Rc::new(Self {
            handle: NonNull::new(handle).ok_or("verify64 mHC open returned no plan")?,
            post_pre,
            close,
            error,
            partial_mix,
            partial_squares,
            stream: Rc::clone(stream),
            owner: owner.child(),
            _library: library,
        }))
    }
}

impl Drop for Verify64Mhc {
    fn drop(&mut self) {
        if self.stream.capture_status() != 0 || self.stream.synchronize().is_err() {
            eprintln!("verify64 mHC owner stream could not drain before close");
            std::process::abort();
        }
        unsafe { (self.close)(self.handle.as_ptr()) };
    }
}

/// One verify64 boundary's fixed spans.
struct Verify64Call {
    mhc: Rc<Verify64Mhc>,
    weights: V64Weights,
    post: V64PostInputs,
    residual: Span,
    destinations: V64Destinations,
}

impl<'a> ProMhcPostPreB32<'a> {
    /// Bind outside capture after all owners have reserved their fixed spans.
    pub(super) fn bind(
        weights: &'a Weights<'a>,
        gates: &'a PostInputs<'a>,
        branch: &'a mut DeviceBuf,
        mut destinations: Destinations<'a>,
        artifacts: Artifacts<'_>,
        stream: &Rc<SideStream>,
    ) -> Result<Self> {
        if !matches!(weights.hc.role(), ProHcRole::Ffn(_)) {
            return Err("B32 attention-to-FFN binding requires FFN controls".into());
        }
        let spans = Self::destination_spans(&gates.extents, &mut destinations, weights.owner.device)?;
        let mut plan = Self::open(weights, gates, branch, spans, artifacts, stream)?;
        plan.destinations = Some(destinations);
        Ok(plan)
    }

    /// Bind the next attention's already allocated stream buffers.
    ///
    /// # Safety
    /// Retain their original allocations until this plan and the graph are
    /// destroyed. The following attention consumes them on the same stream.
    pub(super) unsafe fn bind_next_attention(
        weights: &'a Weights<'a>,
        gates: &'a PostInputs<'a>,
        branch: &'a mut DeviceBuf,
        mut destinations: Destinations<'_>,
        artifacts: Artifacts<'_>,
        stream: &Rc<SideStream>,
    ) -> Result<Self> {
        if !matches!(weights.hc.role(), ProHcRole::Attention(_)) {
            return Err("B32 FFN-to-attention binding requires attention controls".into());
        }
        let spans = Self::destination_spans(&gates.extents, &mut destinations, weights.owner.device)?;
        Self::open(weights, gates, branch, spans, artifacts, stream)
    }

    /// R2 D-4a-3: [`Self::bind`] as one 64-row verify64 boundary.
    pub(super) fn bind_verify64(
        weights: &'a Weights<'a>,
        gates: &'a PostInputs<'a>,
        branch: &'a mut DeviceBuf,
        mut destinations: Destinations<'a>,
        mhc: &Rc<Verify64Mhc>,
        stream: &Rc<SideStream>,
    ) -> Result<Self> {
        if !matches!(weights.hc.role(), ProHcRole::Ffn(_)) {
            return Err("B32 attention-to-FFN binding requires FFN controls".into());
        }
        let spans = Self::destination_spans(&gates.extents, &mut destinations, weights.owner.device)?;
        let mut plan = Self::open_verify64(weights, gates, branch, spans, mhc, stream)?;
        plan.destinations = Some(destinations);
        Ok(plan)
    }

    /// R2 D-4a-3: [`Self::bind_next_attention`] as one 64-row verify64 boundary.
    ///
    /// # Safety
    /// As [`Self::bind_next_attention`].
    pub(super) unsafe fn bind_next_attention_verify64(
        weights: &'a Weights<'a>,
        gates: &'a PostInputs<'a>,
        branch: &'a mut DeviceBuf,
        mut destinations: Destinations<'_>,
        mhc: &Rc<Verify64Mhc>,
        stream: &Rc<SideStream>,
    ) -> Result<Self> {
        if !matches!(weights.hc.role(), ProHcRole::Attention(_)) {
            return Err("B32 FFN-to-attention binding requires attention controls".into());
        }
        let spans = Self::destination_spans(&gates.extents, &mut destinations, weights.owner.device)?;
        Self::open_verify64(weights, gates, branch, spans, mhc, stream)
    }

    fn open_verify64(
        weights: &'a Weights<'a>,
        gates: &'a PostInputs<'a>,
        branch: &'a mut DeviceBuf,
        [next_residual, next_post, next_comb, next_hidden]: [Span; 4],
        mhc: &Rc<Verify64Mhc>,
        stream: &Rc<SideStream>,
    ) -> Result<Self> {
        weights.owner.check()?;
        mhc.owner.check()?;
        let device = weights.owner.device;
        let extents = &gates.extents;
        if extents.rows != V64_ROWS || stream.raw() != mhc.stream.raw() || mhc.owner.device != device
            || stream.capture_status() != 0 || ig_kernels::capture_status() != 0
            || gates.device != device
            || gates.rank != weights.rank
            || next_read(gates.role) != Some(weights.hc.role())
            || !Arc::ptr_eq(gates.source, weights.source)
        {
            return Err("verify64 mHC bind requires 64-row gates, its owner stream and matching layer owners".into());
        }
        let [residual, post, comb] = gates.spans(stream.raw())?;
        let call = Verify64Call {
            mhc: Rc::clone(mhc),
            weights: V64Weights {
                function: Span::input(weights.hc.function().buffer(), MIXES * HC * HIDDEN * 4, device)?,
                scale: Span::input(weights.hc.scale_buffer(), 3 * 4, device)?,
                base: Span::input(weights.hc.base_buffer(), MIXES * 4, device)?,
                norm: Span::input(&weights.original_norm, HIDDEN * 2, device)?,
            },
            post: V64PostInputs {
                previous_comb: comb,
                previous_residual: residual,
                previous_post: post,
                branch: Span::input(branch, extents.hidden, device)?,
            },
            residual: next_residual,
            destinations: V64Destinations {
                partial_mix: Span::input(&mhc.partial_mix, V64_SPLITS * V64_ROWS * MIXES * 4, device)?,
                partial_squares: Span::input(&mhc.partial_squares, V64_SPLITS * V64_ROWS * 4, device)?,
                next_post,
                next_comb,
                hidden: next_hidden,
            },
        };
        Ok(Self {
            device_plan: B32PostPrePlan {
                kernel: PlanKernel::Verify64(call),
                stream: Rc::clone(stream),
                owner: weights.owner.child(),
            },
            weights,
            _gates: gates,
            branch,
            destinations: None,
        })
    }

    fn destination_spans(extents: &GraphExtents, destinations: &mut Destinations<'_>, device: i32) -> Result<[Span; 4]> {
        Ok([
            Span::output(destinations.residual, extents.residual, device)?,
            Span::output(destinations.post, extents.post, device)?,
            Span::output(destinations.comb, extents.comb, device)?,
            Span::output(destinations.hidden, extents.hidden, device)?,
        ])
    }

    fn open(
        weights: &'a Weights<'a>,
        gates: &'a PostInputs<'a>,
        branch: &'a mut DeviceBuf,
        [next_residual, next_post, next_comb, next_hidden]: [Span; 4],
        artifacts: Artifacts<'_>,
        stream: &Rc<SideStream>,
    ) -> Result<Self> {
        weights.owner.check()?;
        let device = weights.owner.device;
        if stream.raw() as usize <= 2
            || stream.capture_status() != 0
            || ig_kernels::capture_status() != 0
            || gates.device != device
            || gates.rank != weights.rank
            || next_read(gates.role) != Some(weights.hc.role())
            || !Arc::ptr_eq(gates.source, weights.source)
        {
            return Err("B32 mHC bind requires one eager stream and matching layer owners".into());
        }
        let [residual, post, comb] = gates.spans(stream.raw())?;
        let learned = [
            Span::input(
                weights.hc.function().buffer(),
                MIXES * HC * HIDDEN * 4,
                device,
            )?,
            Span::input(weights.hc.scale_buffer(), 3 * 4, device)?,
            Span::input(weights.hc.base_buffer(), MIXES * 4, device)?,
            Span::input(&weights.original_norm, HIDDEN * 2, device)?,
        ];
        let extents = &gates.extents;
        weights.owner.budget((extents.partials + extents.squares) as u64)?;
        let mut partials = DeviceBuf::alloc(extents.partials)?;
        let mut squares = DeviceBuf::alloc(extents.squares)?;
        let buffers = [
            Span::input(branch, extents.hidden, device)?,
            residual,
            post,
            comb,
            Span::output(&mut partials, extents.partials, device)?,
            Span::output(&mut squares, extents.squares, device)?,
            next_residual, next_post, next_comb, next_hidden,
        ];
        for (index, span) in buffers.iter().copied().enumerate() {
            if buffers[..index].iter().any(|prior| !span.disjoint(*prior)) {
                return Err("B32 mHC resident write/read spans overlap".into());
            }
        }
        let verify = |asset: ProPackedArtifact<'_>| verified_elf(asset.path, asset.sha256);
        let bridge = verify(artifacts.bridge)?;
        let runtime = verify(artifacts.tvm_runtime)?;
        let post_pre = verify(artifacts.post_pre)?;
        let norm = verify(artifacts.learned_norm)?;
        let library = Library::open(&bridge)?;
        let enqueue = unsafe { library.symbol(c"ds_pro_mhc_b32_enqueue")? };
        let close = unsafe { library.symbol(c"ds_pro_mhc_b32_close")? };
        let error = unsafe { library.symbol(c"ds_pro_mhc_b32_last_error")? };
        let mut handle = null_mut();
        let status = unsafe {
            if extents.rows == ROWS {
                let open: Open = library.symbol(c"ds_pro_mhc_b32_open")?;
                open(&mut handle, device, runtime.as_ptr(), post_pre.as_ptr(),
                     norm.as_ptr(), &learned, &buffers)
            } else {
                let open: OpenRows = library.symbol(c"ds_pro_mhc_b32_open_rows")?;
                open(&mut handle, device, extents.rows as c_int, runtime.as_ptr(),
                     post_pre.as_ptr(), norm.as_ptr(), &learned, &buffers)
            }
        };
        checked(status, error, "open B32 mHC post/pre")?;
        Ok(Self {
            device_plan: B32PostPrePlan {
                kernel: PlanKernel::Native {
                    handle: NonNull::new(handle).ok_or("Missing B32 mHC native plan")?,
                    enqueue,
                    close,
                    error,
                    _scratch: [partials, squares],
                    _library: library,
                },
                stream: Rc::clone(stream),
                owner: weights.owner.child(),
            },
            weights,
            _gates: gates,
            branch,
            destinations: None,
        })
    }

    /// # Safety
    /// Write into this fixed allocation on the bound stream. The original
    /// allocation may not be replaced for the plan lifetime.
    pub(super) unsafe fn branch_for_wo_b(
        &mut self,
        source: &Arc<ProCheckpoint>,
        rank: ProRank,
        layer: usize,
        compression: usize,
        stream: *mut c_void,
    ) -> Result<&mut DeviceBuf> {
        self.check_stream(stream)?;
        if rank != self.weights.rank
            || (Layer { index: layer, compression }) != self._gates.layer
            || self._gates.role != ProHcRole::Attention(layer)
            || !Arc::ptr_eq(source, self.weights.source)
        {
            return Err("B32 mHC and WoB producers must share the model owner".into());
        }
        Ok(self.branch)
    }

    /// # Safety
    /// The caller writes this fixed branch on the bound stream before the
    /// next attention pre read and keeps all spans through graph destruction.
    pub(super) unsafe fn branch_for_ffn(
        &mut self,
        source: &Arc<ProCheckpoint>,
        rank: ProRank,
        layer: usize,
        stream: *mut c_void,
    ) -> Result<&mut DeviceBuf> {
        self.check_stream(stream)?;
        if rank != self.weights.rank || self._gates.role != ProHcRole::Ffn(layer)
            || !Arc::ptr_eq(source, self.weights.source)
        {
            return Err("B32 mHC and FFN producers must share the model owner".into());
        }
        Ok(self.branch)
    }

    /// # Safety
    /// The post producer and pre consumer are ordered on the bound stream. Every
    /// capture that borrows this plan is destroyed before dropping the plan.
    /// After a failed enqueue stop capturing/replaying and drain before use.
    pub(super) unsafe fn enqueue(&mut self, stream: *mut c_void) -> Result<()> {
        self.check_stream(stream)?;
        match &self.device_plan.kernel {
            PlanKernel::Native { handle, enqueue, error, .. } => checked(
                unsafe { enqueue(handle.as_ptr(), stream) },
                *error,
                "enqueue B32 mHC post/pre",
            ),
            PlanKernel::Verify64(call) => checked(
                unsafe {
                    (call.mhc.post_pre)(call.mhc.handle.as_ptr(), &call.weights, &call.post, &call.residual,
                        &call.destinations, stream)
                },
                call.mhc.error,
                "enqueue verify64 mHC post/pre",
            ),
        }
    }

    /// # Safety
    /// Use these GPU outputs only on the bound stream after enqueue, or after
    /// the bound stream drains. The caller keeps the capture alive separately.
    pub(super) unsafe fn ffn_inputs(&self, stream: *mut c_void) -> Result<FfnInputs<'_>> {
        self.check_stream(stream)?;
        let destinations = self.destinations.as_ref().ok_or(
            "B32 mHC FFN inputs require its own sublayer weights",
        )?;
        Ok(FfnInputs {
            owner: self.weights.owner,
            source: self.weights.source,
            rank: self.weights.rank,
            layer: self.weights.layer.index,
            stream,
            residual: destinations.residual,
            post: destinations.post,
            comb: destinations.comb,
            hidden: destinations.hidden,
        })
    }

    fn check_stream(&self, stream: *mut c_void) -> Result<()> {
        self.weights.owner.check()?;
        if stream != self.device_plan.stream.raw() {
            return Err("B32 mHC producer and consumer streams differ".into());
        }
        Ok(())
    }

    /// The capture owner keeps the original learned/gate/output spans alive.
    pub(super) fn into_device_plan(self) -> B32PostPrePlan {
        self.device_plan
    }
}

impl B32PostPrePlan {
    fn drain_or_abort(&self) {
        if let Err(error) = self.owner.check() {
            eprintln!("B32 mHC has lost its CUDA owner: {error}");
            std::process::abort();
        }
        if self.stream.capture_status() != 0 {
            eprintln!("B32 mHC owner stream cannot be drained during or after uncertain capture");
            std::process::abort();
        }
        if let Err(error) = self.stream.synchronize() {
            eprintln!("B32 mHC owner stream could not drain: {error}");
            std::process::abort();
        }
    }
}

impl Drop for B32PostPrePlan {
    fn drop(&mut self) {
        self.drain_or_abort();
        let PlanKernel::Native { handle, close, error, .. } = &self.kernel else { return };
        if let Err(error) = checked(
            unsafe { close(handle.as_ptr()) },
            *error,
            "close B32 mHC post/pre",
        ) {
            eprintln!("{error}");
            std::process::abort();
        }
    }
}

/// The staged activation and workspace borrows remain tied to the
/// executable. A graph covering the upstream producers can use the same
/// sequential enqueue after producing the encoding on the bound stream.
pub(super) struct JoinedB32<'a, 'plan, 'tail> {
    pub(super) attention: &'a ProPrefixAttention,
    pub(super) ctx: &'a ProDeepGemmContext,
    pub(super) encoded: &'a ProFp8Activation,
    pub(super) plan: &'a mut ProMhcPostPreB32<'plan>,
    pub(super) tail: BorrowedFfnTail<'tail>,
    pub(super) ffn: &'a ProFfnBoundary,
    pub(super) runtime: &'a mut ProMegaMoeRuntime,
    pub(super) layer: &'a ProMegaMoeLayer,
}

impl<'a, 'plan, 'tail> JoinedB32<'a, 'plan, 'tail> {
    /// # Safety
    /// Produce the WoB encoding and attention gates on the bound stream or
    /// drain their staging streams before enqueue. Keep the owners resident.
    pub(super) unsafe fn enqueue(&mut self, stream: *mut c_void) -> Result<()> {
        unsafe {
            let inputs =
                self.attention
                    .enqueue_b32_wo_b_mhc(self.ctx, self.encoded, self.plan, stream)?;
            self.tail
                .enqueue_after_mhc(inputs, self.ffn, self.runtime, self.layer, stream)
        }
    }

    /// # Safety
    /// All EP8 participants use the same launch order and barrier. The
    /// graph has exclusive use of the cuBLASLt workspace through destruction.
    /// The caller has drained staging and initialized the encoding.
    pub(super) unsafe fn capture(
        mut self,
        bridge: &FlashMlaV4Bridge,
        mut barrier: impl FnMut() -> Result<()>,
    ) -> Result<JoinedB32Graph<'a, 'plan, 'tail>> {
        let stream = self.plan.device_plan.stream.raw();
        let device = self.plan.weights.owner.device;
        self.plan.check_stream(stream)?;
        if self.plan.device_plan.stream.capture_status() != 0 || ig_kernels::capture_status() != 0 {
            return Err("B32 mHC join requires warmup outside capture".into());
        }
        for _ in 0..2 {
            barrier()?;
            let launched = unsafe { self.enqueue(stream) };
            self.plan.device_plan.drain_or_abort();
            launched?;
        }
        barrier()?;
        let graph = unsafe { bridge.capture_block(device, stream, |stream| self.enqueue(stream)) }?;
        Ok(JoinedB32Graph {
            graph,
            _owners: self,
        })
    }
}

pub(super) struct JoinedB32Graph<'a, 'plan, 'tail> {
    // Field order drains and destroys captured work before owners drop.
    graph: ResidentFlashMlaV4Graph,
    _owners: JoinedB32<'a, 'plan, 'tail>,
}

impl JoinedB32Graph<'_, '_, '_> {
    /// All EP8 peers admit this fixed-input replay at the same barrier.
    pub(super) fn replay(
        &mut self,
        barrier: impl FnOnce() -> Result<()>,
    ) -> Result<&ProBf16Activation> {
        let plan = &self._owners.plan;
        plan.check_stream(plan.device_plan.stream.raw())?;
        barrier()?;
        let launched = unsafe { self.graph.replay() };
        plan.device_plan.drain_or_abort();
        launched?;
        self._owners.tail.checked_output()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_bridge_contract() {
        assert_eq!(
            (std::mem::size_of::<Span>(), std::mem::align_of::<Span>()),
            (16, 8)
        );
        assert_eq!(std::mem::size_of::<[Span; 4]>(), 64);
        assert_eq!(std::mem::size_of::<[Span; 10]>(), 160);
        for rows in crate::pro_schedule::DECODE_GRAPH_BUCKETS {
            let g = GraphExtents::new(rows).unwrap();
            assert_eq!([g.hidden, g.residual, g.post, g.comb, g.partials, g.squares],
                       [14336, 57344, 16, 64, 384, 16].map(|bytes| rows * bytes));
        }
        for rows in [0, 3, 7, 23, 30, 33] {
            assert!(GraphExtents::new(rows).is_err());
        }
        for (layer, ratio) in [(0, 128), (1, 128), (2, 4), (3, 128), (60, 4)] {
            assert!(check_layer(layer, ratio).is_ok());
        }
        for (layer, ratio) in [(0, 0), (2, 16), (61, 4), (62, 0), (usize::MAX, 128)] {
            assert!(check_layer(layer, ratio).is_err());
        }
        assert!(check_layer(61, 0).is_ok());
    }

    #[test]
    fn b32_mhc_post_reads_follow_the_main_sublayers() {
        assert_eq!(next_read(ProHcRole::Attention(0)), Some(ProHcRole::Ffn(0)));
        assert_eq!(next_read(ProHcRole::Ffn(0)), Some(ProHcRole::Attention(1)));
        assert_eq!(next_read(ProHcRole::Ffn(59)), Some(ProHcRole::Attention(60)));
        assert_eq!(next_read(ProHcRole::Attention(60)), Some(ProHcRole::Ffn(60)));
        assert_eq!(next_read(ProHcRole::Ffn(60)), None);
        // R2 D-3d: the NextN layer's attention feeds its own FFN only.
        assert_eq!(next_read(ProHcRole::Attention(61)), Some(ProHcRole::Ffn(61)));
        assert_eq!(next_read(ProHcRole::Ffn(61)), None);
        assert_eq!(next_read(ProHcRole::Attention(62)), None);
        assert_eq!(next_read(ProHcRole::Head), None);
    }

    #[test]
    fn resident_mhc_input_and_destination_spans_cannot_alias() {
        let span = |address, bytes| Span {
            pointer: std::ptr::without_provenance(address),
            bytes,
        };
        assert!(span(256, 32).disjoint(span(288, 32)));
        assert!(span(288, 32).disjoint(span(256, 32)));
        assert!(!span(256, 33).disjoint(span(288, 32)));
        assert!(!span(256, 32).disjoint(span(256, 32)));
        assert!(!span(usize::MAX - 31, 32).disjoint(span(256, 32)));
    }
}
