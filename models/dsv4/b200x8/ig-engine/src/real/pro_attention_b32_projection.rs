//! Resident extents for the pinned B32 attention projection.
use super::super::pro_gemm::AttentionB32Projection;
use super::super::pro_megamoe_abi::{checked, path_cstring, verified_elf, ErrorFn, Library};
use super::*;
use crate::real::pro_packed_attention::{ProPackedB32Query, ProPackedFullQuery};
use crate::{ProPackedArtifact, ProPackedAttentionRank, ProQLoraNorm};
use ig_kernels::pro_fp8_quant::ProFp8QuantGeometry;
use std::{
    ffi::{c_char, c_int, c_void, CString},
    io::Read,
    ptr::{null_mut, NonNull},
    rc::Rc,
};

const ROWS: usize = 32;
const HIDDEN: usize = 7168;
const HC: usize = 4;
const MIXES: usize = HC * (2 + HC);
const SPLITS: usize = 112;
const LORA: usize = 1536;
const QKV: usize = 2048;
const QUERY: usize = 65536;
const INDEX_QUERY: usize = 8192;
const DG_BYTES: usize = 41624;
const DG_SHA: &str = "b4aad7d6a892efb6503da09cb782abd58644c8ee6c48cd8346e1c02eea6f455a";

type OpenMhc = unsafe extern "C" fn(
    *mut *mut c_void,
    i32,
    *const c_char,
    *const c_char,
    *const c_void,
    u64,
) -> c_int;
type OpenMhcRows = unsafe extern "C" fn(
    *mut *mut c_void, u32, i32, *const c_char, *const c_char, *const c_void, u64,
) -> c_int;
type BindMhc = unsafe extern "C" fn(
    *mut c_void,
    *const MhcWeights,
    *const Span,
    *const MhcDestinations,
    *mut c_void,
) -> c_int;
type EnqueueMhc = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type Close = unsafe extern "C" fn(*mut c_void);

#[derive(Clone, Copy)]
pub struct Artifacts<'a> {
    pub mhc_bridge: ProPackedArtifact<'a>,
    pub mhc_norm: ProPackedArtifact<'a>,
    pub mhc_cubin: ProPackedArtifact<'a>,
    pub tvm_runtime: ProPackedArtifact<'a>,
    /// The Q-LoRA RMSNorm cubin (cute-norm `q_lora_rmsnorm.cubin`, sha256
    /// [`crate::PRO_Q_LORA_CUBIN_SHA256`]), launched through the driver API.
    pub q_lora_cubin: ProPackedArtifact<'a>,
    /// Verified here for the graphs' other TVM-FFI users (D-4a, SGLang quant).
    pub tvm_ffi: ProPackedArtifact<'a>,
}

/// Verify the common artifact set once per rank before binding the layers.
pub(in crate::real) struct PreparedArtifacts {
    mhc_bridge: CString,
    mhc_norm: CString,
    mhc_cubin: Vec<u8>,
    tvm_runtime: CString,
    /// The pinned Q-LoRA RMSNorm cubin and, from the first bind, its loaded module.
    q_lora_cubin: Vec<u8>,
    q_lora: std::cell::OnceCell<Rc<ProQLoraNorm>>,
}

impl Artifacts<'_> {
    pub(in crate::real) fn verify(self) -> Result<PreparedArtifacts> {
        let elf = |artifact: ProPackedArtifact<'_>| verified_elf(artifact.path, artifact.sha256);
        elf(self.tvm_ffi)?;
        let q_lora_cubin = crate::pro_q_lora_cubin(self.q_lora_cubin)?;
        Ok(PreparedArtifacts {
            mhc_bridge: elf(self.mhc_bridge)?,
            mhc_norm: elf(self.mhc_norm)?,
            mhc_cubin: checked_cubin(self.mhc_cubin)?,
            tvm_runtime: elf(self.tvm_runtime)?,
            q_lora_cubin,
            q_lora: std::cell::OnceCell::new(),
        })
    }
}

impl PreparedArtifacts {
    /// The Q-LoRA RMSNorm launcher, loaded into the current context at the first bind
    /// and shared by every layer plan of this graph set.
    fn q_lora_norm(&self) -> Result<Rc<ProQLoraNorm>> {
        if let Some(norm) = self.q_lora.get() {
            return Ok(norm.clone());
        }
        let norm = Rc::new(ProQLoraNorm::load(&self.q_lora_cubin)?);
        let _ = self.q_lora.set(norm.clone());
        Ok(norm)
    }
}

#[repr(C)]
struct Span {
    data: *mut c_void,
    bytes: u64,
}

impl Span {
    fn new(buffer: &DeviceBuf) -> Self {
        Self {
            data: buffer.ptr().cast_mut(),
            bytes: buffer.bytes() as u64,
        }
    }
}

#[repr(C)]
struct MhcWeights {
    function: Span,
    scale: Span,
    base: Span,
    norm: Span,
}

#[repr(C)]
struct MhcDestinations {
    partial_mix: Span,
    partial_squares: Span,
    post: Span,
    comb: Span,
    hidden: Span,
}

struct Plan<E> {
    handle: NonNull<c_void>,
    enqueue: E,
    close: Close,
    error: ErrorFn,
    _library: Library,
}

impl<E> Drop for Plan<E> {
    fn drop(&mut self) {
        unsafe { (self.close)(self.handle.as_ptr()) };
    }
}

fn allocate_fp8(owner: &ProOperatorOwner, rows: usize, cols: usize) -> Result<ProFp8Activation> {
    let (values, scales, _) = ProFp8QuantGeometry {
        groups: 1,
        rows: rows as u32,
        cols: cols as u32,
    }
    .bytes()?;
    Ok(ProFp8Activation {
        data: DeviceBuf::alloc(values)?,
        scales: DeviceBuf::alloc(scales)?,
        groups: 1,
        rows,
        cols,
        owner: owner.child(),
    })
}

/// R2 D-4a-3: one 32-row lane of a 64-row verify workspace, as fixed views.
struct LaneViews {
    post: DeviceBuf,
    comb: DeviceBuf,
    hidden: DeviceBuf,
}

/// A non-owning view of the `half`-th of `halves` equal parts of `buffer`.
pub(in crate::real) fn half_view(buffer: &DeviceBuf, half: usize, halves: usize) -> DeviceBuf {
    let bytes = buffer.bytes() / halves;
    DeviceBuf::from_dev_ptr(buffer.ptr_at(half * bytes).cast_mut(), bytes)
}

pub(in crate::real) struct Workspace {
    owner: ProOperatorOwner,
    lanes: Vec<LaneViews>,
    pub hidden: ProBf16Activation,
    pub attention_post: DeviceBuf,
    pub attention_comb: DeviceBuf,
    partial_mix: DeviceBuf,
    partial_squares: DeviceBuf,
    qkv: DeviceBuf,
    q_lora: DeviceBuf,
    hidden_fp8: ProFp8Activation,
    q_lora_fp8: ProFp8Activation,
    q_before_norm: DeviceBuf,
    pub query: DeviceBuf,
    pub index_query: Option<DeviceBuf>,
}

impl Workspace {
    pub(in crate::real) fn allocate(owner: &ProOperatorOwner, with_c4: bool) -> Result<Self> {
        Self::allocate_rows(owner, with_c4, ROWS)
    }

    pub(in crate::real) fn allocate_rows(owner: &ProOperatorOwner, with_c4: bool, rows: usize) -> Result<Self> {
        if !crate::pro_schedule::graph_attention_rows_supported(rows) {
            return Err("Pro projection requires a physical decode bucket".into());
        }
        if ig_kernels::capture_status() != 0 {
            return Err(
                "B32 attention projection workspace must be allocated outside capture".into(),
            );
        }
        owner.budget(workspace_bytes(rows, with_c4) as u64)?;
        let hidden = DeviceBuf::alloc(rows * HIDDEN * 2)?;
        let attention_post = DeviceBuf::alloc(rows * HC * 4)?;
        let attention_comb = DeviceBuf::alloc(rows * HC * HC * 4)?;
        let halves = crate::pro_schedule::graph_attention_halves(rows);
        let lanes = if halves == 1 {
            Vec::new()
        } else {
            (0..halves).map(|half| LaneViews {
                post: half_view(&attention_post, half, halves),
                comb: half_view(&attention_comb, half, halves),
                hidden: half_view(&hidden, half, halves),
            }).collect()
        };
        Ok(Self {
            owner: owner.child(),
            lanes,
            hidden: ProBf16Activation {
                data: hidden,
                rows,
                cols: HIDDEN,
                owner: owner.child(),
            },
            attention_post,
            attention_comb,
            partial_mix: DeviceBuf::alloc(SPLITS * rows * MIXES * 4)?,
            partial_squares: DeviceBuf::alloc(SPLITS * rows * 4)?,
            qkv: DeviceBuf::alloc(rows * QKV * 2)?,
            q_lora: DeviceBuf::alloc(rows * LORA * 2)?,
            hidden_fp8: allocate_fp8(owner, rows, HIDDEN)?,
            q_lora_fp8: allocate_fp8(owner, rows, LORA)?,
            q_before_norm: DeviceBuf::alloc(rows * QUERY * 2)?,
            query: DeviceBuf::alloc(rows * QUERY * 2)?,
            index_query: with_c4
                .then(|| DeviceBuf::alloc(rows * INDEX_QUERY * 2))
                .transpose()?,
        })
    }

    /// Byte span of the QKV owner's strided KV tail. The writer must use
    /// row stride 2048, 512 values, and stride-preserving device views.
    pub(in crate::real) fn swa_tail(&self) -> (&DeviceBuf, usize, usize) {
        (&self.qkv, LORA * 2, QKV)
    }

    pub(in crate::real) fn fused_mhc_destinations<'a>(
        &'a mut self,
        residual: &'a mut ProBf16Activation,
    ) -> Result<super::super::pro_mhc_post_pre_b32::Destinations<'a>> {
        if (residual.rows, residual.cols) != (self.hidden.rows, HC * HIDDEN) {
            return Err("B32 next attention requires packed [physical rows,4,7168] residual".into());
        }
        Ok(super::super::pro_mhc_post_pre_b32::Destinations {
            residual: &mut residual.data,
            post: &mut self.attention_post,
            comb: &mut self.attention_comb,
            hidden: &mut self.hidden.data,
        })
    }

    /// R2 D-4a-3: the 32-row-lane destinations of a 64-row verify
    /// workspace, one per lane residual view.
    pub(in crate::real) fn fused_mhc_destinations_lanes<'a>(
        &'a mut self,
        residuals: [&'a mut ProBf16Activation; 2],
    ) -> Result<[super::super::pro_mhc_post_pre_b32::Destinations<'a>; 2]> {
        let rows = self.hidden.rows / 2;
        if self.lanes.len() != 2 || residuals.iter().any(|lane| (lane.rows, lane.cols) != (rows, HC * HIDDEN)) {
            return Err("B32 verify next attention requires two 32-row lane residuals".into());
        }
        let [first, second] = self.lanes.as_mut_slice() else {
            return Err("B32 verify workspace lanes differ".into());
        };
        let [residual_0, residual_1] = residuals;
        let lane = |views: &'a mut LaneViews, residual: &'a mut ProBf16Activation| {
            super::super::pro_mhc_post_pre_b32::Destinations {
                residual: &mut residual.data,
                post: &mut views.post,
                comb: &mut views.comb,
                hidden: &mut views.hidden,
            }
        };
        Ok([lane(first, residual_0), lane(second, residual_1)])
    }

    /// Every row of the hidden state (R2 E-10 single-pass 64-row projections).
    pub(in crate::real) fn hidden_all(&self) -> ProBf16Activation {
        ProBf16Activation {
            data: half_view(self.hidden.buffer(), 0, 1),
            rows: self.hidden.rows,
            cols: HIDDEN,
            owner: self.owner.child(),
        }
    }

    /// The 32-row half `half` of the hidden state, for the 32-row bridges.
    pub(in crate::real) fn hidden_half(&self, half: usize) -> ProBf16Activation {
        let halves = self.halves();
        ProBf16Activation {
            data: half_view(self.hidden.buffer(), half, halves),
            rows: self.hidden.rows / halves,
            cols: HIDDEN,
            owner: self.owner.child(),
        }
    }

    pub(in crate::real) fn halves(&self) -> usize {
        crate::pro_schedule::graph_attention_halves(self.hidden.rows)
    }

    fn mhc_destinations(&self, half: usize) -> MhcDestinations {
        let halves = self.halves();
        let view = |buffer: &DeviceBuf| Span::new(&half_view(buffer, half, halves));
        MhcDestinations {
            partial_mix: view(&self.partial_mix),
            partial_squares: view(&self.partial_squares),
            post: view(&self.attention_post),
            comb: view(&self.attention_comb),
            hidden: view(self.hidden.buffer()),
        }
    }

    fn bound_addresses(&self) -> [usize; 5] {
        [
            self.partial_mix.ptr().addr(),
            self.partial_squares.ptr().addr(),
            self.attention_post.ptr().addr(),
            self.attention_comb.ptr().addr(),
            self.hidden.buffer().ptr().addr(),
        ]
    }
}

fn workspace_bytes(rows: usize, with_c4: bool) -> usize {
    let packed = |cols| rows * cols + rows.div_ceil(4) * 4 * (cols / 128);
    rows * (HIDDEN + QKV + LORA + 2 * QUERY) * 2
        + (HC + HC * HC + SPLITS * (MIXES + 1)) * rows * 4
        + packed(HIDDEN)
        + packed(LORA)
        + usize::from(with_c4) * rows * INDEX_QUERY * 2
}

/// This owner binds one layer, its two BF16 weights, and the graph workspace.
/// It may be used for the standalone leading pre, or for projection after an
/// enclosing fused mHC post/pre has already filled the same hidden owner.
pub(in crate::real) struct ProAttentionB32Projection<'a> {
    device_plan: B32ProjectionDevicePlan,
    attention: &'a ProPrefixAttention,
    query: ProPackedB32Query<'a>,
    workspace_addresses: [usize; 5],
    residual_address: usize,
    stream: *mut c_void,
}

/// Device flags, kernels and their learned operand allocations are owned by
/// the captured executable's bucket independently of model-side views.
pub(in crate::real) struct B32ProjectionDevicePlan {
    /// One leading mHC pre plan per 32-row half (R2 D-4a-3).
    mhc: Vec<Plan<EnqueueMhc>>,
    /// The Q-LoRA RMSNorm launcher and its launches per replay: one per 32-row
    /// lane, or one over all rows (R2 E-7d / E-17).
    q_lora: Rc<ProQLoraNorm>,
    q_lora_passes: usize,
    owner: ProOperatorOwner,
    layer: usize,
    _mhc_gamma: DeviceBuf,
    q_lora_gamma: DeviceBuf,
    hidden_invalid: DeviceBuf,
    q_lora_invalid: DeviceBuf,
}

impl<'a> ProAttentionB32Projection<'a> {
    /// # Safety
    /// The caller owns the fixed residual/workspace and the stream. Retain all
    /// bound spans, this plan and the modules through graph destruction. Warm
    /// on this stream and drain before capture. A model uses one plan per layer.
    pub(in crate::real) unsafe fn bind(
        attention: &'a ProPrefixAttention,
        modules: &'a ProPackedFullQuery,
        artifacts: &PreparedArtifacts,
        residual: &ProBf16Activation,
        workspace: &Workspace,
        stream: *mut c_void,
    ) -> Result<Self> {
        attention.owner.check()?;
        residual.owner.check()?;
        workspace.owner.check()?;
        if ig_kernels::capture_status() != 0
            || stream.is_null()
            || residual.owner.device != attention.owner.device
            || workspace.owner.device != attention.owner.device
            || (residual.rows, residual.cols) != (workspace.hidden.rows, HC * HIDDEN)
            || attention.packed_qkv.is_none()
            || !matches!(attention.ratio, 0 | 4 | 128)
            || (attention.ratio == 4) != attention.index_q.is_some()
            || (attention.ratio == 4 && workspace.index_query.is_none())
            || attention
                .source
                .config
                .raw
                .get("q_head_norm")
                .is_some_and(|flag| flag.as_bool() != Some(true))
            || attention.q_norm.epsilon().to_bits() != 1e-6_f32.to_bits()
        {
            return Err("B32 attention projection needs exact official resident controls and rotary geometry".into());
        }
        let rows = residual.rows;
        let query = modules.bind_decode_rows(rows)?;
        let mhc_gamma = attention
            .hc
            .load_m8192_mhc_norm(&attention.norm, attention.rank)?;
        let norm_name = format!("{}attn.q_norm.weight", crate::real::pro_native::layer_prefix(attention.layer));
        if attention.q_norm.source_name() != norm_name || attention.q_norm.dim() != LORA {
            return Err("B32 Q LoRA learned RMSNorm role differs".into());
        }
        let crate::ProHostTensor::Raw { spec, bytes } =
            attention.source.read(attention.rank, &norm_name)?
        else {
            return Err("B32 Q LoRA norm requires raw checkpoint BF16".into());
        };
        if spec.shape != [LORA as u64]
            || spec.format != crate::ProTensorFormat::Bf16
            || bytes.len() != LORA * 2
        {
            return Err("B32 Q LoRA norm weight shape differs".into());
        }
        attention.owner.budget((bytes.len() + 8) as u64)?;
        let mut q_lora_gamma = DeviceBuf::alloc(bytes.len())?;
        q_lora_gamma.write(0, &bytes)?;

        // R2 D-4a-3: the 64-row verify attention binds one 32-row plan per half.
        let halves = workspace.halves();
        let lane_rows = rows / halves;
        let mut mhc = Vec::with_capacity(halves);
        let mut mhc_bind = None;
        for _ in 0..halves {
            let library = Library::open(&artifacts.mhc_bridge)?;
            let bind: BindMhc = unsafe { library.symbol(c"ds_pro_mhc_b32_pre_bind")? };
            let close = unsafe { library.symbol(c"ds_pro_mhc_b32_pre_close")? };
            let error = unsafe { library.symbol(c"ds_pro_mhc_b32_pre_last_error")? };
            let enqueue = unsafe { library.symbol(c"ds_pro_mhc_b32_pre_enqueue")? };
            let mut handle = null_mut();
            checked(
                unsafe {
                    if lane_rows == ROWS {
                        let open: OpenMhc = library.symbol(c"ds_pro_mhc_b32_pre_open")?;
                        open(&mut handle, attention.owner.device, artifacts.tvm_runtime.as_ptr(),
                             artifacts.mhc_norm.as_ptr(), artifacts.mhc_cubin.as_ptr().cast(),
                             artifacts.mhc_cubin.len() as u64)
                    } else {
                        let open: OpenMhcRows = library.symbol(c"ds_pro_mhc_pre_open_rows")?;
                        open(&mut handle, lane_rows as u32, attention.owner.device, artifacts.tvm_runtime.as_ptr(),
                             artifacts.mhc_norm.as_ptr(), artifacts.mhc_cubin.as_ptr().cast(),
                             artifacts.mhc_cubin.len() as u64)
                    }
                },
                error,
                "B32 attention mHC open",
            )?;
            mhc.push(Plan {
                handle: NonNull::new(handle).ok_or("B32 mHC open returned no plan")?,
                enqueue,
                close,
                error,
                _library: library,
            });
            mhc_bind = Some(bind);
        }
        let bind = mhc_bind.ok_or("B32 attention mHC has no half")?;

        // R2 E-7d (`IG_PRO_QLORA_SINGLE_PASS=1`) or E-17 (`IG_PRO_QLORA_FFI_SINGLE=1`):
        // one Q-LoRA RMSNorm launch over all rows of a verify workspace instead of one
        // per 32-row lane. Both are the same launch of the pinned cubin now.
        let q_lora_passes = if q_lora_single_pass() { 1 } else { halves };
        let q_lora = artifacts.q_lora_norm()?;
        let weights = MhcWeights {
            function: Span::new(attention.hc.function().buffer()),
            scale: Span::new(attention.hc.scale_buffer()),
            base: Span::new(attention.hc.base_buffer()),
            norm: Span::new(&mhc_gamma),
        };
        for (half, plan) in mhc.iter().enumerate() {
            checked(
                unsafe {
                    bind(
                        plan.handle.as_ptr(),
                        &weights,
                        &Span::new(&half_view(residual.buffer(), half, halves)),
                        &workspace.mhc_destinations(half),
                        stream,
                    )
                },
                plan.error,
                "B32 attention mHC fixed binding",
            )?;
        }
        Ok(Self {
            device_plan: B32ProjectionDevicePlan {
                mhc,
                q_lora,
                q_lora_passes,
                owner: attention.owner.child(),
                layer: attention.layer,
                _mhc_gamma: mhc_gamma,
                q_lora_gamma,
                // Zeroed once: the SGLang quant (R2 E-7f) never writes them.
                hidden_invalid: zeroed_flag(4)?,
                q_lora_invalid: zeroed_flag(4)?,
            },
            attention,
            query,
            stream,
            workspace_addresses: workspace.bound_addresses(),
            residual_address: residual.buffer().ptr().addr(),
        })
    }

    /// The long instance's rotary tables for the query and inverse RoPE (a long graph).
    pub(in crate::real) fn with_query_geometry(self, geometry: crate::real::pro_packed_attention::AttentionGeometry) -> Self {
        Self { query: self.query.with_geometry(geometry), ..self }
    }

    pub(in crate::real) fn rope(&self) -> &ProPackedB32Query<'a> {
        &self.query
    }

    fn check_workspace(&self, workspace: &Workspace) -> Result<()> {
        self.attention.owner.check()?;
        workspace.owner.check()?;
        if self.workspace_addresses != workspace.bound_addresses() {
            return Err("B32 attention projection workspace moved after binding".into());
        }
        Ok(())
    }

    /// Bind the leading mHC inputs directly to the same-layer post/pre.
    ///
    /// # Safety
    /// The residual must be the one supplied to the leading mHC bind. The
    /// caller retains its and the workspace addresses through graph teardown.
    /// The post/pre owner must use the same stream and ordered writes.
    pub(in crate::real) unsafe fn resident_mhc_gates(
        &self,
        residual: &ProBf16Activation,
        workspace: &Workspace,
    ) -> Result<super::super::pro_mhc_post_pre_b32::PostInputs<'a>> {
        self.check_workspace(workspace)?;
        if residual.buffer().ptr().addr() != self.residual_address {
            return Err("B32 attention mHC residual moved after binding".into());
        }
        let attention = self.attention;
        unsafe {
            super::super::pro_mhc_post_pre_b32::PostInputs::resident(
                &attention.source,
                attention.rank,
                attention.owner.device,
                super::super::ProHcRole::Attention(attention.layer),
                residual.buffer(),
                &workspace.attention_post,
                &workspace.attention_comb,
                self.stream,
            )
        }
    }

    /// R2 D-4a-3: [`Self::resident_mhc_gates`] of one 32-row lane of the
    /// 64-row verify residual bound at `bind`.
    ///
    /// # Safety
    /// As [`Self::resident_mhc_gates`].
    pub(in crate::real) unsafe fn resident_mhc_gates_lane(
        &self,
        residual: &ProBf16Activation,
        workspace: &Workspace,
        lane: usize,
    ) -> Result<super::super::pro_mhc_post_pre_b32::PostInputs<'a>> {
        self.check_workspace(workspace)?;
        let halves = workspace.halves();
        if residual.buffer().ptr().addr() != self.residual_address || halves != 2 || lane >= halves {
            return Err("B32 verify attention mHC residual moved after binding or is not 64-row".into());
        }
        let attention = self.attention;
        unsafe {
            super::super::pro_mhc_post_pre_b32::PostInputs::resident(
                &attention.source,
                attention.rank,
                attention.owner.device,
                super::super::ProHcRole::Attention(attention.layer),
                &half_view(residual.buffer(), lane, halves),
                &half_view(&workspace.attention_post, lane, halves),
                &half_view(&workspace.attention_comb, lane, halves),
                self.stream,
            )
        }
    }

    /// # Safety
    /// Binding requirements apply through replay and any failed submission.
    pub(in crate::real) unsafe fn enqueue_leading_mhc(&self, workspace: &Workspace) -> Result<()> {
        self.check_workspace(workspace)?;
        for plan in &self.device_plan.mhc {
            checked(
                unsafe { (plan.enqueue)(plan.handle.as_ptr(), self.stream) },
                plan.error,
                "B32 attention mHC pre",
            )?;
        }
        Ok(())
    }

    /// # Safety
    /// Retain every owner through graph destruction and order hidden production
    /// before this call. A KV side stream waits on the ensuing QKV event.
    pub(in crate::real) unsafe fn enqueue_qkv(
        &mut self,
        context: &ProDeepGemmContext,
        workspace: &mut Workspace,
    ) -> Result<()> {
        self.check_workspace(workspace)?;
        let a = self.attention;
        let qkv = a.packed_qkv.as_ref().ok_or("B32 fused WQKV is absent")?;
        unsafe {
            crate::real::pro_d4a::enqueue_graph_quant(
                &mut workspace.hidden_fp8.data,
                &mut workspace.hidden_fp8.scales,
                workspace.hidden.buffer(),
                &mut self.device_plan.hidden_invalid,
                workspace.hidden.rows as u32,
                HIDDEN as u32,
                self.stream,
            )?;
            qkv.enqueue_attention_b32(
                context,
                &workspace.hidden_fp8,
                &mut workspace.qkv,
                self.stream,
            )
        }
    }

    /// # Safety
    /// Retain every owner through graph destruction. Order QKV and the
    /// Q-LoRA consumers on the bound stream or through events.
    pub(in crate::real) unsafe fn enqueue_q_lora(
        &mut self,
        workspace: &mut Workspace,
    ) -> Result<()> {
        unsafe { self.enqueue_q_lora_marked(workspace, &mut |_| Ok(())) }
    }

    /// `after_norm(pass)` runs after each Q-LoRA RMSNorm launch is enqueued
    /// (profiling marks, R2 E-7e).
    pub(in crate::real) unsafe fn enqueue_q_lora_marked(
        &mut self,
        workspace: &mut Workspace,
        after_norm: &mut dyn FnMut(usize) -> Result<()>,
    ) -> Result<()> {
        self.check_workspace(workspace)?;
        // R2 D-4a-3: one launch per 32-row lane of a verify workspace; R2 E-7d / E-17: one
        // launch over all rows.
        let passes = self.device_plan.q_lora_passes;
        let rows = workspace.hidden.rows / passes;
        unsafe {
            for pass in 0..passes {
                let qkv = half_view(&workspace.qkv, pass, passes);
                let mut q_lora = half_view(&workspace.q_lora, pass, passes);
                self.device_plan.q_lora.enqueue(&qkv, &self.device_plan.q_lora_gamma, &mut q_lora, rows, self.stream)?;
                after_norm(pass)?;
            }
            crate::real::pro_d4a::enqueue_graph_quant(
                &mut workspace.q_lora_fp8.data,
                &mut workspace.q_lora_fp8.scales,
                &workspace.q_lora,
                &mut self.device_plan.q_lora_invalid,
                workspace.hidden.rows as u32,
                LORA as u32,
                self.stream,
            )?;
        }
        Ok(())
    }

    /// # Safety
    /// Retain every owner through graph destruction and order positions,
    /// Q-LoRA production and query consumers on the bound stream.
    pub(in crate::real) unsafe fn enqueue_query(
        &self,
        context: &ProDeepGemmContext,
        runtime: &ProPackedAttentionRank,
        positions: &DeviceBuf,
        workspace: &mut Workspace,
    ) -> Result<()> {
        self.check_workspace(workspace)?;
        let a = self.attention;
        unsafe {
            a.q_b.enqueue_attention_b32(
                context,
                &workspace.q_lora_fp8,
                &mut workspace.q_before_norm,
                AttentionB32Projection::Query,
                self.stream,
            )?;
            self.query.enqueue_forward(
                runtime,
                &workspace.q_before_norm,
                &mut workspace.query,
                positions,
                a.ratio,
                a.q_norm.epsilon(),
                self.stream,
            )
        }
    }

    /// # Safety
    /// Retain every owner through graph destruction. A side stream waits for
    /// the Q-LoRA FP8 event and joins before this scratch is reused.
    pub(in crate::real) unsafe fn enqueue_index_query(
        &self,
        context: &ProDeepGemmContext,
        workspace: &mut Workspace,
        stream: *mut c_void,
    ) -> Result<()> {
        self.check_workspace(workspace)?;
        match &self.attention.index_q {
            Some(index) => {
                let output = workspace
                    .index_query
                    .as_mut()
                    .ok_or("B32 C4 index query owner is absent")?;
                unsafe {
                    index.enqueue_attention_b32(
                        context,
                        &workspace.q_lora_fp8,
                        output,
                        AttentionB32Projection::IndexQuery,
                        stream,
                    )
                }
            }
            None => Ok(()),
        }
    }

    /// # Safety
    /// Retain every owner through graph destruction and order positions,
    /// hidden production and consumers on the bound stream.
    pub(in crate::real) unsafe fn enqueue_projection(
        &mut self,
        context: &ProDeepGemmContext,
        runtime: &ProPackedAttentionRank,
        positions: &DeviceBuf,
        workspace: &mut Workspace,
    ) -> Result<()> {
        unsafe {
            self.enqueue_qkv(context, workspace)?;
            self.enqueue_q_lora(workspace)?;
            self.enqueue_query(context, runtime, positions, workspace)?;
            self.enqueue_index_query(context, workspace, self.stream)
        }
    }

    pub(in crate::real) fn into_device_plan(self) -> B32ProjectionDevicePlan {
        self.device_plan
    }

    pub(in crate::real) fn verify_quantized(
        &self,
        read: &mut impl FnMut(&DeviceBuf, usize, &mut [u8]) -> Result<()>,
    ) -> Result<()> {
        self.device_plan.verify_quantized(read)
    }
}

impl B32ProjectionDevicePlan {
    /// Read each layer's producer flags after eager/graph replay completion.
    /// Keeping them per layer prevents workspace reuse from hiding an error.
    pub(in crate::real) fn verify_quantized(
        &self, read: &mut impl FnMut(&DeviceBuf, usize, &mut [u8]) -> Result<()>,
    ) -> Result<()> {
        self.owner.check()?;
        for flag in [&self.hidden_invalid, &self.q_lora_invalid] {
            let mut bytes = [0; 4];
            read(flag, 0, &mut bytes)?;
            if bytes != [0; 4] {
                return Err(format!(
                    "B32 attention layer {} FP8 producer detected nonfinite input",
                    self.layer
                )
                .into());
            }
        }
        Ok(())
    }
}

fn checked_cubin(artifact: ProPackedArtifact<'_>) -> Result<Vec<u8>> {
    if artifact.sha256 != DG_SHA {
        return Err("B32 attention leading mHC requires the pinned split112 cubin".into());
    }
    path_cstring(artifact.path)?;
    let mut bytes = Vec::new();
    std::fs::File::open(artifact.path)?
        .take(DG_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() != DG_BYTES || !bytes.starts_with(b"\x7fELF") {
        return Err("B32 attention leading mHC cubin byte extent differs".into());
    }
    use std::{
        io::Write,
        process::{Command, Stdio},
    };
    let mut sha = Command::new("/usr/bin/sha256sum")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let write = sha.stdin.take().expect("sha256 stdin").write_all(&bytes);
    let digest = sha.wait_with_output()?;
    write?;
    if !digest.status.success()
        || std::str::from_utf8(&digest.stdout)?
            .split_ascii_whitespace()
            .next()
            != Some(DG_SHA)
    {
        return Err("B32 attention leading mHC cubin hash differs".into());
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn b32_attention_pre_spans_match_host_abi() {
        assert_eq!(std::mem::size_of::<Span>(), 16);
        assert_eq!(std::mem::size_of::<MhcWeights>(), 64);
        assert_eq!(std::mem::size_of::<MhcDestinations>(), 80);
        assert_eq!(ROWS * HC * HIDDEN * 2, 1_835_008);
        assert_eq!(SPLITS * ROWS * MIXES * 4, 344_064);
        assert_eq!(SPLITS * ROWS * 4, 14_336);
        assert_eq!(ROWS * QKV * 2, 131_072);
        assert_eq!(ROWS * LORA * 2, 98_304);
        assert_eq!(workspace_bytes(ROWS, false), 9_718_400);
        assert_eq!(workspace_bytes(ROWS, true) - workspace_bytes(ROWS, false), 524_288);
        for cols in [HIDDEN, LORA] {
            let (values, scales, input) = ProFp8QuantGeometry {
                groups: 1,
                rows: ROWS as u32,
                cols: cols as u32,
            }
            .bytes()
            .unwrap();
            assert_eq!(values, ROWS * cols);
            assert_eq!(scales, ROWS * (cols / 128));
            assert_eq!(input, ROWS * cols * 2);
        }
    }
}

/// R2 E-7d / E-17: see the Q-LoRA launcher construction in `bind`.
fn q_lora_single_pass() -> bool {
    static SINGLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SINGLE.get_or_init(|| {
        ["IG_PRO_QLORA_SINGLE_PASS", "IG_PRO_QLORA_FFI_SINGLE"].iter().any(|name| std::env::var(name).as_deref() == Ok("1"))
    })
}

/// A nonfinite-input flag that reads zero until a producer sets it.
fn zeroed_flag(bytes: usize) -> Result<DeviceBuf> {
    let mut flag = DeviceBuf::alloc(bytes)?;
    ig_kernels::zero_async(&mut flag, bytes)?;
    ig_kernels::sync_per_thread()?;
    Ok(flag)
}
