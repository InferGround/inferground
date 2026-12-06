//! Approved K0 norm, HC and FP32 SwiGLU consumers for the official Pro dtype.
use super::pro_f32_ops::{
    big_packed_rows, hc_pre_rows_admitted, ProHcPrePath, PRO_WIDE_PACKED_ATTENTION_ROWS,
    PRO_WIDE_PACKED_C4_KEY_ROWS, PRO_WIDE_PACKED_FFN_ROWS,
};
use super::pro_ops::ProOperatorOwner;
use super::{
    DeviceBuf, ProBf16Activation, ProCheckpoint, ProF32Activation, ProF32Matrix, ProHostTensor,
    ProRank, ProTensorFormat, Result,
};
use serde_json::Value;
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub struct ProMathParams {
    pub norm_eps: f64,
    pub hc_eps: f64,
    pub hc_iters: u32,
    pub route_scale: f32,
}
impl ProMathParams {
    pub fn from_source(source: &ProCheckpoint) -> Result<Self> {
        Self::parse(&source.config.raw)
    }
    fn parse(raw: &Value) -> Result<Self> {
        let positive = |key: &str| -> Result<f64> {
            let x = raw[key].as_f64().ok_or("Pro math scalar missing")?;
            if !x.is_finite() || x <= 0.0 {
                return Err("Pro math scalar must be finite and positive".into());
            }
            Ok(x)
        };
        let norm_eps = positive("rms_norm_eps")?;
        let hc_eps = positive("hc_eps")?;
        let iters = raw["hc_sinkhorn_iters"]
            .as_u64()
            .ok_or("Pro Sinkhorn iteration count missing")?;
        let scale = positive("routed_scaling_factor")?;
        if !(1..=64).contains(&iters)
            || scale > f32::MAX as f64
            || raw["hc_mult"] != 4
            || raw["swiglu_limit"].as_f64() != Some(10.0)
            || raw["scoring_func"] != "sqrtsoftplus"
        {
            return Err("Pro control params differ from the selected K0 math contract".into());
        }
        Ok(Self {
            norm_eps,
            hc_eps,
            hc_iters: iters as u32,
            route_scale: scale as f32,
        })
    }
}

fn raw(
    source: &ProCheckpoint,
    rank: ProRank,
    name: &str,
    format: ProTensorFormat,
    shape: &[u64],
) -> Result<Vec<u8>> {
    let host = source.read(rank, name)?;
    let ProHostTensor::Raw { spec, bytes } = host else {
        return Err("Pro control source must be unquantized".into());
    };
    if spec.format != format || spec.shape != shape {
        return Err("Pro control source dtype/shape mismatch".into());
    }
    let invalid = match format {
        ProTensorFormat::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .any(|b| u32::from_le_bytes(*b) & 0x7f800000 == 0x7f800000),
        ProTensorFormat::Bf16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .any(|b| u16::from_le_bytes(*b) & 0x7f80 == 0x7f80),
        _ => return Err("Pro control raw source format was not approved".into()),
    };
    if invalid {
        return Err("Pro control source contains nonfinite values".into());
    }
    Ok(bytes)
}
fn upload(owner: &ProOperatorOwner, bytes: &[u8]) -> Result<DeviceBuf> {
    owner.budget(bytes.len() as u64)?;
    let mut out = DeviceBuf::alloc(bytes.len())?;
    out.write(0, bytes)?;
    Ok(out)
}
fn norm_dim(name: &str) -> Option<usize> {
    // R2 D: the NextN block's input norms and its own final norm.
    if matches!(name, "norm.weight" | "mtp.0.enorm.weight" | "mtp.0.hnorm.weight" | "mtp.0.norm.weight") {
        return Some(7168);
    }
    if !crate::real::pro_native::is_layer_tensor(name) {
        return None;
    }
    for (suffix, dim) in [
        (".attn_norm.weight", 7168),
        (".ffn_norm.weight", 7168),
        (".attn.q_norm.weight", 1536),
        (".attn.kv_norm.weight", 512),
        (".attn.compressor.norm.weight", 512),
        (".attn.indexer.compressor.norm.weight", 128),
    ] {
        if name.ends_with(suffix) {
            return Some(dim);
        }
    }
    None
}

pub(super) fn packed_attention_norm_role(name: &str, dim: usize, rows: usize) -> bool {
    match (rows, dim) {
        (256 | 512 | PRO_WIDE_PACKED_ATTENTION_ROWS, 7168) => name.ends_with(".attn_norm.weight"),
        // Varlen 2048 and the long prefill blocks: the Q LoRA norm of the 2048 / 4096 / 8192-row
        // block too (one RMS norm per row, the generic row-count kernel); the block's attention
        // norm is the mHC plan's.
        (256 | 512 | PRO_WIDE_PACKED_ATTENTION_ROWS, 1536) => name.ends_with(".attn.q_norm.weight"),
        (rows, 1536) if big_packed_rows(rows) => name.ends_with(".attn.q_norm.weight"),
        (PRO_WIDE_PACKED_C4_KEY_ROWS, 512) => name.ends_with(".attn.compressor.norm.weight"),
        (PRO_WIDE_PACKED_C4_KEY_ROWS, 128) => name.ends_with(".attn.indexer.compressor.norm.weight"),
        _ => false,
    }
}

pub(super) const FFN_RMS_B32_ROWS: usize = 32;
const FFN_RMS_COLS: usize = 7168;
const FFN_RMS_ELEMENTS: usize = FFN_RMS_B32_ROWS * FFN_RMS_COLS;

/// Both intermediates are retained by the rank across layers and decode steps.
pub(super) struct ProFfnRmsB32 {
    wide: DeviceBuf,
    normalized: DeviceBuf,
    owner: ProOperatorOwner,
}

impl ProFfnRmsB32 {
    pub(super) fn new(owner: &ProOperatorOwner) -> Result<Self> {
        owner.budget((FFN_RMS_ELEMENTS * 8) as u64)?;
        Ok(Self {
            wide: DeviceBuf::alloc(FFN_RMS_ELEMENTS * 4)?,
            normalized: DeviceBuf::alloc(FFN_RMS_ELEMENTS * 4)?,
            owner: owner.child(),
        })
    }
}

/// The source remains BF16; exact F32 widening is an explicit small derived
/// weight. Callers select the BF16 or F32 output boundary by the input type.
pub struct ProRmsNorm {
    weight: DeviceBuf,
    source: Arc<ProCheckpoint>,
    source_name: String,
    owner: ProOperatorOwner,
    dim: usize,
    eps: f32,
}
impl ProRmsNorm {
    pub fn load(
        source: Arc<ProCheckpoint>,
        rank: ProRank,
        name: &str,
        device: i32,
        reserve: u64,
    ) -> Result<Self> {
        let dim = norm_dim(name).ok_or("Pro norm role was not approved")?;
        let eps = ProMathParams::from_source(&source)?.norm_eps as f32;
        if eps <= 0.0 || !eps.is_finite() {
            return Err("Pro norm epsilon cannot be represented in F32".into());
        }
        let bytes = raw(&source, rank, name, ProTensorFormat::Bf16, &[dim as u64])?;
        let derived: Vec<_> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|b| ((u16::from_le_bytes(*b) as u32) << 16).to_le_bytes())
            .collect();
        let owner = ProOperatorOwner::new(device, reserve)?;
        let weight = upload(&owner, &derived)?;
        Ok(Self {
            weight,
            source,
            source_name: name.to_string(),
            owner,
            dim,
            eps,
        })
    }
    pub fn source(&self) -> &Arc<ProCheckpoint> {
        &self.source
    }
    pub fn source_name(&self) -> &str {
        &self.source_name
    }
    pub fn buffer(&self) -> &DeviceBuf {
        &self.weight
    }
    pub fn dim(&self) -> usize {
        self.dim
    }
    pub fn epsilon(&self) -> f32 {
        self.eps
    }
    pub fn apply_f32(&self, input: &ProF32Activation) -> Result<ProF32Activation> {
        self.apply_f32_rows(input, 128)
    }

    fn apply_f32_rows(&self, input: &ProF32Activation, max_rows: usize) -> Result<ProF32Activation> {
        self.owner.check()?;
        input.owner.check()?;
        if input.cols != self.dim || !(1..=max_rows).contains(&input.rows) {
            return Err("Pro norm input geometry mismatch".into());
        }
        let bytes = input.rows * self.dim * 4;
        self.owner.budget(bytes as u64)?;
        let mut data = DeviceBuf::alloc(bytes)?;
        self.apply_f32_into_rows(input, &mut data, max_rows)?;
        Ok(ProF32Activation {
            data,
            rows: input.rows,
            cols: self.dim,
            owner: self.owner.child(),
        })
    }
    pub fn apply_f32_into(&self, input: &ProF32Activation, out: &mut DeviceBuf) -> Result<()> {
        self.apply_f32_into_rows(input, out, 128)
    }

    fn apply_f32_into_rows(&self, input: &ProF32Activation, out: &mut DeviceBuf, max_rows: usize) -> Result<()> {
        self.owner.check()?;
        input.owner.check()?;
        if input.cols != self.dim || !(1..=max_rows).contains(&input.rows) {
            return Err("Pro norm input geometry mismatch".into());
        }
        let bytes = input.rows * self.dim * 4;
        for (buf, length) in [
            (&self.weight, self.dim * 4),
            (input.buffer(), bytes),
            (&*out, bytes),
        ] {
            if buf.bytes() < length || buf.is_pinned() || buf.device() != self.owner.device {
                return Err("Pro norm requires complete resident owners".into());
            }
        }
        let op = out.ptr() as usize;
        for (buf, length) in [(input.buffer(), bytes), (&self.weight, self.dim * 4)] {
            let p = buf.ptr() as usize;
            if !(op.checked_add(bytes).is_some_and(|end| end <= p)
                || p.checked_add(length).is_some_and(|end| end <= op))
            {
                return Err("Pro norm output aliases a read-only owner".into());
            }
        }
        let call = ig_kernels::rms_norm(
            out,
            input.buffer(),
            &self.weight,
            self.dim as u32,
            input.rows as u32,
            self.eps,
        );
        let done = ig_kernels::sync_unless_relaxed();
        call?;
        done?;
        Ok(())
    }
    pub(super) fn apply_bf16_ffn_b32(
        &self,
        input: &ProBf16Activation,
        workspace: &mut ProFfnRmsB32,
    ) -> Result<ProBf16Activation> {
        self.owner.budget((FFN_RMS_ELEMENTS * 2) as u64)?;
        let mut data = DeviceBuf::alloc(FFN_RMS_ELEMENTS * 2)?;
        let enqueued = self.enqueue_bf16_ffn_b32(input, workspace, &mut data);
        // Preserve the eager error boundary, including after a partial enqueue.
        let drained = ig_kernels::sync_per_thread();
        enqueued?;
        drained?;
        Ok(ProBf16Activation {
            data,
            rows: FFN_RMS_B32_ROWS,
            cols: FFN_RMS_COLS,
            owner: self.owner.child(),
        })
    }

    /// The caller keeps all owners resident until the per-thread stream drains.
    fn enqueue_bf16_ffn_b32(
        &self,
        input: &ProBf16Activation,
        workspace: &mut ProFfnRmsB32,
        out: &mut DeviceBuf,
    ) -> Result<()> {
        self.owner.check()?;
        input.owner.check()?;
        workspace.owner.check()?;
        if !self.source_name.ends_with(".ffn_norm.weight")
            || self.dim != FFN_RMS_COLS
            || input.cols != FFN_RMS_COLS
            || input.rows != FFN_RMS_B32_ROWS
        {
            return Err("Pro FFN RMS requires the learned B32 norm shape".into());
        }
        let f32_bytes = FFN_RMS_ELEMENTS * 4;
        let bf16_bytes = FFN_RMS_ELEMENTS * 2;
        for (buffer, bytes) in [
            (input.buffer(), bf16_bytes),
            (&*out, bf16_bytes),
            (&workspace.wide, f32_bytes),
            (&workspace.normalized, f32_bytes),
            (&self.weight, FFN_RMS_COLS * 4),
        ] {
            if buffer.bytes() != bytes || buffer.is_pinned() || buffer.device() != self.owner.device {
                return Err("Pro B32 FFN RMS requires exact resident owners".into());
            }
        }
        // The internal intermediates and eager output are owned allocations.
        let elements = FFN_RMS_ELEMENTS as u32;
        ig_kernels::unpack_bf16(&mut workspace.wide, input.buffer(), elements)?;
        ig_kernels::rms_norm(
            &mut workspace.normalized,
            &workspace.wide,
            &self.weight,
            FFN_RMS_COLS as u32,
            FFN_RMS_B32_ROWS as u32,
            self.eps,
        )?;
        ig_kernels::pack_bf16(out, &workspace.normalized, elements)?;
        Ok(())
    }

    pub fn apply_bf16(&self, input: &ProBf16Activation) -> Result<ProBf16Activation> {
        self.owner.check()?;
        input.owner.check()?;
        if input.cols != self.dim || input.rows == 0 || input.rows > 128 {
            return Err("Pro norm BF16 input geometry mismatch".into());
        }
        self.apply_f32(&input.widen_f32()?)?.round_bf16()
    }

    /// R2 D: the NextN input norms over one M64 / M128 / M1024 row chunk
    /// (F32 math, BF16 out).
    /// R2 D-3d: the F32 weight and epsilon of a NextN input norm, for the
    /// verify graph's stream launch of the same F32 RMSNorm.
    pub(super) fn nextn_graph_operands(&self) -> Result<(&DeviceBuf, f32)> {
        self.owner.check()?;
        if !matches!(self.source_name.as_str(), "mtp.0.enorm.weight" | "mtp.0.hnorm.weight") || self.dim != 7168 {
            return Err("Pro NextN graph norm requires its official role".into());
        }
        Ok((&self.weight, self.eps))
    }

    pub(super) fn apply_nextn_bf16(&self, input: &ProBf16Activation) -> Result<ProBf16Activation> {
        if !matches!(self.source_name.as_str(), "mtp.0.enorm.weight" | "mtp.0.hnorm.weight")
            || input.cols != self.dim || !matches!(input.rows, 64 | 128 | 1024)
        {
            return Err("Pro NextN input norm requires its official role and a qualified chunk".into());
        }
        self.apply_f32_rows(&input.widen_f32()?, input.rows)?.round_bf16()
    }

    pub(super) fn apply_packed_attention(&self, input: &ProBf16Activation) -> Result<ProBf16Activation> {
        if input.rows <= 128 {
            return self.apply_bf16(input);
        }
        if input.cols != self.dim || !packed_attention_norm_role(&self.source_name, self.dim, input.rows) {
            return Err("Pro wide packed attention norm requires its official role and row extent".into());
        }
        self.apply_f32_rows(&input.widen_f32()?, input.rows)?.round_bf16()
    }

    pub(super) fn apply_packed_ffn(&self, input: &ProBf16Activation) -> Result<ProBf16Activation> {
        // The wide norm also at the 256 / 512 buckets.
        if !matches!(input.rows, 256 | 512 | PRO_WIDE_PACKED_FFN_ROWS) {
            return self.apply_bf16(input);
        }
        if self.dim != 7168 || input.cols != self.dim || !self.source_name.ends_with(".ffn_norm.weight") {
            return Err("Pro wide packed FFN norm requires the official FFN role".into());
        }
        self.apply_f32_rows(&input.widen_f32()?, input.rows)?.round_bf16()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProHcRole {
    Attention(usize),
    Ffn(usize),
    Head,
    /// R2 D: the NextN block's own `mtp.0.hc_head`.
    NextnHead,
}
impl ProHcRole {
    /// The terminal 4-to-1 combine (official head or the NextN block's head).
    pub(super) fn is_head(self) -> bool {
        matches!(self, Self::Head | Self::NextnHead)
    }
    fn names(self) -> Result<(String, String, String)> {
        let prefix = match self {
            Self::Head => "hc_head".to_string(),
            Self::NextnHead => "mtp.0.hc_head".to_string(),
            Self::Attention(l) if l <= crate::real::pro_native::PRO_NEXTN_LAYER => format!("{}hc_attn", crate::real::pro_native::layer_prefix(l)),
            Self::Ffn(l) if l <= crate::real::pro_native::PRO_NEXTN_LAYER => format!("{}hc_ffn", crate::real::pro_native::layer_prefix(l)),
            _ => return Err("Pro HC layer is outside the main 61 layers".into()),
        };
        Ok((
            prefix.clone() + "_fn",
            prefix.clone() + "_base",
            prefix + "_scale",
        ))
    }
}
pub struct ProHcContext {
    function: ProF32Matrix,
    base: DeviceBuf,
    scale: DeviceBuf,
    params: ProMathParams,
    role: ProHcRole,
    owner: ProOperatorOwner,
    source: Arc<ProCheckpoint>,
}
pub struct ProHcGates<'a> {
    post: DeviceBuf,
    comb: DeviceBuf,
    residual: &'a ProBf16Activation,
    role: ProHcRole,
    source: Arc<ProCheckpoint>,
    owner: ProOperatorOwner,
}
pub struct ProHcPre<'a> {
    pub activation: ProBf16Activation,
    pub gates: ProHcGates<'a>,
}
impl ProHcContext {
    pub(super) fn load_b32_terminal_norm(&self, norm: &ProRmsNorm, rank: ProRank) -> Result<DeviceBuf> {
        self.owner.check()?;
        norm.owner.check()?;
        // R2 D-3d: the NextN head and norm feed the same terminal.
        let name = match self.role {
            ProHcRole::Head => "norm.weight",
            ProHcRole::NextnHead => "mtp.0.norm.weight",
            _ => "",
        };
        if name.is_empty() || self.function.explicitly_widened_bf16()
            || norm.source_name != name || norm.dim != 7168 || norm.eps != 1e-6
            || self.params.norm_eps != 1e-6 || self.params.hc_eps != 1e-6
            || norm.owner.device != self.owner.device || !Arc::ptr_eq(&self.source, &norm.source)
            || self.source.config.raw.get("hc_pre_from_prev_sublayer")
                .is_some_and(|value| value.as_bool() != Some(false))
        {
            return Err("Pro B32 terminal requires the official head mHC and norm parameters".into());
        }
        let bytes = raw(&self.source, rank, name, ProTensorFormat::Bf16, &[7168])?;
        self.owner.budget(bytes.len() as u64)?;
        upload(&self.owner, &bytes)
    }

    pub(super) fn load_m8192_mhc_norm(&self, norm: &ProRmsNorm, rank: ProRank) -> Result<DeviceBuf> {
        self.owner.check()?;
        norm.owner.check()?;
        let name = match self.role {
            ProHcRole::Attention(layer) => format!("{}attn_norm.weight", crate::real::pro_native::layer_prefix(layer)),
            ProHcRole::Ffn(layer) => format!("{}ffn_norm.weight", crate::real::pro_native::layer_prefix(layer)),
            ProHcRole::Head | ProHcRole::NextnHead => return Err("M8192 mHC needs learned attention or FFN controls".into()),
        };
        if ig_kernels::capture_status() != 0 || self.function.explicitly_widened_bf16()
            || norm.source_name != name || norm.dim != 7168 || norm.eps != 1e-6
            || self.params.norm_eps != 1e-6 || self.params.hc_eps != 1e-6 || self.params.hc_iters != 20
            || norm.owner.device != self.owner.device || !Arc::ptr_eq(&self.source, &norm.source)
            || self.source.config.raw.get("hc_pre_from_prev_sublayer")
                .is_some_and(|value| value.as_bool() != Some(false))
        {
            return Err("M8192 mHC requires the pinned V4-Pro role, source and norm scalars".into());
        }
        let bytes = raw(&self.source, rank, &name, ProTensorFormat::Bf16, &[7168])?;
        upload(&self.owner, &bytes)
    }

    pub(super) fn load_mhc_b32_norm(&self, norm: &ProRmsNorm, rank: ProRank) -> Result<DeviceBuf> {
        self.owner.check()?;
        norm.owner.check()?;
        let ProHcRole::Ffn(layer) = self.role else {
            return Err("B32 mHC requires the learned FFN controls".into());
        };
        if norm.source_name != format!("{}ffn_norm.weight", crate::real::pro_native::layer_prefix(layer))
            || norm.dim != 7168
            || norm.owner.device != self.owner.device
            || !Arc::ptr_eq(&self.source, &norm.source)
        {
            return Err("B32 mHC norm and FFN controls must share layer, source and device".into());
        }
        // The regular RMS owner stores a widened copy. Upload the checkpoint's
        // original BF16 bytes once during opt-in plan preparation.
        let bytes = raw(&self.source, rank, &norm.source_name, ProTensorFormat::Bf16, &[7168])?;
        upload(&self.owner, &bytes)
    }

    pub fn function(&self) -> &ProF32Matrix {
        &self.function
    }
    pub fn base_buffer(&self) -> &DeviceBuf {
        &self.base
    }
    pub fn scale_buffer(&self) -> &DeviceBuf {
        &self.scale
    }
    pub fn params(&self) -> ProMathParams {
        self.params
    }
    pub fn load(
        source: Arc<ProCheckpoint>,
        rank: ProRank,
        role: ProHcRole,
        device: i32,
        reserve: u64,
    ) -> Result<Self> {
        let params = ProMathParams::from_source(&source)?;
        let (fn_name, base_name, scale_name) = role.names()?;
        let function = ProF32Matrix::load(Arc::clone(&source), rank, &fn_name, device, reserve)?;
        let head = role.is_head();
        let mut b = raw(
            &source,
            rank,
            &base_name,
            ProTensorFormat::F32,
            &[if head { 4 } else { 24 }],
        )?;
        let mut s = raw(
            &source,
            rank,
            &scale_name,
            ProTensorFormat::F32,
            &[if head { 1 } else { 3 }],
        )?;
        // Reuse the selected HC pre-map for Head's identical first-four gate
        // formula. Unused post/comb controls are zero padded, never consumed.
        b.resize(24 * 4, 0);
        s.resize(3 * 4, 0);
        let owner = ProOperatorOwner::new(device, reserve)?;
        owner.budget((b.len() + s.len()) as u64)?;
        let base = upload(&owner, &b)?;
        let scale = upload(&owner, &s)?;
        Ok(Self {
            function,
            base,
            scale,
            params,
            role,
            owner,
            source,
        })
    }
    pub fn role(&self) -> ProHcRole {
        self.role
    }
    pub fn pre<'a>(&self, input: &'a ProBf16Activation) -> Result<ProHcPre<'a>> {
        self.pre_impl(input, ProHcPrePath::Regular)
    }
    /// Gates of `input` computed elsewhere (the varlen mHC plan's pre, which also
    /// applies the learned norm): `post` [rows, 4] and `comb` [rows, 16] F32.
    pub(super) fn gates_from_parts<'a>(
        &self, input: &'a ProBf16Activation, post: DeviceBuf, comb: DeviceBuf,
    ) -> Result<ProHcGates<'a>> {
        self.owner.check()?;
        input.owner.check()?;
        if self.role.is_head() || input.cols != 28672 || post.bytes() != input.rows * 4 * 4
            || comb.bytes() != input.rows * 16 * 4 || input.owner.device != self.owner.device
        {
            return Err("Pro HC gates from parts differ in role or extent".into());
        }
        Ok(ProHcGates { post, comb, residual: input, role: self.role, source: Arc::clone(&self.source), owner: self.owner.child() })
    }
    pub(super) fn pre_packed_ffn<'a>(&self, input: &'a ProBf16Activation) -> Result<ProHcPre<'a>> {
        self.pre_impl(input, ProHcPrePath::PackedFfn)
    }
    pub(super) fn pre_packed_attention<'a>(&self, input: &'a ProBf16Activation) -> Result<ProHcPre<'a>> {
        self.pre_impl(input, ProHcPrePath::PackedAttention)
    }
    pub(super) fn pre_batched_head<'a>(&self, input: &'a ProBf16Activation) -> Result<ProHcPre<'a>> {
        self.pre_impl(input, ProHcPrePath::PackedHead)
    }
    fn pre_impl<'a>(&self, input: &'a ProBf16Activation, path: ProHcPrePath) -> Result<ProHcPre<'a>> {
        self.owner.check()?;
        input.owner.check()?;
        let attention = matches!(self.role, ProHcRole::Attention(_));
        let role = match path {
            ProHcPrePath::Regular => true,
            ProHcPrePath::PackedFfn => matches!(self.role, ProHcRole::Ffn(_)),
            ProHcPrePath::PackedAttention => attention,
            ProHcPrePath::PackedHead => self.role.is_head(),
        };
        let rows_valid = role && hc_pre_rows_admitted(path, input.rows, attention);
        if input.cols != 28672 || !rows_valid {
            return Err("Pro HC residual geometry mismatch".into());
        }
        let wide = input.widen_f32()?;
        let dot = match path {
            ProHcPrePath::Regular => self.function.apply(&wide)?,
            ProHcPrePath::PackedFfn => self.function.apply_packed_ffn(&wide)?,
            ProHcPrePath::PackedAttention => self.function.apply_packed_attention(&wide)?,
            ProHcPrePath::PackedHead => self.function.apply_batched_head_hc(&wide)?,
        };
        let rows = input.rows;
        self.owner
            .budget((rows * (7168 * 2 + 4 * 4 + 16 * 4 + 24 * 4)) as u64)?;
        let mut padded = None;
        if self.role.is_head() {
            let mut target = DeviceBuf::alloc(rows * 24 * 4)?;
            let clear = ig_kernels::zero(&mut target, rows * 24 * 4);
            let done = ig_kernels::sync_per_thread();
            clear?;
            done?;
            ig_kernels::pro_copy_ops::copy_rows(
                &mut target,
                dot.buffer(),
                ig_kernels::pro_copy_ops::ProF32RowCopy {
                    rows,
                    width: 4,
                    src_pitch: 4,
                    dst_pitch: 24,
                    src_column: 0,
                },
            )?;
            padded = Some(target);
        }
        let dot_buffer = padded.as_ref().unwrap_or(dot.buffer());
        let mut post = DeviceBuf::alloc(rows * 4 * 4)?;
        let mut comb = DeviceBuf::alloc(rows * 16 * 4)?;
        let mut data = DeviceBuf::alloc(rows * 7168 * 2)?;
        let call = ig_kernels::mhc_pre_prenorm(
            &mut post,
            &mut comb,
            &mut data,
            dot_buffer,
            input.buffer(),
            &self.scale,
            &self.base,
            rows as u32,
            7168,
            self.params.norm_eps,
            self.params.hc_eps,
            self.params.hc_eps,
            2.0,
            self.params.hc_iters,
        );
        let done = ig_kernels::sync_per_thread();
        call?;
        done?;
        Ok(ProHcPre {
            activation: ProBf16Activation {
                data,
                rows,
                cols: 7168,
                owner: self.owner.child(),
            },
            gates: ProHcGates {
                post,
                comb,
                residual: input,
                role: self.role,
                source: Arc::clone(&self.source),
                owner: self.owner.child(),
            },
        })
    }
    pub fn post(
        &self,
        input: &ProBf16Activation,
        gates: &ProHcGates<'_>,
    ) -> Result<ProBf16Activation> {
        self.owner.check()?;
        input.owner.check()?;
        gates.owner.check()?;
        gates.residual.owner.check()?;
        if self.role.is_head()
            || gates.role != self.role
            || !Arc::ptr_eq(&self.source, &gates.source)
            || input.rows != gates.residual.rows
            || input.cols != 7168
        {
            return Err("Pro HC post role/source/geometry mismatch".into());
        }
        self.post_values(input, gates.residual.buffer(), &gates.post, &gates.comb)
    }

    pub(super) fn post_batched_attention(
        &self,
        input: &ProBf16Activation,
        gates: &[&ProHcGates<'_>],
    ) -> Result<ProBf16Activation> {
        self.owner.check()?;
        input.owner.check()?;
        if input.rows != 32 || input.cols != 7168 || input.owner.device != self.owner.device {
            return Err("Pro B32 attention HC post geometry or owner differs".into());
        }
        let [residual, post, comb] = self.stage_b32_attention_gates(gates)?;
        self.post_values(input, &residual, &post, &comb)
    }

    pub(super) fn stage_b32_attention_gates(
        &self, gates: &[&ProHcGates<'_>],
    ) -> Result<[DeviceBuf; 3]> {
        self.owner.check()?;
        const ROWS: usize = 32;
        const RESIDUAL: usize = 28672 * 2;
        const POST: usize = 4 * 4;
        const COMB: usize = 16 * 4;
        if !matches!(self.role, ProHcRole::Attention(_)) || gates.len() != ROWS {
            return Err("Pro B32 attention HC gate geometry or role differs".into());
        }
        for gates in gates {
            gates.owner.check()?;
            gates.residual.owner.check()?;
            if gates.role != self.role || !Arc::ptr_eq(&self.source, &gates.source)
                || gates.residual.rows != 1 || gates.residual.cols != 28672
                || gates.residual.owner.device != self.owner.device
                || gates.residual.data.bytes() != RESIDUAL || gates.post.bytes() != POST
                || gates.comb.bytes() != COMB
            {
                return Err("Pro B32 attention HC gates do not match the source row".into());
            }
        }
        self.owner.budget((ROWS * (RESIDUAL + POST + COMB)) as u64)?;
        let mut residual = DeviceBuf::alloc(ROWS * RESIDUAL)?;
        let mut post = DeviceBuf::alloc(ROWS * POST)?;
        let mut comb = DeviceBuf::alloc(ROWS * COMB)?;
        let copied = gates.iter().enumerate().try_for_each(|(row, gates)| -> Result<()> {
            ig_kernels::copy_d2d_async(&mut residual, row * RESIDUAL, gates.residual.buffer(), 0, RESIDUAL)?;
            ig_kernels::copy_d2d_async(&mut post, row * POST, &gates.post, 0, POST)?;
            ig_kernels::copy_d2d_async(&mut comb, row * COMB, &gates.comb, 0, COMB)?;
            Ok(())
        });
        let drained = ig_kernels::sync_per_thread();
        copied?;
        drained?;
        Ok([residual, post, comb])
    }

    fn post_values(
        &self, input: &ProBf16Activation, residual: &DeviceBuf, post: &DeviceBuf, comb: &DeviceBuf,
    ) -> Result<ProBf16Activation> {
        let rows = input.rows;
        self.owner.budget((rows * 28672 * 2) as u64)?;
        let mut data = DeviceBuf::alloc(rows * 28672 * 2)?;
        let call = ig_kernels::mhc_post(
            &mut data,
            input.buffer(),
            residual,
            post,
            comb,
            rows as u32,
            7168,
        );
        // H2a: the inputs and gates go back to the stream-ordered pool and the residual's
        // next writer queues behind this read, so a queued varlen layer needs no drain.
        let done = crate::real::pro_packed_attention::varlen::layer_drain(call.is_err());
        call?;
        done?;
        Ok(ProBf16Activation {
            data,
            rows,
            cols: 28672,
            owner: self.owner.child(),
        })
    }
}
impl<'a> ProHcGates<'a> {
    pub(super) fn split_attention_rows<'b>(
        &self, inputs: &'b [ProBf16Activation],
    ) -> Result<Vec<ProHcGates<'b>>> {
        self.owner.check()?;
        const ROWS: usize = 32;
        const POST: usize = 4 * 4;
        const COMB: usize = 16 * 4;
        if !matches!(self.role, ProHcRole::Attention(_)) || self.residual.rows != ROWS
            || inputs.len() != ROWS || self.post.bytes() != ROWS * POST
            || self.comb.bytes() != ROWS * COMB
        {
            return Err("Pro B32 attention gates split extent differs".into());
        }
        let mut output = inputs.iter().map(|residual| {
            residual.owner.check()?;
            if residual.rows != 1 || residual.cols != 28672 || residual.owner.device != self.owner.device {
                return Err("Pro B32 attention gates split owner differs".into());
            }
            self.owner.budget((POST + COMB) as u64)?;
            Ok(ProHcGates {
                post: DeviceBuf::alloc(POST)?,
                comb: DeviceBuf::alloc(COMB)?,
                residual,
                role: self.role,
                source: Arc::clone(&self.source),
                owner: self.owner.child(),
            })
        }).collect::<Result<Vec<_>>>()?;
        let copied = output.iter_mut().enumerate().try_for_each(|(i, row)| -> Result<()> {
            ig_kernels::copy_d2d_async(&mut row.post, 0, &self.post, i * POST, POST)?;
            ig_kernels::copy_d2d_async(&mut row.comb, 0, &self.comb, i * COMB, COMB)?;
            Ok(())
        });
        let drained = ig_kernels::sync_per_thread();
        copied?;
        drained?;
        Ok(output)
    }

    /// Split a packed span aggregate's attention gates into each span's
    /// gates over its own residual (`inputs[i]`, rows `offsets[i]..` of the aggregate).
    pub(super) fn split_attention_spans<'b>(
        &self, inputs: &'b [ProBf16Activation], offsets: &[usize],
    ) -> Result<Vec<ProHcGates<'b>>> {
        self.owner.check()?;
        const POST: usize = 4 * 4;
        const COMB: usize = 16 * 4;
        let rows = self.residual.rows;
        if !matches!(self.role, ProHcRole::Attention(_)) || inputs.len() != offsets.len()
            || self.post.bytes() != rows * POST || self.comb.bytes() != rows * COMB
        {
            return Err("Pro packed span attention gates split extent differs".into());
        }
        let mut output = inputs.iter().zip(offsets).map(|(residual, &offset)| {
            residual.owner.check()?;
            if residual.cols != 28672 || residual.owner.device != self.owner.device
                || offset.checked_add(residual.rows).is_none_or(|end| end > rows)
            {
                return Err("Pro packed span attention gates split owner or extent differs".into());
            }
            self.owner.budget((residual.rows * (POST + COMB)) as u64)?;
            Ok(ProHcGates {
                post: DeviceBuf::alloc(residual.rows * POST)?,
                comb: DeviceBuf::alloc(residual.rows * COMB)?,
                residual,
                role: self.role,
                source: Arc::clone(&self.source),
                owner: self.owner.child(),
            })
        }).collect::<Result<Vec<_>>>()?;
        let copied = output.iter_mut().zip(offsets).try_for_each(|(span, &offset)| -> Result<()> {
            let rows = span.residual.rows;
            ig_kernels::copy_d2d_async(&mut span.post, 0, &self.post, offset * POST, rows * POST)?;
            ig_kernels::copy_d2d_async(&mut span.comb, 0, &self.comb, offset * COMB, rows * COMB)?;
            Ok(())
        });
        // H2a: the aggregate gates go back to the stream-ordered pool after these queued
        // copies, so a queued varlen layer needs no drain.
        let drained = crate::real::pro_packed_attention::varlen::layer_drain(copied.is_err());
        copied?;
        drained?;
        Ok(output)
    }

    pub(super) fn residual_buffer(&self) -> &DeviceBuf {
        self.residual.buffer()
    }

    pub fn post_buffer(&self) -> &DeviceBuf {
        &self.post
    }
    pub fn comb_buffer(&self) -> &DeviceBuf {
        &self.comb
    }
}

/// Rows of a gate|up input SwiGLU takes: up to the largest packed block (8192 rows: an 8192-row
/// long prefill block or the M8192 prompt); its kernels are element- or row-parallel and every
/// buffer is sized from the rows.
pub(super) fn swiglu_geometry_admitted(rows: usize, cols: usize) -> bool {
    cols == 6144 && (1..=ig_kernels::pro_copy_ops::MAX_ROW_COPY_ROWS).contains(&rows)
}

/// FP32 SiLU, multiply and routing weight precede the sole BF16 rounding.
/// The optional per-row weights are explicit F32 device activations.
pub fn pro_swiglu(
    source: &ProCheckpoint,
    input: &ProBf16Activation,
    weights: Option<&ProF32Activation>,
) -> Result<ProBf16Activation> {
    ProMathParams::from_source(source)?;
    input.owner.check()?;
    if !swiglu_geometry_admitted(input.rows, input.cols) {
        return Err("Pro SwiGLU gate|up geometry mismatch".into());
    }
    if let Some(w) = weights {
        w.owner.check()?;
        if w.rows != input.rows
            || w.cols != 1
            || w.buffer().device() != input.buffer().device()
            || w.buffer().is_pinned()
            || w.buffer().bytes() < input.rows * 4
        {
            return Err("Pro SwiGLU routing-weight geometry/owner mismatch".into());
        }
    }
    let rows = input.rows;
    let bytes = rows * 3072 * 4;
    input.owner.budget((5 * bytes + rows * 3072 * 2) as u64)?;
    let wide = input.widen_f32()?;
    let mut gate = DeviceBuf::alloc(bytes)?;
    let mut up = DeviceBuf::alloc(bytes)?;
    for (output, column) in [(&mut gate, 0), (&mut up, 3072)] {
        ig_kernels::pro_copy_ops::copy_rows(
            output,
            wide.buffer(),
            ig_kernels::pro_copy_ops::ProF32RowCopy {
                rows,
                width: 3072,
                src_pitch: 6144,
                dst_pitch: 3072,
                src_column: column,
            },
        )?;
    }
    let mut data = DeviceBuf::alloc(bytes)?;
    let call = if let Some(weight) = weights {
        ig_kernels::swiglu_rows(
            &mut data,
            &gate,
            &up,
            weight.buffer(),
            3072,
            rows as u32,
            10.0,
            3,
        )
    } else {
        ig_kernels::swiglu(&mut data, &gate, &up, (rows * 3072) as u32, 10.0, 1.0, 3)
    };
    let done = ig_kernels::sync_per_thread();
    call?;
    done?;
    ProF32Activation {
        data,
        rows,
        cols: 3072,
        owner: input.owner.child(),
    }
    .round_bf16()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SwiGLU takes a gate|up input of up to 8192 rows (the M8192 prompt or an 8192-row long
    /// prefill block): 6144 rows, its old bound, and every count below keep working, 8193 rows and
    /// other widths are refused.
    #[test]
    fn swiglu_takes_up_to_8192_rows() {
        for rows in [1, 32, 128, 1024, 6144, 6145, 8192] {
            assert!(swiglu_geometry_admitted(rows, 6144), "{rows}");
        }
        assert!(!swiglu_geometry_admitted(0, 6144) && !swiglu_geometry_admitted(8193, 6144));
        assert!(!swiglu_geometry_admitted(128, 3072));
    }

    fn params() -> Value {
        serde_json::json!({"rms_norm_eps":1e-6,"hc_eps":1e-6,"hc_sinkhorn_iters":20,
        "hc_mult":4,"swiglu_limit":10.0,"routed_scaling_factor":2.5,"scoring_func":"sqrtsoftplus"})
    }
    #[test]
    fn actual_pro_control_params_and_non_flash_defaults() {
        let p = ProMathParams::parse(&params()).unwrap();
        assert_eq!(p.hc_iters, 20);
        assert_eq!(p.route_scale, 2.5);
        for (key, value) in [
            ("rms_norm_eps", serde_json::json!(0)),
            ("hc_eps", Value::Null),
            ("hc_mult", serde_json::json!(8)),
            ("hc_sinkhorn_iters", serde_json::json!(0)),
            ("swiglu_limit", serde_json::json!(7)),
            ("scoring_func", serde_json::json!("sigmoid")),
        ] {
            let mut raw = params();
            raw[key] = value;
            assert!(ProMathParams::parse(&raw).is_err());
        }
    }
    #[test]
    fn wide_attention_norm_matches_only_checkpoint_roles_and_exact_spans() {
        let query = "layers.2.attn.q_norm.weight";
        let compressed = "layers.2.attn.compressor.norm.weight";
        let index = "layers.2.attn.indexer.compressor.norm.weight";
        assert!(packed_attention_norm_role("layers.2.attn_norm.weight", 7168, 1024));
        assert!(packed_attention_norm_role(query, 1536, 1024));
        assert!(packed_attention_norm_role(compressed, 512, 256));
        assert!(packed_attention_norm_role(index, 128, 256));
        // The 256 / 512 row buckets of a packed span aggregate.
        for rows in [256, 512] {
            assert!(packed_attention_norm_role("layers.2.attn_norm.weight", 7168, rows));
            assert!(packed_attention_norm_role(query, 1536, rows));
        }
        for rows in [128, 255, 257, 511, 513, 1023, 1025] {
            assert!(!packed_attention_norm_role(query, 1536, rows));
            assert!(!packed_attention_norm_role("layers.2.attn_norm.weight", 7168, rows));
        }
        assert!(!packed_attention_norm_role(compressed, 512, 512));
        assert!(!packed_attention_norm_role(compressed, 512, 1024));
        assert!(!packed_attention_norm_role(index, 128, 255));
        assert!(!packed_attention_norm_role("layers.2.ffn_norm.weight", 7168, 1024));
    }

    #[test]
    fn norm_and_hc_roles_are_explicit() {
        assert_eq!(norm_dim("norm.weight"), Some(7168));
        assert_eq!(norm_dim("layers.4.attn.q_norm.weight"), Some(1536));
        assert_eq!(
            norm_dim("layers.4.attn.indexer.compressor.norm.weight"),
            Some(128)
        );
        assert!(norm_dim("head.weight").is_none());
        assert!(ProHcRole::Attention(62).names().is_err());
        assert_eq!(ProHcRole::Attention(61).names().unwrap().0, "mtp.0.hc_attn_fn");
        assert_eq!(ProHcRole::NextnHead.names().unwrap().0, "mtp.0.hc_head_fn");
        assert_eq!(ProHcRole::Head.names().unwrap().0, "hc_head_fn");
    }
}
