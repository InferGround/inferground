//! Pro native DeepGEMM consumers, using the approved hash-pinned C ABI.
//! E4M3 activations use K=128 scales; FP4 weights use logical K=32 scales.
//! Masked allocation M is always 128, independently of valid row counts.
use super::pro_native::{PRO_WQKV_HIDDEN, PRO_WQKV_KV, PRO_WQKV_Q, PRO_WQKV_ROWS};
use super::pro_ops::ProOperatorOwner;
use super::{
    DeviceBuf, ProBf16Activation, ProCheckpoint, ProDeviceExpertLayer, ProDeviceTensor,
    ProFp8Activation, ProHostTensor, ProRank, Result,
};
use ig_kernels::pro_copy_ops::{copy_row_words_async, ProF32RowCopy};
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};

static BACKEND_OWNER: Mutex<()> = Mutex::new(());

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProGemmGeometry {
    pub groups: usize,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub fp4: bool,
}
impl ProGemmGeometry {
    /// A, A scale, B, B scale and BF16 output byte lengths.
    pub fn bytes(self) -> Result<[usize; 5]> {
        let valid = if self.fp4 {
            self.groups == 48
                && self.m == 128
                && matches!((self.n, self.k), (6144, 7168) | (7168, 3072))
        } else {
            self.groups == 1
                && (matches!(self.m, 1 | 8 | 64 | 128 | 1024)
                    || (self.m == 8192
                        && matches!((self.n, self.k),
                            (PRO_WQKV_ROWS, PRO_WQKV_HIDDEN) | (65536, 1536)
                            | (8192, 1536) | (7168, 16384)))
                    || (crate::pro_schedule::DECODE_GRAPH_BUCKETS.contains(&self.m)
                        && matches!((self.n, self.k),
                        (7168, 16384) | (1536, 7168) | (65536, 1536) | (512, 7168) | (8192, 1536)
                         | (6144, 7168) | (7168, 3072) | (PRO_WQKV_ROWS, PRO_WQKV_HIDDEN))))
                && matches!(
                    (self.n, self.k),
                    (1536, 7168)
                        | (65536, 1536)
                        | (512, 7168)
                        | (PRO_WQKV_ROWS, PRO_WQKV_HIDDEN)
                        | (7168, 16384)
                        | (8192, 1536)
                        | (3072, 7168)
                        | (6144, 7168)
                        | (7168, 3072)
                )
                // The attention projections of a packed span aggregate
                // at the 256 / 512 row buckets (their kernels are compiled ahead of time).
                || (self.groups == 1 && matches!(self.m, 256 | 512)
                    && matches!((self.n, self.k), (1536, 7168) | (PRO_WQKV_ROWS, PRO_WQKV_HIDDEN)
                        | (65536, 1536) | (512, 7168) | (8192, 1536) | (7168, 16384)))
                // R2 D: NextN e_proj / h_proj, applied in M1024 (prefill) or
                // padded M64 / M128 (decode) row chunks.
                || (self.groups == 1 && (self.n, self.k) == (7168, 7168) && matches!(self.m, 1 | 64 | 128 | 1024))
        };
        if !valid {
            return Err("Pro DeepGEMM geometry is outside the frozen qualification set".into());
        }
        Ok(self.operand_bytes())
    }

    fn upstream_shared_bytes(self) -> Result<[usize; 5]> {
        use super::pro_megamoe_runtime::FULL_PREFILL_ROWS;
        if self.groups != 1 || self.fp4 || !matches!((self.n, self.k), (6144, 7168) | (7168, 3072)) {
            return Err("Pinned shared FP8 GEMM geometry differs".into());
        }
        if self.m == FULL_PREFILL_ROWS {
            return Ok(self.operand_bytes());
        }
        self.bytes()
    }

    fn operand_bytes(self) -> [usize; 5] {
        let g = self.groups;
        let m = self.m;
        let n = self.n;
        let k = self.k;
        let sf_a = g * m.div_ceil(4) * 4 * (k / 128).div_ceil(4) * 4;
        let gran_b = if self.fp4 { 32 } else { 128 };
        [
            g * m * k,
            sf_a,
            g * n * k / if self.fp4 { 2 } else { 1 },
            g * n.div_ceil(4) * 4 * (k / gran_b).div_ceil(4) * 4,
            g * m * n * 2,
        ]
    }
}

#[cfg(test)]
mod full_shared_geometry_tests {
    use super::*;

    #[test]
    fn only_pinned_shared_fp8_gemms_admit_exact_m8192() {
        let gate = ProGemmGeometry { groups: 1, m: 8192, n: 6144, k: 7168, fp4: false };
        let down = ProGemmGeometry { n: 7168, k: 3072, ..gate };
        assert_eq!(gate.upstream_shared_bytes().unwrap(),
                   [58_720_256, 458_752, 44_040_192, 344_064, 100_663_296]);
        assert_eq!(down.upstream_shared_bytes().unwrap(),
                   [25_165_824, 196_608, 22_020_096, 172_032, 117_440_512]);
        assert!(gate.bytes().is_err());
        for unsupported in [
            ProGemmGeometry { m: 8191, ..gate },
            ProGemmGeometry { m: 8193, ..gate },
            ProGemmGeometry { m: 8320, ..gate },
            ProGemmGeometry { n: 3072, ..gate },
            ProGemmGeometry { groups: 2, ..gate },
            ProGemmGeometry { fp4: true, ..gate },
        ] {
            assert!(unsupported.upstream_shared_bytes().is_err());
        }
    }
}

fn fp8_role(name: &str) -> bool {
    [
        ".attn.wq_a.weight",
        ".attn.wq_b.weight",
        ".attn.wkv.weight",
        ".attn.wo_b.weight",
        ".attn.indexer.wq_b.weight",
        ".ffn.shared_experts.w1.weight",
        ".ffn.shared_experts.w2.weight",
        ".ffn.shared_experts.w3.weight",
    ]
    .iter()
    .any(|suffix| crate::real::pro_native::is_layer_tensor(name) && name.ends_with(suffix))
        || matches!(name, "mtp.0.e_proj.weight" | "mtp.0.h_proj.weight")
}

/// Serializes the process-global C ABI runtime. One process owns one rank;
/// all calls use its original host thread and CUDA per-thread stream.
pub struct ProDeepGemmContext {
    owner: ProOperatorOwner,
    rank: ProRank,
    _backend: MutexGuard<'static, ()>,
}
impl ProDeepGemmContext {
    pub fn rank(&self) -> ProRank {
        self.rank
    }
    pub fn available() -> bool {
        cfg!(ig_fp8_gemm)
    }
    /// The compiler is the runtime's read-only stub, or a stub of the same name the
    /// launcher wrote elsewhere (`inferground serve` writes one into the run directory:
    /// the release asset does not keep the runtime stub's executable bit).
    pub fn new(root: &Path, rank: ProRank, device: i32, reserve: u64) -> Result<Self> {
        let compiler = std::env::var_os("DG_JIT_NVCC_COMPILER").map(std::path::PathBuf::from)
            .filter(|path| path.is_absolute() && path.file_name().is_some_and(|name| name == "nvcc-readonly"))
            .unwrap_or_else(|| root.join("nvcc-readonly"));
        Self::open(root, &compiler, rank, device, reserve)
    }

    fn open(root: &Path, compiler: &Path, rank: ProRank, device: i32, reserve: u64) -> Result<Self> {
        if !Self::available() {
            return Err("Pro GEMM requires IG_FP8_GEMM=1; no legacy fallback".into());
        }
        if !root.is_absolute()
            || !root.join("include/deep_gemm").is_dir()
            || !root.join("manifest.json").is_file()
            || !root.join("nvcc-readonly").is_file()
            || std::env::var_os("DG_JIT_CACHE_DIR").is_none()
            || std::env::var_os("DG_JIT_NVCC_COMPILER").as_deref() != Some(compiler.as_os_str())
        {
            return Err(
                "Pro GEMM requires the verified precompiled runtime and explicit DG_JIT cache"
                    .into(),
            );
        }
        let backend = BACKEND_OWNER
            .try_lock()
            .map_err(|_| "Pro DeepGEMM process already has an operator owner")?;
        let owner = ProOperatorOwner::new(device, reserve)?;
        #[cfg(ig_fp8_gemm)]
        {
            use ig_kernels::deepgemm_abi as dg;
            dg::set_mk_alignment(128)?;
            dg::init(root.to_str().ok_or("Pro runtime path must be UTF-8")?)?;
            if dg::mk_alignment() != 128 {
                return Err("Pro masked GEMM requires physical M alignment 128".into());
            }
        }
        Ok(Self {
            owner,
            rank,
            _backend: backend,
        })
    }
    pub fn load_fp8(&self, source: Arc<ProCheckpoint>, name: &str) -> Result<ProFp8Matrix> {
        self.owner.check()?;
        if !fp8_role(name) {
            return Err("Pro native FP8 consumer refuses this matrix role".into());
        }
        let mut host = source.read(self.rank, name)?;
        // R3 FP4 accuracy simulation: requantize the selected projections at load.
        if let (Some(role), ProHostTensor::Fp8(layout)) = (crate::real::pro_r3_fp4_sim::role_of(name), &mut host) {
            if crate::real::pro_r3_fp4_sim::wants(role) {
                let (rows, cols, tma) = (layout.rows, layout.cols, layout.tma_mn);
                let stats = crate::real::pro_r3_fp4_sim::simulate_role(
                    role, &mut layout.weight, &mut layout.sf_packed, rows, cols, |row, block| (block / 4) * tma + row,
                )?;
                crate::real::pro_r3_fp4_sim::record(stats);
            }
        }
        let ProHostTensor::Fp8(layout) = &host else {
            return Err("Pro FP8 matrix source dtype mismatch".into());
        };
        let (n, k) = (layout.rows, layout.cols);
        let geometry = ProGemmGeometry {
            groups: 1,
            m: 1,
            n,
            k,
            fp4: false,
        };
        let bytes = geometry.bytes()?;
        if layout.gran_k != 128
            || layout.gran_mn != 128
            || layout.weight.len() != bytes[2]
            || layout.sf_packed.len() * 4 != bytes[3]
            || layout.weight.iter().any(|v| v & 0x7f == 0x7f)
            || layout
                .sf_packed
                .iter()
                .any(|v| v.to_le_bytes().contains(&255))
        {
            return Err("Pro FP8 matrix has invalid geometry or nonfinite source values".into());
        }
        self.owner.budget((bytes[2] + bytes[3]) as u64)?;
        let fp4 = crate::real::pro_r3_fp4::dense_role(name);
        let weight = if fp4 { upload_fp4(layout)? } else { host.upload()? };
        Ok(ProFp8Matrix {
            weight,
            source_name: name.to_string(),
            n,
            k,
            rank: self.rank,
            source,
            owner: self.owner.child(),
            fp4,
        })
    }
    /// Loads one replicated fused projection with Q rows followed by KV rows.
    pub fn load_fused_wqkv(
        &self,
        source: Arc<ProCheckpoint>,
        layer: usize,
    ) -> Result<ProFusedWqkvProjection> {
        self.owner.check()?;
        let mut host = source.read_fused_wqkv(layer)?;
        // R3 FP4 accuracy simulation of the fused WQ_A / WKV rows.
        if let ProHostTensor::Fp8(layout) = &mut host {
            if crate::real::pro_r3_fp4_sim::wants("wqkv") && crate::real::pro_r3_fp4_sim::covers_layer(layer) {
                let (rows, cols, tma) = (layout.rows, layout.cols, layout.tma_mn);
                let stats = crate::real::pro_r3_fp4_sim::simulate_role(
                    "wqkv", &mut layout.weight, &mut layout.sf_packed, rows, cols, |row, block| (block / 4) * tma + row,
                )?;
                crate::real::pro_r3_fp4_sim::record(stats);
            }
        }
        let ProHostTensor::Fp8(layout) = &host else {
            return Err("Pro fused WQA/WKV source dtype differs".into());
        };
        self.owner
            .budget((layout.weight.len() + layout.sf_bytes_len()) as u64)?;
        let fp4 = crate::real::pro_r3_fp4::fused_role(layer);
        Ok(ProFusedWqkvProjection {
            matrix: ProFp8Matrix {
                weight: if fp4 { upload_fp4(layout)? } else { host.upload()? },
                source_name: layout.name.clone(),
                n: layout.rows,
                k: layout.cols,
                rank: self.rank,
                source,
                owner: self.owner.child(),
                fp4,
            },
        })
    }

    /// Consumes P1 resident ownership without converting any native weights.
    pub fn adopt_experts(
        &self,
        source: Arc<ProCheckpoint>,
        resident: ProDeviceExpertLayer,
    ) -> Result<ProMxfp4Layer> {
        self.owner.check()?;
        if resident.rank != self.rank
            || resident.layer > crate::real::pro_native::PRO_NEXTN_LAYER
            || resident.gate_rows != 3072
            || resident.gate_cols_packed != 3584
            || resident.down_rows != 7168
            || resident.down_cols_packed != 1536
        {
            return Err("Pro expert layer does not match the rank/geometry owner".into());
        }
        for (tensor, n, k) in [
            (&resident.gate_up, 6144, 7168),
            (&resident.down, 7168, 3072),
        ] {
            let shape = ProGemmGeometry {
                groups: 48,
                m: 128,
                n,
                k,
                fp4: true,
            };
            let bytes = shape.bytes()?;
            check_tensor(tensor, &self.owner, bytes[2], bytes[3])?;
        }
        // Cold adoption validation checks the actual resident scale bytes.
        // No weight payload or activation is staged through the host hot path.
        // P1 read() intentionally does not expose scale-only tensors as weights.
        for tensor in [&resident.gate_up, &resident.down] {
            let scales = tensor
                .scales
                .as_ref()
                .ok_or("Pro expert scale owner absent")?;
            let mut bytes = vec![0u8; scales.bytes()];
            scales.read(0, &mut bytes)?;
            if bytes.contains(&255) {
                return Err("Pro expert resident UE8M0 contains NaN scale".into());
            }
        }
        Ok(ProMxfp4Layer {
            resident,
            source,
            owner: self.owner.child(),
        })
    }
    pub fn mask(&self, counts: &[i32; 48]) -> Result<ProExpertMask> {
        self.owner.check()?;
        check_counts(counts)?;
        self.owner.budget(48 * 4)?;
        let mut data = DeviceBuf::alloc(48 * 4)?;
        let bytes: Vec<_> = counts.iter().flat_map(|v| v.to_le_bytes()).collect();
        data.write(0, &bytes)?;
        Ok(ProExpertMask {
            data,
            rank: self.rank,
            counts: *counts,
            owner: self.owner.child(),
        })
    }
}

fn check_counts(counts: &[i32; 48]) -> Result<()> {
    if counts.iter().any(|n| !(0..=128).contains(n)) {
        return Err("Pro expert valid rows must lie in 0..128".into());
    }
    Ok(())
}
fn check_buf(buffer: &DeviceBuf, owner: &ProOperatorOwner, bytes: usize) -> Result<()> {
    owner.check()?;
    if buffer.bytes() < bytes || buffer.device() != owner.device || buffer.is_pinned() {
        return Err("Pro GEMM requires a complete resident buffer on its selected device".into());
    }
    Ok(())
}
fn check_tensor(
    tensor: &ProDeviceTensor,
    owner: &ProOperatorOwner,
    weight: usize,
    scales: usize,
) -> Result<()> {
    check_buf(&tensor.weight, owner, weight)?;
    check_buf(
        tensor
            .scales
            .as_ref()
            .ok_or("Pro GEMM scale owner absent")?,
        owner,
        scales,
    )
}
fn disjoint(a: &DeviceBuf, alen: usize, b: &DeviceBuf, blen: usize) -> bool {
    let ap = a.ptr() as usize;
    let bp = b.ptr() as usize;
    match (ap.checked_add(alen), bp.checked_add(blen)) {
        (Some(ae), Some(be)) => ae <= bp || be <= ap,
        _ => false,
    }
}

const SHARED_GATE_ROWS: usize = 3072;
const SHARED_INPUT_COLS: usize = 7168;
const SHARED_PACKED_SCALE_COLUMNS: usize = SHARED_INPUT_COLS / 512;

fn shared_gate_up_regions(
    row_bytes: usize, columns: usize,
) -> impl Iterator<Item = (usize, usize, usize, usize)> {
    (0..columns).flat_map(move |column| {
        let source = column * row_bytes;
        let destination = 2 * source;
        [(0, source, destination, row_bytes), (1, source, destination + row_bytes, row_bytes)]
    })
}

/// The fused GEMM owns one official weight image and returns the two
/// contiguous BF16 activations expected by the existing attention consumers.
pub struct ProFusedWqkvProjection {
    matrix: ProFp8Matrix,
}

impl ProFusedWqkvProjection {
    pub fn weight(&self) -> &ProDeviceTensor {
        self.matrix.weight()
    }

    /// # Safety
    /// Keep input, output and weights on the replay stream through graph destruction.
    pub(super) unsafe fn enqueue_attention_b32(
        &self, context: &ProDeepGemmContext, input: &ProFp8Activation,
        out: &mut DeviceBuf, stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        unsafe {
            self.matrix.enqueue_attention_b32(
                context, input, out, AttentionB32Projection::FusedQkv, stream,
            )
        }
    }

    /// Preserve the Q-first fused row so the full prefill writer can use its
    /// strided KV tail directly.
    pub(super) fn apply_full_prefill(
        &self,
        context: &ProDeepGemmContext,
        input: &ProBf16Activation,
    ) -> Result<ProBf16Activation> {
        if input.rows != 8192 {
            return Err("Pro full prefill WQKV requires 8192 rows".into());
        }
        self.matrix.apply_bf16(context, input)
    }

    pub fn apply(
        &self,
        context: &ProDeepGemmContext,
        input: &ProFp8Activation,
    ) -> Result<(ProBf16Activation, ProBf16Activation)> {
        let rows = input.rows;
        let shape = ProGemmGeometry {
            groups: input.groups,
            m: rows,
            n: PRO_WQKV_ROWS,
            k: PRO_WQKV_HIDDEN,
            fp4: false,
        };
        if rows == 8192 {
            return Err("Pro full prefill uses the fused WQKV owner".into());
        }
        let fused_bytes = shape.bytes()?[4];
        self.matrix.owner.budget((2 * fused_bytes) as u64)?;
        let fused = self.matrix.apply(context, input)?;
        self.split_fused(fused)
    }

    /// Varlen 2048: the fused projection of a 2048-row block (BF16 rows), quantized and
    /// projected in 1024-row pieces ([`ProFp8Matrix::apply_bf16_pieces`]), then split once.
    pub(super) fn apply_bf16_pieces(
        &self,
        context: &ProDeepGemmContext,
        input: &ProBf16Activation,
    ) -> Result<(ProBf16Activation, ProBf16Activation)> {
        self.matrix.owner.budget((input.rows * PRO_WQKV_ROWS * 2) as u64)?;
        let fused = self.matrix.apply_bf16_pieces(context, input)?;
        self.split_fused(fused)
    }

    /// The fused rows' Q and KV columns as two compact activations.
    fn split_fused(&self, fused: ProBf16Activation) -> Result<(ProBf16Activation, ProBf16Activation)> {
        let rows = fused.rows;
        if fused.cols != PRO_WQKV_ROWS {
            return Err("Pro fused WQKV output width differs".into());
        }
        let [q_copy, kv_copy] = fused_wqkv_windows(rows);
        let split = |cols, window| -> Result<ProBf16Activation> {
            let mut data = DeviceBuf::alloc(rows * cols * 2)?;
            // H2a: the fused rows go back to the stream-ordered pool behind these queued
            // copies, so a queued varlen layer needs no drain (elsewhere: drained as before).
            let copied = copy_row_words_async(&mut data, 0, fused.buffer(), window);
            let drained = crate::real::pro_packed_attention::varlen::layer_drain(copied.is_err());
            copied?;
            drained?;
            Ok(ProBf16Activation {
                data,
                rows,
                cols,
                owner: self.matrix.owner.child(),
            })
        };
        let q = split(PRO_WQKV_Q, q_copy)?;
        let kv = split(PRO_WQKV_KV, kv_copy)?;
        Ok((q, kv))
    }
}

pub(crate) fn fused_wqkv_windows(rows: usize) -> [ProF32RowCopy; 2] {
    // CUDA 2D D2D copy uses byte extents. Two BF16 lanes have one
    // 4-byte copy unit, and every column and pitch is even.
    [(0, PRO_WQKV_Q), (PRO_WQKV_Q, PRO_WQKV_KV)].map(|(column, width)| ProF32RowCopy {
        rows,
        width: width / 2,
        src_pitch: PRO_WQKV_ROWS / 2,
        dst_pitch: width / 2,
        src_column: column / 2,
    })
}

#[derive(Clone, Copy)]
pub(super) enum AttentionB32Projection {
    FusedQkv,
    Query,
    IndexQuery,
}

impl AttentionB32Projection {
    fn weight(self) -> (&'static str, usize, usize) {
        match self {
            Self::FusedQkv => (".attn.wqkv_a.weight", PRO_WQKV_ROWS, PRO_WQKV_HIDDEN),
            Self::Query => (".attn.wq_b.weight", 65536, PRO_WQKV_Q),
            Self::IndexQuery => (".attn.indexer.wq_b.weight", 8192, PRO_WQKV_Q),
        }
    }
}

pub struct ProFp8Matrix {
    weight: ProDeviceTensor,
    pub source_name: String,
    n: usize,
    k: usize,
    rank: ProRank,
    pub source: Arc<ProCheckpoint>,
    owner: ProOperatorOwner,
    /// R3 FP4 stage A: `weight` holds packed MXFP4 codes with per-32 scales.
    fp4: bool,
}
impl ProFp8Matrix {
    pub fn n(&self) -> usize {
        self.n
    }
    pub fn k(&self) -> usize {
        self.k
    }
    pub fn weight(&self) -> &ProDeviceTensor {
        &self.weight
    }
    /// The shared FP8 projection is plain [gate; up], unlike routed MegaMoE.
    /// Preserve row-major weight bytes and each MN-major packed scale column.
    pub(super) fn merge_shared_gate_up(gate: Self, up: Self, layer: usize) -> Result<Self> {
        gate.owner.check()?;
        up.owner.check()?;
        let base = format!("{}ffn.shared_experts", crate::real::pro_native::layer_prefix(layer));
        if gate.source_name != format!("{base}.w1.weight")
            || up.source_name != format!("{base}.w3.weight")
            || (gate.n, gate.k) != (SHARED_GATE_ROWS, SHARED_INPUT_COLS)
            || (up.n, up.k) != (gate.n, gate.k)
            || gate.rank != up.rank
            || gate.owner.device != up.owner.device
            || !Arc::ptr_eq(&gate.source, &up.source)
        {
            return Err("Pro shared gate/up matrices differ in layer, geometry or owner".into());
        }
        let shape = ProGemmGeometry {
            groups: 1, m: 1, n: 2 * SHARED_GATE_ROWS, k: SHARED_INPUT_COLS, fp4: false,
        };
        let sizes = shape.bytes()?;
        gate.owner.budget((sizes[2] + sizes[3]) as u64)?;
        let mut weight = DeviceBuf::alloc(sizes[2])?;
        let mut scales = DeviceBuf::alloc(sizes[3])?;
        let source_scales = [
            gate.weight.scales.as_ref().ok_or("Pro shared gate scale owner absent")?,
            up.weight.scales.as_ref().ok_or("Pro shared up scale owner absent")?,
        ];
        let source_weights = [&gate.weight.weight, &up.weight.weight];
        for (pair, bytes) in [(source_weights, sizes[2]), (source_scales, sizes[3])] {
            for buffer in pair {
                check_buf(buffer, &gate.owner, bytes / 2)?;
                if buffer.bytes() != bytes / 2 {
                    return Err("Pro shared gate/up projection has a noncompact resident image".into());
                }
            }
        }
        check_buf(&weight, &gate.owner, sizes[2])?;
        check_buf(&scales, &gate.owner, sizes[3])?;
        let copy = (|| -> Result<()> {
            for (src, from, to, bytes) in shared_gate_up_regions(sizes[2] / 2, 1) {
                ig_kernels::copy_d2d_async(&mut weight, to, source_weights[src], from, bytes)?;
            }
            for (src, from, to, bytes) in shared_gate_up_regions(4 * SHARED_GATE_ROWS, SHARED_PACKED_SCALE_COLUMNS) {
                ig_kernels::copy_d2d_async(&mut scales, to, source_scales[src], from, bytes)?;
            }
            Ok(())
        })();
        if let Err(error) = ig_kernels::sync_per_thread() {
            // An uncertain copy drain leaves the source addresses in use.
            eprintln!("Pro shared gate/up copy drain failed: {error}");
            std::process::exit(1);
        }
        copy?;
        Ok(Self {
            weight: ProDeviceTensor { weight, scales: Some(scales) },
            source_name: format!("{base}.gate_up"),
            n: shape.n,
            k: shape.k,
            rank: gate.rank,
            source: gate.source,
            owner: gate.owner,
            fp4: false,
        })
    }

    pub(super) fn requantize_megamoe_shared(&mut self, runtime: &super::ProMegaMoeRuntime) -> Result<()> {
        self.owner.check()?;
        runtime.requantize_w4a4_shared(self.rank, &mut self.weight, self.n, self.k)
    }
    pub(super) fn apply_upstream_shared(
        &self,
        context: &ProDeepGemmContext,
        input: &ProFp8Activation,
        operators: &super::pro_megamoe_weights::ProSharedOps,
    ) -> Result<ProBf16Activation> {
        let shape = ProGemmGeometry {
            groups: 1, m: input.rows, n: self.n, k: self.k, fp4: false,
        };
        let bytes = shape.upstream_shared_bytes()?[4];
        self.owner.budget(bytes as u64)?;
        let output = DeviceBuf::alloc(bytes)?;
        let operands = self.upstream_shared_operands(context, input, &output)?;
        operators.gemm(self.owner.device, &operands)?;
        Ok(ProBf16Activation { data: output, rows: input.rows, cols: self.n, owner: self.owner.child() })
    }

    /// # Safety
    /// The input and output must remain resident on the supplied stream.
    pub(super) unsafe fn enqueue_upstream_shared(
        &self,
        context: &ProDeepGemmContext,
        input: &ProFp8Activation,
        output: &mut DeviceBuf,
        operators: &super::pro_megamoe_weights::ProSharedOps,
        stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        use super::pro_megamoe_runtime::FULL_PREFILL_ROWS;
        if (input.rows != FULL_PREFILL_ROWS && !crate::pro_schedule::DECODE_GRAPH_BUCKETS.contains(&input.rows))
            || output.bytes() != input.rows * self.n * 2
        {
            return Err("Pinned shared FP8 GEMM requires exact resident decode or M8192 output".into());
        }
        let operands = self.upstream_shared_operands(context, input, output)?;
        unsafe { operators.enqueue_gemm(self.owner.device, &operands, stream) }
    }

    fn upstream_shared_operands(
        &self,
        context: &ProDeepGemmContext,
        input: &ProFp8Activation,
        output: &DeviceBuf,
    ) -> Result<[super::pro_megamoe_abi::Tensor; 5]> {
        use super::pro_megamoe_abi::{Tensor, BF16, FP8_E4M3, I32};
        self.owner.check()?;
        input.owner.check()?;
        context.owner.check()?;
        let (m, n, k) = (input.rows, self.n, self.k);
        if self.rank != context.rank || input.groups != 1 || input.cols != k
            || !matches!((n, k), (6144, 7168) | (7168, 3072))
        {
            return Err("Pinned shared FP8 GEMM owner or geometry differs".into());
        }
        let [a, sa, b, sb, d] =
            (ProGemmGeometry { groups: 1, m, n, k, fp4: false }).upstream_shared_bytes()?;
        let weight_scale = self.weight.scales.as_ref().ok_or("Pinned shared FP8 weights require scales")?;
        for (buffer, bytes) in [(input.buffer(), a), (input.scales(), sa),
                                (&self.weight.weight, b), (weight_scale, sb)] {
            check_buf(buffer, &self.owner, bytes)?;
        }
        check_buf(output, &self.owner, d)?;
        let tensor = |buf: &DeviceBuf, rows, cols, row_stride, col_stride, dtype| Tensor {
            data: buf.ptr() as *mut std::ffi::c_void,
            bytes: buf.bytes() as u64,
            sizes: [rows as i64, cols as i64, 0],
            strides: [row_stride as i64, col_stride as i64, 0],
            ndim: 2,
            dtype,
        };
        Ok([
            tensor(input.buffer(), m, k, k, 1, FP8_E4M3),
            tensor(input.scales(), m, k / 512, 1, m.div_ceil(4) * 4, I32),
            tensor(&self.weight.weight, n, k, k, 1, FP8_E4M3),
            tensor(weight_scale, n, k / 512, 1, n, I32),
            tensor(output, m, n, n, 1, BF16),
        ])
    }
    /// Varlen 2048: quantize and project a block of more than 1024 BF16 rows (the
    /// 2048-row varlen block) in 1024-row pieces, into one output. Each piece is the FP8
    /// activation quantization and the M1024 DeepGEMM projection a 1024-row block runs
    /// (both act row by row), so every output row is the one a 1024-row block computes;
    /// no M2048 kernel is needed.
    pub(super) fn apply_bf16_pieces(
        &self,
        context: &ProDeepGemmContext,
        input: &ProBf16Activation,
    ) -> Result<ProBf16Activation> {
        use crate::real::pro_packed_attention::varlen::{big_varlen_pieces, row_bytes_view};
        if input.cols != self.k {
            return Err("Pro FP8 projection pieces input geometry differs".into());
        }
        let pieces = big_varlen_pieces(input.rows)?;
        let row_bytes = self.n * 2;
        self.owner.budget((input.rows * row_bytes) as u64)?;
        let output = DeviceBuf::alloc(input.rows * row_bytes)?;
        for piece in pieces {
            let quantized = input.row_view(piece.clone())?.quantize_fp8(1, piece.len())?;
            self.apply_into(context, &quantized, &mut row_bytes_view(&output, &piece, row_bytes))?;
        }
        Ok(ProBf16Activation { data: output, rows: input.rows, cols: self.n, owner: self.owner.child() })
    }

    pub fn apply(
        &self,
        context: &ProDeepGemmContext,
        input: &ProFp8Activation,
    ) -> Result<ProBf16Activation> {
        let shape = ProGemmGeometry {
            groups: 1,
            m: input.rows,
            n: self.n,
            k: self.k,
            fp4: false,
        };
        self.owner.budget(shape.bytes()?[4] as u64)?;
        let mut output = DeviceBuf::alloc(shape.bytes()?[4])?;
        self.apply_into(context, input, &mut output)?;
        Ok(ProBf16Activation {
            data: output,
            rows: input.rows,
            cols: self.n,
            owner: self.owner.child(),
        })
    }
    pub fn is_fp4(&self) -> bool {
        self.fp4
    }

    /// R3 FP4 stage A: from a BF16 activation. With MXFP4 weights the M8192 full prefill
    /// quantizes the activation to MXFP4 too (E2M1 x E2M1); every other case quantizes to FP8.
    pub(super) fn apply_bf16_into(
        &self, context: &ProDeepGemmContext, input: &ProBf16Activation, output: &mut DeviceBuf,
    ) -> Result<()> {
        if !(self.fp4 && input.rows == 8192 && crate::real::pro_r3_fp4::fp4_activation(self.n, self.k)) {
            return self.apply_into(context, &input.quantize_fp8(1, input.rows)?, output);
        }
        self.owner.check()?;
        context.owner.check()?;
        if self.rank != context.rank || input.cols != self.k {
            return Err("Pro FP4 matrix belongs to another rank or input width".into());
        }
        let quantized = input.quantize_fp4()?;
        let result = launch_dense_fp4(
            &self.owner, &quantized.data, &quantized.scales, true, &self.weight, output, input.rows, self.n, self.k,
            2usize as *mut std::ffi::c_void,
        );
        let complete = crate::real::pro_ops::prefill_drain();
        result?;
        complete?;
        Ok(())
    }

    /// As [`Self::apply_bf16_into`] with a fresh output.
    pub(super) fn apply_bf16(&self, context: &ProDeepGemmContext, input: &ProBf16Activation) -> Result<ProBf16Activation> {
        let bytes = input.rows * self.n * 2;
        self.owner.budget(bytes as u64)?;
        let mut output = DeviceBuf::alloc(bytes)?;
        self.apply_bf16_into(context, input, &mut output)?;
        Ok(ProBf16Activation { data: output, rows: input.rows, cols: self.n, owner: self.owner.child() })
    }

    pub fn apply_into(
        &self,
        context: &ProDeepGemmContext,
        input: &ProFp8Activation,
        output: &mut DeviceBuf,
    ) -> Result<()> {
        self.owner.check()?;
        context.owner.check()?;
        if self.rank != context.rank {
            return Err("Pro FP8 matrix belongs to another rank".into());
        }
        if self.fp4 {
            if input.groups != 1 || input.cols != self.k {
                return Err("Pro FP4 matrix input geometry differs".into());
            }
            let result = launch_dense_fp4(
                &self.owner, input.buffer(), input.scales(), false, &self.weight, output, input.rows, self.n, self.k,
                2usize as *mut std::ffi::c_void,
            );
            let complete = crate::real::pro_ops::prefill_drain();
            result?;
            complete?;
            return Ok(());
        }
        launch(
            &self.owner,
            input,
            &self.weight,
            output,
            None,
            ProGemmGeometry {
                groups: 1,
                m: input.rows,
                n: self.n,
                k: self.k,
                fp4: false,
            },
        )
    }
    /// # Safety
    /// The streams must order the exact resident operands and the DeepGEMM
    /// specialization must have been warmed on this owner before capture.
    pub(super) unsafe fn enqueue_attention_b32(
        &self, context: &ProDeepGemmContext, input: &ProFp8Activation,
        output: &mut DeviceBuf, role: AttentionB32Projection, stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        self.owner.check()?;
        context.owner.check()?;
        let (suffix, n, k) = role.weight();
        if self.rank != context.rank || !self.source_name.ends_with(suffix)
            || !crate::pro_schedule::graph_attention_rows_supported(input.rows)
            || (self.n, self.k) != (n, k) || stream.is_null()
        {
            return Err("Pro decode capture requires the fixed resident attention projection".into());
        }
        if self.fp4 {
            return launch_dense_fp4(
                &self.owner, input.buffer(), input.scales(), false, &self.weight, output, input.rows, n, k, stream);
        }
        launch_on_stream(&self.owner, input, &self.weight, output, None,
            ProGemmGeometry { groups: 1, m: input.rows, n, k, fp4: false }, stream)
    }

    /// R2 D-3d: the NextN input projections (e_proj M64, h_proj M128 chunks)
    /// on the verify graph stream; the same specializations as the eager path.
    ///
    /// # Safety
    /// As [`Self::enqueue_wo_b_b32`].
    pub(super) unsafe fn enqueue_nextn(
        &self, context: &ProDeepGemmContext, input: &ProFp8Activation,
        output: &mut DeviceBuf, stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        self.owner.check()?;
        context.owner.check()?;
        if self.rank != context.rank
            || !matches!(self.source_name.as_str(), "mtp.0.e_proj.weight" | "mtp.0.h_proj.weight")
            || (self.n, self.k) != (7168, 7168) || !matches!(input.rows, 64 | 128) || stream.is_null()
        {
            return Err("Pro NextN graph projection requires e_proj / h_proj in M64 or M128".into());
        }
        launch_on_stream(&self.owner, input, &self.weight, output, None,
            ProGemmGeometry { groups: 1, m: input.rows, n: 7168, k: 7168, fp4: false }, stream)
    }

    pub(super) unsafe fn enqueue_wo_b_b32(
        &self, context: &ProDeepGemmContext, input: &ProFp8Activation,
        output: &mut DeviceBuf, stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        self.owner.check()?;
        context.owner.check()?;
        if self.rank != context.rank || !self.source_name.ends_with(".attn.wo_b.weight")
            || !crate::pro_schedule::graph_attention_rows_supported(input.rows)
            || (self.n, self.k) != (7168, 16384) || stream.is_null()
        {
            return Err("Pro explicit-stream WoB requires a resident physical decode bucket".into());
        }
        if self.fp4 {
            return launch_dense_fp4(
                &self.owner, input.buffer(), input.scales(), false, &self.weight, output, input.rows, self.n, self.k,
                stream);
        }
        launch_on_stream(&self.owner, input, &self.weight, output, None,
            ProGemmGeometry { groups: 1, m: input.rows, n: self.n, k: self.k, fp4: false }, stream)
    }

}

pub struct ProExpertMask {
    data: DeviceBuf,
    rank: ProRank,
    counts: [i32; 48],
    owner: ProOperatorOwner,
}
pub struct ProMxfp4Layer {
    resident: ProDeviceExpertLayer,
    pub source: Arc<ProCheckpoint>,
    owner: ProOperatorOwner,
}
impl ProExpertMask {
    pub fn counts(&self) -> &[i32; 48] {
        &self.counts
    }
}
impl ProMxfp4Layer {
    pub fn layer(&self) -> usize {
        self.resident.layer
    }
    pub fn rank(&self) -> ProRank {
        self.resident.rank
    }
    pub fn weight(&self, down: bool) -> &ProDeviceTensor {
        if down {
            &self.resident.down
        } else {
            &self.resident.gate_up
        }
    }
    pub fn apply(
        &self,
        context: &ProDeepGemmContext,
        input: &ProFp8Activation,
        mask: &ProExpertMask,
        down: bool,
    ) -> Result<ProBf16Activation> {
        let (n, k) = if down { (7168, 3072) } else { (6144, 7168) };
        let shape = ProGemmGeometry {
            groups: 48,
            m: 128,
            n,
            k,
            fp4: true,
        };
        self.owner.budget(shape.bytes()?[4] as u64)?;
        let mut output = DeviceBuf::alloc(shape.bytes()?[4])?;
        self.apply_into(context, input, mask, down, &mut output)?;
        Ok(ProBf16Activation {
            data: output,
            rows: 48 * 128,
            cols: n,
            owner: self.owner.child(),
        })
    }
    pub fn apply_into(
        &self,
        context: &ProDeepGemmContext,
        input: &ProFp8Activation,
        mask: &ProExpertMask,
        down: bool,
        output: &mut DeviceBuf,
    ) -> Result<()> {
        self.owner.check()?;
        context.owner.check()?;
        mask.owner.check()?;
        if context.rank != self.resident.rank || mask.rank != self.resident.rank {
            return Err("Pro masked GEMM expert or row mask belongs to another rank".into());
        }
        let (n, k) = if down { (7168, 3072) } else { (6144, 7168) };
        launch(
            &self.owner,
            input,
            self.weight(down),
            output,
            Some(mask),
            ProGemmGeometry {
                groups: 48,
                m: 128,
                n,
                k,
                fp4: true,
            },
        )
    }
}

/// R3 FP4 stage A: MXFP4 codes and per-32 scales of a FP8 block-128 host layout, uploaded.
fn upload_fp4(layout: &super::NativeFp8Layout) -> Result<ProDeviceTensor> {
    let (codes, scales) = crate::real::pro_r3_fp4::convert(layout)?;
    let upload = |bytes: &[u8]| -> Result<DeviceBuf> {
        let mut buffer = DeviceBuf::alloc(bytes.len())?;
        if buffer.is_pinned() || buffer.device() != ig_kernels::get_device() {
            return Err("Pro FP4 weight allocation must be resident on the selected device".into());
        }
        buffer.write(0, bytes)?;
        Ok(buffer)
    };
    let scale_bytes: Vec<u8> = scales.iter().flat_map(|word| word.to_le_bytes()).collect();
    Ok(ProDeviceTensor { weight: upload(&codes)?, scales: Some(upload(&scale_bytes)?) })
}

/// R3 FP4 stage A: dense GEMM with MXFP4 weights (per-32 UE8M0) through the pinned C ABI:
/// E4M3 activations with per-128 scales (`input_fp4 == false`) or MXFP4 activations.
#[allow(clippy::too_many_arguments)]
fn launch_dense_fp4(
    owner: &ProOperatorOwner, input: &DeviceBuf, input_scales: &DeviceBuf, input_fp4: bool,
    weight: &ProDeviceTensor, output: &mut DeviceBuf, m: usize, n: usize, k: usize, stream: *mut std::ffi::c_void,
) -> Result<()> {
    owner.check()?;
    let sf = weight.scales.as_ref().ok_or("Pro FP4 GEMM scale owner absent")?;
    let (am, bn) = (m.div_ceil(4) * 4, n.div_ceil(4) * 4);
    let pa = (k / if input_fp4 { 32 } else { 128 }).div_ceil(4);
    let pb = (k / 32).div_ceil(4);
    let lengths = [
        m * k / if input_fp4 { 2 } else { 1 }, am * pa * 4, n * k / 2, bn * pb * 4, m * n * 2,
    ];
    let buffers = [input, input_scales, &weight.weight, sf, &*output];
    if m == 0 || k % 128 != 0 || stream.is_null() {
        return Err("Pro FP4 GEMM geometry differs".into());
    }
    for (buffer, length) in buffers.iter().zip(lengths) {
        check_buf(buffer, owner, length)?;
    }
    for i in 0..buffers.len() {
        for j in i + 1..buffers.len() {
            if !disjoint(buffers[i], lengths[i], buffers[j], lengths[j]) {
                return Err("Pro FP4 GEMM operand owners overlap".into());
            }
        }
    }
    #[cfg(not(ig_fp8_gemm))]
    {
        Err("Pro GEMM requires IG_FP8_GEMM=1; no legacy fallback".into())
    }
    #[cfg(ig_fp8_gemm)]
    {
        use ig_kernels::deepgemm_abi as dg;
        let make = |buffer: &DeviceBuf, sizes: [usize; 2], strides: [usize; 2], dtype: i32| dg::dg_tensor {
            data: buffer.ptr() as *mut std::ffi::c_void,
            sizes: [sizes[0] as i64, sizes[1] as i64, 0],
            strides: [strides[0] as i64, strides[1] as i64, 0],
            dtype,
            ndim: 2,
        };
        let a = make(input, [m, k], [if input_fp4 { k / 2 } else { k }, 1],
                     if input_fp4 { dg::DG_DTYPE_FP4 } else { dg::DG_DTYPE_F8_E4M3 });
        let sa = make(input_scales, [m, pa], [1, am], dg::DG_DTYPE_INT32);
        let b = make(&weight.weight, [n, k], [k / 2, 1], dg::DG_DTYPE_FP4);
        let sb = make(sf, [n, pb], [1, bn], dg::DG_DTYPE_INT32);
        let d = make(output, [m, n], [n, 1], dg::DG_DTYPE_BF16);
        dg::gemm_1d1d(
            &a, &sa, &b, &sb, &d, None, 1, m as i32, n as i32, k as i32, 0,
            if input_fp4 { 32 } else { 128 }, 32, stream,
        )?;
        Ok(())
    }
}

fn launch(
    owner: &ProOperatorOwner,
    input: &ProFp8Activation,
    weight: &ProDeviceTensor,
    output: &mut DeviceBuf,
    mask: Option<&ProExpertMask>,
    shape: ProGemmGeometry,
) -> Result<()> {
    let result = launch_on_stream(owner, input, weight, output, mask, shape, 2usize as *mut std::ffi::c_void);
    #[cfg(ig_fp8_gemm)]
    {
        let complete = crate::real::pro_ops::prefill_drain();
        result?;
        complete?;
        Ok(())
    }
    #[cfg(not(ig_fp8_gemm))]
    result
}

fn launch_on_stream(
    owner: &ProOperatorOwner,
    input: &ProFp8Activation,
    weight: &ProDeviceTensor,
    output: &mut DeviceBuf,
    mask: Option<&ProExpertMask>,
    shape: ProGemmGeometry,
    _stream: *mut std::ffi::c_void,
) -> Result<()> {
    owner.check()?;
    input.owner.check()?;
    let bytes = shape.bytes()?;
    if (input.groups, input.rows, input.cols) != (shape.groups, shape.m, shape.k)
        || shape.fp4 != mask.is_some()
    {
        return Err("Pro GEMM activation or mask geometry mismatch".into());
    }
    let sf = weight
        .scales
        .as_ref()
        .ok_or("Pro GEMM scale owner absent")?;
    let buffers = [input.buffer(), input.scales(), &weight.weight, sf, &*output];
    for (buffer, length) in buffers.iter().zip(bytes) {
        check_buf(buffer, owner, length)?;
    }
    for i in 0..buffers.len() {
        for j in i + 1..buffers.len() {
            if !disjoint(buffers[i], bytes[i], buffers[j], bytes[j]) {
                return Err("Pro GEMM operand owners overlap".into());
            }
        }
    }
    if let Some(mask) = mask {
        check_buf(&mask.data, owner, 48 * 4)?;
        for (buffer, length) in buffers.iter().zip(bytes) {
            if !disjoint(buffer, length, &mask.data, 48 * 4) {
                return Err("Pro GEMM mask aliases an operand".into());
            }
        }
    }
    #[cfg(not(ig_fp8_gemm))]
    {
        Err("Pro GEMM requires IG_FP8_GEMM=1; no legacy fallback".into())
    }
    #[cfg(ig_fp8_gemm)]
    {
        use ig_kernels::deepgemm_abi as dg;
        let (g, m, n, k) = (shape.groups, shape.m, shape.n, shape.k);
        let am = m.div_ceil(4) * 4;
        let bn = n.div_ceil(4) * 4;
        let pa = (k / 128).div_ceil(4);
        let pb = (k / if shape.fp4 { 32 } else { 128 }).div_ceil(4);
        let make =
            |buffer: &DeviceBuf, sizes: [usize; 3], strides: [usize; 3], dtype: i32, ndim: i32| {
                dg::dg_tensor {
                    data: buffer.ptr() as *mut std::ffi::c_void,
                    sizes: sizes.map(|v| v as i64),
                    strides: strides.map(|v| v as i64),
                    dtype,
                    ndim,
                }
            };
        let dim = if shape.fp4 { 3 } else { 2 };
        let packed_k = k / if shape.fp4 { 2 } else { 1 };
        let a = make(
            input.buffer(),
            if shape.fp4 { [g, m, k] } else { [m, k, 0] },
            if shape.fp4 { [m * k, k, 1] } else { [k, 1, 0] },
            dg::DG_DTYPE_F8_E4M3,
            dim,
        );
        let sa = make(
            input.scales(),
            if shape.fp4 { [g, m, pa] } else { [m, pa, 0] },
            if shape.fp4 {
                [am * pa, 1, am]
            } else {
                [1, am, 0]
            },
            dg::DG_DTYPE_INT32,
            dim,
        );
        let b = make(
            &weight.weight,
            if shape.fp4 { [g, n, k] } else { [n, k, 0] },
            if shape.fp4 {
                [n * packed_k, packed_k, 1]
            } else {
                [packed_k, 1, 0]
            },
            if shape.fp4 {
                dg::DG_DTYPE_FP4
            } else {
                dg::DG_DTYPE_F8_E4M3
            },
            dim,
        );
        let sb = make(
            sf,
            if shape.fp4 { [g, n, pb] } else { [n, pb, 0] },
            if shape.fp4 {
                [bn * pb, 1, bn]
            } else {
                [1, bn, 0]
            },
            dg::DG_DTYPE_INT32,
            dim,
        );
        let d = make(
            output,
            if shape.fp4 { [g, m, n] } else { [m, n, 0] },
            if shape.fp4 { [m * n, n, 1] } else { [n, 1, 0] },
            dg::DG_DTYPE_BF16,
            dim,
        );
        let mask_t =
            mask.map(|mask| make(&mask.data, [48, 0, 0], [1, 0, 0], dg::DG_DTYPE_INT32, 1));
        // Preserve skipped rows deterministically; replay compares only valid
        // rows. No consumer interprets an inactive expert's output as data.
        if mask.is_some() {
            // The masked caller is the eager per-thread launcher.
            ig_kernels::zero_async(output, bytes[4])?;
        }
        dg::gemm_1d1d(
            &a, &sa, &b, &sb, &d, mask_t.as_ref(),
            g as i32, m as i32, n as i32, k as i32,
            if shape.fp4 { 128 } else { 0 }, 128, if shape.fp4 { 32 } else { 128 },
            _stream,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_pro_geometry_and_masked_physical_capacity() {
        assert_eq!(
            ProGemmGeometry {
                groups: 48,
                m: 128,
                n: 6144,
                k: 7168,
                fp4: true
            }
            .bytes()
            .unwrap(),
            [44040192, 344064, 1056964608, 66060288, 75497472]
        );
        for m in [1, 8, 64] {
            assert!(ProGemmGeometry {
                groups: 48,
                m,
                n: 6144,
                k: 7168,
                fp4: true
            }
            .bytes()
            .is_err());
        }
        for (n, k) in [
            (1536, 7168),
            (65536, 1536),
            (512, 7168),
            (7168, 16384),
            (8192, 1536),
            (3072, 7168),
            (7168, 3072),
        ] {
            for m in [1, 8, 64, 128, 1024] {
                assert!(ProGemmGeometry {
                    groups: 1,
                    m,
                    n,
                    k,
                    fp4: false
                }
                .bytes()
                .is_ok());
            }
        }
        assert!(ProGemmGeometry {
            groups: 1,
            m: 8,
            n: 16384,
            k: 4096,
            fp4: false
        }
        .bytes()
        .is_err());
        let finish = ProGemmGeometry { groups: 1, m: 32, n: 7168, k: 16384, fp4: false };
        assert_eq!(finish.bytes().unwrap()[4], 32 * 7168 * 2);
        for (n, k) in [(1536, 7168), (65536, 1536), (512, 7168), (8192, 1536)] {
            assert_eq!(ProGemmGeometry { n, k, ..finish }.bytes().unwrap()[4], 32 * n * 2);
        }
        assert!(ProGemmGeometry { n: 3072, k: 7168, ..finish }.bytes().is_err());
        assert!(fp8_role("layers.4.attn.wq_a.weight"));
        assert!(!fp8_role("layers.4.attn.wo_a.weight"));
        assert!(!fp8_role("head.weight"));
    }
    #[test]
    fn shared_gate_up_scales_keep_mn_order_and_all_columns() {
        let region_count = SHARED_PACKED_SCALE_COLUMNS * 2;
        let scale_half_bytes = SHARED_GATE_ROWS * 4;
        let regions = shared_gate_up_regions(scale_half_bytes, SHARED_PACKED_SCALE_COLUMNS).collect::<Vec<_>>();
        assert_eq!(regions.len(), region_count);
        for (index, (source, from, to, bytes)) in regions.into_iter().enumerate() {
            assert_eq!(source, index % 2);
            assert_eq!(from, index / 2 * scale_half_bytes);
            assert_eq!(to, index * scale_half_bytes);
            assert_eq!(bytes, scale_half_bytes);
        }
        assert_eq!(shared_gate_up_regions(SHARED_GATE_ROWS * SHARED_INPUT_COLS, 1).last(),
                   Some((1, 0, 22020096, 22020096)));
        let shape = ProGemmGeometry {
            groups: 1, m: 8, n: 6144, k: 7168, fp4: false,
        };
        assert_eq!(shape.bytes().unwrap()[2..], [44040192, 344064, 98304]);
    }

    #[test]
    fn full_prefill_fp8_admits_only_approved_attention_projections() {
        for (n, k) in [(2048, 7168), (65536, 1536), (8192, 1536), (7168, 16384)] {
            let shape = ProGemmGeometry { groups: 1, m: 8192, n, k, fp4: false };
            let [a, sa, b, sb, d] = shape.bytes().unwrap();
            assert_eq!([a, sa, b, sb, d], [8192 * k, 8192 * k / 128, n * k, n * k / 128, 2 * 8192 * n]);
            assert!(ProGemmGeometry { groups: 2, ..shape }.bytes().is_err());
            assert!(ProGemmGeometry { m: 8191, ..shape }.bytes().is_err());
        }
        for (n, k) in [(1536, 7168), (512, 7168), (6144, 7168), (7168, 3072)] {
            assert!(ProGemmGeometry { groups: 1, m: 8192, n, k, fp4: false }.bytes().is_err());
        }
    }

    #[test]
    fn resident_b32_attention_projection_shapes_match_pinned_matrices() {
        for (role, n, k) in [
            (AttentionB32Projection::FusedQkv, 2048, 7168),
            (AttentionB32Projection::Query, 65536, 1536),
            (AttentionB32Projection::IndexQuery, 8192, 1536),
        ] {
            let (_, fixed_n, fixed_k) = role.weight();
            assert_eq!((n, k), (fixed_n, fixed_k));
            for m in crate::pro_schedule::DECODE_GRAPH_BUCKETS {
                let shape = ProGemmGeometry { groups: 1, m, n, k, fp4: false };
                let scale_bytes = m.div_ceil(4) * 4 * (k / 128);
                assert_eq!(shape.bytes().unwrap(), [m * k, scale_bytes, n * k, n * k / 128, m * n * 2]);
            }
        }
    }
    #[test]
    fn fused_wqkv_geometry_and_bf16_row_windows() {
        let shape = ProGemmGeometry {
            groups: 1,
            m: 1,
            n: PRO_WQKV_ROWS,
            k: PRO_WQKV_HIDDEN,
            fp4: false,
        };
        assert_eq!(shape.bytes().unwrap(), [7168, 224, 14680064, 114688, 4096]);
        for m in [1, 2, 4, 8, 12, 16, 24, 32, 64, 128, 1024] {
            let bytes = ProGemmGeometry { m, ..shape }.bytes().unwrap();
            let [q, kv] = fused_wqkv_windows(m);
            assert_eq!(q.bytes().unwrap(), (m * 3072, bytes[4] - 1024));
            assert_eq!(kv.bytes().unwrap(), (m * 1024, bytes[4]));
            assert_eq!((q.src_column, kv.src_column), (0, 768));
        }
        for m in [0, 3, 6, 9, 15, 17, 25, 31, 33, 129] {
            assert!(ProGemmGeometry { m, ..shape }.bytes().is_err());
        }
        assert!(ProGemmGeometry { groups: 8, ..shape }.bytes().is_err());
    }
    #[test]
    fn expert_counts_allow_empty_and_tail_but_never_overrun() {
        assert!(check_counts(&[0; 48]).is_ok());
        assert!(check_counts(&[128; 48]).is_ok());
        let mut counts = [1; 48];
        counts[47] = 129;
        assert!(check_counts(&counts).is_err());
        counts[47] = -1;
        assert!(check_counts(&counts).is_err());
    }
}

/// R3 hybrid prefill: operands of the pinned shared FP8 GEMM over an explicit resident weight
/// and its MN-major packed UE8M0 scale (the W4A8 shared weights restored to [W1; W3], or W2),
/// laid out exactly as `ProFp8Matrix::upstream_shared_operands`.
pub(super) fn upstream_shared_operands_for(
    input: &ProFp8Activation,
    output: &DeviceBuf,
    weight: &DeviceBuf,
    weight_scale: &DeviceBuf,
    n: usize,
    k: usize,
) -> Result<[super::pro_megamoe_abi::Tensor; 5]> {
    use super::pro_megamoe_abi::{Tensor, BF16, FP8_E4M3, I32};
    input.owner.check()?;
    let m = input.rows;
    if input.groups != 1 || input.cols != k || !matches!((n, k), (6144, 7168) | (7168, 3072)) {
        return Err("Hybrid shared FP8 GEMM geometry differs".into());
    }
    let [a, sa, b, sb, d] = (ProGemmGeometry { groups: 1, m, n, k, fp4: false }).upstream_shared_bytes()?;
    for (buffer, bytes) in [(input.buffer(), a), (input.scales(), sa), (weight, b), (weight_scale, sb), (output, d)] {
        if buffer.bytes() < bytes || buffer.is_pinned() {
            return Err("Hybrid shared FP8 GEMM operand extent differs".into());
        }
    }
    let tensor = |buf: &DeviceBuf, rows, cols, row_stride, col_stride, dtype| Tensor {
        data: buf.ptr() as *mut std::ffi::c_void,
        bytes: buf.bytes() as u64,
        sizes: [rows as i64, cols as i64, 0],
        strides: [row_stride as i64, col_stride as i64, 0],
        ndim: 2,
        dtype,
    };
    Ok([
        tensor(input.buffer(), m, k, k, 1, FP8_E4M3),
        tensor(input.scales(), m, k / 512, 1, m.div_ceil(4) * 4, I32),
        tensor(weight, n, k, k, 1, FP8_E4M3),
        tensor(weight_scale, n, k / 512, 1, n, I32),
        tensor(output, m, n, n, 1, BF16),
    ])
}

