//! Pro P2 resolved attention boundary, using the approved native consumers.
//! The composition follows TRT-LLM's unfused resolved HC boundary and the
//! checkpoint's Attention/Compressor/Indexer. This is a start-zero prefix
//! qualification entry, not a production KV cache or an EP implementation.
use super::pro_flashmla_v4_bridge::FlashMlaV4Bridge;
use super::pro_gemm::ProFusedWqkvProjection;
use super::pro_ops::ProOperatorOwner;
use super::pro_woa_fp8::{ProWoaFp8Runtime, ProWoaFp8Weight};
use super::{
    DeviceBuf, ProBf16Activation, ProBf16Matrix, ProCheckpoint, ProCompressRole, ProCompressor,
    ProDeepGemmContext, ProFp8Activation, ProFp8Matrix, ProHcContext, ProHcGates, ProHcRole,
    ProIndexPrepRole, ProIndexScorer,
    ProPreparationContext, ProQueryNorm, ProRank, ProRmsNorm, ProRopeRole, ProSparseAttention,
    ProSparsePoolRole, ProWoaBf16, Result,
};
use ig_kernels::pro_sparse_ops::ProSparseGeometry;
use std::{rc::Rc, sync::Arc};

/// A frozen, explicitly typed stage for the independent qualification driver.
pub struct ProBlockStage {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub dtype: &'static str,
    pub bytes: Vec<u8>,
}
fn record(stages: &mut Vec<ProBlockStage>, name: &str, x: &ProBf16Activation) -> Result<()> {
    stages.push(ProBlockStage {
        name: name.into(),
        rows: x.rows,
        cols: x.cols,
        dtype: "BF16",
        bytes: x.read_bytes()?,
    });
    Ok(())
}
fn prefix_contract(layer: usize, ratio: usize, m: usize, positions: &[u32]) -> Result<()> {
    if layer >= 61
        || !matches!(ratio, 4 | 128)
        || !matches!(m, 1 | 8 | 64 | 128)
        || positions.len() != m
        || positions.iter().enumerate().any(|(i, &p)| p as usize != i)
    {
        return Err("Pro prefix attention requires a main layer and start-zero M1/8/64/128".into());
    }
    Ok(())
}

/// Explicit causal metadata, shared by the producer and the CPU-only tests.
/// Index selection is pool-local; its complete live set is required for these
/// prefixes, which contain at most 32 compressed rows (below top-k 1024).
struct PrefixTables {
    width: usize,
    pages: Vec<i32>,
    seq: Vec<i32>,
    cumq: Vec<i32>,
    lengths: Vec<i32>,
}
fn prefix_tables(
    m: usize,
    ratio: usize,
    selection: Option<(&[i32], usize)>,
) -> Result<PrefixTables> {
    if !matches!(m, 1 | 8 | 64 | 128) {
        return Err("Pro prefix token extent is unsupported".into());
    }
    prefix_contract(0, ratio, m, &(0..m as u32).collect::<Vec<_>>())?;
    if ratio == 128 && selection.is_some() {
        return Err("Pro ratio128 prefix cannot consume indexer selection".into());
    }
    if let Some((ids, stride)) = selection {
        if ratio != 4 || stride != 128 || ids.len() != m * stride {
            return Err("Pro prefix index selection extent mismatch".into());
        }
    }
    let width = if m >= ratio { 256 } else { 128 };
    let mut pages = vec![-1; m * width];
    let seq: Vec<_> = (1..=m as i32).collect();
    let cumq: Vec<_> = (0..=m as i32).collect();
    let mut lengths = Vec::with_capacity(m);
    for token in 0..m {
        for j in 0..=token {
            pages[token * width + j] = j as i32;
        }
        let live = (token + 1) / ratio;
        let ids: Vec<_> = if let Some((ids, stride)) = selection {
            let row = &ids[token * stride..(token + 1) * stride];
            let valid: Vec<_> = row.iter().copied().filter(|&x| x >= 0).collect();
            if row.iter().any(|&x| x < -1) || valid.len() != live {
                return Err("Pro prefix index selection has invalid padding or live count".into());
            }
            let mut sorted = valid.clone();
            sorted.sort_unstable();
            if sorted != (0..live as i32).collect::<Vec<_>>() {
                return Err(
                    "Pro prefix index selection lost or repeated a causal compressed row".into(),
                );
            }
            valid
        } else {
            (0..live as i32).collect()
        };
        for (j, id) in ids.into_iter().enumerate() {
            pages[token * width + 128 + j] = id;
        }
        lengths.push((128 + live) as i32);
    }
    Ok(PrefixTables {
        width,
        pages,
        seq,
        cumq,
        lengths,
    })
}

fn pad_rows(
    input: Option<&ProBf16Activation>,
    rows: usize,
    cols: usize,
    owner: &ProOperatorOwner,
) -> Result<ProBf16Activation> {
    owner.check()?;
    let bytes = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(2))
        .ok_or("Pro prefix pad overflow")?;
    if rows == 0 || cols == 0 {
        return Err("Pro prefix pad requires nonempty geometry".into());
    }
    if let Some(x) = input {
        x.owner.check()?;
        if x.rows > rows
            || x.cols != cols
            || x.owner.device != owner.device
            || x.data.bytes() != x.rows * cols * 2
        {
            return Err("Pro prefix pad source geometry/device mismatch".into());
        }
    }
    owner.budget(bytes as u64)?;
    let mut data = DeviceBuf::alloc(bytes)?;
    let call = (|| -> Result<()> {
        ig_kernels::zero_async(&mut data, bytes)?;
        if let Some(x) = input {
            ig_kernels::copy_d2d_async(&mut data, 0, &x.data, 0, x.rows * cols * 2)?;
        }
        Ok(())
    })();
    let done = ig_kernels::sync_per_thread();
    call?;
    done?;
    Ok(ProBf16Activation {
        data,
        rows,
        cols,
        owner: owner.child(),
    })
}

enum OutputReduction {
    Bf16(ProBf16Matrix),
    Fp8 { runtime: Rc<ProWoaFp8Runtime>, weight: ProWoaFp8Weight },
}

pub struct ProPrefixAttention {
    source: Arc<ProCheckpoint>,
    rank: ProRank,
    layer: usize,
    ratio: usize,
    hc: ProHcContext,
    norm: ProRmsNorm,
    q_norm: ProRmsNorm,
    kv_norm: ProRmsNorm,
    q_a: ProFp8Matrix,
    packed_qkv: Option<ProFusedWqkvProjection>,
    q_b: ProFp8Matrix,
    wkv: ProFp8Matrix,
    wo_b: ProFp8Matrix,
    wo_a: OutputReduction,
    query_norm: ProQueryNorm,
    prep: ProPreparationContext,
    attention: ProSparseAttention,
    index_q: Option<ProFp8Matrix>,
    index: Option<ProIndexScorer>,
    owner: ProOperatorOwner,
    reserve: u64,
}
pub struct ProPrefixAttentionOutput {
    pub residual: ProBf16Activation,
    pub stages: Vec<ProBlockStage>,
    pub selected_kernel: String,
    pub compressed_rows: usize,
    pub width: usize,
    pub pages: Vec<i32>,
    pub index_ids: Option<Vec<i32>>,
}
impl ProPrefixAttention {
    pub(super) fn stage_mhc_b32_gates(
        &self,
        gates: &[&ProHcGates<'_>],
        stream: &ig_kernels::SideStream,
    ) -> Result<super::pro_mhc_post_pre_b32::PostInputs<'_>> {
        self.owner.check()?;
        super::pro_mhc_post_pre_b32::check_layer(self.layer, self.ratio)?;
        if stream.capture_status() != 0 || ig_kernels::capture_status() != 0 {
            return Err("B32 mHC attention gates must be staged outside capture".into());
        }
        super::pro_mhc_post_pre_b32::PostInputs::staged(
            &self.source, self.rank, self.owner.device, self.layer, self.ratio,
            self.hc.stage_b32_attention_gates(gates)?,
        )
    }

    pub(super) fn prepare_b32_cross_layer_mhc_weights(
        &self,
        producer: &super::pro_mhc_post_pre_b32::PostInputs<'_>,
        stream: &ig_kernels::SideStream,
    ) -> Result<super::pro_mhc_post_pre_b32::Weights<'_>> {
        stream.require_outside_capture()?;
        let norm = self.hc.load_m8192_mhc_norm(&self.norm, self.rank)?;
        super::pro_mhc_post_pre_b32::Weights::new(
            &self.hc, norm, &self.owner, &self.source, self.rank, producer,
        )
    }

    /// # Safety
    /// The B32 FP8 encoding is ready on this stream. The caller retains the
    /// activation, all plan owners and the graph until the stream drains.
    pub(super) unsafe fn enqueue_b32_wo_b_mhc<'a>(
        &self,
        ctx: &ProDeepGemmContext,
        encoded: &ProFp8Activation,
        plan: &'a mut super::pro_mhc_post_pre_b32::ProMhcPostPreB32<'_>,
        stream: *mut std::ffi::c_void,
    ) -> Result<super::pro_mhc_post_pre_b32::FfnInputs<'a>> {
        self.owner.check()?;
        super::pro_mhc_post_pre_b32::check_layer(self.layer, self.ratio)?;
        if ctx.rank() != self.rank {
            return Err("B32 mHC WoB requires the same DeepGEMM rank".into());
        }
        unsafe {
            let branch = plan.branch_for_wo_b(&self.source, self.rank, self.layer, self.ratio, stream)?;
            self.wo_b.enqueue_wo_b_b32(ctx, encoded, branch, stream)?;
            plan.enqueue(stream)?;
            plan.ffn_inputs(stream)
        }
    }

    pub fn load(
        source: Arc<ProCheckpoint>,
        context: &ProDeepGemmContext,
        rank: ProRank,
        layer: usize,
        device: i32,
        reserve: u64,
    ) -> Result<Self> {
        Self::load_with_woa(source, context, rank, layer, device, reserve, None)
    }

    pub(super) fn load_with_woa(
        source: Arc<ProCheckpoint>,
        context: &ProDeepGemmContext,
        rank: ProRank,
        layer: usize,
        device: i32,
        reserve: u64,
        woa_fp8: Option<&Rc<ProWoaFp8Runtime>>,
    ) -> Result<Self> {
        let ratio = source
            .config
            .compress_ratios
            .get(layer)
            .copied()
            .unwrap_or(0) as usize;
        if layer > crate::real::pro_native::PRO_NEXTN_LAYER || !matches!(ratio, 0 | 4 | 128) {
            return Err("Pro attention main layer/ratio invalid".into());
        }
        if rank != context.rank() {
            return Err("Pro prefix context rank mismatch".into());
        }
        let owner = ProOperatorOwner::new(device, reserve)?;
        let name = |suffix: &str| format!("{}{suffix}", crate::real::pro_native::layer_prefix(layer));
        let norm = |suffix: &str| {
            ProRmsNorm::load(Arc::clone(&source), rank, &name(suffix), device, reserve)
        };
        let matrix = |suffix: &str| context.load_fp8(Arc::clone(&source), &name(suffix));
        let wo_a = if let Some(runtime) = woa_fp8 {
            let weight = runtime.load_weight(&source, layer)?;
            OutputReduction::Fp8 { runtime: Rc::clone(runtime), weight }
        } else {
            let host = ProWoaBf16::derive(Arc::clone(&source), rank, layer)?;
            OutputReduction::Bf16(ProBf16Matrix::from_woa(&host, device, reserve)?)
        };
        Ok(Self {
            hc: ProHcContext::load(
                Arc::clone(&source),
                rank,
                ProHcRole::Attention(layer),
                device,
                reserve,
            )?,
            norm: norm("attn_norm.weight")?,
            q_norm: norm("attn.q_norm.weight")?,
            kv_norm: norm("attn.kv_norm.weight")?,
            q_a: matrix("attn.wq_a.weight")?,
            packed_qkv: None,
            q_b: matrix("attn.wq_b.weight")?,
            wkv: matrix("attn.wkv.weight")?,
            wo_b: matrix("attn.wo_b.weight")?,
            wo_a,
            query_norm: ProQueryNorm::new(Arc::clone(&source), device, reserve)?,
            prep: ProPreparationContext::new(Arc::clone(&source), device, reserve)?,
            attention: ProSparseAttention::load(Arc::clone(&source), rank, layer, device, reserve)?,
            index_q: if ratio == 4 {
                Some(matrix("attn.indexer.wq_b.weight")?)
            } else {
                None
            },
            index: if ratio == 4 {
                Some(ProIndexScorer::load(
                    Arc::clone(&source),
                    rank,
                    layer,
                    device,
                    reserve,
                )?)
            } else {
                None
            },
            source,
            rank,
            layer,
            ratio,
            owner,
            reserve,
        })
    }
    fn reduce_attention_output(&self, input: &ProBf16Activation) -> Result<ProBf16Activation> {
        match &self.wo_a {
            OutputReduction::Bf16(matrix) => matrix.apply(input)?.round_bf16(),
            OutputReduction::Fp8 { runtime, weight } => runtime.apply(input, weight),
        }
    }

    pub(super) fn load_packed_fused_wqkv(&mut self, context: &ProDeepGemmContext) -> Result<()> {
        self.owner.check()?;
        if self.packed_qkv.is_some() {
            return Err("Pro packed fused WQKV already loaded".into());
        }
        self.packed_qkv = Some(context.load_fused_wqkv(Arc::clone(&self.source), self.layer)?);
        Ok(())
    }

    /// R3 9.25: registers this main layer's resident WQ_B and WoA for the in-place mega layout.
    pub(in crate::real) fn register_r3_mega(&self) -> Result<()> {
        if !crate::real::pro_r3_mega::enabled() {
            return Ok(());
        }
        let OutputReduction::Fp8 { weight, .. } = &self.wo_a else {
            return Err("R3 mega attention requires official FP8 WoA".into());
        };
        let q = self.q_b.weight();
        let q_scales = q.scales.as_ref().ok_or("R3 mega attention WQ_B scales are absent")?;
        let (woa, woa_scales) = weight.buffers();
        crate::real::pro_r3_mega::register(self.layer, &q.weight, q_scales, woa, woa_scales)
    }

    pub(in crate::real) fn project_full_prefill_output(
        &self,
        context: &ProDeepGemmContext,
        packed: &crate::ProPackedAttentionRank,
        rope: &crate::real::pro_packed_attention::ProPackedFullQuery,
        woa: &ProWoaFp8Runtime,
        attended: &mut DeviceBuf,
        mega: Option<(&crate::real::pro_r3_mega::MegaLayout, DeviceBuf)>,
        query_scratch: &mut DeviceBuf,
        output: &mut ProBf16Activation,
        mut observe: impl FnMut(&'static str, &DeviceBuf, usize) -> Result<()>,
    ) -> Result<()> {
        self.owner.check()?;
        output.owner.check()?;
        if context.rank() != self.rank || (output.rows, output.cols) != (8192, 7168) {
            return Err("Full attention output belongs to another Pro rank".into());
        }
        let OutputReduction::Fp8 { weight, .. } = &self.wo_a else {
            return Err("Full attention output requires official FP8 WoA".into());
        };
        if let Some((registry, scales)) = mega {
            // R3 9.25: FP8 attention output (inverse RoPE applied, per-32 scales) straight
            // into WoA recipe (1,1,32); the finished query allocation holds the BF16 result.
            observe("flashmla", attended, 16 * 4096)?;
            let bytes = crate::real::pro_r3_mega::WOA_OUT_BYTES;
            if query_scratch.bytes() < bytes || query_scratch.is_pinned() {
                return Err("Full attention mega WoA needs the resident query allocation".into());
            }
            let mut low = DeviceBuf::from_dev_ptr(query_scratch.ptr_mut(), bytes);
            let launch = unsafe {
                registry.enqueue_woa(self.layer, attended, &scales, &mut low, crate::real::pro_megamoe_abi::pt_stream())
            };
            let drain = crate::real::pro_ops::prefill_drain();
            launch?;
            drain?;
            let low_rank = ProBf16Activation { data: low, rows: 8192, cols: 16 * 1024, owner: self.owner.child() };
            observe("woa", low_rank.buffer(), low_rank.cols * 2)?;
            self.wo_b.apply_bf16_into(context, &low_rank, &mut output.data)?;
            return observe("wob", output.buffer(), output.cols * 2);
        }
        observe("flashmla", attended, 128 * 512 * 2)?;
        // R3-2b: the WoA quant rotates the un-rotated output itself.
        let fused_rope = crate::real::pro_woa_fp8::r3_rope_woa_enabled();
        if !fused_rope {
            rope.inverse_rope(packed, attended, self.ratio)?;
            observe("inverse_rope", attended, 128 * 512 * 2)?;
        }
        let woa_rope = if fused_rope { Some(rope.woa_rope(packed, self.ratio)?) } else { None };
        // The FlashMLA workspace owns this allocation and may reuse it after
        // the borrowed FP8 WoA operator has drained.
        let input = ProBf16Activation {
            data: DeviceBuf::from_dev_ptr(attended.ptr().cast_mut(), attended.bytes()),
            rows: 8192,
            cols: 128 * 512,
            owner: self.owner.child(),
        };
        woa.with_full_prefill_output(&input, weight, query_scratch, woa_rope.as_ref(), |low_rank| {
            observe("woa", low_rank.buffer(), low_rank.cols * 2)?;
            self.wo_b.apply_bf16_into(context, &low_rank, &mut output.data)?;
            observe("wob", output.buffer(), output.cols * 2)
        })
    }

    pub(super) fn project_attention_output(
        &self,
        ctx: &ProDeepGemmContext,
        attended: &ProBf16Activation,
        rows: &crate::ProRotaryRows,
    ) -> Result<ProBf16Activation> {
        if attended.rows > crate::real::pro_packed_attention::varlen::VARLEN_PIECE_ROWS {
            return self.project_attention_output_pieces(ctx, attended, rows);
        }
        let out = self.prep.rope_packed_attention(attended, rows, ProRopeRole::Output)?;
        let low = self.reduce_attention_output(&out)?;
        // The one-token operator warms positions [1; 32] once on every rank.
        if self.rank.rank() == 0 && self.layer == 2 && rows.positions() == [1; 32] {
            if let Some(path) = std::env::var_os("PRO_NATIVE_WOA_B32_CAPTURE_PATH") {
                if !matches!(&self.wo_a, OutputReduction::Fp8 { .. }) {
                    return Err("Pro B32 WoA capture requires the FP8 path".into());
                }
                use std::io::Write;
                let mut file = std::fs::File::options().write(true).create_new(true).open(path)?;
                file.write_all(&out.read_bytes()?)?;
                file.write_all(&low.read_bytes()?)?;
            }
        }
        self.wo_b.apply(ctx, &low.quantize_fp8(1, low.rows)?)
    }

    /// Varlen 2048: the output projection of a 2048-row block, per 1024-row piece: the
    /// output RoPE (its kernel takes at most 1024 rows), WoA (the pinned library's M1024),
    /// the FP8 quantization and the M1024 WO_B, each the launch a 1024-row block runs and
    /// each row by row, the piece's WO_B rows written into the block's output.
    fn project_attention_output_pieces(
        &self,
        ctx: &ProDeepGemmContext,
        attended: &ProBf16Activation,
        rows: &crate::ProRotaryRows,
    ) -> Result<ProBf16Activation> {
        use crate::real::pro_packed_attention::varlen::{big_varlen_pieces, row_bytes_view};
        let pieces = big_varlen_pieces(attended.rows)?;
        let row_bytes = self.wo_b.n() * 2;
        self.owner.budget((attended.rows * row_bytes) as u64)?;
        let output = DeviceBuf::alloc(attended.rows * row_bytes)?;
        for piece in pieces {
            let piece_rows = self.prep.slice_rotary_rows(rows, piece.start, piece.len())?;
            let out = self.prep.rope_packed_attention(&attended.row_view(piece.clone())?, &piece_rows, ProRopeRole::Output)?;
            let low = self.reduce_attention_output(&out)?;
            self.wo_b.apply_into(ctx, &low.quantize_fp8(1, low.rows)?, &mut row_bytes_view(&output, &piece, row_bytes))?;
        }
        Ok(ProBf16Activation { data: output, rows: attended.rows, cols: self.wo_b.n(), owner: self.owner.child() })
    }

    pub(super) fn verify_b32_output_graph(
        &self,
        ctx: &ProDeepGemmContext,
        bridge: &FlashMlaV4Bridge,
        attended: &ProBf16Activation,
        rotary: &crate::ProRotaryRows,
        gates: &[&ProHcGates<'_>],
        reference: &ProBf16Activation,
    ) -> Result<(ProBf16Activation, serde_json::Value)> {
        self.owner.check()?;
        let OutputReduction::Fp8 { runtime, weight } = &self.wo_a else {
            return Err("Pro B32 output graph requires pinned FP8 WoA".into());
        };
        if self.layer != 2 || self.ratio != 4 || ctx.rank() != self.rank
            || attended.rows != 32 || reference.rows != 32 || reference.cols != 28672
        {
            return Err("Pro B32 output graph requires the official layer-2 shape and rank".into());
        }
        let rotated = self.prep.rope_packed_attention(attended, rotary, ProRopeRole::Output)?;
        let [residual, post, mix] = self.hc.stage_b32_attention_gates(gates)?;
        let [codes, scales, low] = super::pro_woa_fp8::extents(32)?;
        let shape = ig_kernels::pro_fp8_quant::ProFp8QuantGeometry {
            groups: 1, rows: 32, cols: 16384,
        };
        let (quantized, packed_scales, _) = shape.bytes()?;
        let branch_bytes = 32 * 7168 * 2;
        let output_bytes = 32 * 28672 * 2;
        let temporary = codes + scales + low + quantized + packed_scales
            + branch_bytes + output_bytes + 4;
        self.owner.budget(temporary as u64)?;
        let mut woa_codes = DeviceBuf::alloc(codes)?;
        let mut woa_scales = DeviceBuf::alloc(scales)?;
        let mut low = DeviceBuf::alloc(low)?;
        let mut invalid = DeviceBuf::alloc(4)?;
        let mut encoded = ProFp8Activation {
            data: DeviceBuf::alloc(quantized)?,
            scales: DeviceBuf::alloc(packed_scales)?,
            rows: 32, groups: 1, cols: 16384, owner: self.owner.child(),
        };
        let mut branch = DeviceBuf::alloc(branch_bytes)?;
        let mut output = ProBf16Activation {
            data: DeviceBuf::alloc(output_bytes)?,
            rows: 32, cols: 28672, owner: self.owner.child(),
        };
        let stream = ig_kernels::SideStream::new()?;
        let mut enqueue = |on_stream| -> Result<()> {
            // All addresses belong to this scope and are retained through
            // graph destruction. The rotated input and mHC gates are staged
            // before warmup. No producer waits for a host result here.
            unsafe {
                runtime.enqueue(&rotated, weight, &mut woa_codes, &mut woa_scales, &mut low, on_stream, None)?;
                ig_kernels::pro_fp8_quant::enqueue_wo_b_b32(
                    &mut encoded.data, &mut encoded.scales, &low, &mut invalid, on_stream,
                )?;
                self.wo_b.enqueue_wo_b_b32(ctx, &encoded, &mut branch, on_stream)?;
                ig_kernels::mhc_post_on_stream(
                    &mut output.data, &branch, &residual, &post, &mix, 32, 7168, on_stream,
                )?;
            }
            Ok(())
        };
        // Warm the actual weights, kernel and launch configuration. The
        // dedicated stream is never released with outstanding work.
        let drain = || {
            if let Err(error) = stream.synchronize() {
                eprintln!("Pro B32 attention output graph stream could not drain: {error}");
                std::process::abort();
            }
        };
        for _ in 0..2 {
            let launch = enqueue(stream.raw());
            drain();
            launch?;
        }
        let mut graph = unsafe { bridge.capture_block(self.owner.device, stream.raw(), enqueue) }?;
        // Poison the warmup output and status so a stale buffer cannot pass.
        output.data.write(0, &vec![0xff; output_bytes])?;
        invalid.write(0, &[0xff; 4])?;
        let launched = unsafe { graph.replay() };
        drain();
        launched?;
        graph.drain_and_destroy()?;
        let mut flag = [0; 4];
        invalid.read(0, &mut flag)?;
        if flag != [0; 4] {
            return Err("Pro B32 output graph WoB producer detected nonfinite BF16".into());
        }
        if output.read_bytes()? != reference.read_bytes()? {
            return Err("Pro B32 output graph BF16 differs from same-input eager B32".into());
        }
        let proof = serde_json::json!({
            "layer": self.layer, "rows": 32, "same_input_eager_b32_bitwise": true,
            "stages": ["wo_a_quant", "wo_a_fp8_bmm", "wo_b_quant", "wo_b_fp8_gemm", "mhc_post"],
            "replayed": 1, "output_bytes": output_bytes, "launch_workspace_bytes": temporary,
        });
        Ok((output, proof))
    }

    pub fn run(
        &self,
        context: &ProDeepGemmContext,
        input: &ProBf16Activation,
        frequencies: &[u8],
    ) -> Result<ProPrefixAttentionOutput> {
        self.run_impl(context, input, frequencies, false)
    }
    /// Extra qualification records do not alter the selected operators.
    pub fn run_stage_trace(
        &self,
        context: &ProDeepGemmContext,
        input: &ProBf16Activation,
        frequencies: &[u8],
    ) -> Result<ProPrefixAttentionOutput> {
        self.run_impl(context, input, frequencies, true)
    }
    fn run_impl(
        &self,
        context: &ProDeepGemmContext,
        input: &ProBf16Activation,
        frequencies: &[u8],
        trace: bool,
    ) -> Result<ProPrefixAttentionOutput> {
        self.owner.check()?;
        input.owner.check()?;
        let m = input.rows;
        if !matches!(m, 1 | 8 | 64 | 128) {
            return Err("Pro prefix token extent is unsupported".into());
        }
        let positions: Vec<_> = (0..m as u32).collect();
        prefix_contract(self.layer, self.ratio, m, &positions)?;
        if context.rank() != self.rank
            || input.cols != 28672
            || input.data.bytes() != m * 28672 * 2
            || input.owner.device != self.owner.device
        {
            return Err("Pro prefix residual/context geometry or owner mismatch".into());
        }
        let rotary = self.prep.rotary_rows(&positions, frequencies)?;
        let mut stages = Vec::new();
        record(&mut stages, "residual_input", input)?;
        let pre = self.hc.pre(input)?;
        record(&mut stages, "hc_attn_pre", &pre.activation)?;
        if trace {
            for (name, cols, buffer) in [
                ("hc_attn_post_mix", 4, pre.gates.post_buffer()),
                ("hc_attn_comb_mix", 16, pre.gates.comb_buffer()),
            ] {
                let mut bytes = vec![0; buffer.bytes()];
                buffer.read(0, &mut bytes)?;
                stages.push(ProBlockStage {
                    name: name.into(),
                    rows: m,
                    cols,
                    dtype: "F32",
                    bytes,
                });
            }
        }
        let hidden = self.norm.apply_bf16(&pre.activation)?;
        record(&mut stages, "attn_norm", &hidden)?;
        let dense = |matrix: &ProFp8Matrix, x: &ProBf16Activation| {
            matrix.apply(context, &x.quantize_fp8(1, x.rows)?)
        };
        let qa = dense(&self.q_a, &hidden)?;
        record(&mut stages, "q_a", &qa)?;
        let qr = self.q_norm.apply_bf16(&qa)?;
        record(&mut stages, "q_norm", &qr)?;
        let qb = dense(&self.q_b, &qr)?;
        record(&mut stages, "q_b", &qb)?;
        let qn = self.query_norm.apply(&qb)?;
        record(&mut stages, "query_norm", &qn)?;
        let q = self.prep.rope(&qn, &rotary, ProRopeRole::Query)?;
        record(&mut stages, "query_rope", &q)?;
        let kv0 = dense(&self.wkv, &hidden)?;
        record(&mut stages, "wkv", &kv0)?;
        let kv1 = self.kv_norm.apply_bf16(&kv0)?;
        record(&mut stages, "kv_norm", &kv1)?;
        let kv2 = self.prep.rope(&kv1, &rotary, ProRopeRole::Kv)?;
        record(&mut stages, "kv_rope", &kv2)?;
        let kv = self.prep.qat_kv(&kv2)?.into_activation();
        record(&mut stages, "kv_qat", &kv)?;
        let mut compressor = ProCompressor::load(
            Arc::clone(&self.source),
            self.rank,
            self.layer,
            ProCompressRole::Attention,
            128,
            self.owner.device,
            self.reserve,
        )?;
        let batch = compressor.advance(&hidden, 0)?;
        let compressed = if let Some(batch) = &batch {
            let starts = batch.window_starts();
            let coefficients: Vec<_> = starts
                .iter()
                .flat_map(|&p| {
                    frequencies[p as usize * 256..(p as usize + 1) * 256]
                        .iter()
                        .copied()
                })
                .collect();
            let rows = self.prep.rotary_rows(starts, &coefficients)?;
            let normalized = compressor.normalize(batch)?;
            record(&mut stages, "compress_norm", &normalized)?;
            let rope = self.prep.rope(&normalized, &rows, ProRopeRole::Kv)?;
            record(&mut stages, "compress_rope", &rope)?;
            let value = self.prep.qat_kv(&rope)?.into_activation();
            record(&mut stages, "compress_qat", &value)?;
            Some(value)
        } else {
            None
        };
        let compressed_rows = compressed.as_ref().map_or(0, |x| x.rows);
        if compressed_rows != m / self.ratio {
            return Err("Pro prefix compressor row count mismatch".into());
        }
        let index_ids = if let (Some(index_q), Some(index)) = (&self.index_q, &self.index) {
            let iq0 = dense(index_q, &qr)?;
            record(&mut stages, "index_q", &iq0)?;
            let iq1 = self.prep.rope(&iq0, &rotary, ProRopeRole::IndexQuery)?;
            if trace {
                record(&mut stages, "index_q_rope", &iq1)?;
            }
            let iq2 = self.prep.hadamard(&iq1, ProIndexPrepRole::Query)?;
            if trace {
                record(&mut stages, "index_q_hadamard", &iq2)?;
            }
            let iq = self
                .prep
                .qat_index(&iq2, ProIndexPrepRole::Query)?
                .into_activation();
            record(&mut stages, "index_q_qat", &iq)?;
            let mut ic = ProCompressor::load(
                Arc::clone(&self.source),
                self.rank,
                self.layer,
                ProCompressRole::Indexer,
                128,
                self.owner.device,
                self.reserve,
            )?;
            let ib = ic.advance(&hidden, 0)?;
            let ik = if let Some(batch) = &ib {
                let starts = batch.window_starts();
                let coefficients: Vec<_> = starts
                    .iter()
                    .flat_map(|&p| {
                        frequencies[p as usize * 256..(p as usize + 1) * 256]
                            .iter()
                            .copied()
                    })
                    .collect();
                let rows = self.prep.rotary_rows(starts, &coefficients)?;
                let nk = ic.normalize(batch)?;
                if trace {
                    record(&mut stages, "index_k_norm", &nk)?;
                }
                let rk = self.prep.rope(&nk, &rows, ProRopeRole::IndexKv)?;
                if trace {
                    record(&mut stages, "index_k_rope", &rk)?;
                }
                let hk = self.prep.hadamard(&rk, ProIndexPrepRole::Key)?;
                if trace {
                    record(&mut stages, "index_k_hadamard", &hk)?;
                }
                let value = self
                    .prep
                    .qat_index(&hk, ProIndexPrepRole::Key)?
                    .into_activation();
                record(&mut stages, "index_k_qat", &value)?;
                Some(value)
            } else {
                None
            };
            if ik.as_ref().map_or(0, |x| x.rows) != compressed_rows {
                return Err("Pro attention/index compressor row count differs".into());
            }
            let keys = index.keys(pad_rows(ik.as_ref(), 128, 128, &self.owner)?)?;
            let weights = index.head_weights(&hidden)?;
            record(&mut stages, "index_weights", weights.activation())?;
            let metadata = index.metadata(&positions, compressed_rows as u32, 128, 0)?;
            let score = index.score(&iq, &keys, &weights, &metadata)?;
            if trace {
                stages.push(ProBlockStage {
                    name: "index_scores".into(),
                    rows: m,
                    cols: 128,
                    dtype: "F32",
                    bytes: score.read_bytes()?,
                });
            }
            let selection = score.select()?;
            Some(
                selection
                    .read_bytes()?
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| i32::from_le_bytes(*b))
                    .collect::<Vec<_>>(),
            )
        } else {
            None
        };
        let PrefixTables {
            width,
            pages,
            seq,
            cumq,
            lengths,
        } = prefix_tables(
            m,
            self.ratio,
            index_ids.as_ref().map(|ids| (ids.as_slice(), 128)),
        )?;
        let swa = self.attention.pool(&kv, ProSparsePoolRole::Swa)?;
        let compressed_pool = if let Some(x) = &compressed {
            self.attention.pool(x, ProSparsePoolRole::Dense)?
        } else {
            self.attention.empty_dense_pool()?
        };
        let tables = self.attention.tables(
            ProSparseGeometry {
                m: m as u32,
                width: width as u32,
                swa_rows: m as u32,
                dense_rows: compressed_rows as u32,
            },
            &pages,
            &seq,
            &cumq,
            &lengths,
        )?;
        let attended = self.attention.apply(&q, &swa, &compressed_pool, &tables)?;
        record(&mut stages, "attention", attended.activation())?;
        let unrotated = self
            .prep
            .rope(attended.activation(), &rotary, ProRopeRole::Output)?;
        record(&mut stages, "inverse_rope", &unrotated)?;
        let low = self.reduce_attention_output(&unrotated)?;
        record(&mut stages, "wo_a", &low)?;
        let output = dense(&self.wo_b, &low)?;
        record(&mut stages, "wo_b", &output)?;
        let residual = self.hc.post(&output, &pre.gates)?;
        record(&mut stages, "hc_attn_post", &residual)?;
        Ok(ProPrefixAttentionOutput {
            residual,
            stages,
            selected_kernel: attended.selected_kernel,
            compressed_rows,
            width,
            pages,
            index_ids,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prefix_tables_are_causal_and_cover_both_ratios() {
        for m in [1, 8, 64, 128] {
            for ratio in [4, 128] {
                let PrefixTables {
                    width,
                    pages,
                    seq,
                    cumq,
                    lengths,
                } = prefix_tables(m, ratio, None).unwrap();
                let shape = ProSparseGeometry {
                    m: m as u32,
                    width: width as u32,
                    swa_rows: m as u32,
                    dense_rows: (m / ratio) as u32,
                };
                shape.table_contract(&pages, &seq, &cumq, &lengths).unwrap();
                for t in 0..m {
                    assert_eq!(
                        &pages[t * width..t * width + t + 1],
                        &(0..=t as i32).collect::<Vec<_>>()
                    );
                    assert!(pages[t * width + t + 1..t * width + 128]
                        .iter()
                        .all(|&x| x == -1));
                    assert_eq!(lengths[t] as usize, 128 + (t + 1) / ratio);
                }
            }
        }
    }
    #[test]
    fn prefix_refuses_bad_extent_positions_and_selection_sets() {
        for (layer, ratio, m, p) in [
            (61, 4, 1, vec![0]),
            (0, 0, 1, vec![0]),
            (0, 4, 2, vec![0, 1]),
            (0, 4, 8, vec![0; 8]),
            (0, 4, 1, vec![1]),
        ] {
            assert!(prefix_contract(layer, ratio, m, &p).is_err());
        }
        assert!(prefix_tables(8, 128, Some((&[-1; 1024], 128))).is_err());
        assert!(prefix_tables(8, 4, Some((&[-1; 1023], 128))).is_err());
        assert!(prefix_tables(8, 4, Some((&[-1; 1024], 127))).is_err());
        assert!(prefix_tables(8, 4, Some((&[-1; 1024], 128))).is_err());
        let mut ids = vec![-1; 1024];
        for t in 0..8 {
            for j in 0..(t + 1) / 4 {
                ids[t * 128 + j] = j as i32;
            }
        }
        assert!(prefix_tables(8, 4, Some((&ids, 128))).is_ok());
        for bad in [-2, 1, 384] {
            let mut x = ids.clone();
            x[3 * 128] = bad;
            assert!(prefix_tables(8, 4, Some((&x, 128))).is_err());
        }
        let mut duplicate = ids;
        duplicate[7 * 128 + 1] = 0;
        assert!(prefix_tables(8, 4, Some((&duplicate, 128))).is_err());
    }
}

#[path = "pro_attention_runtime.rs"]
mod runtime;
pub(super) use runtime::ProB32Rotary;
pub(in crate::real) use runtime::c4_no_shadow;
pub(in crate::real) use runtime::attention_rows_admitted;
#[allow(unused_imports)]
pub(super) use runtime::{ProB32AttentionOutput, ProB32AttentionOutputInputs};
#[cfg(test)]
pub(super) use runtime::b32_rotary_bytes;
pub use runtime::{ProAttentionRuntime, ProPackedAttentionPrepared};
pub(crate) use runtime::{C4IndexMode, C4IndexPath};
pub(crate) use runtime::{PackedSpanLayout, ProPackedSpanValues};

#[path = "pro_attention_b32_projection.rs"]
pub(super) mod b32_projection;
