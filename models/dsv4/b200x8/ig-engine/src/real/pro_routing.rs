//! Pro hash/score consumers through the approved K0/SGLang mechanism family.
use super::pro_ops::ProOperatorOwner;
use super::pro_f32_ops::{big_packed_rows, PRO_WIDE_PACKED_FFN_ROWS};
use super::{
    DeviceBuf, ProBf16Activation, ProBf16Matrix, ProCheckpoint, ProF32Activation, ProHostTensor,
    ProMathParams, ProRank, ProTensorFormat, Result,
};
use ig_kernels::pro_router_ops::{ProRouteParameters, ProRoutingGeometry};
use std::sync::Arc;

#[path = "pro_routing_b32_score.rs"]
mod b32_score;
pub(super) use b32_score::ProB32ScoreModule;

pub fn pro_hash_i64_to_i32(bytes: &[u8]) -> Result<Vec<u8>> {
    if bytes.len() != 129280 * 6 * 8 {
        return Err("Pro hash source must contain the complete I64 table".into());
    }
    let mut out = Vec::with_capacity(129280 * 6 * 4);
    for b in bytes.as_chunks::<8>().0 {
        let value = i64::from_le_bytes(*b);
        if !(0..384).contains(&value) {
            return Err("Pro hash source expert ID is outside 0..384 before I32 conversion".into());
        }
        out.extend_from_slice(&(value as i32).to_le_bytes());
    }
    Ok(out)
}
fn valid_tokens(ids: &[i32], rows: usize) -> Result<()> {
    valid_token_rows(ids, rows, false)
}

/// `wide_ffn`: the packed FFN's rows (the 256 / 512 / 1024 wide rows, and varlen 2048's
/// 2048-row aggregate, which the router routes in 1024-row pieces).
pub(super) fn valid_token_rows(ids: &[i32], rows: usize, wide_ffn: bool) -> Result<()> {
    if ids.len() != rows
        || !(1..=128).contains(&rows)
            && (!wide_ffn || !(matches!(rows, 256 | 512 | PRO_WIDE_PACKED_FFN_ROWS) || big_packed_rows(rows)))
        || ids.iter().any(|id| !(0..129280).contains(id))
    {
        return Err("Pro routing token IDs do not match the supported batch/vocabulary".into());
    }
    Ok(())
}
enum ProRouteKind {
    Hash(DeviceBuf),
    Score(DeviceBuf),
}
pub struct ProRouter {
    gate: ProBf16Matrix,
    kind: ProRouteKind,
    layer: usize,
    scale: f32,
    owner: ProOperatorOwner,
    source: Arc<ProCheckpoint>,
    /// The joined compressor library's rows entry (full prefill ranks).
    rows_linear: Option<super::ProRowsLinear>,
}
impl ProRouter {
    pub fn load(
        source: Arc<ProCheckpoint>,
        rank: ProRank,
        layer: usize,
        device: i32,
        reserve: u64,
    ) -> Result<Self> {
        if layer > crate::real::pro_native::PRO_NEXTN_LAYER || !ig_kernels::pro_router_ops::available() {
            return Err("Pro routing requires a main-layer index and real CUDA backend".into());
        }
        let scale = ProMathParams::from_source(&source)?.route_scale;
        let gate = ProBf16Matrix::load(
            Arc::clone(&source),
            rank,
            &format!("{}ffn.gate.weight", crate::real::pro_native::layer_prefix(layer)),
            device,
            reserve,
        )?;
        let owner = ProOperatorOwner::new(device, reserve)?;
        let (name, hash) = if layer < 3 {
            (format!("{}ffn.gate.tid2eid", crate::real::pro_native::layer_prefix(layer)), true)
        } else {
            (format!("{}ffn.gate.bias", crate::real::pro_native::layer_prefix(layer)), false)
        };
        let host = source.read(rank, &name)?;
        let ProHostTensor::Raw { spec, bytes } = host else {
            return Err("Pro route auxiliary source must be raw I64/F32".into());
        };
        let derived = if hash {
            if spec.format != ProTensorFormat::I64 || spec.shape != [129280, 6] {
                return Err("Pro hash source dtype/shape mismatch".into());
            }
            pro_hash_i64_to_i32(&bytes)?
        } else {
            if spec.format != ProTensorFormat::F32
                || spec.shape != [384]
                || bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .any(|b| u32::from_le_bytes(*b) & 0x7f800000 == 0x7f800000)
            {
                return Err("Pro routing bias dtype/shape/value mismatch".into());
            }
            bytes
        };
        owner.budget(derived.len() as u64)?;
        let mut data = DeviceBuf::alloc(derived.len())?;
        data.write(0, &derived)?;
        let kind = if hash {
            ProRouteKind::Hash(data)
        } else {
            // R3 online expert balance: this router's rows follow their experts.
            if super::pro_expert_balance::enabled() {
                super::pro_expert_balance::register_router(layer, gate.buffer(), &data)?;
            }
            ProRouteKind::Score(data)
        };
        Ok(Self {
            gate,
            kind,
            layer,
            scale,
            owner,
            source,
            rows_linear: None,
        })
    }

    /// Give the packed gate SGLang's rows linear.
    pub(in crate::real) fn provision_rows_linear(&mut self, linear: Option<super::ProRowsLinear>) {
        self.rows_linear = linear;
    }

    pub fn layer(&self) -> usize {
        self.layer
    }
    pub fn is_hash(&self) -> bool {
        matches!(self.kind, ProRouteKind::Hash(_))
    }
    pub fn scale(&self) -> f32 {
        self.scale
    }
    pub fn source(&self) -> &Arc<ProCheckpoint> {
        &self.source
    }
    pub fn auxiliary(&self) -> &DeviceBuf {
        match &self.kind {
            ProRouteKind::Hash(b) | ProRouteKind::Score(b) => b,
        }
    }
    pub fn apply(&self, input: &ProBf16Activation, tokens: &[i32]) -> Result<ProRouting> {
        self.owner.check()?;
        valid_tokens(tokens, input.rows)?;
        let logits = self.gate.apply(input)?;
        super::pro_parity_trace::row("route_logits", logits.buffer(), 384 * 4, true)?;
        self.route_logits(&logits, tokens)
    }
    pub(super) fn apply_packed_ffn(&self, input: &ProBf16Activation, tokens: &[i32]) -> Result<ProRouting> {
        // The wide gate also at the 256 / 512 buckets, and varlen 2048's 2048 rows.
        if !(matches!(input.rows, 256 | 512 | PRO_WIDE_PACKED_FFN_ROWS) || big_packed_rows(input.rows)) {
            return self.apply(input, tokens);
        }
        self.owner.check()?;
        valid_token_rows(tokens, input.rows, true)?;
        let logits = match self.rows_linear.filter(|_| super::pro_compressor::packed_rows_linear()) {
            // One SGLang linear_bf16_fp32 over the block's rows (as the
            // M8192 MoEGate) instead of 128-row tiles of 16-row cuBLASLt launches.
            // Varlen 2048: one over each 1024-row piece, the launch a 1024-row block runs.
            Some(linear) => {
                input.owner.check()?;
                let bytes = input.rows * 384 * 4;
                self.owner.budget(bytes as u64)?;
                let mut data = DeviceBuf::alloc(bytes)?;
                if input.rows <= PRO_WIDE_PACKED_FFN_ROWS {
                    linear.apply(input.buffer(), input.rows, self.gate.buffer(), 384, &mut data)?;
                } else {
                    for piece in super::pro_packed_attention::varlen::big_varlen_pieces(input.rows)? {
                        let rows = input.row_view(piece.clone())?;
                        let mut out = super::pro_packed_attention::varlen::row_bytes_view(&data, &piece, 384 * 4);
                        linear.apply(rows.buffer(), piece.len(), self.gate.buffer(), 384, &mut out)?;
                    }
                }
                ProF32Activation { data, rows: input.rows, cols: 384, owner: self.owner.child() }
            }
            None => self.gate.apply_wide_ffn_gate(input)?,
        };
        self.route_logits_rows(&logits, tokens, true)
    }

    /// # Safety
    /// Retain the router, input, and logits until the stream drains.
    pub(super) unsafe fn full_prefill_logits(
        &self,
        runtime: &super::ProMegaMoeRuntime,
        input: &ProBf16Activation,
        logits: &mut ProF32Activation,
    ) -> Result<()> {
        self.owner.check()?;
        unsafe { runtime.full_prefill_gate_logits(input, self.gate.buffer(), logits) }
    }

    pub(super) unsafe fn full_prefill_hash_routes(
        &self,
        runtime: &super::ProMegaMoeRuntime,
        logits: &ProF32Activation,
        tokens: &super::ProMegaMoeFullPrefillTokens,
        routes: &mut super::ProMegaMoeFullPrefillRoutes,
    ) -> Result<()> {
        self.owner.check()?;
        let ProRouteKind::Hash(table) = &self.kind else {
            return Err("Pro eager HashTopK requires an official hash layer".into());
        };
        unsafe { runtime.full_prefill_hash_routes(logits, tokens, table, self.scale, routes) }
    }

    pub(super) unsafe fn full_prefill_score_routes(
        &self,
        runtime: &super::ProMegaMoeRuntime,
        logits: &ProF32Activation,
        tokens: &super::ProMegaMoeFullPrefillTokens,
        routes: &mut super::ProMegaMoeFullPrefillRoutes,
    ) -> Result<()> {
        self.owner.check()?;
        let ProRouteKind::Score(bias) = &self.kind else {
            return Err("Pro eager score routing requires an official score layer".into());
        };
        unsafe { runtime.full_prefill_score_routes(logits, tokens, bias, self.scale, routes) }
    }

    pub(super) fn warm_b32_hash_graph(&self) -> Result<()> {
        self.warm_decode_hash_graph(32)
    }

}

/// R2 E-10b (`IG_PRO_ROUTER_GATE_SINGLE_PASS=1`): the 64-row MTP verify graph runs
/// each layer's router gate GEMM once over both 32-row lanes (as SGLang's single 64-row
/// gate does); the score / hash selection still runs per lane with its own real-row bound.
pub(in crate::real) fn router_gate_single_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_PRO_ROUTER_GATE_SINGLE_PASS").as_deref() == Ok("1"))
}

impl ProRouter {
    /// R2 E-10b: warm the 64-row router gate plan outside capture.
    pub(in crate::real) fn warm_verify_gate(&self) -> Result<()> {
        self.owner.check()?;
        #[cfg(ig_dense_lt)]
        {
            self.owner.budget(crate::real::pro_ops::lt_workspace_budget())?;
            ig_kernels::dense_lt_abi::bf16_warm(
                crate::pro_schedule::MTP_VERIFY_GRAPH_ROWS as u32, 384, 7168, 7168, 384,
            )?;
            Ok(())
        }
        #[cfg(not(ig_dense_lt))]
        Err("Pro verify router gate requires IG_DENSE_LT=1".into())
    }

    /// # Safety
    /// As [`Self::enqueue_b32_hash_graph`]: the graph owns the stream ordering and the
    /// cuBLASLt workspace; every span outlives graph destruction.
    pub(in crate::real) unsafe fn enqueue_verify_gate(
        &self, input: &DeviceBuf, logits: &mut DeviceBuf, stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        self.owner.check()?;
        let rows = crate::pro_schedule::MTP_VERIFY_GRAPH_ROWS;
        let weight = self.gate.buffer();
        for (buffer, bytes) in [(input, rows * 7168 * 2), (weight, 384 * 7168 * 2), (&*logits, rows * 384 * 4)] {
            if buffer.bytes() != bytes || buffer.device() != self.owner.device || buffer.is_pinned() {
                return Err("Pro verify router gate has a noncompact resident GEMM operand".into());
            }
        }
        #[cfg(ig_dense_lt)]
        unsafe {
            ig_kernels::dense_lt_abi::pro_decode_gate_on_stream(
                logits.ptr_mut(), input.ptr(), weight.ptr(), rows as u32, stream,
            )?;
            Ok(())
        }
        #[cfg(not(ig_dense_lt))]
        {
            let _ = (weight, stream);
            Err("Pro verify router gate requires IG_DENSE_LT=1".into())
        }
    }

    /// R2 E-10b: the hash selection of one lane over logits a single-pass gate wrote.
    ///
    /// # Safety
    /// As [`Self::enqueue_b32_hash_graph`].
    #[allow(clippy::too_many_arguments)]
    pub(in crate::real) unsafe fn enqueue_b32_hash_select(
        &self, tokens: &DeviceBuf, logits: &DeviceBuf,
        ids: &mut DeviceBuf, weights: &mut DeviceBuf, proof: &mut DeviceBuf,
        invalid: &mut DeviceBuf, real_rows: Option<&DeviceBuf>, stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        self.owner.check()?;
        let ProRouteKind::Hash(table) = &self.kind else {
            return Err("Pro B32 graph cannot use score-only routing".into());
        };
        let rows = tokens.bytes() / 4;
        if !crate::pro_schedule::DECODE_GRAPH_BUCKETS.contains(&rows) || logits.bytes() != rows * 384 * 4 {
            return Err("Pro graph hash requires a physical decode bucket".into());
        }
        unsafe {
            ig_kernels::pro_router_ops::enqueue_hash_decode(
                ids, weights, proof, invalid, logits, table, tokens, real_rows, rows as i32, self.scale, stream,
            )?;
        }
        Ok(())
    }
}

impl ProRouter {
    pub(in crate::real) fn warm_decode_hash_graph(&self, rows: usize) -> Result<()> {
        self.owner.check()?;
        if !self.is_hash() || !crate::pro_schedule::DECODE_GRAPH_BUCKETS.contains(&rows) {
            return Err("Pro graph hash requires a hash-routed layer and physical bucket".into());
        }
        #[cfg(ig_dense_lt)]
        {
            self.owner.budget(crate::real::pro_ops::lt_workspace_budget())?;
            ig_kernels::dense_lt_abi::bf16_warm(rows as u32, 384, 7168, 7168, 384)?;
            Ok(())
        }
        #[cfg(not(ig_dense_lt))]
        Err("Pro B32 hash graph requires IG_DENSE_LT=1".into())
    }

    /// # Safety
    /// The graph owns the stream ordering, cuBLASLt workspace exclusivity
    /// and all caller buffers through graph destruction.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn enqueue_b32_hash_graph(
        &self,
        input: &DeviceBuf, tokens: &DeviceBuf, logits: &mut DeviceBuf,
        ids: &mut DeviceBuf, weights: &mut DeviceBuf, proof: &mut DeviceBuf,
        invalid: &mut DeviceBuf, real_rows: Option<&DeviceBuf>, stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        self.owner.check()?;
        let ProRouteKind::Hash(table) = &self.kind else {
            return Err("Pro B32 graph cannot use score-only routing".into());
        };
        let width = 7168;
        let rows = tokens.bytes() / 4;
        if !crate::pro_schedule::DECODE_GRAPH_BUCKETS.contains(&rows) || tokens.bytes() != rows * 4 {
            return Err("Pro graph hash requires a physical decode bucket".into());
        }
        let weight = self.gate.buffer();
        for (buffer, bytes) in [(input, rows * width * 2), (weight, 384 * width * 2),
                                (&*logits, rows * 384 * 4)] {
            if buffer.bytes() != bytes || buffer.device() != self.owner.device || buffer.is_pinned() {
                return Err("Pro B32 hash graph has a noncompact resident GEMM operand".into());
            }
        }
        #[cfg(ig_dense_lt)]
        {
            unsafe {
                ig_kernels::dense_lt_abi::pro_decode_gate_on_stream(
                    logits.ptr_mut(), input.ptr(), weight.ptr(), rows as u32, stream,
                )?;
                ig_kernels::pro_router_ops::enqueue_hash_decode(
                    ids, weights, proof, invalid, logits, table, tokens, real_rows, rows as i32, self.scale, stream,
                )?;
            }
            Ok(())
        }
        #[cfg(not(ig_dense_lt))]
        {
            let _ = (tokens, ids, weights, proof, invalid, table, real_rows, stream);
            Err("Pro B32 hash graph requires IG_DENSE_LT=1".into())
        }
    }

    pub fn route_logits(&self, logits: &ProF32Activation, tokens: &[i32]) -> Result<ProRouting> {
        self.route_logits_rows(logits, tokens, false)
    }

    fn route_logits_rows(&self, logits: &ProF32Activation, tokens: &[i32], wide_ffn: bool) -> Result<ProRouting> {
        self.owner.check()?;
        logits.owner.check()?;
        valid_token_rows(tokens, logits.rows, wide_ffn)?;
        if logits.cols != 384 {
            return Err("Pro routing requires exactly 384 FP32 logits per row".into());
        }
        if wide_ffn && logits.rows > PRO_WIDE_PACKED_FFN_ROWS {
            return self.route_logits_pieces(logits, tokens);
        }
        let shape = ProRoutingGeometry {
            rows: logits.rows as u32,
            hash: self.is_hash(),
        };
        let lengths = if wide_ffn { shape.packed_ffn_bytes()? } else { shape.bytes()? };
        self.owner
            .budget((2 * lengths[0] + lengths[1] + lengths[4] + 4) as u64)?;
        let mut ids = DeviceBuf::alloc(lengths[0])?;
        let mut weights = DeviceBuf::alloc(lengths[0])?;
        let mut proof = DeviceBuf::alloc(lengths[1])?;
        let token_buffer = if self.is_hash() {
            let bytes: Vec<_> = tokens.iter().flat_map(|id| id.to_le_bytes()).collect();
            let mut b = DeviceBuf::alloc(bytes.len())?;
            b.write(0, &bytes)?;
            Some(b)
        } else {
            None
        };
        let parameters = match &self.kind {
            ProRouteKind::Hash(table) => ProRouteParameters::Hash {
                tokens: token_buffer.as_ref().ok_or("Pro hash token owner absent")?,
                table,
            },
            ProRouteKind::Score(bias) => ProRouteParameters::Score { bias },
        };
        if super::pro_packed_attention::varlen::routing_flag_deferred()? {
            ig_kernels::pro_router_ops::route_flag_deferred(
                &mut ids,
                &mut weights,
                &mut proof,
                logits.buffer(),
                parameters,
                shape,
                self.scale,
                wide_ffn,
            )?;
        } else {
            let route =
                if wide_ffn { ig_kernels::pro_router_ops::route_packed_ffn } else { ig_kernels::pro_router_ops::route };
            route(
                &mut ids,
                &mut weights,
                &mut proof,
                logits.buffer(),
                parameters,
                shape,
                self.scale,
            )?;
        }
        Ok(ProRouting {
            ids,
            weights: ProF32Activation {
                data: weights,
                rows: logits.rows,
                cols: 6,
                owner: self.owner.child(),
            },
            proof,
            rows: logits.rows,
            hash: self.is_hash(),
            owner: self.owner.child(),
        })
    }
}
impl ProRouter {
    /// Varlen 2048: route a 2048-row aggregate's logits in 1024-row pieces (the routing
    /// kernel takes at most the 1024-row block; rows are independent: each row's top-k of
    /// its own logits, or its token's hash row), each piece into its rows of one routing.
    fn route_logits_pieces(&self, logits: &ProF32Activation, tokens: &[i32]) -> Result<ProRouting> {
        use super::pro_packed_attention::varlen::{big_varlen_pieces, row_bytes_view};
        let pieces = big_varlen_pieces(logits.rows)?;
        let rows = logits.rows;
        let lengths = ProRoutingGeometry { rows: PRO_WIDE_PACKED_FFN_ROWS as u32, hash: self.is_hash() }.packed_ffn_bytes()?;
        // Per row: ids and weights, the proof row.
        let (route_row, proof_row) = (lengths[0] / PRO_WIDE_PACKED_FFN_ROWS, lengths[1] / PRO_WIDE_PACKED_FFN_ROWS);
        self.owner.budget((rows * (2 * route_row + proof_row) + rows * 4 + 4) as u64)?;
        let ids = DeviceBuf::alloc(rows * route_row)?;
        let weights = DeviceBuf::alloc(rows * route_row)?;
        let proof = DeviceBuf::alloc(rows * proof_row)?;
        let token_buffer = if self.is_hash() {
            let bytes: Vec<_> = tokens.iter().flat_map(|id| id.to_le_bytes()).collect();
            let mut b = DeviceBuf::alloc(bytes.len())?;
            b.write(0, &bytes)?;
            Some(b)
        } else {
            None
        };
        let deferred = super::pro_packed_attention::varlen::routing_flag_deferred()?;
        for piece in &pieces {
            let shape = ProRoutingGeometry { rows: piece.len() as u32, hash: self.is_hash() };
            let tokens = token_buffer.as_ref().map(|buffer| row_bytes_view(buffer, piece, 4));
            let parameters = match (&self.kind, &tokens) {
                (ProRouteKind::Hash(table), Some(tokens)) => ProRouteParameters::Hash { tokens, table },
                (ProRouteKind::Score(bias), None) => ProRouteParameters::Score { bias },
                _ => return Err("Pro hash token owner absent".into()),
            };
            let (mut ids, mut weights, mut proof) = (
                row_bytes_view(&ids, piece, route_row),
                row_bytes_view(&weights, piece, route_row),
                row_bytes_view(&proof, piece, proof_row),
            );
            let piece_logits = row_bytes_view(logits.buffer(), piece, 384 * 4);
            if deferred {
                ig_kernels::pro_router_ops::route_flag_deferred(
                    &mut ids, &mut weights, &mut proof, &piece_logits, parameters, shape, self.scale, true,
                )?;
            } else {
                ig_kernels::pro_router_ops::route_packed_ffn(
                    &mut ids, &mut weights, &mut proof, &piece_logits, parameters, shape, self.scale,
                )?;
            }
        }
        Ok(ProRouting {
            ids,
            weights: ProF32Activation { data: weights, rows, cols: 6, owner: self.owner.child() },
            proof,
            rows,
            hash: self.is_hash(),
            owner: self.owner.child(),
        })
    }
}

pub struct ProRouting {
    ids: DeviceBuf,
    weights: ProF32Activation,
    proof: DeviceBuf,
    pub rows: usize,
    pub hash: bool,
    owner: ProOperatorOwner,
}
impl ProRouting {
    pub fn ids(&self) -> &DeviceBuf {
        &self.ids
    }
    /// Padding rows take inert routes (expert -1, weight 0), as the
    /// padded rows of a decode graph do; MegaMoE skips them and the expert
    /// balance counts nothing for them.
    pub(in crate::real) fn mask_rows(&mut self, rows: std::ops::Range<usize>) -> Result<()> {
        const ROUTES: usize = 6;
        if rows.is_empty() {
            return Ok(());
        }
        if rows.end * ROUTES * 4 > self.ids.bytes() || rows.end > self.weights.rows {
            return Err("Pro padding route rows exceed the routing".into());
        }
        ig_kernels::fill_bytes_at(&mut self.ids, rows.start * ROUTES * 4, 0xff, rows.len() * ROUTES * 4)?;
        ig_kernels::zero_async_at(&mut self.weights.data, rows.start * ROUTES * 4, rows.len() * ROUTES * 4)?;
        Ok(())
    }
    pub fn weights(&self) -> &ProF32Activation {
        &self.weights
    }
    /// Qualification only: hash proof is selected [M,6], score proof is all
    /// unbiased values [M,384]. The model never reads these arrays on the host.
    pub fn read_proof(&self) -> Result<(Vec<i32>, Vec<u32>, Vec<u32>)> {
        self.owner.check()?;
        let mut ids = vec![0; self.ids.bytes()];
        self.ids.read(0, &mut ids)?;
        let ids = ids
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect();
        let weights = self.weights.read_bits()?;
        let mut scores = vec![0; self.proof.bytes()];
        self.proof.read(0, &mut scores)?;
        let scores = scores
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        Ok((ids, weights, scores))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_i64_range_validation_precedes_truncation() {
        let mut bytes = vec![0; 129280 * 6 * 8];
        let end = bytes.len();
        bytes[end - 8..].copy_from_slice(&383i64.to_le_bytes());
        let converted = pro_hash_i64_to_i32(&bytes).unwrap();
        assert_eq!(converted.len(), 3102720);
        assert_eq!(
            i32::from_le_bytes(converted[converted.len() - 4..].try_into().unwrap()),
            383
        );
        for bad in [-1i64, 384, (1i64 << 32) + 3] {
            bytes[..8].copy_from_slice(&bad.to_le_bytes());
            assert!(pro_hash_i64_to_i32(&bytes).is_err());
        }
        assert!(pro_hash_i64_to_i32(&[0; 8]).is_err());
    }
    #[test]
    fn wide_route_token_admission_is_explicit_and_fixed() {
        let mut ids = vec![129279; PRO_WIDE_PACKED_FFN_ROWS];
        assert!(valid_tokens(&ids, PRO_WIDE_PACKED_FFN_ROWS).is_err());
        assert!(valid_token_rows(&ids, PRO_WIDE_PACKED_FFN_ROWS, true).is_ok());
        ids[1023] = 129280;
        assert!(valid_token_rows(&ids, PRO_WIDE_PACKED_FFN_ROWS, true).is_err());
        assert!(valid_token_rows(&ids[..129], 129, true).is_err());
    }

    #[test]
    fn actual_pro_token_edges_and_repeated_ids() {
        assert!(valid_tokens(&[0, 129279, 0], 3).is_ok());
        for ids in [vec![-1], vec![129280], vec![]] {
            assert!(valid_tokens(&ids, 1).is_err());
        }
        assert!(valid_tokens(&[0], 2).is_err());
    }
}
