//! Fixed B32 inverse RoPE and official FP8 attention output projections.
use super::ProAttentionRuntime;
use crate::real::{
    pro_mhc_post_pre_b32::{check_layer, FfnInputs, ProMhcPostPreB32},
    pro_ops::ProOperatorOwner,
    pro_packed_attention::ProPackedB32Query,
    pro_woa_fp8, DeviceBuf, ProBf16Activation, ProDeepGemmContext, ProFp8Activation,
    ProPackedAttentionRank, Result,
};
use ig_kernels::{pro_fp8_quant, SideStream};
use std::{ffi::c_void, ops::Range};

const ROWS: usize = 32;
const ATTENTION_COLS: usize = 128 * 512;
#[cfg(test)]
const ATTENTION_BYTES: usize = ROWS * ATTENTION_COLS * 2;
#[cfg(test)]
const POSITION_BYTES: usize = ROWS * size_of::<i64>();
#[cfg(test)]
const BRANCH_BYTES: usize = ROWS * 7168 * 2;
/// The 61 main layers and the NextN layer (61, R2 D-3d).
const LAYERS: usize = 62;
const FLAG_BYTES: usize = size_of::<u32>();

#[allow(dead_code)]
pub(in crate::real) struct ProB32AttentionOutputInputs<'a, 'module> {
    pub(in crate::real) context: &'a ProDeepGemmContext,
    pub(in crate::real) packed: &'a ProPackedAttentionRank,
    pub(in crate::real) rope: &'a ProPackedB32Query<'module>,
    pub(in crate::real) attended: &'a mut DeviceBuf,
    pub(in crate::real) positions: &'a DeviceBuf,
}

#[allow(dead_code)]
pub(in crate::real) struct ProB32AttentionOutput {
    owner: ProOperatorOwner,
    stream: *mut c_void,
    woa_codes: DeviceBuf,
    woa_scales: DeviceBuf,
    low: DeviceBuf,
    encoded: ProFp8Activation,
    invalid: DeviceBuf,
}

fn layout(rows: usize) -> Result<([usize; 3], [usize; 2])> {
    let woa = pro_woa_fp8::extents(rows)?;
    let (a, s, bf16) = (pro_fp8_quant::ProFp8QuantGeometry {
        groups: 1,
        rows: rows as u32,
        cols: 16384,
    })
    .bytes()?;
    if woa[0] != rows * ATTENTION_COLS || woa[2] != bf16 {
        return Err("Pro B32 WoA and WoB geometries differ".into());
    }
    Ok((woa, [a, s]))
}

fn layer_flag(layer: usize) -> Result<usize> {
    if layer >= LAYERS {
        return Err("Pro B32 attention output layer is outside the main model and NextN".into());
    }
    Ok(layer * FLAG_BYTES)
}

fn overlap(a: &DeviceBuf, b: &DeviceBuf) -> bool {
    let a_start = a.ptr() as usize;
    let b_start = b.ptr() as usize;
    match (
        a_start.checked_add(a.bytes()),
        b_start.checked_add(b.bytes()),
    ) {
        (Some(a_end), Some(b_end)) => a_start < b_end && b_start < a_end,
        _ => true,
    }
}

#[allow(dead_code)]
impl ProB32AttentionOutput {
    /// Allocate one workspace per rank stream, shared sequentially by all
    /// attention layers and across replays.
    pub(in crate::real) fn allocate(owner: &ProOperatorOwner, stream: &SideStream) -> Result<Self> {
        Self::allocate_rows(owner, stream, ROWS)
    }

    pub(in crate::real) fn allocate_rows(owner: &ProOperatorOwner, stream: &SideStream, rows: usize) -> Result<Self> {
        owner.check()?;
        if !crate::pro_schedule::graph_attention_rows_supported(rows) {
            return Err("Pro attention output requires a physical decode bucket".into());
        }
        if stream.capture_status() != 0 || ig_kernels::capture_status() != 0 {
            return Err("Pro B32 attention output must be allocated outside capture".into());
        }
        let ([codes, scales, low], [encoded, packed_scales]) = layout(rows)?;
        owner.budget(
            (codes + scales + low + encoded + packed_scales + LAYERS * FLAG_BYTES) as u64,
        )?;
        Ok(Self {
            owner: owner.child(),
            stream: stream.raw(),
            woa_codes: DeviceBuf::alloc(codes)?,
            woa_scales: DeviceBuf::alloc(scales)?,
            low: DeviceBuf::alloc(low)?,
            encoded: ProFp8Activation {
                data: DeviceBuf::alloc(encoded)?,
                scales: DeviceBuf::alloc(packed_scales)?,
                rows,
                cols: 16384,
                groups: 1,
                owner: owner.child(),
            },
            // Zeroed once: the SGLang quant (R2 E-7f) never writes it.
            invalid: {
                let mut flags = DeviceBuf::alloc(LAYERS * FLAG_BYTES)?;
                ig_kernels::zero_async(&mut flags, LAYERS * FLAG_BYTES)?;
                ig_kernels::sync_per_thread()?;
                flags
            },
        })
    }

    fn check_stream(&self, stream: &SideStream) -> Result<()> {
        self.owner.check()?;
        if stream.raw() != self.stream {
            return Err("Pro B32 attention output requires the bound rank stream".into());
        }
        Ok(())
    }

    /// # Safety
    /// Keep the workspace, inputs, output, weights, modules and stream alive
    /// through completion and graph destruction. The FlashMLA producer on
    /// this stream refreshes the attended BF16 buffer before each launch.
    /// Every position is valid in the packed rank's ratio-specific RoPE
    /// table. Warm the actual module and DeepGEMM specialization on this
    /// stream before capture, and stop/release capture on any enqueue error.
    /// Check the completed layer's status before publishing its result.
    pub(in crate::real) unsafe fn enqueue(
        &mut self,
        attention: &ProAttentionRuntime,
        input: ProB32AttentionOutputInputs<'_, '_>,
        branch: &mut DeviceBuf,
        stream: &SideStream,
    ) -> Result<()> {
        unsafe { self.enqueue_marked(attention, input, branch, stream, &|_| Ok(())) }
    }

    /// Profiling stages for `mark`: 0 inverse RoPE, 1 WoA, 2 WoB quantization;
    /// `enqueue_with_mhc` adds 3 WoB and 4 mHC.
    unsafe fn enqueue_marked(
        &mut self,
        attention: &ProAttentionRuntime,
        input: ProB32AttentionOutputInputs<'_, '_>,
        branch: &mut DeviceBuf,
        stream: &SideStream,
        mark: &dyn Fn(usize) -> Result<()>,
    ) -> Result<()> {
        self.check_stream(stream)?;
        let base = &attention.base;
        base.owner.check()?;
        let flag = layer_flag(base.layer)?;
        if base.owner.device != self.owner.device
            || base.rank.rank() as i32 != self.owner.device
            || base.rank != input.context.rank()
            || !matches!(base.ratio, 0 | 4 | 128)
        {
            return Err("Pro B32 attention output rank, device or compression differs".into());
        }
        let super::OutputReduction::Fp8 { runtime, weight } = &base.wo_a else {
            return Err("Pro B32 attention output requires official FP8 WoA".into());
        };
        let rows = self.encoded.rows;
        let attention_bytes = rows * ATTENTION_COLS * 2;
        for (buffer, bytes) in [
            (&*input.attended, attention_bytes),
            (input.positions, rows * size_of::<i64>()),
            (&*branch, rows * 7168 * 2),
        ] {
            if buffer.bytes() != bytes
                || buffer.device() != self.owner.device
                || buffer.is_pinned()
                || buffer.ptr().is_null()
            {
                return Err("Pro B32 attention output requires exact resident operands".into());
            }
        }
        if overlap(input.attended, input.positions)
            || overlap(input.attended, branch)
            || overlap(input.positions, branch)
        {
            return Err("Pro B32 attention output operands overlap".into());
        }
        // R3-2b: with the fused quant the output stays un-rotated here.
        let fused_rope = crate::real::pro_woa_fp8::r3_rope_woa_enabled();
        if !fused_rope {
            unsafe {
                input.rope.enqueue_inverse(
                    input.packed,
                    input.attended,
                    input.positions,
                    base.ratio,
                    self.stream,
                )?;
            }
        }
        mark(0)?;
        let woa_rope = if fused_rope {
            Some(input.rope.woa_rope(input.packed, input.positions, base.ratio)?)
        } else {
            None
        };
        let rotated = ProBf16Activation {
            data: DeviceBuf::from_dev_ptr(input.attended.ptr().cast_mut(), attention_bytes),
            rows,
            cols: ATTENTION_COLS,
            owner: self.owner.child(),
        };
        // The non-owning view preserves every layer's status through replay.
        // A later layer's quantizer clears only its own four-byte flag.
        let mut invalid = DeviceBuf::from_dev_ptr(self.invalid.ptr_mut_at(flag), FLAG_BYTES);
        unsafe {
            runtime.enqueue(
                &rotated,
                weight,
                &mut self.woa_codes,
                &mut self.woa_scales,
                &mut self.low,
                self.stream,
                woa_rope.as_ref(),
            )?;
            mark(1)?;
            crate::real::pro_d4a::enqueue_graph_quant(
                &mut self.encoded.data,
                &mut self.encoded.scales,
                &self.low,
                &mut invalid,
                rows as u32,
                16384,
                self.stream,
            )?;
            mark(2)?;
            base.wo_b
                .enqueue_wo_b_b32(input.context, &self.encoded, branch, self.stream)
        }
    }

    /// # Safety
    /// Same contract as enqueue. The layer's mHC plan and destination buffers
    /// are retained by the caller until this graph is destroyed.
    pub(in crate::real) unsafe fn enqueue_with_mhc<'a>(
        &mut self,
        attention: &ProAttentionRuntime,
        input: ProB32AttentionOutputInputs<'_, '_>,
        plan: &'a mut ProMhcPostPreB32<'_>,
        stream: &SideStream,
        mark: &dyn Fn(usize) -> Result<()>,
    ) -> Result<FfnInputs<'a>> {
        let base = &attention.base;
        check_layer(base.layer, base.ratio)?;
        unsafe {
            let branch = plan.branch_for_wo_b(&base.source, base.rank, base.layer, base.ratio, stream.raw())?;
            self.enqueue_marked(attention, input, branch, stream, mark)?;
            mark(3)?;
            plan.enqueue(stream.raw())?;
            mark(4)?;
            plan.ffn_inputs(stream.raw())
        }
    }

    /// R2 D-4a-3: [`Self::enqueue_with_mhc`] for the 64-row verify attention:
    /// one inverse RoPE, WoA, WoB into `branch` (64 rows), then each 32-row
    /// lane's post/pre, whose bound branches are the two halves of `branch`.
    ///
    /// # Safety
    /// As [`Self::enqueue_with_mhc`]; `branch` outlives the graph.
    pub(in crate::real) unsafe fn enqueue_with_mhc_lanes(
        &mut self,
        attention: &ProAttentionRuntime,
        input: ProB32AttentionOutputInputs<'_, '_>,
        branch: &mut DeviceBuf,
        lanes: [&mut ProMhcPostPreB32<'_>; 2],
        stream: &SideStream,
        mark: &dyn Fn(usize) -> Result<()>,
    ) -> Result<()> {
        let base = &attention.base;
        check_layer(base.layer, base.ratio)?;
        let rows = self.encoded.rows;
        if rows != crate::pro_schedule::MTP_VERIFY_GRAPH_ROWS || branch.bytes() != rows * 7168 * 2 {
            return Err("Pro verify attention output requires its 64-row branch".into());
        }
        let [first, second] = lanes;
        unsafe {
            for (lane, plan) in [&mut *first, &mut *second].into_iter().enumerate() {
                let bound = plan.branch_for_wo_b(&base.source, base.rank, base.layer, base.ratio, stream.raw())?;
                if bound.ptr() != branch.ptr_at(lane * bound.bytes()) || 2 * bound.bytes() != branch.bytes() {
                    return Err("Pro verify attention lane branches are not the halves of its branch".into());
                }
            }
            self.enqueue_marked(attention, input, branch, stream, mark)?;
            mark(3)?;
            first.enqueue(stream.raw())?;
            second.enqueue(stream.raw())?;
            mark(4)?;
        }
        Ok(())
    }

    /// # Safety
    /// The bound stream has completed a launch for every layer in the range.
    /// Call at the host response boundary before publishing graph results.
    pub(in crate::real) unsafe fn check_finite(
        &self,
        layers: Range<usize>,
        stream: &SideStream,
        read: &mut impl FnMut(&DeviceBuf, usize, &mut [u8]) -> Result<()>,
    ) -> Result<()> {
        self.check_stream(stream)?;
        if layers.is_empty() || stream.capture_status() != 0 {
            return Err(
                "Pro B32 attention status requires completed layers outside capture".into(),
            );
        }
        let first = layer_flag(layers.start)?;
        let end = layer_flag(layers.end - 1)? + FLAG_BYTES;
        let mut status = [0u8; LAYERS * FLAG_BYTES];
        read(&self.invalid, first, &mut status[..end - first])?;
        for (layer, flag) in layers.zip(status[..end - first].chunks_exact(FLAG_BYTES)) {
            if flag != [0; FLAG_BYTES] {
                return Err(format!("Pro B32 layer {layer} WoB quantized nonfinite values").into());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_b32_projection_and_per_layer_status_extents() {
        assert_eq!(
            layout(ROWS).unwrap(),
            ([2_097_152, 16_384, 1_048_576], [524_288, 4_096])
        );
        assert_eq!(
            (ATTENTION_BYTES, BRANCH_BYTES, POSITION_BYTES),
            (4_194_304, 458_752, 256)
        );
        assert_eq!(
            (0..LAYERS)
                .map(|layer| layer_flag(layer).unwrap())
                .collect::<Vec<_>>(),
            (0..248).step_by(4).collect::<Vec<_>>()
        );
        assert!(layer_flag(LAYERS).is_err());
    }
}
