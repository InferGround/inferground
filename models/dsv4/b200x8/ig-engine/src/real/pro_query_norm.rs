//! Query-head norm is distinct from learned RMSNorm: every visible arithmetic
//! boundary follows the checkpoint's BF16 expression, including its rsqrt.
use super::pro_f32_ops::PRO_WIDE_PACKED_ATTENTION_ROWS;
use super::pro_ops::ProOperatorOwner;
use super::{DeviceBuf, ProBf16Activation, ProCheckpoint, ProMathParams, Result};
use std::sync::Arc;

pub struct ProQueryNorm {
    source: Arc<ProCheckpoint>,
    owner: ProOperatorOwner,
    eps: f32,
}

impl ProQueryNorm {
    pub fn new(source: Arc<ProCheckpoint>, device: i32, reserve: u64) -> Result<Self> {
        let eps = ProMathParams::from_source(&source)?.norm_eps as f32;
        ig_kernels::pro_query_norm_ops::query_norm_bytes(1, eps)?;
        if !ig_kernels::pro_query_norm_ops::available() {
            return Err("Pro query norm requires its real CUDA backend".into());
        }
        Ok(Self {
            source,
            owner: ProOperatorOwner::new(device, reserve)?,
            eps,
        })
    }
    pub fn source(&self) -> &Arc<ProCheckpoint> {
        &self.source
    }
    pub fn epsilon(&self) -> f32 {
        self.eps
    }

    pub fn apply(&self, input: &ProBf16Activation) -> Result<ProBf16Activation> {
        self.apply_impl(input, false)
    }
    pub(super) fn apply_packed_attention(&self, input: &ProBf16Activation) -> Result<ProBf16Activation> {
        self.apply_impl(input, matches!(input.rows, 256 | 512 | PRO_WIDE_PACKED_ATTENTION_ROWS))
    }
    fn apply_impl(&self, input: &ProBf16Activation, wide: bool) -> Result<ProBf16Activation> {
        use ig_kernels::pro_query_norm_ops as ops;
        self.owner.check()?;
        input.owner.check()?;
        if input.owner.device != self.owner.device
            || input.cols != 128 * 512
            || (!wide && !(1..=128).contains(&input.rows))
        {
            return Err("Pro query norm requires owned [M,128*512] BF16 queries".into());
        }
        let tokens = input.rows as u32;
        let bytes = if wide {
            ops::packed_query_norm_bytes(tokens, self.eps)?
        } else {
            ops::query_norm_bytes(tokens, self.eps)?
        };
        self.owner.budget((bytes + 4) as u64)?;
        let mut output = DeviceBuf::alloc(bytes)?;
        if wide {
            ops::query_norm_packed(&mut output, &input.data, tokens, self.eps)?;
        } else {
            ops::query_norm(&mut output, &input.data, tokens, self.eps)?;
        }
        Ok(ProBf16Activation {
            data: output,
            rows: input.rows,
            cols: input.cols,
            owner: self.owner.child(),
        })
    }
}
