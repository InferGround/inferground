//! Strided Q LoRA view of the official fused WQKV allocation.
//!
//! The M8192 prefill's Q-LoRA RMSNorm launches the pinned CuTe DSL cubin
//! (`q_lora_rmsnorm.cubin`, sha256 `PRO_Q_LORA_CUBIN_SHA256`) through the in-repo launcher
//! the B32 decode and MTP verify graphs use (`pro_q_lora_norm.rs`): the same kernel, launch
//! and parameters the CuTe DSL module's TVM-FFI wrapper used, so the output is that path's
//! bit for bit (single-GPU probe, 8192 rows at row stride 2048 included), without the
//! module, its bridge or the CuTe DSL runtime library.
use super::*;
use crate::real::pro_q_lora_norm::{pro_q_lora_cubin, ProQLoraNorm};

const ROWS: usize = 8192;
const Q: usize = 1536;
const QKV: usize = 2048;

#[derive(Clone, Copy)]
pub struct ProPackedQLora8192Artifacts<'a> {
    /// The Q-LoRA RMSNorm cubin (the asset the B32 graphs launch).
    pub cubin: ProPackedArtifact<'a>,
}

pub(in crate::real) struct ProPackedQLora8192 {
    cubin: Vec<u8>,
    /// Loaded on the first launch, in the prefill's CUDA context.
    norm: std::cell::OnceCell<ProQLoraNorm>,
    owner: ProOperatorOwner,
    rank: ProRank,
}

impl ProPackedQLora8192 {
    pub(in crate::real) fn load(
        runtime: &ProPackedAttentionRank, artifacts: ProPackedQLora8192Artifacts<'_>,
    ) -> Result<Self> {
        runtime.owner.check()?;
        let cubin = pro_q_lora_cubin(artifacts.cubin)?;
        Ok(Self { cubin, norm: std::cell::OnceCell::new(), owner: runtime.owner.child(), rank: runtime.rank })
    }

    fn norm(&self) -> Result<&ProQLoraNorm> {
        if let Some(norm) = self.norm.get() {
            return Ok(norm);
        }
        let norm = ProQLoraNorm::load(&self.cubin)?;
        Ok(self.norm.get_or_init(|| norm))
    }

    pub(in crate::real) fn load_weight(&self, layer: usize, norm: &ProRmsNorm) -> Result<DeviceBuf> {
        self.owner.check()?;
        if layer > crate::real::pro_native::PRO_NEXTN_LAYER || norm.source_name() != format!("{}attn.q_norm.weight", crate::real::pro_native::layer_prefix(layer))
            || norm.dim() != Q || norm.epsilon().to_bits() != 1.0e-6f32.to_bits()
        {
            return Err("Pro full Q LoRA requires the official BF16 norm role and epsilon".into());
        }
        let ProHostTensor::Raw { spec, bytes } = norm.source().read(self.rank, norm.source_name())? else {
            return Err("Pro full Q LoRA requires a raw norm tensor".into());
        };
        if spec.format != ProTensorFormat::Bf16 || spec.shape != [Q as u64] || bytes.len() != Q * 2 {
            return Err("Pro full Q LoRA norm weight geometry differs".into());
        }
        upload(&self.owner, &bytes)
    }

    pub(in crate::real) fn apply(
        &self, rank: ProRank, fused: &ProBf16Activation, weight: &DeviceBuf,
    ) -> Result<ProBf16Activation> {
        self.owner.check()?;
        fused.owner.check()?;
        if self.rank != rank || (fused.rows, fused.cols) != (ROWS, QKV) {
            return Err("Pro full Q LoRA needs its rank's 8192-row fused WQKV owner".into());
        }
        device_span(&self.owner, fused.buffer(), ROWS * QKV * 2)?;
        device_span(&self.owner, weight, Q * 2)?;
        let bytes = ROWS * Q * 2;
        self.owner.budget(bytes as u64)?;
        let norm = self.norm()?;
        let mut data = DeviceBuf::alloc(bytes)?;
        // Eager prefill on the per-thread stream, then drained as before.
        let launched = unsafe { norm.enqueue(fused.buffer(), weight, &mut data, ROWS, PER_THREAD_STREAM) };
        if let Err(error) = crate::real::pro_ops::prefill_drain() {
            eprintln!("Pro Q LoRA could not drain its owners: {error}");
            std::process::abort();
        }
        launched?;
        Ok(ProBf16Activation { data, rows: ROWS, cols: Q, owner: self.owner.child() })
    }
}
