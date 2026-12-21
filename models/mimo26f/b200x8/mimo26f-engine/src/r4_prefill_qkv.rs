//! First real three-row QKV component; KV, RoPE and the full consumer follow separately.
use super::*;
use crate::r4_row_layout::{self, CopyPlan};

#[path = "r4_prefill_kv.rs"]
pub(super) mod r4_prefill_kv;

const ROWS: u32 = 3;
const H: u32 = 6144;
const QL: u32 = 2048;
const KL: u32 = 512;
const KVA: u32 = 576;
const Q: u32 = 16384;
pub(super) const DEVICE_BYTES: usize = 449280;

pub(super) struct FirstQkv<'a> {
    forward: &'a mut EagerForwardDevice,
    stream: Stream,
    drain: Event,
    owner: i32,
    embedding: DeviceBuf,
    embedding_copies: [CopyPlan; 3],
    prefix_copy: CopyPlan,
    input_norm: DeviceBuf,
    q_norm: DeviceBuf,
    kv_norm: DeviceBuf,
    pub(super) embedding_bf16: DeviceBuf,
    pub(super) hidden: DeviceBuf,
    pub(super) h1: DeviceBuf,
    pub(super) qa: DeviceBuf,
    pub(super) q_resid: DeviceBuf,
    pub(super) kva: DeviceBuf,
    pub(super) kva_prefix: DeviceBuf,
    pub(super) kpass: DeviceBuf,
    pub(super) q: DeviceBuf,
    pending: bool,
    submitted: bool,
    poisoned: bool,
}
fn alloc(bytes: usize) -> Result<DeviceBuf> {
    DeviceBuf::alloc(bytes).map_err(host_error)
}
impl<'a> FirstQkv<'a> {
    /// Cold resources retain the engine's original resident weights through final drain.
    pub(super) fn new(forward: &'a mut EagerForwardDevice, tokens: [u32; 3]) -> Result<Self> {
        let dims = TrunkDims::resolve(&forward.shapes)?;
        if forward.cfg.layers != 1
            || forward.r3_workspace.borrow().is_some()
            || CaptureGuard::active()
            || !forward.r4_dense3_ready
            || !forward.r4_dense_ready
            || forward.cfg.mtp_head
            || (
                dims.hidden,
                dims.q_lora,
                dims.kv_lora,
                dims.kv_lora_rope,
                dims.num_heads * dims.qk_head,
            ) != (H, QL, KL, KVA, Q)
        {
            return Err(Error::new(
                "first matrix QKV requires the prepared original checkpoint geometry",
            ));
        }
        let global = forward
            .plan
            .layers
            .iter()
            .find(|layer| layer.layer == GLOBAL_LAYER)
            .ok_or_else(|| Error::new("matrix embedding requires the original global layer"))?;
        let slot = forward
            .find_slot(global, "embed_tokens.weight")
            .cloned()
            .ok_or_else(|| Error::new("matrix embedding table is missing"))?;
        forward.resident.check_slot(&slot)?;
        let embedding = forward.resident.view(&slot);
        let row_bytes = H as usize * 2;
        let plans: Vec<CopyPlan> = tokens
            .iter()
            .enumerate()
            .map(|(row, &token)| {
                let offset = (token as usize)
                    .checked_mul(row_bytes)
                    .ok_or_else(|| Error::new("prefill embedding offset overflow"))?;
                CopyPlan::new(
                    embedding.bytes(),
                    3 * row_bytes,
                    offset,
                    row * row_bytes,
                    row_bytes,
                    row_bytes,
                    row_bytes,
                    1,
                )
            })
            .collect::<Result<_>>()?;
        let embedding_copies: [CopyPlan; 3] = plans
            .try_into()
            .map_err(|_| Error::new("three embedding plans required"))?;
        let prefix_copy = CopyPlan::new(
            3 * KVA as usize * 4,
            3 * KL as usize * 4,
            0,
            0,
            KVA as usize * 4,
            KL as usize * 4,
            KL as usize * 4,
            3,
        )?;
        let input_norm = forward.norm_weight_f32(0, "input_layernorm.weight", H)?;
        let q_norm = forward.norm_weight_f32(0, "self_attn.q_a_layernorm.weight", QL)?;
        let kv_norm = forward.norm_weight_f32(0, "self_attn.kv_a_layernorm.weight", KL)?;
        let stream = Stream::new_nonblocking().map_err(host_error)?;
        let drain = Event::new_disable_timing().map_err(host_error)?;
        let owner = Self {
            forward,
            stream,
            drain,
            owner: mimo26f_kernels::current_device_index(),
            embedding,
            embedding_copies,
            prefix_copy,
            input_norm,
            q_norm,
            kv_norm,
            embedding_bf16: alloc(3 * H as usize * 2)?,
            hidden: alloc(3 * H as usize * 4)?,
            h1: alloc(3 * H as usize * 4)?,
            qa: alloc(3 * QL as usize * 4)?,
            q_resid: alloc(3 * QL as usize * 4)?,
            kva: alloc(3 * KVA as usize * 4)?,
            kva_prefix: alloc(3 * KL as usize * 4)?,
            kpass: alloc(3 * KL as usize * 4)?,
            q: alloc(3 * Q as usize * 4)?,
            pending: false,
            submitted: false,
            poisoned: false,
        };
        if owner
            .buffers()
            .iter()
            .map(|(_, buffer)| buffer.bytes())
            .sum::<usize>()
            != DEVICE_BYTES
        {
            return Err(Error::new(
                "first matrix QKV explicit storage accounting mismatch",
            ));
        }
        Ok(owner)
    }
    pub(super) fn stream(&self) -> &Stream {
        &self.stream
    }
    pub(super) fn buffers(&self) -> [(&'static str, &DeviceBuf); 9] {
        [
            ("embedding-bf16", &self.embedding_bf16),
            ("hidden", &self.hidden),
            ("h1", &self.h1),
            ("qa", &self.qa),
            ("q-resid", &self.q_resid),
            ("kva", &self.kva),
            ("kva-prefix", &self.kva_prefix),
            ("kpass", &self.kpass),
            ("q", &self.q),
        ]
    }
    /// Probe real capture separately before setting submitted or accepting any copy.
    pub(super) fn enqueue(&mut self) -> Result<()> {
        if self.submitted || self.poisoned {
            return Err(Error::new("first matrix QKV is a one-shot component"));
        }
        mimo26f_kernels::mimo26f::r4_group_rows::validate_eager_stream(&self.stream)
            .map_err(host_error)?;
        self.submitted = true;
        self.pending = true;
        self.poisoned = true;
        let result = self.enqueue_inner();
        if result.is_ok() {
            self.poisoned = false;
        } else {
            self.complete_or_abort();
        }
        result
    }
    fn enqueue_inner(&mut self) -> Result<()> {
        for plan in &self.embedding_copies {
            r4_row_layout::enqueue(
                &self.stream,
                &self.embedding,
                &mut self.embedding_bf16,
                plan,
                &self.drain,
            )?;
        }
        mimo26f_kernels::mimo26f::r4_group_rows::widen(
            &self.stream,
            &self.embedding_bf16,
            &mut self.hidden,
            (ROWS * H) as usize,
        )
        .map_err(host_error)?;
        norm::rms_norm_device(
            &self.stream,
            &self.hidden,
            &self.input_norm,
            &mut self.h1,
            ROWS,
            H,
            self.forward.cfg.eps,
        )
        .map_err(kernel)?;
        self.forward.fp8_linear_device(
            &self.stream,
            0,
            "self_attn.q_a_proj.weight",
            &self.h1,
            ROWS,
            QL,
            H,
            &mut self.qa,
        )?;
        norm::rms_norm_device(
            &self.stream,
            &self.qa,
            &self.q_norm,
            &mut self.q_resid,
            ROWS,
            QL,
            QKV_A_LAYERNORM_EPS,
        )
        .map_err(kernel)?;
        self.forward.fp8_linear_device(
            &self.stream,
            0,
            "self_attn.kv_a_proj_with_mqa.weight",
            &self.h1,
            ROWS,
            KVA,
            H,
            &mut self.kva,
        )?;
        r4_row_layout::enqueue(
            &self.stream,
            &self.kva,
            &mut self.kva_prefix,
            &self.prefix_copy,
            &self.drain,
        )?;
        norm::rms_norm_device(
            &self.stream,
            &self.kva_prefix,
            &self.kv_norm,
            &mut self.kpass,
            ROWS,
            KL,
            QKV_A_LAYERNORM_EPS,
        )
        .map_err(kernel)?;
        self.forward.fp8_linear_device(
            &self.stream,
            0,
            "self_attn.q_b_proj.weight",
            &self.q_resid,
            ROWS,
            Q,
            QL,
            &mut self.q,
        )?;
        Ok(())
    }
    fn complete_or_abort(&mut self) {
        if self.pending {
            if mimo26f_kernels::set_device(self.owner)
                .and_then(|_| self.drain.record(&self.stream))
                .and_then(|_| self.drain.sync())
                .is_err()
                || self.forward.finish_r4_dense3().is_err()
            {
                eprintln!("first matrix QKV drain failed; aborting with the engine and all buffers live");
                std::process::abort();
            }
            self.pending = false;
        }
    }
    pub(super) fn finish(&mut self) -> Result<()> {
        self.complete_or_abort();
        if self.poisoned {
            return Err(Error::new(
                "first matrix QKV failed and cannot be reused",
            ));
        }
        Ok(())
    }
}
impl Drop for FirstQkv<'_> {
    fn drop(&mut self) {
        self.complete_or_abort();
    }
}
