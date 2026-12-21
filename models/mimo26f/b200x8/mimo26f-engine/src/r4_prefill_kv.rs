//! Isolated real three-row KV write and current-F32/past-BF16 expansion.
//! This component does not publish KV history or claim full attention readiness.
use super::*;
use crate::r4_prefill_state::BatchInput;

#[path = "r4_prefill_attention.rs"]
pub(in crate::forward_device) mod attention;

#[cfg(all(test, target_os = "linux"))]
#[path = "r4_prefill_kv_qualification.rs"]
pub(in crate::forward_device) mod qualification;

const EXPANDED: u32 = 28672;
pub(super) const TAIL_DATA_BYTES: usize = 699328;
pub(super) const TOTAL_DATA_BYTES: usize = DEVICE_BYTES + TAIL_DATA_BYTES;

pub(super) struct FirstKv<'a> {
    qkv: FirstQkv<'a>,
    input: BatchInput,
    rot_copy: CopyPlan,
    rot: DeviceBuf,
    payload_bf16: DeviceBuf,
    rot_bf16: DeviceBuf,
    past_latent: DeviceBuf,
    past_rot: DeviceBuf,
    current_expanded: DeviceBuf,
    past_expanded: DeviceBuf,
    params: DeviceBuf,
    ignored_scale: DeviceBuf,
}

fn validate_frames(input: &BatchInput, owner: u8, request: u32) -> Result<()> {
    for row in 0..3 {
        let frame = input.frame(row)?;
        if frame.owner != owner || frame.request != request || frame.position != row as u32 {
            return Err(Error::new(
                "prefill KV row identity differs from its frozen owner, request or position",
            ));
        }
    }
    Ok(())
}

impl<'a> FirstKv<'a> {
    pub(super) fn new(forward: &'a mut EagerForwardDevice, input: BatchInput) -> Result<Self> {
        let dims = TrunkDims::resolve(&forward.shapes)?;
        if (
            dims.num_heads,
            dims.qk_head,
            dims.qk_nope,
            dims.qk_rope,
            dims.v_head,
        ) != (64, 256, 192, 64, 256)
            || forward.rope.cos().bytes() < 3 * 64 * 4
            || forward.rope.sin().bytes() < 3 * 64 * 4
        {
            return Err(Error::new(
                "prefill KV expansion or rotary geometry refused before allocation",
            ));
        }
        let arena = forward
            .kv
            .as_ref()
            .ok_or_else(|| Error::new("prefill KV requires an installed arena"))?;
        if forward.r2_history_budget != 0
            || arena.max_tokens != 128
            || arena.dtype != KvDtype::Bf16
            || !matches!(&arena.dev, KvBacking::Plain(_))
            || forward.my_rank != 0
            || arena.request != 0
        {
            return Err(Error::new("isolated prefill KV component requires plain BF16 c1 storage, capacity 128 and no KV history"));
        }
        validate_frames(&input, forward.my_rank, arena.request)?;
        let rot_copy = CopyPlan::new(
            3 * KVA as usize * 4,
            3 * 64 * 4,
            KL as usize * 4,
            0,
            KVA as usize * 4,
            64 * 4,
            64 * 4,
            3,
        )?;
        let qkv = FirstQkv::new(forward, *input.tokens())?;
        let mut params = alloc(48)?;
        let raw = input.params_bytes();
        if params.write(0, &raw).is_err() {
            eprintln!("prefill KV cold parameter upload failed; aborting with source and storage live");
            std::process::abort();
        }
        let owner = Self {
            qkv,
            input,
            rot_copy,
            rot: alloc(3 * 64 * 4)?,
            payload_bf16: alloc(3 * KL as usize * 2)?,
            rot_bf16: alloc(3 * 64 * 2)?,
            past_latent: alloc(3 * KL as usize * 4)?,
            past_rot: alloc(3 * 64 * 4)?,
            current_expanded: alloc(3 * EXPANDED as usize * 4)?,
            past_expanded: alloc(3 * EXPANDED as usize * 4)?,
            params,
            ignored_scale: alloc(16)?,
        };
        if owner
            .buffers()
            .iter()
            .map(|(_, b)| b.bytes())
            .sum::<usize>()
            + owner.ignored_scale.bytes()
            != TAIL_DATA_BYTES
        {
            return Err(Error::new(
                "isolated prefill KV tail storage accounting mismatch",
            ));
        }
        Ok(owner)
    }

    pub(super) fn stream(&self) -> &Stream {
        self.qkv.stream()
    }

    pub(super) fn buffers(&self) -> [(&'static str, &DeviceBuf); 8] {
        [
            ("rot-current-f32", &self.rot),
            ("payload-bf16", &self.payload_bf16),
            ("rot-bf16", &self.rot_bf16),
            ("latent-past-f32", &self.past_latent),
            ("rot-past-f32", &self.past_rot),
            ("expanded-current-f32", &self.current_expanded),
            ("expanded-past-f32", &self.past_expanded),
            ("immutable-params", &self.params),
        ]
    }

    pub(super) fn enqueue(&mut self) -> Result<()> {
        // Real capture and repeated use remain refused before accepting QKV work.
        self.qkv.enqueue()?;
        self.qkv.poisoned = true;
        let result = self.enqueue_tail();
        if result.is_ok() {
            self.qkv.poisoned = false;
        } else {
            self.qkv.complete_or_abort();
        }
        result
    }

    fn enqueue_tail(&mut self) -> Result<()> {
        let stream = &self.qkv.stream;
        let cos = self.qkv.forward.rope.cos();
        let sin = self.qkv.forward.rope.sin();
        if cos.bytes() < 3 * 64 * 4 || sin.bytes() < 3 * 64 * 4 {
            return Err(Error::new(
                "prefill KV original rotary table does not cover three rows",
            ));
        }
        let cos = DeviceBuf::from_dev_ptr(cos.ptr().cast_mut(), 3 * 64 * 4);
        let sin = DeviceBuf::from_dev_ptr(sin.ptr().cast_mut(), 3 * 64 * 4);
        rope::apply_rope_interleaved(
            stream,
            &mut self.qkv.kva,
            &cos,
            &sin,
            ROWS,
            KVA,
            RopeLayout::MlaRopeLast,
        )
        .map_err(kernel)?;
        r4_row_layout::enqueue(
            stream,
            &self.qkv.kva,
            &mut self.rot,
            &self.rot_copy,
            &self.qkv.drain,
        )?;
        elementwise::narrow_f32_bf16_device(
            stream,
            &self.qkv.kpass,
            &mut self.payload_bf16,
            3 * KL as usize,
        )
        .map_err(kernel)?;
        elementwise::narrow_f32_bf16_device(stream, &self.rot, &mut self.rot_bf16, 3 * 64)
            .map_err(kernel)?;
        mimo26f_kernels::mimo26f::r4_group_rows::widen(
            stream,
            &self.payload_bf16,
            &mut self.past_latent,
            3 * KL as usize,
        )
        .map_err(host_error)?;
        mimo26f_kernels::mimo26f::r4_group_rows::widen(
            stream,
            &self.rot_bf16,
            &mut self.past_rot,
            3 * 64,
        )
        .map_err(host_error)?;
        self.qkv.forward.fp8_linear_device(
            stream,
            0,
            "self_attn.kv_b_proj.weight",
            &self.qkv.kpass,
            ROWS,
            EXPANDED,
            KL,
            &mut self.current_expanded,
        )?;
        self.qkv.forward.fp8_linear_device(
            stream,
            0,
            "self_attn.kv_b_proj.weight",
            &self.past_latent,
            ROWS,
            EXPANDED,
            KL,
            &mut self.past_expanded,
        )?;
        let arena = self
            .qkv
            .forward
            .kv
            .as_mut()
            .ok_or_else(|| Error::new("prefill KV arena disappeared"))?;
        let KvBacking::Plain(device) = &mut arena.dev else {
            return Err(Error::new("prefill KV backing changed after cold admission"));
        };
        for row in 0..3 {
            let frame = self.input.frame(row)?;
            if frame.position != row as u32 {
                return Err(Error::new("prefill KV immutable position changed"));
            }
            let params = DeviceBuf::from_dev_ptr(self.params.ptr_at(row * 16).cast_mut(), 16);
            let payload = DeviceBuf::from_dev_ptr(
                self.payload_bf16.ptr_at(row * KL as usize * 2).cast_mut(),
                KL as usize * 2,
            );
            let rot =
                DeviceBuf::from_dev_ptr(self.rot_bf16.ptr_at(row * 64 * 2).cast_mut(), 64 * 2);
            device
                .write_mla_params(stream, &params, 0, &payload, &self.ignored_scale, &rot)
                .map_err(kernel)?;
        }
        Ok(())
    }

    pub(super) fn finish(&mut self) -> Result<()> {
        self.qkv.finish()
    }
}

impl Drop for FirstKv<'_> {
    fn drop(&mut self) {
        self.qkv.complete_or_abort();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn declared_tail_roles_fit_the_original_single_pool_contract() {
        use crate::r4_prefill_workspace::{Geometry, RoleTable};
        let table = RoleTable::initial_three_rows(Geometry::MIMO26F, 3, 128).unwrap();
        let roles: std::collections::BTreeMap<_, _> = table.roles.into_iter().collect();
        for (name, bytes) in [
            ("batch-rot-f32", 768),
            ("payload", 3072),
            ("rot-bf16", 384),
            ("batch-past-latent", 6144),
            ("batch-past-rot", 768),
            ("expanded", 344064),
            ("batch-expanded-past", 344064),
            ("batch-params", 48),
            ("scale", 16),
        ] {
            assert!(roles[name] >= bytes, "Missing admitted KV role: {name}");
        }
        assert!(table.reserved_bytes < crate::r3_workspace::BUDGET);
        assert_ne!("expanded", "batch-expanded-past");
    }
    #[test]
    fn frozen_params_and_identity_precede_cache_submission() {
        let mut ledger = crate::r3_request::RequestLedger::default();
        ledger.begin().unwrap();
        let input = BatchInput::prepare(&ledger, 0, 0, 0, [3, 5, 7], 154880, 128).unwrap();
        validate_frames(&input, 0, 0).unwrap();
        assert!(validate_frames(&input, 1, 0).is_err());
        assert!(validate_frames(&input, 0, 1).is_err());
        assert_eq!(
            TAIL_DATA_BYTES,
            768 + 3072 + 384 + 6144 + 768 + 344064 * 2 + 48 + 16
        );
        assert_eq!(TOTAL_DATA_BYTES, 1148608);
        let params = input.params_bytes();
        for row in 0..3 {
            assert_eq!(
                u32::from_le_bytes(params[row * 16 + 4..row * 16 + 8].try_into().unwrap()),
                row as u32
            );
            assert_eq!(
                u32::from_le_bytes(params[row * 16 + 8..row * 16 + 12].try_into().unwrap()),
                row as u32 + 1
            );
        }
    }
}
