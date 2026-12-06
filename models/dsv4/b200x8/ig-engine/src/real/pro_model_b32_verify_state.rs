//! R2 D-5 O-1: the verify graph's per-slot device step state, built by
//! SGLang's spec v2 accept chain (the FutureMap analogue of
//! `managers/overlap_utils.py`): `verify_tree_greedy` on the target argmax,
//! `accept_lens = num_correct_drafts + 1` (a torch op in SGLang), then
//! `_verify_commit_outputs` for each slot's new sequence length and bonus.
//!
//! Slot `i` is span `i` of the owner's plan: lane 0 row `i` its bonus row and
//! lane 1 row `i` its draft row (uniform steps, every span two tokens). The
//! host stages the committed lengths; the replay reads back the new lengths
//! and bonus tokens, which the episode checks against its own commit.
use super::*;
use crate::real::pro_d4a::{
    D4aManifest, D4aRuntime, Dtype, FfiArg, SglangFunction, TorchOps, TritonKernel, TritonValue,
};

const SLOTS: usize = 32;
const WIDTH: usize = 2;
const PAIR_BYTES: usize = 8;

/// `IG_PRO_VERIFY_DEVICE_STATE=1` (needs `IG_PRO_D4A_MANIFEST`).
pub(in crate::real::pro_model) fn device_state_enabled() -> bool {
    std::env::var("IG_PRO_VERIFY_DEVICE_STATE").as_deref() == Ok("1")
}

pub(in crate::real::pro_model) struct VerifyDeviceState {
    owner: ProOperatorOwner,
    tree: SglangFunction,
    commit: TritonKernel,
    torch: TorchOps,
    /// Committed length of each slot before this step (staged), `[32]` i64.
    seq_lens: DeviceBuf,
    seq_stage: DeviceBuf,
    /// `[32, 2]` i64 drafted tokens and target argmax; only low words are
    /// written, the high words stay zero (token ids are non-negative).
    candidates: DeviceBuf,
    target: DeviceBuf,
    /// The static two-token chain tree, `[32, 2]` i64 each.
    retrive_index: DeviceBuf,
    next_token: DeviceBuf,
    next_sibling: DeviceBuf,
    predict: DeviceBuf,
    accept_index: DeviceBuf,
    num_correct: DeviceBuf,
    accept_lens: DeviceBuf,
    new_seq_lens: DeviceBuf,
    bonus: DeviceBuf,
    last_steps: DeviceBuf,
    correct: DeviceBuf,
    select: DeviceBuf,
    ids: DeviceBuf,
    /// Keeps the SGLang libraries (and `libtvm_ffi`) resident.
    _runtime: D4aRuntime,
}

fn i64_bytes(values: &[i64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

impl VerifyDeviceState {
    /// `tvm_ffi` is the `libtvm_ffi.so` the B32 bridges loaded (open after them).
    pub(in crate::real::pro_model) fn allocate(owner: &ProOperatorOwner, tvm_ffi: &std::path::Path) -> Result<Self> {
        owner.check()?;
        let manifest = D4aManifest::from_env()?.ok_or("IG_PRO_VERIFY_DEVICE_STATE needs IG_PRO_D4A_MANIFEST")?;
        let torch = TorchOps::open(&manifest)?;
        let runtime = D4aRuntime::open_with_runtime(manifest, tvm_ffi)?;
        let tree = runtime.sglang_function("speculative_tree", "verify_tree_greedy")?;
        // DRAFT_WIDTH = 2, INDEX_STRIDE_0 = 2 (receipt variant DJHTDUMH).
        let commit = runtime.triton_kernel(owner.device, "_verify_commit_outputs_kernel", "DJHTDUMH")?;
        let rows = SLOTS * WIDTH;
        let tree_rows = |values: Vec<i64>| -> Result<DeviceBuf> {
            let mut buffer = allocate(owner, rows * 8)?;
            buffer.write(0, &i64_bytes(&values))?;
            Ok(buffer)
        };
        Ok(Self {
            owner: owner.child(),
            tree,
            commit,
            torch,
            seq_lens: zero(owner, SLOTS * 8)?,
            seq_stage: DeviceBuf::alloc_pinned(SLOTS * 8)?,
            candidates: zero(owner, rows * 8)?,
            target: zero(owner, rows * 8)?,
            retrive_index: tree_rows((0..rows as i64).collect())?,
            next_token: tree_rows((0..SLOTS).flat_map(|_| [1, -1]).collect())?,
            next_sibling: tree_rows(vec![-1; rows])?,
            predict: zero(owner, rows * 4)?,
            accept_index: zero(owner, rows * 4)?,
            num_correct: zero(owner, SLOTS * 4)?,
            accept_lens: zero(owner, SLOTS * 4)?,
            new_seq_lens: zero(owner, SLOTS * 8)?,
            bonus: zero(owner, SLOTS * 4)?,
            last_steps: zero(owner, SLOTS * 8)?,
            correct: zero(owner, SLOTS * 4)?,
            select: zero(owner, SLOTS * 8)?,
            ids: zero(owner, rows * 8)?,
            _runtime: runtime,
        })
    }

    /// Stage each slot's committed length (the span's first position);
    /// unused slots stage zero.
    ///
    /// # Safety
    /// The previous replay drained; stage on the replay stream.
    pub(in crate::real::pro_model) unsafe fn stage(&mut self, starts: &[usize], stream: &SideStream) -> Result<()> {
        self.owner.check()?;
        stream.require_outside_capture()?;
        if starts.len() > SLOTS {
            return Err("Pro verify device state stages at most 32 slots".into());
        }
        let mut values = [0i64; SLOTS];
        for (value, &start) in values.iter_mut().zip(starts) {
            *value = i64::try_from(start)?;
        }
        unsafe { ig_kernels::h2d_async_on(&mut self.seq_lens, 0, &i64_bytes(&values), &self.seq_stage, 0, stream)? };
        Ok(())
    }

    /// The accept chain of one replay: `tokens[lane]` are the lanes' input
    /// tokens (`[32]` i32), `pairs[lane]` their target argmax pairs
    /// (`[32]` of f32 value, u32 token).
    ///
    /// # Safety
    /// Same-stream producers; keep every owner through graph destruction.
    pub(in crate::real::pro_model) unsafe fn enqueue(
        &mut self, tokens: [&DeviceBuf; 2], pairs: [&DeviceBuf; 2], stream: &SideStream,
    ) -> Result<()> {
        self.owner.check()?;
        let device = self.owner.device;
        for lane in 0..2 {
            // Request order: row 2i + lane; the token is the pair's second word.
            ig_kernels::copy_2d_async_on(&mut self.candidates, lane * 8, WIDTH * 8, tokens[lane], 0, 4, 4, SLOTS, stream)?;
            ig_kernels::copy_2d_async_on(&mut self.target, lane * 8, WIDTH * 8, pairs[lane], 4, PAIR_BYTES, 4, SLOTS, stream)?;
        }
        // eagle_sample: predict zeros, accept_index -1 (fresh tensors in SGLang).
        ig_kernels::memset_async_on(&mut self.predict, 0, 0, SLOTS * WIDTH * 4, stream)?;
        ig_kernels::memset_async_on(&mut self.accept_index, 0, 0xff, SLOTS * WIDTH * 4, stream)?;
        let pair = [SLOTS, WIDTH];
        let args = [
            FfiArg::cuda(&self.predict, 0, Dtype::I32, &[SLOTS * WIDTH])?,
            FfiArg::cuda(&self.accept_index, 0, Dtype::I32, &pair)?,
            FfiArg::cuda(&self.num_correct, 0, Dtype::I32, &[SLOTS])?,
            FfiArg::cuda(&self.candidates, 0, Dtype::I64, &pair)?,
            FfiArg::cuda(&self.retrive_index, 0, Dtype::I64, &pair)?,
            FfiArg::cuda(&self.next_token, 0, Dtype::I64, &pair)?,
            FfiArg::cuda(&self.next_sibling, 0, Dtype::I64, &pair)?,
            FfiArg::cuda(&self.target, 0, Dtype::I64, &pair)?,
        ];
        unsafe {
            self.tree.call(device, &args, stream.raw())?;
            self.torch.add_i32(&self.num_correct, &mut self.accept_lens, SLOTS, 1, device, stream.raw())?;
            let pointer = |buffer: &DeviceBuf| TritonValue::Pointer(buffer.ptr() as usize);
            // prepare_verify_commit_outputs: grid cdiv(max(bs, predict), 128).
            self.commit.launch([1, 1, 1], &[
                pointer(&self.predict), pointer(&self.accept_index), pointer(&self.accept_lens),
                pointer(&self.seq_lens), pointer(&self.new_seq_lens), pointer(&self.bonus),
                TritonValue::I32(SLOTS as i32), TritonValue::I32((SLOTS * WIDTH) as i32),
                pointer(&self.last_steps), pointer(&self.correct), pointer(&self.select), pointer(&self.ids),
            ], stream.raw())?;
        }
        Ok(())
    }

    /// Readback spans: new sequence lengths (`[32]` i64), bonus (`[32]` i32).
    pub(in crate::real::pro_model) fn outputs(&self) -> [&DeviceBuf; 2] {
        [&self.new_seq_lens, &self.bonus]
    }
}

/// The device step state of one replay, `slots` real spans.
pub(in crate::real::pro_model) struct DeviceStateReplay {
    pub(in crate::real::pro_model) new_seq_lens: Vec<i64>,
    pub(in crate::real::pro_model) bonus: Vec<i32>,
}

impl DeviceStateReplay {
    pub(in crate::real::pro_model) const BYTES: usize = SLOTS * 8 + SLOTS * 4;

    pub(in crate::real::pro_model) fn parse(bytes: &[u8], slots: usize) -> Result<Self> {
        if bytes.len() != Self::BYTES || slots > SLOTS {
            return Err("Pro verify device state payload differs".into());
        }
        let (lens, bonus) = bytes.split_at(SLOTS * 8);
        Ok(Self {
            new_seq_lens: lens.chunks_exact(8).take(slots).map(|c| i64::from_le_bytes(c.try_into().expect("8 bytes"))).collect(),
            bonus: bonus.chunks_exact(4).take(slots).map(|c| i32::from_le_bytes(c.try_into().expect("4 bytes"))).collect(),
        })
    }
}
