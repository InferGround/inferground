//! Fixed B32 device Score used by capture callers with resident inputs.
use super::*;
use crate::real::pro_flashmla_v4_bridge::Library;
use std::{
    ffi::{c_int, c_void},
    ptr::{NonNull, null_mut},
};

type Open = unsafe extern "C" fn(*mut *mut c_void, *const c_void, usize, i32) -> c_int;
type OpenRows = unsafe extern "C" fn(*mut *mut c_void, *const c_void, usize, i32, i32) -> c_int;
type Launch = unsafe extern "C" fn(
    *mut c_void, *const c_void, *const c_void, *const c_void, *mut c_void, *mut c_void,
    f32, *mut c_void,
) -> c_int;
type Close = unsafe extern "C" fn(*mut c_void) -> c_int;

pub(in crate::real) struct ProB32ScoreModule {
    handle: NonNull<c_void>,
    launch: Launch,
    close: Close,
    owner: ProOperatorOwner,
    rows: usize,
    _library: Library,
}

fn checked(code: c_int, action: &str) -> Result<()> {
    if code != 0 {
        return Err(format!("Pro B32 Score {action}: CUDA status {code}").into());
    }
    Ok(())
}

impl ProB32ScoreModule {
    pub(in crate::real) fn load(
        device: i32,
        reserve: u64,
        bridge: super::super::ProPackedArtifact<'_>,
        cubin: super::super::ProPackedArtifact<'_>,
    ) -> Result<Self> {
        Self::load_rows(device, reserve, bridge, cubin, 32)
    }

    pub(in crate::real) fn load_rows(
        device: i32, reserve: u64, bridge: super::super::ProPackedArtifact<'_>,
        cubin: super::super::ProPackedArtifact<'_>, rows: usize,
    ) -> Result<Self> {
        if !crate::pro_schedule::DECODE_GRAPH_BUCKETS.contains(&rows) {
            return Err("Pro Score graph requires a physical decode bucket".into());
        }
        let owner = ProOperatorOwner::new(device, reserve)?;
        bridge.verify()?;
        cubin.verify()?;
        let library = Library::open(bridge.path)?;
        let launch: Launch =
            unsafe { std::mem::transmute(library.symbol(c"ds_pro_b32_moe_score_enqueue")?.as_ptr()) };
        let close: Close =
            unsafe { std::mem::transmute(library.symbol(c"ds_pro_b32_moe_score_close")?.as_ptr()) };
        let data = std::fs::read(cubin.path)?;
        let mut handle = null_mut();
        let status = unsafe {
            if rows == 32 {
                let open: Open = std::mem::transmute(library.symbol(c"ds_pro_b32_moe_score_open")?.as_ptr());
                open(&mut handle, data.as_ptr().cast(), data.len(), device)
            } else {
                let open: OpenRows = std::mem::transmute(library.symbol(c"ds_pro_moe_score_open_rows")?.as_ptr());
                open(&mut handle, data.as_ptr().cast(), data.len(), device, rows as i32)
            }
        };
        checked(status, "load")?;
        let handle = NonNull::new(handle).ok_or("Pro B32 Score load returned no module")?;
        Ok(Self { handle, launch, close, owner, rows, _library: library })
    }
}

impl Drop for ProB32ScoreModule {
    fn drop(&mut self) {
        let status = unsafe { (self.close)(self.handle.as_ptr()) };
        if status != 0 {
            eprintln!("Pro B32 Score module destruction failed with CUDA status {status}");
            std::process::abort();
        }
    }
}

impl ProRouter {
    /// R2 E-10b: the score selection of one lane over logits a single-pass gate wrote.
    ///
    /// # Safety
    /// As [`Self::enqueue_b32_score_graph`].
    pub(in crate::real) unsafe fn enqueue_b32_score_select(
        &self, module: &ProB32ScoreModule, logits: &DeviceBuf, bound_and_dummy: &DeviceBuf,
        ids: &mut DeviceBuf, weights: &mut DeviceBuf, stream: *mut c_void,
    ) -> Result<()> {
        self.owner.check()?;
        module.owner.check()?;
        let ProRouteKind::Score(bias) = &self.kind else {
            return Err("Pro B32 score graph requires an official score-routed layer".into());
        };
        let device = self.owner.device;
        let rows = module.rows;
        for (buffer, bytes) in [
            (bias, 384 * 4), (bound_and_dummy, 32), (logits, rows * 384 * 4),
            (&*ids, rows * 6 * 4), (&*weights, rows * 6 * 4),
        ] {
            if buffer.bytes() != bytes || buffer.device() != device || buffer.is_pinned() {
                return Err("Pro B32 score selection has a noncompact resident operand".into());
            }
        }
        if module.owner.device != device || stream as usize <= 2 {
            return Err("Pro B32 score selection requires the bound explicit capture stream".into());
        }
        checked(
            unsafe {
                (module.launch)(
                    module.handle.as_ptr(), logits.ptr(), bias.ptr(), bound_and_dummy.ptr(),
                    weights.ptr_mut(), ids.ptr_mut(), self.scale, stream,
                )
            },
            "launch",
        )
    }

    pub(in crate::real) fn warm_b32_score_graph(&self) -> Result<()> {
        self.warm_decode_score_graph(32)
    }

    pub(in crate::real) fn warm_decode_score_graph(&self, rows: usize) -> Result<()> {
        self.owner.check()?;
        if self.is_hash() || !crate::pro_schedule::DECODE_GRAPH_BUCKETS.contains(&rows) {
            return Err("Pro B32 score graph requires an official score-routed layer".into());
        }
        #[cfg(ig_dense_lt)]
        {
            self.owner.budget(crate::real::pro_ops::lt_workspace_budget())?;
            ig_kernels::dense_lt_abi::bf16_warm(rows as u32, 384, 7168, 7168, 384)?;
            Ok(())
        }
        #[cfg(not(ig_dense_lt))]
        Err("Pro B32 score graph requires IG_DENSE_LT=1".into())
    }

    /// # Safety
    /// The caller holds all spans and this module through graph destruction and
    /// stream drain. The selected stream owns the cuBLASLt workspace. The first
    /// I32 in bound_and_dummy is the true count bounded by the physical rows; byte 16 is the pinned
    /// wrapper's distinct, aligned unused argument. Launches may not overlap.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::real) unsafe fn enqueue_b32_score_graph(
        &self, module: &ProB32ScoreModule, input: &DeviceBuf, bound_and_dummy: &DeviceBuf,
        logits: &mut DeviceBuf, ids: &mut DeviceBuf, weights: &mut DeviceBuf, stream: *mut c_void,
    ) -> Result<()> {
        self.owner.check()?;
        module.owner.check()?;
        let ProRouteKind::Score(bias) = &self.kind else {
            return Err("Pro B32 score graph requires an official score-routed layer".into());
        };
        let weight = self.gate.buffer();
        let device = self.owner.device;
        let rows = module.rows;
        for (buffer, bytes) in [
            (input, rows * 7168 * 2), (weight, 384 * 7168 * 2), (bias, 384 * 4),
            (bound_and_dummy, 32), (&*logits, rows * 384 * 4),
            (&*ids, rows * 6 * 4), (&*weights, rows * 6 * 4),
        ] {
            if buffer.bytes() != bytes || buffer.device() != device || buffer.is_pinned() {
                return Err("Pro B32 score graph has a noncompact resident operand".into());
            }
        }
        if module.owner.device != device || stream as usize <= 2 {
            return Err("Pro B32 score graph requires the bound explicit capture stream".into());
        }
        #[cfg(ig_dense_lt)]
        unsafe {
            // The resident B32 GEMM already serves hash-routed official layers.
            ig_kernels::dense_lt_abi::pro_decode_gate_on_stream(
                logits.ptr_mut(), input.ptr(), weight.ptr(), rows as u32, stream,
            )?;
            checked(
                (module.launch)(
                    module.handle.as_ptr(), logits.ptr(), bias.ptr(), bound_and_dummy.ptr(),
                    weights.ptr_mut(), ids.ptr_mut(), self.scale, stream,
                ),
                "launch",
            )
        }
        #[cfg(not(ig_dense_lt))]
        {
            let _ = (&module.launch, self.scale);
            Err("Pro B32 score graph requires IG_DENSE_LT=1".into())
        }
    }
}
