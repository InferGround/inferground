//! Exact pinned B32 mHC head and FlashInfer BF16 output norm.
use super::*;
use crate::real::{pro_flashmla_v4_bridge::Library, pro_ops::ProOperatorOwner};
use std::{
    ffi::{c_int, c_void},
    ptr::{NonNull, null_mut},
};

type Open = unsafe extern "C" fn(*mut *mut c_void, *const c_void, *const c_void, i32, *mut c_void) -> c_int;
type OpenRows = unsafe extern "C" fn(
    *mut *mut c_void, *const c_void, *const c_void, u32, i32, *mut c_void,
) -> c_int;
type Enqueue = unsafe extern "C" fn(
    *mut c_void, *const c_void, *const c_void, *const c_void, *const c_void, *const c_void,
    *mut c_void, *mut c_void, *mut c_void,
) -> c_int;
type Close = unsafe extern "C" fn(*mut c_void) -> c_int;

#[allow(dead_code)]
pub(in crate::real::pro_model) struct B32Terminal<'model, 'stream> {
    device_plan: B32TerminalDevicePlan,
    owner: &'model ProOperatorOwner,
    head_hc: &'model crate::real::ProHcContext,
    stream: &'stream SideStream,
}

pub(in crate::real::pro_model) struct B32TerminalDevicePlan {
    handle: NonNull<c_void>,
    enqueue: Enqueue,
    close: Close,
    norm: DeviceBuf,
    mixed: DeviceBuf,
    normalized: ProBf16Activation,
    _library: Library,
}

fn status(value: c_int, operation: &str) -> Result<()> {
    if value != 0 {
        return Err(format!("Pro B32 terminal {operation}: CUDA status {value}").into());
    }
    Ok(())
}

#[allow(dead_code)]
impl<'model, 'stream> B32Terminal<'model, 'stream> {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::real::pro_model) fn load(
        owner: &'model ProOperatorOwner,
        head_hc: &'model crate::real::ProHcContext,
        head_norm: &crate::real::ProRmsNorm,
        rank: ProRank,
        stream: &'stream SideStream,
        rows: usize,
        bridge: crate::real::ProPackedArtifact<'_>,
        mhc: crate::real::ProPackedArtifact<'_>,
        rms: crate::real::ProPackedArtifact<'_>,
    ) -> Result<Self> {
        owner.check()?;
        stream.require_outside_capture()?;
        for artifact in [bridge, mhc, rms] {
            artifact.verify()?;
        }
        // R3 9.38: the four-lane verify terminal covers every lane (128 rows) and feeds the
        // head in 64-row passes; any other terminal feeds one head pass of its own rows.
        let head_rows = if rows == crate::pro_schedule::MTP_VERIFY_GRAPH_ROWS && super::verify_head_single_pass() {
            super::VERIFY_HEAD_ROWS
        } else {
            rows
        };
        let shape = GraphHeadRows::new(head_rows)?;
        if rows != MAX_LOCAL {
            warm(shape.global)?;
        }
        let norm = head_hc.load_b32_terminal_norm(head_norm, rank)?;
        let bytes = rows * HIDDEN * 2;
        owner.budget((2 * bytes) as u64)?;
        let mixed = allocate(owner, bytes)?;
        let normalized = ProBf16Activation {
            data: allocate(owner, bytes)?,
            rows,
            cols: HIDDEN,
            owner: owner.child(),
        };

        let library = Library::open(bridge.path)?;
        let enqueue: Enqueue =
            unsafe { std::mem::transmute(library.symbol(c"ds_pro_b32_terminal_enqueue")?.as_ptr()) };
        let close: Close =
            unsafe { std::mem::transmute(library.symbol(c"ds_pro_b32_terminal_close")?.as_ptr()) };
        let mhc_image = std::fs::read(mhc.path)?;
        let rms_image = std::fs::read(rms.path)?;
        let mut handle = null_mut();
        let mhc_image = mhc_image.as_ptr().cast();
        let rms_image = rms_image.as_ptr().cast();
        let opened = unsafe {
            if rows == MAX_LOCAL {
                let open: Open = std::mem::transmute(library.symbol(c"ds_pro_b32_terminal_open")?.as_ptr());
                open(&mut handle, mhc_image, rms_image, owner.device, stream.raw())
            } else {
                let open: OpenRows = std::mem::transmute(library.symbol(c"ds_pro_terminal_open_rows")?.as_ptr());
                open(&mut handle, mhc_image, rms_image, rows as u32, owner.device, stream.raw())
            }
        };
        status(opened, "load")?;
        let handle = NonNull::new(handle).ok_or("Pro B32 terminal load returned no owner")?;
        Ok(Self {
            owner, head_hc, stream,
            device_plan: B32TerminalDevicePlan {
                norm, mixed, normalized, handle, enqueue, close, _library: library,
            },
        })
    }

    /// # Safety
    /// The residual is the same-stream terminal FFN output. The graph owner
    /// keeps the residual, this owner and the stream alive through graph
    /// destruction and drain. No competing launch may overwrite either output.
    pub(in crate::real::pro_model) unsafe fn enqueue(
        &mut self, residual: &ProBf16Activation,
    ) -> Result<&ProBf16Activation> {
        self.owner.check()?;
        residual.owner.check()?;
        let rows = self.device_plan.normalized.rows;
        if residual.rows != rows || residual.cols != HC_COLS
            || residual.buffer().bytes() != rows * HC_COLS * 2
            || residual.buffer().device() != self.owner.device || residual.buffer().is_pinned()
        {
            return Err("Pro terminal requires compact resident BF16 HC4 bucket rows".into());
        }
        status(unsafe {
            (self.device_plan.enqueue)(
                self.device_plan.handle.as_ptr(), residual.buffer().ptr(), self.head_hc.function().buffer().ptr(),
                self.head_hc.scale_buffer().ptr(), self.head_hc.base_buffer().ptr(), self.device_plan.norm.ptr(),
                self.device_plan.mixed.ptr_mut(), self.device_plan.normalized.data.ptr_mut(), self.stream.raw(),
            )
        }, "enqueue")?;
        Ok(&self.device_plan.normalized)
    }

    pub(in crate::real::pro_model) fn witness_boundaries(&self) -> Result<(Vec<u8>, Vec<u8>)> {
        self.owner.check()?;
        let mut mixed = vec![0; self.device_plan.mixed.bytes()];
        self.device_plan.mixed.read(0, &mut mixed)?;
        Ok((mixed, self.device_plan.normalized.read_bytes()?))
    }
    /// Keep the captured handle and fixed spans until graph destruction.
    pub(in crate::real::pro_model) fn into_device_plan(self) -> B32TerminalDevicePlan {
        self.device_plan
    }
}

impl B32TerminalDevicePlan {
    /// The normalized BF16 head input the last replay left.
    pub(in crate::real::pro_model) fn normalized(&self) -> &ProBf16Activation {
        &self.normalized
    }
}

impl Drop for B32TerminalDevicePlan {
    fn drop(&mut self) {
        if let Err(error) = status(unsafe { (self.close)(self.handle.as_ptr()) }, "close") {
            eprintln!("{error}");
            std::process::abort();
        }
    }
}
