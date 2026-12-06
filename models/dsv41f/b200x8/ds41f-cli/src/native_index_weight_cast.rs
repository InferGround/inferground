//! Original Torch cast for the final columns of the merged index projection.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::{
    cudamem,
    layer0::{borrow_native_device_tensor, last_error, Buffer},
};
use ds41f_sys::abi::{dtype, status, Tensor};

const ROWS: [usize; 7] = [1, 8, 16, 32, 128, 512, 1024];
const COLUMNS: usize = 32;
const SOURCE_ROW_STRIDE: i64 = 1056;

extern "C" {
    fn d41f_original_index_weights_bf16(
        source: *const Tensor,
        output: *mut Tensor,
        owner: *mut *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    fn d41f_original_index_weights_bf16_drop(owner: *mut c_void);
}

/// The Buffer borrows this native Torch allocation on the primary stream.
pub(crate) struct OriginalIndexWeightCast {
    output: Buffer,
    owner: NonNull<c_void>,
}

impl OriginalIndexWeightCast {
    /// Cast the last 32 columns of the original FP32 merged projection. The
    /// caller holds the FP32 allocation while this and its consumers enqueue.
    pub(crate) fn new(source: &Buffer) -> Result<Self, String> {
        let &[rows, COLUMNS] = source.shape.as_slice() else {
            return Err("Original index BF16 cast requires [M,32] input".into());
        };
        let ordinal = ROWS
            .iter()
            .position(|&value| value == rows)
            .ok_or("Original index BF16 cast has no admitted row count")?;
        if source.dtype != dtype::F32
            || source.tensor.stride[..2] != [SOURCE_ROW_STRIDE, 1]
            || !source.is_device()
        {
            return Err(
                "Original index BF16 cast requires FP32 CUDA rows with stride (1056,1)".into(),
            );
        }
        let stream = ds41f_shim::stream::entry("d41f_original_index_weights_bf16")?;
        if stream.is_null() || stream != cudamem::copy_stream() {
            return Err("Original index BF16 cast requires the model's primary CUDA stream".into());
        }
        let mut owner = std::ptr::null_mut();
        let mut tensor = Tensor::contiguous(
            std::ptr::null_mut(),
            &[rows as i64, COLUMNS as i64],
            dtype::BF16,
        );
        // SAFETY: source stays live on this stream and the shim writes both
        // outputs only after the original Torch cast succeeds.
        let result = unsafe {
            d41f_original_index_weights_bf16(source.ptr(), &mut tensor, &mut owner, stream)
        };
        if result != status::OK {
            return Err(format!(
                "Original index BF16 cast: {result}: {}",
                last_error()
            ));
        }
        let owner =
            NonNull::new(owner).ok_or("Original index BF16 cast returned no allocation owner")?;
        // SAFETY: the shim verified the native descriptor; Self retains the
        // Torch tensor until all this view's consumers have been enqueued.
        let output = unsafe { borrow_native_device_tensor(tensor) };
        let capture = cudamem::torch_model_capture_active();
        let bit = 1u32 << (ordinal + usize::from(capture) * ROWS.len());
        static OBSERVED: AtomicU32 = AtomicU32::new(0);
        if OBSERVED.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
            eprintln!(
                "DS41F_R10_OBSERVED_ORIGINAL_INDEX_BF16_CAST rows={rows} capture={capture} src_stride=1056,1 dst_stride={},1",
                tensor.stride[0],
            );
        }
        Ok(Self { output, owner })
    }

    pub(crate) fn buffer(&self) -> &Buffer {
        &self.output
    }
}

impl Drop for OriginalIndexWeightCast {
    fn drop(&mut self) {
        // SAFETY: this is the unique Torch tensor owner returned by the bridge.
        // Its allocator tracks the original stream and any graph private pool.
        unsafe { d41f_original_index_weights_bf16_drop(self.owner.as_ptr()) };
    }
}
