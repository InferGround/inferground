//! Fixed-address score and legacy index selection for native GLM-5.3 decode.
use super::{host_error, kernel};
use crate::{Error, Result};
use mimo26f_kernels::mimo26f::{indexer, kv_dev::KvDevice};
use mimo26f_kernels::host::{DeviceBuf, Stream};

const CAPACITY: u32 = 128;
const INDEX_WIDTH: usize = 128;

pub(super) struct Runtime {
    history: DeviceBuf,
    scores: DeviceBuf,
    mask: DeviceBuf,
    indices: DeviceBuf,
    invalid: DeviceBuf,
}

impl Runtime {
    pub(super) fn new() -> Result<Self> {
        let mut mask = DeviceBuf::alloc(CAPACITY as usize).map_err(host_error)?;
        mask.write(0, &[1; CAPACITY as usize]).map_err(host_error)?;
        let mut invalid = DeviceBuf::alloc(4).map_err(host_error)?;
        invalid.write(0, &[0; 4]).map_err(host_error)?;
        Ok(Self {
            history: DeviceBuf::alloc(CAPACITY as usize * INDEX_WIDTH * 4).map_err(host_error)?,
            scores: DeviceBuf::alloc(CAPACITY as usize * 4).map_err(host_error)?,
            mask,
            indices: DeviceBuf::alloc(CAPACITY as usize * 4).map_err(host_error)?,
            invalid,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn select(
        &mut self,
        stream: &Stream,
        kv: &KvDevice,
        params: &DeviceBuf,
        full_index: u32,
        hidden: &DeviceBuf,
        hidden_width: u32,
        weights: &DeviceBuf,
        query: &DeviceBuf,
        current: &DeviceBuf,
    ) -> Result<DeviceBuf> {
        // The rank owner drains the stream and destroys graphs before retiring
        // the actual KV allocation, fixed scratch and sealed weights.
        unsafe {
            kv.read_indexer_history_bf16(
                stream,
                params,
                full_index,
                current,
                &mut self.history,
                &mut self.invalid,
            )
        }
        .map_err(kernel)?;
        indexer::indexer_scores_only_device(
            stream,
            hidden,
            weights,
            query,
            &self.history,
            &mut self.scores,
            1,
            CAPACITY,
            hidden_width,
        )
        .map_err(kernel)?;
        indexer::topk_indices_params_with_order(
            stream,
            &self.scores,
            &self.mask,
            params,
            &mut self.indices,
            1,
            CAPACITY,
            CAPACITY,
            indexer::AllSelectedOrder::Legacy,
        )
        .map_err(kernel)?;
        // The layer's MLA consumer reads on this stream before the next full layer
        // overwrites the frame. Shared layers use the original per-forward stamp.
        Ok(DeviceBuf::from_dev_ptr(
            self.indices.ptr().cast_mut(),
            self.indices.bytes(),
        ))
    }

    pub(crate) fn decode_flags(&self) -> &DeviceBuf {
        &self.invalid
    }

    pub(super) fn check_after_drain(&self) -> Result<()> {
        let mut raw = [0; 4];
        self.invalid.read(0, &mut raw).map_err(host_error)?;
        if raw != [0; 4] {
            return Err(Error::new(format!(
                "invalid native device indexer history flags {:#x}",
                u32::from_le_bytes(raw)
            )));
        }
        Ok(())
    }
}
