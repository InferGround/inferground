//! Same-stream greedy reduction over one F32 vocabulary row.

#[derive(Debug, Eq, PartialEq)]
pub enum Reduced {
    Token(u32),
    NonFinite(u32),
}

#[cfg(any(not(glm53f_no_cuda), test))]
fn decode(key: u64, vocab: u32) -> super::Fp8Result<Reduced> {
    use super::Fp8Error;

    let token = !(key as u32);
    if token >= vocab {
        return Err(Fp8Error::InvalidArgument("device greedy result outside vocabulary"));
    }
    if key >> 32 == u32::MAX as u64 {
        return Ok(Reduced::NonFinite(token));
    }
    Ok(Reduced::Token(token))
}

#[cfg(any(not(glm53f_no_cuda), test))]
fn teacher_key(token: u32, vocab: u32) -> super::Fp8Result<u64> {
    if token >= vocab {
        return Err(super::Fp8Error::InvalidArgument("teacher token outside the vocabulary"));
    }
    // The embedding reads the encoded ID. The high word denotes a finite score.
    Ok((0x8000_0000u64 << 32) | u64::from(!token))
}

#[cfg(not(glm53f_no_cuda))]
mod device {
    use super::super::{Fp8Error, Fp8Result};
    use crate::host::{current_device_index, d2h_async, h2d_async, DeviceBuf, Stream};
    use core::ffi::c_void;

    extern "C" {
        fn glm53f_r5_embed_greedy(
            stream: *mut c_void,
            key: *const u64,
            table: *const u16,
            hidden: *mut f32,
            vocab: u32,
            width: u32,
        ) -> i32;

        fn glm53f_r5_reduce_greedy(
            stream: *mut c_void,
            workspace: *mut c_void,
            workspace_bytes: *mut usize,
            logits: *const f32,
            result: *mut u64,
            vocab: i32,
        ) -> i32;

        fn glm53f_r5_reduce_greedy_rows(
            stream: *mut c_void,
            workspace: *mut c_void,
            workspace_bytes: *mut usize,
            logits: *const f32,
            results: *mut u64,
            vocab: i32,
            rows: i32,
        ) -> i32;
    }

    /// Greedy reduction of up to `max_rows` contiguous F32 vocabulary rows with one
    /// segmented reduction and one readback, per row identical to [`Workspace`].
    pub struct RowsWorkspace {
        storage: DeviceBuf,
        results: DeviceBuf,
        vocab: i32,
        max_rows: i32,
    }

    impl RowsWorkspace {
        pub fn new(vocab: u32, max_rows: u32) -> Fp8Result<Self> {
            let vocab = i32::try_from(vocab)
                .ok().filter(|&value| value > 0)
                .ok_or(Fp8Error::InvalidArgument("invalid device greedy vocabulary"))?;
            let max_rows = i32::try_from(max_rows)
                .ok().filter(|&value| value > 0)
                .ok_or(Fp8Error::InvalidArgument("invalid device greedy row bound"))?;
            let mut bytes = 0;
            let rc = unsafe {
                glm53f_r5_reduce_greedy_rows(
                    core::ptr::null_mut(), core::ptr::null_mut(), &mut bytes,
                    core::ptr::null(), core::ptr::null_mut(), vocab, max_rows,
                )
            };
            crate::error::check_rt(rc, "glm53f_r5_reduce_greedy_rows workspace size")?;
            Ok(Self {
                storage: DeviceBuf::alloc(bytes.max(1))?,
                results: DeviceBuf::alloc(max_rows as usize * size_of::<u64>())?,
                vocab,
                max_rows,
            })
        }

        /// Reduce `rows` rows of `logits` ([rows, vocab] F32) and queue their keys into
        /// `stage[0 .. rows * 8]`, all on `stream`.
        pub fn launch_and_queue(&mut self, stream: &Stream, logits: &DeviceBuf, rows: u32,
                                stage: &DeviceBuf) -> Fp8Result<()> {
            self.launch_and_queue_at(stream, logits, rows, stage, 0)
        }

        /// Reduce `rows` rows of `logits` ([rows, vocab] F32) and queue their keys into
        /// `stage[stage_row_offset * 8 .. (stage_row_offset + rows) * 8]`, all on `stream`.
        pub fn launch_and_queue_at(&mut self, stream: &Stream, logits: &DeviceBuf, rows: u32,
                                   stage: &DeviceBuf, stage_row_offset: usize) -> Fp8Result<()> {
            let owner = current_device_index();
            let rows_i = i32::try_from(rows).ok().filter(|&r| r > 0 && r <= self.max_rows)
                .ok_or(Fp8Error::InvalidArgument("greedy row count outside the workspace"))?;
            let want = rows as usize * self.vocab as usize * size_of::<f32>();
            let byte_off = stage_row_offset
                .checked_mul(size_of::<u64>())
                .ok_or(Fp8Error::InvalidArgument("greedy stage row offset overflow"))?;
            let byte_len = rows as usize * size_of::<u64>();
            if owner != self.storage.device() || owner != logits.device() || logits.bytes() != want
                || byte_off.checked_add(byte_len).is_none_or(|end| stage.bytes() < end)
            {
                return Err(Fp8Error::InvalidArgument("invalid device greedy rows owner or extent"));
            }
            let mut bytes = self.storage.bytes();
            let rc = unsafe {
                glm53f_r5_reduce_greedy_rows(
                    stream.as_raw(), self.storage.ptr_mut(), &mut bytes, logits.ptr().cast(),
                    self.results.ptr_mut().cast(), self.vocab, rows_i,
                )
            };
            crate::error::check_rt(rc, "glm53f_r5_reduce_greedy_rows")?;
            d2h_async(stage, byte_off, &self.results, 0, byte_len, stream)?;
            Ok(())
        }

        /// The device keys of the last launch (u64 per row), for stream-ordered readers.
        pub fn results(&self) -> &DeviceBuf {
            &self.results
        }

        /// Row `row` of the keys queued into the mapped pinned `stage`, after the caller
        /// synchronized the producer stream.
        pub fn read_after_sync(&self, stage: &DeviceBuf, row: usize) -> Fp8Result<super::Reduced> {
            let offset = row * size_of::<u64>();
            let host = stage
                .host_bytes()
                .ok_or(Fp8Error::InvalidArgument("greedy rows stage is not mapped host memory"))?;
            let bytes: [u8; size_of::<u64>()] = host
                .get(offset..offset + size_of::<u64>())
                .and_then(|value| value.try_into().ok())
                .ok_or(Fp8Error::InvalidArgument("greedy row is outside the stage"))?;
            super::decode(u64::from_ne_bytes(bytes), self.vocab as u32)
        }
    }

    pub struct Workspace {
        storage: DeviceBuf,
        result: DeviceBuf,
        vocab: i32,
    }

    impl Workspace {
        pub fn new(vocab: u32) -> Fp8Result<Self> {
            let vocab = i32::try_from(vocab)
                .ok().filter(|&value| value > 0)
                .ok_or(Fp8Error::InvalidArgument("invalid device greedy vocabulary"))?;
            let mut bytes = 0;
            let rc = unsafe {
                glm53f_r5_reduce_greedy(
                    core::ptr::null_mut(), core::ptr::null_mut(), &mut bytes,
                    core::ptr::null(), core::ptr::null_mut(), vocab,
                )
            };
            crate::error::check_rt(rc, "glm53f_r5_reduce_greedy workspace size")?;
            Ok(Self {
                storage: DeviceBuf::alloc(bytes.max(1))?,
                result: DeviceBuf::alloc(size_of::<u64>())?,
                vocab,
            })
        }

        pub fn launch(&mut self, stream: &Stream, logits: &DeviceBuf, vocab: u32) -> Fp8Result<()> {
            let owner = current_device_index();
            if owner != self.storage.device() || owner != logits.device()
                || vocab != self.vocab as u32 || logits.bytes() != vocab as usize * size_of::<f32>()
            {
                return Err(Fp8Error::InvalidArgument("invalid device greedy input owner or extent"));
            }
            let mut bytes = self.storage.bytes();
            let rc = unsafe {
                glm53f_r5_reduce_greedy(
                    stream.as_raw(), self.storage.ptr_mut(), &mut bytes, logits.ptr().cast(),
                    self.result.ptr_mut().cast(), self.vocab,
                )
            };
            crate::error::check_rt(rc, "glm53f_r5_reduce_greedy")?;
            Ok(())
        }

        pub fn embed(&self, stream: &Stream, table: &DeviceBuf, hidden: &mut DeviceBuf, width: u32) -> Fp8Result<()> {
            let owner = current_device_index();
            let row_bytes = width as usize * size_of::<u16>();
            if owner != self.result.device() || owner != table.device() || owner != hidden.device()
                || table.bytes() != row_bytes * self.vocab as usize || hidden.bytes() != width as usize * size_of::<f32>()
            {
                return Err(Fp8Error::InvalidArgument("invalid greedy embedding owner or extent"));
            }
            let rc = unsafe {
                glm53f_r5_embed_greedy(
                    stream.as_raw(), self.result.ptr().cast(), table.ptr().cast(),
                    hidden.ptr_mut().cast(), self.vocab as u32, width,
                )
            };
            crate::error::check_rt(rc, "glm53f_r5_embed_greedy")?;
            Ok(())
        }

        /// The caller has read the prediction and drained the producer stream.
        pub fn write_teacher_after_drain(&mut self, token: u32) -> Fp8Result<()> {
            if current_device_index() != self.result.device() {
                return Err(Fp8Error::InvalidArgument("invalid device greedy output owner"));
            }
            let key = super::teacher_key(token, self.vocab as u32)?;
            self.result.write(0, &key.to_ne_bytes())?;
            Ok(())
        }

        pub fn queue_teacher(&mut self, token: u32, stage: &DeviceBuf, offset: usize, stream: &Stream) -> Fp8Result<()> {
            let key = super::teacher_key(token, self.vocab as u32)?;
            h2d_async(&mut self.result, 0, &key.to_ne_bytes(), stage, offset, stream)?;
            Ok(())
        }

        pub fn queue_readback(&self, stage: &DeviceBuf, offset: usize, stream: &Stream) -> Fp8Result<()> {
            d2h_async(stage, offset, &self.result, 0, size_of::<u64>(), stream)?;
            Ok(())
        }

        pub fn read_snapshot(&self, stage: &DeviceBuf, offset: usize) -> Fp8Result<super::Reduced> {
            let mut bytes = [0u8; size_of::<u64>()];
            stage.read(offset, &mut bytes)?;
            super::decode(u64::from_ne_bytes(bytes), self.vocab as u32)
        }

        /// [`Self::read_snapshot`] for a mapped pinned `stage` whose producer stream the
        /// caller has already synchronized: the bytes are read from the host mapping
        /// instead of through a device copy and a per-thread stream synchronization.
        pub fn read_snapshot_after_sync(&self, stage: &DeviceBuf, offset: usize) -> Fp8Result<super::Reduced> {
            let host = stage
                .host_bytes()
                .ok_or(Fp8Error::InvalidArgument("greedy snapshot stage is not mapped host memory"))?;
            let bytes: [u8; size_of::<u64>()] = host
                .get(offset..offset + size_of::<u64>())
                .and_then(|row| row.try_into().ok())
                .ok_or(Fp8Error::InvalidArgument("greedy snapshot offset is outside the stage"))?;
            super::decode(u64::from_ne_bytes(bytes), self.vocab as u32)
        }

        /// The caller has already drained the producer stream.
        pub fn read_after_drain(&self) -> Fp8Result<super::Reduced> {
            if current_device_index() != self.result.device() {
                return Err(Fp8Error::InvalidArgument("invalid device greedy output owner"));
            }
            let mut bytes = [0u8; size_of::<u64>()];
            self.result.read(0, &mut bytes)?;
            super::decode(u64::from_ne_bytes(bytes), self.vocab as u32)
        }
    }
}

#[cfg(glm53f_no_cuda)]
mod device {
    use super::super::{Fp8Error, Fp8Result};
    use crate::host::{DeviceBuf, Stream};

    pub struct RowsWorkspace;

    impl RowsWorkspace {
        pub fn new(_vocab: u32, _max_rows: u32) -> Fp8Result<Self> {
            Err(Fp8Error::Unsupported("device greedy requires CUDA"))
        }

        pub fn launch_and_queue(&mut self, _stream: &Stream, _logits: &DeviceBuf, _rows: u32,
                                _stage: &DeviceBuf) -> Fp8Result<()> {
            Err(Fp8Error::Unsupported("device greedy requires CUDA"))
        }

        pub fn launch_and_queue_at(&mut self, _stream: &Stream, _logits: &DeviceBuf, _rows: u32,
                                   _stage: &DeviceBuf, _stage_row_offset: usize) -> Fp8Result<()> {
            Err(Fp8Error::Unsupported("device greedy requires CUDA"))
        }

        pub fn read_after_sync(&self, _stage: &DeviceBuf, _row: usize) -> Fp8Result<super::Reduced> {
            Err(Fp8Error::Unsupported("device greedy requires CUDA"))
        }

        pub fn results(&self) -> &DeviceBuf {
            unreachable!("a stub greedy workspace cannot be constructed")
        }
    }

    pub struct Workspace;

    impl Workspace {
        pub fn new(_vocab: u32) -> Fp8Result<Self> {
            Err(Fp8Error::Unsupported("device greedy requires CUDA"))
        }

        pub fn launch(&mut self, _stream: &Stream, _logits: &DeviceBuf, _vocab: u32) -> Fp8Result<()> {
            Err(Fp8Error::Unsupported("device greedy requires CUDA"))
        }

        pub fn embed(&self, _stream: &Stream, _table: &DeviceBuf, _hidden: &mut DeviceBuf, _width: u32) -> Fp8Result<()> {
            Err(Fp8Error::Unsupported("device greedy requires CUDA"))
        }

        pub fn queue_teacher(&mut self, _token: u32, _stage: &DeviceBuf, _offset: usize, _stream: &Stream) -> Fp8Result<()> {
            Err(Fp8Error::Unsupported("device greedy requires CUDA"))
        }

        pub fn queue_readback(&self, _stage: &DeviceBuf, _offset: usize, _stream: &Stream) -> Fp8Result<()> {
            Err(Fp8Error::Unsupported("device greedy requires CUDA"))
        }

        pub fn read_snapshot(&self, _stage: &DeviceBuf, _offset: usize) -> Fp8Result<super::Reduced> {
            Err(Fp8Error::Unsupported("device greedy requires CUDA"))
        }
        pub fn read_snapshot_after_sync(&self, _stage: &DeviceBuf, _offset: usize) -> Fp8Result<super::Reduced> {
            Err(Fp8Error::Unsupported("device greedy requires CUDA"))
        }

        pub fn read_after_drain(&self) -> Fp8Result<super::Reduced> {
            Err(Fp8Error::Unsupported("device greedy requires CUDA"))
        }

        pub fn write_teacher_after_drain(&mut self, _token: u32) -> Fp8Result<()> {
            Err(Fp8Error::Unsupported("device greedy requires CUDA"))
        }
    }
}

pub use device::{RowsWorkspace, Workspace};

#[cfg(test)]
mod tests {
    #[test]
    fn decode_distinguishes_token_bad_value_and_bad_extent() {
        assert_eq!(super::decode(0x8000_0000_ffff_fffa, 16).unwrap(), super::Reduced::Token(5));
        assert_eq!(super::decode(0xffff_ffff_ffff_fff5, 16).unwrap(), super::Reduced::NonFinite(10));
        assert!(super::decode(0x8000_0000_ffff_ffef, 16).is_err());
        for token in [0, 7, 154_879] {
            let key = super::teacher_key(token, 154_880).unwrap();
            assert_eq!(super::decode(key, 154_880).unwrap(), super::Reduced::Token(token));
        }
        assert!(super::teacher_key(154_880, 154_880).is_err());
    }
}
