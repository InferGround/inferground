//! Explicit Pro BF16 index scores and the K0-selected TRT device top-k.
//! Dot storage is one query (64 heads), reused on the per-thread stream.
use crate::DeviceBuf;

#[cfg(all(ig_dense_lt, not(ig_no_cuda)))]
use std::ffi::c_void;
#[cfg(all(ig_dense_lt, not(ig_no_cuda)))]
extern "C" {
    fn ig_pro_index_validate(
        q: *const c_void,
        k: *const c_void,
        w: *const c_void,
        flag: *mut i32,
        m: i32,
        cap: i32,
    ) -> i32;
    fn ig_pro_index_scale(input: *const c_void, output: *mut c_void, m: i32, flag: *mut i32)
        -> i32;
    fn ig_pro_index_finish(
        dots: *const f32,
        weights: *const c_void,
        scores: *mut f32,
        cap: i32,
        live: i32,
        flag: *mut i32,
    ) -> i32;
    fn ig_pro_index_clear(flag: *mut i32) -> i32;
    fn ig_pro_index_check_scores(scores: *const f32, cap: i32, live: i32, flag: *mut i32) -> i32;
    fn ig_pro_index_select_fits(cap: i32, requested: i32, live: i32) -> i32;
    fn ig_pro_index_select(
        indices: *mut i32,
        scores: *const f32,
        seq: *mut i32,
        aux: *mut f32,
        aux_idx: *mut i32,
        cap: i32,
        requested: i32,
        live: i32,
        offset: i32,
        flag: *mut i32,
    ) -> i32;
}

#[derive(Clone, Copy, Debug)]
pub struct ProIndexGeometry {
    pub m: u32,
    pub capacity: u32,
}
impl ProIndexGeometry {
    /// Q BF16, K BF16, folded W BF16, score F32, one-query dot F32, IDs I32.
    pub fn bytes(self) -> Result<[usize; 6], String> {
        if self.m == 0
            || self.m > 128
            || self.capacity < 128
            || self.capacity > 262144
            || !self.capacity.is_multiple_of(128)
        {
            return Err(
                "Pro index score requires M1..128 and capacity128..262144 aligned128".into(),
            );
        }
        let m = self.m as usize;
        let c = self.capacity as usize;
        Ok([
            m * 64 * 128 * 2,
            c * 128 * 2,
            m * 64 * 2,
            m * c * 4,
            64 * c * 4,
            m * self.top_k() as usize * 4,
        ])
    }
    pub fn top_k(self) -> u32 {
        self.capacity.min(1024)
    }
    pub fn metadata(self, live: &[u32], offset: u32) -> Result<(), String> {
        self.bytes()?;
        if live.len() != self.m as usize
            || live.iter().any(|&n| n > self.capacity)
            || offset > i32::MAX as u32 - self.capacity
        {
            return Err("Pro index live rows or pool offset exceed the declared geometry".into());
        }
        Ok(())
    }
    /// Vendored TRT indexerTopK.cu kMaxBlocksPerRowDecode is exactly ten.
    pub fn aux_bytes(self) -> Result<usize, String> {
        self.bytes()?;
        Ok(10 * self.top_k() as usize * 4)
    }
}
pub fn available() -> bool {
    crate::pro_native_ops::pro_bf16_available()
}

fn buffers(owners: &[(&DeviceBuf, usize)]) -> Result<(), String> {
    if owners.iter().any(|(b, n)| b.bytes() < *n) {
        return Err("Pro index owner is shorter than its geometry".into());
    }
    if !available() {
        return Err("Pro index requires the real BF16 cuBLASLt CUDA backend".into());
    }
    #[cfg(all(ig_dense_lt, not(ig_no_cuda)))]
    {
        let selected = crate::get_device();
        for (i, (a, _)) in owners.iter().enumerate() {
            if a.device() != selected || a.is_pinned() || a.ptr().is_null() {
                return Err("Pro index requires resident owners on the selected device".into());
            }
            let start = a.ptr() as usize;
            let end = start
                .checked_add(a.bytes())
                .ok_or("Pro index pointer overflow")?;
            for (b, _) in &owners[..i] {
                let other = b.ptr() as usize;
                let other_end = other
                    .checked_add(b.bytes())
                    .ok_or("Pro index pointer overflow")?;
                if start < other_end && other < end {
                    return Err("Pro index owners overlap".into());
                }
            }
        }
    }
    Ok(())
}
#[cfg(all(ig_dense_lt, not(ig_no_cuda)))]
fn status(value: i32) -> Result<(), String> {
    if value == 0 {
        Ok(())
    } else {
        Err(format!("Pro index CUDA status {value}"))
    }
}
#[cfg(all(ig_dense_lt, not(ig_no_cuda)))]
fn complete(result: Result<(), String>, flag: &DeviceBuf) -> Result<(), String> {
    let drained = crate::sync_per_thread().map_err(|e| e.to_string());
    result?;
    drained?;
    let mut bytes = [0; 4];
    flag.read(0, &mut bytes).map_err(|e| e.to_string())?;
    let value = u32::from_le_bytes(bytes);
    if value != 0 {
        return Err(format!("Pro index device finite/range flag {value}"));
    }
    Ok(())
}

pub fn scale_head_weights(output: &mut DeviceBuf, input: &DeviceBuf, m: u32) -> Result<(), String> {
    let s = ProIndexGeometry { m, capacity: 128 };
    let size = s.bytes()?[2];
    buffers(&[(output, size), (input, size)])?;
    #[cfg(any(not(ig_dense_lt), ig_no_cuda))]
    {
        Err("Pro index scale backend was not compiled".into())
    }
    #[cfg(all(ig_dense_lt, not(ig_no_cuda)))]
    {
        let mut flag = DeviceBuf::alloc(4).map_err(|e| e.to_string())?;
        let launch = status(unsafe {
            ig_pro_index_scale(
                input.ptr(),
                output.ptr_mut(),
                m as i32,
                flag.ptr_mut().cast(),
            )
        });
        complete(launch, &flag)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn scores(
    output: &mut DeviceBuf,
    workspace: &mut DeviceBuf,
    q: &DeviceBuf,
    k: &DeviceBuf,
    weights: &DeviceBuf,
    live: &[u32],
    shape: ProIndexGeometry,
) -> Result<(), String> {
    shape.metadata(live, 0)?;
    let b = shape.bytes()?;
    buffers(&[
        (q, b[0]),
        (k, b[1]),
        (weights, b[2]),
        (output, b[3]),
        (workspace, b[4]),
    ])?;
    #[cfg(any(not(ig_dense_lt), ig_no_cuda))]
    {
        Err("Pro index score backend was not compiled".into())
    }
    #[cfg(all(ig_dense_lt, not(ig_no_cuda)))]
    {
        let cap = shape.capacity;
        crate::dense_lt_abi::bf16_warm(16, cap, 128, 128, cap)?;
        let mut flag = DeviceBuf::alloc(4).map_err(|e| e.to_string())?;
        let launch = status(unsafe {
            ig_pro_index_validate(
                q.ptr(),
                k.ptr(),
                weights.ptr(),
                flag.ptr_mut().cast(),
                shape.m as i32,
                cap as i32,
            )
        });
        complete(launch, &flag)?;
        let launch = (|| {
            for (t, &active) in live.iter().enumerate() {
                for h in (0..64usize).step_by(16) {
                    unsafe {
                        crate::dense_lt_abi::bf16_gemm(
                            workspace.ptr_mut_at(h * cap as usize * 4),
                            q.ptr().byte_add((t * 64 + h) * 128 * 2),
                            k.ptr(),
                            16,
                            cap,
                            128,
                            128,
                            cap,
                        )?;
                    }
                }
                status(unsafe {
                    ig_pro_index_finish(
                        workspace.ptr().cast(),
                        weights.ptr().byte_add(t * 64 * 2),
                        output.ptr_mut_at(t * cap as usize * 4).cast(),
                        cap as i32,
                        active as i32,
                        flag.ptr_mut().cast(),
                    )
                })?;
            }
            Ok(())
        })();
        complete(launch, &flag)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn select(
    output: &mut DeviceBuf,
    scores: &DeviceBuf,
    seq: &mut DeviceBuf,
    aux: &mut DeviceBuf,
    aux_indices: &mut DeviceBuf,
    live: &[u32],
    offset: u32,
    shape: ProIndexGeometry,
) -> Result<(), String> {
    shape.metadata(live, offset)?;
    let b = shape.bytes()?;
    let a = shape.aux_bytes()?;
    buffers(&[
        (output, b[5]),
        (scores, b[3]),
        (seq, 4),
        (aux, a),
        (aux_indices, a),
    ])?;
    #[cfg(any(not(ig_dense_lt), ig_no_cuda))]
    {
        Err("Pro index selection backend was not compiled".into())
    }
    #[cfg(all(ig_dense_lt, not(ig_no_cuda)))]
    {
        for &active in live {
            if unsafe {
                ig_pro_index_select_fits(shape.capacity as i32, shape.top_k() as i32, active as i32)
            } == 0
            {
                return Err("Pro index TRT launch budget refused; no host fallback".into());
            }
        }
        let mut flag = DeviceBuf::alloc(4).map_err(|e| e.to_string())?;
        let validate = (|| {
            status(unsafe { ig_pro_index_clear(flag.ptr_mut().cast()) })?;
            for (t, &active) in live.iter().enumerate() {
                status(unsafe {
                    ig_pro_index_check_scores(
                        scores
                            .ptr()
                            .byte_add(t * shape.capacity as usize * 4)
                            .cast(),
                        shape.capacity as i32,
                        active as i32,
                        flag.ptr_mut().cast(),
                    )
                })?;
            }
            Ok(())
        })();
        complete(validate, &flag)?;
        let launch = (|| {
            for (t, &active) in live.iter().enumerate() {
                status(unsafe {
                    ig_pro_index_select(
                        output.ptr_mut_at(t * shape.top_k() as usize * 4).cast(),
                        scores
                            .ptr()
                            .byte_add(t * shape.capacity as usize * 4)
                            .cast(),
                        seq.ptr_mut().cast(),
                        aux.ptr_mut().cast(),
                        aux_indices.ptr_mut().cast(),
                        shape.capacity as i32,
                        shape.top_k() as i32,
                        active as i32,
                        offset as i32,
                        flag.ptr_mut().cast(),
                    )
                })?;
            }
            Ok(())
        })();
        complete(launch, &flag)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_workspace_and_metadata_before_device_access() {
        let s = ProIndexGeometry {
            m: 128,
            capacity: 262144,
        };
        assert_eq!(
            s.bytes().unwrap(),
            [2097152, 67108864, 16384, 134217728, 67108864, 524288]
        );
        assert_eq!(s.aux_bytes().unwrap(), 40960);
        assert!(s.metadata(&[262144; 128], i32::MAX as u32 - 262144).is_ok());
        for bad in [
            ProIndexGeometry { m: 0, ..s },
            ProIndexGeometry { m: 129, ..s },
            ProIndexGeometry { capacity: 127, ..s },
            ProIndexGeometry {
                capacity: 262272,
                ..s
            },
        ] {
            assert!(bad.bytes().is_err());
        }
        assert!(s.metadata(&[0], 0).is_err());
        assert!(s.metadata(&[262145; 128], 0).is_err());
        assert!(s.metadata(&[0; 128], i32::MAX as u32 - 262143).is_err());
    }
}
