//! Checked Pro FP32 routing primitives; only resident 384/top-6 inputs.
use crate::DeviceBuf;

#[derive(Clone, Copy, Debug)]
pub struct ProRoutingGeometry {
    pub rows: u32,
    pub hash: bool,
}
impl ProRoutingGeometry {
    /// Each ids/weights buffer, proof, logits, auxiliary, and token bytes.
    pub fn bytes(self) -> Result<[usize; 5], String> {
        self.bytes_with_rows(false)
    }

    pub fn packed_ffn_bytes(self) -> Result<[usize; 5], String> {
        self.bytes_with_rows(true)
    }

    fn bytes_with_rows(self, wide_ffn: bool) -> Result<[usize; 5], String> {
        if !(1..=128).contains(&self.rows) && (!wide_ffn || !matches!(self.rows, 256 | 512 | 1024)) {
            return Err("Pro routing rows must be in its exact resident domain".into());
        }
        let m = self.rows as usize;
        Ok([
            m * 6 * 4,
            m * if self.hash { 6 * 4 } else { 384 * 4 },
            m * 384 * 4,
            if self.hash { 129280 * 6 * 4 } else { 384 * 4 },
            if self.hash { m * 4 } else { 0 },
        ])
    }
}
pub enum ProRouteParameters<'a> {
    Hash {
        tokens: &'a DeviceBuf,
        table: &'a DeviceBuf,
    },
    Score {
        bias: &'a DeviceBuf,
    },
}
#[cfg(not(ig_no_cuda))]
extern "C" {
    fn ig_pro_routing(
        ids: *mut i32,
        weights: *mut f32,
        proof: *mut f32,
        invalid: *mut i32,
        logits: *const f32,
        auxiliary: *const std::ffi::c_void,
        tokens: *const i32,
        rows: i32,
        hash: i32,
        scale: f32,
    ) -> i32;
    fn ig_pro_hash_routing_decode_on_stream(
        ids: *mut i32, weights: *mut f32, proof: *mut f32, invalid: *mut i32,
        logits: *const f32, table: *const i32, tokens: *const i32,
        real_rows: *const i32, rows: i32, scale: f32, stream: *mut std::ffi::c_void,
    ) -> i32;

}
pub fn available() -> bool {
    cfg!(not(ig_no_cuda))
}
#[allow(clippy::too_many_arguments)]
pub fn route(
    ids: &mut DeviceBuf,
    weights: &mut DeviceBuf,
    proof: &mut DeviceBuf,
    logits: &DeviceBuf,
    parameters: ProRouteParameters<'_>,
    shape: ProRoutingGeometry,
    scale: f32,
) -> Result<(), String> {
    route_with_bytes(ids, weights, proof, logits, parameters, shape, scale, shape.bytes()?, false)
}

/// [`route`] or [`route_packed_ffn`] (`wide_ffn`) whose invalid-input flag goes to the relaxed
/// scope's deferred flags when one is free: the host does not wait for the routing kernel, and
/// `RelaxedScope::finish` reports a bad row. A failed row routes to no expert (id -1, weight 0,
/// the masked-row form), so later kernels of the scope stay in bounds until that check. Outside
/// a relaxed scope, or with the flag arena full, this is the eager entry.
#[allow(clippy::too_many_arguments)]
pub fn route_flag_deferred(
    ids: &mut DeviceBuf,
    weights: &mut DeviceBuf,
    proof: &mut DeviceBuf,
    logits: &DeviceBuf,
    parameters: ProRouteParameters<'_>,
    shape: ProRoutingGeometry,
    scale: f32,
    wide_ffn: bool,
) -> Result<(), String> {
    let bytes = if wide_ffn { shape.packed_ffn_bytes()? } else { shape.bytes()? };
    route_with_bytes(ids, weights, proof, logits, parameters, shape, scale, bytes, true)
}

#[allow(clippy::too_many_arguments)]
pub fn route_packed_ffn(
    ids: &mut DeviceBuf,
    weights: &mut DeviceBuf,
    proof: &mut DeviceBuf,
    logits: &DeviceBuf,
    parameters: ProRouteParameters<'_>,
    shape: ProRoutingGeometry,
    scale: f32,
) -> Result<(), String> {
    route_with_bytes(ids, weights, proof, logits, parameters, shape, scale, shape.packed_ffn_bytes()?, false)
}

#[allow(clippy::too_many_arguments)]
fn route_with_bytes(
    ids: &mut DeviceBuf,
    weights: &mut DeviceBuf,
    proof: &mut DeviceBuf,
    logits: &DeviceBuf,
    parameters: ProRouteParameters<'_>,
    shape: ProRoutingGeometry,
    scale: f32,
    lengths: [usize; 5],
    defer: bool,
) -> Result<(), String> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err("Pro routing scale must be finite and positive".into());
    }
    let (auxiliary, tokens) = match parameters {
        ProRouteParameters::Hash { tokens, table } if shape.hash => (table, Some(tokens)),
        ProRouteParameters::Score { bias } if !shape.hash => (bias, None),
        _ => return Err("Pro route parameter kind does not match its geometry".into()),
    };
    let mut buffers = vec![
        (&*ids, lengths[0]),
        (&*weights, lengths[0]),
        (&*proof, lengths[1]),
        (logits, lengths[2]),
        (auxiliary, lengths[3]),
    ];
    if let Some(tokens) = tokens {
        buffers.push((tokens, lengths[4]));
    }
    if buffers
        .iter()
        .any(|(b, n)| b.bytes() < *n || b.ptr().is_null())
    {
        return Err("Pro routing buffer is incomplete".into());
    }
    #[cfg(ig_no_cuda)]
    {
        let _ = defer;
        Err("Pro routing requires a real CUDA build".into())
    }
    #[cfg(not(ig_no_cuda))]
    {
        let device = crate::get_device();
        if buffers
            .iter()
            .any(|(b, _)| b.device() != device || b.is_pinned())
        {
            return Err("Pro routing requires resident owners on the selected device".into());
        }
        for i in 0..buffers.len() {
            for j in i + 1..buffers.len() {
                let (a, an) = buffers[i];
                let (b, bn) = buffers[j];
                let ap = a.ptr() as usize;
                let bp = b.ptr() as usize;
                if !(ap.checked_add(an).is_some_and(|end| end <= bp)
                    || bp.checked_add(bn).is_some_and(|end| end <= ap))
                {
                    return Err("Pro routing owners overlap".into());
                }
            }
        }
        // A deferred flag lives in the relaxed scope's resident arena; the routing entry
        // zeroes it on the stream before the kernel, as it does the eager one.
        let deferred = if defer { crate::device_pool::deferred_flag() } else { None };
        let mut invalid = match deferred {
            Some(_) => None,
            None => Some(DeviceBuf::alloc(4).map_err(|e| e.to_string())?),
        };
        let flag_ptr = match (deferred, invalid.as_mut()) {
            (Some(slot), _) => slot,
            (None, Some(flag)) => flag.ptr_mut() as *mut i32,
            (None, None) => unreachable!("an eager flag is allocated when none is deferred"),
        };
        let status = unsafe {
            ig_pro_routing(
                ids.ptr_mut() as *mut i32,
                weights.ptr_mut() as *mut f32,
                proof.ptr_mut() as *mut f32,
                flag_ptr,
                logits.ptr() as *const f32,
                auxiliary.ptr(),
                tokens.map_or(std::ptr::null(), |b| b.ptr() as *const i32),
                shape.rows as i32,
                i32::from(shape.hash),
                scale,
            )
        };
        let Some(invalid) = invalid else {
            if status != 0 {
                let _ = crate::sync_per_thread();
                return Err(format!("Pro routing CUDA status {status}"));
            }
            return Ok(());
        };
        let done = crate::sync_per_thread().map_err(|e| e.to_string());
        done?;
        if status != 0 {
            return Err(format!("Pro routing CUDA status {status}"));
        }
        let mut bytes = [0; 4];
        invalid.read(0, &mut bytes).map_err(|e| e.to_string())?;
        let flag = i32::from_le_bytes(bytes);
        if flag != 0 {
            return Err(format!("Pro routing invalid input flag {flag}"));
        }
        Ok(())
    }
}

/// Enqueue the hash router for its physical decode bucket on an explicit stream.
///
/// # Safety
/// The buffers are disjoint and retained until completion/graph destruction.
/// Check the invalid flag after the collective and before accepting replay output.
#[allow(clippy::too_many_arguments)]
pub unsafe fn enqueue_hash_decode(
    ids: &mut DeviceBuf, weights: &mut DeviceBuf, proof: &mut DeviceBuf,
    invalid: &mut DeviceBuf, logits: &DeviceBuf, table: &DeviceBuf, tokens: &DeviceBuf,
    real_rows: Option<&DeviceBuf>, rows: i32, scale: f32, stream: *mut std::ffi::c_void,
) -> Result<(), String> {
    if !matches!(rows, 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32) {
        return Err("Pro hash graph requires a physical decode bucket".into());
    }
    let [r, p, l, t, i] = (ProRoutingGeometry { rows: rows as u32, hash: true }).bytes()?;
    let device = crate::get_device();
    let operands = [
        (&*ids, r), (&*weights, r), (&*proof, p), (&*invalid, 4),
        (logits, l), (table, t), (tokens, i),
    ];
    if stream.is_null() || !scale.is_finite() || scale <= 0.
        || real_rows.is_some_and(|bound| bound.bytes() != 32 || bound.is_pinned() || bound.device() != device)
        || operands.into_iter().any(|(buffer, bytes)| {
            buffer.bytes() != bytes || buffer.is_pinned() || buffer.device() != device
        })
    {
        return Err("Pro B32 hash requires exact resident storage and a valid stream/scale".into());
    }
    #[cfg(ig_no_cuda)]
    return Err("Pro B32 hash requires real CUDA".into());
    #[cfg(not(ig_no_cuda))]
    {
        let status = unsafe {
            ig_pro_hash_routing_decode_on_stream(
                ids.ptr_mut().cast(), weights.ptr_mut().cast(), proof.ptr_mut().cast(),
                invalid.ptr_mut().cast(), logits.ptr().cast(), table.ptr().cast(), tokens.ptr().cast(),
                real_rows.map_or(std::ptr::null(), |bound| bound.ptr().cast()), rows, scale, stream,
            )
        };
        if status != 0 {
            return Err(format!("Pro B32 hash CUDA status {status}"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn m1024_keeps_f32_route_and_independent_proof_domains() {
        for (hash, expected) in [
            (true, [24_576, 24_576, 1_572_864, 3_102_720, 4096]),
            (false, [24_576, 1_572_864, 1_572_864, 1536, 0]),
        ] {
            let geometry = ProRoutingGeometry { rows: 1024, hash };
            assert_eq!(geometry.packed_ffn_bytes().unwrap(), expected);
            assert!(geometry.bytes().is_err());
            for rows in [0, 129, 1023, 1025] {
                assert!(ProRoutingGeometry { rows, hash }.packed_ffn_bytes().is_err());
            }
        }
    }

    #[test]
    fn actual_pro_id_and_score_proof_lengths() {
        assert_eq!(
            ProRoutingGeometry {
                rows: 128,
                hash: true
            }
            .bytes()
            .unwrap(),
            [3072, 3072, 196608, 3102720, 512]
        );
        assert_eq!(
            ProRoutingGeometry {
                rows: 8,
                hash: false
            }
            .bytes()
            .unwrap(),
            [192, 12288, 12288, 1536, 0]
        );
        assert!(ProRoutingGeometry {
            rows: 0,
            hash: true
        }
        .bytes()
        .is_err());
        assert!(ProRoutingGeometry {
            rows: 129,
            hash: false
        }
        .bytes()
        .is_err());
    }
}
