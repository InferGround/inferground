//! Checked resident BF16 RoPE/Hadamard/QAT consumers from pinned SGLang.
use crate::DeviceBuf;

#[derive(Clone, Copy, Debug)]
pub enum ProPrepGeometry {
    Rope {
        tokens: u32,
        heads: u32,
        dim: u32,
        inverse: bool,
    },
    Hadamard {
        tokens: u32,
        heads: u32,
    },
    Fp4 {
        tokens: u32,
        heads: u32,
    },
    KvFp8 {
        tokens: u32,
    },
}
impl ProPrepGeometry {
    /// Activation, preselected F32 coefficient rows, and diagnostic UE8M0 bytes.
    pub fn bytes(self) -> Result<[usize; 3], String> {
        let (tokens, heads, dim, coeff, scale_groups) = match self {
            Self::Rope {
                tokens, heads, dim, ..
            } => {
                if !matches!((heads, dim), (1 | 128, 512) | (1 | 64, 128)) {
                    return Err(
                        "Pro RoPE shape must be one of its four declared head layouts".into(),
                    );
                }
                (tokens, heads, dim, true, 0)
            }
            Self::Hadamard { tokens, heads } | Self::Fp4 { tokens, heads } => {
                if !matches!(heads, 1 | 64) {
                    return Err("Pro index preparation requires 1 or 64 heads of width 128".into());
                }
                (
                    tokens,
                    heads,
                    128,
                    false,
                    if matches!(self, Self::Fp4 { .. }) {
                        4
                    } else {
                        0
                    },
                )
            }
            Self::KvFp8 { tokens } => (tokens, 1, 512, false, 7),
        };
        if !(1..=128).contains(&tokens) {
            return Err("Pro preparation tokens must be in 1..128".into());
        }
        Ok([
            tokens as usize * heads as usize * dim as usize * 2,
            if coeff { tokens as usize * 64 * 4 } else { 0 },
            tokens as usize * heads as usize * scale_groups,
        ])
    }

    /// Exact wide prefill shapes, including the C4 history consumed by decode.
    pub fn packed_attention_bytes(self) -> Result<[usize; 3], String> {
        match self {
            // The 256 / 512 row buckets of a packed span aggregate too.
            Self::Rope { tokens: tokens @ (256 | 512 | 1024), heads: 128, dim: 512, .. } =>
                Ok([tokens as usize * 128 * 512 * 2, tokens as usize * 256, 0]),
            Self::Rope { tokens: 256, heads: 1, dim: 512, inverse: false } =>
                Ok([256 * 512 * 2, 256 * 256, 0]),
            Self::Rope { tokens: 256, heads: 1, dim: 128, inverse: false } =>
                Ok([256 * 128 * 2, 256 * 256, 0]),
            Self::Hadamard { tokens: 256, heads: 1 } =>
                Ok([256 * 128 * 2, 0, 0]),
            Self::Fp4 { tokens: 256, heads: 1 } =>
                Ok([256 * 128 * 2, 0, 256 * 4]),
            _ => Err("Pro wide packed attention preparation geometry mismatch".into()),
        }
    }
}

#[cfg(not(ig_no_cuda))]
extern "C" {
    fn ig_pro_rope(
        input: *const std::ffi::c_void,
        output: *mut std::ffi::c_void,
        coeff: *const f32,
        invalid: *mut i32,
        tokens: i32,
        heads: i32,
        dim: i32,
        inverse: i32,
    ) -> i32;
    fn ig_pro_hadamard(
        input: *const std::ffi::c_void,
        output: *mut std::ffi::c_void,
        invalid: *mut i32,
        tokens: i32,
        heads: i32,
    ) -> i32;
    fn ig_pro_qat(
        input: *const std::ffi::c_void,
        output: *mut std::ffi::c_void,
        scales: *mut u8,
        invalid: *mut i32,
        tokens: i32,
        heads: i32,
        fp4: i32,
    ) -> i32;
}

pub fn available() -> bool {
    cfg!(not(ig_no_cuda))
}

pub fn apply(
    output: &mut DeviceBuf,
    input: &DeviceBuf,
    coeff: Option<&DeviceBuf>,
    scales: Option<&mut DeviceBuf>,
    shape: ProPrepGeometry,
) -> Result<(), String> {
    apply_with_bytes(output, input, coeff, scales, shape, shape.bytes()?)
}

pub fn apply_packed_attention(
    output: &mut DeviceBuf,
    input: &DeviceBuf,
    coeff: Option<&DeviceBuf>,
    scales: Option<&mut DeviceBuf>,
    shape: ProPrepGeometry,
) -> Result<(), String> {
    apply_with_bytes(output, input, coeff, scales, shape, shape.packed_attention_bytes()?)
}

fn apply_with_bytes(
    output: &mut DeviceBuf,
    input: &DeviceBuf,
    coeff: Option<&DeviceBuf>,
    mut scales: Option<&mut DeviceBuf>,
    _shape: ProPrepGeometry,
    bytes: [usize; 3],
) -> Result<(), String> {
    if coeff.is_some() != (bytes[1] > 0) || scales.is_some() != (bytes[2] > 0) {
        return Err("Pro preparation coefficient/scale roles do not match its operation".into());
    }
    let mut buffers = vec![(input, bytes[0]), (&*output, bytes[0])];
    if let Some(c) = coeff {
        buffers.push((c, bytes[1]));
    }
    if let Some(s) = scales.as_deref() {
        buffers.push((s, bytes[2]));
    }
    if buffers
        .iter()
        .any(|(b, n)| b.ptr().is_null() || b.bytes() < *n)
    {
        return Err("Pro preparation buffer is incomplete".into());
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
                return Err("Pro preparation owners overlap".into());
            }
        }
    }
    #[cfg(ig_no_cuda)]
    {
        // The mutable scale borrow is used only by the real CUDA dispatch.
        let _ = &mut scales;
        Err("Pro preparation requires a real CUDA build".into())
    }
    #[cfg(not(ig_no_cuda))]
    {
        let dev = crate::get_device();
        if buffers
            .iter()
            .any(|(b, _)| b.is_pinned() || b.device() != dev)
        {
            return Err("Pro preparation requires resident owners on the selected device".into());
        }
        drop(buffers);
        // Inside a relaxed-sync scope the flag lives in the resident arena and
        // is checked once when the scope finishes.
        let deferred = crate::device_pool::deferred_flag();
        let mut flag = match deferred {
            Some(_) => None,
            None => Some(DeviceBuf::alloc(4).map_err(|e| e.to_string())?),
        };
        let invalid = match (deferred, flag.as_mut()) {
            (Some(slot), _) => slot,
            (None, Some(flag)) => flag.ptr_mut() as *mut i32,
            (None, None) => unreachable!("an eager flag is allocated when none is deferred"),
        };
        let status = unsafe {
            match _shape {
                ProPrepGeometry::Rope {
                    tokens,
                    heads,
                    dim,
                    inverse,
                } => ig_pro_rope(
                    input.ptr(),
                    output.ptr_mut(),
                    coeff.ok_or("Pro RoPE coefficients absent")?.ptr() as *const f32,
                    invalid,
                    tokens as i32,
                    heads as i32,
                    dim as i32,
                    i32::from(inverse),
                ),
                ProPrepGeometry::Hadamard { tokens, heads } => ig_pro_hadamard(
                    input.ptr(),
                    output.ptr_mut(),
                    invalid,
                    tokens as i32,
                    heads as i32,
                ),
                ProPrepGeometry::Fp4 { tokens, heads } => ig_pro_qat(
                    input.ptr(),
                    output.ptr_mut(),
                    scales
                        .as_deref_mut()
                        .ok_or("Pro FP4 scales absent")?
                        .ptr_mut() as *mut u8,
                    invalid,
                    tokens as i32,
                    heads as i32,
                    1,
                ),
                ProPrepGeometry::KvFp8 { tokens } => ig_pro_qat(
                    input.ptr(),
                    output.ptr_mut(),
                    scales
                        .as_deref_mut()
                        .ok_or("Pro KV scales absent")?
                        .ptr_mut() as *mut u8,
                    invalid,
                    tokens as i32,
                    1,
                    0,
                ),
            }
        };
        if status != 0 {
            let _ = crate::sync_per_thread();
            return Err(format!("Pro preparation CUDA status {status}"));
        }
        let Some(flag) = flag else {
            return Ok(());
        };
        let done = crate::sync_per_thread().map_err(|e| e.to_string());
        done?;
        let mut raw = [0; 4];
        flag.read(0, &mut raw).map_err(|e| e.to_string())?;
        let value = i32::from_le_bytes(raw);
        if value != 0 {
            return Err(format!("Pro preparation invalid input/math flag {value}"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_attention_widens_only_exact_query_and_c4_key_geometry() {
        for inverse in [false, true] {
            let query = ProPrepGeometry::Rope { tokens: 1024, heads: 128, dim: 512, inverse };
            assert_eq!(query.packed_attention_bytes().unwrap(), [134217728, 262144, 0]);
            assert!(query.bytes().is_err());
            for tokens in [256u32, 512] {
                let query = ProPrepGeometry::Rope { tokens, heads: 128, dim: 512, inverse };
                let t = tokens as usize;
                assert_eq!(query.packed_attention_bytes().unwrap(), [t * 128 * 512 * 2, t * 256, 0]);
                assert!(query.bytes().is_err());
            }
        }
        for dim in [128, 512] {
            let key = ProPrepGeometry::Rope { tokens: 256, heads: 1, dim, inverse: false };
            assert_eq!(key.packed_attention_bytes().unwrap(), [256 * dim as usize * 2, 65536, 0]);
            assert!(key.bytes().is_err());
        }
        let key = ProPrepGeometry::Fp4 { tokens: 256, heads: 1 };
        assert_eq!(key.packed_attention_bytes().unwrap(), [65536, 0, 1024]);
        assert!(key.bytes().is_err());
        let h = ProPrepGeometry::Hadamard { tokens: 256, heads: 1 };
        assert_eq!(h.packed_attention_bytes().unwrap(), [65536, 0, 0]);
        assert!(h.bytes().is_err());
        for tokens in [128, 129, 255, 257, 511, 513, 1023, 1025] {
            let q = ProPrepGeometry::Rope { tokens, heads: 128, dim: 512, inverse: false };
            assert!(q.packed_attention_bytes().is_err());
        }
        for shape in [
            ProPrepGeometry::Rope { tokens: 256, heads: 1, dim: 128, inverse: true },
            ProPrepGeometry::Rope { tokens: 1024, heads: 64, dim: 128, inverse: false },
            ProPrepGeometry::Hadamard { tokens: 256, heads: 64 },
            ProPrepGeometry::Fp4 { tokens: 256, heads: 64 },
            ProPrepGeometry::KvFp8 { tokens: 256 },
        ] {
            assert!(shape.packed_attention_bytes().is_err());
        }
    }

    #[test]
    fn actual_rope_and_qat_groups_have_distinct_extents() {
        assert_eq!(
            ProPrepGeometry::Rope {
                tokens: 128,
                heads: 128,
                dim: 512,
                inverse: true
            }
            .bytes()
            .unwrap(),
            [16777216, 32768, 0]
        );
        assert_eq!(
            ProPrepGeometry::Fp4 {
                tokens: 128,
                heads: 64
            }
            .bytes()
            .unwrap(),
            [2097152, 0, 32768]
        );
        assert_eq!(
            ProPrepGeometry::KvFp8 { tokens: 128 }.bytes().unwrap(),
            [131072, 0, 896]
        );
        assert_eq!(
            ProPrepGeometry::Hadamard {
                tokens: 1,
                heads: 1
            }
            .bytes()
            .unwrap(),
            [256, 0, 0]
        );
        for shape in [
            ProPrepGeometry::KvFp8 { tokens: 0 },
            ProPrepGeometry::KvFp8 { tokens: 129 },
            ProPrepGeometry::Hadamard {
                tokens: 1,
                heads: 128,
            },
            ProPrepGeometry::Fp4 {
                tokens: 1,
                heads: 2,
            },
            ProPrepGeometry::Rope {
                tokens: 1,
                heads: 64,
                dim: 512,
                inverse: false,
            },
            ProPrepGeometry::Rope {
                tokens: 1,
                heads: 128,
                dim: 128,
                inverse: false,
            },
        ] {
            assert!(shape.bytes().is_err());
        }
    }
}
