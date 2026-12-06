//! Checked standalone query norm with the official BF16 arithmetic boundaries.
use crate::DeviceBuf;

pub fn query_norm_bytes(tokens: u32, eps: f32) -> Result<usize, String> {
    if !(1..=128).contains(&tokens) || !eps.is_finite() || eps <= 0.0 {
        return Err("Pro query norm requires M=1..128 and finite positive epsilon".into());
    }
    Ok(tokens as usize * 128 * 512 * 2)
}

pub fn packed_query_norm_bytes(tokens: u32, eps: f32) -> Result<usize, String> {
    if !matches!(tokens, 256 | 512 | 1024) || !eps.is_finite() || eps <= 0.0 {
        return Err("Pro wide packed query norm requires M 256 / 512 / 1024 and finite positive epsilon".into());
    }
    Ok(tokens as usize * 128 * 512 * 2)
}

#[cfg(not(ig_no_cuda))]
extern "C" {
    fn ig_pro_query_norm(
        input: *const std::ffi::c_void,
        output: *mut std::ffi::c_void,
        invalid: *mut i32,
        tokens: i32,
        eps: f32,
    ) -> i32;
}

pub fn available() -> bool {
    cfg!(not(ig_no_cuda))
}

pub fn query_norm(
    output: &mut DeviceBuf,
    input: &DeviceBuf,
    tokens: u32,
    eps: f32,
) -> Result<(), String> {
    query_norm_with_bytes(output, input, tokens, eps, query_norm_bytes(tokens, eps)?)
}

pub fn query_norm_packed(
    output: &mut DeviceBuf,
    input: &DeviceBuf,
    tokens: u32,
    eps: f32,
) -> Result<(), String> {
    query_norm_with_bytes(output, input, tokens, eps, packed_query_norm_bytes(tokens, eps)?)
}

fn query_norm_with_bytes(
    output: &mut DeviceBuf,
    input: &DeviceBuf,
    _tokens: u32,
    _eps: f32,
    bytes: usize,
) -> Result<(), String> {
    if input.bytes() < bytes
        || output.bytes() < bytes
        || input.ptr().is_null()
        || output.ptr().is_null()
    {
        return Err("Pro query norm buffer is incomplete".into());
    }
    let a = input.ptr() as usize;
    let b = output.ptr() as usize;
    if !(a.checked_add(bytes).is_some_and(|end| end <= b)
        || b.checked_add(bytes).is_some_and(|end| end <= a))
    {
        return Err("Pro query norm owners overlap".into());
    }
    #[cfg(ig_no_cuda)]
    {
        Err("Pro query norm requires a real CUDA build".into())
    }
    #[cfg(not(ig_no_cuda))]
    {
        let dev = crate::get_device();
        if input.device() != dev
            || output.device() != dev
            || input.is_pinned()
            || output.is_pinned()
        {
            return Err("Pro query norm requires resident owners on the selected device".into());
        }
        let mut invalid = DeviceBuf::alloc(4).map_err(|e| e.to_string())?;
        let status = unsafe {
            ig_pro_query_norm(
                input.ptr(),
                output.ptr_mut(),
                invalid.ptr_mut() as *mut i32,
                _tokens as i32,
                _eps,
            )
        };
        let complete = crate::sync_per_thread().map_err(|e| e.to_string());
        complete?;
        if status != 0 {
            return Err(format!("Pro query norm CUDA status {status}"));
        }
        let mut flag = [0; 4];
        invalid.read(0, &mut flag).map_err(|e| e.to_string())?;
        let flag = i32::from_le_bytes(flag);
        if flag != 0 {
            return Err(format!("Pro query norm invalid input/math flag {flag}"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_query_shape_is_exact() {
        assert_eq!(packed_query_norm_bytes(1024, 1e-6).unwrap(), 134217728);
        assert_eq!(packed_query_norm_bytes(256, 1e-6).unwrap(), 33554432);
        assert_eq!(packed_query_norm_bytes(512, 1e-6).unwrap(), 67108864);
        for m in [0, 128, 129, 255, 257, 511, 513, 1023, 1025] {
            assert!(packed_query_norm_bytes(m, 1e-6).is_err());
        }
        assert!(packed_query_norm_bytes(1024, f32::NAN).is_err());
    }

    #[test]
    fn actual_query_shape_and_epsilon_are_bounded() {
        assert_eq!(query_norm_bytes(1, 1e-6).unwrap(), 131072);
        assert_eq!(query_norm_bytes(128, 1e-6).unwrap(), 16777216);
        for m in [0, 129, 1024, u32::MAX] {
            assert!(query_norm_bytes(m, 1e-6).is_err());
        }
        for eps in [0.0, -1e-6, f32::NAN, f32::INFINITY] {
            assert!(query_norm_bytes(1, eps).is_err());
        }
    }
}
