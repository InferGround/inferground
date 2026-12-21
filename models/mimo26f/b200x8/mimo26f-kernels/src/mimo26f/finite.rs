//! Bounded invalid-flag adapter qualified by an external GPU probe.
use super::{Fp8Error, Fp8Result};
use crate::{current_device_index, DeviceBuf, Event, Stream};

const MAX_ELEMENTS: usize = 4096 * 6144;

/// Observe a four-byte control flag after the producing stream is complete.
/// This function never copies the input tensor to host memory.
pub fn check_f32(
    stream: &Stream,
    input: &DeviceBuf,
    elements: usize,
    flag: &mut DeviceBuf,
    complete: &Event,
) -> Fp8Result<()> {
    // SAFETY: this function retains all borrows through the original producing
    // stream event, and observes only after that exact event has completed.
    unsafe{enqueue_f32(stream,input,elements,flag)}?;
    complete.record(stream)?;
    complete.sync()?;
    unsafe{observe_f32_after_drain(flag)}
}

/// Enqueue the original finite kernel on an actual retained producing stream.
///
/// # Safety
/// Keep input, flag and the actual stream alive and unchanged through proven
/// completion. For capture, retain them through every replay and graph retirement.
/// Never observe or reuse the flag before that actual stream has completed.
pub unsafe fn enqueue_f32(stream:&Stream,input:&DeviceBuf,elements:usize,flag:&mut DeviceBuf)->Fp8Result<()> {
    if elements > MAX_ELEMENTS || elements > input.bytes() / 4 || flag.bytes() != 4 {
        return Err(Fp8Error::InvalidArgument("invalid finite-flag extent"));
    }
    let owner = current_device_index();
    if input.device() != owner || flag.device() != owner {
        return Err(Fp8Error::InvalidArgument(
            "finite-flag storage has a foreign owner",
        ));
    }
    if crate::is_stub_build() {
        return Err(Fp8Error::Unsupported("finite flag requires a CUDA build"));
    }
    launch(stream,input,elements,flag)
}

/// Observe the original control flag after the actual producer has completed.
///
/// # Safety
/// The original producing stream and all graph replays must be proven complete.
/// Keep the flag's actual allocation alive and prevent concurrent writers.
pub unsafe fn observe_f32_after_drain(flag:&DeviceBuf)->Fp8Result<()> {
    if crate::CaptureGuard::active() {
        return Err(Fp8Error::InvalidArgument("finite observation refuses an active capture"));
    }
    if flag.bytes()!=4 || flag.device()!=current_device_index() {
        return Err(Fp8Error::InvalidArgument("finite observation requires the actual four-byte owner flag"));
    }
    if crate::is_stub_build(){return Err(Fp8Error::Unsupported("finite observation requires a CUDA build"));}
    let mut bytes = [0u8; 4];
    flag.read(0, &mut bytes)?;
    match u32::from_le_bytes(bytes) {
        0 => Ok(()),
        1 => Err(Fp8Error::InvalidArgument("non-finite device payload")),
        _ => Err(Fp8Error::Device("invalid finite-flag control value")),
    }
}

#[cfg(not(mimo26f_no_cuda))]
fn launch(
    stream: &Stream,
    input: &DeviceBuf,
    elements: usize,
    flag: &mut DeviceBuf,
) -> Fp8Result<()> {
    unsafe extern "C" {
        fn mimo26f_r4_invalid(
            stream: *mut std::ffi::c_void,
            data: *const f32,
            elements: usize,
            invalid: *mut i32,
        ) -> i32;
    }
    // SAFETY: both extents and physical owners were checked above. The caller
    // retains the owning storage through the stream completion event and read.
    let status = unsafe {
        mimo26f_r4_invalid(
            stream.as_raw(),
            input.ptr().cast(),
            elements,
            flag.ptr_mut().cast(),
        )
    };
    crate::check(status, "mimo26f_r4_invalid").map_err(Fp8Error::from)
}

#[cfg(mimo26f_no_cuda)]
fn launch(_: &Stream, _: &DeviceBuf, _: usize, _: &mut DeviceBuf) -> Fp8Result<()> {
    Err(Fp8Error::Unsupported("finite flag requires a CUDA build"))
}

#[cfg(test)]
mod split_tests {
    use super::*;
    #[test]
    fn enqueue_refuses_unqualified_extents_without_any_new_allocation() {
        if !crate::is_stub_build(){return;}
        let stream=Stream::per_thread();
        for (bytes,elements,flag_bytes)in [(0,1,4),(4,2,4),(4,1,3),(4,1,5),(4,MAX_ELEMENTS+1,4),(4,1,4)] {
            let input=DeviceBuf::from_dev_ptr(0x10000usize as *mut _,bytes);
            let mut flag=DeviceBuf::from_dev_ptr(0x20000usize as *mut _,flag_bytes);
            let before=crate::test_hooks::alloc_calls();
            assert!(unsafe{enqueue_f32(&stream,&input,elements,&mut flag)}.is_err());
            assert_eq!(before,crate::test_hooks::alloc_calls());
        }
    }
    #[test]
    fn observation_refuses_capture_before_any_control_read() {
        let flag=DeviceBuf::from_dev_ptr(0x20000usize as *mut _,4);
        let guard=crate::CaptureGuard::enter();
        let error=unsafe{observe_f32_after_drain(&flag)}.unwrap_err();
        assert!(error.to_string().contains("refuses an active capture"));drop(guard);
        if crate::is_stub_build(){assert!(unsafe{observe_f32_after_drain(&flag)}.is_err());}
    }
}

/// Interpret the exact original finite word after caller-proven physical completion.
pub fn observe_completed_control(value:u32)->Fp8Result<()>{
    match value{0=>Ok(()),1=>Err(Fp8Error::InvalidArgument("non-finite device payload")),_=>Err(Fp8Error::Device("invalid finite-flag control value"))}
}
#[cfg(test)]
mod completed_control_tests{
    use super::*;
    #[test]fn exact_completed_control_keeps_all_original_status_decisions(){
        assert!(observe_completed_control(0).is_ok());
        assert!(matches!(observe_completed_control(1),Err(Fp8Error::InvalidArgument("non-finite device payload"))));
        for value in [2,19,u32::MAX]{assert!(matches!(observe_completed_control(value),Err(Fp8Error::Device("invalid finite-flag control value"))));}
    }
}
