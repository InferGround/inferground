//! Safe Rust bindings over the d41f C ABI (C++ shim).
//!
//! Subsystem rules: Rust crates call the C++ shim only through the C ABI in ds41f-shim/csrc/d41f_abi.h (POD types and opaque handles, an explicit stream on every call, errors as an int32 code plus a thread-local message, no exceptions across it).
//!
//! The C++ side owns no tensors and throws no exceptions; every entry returns a
//! status code and leaves a thread-local message on failure.

#![deny(unsafe_op_in_unsafe_fn)]

use core::ffi::{c_char, CStr};

pub use ds41f_sys::abi::{Tensor, ABI_VERSION};

// The scale-table expansion is called from the layer driver, which owns the
// device buffers; the descriptor-level wrappers are re-exported here so the call
// site names the entry rather than a crate-private module.
#[cfg(not(ds41f_shim_stub))]
pub use d41f_lib::{expand_sf_ue8m0, expand_sf_ue8m0_ref};

// The packed-scale block GEMM and the pack that feeds it. Same reason as
// the expansion above: the driver owns the descriptors, so the entries are named
// here rather than through a crate-private module.
#[cfg(not(ds41f_shim_stub))]
pub use d41f_lib::{
    gemm_fp8_block_packed_ref_tensors, gemm_fp8_block_packed_tensors, pack_sf_ue8m0,
    pack_sf_ue8m0_ref, RECIPE_PACKED_BLOCK, RECIPE_PACKED_ROW,
};

// The attention operand assembly. The w4a_idx host wrappers and the
// prefill fallback are both reachable from the layer driver, which owns the
// device descriptors; the modules were private until the port's call site moved
// them to the device path.
#[cfg(not(ds41f_shim_stub))]
pub mod w4a_idx;
#[cfg(not(ds41f_shim_stub))]
pub mod prefill_attn;
mod w4a_kv;
mod w4a_meta;
mod w4a_decode;
mod w4a_sched;
mod w4a_yoco;
mod w4b_gather;
mod w4b_kvcache;
mod w4b_quant;
mod w4b_dflash;
mod w4c_fused;
mod w4c_fused2;
mod w4c_sampling;
mod w4c_mhc;
mod w4c_vision;
mod d41f_lib;
pub use d41f_lib::{device_bytes_equal, DeviceByteSpan};
// The layer-0 exercise's host layer-0 exercise is the transport's first caller; the module
// was delivered before its consumer and its surface was private until then.
pub mod ep;
pub mod stream;
mod w5_kvnorm;
// The compressor tail's captured call needs to know which definition of
// `d41f_kv_norm_rope` this build linked, because the host reference ignores the
// row offset the device launcher applies. The module stays private; only the
// probe is named here, the way `top2`/`permute` name their dispatch probes.
pub use w5_kvnorm::kv_norm_rope_device_linked;
mod w5v_attn;
mod w5v_ops;
mod w6_engram;
pub mod engram_table;
pub mod w6_indexer;
pub mod w6_indexer_mxfp4;
// The greedy decode's logits-row top-2 (host oracle plus the dispatch
// probe of the compiled launcher). The CLI's decode step is the only caller.
pub mod top2;
// The q_b weight/scale row permutation (host oracle plus the dispatch
// probe of the vendor launcher). The CLI's load-time prestage is the caller.
pub mod permute;

/// The bf16 -> f32 widening where the bytes are (the compressor rows).
pub mod bf16cast;

/// The device top-k for the candidate chain's selections.
pub mod topk_dev;

/// One decode row's whole candidate chain, device-side.
pub mod candidate_chain;

/// Group-agnostic grading utilities (ulp comparison, byte accounting), shared by
/// every test module in this crate.
#[cfg(test)]
pub(crate) mod test_util;

mod ffi {
    use core::ffi::c_char;

    use ds41f_sys::abi::{MlaDecodeArgs, Tensor};

    extern "C" {
        pub fn d41f_abi_version() -> u32;
        pub fn d41f_abi_sizeof_tensor() -> usize;
        pub fn d41f_backend_name() -> *const c_char;
        pub fn d41f_last_error() -> *const c_char;
        pub fn d41f_check_tensor(tensor: *const Tensor) -> i32;
        pub fn d41f_gemm_nt_f32(
            a: *const Tensor,
            b: *const Tensor,
            d: *mut Tensor,
            stream: *mut core::ffi::c_void,
        ) -> i32;
        pub fn d41f_topk_f32(
            scores: *const Tensor,
            values: *mut Tensor,
            indices: *mut Tensor,
            k: i32,
            stream: *mut core::ffi::c_void,
        ) -> i32;
        pub fn d41f_mla_decode(args: *const MlaDecodeArgs, stream: *mut core::ffi::c_void) -> i32;
        pub fn d41f_gemm_nt_bf16(
            a: *const Tensor,
            b: *const Tensor,
            d: *mut Tensor,
            stream: *mut core::ffi::c_void,
        ) -> i32;
        pub fn d41f_gemm_nt_bf16_dynamic_m(
            a: *const Tensor,
            b: *const Tensor,
            d: *mut Tensor,
            stream: *mut core::ffi::c_void,
        ) -> i32;
        pub fn d41f_backend_init(config: *const ds41f_sys::abi::BackendConfig) -> i32;
        pub fn d41f_backend_ready() -> u32;
    }
}

fn cstr(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: the shim returns pointers to static or thread-local NUL-terminated strings.
    unsafe { CStr::from_ptr(ptr).to_string_lossy().into_owned() }
}

/// ABI revision reported by the linked shim.
pub fn abi_version() -> u32 {
    #[cfg(not(ds41f_shim_stub))]
    {
        // SAFETY: no arguments, no aliasing.
        unsafe { ffi::d41f_abi_version() }
    }
    #[cfg(ds41f_shim_stub)]
    {
        ABI_VERSION
    }
}

/// Size of the tensor descriptor as seen by C++.
pub fn tensor_size() -> usize {
    #[cfg(not(ds41f_shim_stub))]
    {
        // SAFETY: no arguments, no aliasing.
        unsafe { ffi::d41f_abi_sizeof_tensor() }
    }
    #[cfg(ds41f_shim_stub)]
    {
        core::mem::size_of::<Tensor>()
    }
}

/// What this build of the shim compiled in, as (name, value), for the build check (`inferground info`
/// caps): the CUDA operators, the vendor (libtorch, DeepGEMM) translation unit, FlashMLA, the device
/// indexer selection, the native paged index (DeepSelect), and whether this is the pure-Rust stub.
/// The official serving build has the first five on and `shim_stub` off.
pub const BUILD_CAPS: [(&str, bool); 6] = [
    ("cuda_ops", cfg!(ds41f_cuda_ops)),
    ("shim_vendor", cfg!(ds41f_shim_vendor)),
    ("flashmla", cfg!(ds41f_flashmla)),
    ("indexer_device", cfg!(ds41f_indexer_device)),
    ("native_paged_index", cfg!(ds41f_native_paged_index)),
    ("shim_stub", cfg!(ds41f_shim_stub)),
];

/// Backend name ("mock" in a build without the vendor libraries).
pub fn backend_name() -> String {
    #[cfg(not(ds41f_shim_stub))]
    {
        // SAFETY: returns a static NUL-terminated string.
        cstr(unsafe { ffi::d41f_backend_name() })
    }
    #[cfg(ds41f_shim_stub)]
    {
        "rust-stub".to_string()
    }
}

/// Bring the vendor backend up (ABI v5). Idempotent; call once before the
/// first BF16 GEMM. Returns the shim's error message on failure.
pub fn backend_init(config: &ds41f_sys::abi::BackendConfig) -> Result<(), String> {
    #[cfg(not(ds41f_shim_stub))]
    {
        // SAFETY: `config` is a live POD struct; the shim copies what it needs
        // and every pointer inside it is either null or a NUL-terminated string.
        let rc = unsafe { ffi::d41f_backend_init(config) };
        if rc == ds41f_sys::abi::status::OK {
            Ok(())
        } else {
            Err(last_error())
        }
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = config;
        Err("shim stub: no backend".to_string())
    }
}

/// True once `backend_init` has succeeded in this process.
pub fn backend_ready() -> bool {
    #[cfg(not(ds41f_shim_stub))]
    {
        // SAFETY: no arguments, no aliasing.
        unsafe { ffi::d41f_backend_ready() == 1 }
    }
    #[cfg(ds41f_shim_stub)]
    {
        false
    }
}

/// Thread-local error message left by the last failing call.
pub fn last_error() -> String {
    #[cfg(not(ds41f_shim_stub))]
    {
        // SAFETY: returns a thread-local NUL-terminated string.
        cstr(unsafe { ffi::d41f_last_error() })
    }
    #[cfg(ds41f_shim_stub)]
    {
        String::new()
    }
}

/// Validates a descriptor on the C++ side (shape, ndim, null data).
pub fn check_tensor(tensor: &Tensor) -> Result<(), String> {
    #[cfg(not(ds41f_shim_stub))]
    {
        // SAFETY: the reference is valid for the call; the shim only reads it.
        let rc = unsafe { ffi::d41f_check_tensor(tensor) };
        if rc == 0 {
            Ok(())
        } else {
            Err(last_error())
        }
    }
    #[cfg(ds41f_shim_stub)]
    {
        if tensor.ndim < 1 || tensor.ndim > 4 || tensor.data.is_null() {
            return Err("invalid descriptor".to_string());
        }
        Ok(())
    }
}

/// Converts a status code into a Result, pulling the thread-local message.
pub fn status_result(code: i32) -> Result<(), String> {
    if code == ds41f_sys::abi::status::OK {
        Ok(())
    } else {
        Err(last_error())
    }
}

/// D = A * B^T for f32 row-major matrices (A is MxK, B is NxK, D is MxN).
pub fn gemm_nt_f32(
    a: &mut [f32],
    m: i64,
    k: i64,
    b: &mut [f32],
    n: i64,
    d: &mut [f32],
) -> Result<(), String> {
    if a.len() as i64 != m * k || b.len() as i64 != n * k || d.len() as i64 != m * n {
        return Err("gemm buffer length does not match shape".to_string());
    }
    #[cfg(not(ds41f_shim_stub))]
    {
        let ta = Tensor::contiguous_2d(a.as_mut_ptr().cast(), m, k, ds41f_sys::abi::dtype::F32);
        let tb = Tensor::contiguous_2d(b.as_mut_ptr().cast(), n, k, ds41f_sys::abi::dtype::F32);
        let td = Tensor::contiguous_2d(d.as_mut_ptr().cast(), m, n, ds41f_sys::abi::dtype::F32);
        // SAFETY: descriptors point at live Rust buffers for the duration of the call.
        let mut td = td;
        let code = unsafe { ffi::d41f_gemm_nt_f32(&ta, &tb, &mut td, crate::stream::entry_or_refuse("d41f_gemm_nt_f32")) };
        status_result(code)
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (a, b, d);
        Err("shim not built".to_string())
    }
}

/// Top-k over a 1-D f32 score vector; ties keep the lower index.
pub fn topk_f32(scores: &[f32], k: usize) -> Result<(Vec<f32>, Vec<i32>), String> {
    if k == 0 || k > scores.len() {
        return Err("topk k out of range".to_string());
    }
    #[cfg(not(ds41f_shim_stub))]
    {
        let mut src = scores.to_vec();
        let mut values = vec![0f32; k];
        let mut indices = vec![0i32; k];
        let ts = Tensor::contiguous_1d(src.as_mut_ptr().cast(), src.len() as i64, ds41f_sys::abi::dtype::F32);
        let tv = Tensor::contiguous_1d(values.as_mut_ptr().cast(), k as i64, ds41f_sys::abi::dtype::F32);
        let ti = Tensor::contiguous_1d(indices.as_mut_ptr().cast(), k as i64, ds41f_sys::abi::dtype::I32);
        // SAFETY: descriptors point at live Rust buffers for the duration of the call.
        let mut tv = tv;
        let mut ti = ti;
        let code = unsafe { ffi::d41f_topk_f32(&ts, &mut tv, &mut ti, k as i32, crate::stream::entry_or_refuse("d41f_topk_f32")) };
        status_result(code)?;
        Ok((values, indices))
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = scores;
        Err("shim not built".to_string())
    }
}

/// Sparse MLA decode. The mock backend validates the shape contract and then
/// reports that real math needs the CUDA backend.
#[allow(clippy::too_many_arguments)]
pub fn mla_decode(
    q: (&mut [f32], &[i64]),
    kv: (&mut [f32], &[i64]),
    indices: (&mut [i32], &[i64]),
    out: (&mut [f32], &[i64]),
    d_v: i32,
    sm_scale: f32,
    batch_invariant: bool,
) -> Result<(), String> {
    #[cfg(not(ds41f_shim_stub))]
    {
        use ds41f_sys::abi::{dtype, MlaDecodeArgs};
        let (q_buf, q_dims) = q;
        let (kv_buf, kv_dims) = kv;
        let (idx_buf, idx_dims) = indices;
        let (out_buf, out_dims) = out;
        let tq = Tensor::contiguous(q_buf.as_mut_ptr().cast(), q_dims, dtype::F32);
        let tkv = Tensor::contiguous(kv_buf.as_mut_ptr().cast(), kv_dims, dtype::F32);
        let ti = Tensor::contiguous(idx_buf.as_mut_ptr().cast(), idx_dims, dtype::I32);
        let mut tout = Tensor::contiguous(out_buf.as_mut_ptr().cast(), out_dims, dtype::F32);
        let args = MlaDecodeArgs {
            q: &tq,
            kv: &tkv,
            indices: &ti,
            topk_length: core::ptr::null(),
            attn_sink: core::ptr::null(),
            out: &mut tout,
            softmax_lse: core::ptr::null_mut(),
            d_v,
            sm_scale,
            batch_invariant: if batch_invariant { 1 } else { 0 },
        };
        // SAFETY: all descriptors point at live Rust buffers for the duration of the call.
        let code = unsafe { ffi::d41f_mla_decode(&args, crate::stream::entry_or_refuse("d41f_mla_decode")) };
        status_result(code)
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (q, kv, indices, out, d_v, sm_scale, batch_invariant);
        Err("shim not built".to_string())
    }
}

/// BF16 GEMM-NT through the vendor backend (mock builds report the backend gap).
pub fn gemm_nt_bf16(a: &mut [u16], b: &mut [u16], d: &mut [u16], m: i64, k: i64, n: i64) -> Result<(), String> {
    if a.len() as i64 != m * k || b.len() as i64 != n * k || d.len() as i64 != m * n {
        return Err("gemm buffer length does not match shape".to_string());
    }
    #[cfg(not(ds41f_shim_stub))]
    {
        let ta = Tensor::contiguous_2d(a.as_mut_ptr().cast(), m, k, ds41f_sys::abi::dtype::BF16);
        let tb = Tensor::contiguous_2d(b.as_mut_ptr().cast(), n, k, ds41f_sys::abi::dtype::BF16);
        let td = Tensor::contiguous_2d(d.as_mut_ptr().cast(), m, n, ds41f_sys::abi::dtype::BF16);
        let mut td = td;
        // SAFETY: descriptors point at live Rust buffers for the duration of the call.
        let code = unsafe { ffi::d41f_gemm_nt_bf16(&ta, &tb, &mut td, crate::stream::entry_or_refuse("d41f_gemm_nt_bf16")) };
        status_result(code)
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (a, b, d, m, k, n);
        Err("shim not built".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The build check reads these names (`inferground info` caps); a default build (no switch, the mock
    /// shim the CPU tests link) compiles none of the device parts in.
    #[test]
    fn build_caps_name_the_switches_and_a_default_build_has_none() {
        let names: Vec<&str> = BUILD_CAPS.iter().map(|(name, _)| *name).collect();
        assert_eq!(names, ["cuda_ops", "shim_vendor", "flashmla", "indexer_device", "native_paged_index", "shim_stub"]);
        if !cfg!(any(ds41f_cuda_ops, ds41f_shim_vendor)) {
            assert!(BUILD_CAPS[..5].iter().all(|(_, on)| !on), "{BUILD_CAPS:?}");
        }
    }

    #[test]
    fn abi_versions_match() {
        assert_eq!(abi_version(), ABI_VERSION);
    }

    #[test]
    fn tensor_layout_matches() {
        assert_eq!(tensor_size(), core::mem::size_of::<Tensor>());
    }

    #[test]
    fn backend_name_matches_the_build() {
        #[cfg(ds41f_shim_vendor)]
        assert_eq!(backend_name(), "vendor");
        #[cfg(not(ds41f_shim_vendor))]
        assert_eq!(backend_name(), "mock");
    }

    #[test]
    #[cfg(not(ds41f_shim_vendor))]
    fn backend_init_reports_the_mock_gap() {
        let config = ds41f_sys::abi::BackendConfig::default();
        let error = backend_init(&config).expect_err("the mock build has no JIT runtime");
        assert!(error.contains("vendor backend"), "unexpected error: {error}");
        assert!(!backend_ready());
    }

    #[test]
    fn valid_tensor_passes() {
        let mut buf = [0f32; 8];
        let tensor = Tensor::contiguous_1d(buf.as_mut_ptr().cast(), 8, ds41f_sys::abi::dtype::F32);
        assert!(check_tensor(&tensor).is_ok());
    }

    #[test]
    fn bad_ndim_is_rejected() {
        let mut buf = [0f32; 8];
        let mut tensor = Tensor::contiguous_1d(buf.as_mut_ptr().cast(), 8, ds41f_sys::abi::dtype::F32);
        tensor.ndim = 9;
        let err = check_tensor(&tensor).expect_err("ndim 9 must be rejected");
        assert!(err.contains("ndim"), "unexpected error: {err}");
    }

    #[cfg(not(ds41f_shim_stub))]
    #[test]
    fn gemm_nt_matches_hand_computation() {
        let mut a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2x3
        let mut b = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0]; // 2x3
        let mut d = [0f32; 4]; // 2x2
        gemm_nt_f32(&mut a, 2, 3, &mut b, 2, &mut d).expect("gemm");
        assert_eq!(d, [1.0, 2.0, 4.0, 5.0]);
    }

    #[test]
    fn gemm_buffer_mismatch_is_rejected_before_the_call() {
        let mut a = [1.0f32; 6];
        let mut b = [1.0f32; 6];
        let mut d = [0f32; 4];
        let err = gemm_nt_f32(&mut a, 2, 3, &mut b, 3, &mut d).expect_err("buffer mismatch");
        assert!(err.contains("buffer length"), "unexpected error: {err}");
    }

    #[cfg(not(ds41f_shim_stub))]
    #[test]
    fn gemm_inner_dimension_error_comes_from_cpp() {
        let mut a = [0f32; 6]; // 2x3
        let mut b = [0f32; 12]; // 3x4, inner dimension disagrees with k = 3
        let mut d = [0f32; 6]; // 2x3
        let ta = Tensor::contiguous_2d(a.as_mut_ptr().cast(), 2, 3, ds41f_sys::abi::dtype::F32);
        let tb = Tensor::contiguous_2d(b.as_mut_ptr().cast(), 3, 4, ds41f_sys::abi::dtype::F32);
        let mut td = Tensor::contiguous_2d(d.as_mut_ptr().cast(), 2, 3, ds41f_sys::abi::dtype::F32);
        // SAFETY: descriptors point at live Rust buffers.
        let code = unsafe { ffi::d41f_gemm_nt_f32(&ta, &tb, &mut td, core::ptr::null_mut()) };
        assert_eq!(code, ds41f_sys::abi::status::ERR_SHAPE);
        assert!(last_error().contains("inner"), "unexpected error: {}", last_error());
    }

    #[cfg(not(ds41f_shim_stub))]
    #[test]
    fn topk_returns_values_and_indices() {
        let scores = [0.5f32, 0.9, 0.1, 0.9];
        let (values, indices) = topk_f32(&scores, 2).expect("topk");
        assert_eq!(values, vec![0.9, 0.9]);
        assert_eq!(indices, vec![1, 3]);
    }

    #[cfg(not(ds41f_shim_vendor))]
    #[test]
    fn bf16_gemm_reports_the_vendor_gap_in_mock_mode() {
        let mut a = vec![0u16; 8];
        let mut b = vec![0u16; 8];
        let mut d = vec![0u16; 4];
        let err = gemm_nt_bf16(&mut a, &mut b, &mut d, 2, 4, 2).expect_err("mock has no bf16 gemm");
        assert!(
            err.contains("vendor backend") || err.contains("not built"),
            "unexpected error: {err}"
        );
    }

    /// The run-time-M entry exists in every build and behaves like the compiled-M one in mock mode
    /// (null operands refused, otherwise the backend gap).
    #[cfg(all(not(ds41f_shim_vendor), not(ds41f_shim_stub)))]
    #[test]
    fn bf16_gemm_dynamic_m_matches_the_mock_entry() {
        let (mut a, mut b, mut d) = (vec![0u16; 8], vec![0u16; 8], vec![0u16; 4]);
        let ta = Tensor::contiguous_2d(a.as_mut_ptr().cast(), 2, 4, ds41f_sys::abi::dtype::BF16);
        let tb = Tensor::contiguous_2d(b.as_mut_ptr().cast(), 2, 4, ds41f_sys::abi::dtype::BF16);
        let mut td = Tensor::contiguous_2d(d.as_mut_ptr().cast(), 2, 2, ds41f_sys::abi::dtype::BF16);
        // SAFETY: descriptors point at live Rust buffers; the null-operand call reads nothing.
        let (dynamic, fixed, null) = unsafe {
            (
                ffi::d41f_gemm_nt_bf16_dynamic_m(&ta, &tb, &mut td, core::ptr::null_mut()),
                ffi::d41f_gemm_nt_bf16(&ta, &tb, &mut td, core::ptr::null_mut()),
                ffi::d41f_gemm_nt_bf16_dynamic_m(core::ptr::null(), &tb, &mut td, core::ptr::null_mut()),
            )
        };
        assert_eq!(dynamic, fixed);
        assert_ne!(dynamic, ds41f_sys::abi::status::OK);
        assert_ne!(null, ds41f_sys::abi::status::OK);
    }

    #[cfg(not(ds41f_shim_stub))]
    #[test]
    fn topk_rejects_k_above_len() {
        let scores = [0.5f32, 0.9];
        assert!(topk_f32(&scores, 3).is_err());
    }

    #[cfg(not(ds41f_shim_stub))]
    #[test]
    fn mla_decode_reports_backend_required() {
        let mut q = [0f32; 64];
        let mut kv = [0f32; 64];
        let mut idx = [0i32; 1];
        let mut out = [0f32; 64];
        let err = mla_decode(
            (&mut q, &[1, 1, 1, 64]),
            (&mut kv, &[1, 1, 1, 64]),
            (&mut idx, &[1, 1, 1]),
            (&mut out, &[1, 1, 1, 64]),
            64,
            0.14,
            true,
        )
        .expect_err("mock must report the backend requirement");
        assert!(err.contains("CUDA backend"), "unexpected error: {err}");
    }

    #[cfg(not(ds41f_shim_stub))]
    #[test]
    fn mla_decode_rejects_two_dimensional_indices() {
        let mut q = [0f32; 64];
        let mut kv = [0f32; 64];
        let mut idx = [0i32; 4];
        let mut out = [0f32; 64];
        let err = mla_decode(
            (&mut q, &[1, 1, 1, 64]),
            (&mut kv, &[1, 1, 1, 64]),
            (&mut idx, &[1, 4]),
            (&mut out, &[1, 1, 1, 64]),
            64,
            0.14,
            true,
        )
        .expect_err("2-D indices must be rejected");
        assert!(err.contains("3-D"), "unexpected error: {err}");
    }
}
