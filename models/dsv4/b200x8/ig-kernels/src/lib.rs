//! FFI to the ds CUDA kernel library. Linux + NVIDIA only; on other
//! hosts the crate compiles to nothing so the workspace still builds.

/// What this build of the kernels compiled in, as (name, value) (`inferground info` caps):
/// the build switches' cfgs and the architecture request (`default`: the toolkit's
/// default list). Emitted in declarations-only builds as well.
pub const BUILD_CAPS: &[(&str, &str)] = &[
    // false: a declarations-only build (IG_NO_CUDA or no nvcc), whose switches stay off.
    ("cuda", if cfg!(ig_no_cuda) { "false" } else { "true" }),
    ("fp8_gemm", if cfg!(ig_fp8_gemm) { "true" } else { "false" }),
    ("dense_lt", if cfg!(ig_dense_lt) { "true" } else { "false" }),
    ("trtllm_fp4", if cfg!(ig_trtllm_fp4) { "true" } else { "false" }),
    ("ep_deepe_cabi", if cfg!(ig_ep_deepe_cabi) { "true" } else { "false" }),
    ("ep_ll", if cfg!(ig_ep_deepe_ll) { "true" } else { "false" }),
    ("dense_fp8", if cfg!(ig_dense_fp8) { "true" } else { "false" }),
    ("cuda_archs", env!("IG_KERNELS_CUDA_ARCHS")),
];

/// Pro-only checked native primitive consumers.
#[cfg(target_os = "linux")]
pub mod pro_native_ops;
pub mod pro_nextn_ops;
pub mod pro_r3_probe;
pub mod pro_r3_rope_woa;
pub mod pro_r3_mega_layout;
pub mod pro_layout_switch;
pub mod pro_r3_fp4_sim;
pub mod pro_r3_fp4_quant;
#[cfg(target_os = "linux")]
pub mod pro_fp8_quant;
#[cfg(target_os = "linux")]
pub mod pro_copy_ops;
#[cfg(target_os = "linux")]
pub mod pro_router_ops;
#[cfg(target_os = "linux")]
pub mod pro_shape_probe;
#[cfg(target_os = "linux")]
pub mod pro_query_norm_ops;
#[cfg(target_os = "linux")]
pub mod pro_prep_ops;
pub mod pro_index_ops;
pub mod pro_sparse_ops;
#[cfg(target_os = "linux")]
pub mod pro_decode_metadata;

/// A2.5a: DeepEP A1 C ABI bindings, present only when the crate is built with
/// `IG_EP_DEEPE_CABI=1` (default off). Nothing else in the crate references it.
#[cfg(all(target_os = "linux", ig_ep_deepe_cabi))]
pub mod deepep_abi;

/// S1 W-D: Rust FFI for the DeepGEMM FP8/FP4 tensor-core C ABI.
///
/// Compiled only when the build script sets `ig_fp8_gemm`
/// (`IG_FP8_GEMM=1`), which also links `libdeep_gemm_cabi.so` produced by
/// `scripts/dsv4/deepgemm-build.sh`. With the switch unset this module does
/// not exist and no `dg_` symbol or native dependency is emitted.
#[cfg(all(target_os = "linux", ig_fp8_gemm))]
pub mod deepgemm_abi {
    //! Mirror of `models/dsv4/b200x8/ig-kernels/cuda/deepgemm/deep_gemm_cabi.h`.
    //!
    //! One argument is deliberately NOT a mirror of that header: the weighted
    //! accumulate's `src_dtype` is the ds kernels' own code, bf16 = 0 / f32 = 1
    //! (`cuda/ig_fp8_act_quant.cu`), so `accum_rows_slots` maps its `src_bf16`
    //! flag through [`crate::accum_src_dtype`] instead of casting the bool onto
    //! the code.
    #![allow(non_camel_case_types)]

    use std::ffi::{c_char, c_int, c_void, CStr, CString};

    /// `DG_OK` from the C header.
    pub const DG_OK: c_int = 0;
    /// E4M3 operand/scales metadata (dtype tag).
    pub const DG_DTYPE_F8_E4M3: i32 = 0;
    /// Packed E2M1 operand (dtype tag).
    pub const DG_DTYPE_FP4: i32 = 1;
    /// Packed int32 UE8M0 scale tensor (dtype tag).
    pub const DG_DTYPE_INT32: i32 = 2;
    /// BF16 output (dtype tag).
    pub const DG_DTYPE_BF16: i32 = 3;
    /// F32 output (dtype tag).
    pub const DG_DTYPE_F32: i32 = 4;

    /// Mirrors `dg_tensor`. Sizes/strides are logical elements of `dtype`;
    /// packed FP4 and packed-SF tensors pass the physical strides DeepGEMM
    /// TMA descriptors require.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct dg_tensor {
        pub data: *mut c_void,
        pub sizes: [i64; 3],
        pub strides: [i64; 3],
        pub ndim: i32,
        pub dtype: i32,
    }

    extern "C" {
        fn dg_init(package_root: *const c_char) -> c_int;
        fn dg_last_error() -> *const c_char;
        fn dg_gemm_1d1d(
            a: *const dg_tensor,
            sfa: *const dg_tensor,
            b: *const dg_tensor,
            sfb: *const dg_tensor,
            d: *const dg_tensor,
            masked_m: *const dg_tensor,
            num_groups: i32,
            m: i32,
            n: i32,
            k: i32,
            expected_m: i32,
            gran_k_a: i32,
            gran_k_b: i32,
            masked: i32,
            stream: *mut c_void,
        ) -> c_int;
        fn dg_gemm_contiguous_1d1d(
            a: *const dg_tensor,
            sfa: *const dg_tensor,
            b: *const dg_tensor,
            sfb: *const dg_tensor,
            d: *const dg_tensor,
            m_indices: *const dg_tensor,
            num_groups: i32,
            m: i32,
            n: i32,
            k: i32,
            gran_k_a: i32,
            gran_k_b: i32,
            stream: *mut c_void,
        ) -> c_int;
        fn dg_mk_alignment() -> i32;
        fn dg_selftest(verbose: i32) -> c_int;
        // Stage-2 W2a (G2 gate): the masked BLOCK_M lever and its planner
        // probe. Declared in deep_gemm_expert_moe.h and implemented in
        // dg_expert_moe_planner.cpp (a separate TU, so the hash-pinned S1 W-D
        // sources stay byte-identical). Both live in libdeep_gemm_cabi.so.
        fn dg_set_mk_alignment(alignment: i32) -> c_int;
        fn dg_expert_moe_block_m(e: i32, t: i32, h: i32, k: i32) -> i32;
        fn dg_expert_moe_planner_error() -> *const c_char;
    }

    /// Last C ABI error message on this thread.
    pub fn last_error() -> String {
        unsafe {
            let ptr = dg_last_error();
            if ptr.is_null() {
                String::new()
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        }
    }

    /// `dg_mk_alignment`: the masked/contiguous m-grouped launcher M/K
    /// alignment (SM100 default 128). Callers must pad M to a multiple of this;
    /// a smaller M overruns the flattened 2D TMA store (upstream issue #15).
    pub fn mk_alignment() -> i32 {
        unsafe { dg_mk_alignment() }
    }

    /// `dg_set_mk_alignment`: Stage-2 W2a (G2 gate) lever that moves the masked
    /// launcher BLOCK_M. On the pinned DG the masked layout has a single
    /// candidate whose `block_m` is the runtime alignment, so this call (not
    /// `expected_m`) is what selects a 16/32/64-row tile. Safe before `init`
    /// (it only sets the host heuristic). Returns the C error text on refusal.
    pub fn set_mk_alignment(alignment: usize) -> Result<(), String> {
        let alignment = i32::try_from(alignment)
            .map_err(|_| format!("dg_set_mk_alignment: alignment {alignment} does not fit i32"))?;
        let rc = unsafe { dg_set_mk_alignment(alignment) };
        if rc == DG_OK {
            Ok(())
        } else {
            Err(format!("dg_set_mk_alignment rc={rc}: {}", planner_error()))
        }
    }

    /// `dg_expert_moe_block_m`: read-only planner probe (G2 gate). Returns the
    /// masked BLOCK_M the pinned DG heuristics would launch for the wired
    /// expert shape `(E, T, H, K)` at the current alignment: the merged
    /// gate|up GEMM (N = 2H) and the down GEMM (N = K) must agree. Host-only
    /// (no kernel compile/launch) but needs `init` for the SM count.
    pub fn expert_moe_block_m(e: usize, t: usize, h: usize, k: usize) -> Result<usize, String> {
        let conv = |v: usize, name: &str| {
            i32::try_from(v).map_err(|_| format!("dg_expert_moe_block_m: {name}={v} does not fit i32"))
        };
        let (e, t, h, k) = (conv(e, "e")?, conv(t, "t")?, conv(h, "h")?, conv(k, "k")?);
        let rc = unsafe { dg_expert_moe_block_m(e, t, h, k) };
        if rc > 0 {
            Ok(rc as usize)
        } else {
            Err(format!("dg_expert_moe_block_m rc={rc}: {}", planner_error()))
        }
    }

    /// Last error message of the W2a planner entry points on this thread.
    fn planner_error() -> String {
        unsafe {
            let ptr = dg_expert_moe_planner_error();
            if ptr.is_null() {
                String::new()
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        }
    }

    /// `dg_init`: install the DeepJIT runtime rooted at an installed DeepGEMM
    /// include layout. `DS_GEMM_CACHE` selects the JIT disk cache.
    pub fn init(package_root: &str) -> Result<(), String> {
        let root = CString::new(package_root).map_err(|e| e.to_string())?;
        let rc = unsafe { dg_init(root.as_ptr()) };
        if rc == DG_OK {
            Ok(())
        } else {
            Err(format!("dg_init rc={rc}: {}", last_error()))
        }
    }

    /// `dg_gemm_1d1d`: one dense or masked m-grouped block-scale GEMM.
    ///
    /// `expected_m` is the masked path's heuristic per-group row estimate, not
    /// the launch shape: DeepGEMM's `get_layout_info` ranks layouts by
    /// `num_blocks = ceil_div(expected_m, block_m) * ceil_div(expected_n, block_n)
    /// * expected_num_groups` (`csrc/jit_kernels/heuristics/sm100.hpp:263-272`,
    /// `config.hpp:29-30` on the pinned 057ca5964), while `m` and `masked_m`
    /// keep their allocation/launch meaning. The engine's default passes the
    /// masked tile capacity T; `IG_EXPERT_EXPECTED_M` (Stage-2 round-6,
    /// default off) overrides only this argument at the masked call sites.
    ///
    /// Nuance on the pinned DG: the masked path has a single layout candidate
    /// (`sm100.hpp:35-45`) and the JIT template never substitutes `expected_m`,
    /// so the value cannot change the selected config or the generated source
    /// there; it remains the documented heuristic input for a DG that adds
    /// candidates, and the switch is a falsification arm.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_1d1d(
        a: &dg_tensor,
        sfa: &dg_tensor,
        b: &dg_tensor,
        sfb: &dg_tensor,
        d: &dg_tensor,
        masked_m: Option<&dg_tensor>,
        num_groups: i32,
        m: i32,
        n: i32,
        k: i32,
        expected_m: i32,
        gran_k_a: i32,
        gran_k_b: i32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let masked = if masked_m.is_some() { 1 } else { 0 };
        let mptr = masked_m.map_or(std::ptr::null(), |t| t as *const dg_tensor);
        let rc = unsafe {
            dg_gemm_1d1d(
                a, sfa, b, sfb, d, mptr, num_groups, m, n, k, expected_m, gran_k_a, gran_k_b, masked, stream,
            )
        };
        if rc == DG_OK {
            Ok(())
        } else {
            Err(format!("dg_gemm_1d1d rc={rc}: {}", last_error()))
        }
    }

    /// `dg_gemm_contiguous_1d1d`: one m-grouped contiguous block-scale GEMM.
    /// `a` is [m,k], `b` is [groups,n,k], `d` is [m,n], and `m_indices` is
    /// [m] int32 (row -> group; -1 padding rows are skipped). M must be a
    /// multiple of `mk_alignment()`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_contiguous_1d1d(
        a: &dg_tensor,
        sfa: &dg_tensor,
        b: &dg_tensor,
        sfb: &dg_tensor,
        d: &dg_tensor,
        m_indices: &dg_tensor,
        num_groups: i32,
        m: i32,
        n: i32,
        k: i32,
        gran_k_a: i32,
        gran_k_b: i32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let rc = unsafe {
            dg_gemm_contiguous_1d1d(
                a, sfa, b, sfb, d, m_indices, num_groups, m, n, k, gran_k_a, gran_k_b, stream,
            )
        };
        if rc == DG_OK {
            Ok(())
        } else {
            Err(format!("dg_gemm_contiguous_1d1d rc={rc}: {}", last_error()))
        }
    }

    /// `dg_selftest`: device functional gate vs the fp32 dequant reference.
    pub fn selftest(verbose: bool) -> bool {
        unsafe { dg_selftest(verbose as i32) == DG_OK }
    }

    /// ROUTE-E0 lane switch. Default OFF: the expert-shape route is only ever
    /// entered when this is exactly "1". Every wrapper below refuses to do
    /// work otherwise, so the default paths are untouched.
    pub const EXPERT_ROUTE_SWITCH: &str = "DS_GEMM_EXPERT_ROUTE";

    /// True when the ROUTE-E0 expert-route lane is switched on.
    pub fn expert_route_enabled() -> bool {
        std::env::var(EXPERT_ROUTE_SWITCH).as_deref() == Ok("1")
    }

    extern "C" {
        fn dg_expert_plan_check(verbose: i32) -> c_int;
        fn dg_expert_gate(package_root: *const c_char, verbose: i32) -> c_int;
        fn dg_expert_slab_md5(which: i32, rows: i32, cols: i32, out: *mut c_char, cap: i32)
            -> c_int;
        fn dg_expert_event_rehearsal(iters: i32, out: *mut c_char, cap: i32) -> c_int;
    }

    /// `dg_expert_event_rehearsal`: prove the event ring can be created, recorded
    /// around stream work and read back, without making any performance claim.
    pub fn expert_event_rehearsal(iters: i32) -> Result<String, String> {
        if !expert_route_enabled() {
            return Err(format!("{EXPERT_ROUTE_SWITCH} unset or != 1"));
        }
        let mut buf = vec![0 as c_char; 512];
        let rc = unsafe { dg_expert_event_rehearsal(iters, buf.as_mut_ptr(), 512) };
        if rc != DG_OK {
            return Err(format!("dg_expert_event_rehearsal rc={rc}"));
        }
        let bytes: Vec<u8> = buf.iter().take_while(|c| **c != 0).map(|c| *c as u8).collect();
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// `dg_expert_slab_md5`: fingerprint of one arm weight slab, built from the
    /// shared fp32 source. `which` 0 = mmq ggml MXFP4 slab, 1 = DeepGEMM MXFP4
    /// container with its SF array, 2 = RFC 1321 known-answer test. Digests of two
    /// different formats are identity labels, not a comparison; they exist so a
    /// paired run can be tied to the exact inputs it consumed.
    pub fn expert_slab_md5(which: i32, rows: i32, cols: i32) -> Result<String, String> {
        if !expert_route_enabled() {
            return Err(format!("{EXPERT_ROUTE_SWITCH} unset or != 1"));
        }
        let mut buf = [0i8; 64];
        let rc = unsafe { dg_expert_slab_md5(which, rows, cols, buf.as_mut_ptr(), 64) };
        if rc != DG_OK {
            return Err(format!("dg_expert_slab_md5({which}) rc={rc}"));
        }
        let bytes: Vec<u8> = buf.iter().take_while(|c| **c != 0).map(|c| *c as u8).collect();
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// `dg_expert_plan_check`: host-only expert-shape plan, alignment and
    /// MXFP4/MXFP8 container self-check. Needs no device and no toolkit, so it
    /// runs in the CPU-only build leg. Refuses unless the lane is on.
    pub fn expert_plan_check(verbose: bool) -> Result<(), String> {
        if !expert_route_enabled() {
            return Err(format!("{EXPERT_ROUTE_SWITCH} unset or != 1"));
        }
        let rc = unsafe { dg_expert_plan_check(verbose as i32) };
        if rc == DG_OK {
            Ok(())
        } else {
            Err(format!("dg_expert_plan_check rc={rc}"))
        }
    }

    /// `dg_expert_gate`: expert-shape masked + contiguous DeepGEMM device
    /// gate. Refuses unless the lane is on. Calls `dg_init` internally.
    pub fn expert_gate(package_root: &str, verbose: bool) -> Result<(), String> {
        if !expert_route_enabled() {
            return Err(format!("{EXPERT_ROUTE_SWITCH} unset or != 1"));
        }
        let root = CString::new(package_root).map_err(|e| e.to_string())?;
        let rc = unsafe { dg_expert_gate(root.as_ptr(), verbose as i32) };
        if rc == DG_OK {
            Ok(())
        } else {
            Err(format!("dg_expert_gate rc={rc}: {}", last_error()))
        }
    }

    /// Stage-2 P2 (cell-4 items 2+5): the masked m-grouped expert MoE lane.
    /// Default OFF: every wrapper refuses to do work unless DS_EXPERT_DG is
    /// exactly "1" (the C side re-checks the switch too, so the two surfaces
    /// cannot drift).
    pub const EXPERT_DG_SWITCH: &str = "DS_EXPERT_DG";

    /// True when the P2 expert MoE lane is switched on.
    pub fn expert_dg_enabled() -> bool {
        std::env::var(EXPERT_DG_SWITCH).as_deref() == Ok("1")
    }

    /// True when this build links the P2 expert MoE C ABI entry points. The
    /// module only exists under the ig_fp8_gemm cfg, so this is always true
    /// here; the engine's DS_EXPERT_DG startup check calls it before arming
    /// the lane (the IG_DENSE_FP8 available() pattern).
    pub fn expert_moe_available() -> bool {
        true
    }

    extern "C" {
        fn dg_expert_moe_plan_check(verbose: i32) -> c_int;
        fn dg_expert_moe_gate(package_root: *const c_char, verbose: i32) -> c_int;
        fn dg_expert_fused_silu_mul_quant(
            input: *const c_void,
            tokens_per_expert: *const c_void,
            y_q: *mut c_void,
            y_s: *mut c_void,
            e: i32,
            t: i32,
            h: i32,
            act_op: i32,
            stream: *mut c_void,
        ) -> c_int;
        fn dg_expert_fused_silu_mul_quant_real(
            input: *const c_void,
            tokens_per_expert: *const c_void,
            y_q: *mut c_void,
            y_s: *mut c_void,
            e: i32,
            t: i32,
            h: i32,
            act_op: i32,
            stream: *mut c_void,
        ) -> c_int;
    }

    /// `dg_expert_moe_plan_check`: host-only P2 plan check (per-rank masked
    /// grouping, merged gate|up container identity, fused-kernel twin). Needs
    /// no device and no toolkit, so it runs in the CPU-only build leg.
    /// Refuses unless the lane is on (the ROUTE-E0 wrapper discipline).
    pub fn expert_moe_plan_check(verbose: bool) -> Result<(), String> {
        if !expert_dg_enabled() {
            return Err(format!("{EXPERT_DG_SWITCH} unset or != 1"));
        }
        let rc = unsafe { dg_expert_moe_plan_check(verbose as i32) };
        if rc == DG_OK {
            Ok(())
        } else {
            Err(format!("dg_expert_moe_plan_check rc={rc}"))
        }
    }

    /// `dg_expert_moe_gate`: the full per-rank chain (merged gate|up masked
    /// GEMM -> fused silu-mul-fp8-quant -> down masked GEMM) against the host
    /// fp32 dequant reference. Refuses unless DS_EXPERT_DG=1. Calls `dg_init`
    /// internally.
    pub fn expert_moe_gate(package_root: &str, verbose: bool) -> Result<(), String> {
        if !expert_dg_enabled() {
            return Err(format!("{EXPERT_DG_SWITCH} unset or != 1"));
        }
        let root = CString::new(package_root).map_err(|e| e.to_string())?;
        let rc = unsafe { dg_expert_moe_gate(root.as_ptr(), verbose as i32) };
        if rc == DG_OK {
            Ok(())
        } else {
            Err(format!("dg_expert_moe_gate rc={rc}: {}", last_error()))
        }
    }

    /// `dg_expert_fused_silu_mul_quant`: the item-5 fused kernel alone
    /// (bf16 [E,T,2H] -> fp8 [E,T,H] + packed UE8M0 [E,T,packed]). `act_op`
    /// matches the engine's ig_glu: 0 = plain silu, 3 = deepseek4 clamped
    /// silu. Refuses unless DS_EXPERT_DG=1.
    #[allow(clippy::too_many_arguments)]
    pub fn expert_fused_silu_mul_quant(
        input: &super::DeviceBuf,
        tokens_per_expert: &super::DeviceBuf,
        y_q: &mut super::DeviceBuf,
        y_s: &mut super::DeviceBuf,
        e: i32,
        t: i32,
        h: i32,
        act_op: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if !expert_dg_enabled() {
            return Err(format!("{EXPERT_DG_SWITCH} unset or != 1"));
        }
        let rc = unsafe {
            dg_expert_fused_silu_mul_quant(
                input.ptr(),
                tokens_per_expert.ptr(),
                y_q.ptr_mut(),
                y_s.ptr_mut(),
                e,
                t,
                h,
                act_op as i32,
                stream,
            )
        };
        if rc == DG_OK {
            Ok(())
        } else {
            Err(format!("dg_expert_fused_silu_mul_quant rc={rc}"))
        }
    }

    /// Stage-2 W2 (`IG_EXPERT_FUSE_PASS=1`): the single-pass real-row form of
    /// `expert_fused_silu_mul_quant`. Same operands and the same numeric
    /// contract (every valid row's y_q byte and every y_s word are identical);
    /// the activation is evaluated once and cached instead of twice, and the
    /// pass walks `masked_m` real rows instead of the padded T. Refuses unless
    /// DS_EXPERT_DG=1, exactly like the padded entry point.
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub fn expert_fused_silu_mul_quant_real(
        input: &super::DeviceBuf,
        tokens_per_expert: &super::DeviceBuf,
        y_q: &mut super::DeviceBuf,
        y_s: &mut super::DeviceBuf,
        e: i32,
        t: i32,
        h: i32,
        act_op: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if !expert_dg_enabled() {
            return Err(format!("{EXPERT_DG_SWITCH} unset or != 1"));
        }
        let rc = unsafe {
            dg_expert_fused_silu_mul_quant_real(
                input.ptr(),
                tokens_per_expert.ptr(),
                y_q.ptr_mut(),
                y_s.ptr_mut(),
                e,
                t,
                h,
                act_op as i32,
                stream,
            )
        };
        if rc == DG_OK {
            Ok(())
        } else {
            Err(format!("dg_expert_fused_silu_mul_quant_real rc={rc}"))
        }
    }

    /// The activation source tags are the ds kernels' own dtype code, so they
    /// live at the crate root (see [`crate::ACT_DTYPE_BF16`]), next to the
    /// always-compiled accumulate mapping and its host test; re-exported here so
    /// every existing `deepgemm_abi::ACT_DTYPE_*` path keeps working.
    pub use crate::{ACT_DTYPE_BF16, ACT_DTYPE_F32};

    extern "C" {
        fn ig_fp8_quant_masked(
            x: *const c_void, x_dtype: c_int, cols: c_int,
            ids_dst: *const c_int, bounds: *const c_int,
            num_groups: c_int, m: c_int,
            a: *mut u8, sfa: *mut u32, per_row: c_int,
            stream: *mut c_void) -> c_int;
        #[allow(clippy::too_many_arguments)]
        fn ig_fp8_quant_masked_chains(
            x: *const c_void, x_dtype: c_int, cols: c_int,
            bounds: *const c_int, bounds_chain_ints: c_int,
            ids_dst: *const c_int, ids_chain_ints: c_int,
            num_groups: c_int, m: c_int, n_chain: c_int,
            a: *mut u8, a_chain_bytes: usize,
            sfa: *mut u32, sfa_chain_bytes: usize,
            stream: *mut c_void) -> c_int;
        fn ig_fp8_scatter_rows(
            out: *mut f32, src: *const f32, ids_dst: *const c_int,
            bounds: *const c_int, scale: *const f32,
            num_groups: c_int, m: c_int, dim: c_int,
            stream: *mut c_void) -> c_int;
        fn ig_fp8_quant_contiguous(
            x: *const c_void, x_dtype: c_int, cols: c_int,
            ids_dst: *const c_int, bounds: *const c_int, abounds: *const c_int,
            num_groups: c_int, m_total: c_int, max_tiles: c_int,
            a: *mut u8, sfa: *mut u32, m_indices: *mut c_int,
            per_row: c_int, stream: *mut c_void) -> c_int;
        fn ig_fp8_scatter_rows_contig(
            out: *mut f32, src: *const f32, ids_dst: *const c_int,
            bounds: *const c_int, abounds: *const c_int, scale: *const f32,
            num_groups: c_int, max_count: c_int, dim: c_int,
            stream: *mut c_void) -> c_int;
        #[allow(clippy::too_many_arguments)]
        fn ig_fp8_dev_csr(
            sel: *const c_int, wt: *const f32, local_of_global: *const c_int,
            n_expert: c_int, rows: c_int, k: c_int, n_local: c_int,
            m_fixed: c_int, align: c_int,
            tab: *mut c_int, counts: *mut c_int, ids_pad: *mut c_int,
            wslot: *mut f32, stream: *mut c_void, fan: *mut c_int) -> c_int;
        #[allow(clippy::too_many_arguments)]
        fn ig_fp8_dev_csr_merged(
            sel: *const c_int, wt: *const f32, local_of_global: *const c_int,
            n_expert: c_int, rows: c_int, k_total: c_int, slot0: c_int,
            g_slots: c_int, n_local: c_int, rows_cap: c_int, t_cap: c_int,
            mtab: *mut c_int, src_row: *mut c_int, wslot: *mut f32,
            n_chain: c_int, stream: *mut c_void) -> c_int;
        fn ig_fp8_touch_override(
            counts: *mut c_int, n_rows: c_int, n_local: c_int, n_keep: c_int,
            stream: *mut c_void) -> c_int;
        #[allow(clippy::too_many_arguments)]
        fn ig_fp8_accum_rows_slots(
            out: *mut f32, src: *const c_void, src_dtype: c_int,
            src_row: *const c_int, scale: *const f32,
            rows: c_int, k: c_int, dim: c_int, stream: *mut c_void) -> c_int;
    }

    /// Device activation quantization into the DeepGEMM masked A layout.
    /// x is [src_rows, cols] BF16/F32. When ids_dst is Some rows are gathered
    /// through the W-C CSR (bounds[g]..bounds[g+1], ids_dst), otherwise row
    /// (g, i) reads g*m + i. Writes a[G*m*cols] E4M3 and
    /// sfa[G*align(m,4)*ceil(sf_k/4)] packed UE8M0.
    pub fn quant_masked(
        x: &super::DeviceBuf, x_dtype: i32, cols: u32,
        ids_dst: Option<&super::DeviceBuf>, bounds: &super::DeviceBuf,
        num_groups: u32, m: u32,
        a: &mut super::DeviceBuf, sfa: &mut super::DeviceBuf,
        per_row: bool,
    ) -> Result<(), String> {
        quant_masked_on(
            x, x_dtype, cols, ids_dst, bounds, num_groups, m, a, sfa, per_row,
            std::ptr::null_mut(),
        )
    }

    /// EP overlap lane: the same masked quantiser on an explicit stream.
    /// The stream is an opaque CUDA handle, never dereferenced in Rust.
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub fn quant_masked_on(
        x: &super::DeviceBuf, x_dtype: i32, cols: u32,
        ids_dst: Option<&super::DeviceBuf>, bounds: &super::DeviceBuf,
        num_groups: u32, m: u32,
        a: &mut super::DeviceBuf, sfa: &mut super::DeviceBuf,
        per_row: bool,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let ids = ids_dst.map_or(std::ptr::null(), |b| b.ptr() as *const c_int);
        let rc = unsafe {
            ig_fp8_quant_masked(
                x.ptr(), x_dtype, cols as c_int, ids,
                bounds.ptr() as *const c_int, num_groups as c_int, m as c_int,
                a.ptr_mut() as *mut u8, sfa.ptr_mut() as *mut u32,
                per_row as c_int,
                stream,
            )
        };
        if rc == 1 { Ok(()) } else { Err(format!("ig_fp8_quant_masked rc={rc}")) }
    }

    /// Stage-2 W2 (`IG_EXPERT_FUSE_PASS=1`): ONE launch quantises every masked
    /// chain of a layer into its own `[G, m, cols]` A slice of `a` (slice
    /// stride `a_chain_bytes`) and `[G, align(m,4), packed]` SF slice of `sfa`
    /// (stride `sfa_chain_bytes`). `bounds`/`ids_dst` are the per-chain gather
    /// tables at a host-strided chain distance, so chain `c` reads exactly the
    /// table of its own merged group and writes exactly the bytes a
    /// single-chain launch would have produced. Only the chain's real
    /// `masked_m` rows are touched: no padded row is read or written, while the
    /// packed SF word still lands in every row of each tile (the launcher reads
    /// the exponent at 128-row granularity). The tile-scale (per-row off) path
    /// is the only form the masked chain wires; `per_row` is passed through so a
    /// future caller cannot silently get the wrong granularity.
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub fn quant_masked_chains_on(
        x: &super::DeviceBuf, x_dtype: i32, cols: u32,
        bounds: &super::DeviceBuf, bounds_chain_ints: u32,
        ids_dst: &super::DeviceBuf, ids_chain_ints: u32,
        num_groups: u32, m: u32, n_chain: u32,
        a: &mut super::DeviceBuf, a_chain_bytes: usize,
        sfa: &mut super::DeviceBuf, sfa_chain_bytes: usize,
        per_row: bool,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if per_row {
            // The multi-chain kernel implements the historical 128x128 (row, K)
            // tile scale; the A-double-prime per-row form is wired only on the
            // contiguous lane, and the masked chain refuses per-row at the lane
            // entry long before this call.
            return Err(
                "ig_fp8_quant_masked_chains: per_row=1 is not wired for the masked chain (tile scale only)".into(),
            );
        }
        let rc = unsafe {
            ig_fp8_quant_masked_chains(
                x.ptr(), x_dtype, cols as c_int,
                bounds.ptr() as *const c_int, bounds_chain_ints as c_int,
                ids_dst.ptr() as *const c_int, ids_chain_ints as c_int,
                num_groups as c_int, m as c_int, n_chain as c_int,
                a.ptr_mut() as *mut u8, a_chain_bytes,
                sfa.ptr_mut() as *mut u32, sfa_chain_bytes,
                stream,
            )
        };
        if rc == 1 { Ok(()) } else { Err(format!("ig_fp8_quant_masked_chains rc={rc}")) }
    }

    /// Scatter grouped src[G*m*dim] valid rows into out[rows, dim].
    pub fn scatter_rows(
        out: &mut super::DeviceBuf, src: &super::DeviceBuf, ids_dst: &super::DeviceBuf,
        bounds: &super::DeviceBuf, scale: Option<&super::DeviceBuf>,
        num_groups: u32, m: u32, dim: u32,
    ) -> Result<(), String> {
        let sc = scale.map_or(std::ptr::null(), |b| b.ptr() as *const f32);
        let rc = unsafe {
            ig_fp8_scatter_rows(
                out.ptr_mut() as *mut f32, src.ptr() as *const f32,
                ids_dst.ptr() as *const c_int, bounds.ptr() as *const c_int, sc,
                num_groups as c_int, m as c_int, dim as c_int,
                std::ptr::null_mut(),
            )
        };
        if rc == 1 { Ok(()) } else { Err(format!("ig_fp8_scatter_rows rc={rc}")) }
    }

    /// per_row selects the A-double-prime activation scale granularity: one
    /// E8M0 exponent per row (true) instead of one per 128x128 (row, K) tile
    /// (false, the historical lane). The SF layout is unchanged in both cases.
    ///
    /// Device activation quantization into the DeepGEMM contiguous A layout.
    /// x is [src_rows, cols] BF16/F32. Rows are gathered through the W-C CSR
    /// (bounds[g]..bounds[g+1], ids_dst) and placed group by group at the
    /// aligned base abounds[g] = sum of align(count, mk_alignment); padding
    /// rows hold E4M3 0 and m_indices -1. Writes a[m_total*cols] E4M3 and
    /// sfa[m_total * ceil(ceil(cols/128)/4)] packed UE8M0, plus m_indices.
    /// stream is an opaque CUDA handle, never dereferenced in Rust.
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub fn quant_contiguous(
        x: &super::DeviceBuf, x_dtype: i32, cols: u32,
        ids_dst: &super::DeviceBuf, bounds: &super::DeviceBuf, abounds: &super::DeviceBuf,
        num_groups: u32, m_total: u32, max_tiles: u32,
        a: &mut super::DeviceBuf, sfa: &mut super::DeviceBuf, m_indices: &mut super::DeviceBuf,
        per_row: bool,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let rc = unsafe {
            ig_fp8_quant_contiguous(
                x.ptr(), x_dtype, cols as c_int,
                ids_dst.ptr() as *const c_int, bounds.ptr() as *const c_int,
                abounds.ptr() as *const c_int, num_groups as c_int, m_total as c_int,
                max_tiles as c_int,
                a.ptr_mut() as *mut u8, sfa.ptr_mut() as *mut u32,
                m_indices.ptr_mut() as *mut c_int,
                per_row as c_int,
                stream,
            )
        };
        if rc == 1 { Ok(()) } else { Err(format!("ig_fp8_quant_contiguous rc={rc}")) }
    }

    /// Alignment-B: device-side selection -> expert-of-row + contiguous CSR
    /// build for one layer's routed slots. The selection matrix is the
    /// [rows*k] global-expert id matrix, the router weights the matching
    /// [rows*k] array and the local table the [n_expert] global -> local map
    /// (-1 = remote). Writes, per slot, the DeepGEMM contiguous dispatch table
    /// (bounds | ids padded to rows | abounds | dense), the per-expert counts,
    /// the padded-source gather ids_pad and the per-slot router weights wslot.
    /// No host readback, no allocation.
    #[allow(clippy::too_many_arguments)]
    pub fn dev_csr(
        sel: &super::DeviceBuf, wt: &super::DeviceBuf, local_of_global: &super::DeviceBuf,
        n_expert: usize, rows: usize, k: usize, n_local: usize, m_fixed: usize, align: usize,
        tab: &mut super::DeviceBuf, counts: &mut super::DeviceBuf,
        ids_pad: &mut super::DeviceBuf, wslot: &mut super::DeviceBuf,
        fan: Option<&super::DeviceBuf>,
    ) -> Result<(), String> {
        // The kernel only adds into the accumulator, so the const view cast is
        // the intended non-owning write handle (no host readback).
        let fan_ptr = fan.map_or(std::ptr::null_mut(), |b| b.ptr() as *mut c_int);
        let rc = unsafe {
            ig_fp8_dev_csr(
                sel.ptr() as *const c_int, wt.ptr() as *const f32,
                local_of_global.ptr() as *const c_int,
                n_expert as c_int, rows as c_int, k as c_int, n_local as c_int,
                m_fixed as c_int, align as c_int,
                tab.ptr_mut() as *mut c_int, counts.ptr_mut() as *mut c_int,
                ids_pad.ptr_mut() as *mut c_int, wslot.ptr_mut() as *mut f32,
                std::ptr::null_mut(),
                fan_ptr,
            )
        };
        if rc == 1 { Ok(()) } else { Err("ig_fp8_dev_csr rc".to_string()) }
    }

    /// Scatter contiguous src[m_total, dim] valid rows into out[rows, dim].
    /// src row (g, i) lives at abounds[g] + i.
    /// stream is an opaque CUDA handle, never dereferenced in Rust.
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub fn scatter_rows_contig(
        out: &mut super::DeviceBuf, src: &super::DeviceBuf, ids_dst: &super::DeviceBuf,
        bounds: &super::DeviceBuf, abounds: &super::DeviceBuf, scale: Option<&super::DeviceBuf>,
        num_groups: u32, max_count: u32, dim: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let sc = scale.map_or(std::ptr::null(), |b| b.ptr() as *const f32);
        let rc = unsafe {
            ig_fp8_scatter_rows_contig(
                out.ptr_mut() as *mut f32, src.ptr() as *const f32,
                ids_dst.ptr() as *const c_int, bounds.ptr() as *const c_int,
                abounds.ptr() as *const c_int, sc,
                num_groups as c_int, max_count as c_int, dim as c_int,
                stream,
            )
        };
        if rc == 1 { Ok(()) } else { Err(format!("ig_fp8_scatter_rows_contig rc={rc}")) }
    }

    /// Stage-2 S1/S1b: one merged masked dispatch table per slot GROUP.
    ///
    /// Builds `n_chain` tables in one launch (grid = chain, one thread per
    /// block, deterministic): chain `c` covers the global slots
    /// `slot0 + c*g_slots .. +g_slots` and writes its own region of `mtab`
    /// (`DgMergeTables::region_ints` ints per region: bounds | ids | slot_off |
    /// slot_counts | counts) plus that slot window of the shared, global-slot
    /// indexed `src_row` / `wslot`. `g_slots * rows <= t_cap` is the admission
    /// test; a wider group is refused here and by the C entry.
    ///
    /// Nothing is read back and nothing is allocated: the caller sizes every
    /// buffer from host-static shapes (`k`, `rows_cap`, `n_local`), so the whole
    /// per-layer table build is one capturable launch.
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub fn dev_csr_merged(
        sel: &super::DeviceBuf, wt: &super::DeviceBuf, local_of_global: &super::DeviceBuf,
        n_expert: usize, rows: usize, k_total: usize, slot0: usize, g_slots: usize,
        n_local: usize, rows_cap: usize, t: usize,
        mtab: &mut super::DeviceBuf, src_row: &mut super::DeviceBuf,
        wslot: &mut super::DeviceBuf, n_chain: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let rc = unsafe {
            ig_fp8_dev_csr_merged(
                sel.ptr() as *const c_int, wt.ptr() as *const f32,
                local_of_global.ptr() as *const c_int,
                n_expert as c_int, rows as c_int, k_total as c_int,
                slot0 as c_int, g_slots as c_int, n_local as c_int,
                rows_cap as c_int, t as c_int,
                mtab.ptr_mut() as *mut c_int, src_row.ptr_mut() as *mut c_int,
                wslot.ptr_mut() as *mut f32,
                n_chain as c_int,
                stream,
            )
        };
        if rc == 1 { Ok(()) } else { Err("ig_fp8_dev_csr_merged rc".to_string()) }
    }

    /// Stage-2 round-6 step 0 (measurement only, default off): rewrite `n_rows`
    /// consecutive per-group CSR `masked_m` rows in place so that each row keeps
    /// its first `n_keep` NON-EMPTY groups at 1 and zeroes every other group.
    ///
    /// This is the controlled variable of the C-1 go/no-go: the DG masked chain
    /// passes all `n_local` groups to DeepGEMM with empty groups carried as
    /// `masked_m = 0`, and only the engine's `IG_DG_TOUCH_OVERRIDE` switch calls
    /// this. The dispatch table (`bounds` / `ids` / `src_row`) is not touched,
    /// so the recv gather still writes exactly the routed rows and a layer with
    /// fewer than `n_keep` non-empty groups simply keeps fewer; `n_keep` is
    /// clamped to `n_local` and the row can never be walked past. Unset switch =
    /// no call = the CSR bytes stay exactly as the CSR build wrote them.
    pub fn touch_override_counts(
        counts: &mut super::DeviceBuf, n_rows: usize, n_local: usize, n_keep: u32,
    ) -> Result<(), String> {
        let keep = n_keep.min(n_local as u32) as c_int;
        let rc = unsafe {
            ig_fp8_touch_override(
                counts.ptr_mut() as *mut c_int,
                n_rows as c_int,
                n_local as c_int,
                keep,
                std::ptr::null_mut(),
            )
        };
        if rc == 1 {
            Ok(())
        } else {
            Err(format!(
                "ig_fp8_touch_override rc={rc} rows={n_rows} n_local={n_local} keep={keep}"
            ))
        }
    }

    /// Stage-2 S1 variant A: the slot-ordered weighted accumulate.
    ///
    /// out[rows, dim] f32 (the layer accumulator, already zeroed) receives, for
    /// every destination row `r`, the slots' weighted down rows in slot order
    /// 0..k-1: `acc = fadd(acc, fmul(src(src_row[s*rows+r]), scale[s*rows+r]))`,
    /// with a non-local pair (src_row < 0) contributing the zero the per-slot
    /// partial carried. `src_bf16` reads the down GEMM's bf16 emit, otherwise
    /// f32; the flag is mapped onto the kernel's code by
    /// [`crate::accum_src_dtype`] (`true -> 0` = bf16, `false -> 1` = f32,
    /// which are the codes `cuda/ig_fp8_act_quant.cu` reads), never cast onto
    /// it: `true as c_int` is 1, and the kernel reads 1 as f32. See the kernel
    /// comment in ig_fp8_act_quant.cu for why this is the same f32 accumulation
    /// sequence as the per-slot scatter + add_assign arm.
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub fn accum_rows_slots(
        out: &mut super::DeviceBuf, src: &super::DeviceBuf, src_bf16: bool,
        src_row: &super::DeviceBuf, scale: &super::DeviceBuf,
        rows: u32, k: u32, dim: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let rc = unsafe {
            ig_fp8_accum_rows_slots(
                out.ptr_mut() as *mut f32, src.ptr(), crate::accum_src_dtype(src_bf16),
                src_row.ptr() as *const c_int, scale.ptr() as *const f32,
                rows as c_int, k as c_int, dim as c_int,
                stream,
            )
        };
        if rc == 1 { Ok(()) } else { Err(format!("ig_fp8_accum_rows_slots rc={rc}")) }
    }
}

/// BF16 activation source tag: the `x_dtype` of `quant_masked*` and the
/// `src_dtype` of `accum_rows_slots`.
///
/// One tag pair covers both kernel families because they share one load rule:
/// `cuda/ig_fp8_act_quant.cu` reads code 0 as bf16 at every activation load it
/// does (`fp8_load` and `fp8_accum_rows_slots_kernel`) and any other code as
/// f32. The tags live outside the `ig_fp8_gemm` gate so the accumulate mapping
/// and its host test exist in every build; `deepgemm_abi` re-exports them, so
/// `dg::ACT_DTYPE_BF16` / `dg::ACT_DTYPE_F32` keep their path.
pub const ACT_DTYPE_BF16: i32 = 0;

/// F32 activation source tag; see [`ACT_DTYPE_BF16`].
pub const ACT_DTYPE_F32: i32 = 1;

/// Maps the wrapper's `src_bf16` flag onto the kernel's `src_dtype` code.
///
/// The flag is a Rust bool, the kernel argument is a dtype code, and they are
/// not the same value: `true as i32` is 1, which the kernel reads as f32.
/// Passing that cast (the pre-fix `src_bf16 as c_int` at the
/// `ig_fp8_accum_rows_slots` call) made every genuinely bf16 source -- the
/// trtllm FP4 chain's `d_c2` and the DG merged chain's bf16 down GEMM -- be
/// read as packed f32 pairs: channel `c` took channel `2c+1`, ran past
/// `dim/2` into the next row, and stayed finite everywhere, so the self-checks
/// passed while the expert output was wrong. The mapping therefore lives in one
/// place, and `tests/accum_src_dtype_source.rs` pins it together with the
/// kernel selector it must agree with.
pub fn accum_src_dtype(src_bf16: bool) -> i32 {
    if src_bf16 {
        ACT_DTYPE_BF16
    } else {
        ACT_DTYPE_F32
    }
}

/// Host pin for the flag-to-code mapping: no device, no CUDA build, so it runs
/// in the declarations-only (`IG_NO_CUDA`) lane too.
#[cfg(test)]
mod accum_src_dtype_tests {
    use super::{accum_src_dtype, ACT_DTYPE_BF16, ACT_DTYPE_F32};

    /// The kernel selects with `src_dtype == 0 ? bf16 : f32`, so the flag must
    /// map onto the code, not be cast onto it.
    #[test]
    fn src_bf16_maps_to_the_kernel_dtype_codes() {
        assert_eq!(ACT_DTYPE_BF16, 0, "the kernel reads code 0 as bf16");
        assert_eq!(ACT_DTYPE_F32, 1, "f32 is the non-zero code");
        assert_eq!(
            accum_src_dtype(true),
            ACT_DTYPE_BF16,
            "src_bf16=true must reach the kernel's bf16 branch (code 0)"
        );
        assert_eq!(
            accum_src_dtype(false),
            ACT_DTYPE_F32,
            "src_bf16=false must reach the kernel's f32 branch (code 1)"
        );
        // The pre-fix cast, i.e. exactly the inversion this mapping prevents.
        assert_ne!(
            accum_src_dtype(true),
            true as i32,
            "casting the bool would put 1 (f32) where the bf16 code belongs"
        );
    }
}

/// N0/N1: the frozen `fp8_ds_mla` 584 B/token row contract, its CPU host
/// reference and the default-off switch. Pure Rust (no FFI), so it is
/// available in declarations-only (`IG_NO_CUDA`) builds where the byte-vector
/// gate runs.
pub mod mla584;

/// Decode lever B, site lm_head: the load-time lossless q8_0 -> (qs plane |
/// scale plane) repack, its byte-multiset/per-block-bijection audit and the CPU
/// twin of both GEMM bodies. Pure Rust (no FFI), so the exact-equality gate runs
/// in declarations-only (`IG_NO_CUDA`) builds; the device kernel that consumes
/// the planes lives in `cuda/q8_preq8_repack.cuh` and is gated by
/// `IG_HEAD_PREQ8_REPACK` (default off) at the one head call site.
pub mod q8_repack;

#[cfg(target_os = "linux")]
mod real {
    use std::ffi::{c_char, c_int, c_void, CString};

    pub type Result<T = ()> = std::result::Result<T, Error>;

    /// Linux `pid_t` (int); corresponds to `pid_t` in ig_kernels.cu (the C host section).
    pub type pid_t = i32;

    #[derive(Debug)]
    pub struct Error(pub &'static str);

    impl std::fmt::Display for Error {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "cuda kernel op failed: {}", self.0)
        }
    }

    impl std::error::Error for Error {}

    /// Round-5 E2E gate 0 (measurement only, default off, env
    /// `IG_E2E_ADDWORK`): repeat every `pack_bf16` / `unpack_bf16` launch N
    /// extra times during ONE recorded decode graph, so the step's response to
    /// a known amount of added device work can be measured without a profiler.
    ///
    /// WHY IT IS PURE ADDED WORK. `pack_bf16_kernel` and
    /// `unpack_bf16_kernel` (`cuda/ig_kernels.cu:10151-10159`) are
    /// per-element maps -- `out[i] = f(in[i])` for `i < n`, 256 threads, no
    /// row/tile state, no atomics, no writes other than `out`. Reissuing the
    /// SAME launch (same pointers, same offsets, same `n`) immediately after
    /// the original recomputes the same bytes; every later consumer therefore
    /// reads exactly the bytes the original launch produced. The duplicate has
    /// no other effect and adds no synchronisation.
    ///
    /// ARMING. The engine parses the switch before the capture and calls
    /// [`arm`]; [`disarm`] returns the launch counts and turns the repeat off.
    /// The wrappers read one relaxed atomic per call: with the switch off the
    /// launch body executes exactly once, byte for byte the shipped path.
    pub mod addwork {
        use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

        /// Extra launches per original family launch: 0 = off, N = N extra
        /// (so `1` is 2x and `3` is 4x the family's launch count).
        static EXTRA: AtomicU32 = AtomicU32::new(0);
        static PACK_BASE: AtomicU64 = AtomicU64::new(0);
        static PACK_EXTRA: AtomicU64 = AtomicU64::new(0);
        static UNPACK_BASE: AtomicU64 = AtomicU64::new(0);
        static UNPACK_EXTRA: AtomicU64 = AtomicU64::new(0);

        /// Launch counts of one armed capture. `*_base` counts the shipped
        /// family launches; `*_extra` counts the duplicate launches issued for
        /// them. Both are per captured graph, i.e. per decode step.
        #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
        pub struct Report {
            pub extra: u32,
            pub pack_base: u64,
            pub pack_extra: u64,
            pub unpack_base: u64,
            pub unpack_extra: u64,
        }

        impl Report {
            pub fn base_total(&self) -> u64 {
                self.pack_base + self.unpack_base
            }
            pub fn extra_total(&self) -> u64 {
                self.pack_extra + self.unpack_extra
            }
        }

        /// Pure value contract of `IG_E2E_ADDWORK`: unset / empty / 0 /
        /// false = off; 1..=8 = that many extra launches per family launch.
        /// Anything else is refused by name, never clamped and never read as
        /// "off".
        pub fn parse(value: Option<&str>) -> std::result::Result<u32, String> {
            let token = value.map(str::trim).unwrap_or("");
            if token.is_empty() || token == "0" || token.eq_ignore_ascii_case("false") {
                return Ok(0);
            }
            let n: u32 = token.parse().map_err(|_| {
                format!(
                    "IG_E2E_ADDWORK_REFUSED: IG_E2E_ADDWORK={token:?} is not in \
                     {{unset,\"\",0,false,1,2,...,8}}; refusing instead of guessing, because \
                     the repeat count is the known amount of added work this lease measures"
                )
            })?;
            if !(1..=8).contains(&n) {
                return Err(format!(
                    "IG_E2E_ADDWORK_REFUSED: IG_E2E_ADDWORK={n} is outside 1..=8; refusing \
                     instead of guessing, because the repeat count is the known amount of added \
                     work this lease measures"
                ));
            }
            Ok(n)
        }

        /// Arm the repeat for one capture and reset this capture's counters.
        pub fn arm(extra: u32) {
            PACK_BASE.store(0, Ordering::Relaxed);
            PACK_EXTRA.store(0, Ordering::Relaxed);
            UNPACK_BASE.store(0, Ordering::Relaxed);
            UNPACK_EXTRA.store(0, Ordering::Relaxed);
            EXTRA.store(extra, Ordering::Relaxed);
        }

        /// Disarm the repeat, return this capture's counts and clear them.
        /// Idempotent: a second call returns `Report::default()`.
        pub fn disarm() -> Report {
            let extra = EXTRA.swap(0, Ordering::Relaxed);
            let r = Report {
                extra,
                pack_base: PACK_BASE.load(Ordering::Relaxed),
                pack_extra: PACK_EXTRA.load(Ordering::Relaxed),
                unpack_base: UNPACK_BASE.load(Ordering::Relaxed),
                unpack_extra: UNPACK_EXTRA.load(Ordering::Relaxed),
            };
            PACK_BASE.store(0, Ordering::Relaxed);
            PACK_EXTRA.store(0, Ordering::Relaxed);
            UNPACK_BASE.store(0, Ordering::Relaxed);
            UNPACK_EXTRA.store(0, Ordering::Relaxed);
            r
        }

        /// Current repeat count (0 when off). One relaxed load in the hot path.
        #[inline]
        pub fn extra() -> u32 {
            EXTRA.load(Ordering::Relaxed)
        }

        #[inline]
        pub fn note_pack(extra: u32) {
            if extra != 0 {
                PACK_BASE.fetch_add(1, Ordering::Relaxed);
                PACK_EXTRA.fetch_add(extra as u64, Ordering::Relaxed);
            }
        }

        #[inline]
        pub fn note_unpack(extra: u32) {
            if extra != 0 {
                UNPACK_BASE.fetch_add(1, Ordering::Relaxed);
                UNPACK_EXTRA.fetch_add(extra as u64, Ordering::Relaxed);
            }
        }

        #[cfg(test)]
        mod tests {
            use super::*;

            #[test]
            fn addwork_contract() {
                assert_eq!(parse(None), Ok(0));
                assert_eq!(parse(Some("")), Ok(0));
                assert_eq!(parse(Some("0")), Ok(0));
                assert_eq!(parse(Some("false")), Ok(0));
                assert_eq!(parse(Some("1")), Ok(1));
                assert_eq!(parse(Some("3")), Ok(3));
                assert!(parse(Some("9")).is_err());
                assert!(parse(Some("true")).is_err());
                assert_eq!(extra(), 0);
                arm(3);
                assert_eq!(extra(), 3);
                note_pack(3);
                note_unpack(3);
                let r = disarm();
                assert_eq!(r.extra, 3);
                assert_eq!(r.pack_base, 1);
                assert_eq!(r.pack_extra, 3);
                assert_eq!(r.unpack_base, 1);
                assert_eq!(r.unpack_extra, 3);
                assert_eq!(r.base_total(), 2);
                assert_eq!(r.extra_total(), 6);
                assert_eq!(extra(), 0);
                assert_eq!(disarm(), Report::default());
            }
        }
    }

    /// A2.10 5-2: capture-region guard for the EP8 whole-step CUDA graph.
    ///
    /// `CAPTURING` deliberately lets the O2 per-layer span domain queue host
    /// sync primitives as graph nodes. The EP whole-step region has the
    /// opposite contract: a host sync, a D2H/H2D copy, a
    /// DeepEP receive poll, a host-barrier file write or a per-layer env read
    /// inside the recorded closure is graph-hostile, because the host operand
    /// or decision is not replayed. While this guard is armed those primitives
    /// are counted per category and refused with a hard `Err`, so the first hit
    /// aborts the capture and names the offending category instead of silently
    /// freezing a capture-time value. `forward_dsv4_ep_graph` arms it around the
    /// capture closure and fails loud on any hit; the ig-engine counter
    /// `EP_GRAPH_ILLEGAL_CALLS` is the region-level record.
    ///
    /// Default path: the guard is never armed, so every check below is a single
    /// thread-local bool read and the eager path stays bit-identical.
    pub mod ep_capture_guard {
        use std::cell::Cell;

        /// Category indices; stable for the histogram and the stderr summary.
        pub const CAT_SYNC: usize = 0;
        pub const CAT_D2H: usize = 1;
        pub const CAT_H2D: usize = 2;
        pub const CAT_POLL: usize = 3;
        pub const CAT_FILE_IO: usize = 4;
        pub const CAT_ENV: usize = 5;
        pub const CAT_ALLOC: usize = 6;
        pub const N_CATS: usize = 7;
        pub const NAMES: [&str; N_CATS] = ["sync", "d2h", "h2d", "poll", "file-io", "env", "alloc"];

        /// Static per-category refusal messages (`Error` is `&'static str`).
        const ERRS: [&str; N_CATS] = [
            "ep graph capture: cudaStream/Device synchronize inside the recorded region",
            "ep graph capture: Device->Host copy inside the recorded region",
            "ep graph capture: Host->Device copy inside the recorded region",
            "ep graph capture: DeepEP receive poll inside the recorded region (needs fixed recv)",
            "ep graph capture: host file IO (barrier/dump) inside the recorded region",
            "ep graph capture: std::env read inside the recorded region",
            "ep graph capture: device allocation inside the recorded region",
        ];

        thread_local! {
            static ARMED: Cell<bool> = const { Cell::new(false) };
            static HITS: Cell<[u64; N_CATS]> = const { Cell::new([0; N_CATS]) };
            static SEEN: Cell<[bool; N_CATS]> = const { Cell::new([false; N_CATS]) };
        }

        pub fn arm() {
            ARMED.with(|a| a.set(true));
        }
        pub fn disarm() {
            ARMED.with(|a| a.set(false));
        }
        pub fn armed() -> bool {
            ARMED.with(|a| a.get())
        }

        /// Take (and clear) this thread's per-category hit histogram.
        pub fn take() -> [u64; N_CATS] {
            SEEN.with(|s| s.set([false; N_CATS]));
            HITS.with(|h| h.replace([0; N_CATS]))
        }

        /// Record one hit, printing the first occurrence of each category.
        /// Returns true only when the guard is armed.
        pub fn note(cat: usize, what: &str) -> bool {
            if !armed() {
                return false;
            }
            let first = SEEN.with(|s| {
                let mut v = s.get();
                let f = !v[cat];
                v[cat] = true;
                s.set(v);
                f
            });
            if first {
                eprintln!("ds: ep capture guard: illegal {} ({what})", NAMES[cat]);
            }
            HITS.with(|h| {
                let mut v = h.get();
                v[cat] += 1;
                h.set(v);
            });
            true
        }

        /// A10: same contract as refuse() but takes the caller location and
        /// formats it only when the guard is armed, so the hot path pays one
        /// thread-local check and no allocation. The first hit line then names
        /// the exact call site (file:line) instead of the API name alone.
        pub fn refuse_at(cat: usize, file: &'static str, line: u32) -> super::Result<()> {
            if armed() {
                note(cat, &format!("{file}:{line}"));
                return Err(super::Error(ERRS[cat]));
            }
            Ok(())
        }

        /// Record and refuse a hard host operation. A no-op when the guard is
        /// not armed, so the eager and O2-span paths are untouched.
        pub fn refuse(cat: usize, what: &str) -> super::Result<()> {
            if note(cat, what) {
                Err(super::Error(ERRS[cat]))
            } else {
                Ok(())
            }
        }

        /// A2.10 5-3 P0-4: capture-time env snapshots. A frozen key returns its
        /// frozen value from `env`/`env_os` without counting a graph-hostile
        /// read, so the recorded region never touches the live environment. The
        /// default path (no snapshot) reads live and counts as before, keeping
        /// the eager and eager-fallback paths bit-identical.
        static SNAPSHOTS: std::sync::Mutex<Vec<(&'static str, Option<std::ffi::OsString>)>> =
            std::sync::Mutex::new(Vec::new());

        /// Freeze the current value of `key` for the capture window. Idempotent
        /// per key (the last call wins).
        pub fn snapshot(key: &'static str) {
            snapshot_value(key, std::env::var_os(key));
        }

        /// Freeze the *effective* value of `key`, substituting `default` when
        /// the variable is absent. A changed factory default must land in the
        /// graph key as the value the recorded region actually uses, not as a
        /// raw absence that used to mean the historical default (K1b:
        /// IG_MOE_GEOM_MT absent now selects mode 2, not the reference path).
        pub fn snapshot_with_default(key: &'static str, default: &str) {
            let v = std::env::var_os(key)
                .or_else(|| Some(std::ffi::OsString::from(default)));
            snapshot_value(key, v);
        }

        fn snapshot_value(key: &'static str, v: Option<std::ffi::OsString>) {
            if let Ok(mut g) = SNAPSHOTS.lock() {
                match g.iter_mut().find(|(k, _)| *k == key) {
                    Some(e) => e.1 = v,
                    None => g.push((key, v)),
                }
            }
        }

        /// `Some(frozen)` when `key` has been snapshotted (frozen may be None
        /// for an absent variable); `None` when it has not.
        fn snap_lookup(key: &str) -> Option<Option<std::ffi::OsString>> {
            let g = SNAPSHOTS.lock().ok()?;
            g.iter().find(|(k, _)| *k == key).map(|(_, v)| v.clone())
        }

        /// Guarded `std::env::var_os`: returns the snapshot without counting
        /// when frozen; otherwise records the read and returns the live value.
        pub fn env_os(key: &str) -> Option<std::ffi::OsString> {
            if let Some(v) = snap_lookup(key) {
                return v;
            }
            note(CAT_ENV, key);
            std::env::var_os(key)
        }

        /// Guarded `std::env::var`; same snapshot contract as `env_os`.
        pub fn env(key: &str) -> Option<String> {
            if let Some(v) = snap_lookup(key) {
                return v.and_then(|o| o.into_string().ok());
            }
            note(CAT_ENV, key);
            std::env::var(key).ok()
        }
    }

    #[cfg(test)]
    mod ep_capture_guard_tests {
        use super::ep_capture_guard as g;

        #[test]
        fn refuse_is_inert_until_armed() {
            assert!(!g::armed());
            assert!(g::refuse(g::CAT_H2D, "selftest").is_ok());
            assert_eq!(g::take(), [0u64; g::N_CATS]);
            g::arm();
            assert!(g::armed());
            assert!(g::refuse(g::CAT_H2D, "selftest").is_err());
            assert!(g::refuse(g::CAT_D2H, "selftest").is_err());
            assert!(g::refuse(g::CAT_SYNC, "selftest").is_err());
            assert!(g::refuse(g::CAT_POLL, "selftest").is_err());
            assert!(g::refuse(g::CAT_FILE_IO, "selftest").is_err());
            let h = g::take();
            assert_eq!(h[g::CAT_H2D], 1);
            assert_eq!(h[g::CAT_D2H], 1);
            assert_eq!(h[g::CAT_SYNC], 1);
            assert_eq!(h[g::CAT_POLL], 1);
            assert_eq!(h[g::CAT_FILE_IO], 1);
            assert_eq!(h[g::CAT_ENV], 0);
            assert_eq!(g::take(), [0u64; g::N_CATS]);
            g::disarm();
            assert!(!g::armed());
            assert!(g::refuse(g::CAT_SYNC, "selftest").is_ok());
        }

        #[test]
        fn env_records_without_refusing() {
            g::arm();
            assert!(g::env_os("IG_EP_GUARD_SELFTEST_ABSENT").is_none());
            assert!(g::env("IG_EP_GUARD_SELFTEST_ABSENT").is_none());
            let h = g::take();
            assert_eq!(h[g::CAT_ENV], 2);
            g::disarm();
        }

        #[test]
        fn snapshotted_env_is_frozen_and_not_counted() {
            // A frozen (here absent) key returns the snapshot without touching
            // the live environment and without counting a hostile read.
            g::snapshot("IG_EP_GUARD_SNAP_SELFTEST_ABSENT");
            g::arm();
            assert!(g::env_os("IG_EP_GUARD_SNAP_SELFTEST_ABSENT").is_none());
            assert!(g::env("IG_EP_GUARD_SNAP_SELFTEST_ABSENT").is_none());
            let h = g::take();
            assert_eq!(h[g::CAT_ENV], 0, "snapshotted key must not be counted");
            g::disarm();
        }

        #[test]
        fn snapshot_with_default_freezes_the_effective_value() {
            // K1b: an absent variable must freeze as the factory default, so
            // the graph key records the mode the recorded region really runs.
            g::snapshot_with_default("IG_EP_GUARD_SNAP_SELFTEST_DEFAULT", "2");
            g::arm();
            assert_eq!(
                g::env("IG_EP_GUARD_SNAP_SELFTEST_DEFAULT").as_deref(),
                Some("2")
            );
            assert_eq!(
                g::env_os("IG_EP_GUARD_SNAP_SELFTEST_DEFAULT"),
                Some(std::ffi::OsString::from("2"))
            );
            let h = g::take();
            assert_eq!(h[g::CAT_ENV], 0, "a frozen default must not count as a live read");
            g::disarm();
        }

        #[test]
        fn unsnapshotted_env_still_counts() {
            g::arm();
            assert!(g::env_os("IG_EP_GUARD_SNAP_SELFTEST_UNSNAPPED").is_none());
            let h = g::take();
            assert_eq!(h[g::CAT_ENV], 1);
            g::disarm();
        }

        #[test]
        fn alloc_category_refuses_when_armed() {
            g::arm();
            assert!(g::refuse(g::CAT_ALLOC, "selftest").is_err());
            let h = g::take();
            assert_eq!(h[g::CAT_ALLOC], 1);
            g::disarm();
        }
    }

    /// Matches `ig_expert_ptrs` in ig_kernels.cu: explicit device
    /// pointers for one (token, slot); NULL means "not routed".
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct ExpertPtrs {
        pub gate: *const c_void,
        pub up: *const c_void,
        pub down: *const c_void,
        /// Per-expert f32 bias vectors, null when the architecture has
        /// none. gpt-oss is the only shipped model that carries them; every
        /// other MoE here leaves these null and the kernels skip the add.
        /// gate/up are mid_dim long, down is out_dim long.
        pub gate_b: *const c_void,
        pub up_b: *const c_void,
        pub down_b: *const c_void,
    }

    unsafe impl Send for ExpertPtrs {}

    impl ExpertPtrs {
        pub const NULL: ExpertPtrs = ExpertPtrs {
            gate: std::ptr::null(),
            up: std::ptr::null(),
            down: std::ptr::null(),
            gate_b: std::ptr::null(),
            up_b: std::ptr::null(),
            down_b: std::ptr::null(),
        };
    }

    /// K2-3: mirror of `DsFmhaParams` (cuda/fmha-kernels/fmha_glue.cpp).
    /// Field order must stay identical to the C struct. Layout contract:
    /// q [sum_seq_q, heads_q, head_dim_qk] packed, o same with head_dim_v;
    /// kv_pool blocks are [heads_kv, tokens_per_page, dim]; page_idx is
    /// [batch, 2, max_pages_per_seq] with the 2 = K half / V half; the
    /// sliding-window pool and sparse_topk_lens are only read for
    /// sparse_type = 2 (dynamic token sparse, tokens_per_page = 1,
    /// attention_window = 128).
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct DsFmhaParams {
        pub q: *const c_void,
        pub kv_pool: *const c_void,
        pub sliding_kv_pool: *const c_void,
        pub page_idx: *const i32,
        pub seq_lens_kv: *const i32,
        pub cum_seq_lens_q: *const i32,
        pub cum_seq_lens_kv: *const i32,
        pub sparse_topk_lens: *const i32,
        pub o: *mut c_void,
        pub softmax_stats: *mut c_void,
        /// float [heads_q] per-head sink logits, post-scale domain (same
        /// semantics as the legacy sinks[h]: the kernel adds
        /// exp(sink - scaled_max) to the softmax denominator). Null = off.
        pub attention_sinks: *const c_void,
        pub mc_scratch: *mut c_void,
        pub mc_counter: *mut c_void,
        pub batch: i32,
        pub heads_q: i32,
        pub heads_kv: i32,
        pub head_dim_qk: i32,
        pub head_dim_v: i32,
        pub max_seq_q: i32,
        pub max_seq_kv: i32,
        pub sum_seq_q: i32,
        pub sum_seq_kv: i32,
        pub max_pages_per_seq: i32,
        pub tokens_per_page: i32,
        pub num_pages_in_pool: i32,
        pub mp_count: i32,
        pub kernel_type: i32,
        pub mask_type: i32,
        pub tile_scheduler: i32,
        pub multi_ctas_kv: i32,
        pub sparse_type: i32,
        pub sparse_topk: i32,
        /// 1 = page_idx uses the shared single-table layout `[batch, max_pages_per_seq]`
        /// (one index shared by K/V -- MLA latent K==V; the FlashInfer/vLLM layout, the form
        /// the DSV4 sparse-MLA cubin consumes in production); 0 (default) = TRT-LLM
        /// two-half layout `[batch, 2, max_pages_per_seq]` (the form verified by the dense
        /// branch F1).
        pub uses_shared_paged_kv_idx: i32,
        pub attention_window: i32,
        pub chunked_size: i32,
        pub scale_q: f32,
        pub stream: *mut c_void,
    }

    unsafe impl Send for DsFmhaParams {}

    impl DsFmhaParams {
        pub fn new() -> DsFmhaParams {
            DsFmhaParams {
                q: std::ptr::null(),
                kv_pool: std::ptr::null(),
                sliding_kv_pool: std::ptr::null(),
                page_idx: std::ptr::null(),
                seq_lens_kv: std::ptr::null(),
                cum_seq_lens_q: std::ptr::null(),
                cum_seq_lens_kv: std::ptr::null(),
                sparse_topk_lens: std::ptr::null(),
                o: std::ptr::null_mut(),
                softmax_stats: std::ptr::null_mut(),
                attention_sinks: std::ptr::null(),
                mc_scratch: std::ptr::null_mut(),
                mc_counter: std::ptr::null_mut(),
                batch: 0,
                heads_q: 0,
                heads_kv: 0,
                head_dim_qk: 0,
                head_dim_v: 0,
                max_seq_q: 0,
                max_seq_kv: 0,
                sum_seq_q: 0,
                sum_seq_kv: 0,
                max_pages_per_seq: 0,
                tokens_per_page: 0,
                num_pages_in_pool: 0,
                mp_count: 0,
                kernel_type: 1,
                mask_type: 0,
                // Q4-DET probe: IG_FMHA_STATIC=1 selects the static (non-persistent)
                // tile scheduler. The persistent scheduler's atomicAdd tile counter is a
                // run-to-run non-determinism suspect; default stays persistent (1).
                tile_scheduler: if std::env::var_os("IG_FMHA_STATIC").is_some() { 0 } else { 1 },
                multi_ctas_kv: 0,
                sparse_type: 0,
                sparse_topk: 0,
                uses_shared_paged_kv_idx: 0,
                attention_window: 0,
                chunked_size: 0,
                scale_q: 1.0,
                stream: std::ptr::null_mut(),
            }
        }
    }

    /// K2-3: RAII handle over the vendored trtllm-gen FMHA runner
    /// (TllmGenFmhaRunner). Construction loads the 87 SM100 cubins for the
    /// requested dtype tuple (one-time, cached per device upstream).
    pub struct FmhaRunner {
        raw: *mut c_void,
    }

    unsafe impl Send for FmhaRunner {}

    impl FmhaRunner {
        /// Create a runner for a (q, k, v, out) dtype tuple ([fmha_dtype]
        /// values). Loads the embedded cubins for the tuple (one-time,
        /// cached per device upstream). Returns Err when the constructor
        /// threw (e.g. no cubin matches the dtype combination).
        pub fn new(dtype_q: i32, dtype_k: i32, dtype_v: i32, dtype_out: i32) -> Result<FmhaRunner> {
            let raw = unsafe { ig_fmha_create(dtype_q, dtype_k, dtype_v, dtype_out) };
            if raw.is_null() {
                Err(Error("fmha_create failed"))
            } else {
                Ok(FmhaRunner { raw })
            }
        }

        /// 1 = the FmhaAutoTuner heuristic pipeline resolves a cubin for
        /// this configuration. Pure option math - placeholder pointers are
        /// fine, nothing on the device is touched.
        pub fn is_supported(&self, params: &DsFmhaParams) -> bool {
            unsafe { ig_fmha_is_supported(self.raw, params) != 0 }
        }

        /// Read the existing selected-kernel description without launching attention.
        /// The Pro consumer requires BF16 static single-CTA options explicitly.
        pub fn describe(&self, params: &DsFmhaParams) -> Result<String> {
            #[cfg(ig_no_cuda)]
            { let _ = params; Err(Error("fmha_describe requires CUDA")) }
            #[cfg(not(ig_no_cuda))]
            {
                let mut bytes = [0u8; 2048];
                check(unsafe { ig_pro_fmha_describe(self.raw, params, bytes.as_mut_ptr(), bytes.len()) }, "fmha_describe")?;
                let value = std::ffi::CStr::from_bytes_until_nul(&bytes).map_err(|_| Error("fmha_describe missing NUL"))?;
                Ok(value.to_str().map_err(|_| Error("fmha_describe invalid UTF8"))?.to_owned())
            }
        }

        /// Read the Pro selected grid and exact existing scratch split.
        pub fn pro_workspace(&self, params: &DsFmhaParams) -> Result<[u64; 16]> {
            #[cfg(ig_no_cuda)]
            { let _ = params; Err(Error("fmha_workspace requires CUDA")) }
            #[cfg(not(ig_no_cuda))]
            {
                let mut fields = [0u64; 16];
                check(unsafe { ig_pro_fmha_workspace(self.raw, params, fields.as_mut_ptr(), fields.len()) }, "fmha_workspace")?;
                Ok(fields)
            }
        }

        /// Launch the selected kernel (async on `params.stream`). The glue
        /// pre-checks shapes and catches upstream throws; 0 = refused.
        pub fn run(&self, params: &DsFmhaParams) -> Result {
            check(unsafe { ig_fmha_run(self.raw, params) }, "fmha_run")
        }

        /// K2-5a F3: like [`FmhaRunner::run`] but always on the calling
        /// thread's per-thread default stream (the same stream every ds
        /// kernel launches on). A NULL stream would be the LEGACY stream,
        /// which loses FIFO ordering with the per-thread pipeline.
        pub fn run_spt(&self, params: &DsFmhaParams) -> Result {
            let mut p = *params;
            p.stream = STREAM_PER_THREAD;
            check(unsafe { ig_fmha_run(self.raw, &p) }, "fmha_run")
        }
    }

    impl Drop for FmhaRunner {
        fn drop(&mut self) {
            // `ig_fmha_destroy` only exists in CUDA builds (the extern block is excluded by cfg).
            // Under no-CUDA (`ig_no_cuda`) the runner holds no device resources => Drop has an
            // empty body and does **not reference** that symbol.
            // Do not substitute a fake stub: that would turn "a missing implementation found at
            // link time" into "mysterious behavior at run time".
            #[cfg(not(ig_no_cuda))]
            unsafe {
                ig_fmha_destroy(self.raw)
            }
        }
    }

    /// Data_type (multiHeadAttentionCommon.h) values accepted by
    /// [FmhaRunner::new].
    pub mod fmha_dtype {
        pub const FP16: i32 = 1;
        pub const FP32: i32 = 2;
        pub const BF16: i32 = 6;
        pub const E4M3: i32 = 8;
    }

    /// OR into  to permit W4A4 at that call site (NVFP4 only).
    /// The calibrated recipe applies fp4 activations to the FFN and the
    /// full-attention projections, never to linear_attn/GDN, lm_head or
    /// the MTP block.
    pub const QUANT_A4_OK: u32 = 0x8000_0000;
    pub const QUANT_Q2_K: u32 = 0;
    pub const QUANT_IQ2_XXS: u32 = 1;
    pub const QUANT_Q4_K: u32 = 2;
    pub const QUANT_Q5_K: u32 = 3;
    pub const QUANT_Q6_K: u32 = 4;
    pub const QUANT_Q3_K: u32 = 5;
    pub const QUANT_IQ2_XS: u32 = 6;
    pub const QUANT_IQ3_XXS: u32 = 7;
    pub const QUANT_Q4_0: u32 = 8;
    pub const QUANT_Q5_1: u32 = 9;
    pub const QUANT_Q8_0: u32 = 10;
    pub const QUANT_IQ4_XS: u32 = 11;
    pub const QUANT_MXFP4: u32 = 12;
    pub const QUANT_IQ4_NL: u32 = 13;
    pub const QUANT_IQ3_S: u32 = 14;
    pub const QUANT_IQ2_S: u32 = 15;
    pub const QUANT_IQ1_S: u32 = 16;
    pub const QUANT_NVFP4: u32 = 17;

    const H2D: i32 = 1;
    const D2H: i32 = 2;

    extern "C" {
        fn cudaSetDevice(dev: i32) -> i32;
        fn cudaGetDevice(dev: *mut i32) -> i32;
        fn cudaGetDeviceCount(count: *mut i32) -> i32;
        fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
        fn cudaDeviceGetAttribute(val: *mut i32, attr: i32, dev: i32) -> i32;
        fn cudaDeviceCanAccessPeer(can: *mut i32, dev: i32, peer: i32) -> i32;
        fn cudaDeviceEnablePeerAccess(peer: i32, flags: u32) -> i32;
        // M8-2 multi-process barrier: **VMM cross-process device memory sharing** (replaces
        // legacy CUDA IPC -- measured on B200/Blackwell, cudaIpcOpenMemHandle returns invalid
        // argument). Host wrappers are in ig_kernels.cu (driver API: cuMemCreate / POSIX_FD
        // handle export, import, map). FABRIC handles are unavailable on this machine
        // (cuMemCreate NOT_PERMITTED), so CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR is used:
        // {pid, fd} is exchanged over a socket channel, and the receiver uses pidfd_getfd
        // (Linux 5.6+) to dup the fd out of the peer's fd table and then imports it (settled in
        // v1.2). Return convention is the same as the kernel wrappers: 1 = success,
        // 0 = failure (check macro).
        fn ig_vmm_alloc(dev: i32, bytes: u64, out_ptr: *mut *mut c_void, out_fd: *mut c_int) -> i32;
        fn ig_vmm_open_fd(dev: i32, fd: c_int, bytes: u64, out_ptr: *mut *mut c_void) -> i32;
        fn ds_vmm_exchange_pidfd(
            rank: i32,
            npes: i32,
            dir: *const c_char,
            own_pid: pid_t,
            own_fd: c_int,
            out_fds: *mut c_int,
        ) -> i32;
        fn ig_vmm_close(ptr: *mut c_void, bytes: u64) -> i32;
        fn cudaGetErrorString(err: i32) -> *const c_char;
        fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
        fn ig_pack_bf16(out: *mut c_void, inp: *const c_void, n: u32) -> i32;
        fn ig_unpack_bf16(out: *mut c_void, inp: *const c_void, n: u32) -> i32;
        fn ig_copy_segs(segs: *const c_void, n: i32) -> i32;
        fn ig_copy_segs_on_stream(segs: *const c_void, n: i32, stream: *mut c_void) -> i32;
        // M8-2 symmetric UVA direct-access batched copy: resolves `segs` (an array of
        // ig_sym_seg) to absolute UVA addresses via the symmetric-allocation base table
        // (`ptrs`, 4 bases per GPU: hidden/recv/oh/comb); SMs load/store peer memory directly,
        // replacing driver D2D (the D2D prototype is kept as reference/fallback).
        fn ig_sym_copy_segs(segs: *const c_void, ptrs: *const c_void, n: i32) -> i32;
        // M8-2 in-house device-side symmetric flag-poll barrier (independent verification
        // lane, no NVSHMEM dependency): `ig_sym_dev_barrier` is the synchronous version
        // (launch + cudaDeviceSynchronize; for multi-process, one GPU per process) and
        // `ig_sym_dev_barrier_launch` the asynchronous one (launch only; single-process
        // multi-GPU launches the kernel on every GPU first and then synchronizes them all,
        // avoiding the deadlock of calling the synchronous version GPU by GPU). See that
        // section of ig_kernels.cu.
        fn ig_sym_dev_barrier(sig_ptrs: *mut c_void, rank: i32, npes: i32) -> i32;
        fn ig_sym_dev_barrier_launch(sig_ptrs: *mut c_void, rank: i32, npes: i32) -> i32;
        fn cudaFree(ptr: *mut c_void) -> i32;
        fn cudaHostAlloc(ptr: *mut *mut c_void, bytes: usize, flags: u32) -> i32;
        fn cudaFreeHost(ptr: *mut c_void) -> i32;
        fn cudaHostGetDevicePointer(dev: *mut *mut c_void, host: *mut c_void, flags: u32) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
        fn cudaMemset(ptr: *mut c_void, value: i32, bytes: usize) -> i32;
        fn cudaDeviceSynchronize() -> i32;
        /// Returns AND clears the sticky per-context error state; a
        /// non-zero read here discards a stale error that would otherwise
        /// surface as a spurious kernel-launch failure two calls down.
        fn cudaGetLastError() -> i32;

        fn ig_embed_q8_0(out: *mut c_void, w: *const c_void, tokens: *const c_void, n_embd: u32, n_vocab: u32, n_tok: u32) -> i32;
        fn ig_dspark_markov_argmax(logits: *const c_void, w2: *const c_void, state: *const c_void, vocab: u32, rank: u32, scratch: *mut c_void, out: *mut c_void) -> i32;
        fn ig_rms_norm(out: *mut c_void, x: *const c_void, w: *const c_void, n: u32, rows: u32, eps: f32) -> i32;
        fn ig_prof_stamp(buf: *mut c_void, idx: u32) -> i32;
        fn ig_prof_stamp_on(buf: *mut c_void, idx: u32, stream: *mut c_void) -> i32;
        fn ig_cuda_peek_error() -> i32;
        fn ig_capture_status(stream: *mut c_void) -> i32;
        fn ig_capture_id(stream: *mut c_void, id: *mut u64) -> i32;
        fn ig_cuda_clear_error();
        fn ig_q8_0_matmul(out: *mut c_void, w: *const c_void, x: *const c_void, in_dim: u32, out_dim: u32, n_tok: u32) -> i32;
        /// llama.cpp MMQ port (ig_mmq.cu); same q8_0 weight layout, drops
        /// in for ig_q8_0_matmul when IG_UPMMQ=1 (K1 domain-D upgrade,
        /// pending V2 promotion to default).
        fn ig_mmq_q8_0(out: *mut c_void, w: *const c_void, x: *const c_void, in_dim: u32, out_dim: u32, n_tok: u32) -> i32;
        /// SO-4'' (`IG_DENSE_MMQ=1`, default off): dense Q8_0 MMQ with an f32
        /// row stride on both the activation and the output side, so one launch
        /// can serve a bank of the (token, bank) row set the banked
        /// o-projection uses. Same arithmetic as `ig_mmq_q8_0`.
        fn ig_mmq_q8_0_strided(
            out: *mut c_void,
            w: *const c_void,
            x: *const c_void,
            in_dim: u32,
            out_dim: u32,
            n_tok: u32,
            x_row_stride: u32,
            out_row_stride: u32,
        ) -> i32;
    /// K3: grouped (MoE) Q8_0 GEMM (ids_dst/expert_bounds path). See ig_mmq.cu.
    fn ig_mmq_q8_0_grouped(
        out: *mut c_void,
        w: *const c_void,
        x: *const c_void,
        ids_src1_inv: *const c_void,
        ids_dst: *const c_void,
        expert_bounds: *const c_void,
        in_dim: u32,
        out_dim: u32,
        n_tok: u32,
        n_used: u32,
        n_expert: u32,
        ncols_max: u32,
        n_valid_rows: u32,
    ) -> i32;
    /// K3 (A): grouped (MoE) MXFP4 GEMM (ids_dst/expert_bounds path). See ig_mmq.cu.
    fn ig_mmq_mxfp4_grouped(
        out: *mut c_void,
        w: *const c_void,
        x: *const c_void,
        ids_src1_inv: *const c_void,
        ids_dst: *const c_void,
        expert_bounds: *const c_void,
        in_dim: u32,
        out_dim: u32,
        n_tok: u32,
        n_used: u32,
        n_expert: u32,
        ncols_max: u32,
        n_valid_rows: u32,
    ) -> i32;
    /// S4-lite-K2 (a): Q8_0 grouped MoE GEMM with an explicit MMQ tile width
    /// (`j_force`; 0 keeps the K3 automatic sweep).
    fn ig_mmq_q8_0_grouped_j(
        out: *mut c_void,
        w: *const c_void,
        x: *const c_void,
        ids_src1_inv: *const c_void,
        ids_dst: *const c_void,
        expert_bounds: *const c_void,
        in_dim: u32,
        out_dim: u32,
        n_tok: u32,
        n_used: u32,
        n_expert: u32,
        ncols_max: u32,
        n_valid_rows: u32,
        j_force: u32,
    ) -> i32;
    /// S4-lite-K2 (a): MXFP4 twin of [`Self::ig_mmq_q8_0_grouped_j`].
    fn ig_mmq_mxfp4_grouped_j(
        out: *mut c_void,
        w: *const c_void,
        x: *const c_void,
        ids_src1_inv: *const c_void,
        ids_dst: *const c_void,
        expert_bounds: *const c_void,
        in_dim: u32,
        out_dim: u32,
        n_tok: u32,
        n_used: u32,
        n_expert: u32,
        ncols_max: u32,
        n_valid_rows: u32,
        j_force: u32,
    ) -> i32;
        fn ig_mmq_selftest() -> i32;
        /// K3: grouped (MoE) MMQ selftest (see ig_mmq.cu).
        fn ig_mmq_grouped_selftest() -> i32;
        /// K3 MXFP4 grouped (MoE) MMQ selftest (see ig_mmq.cu).
        fn ig_mmq_mxfp4_selftest() -> i32;
        /// S4-lite-K2 (a): device-side MoE compaction selftest.
        fn ig_moe_mmq_sort_selftest() -> i32;
        fn ig_mmq_bench(iters: i32) -> i32;
        fn ig_preq_scratch_reserve(bytes: u64) -> i32;
        /// Host-side, allocation-free check: does the preq arena the current
        /// launch-stream redirect selects already hold at least "bytes"?
        /// (IG_ATTN_AUX_STREAM pre-capture assertion; see
        /// [`preq_scratch_covers`].)
        fn ig_preq_scratch_covers(bytes: u64) -> i32;
        /// IG_ATTN_AUX_STREAM=1: install/restore the per-thread launch-stream
        /// redirect for the q8_0 GEMM family (returns the previous stream, so a
        /// guard restores it). nullptr = the per-thread default stream, i.e. the
        /// unarmed behaviour. See [`LaunchStreamScope`].
        fn ig_launch_stream_set(s: *mut c_void) -> *mut c_void;
        fn ig_launch_stream_get() -> *mut c_void;
        /// IG_ATTN_AUX_STREAM=3: which auxiliary lane's single-flight preq
        /// arena the redirect selects (0..2). Installed and restored together
        /// with the stream by [`LaunchStreamScope`], so an arena is never shared
        /// by two lanes that can be in flight at the same time.
        fn ig_aux_lane_set(lane: i32);
        fn ig_aux_lane_get() -> i32;
        fn ig_set_lane(lane: i32);
        fn ig_lane_prewarm();
        fn ig_q8_0_matmul_banked(out: *mut c_void, w: *const c_void, x: *const c_void, in_dim: u32, out_dim: u32, n_bank: u32, n_tok: u32) -> i32;
        fn ig_matmul_f32(out: *mut c_void, w: *const c_void, x: *const c_void, in_dim: u32, out_dim: u32, n_tok: u32) -> i32;
        fn ig_dense_wq_gemv(out: *mut c_void, w: *const c_void, ws: *const c_void, x: *const c_void, in_dim: u32, out_dim: u32) -> i32;
        fn ig_matmul_kq(out: *mut c_void, w: *const c_void, xq: *const c_void, in_dim: u32, out_dim: u32, n_tok: u32, row_bytes: u64, quant: u32) -> i32;
        fn ig_bw_read(buf: *mut c_void, bytes: u64, sink: *mut c_void) -> i32;
        fn ig_idx_rope0(x: *mut c_void, n_tok: u32, n_head: u32, head_dim: u32, rot_dim: u32, pos0: u32, n_ctx_orig: u32, freq_base: f32, freq_scale: f32, ext_factor: f32, attn_factor: f32, beta_fast: f32, beta_slow: f32) -> i32;
        fn ig_idx_store_k(raw_k: *const c_void, w: *const c_void, b: *const c_void, cache: *mut c_void, pos0: u32, n_tok: u32, cache_cap: u32, head_dim: u32, rot_dim: u32, n_ctx_orig: u32, eps: f32, freq_base: f32, freq_scale: f32, ext_factor: f32, attn_factor: f32, beta_fast: f32, beta_slow: f32, fp8: u32) -> i32;
        fn ig_idx_score_one(scores: *mut c_void, q: *const c_void, weights: *const c_void, cache: *const c_void, n_rows: u32, n_head: u32, head_dim: u32, scale: f32, fp8: u32) -> i32;
        fn ig_idx_topk(selected: *mut c_void, scores: *const c_void, n_rows: u32, top_k: u32) -> i32;
        fn ig_idx_scores_batch(scores: *mut c_void, q: *const c_void, weights: *const c_void, cache: *const c_void, q16: *mut c_void, n_rows: u32, n_tokens: u32, pos0: u32, n_head: u32, head_dim: u32, scale: f32, fp8: u32) -> i32;
        fn ig_idx_selftest() -> i32;
        // K2-1 (debt v3 moved to device): the dsv4 indexer segment-selection trio + a
        // direct-port wrapper of TRT-LLM IndexerTopK (cuda/idx-topk/ upstream three-tier
        // radix, cuda/idx_topk_glue.cu glue). qprep = device twin of the dsv4.rs host-side
        // rope_tail_host + qat_row; score_one_f32 scores against the dsv4 f32 compressed cache
        // and also writes seq_lens[0] (saves one blocking H2D); topk_radix is single-row
        // decode top-k (returns 0 on rejection; the caller falls back to the host selector).
        fn ig_dsv4_idx_qprep(x: *mut c_void, pos_arr: *const c_void, n_tokens: u32, n_head: u32, head_dim: u32, n_rot: u32, pos0: u32, n_ctx_orig: u32, freq_base: f32, freq_scale: f32, ext_factor: f32, attn_factor: f32, beta_fast: f32, beta_slow: f32) -> i32;
        fn ig_idx_score_one_f32(scores: *mut c_void, seq_lens: *mut c_void, rows_dev: *const c_void, q: *const c_void, weights: *const c_void, cache: *const c_void, cap: u32, n_head: u32, head_dim: u32, scale: f32) -> i32;
        // Stage-1.4 idx_select: batched warp-per-row twin of the f32 scorer
        // (Stage-1.4 defaults2 factory default; IG_IDX_SCORE_BATCH=0 restores
        // the shipped kernel).
        fn ig_idx_score_one_f32_batched(scores: *mut c_void, seq_lens: *mut c_void, rows_dev: *const c_void, q: *const c_void, weights: *const c_void, cache: *const c_void, cap: u32, n_head: u32, head_dim: u32, scale: f32) -> i32;
        fn ig_idx_mask_scatter(mask: *mut c_void, indices: *const c_void, rows_dev: *const c_void, cap: u32, top_k: u32) -> i32;
        fn ig_idx_topk_radix_blocks_per_row(n_rows: i32) -> i32;
        fn ig_idx_topk_radix(indices: *mut c_void, scores: *const c_void, seq_lens: *const c_void, aux_logits: *mut c_void, aux_indices: *mut c_void, num_columns: i32, top_k: i32) -> i32;
        // S-4 M1 (default off, IG_PREFILL_IDX_SELECT_BATCH): gate-state
        // independent batched indexer selection. rows = every token row of one
        // prefill sub-chunk; the per-row causal width is derived on the device
        // from (pos0, ratio, n_idx_base) and consumed as the top-k valid count;
        // rows_blocks_per_row is the dispatch-tier comparison surface (the
        // batched launch must land on the single-row tier, else it is refused).
        fn ig_idx_score_rows_batched(scores: *mut c_void, seq_lens: *mut c_void, q: *const c_void, weights: *const c_void, cache: *const c_void, cap: u32, n_tokens: u32, pos0: u32, ratio: u32, n_idx_base: u32, n_head: u32, head_dim: u32, scale: f32) -> i32;
        fn ig_idx_topk_radix_rows(indices: *mut c_void, scores: *const c_void, seq_lens: *const c_void, aux_logits: *mut c_void, aux_indices: *mut c_void, num_rows: i32, num_columns: i32, stride0: i32, top_k: i32) -> i32;
        fn ig_idx_topk_radix_rows_blocks_per_row(num_rows: i32, num_columns: i32) -> i32;
        fn ig_idx_mask_scatter_rows(mask: *mut c_void, indices: *const c_void, widths: *const c_void, num_rows: u32, cap: u32, top_k: u32) -> i32;
        fn ig_idx_topk_radix_selftest() -> i32;
        fn ig_idx_devpath_selftest() -> i32;
        // K2-2 (domain B): direct-port wrapper of TRT-LLM compressorKernels
        // (cuda/comp-kernels/ upstream verbatim, cuda/comp_kernels_glue.cu glue). Paged KV
        // compression state machine: paged_compress = decode step (writes NEXT_N new tokens +
        // online softmax reduction for each completed compression window),
        // prefill_reduction = batched window reduction + carry-over of the remainder-window
        // state. Engine consumption is wired in K2-5 (S12 five-piece replacement + built-in
        // paged layout); shapes/null pointers are prechecked in the glue layer (rejection
        // returns 0), so upstream TLLM_CHECK/TLLM_THROW are unreachable.
        fn ig_comp_paged_compress(kv_score: *const c_void, ape: *const c_void, paged_kv: *mut c_void, paged_score: *mut c_void, block_table_kv: *const c_void, block_table_score: *const c_void, output: *mut c_void, kv_lens: *const c_void, cu_seq_lens: *const c_void, cu_kv_comp: *const c_void, batch_size: i32, page_size: i32, max_blocks: i32, head_dim: i32, compress_ratio: i32, next_n: i32, kv_score_elem_bytes: i32, state_elem_bytes: i32, out_elem_bytes: i32) -> i32;
        fn ig_comp_prefill_reduction(kv_score: *const c_void, ape: *const c_void, paged_kv: *mut c_void, paged_score: *mut c_void, block_table_kv: *const c_void, block_table_score: *const c_void, output: *mut c_void, kv_lens: *const c_void, start_pos: *const c_void, cu_seq_lens: *const c_void, cu_kv_comp: *const c_void, batch_size: i32, page_size: i32, max_blocks: i32, head_dim: i32, compress_ratio: i32, max_outputs: i32, kv_score_elem_bytes: i32, state_elem_bytes: i32, out_elem_bytes: i32) -> i32;
        fn ig_comp_paged_selftest() -> i32;
        fn ig_comp_prefill_selftest() -> i32;
        // K2-5b (domain B): wrapper of the third kernel in the same TU,
        // postProcessScatterLaunch (RMSNorm -> table RoPE on [nope_dim, head_dim) interleaved
        // pairs -> optional Hadamard butterfly -> paged scatter, cache_pos = start_pos[b] +
        // local_output_idx, block table [bsz, max_blocks]). This is the real implementation
        // of the 5a compressed-row adapter's bf16_row sampling point (post-rope,
        // pre-quantization scatter); the attention read side (5a single-table dense pool) is
        // unchanged. Glue-layer prechecks: nope+rope==head_dim and rope even (otherwise reads
        // run past the cos_sin_table row; upstream has no table-height parameter to check,
        // so this is a caller contract); total_tokens=0 is a legal no-op returning 1. Engine
        // wiring is in K2-5b F2 (three forms + IG_COMP_LEGACY).
        fn ig_comp_postprocess_scatter(kv_comp: *const c_void, kv_out: *mut c_void, rms_weight: *const c_void, rms_eps: f32, cos_sin_table: *const c_void, position_ids: *const c_void, nope_dim: i32, rope_dim: i32, kv_cache: *mut c_void, num_outputs: *const c_void, cu_kv_comp: *const c_void, start_pos: *const c_void, block_offsets: *const c_void, compressed_mask: *const c_void, batch_size: i32, tokens_per_block: i32, head_dim: i32, max_blocks_per_seq: i32, elem_bytes: i32, total_tokens: i32, cache_scale_type: i32, rotate_activation: i32, quant_output: *mut c_void, scale_output: *mut c_void) -> i32;
        fn ig_comp_postprocess_selftest() -> i32;
        fn ig_comp_chain_selftest() -> i32;
        // K2-3 (domain A): wrapper of the TRT-LLM trtllm-gen FMHA runner
        // (cuda/fmha-kernels/fmhaRunner.cpp + 87 SM100 cubin payloads,
        // cuda/fmha-kernels/fmha_glue.cpp glue). create/destroy own the runner (dtype as a
        // Data_type value: 1=FP16 2=FP32 6=BF16 8=E4M3); is_supported/run take DsFmhaParams
        // (layout contract in the glue header comment: packed Q/O, page table [B,2,max_pages]
        // with K/V one half each, pool blocks [h_kv, tok/page, dim]). Return convention
        // 1=ok 0=rejected/failed (TLLM_THROW is caught in the glue layer). Engine consumption
        // is wired in K2-5 (S12 attention replacement).
        fn ig_fmha_create(dtype_q: i32, dtype_k: i32, dtype_v: i32, dtype_out: i32) -> *mut c_void;
        fn ig_fmha_destroy(runner: *mut c_void);
        fn ig_fmha_is_supported(runner: *mut c_void, params: *const DsFmhaParams) -> i32;
        fn ig_pro_fmha_describe(runner: *mut c_void, params: *const DsFmhaParams, output: *mut u8, capacity: usize) -> i32;
        fn ig_pro_fmha_workspace(runner: *mut c_void, params: *const DsFmhaParams, fields: *mut u64, count: usize) -> i32;
        fn ig_fmha_run(runner: *mut c_void, params: *const DsFmhaParams) -> i32;
        fn ig_fmha_selftest() -> i32;
        // K2-4 (domain C): direct-port wrapper of FlashInfer mhc (cuda/mhc-kernels/ upstream
        // verbatim, two TUs, cuda/mhc_glue.cu glue). DSV4 mHC (HC=4) control pair:
        // pre_big_fuse = pre-map (RMS normalization + sigmoid gate + Sinkhorn combination
        // coefficients + layer_input mixing; splits in {1,2,4,8,16} split-K half-sums; the
        // prenorm variant computes the residual sum of squares itself); post = post-map
        // (x*post + sum of comb*residual). Layout contract in the glue header comment
        // (residual [T,4,H] bf16, dot_mix [S,T,24] f32, mhc_scale[3]/mhc_base[24] affine).
        // Returns 1=ok 0=rejected/failed. Engine consumption is wired in K2-5 (S12 mHC
        // replacement).
        fn ig_mhc_pre_big_fuse(post_mix: *mut c_void, comb_mix: *mut c_void, layer_input: *mut c_void, dot_mix: *const c_void, sqrsum: *const c_void, residual: *const c_void, mhc_scale: *const c_void, mhc_base: *const c_void, total_tokens: i64, h: i64, k: i64, rms_eps: f64, mhc_pre_eps: f64, mhc_sinkhorn_eps: f64, mhc_post_mult_value: f64, sinkhorn_repeat: i64, num_splits: i64, block_size: i64) -> i32;
        fn ig_mhc_pre_big_fuse_prenorm(post_mix: *mut c_void, comb_mix: *mut c_void, layer_input: *mut c_void, dot_mix: *const c_void, residual: *const c_void, mhc_scale: *const c_void, mhc_base: *const c_void, total_tokens: i64, h: i64, rms_eps: f64, mhc_pre_eps: f64, mhc_sinkhorn_eps: f64, mhc_post_mult_value: f64, sinkhorn_repeat: i64, block_size: i64) -> i32;
        fn ig_mhc_post(out: *mut c_void, x: *const c_void, residual: *const c_void, post_layer_mix: *const c_void, comb_res_mix: *const c_void, total_tokens: i64, h: i64) -> i32;
        fn ig_mhc_post_on_stream(out: *mut c_void, x: *const c_void,
                                 residual: *const c_void, post_layer_mix: *const c_void,
                                 comb_res_mix: *const c_void, total_tokens: i64, h: i64,
                                 stream: *mut c_void) -> i32;
        fn ig_mhc_pre_selftest() -> i32;
        fn ig_mhc_post_selftest() -> i32;
        // K2-5c wiring helpers (mhc_glue.cu): conversion between the batch path's hc slot pool
        // (f32, the hc_mix_dev_slot contract) and vendored compact rows -- raw stream gather
        // (control GEMM input), gather+pack bf16 (residual input), unpack+scatter bf16 (post
        // write-back).
        fn ig_mhc_pool_gather(dst: *mut c_void, pool: *const c_void, slots: *const c_void, row_elems: i64, n_tok: i64) -> i32;
        fn ig_mhc_gather_pack_bf16(dst: *mut c_void, pool: *const c_void, slots: *const c_void, row_elems: i64, n_tok: i64) -> i32;
        fn ig_mhc_unpack_scatter_bf16(pool: *mut c_void, src: *const c_void, slots: *const c_void, row_elems: i64, n_tok: i64) -> i32;
        // WP4 (IG_PREFILL_HC_SEED_ROWS=1, default off): the prefill block
        // prologue's hc-pool seed -- the mirror image of ig_mhc_pool_gather
        // (compact row -> slot row) with the n_hc broadcast the shipped
        // per-(row, hc slot) copy loop spelled as n_hc copies of one source
        // row. One launch replaces t * n_hc copy_d2d issues.
        fn ig_mhc_pool_seed(pool: *mut c_void, src: *const c_void, slots: *const c_void, row_elems: i64, n_hc: i64, n_tok: i64) -> i32;
        fn ig_mhc_pool_seed_selftest() -> i32;
        // Stage-2 W1 (IG_MHC_FUSE=1, default off): the batch lane's whole mHC
        // segment as two launches per half-layer (see the kernel TU header for
        // the launch map and the per-formula equivalence argument). `ctr` is
        // the [n_tok] i32 threadfence-reduction ticket: it must be zero before
        // every ig_mhc_fuse_pre (the finisher block restores it, so a replayed
        // graph sees the same state as a fresh launch); ig_mhc_fuse_ctr_clear
        // is the alloc-site clear.
        fn ig_mhc_fuse_pre(mix: *mut c_void, mirror: *mut c_void, layer_bf16: *mut c_void, post_mix: *mut c_void, comb_mix: *mut c_void, w: *const c_void, pool: *const c_void, slots: *const c_void, scale: *const c_void, base: *const c_void, ctr: *mut c_void, in_dim: u32, h: u32, n_tok: u32, out_dim: u32, rms_eps: f32, pre_eps: f32, sinkhorn_eps: f32, post_mult: f32, sinkhorn_repeat: i32) -> i32;
        fn ig_mhc_fuse_post(out_bf16: *mut c_void, xmirror: *mut c_void, x: *const c_void, residual: *const c_void, pool: *mut c_void, slots: *const c_void, post_mix: *const c_void, comb_mix: *const c_void, h: u32, n_tok: u32, packed: u32) -> i32;
        fn ig_mhc_fuse_ctr_clear(ctr: *mut c_void, n_tok: u32) -> i32;
        fn ig_mhc_fuse_selftest() -> i32;
        fn ig_swiglu(out: *mut c_void, gate: *const c_void, up: *const c_void, n: u32, clamp: f32, weight: f32, act_op: u32) -> i32;
        /// Alignment-B: grouped masked swiglu over the DeepGEMM contiguous
        /// layout [num_groups, m, dim]; valid rows are bounds[g]..bounds[g+1].
        /// EP overlap lane: the trailing stream selects the stream the
        /// grouped pass runs on (null = per-thread default, unchanged).
        fn ig_swiglu_masked(out: *mut c_void, gate: *const c_void, up: *const c_void, bounds: *const c_void, abounds: *const c_void, dim: u32, num_groups: u32, max_count: u32, clamp: f32, weight: f32, act_op: u32, stream: *mut c_void) -> i32;
        /// K3 3c: per-row weighted swiglu (router weight per (token,slot)).
        fn ig_swiglu_rows(out: *mut c_void, gate: *const c_void, up: *const c_void, weight: *const c_void, dim: u32, n_rows: u32, clamp: f32, act_op: u32) -> i32;
        fn ig_scale(x: *mut c_void, n: u32, c: f32) -> i32;
        fn ig_fill_row_tail(x: *mut c_void, rows: u32, row_w: u32, keep: u32, v: f32) -> i32;
        fn ig_softcap(x: *mut c_void, n: u32, cap: f32) -> i32;
        fn ig_router_scale_selected(w: *mut c_void, sel: *const c_void, scale: *const c_void, n: u32, n_expert: u32) -> i32;
        fn ig_add(out: *mut c_void, a: *const c_void, b: *const c_void, n: u32) -> i32;
        fn ig_router_select(selected: *mut c_void, weights: *mut c_void, logits: *const c_void, bias: *const c_void, n_expert: u32, k_used: u32, weight_scale: f32, n_tok: u32, softmax_mode: u32, n_shexp: u32) -> i32;
        /// SGLang hash_topk port (K1 domain E): warp-per-token tid2eid
        /// lookup + sqrt(softplus) scoring + floor renorm, the device
        /// twin of dsv4's host route() hash branch.
        fn ig_hash_topk(selected: *mut c_void, weights: *mut c_void, logits: *const c_void, tokens: *const c_void, tid2eid: *const c_void, n_tok: u32, topk: u32, n_expert: u32, weight_scale: f32) -> i32;
        fn ig_hash_topk_selftest() -> i32;
        fn ig_gather_ptrs(out: *mut c_void, table: *const c_void, selected: *const c_void, n_slot: u32) -> i32;
        /// A2.9 2-1: stable per-expert slot grouping (vLLM moe_align_block_size).
        fn ig_moe_align(selected: *const c_void, n_slot: u32, n_expert: u32, expert_bounds: *mut c_void, sorted_pairs: *mut c_void, n_valid: *mut c_void) -> i32;
        /// S4-lite-K2 (a): device-side MMQ MoE compaction (expert_bounds /
        /// ids_dst / ids_src1_inv over slab channels). See ig_kernels.cu.
        fn ig_moe_mmq_sort(
            selected: *const c_void,
            n_slot: u32,
            n_expert: u32,
            local_of_expert: *const c_void,
            n_local: u32,
            expert_bounds: *mut c_void,
            ids_dst: *mut c_void,
            ids_inv: *mut c_void,
            n_valid: *mut c_void,
            max_group: *mut c_void,
        ) -> i32;
        /// A2.9 2-4: device i32 -> i64 widen for the DeepEP dispatch ids.
        fn ig_cast_i32_i64(out: *mut c_void, input: *const c_void, n: u32) -> i32;
        /// A2.9 2-4: DeepEP local i64 recv ids -> global i32 engine ids.
        fn ig_deepep_remap(
            out: *mut c_void,
            input: *const c_void,
            n: u32,
            base: i32,
            n_expert: i32,
        ) -> i32;
        /// A2.11 LL: device prefix sum of packed_recv_count -> expert_bounds.
        fn ig_ll_expert_bounds(bounds: *mut c_void, counts: *const c_void, e_local: u32) -> i32;
        /// A2.11 LL: compact the expert-major packed rows into the slot-major f32 slab.
        fn ig_ll_gather_rows(
            xin: *mut c_void,
            sel: *mut c_void,
            packed_x: *const c_void,
            bounds: *const c_void,
            e_local: u32,
            cap: u32,
            hidden: u32,
            base: i32,
            slot_cap: u32,
        ) -> i32;
        /// A2.11 LL: scatter the compact f32 slot result into the expert-major bf16 slab.
        fn ig_ll_scatter_rows(
            row_out: *mut c_void,
            slot_out: *const c_void,
            bounds: *const c_void,
            e_local: u32,
            cap: u32,
            hidden: u32,
        ) -> i32;
        fn ig_quantize_q8_K(out: *mut c_void, x: *const c_void, in_dim: u32, n_rows: u32) -> i32;
        fn ig_quantize_nvfp4(out: *mut c_void, x: *const c_void, in_dim: u32, n_rows: u32) -> i32;
        fn ig_nvfp4_from_q8k(out: *mut c_void, xq: *const c_void, in_dim: u32, n_tok: u32) -> i32;
        fn ig_matmul_nvfp4_a4(out: *mut c_void, w: *const c_void, xq: *const c_void, in_dim: u32, out_dim: u32, n_tok: u32, row_bytes: u64) -> i32;
        fn ig_cc_major() -> i32;
        fn ig_moe_pair_swiglu(mid: *mut c_void, ptrs: *const c_void, weights: *const c_void, x: *const c_void, in_dim: u32, mid_dim: u32, n_used: u32, n_tok: u32, row_bytes: u64, quant: u32, act_op: u32) -> i32;
        fn ig_moe_down(out: *mut c_void, ptrs: *const c_void, mid: *const c_void, mid_dim: u32, out_dim: u32, n_used: u32, n_tok: u32, row_bytes: u64, quant: u32) -> i32;
        fn ig_moe_pair_swiglu_geom(mid: *mut c_void, ptrs: *const c_void, weights: *const c_void, x: *const c_void, in_dim: u32, mid_dim: u32, n_used: u32, n_tok: u32, row_bytes: u64, act_op: u32, geom: u32, rows_per_cta: u32) -> i32;
        fn ig_moe_down_geom(out: *mut c_void, ptrs: *const c_void, mid: *const c_void, mid_dim: u32, out_dim: u32, n_used: u32, n_tok: u32, row_bytes: u64, geom: u32, rows_per_cta: u32) -> i32;
        fn ig_moe_pair_swiglu_grouped(mid: *mut c_void, gptrs: *const c_void, starts: *const c_void, pairs: *const c_void, weights: *const c_void, xq: *const c_void, in_dim: u32, mid_dim: u32, n_used: u32, n_group: u32, row_bytes: u64, quant: u32, act_op: u32) -> i32;
        fn ig_moe_down_grouped(partial: *mut c_void, gptrs: *const c_void, starts: *const c_void, pairs: *const c_void, midq: *const c_void, mid_dim: u32, out_dim: u32, n_used: u32, n_group: u32, row_bytes: u64, quant: u32) -> i32;
        fn ig_moe_slot_sum(out: *mut c_void, partial: *const c_void, out_dim: u32, n_used: u32, n_tok: u32) -> i32;
        /// S4-lite-K2 (a): slot reduce that skips pairs the MMQ compaction masked
        /// (`ids_inv[pair] < 0`), so unwritten down rows never enter the sum.
        fn ig_moe_slot_sum_masked(out: *mut c_void, partial: *const c_void, ids_inv: *const c_void, out_dim: u32, n_used: u32, n_tok: u32) -> i32;
        fn ig_moe_down_bias(out: *mut c_void, ptrs: *const c_void, weights: *const c_void, out_dim: u32, n_used: u32, n_tok: u32) -> i32;
        fn ig_add_bias_rows(x: *mut c_void, bias: *const c_void, dim: u32, rows: u32) -> i32;
        fn ig_gqa_head_rms_norm(x: *mut c_void, w: *const c_void, rows: u32, head_dim: u32, eps: f32) -> i32;
        fn ig_gqa_rope_dev(x: *mut c_void, n_tok: u32, n_head: u32, head_dim: u32, rot_dim: u32, pos_dev: *const c_void, theta: f32) -> i32;
        fn ig_gqa_kv_append_dev(cache: *mut c_void, kv: *const c_void, n_tok: u32, n_kv_head: u32, head_dim: u32, cap: u32, pos_dev: *const c_void) -> i32;
        fn ig_gqa_attention_dev(out: *mut c_void, q: *const c_void, k: *const c_void, v: *const c_void, n_tok: u32, n_head: u32, n_kv_head: u32, head_dim: u32, cap: u32, pos_dev: *const c_void, scale: f32) -> i32;
        fn ig_set_u32(dst: *mut c_void, v: u32) -> i32;
        fn ig_argmax_rows(out: *mut c_void, x: *const c_void, n: u32, rows: u32) -> i32;
        fn ig_argmax_rows_finite(out: *mut c_void, x: *const c_void, n: u32, rows: u32) -> i32;
        fn ig_argmax_rows_on_stream(out: *mut c_void, x: *const c_void, n: u32, rows: u32, stream: *mut c_void) -> i32;
        fn ig_pro_b32_future_tokens(
            out: *mut c_void, pairs: *const c_void, rows: u32, stream: *mut c_void) -> i32;
        fn ig_pro_head_argmax_on_stream(
            out: *mut c_void, shards: *const c_void, global_rows: u32, row_offset: u32,
            local_rows: u32, stream: *mut c_void,
        ) -> i32;
         fn ig_gqa_rope(x: *mut c_void, n_tok: u32, n_head: u32, head_dim: u32, rot_dim: u32, pos0: u32, theta: f32, factors: *const c_void) -> i32;
        fn ig_gqa_kv_append(cache: *mut c_void, kv: *const c_void, n_tok: u32, n_kv_head: u32, head_dim: u32, cap: u32, pos0: u32, kvq: u32) -> i32;
        fn ig_gqa_attention(out: *mut c_void, q: *const c_void, k_cache: *const c_void, v_cache: *const c_void, n_tok: u32, n_head: u32, n_kv_head: u32, head_dim: u32, cap: u32, pos0: u32, scale: f32, window: u32, rel: *const c_void, rel_extent: u32, kvq: u32, sinks: *const c_void) -> i32;

        fn ig_sconv(out: *mut c_void, x: *const c_void, kern: *const c_void, state: *mut c_void, n_tok: u32, w: u32, k: u32) -> i32;

        fn ig_gqa_selftest() -> i32;
        fn ig_q8_0_matmul_selftest() -> i32;
        fn ig_router_selftest() -> i32;
        fn ig_moe_selftest() -> i32;
        fn ig_glue_selftest() -> i32;
        fn ig_mla_selftest() -> i32;
        fn ig_sconv_selftest() -> i32;

        fn ig_mla_rope_tail(x: *mut c_void, n_tok: u32, n_head: u32, head_dim: u32, rot_dim: u32, pos0: u32, n_ctx_orig: u32, freq_base: f32, freq_scale: f32, ext_factor: f32, attn_factor: f32, beta_fast: f32, beta_slow: f32) -> i32;
        fn ig_dsv4_rope_tail(x: *mut c_void, n_tok: u32, n_head: u32, head_dim: u32, rot_dim: u32, pos0: u32, n_ctx_orig: u32, freq_base: f32, freq_scale: f32, ext_factor: f32, attn_factor: f32, beta_fast: f32, beta_slow: f32, inverse: u32) -> i32;
        fn ig_dsv4_rope_tail_pos(x: *mut c_void, pos: *const c_void, n_tok: u32, n_head: u32, head_dim: u32, rot_dim: u32, n_ctx_orig: u32, freq_base: f32, freq_scale: f32, ext_factor: f32, attn_factor: f32, beta_fast: f32, beta_slow: f32, inverse: u32) -> i32;
        fn ig_dsv4_hc_mix(out: *mut c_void, streams: *const c_void, block: *const c_void, st_c: *const f32, blk_c: *const f32, n_embd: u32, n_hc: u32, n_out: u32) -> i32;
        fn ig_dsv4_attention(out: *mut c_void, q: *const c_void, raw: *const c_void, n_raw: u32, comp: *const c_void, n_comp: u32, allowed: *const c_void, sinks: *const c_void, n_head: u32, head_dim: u32, scale: f32, kvq: u32, turbo: u32, pi: *const c_void) -> i32;
        fn ig_dsv4_attention_partial(out: *mut c_void, q: *const c_void, raw: *const c_void, n_raw: u32, comp: *const c_void, n_comp: u32, allowed: *const c_void, sinks: *const c_void, lse: *mut c_void, n_head: u32, head_dim: u32, scale: f32, kvq: u32, turbo: u32, pi: *const c_void) -> i32;
        fn ig_dsv4_fp8_sim(x: *mut c_void, n_rows: u32, head_dim: u32, n_rot: u32) -> i32;
        fn ig_dsv4_f16_round(x: *mut c_void, n: u32) -> i32;
        // W-ING-2/3 fused entries (ig_kernels.cu tail; IG_ATTN_FUSE=1 only).
        fn ig_q8_0_quantize(xq: *mut c_void, xscale: *mut c_void, x: *const c_void, in_dim: u32, n_tok: u32) -> i32;
        fn ig_q8_0_matmul_preq(out: *mut c_void, w: *const c_void, xq: *const c_void, xscale: *const c_void, in_dim: u32, out_dim: u32) -> i32;
        fn ig_q8_0_matmul_preq2(out_a: *mut c_void, out_b: *mut c_void, w_a: *const c_void, w_b: *const c_void, xq: *const c_void, xscale: *const c_void, in_dim: u32, out_dim: u32) -> i32;
        fn ig_q8_0_matmul_preqn(out: *mut c_void, w: *const c_void, xq: *const c_void, xscale: *const c_void, in_dim: u32, out_dim: u32, n_tok: u32) -> i32;
        // Stage-2 W4 (IG_HEAD_CUT2=1, default off): 3..=8-row q8_0 GEMM with
        // each weight block read once and reused across the rows. Returns 1 on
        // a launch, 0 on a precondition/geometry refusal, -1 on a failed
        // launch (the caller must not fall back after a partial write).
        fn ig_q8_0_matmul_preq8(out: *mut c_void, w: *const c_void, xq: *const c_void, xscale: *const c_void, in_dim: u32, out_dim: u32, n_tok: u32) -> i32;
        // Decode lever B, site lm_head (IG_HEAD_PREQ8_REPACK=1, default off):
        // the same head GEMM over the two lossless planes (qs + scale) with the
        // multi-stage cp.async load path. 1 on a launch, 0 on a refusal, -1 on
        // a failed launch (never a silent fallback after a partial write).
        fn ig_q8_0_matmul_preq8_repacked(out: *mut c_void, w_qs: *const c_void, w_sf: *const c_void, xq: *const c_void, xscale: *const c_void, in_dim: u32, out_dim: u32, n_tok: u32) -> i32;
        // Device gate for the entry above: bit-identity against both shipped
        // launches at the head shape plus the plane audit, on device.
        fn ig_q8_0_preq8_repack_selftest() -> i32;
        // Stage-2 P4e3 (IG_DENSE_NMERGE): one q8_0 GEMV over a load-time
        // N-merged [n0 + n1, in_dim] weight matrix; rows below n0 land in
        // out0, the rest in out1 (the two original destination buffers).
        fn ig_q8_0_matmul_seg2(out0: *mut c_void, out1: *mut c_void, w: *const c_void, x: *const c_void, in_dim: u32, n0: u32, n1: u32) -> i32;
        fn ig_q8_0_matmul_seg2_preq(out0: *mut c_void, out1: *mut c_void, w: *const c_void, xq: *const c_void, xscale: *const c_void, in_dim: u32, n0: u32, n1: u32) -> i32;
        // Stage-2 round-5 D5 step 1 (IG_DENSE_T1_SEG2, default off): one
        // n_tok == 1 launch for the TWO dense calls that consume the same
        // activation row, over two weight matrices and three destination
        // segments (w0 rows [0,n0) -> out0; w1 rows [0,n1) -> out1; w1 rows
        // [n1,n1+n2) -> out2). Returns 1 on a launch, 0 on a scope/shape
        // refusal (the caller keeps both separate launches), -1 on a failed
        // launch (never a silent replacement after a half-written output).
        fn ig_q8_0_matmul_seg3_t1(out0: *mut c_void, out1: *mut c_void, out2: *mut c_void, w0: *const c_void, w1: *const c_void, x: *const c_void, in_dim: u32, n0: u32, n1: u32, n2: u32, n_tok: u32) -> i32;
        fn ig_q8_0_matmul_seg3_t1_preq(out0: *mut c_void, out1: *mut c_void, out2: *mut c_void, w0: *const c_void, w1: *const c_void, xq: *const c_void, xscale: *const c_void, in_dim: u32, n0: u32, n1: u32, n2: u32, n_tok: u32) -> i32;
        // Stage-2 round-5 D5 step 1: the armed lane's on-device bitwise gate
        // for the entry above (both lanes, three segments, plus the loud
        // refusals); armed runs call it once at model init and fail loud.
        fn ig_q8_0_nmerge_seg3_selftest() -> i32;
        // Stage-2 W3 (IG_NMERGE_T8, default off): the t > 1 twin of the two
        // entries above -- same merged [n0 + n1, in_dim] layout and segmented
        // epilogue, n_tok rows, the legacy 16-token tiled q8_0 body.
        fn ig_q8_0_matmul_seg2_rows(out0: *mut c_void, out1: *mut c_void, w: *const c_void, x: *const c_void, in_dim: u32, n0: u32, n1: u32, n_tok: u32) -> i32;
        fn ig_q8_0_matmul_seg2_rows_preq(out0: *mut c_void, out1: *mut c_void, w: *const c_void, xq: *const c_void, xscale: *const c_void, in_dim: u32, n0: u32, n1: u32, n_tok: u32) -> i32;
        // Stage-2 W3b (IG_NMERGE_T8_PREQ, default off): the same merged
        // [n0 + n1, in_dim] layout and segmented epilogue, but t in 3..=8 goes
        // through the one-weight-read preq8 body (each 34-byte block loaded
        // once and dotted against every activation row). Returns 1 on a
        // launch, 0 on a scope/geometry refusal, -1 on a failed launch.
        fn ig_q8_0_matmul_seg2_rows8(out0: *mut c_void, out1: *mut c_void, w: *const c_void, x: *const c_void, in_dim: u32, n0: u32, n1: u32, n_tok: u32) -> i32;
        fn ig_q8_0_matmul_seg2_rows8_preq(out0: *mut c_void, out1: *mut c_void, w: *const c_void, xq: *const c_void, xscale: *const c_void, in_dim: u32, n0: u32, n1: u32, n_tok: u32) -> i32;
        fn ig_rms_norm_quant_q8_0(out: *mut c_void, xq: *mut c_void, xscale: *mut c_void, x: *const c_void, w: *const c_void, n: u32, rows: u32, eps: f32) -> i32;
        fn ig_dsv4_q_head_rms_rope(q: *mut c_void, pos: *const c_void, rows: u32, n_head: u32, head_dim: u32, rot_dim: u32, eps: f32, n_ctx_orig: u32, freq_base: f32, freq_scale: f32, ext_factor: f32, attn_factor: f32, beta_fast: f32, beta_slow: f32) -> i32;
        fn ig_dsv4_v_rms_rope_fp8_f16(v: *mut c_void, k: *const c_void, w: *const c_void, pos: *const c_void, rows: u32, head_dim: u32, rot_dim: u32, eps: f32, n_ctx_orig: u32, freq_base: f32, freq_scale: f32, ext_factor: f32, attn_factor: f32, beta_fast: f32, beta_slow: f32, f16_round: u32) -> i32;
        fn ig_swiglu_quant_q8_0(out: *mut c_void, xq: *mut c_void, xscale: *mut c_void, gate: *const c_void, up: *const c_void, n: u32, rows: u32, clamp: f32, weight: f32, act_op: u32) -> i32;
        // Stage-1.4 catch-up (3): IG_FUSE_EW=1 merged entries (default off).
        fn ig_add_pack_bf16(out: *mut c_void, mirror: *mut c_void, a: *const c_void, b: *const c_void, n: u32) -> i32;
        fn ig_matmul_f32_mirror_bf16(out: *mut c_void, mirror: *mut c_void, w: *const c_void, x: *const c_void, in_dim: u32, out_dim: u32, n_tok: u32) -> i32;
        fn ig_unpack_rms_norm(out: *mut c_void, mirror: *mut c_void, x: *const c_void, w: *const c_void, n: u32, rows: u32, eps: f32) -> i32;
        fn ig_unpack_rms_norm_quant_q8_0(out: *mut c_void, xq: *mut c_void, xscale: *mut c_void, mirror: *mut c_void, x: *const c_void, w: *const c_void, n: u32, rows: u32, eps: f32) -> i32;
        fn ig_fuse_ew_selftest() -> i32;
        fn ig_wing23_fuse_selftest() -> i32;
        // Stage-2 S2a batch-lane launch merges (default off): the hc_pre
        // gather+GEMM+mirror entry, the multi-row q8_0 pre-quantized GEMV and
        // the in-process A/B gate for all three.
        fn ig_matmul_f32_gather_mirror_bf16(out: *mut c_void, mirror: *mut c_void, w: *const c_void, pool: *const c_void, slots: *const c_void, in_dim: u32, out_dim: u32, n_tok: u32) -> i32;
        fn ig_batch_fuse_selftest() -> i32;
        /// Stage-2 round-5 D1 (IG_NORMQ_FUSE=1, default off): on-device A/B of
        /// `ig_rms_norm_quant_q8_0` against `ig_rms_norm` + `ig_q8_0_quantize`
        /// over several shapes and the zero / tiny / single-spike edge rows,
        /// with negative controls; prints NORMQ_FUSE_SELFTEST_OK on success.
        fn ig_normq_fuse_selftest() -> i32;
        fn ig_dsv4_kv_store(dst: *mut c_void, src: *const c_void, head_dim: u32, kvq: u32, turbo: u32, pi: *const c_void) -> i32;
        fn ig_dsv4_kv_store_block(dst: *mut c_void, src: *const c_void, n_tok: u32, head_dim: u32, kvq: u32, turbo: u32, pi: *const c_void) -> i32;
        fn ig_paged_kv_store_bf16(dst: *mut c_void, src: *const c_void, head_dim: u32, seq: u32, pos: *const c_void, pos_idx: u32, n_swa: u32) -> i32;
        fn ig_paged_kv_store_bf16_block(dst: *mut c_void, src: *const c_void, n_rows: u32, head_dim: u32) -> i32;
        // Stage-2 S2a (IG_BATCH_FUSE_*=1, default off): batch-lane launch
        // merges. Each entry is bitwise-gated against the launches it
        // replaces by ig_batch_fuse_selftest (below).
        fn ig_paged_kv_store_bf16_rows(dst: *mut c_void, src: *const c_void, src_off: u64, head_dim: u32, seq: *const c_void, pos: *const c_void, pos_idx0: u32, n_swa: u32, n_rows: u32) -> i32;
    /// A2.10 5-4: fold the hoisted dense page-row prefix down to the rows the
    /// device indexer selected, in ascending logical order (the eager masked
    /// branch order), and rewrite sparse_topk_lens. In-graph safe (one launch,
    /// no host access); see dsv4_kernels.inc for the reference equivalence.
    fn ig_paged_row_mask_compact(row: *mut i32, allowed: *const c_void, dense_tab: *const i32, rows_dev: *const i32, cap: i32, swa: i32, topk: i32, lens: *mut i32, ctr: *mut c_void, threads: i32) -> i32;
        /// Cell-4 S1 (routing P1): merged topk-indices -> page-row write
        /// launch replacing the scatter + compact pair on the IG_ROUTE_P1=1
        /// lane; see cuda/routing_p1.cu for the bitwise equivalence contract.
        fn ig_route_p1_write(row: *mut i32, indices: *const c_void, dense_tab: *const i32, rows_dev: *const i32, cap: i32, swa: i32, topk: i32, top_k: i32, lens: *mut i32, ctr: *mut c_void) -> i32;
        /// Cell-4 S1: in-process on-device A/B selftest (scatter + compact vs
        /// the merged write, byte-compare of page row / lens / counters);
        /// see cuda/routing_p1.cu for the case list.
        fn ig_route_p1_selftest() -> i32;
        // Stage-2 P2b (IG_NORM_FUSE): fused QNormRope + KVRope + quant +
        // paged-insert kernel (cuda/fused_qknorm_rope.cu). Default off; the
        // default lane never calls these and stays byte-identical.
        fn ig_dsv4_norm_cos_sin_fill(tbl: *mut c_void, max_pos: u32, rot_dim: u32, n_ctx_orig: u32, freq_base: f32, freq_scale: f32, ext_factor: f32, attn_factor: f32, beta_fast: f32, beta_slow: f32) -> i32;
        fn ig_dsv4_fused_qnorm_rope_kv(q: *mut c_void, k: *const c_void, v: *mut c_void, w: *const c_void, ring: *mut c_void, swa: *mut c_void, pos: *const c_void, cos_sin: *const c_void, n_tok: u32, n_head: u32, eps: f32, kvq: u32, ring_row_bytes: u32, n_swa: u32, swa_window: u32) -> i32;
        fn ig_norm_fuse_selftest() -> i32;
        /// S-1 4a (default off, IG_PREFILL_PAGEROW_DEV): SWA half + tail
        /// padding of one per-token eager-prefill page row. Launched strictly
        /// after `ig_route_p1_write` on the same stream; reads that launch's
        /// published lens and pads from it. See cuda/routing_p1.cu.
        fn ig_pagerow_dev_swa(row: *mut i32, lens: *const i32, seq: i32, pos: i32, ring_cap: i32, swa: i32, topk: i32) -> i32;
        /// Round five (default off, IG_PREFILL_PAGEROW_DEV, batch lane): ONE
        /// `grid = b` launch writes the whole page table + lens of one attention
        /// call from the device block table prefix. Byte contract with
        /// `build_page_row_cap`; see cuda/routing_p1.cu.
        fn ig_pagerow_prefix_batch(rows: *mut i32, lens: *mut i32, blocks: *const i32, cnt: *const i32, pos: *const i32, b: i32, seq: i32, ring_cap: i32, swa: i32, topk: i32, blk_rows: i32) -> i32;
        /// A2.10 5-5: one-thread stream-ordered store of the live indexer width
        /// into a persistent device scalar (graph-hostile H2D replacement).
        fn ig_store_i32(dst: *mut i32, v: i32) -> i32;
        fn ig_dsv4_attention_block(out: *mut c_void, q: *const c_void, raw: *const c_void, n_ring: u32, n_swa: u32, pos0: u32, blk: *const c_void, comp: *const c_void, n_comp: u32, comp_cnt: *const c_void, sinks: *const c_void, n_head: u32, head_dim: u32, scale: f32, kvq: u32, turbo: u32, pi: *const c_void, t: u32) -> i32;
        fn ig_dsv4_sinkhorn(coef: *mut c_void, mix: *const c_void, scale: *const c_void, base: *const c_void, n_hc: u32, iters: u32, eps: f32, n_tok: u32) -> i32;
        fn ig_dsv4_hc_mix_dev(out: *mut c_void, streams: *const c_void, block: *const c_void, coef: *const c_void, st_off: u32, blk_off: i32, n_embd: u32, n_hc: u32, n_out: u32, n_tok: u32) -> i32;
        fn ig_dsv4_rms_norm_slot(out: *mut c_void, x: *const c_void, w: *const c_void, slots: *const c_void, n: u32, rows: u32, eps: f32) -> i32;
        fn ig_dsv4_hc_mix_dev_slot(out: *mut c_void, pool: *const c_void, block: *const c_void, coef: *const c_void, slots: *const c_void, st_off: u32, blk_off: i32, n_embd: u32, n_hc: u32, n_out: u32, n_tok: u32) -> i32;
        fn ig_dsv4_comp_step(state_kv: *mut c_void, state_sc: *mut c_void, cache_row: *mut c_void, bf16_row: *mut c_void, kv_cur: *const c_void, sc_cur: *const c_void, ape: *const c_void, norm: *const c_void, width: u32, head_dim: u32, ratio: u32, pos: u32, emit: u32, is_idx: u32, rms_eps: f32, n_rot: u32, n_ctx_orig: u32, freq_base: f32, freq_scale: f32, ext_factor: f32, attn_factor: f32, kvq: u32, turbo: u32, pi: *const c_void) -> i32;
        fn ig_dsv4_comp_step_run(state_kv: *mut c_void, state_sc: *mut c_void, cache: *mut c_void, bf16_base: *mut c_void, bf16_blocks: *const c_void, kv_cur: *const c_void, sc_cur: *const c_void, ape: *const c_void, norm: *const c_void, width: u32, head_dim: u32, ratio: u32, pos0: u32, t: u32, is_idx: u32, rms_eps: f32, n_rot: u32, n_ctx_orig: u32, freq_base: f32, freq_scale: f32, ext_factor: f32, attn_factor: f32, kvq: u32, turbo: u32, pi: *const c_void) -> i32;
        /// Round five (`IG_PREFILL_IDX_LAYER`): the layer's indexer runs in ONE
        /// launch, `grid = n_runs`, one block per `Dsv4IdxLayerDesc`.
        fn ig_dsv4_comp_step_layer(desc: *const c_void, n_runs: u32, ape: *const c_void, norm: *const c_void, width: u32, head_dim: u32, ratio: u32, is_idx: u32, rms_eps: f32, n_rot: u32, n_ctx_orig: u32, freq_base: f32, freq_scale: f32, ext_factor: f32, attn_factor: f32, kvq: u32, turbo: u32) -> i32;
        /// Round five: on-device bitwise A/B of the per-layer launch against the
        /// shipped per-run loop (same geometry, same inputs).
        fn ig_dsv4_idx_layer_selftest() -> i32;
        fn ig_dsv4_qrot_block(out: *mut c_void, q: *const c_void, pi_arr: *const c_void, n_head: u32, head_dim: u32, t: u32) -> i32;
        fn ig_dsv4_kv_store_decode(dst: *mut c_void, src: *const c_void, n_tok: u32, head_dim: u32, kvq: u32, turbo: u32, pi_arr: *const c_void) -> i32;
        fn ig_dsv4_comp_step_decode(desc: *const c_void, kv_base: *const c_void, sc_base: *const c_void, ape: *const c_void, norm: *const c_void, width: u32, head_dim: u32, ratio: u32, t: u32, is_idx: u32, rms_eps: f32, n_rot: u32, n_ctx_orig: u32, freq_base: f32, freq_scale: f32, ext_factor: f32, attn_factor: f32, kvq: u32, turbo: u32) -> i32;
        fn ig_dsv4_attention_decode(out: *mut c_void, desc: *const c_void, blk: *const c_void, n_swa: u32, sinks: *const c_void, n_head: u32, head_dim: u32, scale: f32, kvq: u32, turbo: u32, t: u32) -> i32;
        fn ig_dsv4_push_ring_block(desc: *const c_void, blk: *const c_void, head_dim: u32, kvq: u32, t: u32) -> i32;
        fn ig_dsv4_selftest() -> i32;
        /// Reset the shared selftest RNG so each test is order-independent.
        fn ig_selftest_reseed();
        fn ig_paged_kv_selftest() -> i32;
        fn ig_laguna_head_gate(x: *mut c_void, gate: *const c_void, n_tok: u32, n_head: u32, head_dim: u32) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn ig_rope_yarn_partial(x: *mut c_void, n_tok: u32, n_head: u32, head_dim: u32, rot_dim: u32, pos0: u32, freq_base: f32, freq_scale: f32, ext_factor: f32, attn_factor: f32, beta_fast: f32, beta_slow: f32, n_ctx_orig: u32) -> i32;
        fn ig_ring_scatter(ring: *mut c_void, src: *const c_void, pos: u32, cap: u32, n_rows: u32, row_elems: u32, ring_stride: u32, ring_off: u32) -> i32;
        fn ig_ring_gather(dst: *mut c_void, ring: *const c_void, start: u32, cap: u32, n_rows: u32, row_elems: u32) -> i32;
        fn ig_mla_kv_lora_rms_norm(out: *mut c_void, kv_raw: *const c_void, w: *const c_void, n_tok: u32, kv_raw_dim: u32, kv_lora_dim: u32, eps: f32) -> i32;
        fn ig_mla_store_compact_kv(kv_lora_cache: *mut c_void, k_rope_cache: *mut c_void, kv_norm: *const c_void, kv_raw: *const c_void, pos0: u32, n_tok: u32, cache_cap: u32, kv_raw_dim: u32, kv_lora_dim: u32, qk_rope: u32, kvq: u32) -> i32;
        fn ig_mla_store_compact_kv_584(dst: *mut c_void, kv_row: *const c_void, pos0: u32, n_tok: u32, cache_cap: u32, row_dim: u32, nope_dim: u32, rope_dim: u32, row_stride: u64) -> i32;
        fn ig_mla_fill_selected_range(selected: *mut c_void, n_tok: u32, pos0: u32, n_selected: u32, pad_row: u32) -> i32;
        fn ig_mla_qk_lowrank(qk_low: *mut c_void, q: *const c_void, k_b: *const c_void, n_tok: u32, n_head: u32, kv_lora_dim: u32, qk_nope: u32, qk_dim: u32) -> i32;
        fn ig_mla_attention(heads: *mut c_void, q: *const c_void, qk_low: *const c_void, kv_lora_cache: *const c_void, k_rope_cache: *const c_void, v_b: *const c_void, selected: *const c_void, n_tok: u32, n_selected: u32, cache_cap: u32, n_head: u32, kv_lora_dim: u32, qk_nope: u32, qk_rope: u32, value_dim: u32, n_ctx_orig: u32, freq_base: f32, freq_scale: f32, ext_factor: f32, attn_factor: f32, beta_fast: f32, beta_slow: f32, kq_mult: f32, kvq: u32) -> i32;
    }

    // M8-5 B-T4: link fallback for the no-CUDA sandbox. Under `ig_no_cuda`, build.rs builds no
    // .cu and does not link cudart, yet the wrapper functions of this `real` module still
    // reference cuda* / ig_bw_read symbols; when the sandbox needs to **link** (not just
    // check/test) a binary (e.g. the pure-host lanes `ig-ep8-smoke
    // --b200-prefill-split/--b200-tiered-mem`), these symbols must be defined. So
    // `#[no_mangle]` host stubs satisfy the symbols: they all return failure (unusable without
    // a GPU), and pure-host lanes never reach them; on a real B200 (not(ig_no_cuda)) the real
    // implementations from cudart/.cu take over and this section is excluded at compile time.
    // Signatures match the extern "C" declarations above one by one (at the ABI level matching
    // is by symbol name, so they must be identical).
    #[cfg(ig_no_cuda)]
    mod host_stubs {
        use std::ffi::{c_char, c_int, c_void};

        #[no_mangle]
        pub extern "C" fn cudaSetDevice(_dev: i32) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaGetDevice(dev: *mut i32) -> i32 {
            unsafe { *dev = 0 };
            0
        }
        #[no_mangle]
        pub extern "C" fn cudaGetDeviceCount(count: *mut i32) -> i32 {
            unsafe { *count = 0 };
            0
        }
        #[no_mangle]
        pub extern "C" fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32 {
            unsafe {
                *free = 0;
                *total = 0;
            }
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaDeviceGetAttribute(val: *mut i32, _attr: i32, _dev: i32) -> i32 {
            unsafe { *val = 0 };
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaDeviceCanAccessPeer(can: *mut i32, _dev: i32, _peer: i32) -> i32 {
            unsafe { *can = 0 };
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaDeviceEnablePeerAccess(_peer: i32, _flags: u32) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaGetErrorString(_err: i32) -> *const c_char {
            b"cuda unavailable (ig_no_cuda host stub)\0".as_ptr() as *const c_char
        }
        #[no_mangle]
        pub extern "C" fn cudaMalloc(_ptr: *mut *mut c_void, _bytes: usize) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaFree(_ptr: *mut c_void) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaHostAlloc(_ptr: *mut *mut c_void, _bytes: usize, _flags: u32) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaFreeHost(_ptr: *mut c_void) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaHostGetDevicePointer(
            _dev: *mut *mut c_void,
            _host: *mut c_void,
            _flags: u32,
        ) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaMemcpy(
            _dst: *mut c_void,
            _src: *const c_void,
            _bytes: usize,
            _kind: i32,
        ) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaMemset(_ptr: *mut c_void, _value: i32, _bytes: usize) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaDeviceSynchronize() -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaGetLastError() -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaGraphExecDestroy(_exec: *mut c_void) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaEventDestroy(_e: *mut c_void) -> i32 {
            1
        }
        // The timing-event surface (XTimeEvent: create / record / elapsed /
        // query / synchronize) must be linkable in the declarations-only lane:
        // the IG_PREFILL_STAGE_PROFILE instrument references it from the always
        // compiled batch-prefill path, so an unstubbed symbol would break the
        // CPU gate's link (not just its run). Every stub returns failure, which
        // the instrument reports as its named skip line.
        #[no_mangle]
        pub extern "C" fn cudaEventCreateWithFlags(_e: *mut *mut c_void, _flags: u32) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaEventRecord(_e: *mut c_void, _stream: *mut c_void) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaEventRecordWithFlags(_e: *mut c_void, _stream: *mut c_void, _flags: u32) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaProfilerStart() -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaProfilerStop() -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaEventElapsedTime(
            _ms: *mut f32,
            _start: *mut c_void,
            _end: *mut c_void,
        ) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaEventQuery(_e: *mut c_void) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaEventSynchronize(_e: *mut c_void) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaMemcpyAsync(
            _dst: *mut c_void,
            _src: *const c_void,
            _bytes: usize,
            _kind: i32,
            _stream: *mut c_void,
        ) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaMemcpyBatchAsync(
            _dsts: *const *mut c_void,
            _srcs: *const *const c_void,
            _sizes: *const usize,
            _count: usize,
            _attrs: *mut c_void,
            _attr_indices: *mut usize,
            _attr_count: usize,
            _stream: *mut c_void,
        ) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaMemsetAsync(
            _dst: *mut c_void,
            _val: i32,
            _bytes: usize,
            _stream: *mut c_void,
        ) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaStreamSynchronize(_stream: *mut c_void) -> i32 {
            1
        }
        // Stream/event creation is part of the declarations-only surface too: the
        // ig-engine lib test now links SideStream::new (the IG_ATTN_AUX_STREAM
        // plan constructs the handles in Model::load), so the symbol must exist
        // here. Failure is the honest answer with no device, and every caller
        // already treats it as a named error.
        #[no_mangle]
        pub extern "C" fn cudaStreamCreateWithFlags(
            _s: *mut *mut c_void,
            _flags: u32,
        ) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaStreamDestroy(_s: *mut c_void) -> i32 {
            1
        }
        // IG_ATTN_AUX_STREAM=1 launch-stream redirect: the declarations-only lane
        // must link the same surface, and with no device every redirect is a
        // no-op (nullptr = "no redirect"), which is exactly what the engine's
        // unarmed path expects.
        #[no_mangle]
        pub extern "C" fn ig_launch_stream_set(_s: *mut c_void) -> *mut c_void {
            std::ptr::null_mut()
        }
        #[no_mangle]
        pub extern "C" fn ig_launch_stream_get() -> *mut c_void {
            std::ptr::null_mut()
        }
        // IG_ATTN_AUX_STREAM=3 aux-lane selector: no device means no arena to
        // select, so the declarations-only lane keeps lane 0 (and the pre-
        // capture assertion above always reports covered).
        #[no_mangle]
        pub extern "C" fn ig_aux_lane_set(_lane: i32) {}
        #[no_mangle]
        pub extern "C" fn ig_aux_lane_get() -> i32 {
            0
        }
        // IG_ATTN_AUX_STREAM=1 pre-capture scratch assertion: with no device no
        // arena can be short (and no capture lane can run), so report covered;
        // the CUDA build's real implementation owns the check.
        #[no_mangle]
        pub extern "C" fn ig_preq_scratch_covers(_bytes: u64) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn ig_bw_read(_buf: *mut c_void, _bytes: u64, _sink: *mut c_void) -> i32 {
            1
        }
        // Decode lever B head GEMM (IG_HEAD_PREQ8_REPACK=1, default off): no
        // device, so the entry refuses (0 = keep the shipped launch, never -1,
        // which the wrapper would report as a failed launch) and the device gate
        // reports "not proven".
        #[no_mangle]
        pub extern "C" fn ig_q8_0_matmul_preq8_repacked(
            _out: *mut c_void,
            _w_qs: *const c_void,
            _w_sf: *const c_void,
            _xq: *const c_void,
            _xscale: *const c_void,
            _in_dim: u32,
            _out_dim: u32,
            _n_tok: u32,
        ) -> i32 {
            0
        }
        #[no_mangle]
        pub extern "C" fn ig_q8_0_preq8_repack_selftest() -> i32 {
            0
        }

        // DSV4-Pro serving (`inferground serve` with dsv4pro-serve links ig-engine's
        // worker): the remaining entries its wrappers reference. No device, so each
        // refuses (non-zero status, null handle); a CPU build never reaches them.
        #[no_mangle]
        pub extern "C" fn cudaDeviceGetStreamPriorityRange(least: *mut i32, greatest: *mut i32) -> i32 {
            unsafe {
                *least = 0;
                *greatest = 0;
            }
            1
        }
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub extern "C" fn cudaMemcpy2DAsync(
            _dst: *mut c_void, _dpitch: usize, _src: *const c_void, _spitch: usize,
            _width: usize, _height: usize, _kind: i32, _stream: *mut c_void,
        ) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaStreamCreateWithPriority(_s: *mut *mut c_void, _flags: u32, _priority: i32) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn cudaStreamWaitEvent(_stream: *mut c_void, _e: *mut c_void, _flags: u32) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn ig_add(_out: *mut c_void, _a: *const c_void, _b: *const c_void, _n: u32) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn ig_argmax_rows_finite(_out: *mut c_void, _x: *const c_void, _n: u32, _rows: u32) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn ig_argmax_rows_on_stream(
            _out: *mut c_void, _x: *const c_void, _n: u32, _rows: u32, _stream: *mut c_void,
        ) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn ig_capture_id(_stream: *mut c_void, _id: *mut u64) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn ig_capture_status(_stream: *mut c_void) -> i32 {
            1
        }
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub extern "C" fn ig_comp_prefill_reduction(
            _kv_score: *const c_void, _ape: *const c_void, _paged_kv: *mut c_void, _paged_score: *mut c_void,
            _block_table_kv: *const c_void, _block_table_score: *const c_void, _output: *mut c_void,
            _kv_lens: *const c_void, _start_pos: *const c_void, _cu_seq_lens: *const c_void,
            _cu_kv_comp: *const c_void, _batch_size: i32, _page_size: i32, _max_blocks: i32, _head_dim: i32,
            _compress_ratio: i32, _max_outputs: i32, _kv_score_elem_bytes: i32, _state_elem_bytes: i32,
            _out_elem_bytes: i32,
        ) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn ig_copy_segs_on_stream(_segs: *const c_void, _n: i32, _stream: *mut c_void) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn ig_fill_row_tail(_x: *mut c_void, _rows: u32, _row_w: u32, _keep: u32, _v: f32) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn ig_fmha_create(_dtype_q: i32, _dtype_k: i32, _dtype_v: i32, _dtype_out: i32) -> *mut c_void {
            std::ptr::null_mut()
        }
        #[no_mangle]
        pub extern "C" fn ig_matmul_f32(
            _out: *mut c_void, _w: *const c_void, _x: *const c_void, _in_dim: u32, _out_dim: u32, _n_tok: u32,
        ) -> i32 {
            1
        }
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub extern "C" fn ig_mhc_post_on_stream(
            _out: *mut c_void, _x: *const c_void, _residual: *const c_void, _post_layer_mix: *const c_void,
            _comb_res_mix: *const c_void, _total_tokens: i64, _h: i64, _stream: *mut c_void,
        ) -> i32 {
            1
        }
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub extern "C" fn ig_mhc_pre_big_fuse_prenorm(
            _post_mix: *mut c_void, _comb_mix: *mut c_void, _layer_input: *mut c_void, _dot_mix: *const c_void,
            _residual: *const c_void, _mhc_scale: *const c_void, _mhc_base: *const c_void, _total_tokens: i64,
            _h: i64, _rms_eps: f64, _mhc_pre_eps: f64, _mhc_sinkhorn_eps: f64, _mhc_post_mult_value: f64,
            _sinkhorn_repeat: i64, _block_size: i64,
        ) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn ig_moe_slot_sum(
            _out: *mut c_void, _partial: *const c_void, _out_dim: u32, _n_used: u32, _n_tok: u32,
        ) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn ig_pro_b32_future_tokens(
            _out: *mut c_void, _pairs: *const c_void, _rows: u32, _stream: *mut c_void,
        ) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn ig_pro_head_argmax_on_stream(
            _out: *mut c_void, _shards: *const c_void, _global_rows: u32, _row_offset: u32, _local_rows: u32,
            _stream: *mut c_void,
        ) -> i32 {
            1
        }
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub extern "C" fn ig_swiglu_rows(
            _out: *mut c_void, _gate: *const c_void, _up: *const c_void, _weight: *const c_void, _dim: u32,
            _n_rows: u32, _clamp: f32, _act_op: u32,
        ) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn ig_unpack_bf16(_out: *mut c_void, _inp: *const c_void, _n: u32) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn ig_pack_bf16(_out: *mut c_void, _inp: *const c_void, _n: u32) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn ig_copy_segs(_segs: *const c_void, _n: i32) -> i32 {
            1
        }
        #[no_mangle]
        pub extern "C" fn ig_rms_norm(
            _out: *mut c_void, _x: *const c_void, _w: *const c_void, _n: u32, _rows: u32, _eps: f32,
        ) -> i32 {
            1
        }
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub extern "C" fn ig_mhc_post(
            _out: *mut c_void, _x: *const c_void, _residual: *const c_void, _post_layer_mix: *const c_void,
            _comb_res_mix: *const c_void, _total_tokens: i64, _h: i64,
        ) -> i32 {
            1
        }
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub extern "C" fn ig_swiglu(
            _out: *mut c_void, _gate: *const c_void, _up: *const c_void, _n: u32, _clamp: f32, _weight: f32,
            _act_op: u32,
        ) -> i32 {
            1
        }
        #[allow(dead_code)]
        fn _sig_types(_: c_int) {}
    }

    /// RoPE/YaRN configuration for the MLA family. GLM-5.2 ships
    /// ext_factor 0 (yarn off) but the parameters ride along.
    #[derive(Debug, Clone, Copy)]
    pub struct RopeCfg {
        pub n_ctx_orig: u32,
        pub freq_base: f32,
        pub freq_scale: f32,
        pub ext_factor: f32,
        pub attn_factor: f32,
        pub beta_fast: f32,
        pub beta_slow: f32,
        /// deepseek2 YaRN mscale^2, multiplied into the attention softmax
        /// scale (kq_scale = kq_mult / sqrt(qk_dim)); 1.0 = plain.
        pub kq_mult: f32,
    }

    fn check(ret: i32, op: &'static str) -> Result {
        if ret != 0 {
            Ok(())
        } else {
            Err(Error(op))
        }
    }

    fn check_rt(ret: i32, op: &'static str) -> Result {
        if ret == 0 {
            Ok(())
        } else {
            // Include the CUDA error code and description (cudaGetErrorString) to help locate
            // IPC/device failures -- previously only the operation name was returned, and the
            // concrete failure reason of `cudaIpcOpenMemHandle` was completely invisible.
            let s = unsafe { std::ffi::CStr::from_ptr(cudaGetErrorString(ret)) }
                .to_string_lossy()
                .into_owned();
            let msg = format!("{op} (cudaError {ret}: {s})");
            Err(Error(Box::leak(msg.into_boxed_str())))
        }
    }

    /// An owned device-visible allocation: VRAM (cudaMalloc) or mapped
    /// pinned host memory (weights too big for VRAM, read zero-copy over
    /// PCIe - ds4's trick for GLM-class backbones). Byte-oriented; callers
    /// track element layout themselves.
    pub struct DeviceBuf {
        ptr: *mut c_void,
        host: *mut c_void, // null for VRAM allocations
        bytes: usize,
        /// CUDA device the VRAM lives on (-1 for pinned host memory).
        dev: i32,
        /// Whether this buffer owns `ptr` (cudaFree on drop). Views over
        /// foreign device memory (e.g. a peer's symmetric allocation) set
        /// this false so drop does not free memory the owner manages.
        owned: bool,
    }

    unsafe impl Send for DeviceBuf {}

    const ATTR_CC_MAJOR: i32 = 75;
    const ATTR_CC_MINOR: i32 = 76;

    /// Raw probe used during device selection (must not route through
    /// set_device - Once re-entrancy). Best-of-3 pinned 64MB H2D, GB/s.
    fn raw_h2d_probe(dev: i32) -> f64 {
        const MB64: usize = 64 << 20;
        if unsafe { cudaSetDevice(dev) } != 0 {
            return 0.0;
        }
        let mut host = std::ptr::null_mut();
        let mut dst = std::ptr::null_mut();
        if unsafe { cudaHostAlloc(&mut host, MB64, 0) } != 0 {
            return 0.0;
        }
        if unsafe { cudaMalloc(&mut dst, MB64) } != 0 {
            unsafe { cudaFreeHost(host) };
            return 0.0;
        }
        let mut best = 0f64;
        for _ in 0..3 {
            let t = std::time::Instant::now();
            if unsafe { cudaMemcpy(dst, host, MB64, H2D) } == 0 {
                best = best.max(MB64 as f64 / 1e9 / t.elapsed().as_secs_f64());
            }
        }
        unsafe {
            cudaFree(dst);
            cudaFreeHost(host);
        }
        best
    }

    /// Pick the primary GPU once, before the first allocation.
    ///
    /// CUDA's default device is index 0 under its own "fastest first" ordering,
    /// which is NOT PCI bus order and does not agree with nvidia-smi. Worse,
    /// static rankings lie about what matters: expert streaming is H2D-bound,
    /// and substrate's 4060 Ti sits in a slot that trains PCIe x1 (0.8 GB/s vs
    /// the 5060 Ti's 28.8) - a compute-capability heuristic can't see that, and
    /// neither can lspci at idle. So MEASURE: probe H2D bandwidth per device
    /// and take the fastest link (~100ms/device at startup, tie-break by
    /// compute capability). IG_GPU overrides with a CUDA device index.
    /// The primary (stream) device ensure_device picked; get_device()
    /// drifts with per-layer set_device calls, this does not.
    static PRIMARY_DEV: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

    /// The measured-best primary device chosen at startup. Unlike
    /// get_device() this is stable across the engine's per-layer device
    /// switching, so late allocations (draft models, probes) can pin
    /// themselves back to the fast card.
    pub fn primary_device() -> i32 {
        ensure_device();
        PRIMARY_DEV.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Default-ON env flag: unset or any value but "0" means on. Both TP
    /// hop levers (IG_P2P, IG_TP_BF16) measured strictly faster
    /// (11.15 -> 10.12s on the 7.4k TP prefill) and p2p self-detects
    /// driver support, so opt-OUT is the safe polarity.
    fn env_on(name: &str) -> bool {
        std::env::var(name).map_or(true, |v| v != "0")
    }

    /// P2P's effective default: ON, EXCEPT when the two-lane prefill
    /// pipe is armed. The patched consumer-P2P kernel module faults
    /// (libcuda SIGSEGV in cuStreamWaitEvent) when replayed decode
    /// graphs carrying peer copies mix with the pipe's event/alloc
    /// churn - the repro needs p2p+bf16+graphs+MTP+growing prompts
    /// together (2026-08-23). Under the pipe p2p measured ZERO prefill
    /// win (hops hide behind the other lane), so off is free. An
    /// explicit IG_P2P=1 still forces it on.
    fn p2p_on() -> bool {
        match std::env::var("IG_P2P") {
            Ok(v) => v != "0",
            Err(_) => std::env::var("IG_PIPE").ok().as_deref() != Some("1"),
        }
    }

    /// Whether peer access was ACTUALLY enabled for at least one
    /// cross-device pair at startup (set in [`ensure_device`]).
    /// The batched copy kernel dereferences peer UVA pointers directly,
    /// which is only legal with peer access; the single-segment
    /// `cudaMemcpyAsync` path (see [`copy_across_async_at`]) works
    /// without it, so the batched path must be gated on this.
    static PEER_ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    /// Whether the batched cross-device copy path ([`copy_across_async_batched`])
    /// is usable: peer access requested (default) AND actually established.
    pub fn peer_copy_ok() -> bool {
        p2p_on() && PEER_ENABLED.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn ensure_device() {
        use std::sync::Once;
        static ONCE: Once = Once::new();
        ONCE.call_once(|| {
            let pick = std::env::var("IG_GPU").ok().and_then(|s| s.trim().parse::<i32>().ok());
            let mut probed = 0.0;
            let dev = pick.unwrap_or_else(|| {
                let mut n = 0;
                if unsafe { cudaGetDeviceCount(&mut n) } != 0 || n <= 1 {
                    return 0;
                }
                let cc = |d: i32| -> i32 {
                    let (mut maj, mut min) = (0, 0);
                    unsafe {
                        cudaDeviceGetAttribute(&mut maj, ATTR_CC_MAJOR, d);
                        cudaDeviceGetAttribute(&mut min, ATTR_CC_MINOR, d);
                    }
                    maj * 10 + min
                };
                let best = (0..n)
                    .map(|d| (d, raw_h2d_probe(d)))
                    .max_by(|a, b| {
                        a.1.partial_cmp(&b.1)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| cc(a.0).cmp(&cc(b.0)))
                            .then_with(|| b.0.cmp(&a.0))
                    })
                    .unwrap_or((0, 0.0));
                probed = best.1;
                best.0
            });
            PRIMARY_DEV.store(dev, std::sync::atomic::Ordering::Relaxed);
            // P2P on by default (IG_P2P=0 disables): establish peer
            // access HERE, inside the same
            // once-block that picks the device, i.e. before a single
            // DeviceBuf exists. Enabling it later (from TpLink::new, after
            // the weight pool is allocated) surfaced as a failing kernel
            // launch two calls downstream, which is what a deferred CUDA
            // error looks like. Consumer cards report can-access only with
            // a patched driver; where they do not, this is a no-op.
            if p2p_on() {
                let mut n = 0;
                unsafe { cudaGetDeviceCount(&mut n) };
                let mut pairs = 0;
                for a in 0..n {
                    if unsafe { cudaSetDevice(a) } != 0 {
                        continue;
                    }
                    for b in 0..n {
                        if a == b {
                            continue;
                        }
                        let mut can = 0;
                        unsafe { cudaDeviceCanAccessPeer(&mut can, a, b) };
                        if can != 1 {
                            continue;
                        }
                        let e = unsafe { cudaDeviceEnablePeerAccess(b, 0) };
                        // 704 = cudaErrorPeerAccessAlreadyEnabled: enabling
                        // is symmetric, so the a->b and b->a loop iterations
                        // collide on the second one. Treat as success, but
                        // clear the sticky runtime error state - otherwise a
                        // later cudaGetLastError() (kernel launch checks)
                        // reports this stale 704 as a spurious failure.
                        if e == 0 || e == 704 {
                            if e == 704 {
                                unsafe { cudaGetLastError() };
                            }
                            pairs += 1;
                        }
                    }
                }
                if pairs > 0 && std::env::var_os("IG_QUIET").is_none() {
                    eprintln!("ds: p2p peer access enabled on {pairs} ordered pair(s)");
                }
                PEER_ENABLED.store(pairs > 0, std::sync::atomic::Ordering::Relaxed);
            }
            if unsafe { cudaSetDevice(dev) } != 0 {
                eprintln!("ds: cudaSetDevice({dev}) failed, falling back to CUDA default");
            } else if std::env::var_os("IG_QUIET").is_none() {
                if probed > 0.0 {
                    eprintln!("ds: using CUDA device {dev} ({probed:.1} GB/s H2D measured)");
                } else {
                    eprintln!("ds: using CUDA device {dev}");
                }
            }
        });
    }

    /// Switch the calling thread's current CUDA device. Kernel wrappers
    /// launch on whatever device is current; the engine brackets its
    /// attn-GPU segments with this.
    pub fn set_device(dev: i32) -> Result {
        ensure_device();
        check_rt(unsafe { cudaSetDevice(dev) }, "cudaSetDevice")
    }

    pub fn get_device() -> i32 {
        let mut d = 0;
        unsafe { cudaGetDevice(&mut d) };
        d
    }

    pub fn device_count() -> i32 {
        let mut n = 0;
        unsafe { cudaGetDeviceCount(&mut n) };
        n
    }

    /// Measured VRAM bandwidth of `dev` in GB/s: a 64MB on-card D2D copy
    /// (reads + writes VRAM, so ~2x the copy rate; reported as copy rate
    /// x2). H2D probes measure the PCIe LINK, which is the wrong axis
    /// for placing dense-resident weights - those are read from the
    /// card's own VRAM every token. Measured, not derived: the
    /// memoryClockRate attribute is deprecated and reads 0 on Blackwell,
    /// which silently tied a 448GB/s card with a 288GB/s one. Restores
    /// the current device; returns 0.0 on any probe failure so a broken
    /// card ranks last instead of erroring placement.
    pub fn vram_bandwidth(dev: i32) -> f64 {
        // 512MB, not 64MB: Ada/Blackwell L2 runs to 32MB, so a 64MB
        // buffer is served largely from cache and every card reports the
        // same ~390 GB/s regardless of its actual DRAM rate. Sized to
        // dwarf any L2 on this generation.
        const MB64: usize = 512 << 20;
        let cur = get_device();
        if set_device(dev).is_err() {
            return 0.0;
        }
        let mut a = std::ptr::null_mut();
        let mut b = std::ptr::null_mut();
        let mut best = 0f64;
        if unsafe { cudaMalloc(&mut a, MB64) } == 0 {
            if unsafe { cudaMalloc(&mut b, 16) } == 0 {
                // one warmup, then best of 3 timed streaming reads
                unsafe { ig_bw_read(a, MB64 as u64, b) };
                unsafe { cudaDeviceSynchronize() };
                for _ in 0..3 {
                    let t = std::time::Instant::now();
                    if unsafe { ig_bw_read(a, MB64 as u64, b) } != 0
                        && unsafe { cudaDeviceSynchronize() } == 0
                    {
                        best = best.max(MB64 as f64 / 1e9 / t.elapsed().as_secs_f64());
                    }
                }
                unsafe { cudaFree(b) };
            }
            unsafe { cudaFree(a) };
        }
        let _ = set_device(cur);
        best
    }

    /// Raw NVLink / peer bandwidth from `src` to `dst` in GB/s: best-of-3
    /// 256MB device-to-device copies through the direct peer path
    /// (cudaMemcpy D2D across cards with `cudaDeviceCanAccessPeer`).
    /// Returns 0.0 when no direct peer link exists - a PCIe-staged copy is
    /// NOT the link the multi-GPU plan would use (B-plan routes activations
    /// over NVLink), so it is reported as absent rather than measured.
    /// Enables peer access on demand (704 = already enabled), restores the
    /// caller's current device. M3-1a: the NVLink axis of the bandwidth
    /// survey that sizes which experts get replicated vs. remotely read.
    pub fn raw_p2p_probe(src: i32, dst: i32) -> f64 {
        const MB: usize = 256 << 20;
        if src == dst {
            return 0.0;
        }
        let mut can = 0;
        if unsafe { cudaDeviceCanAccessPeer(&mut can, src, dst) } != 0 || can != 1 {
            return 0.0;
        }
        let cur = get_device();
        let mut a = std::ptr::null_mut();
        let mut b = std::ptr::null_mut();
        let mut best = 0f64;
        unsafe {
            if cudaSetDevice(src) != 0 || cudaMalloc(&mut a, MB) != 0 {
                let _ = set_device(cur);
                return 0.0;
            }
            if cudaSetDevice(dst) != 0 || cudaMalloc(&mut b, MB) != 0 {
                cudaFree(a);
                let _ = set_device(cur);
                return 0.0;
            }
            // dst must be able to READ src's allocation for the D2D copy:
            // enable peer access on the current (dst) device.
            let e = cudaDeviceEnablePeerAccess(src, 0);
            if e != 0 && e != 704 {
                cudaFree(a);
                cudaFree(b);
                let _ = set_device(cur);
                return 0.0;
            }
            // 704 = already enabled (symmetry of peer access): clear the
            // sticky error state so subsequent kernel-launch checks don't
            // pick up this stale 704 as a spurious failure.
            if e == 704 {
                cudaGetLastError();
            }
            // Cold-warm the DMA path once, then best-of-3 timed. The
            // timed copy must be SYNCHRONIZED before reading the clock:
            // with per-thread default streams a cross-device cudaMemcpy
            // returns at launch, and without a sync the elapsed time is
            // ~9us of launch overhead - the probe then reports ~30 TB/s
            // for an NVLink that physically moves 256MB in ~0.3ms.
            cudaMemcpy(b, a, MB, D2D);
            cudaDeviceSynchronize();
            for _ in 0..3 {
                let t = std::time::Instant::now();
                if cudaMemcpy(b, a, MB, D2D) == 0 && cudaDeviceSynchronize() == 0 {
                    best = best.max(MB as f64 / 1e9 / t.elapsed().as_secs_f64());
                }
            }
            cudaFree(a);
            cudaFree(b);
            let _ = set_device(cur);
        }
        best
    }

    /// Startup bandwidth survey (GB/s) the multi-GPU plan sizes against:
    /// the three axes that decide what runs where - per-device H2D link
    /// (host staging cost), per-device HBM copy rate (resident weights),
    /// and the NxN NVLink / peer matrix (cross-card activation moves).
    /// Off-diagonal `p2p` = 0 means "no direct peer path". `p2p[a][a]` is
    /// 0 by definition. Everything is measured, never label-derived.
    pub struct BandwidthTable {
        /// per-device host->device link rate, GB/s
        pub h2d: Vec<f64>,
        /// per-device on-card HBM copy rate, GB/s
        pub hbm: Vec<f64>,
        /// NxN peer copy rate, GB/s; 0 = no direct peer link
        pub p2p: Vec<Vec<f64>>,
    }

    impl BandwidthTable {
        /// Probe every device once: H2D via `h2d_bandwidth`, HBM via
        /// `vram_bandwidth`, NVLink via `raw_p2p_probe` (both directions).
        /// One-time cost ~n(n+1) short copies - a few hundred ms on 8 cards.
        pub fn survey() -> BandwidthTable {
            let n = device_count() as usize;
            let h2d = (0..n).map(|d| h2d_bandwidth(d as i32).unwrap_or(0.0)).collect();
            let hbm = (0..n).map(|d| vram_bandwidth(d as i32)).collect();
            let mut p2p = vec![vec![0f64; n]; n];
            for a in 0..n {
                for b in 0..n {
                    if a != b {
                        p2p[a][b] = raw_p2p_probe(a as i32, b as i32);
                    }
                }
            }
            BandwidthTable { h2d, hbm, p2p }
        }

        /// Render the three tables to one compact block: per-device H2D/HBM
        /// columns plus the NxN NVLink matrix (0 = no direct peer path).
        pub fn print(&self) {
            if std::env::var_os("IG_QUIET").is_some() {
                return;
            }
            let n = self.h2d.len();
            println!("ds: bandwidth table (GB/s, measured)");
            let mut line = String::from("  H2D:");
            for (d, b) in self.h2d.iter().enumerate() {
                line.push_str(&format!("  d{d}={b:.0}"));
            }
            println!("{line}");
            let mut line = String::from("  HBM:");
            for (d, b) in self.hbm.iter().enumerate() {
                line.push_str(&format!("  d{d}={b:.0}"));
            }
            println!("{line}");
            println!("  NVLink (src x dst, 0 = no direct peer):");
            let mut head = String::from("       ");
            for d in 0..n {
                head.push_str(&format!("{d:>6}"));
            }
            println!("{head}");
            for a in 0..n {
                let mut row = format!("  d{a}   ");
                for b in 0..n {
                    row.push_str(&format!("{:>6.0}", self.p2p[a][b]));
                }
                println!("{row}");
            }
        }
    }

    /// Measured H2D bandwidth to `dev` in GB/s (pinned 64MB, best of 3).
    /// Labels lie - a Gen5 device can train at Gen1, an x8 slot can run x1 -
    /// so role assignment trusts measurements only. Restores the device.
    pub fn h2d_bandwidth(dev: i32) -> Result<f64> {
        const MB64: usize = 64 << 20;
        let cur = get_device();
        set_device(dev)?;
        let mut host = std::ptr::null_mut();
        let mut dst = std::ptr::null_mut();
        check_rt(unsafe { cudaHostAlloc(&mut host, MB64, 0) }, "probe host alloc")?;
        if let Err(e) = check_rt(unsafe { cudaMalloc(&mut dst, MB64) }, "probe dev alloc") {
            unsafe { cudaFreeHost(host) };
            set_device(cur)?;
            return Err(e);
        }
        let mut best = 0f64;
        for _ in 0..3 {
            let t = std::time::Instant::now();
            let r = unsafe { cudaMemcpy(dst, host, MB64, H2D) };
            if r == 0 {
                best = best.max(MB64 as f64 / 1e9 / t.elapsed().as_secs_f64());
            }
        }
        unsafe {
            cudaFree(dst);
            cudaFreeHost(host);
        }
        set_device(cur)?;
        Ok(best)
    }

    /// True on unified-memory systems (GB10/DGX Spark, Jetson: GPU and CPU
    /// share one physical pool), where pinned host memory reads at full
    /// device speed and H2D staging is pure waste. Uses the `integrated`
    /// attribute - NOT pageableMemoryAccess, which HMM also reports on
    /// discrete x86 boxes where zero-copy would be a 50x regression.
    /// IG_UNIFIED=1/0 overrides detection either way.
    pub fn unified_memory() -> bool {
        match std::env::var("IG_UNIFIED").ok().as_deref() {
            Some("1") => return true,
            Some("0") => return false,
            _ => {}
        }
        ensure_device();
        const ATTR_INTEGRATED: i32 = 18;
        let mut v = 0;
        unsafe { cudaDeviceGetAttribute(&mut v, ATTR_INTEGRATED, get_device()) };
        v == 1
    }

    /// (free, total) VRAM in bytes on `dev`. Restores the current device.
    pub fn mem_info(dev: i32) -> Result<(usize, usize)> {
        let cur = get_device();
        set_device(dev)?;
        let (mut free, mut total) = (0usize, 0usize);
        let started = alloc_trace::start();
        let r = check_rt(unsafe { cudaMemGetInfo(&mut free, &mut total) }, "cudaMemGetInfo");
        alloc_trace::record(started, "meminfo", 0);
        set_device(cur)?;
        r?;
        Ok((free, total))
    }

    /// Per-device free-VRAM budget for WEIGHT uploads (DeviceBuf::from_bytes
    /// callers only). i64::MAX = untracked; 0 = pin everything new.
    static WEIGHT_BUDGET: [std::sync::atomic::AtomicI64; 16] =
        [const { std::sync::atomic::AtomicI64::new(i64::MAX) }; 16];

    /// Cap weight VRAM on `dev` at `bytes` (engine passes free minus the
    /// 3GiB state reserve for KV/activations/scratch/graph pools);
    /// from_bytes
    /// spends it and spills the overflow to pinned host RAM.
    pub fn set_weight_vram_budget(dev: i32, bytes: i64) {
        WEIGHT_BUDGET[dev as usize].store(bytes.clamp(0, i64::MAX), std::sync::atomic::Ordering::Relaxed);
    }

    /// R2b-2b-2: **read-only accounting** of where `from_bytes` uploads go (per device,
    /// cumulative bytes).
    ///
    /// **Why it is needed**: when the GPU is full, `from_bytes` **silently** falls back to
    /// `weight_pinned` (mapped pinned host, every token goes over PCIe) -- the comment itself
    /// says it "degrades to host residency instead of a fatal cudaMalloc". So the failure mode
    /// is **not OOM but a silent performance collapse**, which is more dangerous than a
    /// failure. The device-outer re-upload therefore takes snapshot deltas before and after
    /// each GPU's upload and **asserts that no fallback happened on that GPU**.
    ///
    /// **Scope**: only `from_bytes` (the weight path) is counted. `upload_attn` goes through
    /// `alloc`/`alloc_pinned`, where small tensors being pinned is **by design**
    /// (`no_budget=0`) => not counted (otherwise it would raise false alarms).
    static VRAM_UPLOAD_BYTES: [std::sync::atomic::AtomicU64; 16] =
        [const { std::sync::atomic::AtomicU64::new(0) }; 16];
    static PINNED_UPLOAD_BYTES: [std::sync::atomic::AtomicU64; 16] =
        [const { std::sync::atomic::AtomicU64::new(0) }; 16];

    /// Read-only: cumulative `(vram_bytes, pinned_bytes)` (per device). Callers use
    /// **before/after snapshot deltas** to decide whether a GPU had a pinned fallback; no reset
    /// interface is needed.
    pub fn upload_bytes(dev: i32) -> (u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        (
            VRAM_UPLOAD_BYTES[dev as usize].load(Relaxed),
            PINNED_UPLOAD_BYTES[dev as usize].load(Relaxed),
        )
    }

    impl DeviceBuf {
        pub fn alloc(bytes: usize) -> Result<Self> {
            ensure_device();
            // A2.10 5-3 P0-5: device allocation inside the recorded region is
            // graph-hostile; fail loud instead of the raw cudaMalloc error, so
            // the histogram names the category and the graph is abandoned.
            ep_capture_guard::refuse(ep_capture_guard::CAT_ALLOC, "DeviceBuf::alloc (cudaMalloc)")?;
            // Inside a scope the block is the request's pool class (the exact size unless
            // `IG_POOL_SIZE_CLASSES=1`); outside, the exact size.
            let block = device_pool::block_bytes(bytes.max(1));
            if let Some(ptr) = device_pool::take(get_device(), block) {
                return Ok(DeviceBuf { ptr, host: std::ptr::null_mut(), bytes, dev: get_device(), owned: true });
            }
            let mut ptr = std::ptr::null_mut();
            let started = alloc_trace::start();
            if let Err(e) = check_rt(unsafe { cudaMalloc(&mut ptr, block) }, "cudaMalloc") {
                eprintln!(
                    "ds: cudaMalloc({:.2} GB) failed on device {}",
                    block as f64 / 1e9,
                    get_device()
                );
                return Err(e);
            }
            alloc_trace::record(started, "malloc", block);
            device_pool::adopt(get_device(), block, ptr);
            Ok(DeviceBuf { ptr, host: std::ptr::null_mut(), bytes, dev: get_device(), owned: true })
        }

        /// Mapped pinned host memory; `ptr()` is device-visible. With UVA
        /// (64-bit Linux) the pointer is valid on every device.
        pub fn alloc_pinned(bytes: usize) -> Result<Self> {
            ensure_device();
            ep_capture_guard::refuse(ep_capture_guard::CAT_ALLOC, "DeviceBuf::alloc_pinned")?;
            // PORTABLE matters on multi-GPU: without it the allocation is
            // only registered in the context that made it, so another
            // device copying out of the same host buffer is undefined.
            // The TP staging buffer is allocated on card A and read by an
            // H2D on card B, and the missing flag corrupted it
            // deterministically - byte 0 survived while the middle of a
            // 20KB transfer came back wrong, which is what made tensor
            // parallel emit wrong tokens.
            const PORTABLE: u32 = 1; // cudaHostAllocPortable
            const MAPPED: u32 = 2; // cudaHostAllocMapped
            let mut host = std::ptr::null_mut();
            check_rt(unsafe { cudaHostAlloc(&mut host, bytes.max(1), PORTABLE | MAPPED) }, "cudaHostAlloc")?;
            let mut dev = std::ptr::null_mut();
            check_rt(unsafe { cudaHostGetDevicePointer(&mut dev, host, 0) }, "cudaHostGetDevicePointer")?;
            Ok(DeviceBuf { ptr: dev, host, bytes, dev: -1, owned: true })
        }

        pub fn from_bytes(data: &[u8]) -> Result<Self> {
            // Weights only (every engine caller is a load-time weight).
            // VRAM while the device's weight budget lasts, then mapped
            // pinned host memory - zero-copy PCIe reads, the same path
            // budgeted Mla/dsv4 attn weights already take every token.
            // Activations and KV never come through here, so a full card
            // degrades to host residency instead of a fatal cudaMalloc.
            let dev = get_device();
            use std::sync::atomic::Ordering;
            let mut b = if WEIGHT_BUDGET[dev as usize].load(Ordering::Relaxed) >= data.len() as i64 {
                match Self::alloc(data.len()) {
                    Ok(b) => {
                        WEIGHT_BUDGET[dev as usize].fetch_sub(data.len() as i64, Ordering::Relaxed);
                        b
                    }
                    Err(_) => Self::weight_pinned(data)?,
                }
            } else {
                Self::weight_pinned(data)?
            };
            // R2b-2b-2: account the destination (`dev < 0` => pinned host; see upload_bytes).
            {
                use std::sync::atomic::Ordering::Relaxed as R;
                let n = data.len() as u64;
                if b.dev < 0 {
                    PINNED_UPLOAD_BYTES[dev as usize].fetch_add(n, R);
                } else {
                    VRAM_UPLOAD_BYTES[dev as usize].fetch_add(n, R);
                }
            }
            b.write(0, data)?;
            Ok(b)
        }

        fn weight_pinned(data: &[u8]) -> Result<Self> {
            let dev = get_device();
            use std::sync::atomic::Ordering;
            if WEIGHT_BUDGET[dev as usize].swap(0, Ordering::Relaxed) != 0 {
                eprintln!(
                    "ds: weights exceed VRAM on device {dev} - overflow resident in pinned host RAM (zero-copy PCIe reads)"
                );
            }
            let mut b = Self::alloc_pinned(data.len())?;
            b.write(0, data)?;
            Ok(b)
        }

        pub fn from_f32(data: &[f32]) -> Result<Self> {
            Self::from_bytes(as_bytes(data))
        }

        /// Non-owning read-only view over foreign device memory (`ptr` lives
        /// on the current device). Only `ptr()`/`ptr_at()` are valid; drop
        /// does NOT free `ptr` (the owner — e.g. a CUDA IPC-mapped peer
        /// allocation — manages it). Used to feed a `quantize_q8_k`
        /// reading directly from a peer's device buffer
        /// without a D2D copy.
        pub fn from_dev_ptr(ptr: *mut c_void, bytes: usize) -> Self {
            DeviceBuf { ptr, host: std::ptr::null_mut(), bytes, dev: get_device(), owned: false }
        }

        pub fn bytes(&self) -> usize {
            self.bytes
        }

        /// The device this buffer lives on — for an allocated buffer the
        /// device current at `alloc` time, for a `from_dev_ptr` view the
        /// device current when the view was created. The N1-S8 resident-hook
        /// glue uses it to queue the gather-join event waits on the engine's
        /// primary stream.
        pub fn device(&self) -> i32 {
            self.dev
        }

        pub fn is_pinned(&self) -> bool {
            !self.host.is_null()
        }

        pub fn ptr(&self) -> *const c_void {
            self.ptr
        }

        pub fn ptr_mut(&mut self) -> *mut c_void {
            self.ptr
        }

        /// Device pointer at a byte offset (for slab arenas).
        pub fn ptr_at(&self, off: usize) -> *const c_void {
            debug_assert!(off <= self.bytes);
            unsafe { (self.ptr as *const u8).add(off) as *const c_void }
        }

        /// Mutable device pointer at a byte offset (for slab arenas).
        pub fn ptr_mut_at(&mut self, off: usize) -> *mut c_void {
            debug_assert!(off <= self.bytes);
            unsafe { (self.ptr as *mut u8).add(off) as *mut c_void }
        }

        /// k2v5 single-stream topology (settled in k2v5dbg9 + the llama.cpp ggml-backend
        /// protocol): kernel <<<>>> launches land on the per-thread default stream (build.rs
        /// --default-stream=per-thread), while synchronous `cudaMemcpy` goes to the legacy
        /// NULL stream -- the per-thread stream is non-blocking, so **there is no implicit
        /// synchronization between the two**. The k2v5dbg3/8/9 race chain: the staging
        /// copy_d2d writing st.normed (legacy stream) did not wait for kernels launched
        /// earlier on the per-thread stream, and inbound copies on the per-thread stream did
        /// not wait for it either -> the tier consumed stale/half-written data -> dirty reads
        /// accumulated into an unbounded index `table[e]` in gather_ptrs = illegal access;
        /// tier.ptrs / grp_* writes and the tier kernels had the same issue. Draining / both
        /// cure it = waiting for all streams. Fix: all synchronous primitives now use async on
        /// the per-thread stream + stream sync -- totally FIFO-ordered with kernels on the same
        /// stream, with synchronous semantics preserved (on return the copy is complete and the
        /// host source can be freed).
        #[track_caller]
        pub fn write(&mut self, off: usize, data: &[u8]) -> Result {
            assert!(off + data.len() <= self.bytes, "device write out of range");
            let loc = std::panic::Location::caller();
            ep_capture_guard::refuse_at(ep_capture_guard::CAT_H2D, loc.file(), loc.line())?;
            if !self.host.is_null() {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr(),
                        (self.host as *mut u8).add(off),
                        data.len(),
                    )
                };
                return Ok(());
            }
            check_rt(
                unsafe {
                    cudaMemcpyAsync(
                        (self.ptr as *mut u8).add(off) as *mut c_void,
                        data.as_ptr() as *const c_void,
                        data.len(),
                        H2D,
                        STREAM_PER_THREAD,
                    )
                },
                "cudaMemcpyAsync h2d",
            )?;
            // A pageable source is staged before cudaMemcpyAsync returns, so a
            // relaxed scope may skip the drain.
            sync_unless_relaxed()
        }

        #[track_caller]
        pub fn read(&self, off: usize, out: &mut [u8]) -> Result {
            assert!(off + out.len() <= self.bytes, "device read out of range");
            let loc = std::panic::Location::caller();
            ep_capture_guard::refuse_at(ep_capture_guard::CAT_D2H, loc.file(), loc.line())?;
            check_rt(
                unsafe {
                    cudaMemcpyAsync(
                        out.as_mut_ptr() as *mut c_void,
                        (self.ptr as *const u8).add(off) as *const c_void,
                        out.len(),
                        D2H,
                        STREAM_PER_THREAD,
                    )
                },
                "cudaMemcpyAsync d2h",
            )?;
            sync_per_thread()
        }

        pub fn read_f32(&self, n: usize) -> Result<Vec<f32>> {
            let mut v = vec![0f32; n];
            self.read(0, as_bytes_mut(&mut v))?;
            Ok(v)
        }

        /// Read `n` f32s starting at element offset `off`.
        pub fn read_f32_at(&self, off: usize, n: usize) -> Result<Vec<f32>> {
            let mut v = vec![0f32; n];
            self.read(off * 4, as_bytes_mut(&mut v))?;
            Ok(v)
        }

        /// Host-side view of the first `n` f32s of a pinned/mapped
        /// allocation (N1-S9c route seam: read the async-D2H stage
        /// after the caller's `XEvent::sync`, no copy, no Vec alloc).
        /// None for plain VRAM allocations (`host` null).
        pub fn host_f32(&self, n: usize) -> Option<&[f32]> {
            ep_capture_guard::note(ep_capture_guard::CAT_D2H, "DeviceBuf::host_f32");
            if self.host.is_null() || n * 4 > self.bytes {
                return None;
            }
            Some(unsafe { std::slice::from_raw_parts(self.host as *const f32, n) })
        }

        pub fn read_i32(&self, n: usize) -> Result<Vec<i32>> {
            let mut v = vec![0i32; n];
            self.read(0, as_bytes_mut(&mut v))?;
            Ok(v)
        }

        /// Read `n` u64s from offset 0 (device timestamp pool readback; the
        /// caller runs it outside any capture, after the stream drained).
        pub fn read_u64(&self, n: usize) -> Result<Vec<u64>> {
            let mut v = vec![0u64; n];
            self.read(0, as_bytes_mut(&mut v))?;
            Ok(v)
        }

        /// Host-side view of the first `n` bytes of a pinned/mapped
        /// allocation (alignment-A de-blocking: read the async-D2H staging
        /// after the caller's `XEvent::sync`, no copy, no Vec alloc).
        /// None for plain VRAM allocations (`host` null).
        pub fn host_bytes(&self, n: usize) -> Option<&[u8]> {
            ep_capture_guard::note(ep_capture_guard::CAT_D2H, "DeviceBuf::host_bytes");
            if self.host.is_null() || n > self.bytes {
                return None;
            }
            Some(unsafe { std::slice::from_raw_parts(self.host as *const u8, n) })
        }
    }

    /// `IG_POOL_ALLOC_TRACE=<dir>` (diagnostic, off by default): every `cudaMalloc` and
    /// `cudaFree` made by `DeviceBuf`, and every `cudaMemGetInfo` made by [`mem_info`], is
    /// attributed to its call stack (symbol names, up to eight frames above this crate's
    /// allocator) with whether a [`device_pool`] scope was open on the thread; per process,
    /// the cumulative counts, bytes and host microseconds per stack go to
    /// `<dir>/alloc-trace-<pid>-<unix seconds>.json` every 20 s. Unset, each hook is one
    /// `OnceLock` read.
    pub mod alloc_trace {
        use std::collections::HashMap;
        use std::sync::{Mutex, OnceLock};
        use std::time::{Instant, SystemTime, UNIX_EPOCH};

        fn dir() -> Option<&'static str> {
            static DIR: OnceLock<Option<String>> = OnceLock::new();
            DIR.get_or_init(|| std::env::var("IG_POOL_ALLOC_TRACE").ok().filter(|v| !v.is_empty())).as_deref()
        }

        /// The start of a traced driver call, `None` when tracing is off.
        pub fn start() -> Option<Instant> {
            dir().map(|_| Instant::now())
        }

        #[derive(Default)]
        struct Totals {
            count: u64,
            bytes: u64,
            us: f64,
        }

        struct State {
            sites: HashMap<String, Totals>,
            events: u64,
            last_dump: Instant,
        }

        static STATE: Mutex<Option<State>> = Mutex::new(None);

        pub fn record(started: Option<Instant>, kind: &str, bytes: usize) {
            let Some(started) = started else { return };
            let us = started.elapsed().as_secs_f64() * 1e6;
            let scope = if super::device_pool::active() { "scoped" } else { "unscoped" };
            let key = format!("{kind}|{scope}|{}", stack());
            let mut guard = STATE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            let state = guard.get_or_insert_with(|| State {
                sites: HashMap::new(),
                events: 0,
                last_dump: Instant::now(),
            });
            let totals = state.sites.entry(key).or_default();
            totals.count += 1;
            totals.bytes += bytes as u64;
            totals.us += us;
            state.events += 1;
            if state.last_dump.elapsed().as_secs() >= 20 {
                state.last_dump = Instant::now();
                dump(state);
            }
        }

        /// The caller's frames: this crate's allocator, `std`, `core` and `alloc` frames
        /// dropped, except `drop_in_place<T>` (it names what was dropped).
        fn stack() -> String {
            let text = std::backtrace::Backtrace::force_capture().to_string();
            let mut frames: Vec<String> = Vec::new();
            for line in text.lines() {
                let Some((index, name)) = line.trim_start().split_once(": ") else { continue };
                if index.parse::<u32>().is_err() {
                    continue;
                }
                let name = strip_hash(name.trim());
                let keep = name.starts_with("core::ptr::drop_in_place")
                    || !(["std::", "core::", "alloc::", "<alloc::", "<core::", "<std::", "__"]
                        .iter()
                        .any(|prefix| name.starts_with(prefix))
                        || name.contains("alloc_trace")
                        || name.contains("DeviceBuf")
                        || name.contains("device_pool")
                        || name.contains("ig_kernels::real::mem_info"));
                if keep && frames.last().map(String::as_str) != Some(name) {
                    frames.push(name.to_string());
                }
                if frames.len() == 8 {
                    break;
                }
            }
            frames.join(" < ")
        }

        fn strip_hash(name: &str) -> &str {
            match name.rfind("::h") {
                Some(at) if name.len() - at == 19 && name[at + 3..].bytes().all(|b| b.is_ascii_hexdigit()) => &name[..at],
                _ => name,
            }
        }

        fn escape(text: &str) -> String {
            let mut out = String::with_capacity(text.len());
            for c in text.chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    c if (c as u32) < 0x20 => out.push(' '),
                    c => out.push(c),
                }
            }
            out
        }

        fn dump(state: &State) {
            let Some(dir) = dir() else { return };
            let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
            let mut sites: Vec<_> = state.sites.iter().collect();
            sites.sort_by(|a, b| b.1.us.total_cmp(&a.1.us));
            let body = sites
                .iter()
                .map(|(key, t)| format!("{{\"key\":\"{}\",\"count\":{},\"bytes\":{},\"us\":{:.1}}}", escape(key), t.count, t.bytes, t.us))
                .collect::<Vec<_>>()
                .join(",\n");
            let text = format!(
                "{{\"pid\":{},\"t\":{now},\"events\":{},\"sites\":[\n{body}\n]}}\n",
                std::process::id(),
                state.events
            );
            let path = format!("{dir}/alloc-trace-{}-{now}.json", std::process::id());
            let staged = format!("{path}.tmp");
            if std::fs::write(&staged, text).is_ok() {
                let _ = std::fs::rename(&staged, &path);
            }
        }

        #[cfg(test)]
        mod tests {
            #[test]
            fn hashes_are_stripped_and_quotes_escaped() {
                assert_eq!(super::strip_hash("ig_engine::real::f::h0123456789abcdef"), "ig_engine::real::f");
                assert_eq!(super::strip_hash("ig_engine::real::hot"), "ig_engine::real::hot");
                assert_eq!(super::escape("a\"b\\c"), "a\\\"b\\\\c");
            }

            #[test]
            fn size_classes_cover_the_request_within_an_eighth() {
                use super::super::device_pool::size_class;
                let check = |bytes: usize| {
                    let class = size_class(bytes);
                    assert!(class >= bytes, "{bytes} -> {class}");
                    if bytes > 4096 {
                        assert!(class * 8 < bytes * 9, "{bytes} -> {class}");
                    }
                    assert_eq!(size_class(class), class, "a class is its own class");
                    class
                };
                let mut last = 0;
                for bytes in (1..=1usize << 20).step_by(97) {
                    let class = check(bytes);
                    assert!(class >= last, "classes grow with the request");
                    last = class;
                }
                for bytes in [4096, 4097, 8192, 58_720_256, 58_720_257, 1 << 30, (1 << 30) + 1] {
                    check(bytes);
                }
                // Eight classes per octave: 32..64 MiB in 4 MiB steps.
                let classes: std::collections::BTreeSet<_> =
                    ((32usize << 20) + 1..=64 << 20).step_by(1 << 18).map(size_class).collect();
                assert_eq!(classes.len(), 8);
                assert_eq!(size_class(56 << 20), 56 << 20, "a 1024-row HC4 residual is a class");
                assert_eq!(size_class((56 << 20) + 1), 60 << 20);
            }
        }
    }

    /// Opt-in per-thread cache of device blocks (R2 C1).
    ///
    /// While a [`device_pool::Scope`] is alive on a thread, `DeviceBuf::alloc`
    /// reuses a free cached block of exactly the requested size, and dropping a
    /// block the pool handed out returns it to the cache instead of calling
    /// `cudaFree` (which synchronizes the device). Blocks are reused in stream
    /// order, so a scope must only cover work enqueued on one stream of this
    /// thread whose temporaries are not read by another stream after drop.
    /// Cached blocks persist across scopes; blocks allocated outside a scope,
    /// and pool blocks dropped outside a scope, are freed as usual.
    pub mod device_pool {
        use std::cell::RefCell;
        use std::collections::{HashMap, HashSet};
        use std::ffi::c_void;

        #[derive(Default)]
        struct Pool {
            depth: u32,
            free: HashMap<(i32, usize), Vec<usize>>,
            issued: HashSet<usize>,
            hits: u64,
            misses: u64,
            cached_bytes: usize,
            /// Free/total device memory read once per scope, and the bytes
            /// freshly allocated inside the scope since that read.
            mem_info: HashMap<i32, (usize, usize)>,
            new_bytes: HashMap<i32, usize>,
        }

        thread_local! {
            static POOL: RefCell<Pool> = RefCell::new(Pool::default());
        }

        /// RAII scope enabling the cache on this thread.
        pub struct Scope(());

        pub fn enter() -> Scope {
            POOL.with(|pool| pool.borrow_mut().depth += 1);
            Scope(())
        }

        impl Drop for Scope {
            fn drop(&mut self) {
                POOL.with(|pool| {
                    let mut pool = pool.borrow_mut();
                    pool.depth -= 1;
                    if pool.depth == 0 {
                        pool.mem_info.clear();
                        pool.new_bytes.clear();
                    }
                });
            }
        }

        /// `mem_info` without a `cudaMemGetInfo` per call inside a scope: the
        /// first call per device reads the driver, later calls subtract the
        /// bytes freshly allocated in this scope (cache hits allocate nothing).
        pub fn mem_info_scoped(device: i32) -> super::Result<(usize, usize)> {
            let cached = POOL.with(|pool| {
                let pool = pool.borrow();
                if pool.depth == 0 {
                    return None;
                }
                Some(pool.mem_info.get(&device).map(|&(free, total)| {
                    let used = pool.new_bytes.get(&device).copied().unwrap_or(0);
                    (free.saturating_sub(used), total)
                }))
            });
            match cached {
                None => super::mem_info(device),
                Some(Some(info)) => Ok(info),
                Some(None) => {
                    let info = super::mem_info(device)?;
                    POOL.with(|pool| {
                        let mut pool = pool.borrow_mut();
                        pool.mem_info.insert(device, info);
                        pool.new_bytes.insert(device, 0);
                    });
                    Ok(info)
                }
            }
        }

        pub(super) fn take(device: i32, bytes: usize) -> Option<*mut c_void> {
            POOL.with(|pool| {
                let mut pool = pool.borrow_mut();
                if pool.depth == 0 {
                    return None;
                }
                let block = pool.free.get_mut(&(device, bytes)).and_then(Vec::pop);
                match block {
                    Some(ptr) => {
                        pool.hits += 1;
                        pool.cached_bytes -= bytes;
                        pool.issued.insert(ptr);
                        Some(ptr as *mut c_void)
                    }
                    None => {
                        pool.misses += 1;
                        None
                    }
                }
            })
        }

        /// Track a fresh allocation made inside a scope so its drop can recycle it.
        pub(super) fn adopt(device: i32, bytes: usize, ptr: *mut c_void) {
            POOL.with(|pool| {
                let mut pool = pool.borrow_mut();
                if pool.depth > 0 {
                    pool.issued.insert(ptr as usize);
                    if let Some(used) = pool.new_bytes.get_mut(&device) {
                        *used += bytes;
                    }
                }
            });
        }

        /// `true` when the block went back to the cache (the caller must not free it).
        /// `bytes` is the buffer's requested size; the block is filed under its class.
        /// A pool block dropped outside a scope is freed and leaves the issued set, so
        /// a later allocation at the same address outside a scope (its exact size, not
        /// its class) can never be filed under a class it is smaller than.
        pub(super) fn give(device: i32, bytes: usize, ptr: *mut c_void) -> bool {
            POOL.with(|pool| {
                let mut pool = pool.borrow_mut();
                let issued = pool.issued.remove(&(ptr as usize));
                if pool.depth == 0 || !issued {
                    return false;
                }
                let block = class_bytes(bytes);
                pool.free.entry((device, block)).or_default().push(ptr as usize);
                pool.cached_bytes += block;
                true
            })
        }

        /// `IG_POOL_SIZE_CLASSES=1`: pool blocks are rounded up to one of eight classes per
        /// power of two (at most 12.5% over the request; 512-byte steps up to 4 KiB), so a
        /// step whose row count differs from the last one's reuses the cached blocks instead
        /// of allocating (and caching) another exact size. Read once per process.
        pub fn size_classes() -> bool {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ON.get_or_init(|| std::env::var("IG_POOL_SIZE_CLASSES").as_deref() == Ok("1"))
        }

        /// The class of a request of `bytes` (> 0): itself unless size classes are on.
        pub fn class_bytes(bytes: usize) -> usize {
            if size_classes() { size_class(bytes) } else { bytes }
        }

        /// Eight classes per power of two above 4 KiB, 512-byte steps up to it.
        pub fn size_class(bytes: usize) -> usize {
            if bytes <= 4096 {
                return bytes.max(1).next_multiple_of(512);
            }
            let octave = usize::BITS - 1 - bytes.leading_zeros();
            bytes.next_multiple_of(1usize << (octave - 3))
        }

        /// What `DeviceBuf::alloc` asks the driver for: the class inside a scope (where
        /// the block can return to the cache under it), the exact size outside.
        pub(super) fn block_bytes(bytes: usize) -> usize {
            if POOL.with(|pool| pool.borrow().depth > 0) { class_bytes(bytes) } else { bytes }
        }

        /// Whether a scope is open on this thread.
        pub fn active() -> bool {
            POOL.with(|pool| pool.borrow().depth > 0)
        }

        /// Relaxed-sync scope (R2 C1): inside it, call sites that drain only to
        /// protect temporaries or to attribute launch errors skip their drain
        /// (`sync_unless_relaxed`), and prep validation flags go to a resident
        /// per-thread arena checked once by [`RelaxedScope::finish`]. Only for
        /// stream-ordered work whose host side reads no device result inside it.
        #[derive(Default)]
        struct Relaxed {
            depth: u32,
            arena: Option<super::DeviceBuf>,
            used: usize,
        }

        const FLAG_SLOTS: usize = 4096;

        thread_local! {
            static RELAXED: RefCell<Relaxed> = RefCell::new(Relaxed::default());
        }

        pub struct RelaxedScope {
            open: bool,
        }

        pub fn relaxed() -> RelaxedScope {
            RELAXED.with(|relaxed| relaxed.borrow_mut().depth += 1);
            RelaxedScope { open: true }
        }

        pub fn is_relaxed() -> bool {
            RELAXED.with(|relaxed| relaxed.borrow().depth > 0)
        }

        /// One fresh validation flag slot in the resident arena, or `None` when
        /// not relaxed or the arena is full (the caller then validates eagerly).
        pub fn deferred_flag() -> Option<*mut i32> {
            RELAXED.with(|relaxed| {
                let mut relaxed = relaxed.borrow_mut();
                if relaxed.depth == 0 || relaxed.used >= FLAG_SLOTS {
                    return None;
                }
                if relaxed.arena.is_none() {
                    relaxed.arena = Some(super::DeviceBuf::alloc(FLAG_SLOTS * 4).ok()?);
                }
                let slot = relaxed.used;
                relaxed.used += 1;
                let base = relaxed.arena.as_mut().expect("flag arena").ptr_mut() as *mut i32;
                Some(unsafe { base.add(slot) })
            })
        }

        impl RelaxedScope {
            /// Drain once and check every deferred validation flag of this scope.
            pub fn finish(mut self) -> super::Result {
                self.open = false;
                let outermost = RELAXED.with(|relaxed| {
                    let mut relaxed = relaxed.borrow_mut();
                    relaxed.depth -= 1;
                    relaxed.depth == 0
                });
                if !outermost {
                    // The enclosing scope drains and validates.
                    return Ok(());
                }
                let used = RELAXED.with(|relaxed| std::mem::take(&mut relaxed.borrow_mut().used));
                super::sync_per_thread()?;
                if used > 0 {
                    let mut flags = vec![0u8; used * 4];
                    RELAXED.with(|relaxed| -> super::Result {
                        relaxed.borrow().arena.as_ref().expect("flag arena").read(0, &mut flags)
                    })?;
                    if flags.chunks(4).any(|flag| flag != [0, 0, 0, 0]) {
                        return Err(super::Error("Pro preparation invalid input/math flag in a relaxed scope"));
                    }
                }
                Ok(())
            }
        }

        impl Drop for RelaxedScope {
            fn drop(&mut self) {
                if self.open {
                    // Error path: leave relaxed mode; the caller's error already
                    // propagates and later drains surface any launch failure.
                    RELAXED.with(|relaxed| {
                        let mut relaxed = relaxed.borrow_mut();
                        relaxed.depth -= 1;
                        if relaxed.depth == 0 {
                            relaxed.used = 0;
                        }
                    });
                }
            }
        }

        /// Free every cached (returned, unused) block of `device` on this thread
        /// and drop the scope's memory reading, so the next [`mem_info_scoped`]
        /// reads the driver again. Returns the bytes released. Blocks are cached
        /// by exact size and kept across scopes, so variable request shapes (chat
        /// prompts of every length) leave many sizes behind; a budget check that
        /// fails while such blocks sit in the cache releases them first.
        /// `cudaFree` synchronizes the device: work still queued on a released
        /// block finishes first.
        pub fn trim(device: i32) -> usize {
            let blocks: Vec<(usize, usize)> = POOL.with(|pool| {
                let mut pool = pool.borrow_mut();
                let keys: Vec<(i32, usize)> = pool.free.keys().filter(|(dev, _)| *dev == device).copied().collect();
                let mut out = Vec::new();
                for key in keys {
                    for ptr in pool.free.remove(&key).unwrap_or_default() {
                        out.push((key.1, ptr));
                    }
                }
                let released: usize = out.iter().map(|(bytes, _)| bytes).sum();
                pool.cached_bytes -= released;
                pool.mem_info.remove(&device);
                pool.new_bytes.remove(&device);
                out
            });
            let current = super::get_device();
            if current != device {
                unsafe { super::cudaSetDevice(device) };
            }
            for &(_, ptr) in &blocks {
                unsafe { super::cudaFree(ptr as *mut c_void) };
            }
            if current != device {
                unsafe { super::cudaSetDevice(current) };
            }
            blocks.iter().map(|(bytes, _)| bytes).sum()
        }

        /// (hits, misses, cached bytes) on this thread.
        pub fn stats() -> (u64, u64, usize) {
            POOL.with(|pool| {
                let pool = pool.borrow();
                (pool.hits, pool.misses, pool.cached_bytes)
            })
        }
    }

    impl Drop for DeviceBuf {
        fn drop(&mut self) {
            if !self.owned {
                // Non-owning view over foreign memory (e.g. a peer symmetric
                // buffer): do not free the owner's allocation.
                return;
            }
            if self.host.is_null() && device_pool::give(self.dev, self.bytes.max(1), self.ptr) {
                return;
            }
            if self.host.is_null() {
                // free with the owning device current, restore after
                let cur = get_device();
                if self.dev >= 0 && self.dev != cur {
                    unsafe { cudaSetDevice(self.dev) };
                }
                let started = alloc_trace::start();
                unsafe { cudaFree(self.ptr) };
                alloc_trace::record(started, "free", self.bytes);
                if self.dev >= 0 && self.dev != cur {
                    unsafe { cudaSetDevice(cur) };
                }
            } else {
                unsafe { cudaFreeHost(self.host) };
            }
        }
    }

    /// Asynchronous H2D through a pinned staging buffer on the calling
    /// thread's per-thread default stream (the same stream `<<<>>>`
    /// kernels launch on): the copy queues BEHIND earlier kernels on
    /// that stream and any kernel launched after it sees the new bytes
    /// (in-stream order), while the host returns immediately instead of
    /// draining the pipeline the way the synchronous `DeviceBuf::write`
    /// (`cudaMemcpy`) does.
    ///
    /// `stage` must be pinned/mapped (`DeviceBuf::alloc_pinned`); a
    /// pageable source silently degrades `cudaMemcpyAsync` back to a
    /// synchronous copy. SAFETY of the staging lifetime is the CALLER's:
    /// the host-side bytes must not be overwritten before the copy
    /// retires. The established pattern (b200_inf_device `run_distributed`
    /// FFN uploads) is one stage per (card, buffer) with a host barrier
    /// at the end of each layer (the drain `read_f32`), so a stage is
    /// never rewritten while its copy may still be in flight.
    ///
    /// Free function (not an associated function of `impl DeviceBuf`): the caller path is
    /// `ig_kernels::h2d_async(...)` (visible at the root via `pub use real::*`). Pulled back
    /// in nd 20260907-073337: it had been misplaced inside `impl DeviceBuf`, and the E0425 was
    /// only exposed by nvcc builds on the real machine (the sandbox's `ig_no_cuda` excludes
    /// the caller module) -- the sandbox must re-check CUDA-gated modules with
    /// `IG_CUDA_TYPECHECK=1 cargo check`.
    #[track_caller]
    pub fn h2d_async(
        dst: &mut DeviceBuf,
        off: usize,
        data: &[u8],
        stage: &DeviceBuf,
        stage_off: usize,
    ) -> Result {
        unsafe { enqueue_h2d(dst, off, data, stage, stage_off, STREAM_PER_THREAD) }
    }

    /// Stage pinned input on the exact graph replay stream.
    ///
    /// # Safety
    /// Keep both buffers alive and the pinned span exclusive until the copy
    /// retires. Call this outside capture, before issuing replay.
    #[track_caller]
    pub unsafe fn h2d_async_on(
        dst: &mut DeviceBuf, off: usize, data: &[u8], stage: &DeviceBuf,
        stage_off: usize, stream: &SideStream,
    ) -> Result {
        unsafe { enqueue_h2d(dst, off, data, stage, stage_off, stream.raw()) }
    }

    #[track_caller]
    unsafe fn enqueue_h2d(
        dst: &mut DeviceBuf, off: usize, data: &[u8], stage: &DeviceBuf,
        stage_off: usize, stream: *mut c_void,
    ) -> Result {
        assert!(off + data.len() <= dst.bytes, "async h2d out of range");
        assert!(
            !stage.host.is_null() && stage_off + data.len() <= stage.bytes,
            "async h2d stage not pinned or out of range"
        );
        let loc = std::panic::Location::caller();
        ep_capture_guard::refuse_at(ep_capture_guard::CAT_H2D, loc.file(), loc.line())?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                (stage.host as *mut u8).add(stage_off),
                data.len(),
            );
        }
        check_rt(
            unsafe {
                cudaMemcpyAsync(
                    (dst.ptr as *mut u8).add(off) as *mut c_void,
                    (stage.host as *const u8).add(stage_off) as *const c_void,
                    data.len(),
                    H2D,
                    stream,
                )
            },
            "h2d async",
        )
    }

    /// R2 D-3e: H2D staging copies from pinned buffers collected for one
    /// `cudaMemcpyBatchAsync`. Each `cudaMemcpyAsync` costs about 5–7 µs of
    /// host time; a verify step stages several hundred small per-layer
    /// extents. Copies stay in stream order on the submitting stream.
    #[derive(Default)]
    pub struct CopyBatch {
        dsts: Vec<*mut c_void>,
        srcs: Vec<*const c_void>,
        sizes: Vec<usize>,
    }

    // SAFETY: the raw pointers are only handed to the CUDA runtime on submit.
    unsafe impl Send for CopyBatch {}

    #[repr(C)]
    struct MemcpyAttributes {
        src_access_order: i32,
        src_loc: [i32; 2],
        dst_loc: [i32; 2],
        flags: u32,
    }

    extern "C" {
        fn cudaMemcpyBatchAsync(
            dsts: *const *mut c_void, srcs: *const *const c_void, sizes: *const usize, count: usize,
            attrs: *mut c_void, attr_indices: *mut usize, attr_count: usize, stream: *mut c_void,
        ) -> i32;
    }

    impl CopyBatch {
        pub fn len(&self) -> usize {
            self.sizes.len()
        }

        pub fn is_empty(&self) -> bool {
            self.sizes.is_empty()
        }

        /// As [`SideStream::stage_from_pinned`], queued: all of `src` into `dst`.
        pub fn push_pinned(&mut self, dst: &mut DeviceBuf, src: &DeviceBuf) -> Result {
            if !src.is_pinned() || dst.is_pinned() || dst.bytes != src.bytes || dst.dev != get_device() {
                return Err(Error("batched pinned staging extent or device differs"));
            }
            self.dsts.push(dst.ptr);
            self.srcs.push(src.host as *const c_void);
            self.sizes.push(src.bytes);
            Ok(())
        }

        /// As [`h2d_async_on`], queued: `data` is copied into `stage` now and
        /// from there into `dst` at submit.
        pub fn push_h2d(
            &mut self, dst: &mut DeviceBuf, off: usize, data: &[u8], stage: &DeviceBuf, stage_off: usize,
        ) -> Result {
            if off + data.len() > dst.bytes || stage.host.is_null() || stage_off + data.len() > stage.bytes {
                return Err(Error("batched h2d out of range or stage not pinned"));
            }
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), (stage.host as *mut u8).add(stage_off), data.len());
                self.dsts.push((dst.ptr as *mut u8).add(off) as *mut c_void);
                self.srcs.push((stage.host as *const u8).add(stage_off) as *const c_void);
            }
            self.sizes.push(data.len());
            Ok(())
        }

        /// Issue every queued copy on `stream` in one call and clear the batch.
        ///
        /// # Safety
        /// Keep every source and destination alive, and the pinned sources
        /// unmodified, until `stream` passes the copies. Call outside capture.
        #[track_caller]
        pub unsafe fn submit(&mut self, stream: &SideStream) -> Result {
            if self.is_empty() {
                return Ok(());
            }
            let loc = std::panic::Location::caller();
            ep_capture_guard::refuse_at(ep_capture_guard::CAT_H2D, loc.file(), loc.line())?;
            // cudaMemcpySrcAccessOrderStream: read the sources in stream order.
            let mut attrs = MemcpyAttributes { src_access_order: 1, src_loc: [0; 2], dst_loc: [0; 2], flags: 0 };
            let mut index = 0usize;
            let code = unsafe {
                cudaMemcpyBatchAsync(self.dsts.as_ptr(), self.srcs.as_ptr(), self.sizes.as_ptr(), self.sizes.len(),
                    (&mut attrs as *mut MemcpyAttributes).cast(), &mut index, 1, stream.raw())
            };
            self.dsts.clear();
            self.srcs.clear();
            self.sizes.clear();
            check_rt(code, "batched h2d staging")
        }
    }

    /// Asynchronous D2H into a caller-held pinned staging buffer on the
    /// calling thread's per-thread default stream (N1-S9c): the copy
    /// queues BEHIND earlier kernels on that stream (stream order — it
    /// sees the producer's final bytes), while the host returns
    /// immediately instead of draining the pipeline the way the
    /// synchronous `DeviceBuf::read_f32` (`cudaMemcpy`) does. The caller
    /// records an [`XEvent`] right after this and `XEvent::sync`s before
    /// touching the stage bytes — the wait window is then free for
    /// issuing independent kernels (the shared-expert GEMMs), which is
    /// the whole point.
    ///
    /// `stage` must be pinned/mapped (`DeviceBuf::alloc_pinned`).
    /// SAFETY of the staging lifetime is the CALLER's: the stage bytes
    /// must not be READ before the copy retires (enforced by the event
    /// sync) and must not be REWRITTEN by a later `d2h_async` before
    /// then — the established pattern (batch route seam) syncs every
    /// use, so a stage is never rewritten while its copy may still be
    /// in flight.
    ///
    /// Free function (same E0425 lesson as [`h2d_async`]: not an associated function of
    /// `impl DeviceBuf`; visible at the root via `pub use real::*`).
    #[track_caller]
    pub fn d2h_async(
        stage: &DeviceBuf,
        stage_off: usize,
        src: &DeviceBuf,
        off: usize,
        bytes: usize,
    ) -> Result {
        unsafe { enqueue_d2h(stage, stage_off, src, off, bytes, STREAM_PER_THREAD) }
    }

    /// Queue a D2H transfer after work already submitted to the given stream.
    ///
    /// # Safety
    /// The caller must keep the device and pinned spans alive and exclusive to
    /// this transfer until a subsequent event or stream drain completes.
    #[track_caller]
    pub unsafe fn d2h_async_on(
        stage: &DeviceBuf, stage_off: usize, src: &DeviceBuf, off: usize, bytes: usize,
        stream: &SideStream,
    ) -> Result {
        unsafe { enqueue_d2h(stage, stage_off, src, off, bytes, stream.raw()) }
    }

    #[track_caller]
    unsafe fn enqueue_d2h(
        stage: &DeviceBuf, stage_off: usize, src: &DeviceBuf, off: usize, bytes: usize,
        stream: *mut c_void,
    ) -> Result {
        assert!(
            !stage.host.is_null() && stage_off + bytes <= stage.bytes,
            "async d2h stage not pinned or out of range"
        );
        let loc = std::panic::Location::caller();
        ep_capture_guard::refuse_at(ep_capture_guard::CAT_D2H, loc.file(), loc.line())?;
        assert!(off + bytes <= src.bytes, "async d2h src out of range");
        check_rt(
            unsafe {
                cudaMemcpyAsync(
                    (stage.host as *mut u8).add(stage_off) as *mut c_void,
                    (src.ptr as *const u8).add(off) as *const c_void,
                    bytes,
                    D2H,
                    stream,
                )
            },
            "d2h async",
        )
    }

    /// Plain-function pinned allocator pair for injection into CUDA-free
    /// crates (fetch buffers that later feed cudaMemcpy). cudaHostAlloc
    /// costs milliseconds of page-pinning per call, so freed buffers are
    /// recycled through a size-keyed pool: at steady state (cache evicting
    /// as fast as it fills) no pinning syscalls happen at all. Returns
    /// null on failure so callers fall back to pageable memory.
    fn pinned_pool() -> &'static std::sync::Mutex<std::collections::HashMap<usize, Vec<usize>>> {
        static POOL: std::sync::OnceLock<
            std::sync::Mutex<std::collections::HashMap<usize, Vec<usize>>>,
        > = std::sync::OnceLock::new();
        POOL.get_or_init(Default::default)
    }

    pub fn pinned_alloc(bytes: usize) -> *mut u8 {
        ensure_device();
        if let Some(ptr) = pinned_pool()
            .lock()
            .unwrap()
            .get_mut(&bytes)
            .and_then(Vec::pop)
        {
            return ptr as *mut u8;
        }
        let mut host = std::ptr::null_mut();
        let rc = unsafe { cudaHostAlloc(&mut host, bytes.max(1), 0) };
        if rc == 0 {
            host as *mut u8
        } else {
            std::ptr::null_mut()
        }
    }

    pub fn pinned_free(ptr: *mut u8, bytes: usize) {
        pinned_pool()
            .lock()
            .unwrap()
            .entry(bytes)
            .or_default()
            .push(ptr as usize);
    }

    pub fn as_bytes<T: Copy>(v: &[T]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
    }

    fn as_bytes_mut<T: Copy>(v: &mut [T]) -> &mut [u8] {
        unsafe {
            std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v))
        }
    }

    #[track_caller]
    pub fn sync() -> Result {
        let loc = std::panic::Location::caller();
        ep_capture_guard::refuse_at(
            ep_capture_guard::CAT_SYNC,
            loc.file(),
            loc.line(),
        )?;
        check_rt(unsafe { cudaDeviceSynchronize() }, "cudaDeviceSynchronize")
    }

    extern "C" {
        fn cudaStreamBeginCapture(stream: *mut c_void, mode: u32) -> i32;
        fn cudaStreamEndCapture(stream: *mut c_void, graph: *mut *mut c_void) -> i32;
        fn cudaGraphInstantiateWithFlags(exec: *mut *mut c_void, graph: *mut c_void, flags: u64) -> i32;
        fn cudaGraphGetNodes(graph: *mut c_void, nodes: *mut *mut c_void, num_nodes: *mut usize) -> i32;
        fn cudaGraphLaunch(exec: *mut c_void, stream: *mut c_void) -> i32;
        fn cudaGraphDestroy(graph: *mut c_void) -> i32;
        fn cudaGraphExecDestroy(exec: *mut c_void) -> i32;
    }

    /// The calling thread's default stream (kernels compile with
    /// --default-stream=per-thread, so <<<>>> launches land here and are
    /// capturable; the legacy NULL stream cannot begin capture).
    const STREAM_PER_THREAD: *mut c_void = 0x2 as *mut c_void;

    /// Graph-capture-in-progress flag: `cudaStreamSynchronize` is illegal during capture, so
    /// the synchronous primitives (write/read/copy_d2d/zero/copy_across) only enqueue without
    /// waiting while capturing -- async copies become graph nodes and on replay are naturally
    /// ordered with the kernel nodes in the same graph.
    thread_local! {
        static CAPTURING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// Drain the current thread's per-thread stream (host blocks until the stream tail). The
    /// sync point of the single-stream topology: synchronous primitives enqueue on
    /// STREAM_PER_THREAD followed by this call; on return the copy is complete (the host
    /// source can be freed) and totally FIFO-ordered with earlier/later kernels on that
    /// stream. Public since K2-5a F3: the reuse barrier for pinned staging (h2d_async's stage
    /// area must not be overwritten before the copy retires -- the cross-call host barrier of
    /// the fmha launch surface).
    /// Drain the per-thread stream unless a relaxed-sync scope is active
    /// (see [`device_pool::relaxed`]); for drains that only protect temporaries.
    #[track_caller]
    pub fn sync_unless_relaxed() -> Result {
        if device_pool::is_relaxed() {
            return Ok(());
        }
        sync_per_thread()
    }

    #[track_caller]
    pub fn sync_per_thread() -> Result {
        if CAPTURING.with(|c| c.get()) {
            return Ok(());
        }
        extern "C" {
            fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
        }
        // The caller's location must be read here: inside a closure it would be the closure's.
        let site = std::panic::Location::caller();
        let traced = sync_trace::enabled().then(|| (site, std::time::Instant::now()));
        let result = check_rt(
            unsafe { cudaStreamSynchronize(STREAM_PER_THREAD) },
            "per-thread stream sync",
        );
        if let Some((site, start)) = traced {
            sync_trace::record(site, start.elapsed());
        }
        result
    }

    /// R3 9.33 measurement (`IG_PRO_R3_SYNC_TRACE=1`, default off): the per-thread stream drains
    /// by call site, with the time the host was blocked in them. Every 4096 drains of a thread
    /// one `PRO_R3_SYNC_TRACE` line with the cumulative table goes to stderr.
    pub mod sync_trace {
        use std::cell::RefCell;
        use std::collections::HashMap;

        pub fn enabled() -> bool {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ON.get_or_init(|| std::env::var("IG_PRO_R3_SYNC_TRACE").as_deref() == Ok("1"))
        }

        thread_local! {
            static SITES: RefCell<(u64, HashMap<(&'static str, u32), (u64, u64)>)> = RefCell::new((0, HashMap::new()));
        }

        pub fn record(site: &'static std::panic::Location<'static>, blocked: std::time::Duration) {
            SITES.with(|sites| {
                let mut sites = sites.borrow_mut();
                let entry = sites.1.entry((site.file(), site.line())).or_default();
                entry.0 += 1;
                entry.1 += blocked.as_micros() as u64;
                sites.0 += 1;
                if sites.0 % 4096 == 0 {
                    let mut rows: Vec<_> = sites.1.iter().collect();
                    rows.sort_by_key(|(_, &(count, _))| std::cmp::Reverse(count));
                    let table: Vec<String> = rows.iter().take(32).map(|((file, line), (count, micros))| {
                        format!("[\"{}:{}\",{},{}]", file.rsplit('/').next().unwrap_or(file), line, count, micros)
                    }).collect();
                    eprintln!("PRO_R3_SYNC_TRACE {{\"drains\":{},\"sites\":[{}]}}", sites.0, table.join(","));
                }
            });
        }
    }
    /// cudaStreamCaptureModeThreadLocal: only THIS thread's illegal
    /// calls invalidate the capture (background copy threads unaffected).
    const CAPTURE_THREAD_LOCAL: u32 = 1;

    /// An instantiated CUDA graph: a recorded launch chain replayed with
    /// one API call. Capture and launch with the SAME device current
    /// (single-device graphs).
    pub struct Graph {
        exec: *mut c_void,
        /// Node count of the captured graph (kernel nodes + event record nodes),
        /// queried once at capture time. Measurement only: the recorded region
        /// and its replay are unchanged. 0 when the query failed.
        nodes: usize,
    }

    unsafe impl Send for Graph {}

    impl Graph {
        /// Record every kernel the closure launches on this thread's
        /// default stream into a graph (nothing executes during capture)
        /// and instantiate it. On closure error the capture is unwound.
        pub fn capture<F: FnOnce() -> Result>(f: F) -> Result<Graph> {
            /// R2 E-7e (`IG_PRO_GRAPH_NODE_PRIORITY=1`): replay with each
            /// captured node's priority instead of the launch stream's
            /// (`cudaGraphInstantiateFlagUseNodePriority`).
            fn graph_instantiate_flags() -> u64 {
                const USE_NODE_PRIORITY: u64 = 8;
                if std::env::var("IG_PRO_GRAPH_NODE_PRIORITY").as_deref() == Ok("1") { USE_NODE_PRIORITY } else { 0 }
            }
            ensure_device();
            check_rt(
                unsafe { cudaStreamBeginCapture(STREAM_PER_THREAD, CAPTURE_THREAD_LOCAL) },
                "graph begin capture",
            )?;
            // During capture, synchronous primitives only enqueue and do not synchronize
            // (sync_per_thread checks this flag)
            CAPTURING.with(|c| c.set(true));
            let r = f();
            CAPTURING.with(|c| c.set(false));
            let mut graph = std::ptr::null_mut();
            let end = check_rt(
                unsafe { cudaStreamEndCapture(STREAM_PER_THREAD, &mut graph) },
                "graph end capture",
            );
            // A capture body that performed an illegal op (e.g. cudaMalloc)
            // invalidates the capture; cudaStreamEndCapture then reports
            // cudaErrorStreamCaptureInvalidated and leaves it as this thread's
            // sticky last error. Clear it before returning, otherwise the
            // fail-loud eager fallback's kernel launch checks see the stale
            // error and report a spurious failure (the graph is abandoned
            // either way).
            if end.is_err() {
                unsafe { cudaGetLastError() };
            }
            r?;
            end?;
            let mut exec = std::ptr::null_mut();
            let inst = check_rt(
                unsafe { cudaGraphInstantiateWithFlags(&mut exec, graph, graph_instantiate_flags()) },
                "graph instantiate",
            );
            // Measurement only: count the recorded nodes (kernels, memcpys and
            // event records) before the graph template is destroyed. A failure
            // here must not fail the capture; clear the error and report 0.
            let mut nodes: usize = 0;
            if unsafe { cudaGraphGetNodes(graph, std::ptr::null_mut(), &mut nodes) } != 0 {
                unsafe { cudaGetLastError() };
                nodes = 0;
            }
            unsafe { cudaGraphDestroy(graph) };
            inst?;
            Ok(Graph { exec, nodes })
        }

        /// Node count of the captured graph (see the field doc).
        pub fn nodes(&self) -> usize {
            self.nodes
        }

        /// Replay the recorded chain on this thread's default stream.
        pub fn launch(&self) -> Result {
            check_rt(unsafe { cudaGraphLaunch(self.exec, STREAM_PER_THREAD) }, "graph launch")
        }
    }

    impl Drop for Graph {
        fn drop(&mut self) {
            unsafe { cudaGraphExecDestroy(self.exec) };
        }
    }

    /// A2.10 5-3 P0-5 self-test hook (IG_EP_GRAPH_FORCE_ALLOC=1): perform a raw
    /// cudaMalloc so the active capture is invalidated exactly like a missed
    /// lazy allocation. Used to assert that the fail-loud fallback still runs
    /// cleanly (verdict PASS) after an invalidated capture.
    pub fn capture_selftest_invalidate() -> Result<()> {
        extern "C" {
            fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
            fn cudaFree(ptr: *mut c_void) -> i32;
        }
        let mut p: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { cudaMalloc(&mut p, 1 << 20) };
        if rc == 0 {
            unsafe { cudaFree(p) };
            Ok(())
        } else {
            let msg = format!("capture selftest: cudaMalloc invalidated the capture (cudaError {rc})");
            Err(Error(Box::leak(msg.into_boxed_str())))
        }
    }

    extern "C" {
        fn cudaStreamCreateWithFlags(s: *mut *mut c_void, flags: u32) -> i32;
        fn cudaMemcpyAsync(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32, stream: *mut c_void) -> i32;
        fn cudaEventCreateWithFlags(e: *mut *mut c_void, flags: u32) -> i32;
        fn cudaEventRecord(e: *mut c_void, stream: *mut c_void) -> i32;
        fn cudaEventQuery(e: *mut c_void) -> i32;
        fn cudaEventDestroy(e: *mut c_void) -> i32;
        fn cudaStreamWaitEvent(stream: *mut c_void, e: *mut c_void, flags: u32) -> i32;
    }

    /// Cross-device handoff for tensor parallel: an async D2H into a
    /// PINNED staging buffer on the source device's null stream, an
    /// event, and an async H2D on the consumer device's null stream
    /// gated on that event. No host syncs anywhere, both DMA engines,
    /// fully known behavior. NOT cudaMemcpyPeerAsync: without P2P
    /// access (GeForce) the driver stages peer copies with implicit
    /// synchronization on BOTH devices - measured 26.4 -> 18.8 tok/s,
    /// worse than v1's plain sync bounces.
    ///
    /// Create with the SOURCE device current (the event records there).
    /// Host-call order per use: `send` on the source device, then
    /// `recv` on the consumer BEFORE the same link's next `send`.
    pub struct TpLink {
        ev: *mut c_void,
        pin: DeviceBuf,
        /// real peer access both ways (needs IG_P2P + a driver that
        /// allows it). When set, the pinned bounce is skipped entirely.
        p2p: bool,
        /// source parked by `send` for the peer `recv` to read from
        pending: std::cell::Cell<(*const c_void, usize)>,
        /// bf16 stage on the SENDER's device (pack target)
        s16: DeviceBuf,
        /// bf16 stage on the RECEIVER's device (unpack source)
        r16: DeviceBuf,
        /// bf16 hop staging, on by default (IG_TP_BF16=0 for exact
        /// f32 hops): halves the bytes that cross the bus
        bf16: bool,
    }

    unsafe impl Send for TpLink {}

    impl TpLink {
        /// `peer` is the device on the OTHER end of this link. Both bf16
        /// stages are allocated here, at setup: the hop runs inside CUDA
        /// graph capture, where cudaMalloc is illegal, so nothing may be
        /// allocated lazily on the hot path.
        pub fn new(bytes: usize, peer: i32) -> Result<TpLink> {
            ensure_device();
            const DISABLE_TIMING: u32 = 2;
            let mut ev = std::ptr::null_mut();
            check_rt(unsafe { cudaEventCreateWithFlags(&mut ev, DISABLE_TIMING) }, "tplink event")?;
            let pin = DeviceBuf::alloc_pinned(bytes)?;
            let s16 = DeviceBuf::alloc(bytes / 2 + 4)?;
            let here = get_device();
            set_device(peer)?;
            let r16 = DeviceBuf::alloc(bytes / 2 + 4)?;
            set_device(here)?;
            let bf16 = env_on("IG_TP_BF16");
            // Peer access itself is established once in ensure_device, before
            // any allocation; here we only ASK whether it took, both ways.
            let mut p2p = false;
            if p2p_on() && here != peer {
                let (mut ab, mut ba) = (0i32, 0i32);
                unsafe {
                    cudaDeviceCanAccessPeer(&mut ab, here, peer);
                    cudaDeviceCanAccessPeer(&mut ba, peer, here);
                }
                p2p = ab == 1 && ba == 1;
            }
            Ok(TpLink {
                ev, pin, s16, r16, bf16,
                p2p,
                pending: std::cell::Cell::new((std::ptr::null(), 0)),
            })
        }

        /// Send `n` f32s. With bf16 staging on, packs to bf16 first so
        /// half the bytes cross; otherwise byte-identical to `send`.
        pub fn send_f32(&mut self, src: &DeviceBuf, n: usize) -> Result {
            if !self.bf16 {
                return self.send(src, n * 4);
            }
            // bf16 COMPOSES with p2p: peer access removed the host round trip,
            // it did not shrink what crosses the bus, and PCIe is still the
            // slow link. Pack once on the source card either way.
            check(unsafe { ig_pack_bf16(self.s16.ptr_mut(), src.ptr(), n as u32) }, "pack_bf16")?;
            if self.p2p {
                self.pending.set((self.s16.ptr(), n * 2));
                return check_rt(unsafe { cudaEventRecord(self.ev, STREAM_PER_THREAD) }, "tplink record");
            }
            check_rt(
                unsafe { cudaMemcpyAsync(self.pin.host, self.s16.ptr(), n * 2, D2H, STREAM_PER_THREAD) },
                "tplink d2h bf16",
            )?;
            check_rt(unsafe { cudaEventRecord(self.ev, STREAM_PER_THREAD) }, "tplink record")
        }

        /// Receive `n` f32s written by `send_f32`.
        pub fn recv_f32(&mut self, dst: &mut DeviceBuf, n: usize) -> Result {
            if !self.bf16 {
                return self.recv(dst, n * 4);
            }
            check_rt(unsafe { cudaStreamWaitEvent(STREAM_PER_THREAD, self.ev, 0) }, "tplink wait")?;
            if self.p2p {
                let (psrc, pn) = self.pending.get();
                if psrc.is_null() {
                    return Err(Error("tplink: p2p bf16 recv with no parked send"));
                }
                check_rt(
                    unsafe {
                        cudaMemcpyAsync(self.r16.ptr_mut(), psrc, pn, MEMCPY_DEFAULT, STREAM_PER_THREAD)
                    },
                    "tplink peer copy bf16",
                )?;
            } else {
                check_rt(
                    unsafe { cudaMemcpyAsync(self.r16.ptr_mut(), self.pin.host, n * 2, H2D, STREAM_PER_THREAD) },
                    "tplink h2d bf16",
                )?;
            }
            check(unsafe { ig_unpack_bf16(dst.ptr_mut(), self.r16.ptr(), n as u32) }, "unpack_bf16")
        }

        /// Async D2H of `bytes` from `src` into the pinned stage, on the
        /// CURRENT (source) device's per-thread default stream (the
        /// stream the kernels launch on, and the only stream CUDA graph
        /// capture may record - the legacy null stream is capture-
        /// illegal), event behind it.
        pub fn send(&self, src: &DeviceBuf, bytes: usize) -> Result {
            assert!(bytes <= self.pin.bytes() && bytes <= src.bytes());
            if self.p2p {
                // Nothing crosses here: park the source and fence, so the
                // consumer's peer read orders after this card's kernels.
                self.pending.set((src.ptr(), bytes));
                return check_rt(unsafe { cudaEventRecord(self.ev, STREAM_PER_THREAD) }, "tplink record");
            }
            check_rt(
                unsafe { cudaMemcpyAsync(self.pin.host, src.ptr(), bytes, D2H, STREAM_PER_THREAD) },
                "tplink d2h",
            )?;
            check_rt(unsafe { cudaEventRecord(self.ev, STREAM_PER_THREAD) }, "tplink record")
        }

        /// Gate the CURRENT (consumer) device's per-thread default stream
        /// on the last send, then async H2D from the pinned stage into
        /// `dst`. During graph capture this wait is the edge that JOINS
        /// the consumer device's stream into the capture DAG.
        pub fn recv(&self, dst: &mut DeviceBuf, bytes: usize) -> Result {
            assert!(bytes <= self.pin.bytes() && bytes <= dst.bytes());
            check_rt(unsafe { cudaStreamWaitEvent(STREAM_PER_THREAD, self.ev, 0) }, "tplink wait")?;
            if self.p2p {
                let (src, n) = self.pending.get();
                if src.is_null() {
                    return Err(Error("tplink: p2p recv with no parked send"));
                }
                // NOT cudaMemcpyPeerAsync: it returns 900
                // (cudaErrorStreamCaptureUnsupported) inside graph capture,
                // which is where every decode hop runs. A plain async memcpy
                // with cudaMemcpyDefault resolves both pointers through
                // unified addressing and, with peer access enabled, moves the
                // bytes card-to-card directly - and it captures fine.
                return check_rt(
                    unsafe {
                        cudaMemcpyAsync(dst.ptr_mut(), src, n, MEMCPY_DEFAULT, STREAM_PER_THREAD)
                    },
                    "tplink peer copy",
                );
            }
            check_rt(
                unsafe { cudaMemcpyAsync(dst.ptr_mut(), self.pin.host, bytes, H2D, STREAM_PER_THREAD) },
                "tplink h2d",
            )
        }
    }

    impl Drop for TpLink {
        fn drop(&mut self) {
            unsafe { cudaEventDestroy(self.ev) };
        }
    }

    /// A side stream + event for best-effort background H2D staging.
    /// `copy_async` from PINNED sources overlaps default-stream kernels;
    /// `done()` polls without blocking.
    pub struct CopyStream {
        stream: *mut c_void,
        event: *mut c_void,
        gate: *mut c_void,
    }

    unsafe impl Send for CopyStream {}

    impl CopyStream {
        pub fn new() -> Result<CopyStream> {
            ensure_device();
            const NON_BLOCKING: u32 = 1;
            const DISABLE_TIMING: u32 = 2;
            let mut stream = std::ptr::null_mut();
            check_rt(unsafe { cudaStreamCreateWithFlags(&mut stream, NON_BLOCKING) }, "stream create")?;
            let mut event = std::ptr::null_mut();
            check_rt(unsafe { cudaEventCreateWithFlags(&mut event, DISABLE_TIMING) }, "event create")?;
            let mut gate = std::ptr::null_mut();
            check_rt(unsafe { cudaEventCreateWithFlags(&mut gate, DISABLE_TIMING) }, "gate create")?;
            Ok(CopyStream { stream, event, gate })
        }

        /// Make queued-after copies wait for all default-stream work
        /// submitted so far (the consumers of whatever the arena holds).
        pub fn gate_behind_default(&self) -> Result {
            check_rt(unsafe { cudaEventRecord(self.gate, std::ptr::null_mut()) }, "gate record")?;
            check_rt(unsafe { cudaStreamWaitEvent(self.stream, self.gate, 0) }, "gate wait")
        }

        /// Queue an async H2D copy of a whole pinned buffer into `dst` at
        /// `dst_off`. Record the event after the LAST copy of a batch.
        pub fn copy_from_pinned(&self, dst: &mut DeviceBuf, dst_off: usize, src: &DeviceBuf) -> Result {
            assert!(!src.host.is_null(), "source must be pinned");
            assert!(dst_off + src.bytes <= dst.bytes);
            check_rt(
                unsafe {
                    cudaMemcpyAsync(
                        (dst.ptr as *mut u8).add(dst_off) as *mut c_void,
                        src.host,
                        src.bytes,
                        H2D,
                        self.stream,
                    )
                },
                "async h2d",
            )
        }

        /// Queue async H2D from an arbitrary host pointer. The bytes must
        /// remain valid until a matching `wait_default` / `synchronize`
        /// (expert host-cache slabs: pinned, owned by StreamingStore).
        pub fn copy_h2d_raw(
            &self,
            dst: &mut DeviceBuf,
            dst_off: usize,
            src: *const u8,
            bytes: usize,
        ) -> Result {
            assert!(dst_off + bytes <= dst.bytes);
            if bytes == 0 {
                return Ok(());
            }
            check_rt(
                unsafe {
                    cudaMemcpyAsync(
                        (dst.ptr as *mut u8).add(dst_off) as *mut c_void,
                        src as *const c_void,
                        bytes,
                        H2D,
                        self.stream,
                    )
                },
                "async h2d raw",
            )
        }

        pub fn record(&self) -> Result {
            check_rt(unsafe { cudaEventRecord(self.event, self.stream) }, "event record")
        }

        /// True once every copy queued before the last `record` finished.
        pub fn done(&self) -> bool {
            unsafe { cudaEventQuery(self.event) == 0 }
        }

        /// Make the per-thread stream (the one all kernels launch on)
        /// wait for the last `record` (kernels launched afterward see
        /// completed H2D without a full device sync). k2v5 fix: it used to be
        /// `null_mut()` = the legacy NULL stream, while the consuming kernels are on the
        /// per-thread stream (non-blocking, not mutually synchronized with legacy) -- the
        /// handshake was effectively a no-op.
        pub fn wait_default(&self) -> Result {
            check_rt(
                unsafe { cudaStreamWaitEvent(STREAM_PER_THREAD, self.event, 0) },
                "default wait event",
            )
        }

        /// Block the host until the last `record` completes.
        pub fn synchronize(&self) -> Result {
            extern "C" {
                fn cudaEventSynchronize(e: *mut c_void) -> i32;
            }
            ep_capture_guard::refuse(ep_capture_guard::CAT_SYNC, "XEvent::synchronize (cudaEventSynchronize)")?;
            check_rt(unsafe { cudaEventSynchronize(self.event) }, "event synchronize")
        }
    }

    const D2D: i32 = 3;
    const MEMCPY_DEFAULT: i32 = 4; // UVA infers direction; works across devices

    /// Copy between buffers on ANY pair of devices (or pinned host).
    /// Blocking cudaMemcpy: legacy-stream ordered on the current device,
    /// so issue it with the producer's device current and the consumer
    /// device's later launches see the data.
    /// An event for ordering work across cards. Recordable only on the
    /// device that was current when it was created; waiting on it from
    /// another device's stream is legal (and is the whole point).
    pub struct XEvent(*mut c_void);
    unsafe impl Send for XEvent {}
    impl XEvent {
        pub fn new() -> Result<XEvent> {
            const DISABLE_TIMING: u32 = 2;
            let mut e: *mut c_void = std::ptr::null_mut();
            check_rt(unsafe { cudaEventCreateWithFlags(&mut e, DISABLE_TIMING) }, "xevent create")?;
            Ok(XEvent(e))
        }
        pub fn record(&self) -> Result {
            check_rt(unsafe { cudaEventRecord(self.0, STREAM_PER_THREAD) }, "xevent record")
        }
        pub fn wait(&self) -> Result {
            check_rt(unsafe { cudaStreamWaitEvent(STREAM_PER_THREAD, self.0, 0) }, "xevent wait")
        }
        /// Block the host until the last `record` completes (drain point:
        /// the resident hook path synchronizes ev_home once per layer
        /// instead of syncing every card).
        pub fn sync(&self) -> Result {
            extern "C" {
                fn cudaEventSynchronize(e: *mut c_void) -> i32;
            }
            ep_capture_guard::refuse(ep_capture_guard::CAT_SYNC, "XEvent::sync (cudaEventSynchronize)")?;
            check_rt(unsafe { cudaEventSynchronize(self.0) }, "xevent sync")
        }
        /// k2v5dbg10 FAULTPIN: non-blocking query that returns the raw cudaEventQuery code
        /// (0=complete, 600=NotReady, 700=context corrupted -- a sticky error makes every
        /// later call on the corrupted context fail immediately, so a record+query per segment
        /// locates the faulting segment with zero stalls and without perturbing race timing;
        /// draining-style switches cure the race and are unusable). Cross-device queries are
        /// legal (the query acts on the event's own context).
        pub fn query_ready(&self) -> Result<bool> {
            const CUDA_ERROR_NOT_READY: i32 = 600;
            match self.query_raw() {
                0 => Ok(true),
                CUDA_ERROR_NOT_READY => Ok(false),
                status => {
                    check_rt(status, "xevent query")?;
                    Ok(false)
                }
            }
        }

        pub fn query_raw(&self) -> i32 {
            extern "C" {
                fn cudaEventQuery(e: *mut c_void) -> i32;
            }
            unsafe { cudaEventQuery(self.0) }
        }

        /// A2.7 B2: record this event on the side stream, so the default
        /// compute stream and the side stream can be ordered against each
        /// other. The parameter is `&SideStream` rather than a raw
        /// `*mut c_void`: the CUDA calls below dereference the handle, and
        /// keeping the raw pointer inside the safe wrapper is what
        /// clippy::not_unsafe_ptr_arg_deref requires (the previous safe
        /// function took a raw pointer argument). The wrapper owns the only
        /// legal construction of a stream handle (SideStream::new), so a
        /// caller can no longer hand this method an arbitrary pointer.
        pub fn record_on(&self, stream: &SideStream) -> Result {
            check_rt(
                unsafe { cudaEventRecord(self.0, stream.raw()) },
                "xevent record on",
            )
        }
        /// A2.7 B2: make the side stream wait on this event.
        pub fn wait_on(&self, stream: &SideStream) -> Result {
            check_rt(
                unsafe { cudaStreamWaitEvent(stream.raw(), self.0, 0) },
                "xevent wait on",
            )
        }

        /// Release this event after its owner has joined the participating streams.
        pub fn destroy(self) -> Result {
            check_rt(unsafe { cudaEventDestroy(self.0) }, "xevent destroy")
        }
    }

    /// A2.7 B2: a non-blocking side stream so DeepEP dispatch/combine can run on
    /// a different stream than the default compute and overlap it, ordered with
    /// `XEvent::record_on`/`wait_on`. Not a kernel; a stream handle only.
    pub struct SideStream(*mut c_void);
    unsafe impl Send for SideStream {}
    impl SideStream {
        pub fn new() -> Result<SideStream> {
            ensure_device();
            extern "C" {
                fn cudaStreamCreateWithFlags(s: *mut *mut c_void, flags: u32) -> i32;
            }
            const NON_BLOCKING: u32 = 1;
            let mut s = std::ptr::null_mut();
            check_rt(
                unsafe { cudaStreamCreateWithFlags(&mut s, NON_BLOCKING) },
                "side stream create",
            )?;
            Ok(SideStream(s))
        }
        /// R2 E-7e: a non-blocking side stream at the device's greatest
        /// priority (scheduled first when streams contend for SMs).
        pub fn new_high_priority() -> Result<SideStream> {
            ensure_device();
            extern "C" {
                fn cudaDeviceGetStreamPriorityRange(least: *mut i32, greatest: *mut i32) -> i32;
                fn cudaStreamCreateWithPriority(s: *mut *mut c_void, flags: u32, priority: i32) -> i32;
            }
            const NON_BLOCKING: u32 = 1;
            let (mut least, mut greatest) = (0, 0);
            check_rt(
                unsafe { cudaDeviceGetStreamPriorityRange(&mut least, &mut greatest) },
                "stream priority range",
            )?;
            let mut s = std::ptr::null_mut();
            check_rt(
                unsafe { cudaStreamCreateWithPriority(&mut s, NON_BLOCKING, greatest) },
                "high priority side stream create",
            )?;
            Ok(SideStream(s))
        }
        pub fn raw(&self) -> *mut c_void {
            self.0
        }

        /// Enqueue a copy from pinned storage to a fixed resident device address.
        ///
        /// # Safety
        ///
        /// Both allocations must remain live until the stream drains. Do not
        /// mutate the source or access the destination outside this stream
        /// before the copy completes.
        pub unsafe fn stage_from_pinned(&self, dst: &mut DeviceBuf, src: &DeviceBuf) -> Result {
            if !src.is_pinned()
                || dst.is_pinned()
                || dst.bytes != src.bytes
                || dst.dev != get_device()
            {
                return Err(Error("side stream pinned staging extent or device differs"));
            }
            ep_capture_guard::refuse(ep_capture_guard::CAT_H2D, "SideStream::stage_from_pinned")?;
            check_rt(
                unsafe { cudaMemcpyAsync(dst.ptr_mut(), src.host, src.bytes, H2D, self.0) },
                "side stream pinned staging",
            )
        }

        /// Enqueue a copy between disjoint device allocations of equal size.
        ///
        /// # Safety
        ///
        /// Both allocations must remain live until the stream drains. Order
        /// other streams' writes to the source and accesses to the destination
        /// before or after the copy as appropriate.
        pub unsafe fn stage_from_device(&self, dst: &mut DeviceBuf, src: &DeviceBuf) -> Result {
            let dev = get_device();
            let a = dst.ptr() as usize;
            let b = src.ptr() as usize;
            if dst.is_pinned()
                || src.is_pinned()
                || dst.bytes != src.bytes
                || dst.dev != dev
                || src.dev != dev
                || a.abs_diff(b) < src.bytes
            {
                return Err(Error("side stream device staging extent, device or ownership differs"));
            }
            check_rt(
                unsafe { cudaMemcpyAsync(dst.ptr_mut(), src.ptr(), src.bytes, D2D, self.0) },
                "side stream device staging",
            )
        }

        /// CUDA status: 0 outside capture, positive within capture, negative on failure.
        pub fn capture_status(&self) -> i32 {
            unsafe { ig_capture_status(self.raw()) }
        }

        /// Return the unique active capture ID for checking stream membership.
        pub fn capture_id(&self) -> Result<Option<u64>> {
            let mut id = 0;
            match unsafe { ig_capture_id(self.raw(), &mut id) } {
                0 => Ok(None),
                1 => Ok(Some(id)),
                _ => Err(Error("Side stream capture membership is invalid")),
            }
        }

        /// The sampler and its host response may run only after capture.
        pub fn require_outside_capture(&self) -> Result {
            if self.capture_status() != 0 {
                return Err(Error("Pro TP8 sampler requires graph replay outside capture"));
            }
            Ok(())
        }

        /// Drain this side stream before reading or releasing its device buffers.
        pub fn synchronize(&self) -> Result {
            extern "C" {
                fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
            }
            ep_capture_guard::refuse(ep_capture_guard::CAT_SYNC, "SideStream::synchronize")?;
            check_rt(unsafe { cudaStreamSynchronize(self.0) }, "side stream synchronize")
        }
    }

    impl Drop for SideStream {
        fn drop(&mut self) {
            extern "C" {
                fn cudaStreamDestroy(stream: *mut c_void) -> i32;
            }
            unsafe { cudaStreamDestroy(self.0) };
        }
    }

    /// IG_ATTN_AUX_STREAM=1 / =3 (decode attention front, default off): a scoped
    /// redirect of the launches that read it — the q8_0 activation-shared GEMM
    /// family (`ig_q8_0_matmul_preqn`, the MMQ entry) and `dsv4_idx_qprep` — to
    /// a side stream, so one independent sub-chain can be *issued* on the
    /// auxiliary stream while the rest of the layer keeps the per-thread default
    /// stream. Value 3 has one redirect per lane (`on_lane`), which also
    /// selects that lane's single-flight preq arena.
    ///
    /// Ported scheduling structure, not a kernel: SGLang's
    /// `_forward_prepare_multi_stream` puts the compressor / indexer chains on
    /// `alt_streams` and joins them before the main stream reads their outputs
    /// (refs/sglang-git/python/sglang/srt/models/deepseek_v4.py:1657-1704). The
    /// event ordering is the caller's: record a fork event on the default stream
    /// (`XEvent::record`), `wait_on` the side stream, then open this guard
    /// around the sub-chain's launches and join with `XEvent::record_on` +
    /// `XEvent::wait` before the first consumer.
    ///
    /// Capture: legal. Both the guard's launches and the surrounding event ops
    /// are stream-capture operations; the fork wait joins the side stream to the
    /// capture and the join wait closes it, which is the documented cross-stream
    /// capture pattern (`Graph::capture` uses
    /// `cudaStreamCaptureModeThreadLocal`). Unarmed (no guard) every entry reads
    /// nullptr and launches exactly where it did before.
    pub struct LaunchStreamScope {
        prev: *mut c_void,
        prev_lane: i32,
    }
    impl LaunchStreamScope {
        /// The redirect for lane 0: the single-lane arm (IG_ATTN_AUX_STREAM=1)
        /// and the first of the three lanes.
        pub fn on(stream: &SideStream) -> LaunchStreamScope {
            LaunchStreamScope::on_lane(stream, 0)
        }
        /// The redirect for one auxiliary lane (IG_ATTN_AUX_STREAM=3). It
        /// carries the lane's launch stream AND the lane's single-flight preq
        /// arena selector, so two lanes issuing concurrently never bump the same
        /// staging block. Restoring is the same one call as `on`.
        pub fn on_lane(stream: &SideStream, lane: usize) -> LaunchStreamScope {
            let prev_lane = unsafe { ig_aux_lane_get() };
            let prev = unsafe { ig_launch_stream_set(stream.raw()) };
            unsafe { ig_aux_lane_set(lane as i32) };
            LaunchStreamScope { prev, prev_lane }
        }
    }
    impl Drop for LaunchStreamScope {
        fn drop(&mut self) {
            unsafe {
                ig_launch_stream_set(self.prev);
                ig_aux_lane_set(self.prev_lane);
            }
        }
    }

    /// Whether a launch-stream redirect is active on this thread (the engine's
    /// fail-loud fallback check: the legacy `ig_q8_0_matmul` body is NOT
    /// stream-routed, so an MMQ refusal under a redirect must be an error, never
    /// a silent launch on the other stream).
    pub fn launch_stream_active() -> bool {
        !unsafe { ig_launch_stream_get() }.is_null()
    }

    /// N1-S13a: a TIMING-enabled event (used for S13a GPU segment timing -- `XEvent` is a
    /// `DISABLE_TIMING` cross-GPU ordering event and cannot provide elapsed time). Record two
    /// `XTimeEvent`s on the same primary-GPU stream; `elapsed` returns the **GPU execution
    /// time on the stream** between them (µs, advanced in event stream order, unaffected by
    /// host wall clock). Allocated lazily once and reused across layers; record overwrites
    /// the timestamp; `sync` returns immediately for already completed events before reading.
    pub struct XTimeEvent(*mut c_void);
    unsafe impl Send for XTimeEvent {}
    impl XTimeEvent {
        /// Explicitly release a timing event when its caller is done.
        pub fn destroy(self) -> Result {
            let result = check_rt(unsafe { cudaEventDestroy(self.0) }, "xtime destroy");
            // The event is gone; skip Drop, which would destroy it a second time.
            std::mem::forget(self);
            result
        }

        pub fn new() -> Result<XTimeEvent> {
            let mut e: *mut c_void = std::ptr::null_mut();
            check_rt(unsafe { cudaEventCreateWithFlags(&mut e, 0) }, "xtime create")?;
            Ok(XTimeEvent(e))
        }
        pub fn record(&self) -> Result {
            check_rt(unsafe { cudaEventRecord(self.0, STREAM_PER_THREAD) }, "xtime record")
        }
        /// Stage-2 round-6: record this timing event on the side stream, so a
        /// window can span the default stream's last op and the side stream's
        /// launch (the caller orders the side stream with `XEvent::wait_on`
        /// first, so the start stamp always precedes the end stamp). Same
        /// capture contract as `record`: inside a captured region the record
        /// becomes an event-record node and every replay re-stamps it.
        pub fn record_on(&self, stream: &SideStream) -> Result {
            check_rt(
                unsafe { cudaEventRecord(self.0, stream.raw()) },
                "xtime record on",
            )
        }
        /// Record as an external event node when `stream` is capturing, so
        /// every graph replay stamps it and host-side elapsed times work
        /// (`cudaEventRecordExternal`); a plain record outside capture.
        pub fn record_external_on(&self, stream: &SideStream) -> Result {
            extern "C" {
                fn cudaEventRecordWithFlags(e: *mut c_void, stream: *mut c_void, flags: u32) -> i32;
            }
            const EXTERNAL: u32 = 1;
            let flags = if stream.capture_status() == 1 { EXTERNAL } else { 0 };
            check_rt(
                unsafe { cudaEventRecordWithFlags(self.0, stream.raw(), flags) },
                "xtime record external",
            )
        }
        /// Profiling only: open or close an nsys `cudaProfilerApi` capture range.
        pub fn profiler_range(start: bool) -> Result {
            extern "C" {
                fn cudaProfilerStart() -> i32;
                fn cudaProfilerStop() -> i32;
            }
            let code = unsafe { if start { cudaProfilerStart() } else { cudaProfilerStop() } };
            check_rt(code, "profiler range")
        }
        /// Block the host until the last `record` completes.
        pub fn synchronize(&self) -> Result {
            extern "C" {
                fn cudaEventSynchronize(e: *mut c_void) -> i32;
            }
            ep_capture_guard::refuse(ep_capture_guard::CAT_SYNC, "XTimeEvent::synchronize (cudaEventSynchronize)")?;
            check_rt(unsafe { cudaEventSynchronize(self.0) }, "xtime sync")
        }
        /// µs between `earlier` and `self`. Both events live on the same
        /// device; they may have been recorded on different streams as long as
        /// a stream dependency guarantees `earlier` executes first (the
        /// round-6 launch-gap pair uses exactly that shape: default-stream
        /// start, side-stream end, ordered by the existing ev_rowout wait).
        pub fn elapsed(&self, earlier: &XTimeEvent) -> Result<f64> {
            extern "C" {
                fn cudaEventElapsedTime(ms: *mut f32, start: *mut c_void, end: *mut c_void) -> i32;
            }
            let mut ms: f32 = 0.0;
            check_rt(
                unsafe { cudaEventElapsedTime(&mut ms, earlier.0, self.0) },
                "xtime elapsed",
            )?;
            Ok(ms as f64 * 1000.0)
        }
    }

    /// Destroy the underlying CUDA event when the owner drops, so the
    /// measurement instruments that create their events lazily ("armed only")
    /// cannot leak one per forward. No existing lane replaced an event while it
    /// was still being read: every owner creates its ring once and reads it
    /// until it drops, so the destroy is safe by construction.
    impl Drop for XTimeEvent {
        fn drop(&mut self) {
            unsafe { cudaEventDestroy(self.0) };
        }
    }

    /// Async cross-device copy on the CURRENT device's stream. Issue it on
    /// the CONSUMER's stream after waiting on the producer's event: that
    /// orders the consumer's own prior reads of dst before the overwrite,
    /// which a copy issued on the producer's stream would race. The point
    /// of async here is that the host stops blocking at every bank
    /// boundary, which is what serialized the three cards.
    pub fn copy_across_async(dst: &mut DeviceBuf, src: &DeviceBuf, bytes: usize) -> Result {
        assert!(bytes <= dst.bytes() && bytes <= src.bytes());
        check_rt(
            unsafe { cudaMemcpyAsync(dst.ptr_mut(), src.ptr(), bytes, MEMCPY_DEFAULT, STREAM_PER_THREAD) },
            "copy across async",
        )
    }

    /// Async cross-device copy at byte offsets, on the CURRENT device's
    /// per-thread default stream (same overlap contract as
    /// `copy_across_async`). This is the row-granular form the EP=8
    /// executor needs: one hidden-state row `row_bytes` long inside a
    /// multi-row slab (`recv[card][dst_row] <- hidden[peer][src_row]`),
    /// issued without host blocking so dispatch/combine overlap the local
    /// dense compute.
    pub fn copy_across_async_at(
        dst: &mut DeviceBuf,
        dst_off: usize,
        src: &DeviceBuf,
        src_off: usize,
        bytes: usize,
    ) -> Result {
        assert!(dst_off + bytes <= dst.bytes() && src_off + bytes <= src.bytes());
        check_rt(
            unsafe {
                cudaMemcpyAsync(
                    (dst.ptr_mut() as *mut u8).add(dst_off) as *mut c_void,
                    (src.ptr() as *const u8).add(src_off) as *const c_void,
                    bytes,
                    MEMCPY_DEFAULT,
                    STREAM_PER_THREAD,
                )
            },
            "copy across async at",
        )
    }

    /// One segment of a batched cross-device copy: `bytes` from `src`
    /// (UVA pointer, any peer device) into `dst` (on the launch device).
    /// Matches `ig_copy_seg` in ig_kernels.cu.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct CopySeg {
        pub src: *const u8,
        pub dst: *mut u8,
        pub bytes: usize,
    }

    unsafe impl Send for CopySeg {}

    /// Batched async cross-device copy: ONE kernel launch replaces N
    /// [`copy_across_async_at`] calls, killing the per-call host launch
    /// overhead a distributed MoE layer pays for its many small
    /// dispatch/combine rows (DeepEP scatter/gather style). `desc` is a
    /// MAPPED PINNED scratch on the current device (zero-copy, readable
    /// from any device), sized >= `segs.len() * size_of::<CopySeg>()` —
    /// the caller uploads the descriptor list via `desc.write(0, ...)`
    /// (host-side memcpy into the pinned buffer) then calls this. The
    /// kernel dereferences `src` (peer UVA), so this requires peer
    /// access: gate on [`peer_copy_ok`] and fall back to per-segment
    /// copies otherwise. The launch goes on the current device's
    /// per-thread stream (same ordering contract as
    /// [`copy_across_async_at`]); caller must `set_device` the dst card.
    pub fn copy_across_async_batched(desc: &mut DeviceBuf, segs: &[CopySeg]) -> Result {
        let n = segs.len();
        if n == 0 {
            return Ok(());
        }
        assert!(
            n * std::mem::size_of::<CopySeg>() <= desc.bytes(),
            "copy batched desc scratch too small"
        );
        desc.write(0, as_bytes(segs))?;
        check(unsafe { ig_copy_segs(desc.ptr(), n as i32) }, "copy across async batched")
    }

    /// Enqueue a prebuilt segmented copy on the given stream.
    ///
    /// # Safety
    /// Keep the descriptor table and its source and disjoint destination
    /// spans alive through stream completion. Order each source producer
    /// before this launch, including producers on other streams.
    pub unsafe fn copy_segments_on(desc: &DeviceBuf, count: usize, stream: &SideStream) -> Result {
        if count == 0
            || count > i32::MAX as usize
            || count.checked_mul(std::mem::size_of::<CopySeg>()) != Some(desc.bytes())
            || desc.device() != get_device()
            || desc.is_pinned()
        {
            return Err(Error("copy segments needs an exact resident descriptor table"));
        }
        check(
            unsafe { ig_copy_segs_on_stream(desc.ptr(), count as i32, stream.raw()) },
            "copy segments on stream",
        )
    }

    /// Copy `segs` on this thread's per-thread stream with one launch (R2 B-2),
    /// through a reusable thread-local mapped pinned descriptor table, and drain
    /// before returning so the table can be rewritten by the next call.
    pub fn copy_segments_now(segs: &[CopySeg]) -> Result {
        thread_local! {
            static TABLE: std::cell::RefCell<Option<DeviceBuf>> = const { std::cell::RefCell::new(None) };
        }
        if segs.is_empty() {
            return Ok(());
        }
        let bytes = std::mem::size_of_val(segs);
        TABLE.with(|table| -> Result {
            let mut table = table.borrow_mut();
            if table.as_ref().is_none_or(|t| t.bytes() < bytes) {
                *table = Some(DeviceBuf::alloc_pinned(bytes.next_power_of_two())?);
            }
            let desc = table.as_mut().expect("descriptor table");
            desc.write(0, as_bytes(segs))?;
            check(unsafe { ig_copy_segs(desc.ptr(), segs.len() as i32) }, "copy segments now")?;
            sync_per_thread()
        })
    }

    /// Enqueue the first `count` segments of a mapped pinned descriptor table on
    /// the given stream (one launch; the kernel reads the table over the mapping).
    ///
    /// # Safety
    /// Do not rewrite the table, and keep its source and disjoint destination
    /// spans alive, until the stream has run this launch. Order each source
    /// producer before this launch, including producers on other streams.
    pub unsafe fn copy_segments_pinned_on(desc: &DeviceBuf, count: usize, stream: &SideStream) -> Result {
        if count == 0
            || count > i32::MAX as usize
            || count.checked_mul(std::mem::size_of::<CopySeg>()).is_none_or(|bytes| bytes > desc.bytes())
            || !desc.is_pinned()
        {
            return Err(Error("copy segments needs a large enough mapped pinned descriptor table"));
        }
        check(
            unsafe { ig_copy_segs_on_stream(desc.ptr(), count as i32, stream.raw()) },
            "copy pinned segments on stream",
        )
    }

    /// One segment of a batched **symmetric UVA direct-access copy**: copy
    /// `bytes` from `ptrs[src_card*4 + src_slot] + src_off` into
    /// `ptrs[dst_card*4 + dst_slot] + dst_off`, where `ptrs` is the per-card
    /// symmetric-allocation base table (4 slots per card: hidden/recv/oh/comb).
    /// Matches `ig_sym_seg` in ig_kernels.cu.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct SymSeg {
        pub src_card: i32,
        pub src_slot: i32,
        pub src_off: u64,
        pub dst_card: i32,
        pub dst_slot: i32,
        pub dst_off: u64,
        pub bytes: u64,
    }

    unsafe impl Send for SymSeg {}

    /// Batched symmetric UVA direct-access copy: ONE kernel launch replaces N
    /// [`copy_across_async_at`] calls, resolving absolute UVA addresses from
    /// the symmetric base table (`ptrs`, a device-resident `u64[cards*4]`)
    /// and letting SMs load/store peer memory directly — the M8-2 stage-3
    /// data plane that cuts the host launch / driver D2D orchestration of
    /// dispatch/combine. `ptrs` lives on the current device (each card hosts
    /// its own copy, kept identical across cards); `segs` must be sized to
    /// the current segment count. Requires peer access (same gate as
    /// [`copy_across_async_batched`]); keep the D2D path for contrast/fallback.
    pub fn sym_copy_across_batched(desc: &mut DeviceBuf, ptrs: &DeviceBuf, segs: &[SymSeg]) -> Result {
        let n = segs.len();
        if n == 0 {
            return Ok(());
        }
        assert!(
            n * std::mem::size_of::<SymSeg>() <= desc.bytes(),
            "sym copy batched desc scratch too small"
        );
        desc.write(0, as_bytes(segs))?;
        check(
            unsafe { ig_sym_copy_segs(desc.ptr(), ptrs.ptr(), n as i32) },
            "sym copy across async batched",
        )
    }

    /// Device-side symmetric flag-poll barrier (independent verification lane; **does not
    /// depend on NVSHMEM**).
    /// `sig_ptrs` is a device-resident array of `npes` UVA pointers to peers'
    /// signal slot arrays (single-process multi-GPU = UVA pointers to each GPU's slot array;
    /// multi-process = pointers to remote slot arrays mapped via CUDA IPC). Synchronizes all
    /// PEs on the GPU via system-scope
    /// atomics + volatile polls with a `clock64` watchdog; no host CPU collective,
    /// and hangs trap out via abort. See `ig_kernels.cu::ig_sym_dev_barrier` /
    /// DeepEP `barrier_block`.
    pub fn sym_dev_barrier(sig_ptrs: &mut DeviceBuf, rank: i32, npes: i32) -> Result {
        ensure_device();
        check(unsafe { ig_sym_dev_barrier(sig_ptrs.ptr_mut().cast(), rank, npes) }, "sym dev barrier")
    }

    /// Asynchronous version: only launches the barrier kernel without waiting for completion --
    /// the single-process multi-GPU lane first launches on every GPU (each GPU's kernel
    /// completes by itself once all have arrived concurrently), then calls [`sync`] on each
    /// GPU. Calling the synchronous version GPU by GPU would launch only GPU 0's kernel and
    /// wait, while the other GPUs have not arrived yet -> deadlock.
    pub fn sym_dev_barrier_launch(sig_ptrs: &mut DeviceBuf, rank: i32, npes: i32) -> Result {
        ensure_device();
        check(unsafe { ig_sym_dev_barrier_launch(sig_ptrs.ptr_mut().cast(), rank, npes) }, "sym dev barrier launch")
    }

    /// M8-2 multi-process barrier: **VMM cross-process device memory sharing** (replaces
    /// legacy CUDA IPC -- measured on B200/Blackwell, `cudaIpcOpenMemHandle` returns
    /// `invalid argument`).
    ///
    /// FABRIC handles are unavailable on this machine (`cuMemCreate` fails with
    /// `CUDA_ERROR_NOT_PERMITTED`), so **POSIX file descriptor handles**
    /// (`CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR`) are used:
    ///
    /// [`vmm_alloc`]: the owning process allocates `bytes` of device-resident memory on GPU
    /// `dev` and exports a POSIX fd handle, returning `(fd, DeviceBuf)`; the `DeviceBuf` does
    /// **not own** the mapping (drop does not free it; finish with [`vmm_close`]). The fd is a
    /// process-local resource and must be distributed to peers via [`vmm_exchange_pidfd`]
    /// ({pid, fd} exchanged over a unix socket channel, pulled by the receiver with
    /// pidfd_getfd; see ig_kernels.cu).
    /// [`vmm_open_fd`]: the peer process maps the peer fd on the
    /// **current device** to a UVA pointer that can be accessed directly over P2P (VAs may
    /// differ between processes; this lane stores UVA pointers in its pointer arrays, which
    /// naturally tolerates that). See that section of ig_kernels.cu (cuMemCreate ->
    /// cuMemMap/cuMemSetAccess -> cuMemExportToShareableHandle; on the peer,
    /// cuMemImportFromShareableHandle), which has the same structure as PyTorch SymmMem
    /// (CUDASymmetricMemory.cu).
    pub fn vmm_alloc(dev: i32, bytes: usize) -> Result<(i32, DeviceBuf)> {
        ensure_device();
        let mut fd: c_int = -1;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        check(
            unsafe { ig_vmm_alloc(dev, bytes as u64, &mut ptr, &mut fd) },
            "vmm_alloc",
        )?;
        Ok((fd, DeviceBuf::from_dev_ptr(ptr, bytes)))
    }

    /// Peer process: map the peer fd obtained from [`vmm_exchange_pidfd`] to a UVA pointer on
    /// the **current device**. The fd is taken over by the host `ig_vmm_open_fd` (closed after
    /// success; the driver already holds a reference).
    pub fn vmm_open_fd(dev: i32, fd: i32, bytes: usize) -> Result<DeviceBuf> {
        ensure_device();
        let mut ptr: *mut c_void = std::ptr::null_mut();
        check(
            unsafe { ig_vmm_open_fd(dev, fd, bytes as u64, &mut ptr) },
            "vmm_open_fd",
        )?;
        Ok(DeviceBuf::from_dev_ptr(ptr, bytes))
    }

    /// All-to-all exchange: `npes` processes (launched by mpirun, sharing directory `dir`),
    /// after each runs [`vmm_alloc`], exchange the fd of this process's slot allocation with
    /// all peers; returns `out_fds[p]` (for p != rank, this process's dup of the peer fd; for
    /// p == rank, own_fd). {pid, fd} (plain data) is exchanged over a unix socket channel and
    /// the receiver uses pidfd_getfd to dup the fd out of the peer's fd table (aligned with
    /// PyTorch CUDACachingAllocator ExpandableSegment, settled in v1.2); a 60 s timeout is the
    /// backstop.
    pub fn vmm_exchange_pidfd(rank: i32, npes: i32, dir: &str, own_pid: pid_t, own_fd: i32) -> Result<Vec<i32>> {
        let dir_c = CString::new(dir)
            .map_err(|e| Error(Box::leak(format!("vmm_exchange_pidfd dir CString: {e}").into_boxed_str())))?;
        let mut fds = vec![-1i32; npes as usize];
        check(
            unsafe { ds_vmm_exchange_pidfd(rank, npes, dir_c.as_ptr(), own_pid, own_fd, fds.as_mut_ptr()) },
            "vmm_exchange_pidfd",
        )?;
        Ok(fds)
    }

    /// Close one VMM mapping (cuMemUnmap + cuMemAddressFree + cuMemRelease + close fd; must
    /// run in the current device context).
    // Raw pointer passed straight to FFI (all callers are DeviceBuf::ptr_mut() values holding
    // a valid mapping; see the b200_inf_device barrier_multi teardown); keeps a safe signature
    // so unsafety does not spread to callers.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn vmm_close(ptr: *mut c_void, bytes: usize) -> Result {
        ensure_device();
        check(unsafe { ig_vmm_close(ptr, bytes as u64) }, "vmm_close")
    }

    /// Single-stream (settled in k2v5dbg9; see the DeviceBuf::write comment): synchronous
    /// `cudaMemcpy` goes to the legacy NULL stream and has no implicit synchronization with
    /// kernels on the per-thread stream -- changed to async on the per-thread stream + stream
    /// sync, preserving synchronous semantics.
    pub fn copy_across(dst: &mut DeviceBuf, src: &DeviceBuf, bytes: usize) -> Result {
        assert!(bytes <= dst.bytes() && bytes <= src.bytes());
        check_rt(
            unsafe { cudaMemcpyAsync(dst.ptr_mut(), src.ptr(), bytes, MEMCPY_DEFAULT, STREAM_PER_THREAD) },
            "cudaMemcpyAsync across",
        )?;
        sync_per_thread()
    }

    /// Device-to-device copy between buffers (byte offsets). Single-stream: enqueued on the
    /// per-thread stream (totally FIFO-ordered with kernels on the same stream) + stream sync,
    /// eliminating legacy<->per-thread reordering (the true identity of W in the k2v5dbg9
    /// staging segment).
    pub fn copy_d2d(dst: &mut DeviceBuf, dst_off: usize, src: &DeviceBuf, src_off: usize, bytes: usize) -> Result {
        assert!(dst_off + bytes <= dst.bytes() && src_off + bytes <= src.bytes());
        check_rt(
            unsafe {
                cudaMemcpyAsync(
                    (dst.ptr_mut() as *mut u8).add(dst_off) as *mut c_void,
                    (src.ptr() as *const u8).add(src_off) as *const c_void,
                    bytes,
                    D2D,
                    STREAM_PER_THREAD,
                )
            },
            "cudaMemcpyAsync d2d",
        )?;
        sync_per_thread()
    }

    /// Device-to-device copy that does **not drain** the per-thread stream (enqueue only,
    /// FIFO-ordered with kernels on the same stream). Used by projection capture / comp5b pool
    /// snapshots on the forward hot path: `copy_d2d`'s `sync_per_thread()` drains the pipeline
    /// at every layer / every seq, and the first F5.4-R4 B2-single version was measured to
    /// serialize batch verify (207.8 s vs 13.4 s, 15.5x). The destination is then consumed on
    /// the same stream by a kernel or another async copy, so no host-visible sync is needed.
    pub fn copy_d2d_async(dst: &mut DeviceBuf, dst_off: usize, src: &DeviceBuf, src_off: usize, bytes: usize) -> Result {
        assert!(dst_off + bytes <= dst.bytes() && src_off + bytes <= src.bytes());
        check_rt(
            unsafe {
                cudaMemcpyAsync(
                    (dst.ptr_mut() as *mut u8).add(dst_off) as *mut c_void,
                    (src.ptr() as *const u8).add(src_off) as *const c_void,
                    bytes,
                    D2D,
                    STREAM_PER_THREAD,
                )
            },
            "cudaMemcpyAsync d2d async",
        )
    }

    /// R2 D-5: a strided device-to-device copy (`cudaMemcpy2DAsync`) of
    /// `height` rows of `width` bytes on `stream`, without draining it;
    /// capturable. Offsets and pitches are in bytes.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_2d_async_on(
        dst: &mut DeviceBuf, dst_off: usize, dst_pitch: usize,
        src: &DeviceBuf, src_off: usize, src_pitch: usize,
        width: usize, height: usize, stream: &SideStream,
    ) -> Result {
        extern "C" {
            fn cudaMemcpy2DAsync(
                dst: *mut c_void, dpitch: usize, src: *const c_void, spitch: usize,
                width: usize, height: usize, kind: i32, stream: *mut c_void,
            ) -> i32;
        }
        let span = |off: usize, pitch: usize| off + pitch * height.saturating_sub(1) + width;
        if height == 0 || width == 0 || width > dst_pitch || width > src_pitch
            || span(dst_off, dst_pitch) > dst.bytes() || span(src_off, src_pitch) > src.bytes()
        {
            return Err(Error("copy_2d_async_on extent exceeds its buffers"));
        }
        check_rt(
            unsafe {
                cudaMemcpy2DAsync(
                    (dst.ptr_mut() as *mut u8).add(dst_off) as *mut c_void, dst_pitch,
                    (src.ptr() as *const u8).add(src_off) as *const c_void, src_pitch,
                    width, height, D2D, stream.raw(),
                )
            },
            "cudaMemcpy2DAsync d2d",
        )
    }

    /// R2 D-5: `cudaMemsetAsync(buf + off, value, bytes)` on `stream`,
    /// without draining it; capturable.
    pub fn memset_async_on(buf: &mut DeviceBuf, off: usize, value: u8, bytes: usize, stream: &SideStream) -> Result {
        extern "C" {
            fn cudaMemsetAsync(dst: *mut c_void, val: i32, bytes: usize, stream: *mut c_void) -> i32;
        }
        if off + bytes > buf.bytes() {
            return Err(Error("memset_async_on extent exceeds its buffer"));
        }
        check_rt(
            unsafe {
                cudaMemsetAsync((buf.ptr_mut() as *mut u8).add(off) as *mut c_void, i32::from(value), bytes, stream.raw())
            },
            "cudaMemsetAsync on stream",
        )
    }

    /// O4-PR3: range check within one buffer (pure host, unit-testable). Returns false = out of
    /// range or overlapping (`cudaMemcpyAsync` is undefined for overlapping ranges, so they
    /// must be rejected).
    pub fn copy_within_ok(buf_bytes: usize, dst_off: usize, src_off: usize, bytes: usize) -> bool {
        if dst_off + bytes > buf_bytes || src_off + bytes > buf_bytes {
            return false;
        }
        if bytes == 0 {
            return true;
        }
        dst_off + bytes <= src_off || src_off + bytes <= dst_off
    }

    /// O4-PR3: D2D copy **within the same buffer**. Used for slot->slot prefix sharing of the
    /// SWA window / COMP5B pool (donor segment -> recipient segment). Runs on the per-thread
    /// stream and does **not drain** it (same convention as `copy_d2d_async`: the destination
    /// is consumed by later kernels on the same stream). Uses `from_dev_ptr` to build the
    /// source view, avoiding `&mut` and `&` coexisting.
    pub fn copy_within(buf: &mut DeviceBuf, dst_off: usize, src_off: usize, bytes: usize) -> Result {
        let n = buf.bytes();
        assert!(
            copy_within_ok(n, dst_off, src_off, bytes),
            "copy_within: out-of-range or overlapping ranges (dst {dst_off}, src {src_off}, bytes {bytes}, buf {n})"
        );
        let ptr = buf.ptr();
        // Non-owning view: only borrows the raw address; the owner is still buf.
        let view = DeviceBuf::from_dev_ptr(
            unsafe { (ptr as *mut u8).add(src_off) as *mut c_void },
            bytes,
        );
        copy_d2d_async(buf, dst_off, &view, 0, bytes)
    }

    pub fn embed_q8_0(out: &mut DeviceBuf, w: &DeviceBuf, tokens: &DeviceBuf, n_embd: u32, n_vocab: u32, n_tok: u32) -> Result {
        check(unsafe { ig_embed_q8_0(out.ptr_mut(), w.ptr(), tokens.ptr(), n_embd, n_vocab, n_tok) }, "embed_q8_0")
    }

    /// embed_q8_0 starting at token index `tok_off` of `tokens`. Lets a
    /// prefill upload the whole prompt's ids ONCE and walk it per chunk:
    /// the per-chunk 512B `write` was a synchronous cudaMemcpy, and each
    /// one drained the device - 11.4s of a 12s 7k-token prefill.
    pub fn embed_q8_0_at(out: &mut DeviceBuf, w: &DeviceBuf, tokens: &DeviceBuf, tok_off: u32, n_embd: u32, n_vocab: u32, n_tok: u32) -> Result {
        assert!(((tok_off + n_tok) as usize) * 4 <= tokens.bytes());
        let p = unsafe { (tokens.ptr() as *const u8).add(tok_off as usize * 4) as *const c_void };
        check(unsafe { ig_embed_q8_0(out.ptr_mut(), w.ptr(), p, n_embd, n_vocab, n_tok) }, "embed_q8_0_at")
    }

    /// DSpark fused markov argmax over one logits row: returns
    /// argmax_v logits[row_off + v] + q8dot(w2[v], state). `scratch` needs
    /// 128 * 8 bytes; `out` 4 bytes (device); the id is read back here.
    #[allow(clippy::too_many_arguments)] // kernel launch mirrors the CUDA signature
    pub fn dspark_markov_argmax(
        logits: &DeviceBuf,
        row_off_elems: usize,
        w2: &DeviceBuf,
        state: &DeviceBuf,
        vocab: u32,
        rank: u32,
        scratch: &mut DeviceBuf,
        out: &mut DeviceBuf,
    ) -> Result<u32> {
        check(
            unsafe {
                ig_dspark_markov_argmax(
                    (logits.ptr() as *const u8).add(row_off_elems * 4) as *const c_void,
                    w2.ptr(),
                    state.ptr(),
                    vocab,
                    rank,
                    scratch.ptr_mut(),
                    out.ptr_mut(),
                )
            },
            "dspark_markov_argmax",
        )?;
        sync()?;
        let id = out.read_i32(1)?;
        Ok(id[0].max(0) as u32)
    }

    /// Stage-1 in-graph token attribution: one device timestamp stamp (ns,
    /// %globaltimer) at slot `idx`. Stream-ordered, so under graph capture the
    /// launch becomes a graph node that re-stamps on every replay; measurement
    /// only (the model never reads the pool).
    pub fn prof_stamp(buf: &DeviceBuf, idx: u32) -> Result {
        check(
            unsafe { ig_prof_stamp(buf.ptr() as *mut c_void, idx) },
            "prof_stamp",
        )
    }

    /// Stage-1 EP-wait diagnosis: the same stamp issued on an explicit stream
    /// (the DeepEP side stream), so the span between two of these stamps is the
    /// device time of the kernel launched between them. Measurement only.
    /// A10 v0.10: non-clearing CUDA error peek (cudaPeekAtLastError).
    pub fn cuda_peek_error() -> i32 {
        unsafe { ig_cuda_peek_error() }
    }

    /// A10 v0.10: drop an error pending before a capture starts.
    pub fn cuda_clear_error() {
        unsafe { ig_cuda_clear_error() }
    }

    /// A10 v0.12: capture status of the per-thread stream (0 none, 1 active,
    /// 2 invalidated; negative = the API error code).
    pub fn capture_status() -> i32 {
        unsafe { ig_capture_status(STREAM_PER_THREAD) }
    }

    pub fn prof_stamp_on(buf: &DeviceBuf, idx: u32, stream: &SideStream) -> Result {
        check(
            unsafe { ig_prof_stamp_on(buf.ptr() as *mut c_void, idx, stream.raw()) },
            "prof_stamp_on",
        )
    }

    pub fn rms_norm(out: &mut DeviceBuf, x: &DeviceBuf, w: &DeviceBuf, n: u32, rows: u32, eps: f32) -> Result {
        check(unsafe { ig_rms_norm(out.ptr_mut(), x.ptr(), w.ptr(), n, rows, eps) }, "rms_norm")
    }

    /// In-place rms_norm (kernel reads each element before writing it).
    pub fn rms_norm_inplace(x: &mut DeviceBuf, w: &DeviceBuf, n: u32, rows: u32, eps: f32) -> Result {
        check(unsafe { ig_rms_norm(x.ptr_mut(), x.ptr(), w.ptr(), n, rows, eps) }, "rms_norm")
    }

    /// V2 real-machine microbenchmark (B200): MMQ wins on large weight matrices
    /// (enough tile parallelism; a single read of ~35 MB of weights amortizes the
    /// fixed costs) and loses on small weights with small t (the fixed cost of
    /// three launches, quantize + stream-K + fixup, ~10-25 us, dominates, while
    /// the legacy single launch already sits at ~10 us latency). Tiered by
    /// in_dim*out_dim (weight elements) and n_tok, all 21 measured points land on
    /// the faster side:
    ///   >= 16M elements (q_b/attn_output 33.6M): MMQ at any t (1.25x at t=1)
    ///   >= 4M and n_tok >= 8 (idx_q_b 8.4M / q_a 4.2M): batched decode / prefill
    ///     take MMQ (1.11-3.16x); c1 single-sequence decode stays legacy (0.55-0.85x)
    ///   < 4M (kv_comp 2.1M / idx_kv_gate 0.5M / idx_proj 0.3M): always legacy
    ///     (MMQ is 2-3x slower: one tile, no parallelism, plus the fixed cost)
    /// Shapes outside the bench follow the same tiers (conservative: per-expert
    /// MoE at small t lands on legacy). The absolute bandwidth, 0.9-1.7 TB/s, is
    /// only 11-21% of the B200 peak; J configuration and stream-K split tuning
    /// are left for a later version.
    ///
    /// IG_UPMMQ overrides the automatic gating: =1 forces MMQ everywhere (for A-B comparison),
    /// =0 forces legacy everywhere (fallback switch). When the MMQ entry fails (insufficient
    /// scratch / growth rejected inside a capture, etc.) it degrades to a legacy retry, so the
    /// single-machine version is always usable.
    /// F5.4-R1-A2 pure measurement (IG_GEMM_KERNEL_LOG=1, off by default, zero behavior
    /// impact): logs one line on the first hit of each (variant, n_tok), giving the
    /// constructive baseline for "does the same operator use the same variant across n_tok".
    fn gemm_kernel_log(variant: &'static str, n_tok: u32) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("IG_GEMM_KERNEL_LOG").is_some()) {
            return;
        }
        static SEEN: std::sync::Mutex<Vec<(&'static str, u32)>> =
            std::sync::Mutex::new(Vec::new());
        let mut seen = match SEEN.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        if seen.iter().any(|(v, n)| *v == variant && *n == n_tok) {
            return;
        }
        seen.push((variant, n_tok));
        drop(seen);
        eprintln!("gemm-kernel variant={variant} n_tok={n_tok}");
    }

    /// F5.4-R1-A2-I: batch-invariant mode (`IG_BATCH_INVARIANT=1`, off by default, zero
    /// behavior impact). With =1, dense GEMM does no dispatch that varies with n_tok: q8_0
    /// takes per-token warp8 (same reduction order as n_tok=1), MMQ stream-K and int8-MMA
    /// split-K are disabled; K-quant disables the `n_tok>=32` GEMM. Cached in a `OnceLock`
    /// (same style as `mmq_route`); it does **not** rewrite the `IG_UPMMQ`/`IG_T2_WARP8`/
    /// `IG_NO_MMA` sub-switches via runtime `set_var` (initialization-order trap).
    ///
    /// **Extended 2026-09-21**: `pub` so the `ig-engine` o-proj MMQ gate can use it -- measured
    /// on B200 G-A2-1, under `IG_BATCH_INVARIANT=1` n_tok in {2..17} were bit-exact but
    /// **{32,64} failed**; the root cause was that the `t>=32` o-proj grouped MMQ in
    /// `real/dsv4.rs` was not constrained by BI; after adding `!batch_invariant()` every tier
    /// had `worst|dlogit|=0`.
    pub fn batch_invariant() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("IG_BATCH_INVARIANT").ok().as_deref() == Some("1"))
    }

    /// Stage-2 S2a: the auto-routing decision `matmul_q8_0` takes for this
    /// shape (public so the batch lane can pick the matching pre-quantized
    /// entry instead of guessing a codec). Visibility only — no behavior
    /// change for any existing caller.
    pub fn mmq_route_on(in_dim: u32, out_dim: u32, n_tok: u32) -> bool {
        mmq_route(in_dim, out_dim, n_tok)
    }

    fn mmq_route(in_dim: u32, out_dim: u32, n_tok: u32) -> bool {
        if batch_invariant() {
            return false; // unify on the legacy per-token warp8 reduction order
        }
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        // W0 re-open (2026-10-21): the so4pp M=8 bench measured the current MMQ
        // kernel faster than the 16-token tiled path on the three legacy
        // projections (kv_a 2.1M, idx_kv/idx_sc 1.05M), contradicting the older
        // K0-3 finding that kept m<2M on legacy. This switch exists only to settle
        // that contradiction with an engine-level A/B; default off.
        static T8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *T8.get_or_init(|| matches!(std::env::var("IG_Q8_MMQ_T8"), Ok(ref v) if v == "1")) {
            let m = (in_dim as u64) * (out_dim as u64);
            if n_tok == 8 && m >= 1_048_576 && m < 4_194_304 {
                return true;
            }
        }
        match *MODE.get_or_init(|| match std::env::var("IG_UPMMQ") {
            Ok(v) if v == "0" => 0,
            Ok(_) => 2,
            Err(_) => 1,
        }) {
            0 => false,
            2 => true,
            _ => {
                let m = (in_dim as u64) * (out_dim as u64);
                // Refined 2026-09-15 from the microbenchmark and an on-machine IG_UPMMQ attribution:
                //   t < 8 (small decode rows): all legacy (auto was ~2-4% slower than legacy on the machine);
                //   m >= 4.19M and t >= 8 (q_b/attn_output/idx_q_b/q_a) -> MMQ;
                //   m >= 2.0M and t >= 16 (kv_comp, 1.40x at bench t=64) -> MMQ;
                //   < 2M (idx_kv_gate/idx_proj) always legacy (MMQ 2-3x slower).
                (m >= 4_194_304 && n_tok >= 8) || (m >= 2_000_000 && n_tok >= 16)
            }
        }
    }

    pub fn matmul_q8_0(out: &mut DeviceBuf, w: &DeviceBuf, x: &DeviceBuf, in_dim: u32, out_dim: u32, n_tok: u32) -> Result {
        let mmq = mmq_route(in_dim, out_dim, n_tok);
        // IG_ATTN_AUX_STREAM=1: the MMQ body is stream-routed (its quantize and
        // its stream-K case, fixup included, follow the redirect), the legacy
        // `ig_q8_0_matmul` body is not. Under an active redirect an MMQ refusal
        // (scratch growth inside capture / an entry guard) must therefore be a
        // loud error: falling back would launch the GEMM on the OTHER stream and
        // race the side chain it belongs to.
        if mmq && launch_stream_active() {
            let ok = unsafe {
                ig_mmq_q8_0(
                    out.ptr_mut(),
                    w.ptr(),
                    x.ptr(),
                    in_dim,
                    out_dim,
                    n_tok,
                ) != 0
            };
            if !ok {
                return Err(Error(
                    "q8_0/mmq refused under the IG_ATTN_AUX_STREAM redirect (the legacy ig_q8_0_matmul body is not stream-routed, so the fallback is refused instead of launching on the main stream and racing the aux chain)",
                ));
            }
            gemm_kernel_log("q8_0/mmq", n_tok);
            return Ok(());
        }
        let r = unsafe {
            let (o, wp, xp) = (out.ptr_mut(), w.ptr(), x.ptr());
            if mmq && ig_mmq_q8_0(o, wp, xp, in_dim, out_dim, n_tok) != 0 {
                gemm_kernel_log("q8_0/mmq", n_tok);
                1
            } else {
                ig_q8_0_matmul(o, wp, xp, in_dim, out_dim, n_tok)
            }
        };
        check(r, "matmul_q8_0")
    }

    /// K3: grouped (MoE) Q8_0 GEMM via the vendored MMQ ids_dst/expert_bounds
    /// path. `w` is a contiguous [n_expert][out_dim][in_dim] Q8_0 expert tensor;
    /// `ids_src1_inv`/`ids_dst` are [n_tok*n_used] i32 and `expert_bounds` is
    /// [n_expert+1] i32 (built by `dsv4::moe_mmq_group`). Returns false when the
    /// entry refuses — the caller falls back to the legacy grouped kernels.
    #[allow(clippy::too_many_arguments)]
    pub fn mmq_q8_0_grouped(
        out: &mut DeviceBuf,
        w: &DeviceBuf,
        x: &DeviceBuf,
        ids_src1_inv: &DeviceBuf,
        ids_dst: &DeviceBuf,
        expert_bounds: &DeviceBuf,
        in_dim: u32,
        out_dim: u32,
        n_tok: u32,
        n_used: u32,
        n_expert: u32,
        ncols_max: u32,
        n_valid_rows: u32,
    ) -> bool {
        mmq_q8_0_grouped_at(
            out, 0, w, 0, x, 0, ids_src1_inv, ids_dst, expert_bounds, in_dim, out_dim, n_tok,
            n_used, n_expert, ncols_max, n_valid_rows,
        )
    }

    /// Offset twin of [`Self::mmq_q8_0_grouped`]: K3 S1′ keeps the down expert
    /// slab inside the MoE staging arena, so the weight base is a sub-range
    /// (`w_off`) of a larger buffer rather than a standalone allocation.
    #[allow(clippy::too_many_arguments)]
    pub fn mmq_q8_0_grouped_at(
        out: &mut DeviceBuf,
        out_off: usize,
        w: &DeviceBuf,
        w_off: usize,
        x: &DeviceBuf,
        x_off: usize,
        ids_src1_inv: &DeviceBuf,
        ids_dst: &DeviceBuf,
        expert_bounds: &DeviceBuf,
        in_dim: u32,
        out_dim: u32,
        n_tok: u32,
        n_used: u32,
        n_expert: u32,
        ncols_max: u32,
        n_valid_rows: u32,
    ) -> bool {
        unsafe {
            ig_mmq_q8_0_grouped(
                out.ptr_mut_at(out_off),
                w.ptr_at(w_off),
                x.ptr_at(x_off),
                ids_src1_inv.ptr(),
                ids_dst.ptr(),
                expert_bounds.ptr(),
                in_dim,
                out_dim,
                n_tok,
                n_used,
                n_expert,
                ncols_max,
                n_valid_rows,
            ) != 0
        }
    }

    /// MXFP4 twin of [`Self::mmq_q8_0_grouped_at`] (K3 A). The act/weight
    /// formats differ (FP4 activation layout on Blackwell), so a separate
    /// entry; returns false on archs without the FP4 MMQ config.
    #[allow(clippy::too_many_arguments)]
    pub fn mmq_mxfp4_grouped_at(
        out: &mut DeviceBuf,
        out_off: usize,
        w: &DeviceBuf,
        w_off: usize,
        x: &DeviceBuf,
        x_off: usize,
        ids_src1_inv: &DeviceBuf,
        ids_dst: &DeviceBuf,
        expert_bounds: &DeviceBuf,
        in_dim: u32,
        out_dim: u32,
        n_tok: u32,
        n_used: u32,
        n_expert: u32,
        ncols_max: u32,
        n_valid_rows: u32,
    ) -> bool {
        unsafe {
            ig_mmq_mxfp4_grouped(
                out.ptr_mut_at(out_off),
                w.ptr_at(w_off),
                x.ptr_at(x_off),
                ids_src1_inv.ptr(),
                ids_dst.ptr(),
                expert_bounds.ptr(),
                in_dim,
                out_dim,
                n_tok,
                n_used,
                n_expert,
                ncols_max,
                n_valid_rows,
            ) != 0
        }
    }

    /// S4-lite-K2 (a): [`Self::mmq_mxfp4_grouped_at`] with an explicit MMQ
    /// tile width. `j_force == 0` reproduces the K3 automatic J sweep; a
    /// pinned J keeps the grouped-MoE tiles narrow so the empty column tiles
    /// exit at the jt*J >= col_diff guard instead of sweeping the whole padded
    /// column budget. `ncols_max` must still be a true upper bound on the
    /// largest expert group (the grid is ceil(ncols_max/J) tiles wide).
    /// Returns false when the arch has no config for that J (caller falls back).
    #[allow(clippy::too_many_arguments)]
    pub fn mmq_mxfp4_grouped_at_j(
        out: &mut DeviceBuf,
        out_off: usize,
        w: &DeviceBuf,
        w_off: usize,
        x: &DeviceBuf,
        x_off: usize,
        ids_src1_inv: &DeviceBuf,
        ids_dst: &DeviceBuf,
        expert_bounds: &DeviceBuf,
        in_dim: u32,
        out_dim: u32,
        n_tok: u32,
        n_used: u32,
        n_expert: u32,
        ncols_max: u32,
        n_valid_rows: u32,
        j_force: u32,
    ) -> bool {
        unsafe {
            ig_mmq_mxfp4_grouped_j(
                out.ptr_mut_at(out_off),
                w.ptr_at(w_off),
                x.ptr_at(x_off),
                ids_src1_inv.ptr(),
                ids_dst.ptr(),
                expert_bounds.ptr(),
                in_dim,
                out_dim,
                n_tok,
                n_used,
                n_expert,
                ncols_max,
                n_valid_rows,
                j_force,
            ) != 0
        }
    }

    /// Q8_0 twin of [`Self::mmq_mxfp4_grouped_at_j`].
    #[allow(clippy::too_many_arguments)]
    pub fn mmq_q8_0_grouped_at_j(
        out: &mut DeviceBuf,
        out_off: usize,
        w: &DeviceBuf,
        w_off: usize,
        x: &DeviceBuf,
        x_off: usize,
        ids_src1_inv: &DeviceBuf,
        ids_dst: &DeviceBuf,
        expert_bounds: &DeviceBuf,
        in_dim: u32,
        out_dim: u32,
        n_tok: u32,
        n_used: u32,
        n_expert: u32,
        ncols_max: u32,
        n_valid_rows: u32,
        j_force: u32,
    ) -> bool {
        unsafe {
            ig_mmq_q8_0_grouped_j(
                out.ptr_mut_at(out_off),
                w.ptr_at(w_off),
                x.ptr_at(x_off),
                ids_src1_inv.ptr(),
                ids_dst.ptr(),
                expert_bounds.ptr(),
                in_dim,
                out_dim,
                n_tok,
                n_used,
                n_expert,
                ncols_max,
                n_valid_rows,
                j_force,
            ) != 0
        }
    }

    /// Pre-allocate the q8_0 prequant scratch on the CURRENT device so a
    /// later matmul_q8_0 inside a CUDA-graph capture hits the cached
    /// pointer: cudaMalloc is illegal mid-capture.
    /// Selects this HOST THREAD's scratch-arena lane (0 or 1) for the
    /// process-global preq/octet/nvfp4-act/gqa-split arenas. The
    /// IG_PIPE prefill sets 1 on its second worker thread so the two
    /// lanes never share a staging buffer mid-flight.
    pub fn set_lane(lane: u32) {
        unsafe { ig_set_lane(lane as i32) }
    }

    /// Allocates the current thread-lane's scratch arenas on the CURRENT
    /// device at their floors (first-use cudaMalloc stalls move out of
    /// the timed prefill). Call once per (device, lane).
    pub fn lane_prewarm() {
        unsafe { ig_lane_prewarm() }
    }

    pub fn preq_scratch_reserve(bytes: u64) -> Result {
        check(unsafe { ig_preq_scratch_reserve(bytes) }, "preq_scratch_reserve")
    }

    /// True when the preq arena selected by the CURRENT launch-stream redirect
    /// (the main lane's slot, or the IG_ATTN_AUX_STREAM aux slot) already holds
    /// at least `bytes`. Pure host read; the engine uses it after its
    /// pre-capture reserve so a missing aux MMQ scratch fails on the host.
    pub fn preq_scratch_covers(bytes: u64) -> bool {
        unsafe { ig_preq_scratch_covers(bytes) != 0 }
    }

    /// Banked matmul: x is n_tok*n_bank contiguous pseudo-rows of in_dim,
    /// w is n_bank stacked [out_dim x in_dim] q8_0 matrices, pseudo-row j
    /// multiplies bank j % n_bank (deepseek4's grouped output projection
    /// in ONE launch, bitwise identical to the per-bank loop).
    pub fn matmul_q8_0_banked(out: &mut DeviceBuf, w: &DeviceBuf, x: &DeviceBuf, in_dim: u32, out_dim: u32, n_bank: u32, n_tok: u32) -> Result {
        check(unsafe { ig_q8_0_matmul_banked(out.ptr_mut(), w.ptr(), x.ptr(), in_dim, out_dim, n_bank, n_tok) }, "matmul_q8_0_banked")
    }

    /// SO-4'' (`IG_DENSE_MMQ=1`, default off): one bank of the banked
    /// o-projection through the dense Q8_0 MMQ entry, with the (token, bank)
    /// row stride on the activation and the output side. `out_off` / `w_off` /
    /// `x_off` are byte offsets into the buffers: bank `b` of an `n_bank`-way
    /// stack owns x rows `b, b+n_bank, ...` (stride `n_bank*in_dim` floats),
    /// dst rows likewise (stride `n_bank*out_dim` floats) and the weight
    /// sub-matrix `[out_dim][in_dim]` at `b*out_dim*in_dim/32*34` bytes.
    /// Returns false when the MMQ entry refuses (arch/scratch/geometry); the
    /// caller keeps the shipped kernel and logs the refusal.
    #[allow(clippy::too_many_arguments)]
    pub fn mmq_q8_0_strided(
        out: &mut DeviceBuf,
        out_off: usize,
        w: &DeviceBuf,
        w_off: usize,
        x: &DeviceBuf,
        x_off: usize,
        in_dim: u32,
        out_dim: u32,
        n_tok: u32,
        x_row_stride: u32,
        out_row_stride: u32,
    ) -> bool {
        unsafe {
            ig_mmq_q8_0_strided(
                out.ptr_mut_at(out_off),
                w.ptr_at(w_off),
                x.ptr_at(x_off),
                in_dim,
                out_dim,
                n_tok,
                x_row_stride,
                out_row_stride,
            ) != 0
        }
    }

    /// matmul_q8_0 with byte offsets into each buffer (deepseek4's
    /// grouped output projection launches one bank per offset triple).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_q8_0_off(out: &mut DeviceBuf, out_off: usize, w: &DeviceBuf, w_off: usize, x: &DeviceBuf, x_off: usize, in_dim: u32, out_dim: u32, n_tok: u32) -> Result {
        debug_assert!(out_off < out.bytes() && w_off < w.bytes() && x_off < x.bytes());
        let r = unsafe {
            let o = (out.ptr_mut() as *mut u8).add(out_off) as *mut c_void;
            let w = (w.ptr() as *const u8).add(w_off) as *const c_void;
            let x = (x.ptr() as *const u8).add(x_off) as *const c_void;
            let mmq = mmq_route(in_dim, out_dim, n_tok);
            if mmq && ig_mmq_q8_0(o, w, x, in_dim, out_dim, n_tok) != 0 {
                gemm_kernel_log("q8_0_off/mmq", n_tok);
                1
            } else {
                ig_q8_0_matmul(o, w, x, in_dim, out_dim, n_tok)
            }
        };
        check(r, "matmul_q8_0_off")
    }

    /// Dense matmul over a K-quant weight matrix; `xq` holds q8_K-quantized
    /// activations (quantize_q8_k) - the lm-head path for K-quant files.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_kq(out: &mut DeviceBuf, w: &DeviceBuf, xq: &DeviceBuf, in_dim: u32, out_dim: u32, n_tok: u32, row_bytes: u64, quant: u32) -> Result {
        check(unsafe { ig_matmul_kq(out.ptr_mut(), w.ptr(), xq.ptr(), in_dim, out_dim, n_tok, row_bytes, quant) }, "matmul_kq")
    }

    /// DSA indexer wrappers (GLM-5.2 lightning indexer).
    #[allow(clippy::too_many_arguments)]
    pub fn idx_rope0(x: &mut DeviceBuf, n_tok: u32, n_head: u32, head_dim: u32, rot_dim: u32, pos0: u32, r: &RopeCfg, ext_factor: f32, attn_factor: f32) -> Result {
        check(unsafe { ig_idx_rope0(x.ptr_mut(), n_tok, n_head, head_dim, rot_dim, pos0, r.n_ctx_orig, r.freq_base, r.freq_scale, ext_factor, attn_factor, r.beta_fast, r.beta_slow) }, "idx_rope0")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn idx_store_k(raw_k: &DeviceBuf, w: &DeviceBuf, b: &DeviceBuf, cache: &mut DeviceBuf, pos0: u32, n_tok: u32, cache_cap: u32, head_dim: u32, rot_dim: u32, eps: f32, r: &RopeCfg, ext_factor: f32, attn_factor: f32, fp8: u32) -> Result {
        check(unsafe { ig_idx_store_k(raw_k.ptr(), w.ptr(), b.ptr(), cache.ptr_mut(), pos0, n_tok, cache_cap, head_dim, rot_dim, r.n_ctx_orig, eps, r.freq_base, r.freq_scale, ext_factor, attn_factor, r.beta_fast, r.beta_slow, fp8) }, "idx_store_k")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn idx_score_one(scores: &mut DeviceBuf, q: &DeviceBuf, weights: &DeviceBuf, cache: &DeviceBuf, n_rows: u32, n_head: u32, head_dim: u32, scale: f32, fp8: u32) -> Result {
        check(unsafe { ig_idx_score_one(scores.ptr_mut(), q.ptr(), weights.ptr(), cache.ptr(), n_rows, n_head, head_dim, scale, fp8) }, "idx_score_one")
    }

    pub fn idx_topk(selected: &mut DeviceBuf, scores: &DeviceBuf, n_rows: u32, top_k: u32) -> Result {
        check(unsafe { ig_idx_topk(selected.ptr_mut(), scores.ptr(), n_rows, top_k) }, "idx_topk")
    }

    /// Per-token top-k over a batch score matrix: row list for token t
    /// lands at selected[t*top_k..]. One bitonic launch per token.
    pub fn idx_topk_batch(selected: &mut DeviceBuf, scores: &DeviceBuf, n_rows: u32, n_tok: u32, top_k: u32) -> Result {
        for t in 0..n_tok as usize {
            let sel = unsafe { (selected.ptr_mut() as *mut u8).add(t * top_k as usize * 4) };
            let sc = unsafe { (scores.ptr() as *const u8).add(t * n_rows as usize * 4) };
            check(unsafe { ig_idx_topk(sel as *mut c_void, sc as *const c_void, n_rows, top_k) }, "idx_topk_batch")?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn idx_scores_batch(scores: &mut DeviceBuf, q: &DeviceBuf, weights: &DeviceBuf, cache: &DeviceBuf, q16: Option<&mut DeviceBuf>, n_rows: u32, n_tok: u32, pos0: u32, n_head: u32, head_dim: u32, scale: f32, fp8: u32) -> Result {
        check(unsafe { ig_idx_scores_batch(scores.ptr_mut(), q.ptr(), weights.ptr(), cache.ptr(), q16.map_or(std::ptr::null_mut(), |b| b.ptr_mut()), n_rows, n_tok, pos0, n_head, head_dim, scale, fp8) }, "idx_scores_batch")
    }

    /// K2-1: dsv4 indexer query prep - per (token, head) row of the
    /// [n_tok][n_head][head_dim] f32 q projection, in place: YaRN rope
    /// over the last n_rot dims at the row's own position (pos_arr when
    /// given, else pos0 + row), then hadamard128 + e2m1 QAT. The device
    /// twin of dsv4.rs's host rope_tail_host + qat_row pair; head_dim
    /// must be 128 (QAT width).
    #[allow(clippy::too_many_arguments)]
    pub fn dsv4_idx_qprep(x: &mut DeviceBuf, pos_arr: Option<&DeviceBuf>, n_tokens: u32, n_head: u32, head_dim: u32, n_rot: u32, pos0: u32, r: &RopeCfg) -> Result {
        check(
            unsafe {
                ig_dsv4_idx_qprep(x.ptr_mut(), pos_arr.map_or(std::ptr::null(), |b| b.ptr()), n_tokens, n_head, head_dim, n_rot, pos0, r.n_ctx_orig, r.freq_base, r.freq_scale, r.ext_factor, r.attn_factor, r.beta_fast, r.beta_slow)
            },
            "dsv4_idx_qprep",
        )
    }

    /// K2-1: f32-cache indexer scoring (dsv4 compressed-cache format):
    /// per cache row score = sum_h relu(q_h . k_row) * w_h * scale.
    /// q_off/w_off are byte offsets into q/weights selecting this
    /// token's rows (block batches carry [T] rows). seq_lens[0] =
    /// n_rows is stored as a side effect so the TRT radix top-k launch
    /// that follows on the same stream finds it ready (replaces a
    /// per-token blocking 4-byte H2D memcpy).
    /// A2.10 5-5: cap is the constant capacity the launch is sized for (the
    /// recorded graph cannot re-bake a growing width); the live row count comes
    /// from rows_dev, written outside the capture. In the eager path the caller
    /// passes cap == rows, so the dispatch is byte-identical to before.
    #[allow(clippy::too_many_arguments)]
    pub fn idx_score_one_f32(scores: &mut DeviceBuf, seq_lens: &mut DeviceBuf, rows_dev: &DeviceBuf, q: &DeviceBuf, q_off: usize, weights: &DeviceBuf, w_off: usize, cache: &DeviceBuf, cap: u32, n_head: u32, head_dim: u32, scale: f32) -> Result {
        debug_assert!(q_off < q.bytes() && w_off < weights.bytes());
        check(
            unsafe {
                let qp = (q.ptr() as *const u8).add(q_off) as *const c_void;
                let wp = (weights.ptr() as *const u8).add(w_off) as *const c_void;
                ig_idx_score_one_f32(scores.ptr_mut(), seq_lens.ptr_mut(), rows_dev.ptr(), qp, wp, cache.ptr(), cap, n_head, head_dim, scale)
            },
            "idx_score_one_f32",
        )
    }

    /// Stage-1.4 idx_select: batched warp-per-row twin of `idx_score_one_f32`
    /// (Stage-1.4 defaults2 factory default; an explicit
    /// `IG_IDX_SCORE_BATCH=0` restores the shipped kernel). Same arguments and same side effects (seq_lens[0] = n_rows,
    /// -INFINITY beyond the live width), and the same arithmetic order - the
    /// kernel only changes the parallel decomposition, so the f32 scores are
    /// bit-identical for the DSV4 indexer shape (head_dim == 128, n_head any).
    /// Any other width is REFUSED here (nonzero glue return -> Err): the caller
    /// must keep the shipped kernel, and nothing falls back silently.
    #[allow(clippy::too_many_arguments)]
    pub fn idx_score_one_f32_batched(scores: &mut DeviceBuf, seq_lens: &mut DeviceBuf, rows_dev: &DeviceBuf, q: &DeviceBuf, q_off: usize, weights: &DeviceBuf, w_off: usize, cache: &DeviceBuf, cap: u32, n_head: u32, head_dim: u32, scale: f32) -> Result {
        debug_assert!(q_off < q.bytes() && w_off < weights.bytes());
        check(
            unsafe {
                let qp = (q.ptr() as *const u8).add(q_off) as *const c_void;
                let wp = (weights.ptr() as *const u8).add(w_off) as *const c_void;
                ig_idx_score_one_f32_batched(scores.ptr_mut(), seq_lens.ptr_mut(), rows_dev.ptr(), qp, wp, cache.ptr(), cap, n_head, head_dim, scale)
            },
            "idx_score_one_f32_batched",
        )
    }

    /// K2-1: rewrite the [n_rows] u8 allowed-mask row from the top-k
    /// index set (zero all, then set 1 at each selected column).
    /// A2.10 5-5: the live width is the rows_dev device scalar; cap bounds the
    /// zeroing (the prewrite also zeroes the tail beyond the live width).
    pub fn idx_mask_scatter(mask: &mut DeviceBuf, indices: &DeviceBuf, rows_dev: &DeviceBuf, cap: u32, top_k: u32) -> Result {
        check(unsafe { ig_idx_mask_scatter(mask.ptr_mut(), indices.ptr(), rows_dev.ptr(), cap, top_k) }, "idx_mask_scatter")
    }

    /// A2.10 5-5: stream-ordered one-thread store into a device scalar. Used by
    /// the prewrite (outside every capture region) to publish the current
    /// indexer width; never call it inside a capture (the recorded scalar write
    /// would freeze the capture step's width).
    pub fn store_i32_async(dst: &mut DeviceBuf, v: i32) -> Result {
        debug_assert!(dst.bytes() >= 4);
        check(unsafe { ig_store_i32(dst.ptr_mut() as *mut i32, v) }, "store_i32")
    }

    /// K2-1: blocks-per-row the TRT decode top-k dispatches to; size
    /// the aux pair (each bp * top_k f32/i32) with this before
    /// idx_topk_radix (worst case 10 blocks/row).
    pub fn idx_topk_radix_blocks_per_row(n_rows: i32) -> i32 {
        unsafe { ig_idx_topk_radix_blocks_per_row(n_rows) }
    }

    /// K2-1: single-row fp32 decode top-k via the vendored TRT-LLM
    /// IndexerTopK (insertion / radix / split-work tiers). A refusal
    /// (pre-Hopper, shape error, missing aux) surfaces as Err so the
    /// engine can fall back to the host selector. A2.10 5-5: num_columns is
    /// the constant capacity; the live row count is read on the device from
    /// seq_lens[0] (written by idx_score_one_f32), so a captured graph replays
    /// unchanged while the context grows.
    #[allow(clippy::too_many_arguments)]
    pub fn idx_topk_radix(indices: &mut DeviceBuf, scores: &DeviceBuf, seq_lens: &DeviceBuf, aux_logits: &mut DeviceBuf, aux_indices: &mut DeviceBuf, num_columns: i32, top_k: i32) -> Result {
        check(unsafe { ig_idx_topk_radix(indices.ptr_mut(), scores.ptr(), seq_lens.ptr(), aux_logits.ptr_mut(), aux_indices.ptr_mut(), num_columns, top_k) }, "idx_topk_radix")
    }

    /// S-4 M1: row-batched f32 indexer scoring for one prefill sub-chunk.
    /// `scores` is `n_tokens` rows of `cap` f32; the per-row causal width is
    /// derived on the device from `pos0`/`ratio`/`n_idx_base` with the same
    /// integer expression the engine's emit schedule uses, and published to
    /// `seq_lens[n_tokens]` for the batched top-k's valid-count consumption.
    /// Each (token, row) score is bit-identical to the single-row batched
    /// scorer (same device body). head_dim != 128 is refused loudly (Err).
    #[allow(clippy::too_many_arguments)]
    pub fn idx_score_rows_batched(scores: &mut DeviceBuf, seq_lens: &mut DeviceBuf, q: &DeviceBuf, q_off: usize, weights: &DeviceBuf, w_off: usize, cache: &DeviceBuf, cap: u32, n_tokens: u32, pos0: u32, ratio: u32, n_idx_base: u32, n_head: u32, head_dim: u32, scale: f32) -> Result {
        debug_assert!(q_off < q.bytes() && w_off < weights.bytes());
        check(
            unsafe {
                let qp = (q.ptr() as *const u8).add(q_off) as *const c_void;
                let wp = (weights.ptr() as *const u8).add(w_off) as *const c_void;
                ig_idx_score_rows_batched(scores.ptr_mut(), seq_lens.ptr_mut(), qp, wp, cache.ptr(), cap, n_tokens, pos0, ratio, n_idx_base, n_head, head_dim, scale)
            },
            "idx_score_rows_batched",
        )
    }

    /// S-4 M1: row-batched fp32 decode top-k (vendored IndexerTopK with
    /// numRows > 1). `scores` is `num_rows` rows of `stride0` f32, the valid
    /// count per row comes from `seq_lens` (written by
    /// ig_idx_score_rows_batched), indices land in `indices[num_rows*top_k]`.
    /// A refusal (pre-Hopper, shape error, missing aux, launch budget) is Err,
    /// never a silent partial fill.
    #[allow(clippy::too_many_arguments)]
    pub fn idx_topk_radix_rows(indices: &mut DeviceBuf, scores: &DeviceBuf, seq_lens: &DeviceBuf, aux_logits: &mut DeviceBuf, aux_indices: &mut DeviceBuf, num_rows: i32, num_columns: i32, stride0: i32, top_k: i32) -> Result {
        check(unsafe { ig_idx_topk_radix_rows(indices.ptr_mut(), scores.ptr(), seq_lens.ptr(), aux_logits.ptr_mut(), aux_indices.ptr_mut(), num_rows, num_columns, stride0, top_k) }, "idx_topk_radix_rows")
    }

    /// S-4 M1: blocks-per-row the ROW-BATCHED top-k dispatches to. The caller
    /// compares this against `idx_topk_radix_blocks_per_row(num_columns)` (the
    /// single-row dispatch) and refuses the batched lane when they differ, so
    /// the batched launch can never silently change the selection's dispatch
    /// tier (and with it the tie-break of an exact-score tie).
    pub fn idx_topk_radix_rows_blocks_per_row(num_rows: i32, num_columns: i32) -> i32 {
        unsafe { ig_idx_topk_radix_rows_blocks_per_row(num_rows, num_columns) }
    }

    /// S-4 M1: rewrite `num_rows` visibility rows of `cap` bytes each from the
    /// per-row valid counts and the per-row top-k index sets. Rows whose width
    /// does not exceed `top_k` receive the identity selection (all visible rows
    /// selected), so one launch covers gate-closed and gate-open rows alike.
    pub fn idx_mask_scatter_rows(mask: &mut DeviceBuf, off: usize, indices: &DeviceBuf, widths: &DeviceBuf, num_rows: u32, cap: u32, top_k: u32) -> Result {
        debug_assert!(off < mask.bytes());
        check(
            unsafe {
                let mp = (mask.ptr_mut() as *mut u8).add(off) as *mut c_void;
                ig_idx_mask_scatter_rows(mp, indices.ptr(), widths.ptr(), num_rows, cap, top_k)
            },
            "idx_mask_scatter_rows",
        )
    }

    pub fn matmul_f32(out: &mut DeviceBuf, w: &DeviceBuf, x: &DeviceBuf, in_dim: u32, out_dim: u32, n_tok: u32) -> Result {
        check(unsafe { ig_matmul_f32(out.ptr_mut(), w.ptr(), x.ptr(), in_dim, out_dim, n_tok) }, "matmul_f32")
    }

    /// Stage-2 P4e2 (IG_DENSE_WQ): one f32 activation row against fp8 e4m3
    /// weights with bf16 per-(row, 32-K block) scales (the layout
    /// `quant_convert::quantize_w_f32_per32` produces and
    /// `dequant_w_fp8_per32` mirrors). `out` is `out_dim` f32; the armed
    /// decode lane is `n_tok == 1` only, so there is no batch axis here.
    pub fn dense_wq_gemv(out: &mut DeviceBuf, w: &DeviceBuf, ws: &DeviceBuf, x: &DeviceBuf, in_dim: u32, out_dim: u32) -> Result {
        check(unsafe { ig_dense_wq_gemv(out.ptr_mut(), w.ptr(), ws.ptr(), x.ptr(), in_dim, out_dim) }, "dense_wq_gemv")
    }

    pub fn scale(x: &mut DeviceBuf, n: u32, c: f32) -> Result {
        check(unsafe { ig_scale(x.ptr_mut(), n, c) }, "scale")
    }

    /// Fill columns keep..row_w of each row with v (inkling padded-vocab
    /// logit poison).
    pub fn fill_row_tail(x: &mut DeviceBuf, rows: u32, row_w: u32, keep: u32, v: f32) -> Result {
        check(unsafe { ig_fill_row_tail(x.ptr_mut(), rows, row_w, keep, v) }, "fill_row_tail")
    }

    pub fn softcap(x: &mut DeviceBuf, n: u32, cap: f32) -> Result {
        check(unsafe { ig_softcap(x.ptr_mut(), n, cap) }, "softcap")
    }

    pub fn router_scale_selected(w: &mut DeviceBuf, sel: &DeviceBuf, scale: &DeviceBuf, n: u32, n_expert: u32) -> Result {
        check(unsafe { ig_router_scale_selected(w.ptr_mut(), sel.ptr(), scale.ptr(), n, n_expert) }, "router_scale_selected")
    }

    /// act_op: 0 = silu (swiglu), 1 = gelu tanh (Gemma)
    pub fn swiglu(out: &mut DeviceBuf, gate: &DeviceBuf, up: &DeviceBuf, n: u32, clamp: f32, weight: f32, act_op: u32) -> Result {
        check(unsafe { ig_swiglu(out.ptr_mut(), gate.ptr(), up.ptr(), n, clamp, weight, act_op) }, "swiglu")
    }

    /// Alignment-B: grouped masked swiglu over the DeepGEMM contiguous layout
    /// [m_total, dim]. Group g's valid rows are the compact CSR rows
    /// bounds[g]..bounds[g+1], which live at abounds[g] in that layout; the
    /// padding rows are never read and max_count is a host upper bound on any
    /// group count.
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_masked(
        out: &mut DeviceBuf,
        gate: &DeviceBuf,
        up: &DeviceBuf,
        bounds: &DeviceBuf,
        abounds: &DeviceBuf,
        dim: u32,
        num_groups: u32,
        max_count: u32,
        clamp: f32,
        weight: f32,
        act_op: u32,
    ) -> Result {
        swiglu_masked_on(
            out, gate, up, bounds, abounds, dim, num_groups, max_count, clamp, weight, act_op,
            std::ptr::null_mut(),
        )
    }

    /// EP overlap lane: the same grouped masked swiglu launched on an explicit
    /// stream (null keeps the per-thread default stream). The stream is an
    /// opaque CUDA handle, never dereferenced in Rust.
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub fn swiglu_masked_on(
        out: &mut DeviceBuf,
        gate: &DeviceBuf,
        up: &DeviceBuf,
        bounds: &DeviceBuf,
        abounds: &DeviceBuf,
        dim: u32,
        num_groups: u32,
        max_count: u32,
        clamp: f32,
        weight: f32,
        act_op: u32,
        stream: *mut std::ffi::c_void,
    ) -> Result {
        check(
            unsafe {
                ig_swiglu_masked(
                    out.ptr_mut(),
                    gate.ptr(),
                    up.ptr(),
                    bounds.ptr(),
                    abounds.ptr(),
                    dim,
                    num_groups,
                    max_count,
                    clamp,
                    weight,
                    act_op,
                    stream,
                )
            },
            "swiglu_masked",
        )
    }

    /// K3 3c: per-row weighted swiglu, `out[row][i] = glu(gate,up,act_op) * weight[row]`
    /// over `n_rows` rows of `dim` (the MMQ MoE pair path, router weight per pair).
    pub fn swiglu_rows(
        out: &mut DeviceBuf,
        gate: &DeviceBuf,
        up: &DeviceBuf,
        weight: &DeviceBuf,
        dim: u32,
        n_rows: u32,
        clamp: f32,
        act_op: u32,
    ) -> Result {
        check(
            unsafe {
                ig_swiglu_rows(
                    out.ptr_mut(),
                    gate.ptr(),
                    up.ptr(),
                    weight.ptr(),
                    dim,
                    n_rows,
                    clamp,
                    act_op,
                )
            },
            "swiglu_rows",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_pair_swiglu_grouped(mid: &mut DeviceBuf, gptrs: &DeviceBuf, starts: &DeviceBuf, pairs: &DeviceBuf, weights: &DeviceBuf, xq: &DeviceBuf, in_dim: u32, mid_dim: u32, n_used: u32, n_group: u32, row_bytes: u64, quant: u32, act_op: u32) -> Result {
        check(unsafe { ig_moe_pair_swiglu_grouped(mid.ptr_mut(), gptrs.ptr(), starts.ptr(), pairs.ptr(), weights.ptr(), xq.ptr(), in_dim, mid_dim, n_used, n_group, row_bytes, quant, act_op) }, "moe_pair_swiglu_grouped")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_grouped(partial: &mut DeviceBuf, gptrs: &DeviceBuf, starts: &DeviceBuf, pairs: &DeviceBuf, midq: &DeviceBuf, mid_dim: u32, out_dim: u32, n_used: u32, n_group: u32, row_bytes: u64, quant: u32) -> Result {
        check(unsafe { ig_moe_down_grouped(partial.ptr_mut(), gptrs.ptr(), starts.ptr(), pairs.ptr(), midq.ptr(), mid_dim, out_dim, n_used, n_group, row_bytes, quant) }, "moe_down_grouped")
    }

    /// Single-stream (see the DeviceBuf::write comment): cudaMemset goes to the legacy NULL
    /// stream and is unordered with kernels on the per-thread stream (zero of grp_partial
    /// reordered with moe_down_grouped means dirty accumulation); changed to async on the
    /// per-thread stream + stream sync.
    pub fn zero(buf: &mut DeviceBuf, bytes: usize) -> Result {
        extern "C" {
            fn cudaMemsetAsync(dst: *mut c_void, val: i32, bytes: usize, stream: *mut c_void) -> i32;
        }
        check_rt(
            unsafe { cudaMemsetAsync(buf.ptr_mut(), 0, bytes, STREAM_PER_THREAD) },
            "cudaMemsetAsync",
        )?;
        sync_per_thread()
    }

    /// Byte-zero a device buffer on the per-thread stream **without** draining
    /// it. Same single-stream contract as `zero` (the zeroed bytes are ordered
    /// before every later kernel/copy on that stream), but no host wait: the
    /// caller owns the ordering. Used by the alignment-A de-blocking lane,
    /// where the per-layer `zero(moe_out)` used to serialise the host against
    /// the device pipeline.
    pub fn zero_async(buf: &mut DeviceBuf, bytes: usize) -> Result {
        extern "C" {
            fn cudaMemsetAsync(dst: *mut c_void, val: i32, bytes: usize, stream: *mut c_void) -> i32;
        }
        check_rt(
            unsafe { cudaMemsetAsync(buf.ptr_mut(), 0, bytes, STREAM_PER_THREAD) },
            "cudaMemsetAsync async",
        )
    }

    /// A2.10 5-5: zero [off, off + bytes) of a device buffer on the per-thread
    /// stream without draining it (the allowed-mask tail clear that makes a
    /// constant-bound scan safe).
    pub fn zero_async_at(buf: &mut DeviceBuf, off: usize, bytes: usize) -> Result {
        assert!(off + bytes <= buf.bytes, "zero_async_at out of range");
        extern "C" {
            fn cudaMemsetAsync(dst: *mut c_void, val: i32, bytes: usize, stream: *mut c_void) -> i32;
        }
        check_rt(
            unsafe {
                cudaMemsetAsync(
                    (buf.ptr_mut() as *mut u8).add(off) as *mut c_void,
                    0,
                    bytes,
                    STREAM_PER_THREAD,
                )
            },
            "cudaMemsetAsync at",
        )
    }

    /// A2.10 5-3 P0-4: byte fill on the per-thread stream (cudaMemsetAsync with
    /// an arbitrary byte). Same single-stream contract as zero; used to write
    /// the -1 (all-ones) DeepEP receive top-k padding on the device instead of
    /// a host Vec H2D inside the capture region.
    pub fn fill_bytes(buf: &mut DeviceBuf, val: u8, bytes: usize) -> Result {
        extern "C" {
            fn cudaMemsetAsync(dst: *mut c_void, val: i32, bytes: usize, stream: *mut c_void) -> i32;
        }
        check_rt(
            unsafe { cudaMemsetAsync(buf.ptr_mut(), val as i32, bytes, STREAM_PER_THREAD) },
            "cudaMemsetAsync",
        )?;
        sync_per_thread()
    }

    /// [`Self::fill_bytes`] over `[off, off + bytes)` without
    /// draining the per-thread stream (inert routes of padding rows).
    pub fn fill_bytes_at(buf: &mut DeviceBuf, off: usize, val: u8, bytes: usize) -> Result {
        assert!(off + bytes <= buf.bytes, "fill_bytes_at out of range");
        extern "C" {
            fn cudaMemsetAsync(dst: *mut c_void, val: i32, bytes: usize, stream: *mut c_void) -> i32;
        }
        check_rt(
            unsafe {
                cudaMemsetAsync((buf.ptr_mut() as *mut u8).add(off) as *mut c_void, val as i32, bytes, STREAM_PER_THREAD)
            },
            "cudaMemsetAsync fill at",
        )
    }

    pub fn moe_slot_sum(out: &mut DeviceBuf, partial: &DeviceBuf, out_dim: u32, n_used: u32, n_tok: u32) -> Result {
        check(unsafe { ig_moe_slot_sum(out.ptr_mut(), partial.ptr(), out_dim, n_used, n_tok) }, "moe_slot_sum")
    }

    /// S4-lite-K2 (a): [`Self::moe_slot_sum`] that drops the padded slots the
    /// grouped-MMQ down projection never wrote (`ids_inv[pair] < 0`).
    pub fn moe_slot_sum_masked(
        out: &mut DeviceBuf,
        partial: &DeviceBuf,
        ids_inv: &DeviceBuf,
        out_dim: u32,
        n_used: u32,
        n_tok: u32,
    ) -> Result {
        check(
            unsafe {
                ig_moe_slot_sum_masked(
                    out.ptr_mut(),
                    partial.ptr(),
                    ids_inv.ptr(),
                    out_dim,
                    n_used,
                    n_tok,
                )
            },
            "moe_slot_sum_masked",
        )
    }

    /// Adds sum_s w_s * b_down_s to a finished down-projection output.
    /// No-op unless some expert carries a down bias; only gpt-oss does.
    pub fn moe_down_bias(out: &mut DeviceBuf, ptrs: &DeviceBuf, weights: &DeviceBuf, out_dim: u32, n_used: u32, n_tok: u32) -> Result {
        check(unsafe { ig_moe_down_bias(out.ptr_mut(), ptrs.ptr(), weights.ptr(), out_dim, n_used, n_tok) }, "moe_down_bias")
    }

    /// Adds a [dim] bias vector to each of `rows` rows, in place.
    pub fn add_bias_rows(x: &mut DeviceBuf, bias: &DeviceBuf, dim: u32, rows: u32) -> Result {
        check(unsafe { ig_add_bias_rows(x.ptr_mut(), bias.ptr(), dim, rows) }, "add_bias_rows")
    }

    pub fn add(out: &mut DeviceBuf, a: &DeviceBuf, b: &DeviceBuf, n: u32) -> Result {
        check(unsafe { ig_add(out.ptr_mut(), a.ptr(), b.ptr(), n) }, "add")
    }

    /// out += b (elementwise kernel; aliasing out as input is safe).
    pub fn add_assign(out: &mut DeviceBuf, b: &DeviceBuf, n: u32) -> Result {
        let o = out.ptr_mut();
        check(unsafe { ig_add(o, o as *const c_void, b.ptr(), n) }, "add_assign")
    }

    /// mode: 0 = sigmoid+bias (Hy3/GLM/M3), 1 = softmax (qwen3moe/gemma4),
    /// 2 = inkling sink (n_shexp shared experts append as slots k..k+n_shexp
    /// with logsigmoid-softmax weights; selected/weights hold k+n_shexp),
    /// 3 = dsv4 (N1-S4d): probs = sqrt(softplus(logits)), selection =
    /// biased top-k, weights = winners floor-renormalized * scale.
    #[allow(clippy::too_many_arguments)]
    pub fn router_select(selected: &mut DeviceBuf, weights: &mut DeviceBuf, logits: &DeviceBuf, bias: &DeviceBuf, n_expert: u32, k_used: u32, weight_scale: f32, n_tok: u32, mode: u32, n_shexp: u32) -> Result {
        router_select_bias_at(selected, weights, logits, bias, 0, n_expert, k_used, weight_scale, n_tok, mode, n_shexp)
    }

    /// A2.9 2-1: device-side stable per-expert slot grouping (vLLM
    /// `moe_align_block_size` semantics). `expert_bounds[e]..expert_bounds[e+1]`
    /// lists the slots routed to expert `e` in slot order; negative or
    /// out-of-range ids are dropped. `n_valid` is a device scalar. The align
    /// only permutes indices, so the expert numerics are unchanged.
    pub fn moe_align(
        selected: &DeviceBuf,
        n_slot: u32,
        n_expert: u32,
        expert_bounds: &mut DeviceBuf,
        sorted_pairs: &mut DeviceBuf,
        n_valid: &mut DeviceBuf,
    ) -> Result {
        check(
            unsafe {
                ig_moe_align(
                    selected.ptr(),
                    n_slot,
                    n_expert,
                    expert_bounds.ptr_mut(),
                    sorted_pairs.ptr_mut(),
                    n_valid.ptr_mut(),
                )
            },
            "moe_align",
        )
    }

    /// S4-lite-K2 (a): device-side MMQ MoE compaction. `selected` holds global
    /// expert ids (negative = masked padding); `local_of_expert[e]` is the slab
    /// channel of a locally owned expert or -1. Produces
    /// `bounds[c]..bounds[c+1]` = compact rows of channel c (pair order),
    /// `ids_dst[compact_row]` = source pair and `ids_inv[pair]` = compact row
    /// (-1 masked), i.e. the llama.cpp MMQ ids_dst/ids_src1_inv pair plus the
    /// vLLM moe_align bounds. `max_group` is the largest compact group (the
    /// fail-loud witness for the tile width; pass 1-uint scratch).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_mmq_sort(
        selected: &DeviceBuf,
        n_slot: u32,
        n_expert: u32,
        local_of_expert: &DeviceBuf,
        n_local: u32,
        expert_bounds: &mut DeviceBuf,
        ids_dst: &mut DeviceBuf,
        ids_inv: &mut DeviceBuf,
        n_valid: &mut DeviceBuf,
        max_group: &mut DeviceBuf,
    ) -> Result {
        check(
            unsafe {
                ig_moe_mmq_sort(
                    selected.ptr(),
                    n_slot,
                    n_expert,
                    local_of_expert.ptr(),
                    n_local,
                    expert_bounds.ptr_mut(),
                    ids_dst.ptr_mut(),
                    ids_inv.ptr_mut(),
                    n_valid.ptr_mut(),
                    max_group.ptr_mut(),
                )
            },
            "moe_mmq_sort",
        )
    }

    /// A2.9 2-4: out[i] = (int64_t)in[i], the dispatch-input widen that
    /// replaces the per-layer host topk_idx upload in the EP hook.
    pub fn cast_i32_i64(out: &mut DeviceBuf, input: &DeviceBuf, n: u32) -> Result {
        check(
            unsafe { ig_cast_i32_i64(out.ptr_mut(), input.ptr(), n) },
            "cast_i32_i64",
        )
    }

    /// A2.9 2-4: out[i] = -1 when in[i] < 0 else (int32_t)in[i] + base. Turns
    /// DeepEP's per-slot local int64 recv ids into the global engine ids the
    /// static expert table is indexed by, without a host readback.
    pub fn deepep_remap(
        out: &mut DeviceBuf,
        input: &DeviceBuf,
        n: u32,
        base: i32,
        n_expert: i32,
    ) -> Result {
        check(
            unsafe { ig_deepep_remap(out.ptr_mut(), input.ptr(), n, base, n_expert) },
            "deepep_remap",
        )
    }

    /// A2.11 LL: device prefix sum of packed_recv_count into expert_bounds,
    /// the GPU twin of the host ll_expert_bounds (ig_moe_align-shaped). One
    /// thread, so bounds[e]..bounds[e+1] is expert e's valid-slot range and
    /// bounds[e_local] the total.
    pub fn ll_expert_bounds(bounds: &mut DeviceBuf, counts: &DeviceBuf, e_local: u32) -> Result {
        check(
            unsafe { ig_ll_expert_bounds(bounds.ptr_mut(), counts.ptr(), e_local) },
            "ll_expert_bounds",
        )
    }

    /// A2.11 LL: compact the expert-major packed rows (bf16, stride cap) into
    /// the slot-major f32 slab the per-slot FFN consumes, and label each slot
    /// with its global expert id (base + e). `bounds` is the ll_expert_bounds
    /// output; both row order and labels match the host gather.
    #[allow(clippy::too_many_arguments)]
    pub fn ll_gather_rows(
        xin: &mut DeviceBuf,
        sel: &mut DeviceBuf,
        packed_x: &DeviceBuf,
        bounds: &DeviceBuf,
        e_local: u32,
        cap: u32,
        hidden: u32,
        base: i32,
        slot_cap: u32,
    ) -> Result {
        check(
            unsafe {
                ig_ll_gather_rows(
                    xin.ptr_mut(),
                    sel.ptr_mut(),
                    packed_x.ptr(),
                    bounds.ptr(),
                    e_local,
                    cap,
                    hidden,
                    base,
                    slot_cap,
                )
            },
            "ll_gather_rows",
        )
    }

    /// A2.11 LL: scatter the compact f32 slot result back into the expert-major
    /// bf16 combine input (stride cap, round-to-nearest-even), on the device.
    pub fn ll_scatter_rows(
        row_out: &mut DeviceBuf,
        slot_out: &DeviceBuf,
        bounds: &DeviceBuf,
        e_local: u32,
        cap: u32,
        hidden: u32,
    ) -> Result {
        check(
            unsafe {
                ig_ll_scatter_rows(
                    row_out.ptr_mut(),
                    slot_out.ptr(),
                    bounds.ptr(),
                    e_local,
                    cap,
                    hidden,
                )
            },
            "ll_scatter_rows",
        )
    }

    /// N1-S4d: bias-at-byte-offset variant. The dsv4 device-route path
    /// keeps every layer's router bias in ONE flat [n_layer][n_expert]
    /// buffer and passes &bias[il*n_expert] as `bias_off`.
    #[allow(clippy::too_many_arguments)]
    pub fn router_select_bias_at(selected: &mut DeviceBuf, weights: &mut DeviceBuf, logits: &DeviceBuf, bias: &DeviceBuf, bias_off: usize, n_expert: u32, k_used: u32, weight_scale: f32, n_tok: u32, mode: u32, n_shexp: u32) -> Result {
        check(
            unsafe {
                ig_router_select(selected.ptr_mut(), weights.ptr_mut(), logits.ptr(), bias.ptr_at(bias_off), n_expert, k_used, weight_scale, n_tok, mode, n_shexp)
            },
            "router_select",
        )
    }

    /// N1-S4d: out[i] = table[selected[i]], NULL slots for selected[i] < 0.
    /// `table` is the per-tier [n_layer][n_expert] resident-triple array;
    /// `table_off` picks the layer's row (il * n_expert * size_of::<
    /// ExpertPtrs>()). Builds the per-slot pointer array the slot-indexed
    /// MoE kernels consume without a host readback of the selection.
    pub fn gather_ptrs(out: &mut DeviceBuf, table: &DeviceBuf, table_off: usize, selected: &DeviceBuf, n_slot: u32) -> Result {
        check(
            unsafe { ig_gather_ptrs(out.ptr_mut(), table.ptr_at(table_off), selected.ptr(), n_slot) },
            "gather_ptrs",
        )
    }

    /// SGLang hash_topk port (K1 domain E): hash-layer routing on the
    /// device. `selected`/`weights` are [n_tok x topk], `logits`
    /// [n_tok x n_expert] (the gate matmul output), `tokens` the int32
    /// token ids of the current chunk (st.tok), `tid2eid` the layer's
    /// [vocab x topk] lookup table. Same contract as the dsv4 host
    /// route() hash branch (sqrt(softplus), floor renorm, weight scale).
    pub fn hash_topk(selected: &mut DeviceBuf, weights: &mut DeviceBuf, logits: &DeviceBuf, tokens: &DeviceBuf, tid2eid: &DeviceBuf, n_tok: u32, topk: u32, n_expert: u32, weight_scale: f32) -> Result {
        check(
            unsafe { ig_hash_topk(selected.ptr_mut(), weights.ptr_mut(), logits.ptr(), tokens.ptr(), tid2eid.ptr(), n_tok, topk, n_expert, weight_scale) },
            "hash_topk",
        )
    }

    /// GGML q8_K block: f32 scale + 256 int8 + 16 i16 block sums.
    pub const Q8_K_BLOCK_BYTES: usize = 292;
    pub const Q8_K_BLOCK_ELEMS: usize = 256;

    /// Quantize f32 rows to q8_K (the activation side of the expert dots).
    pub fn quantize_q8_k(out: &mut DeviceBuf, x: &DeviceBuf, in_dim: u32, n_rows: u32) -> Result {
        check(unsafe { ig_quantize_q8_K(out.ptr_mut(), x.ptr(), in_dim, n_rows) }, "quantize_q8_k")
    }

    /// Bytes per 256 values of NVFP4: 4 blocks of (4 ue4m3 scales + 32
    /// nibble bytes). One block is exactly one m16n8k64 mma.
    pub const NVFP4_SB_BYTES: usize = 144;

    /// Compute-capability major of the current device. 12 is Blackwell,
    /// the only tier carrying the FP4 tensor ops.
    pub fn cc_major() -> i32 {
        unsafe { ig_cc_major() }
    }

    /// Bytes an NVFP4 activation buffer needs. Rows round up to a whole
    /// octet: the GEMM reads 8 tokens per tile, and the quantizer fills
    /// the padding by repeating the last real token.
    pub fn nvfp4_act_bytes(in_dim: u32, n_tok: u32) -> usize {
        (((n_tok + 7) & !7) as usize) * (in_dim as usize / 256) * NVFP4_SB_BYTES
    }

    /// f32 -> NVFP4. Same 4-bit encoding as the weights but an
    /// octet-major tile, so a warp's B fragment is one contiguous
    /// region; see DS_NVFP4_ACT_TILE in the kernels.
    pub fn quantize_nvfp4(out: &mut DeviceBuf, x: &DeviceBuf, in_dim: u32, n_rows: u32) -> Result {
        check(unsafe { ig_quantize_nvfp4(out.ptr_mut(), x.ptr(), in_dim, n_rows) }, "quantize_nvfp4")
    }

    /// q8_K activations -> NVFP4, the route matmul_kq takes when
    /// IG_FP4 is set. Quantizes twice by construction.
    pub fn nvfp4_from_q8k(out: &mut DeviceBuf, xq: &DeviceBuf, in_dim: u32, n_tok: u32) -> Result {
        check(unsafe { ig_nvfp4_from_q8k(out.ptr_mut(), xq.ptr(), in_dim, n_tok) }, "nvfp4_from_q8k")
    }

    /// W4A4 prefill GEMM on Blackwell tensor cores: NVFP4 on both sides
    /// with hardware per-16 block scaling and no dequantization at all.
    /// Requires sm_120a.
    pub fn matmul_nvfp4_a4(out: &mut DeviceBuf, w: &DeviceBuf, xq: &DeviceBuf, in_dim: u32, out_dim: u32, n_tok: u32, row_bytes: u64) -> Result {
        check(unsafe { ig_matmul_nvfp4_a4(out.ptr_mut(), w.ptr(), xq.ptr(), in_dim, out_dim, n_tok, row_bytes) }, "matmul_nvfp4_a4")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_pair_swiglu(mid: &mut DeviceBuf, ptrs: &DeviceBuf, weights: &DeviceBuf, x: &DeviceBuf, in_dim: u32, mid_dim: u32, n_used: u32, n_tok: u32, row_bytes: u64, quant: u32, act_op: u32) -> Result {
        check(
            unsafe {
                ig_moe_pair_swiglu(mid.ptr_mut(), ptrs.ptr(), weights.ptr(), x.ptr(), in_dim, mid_dim, n_used, n_tok, row_bytes, quant, act_op)
            },
            "moe_pair_swiglu",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_down(out: &mut DeviceBuf, ptrs: &DeviceBuf, mid: &DeviceBuf, mid_dim: u32, out_dim: u32, n_used: u32, n_tok: u32, row_bytes: u64, quant: u32) -> Result {
        check(
            unsafe {
                ig_moe_down(out.ptr_mut(), ptrs.ptr(), mid.ptr(), mid_dim, out_dim, n_used, n_tok, row_bytes, quant)
            },
            "moe_down",
        )
    }

    /// Stage-1.4 S4-lite-K1 geometry/ILP variants of the two expert kernels,
    /// reached only through IG_MOE_GEOM_MT (Stage-1.4 factory default mode 2;
    /// an explicit 0 keeps the reference kernels). `geom` selects the
    /// dot variant (1 = unroll 2, 2 = unroll 2 + aligned window, 3 = unroll 4 +
    /// aligned window) and `rows_per_cta` the CTA row block (4 or 8). Contrary
    /// to `check`, a negative kernel-side refusal is an error, never a silent
    /// success.
    fn geom_launch(ret: i32, op: &'static str) -> Result {
        if ret > 0 {
            return Ok(());
        }
        eprintln!("ds: IG_MOE_GEOM_MT_REFUSED {op} rc={ret}");
        Err(Error("IG_MOE_GEOM_MT_REFUSED"))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_pair_swiglu_geom(mid: &mut DeviceBuf, ptrs: &DeviceBuf, weights: &DeviceBuf, x: &DeviceBuf, in_dim: u32, mid_dim: u32, n_used: u32, n_tok: u32, row_bytes: u64, act_op: u32, geom: u32, rows_per_cta: u32) -> Result {
        geom_launch(
            unsafe {
                ig_moe_pair_swiglu_geom(mid.ptr_mut(), ptrs.ptr(), weights.ptr(), x.ptr(), in_dim, mid_dim, n_used, n_tok, row_bytes, act_op, geom, rows_per_cta)
            },
            "moe_pair_swiglu_geom",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_geom(out: &mut DeviceBuf, ptrs: &DeviceBuf, mid: &DeviceBuf, mid_dim: u32, out_dim: u32, n_used: u32, n_tok: u32, row_bytes: u64, geom: u32, rows_per_cta: u32) -> Result {
        geom_launch(
            unsafe {
                ig_moe_down_geom(out.ptr_mut(), ptrs.ptr(), mid.ptr(), mid_dim, out_dim, n_used, n_tok, row_bytes, geom, rows_per_cta)
            },
            "moe_down_geom",
        )
    }

    pub fn gqa_head_rms_norm(x: &mut DeviceBuf, w: Option<&DeviceBuf>, rows: u32, head_dim: u32, eps: f32) -> Result {
        check(unsafe { ig_gqa_head_rms_norm(x.ptr_mut(), w.map_or(std::ptr::null(), |b| b.ptr()), rows, head_dim, eps) }, "gqa_head_rms_norm")
    }

    #[allow(clippy::too_many_arguments)] // kernel launch mirrors the CUDA signature
    /// Device-position rope (multi-device graph capture): position read
    /// from a device word instead of a baked argument.
    pub fn gqa_rope_dev(x: &mut DeviceBuf, n_tok: u32, n_head: u32, head_dim: u32, rot_dim: u32, pos_dev: &DeviceBuf, theta: f32) -> Result {
        check(unsafe { ig_gqa_rope_dev(x.ptr_mut(), n_tok, n_head, head_dim, rot_dim, pos_dev.ptr(), theta) }, "gqa_rope_dev")
    }

    pub fn gqa_kv_append_dev(cache: &mut DeviceBuf, kv: &DeviceBuf, n_tok: u32, n_kv_head: u32, head_dim: u32, cap: u32, pos_dev: &DeviceBuf) -> Result {
        check(unsafe { ig_gqa_kv_append_dev(cache.ptr_mut(), kv.ptr(), n_tok, n_kv_head, head_dim, cap, pos_dev.ptr()) }, "gqa_kv_append_dev")
    }

    /// f32 KV, plain single-pass kernel (no split-K): the engine gates
    /// this to contexts below the split threshold.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attention_dev(out: &mut DeviceBuf, q: &DeviceBuf, k: &DeviceBuf, v: &DeviceBuf, n_tok: u32, n_head: u32, n_kv_head: u32, head_dim: u32, cap: u32, pos_dev: &DeviceBuf, scale: f32) -> Result {
        check(unsafe { ig_gqa_attention_dev(out.ptr_mut(), q.ptr(), k.ptr(), v.ptr(), n_tok, n_head, n_kv_head, head_dim, cap, pos_dev.ptr(), scale) }, "gqa_attention_dev")
    }

    /// Row-wise argmax on device: 8 bytes back per row - a (value,
    /// index) pair, so vocab-split halves merge host-side exactly like
    /// one full scan. First index wins ties (matches the host scan).
    pub fn argmax_rows_pairs(out: &mut DeviceBuf, x: &DeviceBuf, n: u32, rows: u32) -> Result<Vec<(f32, u32)>> {
        check(unsafe { ig_argmax_rows(out.ptr_mut(), x.ptr(), n, rows) }, "argmax_rows")?;
        sync()?;
        let raw = out.read_f32(rows as usize * 2)?;
        Ok((0..rows as usize).map(|i| (raw[i * 2], raw[i * 2 + 1].to_bits())).collect())
    }

    pub fn argmax_rows(out: &mut DeviceBuf, x: &DeviceBuf, n: u32, rows: u32) -> Result<Vec<u32>> {
        Ok(argmax_rows_pairs(out, x, n, rows)?.into_iter().map(|(_, i)| i).collect())
    }

    /// Launch-only argmax (no sync): the vocab-split head launches one
    /// per card and reads both AFTER both chains are in flight.
    pub fn argmax_rows_launch(out: &mut DeviceBuf, x: &DeviceBuf, n: u32, rows: u32) -> Result {
        check(unsafe { ig_argmax_rows(out.ptr_mut(), x.ptr(), n, rows) }, "argmax_rows")
    }

    /// Queue greedy sampling on the native PTDS. A nonfinite input row
    /// writes an invalid token index, which the caller checks before publish.
    pub fn argmax_finite_row_into(out: &mut DeviceBuf, row: usize, logits: &DeviceBuf, vocab: u32) -> Result {
        let offset = row.checked_mul(8).ok_or(Error("argmax output row overflow"))?;
        if vocab == 0 || logits.bytes() != vocab as usize * 4
            || offset.checked_add(8).is_none_or(|end| end > out.bytes())
            || out.device() != get_device() || logits.device() != out.device()
            || out.is_pinned() || logits.is_pinned()
        {
            return Err(Error("argmax finite row needs matching resident buffers"));
        }
        let destination = out.ptr_mut_at(offset);
        check(unsafe { ig_argmax_rows_finite(destination, logits.ptr(), vocab, 1) }, "argmax finite row")
    }

    /// Queue the same finite greedy reduction over contiguous vocabulary rows.
    pub fn argmax_finite_rows_into(out: &mut DeviceBuf, logits: &DeviceBuf, vocab: u32, rows: u32) -> Result {
        let logits_bytes = (rows as usize).checked_mul(vocab as usize).and_then(|n| n.checked_mul(4));
        let pairs_bytes = (rows as usize).checked_mul(8);
        if vocab == 0 || rows == 0 || logits_bytes != Some(logits.bytes())
            || pairs_bytes != Some(out.bytes()) || out.device() != get_device()
            || logits.device() != out.device() || out.is_pinned() || logits.is_pinned()
        {
            return Err(Error("argmax finite rows need exact resident buffers"));
        }
        check(unsafe { ig_argmax_rows_finite(out.ptr_mut(), logits.ptr(), vocab, rows) }, "argmax finite rows")
    }

    /// (value, index) argmax pairs of `rows` leading rows of `logits`, on `stream`,
    /// skipping non-finite values (a grammar mask writes -inf); first index wins
    /// ties. A row without a finite value yields a non-finite maximum, which the
    /// caller rejects.
    ///
    /// # Safety
    /// The caller keeps both device buffers exclusive on this stream until completion.
    pub unsafe fn argmax_rows_on(
        out: &mut DeviceBuf, logits: &DeviceBuf, vocab: u32, rows: u32, stream: &SideStream,
    ) -> Result {
        let logits_bytes = (rows as usize).checked_mul(vocab as usize).and_then(|n| n.checked_mul(4));
        let pairs_bytes = (rows as usize).checked_mul(8);
        if vocab == 0 || rows == 0 || logits_bytes.is_none_or(|bytes| bytes > logits.bytes())
            || pairs_bytes.is_none_or(|bytes| bytes > out.bytes()) || out.device() != logits.device()
            || out.is_pinned() || logits.is_pinned()
        {
            return Err(Error("argmax rows on a stream need resident buffers"));
        }
        check(unsafe { ig_argmax_rows_on_stream(out.ptr_mut(), logits.ptr(), vocab, rows, stream.raw()) },
              "argmax rows on a stream")
    }

    /// Sample rank-local rows of the rank-major BF16 TP8 vocabulary gather.
    /// Ties retain the lowest global token index; nonfinite rows are invalid.
    pub fn pro_head_argmax(
        out: &mut DeviceBuf, shards: &DeviceBuf, global: u32, offset: u32, rows: u32,
    ) -> Result {
        unsafe { enqueue_pro_head_argmax(out, shards, global, offset, rows, STREAM_PER_THREAD) }
    }

    /// # Safety
    /// The caller keeps both device buffers exclusive on this stream until completion.
    pub unsafe fn pro_head_argmax_on(
        out: &mut DeviceBuf, shards: &DeviceBuf, global: u32, offset: u32, rows: u32,
        stream: &SideStream,
    ) -> Result {
        unsafe { enqueue_pro_head_argmax(out, shards, global, offset, rows, stream.raw()) }
    }

    unsafe fn enqueue_pro_head_argmax(
        out: &mut DeviceBuf, shards: &DeviceBuf, global: u32, offset: u32, rows: u32,
        stream: *mut c_void,
    ) -> Result {
        // R2 E-21: up to 64 of 512 global rows (the 64-row MTP verify head).
        if !(1..=1024).contains(&global) || !(1..=128).contains(&rows)
            || offset.checked_add(rows).is_none_or(|end| end > global)
            || shards.bytes() < global as usize * 129280 * 2
            || out.bytes() < rows as usize * 8
            || out.device() != get_device() || shards.device() != out.device()
            || out.is_pinned() || shards.is_pinned()
        {
            return Err(Error("Pro head argmax needs matching resident buffers"));
        }
        let out_start = out.ptr() as usize;
        let src_start = shards.ptr() as usize;
        if !(out_start.checked_add(rows as usize * 8).is_some_and(|end| end <= src_start)
            || src_start.checked_add(global as usize * 129280 * 2).is_some_and(|end| end <= out_start))
        {
            return Err(Error("Pro head argmax buffers overlap"));
        }
        check(
            unsafe {
                ig_pro_head_argmax_on_stream(out.ptr_mut(), shards.ptr(), global, offset, rows, stream)
            },
            "Pro head argmax",
        )
    }

    /// Fill the real B32 lanes from local TP8 argmax pairs. An invalid
    /// pair is clamped for memory safety; its producer receipt still fails.
    ///
    /// # Safety
    /// The producer is ordered on origin and all owners remain alive.
    pub unsafe fn pro_b32_future_tokens(
        tokens: &mut DeviceBuf, pairs: &DeviceBuf, rows: usize, stream: &SideStream,
    ) -> Result {
        stream.require_outside_capture()?;
        let physical = tokens.bytes() / 4;
        if !matches!(physical, 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32) || rows > physical
            || tokens.device() != pairs.device() || tokens.is_pinned() || pairs.is_pinned()
            || tokens.bytes() != physical * 4 || pairs.bytes() != physical * 8
        {
            return Err(Error("Pro B32 device future buffers"));
        }
        check(unsafe { ig_pro_b32_future_tokens(tokens.ptr_mut(), pairs.ptr(), rows as u32, stream.raw()) },
              "Pro B32 device future")
    }

    /// Read back (value, index) pairs from an argmax_rows_launch (syncs
    /// the buffer's device).
    pub fn argmax_pairs_read(out: &DeviceBuf, rows: u32) -> Result<Vec<(f32, u32)>> {
        let raw = out.read_f32(rows as usize * 2)?;
        Ok((0..rows as usize).map(|i| (raw[i * 2], raw[i * 2 + 1].to_bits())).collect())
    }

    /// Async one-thread device write (per-token position cells).
    pub fn set_u32(dst: &mut DeviceBuf, v: u32) -> Result {
        check(unsafe { ig_set_u32(dst.ptr_mut(), v) }, "set_u32")
    }

    pub fn gqa_rope(x: &mut DeviceBuf, n_tok: u32, n_head: u32, head_dim: u32, rot_dim: u32, pos0: u32, theta: f32, factors: Option<&DeviceBuf>) -> Result {
        check(unsafe { ig_gqa_rope(x.ptr_mut(), n_tok, n_head, head_dim, rot_dim, pos0, theta, factors.map_or(std::ptr::null(), |b| b.ptr())) }, "gqa_rope")
    }

    /// KV cache storage format (kvq). 0 = f32 (exact), 1 = fp8 e4m3 +
    /// per-row scale, 2 = fp16, 3 = int8 + per-row scale, 4 = q8_0,
    /// 5 = q4_0, 6-10 = dsv4-only turbo3/2 + tcq. Opt-in via
    /// IG_KV=<fmt>; row stride per format.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_kv_append(cache: &mut DeviceBuf, kv: &DeviceBuf, n_tok: u32, n_kv_head: u32, head_dim: u32, cap: u32, pos0: u32, kvq: u32) -> Result {
        check(unsafe { ig_gqa_kv_append(cache.ptr_mut(), kv.ptr(), n_tok, n_kv_head, head_dim, cap, pos0, kvq) }, "gqa_kv_append")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attention(out: &mut DeviceBuf, q: &DeviceBuf, k_cache: &DeviceBuf, v_cache: &DeviceBuf, n_tok: u32, n_head: u32, n_kv_head: u32, head_dim: u32, cap: u32, pos0: u32, scale: f32, window: u32) -> Result {
        gqa_attention_rel(out, q, k_cache, v_cache, n_tok, n_head, n_kv_head, head_dim, cap, pos0, scale, window, None, 0, 0, None)
    }

    /// GQA attention with an optional inkling relative-position bias:
    /// rel is [n_tok][n_head][rel_extent], score(i,j) += rel[i-j] in-band.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_attention_rel(out: &mut DeviceBuf, q: &DeviceBuf, k_cache: &DeviceBuf, v_cache: &DeviceBuf, n_tok: u32, n_head: u32, n_kv_head: u32, head_dim: u32, cap: u32, pos0: u32, scale: f32, window: u32, rel: Option<&DeviceBuf>, rel_extent: u32, kvq: u32, sinks: Option<&DeviceBuf>) -> Result {
        check(
            unsafe {
                ig_gqa_attention(out.ptr_mut(), q.ptr(), k_cache.ptr(), v_cache.ptr(), n_tok, n_head, n_kv_head, head_dim, cap, pos0, scale, window, rel.map_or(std::ptr::null(), |r| r.ptr()), rel_extent, kvq, sinks.map_or(std::ptr::null(), |b| b.ptr()))
            },
            "gqa_attention",
        )
    }

    /// Inkling shortconv: out = x + causal depthwise conv over the last K
    /// inputs; state [w][K-1] rolls forward (zero it at pos 0). out != x.
    pub fn sconv(out: &mut DeviceBuf, x: &DeviceBuf, kern: &DeviceBuf, state: &mut DeviceBuf, n_tok: u32, w: u32, k: u32) -> Result {
        check(
            unsafe { ig_sconv(out.ptr_mut(), x.ptr(), kern.ptr(), state.ptr_mut(), n_tok, w, k) },
            "sconv",
        )
    }

    pub fn gqa_selftest() -> bool {
        unsafe { ig_gqa_selftest() != 0 }
    }

    pub fn idx_selftest() -> bool {
        unsafe { ig_idx_selftest() != 0 }
    }

    /// K2-1: vendored TRT-LLM IndexerTopK selftest - three dispatch
    /// tiers (insertion / radix multi-block / split-work) vs a host
    /// (score desc, index asc) reference, plus the mask scatter.
    pub fn idx_topk_radix_selftest() -> bool {
        unsafe { ig_idx_topk_radix_selftest() != 0 }
    }

    /// K2-1: full device selection-chain selftest - qprep (rope tail +
    /// QAT) -> f32 score -> radix top-k -> mask scatter, vs host twins
    /// of dsv4.rs's reference path (rope_tail_host + qat_row +
    /// indexer_allowed).
    pub fn idx_devpath_selftest() -> bool {
        unsafe { ig_idx_devpath_selftest() != 0 }
    }

    /// K2-2: vendored TRT-LLM pagedKvCompress selftest - decode kernel
    /// (NEXT_N token write + completed-window online-softmax reduction)
    /// vs the host twin: paged pools compared EXACT (deterministic
    /// stores, twin mirrors every bf16 rounding), outputs within
    /// tolerance (fast-math exp + warp LSE merge order).
    pub fn comp_paged_selftest() -> bool {
        unsafe { ig_comp_paged_selftest() != 0 }
    }

    /// K2-2: vendored TRT-LLM prefillReduction selftest - bulk window
    /// reduction over paged prefix + live tail, with remainder-window
    /// state persistence, vs the host twin (same exact/tolerance split).
    pub fn comp_prefill_selftest() -> bool {
        unsafe { ig_comp_prefill_selftest() != 0 }
    }

    /// K2-5b: vendored TRT-LLM postProcessScatter selftest - RMSNorm ->
    /// table-lookup RoPE -> optional Hadamard butterfly -> paged scatter
    /// vs the host twin (op-for-op, same page indirection), across the
    /// P1-P6 matrix (production HD512 bf16 / rotate+kv_out / padded-grid
    /// tpb=1 / fp32 multi-row pages / fp32+rotate 512 / total_tokens=0
    /// no-op) plus the P7 rope-formula parity anchor vs S12's chained
    /// theta (host-only quantification).
    pub fn comp_postprocess_selftest() -> bool {
        unsafe { ig_comp_postprocess_selftest() != 0 }
    }

    /// K2-5b: chain selftest - ig_comp_paged_compress / prefill_reduction
    /// output rows (device-resident, at cu_kv_comp[b] offsets - the
    /// row-glue contract between the kernel pairs) fed straight into
    /// postProcessScatter, end-to-end vs the host twins: C1 production
    /// decode chain (HD512 CR4 bf16, zero-output batch stays poison),
    /// C2 prefill continuation (HD128 CR128 fp32, paged prefix + kv_out).
    pub fn comp_chain_selftest() -> bool {
        unsafe { ig_comp_chain_selftest() != 0 }
    }

    /* ---- K2-5b F2: production launches of the three kernels (the DeviceBuf
     * surface the engine's Comp5bCtx consumes). The dtype tuple is fixed:
     * kv_score f32 (Q2: the fused GEMM's f32 output) / state f32 (Q3: same
     * dtype as the S12 ring, so pooled inputs keep their values) / output bf16
     * (the dtype contract of postProcess's kv_comp: ELEM_BYTES constrains the
     * kv_comp read, the rms_weight read and the cache write together,
     * compressorKernels.cu:1374/1416/1591). Only the geometry is parameterized
     * (bsz/page/block-table width/HD/CR); the selftest's full parameter domain
     * stays on the C side. ---- */

    /// K2-5b F2: decode-step compression launch (the DeviceBuf surface of
    /// `ig_comp_paged_compress`). Writes the state of NEXT_N new tokens (ape is fused into the
    /// score at write time by pos % cr) + online softmax reduction for each completed window;
    /// output rows land at the cu_kv_comp[b] row offset of `output` (postProcess's row
    /// hand-off contract). `kv_score_off` is the input-row byte offset (segment start inside
    /// the fused GEMM output block). `block_table` is a single buffer used for both pointers --
    /// kv/score share the mapping (two independent pool arrays with synchronized block numbers;
    /// the randomized bt_kv/bt_sc in the K2-2 selftest only verify kernel independence;
    /// production uses the same mapping).
    #[allow(clippy::too_many_arguments)]
    pub fn comp_paged_compress(
        kv_score: &DeviceBuf,
        kv_score_off: usize,
        ape: &DeviceBuf,
        paged_kv: &mut DeviceBuf,
        paged_score: &mut DeviceBuf,
        block_table: &DeviceBuf,
        output: &mut DeviceBuf,
        kv_lens: &DeviceBuf,
        cu_seq_lens: &DeviceBuf,
        cu_kv_comp: &DeviceBuf,
        batch_size: i32,
        page_size: i32,
        max_blocks: i32,
        head_dim: i32,
        compress_ratio: i32,
        next_n: i32,
    ) -> Result {
        check(
            unsafe {
                ig_comp_paged_compress(
                    kv_score.ptr_at(kv_score_off),
                    ape.ptr(),
                    paged_kv.ptr_mut(),
                    paged_score.ptr_mut(),
                    block_table.ptr(),
                    block_table.ptr(),
                    output.ptr_mut(),
                    kv_lens.ptr(),
                    cu_seq_lens.ptr(),
                    cu_kv_comp.ptr(),
                    batch_size,
                    page_size,
                    max_blocks,
                    head_dim,
                    compress_ratio,
                    next_n,
                    4, /* kv_score_elem_bytes: f32 (settled in Q2) */
                    4, /* state_elem_bytes: f32 (settled in Q3) */
                    2, /* out_elem_bytes: bf16 (postProcess kv_comp contract) */
                )
            },
            "comp_paged_compress",
        )
    }

    /// K2-5b F2: prefill segment reduction launch (the DeviceBuf surface of
    /// `ig_comp_prefill_reduction`). Batched window reduction (rows inside the segment read
    /// kv_score directly; the first window's prev half [win_start-cr, sp) is read from the
    /// state pool -- hand-off of the pre-segment remainder window) + the whole segment's
    /// state written to the pool + carry-over of the remainder-window state. `kv_lens` =
    /// **full length after the segment** (the base for absolute window numbers,
    /// compressorKernels.cu:859 `last_abs_idx = kv_len / CR`); `start_pos` = token position of
    /// the segment start (absolute); `cu_seq_lens` = prefix sums of kv_score input rows.
    #[allow(clippy::too_many_arguments)]
    pub fn comp_prefill_reduction(
        kv_score: &DeviceBuf,
        kv_score_off: usize,
        ape: &DeviceBuf,
        paged_kv: &mut DeviceBuf,
        paged_score: &mut DeviceBuf,
        block_table: &DeviceBuf,
        output: &mut DeviceBuf,
        kv_lens: &DeviceBuf,
        start_pos: &DeviceBuf,
        cu_seq_lens: &DeviceBuf,
        cu_kv_comp: &DeviceBuf,
        batch_size: i32,
        page_size: i32,
        max_blocks: i32,
        head_dim: i32,
        compress_ratio: i32,
        max_outputs: i32,
    ) -> Result {
        comp_prefill_reduction_typed(
            kv_score, kv_score_off, ape, paged_kv, paged_score, block_table, output, kv_lens,
            start_pos, cu_seq_lens, cu_kv_comp, batch_size, page_size, max_blocks, head_dim,
            compress_ratio, max_outputs, false,
        )
    }

    /// F32 compressor state with either BF16 or F32 pooled output.
    #[allow(clippy::too_many_arguments)]
    pub fn comp_prefill_reduction_typed(
        kv_score: &DeviceBuf,
        kv_score_off: usize,
        ape: &DeviceBuf,
        paged_kv: &mut DeviceBuf,
        paged_score: &mut DeviceBuf,
        block_table: &DeviceBuf,
        output: &mut DeviceBuf,
        kv_lens: &DeviceBuf,
        start_pos: &DeviceBuf,
        cu_seq_lens: &DeviceBuf,
        cu_kv_comp: &DeviceBuf,
        batch_size: i32,
        page_size: i32,
        max_blocks: i32,
        head_dim: i32,
        compress_ratio: i32,
        max_outputs: i32,
        output_f32: bool,
    ) -> Result {
        check(
            unsafe {
                ig_comp_prefill_reduction(
                    kv_score.ptr_at(kv_score_off),
                    ape.ptr(),
                    paged_kv.ptr_mut(),
                    paged_score.ptr_mut(),
                    block_table.ptr(),
                    block_table.ptr(),
                    output.ptr_mut(),
                    kv_lens.ptr(),
                    start_pos.ptr(),
                    cu_seq_lens.ptr(),
                    cu_kv_comp.ptr(),
                    batch_size,
                    page_size,
                    max_blocks,
                    head_dim,
                    compress_ratio,
                    max_outputs,
                    4, /* kv_score f32 */
                    4, /* state f32 (Q3) */
                    if output_f32 { 4 } else { 2 },
                )
            },
            "comp_prefill_reduction",
        )
    }

    /// K2-5b F2: the postProcess scatter launch (the DeviceBuf surface of
    /// `ig_comp_postprocess_scatter`): RMSNorm -> table RoPE (interleaved pairs of
    /// [nope_dim, head_dim)) -> paged scatter. The production form is fixed: bf16
    /// (kv_comp/rms_weight/kv_cache share the dtype), cache_scale_type=0,
    /// rotate_activation=false (no Hadamard on either side of the attention lane),
    /// tokens_per_block=1 (the 5a dense pool's P1 row layout), kv_out/quant/scale
    /// off. `start_pos` = **the dense pool's first logical row** (n_comp_pre; the
    /// postProcess contract is cache_pos = start_pos + local_output_idx, not a
    /// token position); `max_blocks_per_seq` = the dense logical row capacity (the
    /// block_offsets row stride). `compressed_mask` is a u8 0/1 array (bool in
    /// memory).
    #[allow(clippy::too_many_arguments)]
    pub fn comp_postprocess_scatter(
        kv_comp: &DeviceBuf,
        rms_weight: &DeviceBuf,
        rms_eps: f32,
        cos_sin_table: &DeviceBuf,
        position_ids: &DeviceBuf,
        nope_dim: i32,
        rope_dim: i32,
        kv_cache: &mut DeviceBuf,
        num_outputs: &DeviceBuf,
        cu_kv_comp: &DeviceBuf,
        start_pos: &DeviceBuf,
        block_offsets: &DeviceBuf,
        compressed_mask: &DeviceBuf,
        batch_size: i32,
        head_dim: i32,
        max_blocks_per_seq: i32,
        total_tokens: i32,
    ) -> Result {
        check(
            unsafe {
                ig_comp_postprocess_scatter(
                    kv_comp.ptr(),
                    std::ptr::null_mut(), /* kv_out: off in production (chain C2 probe form) */
                    rms_weight.ptr(),
                    rms_eps,
                    cos_sin_table.ptr(),
                    position_ids.ptr(),
                    nope_dim,
                    rope_dim,
                    kv_cache.ptr_mut(),
                    num_outputs.ptr(),
                    cu_kv_comp.ptr(),
                    start_pos.ptr(),
                    block_offsets.ptr(),
                    compressed_mask.ptr(),
                    batch_size,
                    1, /* tokens_per_block: dense pool P1 row layout */
                    head_dim,
                    max_blocks_per_seq,
                    2, /* elem_bytes: bf16 */
                    total_tokens,
                    0, /* cache_scale_type: none */
                    0, /* rotate_activation: no Hadamard on the attn lane */
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            },
            "comp_postprocess_scatter",
        )
    }

    /// K2-3: vendored trtllm-gen FMHA selftest - dense causal paged
    /// decode (BF16, 128:1 GQA, head_dim 512) vs a host twin that
    /// gathers K/V through both page-table halves, plus an isSupported
    /// probe of the DSV4 dynamic-token-sparse decode configuration.
    /// Returns false off SM100 (skip, not fail).
    pub fn fmha_selftest() -> bool {
        unsafe { ig_fmha_selftest() != 0 }
    }

    /// K2-4: vendored FlashInfer mhc pre-map selftest - 4 cases
    /// (production sinkhorn_repeat=20 / minimal 1; DSV4 hidden 7168 /
    /// small 512; block auto/512/128; splits 1/2/4; plain vs prenorm)
    /// vs the host twin, plus a plain-vs-prenorm device cross-check on
    /// identical inputs and T=0 no-op calls of both entries.
    pub fn mhc_pre_selftest() -> bool {
        unsafe { ig_mhc_pre_selftest() != 0 }
    }

    /// K2-4: vendored FlashInfer mhc post-map selftest - one case per
    /// launch arm of launch_bf16_hc4 (token_vec/split_vec/persistent/
    /// scalar fallback) vs a host twin that is bitwise-identical by
    /// construction (explicit fmaf chain, no reduction): EXACT match.
    pub fn mhc_post_selftest() -> bool {
        unsafe { ig_mhc_post_selftest() != 0 }
    }

    /// K2-5c: vendored mhc pre-map, prenorm arm (the engine wiring:
    /// control GEMM runs over the RAW f32 streams, the kernel computes
    /// the residual sum-of-squares itself and applies rstd to the
    /// projection - mathematically the legacy "norm then project" with
    /// the per-token scalar pushed through the linear map).
    /// `dot_mix` [T,24] f32 (raw fn_w GEMM output), `residual` [T,4H]
    /// bf16 (packed streams), `mhc_scale` [3] / `mhc_base` [24] f32
    /// (same layout as the legacy sinkhorn pair). Outputs `post_mix`
    /// [T,4] + `comb_mix` [T,16] f32 (compact, NOT the legacy [T,24]
    /// coef segment layout) and `layer_input` [T,H] bf16.
    #[allow(clippy::too_many_arguments)]
    pub fn mhc_pre_prenorm(
        post_mix: &mut DeviceBuf,
        comb_mix: &mut DeviceBuf,
        layer_input: &mut DeviceBuf,
        dot_mix: &DeviceBuf,
        residual: &DeviceBuf,
        mhc_scale: &DeviceBuf,
        mhc_base: &DeviceBuf,
        total_tokens: u32,
        h: u32,
        rms_eps: f64,
        pre_eps: f64,
        sinkhorn_eps: f64,
        post_mult: f64,
        sinkhorn_repeat: u32,
    ) -> Result {
        check(
            unsafe {
                ig_mhc_pre_big_fuse_prenorm(
                    post_mix.ptr_mut(),
                    comb_mix.ptr_mut(),
                    layer_input.ptr_mut(),
                    dot_mix.ptr(),
                    residual.ptr(),
                    mhc_scale.ptr(),
                    mhc_base.ptr(),
                    total_tokens as i64,
                    h as i64,
                    rms_eps,
                    pre_eps,
                    sinkhorn_eps,
                    post_mult,
                    sinkhorn_repeat as i64,
                    0, /* block_size: auto (128) */
                )
            },
            "mhc_pre_prenorm",
        )
    }

    /// K2-5c: vendored mhc post-map. `out` [T,4H] bf16 must be a
    /// DISTINCT buffer from `residual` (out rows read all residual
    /// rows per column - in-place is not safe); `x` [T,H] bf16 is the
    /// packed block output. Gates are the pre-map's compact outputs.
    pub fn mhc_post(
        out: &mut DeviceBuf,
        x: &DeviceBuf,
        residual: &DeviceBuf,
        post_layer_mix: &DeviceBuf,
        comb_res_mix: &DeviceBuf,
        total_tokens: u32,
        h: u32,
    ) -> Result {
        check(
            unsafe {
                ig_mhc_post(
                    out.ptr_mut(),
                    x.ptr(),
                    residual.ptr(),
                    post_layer_mix.ptr(),
                    comb_res_mix.ptr(),
                    total_tokens as i64,
                    h as i64,
                )
            },
            "mhc_post",
        )
    }

    /// Enqueue the exact mHC post-map on the provided borrowed stream.
    ///
    /// # Safety
    /// Geometry, nonaliasing and device ownership match mhc_post. The caller
    /// retains the stream and every allocation until completion and graph destruction.
    pub unsafe fn mhc_post_on_stream(
        out: &mut DeviceBuf,
        x: &DeviceBuf,
        residual: &DeviceBuf,
        post_layer_mix: &DeviceBuf,
        comb_res_mix: &DeviceBuf,
        total_tokens: u32,
        h: u32,
        stream: *mut c_void,
    ) -> Result {
        check(
            unsafe {
                ig_mhc_post_on_stream(
                    out.ptr_mut(), x.ptr(), residual.ptr(), post_layer_mix.ptr(),
                    comb_res_mix.ptr(), total_tokens as i64, h as i64, stream,
                )
            },
            "mhc_post_on_stream",
        )
    }

    /// K2-5c: f32 -> bf16 element pack (the vendored boundary dtype;
    /// the same cast the TP bf16 staging uses).
    pub fn pack_bf16(dst: &mut DeviceBuf, src: &DeviceBuf, n: u32) -> Result {
        // Round-5 E2E gate 0: one extra copy of the SAME launch when armed.
        // Re-execution recomputes identical bytes, so the output is unchanged.
        let extra = addwork::extra();
        for _ in 0..=extra {
            check(unsafe { ig_pack_bf16(dst.ptr_mut(), src.ptr(), n) }, "pack_bf16")?;
        }
        addwork::note_pack(extra);
        Ok(())
    }

    /// K2-5a F3: offset variant of [`pack_bf16`] - pack `n` f32 elements
    /// starting at byte `src_off` into byte `dst_off` (row-granular Q
    /// packing for the FMHA per-token path).
    pub fn pack_bf16_at(
        dst: &mut DeviceBuf,
        dst_off: usize,
        src: &DeviceBuf,
        src_off: usize,
        n: u32,
    ) -> Result {
        // Round-5 E2E gate 0: one extra copy of the SAME launch when armed.
        let extra = addwork::extra();
        for _ in 0..=extra {
            check(
                unsafe { ig_pack_bf16(dst.ptr_mut_at(dst_off), src.ptr_at(src_off), n) },
                "pack_bf16_at",
            )?;
        }
        addwork::note_pack(extra);
        Ok(())
    }

    /// K2-5c: bf16 -> f32 element unpack.
    pub fn unpack_bf16(dst: &mut DeviceBuf, src: &DeviceBuf, n: u32) -> Result {
        // Round-5 E2E gate 0: one extra copy of the SAME launch when armed.
        // Re-execution recomputes identical bytes, so the output is unchanged.
        let extra = addwork::extra();
        for _ in 0..=extra {
            check(unsafe { ig_unpack_bf16(dst.ptr_mut(), src.ptr(), n) }, "unpack_bf16")?;
        }
        addwork::note_unpack(extra);
        Ok(())
    }

    /// K2-5a F3: offset variant of [`unpack_bf16`] - unpack `n` bf16
    /// elements starting at byte `src_off` into byte `dst_off`.
    pub fn unpack_bf16_at(
        dst: &mut DeviceBuf,
        dst_off: usize,
        src: &DeviceBuf,
        src_off: usize,
        n: u32,
    ) -> Result {
        // Round-5 E2E gate 0: one extra copy of the SAME launch when armed.
        let extra = addwork::extra();
        for _ in 0..=extra {
            check(
                unsafe { ig_unpack_bf16(dst.ptr_mut_at(dst_off), src.ptr_at(src_off), n) },
                "unpack_bf16_at",
            )?;
        }
        addwork::note_unpack(extra);
        Ok(())
    }

    /// K2-5c: batch hc slot-pool -> compact raw f32 rows [n_tok, row]
    /// (control GEMM input for the vendored path).
    pub fn mhc_pool_gather(
        dst: &mut DeviceBuf,
        pool: &DeviceBuf,
        slots: &DeviceBuf,
        row_elems: u32,
        n_tok: u32,
    ) -> Result {
        check(
            unsafe { ig_mhc_pool_gather(dst.ptr_mut(), pool.ptr(), slots.ptr(), row_elems as i64, n_tok as i64) },
            "mhc_pool_gather",
        )
    }

    /// K2-5c: batch hc slot-pool -> compact bf16 rows [n_tok, row]
    /// (fused gather+pack, vendored residual input).
    pub fn mhc_gather_pack_bf16(
        dst: &mut DeviceBuf,
        pool: &DeviceBuf,
        slots: &DeviceBuf,
        row_elems: u32,
        n_tok: u32,
    ) -> Result {
        check(
            unsafe { ig_mhc_gather_pack_bf16(dst.ptr_mut(), pool.ptr(), slots.ptr(), row_elems as i64, n_tok as i64) },
            "mhc_gather_pack_bf16",
        )
    }

    /// K2-5c: compact bf16 rows [n_tok, row] -> batch hc slot-pool
    /// (fused unpack+scatter, vendored post output write-back).
    pub fn mhc_unpack_scatter_bf16(
        pool: &mut DeviceBuf,
        src: &DeviceBuf,
        slots: &DeviceBuf,
        row_elems: u32,
        n_tok: u32,
    ) -> Result {
        check(
            unsafe { ig_mhc_unpack_scatter_bf16(pool.ptr_mut(), src.ptr(), slots.ptr(), row_elems as i64, n_tok as i64) },
            "mhc_unpack_scatter_bf16",
        )
    }

    /// WP4 (`IG_PREFILL_HC_SEED_ROWS=1`, default off): compact f32 rows
    /// [n_tok, row_elems] -> batch hc slot-pool, ONE launch, each source row
    /// broadcast into the n_hc consecutive pool rows of its slot
    /// (pool[(slots[t]*n_hc + h)*row_elems + e] = src[t*row_elems + e]).
    /// Byte-identical to the shipped t * n_hc `copy_d2d` loop of the prefill
    /// block prologue (the device gate `mhc_pool_seed_selftest` runs both arms
    /// and memcmps the whole pool); the caller owns the distinct-slot
    /// contract, which the engine re-proves per block before folding.
    pub fn mhc_pool_seed(
        pool: &mut DeviceBuf,
        src: &DeviceBuf,
        slots: &DeviceBuf,
        row_elems: u32,
        n_hc: u32,
        n_tok: u32,
    ) -> Result {
        check(
            unsafe { ig_mhc_pool_seed(pool.ptr_mut(), src.ptr(), slots.ptr(), row_elems as i64, n_hc as i64, n_tok as i64) },
            "mhc_pool_seed",
        )
    }

    /// Stage-2 W1 (`IG_MHC_FUSE=1`, default off): the batch lane's hc PRE half
    /// as ONE launch -- slot gather (folded into the read) + control f32 GEMM +
    /// bf16 residual mirror + residual sqrsum/rstd + pre/post gates + Sinkhorn +
    /// layer_input mix. Bitwise identical to
    /// `mhc_pool_gather` + `matmul_f32` + `mhc_gather_pack_bf16` +
    /// `mhc_pre_prenorm` + the following `unpack_bf16` (see the kernel TU's
    /// header and `mhc_fuse_selftest`). `ctr` is the [n_tok] i32 ticket, zeroed
    /// at alloc and restored by the kernel's finisher block.
    ///
    /// Gates: `in_dim == 4 * h`, `h % 8 == 0`, `in_dim % 16 == 0`,
    /// `out_dim == 24`, `sinkhorn_repeat >= 1`; a shape outside them is refused
    /// (Err) rather than served by a fallback kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn mhc_fuse_pre(
        mix: &mut DeviceBuf,
        mirror: &mut DeviceBuf,
        layer_bf16: &mut DeviceBuf,
        post_mix: &mut DeviceBuf,
        comb_mix: &mut DeviceBuf,
        w: &DeviceBuf,
        pool: &DeviceBuf,
        slots: &DeviceBuf,
        scale: &DeviceBuf,
        base: &DeviceBuf,
        ctr: &mut DeviceBuf,
        in_dim: u32,
        h: u32,
        n_tok: u32,
        out_dim: u32,
        rms_eps: f32,
        pre_eps: f32,
        sinkhorn_eps: f32,
        post_mult: f32,
        sinkhorn_repeat: i32,
    ) -> Result {
        check(
            unsafe {
                ig_mhc_fuse_pre(
                    mix.ptr_mut(),
                    mirror.ptr_mut(),
                    layer_bf16.ptr_mut(),
                    post_mix.ptr_mut(),
                    comb_mix.ptr_mut(),
                    w.ptr(),
                    pool.ptr(),
                    slots.ptr(),
                    scale.ptr(),
                    base.ptr(),
                    ctr.ptr_mut(),
                    in_dim,
                    h,
                    n_tok,
                    out_dim,
                    rms_eps,
                    pre_eps,
                    sinkhorn_eps,
                    post_mult,
                    sinkhorn_repeat,
                )
            },
            "mhc_fuse_pre",
        )
    }

    /// Stage-2 W1: the hc POST half as ONE launch -- bf16 pack of the block
    /// output (skipped when `packed`, i.e. the layer-end add already wrote the
    /// mirror) + post map + unpack+slot-scatter of the four streams. Bitwise
    /// identical to `pack_bf16` + `mhc_post` + `mhc_unpack_scatter_bf16`.
    #[allow(clippy::too_many_arguments)]
    pub fn mhc_fuse_post(
        out_bf16: &mut DeviceBuf,
        xmirror: &mut DeviceBuf,
        x: &DeviceBuf,
        residual: &DeviceBuf,
        pool: &mut DeviceBuf,
        slots: &DeviceBuf,
        post_mix: &DeviceBuf,
        comb_mix: &DeviceBuf,
        h: u32,
        n_tok: u32,
        packed: bool,
    ) -> Result {
        check(
            unsafe {
                ig_mhc_fuse_post(
                    out_bf16.ptr_mut(),
                    xmirror.ptr_mut(),
                    x.ptr(),
                    residual.ptr(),
                    pool.ptr_mut(),
                    slots.ptr(),
                    post_mix.ptr(),
                    comb_mix.ptr(),
                    h,
                    n_tok,
                    u32::from(packed),
                )
            },
            "mhc_fuse_post",
        )
    }

    /// Stage-2 W1: clear the `mhc_fuse_pre` ticket buffer. Only the batch
    /// context's alloc site calls this (the finisher block keeps it clean for
    /// every later launch, including graph replays).
    pub fn mhc_fuse_ctr_clear(ctr: &mut DeviceBuf, n_tok: u32) -> Result {
        check(
            unsafe { ig_mhc_fuse_ctr_clear(ctr.ptr_mut(), n_tok) },
            "mhc_fuse_ctr_clear",
        )
    }

    /// Stage-2 W1: in-process device A/B gate for the two fused hc entries
    /// (both arms on the same synthetic inputs, every output byte compared).
    pub fn mhc_fuse_selftest() -> bool {
        unsafe { ig_mhc_fuse_selftest() != 0 }
    }

    /// WP4: in-process device A/B gate for `mhc_pool_seed` -- the shipped
    /// per-(row, slot) copy schedule and the one-launch fold write their own
    /// pool from the same rows and slot table, and BOTH pools are memcmp'd
    /// against the host twin over their whole extent (so a write outside the
    /// seeded slots fails too). The gate then corrupts one byte of the fold's
    /// pool and requires the comparison to report it: a gate that cannot fail
    /// is not a gate.
    pub fn mhc_pool_seed_selftest() -> bool {
        unsafe { ig_mhc_pool_seed_selftest() != 0 }
    }

    pub fn sconv_selftest() -> bool {
        unsafe { ig_sconv_selftest() != 0 }
    }

    pub fn q8_0_matmul_selftest() -> bool {
        unsafe { ig_q8_0_matmul_selftest() != 0 }
    }

    /// Upstream MMQ port selftest (decode GEMV, tiled, narrow-out
    /// fallback incl. the hc_attn production shape, padded-row tail).
    pub fn mmq_selftest() -> bool {
        unsafe { ig_mmq_selftest() != 0 }
    }

    /// K3 grouped (MoE) MMQ selftest: scatter activation quantization +
    /// ids_dst/expert_bounds channel walk + output scatter vs a host reference.
    pub fn mmq_grouped_selftest() -> bool {
        unsafe { ig_mmq_grouped_selftest() != 0 }
    }

    /// K3 MXFP4 grouped (MoE) MMQ selftest: grouped MXFP4 weights + q8_1
    /// activations vs a host reference (skips on the FP4 activation layout).
    /// Also covers the S4-lite-K2 explicit-J cases.
    pub fn mmq_mxfp4_selftest() -> bool {
        unsafe { ig_mmq_mxfp4_selftest() != 0 }
    }

    /// S4-lite-K2 (a): device-side MoE compaction selftest (bounds /
    /// ids_dst / ids_src1_inv vs the host reference, masked + non-owned ids,
    /// duplicate picks, all-masked and single-channel cases).
    pub fn moe_mmq_sort_selftest() -> bool {
        unsafe { ig_moe_mmq_sort_selftest() != 0 }
    }

    /// V2 real-machine microbenchmark: production shapes
    /// (S13b-0 audit table), legacy q8_0 matmul vs the MMQ port, one
    /// `ig-mmq-bench ...` TSV line per shape × {1,16,64} tokens on stdout.
    /// Returns Err when any case failed to launch/complete.
    pub fn mmq_bench(iters: i32) -> Result {
        check(unsafe { ig_mmq_bench(iters) }, "mmq_bench")
    }

    pub fn router_selftest() -> bool {
        unsafe { ig_router_selftest() != 0 }
    }

    /// SGLang hash_topk port selftest (dsv4 hash shapes, topk=32 edge).
    pub fn hash_topk_selftest() -> bool {
        unsafe { ig_hash_topk_selftest() != 0 }
    }

    pub fn moe_selftest() -> bool {
        unsafe { ig_moe_selftest() != 0 }
    }

    pub fn glue_selftest() -> bool {
        unsafe { ig_glue_selftest() != 0 }
    }

    pub fn mla_selftest() -> bool {
        unsafe { ig_mla_selftest() != 0 }
    }

    pub fn mla_rope_tail(x: &mut DeviceBuf, n_tok: u32, n_head: u32, head_dim: u32, rot_dim: u32, pos0: u32, r: &RopeCfg) -> Result {
        check(
            unsafe {
                ig_mla_rope_tail(x.ptr_mut(), n_tok, n_head, head_dim, rot_dim, pos0, r.n_ctx_orig, r.freq_base, r.freq_scale, r.ext_factor, r.attn_factor, r.beta_fast, r.beta_slow)
            },
            "mla_rope_tail",
        )
    }

    /// deepseek4 rope tail: mla_rope_tail plus inverse mode (heads get
    /// un-rotated before the grouped output projection).
    #[allow(clippy::too_many_arguments)]
    pub fn dsv4_rope_tail(x: &mut DeviceBuf, n_tok: u32, n_head: u32, head_dim: u32, rot_dim: u32, pos0: u32, r: &RopeCfg, inverse: bool) -> Result {
        check(
            unsafe {
                ig_dsv4_rope_tail(x.ptr_mut(), n_tok, n_head, head_dim, rot_dim, pos0, r.n_ctx_orig, r.freq_base, r.freq_scale, r.ext_factor, r.attn_factor, r.beta_fast, r.beta_slow, inverse as u32)
            },
            "dsv4_rope_tail",
        )
    }

    /// N1-S11c-1: dsv4 rope tail over a per-token position array. The
    /// batch path ropes a whole multi-seq block in one launch; rows of
    /// different seqs carry unrelated positions, so the pos0+i run
    /// assumption of `dsv4_rope_tail` does not hold. Same rotation math
    /// (same kernel, pos read from `pos[tok]` instead of pos0+tok).
    #[allow(clippy::too_many_arguments)]
    pub fn dsv4_rope_tail_pos(x: &mut DeviceBuf, pos: &DeviceBuf, n_tok: u32, n_head: u32, head_dim: u32, rot_dim: u32, r: &RopeCfg, inverse: bool) -> Result {
        check(
            unsafe {
                ig_dsv4_rope_tail_pos(x.ptr_mut(), pos.ptr(), n_tok, n_head, head_dim, rot_dim, r.n_ctx_orig, r.freq_base, r.freq_scale, r.ext_factor, r.attn_factor, r.beta_fast, r.beta_slow, inverse as u32)
            },
            "dsv4_rope_tail_pos",
        )
    }

    /// deepseek4 hyper-connection combine: out[j] = blk_c[j]*block +
    /// sum_src st_c[j*n_hc+src]*streams[src]. Serves the pre reduce
    /// (n_out 1), post expand (n_out 4) and the output-head merge.
    #[allow(clippy::too_many_arguments)]
    pub fn dsv4_hc_mix(out: &mut DeviceBuf, streams: &DeviceBuf, block: Option<&DeviceBuf>, st_c: &[f32], blk_c: Option<&[f32]>, n_embd: u32, n_hc: u32, n_out: u32) -> Result {
        debug_assert_eq!(st_c.len(), (n_out * n_hc) as usize);
        check(
            unsafe {
                ig_dsv4_hc_mix(out.ptr_mut(), streams.ptr(), block.map_or(std::ptr::null(), |b| b.ptr()), st_c.as_ptr(), blk_c.map_or(std::ptr::null(), |b| b.as_ptr()), n_embd, n_hc, n_out)
            },
            "dsv4_hc_mix",
        )
    }

    /// deepseek4 decode attention: sinks + raw SWA ring + compressed
    /// rows (K == V), optional per-comp-row visibility mask.
    #[allow(clippy::too_many_arguments)]
    pub fn dsv4_attention(out: &mut DeviceBuf, q: &DeviceBuf, raw: &DeviceBuf, n_raw: u32, comp: Option<&DeviceBuf>, n_comp: u32, allowed: Option<&DeviceBuf>, sinks: &DeviceBuf, n_head: u32, head_dim: u32, scale: f32, kvq: u32, turbo: u32, pi: Option<&DeviceBuf>) -> Result {
        dsv4_attention_at(out, 0, q, 0, raw, n_raw, comp, n_comp, allowed, sinks, n_head, head_dim, scale, kvq, turbo, pi)
    }

    /// dsv4_attention with byte offsets into out/q (chunked prefill's
    /// per-token interleave).
    #[allow(clippy::too_many_arguments)]
    pub fn dsv4_attention_at(out: &mut DeviceBuf, out_off: usize, q: &DeviceBuf, q_off: usize, raw: &DeviceBuf, n_raw: u32, comp: Option<&DeviceBuf>, n_comp: u32, allowed: Option<&DeviceBuf>, sinks: &DeviceBuf, n_head: u32, head_dim: u32, scale: f32, kvq: u32, turbo: u32, pi: Option<&DeviceBuf>) -> Result {
        let out_ptr = unsafe { (out.ptr_mut() as *mut u8).add(out_off) as *mut c_void };
        let q_ptr = unsafe { (q.ptr() as *const u8).add(q_off) as *const c_void };
        check(
            unsafe {
                ig_dsv4_attention(out_ptr, q_ptr, raw.ptr(), n_raw, comp.map_or(std::ptr::null(), |b| b.ptr()), n_comp, allowed.map_or(std::ptr::null(), |b| b.ptr()), sinks.ptr(), n_head, head_dim, scale, kvq, turbo, pi.map_or(std::ptr::null(), |b| b.ptr()))
            },
            "dsv4_attention",
        )
    }

    /// dsv4 attention emitting per-head partial LSE (M8-3 DP-attention
    /// cross-card merge). Same math as `dsv4_attention_at`, plus writes
    /// `lse[h] = m + log(den)` (log-sum-exp incl. sink) for each head so the
    /// caller can LSE-weight-merge partial outputs across cards.
    #[allow(clippy::too_many_arguments)]
    pub fn dsv4_attention_partial(out: &mut DeviceBuf, q: &DeviceBuf, raw: &DeviceBuf, n_raw: u32, comp: Option<&DeviceBuf>, n_comp: u32, allowed: Option<&DeviceBuf>, sinks: &DeviceBuf, lse: &mut DeviceBuf, n_head: u32, head_dim: u32, scale: f32, kvq: u32, turbo: u32, pi: Option<&DeviceBuf>) -> Result {
        check(
            unsafe {
                ig_dsv4_attention_partial(out.ptr_mut(), q.ptr(), raw.ptr(), n_raw, comp.map_or(std::ptr::null(), |b| b.ptr()), n_comp, allowed.map_or(std::ptr::null(), |b| b.ptr()), sinks.ptr(), lse.ptr_mut(), n_head, head_dim, scale, kvq, turbo, pi.map_or(std::ptr::null(), |b| b.ptr()))
            },
            "dsv4_attention_partial",
        )
    }

    /// ds4's fp8 e4m3 round-trip on the non-rope dims of each row
    /// (64-wide blocks, power-of-2 scale, clamp +-448). In place.
    pub fn dsv4_fp8_sim(x: &mut DeviceBuf, n_rows: u32, head_dim: u32, n_rot: u32) -> Result {
        check(unsafe { ig_dsv4_fp8_sim(x.ptr_mut(), n_rows, head_dim, n_rot) }, "dsv4_fp8_sim")
    }

    /// Round f32 values through f16 storage in place (V4 cache rows).
    pub fn dsv4_f16_round(x: &mut DeviceBuf, n: u32) -> Result {
        check(unsafe { ig_dsv4_f16_round(x.ptr_mut(), n) }, "dsv4_f16_round")
    }

    /* ---- W-ING-2/3 launch-count fusions (IG_ATTN_FUSE=1, default off) ----
     * Thin wrappers over the fused entries at the end of ig_kernels.cu. Each
     * one reproduces the arithmetic of the kernels it replaces; with the
     * switch unset none of them is called. */

    /// Standalone q8_0 activation quantization, so one x lane can feed
    /// several pre-quantized GEMV calls without re-quantizing.
    pub fn q8_0_quantize(xq: &mut DeviceBuf, xscale: &mut DeviceBuf, x: &DeviceBuf, in_dim: u32, n_tok: u32) -> Result {
        check(unsafe { ig_q8_0_quantize(xq.ptr_mut(), xscale.ptr_mut(), x.ptr(), in_dim, n_tok) }, "q8_0_quantize")
    }

    /// q8_0 GEMV against a pre-quantized activation lane (the n_tok == 1
    /// warp8 route of `matmul_q8_0`, bitwise identical).
    pub fn matmul_q8_0_preq(out: &mut DeviceBuf, w: &DeviceBuf, xq: &DeviceBuf, xscale: &DeviceBuf, in_dim: u32, out_dim: u32) -> Result {
        check(unsafe { ig_q8_0_matmul_preq(out.ptr_mut(), w.ptr(), xq.ptr(), xscale.ptr(), in_dim, out_dim) }, "matmul_q8_0_preq")
    }

    /// Stage-2 S2a (IG_BATCH_FUSE_QUANT1=1, default off): multi-row twin of
    /// [`matmul_q8_0_preq`] — the whole `matmul_q8_0` dispatch (n_tok 1..=8)
    /// against an activation lane an earlier kernel already quantized, so
    /// several projections can share one `q8_0_quantize`. Bitwise identical
    /// to `q8_0_quantize(xq, xscale, x)` + `matmul_q8_0(out, w, x)`; n_tok
    /// >= 16 (the MMA/split-K lane) is refused by the entry and surfaces here
    /// as an error, never as a silent fallback.
    pub fn matmul_q8_0_preqn(out: &mut DeviceBuf, w: &DeviceBuf, xq: &DeviceBuf, xscale: &DeviceBuf, in_dim: u32, out_dim: u32, n_tok: u32) -> Result {
        check(unsafe { ig_q8_0_matmul_preqn(out.ptr_mut(), w.ptr(), xq.ptr(), xscale.ptr(), in_dim, out_dim, n_tok) }, "matmul_q8_0_preqn")
    }

    /// Stage-2 W4 (`IG_HEAD_CUT2=1`, default off): one q8_0 GEMM launch for
    /// 3..=8 rows in which each weight block is loaded once and dotted against
    /// every row. Bitwise identical to [`Self::matmul_q8_0_preqn`] at the same
    /// shape (same lane -> block order, same term rounding, same warp tree;
    /// pinned by the `q8_0_matmul_selftest` GPU gate).
    ///
    /// Returns `Ok(false)` when the entry refuses the shape/geometry, so the
    /// caller can keep the shipped `preqn` launch without a silent change of
    /// numerics; a failed launch is an `Err`, never a fallback.
    pub fn matmul_q8_0_preq8(out: &mut DeviceBuf, w: &DeviceBuf, xq: &DeviceBuf, xscale: &DeviceBuf, in_dim: u32, out_dim: u32, n_tok: u32) -> Result<bool> {
        let rc = unsafe {
            ig_q8_0_matmul_preq8(out.ptr_mut(), w.ptr(), xq.ptr(), xscale.ptr(), in_dim, out_dim, n_tok)
        };
        if rc < 0 {
            return Err(Error("matmul_q8_0_preq8"));
        }
        Ok(rc > 0)
    }

    /// Decode lever B, site lm_head (`IG_HEAD_PREQ8_REPACK=1`, default off):
    /// the two lossless planes of one q8_0 head matrix, built once at weight
    /// load by [`q8_0_repack_planes`] and audited there (byte multiset plus the
    /// per-block `(d, qs)` bijection, the shape `dg_trtllm_fp4.h:202` uses for
    /// `sf_bijection_errors`).
    ///
    /// `qs` is the int8 plane `[rows][blocks*32]` (row stride K, every 32-byte
    /// block 16-byte aligned) and `scale` the fp16 plane `[rows][blocks]`.
    /// Together they are the source bytes: nothing is requantized, no scale is
    /// rounded, so the GEMM that consumes them must be bit-identical to the
    /// shipped 34-byte launch, not close.
    pub struct Q8RepackPlanes {
        qs: DeviceBuf,
        scale: DeviceBuf,
        rows: u32,
        blocks: u32,
        /// What the load-time audit proved.
        pub audit: crate::q8_repack::RepackAudit,
    }

    impl Q8RepackPlanes {
        /// Output rows of the source matrix (the vocabulary for lm_head).
        pub fn rows(&self) -> u32 {
            self.rows
        }
        /// 32-K blocks per row (`in_dim / 32`).
        pub fn blocks(&self) -> u32 {
            self.blocks
        }
        /// Inner extent the planes describe (`blocks * 32`).
        pub fn in_dim(&self) -> u32 {
            self.blocks * 32
        }
        pub fn qs_bytes(&self) -> usize {
            self.qs.bytes()
        }
        pub fn scale_bytes(&self) -> usize {
            self.scale.bytes()
        }
        /// True when the weight budget placed either plane in pinned host
        /// memory instead of VRAM (`DeviceBuf::from_bytes`'s overflow path).
        /// A pinned plane is read over PCIe, so a timing on it measures the
        /// link, not HBM: the probe refuses to grade such a run and the load
        /// line names the residency.
        pub fn is_pinned(&self) -> bool {
            self.qs.is_pinned() || self.scale.is_pinned()
        }
    }

    /// Split one shipped q8_0 matrix (`rows x blocks x 34` bytes) into the two
    /// planes, audit the result and upload them. `Ok(None)` means the shape does
    /// not describe `src` (the caller keeps the shipped layout); the caller must
    /// treat an audit that is not `ok()` as fatal, never as a fallback.
    pub fn q8_0_repack_planes(
        src: &[u8],
        rows: u32,
        blocks: u32,
    ) -> Result<Option<Q8RepackPlanes>> {
        let Some(split) = crate::q8_repack::repack(src, rows as usize, blocks as usize) else {
            return Ok(None);
        };
        let qs = DeviceBuf::from_bytes(crate::q8_repack::qs_as_bytes(&split.qs))?;
        let scale = DeviceBuf::from_bytes(crate::q8_repack::scale_as_bytes(&split.scale))?;
        Ok(Some(Q8RepackPlanes {
            qs,
            scale,
            rows,
            blocks,
            audit: split.audit,
        }))
    }

    /// Decode lever B, site lm_head (`IG_HEAD_PREQ8_REPACK=1`, default off):
    /// the head GEMM over the repacked planes with the multi-stage cp.async load
    /// path. Same arithmetic, same lane -> block map, same warp reduction tree as
    /// [`Self::matmul_q8_0_preq8`], so the output is required to be bit-identical
    /// (pinned by `ig_q8_0_preq8_repack_selftest` on device and by the
    /// `repacked_body_is_bit_identical_to_the_shipped_body` CPU gate).
    ///
    /// Returns `Ok(false)` when the entry refuses (batch-invariant mode, a shape
    /// outside 3..=8 rows, `in_dim % 256 != 0`, pre-Ampere, a misaligned base);
    /// the caller keeps the shipped launch. A failed launch is an `Err`.
    pub fn matmul_q8_0_preq8_repacked(
        out: &mut DeviceBuf,
        w: &Q8RepackPlanes,
        xq: &DeviceBuf,
        xscale: &DeviceBuf,
        in_dim: u32,
        out_dim: u32,
        n_tok: u32,
    ) -> Result<bool> {
        // The planes are a load-time image of ONE matrix; a caller that hands
        // over a different shape would read past the plane, so refuse instead
        // of trusting the entry's own bound checks.
        if w.in_dim() != in_dim || w.rows() != out_dim {
            return Ok(false);
        }
        let rc = unsafe {
            ig_q8_0_matmul_preq8_repacked(
                out.ptr_mut(),
                w.qs.ptr(),
                w.scale.ptr(),
                xq.ptr(),
                xscale.ptr(),
                in_dim,
                out_dim,
                n_tok,
            )
        };
        if rc < 0 {
            return Err(Error("matmul_q8_0_preq8_repacked"));
        }
        Ok(rc > 0)
    }

    /// Device gate for [`Self::matmul_q8_0_preq8_repacked`]: bit identity
    /// against both shipped launches at the head shape plus the plane audit.
    pub fn q8_0_preq8_repack_selftest() -> bool {
        unsafe { ig_q8_0_preq8_repack_selftest() != 0 }
    }

    /// Two q8_0 GEMVs sharing one pre-quantized activation lane in a single
    /// launch (identical per-row reduction order).
    pub fn matmul_q8_0_preq2(out_a: &mut DeviceBuf, out_b: &mut DeviceBuf, w_a: &DeviceBuf, w_b: &DeviceBuf, xq: &DeviceBuf, xscale: &DeviceBuf, in_dim: u32, out_dim: u32) -> Result {
        check(unsafe { ig_q8_0_matmul_preq2(out_a.ptr_mut(), out_b.ptr_mut(), w_a.ptr(), w_b.ptr(), xq.ptr(), xscale.ptr(), in_dim, out_dim) }, "matmul_q8_0_preq2")
    }

    /// Stage-2 P4e3 (IG_DENSE_NMERGE): one q8_0 GEMV over a load-time
    /// N-merged weight matrix `[n0 + n1, in_dim]` (the row ranges of the two
    /// source q8_0 matrices copied verbatim, no repack). Rows below `n0`
    /// write `out0`, the rest write `out1[row - n0]`; each output element
    /// keeps the reference warp8 reduction order, so the result is bitwise
    /// identical to the two separate `n_tok == 1` launches.
    pub fn matmul_q8_0_seg2(out0: &mut DeviceBuf, out1: &mut DeviceBuf, w: &DeviceBuf, x: &DeviceBuf, in_dim: u32, n0: u32, n1: u32) -> Result {
        check(unsafe { ig_q8_0_matmul_seg2(out0.ptr_mut(), out1.ptr_mut(), w.ptr(), x.ptr(), in_dim, n0, n1) }, "matmul_q8_0_seg2")
    }

    /// Pre-quantized twin of [`matmul_q8_0_seg2`] (bitwise identical to the
    /// two separate preq launches).
    pub fn matmul_q8_0_seg2_preq(out0: &mut DeviceBuf, out1: &mut DeviceBuf, w: &DeviceBuf, xq: &DeviceBuf, xscale: &DeviceBuf, in_dim: u32, n0: u32, n1: u32) -> Result {
        check(unsafe { ig_q8_0_matmul_seg2_preq(out0.ptr_mut(), out1.ptr_mut(), w.ptr(), xq.ptr(), xscale.ptr(), in_dim, n0, n1) }, "matmul_q8_0_seg2_preq")
    }

    /// Stage-2 round-5 D5 step 1 (`IG_DENSE_T1_SEG2`, default off): ONE
    /// `n_tok == 1` launch for the two dense calls that consume the same
    /// activation row. The three destination segments come from two weight
    /// bases: `w0` rows `[0, n0)` write `out0`, `w1` rows `[0, n1)` write
    /// `out1`, and `w1` rows `[n1, n1 + n2)` write `out2`. Every row keeps the
    /// reference warp8 one-row-per-warp body and reduction order, and a row's
    /// weight bytes equal the bytes its own projection reads today, so every
    /// output element is bitwise identical to the two separate launches
    /// (pinned by the `q8_0_nmerge_seg3_selftest_one` device gate).
    ///
    /// `Ok(true)` means the merged launch was issued; `Ok(false)` means the
    /// entry refused the row count or the shape envelope (n_tok != 1, cc < 8,
    /// a zero segment, `in_dim` not a multiple of 32 or above the envelope), so
    /// the caller keeps both separate launches. A failed launch is an `Err`,
    /// never a silent fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_q8_0_seg3_t1(out0: &mut DeviceBuf, out1: &mut DeviceBuf, out2: &mut DeviceBuf, w0: &DeviceBuf, w1: &DeviceBuf, x: &DeviceBuf, in_dim: u32, n0: u32, n1: u32, n2: u32, n_tok: u32) -> Result<bool> {
        let rc = unsafe { ig_q8_0_matmul_seg3_t1(out0.ptr_mut(), out1.ptr_mut(), out2.ptr_mut(), w0.ptr(), w1.ptr(), x.ptr(), in_dim, n0, n1, n2, n_tok) };
        if rc < 0 {
            return Err(Error("matmul_q8_0_seg3_t1"));
        }
        Ok(rc > 0)
    }

    /// Pre-quantized twin of [`matmul_q8_0_seg3_t1`]: `xq`/`xscale` already
    /// hold the shared row's q8_0 lane, so the merged pair costs exactly ONE
    /// launch (the fused norm/quant lane produced the lane).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_q8_0_seg3_t1_preq(out0: &mut DeviceBuf, out1: &mut DeviceBuf, out2: &mut DeviceBuf, w0: &DeviceBuf, w1: &DeviceBuf, xq: &DeviceBuf, xscale: &DeviceBuf, in_dim: u32, n0: u32, n1: u32, n2: u32, n_tok: u32) -> Result<bool> {
        let rc = unsafe { ig_q8_0_matmul_seg3_t1_preq(out0.ptr_mut(), out1.ptr_mut(), out2.ptr_mut(), w0.ptr(), w1.ptr(), xq.ptr(), xscale.ptr(), in_dim, n0, n1, n2, n_tok) };
        if rc < 0 {
            return Err(Error("matmul_q8_0_seg3_t1_preq"));
        }
        Ok(rc > 0)
    }

    /// Stage-2 round-5 D5 step 1: on-device byte comparison of the merged
    /// three-segment `n_tok == 1` entry against the two production launches it
    /// replaces (compressor fused single launch + the E3 indexer pair), in both
    /// the f32-activation and the pre-quantized lanes, plus the loud refusals.
    /// Returns false on the first mismatch; the armed lane calls it once at
    /// model init and treats false as fatal (never a silent fallback).
    pub fn q8_0_seg3_t1_selftest() -> bool {
        unsafe { ig_q8_0_nmerge_seg3_selftest() != 0 }
    }

    /// Stage-2 W3 (IG_NMERGE_T8, default off): the t > 1 N-merge GEMM. Same
    /// load-time merged `[n0 + n1, in_dim]` q8_0 weight layout and segmented
    /// epilogue as [`matmul_q8_0_seg2`], but `n_tok` in 2..=16 rows go through
    /// the legacy 16-token tiled q8_0 body. One launch replaces two separate
    /// GEMMs; each output element is bitwise identical to the separate
    /// `ig_q8_0_matmul` (tiled) launch it replaces. The entry refuses
    /// n_tok outside 2..=16 and cc < 8 (loud, never clamped); the caller keeps
    /// the separate launches on a refusal.
    pub fn matmul_q8_0_seg2_rows(out0: &mut DeviceBuf, out1: &mut DeviceBuf, w: &DeviceBuf, x: &DeviceBuf, in_dim: u32, n0: u32, n1: u32, n_tok: u32) -> Result {
        check(unsafe { ig_q8_0_matmul_seg2_rows(out0.ptr_mut(), out1.ptr_mut(), w.ptr(), x.ptr(), in_dim, n0, n1, n_tok) }, "matmul_q8_0_seg2_rows")
    }

    /// Pre-quantized twin of [`matmul_q8_0_seg2_rows`]: `xq`/`xscale` hold the
    /// `n_tok` rows an earlier fused norm/quant launch produced, so the merged
    /// GEMM issues no activation-quantization launch of its own.
    pub fn matmul_q8_0_seg2_rows_preq(out0: &mut DeviceBuf, out1: &mut DeviceBuf, w: &DeviceBuf, xq: &DeviceBuf, xscale: &DeviceBuf, in_dim: u32, n0: u32, n1: u32, n_tok: u32) -> Result {
        check(unsafe { ig_q8_0_matmul_seg2_rows_preq(out0.ptr_mut(), out1.ptr_mut(), w.ptr(), xq.ptr(), xscale.ptr(), in_dim, n0, n1, n_tok) }, "matmul_q8_0_seg2_rows_preq")
    }

    /// Stage-2 W3b (`IG_NMERGE_T8_PREQ`, default off): the t = 3..8 N-merge
    /// GEMM on the W4 one-weight-read `preq8` body instead of the legacy tiled
    /// body W3 used. Same load-time merged `[n0 + n1, in_dim]` q8_0 weight
    /// layout and segmented epilogue as [`matmul_q8_0_seg2_rows`]; each output
    /// element is bitwise identical to the two separate per-segment `preqn`
    /// launches (and to two separate [`matmul_q8_0_preq8`] launches), pinned by
    /// the `q8_0_nmerge_rows8_selftest_one` device gate.
    ///
    /// `Ok(true)` means the merged launch was issued; `Ok(false)` means the
    /// entry refused the row count / geometry (cc < 8, n_tok outside 3..=8, an
    /// unaligned activation base), so the caller keeps both separate launches.
    /// A failed launch is an `Err`, never a silent fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_q8_0_seg2_rows8(out0: &mut DeviceBuf, out1: &mut DeviceBuf, w: &DeviceBuf, x: &DeviceBuf, in_dim: u32, n0: u32, n1: u32, n_tok: u32) -> Result<bool> {
        let rc = unsafe { ig_q8_0_matmul_seg2_rows8(out0.ptr_mut(), out1.ptr_mut(), w.ptr(), x.ptr(), in_dim, n0, n1, n_tok) };
        if rc < 0 {
            return Err(Error("matmul_q8_0_seg2_rows8"));
        }
        Ok(rc > 0)
    }

    /// Pre-quantized twin of [`matmul_q8_0_seg2_rows8`]: the pair costs exactly
    /// ONE launch because `xq`/`xscale` already hold the fused norm/quant lane.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_q8_0_seg2_rows8_preq(out0: &mut DeviceBuf, out1: &mut DeviceBuf, w: &DeviceBuf, xq: &DeviceBuf, xscale: &DeviceBuf, in_dim: u32, n0: u32, n1: u32, n_tok: u32) -> Result<bool> {
        let rc = unsafe { ig_q8_0_matmul_seg2_rows8_preq(out0.ptr_mut(), out1.ptr_mut(), w.ptr(), xq.ptr(), xscale.ptr(), in_dim, n0, n1, n_tok) };
        if rc < 0 {
            return Err(Error("matmul_q8_0_seg2_rows8_preq"));
        }
        Ok(rc > 0)
    }

    /// rms_norm + q8_0 quantize of the same rows in one launch.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_quant_q8_0(out: &mut DeviceBuf, xq: &mut DeviceBuf, xscale: &mut DeviceBuf, x: &DeviceBuf, w: &DeviceBuf, n: u32, rows: u32, eps: f32) -> Result {
        check(unsafe { ig_rms_norm_quant_q8_0(out.ptr_mut(), xq.ptr_mut(), xscale.ptr_mut(), x.ptr(), w.ptr(), n, rows, eps) }, "rms_norm_quant_q8_0")
    }

    /// Per-head rms_norm + forward rope tail (legacy
    /// `gqa_head_rms_norm` + `dsv4_rope_tail_pos`) in one launch.
    #[allow(clippy::too_many_arguments)]
    pub fn dsv4_q_head_rms_rope(x: &mut DeviceBuf, pos: &DeviceBuf, rows: u32, n_head: u32, head_dim: u32, rot_dim: u32, eps: f32, r: &RopeCfg) -> Result {
        check(unsafe { ig_dsv4_q_head_rms_rope(x.ptr_mut(), pos.ptr(), rows, n_head, head_dim, rot_dim, eps, r.n_ctx_orig, r.freq_base, r.freq_scale, r.ext_factor, r.attn_factor, r.beta_fast, r.beta_slow) }, "dsv4_q_head_rms_rope")
    }

    /// V chain (rms_norm + forward rope tail + e4m3 round-trip + optional f16
    /// storage round-trip) in one launch.
    #[allow(clippy::too_many_arguments)]
    pub fn dsv4_v_rms_rope_fp8_f16(v: &mut DeviceBuf, k: &DeviceBuf, w: &DeviceBuf, pos: &DeviceBuf, rows: u32, head_dim: u32, rot_dim: u32, eps: f32, r: &RopeCfg, f16_round: bool) -> Result {
        check(unsafe { ig_dsv4_v_rms_rope_fp8_f16(v.ptr_mut(), k.ptr(), w.ptr(), pos.ptr(), rows, head_dim, rot_dim, eps, r.n_ctx_orig, r.freq_base, r.freq_scale, r.ext_factor, r.attn_factor, r.beta_fast, r.beta_slow, f16_round as u32) }, "dsv4_v_rms_rope_fp8_f16")
    }

    /// swiglu + q8_0 quantize of the same rows in one launch (legacy
    /// `swiglu` + `q8_0_quantize`).
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_quant_q8_0(out: &mut DeviceBuf, xq: &mut DeviceBuf, xscale: &mut DeviceBuf, gate: &DeviceBuf, up: &DeviceBuf, n: u32, rows: u32, clamp: f32, weight: f32, act_op: u32) -> Result {
        check(unsafe { ig_swiglu_quant_q8_0(out.ptr_mut(), xq.ptr_mut(), xscale.ptr_mut(), gate.ptr(), up.ptr(), n, rows, clamp, weight, act_op) }, "swiglu_quant_q8_0")
    }

    /* ---- Stage-1.4 catch-up (3) launch merges (IG_FUSE_EW=1, default off) ----
     * Thin wrappers over the merged entries at the end of ig_kernels.cu. Each
     * one is the exact launch pair it replaces in a single launch; with the
     * switch unset none of them is called. */

    /// `add(a, b)` plus the bf16 round-to-nearest-even mirror of the sum in
    /// one launch (legacy `add` + `pack_bf16`).
    pub fn add_pack_bf16(out: &mut DeviceBuf, mirror: &mut DeviceBuf, a: &DeviceBuf, b: &DeviceBuf, n: u32) -> Result {
        check(unsafe { ig_add_pack_bf16(out.ptr_mut(), mirror.ptr_mut(), a.ptr(), b.ptr(), n) }, "add_pack_bf16")
    }

    /// `matmul_f32(out, w, x)` plus the bf16 mirror of `x` in one launch
    /// (legacy `matmul_f32` + `pack_bf16(x)`).
    pub fn matmul_f32_mirror_bf16(out: &mut DeviceBuf, mirror: &mut DeviceBuf, w: &DeviceBuf, x: &DeviceBuf, in_dim: u32, out_dim: u32, n_tok: u32) -> Result {
        check(unsafe { ig_matmul_f32_mirror_bf16(out.ptr_mut(), mirror.ptr_mut(), w.ptr(), x.ptr(), in_dim, out_dim, n_tok) }, "matmul_f32_mirror_bf16")
    }

    /// Stage-2 S2a (IG_BATCH_FUSE_HC=1, default off): the hc control
    /// projection with the slot-pool gather folded into its input read — one
    /// launch in place of `mhc_pool_gather` + `matmul_f32_mirror_bf16`
    /// (bitwise: the gather is a pure f32 copy of the rows the GEMM reads).
    pub fn matmul_f32_gather_mirror_bf16(out: &mut DeviceBuf, mirror: &mut DeviceBuf, w: &DeviceBuf, pool: &DeviceBuf, slots: &DeviceBuf, in_dim: u32, out_dim: u32, n_tok: u32) -> Result {
        check(unsafe { ig_matmul_f32_gather_mirror_bf16(out.ptr_mut(), mirror.ptr_mut(), w.ptr(), pool.ptr(), slots.ptr(), in_dim, out_dim, n_tok) }, "matmul_f32_gather_mirror_bf16")
    }

    /// Stage-2 S2a: in-process on-device A/B gate for the three batch-lane
    /// launch merges (hc gather+GEMM+mirror, multi-row paged-KV store, shared
    /// q8_0 lane + multi-row pre-quantized GEMV). Byte-compares each entry
    /// against the exact launches it replaces; prints BATCH_FUSE_SELFTEST_OK
    /// or the first differing byte.
    pub fn batch_fuse_selftest() -> bool {
        unsafe { ig_batch_fuse_selftest() != 0 }
    }

    /// Stage-2 round-5 D1: in-process on-device A/B gate for the fused
    /// norm+quant launch. Byte-compares `rms_norm_quant_q8_0` against
    /// `rms_norm` followed by the separate `q8_0_quantize` (normed rows, xq
    /// codes and xscale) over several shapes and the zero / tiny / single-spike
    /// edge rows, and requires the negative controls to differ. Prints
    /// NORMQ_FUSE_SELFTEST_OK or the first differing byte.
    pub fn normq_fuse_selftest() -> bool {
        unsafe { ig_normq_fuse_selftest() != 0 }
    }

    /// `unpack_bf16` plus the following `rms_norm` over the same rows in one
    /// launch (legacy `unpack_bf16` + `rms_norm`).
    pub fn unpack_rms_norm(out: &mut DeviceBuf, mirror: &mut DeviceBuf, x: &DeviceBuf, w: &DeviceBuf, n: u32, rows: u32, eps: f32) -> Result {
        check(unsafe { ig_unpack_rms_norm(out.ptr_mut(), mirror.ptr_mut(), x.ptr(), w.ptr(), n, rows, eps) }, "unpack_rms_norm")
    }

    /// `unpack_bf16` plus the following `rms_norm_quant_q8_0` in one launch
    /// (legacy `unpack_bf16` + `rms_norm_quant_q8_0`).
    #[allow(clippy::too_many_arguments)]
    pub fn unpack_rms_norm_quant_q8_0(out: &mut DeviceBuf, xq: &mut DeviceBuf, xscale: &mut DeviceBuf, mirror: &mut DeviceBuf, x: &DeviceBuf, w: &DeviceBuf, n: u32, rows: u32, eps: f32) -> Result {
        check(unsafe { ig_unpack_rms_norm_quant_q8_0(out.ptr_mut(), xq.ptr_mut(), xscale.ptr_mut(), mirror.ptr_mut(), x.ptr(), w.ptr(), n, rows, eps) }, "unpack_rms_norm_quant_q8_0")
    }

    /// Stage-1.4 device gate for the four merged entries: byte comparison
    /// against the launch pair each one replaces (no tolerance).
    pub fn fuse_ew_selftest() -> bool {
        unsafe { ig_fuse_ew_selftest() != 0 }
    }

    /// W-ING-2/3 device-vs-legacy selftest for every fused entry: bitwise
    /// comparison of the fused kernels against the legacy chain they replace,
    /// plus the `rows == n_tok * n_head` shape contract of the q head/rope
    /// entry. Runs on a CUDA device (see tests/selftests.rs); returns false on
    /// the first mismatch and prints the offending byte.
    pub fn wing23_fuse_selftest() -> bool {
        unsafe { ig_wing23_fuse_selftest() != 0 }
    }

    /// Device-side Sinkhorn HC gate split: mix[6*n_hc] -> coef buffer
    /// (pre | post | comb in kernel layout), zero host round-trips.
    #[allow(clippy::too_many_arguments)]
    pub fn dsv4_sinkhorn(coef: &mut DeviceBuf, mix: &DeviceBuf, scale: &DeviceBuf, base: &DeviceBuf, n_hc: u32, iters: u32, eps: f32, n_tok: u32) -> Result {
        check(unsafe { ig_dsv4_sinkhorn(coef.ptr_mut(), mix.ptr(), scale.ptr(), base.ptr(), n_hc, iters, eps, n_tok) }, "dsv4_sinkhorn")
    }

    /// hc_mix with device-resident coefficients (offsets into the
    /// sinkhorn coef buffer; blk_off -1 = no block gains).
    #[allow(clippy::too_many_arguments)]
    pub fn dsv4_hc_mix_dev(out: &mut DeviceBuf, streams: &DeviceBuf, block: Option<&DeviceBuf>, coef: &DeviceBuf, st_off: u32, blk_off: i32, n_embd: u32, n_hc: u32, n_out: u32, n_tok: u32) -> Result {
        check(unsafe { ig_dsv4_hc_mix_dev(out.ptr_mut(), streams.ptr(), block.map_or(std::ptr::null(), |b| b.ptr()), coef.ptr(), st_off, blk_off, n_embd, n_hc, n_out, n_tok) }, "dsv4_hc_mix_dev")
    }

    /// v2 batch hc: rms_norm over each row's stream read from its SLOT in the
    /// hc state pool (`slots[row]`). Token-major output feeds the contiguous
    /// control projection; one launch covers the whole sub-batch.
    #[allow(clippy::too_many_arguments)]
    pub fn dsv4_rms_norm_slot(out: &mut DeviceBuf, pool: &DeviceBuf, w: &DeviceBuf, slots: &DeviceBuf, n: u32, rows: u32, eps: f32) -> Result {
        check(unsafe { ig_dsv4_rms_norm_slot(out.ptr_mut(), pool.ptr(), w.ptr(), slots.ptr(), n, rows, eps) }, "dsv4_rms_norm_slot")
    }

    /// v2 batch hc: hc_mix_dev over slot-addressed pool rows. `out` may alias
    /// `pool` (hc_post writes back to the same slots); the kernel preloads the
    /// source streams so the in-place form is safe.
    #[allow(clippy::too_many_arguments)]
    pub fn dsv4_hc_mix_dev_slot(out: &mut DeviceBuf, pool: &DeviceBuf, block: Option<&DeviceBuf>, coef: &DeviceBuf, slots: &DeviceBuf, st_off: u32, blk_off: i32, n_embd: u32, n_hc: u32, n_out: u32, n_tok: u32) -> Result {
        check(unsafe { ig_dsv4_hc_mix_dev_slot(out.ptr_mut(), pool.ptr(), block.map_or(std::ptr::null(), |b| b.ptr()), coef.ptr(), slots.ptr(), st_off, blk_off, n_embd, n_hc, n_out, n_tok) }, "dsv4_hc_mix_dev_slot")
    }

    /// v2 batch hc: in-place form of `dsv4_hc_mix_dev_slot` — the hc state pool
    /// is both source and destination (hc_post writes the new streams back to
    /// the same slots). Same underlying kernel; the dedicated signature lets the
    /// caller express the aliasing (`&mut pool` used as `out` and `pool`).
    #[allow(clippy::too_many_arguments)]
    pub fn dsv4_hc_mix_dev_slot_inplace(pool: &mut DeviceBuf, block: Option<&DeviceBuf>, coef: &DeviceBuf, slots: &DeviceBuf, st_off: u32, blk_off: i32, n_embd: u32, n_hc: u32, n_out: u32, n_tok: u32) -> Result {
        let out_ptr = pool.ptr_mut();
        let pool_ptr = pool.ptr();
        check(unsafe { ig_dsv4_hc_mix_dev_slot(out_ptr, pool_ptr, block.map_or(std::ptr::null(), |b| b.ptr()), coef.ptr(), slots.ptr(), st_off, blk_off, n_embd, n_hc, n_out, n_tok) }, "dsv4_hc_mix_dev_slot_inplace")
    }

    /// Streaming compressor step fully on-device; cache_row is the
    /// emit target (pass a dummy when emit is false).
    /// K2-5a F3: `bf16_row` (buf, byte off) is the dense-pool emit row -
    /// None keeps the legacy behavior (quant sim only, no bf16 mirror).
    #[allow(clippy::too_many_arguments)]
    pub fn dsv4_comp_step(state_kv: &mut DeviceBuf, state_sc: &mut DeviceBuf, cache_row: &mut DeviceBuf, cache_off: usize, bf16_row: Option<(&mut DeviceBuf, usize)>, kv_cur: &DeviceBuf, sc_cur: &DeviceBuf, cur_off: usize, ape: &DeviceBuf, norm: &DeviceBuf, width: u32, head_dim: u32, ratio: u32, pos: u32, emit: bool, is_idx: bool, rms_eps: f32, r: &RopeCfg, kvq: u32, turbo: u32, pi: Option<&DeviceBuf>) -> Result {
        let row_ptr = unsafe { (cache_row.ptr_mut() as *mut u8).add(cache_off) as *mut c_void };
        let bf16_ptr = match bf16_row {
            Some((b, off)) => unsafe { (b.ptr_mut() as *mut u8).add(off) as *mut c_void },
            None => std::ptr::null_mut(),
        };
        let kv_ptr = unsafe { (kv_cur.ptr() as *const u8).add(cur_off) as *const c_void };
        let sc_ptr = unsafe { (sc_cur.ptr() as *const u8).add(cur_off) as *const c_void };
        check(
            unsafe {
                ig_dsv4_comp_step(state_kv.ptr_mut(), state_sc.ptr_mut(), row_ptr, bf16_ptr, kv_ptr, sc_ptr, ape.ptr(), norm.ptr(), width, head_dim, ratio, pos, emit as u32, is_idx as u32, rms_eps, 64, r.n_ctx_orig, r.freq_base, r.freq_scale, r.ext_factor, r.attn_factor, kvq, turbo, pi.map_or(std::ptr::null(), |b| b.ptr()))
            },
            "dsv4_comp_step",
        )
    }

    /// N1-S11c-3: `dsv4_comp_step` for a whole run of consecutive tokens in
    /// ONE launch (single-block order-preserving device-side serial loop).
    /// `cache_off` addresses the run's FIRST emit row (n_comp * row stride
    /// at run start); the kernel walks consecutive rows on its own emit
    /// schedule ((pos + 1) % ratio == 0, same source as the engine's
    /// w.ratio). Per-step math identical to the single-step kernel.
    /// K2-5a F3: `bf16` is (dense-pool buf, per-emit block-numbers buf) -
    /// paged addressing via an explicit block table (rows are NOT
    /// contiguous: mixed-ratio layers consume old table entries, LIFO
    /// release hands out descending runs; mirrors vendored
    /// pagedKvCompress block_table_kv). None keeps the legacy behavior
    /// (quant sim only, no bf16 mirror).
    #[allow(clippy::too_many_arguments)]
    pub fn dsv4_comp_step_run(state_kv: &mut DeviceBuf, state_sc: &mut DeviceBuf, cache: &mut DeviceBuf, cache_off: usize, bf16: Option<(&mut DeviceBuf, &DeviceBuf)>, kv_cur: &DeviceBuf, cur_off: usize, sc_cur: &DeviceBuf, sc_off: usize, ape: &DeviceBuf, norm: &DeviceBuf, width: u32, head_dim: u32, ratio: u32, pos0: u32, t: u32, is_idx: bool, rms_eps: f32, r: &RopeCfg, kvq: u32, turbo: u32, pi: Option<&DeviceBuf>) -> Result {
        let cache_ptr = unsafe { (cache.ptr_mut() as *mut u8).add(cache_off) as *mut c_void };
        let (bf16_ptr, blocks_ptr) = match bf16 {
            Some((b, blocks)) => (b.ptr_mut(), blocks.ptr() as *const c_void),
            None => (std::ptr::null_mut(), std::ptr::null()),
        };
        let kv_ptr = unsafe { (kv_cur.ptr() as *const u8).add(cur_off) as *const c_void };
        let sc_ptr = unsafe { (sc_cur.ptr() as *const u8).add(sc_off) as *const c_void };
        check(
            unsafe {
                ig_dsv4_comp_step_run(state_kv.ptr_mut(), state_sc.ptr_mut(), cache_ptr, bf16_ptr, blocks_ptr, kv_ptr, sc_ptr, ape.ptr(), norm.ptr(), width, head_dim, ratio, pos0, t, is_idx as u32, rms_eps, 64, r.n_ctx_orig, r.freq_base, r.freq_scale, r.ext_factor, r.attn_factor, kvq, turbo, pi.map_or(std::ptr::null(), |b| b.ptr()))
            },
            "dsv4_comp_step_run",
        )
    }

    /// Round five (`IG_PREFILL_IDX_LAYER`, default off): the layer's indexer
    /// recursion as ONE launch, `grid = n_runs`, block `r` running the SAME
    /// device body the shipped per-run launch runs, over descriptor `r`. The
    /// descriptors are built by the engine (one per run of the layer) and
    /// uploaded on the forward's own stream by the caller -- this entry adds no
    /// synchronisation: the launch replaces N-1 grid-completion boundaries of
    /// the per-run loop and adds none.
    #[allow(clippy::too_many_arguments)]
    pub fn dsv4_comp_step_layer(desc: &DeviceBuf, n_runs: u32, ape: &DeviceBuf, norm: &DeviceBuf, width: u32, head_dim: u32, ratio: u32, rms_eps: f32, r: &RopeCfg) -> Result {
        check(
            unsafe {
                ig_dsv4_comp_step_layer(desc.ptr(), n_runs, ape.ptr(), norm.ptr(), width, head_dim, ratio, 1, rms_eps, 64, r.n_ctx_orig, r.freq_base, r.freq_scale, r.ext_factor, r.attn_factor, 0, 0)
            },
            "dsv4_comp_step_layer",
        )
    }

    /// Round five: the shipped per-run launch addressed by a descriptor (the
    /// descriptor-set form of `dsv4_comp_step_run`: same kernel, same entry,
    /// same arguments). The rig-armed unarmed-switch lane uses it to issue the
    /// layer's N launches contiguously so the per-layer bracket tiles; the
    /// switch-off, rig-off lane never calls it.
    #[allow(clippy::too_many_arguments)]
    pub fn dsv4_comp_step_run_desc(d: &Dsv4IdxLayerDesc, ape: &DeviceBuf, norm: &DeviceBuf, width: u32, head_dim: u32, ratio: u32, rms_eps: f32, r: &RopeCfg) -> Result {
        check(
            unsafe {
                ig_dsv4_comp_step_run(
                    d.state_kv,
                    d.state_sc,
                    d.cache,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    d.kv_cur,
                    d.sc_cur,
                    ape.ptr(),
                    norm.ptr(),
                    width,
                    head_dim,
                    ratio,
                    d.pos0,
                    d.t,
                    1,
                    rms_eps,
                    64,
                    r.n_ctx_orig,
                    r.freq_base,
                    r.freq_scale,
                    r.ext_factor,
                    r.attn_factor,
                    0,
                    0,
                    std::ptr::null(),
                )
            },
            "dsv4_comp_step_run_desc",
        )
    }

    /// Round five: the on-device bitwise A/B of the per-layer launch against
    /// the shipped per-run loop (same geometry, same inputs, an exact byte
    /// count over every emitted cache byte and of the whole final state, plus a
    /// negative control that restores and perturbs). Called once at engine
    /// construction while the switch is armed; a mismatch is fatal.
    ///
    /// Return code, deliberately three-valued (round five: one lease was spent
    /// on a check that printed a verdict without running its comparison): `2` =
    /// compared and bit-exact, `1` = compared and different (or a launch
    /// failed), `0` = NO comparison ran, which is a broken harness, not a
    /// verdict about the kernel.
    pub fn idx_layer_selftest() -> i32 {
        unsafe { ig_dsv4_idx_layer_selftest() }
    }

    /// Store one dsv4 latent row into a ring/comp slot, quantized per kvq
    /// (0 f32, 1 fp8, 2 fp16, 3 int8, 4 q8_0, 5 q4_0) with optional turbo
    /// (pi rotation for block formats).
    #[allow(clippy::too_many_arguments)] // kernel launch mirrors the CUDA signature
    pub fn dsv4_kv_store(dst: &mut DeviceBuf, dst_off: usize, src: &DeviceBuf, src_off: usize, head_dim: u32, kvq: u32, turbo: u32, pi: Option<&DeviceBuf>) -> Result {
        let dst_ptr = unsafe { (dst.ptr_mut() as *mut u8).add(dst_off) as *mut c_void };
        let src_ptr = unsafe { (src.ptr() as *const u8).add(src_off) as *const c_void };
        check(
            unsafe { ig_dsv4_kv_store(dst_ptr, src_ptr, head_dim, kvq, turbo, pi.map_or(std::ptr::null(), |b| b.ptr())) },
            "dsv4_kv_store",
        )
    }

    /// N1-S11c-2: `dsv4_kv_store` for a whole run — n_tok rows from `src`
    /// (row-major, head_dim each) quantized into a LINEAR `dst` scratch with
    /// the same per-row byte layout the ring uses. The ring push then becomes
    /// a wrap-aware D2D copy of the quantized rows.
    #[allow(clippy::too_many_arguments)] // kernel launch mirrors the CUDA signature
    pub fn dsv4_kv_store_block(dst: &mut DeviceBuf, dst_off: usize, src: &DeviceBuf, src_off: usize, n_tok: u32, head_dim: u32, kvq: u32, turbo: u32, pi: Option<&DeviceBuf>) -> Result {
        let dst_ptr = unsafe { (dst.ptr_mut() as *mut u8).add(dst_off) as *mut c_void };
        let src_ptr = unsafe { (src.ptr() as *const u8).add(src_off) as *const c_void };
        check(
            unsafe { ig_dsv4_kv_store_block(dst_ptr, src_ptr, n_tok, head_dim, kvq, turbo, pi.map_or(std::ptr::null(), |b| b.ptr())) },
            "dsv4_kv_store_block",
        )
    }

    /// K2-5a F2: the row-write bridge of the two-pool paged KV (one row): an f32
    /// latent row cast to bf16 and written into the pool (the vendored FMHA
    /// contract, always bf16). O2 device-read offset (the kernel reads the
    /// position from the device, as vLLM's device `slot_mapping` tensor does):
    /// `dst_off` is no longer computed on the host and baked into the CUDA graph;
    /// the kernel reads `pos[pos_idx]` from the device position array and computes
    /// the row `seq*n_swa + pos%n_swa` itself. A seq's static range can be baked,
    /// and the position buffer is written before the graph and read inside it.
    /// Production wiring is in F3.
    pub fn paged_kv_store_bf16(
        dst: &mut DeviceBuf,
        src: &DeviceBuf,
        src_off: usize,
        head_dim: u32,
        seq: u32,
        pos: &DeviceBuf,
        pos_idx: u32,
        n_swa: u32,
    ) -> Result {
        let src_ptr = unsafe { (src.ptr() as *const u8).add(src_off) as *const c_void };
        check(
            unsafe { ig_paged_kv_store_bf16(dst.ptr_mut(), src_ptr, head_dim, seq, pos.ptr(), pos_idx, n_swa) },
            "paged_kv_store_bf16",
        )
    }

    /// K2-5a F2: block version (n_rows rows written linearly, grid=n_rows) -- for batched
    /// selftest comparison; the descriptor-based scatter optimization of the batch path is
    /// wired with F3.
    /// A2.10 5-4: compact the prewritten dense half of a layer page row using
    /// the device indexer mask. `row` points at the layer row base (the SWA
    /// half is untouched), `lens` at that layer sparse_topk_lens slot.
    /// A2.10 5-5: the live mask width is the rows_dev device scalar (written
    /// outside the capture) and cap is the constant capacity the scan is
    /// bounded by; dense_tab is the shared logical-row to physical-block table
    /// the prewrite uploads each step, so the kernel needs no dense-prefix row.
    /// Long-context attribution (measurement only, default off): when
    /// `ctr` is Some the kernel appends its scanned rows, candidate rows,
    /// kernel ns and launch count to that buffer at the given u64 offset; None
    /// (the default) issues the byte-identical NULL-pointer launch.
    /// S4-lite-C2: `threads <= 1` (the default every caller passes) launches
    /// the historical single-thread kernel; a value > 1 selects the
    /// block-parallel kernel over the same inputs, whose page row, lens and
    /// counters are identical by construction.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_row_mask_compact(row: &mut DeviceBuf, row_off: usize, allowed: &DeviceBuf, dense_tab: &DeviceBuf, rows_dev: &DeviceBuf, cap: u32, swa: u32, topk: u32, lens: &mut DeviceBuf, lens_off: usize, ctr: Option<(&mut DeviceBuf, usize)>, threads: u32) -> Result {
        let row_ptr = unsafe { (row.ptr_mut() as *mut u8).add(row_off) as *mut i32 };
        let lens_ptr = unsafe { (lens.ptr_mut() as *mut u8).add(lens_off) as *mut i32 };
        let ctr_ptr = match ctr {
            Some((buf, off)) => unsafe { (buf.ptr_mut() as *mut u8).add(off * 8) as *mut c_void },
            None => std::ptr::null_mut(),
        };
        check(
            unsafe { ig_paged_row_mask_compact(row_ptr, allowed.ptr(), dense_tab.ptr() as *const i32, rows_dev.ptr() as *const i32, cap as i32, swa as i32, topk as i32, lens_ptr, ctr_ptr, threads as i32) },
            "paged_row_mask_compact",
        )
    }

    /// Cell-4 S1 (routing P1, IG_ROUTE_P1=1): merged "topk indices ->
    /// page-row dense-half direct write" launch replacing the
    /// idx_mask_scatter + paged_row_mask_compact pair on the armed lane.
    /// Same inputs as the pair (the top-k index set, the logical-row block
    /// table, the live-width device scalar) and the same side effects: the
    /// dense half in ascending logical row order, the sparse_topk_lens slot
    /// and the [4] u64 attribution accumulator at the given offset. The old
    /// path stays byte-identical: this launch is never issued unless the
    /// runtime switch arms it.
    #[allow(clippy::too_many_arguments)]
    pub fn route_p1_write(row: &mut DeviceBuf, row_off: usize, indices: &DeviceBuf, dense_tab: &DeviceBuf, rows_dev: &DeviceBuf, cap: u32, swa: u32, topk: u32, top_k: u32, lens: &mut DeviceBuf, lens_off: usize, ctr: Option<(&mut DeviceBuf, usize)>) -> Result {
        let row_ptr = unsafe { (row.ptr_mut() as *mut u8).add(row_off) as *mut i32 };
        let lens_ptr = unsafe { (lens.ptr_mut() as *mut u8).add(lens_off) as *mut i32 };
        let ctr_ptr = match ctr {
            Some((buf, off)) => unsafe { (buf.ptr_mut() as *mut u8).add(off * 8) as *mut c_void },
            None => std::ptr::null_mut(),
        };
        check(
            unsafe { ig_route_p1_write(row_ptr, indices.ptr(), dense_tab.ptr() as *const i32, rows_dev.ptr() as *const i32, cap as i32, swa as i32, topk as i32, top_k as i32, lens_ptr, ctr_ptr) },
            "route_p1_write",
        )
    }

    /// Cell-4 S1: in-process on-device A/B selftest — the historical
    /// idx_mask_scatter + paged_row_mask_compact pair (serial and the
    /// block-parallel default) against the merged route_p1_write on the same
    /// synthetic index sets, byte-comparing page rows, lens and counters.
    /// This is the bitwise proof for "P1 is a pure launch merge": the
    /// graph-on factory lane is cross-run nondeterministic (M8-7-Q4 /
    /// IG_DETERMINISTIC study), so a cross-process comparison cannot serve as
    /// the gate. The IG_ROUTE_P1=1 lane runs it once at load, before any
    /// capture.
    pub fn route_p1_selftest() -> bool {
        unsafe { ig_route_p1_selftest() != 0 }
    }

    /// Stage-2 P2b (IG_NORM_FUSE): fill the device YaRN cos/sin table
    /// [max_pos][rot_dim] fp32 (cos half || sin half) with the exact device
    /// expression of the legacy mla_rope_yarn, so the fused kernel's rope
    /// c/s values are bitwise identical to the inline computation.
    pub fn dsv4_norm_cos_sin_fill(dst: &mut DeviceBuf, max_pos: u32, rot_dim: u32, r: &RopeCfg) -> Result {
        check(
            unsafe {
                ig_dsv4_norm_cos_sin_fill(
                    dst.ptr_mut(),
                    max_pos,
                    rot_dim,
                    r.n_ctx_orig,
                    r.freq_base,
                    r.freq_scale,
                    r.ext_factor,
                    r.attn_factor,
                    r.beta_fast,
                    r.beta_slow,
                )
            },
            "dsv4_norm_cos_sin_fill",
        )
    }

    /// Stage-2 P2b (IG_NORM_FUSE): the fused QNormRope + KVRope + quant +
    /// paged-insert launch (cuda/fused_qknorm_rope.cu). One launch replaces
    /// the decode chain gqa_head_rms_norm + dsv4_rope_tail_pos(q) + rms_norm(v)
    /// + dsv4_rope_tail_pos(v) + dsv4_fp8_sim + [dsv4_f16_round] +
    /// dsv4_kv_store + paged_kv_store_bf16. All positions are read from the
    /// device `pos` array, so the launch is CUDA-graph replay-safe. kvq must
    /// be 0 or 1; swa may be None on the native (non-FMHA) lane.
    #[allow(clippy::too_many_arguments)] // kernel launch mirrors the CUDA signature
    pub fn dsv4_fused_qnorm_rope_kv(
        q: &mut DeviceBuf,
        k: &DeviceBuf,
        v: &mut DeviceBuf,
        w: &DeviceBuf,
        ring: &mut DeviceBuf,
        swa: Option<&mut DeviceBuf>,
        pos: &DeviceBuf,
        cos_sin: &DeviceBuf,
        n_tok: u32,
        n_head: u32,
        eps: f32,
        kvq: u32,
        ring_row_bytes: u32,
        n_swa: u32,
        swa_window: u32,
    ) -> Result {
        check(
            unsafe {
                ig_dsv4_fused_qnorm_rope_kv(
                    q.ptr_mut(),
                    k.ptr(),
                    v.ptr_mut(),
                    w.ptr(),
                    ring.ptr_mut(),
                    swa.map_or(std::ptr::null_mut(), |b| b.ptr_mut()),
                    pos.ptr(),
                    cos_sin.ptr(),
                    n_tok,
                    n_head,
                    eps,
                    kvq,
                    ring_row_bytes,
                    n_swa,
                    swa_window,
                )
            },
            "dsv4_fused_qnorm_rope_kv",
        )
    }

    /// Stage-2 P2b: in-process on-device drift-gate selftest — the fused
    /// kernel vs the legacy launch chain on the same synthetic rows, band
    /// compare (q <= 1e-3 abs; KV/ring/mirror <= 0.25 = two e4m3 steps; the
    /// printed maxima feed band calibration). The IG_NORM_FUSE=1 lane runs
    /// it once at load, before any capture. The end-to-end gate is the
    /// logit drift band (<= 2.4736, G5 precedent) on the verification lease.
    pub fn norm_fuse_selftest() -> bool {
        unsafe { ig_norm_fuse_selftest() != 0 }
    }

    /// Stage-2 S2a (IG_BATCH_FUSE_KVSTORE=1, default off): the decode-batch
    /// SWA-pool store as ONE launch — row r writes bf16 of the block's row r
    /// into pool row `seq[r] * n_swa + pos[pos_idx0 + r] % n_swa`, the same
    /// bytes the per-run single-row launches wrote. `src_off` is a BYTE
    /// offset, `pos_idx0` an element index into `pos`.
    pub fn paged_kv_store_bf16_rows(dst: &mut DeviceBuf, src: &DeviceBuf, src_off: usize, head_dim: u32, seq: &DeviceBuf, pos: &DeviceBuf, pos_idx0: u32, n_swa: u32, n_rows: u32) -> Result {
        check(unsafe { ig_paged_kv_store_bf16_rows(dst.ptr_mut(), src.ptr(), src_off as u64, head_dim, seq.ptr(), pos.ptr(), pos_idx0, n_swa, n_rows) }, "paged_kv_store_bf16_rows")
    }


    /// S-1 4a (default off, `IG_PREFILL_PAGEROW_DEV`): complete the per-token
    /// page row the [`Self::route_p1_write`] launch above produced — SWA ring
    /// half, the -1 not-yet-visible SWA slots and the -1 dense tail padding
    /// from the lens that launch just published. Same stream, so the lens read
    /// is ordered; the engine only issues it on the gated lane and only after
    /// the dense writer. Byte equivalence to the host `fill_page_row` is the
    /// CPU model test in paged_kv.rs plus the engine's on-device first-row A/B.
    #[allow(clippy::too_many_arguments)]
    pub fn pagerow_dev_swa(row: &mut DeviceBuf, row_off: usize, lens: &DeviceBuf, seq: u32, pos: u32, ring_cap: u32, swa: u32, topk: u32) -> Result {
        let row_ptr = unsafe { (row.ptr_mut() as *mut u8).add(row_off) as *mut i32 };
        check(
            unsafe { ig_pagerow_dev_swa(row_ptr, lens.ptr() as *const i32, seq as i32, pos as i32, ring_cap as i32, swa as i32, topk as i32) },
            "pagerow_dev_swa",
        )
    }

    /// Round five (default off, `IG_PREFILL_PAGEROW_DEV`, batch lane): write the
    /// whole page table `[b][topk]` and the `[b]` lens of one attention call in
    /// ONE launch, from the device block-table prefix `blocks[0..blk_rows]` and
    /// the per-row `cnt`/`pos`. Replaces the host `vec![0i32; b*topk]` build,
    /// the per-row `fill_page_row_cap` walk and the table's H2D copy with one
    /// launch on the caller's stream; byte-identical by construction and proven
    /// by the engine's selftest against `build_page_row_cap`.
    #[allow(clippy::too_many_arguments)]
    pub fn pagerow_prefix_batch(
        rows: &mut DeviceBuf,
        lens: &mut DeviceBuf,
        blocks: &DeviceBuf,
        cnt: &DeviceBuf,
        pos: &DeviceBuf,
        b: u32,
        seq: u32,
        ring_cap: u32,
        swa: u32,
        topk: u32,
        blk_rows: u32,
    ) -> Result {
        check(
            unsafe {
                ig_pagerow_prefix_batch(
                    rows.ptr_mut() as *mut i32,
                    lens.ptr_mut() as *mut i32,
                    blocks.ptr() as *const i32,
                    cnt.ptr() as *const i32,
                    pos.ptr() as *const i32,
                    b as i32,
                    seq as i32,
                    ring_cap as i32,
                    swa as i32,
                    topk as i32,
                    blk_rows as i32,
                )
            },
            "pagerow_prefix_batch",
        )
    }

    pub fn paged_kv_store_bf16_block(dst: &mut DeviceBuf, dst_off: usize, src: &DeviceBuf, src_off: usize, n_rows: u32, head_dim: u32) -> Result {
        let dst_ptr = unsafe { (dst.ptr_mut() as *mut u8).add(dst_off) as *mut c_void };
        let src_ptr = unsafe { (src.ptr() as *const u8).add(src_off) as *const c_void };
        check(
            unsafe { ig_paged_kv_store_bf16_block(dst_ptr, src_ptr, n_rows, head_dim) },
            "paged_kv_store_bf16_block",
        )
    }

    /// N1-S11c-2: one attention launch for a whole run of t consecutive
    /// rows (same seq, positions pos0..pos0+t). Sources: the seq's ring in
    /// its PRE-store state (`raw`, n_ring rows), the run's rows quantized
    /// linearly by `dsv4_kv_store_block` (`blk`), and `n_comp` compressed
    /// rows gated per query row by `comp_cnt[t]` (cumulative emit counts).
    /// Window/causal masking is computed in-kernel; the visible row SET
    /// matches the per-token path exactly (online-softmax order differs,
    /// fp reassociation only).
    #[allow(clippy::too_many_arguments)] // kernel launch mirrors the CUDA signature
    pub fn dsv4_attention_block(out: &mut DeviceBuf, out_off: usize, q: &DeviceBuf, q_off: usize, raw: &DeviceBuf, n_ring: u32, n_swa: u32, pos0: u32, blk: &DeviceBuf, comp: Option<&DeviceBuf>, n_comp: u32, comp_cnt: &DeviceBuf, sinks: &DeviceBuf, n_head: u32, head_dim: u32, scale: f32, kvq: u32, turbo: u32, pi: Option<&DeviceBuf>, t: u32) -> Result {
        let out_ptr = unsafe { (out.ptr_mut() as *mut u8).add(out_off) as *mut c_void };
        let q_ptr = unsafe { (q.ptr() as *const u8).add(q_off) as *const c_void };
        check(
            unsafe {
                ig_dsv4_attention_block(out_ptr, q_ptr, raw.ptr(), n_ring, n_swa, pos0, blk.ptr(), comp.map_or(std::ptr::null(), |b| b.ptr()), n_comp, comp_cnt.ptr(), sinks.ptr(), n_head, head_dim, scale, kvq, turbo, pi.map_or(std::ptr::null(), |b| b.ptr()), t)
            },
            "dsv4_attention_block",
        )
    }

    /// N1-S12a decode batch-path per-run descriptor (mirror of CUDA `struct dsv4_dec_cstep`;
    /// built on the engine host, uploaded once per layer). Emit scheduling is predicted
    /// deterministically on the host: `(pos+1) % ratio == 0`.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Dsv4DecCstep {
        pub state_kv: *mut c_void,
        pub state_sc: *mut c_void,
        pub cache_row: *mut c_void,
        pub bf16_row: *mut c_void,
        pub pi: *const c_void,
        pub pos: u32,
        pub emit: u32,
        // N1-S12c multi-row (varlen prefill) suffix: run-level identity for
        // the S12-1 path (grid = n_runs, one step per run). The single-row
        // decode path zeroes these. Lockstep with CUDA `dsv4_dec_cstep`.
        pub run_idx: u32,
        pub cum_q_row: u32,
        pub row_len: u32,
        pub reserved: u32,
    }

    /// N1-S12a decode batch-path per-row descriptor (mirror of CUDA `struct dsv4_dec_attn`):
    /// carries the attention sources (ring/comp/Q/Pi) + the ring push target all at once.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Dsv4DecAttn {
        pub raw: *const c_void,
        pub comp: *const c_void,
        pub q: *const c_void,
        pub pi: *const c_void,
        pub ring: *mut c_void,
        pub n_ring: u32,
        pub pos: u32,
        pub n_comp: u32,
        pub comp_cnt: u32,
        pub slot: u32,
        // N1-S12c multi-row (varlen prefill) suffix. The single-row decode
        // path zeroes these; S12-1 fills them per query row. Lockstep with
        // CUDA `dsv4_dec_attn`.
        pub query_pos: u32,
        pub row_to_run: u32,
        pub cum_q_row: u32,
        pub row_len: u32,
        pub window: u32,
        pub causal: u32,
        pub block_row: *const c_void,
    }

    // Compile-time assertions that the layout matches the CUDA-side structs (descriptor blobs
    // are uploaded as raw bytes).
    // ABI width pins: keep in lockstep with the CUDA mirrors and with
    // dec_desc_row_bytes() in ig-engine.
    const _: () = {
        assert!(std::mem::size_of::<Dsv4DecCstep>() == 64);
        assert!(std::mem::align_of::<Dsv4DecCstep>() == 8);
        assert!(std::mem::size_of::<Dsv4DecAttn>() == 96);
        assert!(std::mem::align_of::<Dsv4DecAttn>() == 8);
        // Field offsets: a reorder must not silently shift the ABI either.
        assert!(std::mem::offset_of!(Dsv4DecCstep, run_idx) == 48);
        assert!(std::mem::offset_of!(Dsv4DecAttn, query_pos) == 60);
        assert!(std::mem::offset_of!(Dsv4DecAttn, block_row) == 88);
        assert!(std::mem::size_of::<Dsv4IdxLayerDesc>() == 48);
        assert!(std::mem::align_of::<Dsv4IdxLayerDesc>() == 8);
        assert!(std::mem::offset_of!(Dsv4IdxLayerDesc, kv_cur) == 24);
        assert!(std::mem::offset_of!(Dsv4IdxLayerDesc, pos0) == 40);
        assert!(std::mem::offset_of!(Dsv4IdxLayerDesc, t) == 44);
    };

    /// Round five (`IG_PREFILL_IDX_LAYER`, default off): the per-run descriptor
    /// of the per-layer indexer launch (CUDA `struct dsv4_idx_layer_desc`). It
    /// carries exactly the quantities that differ per run -- state rows, the
    /// run's FIRST emit row, the run's first input rows, `pos0`, `t` -- and
    /// nothing else; every cross-run argument stays a kernel scalar, so the
    /// blocks of one launch cannot disagree about them. The engine builds one
    /// of these per run of the layer and uploads the array once per layer.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Dsv4IdxLayerDesc {
        pub state_kv: *mut c_void,
        pub state_sc: *mut c_void,
        pub cache: *mut c_void,
        pub kv_cur: *const c_void,
        pub sc_cur: *const c_void,
        pub pos0: u32,
        pub t: u32,
    }

    /// N1-S12a: whole-block turbo qrot for a decode block (1 row per run x per-seq Pi
    /// rotation, `out = Pi·q`, same convention as `matmul_f32(qrot, pi, q)`), replacing
    /// per-run copy_d2d + matmul_f32 (t x 2 launches -> 1). `pi_arr` is a device-side pointer
    /// array [t] (the engine writes each seq's `st.pi` device address into a DeviceBuf).
    pub fn dsv4_qrot_block(out: &mut DeviceBuf, q: &DeviceBuf, pi_arr: &DeviceBuf, n_head: u32, head_dim: u32, t: u32) -> Result {
        check(
            unsafe { ig_dsv4_qrot_block(out.ptr_mut(), q.ptr(), pi_arr.ptr(), n_head, head_dim, t) },
            "dsv4_qrot_block",
        )
    }

    /// N1-S12a: whole-block kv quantization for a decode block (the per-row Pi variant of
    /// `dsv4_kv_store_block` -- a decode block mixes several seqs, each with its own
    /// rotation). `pi_arr` is the same as in qrot_block.
    pub fn dsv4_kv_store_decode(dst: &mut DeviceBuf, src: &DeviceBuf, n_tok: u32, head_dim: u32, kvq: u32, turbo: u32, pi_arr: &DeviceBuf) -> Result {
        check(
            unsafe { ig_dsv4_kv_store_decode(dst.ptr_mut(), src.ptr(), n_tok, head_dim, kvq, turbo, pi_arr.ptr()) },
            "dsv4_kv_store_decode",
        )
    }

    /// N1-S12a: whole-block comp/idx recurrent step for a decode block (grid = n_runs, 1 step
    /// per run); the math matches `dsv4_comp_step` single-step row by row; per-run
    /// state/cache rows/Pi go through descriptors (`desc_off` is the byte offset of the
    /// descriptor array inside `desc` -- the engine concatenates the attn/comp/idx descriptor
    /// groups into one blob uploaded once).
    #[allow(clippy::too_many_arguments)] // kernel launch mirrors the CUDA signature
    pub fn dsv4_comp_step_decode(desc: &DeviceBuf, desc_off: usize, kv: &DeviceBuf, sc: &DeviceBuf, ape: &DeviceBuf, norm: &DeviceBuf, width: u32, head_dim: u32, ratio: u32, t: u32, is_idx: bool, rms_eps: f32, r: &RopeCfg, kvq: u32, turbo: u32) -> Result {
        let desc_ptr = unsafe { (desc.ptr() as *const u8).add(desc_off) as *const c_void };
        check(
            unsafe { ig_dsv4_comp_step_decode(desc_ptr, kv.ptr(), sc.ptr(), ape.ptr(), norm.ptr(), width, head_dim, ratio, t, is_idx as u32, rms_eps, 64, r.n_ctx_orig, r.freq_base, r.freq_scale, r.ext_factor, r.attn_factor, kvq, turbo) },
            "dsv4_comp_step_decode",
        )
    }

    /// N1-S12a: whole-block attention for a decode block (grid (n_head, t)); per-row
    /// ring/comp/Q/Pi go through descriptors, and this token's row is read from the `blk`
    /// linear staging (B0 whole-block quantization). The visible row set matches per-token
    /// `dsv4_attention_at` (online softmax is permutation-invariant).
    #[allow(clippy::too_many_arguments)] // kernel launch mirrors the CUDA signature
    pub fn dsv4_attention_decode(out: &mut DeviceBuf, desc: &DeviceBuf, blk: &DeviceBuf, n_swa: u32, sinks: &DeviceBuf, n_head: u32, head_dim: u32, scale: f32, kvq: u32, turbo: u32, t: u32) -> Result {
        check(
            unsafe { ig_dsv4_attention_decode(out.ptr_mut(), desc.ptr(), blk.ptr(), n_swa, sinks.ptr(), n_head, head_dim, scale, kvq, turbo, t) },
            "dsv4_attention_decode",
        )
    }

    /// N1-S12a: whole-block ring push for a decode block (each quantized row is moved from
    /// `blk` into its own ring's slot; a byte copy = the batched form of the S11c-2 B3
    /// per-run d2d).
    pub fn dsv4_push_ring_block(desc: &DeviceBuf, blk: &DeviceBuf, head_dim: u32, kvq: u32, t: u32) -> Result {
        check(
            unsafe { ig_dsv4_push_ring_block(desc.ptr(), blk.ptr(), head_dim, kvq, t) },
            "dsv4_push_ring_block",
        )
    }

    pub fn dsv4_selftest() -> bool {
        unsafe { ig_dsv4_selftest() != 0 }
    }

    /// Reset the shared selftest RNG stream (see gqa_test_rng_state). The
    /// test harness calls this before each selftest wrapper.
    pub fn selftest_reseed() {
        unsafe { ig_selftest_reseed() }
    }

    /// K2-5a F2: dual-pool paged KV write bridge round-trip (block version + single-row
    /// scatter version, bf16 RNE bit-exact comparison + no-stray check). Unit tests of the
    /// pool management surface are on the engine side in paged_kv.rs (pure logic).
    pub fn paged_kv_selftest() -> bool {
        unsafe { ig_paged_kv_selftest() != 0 }
    }

    /// Laguna per-head output gate: x [n_tok][n_head][head_dim] scaled by
    /// softplus(gate[n_tok][n_head]), one scalar per head row.
    pub fn laguna_head_gate(x: &mut DeviceBuf, gate: &DeviceBuf, n_tok: u32, n_head: u32, head_dim: u32) -> Result {
        check(
            unsafe { ig_laguna_head_gate(x.ptr_mut(), gate.ptr(), n_tok, n_head, head_dim) },
            "laguna_head_gate",
        )
    }

    /// NEOX yarn rope over a partial rotation width (lanes >= rot_dim
    /// pass through). rot_dim == head_dim reproduces the full rotation.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_yarn_partial(x: &mut DeviceBuf, n_tok: u32, n_head: u32, head_dim: u32, rot_dim: u32, pos0: u32, r: &RopeCfg) -> Result {
        check(
            unsafe {
                ig_rope_yarn_partial(x.ptr_mut(), n_tok, n_head, head_dim, rot_dim, pos0,
                    r.freq_base, r.freq_scale, r.ext_factor, r.attn_factor,
                    r.beta_fast, r.beta_slow, r.n_ctx_orig)
            },
            "rope_yarn_partial",
        )
    }

    /// Scatter t rows into ring[(pos+i)%cap] at column offset ring_off.
    #[allow(clippy::too_many_arguments)]
    pub fn ring_scatter(ring: &mut DeviceBuf, src: &DeviceBuf, pos: u32, cap: u32, n_rows: u32, row_elems: u32, ring_stride: u32, ring_off: u32) -> Result {
        check(unsafe { ig_ring_scatter(ring.ptr_mut(), src.ptr(), pos, cap, n_rows, row_elems, ring_stride, ring_off) }, "ring_scatter")
    }

    /// Gather n rows from ring[(start+i)%cap] into a contiguous dst.
    pub fn ring_gather(dst: &mut DeviceBuf, ring: &DeviceBuf, start: u32, cap: u32, n_rows: u32, row_elems: u32) -> Result {
        check(unsafe { ig_ring_gather(dst.ptr_mut(), ring.ptr(), start, cap, n_rows, row_elems) }, "ring_gather")
    }

    /// matmul_f32 with a byte offset into the weight (the concatenated
    /// alpha/beta tensor's halves at n_tok > 1).
    pub fn matmul_f32_off(out: &mut DeviceBuf, w: &DeviceBuf, w_off: usize, x: &DeviceBuf, in_dim: u32, out_dim: u32, n_tok: u32) -> Result {
        check(
            unsafe {
                ig_matmul_f32(
                    out.ptr_mut(),
                    (w.ptr() as *const u8).add(w_off) as *const c_void,
                    x.ptr(), in_dim, out_dim, n_tok,
                )
            },
            "matmul_f32",
        )
    }

    pub fn mla_kv_lora_rms_norm(out: &mut DeviceBuf, kv_raw: &DeviceBuf, w: &DeviceBuf, n_tok: u32, kv_raw_dim: u32, kv_lora_dim: u32, eps: f32) -> Result {
        check(
            unsafe {
                ig_mla_kv_lora_rms_norm(out.ptr_mut(), kv_raw.ptr(), w.ptr(), n_tok, kv_raw_dim, kv_lora_dim, eps)
            },
            "mla_kv_lora_rms_norm",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mla_store_compact_kv(kv_lora_cache: &mut DeviceBuf, k_rope_cache: &mut DeviceBuf, kv_norm: &DeviceBuf, kv_raw: &DeviceBuf, pos0: u32, n_tok: u32, cache_cap: u32, kv_raw_dim: u32, kv_lora_dim: u32, qk_rope: u32, kvq: u32) -> Result {
        check(
            unsafe {
                ig_mla_store_compact_kv(kv_lora_cache.ptr_mut(), k_rope_cache.ptr_mut(), kv_norm.ptr(), kv_raw.ptr(), pos0, n_tok, cache_cap, kv_raw_dim, kv_lora_dim, qk_rope, kvq)
            },
            "mla_store_compact_kv",
        )
    }

    /// N1 (default off, `IG_KV_MLA584`): write 584 B `fp8_ds_mla` rows.
    ///
    /// `kv_row` is `[n_tok][row_dim]` f32 with the 448 NoPE dims first and the
    /// 64 RoPE dims after them; `dst` holds `cache_cap` rows of `row_stride`
    /// bytes.  The byte contract is frozen by `crate::mla584` (CPU host twin
    /// `mla584::enc_row` + the frozen golden vectors), and the device source
    /// text is the one the host byte-vector gate compiles and runs.  The gate
    /// lives in `crate::mla584::enabled()`; with it off no caller reaches this
    /// symbol, so the legacy store path is untouched.
    #[allow(clippy::too_many_arguments)]
    pub fn mla_store_compact_kv_584(dst: &mut DeviceBuf, kv_row: &DeviceBuf, pos0: u32, n_tok: u32, cache_cap: u32, row_dim: u32, nope_dim: u32, rope_dim: u32, row_stride: u64) -> Result {
        check(
            unsafe {
                ig_mla_store_compact_kv_584(dst.ptr_mut(), kv_row.ptr(), pos0, n_tok, cache_cap, row_dim, nope_dim, rope_dim, row_stride)
            },
            "mla_store_compact_kv_584",
        )
    }

    pub fn mla_fill_selected_range(selected: &mut DeviceBuf, n_tok: u32, pos0: u32, n_selected: u32, pad_row: u32) -> Result {
        check(
            unsafe { ig_mla_fill_selected_range(selected.ptr_mut(), n_tok, pos0, n_selected, pad_row) },
            "mla_fill_selected_range",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mla_qk_lowrank(qk_low: &mut DeviceBuf, q: &DeviceBuf, k_b: &DeviceBuf, n_tok: u32, n_head: u32, kv_lora_dim: u32, qk_nope: u32, qk_dim: u32) -> Result {
        check(
            unsafe {
                ig_mla_qk_lowrank(qk_low.ptr_mut(), q.ptr(), k_b.ptr(), n_tok, n_head, kv_lora_dim, qk_nope, qk_dim)
            },
            "mla_qk_lowrank",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mla_attention(heads: &mut DeviceBuf, q: &DeviceBuf, qk_low: &DeviceBuf, kv_lora_cache: &DeviceBuf, k_rope_cache: &DeviceBuf, v_b: &DeviceBuf, selected: &DeviceBuf, n_tok: u32, n_selected: u32, cache_cap: u32, n_head: u32, kv_lora_dim: u32, qk_nope: u32, qk_rope: u32, value_dim: u32, r: &RopeCfg, kvq: u32) -> Result {
        check(
            unsafe {
                ig_mla_attention(heads.ptr_mut(), q.ptr(), qk_low.ptr(), kv_lora_cache.ptr(), k_rope_cache.ptr(), v_b.ptr(), selected.ptr(), n_tok, n_selected, cache_cap, n_head, kv_lora_dim, qk_nope, qk_rope, value_dim, r.n_ctx_orig, r.freq_base, r.freq_scale, r.ext_factor, r.attn_factor, r.beta_fast, r.beta_slow, r.kq_mult, kvq)
            },
            "mla_attention",
        )
    }

    /// ABI shim entry point for hosts whose libstdc++ predates GCC 11
    /// (cuda/fmha_abi_shim.cpp). Present only when build.rs selected the shim;
    /// tests/fmha_abi_shim.rs pins its round-trip behaviour.
    #[cfg(fmha_abi_shim)]
    extern "C" {
        fn ig_fmha_shim_to_chars_f32(value: f32, buf: *mut c_char, cap: i32) -> i32;
    }

    /// Safe wrapper over `ig_fmha_shim_to_chars_f32`: number of bytes written,
    /// or -1 when `buf` is too small.
    #[cfg(fmha_abi_shim)]
    pub fn fmha_abi_shim_to_chars_f32(value: f32, buf: &mut [c_char]) -> i32 {
        unsafe { ig_fmha_shim_to_chars_f32(value, buf.as_mut_ptr(), buf.len() as i32) }
    }
}

#[cfg(target_os = "linux")]
pub use real::*;

#[cfg(test)]
#[cfg(target_os = "linux")]
// In no-CUDA builds the whole module is excluded at compile time (same rule as
// tests/selftests.rs; see build.rs): `#[ignore]` only skips running, linking still needs
// cudart/ig_ symbols -- a declarations-only sandbox link of the lib test gives undefined
// symbols. Every test in the module needs a real device.
#[cfg(not(ig_no_cuda))]
mod tests {
    /// GPU-required; run explicitly: cargo test -p kernels -- --ignored
    #[test]
    #[ignore = "requires a CUDA device"]
    fn gqa_kernels_match_cpu_reference() {
        assert!(super::gqa_selftest());
    }

    /// Effective bandwidth of matmul_kq per quant on a dense-27B FFN
    /// shape - a probe, not a correctness test (weights are pseudorandom
    /// bytes; every wdot path is branchless so timing is data-blind).
    /// TpLink moves a whole buffer between two devices, not just its head.
    /// A partial transfer here is what made tensor parallel emit wrong
    /// tokens: byte 0 arrived, the middle did not.
    #[test]
    fn tplink_transfers_whole_buffer() {
        use super::*;
        if device_count() < 2 {
            eprintln!("tplink test: needs 2 devices, skipping");
            return;
        }
        let n = 5120usize; // one legacy 5120-elem row
        let src_host: Vec<f32> = (0..n).map(|i| (i as f32) * 0.001 - 2.0).collect();
        let primary = get_device();
        let other = (0..device_count()).find(|&d| d != primary).unwrap();

        set_device(primary).unwrap();
        let mut a = DeviceBuf::alloc(n * 4).unwrap();
        a.write(0, as_bytes(&src_host)).unwrap();
        let link = TpLink::new(n * 4, other).unwrap();

        set_device(other).unwrap();
        let mut b = DeviceBuf::alloc(n * 4).unwrap();
        let zero = vec![0u8; n * 4];
        b.write(0, &zero).unwrap();

        set_device(primary).unwrap();
        link.send(&a, n * 4).unwrap();
        set_device(other).unwrap();
        link.recv(&mut b, n * 4).unwrap();
        sync().unwrap();
        let got = b.read_f32(n).unwrap();
        set_device(primary).unwrap();

        let bad: Vec<usize> = (0..n).filter(|&i| got[i] != src_host[i]).collect();
        if !bad.is_empty() {
            eprintln!(
                "tplink: {} of {n} elements wrong; first {:?}, at {} got {} want {}",
                bad.len(), &bad[..bad.len().min(8)], bad[0], got[bad[0]], src_host[bad[0]]
            );
        }
        assert!(bad.is_empty(), "TpLink delivered a partial buffer");
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn kq_gemm_matches_reference() {
        use super::*;
        let out_dim = 100u32; // not a multiple of 32: exercises the row tail
        let in_dim = 512u32;
        let n_tok = 70u32; // >= 32 takes the gemm; 70 exercises the token tail
        let blocks = (in_dim / 256) as usize;
        for &(quant, bpb, d_off, name) in
            &[(QUANT_Q4_K, 144usize, 0usize, "q4_K"), (QUANT_Q6_K, 210, 208, "q6_K"),
              (QUANT_NVFP4, 144, 0, "nvfp4")]
        {
        let rb = blocks * bpb;
        let wbytes = out_dim as usize * rb;
        let mut host: Vec<u8> = (0..wbytes).map(|i| (i.wrapping_mul(2654435761) >> 7) as u8).collect();
        // pin every block's f16 scale fields to finite values
        for b in 0..out_dim as usize * blocks {
            if quant == QUANT_NVFP4 {
                // 4 sub-blocks of 36B; bytes 0..4 of each are UE4M3
                // scales, and 0 / 0x7F both mean "zero block" - pin a
                // finite one or the test compares zeros to zeros.
                for sb in 0..4 {
                    for k in 0..4 {
                        host[b * bpb + sb * 36 + k] = 0x40;
                    }
                }
            } else {
                host[b * bpb + d_off..b * bpb + d_off + 2].copy_from_slice(&0x3400u16.to_le_bytes()); // d = 0.25
                if quant == QUANT_Q4_K {
                    host[b * bpb + 2..b * bpb + 4].copy_from_slice(&0x3000u16.to_le_bytes()); // dmin = 0.125
                }
            }
        }
        let mut w = DeviceBuf::alloc(wbytes).unwrap();
        w.write(0, &host).unwrap();
        let x: Vec<f32> = (0..(in_dim * n_tok) as usize).map(|i| ((i * 37) % 97) as f32 * 0.01 - 0.5).collect();
        let mut xf = DeviceBuf::alloc(x.len() * 4).unwrap();
        xf.write(0, as_bytes(&x)).unwrap();
        let mut xq = DeviceBuf::alloc(n_tok as usize * blocks * Q8_K_BLOCK_BYTES).unwrap();
        quantize_q8_k(&mut xq, &xf, in_dim, n_tok).unwrap();
        let mut out = DeviceBuf::alloc((n_tok * out_dim) as usize * 4).unwrap();
        // reference: the proven grouped-16 path, same inputs
        std::env::set_var("IG_NO_GEMM", "1");
        matmul_kq(&mut out, &w, &xq, in_dim, out_dim, n_tok, rb as u64, quant).unwrap();
        sync().unwrap();
        let want = out.read_f32((n_tok * out_dim) as usize).unwrap();
        std::env::remove_var("IG_NO_GEMM");
        // both gemm flavors against the grouped reference: default (mma
        // on cc>=8) and the dp4a fallback
        let mut worst = 0f32;
        for force_dp4a in [false, true] {
            if force_dp4a { std::env::set_var("IG_NO_MMA", "1"); }
            matmul_kq(&mut out, &w, &xq, in_dim, out_dim, n_tok, rb as u64, quant).unwrap();
            sync().unwrap();
            if force_dp4a { std::env::remove_var("IG_NO_MMA"); }
            let got = out.read_f32((n_tok * out_dim) as usize).unwrap();
            for i in 0..got.len() {
                let d = (got[i] - want[i]).abs() / want[i].abs().max(1.0);
                if d > worst { worst = d; }
            }
        }
        eprintln!("kq gemm {name} vs reference: worst rel diff {worst:.2e}");
        // q6_K reads noisier than q4_K: signed scales cancel, so the
        // accumulation-order difference between the two paths surfaces
        // as ~3e-4 worst. Layout bugs measure in percent, not 1e-4;
        // greedy-ids equality at the engine level is the hard gate.
        assert!(worst < 2e-3, "{name} gemm diverges from the grouped path: {worst}");
        }
    }

    /// The FP4 GEMM is checked against a CPU decode of the very same
    /// bytes the hardware reads, so a wrong fragment layout or a
    /// misrouted scale lane shows up as a gross mismatch rather than
    /// hiding under a tolerance. Skips on non-Blackwell devices.
    #[test]
    fn nvfp4_a4_gemm_matches_reference() {
        use super::*;
        if cc_major() < 12 {
            eprintln!("nvfp4 a4: needs sm_120a, device is cc {}", cc_major());
            return;
        }
        fn e2m1(c: u8) -> f32 {
            const M: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
            let v = M[(c & 7) as usize];
            if c & 8 != 0 { -v } else { v }
        }
        fn ue4m3(x: u8) -> f32 {
            if x == 0 || x == 0x7F { return 0.0; }
            let e = ((x >> 3) & 0xF) as i32;
            let m = (x & 7) as f32;
            if e == 0 { m * 2f32.powi(-9) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) }
        }
        // 36B block: 4 scale bytes then 32 nibble bytes, low nibbles
        // values 0..7 of a 16-value sub-block and high nibbles 8..15
        fn decode(bytes: &[u8], n: usize) -> Vec<f32> {
            let mut out = vec![0f32; n];
            for sb in 0..n / 256 {
                for b in 0..4 {
                    let base = sb * 144 + b * 36;
                    for s in 0..4 {
                        let sc = ue4m3(bytes[base + s]);
                        for i in 0..8 {
                            let by = bytes[base + 4 + s * 8 + i];
                            out[sb * 256 + b * 64 + s * 16 + i] = e2m1(by & 0xF) * sc;
                            out[sb * 256 + b * 64 + s * 16 + i + 8] = e2m1(by >> 4) * sc;
                        }
                    }
                }
            }
            out
        }

        let in_dim = 512u32;
        let out_dim = 96u32;
        let n_tok = 70u32; // deliberately not a multiple of 64: tail path
        let blocks = (in_dim / 256) as usize;
        let rb = blocks * NVFP4_SB_BYTES;

        let mut host: Vec<u8> = (0..out_dim as usize * rb)
            .map(|i| (i.wrapping_mul(2654435761) >> 7) as u8)
            .collect();
        // pin every scale byte finite and nonzero: 0 is a zero block and
        // 0x7F is NaN in hardware even though ggml reads it as zero
        for b in 0..out_dim as usize * blocks * 4 {
            for s in 0..4 {
                host[b * 36 + s] = 0x30 + ((b + s) % 12) as u8;
            }
        }
        let mut w = DeviceBuf::alloc(host.len()).unwrap();
        w.write(0, &host).unwrap();

        let x: Vec<f32> = (0..(in_dim * n_tok) as usize)
            .map(|i| ((i * 37) % 97) as f32 * 0.01 - 0.5)
            .collect();
        let mut xf = DeviceBuf::alloc(x.len() * 4).unwrap();
        xf.write(0, as_bytes(&x)).unwrap();
        let abytes = nvfp4_act_bytes(in_dim, n_tok);
        let mut xq = DeviceBuf::alloc(abytes).unwrap();
        quantize_nvfp4(&mut xq, &xf, in_dim, n_tok).unwrap();
        sync().unwrap();
        let mut aq = vec![0u8; abytes];
        xq.read(0, &mut aq).unwrap();
        // activations land octet-major; rebuild the plain per-token
        // layout so one decoder serves both operands
        let mut aplain = vec![0u8; n_tok as usize * rb];
        for t in 0..n_tok as usize {
            let (o, r) = (t / 8, t % 8);
            for sb in 0..blocks {
                for kb in 0..4 {
                    let src = (o * blocks + sb) * 1152 + kb * 288;
                    let dst = t * rb + sb * 144 + kb * 36;
                    aplain[dst..dst + 4]
                        .copy_from_slice(&aq[src + 256 + r * 4..src + 260 + r * 4]);
                    aplain[dst + 4..dst + 36]
                        .copy_from_slice(&aq[src + r * 32..src + r * 32 + 32]);
                }
            }
        }
        let aq = aplain;

        // the quantizer stands on its own: e2m1 with a scale of absmax/6
        // cannot err by more than about absmax/6 anywhere
        let adec = decode(&aq, (in_dim * n_tok) as usize);
        for t in 0..n_tok as usize {
            for sub in 0..(in_dim / 16) as usize {
                let o = t * in_dim as usize + sub * 16;
                let amax = (0..16).fold(0f32, |m, i| m.max(x[o + i].abs()));
                for i in 0..16 {
                    let e = (adec[o + i] - x[o + i]).abs();
                    assert!(e <= 0.25 * amax + 1e-6,
                        "nvfp4 quantize err {e} at t{t} sub{sub} i{i} (amax {amax})");
                }
            }
        }

        let wdec = decode(&host, out_dim as usize * in_dim as usize);
        let mut want = vec![0f32; (n_tok * out_dim) as usize];
        for t in 0..n_tok as usize {
            for r in 0..out_dim as usize {
                let mut acc = 0f64;
                for k in 0..in_dim as usize {
                    acc += (wdec[r * in_dim as usize + k] * adec[t * in_dim as usize + k]) as f64;
                }
                want[t * out_dim as usize + r] = acc as f32;
            }
        }

        let mut out = DeviceBuf::alloc((n_tok * out_dim) as usize * 4).unwrap();
        matmul_nvfp4_a4(&mut out, &w, &xq, in_dim, out_dim, n_tok, rb as u64).unwrap();
        sync().unwrap();
        let got = out.read_f32((n_tok * out_dim) as usize).unwrap();

        let mut worst = 0f32;
        for i in 0..got.len() {
            let d = (got[i] - want[i]).abs() / want[i].abs().max(1.0);
            if d > worst { worst = d; }
        }
        eprintln!("nvfp4 a4 gemm vs cpu decode: worst rel diff {worst:.2e}");
        // both sides sum the identical decoded values, so only f32
        // accumulation order differs; a layout bug measures in percent
        assert!(worst < 1e-4, "nvfp4 a4 gemm diverges from the decode: {worst}");
    }

    /// Where does the W4A4 error actually come from? Compares three
    /// activation routes against an f32 reference over identical NVFP4
    /// weights, so the fp4-activation cost is separated from the
    /// double-quantization cost of going through q8_K.
    ///
    /// cargo test --release -p kernels nvfp4_activation_error -- --ignored --nocapture
    #[test]
    #[ignore = "diagnostic, requires a Blackwell CUDA device"]
    fn nvfp4_activation_error() {
        use super::*;
        if cc_major() < 12 {
            eprintln!("needs sm_120a, device is cc {}", cc_major());
            return;
        }
        fn e2m1(c: u8) -> f32 {
            const M: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
            let v = M[(c & 7) as usize];
            if c & 8 != 0 { -v } else { v }
        }
        fn ue4m3(x: u8) -> f32 {
            if x == 0 || x == 0x7F { return 0.0; }
            let e = ((x >> 3) & 0xF) as i32;
            let m = (x & 7) as f32;
            if e == 0 { m * 2f32.powi(-9) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) }
        }
        fn decode(bytes: &[u8], n: usize) -> Vec<f32> {
            let mut out = vec![0f32; n];
            for sb in 0..n / 256 {
                for b in 0..4 {
                    let base = sb * 144 + b * 36;
                    for sq in 0..4 {
                        let sc = ue4m3(bytes[base + sq]);
                        for i in 0..8 {
                            let by = bytes[base + 4 + sq * 8 + i];
                            out[sb * 256 + b * 64 + sq * 16 + i] = e2m1(by & 0xF) * sc;
                            out[sb * 256 + b * 64 + sq * 16 + i + 8] = e2m1(by >> 4) * sc;
                        }
                    }
                }
            }
            out
        }

        let in_dim = 2048u32;
        let out_dim = 256u32;
        let n_tok = 64u32;
        let blocks = (in_dim / 256) as usize;
        let rb = blocks * NVFP4_SB_BYTES;

        let mut host: Vec<u8> = (0..out_dim as usize * rb)
            .map(|i| (i.wrapping_mul(2654435761) >> 7) as u8)
            .collect();
        for b in 0..out_dim as usize * blocks * 4 {
            for sq in 0..4 { host[b * 36 + sq] = 0x30 + ((b + sq) % 12) as u8; }
        }
        let mut w = DeviceBuf::alloc(host.len()).unwrap();
        w.write(0, &host).unwrap();
        let wdec = decode(&host, out_dim as usize * in_dim as usize);

        // gaussian-ish activations: a flat ramp hides how badly fp4 handles
        // the heavy tail that real hidden states have
        let x: Vec<f32> = (0..(in_dim * n_tok) as usize)
            .map(|i| {
                let a = ((i * 2654435761usize) % 10007) as f32 / 10007.0 - 0.5;
                let b = ((i * 40503usize) % 9973) as f32 / 9973.0 - 0.5;
                (a + b) * 2.0
            })
            .collect();
        let mut xf = DeviceBuf::alloc(x.len() * 4).unwrap();
        xf.write(0, as_bytes(&x)).unwrap();

        let mut want = vec![0f32; (n_tok * out_dim) as usize];
        for t in 0..n_tok as usize {
            for r in 0..out_dim as usize {
                let mut acc = 0f64;
                for k in 0..in_dim as usize {
                    acc += (wdec[r * in_dim as usize + k] * x[t * in_dim as usize + k]) as f64;
                }
                want[t * out_dim as usize + r] = acc as f32;
            }
        }
        let rms_ref = (want.iter().map(|v| (v * v) as f64).sum::<f64>() / want.len() as f64).sqrt();

        let rel = |got: &[f32]| -> f64 {
            let e = got.iter().zip(&want).map(|(g, w)| ((g - w) as f64).powi(2)).sum::<f64>();
            (e / got.len() as f64).sqrt() / rms_ref
        };

        let mut out = DeviceBuf::alloc((n_tok * out_dim) as usize * 4).unwrap();
        let abytes = nvfp4_act_bytes(in_dim, n_tok);

        // A: f32 -> NVFP4 directly
        let mut a4 = DeviceBuf::alloc(abytes).unwrap();
        quantize_nvfp4(&mut a4, &xf, in_dim, n_tok).unwrap();
        matmul_nvfp4_a4(&mut out, &w, &a4, in_dim, out_dim, n_tok, rb as u64).unwrap();
        sync().unwrap();
        let ea = rel(&out.read_f32((n_tok * out_dim) as usize).unwrap());

        // B: f32 -> q8_K -> NVFP4, what matmul_kq does under IG_FP4
        let mut x8 = DeviceBuf::alloc(n_tok as usize * blocks * Q8_K_BLOCK_BYTES).unwrap();
        quantize_q8_k(&mut x8, &xf, in_dim, n_tok).unwrap();
        let mut b4 = DeviceBuf::alloc(abytes).unwrap();
        nvfp4_from_q8k(&mut b4, &x8, in_dim, n_tok).unwrap();
        matmul_nvfp4_a4(&mut out, &w, &b4, in_dim, out_dim, n_tok, rb as u64).unwrap();
        sync().unwrap();
        let eb = rel(&out.read_f32((n_tok * out_dim) as usize).unwrap());

        // C: q8_K activations through the int8 mma, the shipping path
        matmul_kq(&mut out, &w, &x8, in_dim, out_dim, n_tok, rb as u64, QUANT_NVFP4).unwrap();
        sync().unwrap();
        let ec = rel(&out.read_f32((n_tok * out_dim) as usize).unwrap());

        eprintln!("activation error vs f32 reference (relative RMS):");
        eprintln!("  A  f32 -> nvfp4        {ea:.4}");
        eprintln!("  B  f32 -> q8_K -> nvfp4 {eb:.4}");
        eprintln!("  C  q8_K, int8 mma      {ec:.4}   <- shipping path");
        eprintln!("  fp4 activation cost over int8: {:.1}x", ea / ec);
        eprintln!("  double-quantization cost:      {:.2}x", eb / ea);
    }

    /// TP shard contract: matmul_kq over a matw_col_half-style shard
    /// (first half of every row's bytes, row_bytes halved, in_dim halved)
    /// must equal matmul_kq over the full row with the upper half of the
    /// activations zeroed. n_tok 1 / 8 / 64 cover the dot, token-tile
    /// and GEMM dispatch paths. If this fails, the sliced-row_bytes
    /// kernel path is the TP bug; if it passes, the fault is in how the
    /// engine builds the shard at load.
    ///
    /// cargo test --release -p kernels nvfp4_col_shard -- --ignored --nocapture
    #[test]
    #[ignore = "requires a CUDA device"]
    fn nvfp4_col_shard_matches_full() {
        use super::*;
        let in_dim = 6144u32; // ssm_out's real value_dim
        let half = in_dim / 2;
        let out_dim = 64u32;
        let blocks = (in_dim / 256) as usize; // 24 superblocks per row
        let rb = blocks * NVFP4_SB_BYTES; // 3456
        let hb = rb / 2; // 1728, superblock-aligned

        let mut host: Vec<u8> = (0..out_dim as usize * rb)
            .map(|i| (i.wrapping_mul(2654435761) >> 7) as u8)
            .collect();
        for b in 0..out_dim as usize * blocks * 4 {
            for sq in 0..4 {
                host[b * 36 + sq] = 0x30 + ((b + sq) % 12) as u8;
            }
        }
        let mut w_full = DeviceBuf::alloc(host.len()).unwrap();
        w_full.write(0, &host).unwrap();
        // matw_col_half, verbatim: first hb bytes of every row, contiguous
        let mut sl = Vec::with_capacity(out_dim as usize * hb);
        for r in 0..out_dim as usize {
            sl.extend_from_slice(&host[r * rb..r * rb + hb]);
        }
        let mut w_half = DeviceBuf::alloc(sl.len()).unwrap();
        w_half.write(0, &sl).unwrap();

        for &n_tok in &[1u32, 8, 64] {
            let x: Vec<f32> = (0..(in_dim * n_tok) as usize)
                .map(|i| {
                    if (i as u32 % in_dim) >= half {
                        0.0
                    } else {
                        ((i * 2654435761usize) % 10007) as f32 / 10007.0 - 0.5
                    }
                })
                .collect();
            let xh: Vec<f32> = (0..n_tok as usize)
                .flat_map(|t| {
                    let b = t * in_dim as usize;
                    x[b..b + half as usize].to_vec()
                })
                .collect();

            let mut xf = DeviceBuf::alloc(x.len() * 4).unwrap();
            xf.write(0, as_bytes(&x)).unwrap();
            let mut xq = DeviceBuf::alloc(n_tok as usize * blocks * Q8_K_BLOCK_BYTES).unwrap();
            quantize_q8_k(&mut xq, &xf, in_dim, n_tok).unwrap();

            let mut xfh = DeviceBuf::alloc(xh.len() * 4).unwrap();
            xfh.write(0, as_bytes(&xh)).unwrap();
            let mut xqh = DeviceBuf::alloc(n_tok as usize * (blocks / 2) * Q8_K_BLOCK_BYTES).unwrap();
            quantize_q8_k(&mut xqh, &xfh, half, n_tok).unwrap();

            let n_out = (n_tok * out_dim) as usize;
            let mut out_f = DeviceBuf::alloc(n_out * 4).unwrap();
            matmul_kq(&mut out_f, &w_full, &xq, in_dim, out_dim, n_tok, rb as u64, QUANT_NVFP4).unwrap();
            let mut out_h = DeviceBuf::alloc(n_out * 4).unwrap();
            matmul_kq(&mut out_h, &w_half, &xqh, half, out_dim, n_tok, hb as u64, QUANT_NVFP4).unwrap();
            sync().unwrap();

            let a = out_f.read_f32(n_out).unwrap();
            let b = out_h.read_f32(n_out).unwrap();
            let mut worst = 0f32;
            let mut wi = 0usize;
            for i in 0..n_out {
                let d = (a[i] - b[i]).abs();
                if d > worst {
                    worst = d;
                    wi = i;
                }
            }
            eprintln!(
                "n_tok {n_tok:>2}: max |full - shard| = {worst:.3e} at [{wi}] (full {} shard {})",
                a[wi], b[wi]
            );
            assert!(worst < 1e-4, "n_tok {n_tok}: shard diverges from full at [{wi}]");
        }
    }

    /// cargo test --release -p kernels nvfp4_a4_bench -- --ignored --nocapture
    ///
    /// The int8 mma path and the FP4 path over the IDENTICAL weight
    /// bytes, so the only difference measured is how they are consumed.
    #[test]
    #[ignore = "perf probe, requires a Blackwell CUDA device"]
    fn nvfp4_a4_bench() {
        use super::*;
        use std::time::Instant;
        if cc_major() < 12 {
            eprintln!("nvfp4 a4 bench: needs sm_120a, device is cc {}", cc_major());
            return;
        }
        let out_dim = 16384u32;
        let in_dim = 4096u32;
        let blocks = (in_dim / 256) as usize;
        let rb = blocks * NVFP4_SB_BYTES;
        for n_tok in [128u32, 512, 2048] {
        eprintln!(" n_tok {n_tok}:");

        let mut host: Vec<u8> = (0..out_dim as usize * rb)
            .map(|i| (i.wrapping_mul(2654435761) >> 7) as u8)
            .collect();
        for b in 0..out_dim as usize * blocks * 4 {
            for sc in 0..4 {
                host[b * 36 + sc] = 0x30 + ((b + sc) % 12) as u8;
            }
        }
        let mut w = DeviceBuf::alloc(host.len()).unwrap();
        w.write(0, &host).unwrap();

        let x: Vec<f32> = (0..(in_dim * n_tok) as usize)
            .map(|i| ((i * 37) % 97) as f32 * 0.01 - 0.5)
            .collect();
        let mut xf = DeviceBuf::alloc(x.len() * 4).unwrap();
        xf.write(0, as_bytes(&x)).unwrap();

        let mut x8 = DeviceBuf::alloc(n_tok as usize * blocks * Q8_K_BLOCK_BYTES).unwrap();
        let mut x4 = DeviceBuf::alloc(nvfp4_act_bytes(in_dim, n_tok)).unwrap();
        let mut out = DeviceBuf::alloc((n_tok * out_dim) as usize * 4).unwrap();

        let iters = 50;
        for (name, fp4) in [("int8 mma (q8_K acts)", false), ("fp4  mma (nvfp4 acts)", true)] {
            // warm up and include the activation quantize, which the
            // engine pays once per matmul either way
            for _ in 0..3 {
                if fp4 {
                    quantize_nvfp4(&mut x4, &xf, in_dim, n_tok).unwrap();
                    matmul_nvfp4_a4(&mut out, &w, &x4, in_dim, out_dim, n_tok, rb as u64).unwrap();
                } else {
                    quantize_q8_k(&mut x8, &xf, in_dim, n_tok).unwrap();
                    matmul_kq(&mut out, &w, &x8, in_dim, out_dim, n_tok, rb as u64, QUANT_NVFP4).unwrap();
                }
            }
            sync().unwrap();
            let t0 = Instant::now();
            for _ in 0..iters {
                if fp4 {
                    matmul_nvfp4_a4(&mut out, &w, &x4, in_dim, out_dim, n_tok, rb as u64).unwrap();
                } else {
                    matmul_kq(&mut out, &w, &x8, in_dim, out_dim, n_tok, rb as u64, QUANT_NVFP4).unwrap();
                }
            }
            sync().unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let gflop = 2.0 * out_dim as f64 * in_dim as f64 * n_tok as f64 / 1e9;
            eprintln!("  {name}  {ms:8.3} ms  {:8.1} GFLOP/s", gflop / (ms * 1e-3));
        }
        }
    }

    /// Prefill attention at a legacy TP-shard shape (12 heads / 2 kv /
    /// head_dim 256, one 128-token chunk against a deep f32 cache).
    /// IG_ATTN_TILE2=0/1 picks v1/v2 for A/B.
    /// cargo test --release -p kernels gqa_tile_bench -- --ignored --nocapture
    #[test]
    #[ignore = "perf probe, requires a CUDA device"]
    fn gqa_tile_bench() {
        use super::*;
        let (n_head, n_kv, hd, cap) = (12u32, 2u32, 256u32, 8192u32);
        let (n_tok, pos0) = (128u32, 3500u32);
        let scale = 1.0 / (hd as f32).sqrt();
        let c_elems = (n_kv * cap * hd) as usize;
        let q_elems = (n_tok * n_head * hd) as usize;
        let rnd = |i: usize| ((i * 37) % 97) as f32 * 0.01 - 0.5;
        let kc_h: Vec<f32> = (0..c_elems).map(rnd).collect();
        let q_h: Vec<f32> = (0..q_elems).map(|i| rnd(i + 13)).collect();
        let mut kc = DeviceBuf::alloc(c_elems * 4).unwrap();
        let mut vc = DeviceBuf::alloc(c_elems * 4).unwrap();
        let mut q = DeviceBuf::alloc(q_elems * 4).unwrap();
        kc.write(0, as_bytes(&kc_h)).unwrap();
        vc.write(0, as_bytes(&kc_h)).unwrap();
        q.write(0, as_bytes(&q_h)).unwrap();
        let mut out = DeviceBuf::alloc(q_elems * 4).unwrap();
        /* IG_BENCH_L2BUST=1: cycle 6 distinct cache pairs so L2 never
         * retains K/V between launches - the production regime, where the
         * FFN GEMMs stream GBs of weights between attention launches. */
        let bust = std::env::var("IG_BENCH_L2BUST").ok().as_deref() == Some("1");
        let n_sets = if bust { 6 } else { 1 };
        let mut sets: Vec<(DeviceBuf, DeviceBuf)> = Vec::new();
        for _ in 0..n_sets {
            let mut k2 = DeviceBuf::alloc(c_elems * 4).unwrap();
            let mut v2 = DeviceBuf::alloc(c_elems * 4).unwrap();
            k2.write(0, as_bytes(&kc_h)).unwrap();
            v2.write(0, as_bytes(&kc_h)).unwrap();
            sets.push((k2, v2));
        }
        let _ = (&kc, &vc);
        for _ in 0..5 {
            gqa_attention(&mut out, &q, &sets[0].0, &sets[0].1, n_tok, n_head, n_kv, hd, cap, pos0, scale, 0).unwrap();
        }
        sync().unwrap();
        let iters = 60;
        let t0 = std::time::Instant::now();
        for i in 0..iters {
            let (kx, vx) = &sets[i % n_sets];
            gqa_attention(&mut out, &q, kx, vx, n_tok, n_head, n_kv, hd, cap, pos0, scale, 0).unwrap();
        }
        sync().unwrap();
        let dt = t0.elapsed().as_secs_f64() / iters as f64;
        let rows = (pos0 + n_tok / 2) as f64; // avg visible rows per query
        let flops = 4.0 * rows * hd as f64 * n_tok as f64 * n_head as f64; // qk + pv
        eprintln!(
            "gqa tile bench (tile2={}): {:7.0} us, {:5.2} TFLOP/s",
            std::env::var("IG_ATTN_TILE2").unwrap_or_else(|_| "default".into()),
            dt * 1e6,
            flops / dt / 1e12
        );
    }

    /// cargo test --release -p kernels kq_gemm_bench -- --ignored --nocapture
    #[test]
    #[ignore = "perf probe, requires a CUDA device"]
    fn kq_gemm_bench() {
        use super::*;
        let out_dim = 16384u32;
        let in_dim = 4096u32;
        let n_tok = 128u32;
        let blocks = (in_dim / 256) as usize;
        for &(quant, bpb, d_off, name) in
            &[(QUANT_Q4_K, 144usize, 0usize, "q4_K"), (QUANT_Q6_K, 210, 208, "q6_K")]
        {
            let rb = blocks * bpb;
            let wbytes = out_dim as usize * rb;
            let mut host: Vec<u8> = (0..wbytes).map(|i| (i.wrapping_mul(2654435761) >> 7) as u8).collect();
            for b in 0..out_dim as usize * blocks {
                host[b * bpb + d_off..b * bpb + d_off + 2].copy_from_slice(&0x3400u16.to_le_bytes());
                if quant == QUANT_Q4_K {
                    host[b * bpb + 2..b * bpb + 4].copy_from_slice(&0x3000u16.to_le_bytes());
                }
            }
            let mut w = DeviceBuf::alloc(wbytes).unwrap();
            w.write(0, &host).unwrap();
            let x: Vec<f32> = (0..(in_dim * n_tok) as usize).map(|i| ((i * 37) % 97) as f32 * 0.01 - 0.5).collect();
            let mut xf = DeviceBuf::alloc(x.len() * 4).unwrap();
            xf.write(0, as_bytes(&x)).unwrap();
            let mut xq = DeviceBuf::alloc(n_tok as usize * blocks * Q8_K_BLOCK_BYTES).unwrap();
            quantize_q8_k(&mut xq, &xf, in_dim, n_tok).unwrap();
            let mut out = DeviceBuf::alloc((n_tok * out_dim) as usize * 4).unwrap();
            for _ in 0..5 {
                matmul_kq(&mut out, &w, &xq, in_dim, out_dim, n_tok, rb as u64, quant).unwrap();
            }
            sync().unwrap();
            let iters = 200;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                matmul_kq(&mut out, &w, &xq, in_dim, out_dim, n_tok, rb as u64, quant).unwrap();
            }
            sync().unwrap();
            let dt = t0.elapsed().as_secs_f64() / iters as f64;
            let macs = in_dim as f64 * out_dim as f64 * n_tok as f64;
            eprintln!("kq gemm bench {name}: {:6.0} us, {:5.1} TOPS, weights {:5.1} GB/s",
                    dt * 1e6, 2.0 * macs / dt / 1e12, wbytes as f64 / dt / 1e9);
        }
    }

    /// cargo test --release -p kernels kq_bandwidth -- --ignored --nocapture
    #[test]
    #[ignore = "perf probe, requires a CUDA device"]
    fn kq_bandwidth_probe() {
        use super::*;
        let rows = 17408u32;
        let in_dim = 5120u32;
        let blocks = (in_dim / 256) as usize;
        for &(q, name, bpb) in &[
            (QUANT_Q4_K, "q4_K", 144usize),
            (QUANT_Q5_K, "q5_K", 176),
            (QUANT_Q6_K, "q6_K", 210),
            (QUANT_IQ4_XS, "iq4_xs", 136),
            (QUANT_NVFP4, "nvfp4", 144),
        ] {
            let rb = blocks * bpb;
            let wbytes = rows as usize * rb;
            let mut w = DeviceBuf::alloc(wbytes).unwrap();
            let host: Vec<u8> = (0..wbytes).map(|i| (i.wrapping_mul(2654435761) >> 7) as u8).collect();
            w.write(0, &host).unwrap();
            let x: Vec<f32> = (0..in_dim as usize).map(|i| ((i * 37) % 97) as f32 * 0.01 - 0.5).collect();
            let mut xf = DeviceBuf::alloc(in_dim as usize * 4).unwrap();
            xf.write(0, as_bytes(&x)).unwrap();
            let mut xq = DeviceBuf::alloc(blocks * Q8_K_BLOCK_BYTES).unwrap();
            quantize_q8_k(&mut xq, &xf, in_dim, 1).unwrap();
            let mut out = DeviceBuf::alloc(rows as usize * 4).unwrap();
            for _ in 0..3 {
                matmul_kq(&mut out, &w, &xq, in_dim, rows, 1, rb as u64, q).unwrap();
            }
            sync().unwrap();
            let iters = 200;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                matmul_kq(&mut out, &w, &xq, in_dim, rows, 1, rb as u64, q).unwrap();
            }
            sync().unwrap();
            let dt = t0.elapsed().as_secs_f64() / iters as f64;
            eprintln!("kq {name}: {:6.1} GB/s ({:.0} us, {}MB)", wbytes as f64 / dt / 1e9, dt * 1e6, wbytes >> 20);
        }
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn q8_0_matmul_matches_cpu_reference() {
        assert!(super::q8_0_matmul_selftest());
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn mmq_matches_cpu_reference() {
        assert!(super::mmq_selftest());
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn moe_mmq_sort_matches_host_reference() {
        assert!(super::moe_mmq_sort_selftest());
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn router_select_matches_cpu_reference() {
        assert!(super::router_selftest());
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn moe_kernels_match_cpu_reference() {
        assert!(super::moe_selftest());
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn sconv_matches_cpu_reference() {
        assert!(super::sconv_selftest());
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn glue_kernels_match_cpu_reference() {
        assert!(super::glue_selftest());
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn mla_kernels_match_cpu_reference() {
        assert!(super::mla_selftest());
    }

    /// End-to-end DeviceBuf + rust-side wrapper smoke test: y = a + b.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn device_buf_roundtrip_and_add() {
        let a: Vec<f32> = (0..1024).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..1024).map(|i| 2.0 * i as f32).collect();
        let da = super::DeviceBuf::from_f32(&a).unwrap();
        let db = super::DeviceBuf::from_f32(&b).unwrap();
        let mut dy = super::DeviceBuf::alloc(1024 * 4).unwrap();
        super::add(&mut dy, &da, &db, 1024).unwrap();
        super::sync().unwrap();
        let y = dy.read_f32(1024).unwrap();
        for (i, &v) in y.iter().enumerate() {
            assert_eq!(v, 3.0 * i as f32);
        }
    }

    /// Weight VRAM budget: exhausted -> pinned host fallback; refilled ->
    /// VRAM again. Same bytes either way.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn weight_budget_pins_overflow() {
        const DEV: i32 = 0;
        super::set_device(DEV).unwrap();
        let data = vec![7u8; 4096];
        super::set_weight_vram_budget(DEV, 0);
        let p = super::DeviceBuf::from_bytes(&data).unwrap();
        assert!(p.is_pinned());
        let mut back = vec![0u8; 4096];
        p.read(0, &mut back).unwrap();
        assert_eq!(back[0], 7);
        super::set_weight_vram_budget(DEV, 1 << 20);
        let v = super::DeviceBuf::from_bytes(&data).unwrap();
        assert!(!v.is_pinned());
        super::set_weight_vram_budget(DEV, i64::MAX);
    }
}

/// Cell-4 dense GEMV fp4 C ABI (D2b): compiled only when the build script sets
/// `ig_dense_fp8` (`IG_DENSE_FP8=1`), which also links `libdense_gemv_cabi.so`
/// produced by `scripts/dsv4/dense-gemv-build.sh`. Unset: this module does not
/// exist and the default binary carries zero dense_gemv symbols.
#[cfg(all(target_os = "linux", ig_dense_fp8))]
pub mod dense_gemv_abi {
    //! Mirror of `models/dsv4/b200x8/ig-kernels/cuda/dense_gemv_cabi.h`.
    #![allow(non_camel_case_types)]

    use std::ffi::{c_int, c_void};

    extern "C" {
        /// Batched same-K GEMV: y[b] = W[b] * x[b], fp4 (e2m1) weights and
        /// activations with e4m3 block scales. Returns 0 on success, nonzero
        /// on argument/launch failure (fail-loud, no silent fallback).
        pub fn ig_dense_gemv_fp4_batched(
            out: *mut c_void,
            w: *const c_void,
            w_scale: *const c_void,
            x: *const c_void,
            x_scale: *const c_void,
            in_dim: u32,
            out_dim: u32,
            batch: u32,
        ) -> c_int;

        /// 1 when the binary can serve this path (linked library + sm100), 0
        /// otherwise. The engine checks this before arming IG_DENSE_FP8.
        pub fn ig_dense_gemv_fp4_available() -> c_int;
    }

    /// Availability probe: library linked AND the device is sm100 or newer.
    pub fn available() -> bool {
        unsafe { ig_dense_gemv_fp4_available() != 0 }
    }

    /// Batched GEMV wrapper returning a plain error string on failure.
    pub fn gemv_fp4_batched(
        out: *mut c_void,
        w: *const c_void,
        w_scale: *const c_void,
        x: *const c_void,
        x_scale: *const c_void,
        in_dim: u32,
        out_dim: u32,
        batch: u32,
    ) -> Result<(), String> {
        let rc = unsafe {
            ig_dense_gemv_fp4_batched(out, w, w_scale, x, x_scale, in_dim, out_dim, batch)
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!(
                "ig_dense_gemv_fp4_batched rc={rc} in_dim={in_dim} out_dim={out_dim} batch={batch}"
            ))
        }
    }

    // fp4 quantizer entry points (same library; see dense_gemv_quant.cu).
    // Buffer contracts (dense_gemv_cabi.h documents the layouts):
    // - `xq_out`: packed fp4 (e2m1), `in_dim / 2` bytes (in_dim even);
    // - `xscale_out`: kernel SFB layout, `ceil(in_dim / 64) * 512` e4m3;
    // - `wq_out`: packed fp4 weights, `out_dim * in_dim / 2` bytes;
    // - `wscale_out`: kernel SFA layout, `ceil(out_dim / 128) * ceil(in_dim / 64) * 512` e4m3.
    extern "C" {
        fn ig_dense_gemv_quant_act(
            xq_out: *mut c_void,
            xscale_out: *mut c_void,
            x_in: *const c_void,
            in_dim: u32,
        ) -> c_int;
        fn ig_dense_gemv_quant_w(
            wq_out: *mut c_void,
            wscale_out: *mut c_void,
            w_q8_0: *const c_void,
            in_dim: u32,
            out_dim: u32,
        ) -> c_int;
    }

    /// f32 activation row (the pre-quantization row the dense projections
    /// consume) -> packed fp4 (e2m1) + e4m3 block scales in the kernel SFB
    /// layout: one scale per 32 K elements, replicated to the two 16-element
    /// chunks of its 32-block.
    pub fn quant_act(xq_out: *mut c_void, xscale_out: *mut c_void, x_in: *const c_void, in_dim: u32) -> Result<(), String> {
        let rc = unsafe { ig_dense_gemv_quant_act(xq_out, xscale_out, x_in, in_dim) };
        if rc == 0 { Ok(()) } else { Err(format!("ig_dense_gemv_quant_act rc={rc} in_dim={in_dim}")) }
    }

    /// Q8_0 weights (row-major [out_dim][in_dim], 34-byte blocks) -> packed
    /// fp4 + e4m3 block scales in the kernel SFA layout: one scale per
    /// (128-row block, 32-K block), replicated to every row-slot and
    /// row-group position the kernel reads.
    pub fn quant_w(wq_out: *mut c_void, wscale_out: *mut c_void, w_q8_0: *const c_void, in_dim: u32, out_dim: u32) -> Result<(), String> {
        let rc = unsafe { ig_dense_gemv_quant_w(wq_out, wscale_out, w_q8_0, in_dim, out_dim) };
        if rc == 0 { Ok(()) } else { Err(format!("ig_dense_gemv_quant_w rc={rc} in_dim={in_dim} out_dim={out_dim}")) }
    }
}

/// SO-4 (IG_DENSE_LT=1, default off): Rust FFI for the cuBLASLt fp8 (e4m3)
/// dense GEMM C ABI: per-output-channel weight scales, a post-scale epilogue
/// and the fp8 GEMM itself.
///
/// Compiled only when the build script sets `ig_dense_lt` (`IG_DENSE_LT=1`),
/// which also compiles `cuda/dense_lt_cabi.cu` and links cuBLASLt. With the
/// switch unset the module does not exist and the default binary carries no
/// dense_lt symbol and no libcublasLt dependency. The same switch is read again
/// at runtime by the engine (an unset variable keeps the shipped path byte for
/// byte even in a switch-built binary, which is what the lease A/B arms use).
///
/// All work is issued on the CUDA per-thread default stream, the engine's
/// compute stream; see `cuda/dense_lt_cabi.h` for the capture contract.
#[cfg(all(target_os = "linux", ig_dense_lt))]
pub mod dense_lt_abi {
    //! Mirror of `models/dsv4/b200x8/ig-kernels/cuda/dense_lt_cabi.h`.

    use std::ffi::{c_int, c_void};

    /// Return codes from the C header.
    pub const OK: c_int = 0;
    pub const ERR_ARG: c_int = 1;
    pub const ERR_SHAPE: c_int = 2;
    pub const ERR_UNAVAILABLE: c_int = 3;
    pub const ERR_PLAN: c_int = 4;
    pub const ERR_ALGO: c_int = 5;
    pub const ERR_LT: c_int = 6;
    pub const ERR_CUDA: c_int = 7;
    pub const ERR_CAPTURE: c_int = 8;
    pub const ERR_NONFINITE: c_int = 9;
    pub const ERR_NUMERIC: c_int = 10;

    /// Mirror of `ig_dense_lt_wq_stats`: the per-output-channel weight
    /// quantization report (`scale_min`/`scale_max` are the dequantization
    /// factors, one per output channel; `rel_rms_worst_row` is the worst single
    /// row, the figure a single-scale quantization inflates first).
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    pub struct WqStats {
        pub rel_rms: f32,
        pub rel_rms_worst_row: f32,
        pub scale_min: f32,
        pub scale_max: f32,
        pub saturated: u64,
        pub rows: u32,
        pub k: u32,
        pub worst_row: u32,
    }

    // ABI pin (mirror of the static_asserts in cuda/dense_lt_cabi.cu): the C
    // side declares 40 bytes with `saturated` at 16, so a field reordering here
    // fails the build instead of corrupting the load-time report.
    const _: () = assert!(std::mem::size_of::<WqStats>() == 40);
    const _: () = assert!(std::mem::offset_of!(WqStats, saturated) == 16);
    const _: () = assert!(std::mem::offset_of!(WqStats, worst_row) == 32);

    extern "C" {
        fn ig_dense_lt_available() -> c_int;
        fn ig_dense_lt_arch() -> c_int;
        fn ig_dense_lt_last_error() -> *const std::ffi::c_char;
        fn ig_dense_lt_quant_w(
            wq_out: *mut c_void,
            w_q8_0: *const c_void,
            k: u32,
            n: u32,
            scale_dev: *mut c_void,
            stats: *mut WqStats,
        ) -> c_int;
        fn ig_dense_lt_quant_act(
            aq_out: *mut c_void,
            a_f32: *const c_void,
            rows: u32,
            k: u32,
            enc: f32,
        ) -> c_int;
        fn ig_dense_lt_post_scale(
            d_bf16: *mut c_void,
            w_scale: *const c_void,
            rows: u32,
            n: u32,
            ldd: u32,
        ) -> c_int;
        fn ig_dense_lt_warm(m: u32, n: u32, k: u32, lda: u32, ldd: u32) -> c_int;
        fn ig_dense_lt_gemm(
            d_bf16: *mut c_void,
            a_fp8: *const c_void,
            b_fp8: *const c_void,
            m: u32,
            n: u32,
            k: u32,
            lda: u32,
            ldd: u32,
            alpha: f32,
        ) -> c_int;
        fn ig_dense_lt_plan_count() -> c_int;
        fn ig_dense_lt_cache_bytes() -> u64;
        fn ig_dense_lt_device_gate(verbose: c_int) -> c_int;
        fn ig_dense_lt_device_gate_rel_rms() -> f32;
    }

    /// Last C ABI failure text on this thread (empty after a success).
    fn last_error() -> String {
        unsafe {
            let p = ig_dense_lt_last_error();
            if p.is_null() {
                String::new()
            } else {
                std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        }
    }

    /// 1 when this binary can serve the path (built with cuBLASLt and the
    /// device is sm_89 or newer).
    pub fn available() -> bool {
        unsafe { ig_dense_lt_available() != 0 }
    }

    /// Current device compute capability as major*10 + minor (0 = no device).
    pub fn arch() -> i32 {
        unsafe { ig_dense_lt_arch() }
    }

    /// One-time per-OUTPUT-CHANNEL q8_0 -> e4m3 weight conversion: each output
    /// row is scaled by its own amax (over all k), and the n dequantization
    /// factors are written to `scale_dev` for the post-scale epilogue to read.
    /// Returns the measured quantize/dequantize statistics over the real
    /// tensor. Synchronizes the compute stream (load time only).
    ///
    /// # Safety
    /// `wq_out` must address `n*k` writable device bytes, `w_q8_0` must address
    /// `n*(k/32)*34` readable device bytes and `scale_dev` `n*4` writable device
    /// bytes, all on the current device and outside any capture (this entry
    /// drains the stream).
    pub unsafe fn quant_w(
        wq_out: *mut c_void,
        w_q8_0: *const c_void,
        k: u32,
        n: u32,
        scale_dev: *mut c_void,
    ) -> Result<WqStats, String> {
        let mut stats = WqStats::default();
        let rc = unsafe {
            ig_dense_lt_quant_w(wq_out, w_q8_0, k, n, scale_dev, &mut stats)
        };
        if rc == OK {
            Ok(stats)
        } else {
            Err(format!(
                "ig_dense_lt_quant_w rc={rc} k={k} n={n}: {}",
                last_error()
            ))
        }
    }

    /// Post-scale epilogue: d[i][j] = bf16(f32(d[i][j]) * w_scale[j]) in place
    /// over a bf16 [rows][ldd] row-major buffer, columns `[0, n)`. Allocation-
    /// free and sync-free, so it is CUDA-graph capture-safe; it must be issued
    /// in the GEMM's stream before the consumer reads the output.
    ///
    /// # Safety
    /// `d_bf16` must address `(rows-1)*ldd + n` bf16 device elements and
    /// `w_scale` `n` f32 device elements on the current device, `n <= ldd`.
    pub unsafe fn post_scale(
        d_bf16: *mut c_void,
        w_scale: *const c_void,
        rows: u32,
        n: u32,
        ldd: u32,
    ) -> Result<(), String> {
        let rc = unsafe { ig_dense_lt_post_scale(d_bf16, w_scale, rows, n, ldd) };
        if rc == OK {
            Ok(())
        } else {
            Err(format!(
                "ig_dense_lt_post_scale rc={rc} rows={rows} n={n} ldd={ldd}: {}",
                last_error()
            ))
        }
    }

    /// f32 activation -> e4m3 with the caller's encoding multiplier (the
    /// engine's fixed `kActEncode`); stream-ordered, capture-safe.
    ///
    /// # Safety
    /// `aq_out` must address `rows*k` writable device bytes and `a_f32`
    /// `rows*k` readable f32 device elements on the current device.
    pub unsafe fn quant_act(
        aq_out: *mut c_void,
        a_f32: *const c_void,
        rows: u32,
        k: u32,
        enc: f32,
    ) -> Result<(), String> {
        let rc = unsafe { ig_dense_lt_quant_act(aq_out, a_f32, rows, k, enc) };
        if rc == OK {
            Ok(())
        } else {
            Err(format!(
                "ig_dense_lt_quant_act rc={rc} rows={rows} k={k}: {}",
                last_error()
            ))
        }
    }

    /// Resolve descriptors + heuristic algorithm + workspace for one shape
    /// (outside any capture; idempotent).
    pub fn warm(m: u32, n: u32, k: u32, lda: u32, ldd: u32) -> Result<(), String> {
        let rc = unsafe { ig_dense_lt_warm(m, n, k, lda, ldd) };
        if rc == OK {
            Ok(())
        } else {
            Err(format!(
                "ig_dense_lt_warm rc={rc} m={m} n={n} k={k} lda={lda} ldd={ldd}: {}",
                last_error()
            ))
        }
    }

    /// Warm-only GEMM: D bf16 = alpha * A(fp8) * B(fp8), fp32 accumulate.
    /// Allocation-free and sync-free, so it is CUDA-graph capture-safe.
    ///
    /// # Safety
    /// `d_bf16` must address `(m-1)*ldd + n` bf16 device elements, `a_fp8`
    /// `(m-1)*lda + k` bytes and `b_fp8` `n*k` bytes on the current device;
    /// the shape must have been warmed.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm(
        d_bf16: *mut c_void,
        a_fp8: *const c_void,
        b_fp8: *const c_void,
        m: u32,
        n: u32,
        k: u32,
        lda: u32,
        ldd: u32,
        alpha: f32,
    ) -> Result<(), String> {
        let rc = unsafe {
            ig_dense_lt_gemm(d_bf16, a_fp8, b_fp8, m, n, k, lda, ldd, alpha)
        };
        if rc == OK {
            Ok(())
        } else {
            Err(format!(
                "ig_dense_lt_gemm rc={rc} m={m} n={n} k={k} lda={lda} ldd={ldd}: {}",
                last_error()
            ))
        }
    }

    pub fn plan_count() -> i32 {
        unsafe { ig_dense_lt_plan_count() }
    }

    pub fn cache_bytes() -> u64 {
        unsafe { ig_dense_lt_cache_bytes() }
    }

    /// Device numeric gate over the real projection shapes (the bench's
    /// rel-RMS check). GPU only; returns the worst rel-RMS on success.
    pub fn device_gate(verbose: bool) -> Result<f32, String> {
        let rc = unsafe { ig_dense_lt_device_gate(verbose as c_int) };
        let worst = unsafe { ig_dense_lt_device_gate_rel_rms() };
        if rc == OK {
            Ok(worst)
        } else {
            Err(format!(
                "ig_dense_lt_device_gate rc={rc} worst_rel_rms={worst}: {}",
                last_error()
            ))
        }
    }

    // -----------------------------------------------------------------------
    // W0 (IG_DENSE_INT8=1, default off): int8 (s8 x s8 -> s32) cuBLASLt entry
    // for exactly the three legacy q8_0 projections kv_a / idx_kv / idx_sc.
    // -----------------------------------------------------------------------

    /// Weight-scale policies of `ig_dense_lt_i8_quant_w` (mirror of the C
    /// `DS_LT_I8_PER_TENSOR` / `DS_LT_I8_PER_ROW`).
    pub const I8_PER_TENSOR: u32 = 0;
    pub const I8_PER_ROW: u32 = 1;

    /// Mirror of `ig_dense_lt_i8_stats`: the int8 weight conversion report.
    /// `w_dequant` is the per-tensor factor (mode 0) or the mean per-row factor
    /// (mode 1); `rel_rms_worst_row` is the worst single output channel, the
    /// figure a single tensor scale inflates first.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    pub struct I8WqStats {
        pub rel_rms: f32,
        pub rel_rms_worst_row: f32,
        pub w_dequant: f32,
        pub w_dequant_min: f32,
        pub w_dequant_max: f32,
        pub saturated: u64,
        pub mode: u32,
        pub rows: u32,
        pub k: u32,
        pub worst_row: u32,
    }

    // ABI pin (mirror of the static_asserts in cuda/dense_lt_cabi.cu): 48 bytes,
    // `saturated` at 24, `mode` at 32, `worst_row` at 44.
    const _: () = assert!(std::mem::size_of::<I8WqStats>() == 48);
    const _: () = assert!(std::mem::offset_of!(I8WqStats, saturated) == 24);
    const _: () = assert!(std::mem::offset_of!(I8WqStats, mode) == 32);
    const _: () = assert!(std::mem::offset_of!(I8WqStats, worst_row) == 44);

    extern "C" {
        fn ig_dense_lt_i8_available() -> c_int;
        fn ig_dense_lt_i8_min_arch() -> c_int;
        fn ig_dense_lt_i8_quant_w(
            wi8_out: *mut c_void,
            w_q8_0: *const c_void,
            k: u32,
            n: u32,
            scale_dev: *mut c_void,
            mode: u32,
            stats: *mut I8WqStats,
        ) -> c_int;
        fn ig_dense_lt_i8_quant_act(
            ai8_out: *mut c_void,
            a_f32: *const c_void,
            rows: u32,
            k: u32,
            scale_dev: *mut c_void,
        ) -> c_int;
        fn ig_dense_lt_i8_warm(m: u32, n: u32, k: u32, lda: u32, ldd: u32) -> c_int;
        fn ig_dense_lt_i8_gemm(
            d_f32: *mut c_void,
            a_i8: *const c_void,
            b_i8: *const c_void,
            m: u32,
            n: u32,
            k: u32,
            lda: u32,
            ldd: u32,
            a_scale: *const c_void,
            w_scale: *const c_void,
        ) -> c_int;
        fn ig_dense_lt_i8_plan_count() -> c_int;
        fn ig_dense_lt_i8_cache_bytes() -> u64;
        fn ig_dense_lt_i8_device_gate(verbose: c_int) -> c_int;
        fn ig_dense_lt_i8_device_gate_rel_rms() -> f32;
    }

    /// 1 when this binary can serve the int8 path (cuBLASLt and sm_75+).
    pub fn i8_available() -> bool {
        unsafe { ig_dense_lt_i8_available() != 0 }
    }

    /// Minimum compute capability the int8 path requires (75), for the refusal
    /// line so the constant lives in exactly one place.
    pub fn i8_min_arch() -> i32 {
        unsafe { ig_dense_lt_i8_min_arch() }
    }

    /// One-time int8 weight conversion: q8_0 [n][k] -> int8 codes [n][k] with
    /// `mode`'s dequantization factors written to `scale_dev` (n f32; per-tensor
    /// mode writes the same factor n times). Returns the measured statistics.
    /// Synchronizes the compute stream (load time only).
    ///
    /// # Safety
    /// `wi8_out` must address `n*k` writable device bytes, `w_q8_0` must address
    /// `n*(k/32)*34` readable device bytes and `scale_dev` `n*4` writable device
    /// bytes, all on the current device and outside any capture.
    pub unsafe fn i8_quant_w(
        wi8_out: *mut c_void,
        w_q8_0: *const c_void,
        k: u32,
        n: u32,
        scale_dev: *mut c_void,
        mode: u32,
    ) -> Result<I8WqStats, String> {
        let mut stats = I8WqStats::default();
        let rc = unsafe {
            ig_dense_lt_i8_quant_w(wi8_out, w_q8_0, k, n, scale_dev, mode, &mut stats)
        };
        if rc == OK {
            Ok(stats)
        } else {
            Err(format!(
                "ig_dense_lt_i8_quant_w rc={rc} k={k} n={n} mode={mode}: {}",
                last_error()
            ))
        }
    }

    /// Per-call activation quantization: f32 [rows][k] -> int8 with ONE factor
    /// derived from this tile's own amax on the device. `scale_dev[0]` receives
    /// the DEQUANTIZATION factor (the exact reciprocal of the encoder the codes
    /// were produced with) -- the value the fused epilogue multiplies by, not the
    /// encoder. Allocation-free and sync-free (capture-safe).
    ///
    /// # Safety
    /// `ai8_out` must address `rows*k` writable device bytes, `a_f32`
    /// `rows*k` readable f32 device elements and `scale_dev` one writable f32
    /// device element, on the current device; an int8 plan must have been
    /// warmed (the amax partials buffer is warm-owned).
    pub unsafe fn i8_quant_act(
        ai8_out: *mut c_void,
        a_f32: *const c_void,
        rows: u32,
        k: u32,
        scale_dev: *mut c_void,
    ) -> Result<(), String> {
        let rc = unsafe { ig_dense_lt_i8_quant_act(ai8_out, a_f32, rows, k, scale_dev) };
        if rc == OK {
            Ok(())
        } else {
            Err(format!(
                "ig_dense_lt_i8_quant_act rc={rc} rows={rows} k={k}: {}",
                last_error()
            ))
        }
    }

    /// Resolve the int8 descriptors + heuristic algorithm and grow the s32
    /// staging scratch (outside any capture; idempotent).
    pub fn i8_warm(m: u32, n: u32, k: u32, lda: u32, ldd: u32) -> Result<(), String> {
        let rc = unsafe { ig_dense_lt_i8_warm(m, n, k, lda, ldd) };
        if rc == OK {
            Ok(())
        } else {
            Err(format!(
                "ig_dense_lt_i8_warm rc={rc} m={m} n={n} k={k} lda={lda} ldd={ldd}: {}",
                last_error()
            ))
        }
    }

    /// The int8 GEMM + fused epilogue: D f32 [m][ldd] = (s32 A*B) *
    /// (a_scale[0] * w_scale[j]). Allocation-free and sync-free (capture-safe).
    ///
    /// # Safety
    /// `d_f32` must address `(m-1)*ldd + n` writable f32 device elements,
    /// `a_i8` `(m-1)*lda + k` bytes, `b_i8` `n*k` bytes, `a_scale` one f32 and
    /// `w_scale` n f32 device elements on the current device; the shape must
    /// have been warmed.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn i8_gemm(
        d_f32: *mut c_void,
        a_i8: *const c_void,
        b_i8: *const c_void,
        m: u32,
        n: u32,
        k: u32,
        lda: u32,
        ldd: u32,
        a_scale: *const c_void,
        w_scale: *const c_void,
    ) -> Result<(), String> {
        let rc = unsafe {
            ig_dense_lt_i8_gemm(d_f32, a_i8, b_i8, m, n, k, lda, ldd, a_scale, w_scale)
        };
        if rc == OK {
            Ok(())
        } else {
            Err(format!(
                "ig_dense_lt_i8_gemm rc={rc} m={m} n={n} k={k} lda={lda} ldd={ldd}: {}",
                last_error()
            ))
        }
    }

    pub fn i8_plan_count() -> i32 {
        unsafe { ig_dense_lt_i8_plan_count() }
    }

    pub fn i8_cache_bytes() -> u64 {
        unsafe { ig_dense_lt_i8_cache_bytes() }
    }

    /// Device numeric gate for the int8 path over the three served shapes: the
    /// wire is required bit-exact, the format under its ceiling. GPU only.
    pub fn i8_device_gate(verbose: bool) -> Result<f32, String> {
        let rc = unsafe { ig_dense_lt_i8_device_gate(verbose as c_int) };
        let worst = unsafe { ig_dense_lt_i8_device_gate_rel_rms() };
        if rc == OK {
            Ok(worst)
        } else {
            Err(format!(
                "ig_dense_lt_i8_device_gate rc={rc} worst_total_rel_rms={worst}: {}",
                last_error()
            ))
        }
    }

    // -----------------------------------------------------------------------
    // S-Fr3 (IG_DENSE_BF16=1, default off): bf16 x bf16 -> f32 cuBLASLt entry
    // for the four legacy projections kv_a / idx_kv / idx_sc / idx_proj.
    // -----------------------------------------------------------------------

    /// Mirror of `ig_dense_lt_bf16_stats`: the bf16 conversion report, measured
    /// against the tensor the device consumed (the q8_0 container's own f32
    /// decode, or the resident f32 tensor for the idx_proj site).
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    pub struct Bf16WqStats {
        pub rel_rms: f32,
        pub rel_rms_worst_row: f32,
        pub max_abs_err: f32,
        pub nonfinite: u64,
        pub rows: u32,
        pub k: u32,
        pub worst_row: u32,
    }

    // ABI pin (mirror of the static_asserts in cuda/dense_lt_cabi.cu): 40 bytes,
    // `nonfinite` at 16, `rows` at 24, `worst_row` at 32.
    const _: () = assert!(std::mem::size_of::<Bf16WqStats>() == 40);
    const _: () = assert!(std::mem::offset_of!(Bf16WqStats, nonfinite) == 16);
    const _: () = assert!(std::mem::offset_of!(Bf16WqStats, rows) == 24);
    const _: () = assert!(std::mem::offset_of!(Bf16WqStats, worst_row) == 32);

    extern "C" {
        fn ig_dense_lt_bf16_available() -> c_int;
        fn ig_dense_lt_bf16_min_arch() -> c_int;
        fn ig_dense_lt_bf16_weight_ceiling() -> f32;
        fn ig_dense_lt_bf16_quant_w(
            wbf16_out: *mut c_void,
            w_q8_0: *const c_void,
            k: u32,
            n: u32,
            stats: *mut Bf16WqStats,
        ) -> c_int;
        fn ig_dense_lt_bf16_cast_w(
            wbf16_out: *mut c_void,
            w_f32: *const c_void,
            k: u32,
            n: u32,
            stats: *mut Bf16WqStats,
        ) -> c_int;
        fn ig_dense_lt_bf16_cast_act(
            a_bf16: *mut c_void,
            a_f32: *const c_void,
            rows: u32,
            k: u32,
        ) -> c_int;
        fn ig_dense_lt_bf16_split2(
            d0: *mut c_void,
            d1: *mut c_void,
            src: *const c_void,
            n0: u32,
            n1: u32,
        ) -> c_int;
        fn ig_dense_lt_bf16_warm(m: u32, n: u32, k: u32, lda: u32, ldd: u32) -> c_int;
        fn ig_dense_lt_bf16_gemm(
            d_f32: *mut c_void,
            a_bf16: *const c_void,
            b_bf16: *const c_void,
            m: u32,
            n: u32,
            k: u32,
            lda: u32,
            ldd: u32,
        ) -> c_int;
        fn ig_dense_lt_pro_decode_gate_on_stream(
            output: *mut c_void, input: *const c_void, weight: *const c_void,
            rows: u32, stream: *mut c_void,
        ) -> c_int;
        fn ig_dense_lt_pro_head_warm(m: u32) -> c_int;
        fn ig_dense_lt_pro_head_gemm_on_stream(
            output: *mut core::ffi::c_void, activation: *const core::ffi::c_void,
            weight: *const core::ffi::c_void, rows: u32, stream: *mut core::ffi::c_void,
        ) -> i32;
        fn ig_dense_lt_pro_head_gemm(
            d_bf16: *mut c_void, a_bf16: *const c_void, b_bf16: *const c_void, m: u32,
        ) -> c_int;
        fn ig_dense_lt_bf16_plan_count() -> c_int;
        fn ig_dense_lt_bf16_cache_bytes() -> u64;
        fn ig_dense_lt_bf16_device_gate(verbose: c_int) -> c_int;
        fn ig_dense_lt_bf16_device_gate_rel_rms() -> f32;
    }

    /// 1 when this binary can serve the bf16 path (cuBLASLt and sm_80+).
    pub fn bf16_available() -> bool {
        unsafe { ig_dense_lt_bf16_available() != 0 }
    }

    /// Minimum compute capability the bf16 path requires (80), for the refusal
    /// line so the constant lives in exactly one place.
    pub fn bf16_min_arch() -> i32 {
        unsafe { ig_dense_lt_bf16_min_arch() }
    }

    /// The conversion ceiling the load path enforces (rel-RMS), i.e. the ABI's
    /// `ig_lt::kBF16WeightQuantCeilingRelRms`. The engine refuses a cache whose
    /// measured conversion exceeds it (a wrong source or kernel, not bf16's
    /// lossiness) and keeps the legacy kernel for that site.
    pub fn bf16_weight_ceiling() -> f32 {
        unsafe { ig_dense_lt_bf16_weight_ceiling() }
    }

    /// One-time q8_0 -> bf16 weight conversion (`n*k` bf16 values, ld = k),
    /// returning the measured error against the container's own f32 decode.
    /// Synchronizes the compute stream (load time only).
    ///
    /// # Safety
    /// `wbf16_out` must address `n*k*2` writable device bytes and `w_q8_0`
    /// `n*(k/32)*34` readable device bytes on the current device and outside any
    /// capture (this entry drains the stream).
    pub unsafe fn bf16_quant_w(
        wbf16_out: *mut c_void,
        w_q8_0: *const c_void,
        k: u32,
        n: u32,
    ) -> Result<Bf16WqStats, String> {
        let mut stats = Bf16WqStats::default();
        let rc = unsafe { ig_dense_lt_bf16_quant_w(wbf16_out, w_q8_0, k, n, &mut stats) };
        if rc == OK {
            Ok(stats)
        } else {
            Err(format!(
                "ig_dense_lt_bf16_quant_w rc={rc} k={k} n={n}: {}",
                last_error()
            ))
        }
    }

    /// One-time f32 -> bf16 weight conversion (the idx_proj site's dtype).
    /// Same sync/refusal contract as [`Self::bf16_quant_w`].
    ///
    /// # Safety
    /// `wbf16_out` must address `n*k*2` writable device bytes and `w_f32`
    /// `n*k` readable f32 device elements on the current device and outside any
    /// capture.
    pub unsafe fn bf16_cast_w(
        wbf16_out: *mut c_void,
        w_f32: *const c_void,
        k: u32,
        n: u32,
    ) -> Result<Bf16WqStats, String> {
        let mut stats = Bf16WqStats::default();
        let rc = unsafe { ig_dense_lt_bf16_cast_w(wbf16_out, w_f32, k, n, &mut stats) };
        if rc == OK {
            Ok(stats)
        } else {
            Err(format!(
                "ig_dense_lt_bf16_cast_w rc={rc} k={k} n={n}: {}",
                last_error()
            ))
        }
    }

    /// Per-call activation cast: f32 [rows][k] -> bf16 [rows][k]. One launch,
    /// allocation-free, no sync (capture-safe, replay-stable).
    ///
    /// # Safety
    /// `a_bf16` must address `rows*k*2` writable device bytes and `a_f32`
    /// `rows*k` readable f32 device elements on the current device.
    pub unsafe fn bf16_cast_act(
        a_bf16: *mut c_void,
        a_f32: *const c_void,
        rows: u32,
        k: u32,
    ) -> Result<(), String> {
        let rc = unsafe { ig_dense_lt_bf16_cast_act(a_bf16, a_f32, rows, k) };
        if rc == OK {
            Ok(())
        } else {
            Err(format!(
                "ig_dense_lt_bf16_cast_act rc={rc} rows={rows} k={k}: {}",
                last_error()
            ))
        }
    }

    /// Stage-2 W5-L2: split the merged GEMM's one f32 row into the two buffers
    /// the legacy launches wrote (segment 0 -> `d0`, segment 1 -> `d1`). ONE
    /// launch, allocation-free and sync-free, so it is capture-safe.
    ///
    /// # Safety
    /// `d0` must address `n0` writable f32 elements, `d1` `n1` and `src`
    /// `n0 + n1` readable f32 elements on the current device.
    pub unsafe fn bf16_split2(
        d0: *mut c_void,
        d1: *mut c_void,
        src: *const c_void,
        n0: u32,
        n1: u32,
    ) -> Result<(), String> {
        let rc = unsafe { ig_dense_lt_bf16_split2(d0, d1, src, n0, n1) };
        if rc == OK {
            Ok(())
        } else {
            Err(format!(
                "ig_dense_lt_bf16_split2 rc={rc} n0={n0} n1={n1}: {}",
                last_error()
            ))
        }
    }

    /// Resolve the bf16 descriptors + heuristic algorithm for one shape
    /// (outside any capture; idempotent).
    pub fn pro_head_warm(rows: u32) -> Result<(), String> {
        let rc = unsafe { ig_dense_lt_pro_head_warm(rows) };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("Pro BF16 head warm M={rows} rc={rc}: {}", last_error()))
        }
    }

    /// The caller holds disjoint resident A, B and D buffers until PTDS drains.
    /// # Safety
    /// All device owners and the warmed cuBLASLt workspace stay exclusive through drain.
    pub unsafe fn pro_head_gemm_on_stream(
        output: *mut core::ffi::c_void, activation: *const core::ffi::c_void,
        weight: *const core::ffi::c_void, rows: u32, stream: *mut core::ffi::c_void,
    ) -> std::result::Result<(), String> {
        let rc = unsafe { ig_dense_lt_pro_head_gemm_on_stream(output, activation, weight, rows, stream) };
        if rc != 0 {
            return Err(format!("Pro TP8 head GEMM on stream failed with status {rc}"));
        }
        Ok(())
    }

    pub unsafe fn pro_head_gemm(
        output: *mut c_void, activation: *const c_void, weight: *const c_void, rows: u32,
    ) -> Result<(), String> {
        let rc = unsafe { ig_dense_lt_pro_head_gemm(output, activation, weight, rows) };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("Pro BF16 head GEMM M={rows} rc={rc}: {}", last_error()))
        }
    }

    pub fn bf16_warm(m: u32, n: u32, k: u32, lda: u32, ldd: u32) -> Result<(), String> {
        let rc = unsafe { ig_dense_lt_bf16_warm(m, n, k, lda, ldd) };
        if rc == OK {
            Ok(())
        } else {
            Err(format!(
                "ig_dense_lt_bf16_warm rc={rc} m={m} n={n} k={k} lda={lda} ldd={ldd}: {}",
                last_error()
            ))
        }
    }

    /// Warm-only bf16 GEMM: D f32 [m][ldd] = A bf16 [m][k] * B bf16 [n][k]
    /// (CUBLAS_COMPUTE_32F, alpha 1, beta 0 -- no scale, no epilogue). ONE
    /// launch; allocation-free and sync-free, so it is capture-safe.
    ///
    /// # Safety
    /// `d_f32` must address `(m-1)*ldd + n` f32 device elements, `a_bf16`
    /// `(m-1)*lda + k` bf16 elements and `b_bf16` `n*k` bf16 elements on the
    /// current device; the shape must have been warmed.
    pub unsafe fn bf16_gemm(
        d_f32: *mut c_void,
        a_bf16: *const c_void,
        b_bf16: *const c_void,
        m: u32,
        n: u32,
        k: u32,
        lda: u32,
        ldd: u32,
    ) -> Result<(), String> {
        let rc = unsafe {
            ig_dense_lt_bf16_gemm(d_f32, a_bf16, b_bf16, m, n, k, lda, ldd)
        };
        if rc == OK {
            Ok(())
        } else {
            Err(format!(
                "ig_dense_lt_bf16_gemm rc={rc} m={m} n={n} k={k} lda={lda} ldd={ldd}: {}",
                last_error()
            ))
        }
    }

    /// Run the warmed physical router GEMM on the borrowed graph stream.
    ///
    /// # Safety
    /// Hold the input, weight, output and stream until completion and graph
    /// destruction. The process-wide cuBLASLt workspace must be exclusive
    /// during this launch and every replay.
    pub unsafe fn pro_decode_gate_on_stream(
        output: *mut c_void, input: *const c_void, weight: *const c_void,
        rows: u32, stream: *mut c_void,
    ) -> Result<(), String> {
        let rc = unsafe { ig_dense_lt_pro_decode_gate_on_stream(output, input, weight, rows, stream) };
        if rc == OK {
            Ok(())
        } else {
            Err(format!("Pro B32 hash router GEMM rc={rc}: {}", last_error()))
        }
    }

    pub fn bf16_plan_count() -> i32 {
        unsafe { ig_dense_lt_bf16_plan_count() }
    }

    pub fn bf16_cache_bytes() -> u64 {
        unsafe { ig_dense_lt_bf16_cache_bytes() }
    }

    /// Device numeric gate for the bf16 path over the four served shapes:
    /// conversion bit-exact, GEMM wire under 1e-4, format under 5e-3. GPU only.
    pub fn bf16_device_gate(verbose: bool) -> Result<f32, String> {
        let rc = unsafe { ig_dense_lt_bf16_device_gate(verbose as c_int) };
        let worst = unsafe { ig_dense_lt_bf16_device_gate_rel_rms() };
        if rc == OK {
            Ok(worst)
        } else {
            Err(format!(
                "ig_dense_lt_bf16_device_gate rc={rc} worst_total_rel_rms={worst}: {}",
                last_error()
            ))
        }
    }
}

/// P2-M4: Rust FFI for the trtllm-gen FP4 routed-MoE expert path.
///
/// The C ABI is `cuda/dg_trtllm_fp4.h`: a `prepare`/`launch` pair over the
/// vendored trtllm-gen cubins. Compiled only when the build script sets
/// `ig_trtllm_fp4` (`IG_TRTLLM_FP4=1`), which also builds and links
/// `libdg_trtllm_fp4.a`; with the switch unset this module does not exist and
/// the default binary carries no symbol from it.
///
/// The ABI facts are pinned as constants here because the engine asserts them
/// against the linked library at startup, so a header/manifest drift fails at
/// load instead of at the first launch.
#[cfg(all(target_os = "linux", ig_trtllm_fp4))]
pub mod trtllm_fp4 {
    //! Mirror of `models/dsv4/b200x8/ig-kernels/cuda/dg_trtllm_fp4.h`.
    #![allow(non_camel_case_types)]

    use std::ffi::{c_int, c_void};

    /// `DG_TRTLLM_FP4_ABI_VERSION`
    pub const ABI_VERSION: i32 = 1;
    /// `DG_TRTLLM_FP4_PARAM_BYTES`: the `KernelParams` block passed by value.
    pub const PARAM_BYTES: i64 = 17472;
    /// `DG_TRTLLM_FP4_MANIFEST_CONFIGS`
    pub const MANIFEST_CONFIGS: i64 = 3418;
    /// `DG_TRTLLM_FP4_CONFIG_GEMM1` (gate|up, swiGlu fused).
    pub const CONFIG_GEMM1: i64 = 1293;
    /// `DG_TRTLLM_FP4_CONFIG_GEMM2` (down).
    pub const CONFIG_GEMM2: i64 = 2742;
    /// `DG_TRTLLM_FP4_TILE_N`: the token-dim tile of both pinned tactics.
    pub const TILE_N: u32 = 8;
    /// `DG_TRTLLM_FP4_MAX_SLOTS`: the prepared-layer capacity.
    pub const MAX_SLOTS: i32 = 128;

    pub const OK: i32 = 0;
    pub const ERR_ARG: i32 = 1;
    pub const ERR_SHAPE: i32 = 2;
    pub const ERR_STATE: i32 = 3;
    pub const ERR_CUBIN: i32 = 4;
    pub const ERR_AUDIT: i32 = 5;
    pub const ERR_DEVICE: i32 = 6;

    /// Name of a return code, for the engine's refusal lines.
    pub fn rc_name(rc: i32) -> &'static str {
        match rc {
            OK => "ok",
            ERR_ARG => "arg",
            ERR_SHAPE => "shape",
            ERR_STATE => "state",
            ERR_CUBIN => "cubin",
            ERR_AUDIT => "audit",
            ERR_DEVICE => "device",
            _ => "unknown",
        }
    }

    /// `DgTrtllmFp4Shape`.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct Shape {
        pub abi_version: i32,
        pub experts: i32,
        pub hidden: i32,
        pub inter: i32,
        pub top_k: i32,
        pub rows_cap: i32,
    }

    /// `DgTrtllmFp4Role`: a STRIDED view of one role's MXFP4 slab.
    ///
    /// A view, not a copy: the DG carrier stores GEMM1's two roles interleaved
    /// in one image (`native_layout.rs::from_layouts_merged` fills
    /// `merged_gate_up`/`merged_gate_up_sf` and leaves `gate`/`up` empty), so
    /// gate's base is byte 0 of that image and up's is `rows*cols/2`, both with
    /// an expert stride of two roles. The strides make that expressible.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Role {
        pub weight: *const c_void,
        pub sf_words: *const c_void,
        pub rows: i32,
        pub cols: i32,
        pub packed_sf_k: i32,
        pub weight_expert_stride: i64,
        pub weight_row_stride: i64,
        pub sf_expert_stride: i64,
        pub sf_word_stride: i64,
        pub sf_row_stride: i64,
    }

    /// `DgTrtllmFp4Audit`: what `prepare` proved (counts and hashes only).
    ///
    /// `cubin_param_bytes` is the CUBIN's declared parameter block (from its
    /// embedded PTX) and `header_param_bytes` is this toolkit's
    /// `sizeof(KernelParams)` -- 17472/64 under CUDA 12, 17536/128 under CUDA
    /// 13, which is why they are reported separately and why the audit checks
    /// `roundUp(field_span, cubin_align) == cubin_param_bytes` instead of
    /// comparing `sizeof` to a constant.
    #[repr(C)]
    #[derive(Clone, Copy, Default, Debug)]
    pub struct Audit {
        pub param_bytes: i64,
        pub cubin_param_bytes: i64,
        pub cubin_param_align: i64,
        pub header_param_bytes: i64,
        pub field_span_bytes: i64,
        pub struct_align_bytes: i64,
        pub checks_run: i64,
        pub checks_failed: i64,
        pub fail_mask: i64,
        pub audit_stage: i64,
        pub manifest_configs: i64,
        pub config_gemm1: i64,
        pub config_gemm2: i64,
        pub plan_max_ctas: i64,
        pub plan_rows_buf: i64,
        pub plan_sf_c_bytes: i64,
        pub perm_bijection_errors: i64,
        pub perm_reference_misses: i64,
        pub sf_bijection_errors: i64,
        pub spot_rows: i64,
        pub spot_bytes: i64,
        pub spot_mismatches: i64,
        pub gemm1_weight_fnv: u64,
        pub gemm1_sf_fnv: u64,
        pub gemm2_weight_fnv: u64,
        pub gemm2_sf_fnv: u64,
    }

    extern "C" {
        fn dg_trtllm_fp4_prepare(
            slot: c_int,
            shape: *const Shape,
            gate: *const Role,
            up: *const Role,
            down: *const Role,
            audit: *mut Audit,
        ) -> c_int;
        fn dg_trtllm_fp4_launch(
            slot: c_int,
            act_f32: *const c_void,
            csr_bounds: *const c_void,
            csr_ids: *const c_void,
            csr_counts: *const c_void,
            dg_src_row: *const c_void,
            rows: u32,
            t_cap: u32,
            stream: *mut c_void,
        ) -> c_int;
        fn dg_trtllm_fp4_output() -> *const c_void;
        fn dg_trtllm_fp4_src_row() -> *const c_void;
        fn dg_trtllm_fp4_accum() -> *const c_void;
        fn dg_trtllm_fp4_rows_buf() -> u32;
        fn dg_trtllm_fp4_max_ctas() -> u32;
        fn dg_trtllm_fp4_tile_n() -> u32;
        fn dg_trtllm_fp4_rows_cap() -> i32;
        fn dg_trtllm_fp4_set_rows_cap(rows_cap: i32) -> c_int;
        fn dg_trtllm_fp4_ready() -> c_int;
        fn dg_trtllm_fp4_slots() -> c_int;
        fn dg_trtllm_fp4_release();
        fn dg_trtllm_fp4_probe(
            reference: *const c_void,
            rows: u32,
            tol_abs: f32,
            tol_rel: f32,
            reset: c_int,
            stream: *mut c_void,
        ) -> c_int;
        fn dg_trtllm_fp4_row_live_fill(rows: u32, stream: *mut c_void) -> c_int;
        fn dg_trtllm_fp4_probe_read(out: *mut i64, n: c_int) -> c_int;
        fn dg_trtllm_fp4_plan_read(out: *mut i64, n: c_int) -> c_int;
        fn dg_trtllm_fp4_table_dump(
            dg_src_row: *const c_void,
            csr_counts: *const c_void,
            experts: u32,
            rows: u32,
            stream: *mut c_void,
        ) -> c_int;
        fn dg_trtllm_fp4_table_diff(experts: u32, rows: u32, stream: *mut c_void) -> c_int;
        fn dg_trtllm_fp4_table_self(stream: *mut c_void) -> c_int;
        fn dg_trtllm_fp4_selfdot(channel: i32, out8: *mut f32, stream: *mut c_void) -> c_int;
        fn dg_trtllm_fp4_cover(reference: *const c_void, rows: u32, dim: u32) -> c_int;
        fn dg_trtllm_fp4_dump_operands(dir: *const std::os::raw::c_char, rows: u32, stream: *mut c_void) -> c_int;
        fn dg_trtllm_fp4_dump_arena(gate: *const Role, up: *const Role, down: *const Role,
                                    experts: u32, dir: *const std::os::raw::c_char) -> c_int;
        fn dg_trtllm_fp4_snap(dg_buf: *const c_void, rows: u32, stream: *mut c_void) -> c_int;
        fn dg_trtllm_fp4_snap_compare(layer: i32, stream: *mut c_void) -> c_int;
        fn dg_trtllm_fp4_selftest(verbose: c_int) -> c_int;
    }

    /// Prepare ONE layer's weights (and, on the first call, the shared
    /// workspace). Host + device work, no stream: call at load, outside any
    /// capture. `slot` is the layer index; every slot shares one shape.
    /// Returns the audit on success and the audit plus the refusal name on
    /// failure.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn prepare(slot: i32, shape: Shape, gate: Role, up: Role, down: Role) -> Result<Audit, String> {
        if !(0..MAX_SLOTS).contains(&slot) {
            return Err(format!(
                "dg_trtllm_fp4_prepare: slot={slot} outside [0, {MAX_SLOTS})"
            ));
        }
        let mut audit = Audit::default();
        let rc = unsafe { dg_trtllm_fp4_prepare(slot, &shape, &gate, &up, &down, &mut audit) };
        if rc == OK {
            Ok(audit)
        } else {
            Err(format!(
                "dg_trtllm_fp4_prepare slot={slot} rc={rc} ({}): stage={} checks={} failed={} \
                 mask=0x{:x} header_param_bytes={} field_span={} struct_align={} \
                 cubin_param_bytes={}/{} manifest={} cfg1={} cfg2={} perm_bijection={} \
                 perm_ref_misses={} spot_mismatches={}",
                rc_name(rc),
                audit.audit_stage,
                audit.checks_run,
                audit.checks_failed,
                audit.fail_mask,
                audit.header_param_bytes,
                audit.field_span_bytes,
                audit.struct_align_bytes,
                audit.cubin_param_bytes,
                audit.cubin_param_align,
                audit.manifest_configs,
                audit.config_gemm1,
                audit.config_gemm2,
                audit.perm_bijection_errors,
                audit.perm_reference_misses,
                audit.spot_mismatches
            ))
        }
    }

    /// One layer's expert chain. Launch-only (no alloc, no readback, no sync),
    /// so it is legal inside a captured region. The five pointers are device
    /// addresses: the f32 receive rows, the merged CSR's `bounds`/`ids`/
    /// `counts`, and the DG-layout source-row table the library re-indexes.
    /// `t_cap` is the stride that table was BUILT with (`dev_csr_merged`'s
    /// `t_cap`): the masked capacity on the decode arm, the prepare capacity on
    /// the prefill arm. Passing the wrong one writes rows into the wrong expert
    /// block, so the C entry refuses `rows > t_cap` and `t_cap > rows_cap`.
    #[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
    pub fn launch(
        slot: i32,
        act_f32: *const c_void,
        csr_bounds: *const c_void,
        csr_ids: *const c_void,
        csr_counts: *const c_void,
        dg_src_row: *const c_void,
        rows: u32,
        t_cap: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let rc = unsafe {
            dg_trtllm_fp4_launch(
                slot,
                act_f32,
                csr_bounds,
                csr_ids,
                csr_counts,
                dg_src_row,
                rows,
                t_cap,
                stream,
            )
        };
        if rc == OK {
            Ok(())
        } else {
            Err(format!(
                "dg_trtllm_fp4_launch slot={slot} rc={rc} ({}) rows={rows} t_cap={t_cap}",
                rc_name(rc)
            ))
        }
    }

    /// Device address of the padded bf16 output the finalize reads.
    pub fn output() -> *const c_void {
        unsafe { dg_trtllm_fp4_output() }
    }

    /// Device address of the tight-layout source-row table `[top_k, rows_cap]`.
    pub fn src_row() -> *const c_void {
        unsafe { dg_trtllm_fp4_src_row() }
    }

    /// Device address of the f32 `[rows_cap, hidden]` accumulator the gate arm
    /// finalizes into (measurement only).
    pub fn accum() -> *const c_void {
        unsafe { dg_trtllm_fp4_accum() }
    }

    pub fn rows_buf() -> u32 {
        unsafe { dg_trtllm_fp4_rows_buf() }
    }

    pub fn max_ctas() -> u32 {
        unsafe { dg_trtllm_fp4_max_ctas() }
    }

    pub fn tile_n() -> u32 {
        unsafe { dg_trtllm_fp4_tile_n() }
    }

    /// The receive-row capacity currently installed in the plan (0 before
    /// prepare). It is a high-water mark: set_rows_cap may only raise it.
    pub fn rows_cap() -> i32 {
        unsafe { dg_trtllm_fp4_rows_cap() }
    }

    /// Raise the plan's receive-row capacity (idempotent; never shrinks).
    ///
    /// The C entry reallocates only the capacity-sized group, keeps the weight
    /// images and every counter, and device-synchronises first, so the caller
    /// must be outside any capture (the engine's phase entries assert that) and
    /// at a point where no launch is in flight.
    pub fn set_rows_cap(rows_cap: i32) -> Result<(), String> {
        let rc = unsafe { dg_trtllm_fp4_set_rows_cap(rows_cap) };
        if rc == OK {
            Ok(())
        } else {
            Err(format!(
                "dg_trtllm_fp4_set_rows_cap({rows_cap}) rc={rc} ({})",
                rc_name(rc)
            ))
        }
    }

    pub fn ready() -> bool {
        unsafe { dg_trtllm_fp4_ready() == 1 }
    }

    /// Number of prepared layer slots.
    pub fn slots() -> i32 {
        unsafe { dg_trtllm_fp4_slots() }
    }

    /// Free everything `prepare` allocated.
    pub fn release() {
        unsafe { dg_trtllm_fp4_release() }
    }

    /// The probe: reduce the last launch's REAL buffers (and, when `reference`
    /// is set, compare the accumulator against the DG chain's) into the
    /// library's device counters.
    ///
    /// Graph-safe: it only launches kernels that accumulate on the device, so a
    /// captured step can carry it. [`probe_read`] does the single D2H and must
    /// be called from the step epilogue, outside every capture (the IG_PROF /
    /// AGRS drain pattern). `reset` clears the counters (first layer of a step).
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn probe(
        reference: *const c_void,
        rows: u32,
        tol_abs: f32,
        tol_rel: f32,
        reset: bool,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let rc = unsafe {
            dg_trtllm_fp4_probe(reference, rows, tol_abs, tol_rel, reset as c_int, stream)
        };
        if rc == OK {
            Ok(())
        } else {
            Err(format!("dg_trtllm_fp4_probe rc={rc} ({})", rc_name(rc)))
        }
    }

    /// Mark every row [0, rows) live for the probe (self-check only: with no
    /// plan in this process the real mask would be all zero and the probe
    /// would compare nothing). One async memset on `stream`.
    pub fn row_live_fill(rows: u32, stream: *mut c_void) -> Result<(), String> {
        let rc = unsafe { dg_trtllm_fp4_row_live_fill(rows, stream) };
        if rc == OK {
            Ok(())
        } else {
            Err(format!("dg_trtllm_fp4_row_live_fill rc={rc} ({}) rows={rows}", rc_name(rc)))
        }
    }

    /// The probe's counter slots (see the C header for the layout).
    pub const PROBE_COUNTERS: usize = 64;

    /// One device-to-host copy of the probe counters.
    pub fn probe_read() -> Result<[i64; PROBE_COUNTERS], String> {
        let mut out = [0i64; PROBE_COUNTERS];
        let rc = unsafe { dg_trtllm_fp4_probe_read(out.as_mut_ptr(), PROBE_COUNTERS as c_int) };
        if rc == OK {
            Ok(out)
        } else {
            Err(format!("dg_trtllm_fp4_probe_read rc={rc} ({})", rc_name(rc)))
        }
    }

    /// One device-to-host copy of the plan counters (12 slots): [0] routed
    /// pairs, [1]/[3] padded rows, [2] active CTAs, [4] plan calls, [5] dedup
    /// skips, [6] out-of-range source rows, [7] the `rows` the plan was built
    /// for (must equal the launch's), [8] live receive rows, [9] max CTAs.
    pub fn plan_read() -> Result<[i64; 12], String> {
        let mut out = [0i64; 12];
        let rc = unsafe { dg_trtllm_fp4_plan_read(out.as_mut_ptr(), 12) };
        if rc == OK {
            Ok(out)
        } else {
            Err(format!("dg_trtllm_fp4_plan_read rc={rc} ({})", rc_name(rc)))
        }
    }

    /// Table instrumentation (`IG_EXPERT_TRTLLM_TABLE_DUMP=1`): shadow the DG
    /// masked chain's `src_row` and the CSR counts before the plan overwrites
    /// the region, then compare the DG table (converted through the plan's own
    /// bases) element by element with the plan's. `Ok(true)` = equivalent.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn table_dump(
        dg_src_row: *const c_void,
        csr_counts: *const c_void,
        experts: u32,
        rows: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let rc = unsafe { dg_trtllm_fp4_table_dump(dg_src_row, csr_counts, experts, rows, stream) };
        if rc == OK {
            Ok(())
        } else {
            Err(format!("dg_trtllm_fp4_table_dump rc={rc} ({})", rc_name(rc)))
        }
    }

    /// Dump the ARENA role rows (`prepare`'s emit source) into `dir`.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn dump_arena(
        gate: &Role,
        up: &Role,
        down: &Role,
        experts: u32,
        dir: &std::ffi::CStr,
    ) -> Result<(), String> {
        let rc = unsafe { dg_trtllm_fp4_dump_arena(gate, up, down, experts, dir.as_ptr()) };
        if rc == OK {
            Ok(())
        } else {
            Err(format!("dg_trtllm_fp4_dump_arena rc={rc} ({})", rc_name(rc)))
        }
    }

    /// DUMP OPERANDS: write one layer's real operands in the parity layout, so the
    /// bit-exact comparison can run on engine bytes with no engine running.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn dump_operands(dir: &std::ffi::CStr, rows: u32, stream: *mut c_void) -> Result<(), String> {
        let rc = unsafe { dg_trtllm_fp4_dump_operands(dir.as_ptr(), rows, stream) };
        if rc == OK {
            Ok(())
        } else {
            Err(format!("dg_trtllm_fp4_dump_operands rc={rc} ({})", rc_name(rc)))
        }
    }

    /// SNAP: copy the DG chain's result AND our accumulator for one layer, at the
    /// only moment both are final (the start of the next layer). Two D2D copies,
    /// so it is capture-legal.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn snap(dg_buf: *const c_void, rows: u32, stream: *mut c_void) -> Result<(), String> {
        let rc = unsafe { dg_trtllm_fp4_snap(dg_buf, rows, stream) };
        if rc == OK {
            Ok(())
        } else {
            Err(format!("dg_trtllm_fp4_snap rc={rc} ({})", rc_name(rc)))
        }
    }

    /// The epilogue comparison of the two snapshots (`ds: SNAP_COMPARE ...`).
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn snap_compare(layer: i32, stream: *mut c_void) -> Result<bool, String> {
        match unsafe { dg_trtllm_fp4_snap_compare(layer, stream) } {
            0 => Ok(true),
            1 => Ok(false),
            rc => Err(format!("dg_trtllm_fp4_snap_compare rc={rc}")),
        }
    }

    /// COVER: per-side row support of the armed result against `reference`.
    /// `Ok(true)` when both finalizes wrote the same rows.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn cover(reference: *const c_void, rows: u32, dim: u32) -> Result<bool, String> {
        match unsafe { dg_trtllm_fp4_cover(reference, rows, dim) } {
            0 => Ok(true),
            1 => Ok(false),
            rc => Err(format!("dg_trtllm_fp4_cover rc={rc}")),
        }
    }

    /// GEMM1 self-dot bisect (epilogue-only: it reads back). Returns
    /// `[kernel_value, reference, raw_byte, up, gate, expert, padded_row, act_row]`.
    /// `kernel_value ~= reference` means the GEMM computes what its own inputs
    /// say (so the inputs are wrong); a difference means the plumbed layout or
    /// descriptors are.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn selfdot(channel: i32, stream: *mut c_void) -> Result<[f32; 8], String> {
        let mut out = [0f32; 8];
        let rc = unsafe { dg_trtllm_fp4_selfdot(channel, out.as_mut_ptr(), stream) };
        if rc == OK {
            Ok(out)
        } else {
            Err(format!("dg_trtllm_fp4_selfdot rc={rc} ({})", rc_name(rc)))
        }
    }

    /// Shadow the plan's own input table, output table and the CSR `ids` /
    /// `bounds` it was handed. D2D copies (graph nodes), so this runs INSIDE the
    /// captured region, right after the layer's launch -- it has to, because the
    /// DG arm of the same layer overwrites the region next.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn table_self(stream: *mut c_void) -> Result<(), String> {
        let rc = unsafe { dg_trtllm_fp4_table_self(stream) };
        if rc == OK {
            Ok(())
        } else {
            Err(format!("dg_trtllm_fp4_table_self rc={rc} ({})", rc_name(rc)))
        }
    }

    /// The element-by-element comparison, printed as `ds: TABLE_DIFF ...`.
    /// `Ok(true)` = the two tables are equivalent.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn table_diff(experts: u32, rows: u32, stream: *mut c_void) -> Result<bool, String> {
        match unsafe { dg_trtllm_fp4_table_diff(experts, rows, stream) } {
            0 => Ok(true),
            1 => Ok(false),
            rc => Err(format!("dg_trtllm_fp4_table_diff rc={rc}")),
        }
    }

    /// CPU-only self-check of the linked library (no GPU). Returns the number
    /// of failures.
    pub fn selftest(verbose: bool) -> i32 {
        unsafe { dg_trtllm_fp4_selftest(verbose as c_int) }
    }
}
