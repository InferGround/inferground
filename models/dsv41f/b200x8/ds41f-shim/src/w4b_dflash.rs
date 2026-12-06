//! w4b_dflash - safe Rust wrappers for the "dflash" operator group.
//!
//! One file per porting task: the FFI declarations and the wrappers live here,
//! so groups never edit the same source.
//!
//! Upstream modules (DeepInfer `deepinfer/model_executor/layers/tilelang_ops/cuda`):
//!   - `dflash.py::confidence_head_fused_tl(n_embed, markov_rank, has_markov_emb)`
//!     -> [`confidence_head`]
//!   - `dflash.py::dflash_input_store_tl(n_embed, hc_mult)` -> [`input_store`]
//!   - `dflash_copy.py::copy_dflash_decode_input_tl(has_driver_inputs)`
//!     -> [`copy_decode_input`]
//!
//! ABI contract: `csrc/d41f_abi_w4b_dflash.h` (read it first). Two conventions
//! shape this module:
//!
//!   - the bf16 operands travel as raw `u16` bit patterns (the same convention as
//!     the bf16 GEMM entry), so a caller never converts;
//!   - this ABI has no int64 dtype code, and upstream `seq_seeds` is `T.uint64`.
//!     The entry copies it verbatim, so [`DflashCopyFields::seq_seeds`] is a
//!     `Vec<u64>` here and a `dtype::U8` byte view with `8 * req_cnt` elements on
//!     the ABI (eight raw bytes per request).
//!
//! Every factory argument (n_embed, markov_rank, has_markov_emb, hc_mult,
//! has_driver_inputs) is a runtime scalar validated against the buffers before
//! the first write, so a rejected call writes nothing.

#![allow(dead_code)]

#[cfg(not(ds41f_shim_stub))]
use core::ffi::c_void;

#[cfg(not(ds41f_shim_stub))]
use ds41f_sys::abi::{dtype, Tensor};

#[cfg(not(ds41f_shim_stub))]
mod ffi {
    use core::ffi::c_void;

    use ds41f_sys::abi::Tensor;

    extern "C" {
        pub fn d41f_dflash_confidence_head(
            x0: *const Tensor,
            x1: *const Tensor,
            weight: *const Tensor,
            out: *mut Tensor,
            n_embed: i32,
            markov_rank: i32,
            has_markov_emb: i32,
            temp: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn d41f_dflash_confidence_head_ref(
            x0: *const Tensor,
            x1: *const Tensor,
            weight: *const Tensor,
            out: *mut Tensor,
            n_embed: i32,
            markov_rank: i32,
            has_markov_emb: i32,
            temp: f32,
            stream: *mut c_void,
        ) -> i32;

        pub fn d41f_dflash_input_store(
            x: *const Tensor,
            out: *mut Tensor,
            n_embed: i32,
            hc_mult: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn d41f_dflash_input_store_ref(
            x: *const Tensor,
            out: *mut Tensor,
            n_embed: i32,
            hc_mult: i32,
            stream: *mut c_void,
        ) -> i32;

        #[allow(clippy::too_many_arguments)]
        pub fn d41f_dflash_copy_decode_input(
            src_first_token_positions: *const Tensor,
            src_last_valid_offset: *const Tensor,
            src_golden_tokens: *const Tensor,
            src_sample_positions: *const Tensor,
            src_temperatures: *const Tensor,
            src_top_ps: *const Tensor,
            src_top_ks: *const Tensor,
            src_seq_seeds: *const Tensor,
            src_mtp_info_write_slots: *const Tensor,
            padding_first_token_positions: *const Tensor,
            padding_last_valid_offset: *const Tensor,
            padding_golden_tokens: *const Tensor,
            padding_sample_positions: *const Tensor,
            padding_temperatures: *const Tensor,
            padding_top_ps: *const Tensor,
            padding_top_ks: *const Tensor,
            padding_seq_seeds: *const Tensor,
            padding_mtp_info_write_slots: *const Tensor,
            dst_first_token_positions: *mut Tensor,
            dst_last_valid_offset: *mut Tensor,
            dst_golden_tokens: *mut Tensor,
            dst_sample_positions: *mut Tensor,
            dst_temperatures: *mut Tensor,
            dst_top_ps: *mut Tensor,
            dst_top_ks: *mut Tensor,
            dst_seq_seeds: *mut Tensor,
            dst_mtp_info_write_slots: *mut Tensor,
            has_driver_inputs: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn d41f_dflash_copy_decode_input_ref(
            src_first_token_positions: *const Tensor,
            src_last_valid_offset: *const Tensor,
            src_golden_tokens: *const Tensor,
            src_sample_positions: *const Tensor,
            src_temperatures: *const Tensor,
            src_top_ps: *const Tensor,
            src_top_ks: *const Tensor,
            src_seq_seeds: *const Tensor,
            src_mtp_info_write_slots: *const Tensor,
            padding_first_token_positions: *const Tensor,
            padding_last_valid_offset: *const Tensor,
            padding_golden_tokens: *const Tensor,
            padding_sample_positions: *const Tensor,
            padding_temperatures: *const Tensor,
            padding_top_ps: *const Tensor,
            padding_top_ks: *const Tensor,
            padding_seq_seeds: *const Tensor,
            padding_mtp_info_write_slots: *const Tensor,
            dst_first_token_positions: *mut Tensor,
            dst_last_valid_offset: *mut Tensor,
            dst_golden_tokens: *mut Tensor,
            dst_sample_positions: *mut Tensor,
            dst_temperatures: *mut Tensor,
            dst_top_ps: *mut Tensor,
            dst_top_ks: *mut Tensor,
            dst_seq_seeds: *mut Tensor,
            dst_mtp_info_write_slots: *mut Tensor,
            has_driver_inputs: i32,
            stream: *mut c_void,
        ) -> i32;
    }


    /// The dispatching entry: the compiled TileLang launcher in a CUDA build,
    /// the host oracle everywhere else (the weak definition in
    /// w4b_dflash_ops.cpp).
    #[cfg(all(ds41f_cuda_ops, not(test)))]
    pub use self::d41f_dflash_confidence_head as entry_confidence_head;
    #[cfg(any(not(ds41f_cuda_ops), test))]
    pub use self::d41f_dflash_confidence_head_ref as entry_confidence_head;
    #[cfg(all(ds41f_cuda_ops, not(test)))]
    pub use self::d41f_dflash_input_store as entry_input_store;
    #[cfg(any(not(ds41f_cuda_ops), test))]
    pub use self::d41f_dflash_input_store_ref as entry_input_store;
    #[cfg(all(ds41f_cuda_ops, not(test)))]
    pub use self::d41f_dflash_copy_decode_input as entry_copy_decode_input;
    #[cfg(any(not(ds41f_cuda_ops), test))]
    pub use self::d41f_dflash_copy_decode_input_ref as entry_copy_decode_input;
}

/// `sigmoid(clamp((x0 . w0 + x1 . w1) / temp, -60, 60))` for every row.
///
/// `x0` is the storage of the `(n, n_embed)` bf16 hidden operand: rows are
/// `x0_hidden_stride` elements apart (a multiple of 8, upstream
/// `T.assume(hidden_stride % 8 == 0)`), and everything between `n_embed` and the
/// pad is never read. `n` is `x0.len() / x0_hidden_stride`.
///
/// `x1` is the dense `(n, markov_rank)` bf16 markov operand, required exactly
/// when `has_markov_emb` is set; when it is clear the wrapper passes no operand
/// at all (the ABI tensor is optional there). `weight` is the flat
/// `n_embed + markov_rank` bf16 vector: the markov block starts at `n_embed`.
///
/// `out` is a strided f32 column: element `row * out_stride` is written, so `out`
/// may be a view into a longer buffer (upstream allocates `torch.empty(n * 7)[::7]`
/// and only reads back the column). `temp` must be finite and positive.
#[allow(clippy::too_many_arguments)]
pub fn confidence_head(
    x0: &[u16],
    x0_hidden_stride: usize,
    x1: Option<&[u16]>,
    weight: &[u16],
    out: &mut [f32],
    out_stride: usize,
    n_embed: usize,
    markov_rank: usize,
    has_markov_emb: bool,
    temp: f32,
) -> Result<(), String> {
    if n_embed == 0 {
        return Err("n_embed must be positive".to_string());
    }
    if has_markov_emb && markov_rank == 0 {
        return Err("has_markov_emb requires markov_rank >= 1".to_string());
    }
    if n_embed > i32::MAX as usize || markov_rank > i32::MAX as usize {
        return Err("n_embed and markov_rank must fit in i32".to_string());
    }
    if x0_hidden_stride < n_embed {
        return Err("x0_hidden_stride must be at least n_embed".to_string());
    }
    if !x0_hidden_stride.is_multiple_of(8) {
        return Err("x0_hidden_stride must be a multiple of 8".to_string());
    }
    if x0.is_empty() || !x0.len().is_multiple_of(x0_hidden_stride) {
        return Err("x0 must hold a whole number of x0_hidden_stride rows".to_string());
    }
    let n = x0.len() / x0_hidden_stride;
    let weight_len = n_embed
        .checked_add(markov_rank)
        .ok_or("n_embed + markov_rank overflows usize")?;
    if weight.len() != weight_len {
        return Err(format!(
            "weight must hold n_embed + markov_rank = {weight_len} elements, got {}",
            weight.len()
        ));
    }
    if out_stride == 0 {
        return Err("out_stride must be positive".to_string());
    }
    let out_len = (n - 1)
        .checked_mul(out_stride)
        .and_then(|value| value.checked_add(1))
        .ok_or("out extent overflows usize")?;
    if out.len() < out_len {
        return Err(format!(
            "out must hold at least (n - 1) * out_stride + 1 = {out_len} elements, got {}",
            out.len()
        ));
    }
    let x1_view = if has_markov_emb {
        let rows = n.checked_mul(markov_rank).ok_or("x1 extent overflows usize")?;
        match x1 {
            Some(buffer) if buffer.len() == rows => Some(buffer),
            Some(buffer) => {
                return Err(format!(
                    "x1 must hold n * markov_rank = {rows} elements, got {}",
                    buffer.len()
                ))
            }
            None => return Err("has_markov_emb requires an x1 operand".to_string()),
        }
    } else {
        None
    };

    #[cfg(not(ds41f_shim_stub))]
    {
        let t_x0 = Tensor {
            data: x0.as_ptr() as *mut c_void,
            shape: [n as i64, n_embed as i64, 0, 0],
            stride: [x0_hidden_stride as i64, 1, 0, 0],
            ndim: 2,
            dtype: dtype::BF16,
        };
        let t_x1 = x1_view.map(|buffer| {
            Tensor::contiguous_2d(
                buffer.as_ptr() as *mut c_void,
                n as i64,
                markov_rank as i64,
                dtype::BF16,
            )
        });
        let x1_ptr = t_x1
            .as_ref()
            .map_or(core::ptr::null(), |tensor| tensor as *const Tensor);
        let t_weight = Tensor::contiguous_1d(
            weight.as_ptr() as *mut c_void,
            weight_len as i64,
            dtype::BF16,
        );
        let mut t_out = Tensor {
            data: out.as_mut_ptr() as *mut c_void,
            shape: [n as i64, 0, 0, 0],
            stride: [out_stride as i64, 0, 0, 0],
            ndim: 1,
            dtype: dtype::F32,
        };
        // SAFETY: every descriptor points at a live Rust buffer for the whole
        // call; the shim reads the three operands and writes only the elements of
        // `out` described above.
        let code = unsafe {
            ffi::entry_confidence_head(
                &t_x0,
                x1_ptr,
                &t_weight,
                &mut t_out,
                n_embed as i32,
                markov_rank as i32,
                if has_markov_emb { 1 } else { 0 },
                temp,
                crate::stream::entry_or_refuse("entry_confidence_head"),
            )
        };
        crate::status_result(code)
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (x0, x1, weight, out, temp, x0_hidden_stride, out_stride);
        Err("shim not built".to_string())
    }
}

/// Mean-reduce over the `hc_mult` head axis and store into a strided row-major
/// `out`.
///
/// `x` is the dense storage of the `(n, hc_mult, n_embed)` bf16 operand
/// (`n = x.len() / (hc_mult * n_embed)`). `out` is `(n, n_embed)` bf16 with a row
/// stride of `out_stride` elements (`>= n_embed`, a multiple of 4); only the
/// first `n_embed` columns of every row are written, so a longer buffer keeps its
/// tail. With `hc_mult == 1` the call is a bit-exact copy; otherwise it is
/// `bf16((1 / hc_mult) * sum_j f32(x[r, j, c]))` with the f32 sum taken in
/// ascending `j`.
pub fn input_store(
    x: &[u16],
    out: &mut [u16],
    n_embed: usize,
    hc_mult: usize,
    out_stride: usize,
) -> Result<(), String> {
    if n_embed == 0 || hc_mult == 0 {
        return Err("n_embed and hc_mult must be positive".to_string());
    }
    if n_embed > i32::MAX as usize || hc_mult > i32::MAX as usize {
        return Err("n_embed and hc_mult must fit in i32".to_string());
    }
    let row = hc_mult
        .checked_mul(n_embed)
        .ok_or("x row extent overflows usize")?;
    if x.is_empty() || !x.len().is_multiple_of(row) {
        return Err("x must hold a whole number of (hc_mult, n_embed) rows".to_string());
    }
    let n = x.len() / row;
    if out_stride < n_embed {
        return Err("out_stride must be at least n_embed".to_string());
    }
    if !out_stride.is_multiple_of(4) {
        return Err("out_stride must be a multiple of 4".to_string());
    }
    let out_len = (n - 1)
        .checked_mul(out_stride)
        .and_then(|value| value.checked_add(n_embed))
        .ok_or("out extent overflows usize")?;
    if out.len() < out_len {
        return Err(format!(
            "out must hold at least (n - 1) * out_stride + n_embed = {out_len} elements, got {}",
            out.len()
        ));
    }

    #[cfg(not(ds41f_shim_stub))]
    {
        let t_x = Tensor::contiguous(
            x.as_ptr() as *mut c_void,
            &[n as i64, hc_mult as i64, n_embed as i64],
            dtype::BF16,
        );
        let mut t_out = Tensor {
            data: out.as_mut_ptr() as *mut c_void,
            shape: [n as i64, n_embed as i64, 0, 0],
            stride: [out_stride as i64, 1, 0, 0],
            ndim: 2,
            dtype: dtype::BF16,
        };
        // SAFETY: both descriptors point at live Rust buffers for the whole call;
        // the shim reads `x` and writes the first n_embed columns of every `out`
        // row.
        let code = unsafe {
            ffi::entry_input_store(
                &t_x,
                &mut t_out,
                n_embed as i32,
                hc_mult as i32,
                crate::stream::entry_or_refuse("entry_input_store"),
            )
        };
        crate::status_result(code)
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (x, out, n_embed, hc_mult, out_stride);
        Err("shim not built".to_string())
    }
}

/// The nine per-request arrays of one DFlash decode-input group, in upstream
/// order. Every field of a group holds one element per request (one `u64` for
/// `seq_seeds`), and a group's fields share that request count.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DflashCopyFields {
    pub first_token_positions: Vec<i32>,
    pub last_valid_offset: Vec<i32>,
    pub golden_tokens: Vec<i32>,
    pub sample_positions: Vec<i32>,
    pub temperatures: Vec<f32>,
    pub top_ps: Vec<f32>,
    pub top_ks: Vec<i32>,
    pub seq_seeds: Vec<u64>,
    pub mtp_info_write_slots: Vec<i32>,
}

impl DflashCopyFields {
    fn len(&self) -> usize {
        self.first_token_positions.len()
    }

    /// Every field after `first_token_positions` must share its length.
    fn uniform(&self, rows: usize) -> Result<(), String> {
        let lengths = [
            ("last_valid_offset", self.last_valid_offset.len()),
            ("golden_tokens", self.golden_tokens.len()),
            ("sample_positions", self.sample_positions.len()),
            ("temperatures", self.temperatures.len()),
            ("top_ps", self.top_ps.len()),
            ("top_ks", self.top_ks.len()),
            ("seq_seeds", self.seq_seeds.len()),
            ("mtp_info_write_slots", self.mtp_info_write_slots.len()),
        ];
        for (name, len) in lengths {
            if len != rows {
                return Err(format!(
                    "{name} has {len} elements but first_token_positions has {rows}"
                ));
            }
        }
        Ok(())
    }
}

/// Fills the decode graph's per-request inputs: destination rows
/// `[0, src.len())` come from `src`, the rest from the head of `padding`.
///
/// With `has_driver_inputs` the eight fields after `first_token_positions` are
/// copied as well; without it only `first_token_positions` is touched (the
/// follower ranks receive the rest from the driver inside the graph), so the
/// other fields and the whole `padding` group may be left empty.
///
/// `dst` keeps its request count and is written in place. The tail rows need
/// `padding.len() >= dst.len() - src.len()`; a longer padding group is normal
/// (upstream passes the full-size padding input).
pub fn copy_decode_input(
    src: &DflashCopyFields,
    padding: &DflashCopyFields,
    dst: &mut DflashCopyFields,
    has_driver_inputs: bool,
) -> Result<(), String> {
    let src_cnt = src.len();
    let dst_cnt = dst.len();
    if src_cnt == 0 {
        return Err("src.first_token_positions must not be empty".to_string());
    }
    if dst_cnt == 0 {
        return Err("dst.first_token_positions must not be empty".to_string());
    }
    let tail = dst_cnt.saturating_sub(src_cnt);
    if tail > 0 && padding.len() < tail {
        return Err(format!(
            "dst needs {tail} padding rows but padding has {}",
            padding.len()
        ));
    }
    if has_driver_inputs {
        src.uniform(src_cnt)?;
        dst.uniform(dst_cnt)?;
        if tail > 0 {
            padding.uniform(padding.len())?;
        }
    }

    #[cfg(not(ds41f_shim_stub))]
    {
        let used = if has_driver_inputs { 9 } else { 1 };
        let mut src_t: [Option<Tensor>; 9] = [None; 9];
        let mut padding_t: [Option<Tensor>; 9] = [None; 9];
        let mut dst_t: [Option<Tensor>; 9] = [None; 9];

        src_t[0] = Some(Tensor::contiguous_1d(
            src.first_token_positions.as_ptr() as *mut c_void,
            src_cnt as i64,
            dtype::I32,
        ));
        dst_t[0] = Some(Tensor::contiguous_1d(
            dst.first_token_positions.as_mut_ptr().cast(),
            dst_cnt as i64,
            dtype::I32,
        ));
        if tail > 0 {
            padding_t[0] = Some(Tensor::contiguous_1d(
                padding.first_token_positions.as_ptr() as *mut c_void,
                padding.len() as i64,
                dtype::I32,
            ));
        }
        if used > 1 {
            src_t[1] = Some(Tensor::contiguous_1d(
                src.last_valid_offset.as_ptr() as *mut c_void,
                src_cnt as i64,
                dtype::I32,
            ));
            src_t[2] = Some(Tensor::contiguous_1d(
                src.golden_tokens.as_ptr() as *mut c_void,
                src_cnt as i64,
                dtype::I32,
            ));
            src_t[3] = Some(Tensor::contiguous_1d(
                src.sample_positions.as_ptr() as *mut c_void,
                src_cnt as i64,
                dtype::I32,
            ));
            src_t[4] = Some(Tensor::contiguous_1d(
                src.temperatures.as_ptr() as *mut c_void,
                src_cnt as i64,
                dtype::F32,
            ));
            src_t[5] = Some(Tensor::contiguous_1d(
                src.top_ps.as_ptr() as *mut c_void,
                src_cnt as i64,
                dtype::F32,
            ));
            src_t[6] = Some(Tensor::contiguous_1d(
                src.top_ks.as_ptr() as *mut c_void,
                src_cnt as i64,
                dtype::I32,
            ));
            // The u64 seed is copied verbatim, so it crosses as a byte view.
            src_t[7] = Some(Tensor::contiguous_1d(
                src.seq_seeds.as_ptr() as *mut c_void,
                (src_cnt * 8) as i64,
                dtype::U8,
            ));
            src_t[8] = Some(Tensor::contiguous_1d(
                src.mtp_info_write_slots.as_ptr() as *mut c_void,
                src_cnt as i64,
                dtype::I32,
            ));

            dst_t[1] = Some(Tensor::contiguous_1d(
                dst.last_valid_offset.as_mut_ptr().cast(),
                dst_cnt as i64,
                dtype::I32,
            ));
            dst_t[2] = Some(Tensor::contiguous_1d(
                dst.golden_tokens.as_mut_ptr().cast(),
                dst_cnt as i64,
                dtype::I32,
            ));
            dst_t[3] = Some(Tensor::contiguous_1d(
                dst.sample_positions.as_mut_ptr().cast(),
                dst_cnt as i64,
                dtype::I32,
            ));
            dst_t[4] = Some(Tensor::contiguous_1d(
                dst.temperatures.as_mut_ptr().cast(),
                dst_cnt as i64,
                dtype::F32,
            ));
            dst_t[5] = Some(Tensor::contiguous_1d(
                dst.top_ps.as_mut_ptr().cast(),
                dst_cnt as i64,
                dtype::F32,
            ));
            dst_t[6] = Some(Tensor::contiguous_1d(
                dst.top_ks.as_mut_ptr().cast(),
                dst_cnt as i64,
                dtype::I32,
            ));
            dst_t[7] = Some(Tensor::contiguous_1d(
                dst.seq_seeds.as_mut_ptr() as *mut c_void,
                (dst_cnt * 8) as i64,
                dtype::U8,
            ));
            dst_t[8] = Some(Tensor::contiguous_1d(
                dst.mtp_info_write_slots.as_mut_ptr().cast(),
                dst_cnt as i64,
                dtype::I32,
            ));

            if tail > 0 {
                padding_t[1] = Some(Tensor::contiguous_1d(
                    padding.last_valid_offset.as_ptr() as *mut c_void,
                    padding.len() as i64,
                    dtype::I32,
                ));
                padding_t[2] = Some(Tensor::contiguous_1d(
                    padding.golden_tokens.as_ptr() as *mut c_void,
                    padding.len() as i64,
                    dtype::I32,
                ));
                padding_t[3] = Some(Tensor::contiguous_1d(
                    padding.sample_positions.as_ptr() as *mut c_void,
                    padding.len() as i64,
                    dtype::I32,
                ));
                padding_t[4] = Some(Tensor::contiguous_1d(
                    padding.temperatures.as_ptr() as *mut c_void,
                    padding.len() as i64,
                    dtype::F32,
                ));
                padding_t[5] = Some(Tensor::contiguous_1d(
                    padding.top_ps.as_ptr() as *mut c_void,
                    padding.len() as i64,
                    dtype::F32,
                ));
                padding_t[6] = Some(Tensor::contiguous_1d(
                    padding.top_ks.as_ptr() as *mut c_void,
                    padding.len() as i64,
                    dtype::I32,
                ));
                padding_t[7] = Some(Tensor::contiguous_1d(
                    padding.seq_seeds.as_ptr() as *mut c_void,
                    (padding.len() * 8) as i64,
                    dtype::U8,
                ));
                padding_t[8] = Some(Tensor::contiguous_1d(
                    padding.mtp_info_write_slots.as_ptr() as *mut c_void,
                    padding.len() as i64,
                    dtype::I32,
                ));
            }
        }

        let src_ptr = |index: usize| {
            src_t[index]
                .as_ref()
                .map_or(core::ptr::null(), |tensor| tensor as *const Tensor)
        };
        let padding_ptr = |index: usize| {
            padding_t[index]
                .as_ref()
                .map_or(core::ptr::null(), |tensor| tensor as *const Tensor)
        };
        let mut dst_ptr = [core::ptr::null_mut::<Tensor>(); 9];
        for (index, slot) in dst_t.iter_mut().enumerate() {
            dst_ptr[index] = slot
                .as_mut()
                .map_or(core::ptr::null_mut(), |tensor| tensor as *mut Tensor);
        }
        // SAFETY: every non-null descriptor points at a live Rust buffer for the
        // whole call; unused fields (and the padding group when there is no tail)
        // are null and the shim does not touch them.
        let code = unsafe {
            ffi::entry_copy_decode_input(
                src_ptr(0),
                src_ptr(1),
                src_ptr(2),
                src_ptr(3),
                src_ptr(4),
                src_ptr(5),
                src_ptr(6),
                src_ptr(7),
                src_ptr(8),
                padding_ptr(0),
                padding_ptr(1),
                padding_ptr(2),
                padding_ptr(3),
                padding_ptr(4),
                padding_ptr(5),
                padding_ptr(6),
                padding_ptr(7),
                padding_ptr(8),
                dst_ptr[0],
                dst_ptr[1],
                dst_ptr[2],
                dst_ptr[3],
                dst_ptr[4],
                dst_ptr[5],
                dst_ptr[6],
                dst_ptr[7],
                dst_ptr[8],
                if has_driver_inputs { 1 } else { 0 },
                crate::stream::entry_or_refuse("entry_copy_decode_input"),
            )
        };
        crate::status_result(code)
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (src, padding, dst, has_driver_inputs);
        Err("shim not built".to_string())
    }
}

#[cfg(all(test, not(ds41f_shim_stub)))]
mod tests {
    use super::*;
    use crate::last_error;
    use ds41f_sys::abi::status;

    /// bf16 bit pattern of a value that is exactly representable in bf16.
    fn bf16(value: f32) -> u16 {
        let bits = value.to_bits();
        assert_eq!(
            bits & 0xFFFF,
            0,
            "{value} is not exactly representable in bf16"
        );
        (bits >> 16) as u16
    }

    fn sigmoid(value: f64) -> f64 {
        1.0 / (1.0 + (-value).exp())
    }

    const NAN_BF16: u16 = 0x7E00;
    const OUT_SENTINEL: f32 = 12345.0;

    /// Confidence-head storage with a row pad: `n` rows of `hidden_stride`
    /// elements, the live columns filled from `values` and every pad element a
    /// bf16 NaN, so a padded read poisons the sum.
    fn padded_x0(values: &[&[f32]], hidden_stride: usize) -> Vec<u16> {
        let mut buffer = vec![NAN_BF16; values.len() * hidden_stride];
        for (row, line) in values.iter().enumerate() {
            for (col, value) in line.iter().enumerate() {
                buffer[row * hidden_stride + col] = bf16(*value);
            }
        }
        buffer
    }

    fn i32_tensor(buffer: &mut [i32], rows: i64) -> Tensor {
        Tensor::contiguous_1d(buffer.as_mut_ptr().cast(), rows, dtype::I32)
    }

    fn f32_tensor(buffer: &mut [f32], rows: i64) -> Tensor {
        Tensor::contiguous_1d(buffer.as_mut_ptr().cast(), rows, dtype::F32)
    }

    /// The byte view of a u64 seed array, as the ABI carries it.
    fn seed_tensor(buffer: &mut [u64]) -> Tensor {
        Tensor::contiguous_1d(buffer.as_mut_ptr() as *mut c_void, buffer.len() as i64 * 8, dtype::U8)
    }

    #[test]
    fn confidence_head_matches_the_formula_on_every_element() {
        // n = 3 rows, n_embed = 8 live columns, hidden_stride = 24 (pad 16).
        const N_EMBED: usize = 8;
        const HIDDEN_STRIDE: usize = 24;
        const OUT_STRIDE: usize = 7;
        let x0 = padded_x0(&[&[1.0; 8][..], &[2.0; 8][..], &[3.0; 8][..]], HIDDEN_STRIDE);
        let weight_f = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let weight: Vec<u16> = weight_f.iter().map(|value| bf16(*value)).collect();
        // (n - 1) * out_stride + 1 == 15 elements are addressed; the buffer is a
        // longer strided view, like the upstream `torch.empty(n * 7)[::7]`.
        let mut out = vec![OUT_SENTINEL; 22];
        confidence_head(
            &x0,
            HIDDEN_STRIDE,
            None,
            &weight,
            &mut out,
            OUT_STRIDE,
            N_EMBED,
            0,
            false,
            36.0,
        )
        .expect("confidence head");

        let dot = weight_f.iter().sum::<f32>();
        for row in 0..3 {
            let scaled = f64::from(((row + 1) as f32) * dot / 36.0);
            let expected = sigmoid(scaled) as f32;
            let actual = out[row * OUT_STRIDE];
            assert!(
                (actual - expected).abs() < 1e-6,
                "row {row}: expected {expected}, got {actual}"
            );
        }
        // Only the strided column is written: the gaps and the tail keep their
        // sentinel, so a dense store (or a wrong out_stride) is visible.
        for (index, value) in out.iter().enumerate() {
            if index % OUT_STRIDE != 0 {
                assert_eq!(
                    *value, OUT_SENTINEL,
                    "out[{index}] was written outside the strided column"
                );
            }
        }
        assert_eq!(out[21], OUT_SENTINEL, "out[21] is outside the column");
        // The pad is never read: it is still a NaN payload everywhere.
        for row in 0..3 {
            for col in N_EMBED..HIDDEN_STRIDE {
                assert_eq!(
                    x0[row * HIDDEN_STRIDE + col],
                    NAN_BF16,
                    "x0 row {row} pad column {col} was read or written"
                );
            }
        }
    }

    #[test]
    fn confidence_head_adds_the_markov_block_at_weight_offset_n_embed() {
        // n = 2, n_embed = 4, markov_rank = 3, hidden_stride = 8.
        const N_EMBED: usize = 4;
        const MARKOV_RANK: usize = 3;
        let x0 = padded_x0(&[&[1.0; 4][..], &[1.0; 4][..]], 8);
        // weight[0..4] feeds x0, weight[4..7] feeds x1. A kernel that read the
        // markov block at offset 0 would add 1 * (1 + 2 + 3) = 6 instead of the
        // column sums below.
        let weight_f = [1.0f32, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0];
        let weight: Vec<u16> = weight_f.iter().map(|value| bf16(*value)).collect();
        let x1_f = [&[1.0f32, 1.0, 1.0][..], &[2.0, 2.0, 2.0][..]];
        let x1: Vec<u16> = x1_f
            .iter()
            .flat_map(|row| row.iter().map(|value| bf16(*value)))
            .collect();

        let mut out = vec![OUT_SENTINEL; 2];
        confidence_head(
            &x0,
            8,
            Some(&x1),
            &weight,
            &mut out,
            1,
            N_EMBED,
            MARKOV_RANK,
            true,
            2.0,
        )
        .expect("confidence head with the markov operand");

        // row 0: (4 + 1*(1+2+3)) / 2 = 5;  row 1: (4 + 2*(1+2+3)) / 2 = 8.
        assert!(
            (out[0] - sigmoid(5.0) as f32).abs() < 1e-6,
            "row 0: got {}",
            out[0]
        );
        assert!(
            (out[1] - sigmoid(8.0) as f32).abs() < 1e-6,
            "row 1: got {}",
            out[1]
        );

        // The same buffers without the markov operand: acc = 4, temp 2 -> 2.
        let mut plain = vec![OUT_SENTINEL; 2];
        confidence_head(
            &x0,
            8,
            None,
            &weight,
            &mut plain,
            1,
            N_EMBED,
            MARKOV_RANK,
            false,
            2.0,
        )
        .expect("confidence head without the markov operand");
        for (row, value) in plain.iter().enumerate() {
            assert!(
                (value - sigmoid(2.0) as f32).abs() < 1e-6,
                "row {row}: got {value}"
            );
        }
    }

    #[test]
    fn confidence_head_clamps_the_scaled_logit() {
        // n_embed 1 with weight 1: acc is the hidden value and temp is 1.
        let x0 = padded_x0(&[&[-1000.0][..], &[1.0][..]], 8);
        let weight = [bf16(1.0)];
        let mut out = vec![OUT_SENTINEL; 2];
        confidence_head(&x0, 8, None, &weight, &mut out, 1, 1, 0, false, 1.0).expect("clamp");

        // Without the -60 floor the sigmoid saturates to 1.0 here; with it the
        // value is 1 / (1 + exp(60)).
        assert!(
            out[0] > 0.0 && out[0] < 1e-25,
            "the -60 floor is missing: {}",
            out[0]
        );
        assert!(
            (out[1] - sigmoid(1.0) as f32).abs() < 1e-6,
            "row 1: got {}",
            out[1]
        );
    }

    #[test]
    fn confidence_head_rejects_a_misaligned_row_stride() {
        let x0 = padded_x0(&[&[1.0; 8][..]], 12); // 12 % 8 == 4
        let weight = vec![bf16(1.0); 8];
        let mut out = vec![OUT_SENTINEL; 4];
        let error = confidence_head(&x0, 12, None, &weight, &mut out, 1, 8, 0, false, 1.0)
            .expect_err("a row stride that is not a multiple of 8 must be refused");
        assert!(error.contains("multiple of 8"), "unexpected error: {error}");
        assert!(out.iter().all(|value| *value == OUT_SENTINEL));
    }

    #[test]
    fn confidence_head_rejects_a_bad_operand_or_scalar() {
        let x0 = padded_x0(&[&[1.0; 4][..]], 8);
        let weight = vec![bf16(1.0); 4];
        let mut out = vec![OUT_SENTINEL; 1];
        // A weight that is too short for n_embed columns.
        let short = vec![bf16(1.0); 3];
        assert!(confidence_head(&x0, 8, None, &short, &mut out, 1, 4, 0, false, 1.0).is_err());
        // markov enabled without the operand (the weight is long enough here).
        let long = vec![bf16(1.0); 6];
        let error = confidence_head(&x0, 8, None, &long, &mut out, 1, 4, 2, true, 1.0)
            .expect_err("markov without an operand must be refused");
        assert!(error.contains("x1"), "unexpected error: {error}");
        // A temperature that cannot be a sigmoid temperature.
        for temp in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
            let error = confidence_head(&x0, 8, None, &weight, &mut out, 1, 4, 0, false, temp)
                .expect_err("a non-positive or non-finite temperature must be refused");
            assert!(error.contains("temp"), "unexpected error for {temp}: {error}");
        }
        // A strided column that does not fit the buffer.
        let mut tiny = Vec::new();
        assert!(confidence_head(&x0, 8, None, &weight, &mut tiny, 7, 4, 0, false, 1.0).is_err());
        assert!(out.iter().all(|value| *value == OUT_SENTINEL));
    }

    #[test]
    fn input_store_copies_when_hc_mult_is_one() {
        // n_embed 5 is below the 1024-wide store tile, so the tail predicate is
        // on: columns 5..7 of every row (the row pad) must stay untouched.
        const N_EMBED: usize = 5;
        const OUT_STRIDE: usize = 8;
        let values: Vec<f32> = (0..3 * N_EMBED).map(|index| (index + 1) as f32).collect();
        let x: Vec<u16> = values.iter().map(|value| bf16(*value)).collect();
        let mut out = vec![NAN_BF16; 3 * OUT_STRIDE];
        input_store(&x, &mut out, N_EMBED, 1, OUT_STRIDE).expect("input store");

        for row in 0..3 {
            for col in 0..N_EMBED {
                assert_eq!(
                    out[row * OUT_STRIDE + col],
                    x[row * N_EMBED + col],
                    "row {row} column {col} is not a bit copy"
                );
            }
            for col in N_EMBED..OUT_STRIDE {
                assert_eq!(
                    out[row * OUT_STRIDE + col],
                    NAN_BF16,
                    "row {row} pad column {col} was written"
                );
            }
        }
    }

    #[test]
    fn input_store_averages_the_heads_and_rounds_half_to_even() {
        const N_EMBED: usize = 4;
        // Row 0 makes a rounding decision in every column:
        //   col 0: mean(1.0078125, 1.015625) = 1.01171875 is exactly halfway
        //          between two bf16 values, and round-half-to-even picks
        //          1.015625 (truncation would give 1.0078125);
        //   col 1: mean(1, 1) = 1;  col 2: mean(3, 5) = 4;  col 3: mean(0.5, 1.5).
        let head0 = [1.0078125f32, 1.0, 3.0, 0.5];
        let head1 = [1.015625f32, 1.0, 5.0, 1.5];
        // Row 1 is distinct per column, so a mean over the wrong axis is visible.
        let head2 = [1.0f32, 2.0, 3.0, 4.0];
        let head3 = [5.0f32, 6.0, 7.0, 8.0];
        let x: Vec<u16> = [head0, head1, head2, head3]
            .iter()
            .flat_map(|head| head.iter().map(|value| bf16(*value)))
            .collect();
        let mut out = vec![NAN_BF16; 2 * N_EMBED];
        input_store(&x, &mut out, N_EMBED, 2, N_EMBED).expect("input store");

        let expected = [
            bf16(1.015625),
            bf16(1.0),
            bf16(4.0),
            bf16(1.0),
            bf16(3.0),
            bf16(4.0),
            bf16(5.0),
            bf16(6.0),
        ];
        assert_eq!(&out[..], &expected[..]);
    }

    #[test]
    fn input_store_rejects_a_foreign_layout() {
        let x = vec![NAN_BF16; 16]; // two (hc_mult=2, n_embed=4) rows
        let mut out = vec![NAN_BF16; 8];
        // The control case: 12 elements are the two rows of (2, 4) at stride 8.
        assert!(input_store(&x, &mut [NAN_BF16; 12], 4, 2, 8).is_ok());
        // out_stride 6 is not a multiple of 4.
        let error = input_store(&x, &mut out, 4, 2, 6).expect_err("stride 6 must be refused");
        assert!(error.contains("multiple of 4"), "unexpected error: {error}");
        // A row stride below n_embed overlaps the rows.
        assert!(input_store(&x, &mut out, 4, 2, 2).is_err());
        // hc_mult 0 and a buffer that is not a whole number of rows.
        assert!(input_store(&x, &mut out, 4, 0, 8).is_err());
        assert!(input_store(&x[..7], &mut out, 4, 2, 8).is_err());
        // An output shorter than (n - 1) * out_stride + n_embed.
        assert!(input_store(&x, &mut out[..7], 4, 2, 8).is_err());
        assert!(out.iter().all(|bits| *bits == NAN_BF16));
    }

    /// Nine per-request arrays with a distinct value in every field, so a field
    /// swap (temperatures <-> top_ps, sample_positions <-> top_ks) and a 4-byte
    /// seed copy are both visible.
    fn copy_group(base: i32, rows: usize) -> DflashCopyFields {
        let seed = 0xA5A5_0000_0000_0000u64 | (base as u64);
        DflashCopyFields {
            first_token_positions: (0..rows).map(|index| base + index as i32).collect(),
            last_valid_offset: (0..rows).map(|index| base + 100 + index as i32).collect(),
            golden_tokens: (0..rows).map(|index| base + 200 + index as i32).collect(),
            sample_positions: (0..rows).map(|index| base + 300 + index as i32).collect(),
            temperatures: (0..rows)
                .map(|index| (base + 400 + index as i32) as f32 + 0.25)
                .collect(),
            top_ps: (0..rows)
                .map(|index| (base + 500 + index as i32) as f32 + 0.75)
                .collect(),
            top_ks: (0..rows).map(|index| base + 600 + index as i32).collect(),
            seq_seeds: (0..rows)
                .map(|index| seed | ((index as u64) << 32))
                .collect(),
            mtp_info_write_slots: (0..rows).map(|index| base + 800 + index as i32).collect(),
        }
    }

    /// A destination group with a distinct sentinel in every field, so a write
    /// that should not have happened is visible in each of the nine arrays.
    fn sentinel_group(rows: usize) -> DflashCopyFields {
        DflashCopyFields {
            first_token_positions: vec![-7; rows],
            last_valid_offset: vec![-7; rows],
            golden_tokens: vec![-7; rows],
            sample_positions: vec![-7; rows],
            temperatures: vec![-7.5; rows],
            top_ps: vec![-7.5; rows],
            top_ks: vec![-7; rows],
            seq_seeds: vec![0xDEAD_BEEF_DEAD_BEEF; rows],
            mtp_info_write_slots: vec![-7; rows],
        }
    }

    #[test]
    fn copy_decode_input_fills_every_field_of_every_row() {
        let src = copy_group(10, 3);
        // The padding group is longer than the tail: only its head is read.
        let padding = copy_group(1000, 4);
        let mut dst = sentinel_group(5);
        copy_decode_input(&src, &padding, &mut dst, true).expect("copy decode input");

        // Rows [0, 3) come from src, rows [3, 5) from the head of padding.
        for index in 0..3 {
            assert_eq!(
                dst.first_token_positions[index],
                src.first_token_positions[index]
            );
            assert_eq!(dst.last_valid_offset[index], src.last_valid_offset[index]);
            assert_eq!(dst.golden_tokens[index], src.golden_tokens[index]);
            assert_eq!(dst.sample_positions[index], src.sample_positions[index]);
            assert_eq!(dst.temperatures[index], src.temperatures[index]);
            assert_eq!(dst.top_ps[index], src.top_ps[index]);
            assert_eq!(dst.top_ks[index], src.top_ks[index]);
            assert_eq!(dst.seq_seeds[index], src.seq_seeds[index]);
            assert_eq!(
                dst.mtp_info_write_slots[index],
                src.mtp_info_write_slots[index]
            );
        }
        for index in 3..5 {
            let source = index - 3;
            assert_eq!(
                dst.first_token_positions[index],
                padding.first_token_positions[source]
            );
            assert_eq!(
                dst.last_valid_offset[index],
                padding.last_valid_offset[source]
            );
            assert_eq!(dst.golden_tokens[index], padding.golden_tokens[source]);
            assert_eq!(
                dst.sample_positions[index],
                padding.sample_positions[source]
            );
            assert_eq!(dst.temperatures[index], padding.temperatures[source]);
            assert_eq!(dst.top_ps[index], padding.top_ps[source]);
            assert_eq!(dst.top_ks[index], padding.top_ks[source]);
            assert_eq!(dst.seq_seeds[index], padding.seq_seeds[source]);
            assert_eq!(
                dst.mtp_info_write_slots[index],
                padding.mtp_info_write_slots[source]
            );
        }
        // The 8-byte seed really moved: the high half is neither the sentinel nor
        // a zero-fill, and temperatures / top_ps did not swap.
        assert_eq!(dst.seq_seeds[0] >> 32, 0xA5A5_0000);
        assert_eq!(dst.temperatures[0], 410.25);
        assert_eq!(dst.top_ps[0], 510.75);
    }

    #[test]
    fn copy_decode_input_copies_only_positions_without_driver_inputs() {
        let src = DflashCopyFields {
            first_token_positions: vec![11, 12],
            ..DflashCopyFields::default()
        };
        let padding = DflashCopyFields {
            first_token_positions: vec![21, 22],
            ..DflashCopyFields::default()
        };
        let mut dst = DflashCopyFields {
            first_token_positions: vec![-1; 4],
            last_valid_offset: vec![-9; 4],
            golden_tokens: vec![-9; 4],
            sample_positions: vec![-9; 4],
            temperatures: vec![-9.5; 4],
            top_ps: vec![-9.5; 4],
            top_ks: vec![-9; 4],
            seq_seeds: vec![7u64; 4],
            mtp_info_write_slots: vec![-9; 4],
        };
        copy_decode_input(&src, &padding, &mut dst, false).expect("copy without driver inputs");
        assert_eq!(dst.first_token_positions, vec![11, 12, 21, 22]);
        assert_eq!(dst.last_valid_offset, vec![-9; 4]);
        assert_eq!(dst.golden_tokens, vec![-9; 4]);
        assert_eq!(dst.sample_positions, vec![-9; 4]);
        assert_eq!(dst.temperatures, vec![-9.5; 4]);
        assert_eq!(dst.top_ps, vec![-9.5; 4]);
        assert_eq!(dst.top_ks, vec![-9; 4]);
        assert_eq!(dst.seq_seeds, vec![7u64; 4]);
        assert_eq!(dst.mtp_info_write_slots, vec![-9; 4]);
        // dst == src needs no padding at all, so an empty group is fine.
        let mut same = DflashCopyFields {
            first_token_positions: vec![0; 2],
            ..DflashCopyFields::default()
        };
        copy_decode_input(&src, &DflashCopyFields::default(), &mut same, false)
            .expect("dst == src needs no padding group");
        assert_eq!(same.first_token_positions, vec![11, 12]);
    }

    #[test]
    fn copy_decode_input_rejects_a_short_padding_or_row_mismatch() {
        let src = copy_group(10, 3);
        let padding = copy_group(1000, 4);
        let mut dst = sentinel_group(5);
        let before = dst.clone();
        // Two tail rows are needed, padding has one.
        let short = copy_group(1000, 1);
        let error = copy_decode_input(&src, &short, &mut dst, true)
            .expect_err("a padding group that cannot cover the tail must be refused");
        assert!(error.contains("padding"), "unexpected error: {error}");
        assert_eq!(dst, before, "a rejected call must write nothing");
        // A destination field with a different request count is a group
        // mismatch and must be refused before the first write.
        let mut ragged = before.clone();
        ragged.top_ks.truncate(4);
        assert!(copy_decode_input(&src, &padding, &mut ragged, true).is_err());
        assert_eq!(ragged.top_ks.len(), 4);
        let mut ok = before.clone();
        copy_decode_input(&src, &padding, &mut ok, true).expect("the same call with uniform groups");
        assert_eq!(ok.first_token_positions, vec![10, 11, 12, 1000, 1001]);
    }

    #[test]
    fn copy_decode_input_guards_the_lane_past_the_row_count() {
        // Upstream guards the tail lane with `req_idx < dst_req_cnt`; a descriptor
        // narrower than its buffer must therefore leave the rest untouched.
        const ROWS: i64 = 257;
        const CAPACITY: usize = 300;
        let mut src_first = vec![5i32; CAPACITY];
        let mut dst_first = vec![-1i32; CAPACITY];
        let t_src = Tensor::contiguous_1d(src_first.as_mut_ptr().cast(), ROWS, dtype::I32);
        let mut t_dst = Tensor::contiguous_1d(dst_first.as_mut_ptr().cast(), ROWS, dtype::I32);
        let null: *const Tensor = core::ptr::null();
        let null_out: *mut Tensor = core::ptr::null_mut();
        // SAFETY: the two non-null descriptors point at live buffers of ROWS
        // elements each; every other argument is null and unused because
        // has_driver_inputs is 0.
        let code = unsafe {
            ffi::entry_copy_decode_input(
                &t_src, null, null, null, null, null, null, null, null, null, null, null, null,
                null, null, null, null, null, &mut t_dst, null_out, null_out, null_out, null_out,
                null_out, null_out, null_out, null_out, 0, core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::OK, "unexpected error: {}", last_error());
        assert!(dst_first[..ROWS as usize].iter().all(|value| *value == 5));
        assert!(
            dst_first[ROWS as usize..]
                .iter()
                .all(|value| *value == -1),
            "the lanes past dst_req_cnt were written"
        );
    }

    #[test]
    fn copy_decode_input_rejects_a_four_byte_seed_slot() {
        // seq_seeds only crosses as the 8-byte view; an i32-shaped descriptor
        // would silently copy half of every seed, so the shim refuses it.
        let src = copy_group(10, 3);
        let dst = sentinel_group(3);
        let null: *const Tensor = core::ptr::null();
        let mut src_first = src.first_token_positions.clone();
        let mut src_last = src.last_valid_offset.clone();
        let mut src_golden = src.golden_tokens.clone();
        let mut src_sample = src.sample_positions.clone();
        let mut src_temp = src.temperatures.clone();
        let mut src_top_ps = src.top_ps.clone();
        let mut src_top_ks = src.top_ks.clone();
        let mut src_seeds = src.seq_seeds.clone();
        let mut src_slots = src.mtp_info_write_slots.clone();
        let mut dst_first = dst.first_token_positions.clone();
        let mut dst_last = dst.last_valid_offset.clone();
        let mut dst_golden = dst.golden_tokens.clone();
        let mut dst_sample = dst.sample_positions.clone();
        let mut dst_temp = dst.temperatures.clone();
        let mut dst_top_ps = dst.top_ps.clone();
        let mut dst_top_ks = dst.top_ks.clone();
        let dst_seeds = dst.seq_seeds.clone();
        let mut dst_slots = dst.mtp_info_write_slots.clone();

        let s0 = i32_tensor(&mut src_first, 3);
        let s1 = i32_tensor(&mut src_last, 3);
        let s2 = i32_tensor(&mut src_golden, 3);
        let s3 = i32_tensor(&mut src_sample, 3);
        let s4 = f32_tensor(&mut src_temp, 3);
        let s5 = f32_tensor(&mut src_top_ps, 3);
        let s6 = i32_tensor(&mut src_top_ks, 3);
        let s7 = seed_tensor(&mut src_seeds);
        let s8 = i32_tensor(&mut src_slots, 3);
        let mut d0 = i32_tensor(&mut dst_first, 3);
        let mut d1 = i32_tensor(&mut dst_last, 3);
        let mut d2 = i32_tensor(&mut dst_golden, 3);
        let mut d3 = i32_tensor(&mut dst_sample, 3);
        let mut d4 = f32_tensor(&mut dst_temp, 3);
        let mut d5 = f32_tensor(&mut dst_top_ps, 3);
        let mut d6 = i32_tensor(&mut dst_top_ks, 3);
        // The plausible bug: a four-byte view of an eight-byte seed.
        let mut wrong_seed_buffer = vec![0i32; 3];
        let mut wrong_seed = i32_tensor(&mut wrong_seed_buffer, 3);
        let mut d8 = i32_tensor(&mut dst_slots, 3);

        // dst_req_cnt == src_req_cnt, so the padding group has no tail to cover
        // and every padding descriptor is null.
        // SAFETY: every non-null descriptor points at a live buffer that outlives
        // the call; null descriptors are the unused fields just described.
        let code = unsafe {
            ffi::entry_copy_decode_input(
                &s0, &s1, &s2, &s3, &s4, &s5, &s6, &s7, &s8, null, null, null, null, null, null,
                null, null, null, &mut d0, &mut d1, &mut d2, &mut d3, &mut d4, &mut d5, &mut d6,
                &mut wrong_seed, &mut d8, 1,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(
            code,
            status::ERR_UNSUPPORTED,
            "a 4-byte seed slot must be refused: {}",
            last_error()
        );
        assert!(
            last_error().contains("seq_seeds"),
            "unexpected error: {}",
            last_error()
        );
        // The refused call wrote nothing at all.
        assert_eq!(dst_first, vec![-7; 3]);
        assert_eq!(dst_seeds, vec![0xDEAD_BEEF_DEAD_BEEF; 3]);
    }
}

/// Fixtures shared by the CUDA parity harness and a host-only validation test.
///
/// They live outside the `cuda_parity` module so a CPU-only build can push the
/// same descriptors through the host oracle. That is the check that catches a
/// fixture the reference rejects without needing a device: the confidence `out`
/// used to carry a length-15 descriptor instead of shape `[n]` with
/// `stride[0] = 7`, and the copy destinations used to start from sentinels
/// written independently of the reference's, so the untouched fields of the
/// `has_driver_inputs = 0` case never compared equal.
#[cfg(test)]
mod parity_fixtures {
    use super::*;

    pub fn t1(ptr: *mut c_void, len: i64, dtype: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [len, 0, 0, 0],
            stride: [1, 0, 0, 0],
            ndim: 1,
            dtype,
        }
    }

    /// A strided column: `shape[0]` logical elements, `stride[0]` apart.
    pub fn t1s(ptr: *mut c_void, len: i64, stride: i64, dtype: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [len, 0, 0, 0],
            stride: [stride, 0, 0, 0],
            ndim: 1,
            dtype,
        }
    }

    pub fn t2(ptr: *mut c_void, rows: i64, cols: i64, stride: i64, dtype: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [rows, cols, 0, 0],
            stride: [stride, 1, 0, 0],
            ndim: 2,
            dtype,
        }
    }

    pub fn t3(ptr: *mut c_void, d0: i64, d1: i64, d2: i64, dtype: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [d0, d1, d2, 0],
            stride: [d1 * d2, d2, 1, 0],
            ndim: 3,
            dtype,
        }
    }

    pub fn bytes_of<T: Copy>(values: &[T]) -> Vec<u8> {
        unsafe {
            core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), core::mem::size_of_val(values))
                .to_vec()
        }
    }

    pub const CONF_BF16_HALF: u16 = 0x3F00;
    pub const CONF_BF16_TWO: u16 = 0x4000;

    /// `dflash.py::confidence_head_fused_tl` fixture.
    ///
    /// Row 0 has exactly one nonzero product (`x0[0,0] * weight[0] = 1.0`), so the
    /// device's f32 lane reduction and the oracle's double accumulation agree
    /// exactly; with `temp = 0.001` that row clamps to +60 and both sides store
    /// 1.0f. Rows 1.. have a zero dot product, i.e. exactly 0.5f. `out` is the
    /// strided column upstream allocates (`shape [n]`, `stride[0] = 7`), not a
    /// dense length-15 buffer.
    pub struct ConfCase {
        pub n: i64,
        pub n_embed: i32,
        pub markov_rank: i32,
        pub has_markov: i32,
        pub hidden_stride: i64,
        pub out_stride: i64,
        pub temp: f32,
        pub x0: Vec<u16>,
        pub x1: Vec<u16>,
        pub weight: Vec<u16>,
        pub out: Vec<u8>,
    }

    impl ConfCase {
        pub fn new(n_embed: i32, markov_rank: i32, has_markov: i32) -> ConfCase {
            let n = 3i64;
            let hidden_stride = n_embed as i64 + 8; // a row pad the kernel must not read
            let out_stride = 7i64;
            let out_elems = ((n - 1) * out_stride + 1) as usize;
            let mut x0 = vec![0u16; (n * hidden_stride) as usize];
            let mut weight = vec![0u16; (n_embed + markov_rank) as usize];
            let mut x1 = vec![0u16; (n * markov_rank.max(1) as i64) as usize];
            for row in 0..n as usize {
                x0[row * hidden_stride as usize] = CONF_BF16_HALF;
            }
            weight[0] = CONF_BF16_TWO;
            if has_markov == 1 {
                x1[0] = CONF_BF16_HALF;
                weight[n_embed as usize] = CONF_BF16_TWO;
            }
            ConfCase {
                n,
                n_embed,
                markov_rank,
                has_markov,
                hidden_stride,
                out_stride,
                temp: 0.001,
                x0,
                x1,
                weight,
                // `out` is a byte buffer holding `out_elems` f32 columns.
                out: vec![0x7fu8; out_elems * 4],
            }
        }

        /// `[x0, x1, weight, out]` over caller-supplied bases.
        pub fn descriptors(&self, base: [*mut c_void; 4]) -> [Tensor; 4] {
            [
                t2(base[0], self.n, self.n_embed as i64, self.hidden_stride, dtype::BF16),
                t2(
                    base[1],
                    self.n,
                    self.markov_rank.max(1) as i64,
                    self.markov_rank.max(1) as i64,
                    dtype::BF16,
                ),
                t1(base[2], (self.n_embed + self.markov_rank) as i64, dtype::BF16),
                t1s(base[3], self.n, self.out_stride, dtype::F32),
            ]
        }

        pub fn ref_call(&mut self) -> i32 {
            let base = [
                self.x0.as_ptr() as *mut c_void,
                self.x1.as_ptr() as *mut c_void,
                self.weight.as_ptr() as *mut c_void,
                self.out.as_mut_ptr() as *mut c_void,
            ];
            let tensors = self.descriptors(base);
            let x1 = if self.has_markov == 1 {
                &tensors[1] as *const Tensor
            } else {
                core::ptr::null()
            };
            unsafe {
                ffi::d41f_dflash_confidence_head_ref(
                    &tensors[0],
                    x1,
                    &tensors[2],
                    &tensors[3] as *const Tensor as *mut Tensor,
                    self.n_embed,
                    self.markov_rank,
                    self.has_markov,
                    self.temp,
                    crate::stream::entry_or_refuse("d41f_dflash_confidence_head_ref"),
                )
            }
        }
    }

    /// The nine 1-D fields of one request group, in the ABI order, plus the
    /// per-field dtype/width. `seq_seeds` is the u8 byte view of the u64 array.
    pub const COPY_DTYPE: [i32; 9] = [
        dtype::I32,
        dtype::I32,
        dtype::I32,
        dtype::I32,
        dtype::F32,
        dtype::F32,
        dtype::I32,
        dtype::U8,
        dtype::I32,
    ];
    pub const COPY_FIELD_BYTES: [usize; 9] = [4, 4, 4, 4, 4, 4, 4, 8, 4];

    /// `dflash_copy.py::copy_dflash_decode_input_tl` fixture: `src_cnt` source
    /// rows, a longer padding table, and a destination that needs both.
    pub struct CopyCase {
        pub src_cnt: usize,
        pub padding_cnt: usize,
        pub dst_cnt: usize,
        pub src: [Vec<u8>; 9],
        pub padding: [Vec<u8>; 9],
        /// Initial destination bytes. The harness and the device both start from
        /// these exact bytes, so an untouched field can only compare equal.
        pub dst_start: [Vec<u8>; 9],
    }

    fn group_bytes(rows: usize, base: i32) -> [Vec<u8>; 9] {
        let mut out: [Vec<u8>; 9] = Default::default();
        for field in 0..9 {
            out[field] = if COPY_DTYPE[field] == dtype::F32 {
                let mut values = vec![0.0f32; rows];
                for (row, v) in values.iter_mut().enumerate() {
                    *v = base as f32 + field as f32 * 0.5 + row as f32 * 0.25;
                }
                bytes_of(&values)
            } else if COPY_DTYPE[field] == dtype::U8 {
                let mut seeds = vec![0u64; rows];
                for (row, v) in seeds.iter_mut().enumerate() {
                    *v = 0x0123_4567_89ab_cdefu64 ^ ((base as u64) << 32) ^ row as u64;
                }
                bytes_of(&seeds)
            } else {
                let mut values = vec![0i32; rows];
                for (row, v) in values.iter_mut().enumerate() {
                    *v = base + field as i32 * 1000 + row as i32;
                }
                bytes_of(&values)
            };
        }
        out
    }

    impl CopyCase {
        pub fn new() -> CopyCase {
            let src_cnt = 3usize;
            let padding_cnt = 4usize;
            let dst_cnt = 5usize;
            // One sentinel pattern per field, so "this field kept its bytes" is a
            // real assertion rather than a comparison of two zero buffers.
            let dst_start: [Vec<u8>; 9] = core::array::from_fn(|f| {
                vec![0xA5u8.wrapping_add(f as u8); dst_cnt * COPY_FIELD_BYTES[f]]
            });
            CopyCase {
                src_cnt,
                padding_cnt,
                dst_cnt,
                src: group_bytes(src_cnt, 10),
                padding: group_bytes(padding_cnt, 50),
                dst_start,
            }
        }

        /// Bytes one field occupies for `rows` requests.
        pub fn field_bytes(&self, field: usize, rows: usize) -> usize {
            rows * COPY_FIELD_BYTES[field]
        }

        /// *Elements* one field's descriptor must declare for `rows` requests:
        /// the four-byte fields are one element per request, while `seq_seeds`
        /// is the u8 byte view of the u64 array, i.e. eight elements per request.
        /// Declaring the byte length as the element count makes the reference
        /// (and the kernel) copy eight times too far.
        pub fn field_elems(&self, field: usize, rows: usize) -> usize {
            rows * if COPY_DTYPE[field] == dtype::U8 { 8 } else { 1 }
        }

        pub fn src_tensors(&self, base: [*mut c_void; 9]) -> [Tensor; 9] {
            core::array::from_fn(|f| {
                t1(base[f], self.field_elems(f, self.src_cnt) as i64, COPY_DTYPE[f])
            })
        }

        pub fn padding_tensors(&self, base: [*mut c_void; 9]) -> [Tensor; 9] {
            core::array::from_fn(|f| {
                t1(base[f], self.field_elems(f, self.padding_cnt) as i64, COPY_DTYPE[f])
            })
        }

        pub fn dst_tensors(&self, base: [*mut c_void; 9]) -> [Tensor; 9] {
            core::array::from_fn(|f| {
                t1(base[f], self.field_elems(f, self.dst_cnt) as i64, COPY_DTYPE[f])
            })
        }

        /// What the copy must produce: `src` rows, then `padding` rows.
        pub fn expected(&self, field: usize) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(&self.src[field]);
            let tail = self.dst_cnt - self.src_cnt;
            let width = COPY_FIELD_BYTES[field];
            out.extend_from_slice(&self.padding[field][..tail * width]);
            out
        }
    }

    pub fn copy_ref(
        s: &[Tensor; 9],
        p: &[Tensor; 9],
        d: &mut [Tensor; 9],
        has_driver_inputs: i32,
    ) -> i32 {
        unsafe {
            ffi::d41f_dflash_copy_decode_input_ref(
                &s[0], &s[1], &s[2], &s[3], &s[4], &s[5], &s[6], &s[7], &s[8], &p[0], &p[1],
                &p[2], &p[3], &p[4], &p[5], &p[6], &p[7], &p[8], &mut d[0], &mut d[1], &mut d[2],
                &mut d[3], &mut d[4], &mut d[5], &mut d[6], &mut d[7], &mut d[8],
                has_driver_inputs, crate::stream::entry_or_refuse("d41f_dflash_copy_decode_input_ref"),
            )
        }
    }

    #[cfg(ds41f_cuda_ops)]
    pub fn copy_cuda(
        s: &[Tensor; 9],
        p: &[Tensor; 9],
        d: &mut [Tensor; 9],
        has_driver_inputs: i32,
    ) -> i32 {
        unsafe {
            ffi::d41f_dflash_copy_decode_input(
                &s[0], &s[1], &s[2], &s[3], &s[4], &s[5], &s[6], &s[7], &s[8], &p[0], &p[1],
                &p[2], &p[3], &p[4], &p[5], &p[6], &p[7], &p[8], &mut d[0], &mut d[1], &mut d[2],
                &mut d[3], &mut d[4], &mut d[5], &mut d[6], &mut d[7], &mut d[8],
                has_driver_inputs, crate::stream::entry_or_refuse("d41f_dflash_copy_decode_input"),
            )
        }
    }

    /// Host-only gate: every parity fixture must survive the oracle, and the
    /// `has_driver_inputs = 0` rule ("field 0 moves, fields 1..8 keep their
    /// bytes") must hold on the oracle side before any device result is compared
    /// against it.
    #[test]
    fn the_parity_fixtures_pass_the_host_oracle() {
        for (n_embed, markov_rank, has_markov) in [(1024i32, 0i32, 0i32), (2048, 64, 1)] {
            let mut case = ConfCase::new(n_embed, markov_rank, has_markov);
            let rc = case.ref_call();
            assert_eq!(
                rc, 0,
                "confidence fixture ({n_embed},{markov_rank},{has_markov}) was rejected by the \
                 reference; the reference's own message is in d41f_last_error()"
            );
            for row in 0..case.n as usize {
                let at = row * case.out_stride as usize * 4;
                let value = f32::from_le_bytes(case.out[at..at + 4].try_into().unwrap());
                assert!(
                    value.is_finite() && (0.0..=1.0).contains(&value),
                    "row {row}: {value} is not a sigmoid"
                );
            }
            // Only element r*out_stride was written: the pad between the columns
            // keeps the sentinel.
            assert_eq!(case.out[4..7], [0x7f; 3], "the out pad must stay untouched");
        }

        let case = CopyCase::new();
        for has_driver_inputs in [0i32, 1] {
            let mut dst = case.dst_start.clone();
            let mut src = case.src.clone();
            let mut padding = case.padding.clone();
            let s_base: [*mut c_void; 9] =
                core::array::from_fn(|f| src[f].as_mut_ptr() as *mut c_void);
            let p_base: [*mut c_void; 9] =
                core::array::from_fn(|f| padding[f].as_mut_ptr() as *mut c_void);
            let d_base: [*mut c_void; 9] =
                core::array::from_fn(|f| dst[f].as_mut_ptr() as *mut c_void);
            let s = case.src_tensors(s_base);
            let p = case.padding_tensors(p_base);
            let mut d = case.dst_tensors(d_base);
            assert_eq!(
                copy_ref(&s, &p, &mut d, has_driver_inputs),
                0,
                "copy fixture (has_driver_inputs = {has_driver_inputs}) was rejected by the \
                 reference"
            );
            let used = if has_driver_inputs == 1 { 9 } else { 1 };
            for field in 0..9 {
                if field < used {
                    assert_eq!(
                        dst[field],
                        case.expected(field),
                        "field {field} must be src then padding (has_driver_inputs = \
                         {has_driver_inputs})"
                    );
                } else {
                    assert_eq!(
                        dst[field], case.dst_start[field],
                        "field {field} must keep its bytes when the driver inputs are off"
                    );
                }
                assert_eq!(dst[field].len(), case.dst_cnt * COPY_FIELD_BYTES[field]);
            }
        }
    }
}

/// CUDA-vs-reference parity harness for the three "dflash" entries.
///
/// Same shape as `w4b_quant::cuda_parity`: the oracle first, then the dispatching
/// entry on device copies of the same bytes, compared byte for byte. `#[ignore]`
/// because they need an SM100 device. The fixtures (and the fact that the oracle
/// accepts them) are shared with `parity_fixtures::the_parity_fixtures_pass_the_host_oracle`,
/// which runs without a device.
#[cfg(all(test, ds41f_cuda_ops))]
mod cuda_parity {
    use super::parity_fixtures::{
        bytes_of, copy_cuda, copy_ref, t2, t3, ConfCase, CopyCase, COPY_FIELD_BYTES,
    };
    use super::*;
    use crate::w4a_meta::first_differing_byte;
    use core::ffi::c_void;

    extern "C" {
        fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
        fn cudaFree(ptr: *mut c_void) -> i32;
        fn d41f_cuda_ops_active() -> u32;
        fn d41f_cuda_w4b_quant_dflash_variant_count() -> i32;
        fn d41f_cuda_w4b_quant_dflash_last_variant() -> *const core::ffi::c_char;
    }
    const H2D: i32 = 1;
    const D2H: i32 = 2;

    struct Dev {
        ptr: *mut c_void,
        bytes: usize,
    }

    impl Dev {
        fn new(bytes: usize) -> Dev {
            let mut ptr: *mut c_void = core::ptr::null_mut();
            let rc = unsafe { cudaMalloc(&mut ptr, bytes.max(1)) };
            assert_eq!(rc, 0, "cudaMalloc({bytes})");
            Dev { ptr, bytes }
        }
        fn put(&self, src: &[u8]) {
            assert!(src.len() <= self.bytes, "put {} > {}", src.len(), self.bytes);
            let rc = unsafe { cudaMemcpy(self.ptr, src.as_ptr().cast(), src.len(), H2D) };
            assert_eq!(rc, 0, "cudaMemcpy H2D");
        }
        fn get(&self, dst: &mut [u8]) {
            assert_eq!(dst.len(), self.bytes);
            let rc = unsafe { cudaMemcpy(dst.as_mut_ptr().cast(), self.ptr, self.bytes, D2H) };
            assert_eq!(rc, 0, "cudaMemcpy D2H");
        }
    }

    impl Drop for Dev {
        fn drop(&mut self) {
            unsafe {
                cudaFree(self.ptr);
            }
        }
    }

    fn assert_same(what: &str, reference: &[u8], candidate: &[u8]) {
        assert_eq!(
            first_differing_byte(reference, candidate),
            None,
            "{what}: first differing byte at {:?}",
            first_differing_byte(reference, candidate)
        );
    }

    fn assert_cuda_path() {
        assert_eq!(unsafe { d41f_cuda_ops_active() }, 1, "not a CUDA build");
        assert_eq!(
            unsafe { d41f_cuda_w4b_quant_dflash_variant_count() },
            15,
            "the launcher binds 15 variants of the quant + dflash groups"
        );
    }

    fn assert_variant(expected: &str) {
        let ptr = unsafe { d41f_cuda_w4b_quant_dflash_last_variant() };
        assert!(!ptr.is_null(), "no variant recorded");
        let got = unsafe { core::ffi::CStr::from_ptr(ptr) }
            .to_str()
            .expect("variant name is utf8");
        assert_eq!(got, expected, "dispatch selected the wrong variant");
    }

    #[test]
    #[ignore = "needs an SM100 device (B200); CPU-only builds skip it"]
    fn confidence_head_cuda_matches_the_reference_byte_for_byte() {
        assert_cuda_path();
        for (n_embed, markov_rank, has_markov, variant) in [
            (1024i32, 0i32, 0i32, "confidence_head_fused_tl/e1024_r0_m0"),
            (2048, 64, 1, "confidence_head_fused_tl/e2048_r64_m1"),
        ] {
            let mut case = ConfCase::new(n_embed, markov_rank, has_markov);
            assert_eq!(case.ref_call(), 0, "reference rejected the fixture");
            let ref_out = case.out.clone();

            let d_x0 = Dev::new(bytes_of(&case.x0).len());
            d_x0.put(&bytes_of(&case.x0));
            let d_x1 = Dev::new(bytes_of(&case.x1).len());
            d_x1.put(&bytes_of(&case.x1));
            let d_w = Dev::new(bytes_of(&case.weight).len());
            d_w.put(&bytes_of(&case.weight));
            let start = bytes_of(&case.out);
            let d_out = Dev::new(start.len());
            d_out.put(&start);

            let base = [d_x0.ptr, d_x1.ptr, d_w.ptr, d_out.ptr];
            let tensors = case.descriptors(base);
            let x1 = if has_markov == 1 {
                &tensors[1] as *const Tensor
            } else {
                core::ptr::null()
            };
            let rc = unsafe {
                ffi::d41f_dflash_confidence_head(
                    &tensors[0],
                    x1,
                    &tensors[2],
                    &tensors[3] as *const Tensor as *mut Tensor,
                    n_embed,
                    markov_rank,
                    has_markov,
                    case.temp,
                    crate::stream::entry_or_refuse("d41f_dflash_confidence_head"),
                )
            };
            assert_eq!(rc, 0, "cuda entry rejected the fixture ({variant})");
            assert_variant(variant);
            let mut got = vec![0u8; d_out.bytes];
            d_out.get(&mut got);
            assert_same("confidence_head out", &ref_out, &got);
        }
    }

    #[test]
    #[ignore = "needs an SM100 device (B200); CPU-only builds skip it"]
    fn dflash_input_store_cuda_matches_the_reference_byte_for_byte() {
        assert_cuda_path();
        let n = 3usize;
        let n_embed = 2048usize;
        let hc_mult = 1usize;
        let mut x = vec![0u16; n * hc_mult * n_embed];
        for (i, v) in x.iter_mut().enumerate() {
            *v = 0x3F80u16.wrapping_add((i % 97) as u16);
        }
        let out_stride = n_embed + 4; // the row pad must stay untouched
        let mut ref_out = vec![0x7f7fu16; n * out_stride];
        let ref_rc = unsafe {
            ffi::d41f_dflash_input_store_ref(
                &t3(x.as_ptr() as *mut c_void, n as i64, hc_mult as i64, n_embed as i64, dtype::BF16),
                &mut t2(
                    ref_out.as_mut_ptr().cast(),
                    n as i64,
                    n_embed as i64,
                    out_stride as i64,
                    dtype::BF16,
                ),
                n_embed as i32,
                hc_mult as i32,
                crate::stream::entry_or_refuse("d41f_dflash_input_store_ref"),
            )
        };
        assert_eq!(ref_rc, 0, "reference rejected the fixture");

        let d_x = Dev::new(bytes_of(&x).len());
        d_x.put(&bytes_of(&x));
        let start = bytes_of(&ref_out.clone());
        let d_out = Dev::new(start.len());
        d_out.put(&start);
        let rc = unsafe {
            ffi::d41f_dflash_input_store(
                &t3(d_x.ptr, n as i64, hc_mult as i64, n_embed as i64, dtype::BF16),
                &mut t2(
                    d_out.ptr,
                    n as i64,
                    n_embed as i64,
                    out_stride as i64,
                    dtype::BF16,
                ),
                n_embed as i32,
                hc_mult as i32,
                crate::stream::entry_or_refuse("d41f_dflash_input_store"),
            )
        };
        assert_eq!(rc, 0, "cuda entry rejected the fixture");
        assert_variant("dflash_input_store_tl/e2048_hc1");
        let mut got = vec![0u8; d_out.bytes];
        d_out.get(&mut got);
        assert_same("dflash_input_store out", &bytes_of(&ref_out), &got);
    }

    #[test]
    #[ignore = "needs an SM100 device (B200); CPU-only builds skip it"]
    fn copy_decode_input_cuda_matches_the_reference_byte_for_byte() {
        assert_cuda_path();
        let case = CopyCase::new();
        for (has_driver_inputs, variant) in [
            (0i32, "copy_dflash_decode_input_tl/drv0"),
            (1, "copy_dflash_decode_input_tl/drv1"),
        ] {
            // Oracle pass on host buffers.
            let mut ref_dst = case.dst_start.clone();
            let mut src = case.src.clone();
            let mut padding = case.padding.clone();
            let s_base: [*mut c_void; 9] =
                core::array::from_fn(|f| src[f].as_mut_ptr() as *mut c_void);
            let p_base: [*mut c_void; 9] =
                core::array::from_fn(|f| padding[f].as_mut_ptr() as *mut c_void);
            let d_base: [*mut c_void; 9] =
                core::array::from_fn(|f| ref_dst[f].as_mut_ptr() as *mut c_void);
            let s = case.src_tensors(s_base);
            let p = case.padding_tensors(p_base);
            let mut d = case.dst_tensors(d_base);
            assert_eq!(
                copy_ref(&s, &p, &mut d, has_driver_inputs),
                0,
                "reference rejected the fixture ({variant})"
            );

            // Device copies of the same bytes, and the same start state.
            let d_src: [Dev; 9] = core::array::from_fn(|f| {
                let dev = Dev::new(case.src[f].len());
                dev.put(&case.src[f]);
                dev
            });
            let d_padding: [Dev; 9] = core::array::from_fn(|f| {
                let dev = Dev::new(case.padding[f].len());
                dev.put(&case.padding[f]);
                dev
            });
            let d_dst: [Dev; 9] = core::array::from_fn(|f| {
                let dev = Dev::new(case.dst_start[f].len());
                dev.put(&case.dst_start[f]);
                dev
            });
            let s_base: [*mut c_void; 9] = core::array::from_fn(|f| d_src[f].ptr);
            let p_base: [*mut c_void; 9] = core::array::from_fn(|f| d_padding[f].ptr);
            let d_base: [*mut c_void; 9] = core::array::from_fn(|f| d_dst[f].ptr);
            let s = case.src_tensors(s_base);
            let p = case.padding_tensors(p_base);
            let mut d = case.dst_tensors(d_base);
            assert_eq!(
                copy_cuda(&s, &p, &mut d, has_driver_inputs),
                0,
                "cuda entry rejected the fixture ({variant})"
            );
            assert_variant(variant);

            for field in 0..9 {
                let mut got = vec![0u8; d_dst[field].bytes];
                d_dst[field].get(&mut got);
                assert_same(
                    &format!("copy_decode_input dst field {field} ({variant})"),
                    &ref_dst[field],
                    &got,
                );
                assert_eq!(ref_dst[field].len(), case.dst_cnt * COPY_FIELD_BYTES[field]);
            }
        }
    }
}
