//! w4a_kv - safe Rust wrappers for the "kv" operator group.
//!
//! One file per porting task: the FFI declarations and the wrapper that turns a
//! D41F_* status into `Result` live here, so groups never edit the same source.
//!
//! Upstream module: `get_kv_index.py` (`load_kv_index_tl` and
//! `get_fused_dflash_get_input_tl`). ABI contract: `csrc/d41f_abi_w4a_kv.h`.
//!
//! Bool outputs (`valid_token_mask_out`, `gate_force_random_out`) travel as
//! u8 (`abi::dtype::U8`, value exactly 0 or 1), which matches the one-byte
//! `T.bool` the upstream kernel writes; the C++ side rejects every other dtype.
//! The wrappers therefore return `Vec<u8>`; use [`BOOL_TRUE`] / [`BOOL_FALSE`]
//! when reading them.

#![allow(dead_code)]

#[cfg(not(ds41f_shim_stub))]
use core::ffi::c_void;

#[cfg(not(ds41f_shim_stub))]
use ds41f_sys::abi::{dtype, Tensor};

/// Value of a true element in the u8 bool outputs.
pub const BOOL_TRUE: u8 = 1;
/// Value of a false element in the u8 bool outputs.
pub const BOOL_FALSE: u8 = 0;

#[cfg(not(ds41f_shim_stub))]
mod ffi {
    use core::ffi::c_void;

    use ds41f_sys::abi::Tensor;

    extern "C" {
        // Dispatching entries; see the identical block in w4a_idx.rs.
        #[link_name = "d41f_load_kv_index"]
        pub fn d41f_load_kv_index_impl(
            kv_index_offset_len: *const Tensor,
            flatten_block_tables: *const Tensor,
            kv_index: *mut Tensor,
            index_length: i32,
            block_size: i32,
            has_block_tables: i32,
            stream: *mut c_void,
        ) -> i32;

        #[allow(clippy::too_many_arguments)]
        #[link_name = "d41f_dflash_get_input"]
        pub fn d41f_dflash_get_input_impl(
            slot_mapping_swa: *const Tensor,
            positions: *const Tensor,
            ftp: *const Tensor,
            last_valid_offset: *const Tensor,
            newx_slot_mapping_out: *mut Tensor,
            positions_out: *mut Tensor,
            input_ids_out: *mut Tensor,
            valid_token_mask_out: *mut Tensor,
            gate_force_random_out: *mut Tensor,
            kv_index_out: *mut Tensor,
            swa_block_size: i32,
            padded_kv_len: i32,
            has_valid_token_mask: i32,
            has_gate_force_random: i32,
            kv_len: i32,
            window_size: i32,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_load_kv_index_ref"]
        pub fn d41f_load_kv_index_ref(
            kv_index_offset_len: *const Tensor,
            flatten_block_tables: *const Tensor,
            kv_index: *mut Tensor,
            index_length: i32,
            block_size: i32,
            has_block_tables: i32,
            stream: *mut c_void,
        ) -> i32;

        #[allow(clippy::too_many_arguments)]
        #[link_name = "d41f_dflash_get_input_ref"]
        pub fn d41f_dflash_get_input_ref(
            slot_mapping_swa: *const Tensor,
            positions: *const Tensor,
            ftp: *const Tensor,
            last_valid_offset: *const Tensor,
            newx_slot_mapping_out: *mut Tensor,
            positions_out: *mut Tensor,
            input_ids_out: *mut Tensor,
            valid_token_mask_out: *mut Tensor,
            gate_force_random_out: *mut Tensor,
            kv_index_out: *mut Tensor,
            swa_block_size: i32,
            padded_kv_len: i32,
            has_valid_token_mask: i32,
            has_gate_force_random: i32,
            kv_len: i32,
            window_size: i32,
            stream: *mut c_void,
        ) -> i32;
    }

    /// Unit tests pin the host oracle; see the identical note in w4a_idx.rs.
    #[cfg(test)]
    pub use d41f_load_kv_index_ref as d41f_load_kv_index;
    #[cfg(not(test))]
    pub use d41f_load_kv_index_impl as d41f_load_kv_index;
    #[cfg(test)]
    pub use d41f_dflash_get_input_ref as d41f_dflash_get_input;
    #[cfg(not(test))]
    pub use d41f_dflash_get_input_impl as d41f_dflash_get_input;
}

/// Expands per-row `(offset, len)` pairs into `out` (`n` rows, `index_length`
/// columns, row-major contiguous). Columns at or past a row's `len` become -1.
///
/// `offset_len` must hold `n` pairs, and `out.len()` must be `n * index_length`.
/// `block_size == 0` selects the contiguous mode (`offset + col`); a positive
/// `block_size` selects the ring mode unless `has_block_tables` selects paged
/// lookup, in which case `flatten_block_tables` is required and every index the
/// row touches must fit inside it. Passing a table without the flag is allowed
/// and ignored.
pub fn load_kv_index(
    offset_len: &[i32],
    flatten_block_tables: Option<&[i32]>,
    out: &mut [i32],
    block_size: i32,
    has_block_tables: bool,
) -> Result<(), String> {
    if offset_len.is_empty() || offset_len.len() % 2 != 0 {
        return Err("offset_len must hold a non-empty list of (offset, len) pairs".to_string());
    }
    let n = offset_len.len() / 2;
    if out.is_empty() || out.len() % n != 0 {
        return Err("out length must be n * index_length".to_string());
    }
    let index_length = out.len() / n;
    if index_length > i32::MAX as usize {
        return Err("index_length does not fit in i32".to_string());
    }
    if has_block_tables {
        match flatten_block_tables {
            Some(table) if !table.is_empty() => {}
            _ => return Err("has_block_tables requires a non-empty block table".to_string()),
        }
    }

    #[cfg(not(ds41f_shim_stub))]
    {
        let t_offsets =
            Tensor::contiguous_2d(offset_len.as_ptr() as *mut c_void, n as i64, 2, dtype::I32);
        let table_tensor = flatten_block_tables
            .filter(|_| has_block_tables)
            .map(|table| {
                Tensor::contiguous_1d(
                    table.as_ptr() as *mut c_void,
                    table.len() as i64,
                    dtype::I32,
                )
            });
        let table_ptr = table_tensor
            .as_ref()
            .map_or(core::ptr::null(), |tensor| tensor as *const Tensor);
        let mut out_tensor = Tensor::contiguous_2d(
            out.as_mut_ptr().cast(),
            n as i64,
            index_length as i64,
            dtype::I32,
        );
        // SAFETY: every descriptor points at a live Rust buffer for the whole
        // call; the shim only reads the inputs and writes `out`'s elements.
        let code = unsafe {
            ffi::d41f_load_kv_index(
                &t_offsets,
                table_ptr,
                &mut out_tensor,
                index_length as i32,
                block_size,
                if has_block_tables { 1 } else { 0 },
                crate::stream::entry_or_refuse("d41f_load_kv_index"),
            )
        };
        crate::status_result(code)
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (
            offset_len,
            flatten_block_tables,
            out,
            block_size,
            has_block_tables,
        );
        Err("shim not built".to_string())
    }
}

/// Outputs of [`dflash_get_input`]: one element per (request, draft slot).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DflashGetInputOutputs {
    pub newx_slot_mapping: Vec<i32>,
    pub positions: Vec<i32>,
    pub input_ids: Vec<i32>,
    /// Empty when `has_valid_token_mask` was false (the ABI tensor is optional).
    pub valid_token_mask: Vec<u8>,
    /// Empty when `has_gate_force_random` was false (the ABI tensor is optional).
    pub gate_force_random: Vec<u8>,
    /// `real_cnt * dflash_block_size` rows of `padded_kv_len` i32 values.
    pub kv_index: Vec<i32>,
}

/// Builds the fixed-stride draft-token inputs of every request.
///
/// Grid upstream is `real_cnt x dflash_block_size`; this wrapper allocates the
/// six outputs and returns them flattened row-major. `ftp[req] < 0` marks a
/// padding request: its slot and kv indices are -1, its position and input id
/// are 0, and both masks are false. `kv_len` must be in `[0, padded_kv_len]`.
#[allow(clippy::too_many_arguments)]
pub fn dflash_get_input(
    slot_mapping_swa: &[i32],
    positions: &[i32],
    ftp: &[i32],
    last_valid_offset: &[i32],
    dflash_block_size: usize,
    swa_block_size: i32,
    padded_kv_len: usize,
    has_valid_token_mask: bool,
    has_gate_force_random: bool,
    kv_len: i32,
    window_size: i32,
) -> Result<DflashGetInputOutputs, String> {
    if ftp.is_empty() || ftp.len() != last_valid_offset.len() {
        return Err(
            "ftp and last_valid_offset must be non-empty and have the same length".to_string(),
        );
    }
    if slot_mapping_swa.is_empty() || slot_mapping_swa.len() != positions.len() {
        return Err(
            "slot_mapping_swa and positions must be non-empty and have the same length".to_string(),
        );
    }
    if dflash_block_size == 0 || padded_kv_len == 0 {
        return Err("dflash_block_size and padded_kv_len must be positive".to_string());
    }
    if padded_kv_len > i32::MAX as usize {
        return Err("padded_kv_len does not fit in i32".to_string());
    }
    if swa_block_size <= 0 || window_size < 0 {
        return Err("swa_block_size must be > 0 and window_size >= 0".to_string());
    }
    if kv_len < 0 || kv_len as usize > padded_kv_len {
        return Err("kv_len must be in [0, padded_kv_len]".to_string());
    }
    let rows = ftp
        .len()
        .checked_mul(dflash_block_size)
        .ok_or("output row count overflows usize")?;
    let kv_values = rows
        .checked_mul(padded_kv_len)
        .ok_or("kv_index length overflows usize")?;

    let mut newx_slot_mapping = vec![0i32; rows];
    let mut positions_out = vec![0i32; rows];
    let mut input_ids = vec![0i32; rows];
    let mut valid_token_mask = if has_valid_token_mask {
        vec![0u8; rows]
    } else {
        Vec::new()
    };
    let mut gate_force_random = if has_gate_force_random {
        vec![0u8; rows]
    } else {
        Vec::new()
    };
    let mut kv_index = vec![0i32; kv_values];

    #[cfg(not(ds41f_shim_stub))]
    {
        let total_q = slot_mapping_swa.len() as i64;
        let real_cnt = ftp.len() as i64;
        let slots = dflash_block_size as i64;
        let t_slot = Tensor::contiguous_1d(
            slot_mapping_swa.as_ptr() as *mut c_void,
            total_q,
            dtype::I32,
        );
        let t_positions =
            Tensor::contiguous_1d(positions.as_ptr() as *mut c_void, total_q, dtype::I32);
        let t_ftp = Tensor::contiguous_1d(ftp.as_ptr() as *mut c_void, real_cnt, dtype::I32);
        let t_last_valid = Tensor::contiguous_1d(
            last_valid_offset.as_ptr() as *mut c_void,
            real_cnt,
            dtype::I32,
        );
        let mut t_newx = Tensor::contiguous_2d(
            newx_slot_mapping.as_mut_ptr().cast(),
            real_cnt,
            slots,
            dtype::I32,
        );
        let mut t_positions_out = Tensor::contiguous_2d(
            positions_out.as_mut_ptr().cast(),
            real_cnt,
            slots,
            dtype::I32,
        );
        let mut t_input_ids =
            Tensor::contiguous_2d(input_ids.as_mut_ptr().cast(), real_cnt, slots, dtype::I32);
        let mut t_mask = if has_valid_token_mask {
            Some(Tensor::contiguous_2d(
                valid_token_mask.as_mut_ptr().cast(),
                real_cnt,
                slots,
                dtype::U8,
            ))
        } else {
            None
        };
        let mut t_gate = if has_gate_force_random {
            Some(Tensor::contiguous_2d(
                gate_force_random.as_mut_ptr().cast(),
                real_cnt,
                slots,
                dtype::U8,
            ))
        } else {
            None
        };
        let mask_ptr = t_mask
            .as_mut()
            .map_or(core::ptr::null_mut(), |tensor| tensor as *mut Tensor);
        let gate_ptr = t_gate
            .as_mut()
            .map_or(core::ptr::null_mut(), |tensor| tensor as *mut Tensor);
        let mut t_kv = Tensor::contiguous_2d(
            kv_index.as_mut_ptr().cast(),
            real_cnt * slots,
            padded_kv_len as i64,
            dtype::I32,
        );
        // SAFETY: every descriptor points at a live Rust buffer for the whole
        // call; the shim reads the four inputs and writes only the outputs.
        let code = unsafe {
            ffi::d41f_dflash_get_input(
                &t_slot,
                &t_positions,
                &t_ftp,
                &t_last_valid,
                &mut t_newx,
                &mut t_positions_out,
                &mut t_input_ids,
                mask_ptr,
                gate_ptr,
                &mut t_kv,
                swa_block_size,
                padded_kv_len as i32,
                if has_valid_token_mask { 1 } else { 0 },
                if has_gate_force_random { 1 } else { 0 },
                kv_len,
                window_size,
                crate::stream::entry_or_refuse("d41f_dflash_get_input"),
            )
        };
        // The ABI also rejects a scalar that disagrees with the tensors; the
        // checks above are only the fast path for the usual mistakes.
        crate::status_result(code)?;
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (
            slot_mapping_swa,
            positions,
            ftp,
            last_valid_offset,
            dflash_block_size,
            swa_block_size,
            padded_kv_len,
            has_valid_token_mask,
            has_gate_force_random,
            kv_len,
            window_size,
        );
        return Err("shim not built".to_string());
    }

    Ok(DflashGetInputOutputs {
        newx_slot_mapping,
        positions: positions_out,
        input_ids,
        valid_token_mask,
        gate_force_random,
        kv_index,
    })
}

#[cfg(all(test, not(ds41f_shim_stub)))]
mod tests {
    use super::*;
    use crate::last_error;
    use ds41f_sys::abi::status;

    fn tensor_1d(buf: &mut [i32], dtype_code: i32) -> Tensor {
        Tensor::contiguous_1d(buf.as_mut_ptr().cast(), buf.len() as i64, dtype_code)
    }

    fn tensor_2d(buf: &mut [i32], rows: i64, cols: i64, dtype_code: i32) -> Tensor {
        Tensor::contiguous_2d(buf.as_mut_ptr().cast(), rows, cols, dtype_code)
    }

    fn tensor_2d_u8(buf: &mut [u8], rows: i64, cols: i64, dtype_code: i32) -> Tensor {
        Tensor::contiguous_2d(buf.as_mut_ptr().cast(), rows, cols, dtype_code)
    }

    #[test]
    fn load_kv_index_contiguous_mode_covers_every_column() {
        let offset_len = [0i32, 0, 5, 7, 3, 2];
        let mut out = [0i32; 3 * 7];
        load_kv_index(&offset_len, None, &mut out, 0, false).expect("contiguous mode");
        assert_eq!(
            &out[0..7],
            &[-1; 7],
            "len 0 must fill the whole row with -1"
        );
        assert_eq!(&out[7..14], &[5, 6, 7, 8, 9, 10, 11], "len == width");
        assert_eq!(&out[14..21], &[3, 4, -1, -1, -1, -1, -1], "len < width");
    }

    #[test]
    fn load_kv_index_ring_mode_wraps_inside_the_block() {
        // block_size 4. Dropping the modulo would produce 6..11 / 5..7 here, so
        // every column around the wrap is asserted explicitly.
        let offset_len = [6i32, 6, 5, 3];
        let mut out = [0i32; 2 * 6];
        load_kv_index(&offset_len, None, &mut out, 4, false).expect("ring mode");
        assert_eq!(&out[0..6], &[6, 7, 4, 5, 6, 7]);
        assert_eq!(&out[6..12], &[5, 6, 7, -1, -1, -1]);
    }

    #[test]
    fn load_kv_index_paged_mode_looks_up_blocks_and_clamps_the_tail() {
        let table = [10i32, 20, 30];
        let offset_len = [3i32, 10, 3, 1, 1, 100];
        let mut out = [0i32; 3 * 8];
        load_kv_index(&offset_len, Some(&table), &mut out, 4, true).expect("paged mode");
        assert_eq!(&out[0..8], &[43, 80, 81, 82, 83, 120, 121, 122]);
        assert_eq!(&out[8..16], &[43, -1, -1, -1, -1, -1, -1, -1]);
        // len > width: every column is valid and no lookup goes past the table
        // (pos = 1..8 -> blocks 0,0,0,1,1,1,1,2).
        assert_eq!(&out[16..24], &[41, 42, 43, 80, 81, 82, 83, 120]);

        // Tail-lane clamp: offset 3 / len 1 with a one-entry table stays on
        // block 0. The upstream kernel clamps lanes at `len` so the unread lane
        // cannot reach block (offset + len) / block_size == 1.
        let one_block = [7i32];
        let mut tail = [0i32; 8];
        load_kv_index(&[3i32, 1], Some(&one_block), &mut tail, 4, true).expect("clamped tail");
        assert_eq!(tail, [31, -1, -1, -1, -1, -1, -1, -1]);
    }

    #[test]
    fn load_kv_index_ignores_the_table_without_the_flag() {
        let table = [99i32];
        let offset_len = [1i32, 3];
        let mut out = [0i32; 3];
        load_kv_index(&offset_len, Some(&table), &mut out, 0, false).expect("contiguous");
        assert_eq!(out, [1, 2, 3]);
    }

    #[test]
    fn dflash_get_input_covers_every_output_element() {
        let slot_mapping_swa = [100i32, 216, 0, 0];
        let positions = [3i32, 7, 0, 0];
        let ftp = [1i32, -1];
        let last_valid_offset = [2i32, 5];
        let out = dflash_get_input(
            &slot_mapping_swa,
            &positions,
            &ftp,
            &last_valid_offset,
            3,
            8,
            6,
            true,
            true,
            5,
            3,
        )
        .expect("valid + padding request");

        assert_eq!(out.newx_slot_mapping, vec![211, 212, 213, -1, -1, -1]);
        assert_eq!(out.positions, vec![10, 11, 12, 0, 0, 0]);
        assert_eq!(out.input_ids, vec![0, 0, 0, 0, 0, 0]);
        assert_eq!(out.valid_token_mask, vec![1u8, 1, 1, 0, 0, 0]);
        assert_eq!(out.gate_force_random, vec![0u8, 0, 0, 0, 0, 0]);
        let valid_row = [216, 209, 210, 211, 212, -1];
        assert_eq!(out.kv_index.len(), 6 * 6);
        for slot in 0..3 {
            assert_eq!(&out.kv_index[slot * 6..(slot + 1) * 6], &valid_row);
        }
        // Padding request: every slot row is exactly -1. A body that skips the
        // padding branch leaves the fresh buffer at 0 and fails here.
        for row in 3..6 {
            assert_eq!(&out.kv_index[row * 6..(row + 1) * 6], &[-1; 6]);
        }
    }

    #[test]
    fn dflash_window_before_zero_and_kv_len_tail_become_minus_one() {
        let out = dflash_get_input(
            &[4i32],
            &[1i32],
            &[0i32],
            &[1i32],
            1,
            4,
            6,
            true,
            true,
            5,
            4,
        )
        .expect("window starts below zero");
        assert_eq!(out.newx_slot_mapping, vec![6]);
        assert_eq!(out.positions, vec![3]);
        assert_eq!(out.input_ids, vec![0]);
        assert_eq!(out.valid_token_mask, vec![1u8]);
        assert_eq!(out.gate_force_random, vec![0u8]);
        // so = 4 - 1 % 4 = 3, ap = 2, start = -1: column 0 is before zero,
        // columns 1..=4 are inside, column 5 is at or past kv_len.
        assert_eq!(out.kv_index, vec![-1, 3, 4, 5, 6, -1]);
    }

    #[test]
    fn dflash_disabled_masks_produce_no_output() {
        let out = dflash_get_input(
            &[8i32],
            &[0i32],
            &[0i32],
            &[0i32],
            1,
            4,
            2,
            false,
            false,
            2,
            1,
        )
        .expect("masks disabled");
        assert!(out.valid_token_mask.is_empty());
        assert!(out.gate_force_random.is_empty());
        assert_eq!(out.kv_index, vec![8, 9]);
    }

    #[test]
    fn dflash_does_not_write_disabled_mask_tensors() {
        let mut slot = [8i32];
        let mut positions = [0i32];
        let mut ftp = [0i32];
        let mut last_valid_offset = [0i32];
        let mut newx = [0i32];
        let mut positions_out = [0i32];
        let mut input_ids = [0i32];
        let mut mask = [7u8; 2];
        let mut gate = [7u8; 2];
        let mut kv_index = [0i32; 2];
        let mut t_slot = tensor_1d(&mut slot, dtype::I32);
        let mut t_positions = tensor_1d(&mut positions, dtype::I32);
        let mut t_ftp = tensor_1d(&mut ftp, dtype::I32);
        let mut t_last = tensor_1d(&mut last_valid_offset, dtype::I32);
        let mut t_newx = tensor_2d(&mut newx, 1, 1, dtype::I32);
        let mut t_pos_out = tensor_2d(&mut positions_out, 1, 1, dtype::I32);
        let mut t_ids = tensor_2d(&mut input_ids, 1, 1, dtype::I32);
        let mut t_mask = tensor_2d_u8(&mut mask, 1, 1, dtype::U8);
        let mut t_gate = tensor_2d_u8(&mut gate, 1, 1, dtype::U8);
        let mut t_kv = tensor_2d(&mut kv_index, 1, 2, dtype::I32);
        // SAFETY: all descriptors point at live buffers for the call.
        let code = unsafe {
            ffi::d41f_dflash_get_input(
                &mut t_slot,
                &mut t_positions,
                &mut t_ftp,
                &mut t_last,
                &mut t_newx,
                &mut t_pos_out,
                &mut t_ids,
                &mut t_mask,
                &mut t_gate,
                &mut t_kv,
                4,
                2,
                0,
                0,
                2,
                1,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::OK, "unexpected error: {}", last_error());
        assert_eq!(newx, [9]);
        assert_eq!(positions_out, [1]);
        assert_eq!(input_ids, [0]);
        assert_eq!(kv_index, [8, 9]);
        assert_eq!(
            mask,
            [7u8, 7],
            "disabled valid_token_mask_out must stay untouched"
        );
        assert_eq!(
            gate,
            [7u8, 7],
            "disabled gate_force_random_out must stay untouched"
        );
    }

    #[test]
    fn dflash_writes_each_mask_as_one_u8_byte() {
        // Enabled masks over a (1, 1) u8 tensor with a sentinel byte behind it:
        // exactly one byte is written per element. An i32 store would clobber
        // the second byte with 0, so this pins the one-byte contract.
        let mut slot = [8i32];
        let mut positions = [0i32];
        let mut ftp = [0i32];
        let mut last_valid_offset = [0i32];
        let mut newx = [0i32];
        let mut positions_out = [0i32];
        let mut input_ids = [0i32];
        let mut mask = [7u8; 8];
        let mut gate = [7u8; 8];
        let mut kv_index = [0i32; 2];
        let mut t_slot = tensor_1d(&mut slot, dtype::I32);
        let mut t_positions = tensor_1d(&mut positions, dtype::I32);
        let mut t_ftp = tensor_1d(&mut ftp, dtype::I32);
        let mut t_last = tensor_1d(&mut last_valid_offset, dtype::I32);
        let mut t_newx = tensor_2d(&mut newx, 1, 1, dtype::I32);
        let mut t_pos_out = tensor_2d(&mut positions_out, 1, 1, dtype::I32);
        let mut t_ids = tensor_2d(&mut input_ids, 1, 1, dtype::I32);
        let mut t_mask = tensor_2d_u8(&mut mask, 1, 1, dtype::U8);
        let mut t_gate = tensor_2d_u8(&mut gate, 1, 1, dtype::U8);
        let mut t_kv = tensor_2d(&mut kv_index, 1, 2, dtype::I32);
        // SAFETY: all descriptors point at live buffers for the call.
        let code = unsafe {
            ffi::d41f_dflash_get_input(
                &mut t_slot,
                &mut t_positions,
                &mut t_ftp,
                &mut t_last,
                &mut t_newx,
                &mut t_pos_out,
                &mut t_ids,
                &mut t_mask,
                &mut t_gate,
                &mut t_kv,
                4,
                2,
                1,
                1,
                2,
                1,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::OK, "unexpected error: {}", last_error());
        assert_eq!(mask[0], BOOL_TRUE);
        assert_eq!(gate[0], BOOL_FALSE);
        assert_eq!(
            &mask[1..],
            &[7u8; 7],
            "no byte beyond the element may change"
        );
        assert_eq!(
            &gate[1..],
            &[7u8; 7],
            "no byte beyond the element may change"
        );
    }

    #[test]
    fn load_kv_index_rejects_non_i32_inputs() {
        let mut offset_len = [0i32, 1];
        let mut out = [0i32; 2];
        let mut t_offsets = tensor_2d(&mut offset_len, 1, 2, dtype::F32);
        let mut t_out = tensor_2d(&mut out, 1, 2, dtype::I32);
        // SAFETY: descriptors point at live buffers; the call rejects on dtype.
        let code = unsafe {
            ffi::d41f_load_kv_index(
                &mut t_offsets,
                core::ptr::null(),
                &mut t_out,
                2,
                0,
                0,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_UNSUPPORTED);
        assert!(
            last_error().contains("i32"),
            "unexpected error: {}",
            last_error()
        );
    }

    #[test]
    fn load_kv_index_rejects_row_count_mismatch() {
        let mut offset_len = [0i32, 1, 0, 1]; // two rows
        let mut out = [0i32; 2]; // one row of width 2
        let mut t_offsets = tensor_2d(&mut offset_len, 2, 2, dtype::I32);
        let mut t_out = tensor_2d(&mut out, 1, 2, dtype::I32);
        // SAFETY: descriptors point at live buffers; the call rejects on shape.
        let code = unsafe {
            ffi::d41f_load_kv_index(
                &mut t_offsets,
                core::ptr::null(),
                &mut t_out,
                2,
                0,
                0,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_SHAPE);
        assert!(
            last_error().contains("rows"),
            "unexpected error: {}",
            last_error()
        );
    }

    #[test]
    fn load_kv_index_rejects_index_length_mismatch() {
        let mut offset_len = [0i32, 1];
        let mut out = [0i32; 2];
        let mut t_offsets = tensor_2d(&mut offset_len, 1, 2, dtype::I32);
        let mut t_out = tensor_2d(&mut out, 1, 2, dtype::I32);
        // SAFETY: descriptors point at live buffers; the scalar is inconsistent
        // with the output width, which is exactly what the shim must reject.
        let code = unsafe {
            ffi::d41f_load_kv_index(
                &mut t_offsets,
                core::ptr::null(),
                &mut t_out,
                3,
                0,
                0,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_SHAPE);
        assert!(
            last_error().contains("index_length"),
            "unexpected error: {}",
            last_error()
        );
    }

    #[test]
    fn load_kv_index_rejects_missing_block_table() {
        let mut offset_len = [0i32, 1];
        let mut out = [0i32; 2];
        let mut t_offsets = tensor_2d(&mut offset_len, 1, 2, dtype::I32);
        let mut t_out = tensor_2d(&mut out, 1, 2, dtype::I32);
        // SAFETY: descriptors point at live buffers; the null table is rejected
        // before any dereference.
        let code = unsafe {
            ffi::d41f_load_kv_index(
                &mut t_offsets,
                core::ptr::null(),
                &mut t_out,
                2,
                4,
                1,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_INVALID);
        assert!(
            last_error().contains("flatten_block_tables"),
            "unexpected error: {}",
            last_error()
        );
    }

    #[test]
    fn load_kv_index_rejects_undersized_block_table() {
        // offset 3 / len 5 with block_size 4 reads blocks 0 and 1.
        let mut offset_len = [3i32, 5];
        let mut table = [0i32];
        let mut out = [0i32; 8];
        let mut t_offsets = tensor_2d(&mut offset_len, 1, 2, dtype::I32);
        let mut t_table = tensor_1d(&mut table, dtype::I32);
        let mut t_out = tensor_2d(&mut out, 1, 8, dtype::I32);
        // SAFETY: descriptors point at live buffers; the bound check fires
        // before the fill and leaves `out` untouched.
        let code = unsafe {
            ffi::d41f_load_kv_index(
                &mut t_offsets,
                &mut t_table,
                &mut t_out,
                8,
                4,
                1,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_SHAPE);
        assert!(
            last_error().contains("block table"),
            "unexpected error: {}",
            last_error()
        );
        assert_eq!(out, [0i32; 8], "a rejected call must not write");
    }

    #[test]
    fn load_kv_index_rejects_paged_mode_with_zero_block_size() {
        let mut offset_len = [0i32, 1];
        let mut table = [0i32];
        let mut out = [0i32; 2];
        let mut t_offsets = tensor_2d(&mut offset_len, 1, 2, dtype::I32);
        let mut t_table = tensor_1d(&mut table, dtype::I32);
        let mut t_out = tensor_2d(&mut out, 1, 2, dtype::I32);
        // SAFETY: descriptors point at live buffers; the divide-by-zero
        // configuration is rejected before the lookup.
        let code = unsafe {
            ffi::d41f_load_kv_index(
                &mut t_offsets,
                &mut t_table,
                &mut t_out,
                2,
                0,
                1,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_INVALID);
        assert!(
            last_error().contains("block_size"),
            "unexpected error: {}",
            last_error()
        );
    }

    /// Smallest valid dflash call; a test overrides one field to build a
    /// rejection case. The buffers are deliberately sized to the fields.
    struct DflashHarness {
        slot: [i32; 1],
        positions: [i32; 1],
        ftp: [i32; 1],
        last_valid_offset: [i32; 1],
        newx: [i32; 1],
        positions_out: [i32; 1],
        input_ids: [i32; 1],
        mask: [u8; 1],
        gate: [u8; 1],
        kv_index: [i32; 2],
        slots: i64,
        padded_kv_len: i32,
        has_mask: i32,
        has_gate: i32,
        mask_dtype: i32,
        mask_cols: i64,
        kv_cols: i64,
    }

    impl DflashHarness {
        fn new() -> Self {
            Self {
                slot: [8],
                positions: [0],
                ftp: [0],
                last_valid_offset: [0],
                newx: [0],
                positions_out: [0],
                input_ids: [0],
                mask: [0],
                gate: [0],
                kv_index: [0; 2],
                slots: 1,
                padded_kv_len: 2,
                has_mask: 1,
                has_gate: 1,
                mask_dtype: dtype::U8,
                mask_cols: 1,
                kv_cols: 2,
            }
        }

        // SAFETY: every descriptor points at a field of `self`, which outlives
        // the call; the shapes are the ones the test asked for.
        fn run(&mut self) -> i32 {
            let rows = self.ftp.len() as i64 * self.slots;
            let mut t_slot = tensor_1d(&mut self.slot, dtype::I32);
            let mut t_positions = tensor_1d(&mut self.positions, dtype::I32);
            let mut t_ftp = tensor_1d(&mut self.ftp, dtype::I32);
            let mut t_last = tensor_1d(&mut self.last_valid_offset, dtype::I32);
            let mut t_newx = tensor_2d(&mut self.newx, 1, self.slots, dtype::I32);
            let mut t_pos_out = tensor_2d(&mut self.positions_out, 1, self.slots, dtype::I32);
            let mut t_ids = tensor_2d(&mut self.input_ids, 1, self.slots, dtype::I32);
            let mut t_mask = tensor_2d_u8(&mut self.mask, 1, self.mask_cols, self.mask_dtype);
            let mut t_gate = tensor_2d_u8(&mut self.gate, 1, self.slots, dtype::U8);
            let mut t_kv = tensor_2d(&mut self.kv_index, rows, self.kv_cols, dtype::I32);
            // SAFETY: descriptors point at live fields of `self`.
            unsafe {
                ffi::d41f_dflash_get_input(
                    &mut t_slot,
                    &mut t_positions,
                    &mut t_ftp,
                    &mut t_last,
                    &mut t_newx,
                    &mut t_pos_out,
                    &mut t_ids,
                    &mut t_mask,
                    &mut t_gate,
                    &mut t_kv,
                    4,
                    self.padded_kv_len,
                    self.has_mask,
                    self.has_gate,
                    2,
                    1,
                    core::ptr::null_mut(),
                )
            }
        }
    }

    #[test]
    fn dflash_rejects_non_u8_mask_tensor() {
        let mut harness = DflashHarness::new();
        harness.mask_dtype = dtype::I32; // one-byte bool contract only
        let code = harness.run();
        assert_eq!(code, status::ERR_UNSUPPORTED);
        assert!(
            last_error().contains("u8"),
            "unexpected error: {}",
            last_error()
        );
    }

    #[test]
    fn dflash_rejects_padded_kv_len_mismatch() {
        let mut harness = DflashHarness::new();
        harness.padded_kv_len = 3; // the tensor stays (1, 2)
        let code = harness.run();
        assert_eq!(code, status::ERR_SHAPE);
        assert!(
            last_error().contains("padded_kv_len"),
            "unexpected error: {}",
            last_error()
        );
    }

    #[test]
    fn dflash_rejects_mask_shape_mismatch() {
        let mut harness = DflashHarness::new();
        harness.mask_cols = 2; // the other outputs are (1, 1)
        let code = harness.run();
        assert_eq!(code, status::ERR_SHAPE);
        assert!(
            last_error().contains("disagree"),
            "unexpected error: {}",
            last_error()
        );
    }

    #[test]
    fn dflash_rejects_ftp_out_of_range() {
        let mut harness = DflashHarness::new();
        harness.ftp = [5]; // total_q is 1
        let code = harness.run();
        assert_eq!(code, status::ERR_SHAPE);
        assert!(
            last_error().contains("ftp[0]"),
            "unexpected error: {}",
            last_error()
        );
    }
}

/// CUDA vs host-oracle parity for this group's dispatching entries.
///
/// Compiled only in a `DS41F_WITH_CUDA_OPS=1` test build (the sandbox reports
/// zero of these even under `--ignored`). On a GPU host run:
/// `cargo test -p ds41f-shim -- --ignored cuda_parity`.
///
/// Each test first asserts `d41f_cuda_ops_active() == 1`, then asserts the
/// variant name recorded by the launcher after every dispatch, so a
/// host-reference build cannot pass as a CUDA run. All tensors live in
/// `cudaMalloc` memory: the kernels are device code.
#[cfg(all(test, ds41f_cuda_ops))]
mod cuda_parity {
    use super::*;
    use core::ffi::c_void;
    use ds41f_sys::abi::status;

    extern "C" {
        fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
        fn cudaFree(ptr: *mut c_void) -> i32;
        fn d41f_cuda_ops_active() -> u32;
        fn d41f_cuda_w4a_idx_kv_variant_count() -> i32;
        fn d41f_cuda_w4a_idx_kv_last_variant() -> *const core::ffi::c_char;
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

        fn put<T: Copy>(&self, values: &[T]) {
            assert_eq!(core::mem::size_of_val(values), self.bytes, "put size");
            let rc = unsafe { cudaMemcpy(self.ptr, values.as_ptr().cast(), self.bytes, H2D) };
            assert_eq!(rc, 0, "cudaMemcpy H2D");
        }

        fn get<T: Copy>(&self, values: &mut [T]) {
            assert_eq!(core::mem::size_of_val(values), self.bytes, "get size");
            let rc = unsafe { cudaMemcpy(values.as_mut_ptr().cast(), self.ptr, self.bytes, D2H) };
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

    fn ti32(ptr: *mut c_void, len: i64) -> Tensor {
        Tensor {
            data: ptr,
            shape: [len, 0, 0, 0],
            stride: [1, 0, 0, 0],
            ndim: 1,
            dtype: dtype::I32,
        }
    }

    fn t2(ptr: *mut c_void, rows: i64, cols: i64, code: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [rows, cols, 0, 0],
            stride: [cols, 1, 0, 0],
            ndim: 2,
            dtype: code,
        }
    }

    fn det(len: usize, seed: u32) -> Vec<i32> {
        let mut state = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 8) & 0x3fff) as i32
            })
            .collect()
    }

    fn assert_cuda_path() {
        assert_eq!(unsafe { d41f_cuda_ops_active() }, 1, "not a CUDA build");
        assert_eq!(
            unsafe { d41f_cuda_w4a_idx_kv_variant_count() },
            13,
            "launcher variant count"
        );
    }

    fn assert_variant(expected: &str) {
        let ptr = unsafe { d41f_cuda_w4a_idx_kv_last_variant() };
        assert!(!ptr.is_null(), "no variant recorded");
        let got = unsafe { core::ffi::CStr::from_ptr(ptr) }
            .to_str()
            .expect("variant name is utf8");
        assert_eq!(got, expected, "dispatch selected the wrong variant");
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_load_kv_index() {
        assert_cuda_path();
        // Bound variants: contig_bs0_len1024, ring_bs64_len1500, bt1_bs64_len1024.
        let rows = 6i64;
        for (index_length, block_size, has_block_tables, variant) in [
            (1024i32, 0i32, false, "load_kv_index_tl/contig_bs0_len1024"),
            (1500, 64, false, "load_kv_index_tl/ring_bs64_len1500"),
            (1024, 64, true, "load_kv_index_tl/bt1_bs64_len1024"),
        ] {
            let mut offset_len = det((rows * 2) as usize, 41);
            for row in 0..rows as usize {
                offset_len[row * 2] = (row as i32) * 29;
                offset_len[row * 2 + 1] = index_length;
            }
            let mut table = det(64, 42);
            for value in table.iter_mut() {
                *value %= 64;
            }
            let mut cuda_out = vec![0x5a5a_5a5ai32; (rows * index_length as i64) as usize];
            let mut ref_out = cuda_out.clone();

            let d_off = Dev::new(core::mem::size_of_val(&offset_len[..]));
            d_off.put(&offset_len);
            let d_table = Dev::new(core::mem::size_of_val(&table[..]));
            d_table.put(&table);
            let d_out = Dev::new(core::mem::size_of_val(&cuda_out[..]));
            d_out.put(&cuda_out);

            let t_off = t2(d_off.ptr, rows, 2, dtype::I32);
            let t_table = ti32(d_table.ptr, table.len() as i64);
            let mut t_out = t2(d_out.ptr, rows, index_length as i64, dtype::I32);
            let table_ptr = if has_block_tables {
                &t_table as *const Tensor
            } else {
                core::ptr::null()
            };
            let code = unsafe {
                ffi::d41f_load_kv_index_impl(
                    &t_off,
                    table_ptr,
                    &mut t_out,
                    index_length,
                    block_size,
                    i32::from(has_block_tables),
                    crate::stream::entry_or_refuse("d41f_load_kv_index_impl"),
                )
            };
            assert_eq!(code, status::OK, "{variant}: {}", crate::last_error());
            assert_variant(variant);
            d_out.get(&mut cuda_out);

            let t_off = t2(offset_len.as_mut_ptr().cast(), rows, 2, dtype::I32);
            let t_table = ti32(table.as_mut_ptr().cast(), table.len() as i64);
            let mut t_out = t2(ref_out.as_mut_ptr().cast(), rows, index_length as i64, dtype::I32);
            let table_ptr = if has_block_tables {
                &t_table as *const Tensor
            } else {
                core::ptr::null()
            };
            let code = unsafe {
                ffi::d41f_load_kv_index_ref(
                    &t_off,
                    table_ptr,
                    &mut t_out,
                    index_length,
                    block_size,
                    i32::from(has_block_tables),
                    crate::stream::entry_or_refuse("d41f_load_kv_index_ref"),
                )
            };
            assert_eq!(code, status::OK, "ref {variant}: {}", crate::last_error());
            assert_eq!(cuda_out, ref_out, "{variant}: element mismatch");
        }
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_dflash_get_input() {
        assert_cuda_path();
        // Bound variants: swa128_pad256_m0_g0 and swa64_pad512_m1_g1.
        for (swa_block_size, padded_kv_len, has_masks, slots, kv_len, window_size, variant) in [
            (
                128i32,
                256i32,
                false,
                3i64,
                200i32,
                32i32,
                "get_fused_dflash_get_input_tl/swa128_pad256_m0_g0",
            ),
            (
                64,
                512,
                true,
                2,
                480,
                64,
                "get_fused_dflash_get_input_tl/swa64_pad512_m1_g1",
            ),
        ] {
            let real_cnt = 6i64;
            let total_q = 8i64;
            let mut slot = det(total_q as usize, 51);
            let mut positions = det(total_q as usize, 52);
            for value in positions.iter_mut() {
                *value %= 4096;
            }
            for value in slot.iter_mut() {
                *value %= 100000;
            }
            let mut ftp = det(real_cnt as usize, 53);
            for (req, value) in ftp.iter_mut().enumerate() {
                *value = if req % 3 == 0 { -1 } else { (req as i32) % total_q as i32 };
            }
            let mut last_valid = det(real_cnt as usize, 54);
            for value in last_valid.iter_mut() {
                *value %= 1000;
            }
            let out_len = (real_cnt * slots) as usize;
            let kv_len_total = out_len * padded_kv_len as usize;
            let mut cuda_newx = vec![0i32; out_len];
            let mut cuda_pos = vec![0i32; out_len];
            let mut cuda_ids = vec![0i32; out_len];
            let mut cuda_kv = vec![0x5a5a_5a5ai32; kv_len_total];
            let mut cuda_mask = vec![0u8; out_len];
            let mut cuda_gate = vec![0u8; out_len];
            let mut ref_newx = cuda_newx.clone();
            let mut ref_pos = cuda_pos.clone();
            let mut ref_ids = cuda_ids.clone();
            let mut ref_kv = cuda_kv.clone();
            let mut ref_mask = cuda_mask.clone();
            let mut ref_gate = cuda_gate.clone();

            let dev = |bytes: usize| Dev::new(bytes);
            let d_slot = dev(core::mem::size_of_val(&slot[..]));
            d_slot.put(&slot);
            let d_pos_in = dev(core::mem::size_of_val(&positions[..]));
            d_pos_in.put(&positions);
            let d_ftp = dev(core::mem::size_of_val(&ftp[..]));
            d_ftp.put(&ftp);
            let d_last = dev(core::mem::size_of_val(&last_valid[..]));
            d_last.put(&last_valid);
            let d_newx = dev(core::mem::size_of_val(&cuda_newx[..]));
            d_newx.put(&cuda_newx);
            let d_pos_out = dev(core::mem::size_of_val(&cuda_pos[..]));
            d_pos_out.put(&cuda_pos);
            let d_ids = dev(core::mem::size_of_val(&cuda_ids[..]));
            d_ids.put(&cuda_ids);
            let d_kv = dev(core::mem::size_of_val(&cuda_kv[..]));
            d_kv.put(&cuda_kv);
            let d_mask = dev(core::mem::size_of_val(&cuda_mask[..]));
            d_mask.put(&cuda_mask);
            let d_gate = dev(core::mem::size_of_val(&cuda_gate[..]));
            d_gate.put(&cuda_gate);

            let t_slot = ti32(d_slot.ptr, total_q);
            let t_pos_in = ti32(d_pos_in.ptr, total_q);
            let t_ftp = ti32(d_ftp.ptr, real_cnt);
            let t_last = ti32(d_last.ptr, real_cnt);
            let mut t_newx = t2(d_newx.ptr, real_cnt, slots, dtype::I32);
            let mut t_pos_out = t2(d_pos_out.ptr, real_cnt, slots, dtype::I32);
            let mut t_ids = t2(d_ids.ptr, real_cnt, slots, dtype::I32);
            let mut t_kv = t2(d_kv.ptr, real_cnt * slots, padded_kv_len as i64, dtype::I32);
            let mut t_mask = t2(d_mask.ptr, real_cnt, slots, dtype::U8);
            let mut t_gate = t2(d_gate.ptr, real_cnt, slots, dtype::U8);
            let (mask_ptr, gate_ptr) = if has_masks {
                (&mut t_mask as *mut Tensor, &mut t_gate as *mut Tensor)
            } else {
                (core::ptr::null_mut(), core::ptr::null_mut())
            };
            let has = i32::from(has_masks);
            let code = unsafe {
                ffi::d41f_dflash_get_input_impl(
                    &t_slot,
                    &t_pos_in,
                    &t_ftp,
                    &t_last,
                    &mut t_newx,
                    &mut t_pos_out,
                    &mut t_ids,
                    mask_ptr,
                    gate_ptr,
                    &mut t_kv,
                    swa_block_size,
                    padded_kv_len,
                    has,
                    has,
                    kv_len,
                    window_size,
                    crate::stream::entry_or_refuse("d41f_dflash_get_input_impl"),
                )
            };
            assert_eq!(code, status::OK, "{variant}: {}", crate::last_error());
            assert_variant(variant);
            d_newx.get(&mut cuda_newx);
            d_pos_out.get(&mut cuda_pos);
            d_ids.get(&mut cuda_ids);
            d_kv.get(&mut cuda_kv);
            d_mask.get(&mut cuda_mask);
            d_gate.get(&mut cuda_gate);

            let t_slot = ti32(slot.as_mut_ptr().cast(), total_q);
            let t_pos_in = ti32(positions.as_mut_ptr().cast(), total_q);
            let t_ftp = ti32(ftp.as_mut_ptr().cast(), real_cnt);
            let t_last = ti32(last_valid.as_mut_ptr().cast(), real_cnt);
            let mut t_newx = t2(ref_newx.as_mut_ptr().cast(), real_cnt, slots, dtype::I32);
            let mut t_pos_out = t2(ref_pos.as_mut_ptr().cast(), real_cnt, slots, dtype::I32);
            let mut t_ids = t2(ref_ids.as_mut_ptr().cast(), real_cnt, slots, dtype::I32);
            let mut t_kv = t2(
                ref_kv.as_mut_ptr().cast(),
                real_cnt * slots,
                padded_kv_len as i64,
                dtype::I32,
            );
            let mut t_mask = t2(ref_mask.as_mut_ptr().cast(), real_cnt, slots, dtype::U8);
            let mut t_gate = t2(ref_gate.as_mut_ptr().cast(), real_cnt, slots, dtype::U8);
            let (mask_ptr, gate_ptr) = if has_masks {
                (&mut t_mask as *mut Tensor, &mut t_gate as *mut Tensor)
            } else {
                (core::ptr::null_mut(), core::ptr::null_mut())
            };
            let code = unsafe {
                ffi::d41f_dflash_get_input_ref(
                    &t_slot,
                    &t_pos_in,
                    &t_ftp,
                    &t_last,
                    &mut t_newx,
                    &mut t_pos_out,
                    &mut t_ids,
                    mask_ptr,
                    gate_ptr,
                    &mut t_kv,
                    swa_block_size,
                    padded_kv_len,
                    has,
                    has,
                    kv_len,
                    window_size,
                    crate::stream::entry_or_refuse("d41f_dflash_get_input_ref"),
                )
            };
            assert_eq!(code, status::OK, "ref {variant}: {}", crate::last_error());
            assert_eq!(cuda_newx, ref_newx, "{variant}: newx mismatch");
            assert_eq!(cuda_pos, ref_pos, "{variant}: positions mismatch");
            assert_eq!(cuda_ids, ref_ids, "{variant}: input_ids mismatch");
            assert_eq!(cuda_kv, ref_kv, "{variant}: kv_index mismatch");
            assert_eq!(cuda_mask, ref_mask, "{variant}: valid_token_mask mismatch");
            assert_eq!(cuda_gate, ref_gate, "{variant}: gate_force_random mismatch");
        }
    }
}
