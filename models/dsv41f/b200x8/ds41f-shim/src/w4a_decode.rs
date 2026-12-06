//! w4a_decode - safe Rust wrappers for the "decode" operator group.
//!
//! Upstream modules: `prepare_decode_metadata.py` (`prepare_v4_decode_metadata_tl`,
//! `copy_block_tables_tl`) and `prepare_cp_mirror.py` (`prepare_cp_mirror_tl`,
//! which the port splits into a prefix and a scatter phase because the table the
//! first kernel writes is a real argument in this ABI). Contract:
//! `csrc/d41f_abi_w4a_decode.h`.
//!
//! The three mask outputs (`valid_token_mask`, `gate_force_random`,
//! `fix_routing_mask`) are u8 holding exactly 0 or 1 (dtype 6), matching
//! upstream's `T.bool`; the shim rejects every other dtype, and
//! `is_placeholder` arrives the same way. Ratio tuples are `&[i32]` and become
//! the ABI's `d41f_ratio_table`, host memory the shim only reads during the call.
//!
//! Every wrapper allocates its outputs, returns them row-major, and keeps the
//! row lengths of the ratio rows explicit: upstream binds those lengths
//! independently of the token count, so the pad is part of the contract and is
//! never written.

#![allow(dead_code)]

#[cfg(not(ds41f_shim_stub))]
use core::ffi::c_void;

#[cfg(not(ds41f_shim_stub))]
use ds41f_sys::abi::{dtype, Tensor};

/// `query_indices` value of a placeholder sequence (upstream sentinel).
pub const PLACEHOLDER_QUERY_INDEX: i32 = 998244353;
/// `slot_mapping_store_ca` value of a token that does not close a ratio group.
pub const PAD_SLOT: i32 = -1;
/// `mirror_cp_index` value of a mirrored position with no source token.
pub const MIRROR_PAD: i32 = -1;

/// Ratio tuples of the three compression families (`ca`, `dense`, `sparse`).
///
/// An empty family is allowed: upstream keeps one dummy row for it
/// (`max(len(tuple), 1)`), the kernel writes nothing there and the wrapper
/// leaves that row at its initial value.
#[derive(Debug, Clone, Copy, Default)]
pub struct DecodeRatios<'a> {
    pub ca: &'a [i32],
    pub dense: &'a [i32],
    pub sparse: &'a [i32],
}

/// The runtime form of `prepare_v4_decode_metadata_tl`'s factory arguments.
///
/// `total_q` is the per-token extent of every 1-D output, and the four `*_stride`
/// fields are the row lengths of the ratio-row outputs (upstream's dynamic
/// `klen_stride`, `kv_ca_stride`, `pos_ca_stride` and `slot_ca_stride`). Each
/// stride must cover `total_q`; anything beyond it is a pad the shim leaves
/// untouched.
#[derive(Debug, Clone, Copy)]
pub struct DecodeMetadataLayout {
    pub total_q: usize,
    pub max_seqlen_q: usize,
    pub max_num_blocks: usize,
    pub window_size: usize,
    pub swa_block_size: usize,
    pub block_size: usize,
    pub force_load_balance: bool,
    pub klen_stride: usize,
    pub kv_ca_stride: usize,
    pub positions_c_stride: usize,
    pub slot_ca_stride: usize,
}

/// The 13 per-token outputs of [`prepare_decode_metadata`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeMetadataOutputs {
    /// `seqlens_k - seqlens_q + j` per written token.
    pub positions: Vec<i32>,
    /// u8 mask: 0 for a placeholder sequence, 1 otherwise.
    pub valid_token_mask: Vec<u8>,
    /// u8 mask: the `force_load_balance` flag.
    pub gate_force_random: Vec<u8>,
    /// u8 mask: always 0.
    pub fix_routing_mask: Vec<u8>,
    /// `pos + 1` per written token.
    pub context_lens: Vec<i32>,
    /// `num_sparse_rows * klen_stride`: `(pos + 1) / sparse_ratios[r]`.
    pub klen: Vec<i32>,
    /// `num_dense_rows * kv_ca_stride * 2`: `(q_off * max_num_blocks * tpb, len)`.
    pub kv_ca_index_offset_len: Vec<i32>,
    /// `total_q * 2`: `(window offset, window length)`.
    pub kv_swa_index_offset_len: Vec<i32>,
    /// `state_id * swa_block_size + pos % swa_block_size`.
    pub slot_mapping_store_swa: Vec<i32>,
    /// Sequence index, or [`PLACEHOLDER_QUERY_INDEX`] for a placeholder.
    pub query_indices: Vec<i32>,
    /// `state_block_idx_in[i]` broadcast to the sequence's tokens.
    pub state_block_idx_out: Vec<i32>,
    /// `num_ca_rows * positions_c_stride`: compressed position per ratio row.
    pub positions_c: Vec<i32>,
    /// `num_ca_rows * slot_ca_stride`: block-table slot, or [`PAD_SLOT`].
    pub slot_mapping_store_ca: Vec<i32>,
}

/// Rows of one ratio family: upstream's `max(len(tuple), 1)` dummy-row rule.
fn ratio_rows(table: &[i32]) -> usize {
    table.len().max(1)
}

fn fits_i32(value: usize, what: &str) -> Result<i32, String> {
    i32::try_from(value).map_err(|_| format!("{what} {value} does not fit in i32"))
}

#[cfg(not(ds41f_shim_stub))]
mod ffi {
    use core::ffi::c_void;

    use ds41f_sys::abi::Tensor;

    /// Runtime form of an upstream ratio tuple (see d41f_abi_w4a_decode.h).
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct RatioTable {
        pub values: *const i32,
        pub count: i32,
    }

    extern "C" {
        #[allow(clippy::too_many_arguments)]
        pub fn d41f_prepare_decode_metadata(
            seqlens_q: *const Tensor,
            seqlens_k: *const Tensor,
            cu_seqlens_q: *const Tensor,
            block_tables_in: *const Tensor,
            block_tables_offsets: *const Tensor,
            state_block_idx_in: *const Tensor,
            is_placeholder: *const Tensor,
            ca_ratios: *const RatioTable,
            dense_ratios: *const RatioTable,
            sparse_ratios: *const RatioTable,
            max_seqlen_q: i32,
            max_num_blocks: i32,
            window_size: i32,
            swa_block_size: i32,
            block_size: i32,
            force_load_balance: i32,
            positions: *mut Tensor,
            valid_token_mask: *mut Tensor,
            gate_force_random: *mut Tensor,
            fix_routing_mask: *mut Tensor,
            context_lens: *mut Tensor,
            klen: *mut Tensor,
            kv_ca_index_offset_len: *mut Tensor,
            kv_swa_index_offset_len: *mut Tensor,
            slot_mapping_store_swa: *mut Tensor,
            query_indices: *mut Tensor,
            state_block_idx_out: *mut Tensor,
            positions_c: *mut Tensor,
            slot_mapping_store_ca: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;

        pub fn d41f_copy_block_tables(
            seqlens_q: *const Tensor,
            cu_seqlens_q: *const Tensor,
            block_tables_in: *const Tensor,
            block_tables_offsets: *const Tensor,
            block_tables_out: *mut Tensor,
            max_seqlen_q: i32,
            max_num_blocks: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn d41f_prepare_cp_mirror_prefix(
            cu_seqlens_q: *const Tensor,
            cu_seqlens_k: *const Tensor,
            cu_lens: *mut Tensor,
            cp_size: i32,
            compress_ratios: *const RatioTable,
            stream: *mut c_void,
        ) -> i32;

        #[allow(clippy::too_many_arguments)]
        pub fn d41f_prepare_cp_mirror_scatter(
            cu_seqlens_q: *const Tensor,
            cu_seqlens_k: *const Tensor,
            cu_lens: *const Tensor,
            mirror_cp_reverse_index: *mut Tensor,
            mirror_cp_index: *mut Tensor,
            ks_out: *mut Tensor,
            ke_out: *mut Tensor,
            cp_size: i32,
            cp_rank: i32,
            compress_ratios: *const RatioTable,
            stream: *mut c_void,
        ) -> i32;
        /* Host-oracle alias of the entry above: same contract, computed on the
         * host. Always linked; the parity harness compares the two. */
        #[allow(clippy::too_many_arguments)]
        pub fn d41f_prepare_decode_metadata_ref(
            seqlens_q: *const Tensor,
            seqlens_k: *const Tensor,
            cu_seqlens_q: *const Tensor,
            block_tables_in: *const Tensor,
            block_tables_offsets: *const Tensor,
            state_block_idx_in: *const Tensor,
            is_placeholder: *const Tensor,
            ca_ratios: *const RatioTable,
            dense_ratios: *const RatioTable,
            sparse_ratios: *const RatioTable,
            max_seqlen_q: i32,
            max_num_blocks: i32,
            window_size: i32,
            swa_block_size: i32,
            block_size: i32,
            force_load_balance: i32,
            positions: *mut Tensor,
            valid_token_mask: *mut Tensor,
            gate_force_random: *mut Tensor,
            fix_routing_mask: *mut Tensor,
            context_lens: *mut Tensor,
            klen: *mut Tensor,
            kv_ca_index_offset_len: *mut Tensor,
            kv_swa_index_offset_len: *mut Tensor,
            slot_mapping_store_swa: *mut Tensor,
            query_indices: *mut Tensor,
            state_block_idx_out: *mut Tensor,
            positions_c: *mut Tensor,
            slot_mapping_store_ca: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;
        pub fn d41f_copy_block_tables_ref(
            seqlens_q: *const Tensor,
            cu_seqlens_q: *const Tensor,
            block_tables_in: *const Tensor,
            block_tables_offsets: *const Tensor,
            block_tables_out: *mut Tensor,
            max_seqlen_q: i32,
            max_num_blocks: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn d41f_prepare_cp_mirror_prefix_ref(
            cu_seqlens_q: *const Tensor,
            cu_seqlens_k: *const Tensor,
            cu_lens: *mut Tensor,
            cp_size: i32,
            compress_ratios: *const RatioTable,
            stream: *mut c_void,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn d41f_prepare_cp_mirror_scatter_ref(
            cu_seqlens_q: *const Tensor,
            cu_seqlens_k: *const Tensor,
            cu_lens: *const Tensor,
            mirror_cp_reverse_index: *mut Tensor,
            mirror_cp_index: *mut Tensor,
            ks_out: *mut Tensor,
            ke_out: *mut Tensor,
            cp_size: i32,
            cp_rank: i32,
            compress_ratios: *const RatioTable,
            stream: *mut c_void,
        ) -> i32;

    }

    #[cfg(all(ds41f_cuda_ops, not(test)))]
    pub use self::d41f_copy_block_tables as entry_copy_block_tables;
    #[cfg(any(not(ds41f_cuda_ops), test))]
    pub use self::d41f_copy_block_tables_ref as entry_copy_block_tables;
    #[cfg(all(ds41f_cuda_ops, not(test)))]
    pub use self::d41f_prepare_cp_mirror_prefix as entry_prepare_cp_mirror_prefix;
    #[cfg(any(not(ds41f_cuda_ops), test))]
    pub use self::d41f_prepare_cp_mirror_prefix_ref as entry_prepare_cp_mirror_prefix;
    #[cfg(all(ds41f_cuda_ops, not(test)))]
    pub use self::d41f_prepare_cp_mirror_scatter as entry_prepare_cp_mirror_scatter;
    #[cfg(any(not(ds41f_cuda_ops), test))]
    pub use self::d41f_prepare_cp_mirror_scatter_ref as entry_prepare_cp_mirror_scatter;
    #[cfg(all(ds41f_cuda_ops, not(test)))]
    pub use self::d41f_prepare_decode_metadata as entry_prepare_decode_metadata;
    #[cfg(any(not(ds41f_cuda_ops), test))]
    pub use self::d41f_prepare_decode_metadata_ref as entry_prepare_decode_metadata;
}
/// Row-major int32 descriptor with an explicit row stride (in elements).
#[cfg(not(ds41f_shim_stub))]
fn row_major_2d(data: *mut c_void, rows: i64, cols: i64, row_stride: i64) -> Tensor {
    Tensor {
        data,
        shape: [rows, cols, 0, 0],
        stride: [row_stride, 1, 0, 0],
        ndim: 2,
        dtype: dtype::I32,
    }
}

/// Row-major int32 descriptor of `[rows, cols, tail]` with a row pad on axis 0.
#[cfg(not(ds41f_shim_stub))]
fn row_major_3d(data: *mut c_void, rows: i64, cols: i64, tail: i64) -> Tensor {
    Tensor {
        data,
        shape: [rows, cols, tail, 0],
        stride: [cols * tail, tail, 1, 0],
        ndim: 3,
        dtype: dtype::I32,
    }
}

/// Builds the decode-step metadata in one call (upstream
/// `prepare_v4_decode_metadata_tl`).
///
/// `seqlens_q`/`seqlens_k`/`cu_seqlens_q`/`state_block_idx_in`/`is_placeholder`
/// are `n_seq` long and `block_tables_offsets` is `n_seq + 1` long;
/// `cu_seqlens_q[i]` is the INCLUSIVE prefix of `seqlens_q` (`q_base(0) == 0`,
/// `q_base(i) == cu_seqlens_q[i - 1]`), which is how upstream indexes it.
/// Only `min(seqlens_q[i], max_seqlen_q)` tokens per sequence are written, so a
/// longer sequence is truncated. Returns the shim's message when the C++ side
/// rejects the call; nothing is written in that case.
#[allow(clippy::too_many_arguments)]
pub fn prepare_decode_metadata(
    seqlens_q: &[i32],
    seqlens_k: &[i32],
    cu_seqlens_q: &[i32],
    block_tables_in: &[i32],
    block_tables_offsets: &[i32],
    state_block_idx_in: &[i32],
    is_placeholder: &[u8],
    ratios: &DecodeRatios<'_>,
    layout: &DecodeMetadataLayout,
) -> Result<DecodeMetadataOutputs, String> {
    let n_seq = seqlens_q.len();
    if n_seq == 0 {
        return Err("prepare_decode_metadata: empty batch".to_string());
    }
    for (name, len) in [
        ("seqlens_k", seqlens_k.len()),
        ("cu_seqlens_q", cu_seqlens_q.len()),
        ("state_block_idx_in", state_block_idx_in.len()),
        ("is_placeholder", is_placeholder.len()),
    ] {
        if len != n_seq {
            return Err(format!(
                "prepare_decode_metadata: {name} has {len} entries, seqlens_q has {n_seq}"
            ));
        }
    }
    if block_tables_offsets.len() != n_seq + 1 {
        return Err(format!(
            "prepare_decode_metadata: block_tables_offsets has {} entries, expected {}",
            block_tables_offsets.len(),
            n_seq + 1
        ));
    }
    if block_tables_in.is_empty() {
        return Err("prepare_decode_metadata: block_tables_in is empty".to_string());
    }
    if layout.total_q == 0 {
        return Err("prepare_decode_metadata: total_q must be positive".to_string());
    }
    if layout.max_seqlen_q == 0
        || layout.max_num_blocks == 0
        || layout.window_size == 0
        || layout.swa_block_size == 0
        || layout.block_size == 0
    {
        return Err("prepare_decode_metadata: every layout scalar must be positive".to_string());
    }
    for (name, stride) in [
        ("klen_stride", layout.klen_stride),
        ("kv_ca_stride", layout.kv_ca_stride),
        ("positions_c_stride", layout.positions_c_stride),
        ("slot_ca_stride", layout.slot_ca_stride),
    ] {
        if stride < layout.total_q {
            return Err(format!(
                "prepare_decode_metadata: {name} {stride} is below total_q {}",
                layout.total_q
            ));
        }
    }
    for ratio in ratios.ca.iter().chain(ratios.dense).chain(ratios.sparse) {
        if *ratio < 1 || *ratio as usize > layout.block_size {
            return Err(format!(
                "prepare_decode_metadata: ratio {ratio} is outside [1, block_size {}]",
                layout.block_size
            ));
        }
    }

    let rows_sparse = ratio_rows(ratios.sparse);
    let rows_dense = ratio_rows(ratios.dense);
    let rows_ca = ratio_rows(ratios.ca);
    let mut out = DecodeMetadataOutputs {
        positions: vec![0; layout.total_q],
        valid_token_mask: vec![0; layout.total_q],
        gate_force_random: vec![0; layout.total_q],
        fix_routing_mask: vec![0; layout.total_q],
        context_lens: vec![0; layout.total_q],
        klen: vec![0; rows_sparse * layout.klen_stride],
        kv_ca_index_offset_len: vec![0; rows_dense * layout.kv_ca_stride * 2],
        kv_swa_index_offset_len: vec![0; layout.total_q * 2],
        slot_mapping_store_swa: vec![0; layout.total_q],
        query_indices: vec![0; layout.total_q],
        state_block_idx_out: vec![0; layout.total_q],
        positions_c: vec![0; rows_ca * layout.positions_c_stride],
        slot_mapping_store_ca: vec![0; rows_ca * layout.slot_ca_stride],
    };

    #[cfg(not(ds41f_shim_stub))]
    {
        let total_q = layout.total_q as i64;
        let t_sq = Tensor::contiguous_1d(
            seqlens_q.as_ptr().cast_mut().cast(),
            n_seq as i64,
            dtype::I32,
        );
        let t_sk = Tensor::contiguous_1d(
            seqlens_k.as_ptr().cast_mut().cast(),
            n_seq as i64,
            dtype::I32,
        );
        let t_cu = Tensor::contiguous_1d(
            cu_seqlens_q.as_ptr().cast_mut().cast(),
            n_seq as i64,
            dtype::I32,
        );
        let t_bt_in = Tensor::contiguous_1d(
            block_tables_in.as_ptr().cast_mut().cast(),
            block_tables_in.len() as i64,
            dtype::I32,
        );
        let t_bt_off = Tensor::contiguous_1d(
            block_tables_offsets.as_ptr().cast_mut().cast(),
            block_tables_offsets.len() as i64,
            dtype::I32,
        );
        let t_state = Tensor::contiguous_1d(
            state_block_idx_in.as_ptr().cast_mut().cast(),
            n_seq as i64,
            dtype::I32,
        );
        let t_placeholder = Tensor::contiguous_1d(
            is_placeholder.as_ptr().cast_mut().cast(),
            n_seq as i64,
            dtype::U8,
        );
        let t_ca = ffi::RatioTable {
            values: ratios.ca.as_ptr(),
            count: ratios.ca.len() as i32,
        };
        let t_dense = ffi::RatioTable {
            values: ratios.dense.as_ptr(),
            count: ratios.dense.len() as i32,
        };
        let t_sparse = ffi::RatioTable {
            values: ratios.sparse.as_ptr(),
            count: ratios.sparse.len() as i32,
        };
        let mut t_positions =
            Tensor::contiguous_1d(out.positions.as_mut_ptr().cast(), total_q, dtype::I32);
        let mut t_valid =
            Tensor::contiguous_1d(out.valid_token_mask.as_mut_ptr().cast(), total_q, dtype::U8);
        let mut t_gate = Tensor::contiguous_1d(
            out.gate_force_random.as_mut_ptr().cast(),
            total_q,
            dtype::U8,
        );
        let mut t_fix =
            Tensor::contiguous_1d(out.fix_routing_mask.as_mut_ptr().cast(), total_q, dtype::U8);
        let mut t_ctx =
            Tensor::contiguous_1d(out.context_lens.as_mut_ptr().cast(), total_q, dtype::I32);
        let mut t_klen = row_major_2d(
            out.klen.as_mut_ptr().cast(),
            rows_sparse as i64,
            layout.klen_stride as i64,
            layout.klen_stride as i64,
        );
        let mut t_kv_ca = row_major_3d(
            out.kv_ca_index_offset_len.as_mut_ptr().cast(),
            rows_dense as i64,
            layout.kv_ca_stride as i64,
            2,
        );
        let mut t_kv_swa = row_major_2d(
            out.kv_swa_index_offset_len.as_mut_ptr().cast(),
            total_q,
            2,
            2,
        );
        let mut t_slot_swa = Tensor::contiguous_1d(
            out.slot_mapping_store_swa.as_mut_ptr().cast(),
            total_q,
            dtype::I32,
        );
        let mut t_query =
            Tensor::contiguous_1d(out.query_indices.as_mut_ptr().cast(), total_q, dtype::I32);
        let mut t_state_out = Tensor::contiguous_1d(
            out.state_block_idx_out.as_mut_ptr().cast(),
            total_q,
            dtype::I32,
        );
        let mut t_pos_c = row_major_2d(
            out.positions_c.as_mut_ptr().cast(),
            rows_ca as i64,
            layout.positions_c_stride as i64,
            layout.positions_c_stride as i64,
        );
        let mut t_slot_ca = row_major_2d(
            out.slot_mapping_store_ca.as_mut_ptr().cast(),
            rows_ca as i64,
            layout.slot_ca_stride as i64,
            layout.slot_ca_stride as i64,
        );
        // SAFETY: every descriptor points at a live Rust buffer for the whole
        // call; the shim reads the seven inputs and the three ratio tables and
        // writes only the thirteen outputs, all of which stay owned here.
        let code = unsafe {
            ffi::entry_prepare_decode_metadata(
                &t_sq,
                &t_sk,
                &t_cu,
                &t_bt_in,
                &t_bt_off,
                &t_state,
                &t_placeholder,
                &t_ca,
                &t_dense,
                &t_sparse,
                fits_i32(layout.max_seqlen_q, "max_seqlen_q")?,
                fits_i32(layout.max_num_blocks, "max_num_blocks")?,
                fits_i32(layout.window_size, "window_size")?,
                fits_i32(layout.swa_block_size, "swa_block_size")?,
                fits_i32(layout.block_size, "block_size")?,
                i32::from(layout.force_load_balance),
                &mut t_positions,
                &mut t_valid,
                &mut t_gate,
                &mut t_fix,
                &mut t_ctx,
                &mut t_klen,
                &mut t_kv_ca,
                &mut t_kv_swa,
                &mut t_slot_swa,
                &mut t_query,
                &mut t_state_out,
                &mut t_pos_c,
                &mut t_slot_ca,
                crate::stream::entry_or_refuse("entry_prepare_decode_metadata"),
            )
        };
        crate::status_result(code)?;
        Ok(out)
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (&mut out, ratios, layout);
        Err("shim not built".to_string())
    }
}

/// Expands the compact block table into one row per token (upstream
/// `copy_block_tables_tl(max_seqlen_q, max_num_blocks, BLOCK_SIZE)`).
///
/// Returns `total_q * max_num_blocks` i32 values, row-major. Sequence `i` copies
/// its block-table slice; a slice longer than `max_num_blocks` is clipped, and a
/// sequence longer than `max_seqlen_q` is truncated (its remaining rows, the row
/// tails past the copied blocks and every untouched row stay 0 here).
pub fn copy_block_tables(
    seqlens_q: &[i32],
    cu_seqlens_q: &[i32],
    block_tables_in: &[i32],
    block_tables_offsets: &[i32],
    total_q: usize,
    max_seqlen_q: usize,
    max_num_blocks: usize,
) -> Result<Vec<i32>, String> {
    let n_seq = seqlens_q.len();
    if n_seq == 0 {
        return Err("copy_block_tables: empty batch".to_string());
    }
    if cu_seqlens_q.len() != n_seq {
        return Err(format!(
            "copy_block_tables: cu_seqlens_q has {} entries, seqlens_q has {n_seq}",
            cu_seqlens_q.len()
        ));
    }
    if block_tables_offsets.len() != n_seq + 1 {
        return Err(format!(
            "copy_block_tables: block_tables_offsets has {} entries, expected {}",
            block_tables_offsets.len(),
            n_seq + 1
        ));
    }
    if total_q == 0 || max_seqlen_q == 0 || max_num_blocks == 0 {
        return Err(
            "copy_block_tables: total_q, max_seqlen_q and max_num_blocks must be positive"
                .to_string(),
        );
    }
    let values = total_q
        .checked_mul(max_num_blocks)
        .ok_or("copy_block_tables: output length overflows usize")?;
    let mut out = vec![0i32; values];

    #[cfg(not(ds41f_shim_stub))]
    {
        let t_sq = Tensor::contiguous_1d(
            seqlens_q.as_ptr().cast_mut().cast(),
            n_seq as i64,
            dtype::I32,
        );
        let t_cu = Tensor::contiguous_1d(
            cu_seqlens_q.as_ptr().cast_mut().cast(),
            n_seq as i64,
            dtype::I32,
        );
        let t_bt_in = Tensor::contiguous_1d(
            block_tables_in.as_ptr().cast_mut().cast(),
            block_tables_in.len() as i64,
            dtype::I32,
        );
        let t_bt_off = Tensor::contiguous_1d(
            block_tables_offsets.as_ptr().cast_mut().cast(),
            block_tables_offsets.len() as i64,
            dtype::I32,
        );
        let mut t_out = Tensor::contiguous_2d(
            out.as_mut_ptr().cast(),
            total_q as i64,
            max_num_blocks as i64,
            dtype::I32,
        );
        // SAFETY: the descriptors point at live Rust buffers for the whole call;
        // the shim reads the four inputs and writes only `out`'s elements.
        let code = unsafe {
            ffi::entry_copy_block_tables(
                &t_sq,
                &t_cu,
                &t_bt_in,
                &t_bt_off,
                &mut t_out,
                fits_i32(max_seqlen_q, "max_seqlen_q")?,
                fits_i32(max_num_blocks, "max_num_blocks")?,
                crate::stream::entry_or_refuse("entry_copy_block_tables"),
            )
        };
        crate::status_result(code)?;
        Ok(out)
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (&mut out, block_tables_in);
        Err("shim not built".to_string())
    }
}

/// Phase 1 of the CP mirror: the exclusive prefix table `cu_lens` (upstream
/// `prepare_cp_mirror_tl(cp_size, compress_ratios)`'s first kernel).
///
/// `cu_seqlens_q`/`cu_seqlens_k` are `batch_size + 1` long exclusive prefix sums
/// starting at 0. The returned table is `(ratios.len() + 1) * (batch_size + 1)`
/// i32 values, row-major: row `r < ratios.len()` prefixes
/// `max(1, sk_i / compress_ratios[r])`, the last row prefixes
/// `2 * ceil(sq_i / (2 * cp_size))`, and the final column holds each row total.
pub fn prepare_cp_mirror_prefix(
    cu_seqlens_q: &[i32],
    cu_seqlens_k: &[i32],
    compress_ratios: &[i32],
    cp_size: usize,
    batch_size: usize,
) -> Result<Vec<i32>, String> {
    if cu_seqlens_q.len() != batch_size + 1 {
        return Err(format!(
            "prepare_cp_mirror_prefix: cu_seqlens_q has {} entries, expected {}",
            cu_seqlens_q.len(),
            batch_size + 1
        ));
    }
    if cu_seqlens_k.len() != batch_size + 1 {
        return Err(format!(
            "prepare_cp_mirror_prefix: cu_seqlens_k has {} entries, expected {}",
            cu_seqlens_k.len(),
            batch_size + 1
        ));
    }
    if compress_ratios.is_empty() {
        return Err("prepare_cp_mirror_prefix: compress_ratios is empty".to_string());
    }
    if cp_size == 0 || batch_size == 0 {
        return Err(
            "prepare_cp_mirror_prefix: cp_size and batch_size must be positive".to_string(),
        );
    }
    let rows = compress_ratios.len() + 1;
    let mut out = vec![0i32; rows * (batch_size + 1)];

    #[cfg(not(ds41f_shim_stub))]
    {
        let t_q = Tensor::contiguous_1d(
            cu_seqlens_q.as_ptr().cast_mut().cast(),
            cu_seqlens_q.len() as i64,
            dtype::I32,
        );
        let t_k = Tensor::contiguous_1d(
            cu_seqlens_k.as_ptr().cast_mut().cast(),
            cu_seqlens_k.len() as i64,
            dtype::I32,
        );
        let mut t_lens = Tensor::contiguous_2d(
            out.as_mut_ptr().cast(),
            rows as i64,
            (batch_size + 1) as i64,
            dtype::I32,
        );
        let table = ffi::RatioTable {
            values: compress_ratios.as_ptr(),
            count: compress_ratios.len() as i32,
        };
        // SAFETY: the descriptors point at live Rust buffers for the whole call;
        // the shim reads the two prefixes and the ratio table, and writes only
        // `out`'s elements.
        let code = unsafe {
            ffi::entry_prepare_cp_mirror_prefix(
                &t_q,
                &t_k,
                &mut t_lens,
                fits_i32(cp_size, "cp_size")?,
                &table,
                crate::stream::entry_or_refuse("entry_prepare_cp_mirror_prefix"),
            )
        };
        crate::status_result(code)?;
        Ok(out)
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = &mut out;
        Err("shim not built".to_string())
    }
}

/// The three outputs of [`prepare_cp_mirror_scatter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpMirrorScatter {
    /// `total_q` flat offsets into the caller's `[2 * cp_size, row_total]` table.
    pub reverse_index: Vec<i32>,
    /// `output_len` source token indices, or [`MIRROR_PAD`].
    pub mirror_cp_index: Vec<i32>,
    /// `compress_ratios.len() * output_len` key starts, row-major.
    pub ks: Vec<i32>,
    /// `compress_ratios.len() * output_len` key ends, row-major.
    pub ke: Vec<i32>,
}

/// Phase 2 of the CP mirror: the output-parallel scatter (upstream
/// `prepare_cp_mirror_tl(cp_size, compress_ratios)`'s second kernel).
///
/// `cu_lens` is phase 1's table, `(ratios.len() + 1) * (batch_size + 1)` i32
/// values; the shim re-checks it, so a table built for other inputs is rejected
/// instead of read. `cp_rank` must be below `2 * cp_size`; the upstream caller
/// launches this once per rank. `total_q` is the gathered token count and
/// `output_len` the mirrored extent (`<= cu_lens[last][batch_size]`).
#[allow(clippy::too_many_arguments)]
pub fn prepare_cp_mirror_scatter(
    cu_seqlens_q: &[i32],
    cu_seqlens_k: &[i32],
    cu_lens: &[i32],
    compress_ratios: &[i32],
    cp_size: usize,
    cp_rank: usize,
    total_q: usize,
    output_len: usize,
) -> Result<CpMirrorScatter, String> {
    if cu_seqlens_q.len() < 2 {
        return Err("prepare_cp_mirror_scatter: cu_seqlens_q is too short".to_string());
    }
    let batch_size = cu_seqlens_q.len() - 1;
    if cu_seqlens_k.len() != batch_size + 1 {
        return Err(format!(
            "prepare_cp_mirror_scatter: cu_seqlens_k has {} entries, expected {}",
            cu_seqlens_k.len(),
            batch_size + 1
        ));
    }
    if compress_ratios.is_empty() {
        return Err("prepare_cp_mirror_scatter: compress_ratios is empty".to_string());
    }
    let rows = compress_ratios.len() + 1;
    if cu_lens.len() != rows * (batch_size + 1) {
        return Err(format!(
            "prepare_cp_mirror_scatter: cu_lens has {} entries, expected {}",
            cu_lens.len(),
            rows * (batch_size + 1)
        ));
    }
    if cp_size == 0 {
        return Err("prepare_cp_mirror_scatter: cp_size must be positive".to_string());
    }
    if cp_rank >= 2 * cp_size {
        return Err(format!(
            "prepare_cp_mirror_scatter: cp_rank {cp_rank} is outside [0, {})",
            2 * cp_size
        ));
    }
    if total_q == 0 || output_len == 0 {
        return Err(
            "prepare_cp_mirror_scatter: total_q and output_len must be positive".to_string(),
        );
    }
    let mut out = CpMirrorScatter {
        reverse_index: vec![0; total_q],
        mirror_cp_index: vec![0; output_len],
        ks: vec![0; compress_ratios.len() * output_len],
        ke: vec![0; compress_ratios.len() * output_len],
    };

    #[cfg(not(ds41f_shim_stub))]
    {
        let t_q = Tensor::contiguous_1d(
            cu_seqlens_q.as_ptr().cast_mut().cast(),
            cu_seqlens_q.len() as i64,
            dtype::I32,
        );
        let t_k = Tensor::contiguous_1d(
            cu_seqlens_k.as_ptr().cast_mut().cast(),
            cu_seqlens_k.len() as i64,
            dtype::I32,
        );
        let t_lens = row_major_2d(
            cu_lens.as_ptr().cast_mut().cast(),
            rows as i64,
            (batch_size + 1) as i64,
            (batch_size + 1) as i64,
        );
        let mut t_rev = Tensor::contiguous_1d(
            out.reverse_index.as_mut_ptr().cast(),
            total_q as i64,
            dtype::I32,
        );
        let mut t_mirror = Tensor::contiguous_1d(
            out.mirror_cp_index.as_mut_ptr().cast(),
            output_len as i64,
            dtype::I32,
        );
        let mut t_ks = Tensor::contiguous_2d(
            out.ks.as_mut_ptr().cast(),
            compress_ratios.len() as i64,
            output_len as i64,
            dtype::I32,
        );
        let mut t_ke = Tensor::contiguous_2d(
            out.ke.as_mut_ptr().cast(),
            compress_ratios.len() as i64,
            output_len as i64,
            dtype::I32,
        );
        let table = ffi::RatioTable {
            values: compress_ratios.as_ptr(),
            count: compress_ratios.len() as i32,
        };
        // SAFETY: the descriptors point at live Rust buffers for the whole call;
        // the shim reads the two prefixes, the table and `cu_lens`, and writes
        // only the four outputs.
        let code = unsafe {
            ffi::entry_prepare_cp_mirror_scatter(
                &t_q,
                &t_k,
                &t_lens,
                &mut t_rev,
                &mut t_mirror,
                &mut t_ks,
                &mut t_ke,
                fits_i32(cp_size, "cp_size")?,
                fits_i32(cp_rank, "cp_rank")?,
                &table,
                crate::stream::entry_or_refuse("entry_prepare_cp_mirror_scatter"),
            )
        };
        crate::status_result(code)?;
        Ok(out)
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = &mut out;
        Err("shim not built".to_string())
    }
}

#[cfg(all(test, not(ds41f_shim_stub)))]
mod tests {
    use super::*;
    use ds41f_sys::abi::status;

    /// Value an int32 slot keeps when the call must not write it.
    const UNTOUCHED: i32 = -777;
    /// Value a u8 slot keeps when the call must not write it.
    const UNTOUCHED_U8: u8 = 0xEE;

    fn raw_1d(data: *mut c_void, len: i64, dtype: i32) -> Tensor {
        Tensor {
            data,
            shape: [len, 0, 0, 0],
            stride: [1, 0, 0, 0],
            ndim: 1,
            dtype,
        }
    }

    fn raw_2d(data: *mut c_void, rows: i64, cols: i64, row_stride: i64, dtype: i32) -> Tensor {
        Tensor {
            data,
            shape: [rows, cols, 0, 0],
            stride: [row_stride, 1, 0, 0],
            ndim: 2,
            dtype,
        }
    }

    fn raw_3d(data: *mut c_void, rows: i64, cols: i64, tail: i64, dtype: i32) -> Tensor {
        Tensor {
            data,
            shape: [rows, cols, tail, 0],
            stride: [cols * tail, tail, 1, 0],
            ndim: 3,
            dtype,
        }
    }

    /// Compares one int32 output against its hand-computed table: every slot the
    /// table marks [`UNTOUCHED`] must still hold `fill`.
    fn assert_i32_table(actual: &[i32], expected: &[i32], fill: i32) {
        assert_eq!(actual.len(), expected.len(), "length");
        for (index, (got, want)) in actual.iter().zip(expected).enumerate() {
            if *want == UNTOUCHED {
                assert_eq!(*got, fill, "slot {index} must stay untouched");
            } else {
                assert_eq!(got, want, "slot {index}");
            }
        }
    }

    /// The u8 twin of [`assert_i32_table`], for the three mask outputs.
    fn assert_u8_table(actual: &[u8], expected: &[u8], fill: u8) {
        assert_eq!(actual.len(), expected.len(), "length");
        for (index, (got, want)) in actual.iter().zip(expected).enumerate() {
            if *want == UNTOUCHED_U8 {
                assert_eq!(*got, fill, "slot {index} must stay untouched");
            } else {
                assert_eq!(got, want, "slot {index}");
            }
        }
    }

    /// The decode-metadata call used by the positive and the rejection tests:
    /// three sequences, one placeholder, one truncated sequence, mixed ratios
    /// (ca = [1, 4], dense = [2], sparse = [1, 4]) and four distinct ratio-row
    /// strides so every pad is exercised.
    ///
    ///   seq 0: sq = 5, sk = 6 -> tokens 1..; max_seqlen_q = 4 truncates one
    ///   seq 1: sq = 1, sk = 2, placeholder
    ///   seq 2: sq = 2, sk = 3
    /// total_q = 8, so the truncated token leaves slot 4 untouched.
    #[derive(Clone)]
    struct MetaCase {
        seqlens_q: Vec<i32>,
        seqlens_k: Vec<i32>,
        cu_seqlens_q: Vec<i32>,
        block_tables_in: Vec<i32>,
        block_tables_offsets: Vec<i32>,
        state_block_idx_in: Vec<i32>,
        is_placeholder: Vec<u8>,
        ca: Vec<i32>,
        dense: Vec<i32>,
        sparse: Vec<i32>,
        max_seqlen_q: i32,
        max_num_blocks: i32,
        window_size: i32,
        swa_block_size: i32,
        block_size: i32,
        force_load_balance: i32,
        total_q: usize,
        klen_stride: usize,
        kv_ca_stride: usize,
        positions_c_stride: usize,
        slot_ca_stride: usize,
        mask_dtype: i32,
        positions: Vec<i32>,
        valid: Vec<u8>,
        gate: Vec<u8>,
        fix: Vec<u8>,
        context: Vec<i32>,
        klen: Vec<i32>,
        kv_ca: Vec<i32>,
        kv_swa: Vec<i32>,
        slot_swa: Vec<i32>,
        query: Vec<i32>,
        state_out: Vec<i32>,
        positions_c: Vec<i32>,
        slot_ca: Vec<i32>,
    }

    impl MetaCase {
        fn filled(fill: i32, fill_u8: u8) -> Self {
            let total_q = 8;
            let klen_stride = 9;
            let kv_ca_stride = 10;
            let positions_c_stride = 9;
            let slot_ca_stride = 10;
            // ca rows = 2, sparse rows = 2, dense rows = 1.
            Self {
                seqlens_q: vec![5, 1, 2],
                seqlens_k: vec![6, 2, 3],
                cu_seqlens_q: vec![5, 6, 8],
                block_tables_in: vec![5, 7, 9, 2, 3, 11],
                block_tables_offsets: vec![0, 2, 3, 6],
                state_block_idx_in: vec![2, 0, 1],
                is_placeholder: vec![0, 1, 0],
                ca: vec![1, 4],
                dense: vec![2],
                sparse: vec![1, 4],
                max_seqlen_q: 4,
                max_num_blocks: 2,
                window_size: 4,
                swa_block_size: 8,
                block_size: 4,
                force_load_balance: 1,
                total_q,
                klen_stride,
                kv_ca_stride,
                positions_c_stride,
                slot_ca_stride,
                mask_dtype: dtype::U8,
                positions: vec![fill; total_q],
                valid: vec![fill_u8; total_q],
                gate: vec![fill_u8; total_q],
                fix: vec![fill_u8; total_q],
                context: vec![fill; total_q],
                klen: vec![fill; 2 * klen_stride],
                kv_ca: vec![fill; kv_ca_stride * 2],
                kv_swa: vec![fill; total_q * 2],
                slot_swa: vec![fill; total_q],
                query: vec![fill; total_q],
                state_out: vec![fill; total_q],
                positions_c: vec![fill; 2 * positions_c_stride],
                slot_ca: vec![fill; 2 * slot_ca_stride],
            }
        }

        fn run(&mut self) -> i32 {
            let n_seq = self.seqlens_q.len() as i64;
            let total_q = self.total_q as i64;
            let t_sq = raw_1d(self.seqlens_q.as_mut_ptr().cast(), n_seq, dtype::I32);
            let t_sk = raw_1d(self.seqlens_k.as_mut_ptr().cast(), n_seq, dtype::I32);
            let t_cu = raw_1d(self.cu_seqlens_q.as_mut_ptr().cast(), n_seq, dtype::I32);
            let t_bt_in = raw_1d(
                self.block_tables_in.as_mut_ptr().cast(),
                self.block_tables_in.len() as i64,
                dtype::I32,
            );
            let t_bt_off = raw_1d(
                self.block_tables_offsets.as_mut_ptr().cast(),
                self.block_tables_offsets.len() as i64,
                dtype::I32,
            );
            let t_state = raw_1d(
                self.state_block_idx_in.as_mut_ptr().cast(),
                n_seq,
                dtype::I32,
            );
            let t_placeholder = raw_1d(
                self.is_placeholder.as_mut_ptr().cast(),
                n_seq,
                self.mask_dtype,
            );
            let t_ca = ffi::RatioTable {
                values: self.ca.as_ptr(),
                count: self.ca.len() as i32,
            };
            let t_dense = ffi::RatioTable {
                values: self.dense.as_ptr(),
                count: self.dense.len() as i32,
            };
            let t_sparse = ffi::RatioTable {
                values: self.sparse.as_ptr(),
                count: self.sparse.len() as i32,
            };
            let mut t_positions = raw_1d(self.positions.as_mut_ptr().cast(), total_q, dtype::I32);
            let mut t_valid = raw_1d(self.valid.as_mut_ptr().cast(), total_q, self.mask_dtype);
            let mut t_gate = raw_1d(self.gate.as_mut_ptr().cast(), total_q, self.mask_dtype);
            let mut t_fix = raw_1d(self.fix.as_mut_ptr().cast(), total_q, self.mask_dtype);
            let mut t_context = raw_1d(self.context.as_mut_ptr().cast(), total_q, dtype::I32);
            let mut t_klen = raw_2d(
                self.klen.as_mut_ptr().cast(),
                2,
                self.klen_stride as i64,
                self.klen_stride as i64,
                dtype::I32,
            );
            let mut t_kv_ca = raw_3d(
                self.kv_ca.as_mut_ptr().cast(),
                1,
                self.kv_ca_stride as i64,
                2,
                dtype::I32,
            );
            let mut t_kv_swa = raw_2d(self.kv_swa.as_mut_ptr().cast(), total_q, 2, 2, dtype::I32);
            let mut t_slot_swa = raw_1d(self.slot_swa.as_mut_ptr().cast(), total_q, dtype::I32);
            let mut t_query = raw_1d(self.query.as_mut_ptr().cast(), total_q, dtype::I32);
            let mut t_state_out = raw_1d(self.state_out.as_mut_ptr().cast(), total_q, dtype::I32);
            let mut t_positions_c = raw_2d(
                self.positions_c.as_mut_ptr().cast(),
                2,
                self.positions_c_stride as i64,
                self.positions_c_stride as i64,
                dtype::I32,
            );
            let mut t_slot_ca = raw_2d(
                self.slot_ca.as_mut_ptr().cast(),
                2,
                self.slot_ca_stride as i64,
                self.slot_ca_stride as i64,
                dtype::I32,
            );
            // SAFETY: every descriptor points at a live field of `self`, which
            // outlives the call; the shim takes no ownership.
            unsafe {
                ffi::entry_prepare_decode_metadata(
                    &t_sq,
                    &t_sk,
                    &t_cu,
                    &t_bt_in,
                    &t_bt_off,
                    &t_state,
                    &t_placeholder,
                    &t_ca,
                    &t_dense,
                    &t_sparse,
                    self.max_seqlen_q,
                    self.max_num_blocks,
                    self.window_size,
                    self.swa_block_size,
                    self.block_size,
                    self.force_load_balance,
                    &mut t_positions,
                    &mut t_valid,
                    &mut t_gate,
                    &mut t_fix,
                    &mut t_context,
                    &mut t_klen,
                    &mut t_kv_ca,
                    &mut t_kv_swa,
                    &mut t_slot_swa,
                    &mut t_query,
                    &mut t_state_out,
                    &mut t_positions_c,
                    &mut t_slot_ca,
                    core::ptr::null_mut(),
                )
            }
        }

        fn assert_untouched(&self, fill: i32, fill_u8: u8) {
            assert!(self.positions.iter().all(|v| *v == fill), "positions");
            assert!(self.context.iter().all(|v| *v == fill), "context_lens");
            assert!(self.klen.iter().all(|v| *v == fill), "klen");
            assert!(self.kv_ca.iter().all(|v| *v == fill), "kv_ca");
            assert!(self.kv_swa.iter().all(|v| *v == fill), "kv_swa");
            assert!(self.slot_swa.iter().all(|v| *v == fill), "slot_swa");
            assert!(self.query.iter().all(|v| *v == fill), "query_indices");
            assert!(self.state_out.iter().all(|v| *v == fill), "state_out");
            assert!(self.positions_c.iter().all(|v| *v == fill), "positions_c");
            assert!(self.slot_ca.iter().all(|v| *v == fill), "slot_ca");
            assert!(self.valid.iter().all(|v| *v == fill_u8), "valid");
            assert!(self.gate.iter().all(|v| *v == fill_u8), "gate");
            assert!(self.fix.iter().all(|v| *v == fill_u8), "fix");
        }
    }

    // Hand-computed expectations for MetaCase. Slot 4 of every per-token output is
    // the truncated fifth token of sequence 0; slots past total_q in a ratio row
    // are the row pad. Ratios: ca = [1, 4] -> cbs 4 and 1, dense = [2] -> tpb 2,
    // sparse = [1, 4].
    const EXP_POSITIONS: [i32; 8] = [1, 2, 3, 4, UNTOUCHED, 1, 1, 2];
    const EXP_VALID: [u8; 8] = [1, 1, 1, 1, UNTOUCHED_U8, 0, 1, 1];
    const EXP_GATE: [u8; 8] = [1, 1, 1, 1, UNTOUCHED_U8, 1, 1, 1];
    const EXP_FIX: [u8; 8] = [0, 0, 0, 0, UNTOUCHED_U8, 0, 0, 0];
    const EXP_CONTEXT: [i32; 8] = [2, 3, 4, 5, UNTOUCHED, 2, 2, 3];
    const EXP_KLEN: [i32; 18] = [
        2, 3, 4, 5, UNTOUCHED, 2, 2, 3, UNTOUCHED, // ratio 1
        0, 0, 1, 1, UNTOUCHED, 0, 0, 0, UNTOUCHED, // ratio 4
    ];
    const EXP_KV_CA: [i32; 20] = [
        0, 1, 4, 1, 8, 2, 12, 2, UNTOUCHED, UNTOUCHED, // q_off 0..4, tpb = 2
        20, 1, 24, 1, 28, 1, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, // q_off 5..9
    ];
    const EXP_KV_SWA: [i32; 16] = [
        16, 2, 16, 3, 16, 4, 17, 4, UNTOUCHED, UNTOUCHED, 0, 2, 8, 2, 8, 3,
    ];
    const EXP_SLOT_SWA: [i32; 8] = [17, 18, 19, 20, UNTOUCHED, 1, 9, 10];
    const EXP_QUERY: [i32; 8] = [0, 0, 0, 0, UNTOUCHED, PLACEHOLDER_QUERY_INDEX, 2, 2];
    const EXP_STATE: [i32; 8] = [2, 2, 2, 2, UNTOUCHED, 0, 1, 1];
    const EXP_POSITIONS_C: [i32; 18] = [
        1, 2, 3, 4, UNTOUCHED, 1, 1, 2, UNTOUCHED, // ratio 1
        0, 0, 0, 0, UNTOUCHED, 0, 0, 0, UNTOUCHED, // ratio 4
    ];
    const EXP_SLOT_CA: [i32; 20] = [
        21, 22, 23, 28, UNTOUCHED, 37, 9, 10, UNTOUCHED, UNTOUCHED, // ratio 1
        -1, -1, 5, -1, UNTOUCHED, -1, -1, -1, UNTOUCHED, UNTOUCHED, // ratio 4
    ];

    #[test]
    fn prepare_decode_metadata_writes_every_output_element() {
        let mut case = MetaCase::filled(UNTOUCHED, UNTOUCHED_U8);
        assert_eq!(case.run(), status::OK, "{}", crate::last_error());
        assert_i32_table(&case.positions, &EXP_POSITIONS, UNTOUCHED);
        assert_u8_table(&case.valid, &EXP_VALID, UNTOUCHED_U8);
        assert_u8_table(&case.gate, &EXP_GATE, UNTOUCHED_U8);
        assert_u8_table(&case.fix, &EXP_FIX, UNTOUCHED_U8);
        assert_i32_table(&case.context, &EXP_CONTEXT, UNTOUCHED);
        assert_i32_table(&case.klen, &EXP_KLEN, UNTOUCHED);
        assert_i32_table(&case.kv_ca, &EXP_KV_CA, UNTOUCHED);
        assert_i32_table(&case.kv_swa, &EXP_KV_SWA, UNTOUCHED);
        assert_i32_table(&case.slot_swa, &EXP_SLOT_SWA, UNTOUCHED);
        assert_i32_table(&case.query, &EXP_QUERY, UNTOUCHED);
        assert_i32_table(&case.state_out, &EXP_STATE, UNTOUCHED);
        assert_i32_table(&case.positions_c, &EXP_POSITIONS_C, UNTOUCHED);
        assert_i32_table(&case.slot_ca, &EXP_SLOT_CA, UNTOUCHED);
    }

    #[test]
    fn prepare_decode_metadata_safe_wrapper_covers_every_output() {
        // The same call through the safe wrapper: it must build the same
        // descriptors (including the padded ratio rows) and report the same
        // values. Untouched slots hold the zero the wrapper allocated.
        let layout = DecodeMetadataLayout {
            total_q: 8,
            max_seqlen_q: 4,
            max_num_blocks: 2,
            window_size: 4,
            swa_block_size: 8,
            block_size: 4,
            force_load_balance: true,
            klen_stride: 9,
            kv_ca_stride: 10,
            positions_c_stride: 9,
            slot_ca_stride: 10,
        };
        let ratios = DecodeRatios {
            ca: &[1, 4],
            dense: &[2],
            sparse: &[1, 4],
        };
        let out = prepare_decode_metadata(
            &[5, 1, 2],
            &[6, 2, 3],
            &[5, 6, 8],
            &[5, 7, 9, 2, 3, 11],
            &[0, 2, 3, 6],
            &[2, 0, 1],
            &[0, 1, 0],
            &ratios,
            &layout,
        )
        .expect("metadata");
        assert_i32_table(&out.positions, &EXP_POSITIONS, 0);
        assert_u8_table(&out.valid_token_mask, &EXP_VALID, 0);
        assert_u8_table(&out.gate_force_random, &EXP_GATE, 0);
        assert_u8_table(&out.fix_routing_mask, &EXP_FIX, 0);
        assert_i32_table(&out.context_lens, &EXP_CONTEXT, 0);
        assert_i32_table(&out.klen, &EXP_KLEN, 0);
        assert_i32_table(&out.kv_ca_index_offset_len, &EXP_KV_CA, 0);
        assert_i32_table(&out.kv_swa_index_offset_len, &EXP_KV_SWA, 0);
        assert_i32_table(&out.slot_mapping_store_swa, &EXP_SLOT_SWA, 0);
        assert_i32_table(&out.query_indices, &EXP_QUERY, 0);
        assert_i32_table(&out.state_block_idx_out, &EXP_STATE, 0);
        assert_i32_table(&out.positions_c, &EXP_POSITIONS_C, 0);
        assert_i32_table(&out.slot_mapping_store_ca, &EXP_SLOT_CA, 0);
    }

    #[test]
    fn negative_ca_pad_rows_must_write_the_minus_one_slot() {
        // The spec's negative case: a token that does not close a ratio group is a
        // pad, and its slot must be -1 (positions_c 0). An implementation that
        // leaves the slot at 0, or writes the block-table slot of the enclosing
        // group, changes the mapping the store later relies on.
        let mut case = MetaCase::filled(UNTOUCHED, UNTOUCHED_U8);
        assert_eq!(case.run(), status::OK, "{}", crate::last_error());
        assert_eq!(case.slot_ca[0], 21, "a group-closing token keeps its slot");
        let mut wrong = EXP_SLOT_CA;
        for row in 0..2 {
            for col in 0..8 {
                let slot = &mut wrong[row * 10 + col];
                if *slot == PAD_SLOT {
                    *slot = 0;
                }
            }
        }
        assert_ne!(case.slot_ca, wrong);
        assert_i32_table(&case.slot_ca, &EXP_SLOT_CA, UNTOUCHED);
        // Ratio 1 closes every group, so its row has no pad; ratio 4 pads three of
        // the four written tokens of sequence 0 and all of sequences 1 and 2.
        assert_eq!(
            case.slot_ca[10 + 2],
            5,
            "the one compressed token of ratio 4"
        );
    }

    #[test]
    fn negative_kv_ca_offset_must_use_the_packed_token_index() {
        // The spec's other negative case: the offset is q_off (the packed token
        // index) times the per-row block span, not a function of the position and
        // not the uncompressed block width. Both mistakes land here.
        let mut case = MetaCase::filled(UNTOUCHED, UNTOUCHED_U8);
        assert_eq!(case.run(), status::OK, "{}", crate::last_error());
        let mut by_position = EXP_KV_CA;
        let mut by_block_size = EXP_KV_CA;
        for q_off in 0..8 {
            let pos = EXP_POSITIONS[q_off];
            if pos == UNTOUCHED {
                continue;
            }
            by_position[q_off * 2] = pos * 2 * 2;
            by_block_size[q_off * 2] = q_off as i32 * 2 * 4;
        }
        assert_ne!(case.kv_ca, by_position);
        assert_ne!(case.kv_ca, by_block_size);
        assert_i32_table(&case.kv_ca, &EXP_KV_CA, UNTOUCHED);
        // q_off 3 with pos 4: the packed index wins (3 * 2 * 2 = 12), the position
        // would give 16 and the uncompressed block width 24.
        assert_eq!(case.kv_ca[3 * 2], 12);
    }

    #[test]
    fn prepare_decode_metadata_accepts_empty_ratio_families() {
        // Upstream keeps one dummy row when a tuple is empty and the kernel writes
        // nothing there; the wrapper has to size the buffers the same way.
        let layout = DecodeMetadataLayout {
            total_q: 8,
            max_seqlen_q: 4,
            max_num_blocks: 2,
            window_size: 4,
            swa_block_size: 8,
            block_size: 4,
            force_load_balance: false,
            klen_stride: 8,
            kv_ca_stride: 8,
            positions_c_stride: 8,
            slot_ca_stride: 8,
        };
        let ratios = DecodeRatios::default();
        let out = prepare_decode_metadata(
            &[5, 1, 2],
            &[6, 2, 3],
            &[5, 6, 8],
            &[5, 7, 9, 2, 3, 11],
            &[0, 2, 3, 6],
            &[2, 0, 1],
            &[0, 1, 0],
            &ratios,
            &layout,
        )
        .expect("metadata with no ratio rows");
        assert_eq!(out.klen.len(), 8, "one dummy row, untouched");
        assert_eq!(out.kv_ca_index_offset_len.len(), 8 * 2);
        assert_eq!(out.positions_c.len(), 8);
        assert_eq!(out.slot_mapping_store_ca.len(), 8);
        assert!(out.klen.iter().all(|v| *v == 0));
        assert!(out.slot_mapping_store_ca.iter().all(|v| *v == 0));
        assert_eq!(
            out.gate_force_random, [0u8; 8],
            "force_load_balance = false"
        );
    }

    #[test]
    fn prepare_decode_metadata_rejects_a_ratio_above_block_size() {
        let mut case = MetaCase::filled(UNTOUCHED, UNTOUCHED_U8);
        case.ca = vec![1, 16]; // block_size is 4, so cbs would be 0
        assert_eq!(case.run(), status::ERR_INVALID);
        assert!(
            crate::last_error().contains("ca_ratios"),
            "{}",
            crate::last_error()
        );
        case.assert_untouched(UNTOUCHED, UNTOUCHED_U8);
    }

    #[test]
    fn prepare_decode_metadata_rejects_a_negative_start_position() {
        // seqlens_k < seqlens_q would make the start position negative, where the
        // kernel's floor division and the host's truncating division disagree.
        let mut case = MetaCase::filled(UNTOUCHED, UNTOUCHED_U8);
        case.seqlens_k[1] = 0;
        assert_eq!(case.run(), status::ERR_INVALID);
        assert!(
            crate::last_error().contains("negative start"),
            "{}",
            crate::last_error()
        );
        case.assert_untouched(UNTOUCHED, UNTOUCHED_U8);
    }

    #[test]
    fn prepare_decode_metadata_rejects_a_block_table_overrun() {
        // Sequence 0 closes a ratio-1 group at cn = 4, which needs block 1 of its
        // slice; shrinking the slice to one block must be refused, not read from
        // the next sequence's table.
        let mut case = MetaCase::filled(UNTOUCHED, UNTOUCHED_U8);
        case.block_tables_offsets = vec![0, 1, 3, 6];
        assert_eq!(case.run(), status::ERR_INVALID);
        assert!(
            crate::last_error().contains("block table"),
            "{}",
            crate::last_error()
        );
        case.assert_untouched(UNTOUCHED, UNTOUCHED_U8);
    }

    #[test]
    fn prepare_decode_metadata_rejects_a_short_row_stride() {
        let mut case = MetaCase::filled(UNTOUCHED, UNTOUCHED_U8);
        case.klen_stride = 7; // total_q is 8
        case.klen = vec![UNTOUCHED; 2 * 7];
        assert_eq!(case.run(), status::ERR_SHAPE);
        assert!(
            crate::last_error().contains("klen"),
            "{}",
            crate::last_error()
        );
        case.assert_untouched(UNTOUCHED, UNTOUCHED_U8);
    }

    #[test]
    fn prepare_decode_metadata_rejects_a_mask_that_is_not_u8() {
        // The masks are dtype 6 (one-byte 0/1); an i32 descriptor would be a
        // different layout, so it must be refused instead of reinterpreted.
        let mut case = MetaCase::filled(UNTOUCHED, UNTOUCHED_U8);
        case.mask_dtype = dtype::I32;
        assert_eq!(case.run(), status::ERR_UNSUPPORTED);
        assert!(
            crate::last_error().contains("u8"),
            "{}",
            crate::last_error()
        );
        case.assert_untouched(UNTOUCHED, UNTOUCHED_U8);
    }

    #[test]
    fn prepare_decode_metadata_rejects_a_token_past_total_q() {
        let mut case = MetaCase::filled(UNTOUCHED, UNTOUCHED_U8);
        case.seqlens_q = vec![5, 1, 3]; // cu_seqlens_q ends at 8, so sequence 2 overruns
        assert_eq!(case.run(), status::ERR_SHAPE);
        assert!(
            crate::last_error().contains("total_q"),
            "{}",
            crate::last_error()
        );
        case.assert_untouched(UNTOUCHED, UNTOUCHED_U8);
    }

    #[test]
    fn copy_block_tables_writes_every_row_and_column() {
        // Four sequences, max_num_blocks = 3: sequence 3 owns four blocks and is
        // clipped, sequence 2 is truncated from three tokens to two.
        let seqlens_q = [2i32, 1, 3, 1];
        let cu_seqlens_q = [2i32, 3, 6, 7];
        let table = [10i32, 11, 20, 30, 40, 41, 42, 43];
        let offsets = [0i32, 2, 3, 4, 8];
        let total_q = 7usize;
        let max_num_blocks = 3usize;
        let mut out = vec![UNTOUCHED; total_q * max_num_blocks];
        let t_sq = raw_1d(seqlens_q.as_ptr().cast_mut().cast(), 4, dtype::I32);
        let t_cu = raw_1d(cu_seqlens_q.as_ptr().cast_mut().cast(), 4, dtype::I32);
        let t_table = raw_1d(table.as_ptr().cast_mut().cast(), 8, dtype::I32);
        let t_offsets = raw_1d(offsets.as_ptr().cast_mut().cast(), 5, dtype::I32);
        let mut t_out = raw_2d(
            out.as_mut_ptr().cast(),
            total_q as i64,
            max_num_blocks as i64,
            max_num_blocks as i64,
            dtype::I32,
        );
        // SAFETY: every descriptor points at a live buffer that outlives the call.
        let code = unsafe {
            ffi::entry_copy_block_tables(
                &t_sq,
                &t_cu,
                &t_table,
                &t_offsets,
                &mut t_out,
                2,
                max_num_blocks as i32,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        #[rustfmt::skip]
        let expected = [
            10, 11, UNTOUCHED, // row 0: sequence 0 has two blocks
            10, 11, UNTOUCHED, // row 1
            20, UNTOUCHED, UNTOUCHED, // row 2: sequence 1 has one block
            30, UNTOUCHED, UNTOUCHED, // row 3: sequence 2
            30, UNTOUCHED, UNTOUCHED, // row 4
            UNTOUCHED, UNTOUCHED, UNTOUCHED, // row 5: truncated third token
            40, 41, 42, // row 6: sequence 3 is clipped from four blocks to three
        ];
        assert_i32_table(&out, &expected, UNTOUCHED);
        // Through the safe wrapper (untouched slots are the zero it allocated).
        let wrapped = copy_block_tables(&seqlens_q, &cu_seqlens_q, &table, &offsets, 7, 2, 3)
            .expect("copy_block_tables");
        assert_i32_table(&wrapped, &expected, 0);
    }

    #[test]
    fn negative_copy_block_tables_must_clip_the_block_table() {
        // Without the `block_idx < max_num_blocks` bound the row of sequence 3
        // would run one entry further and read the next sequence's table.
        let table = [10i32, 11, 20, 30, 40, 41, 42, 43];
        let mut clipped = vec![UNTOUCHED; 7 * 4];
        let seqlens_q = [2i32, 1, 3, 1];
        let cu_seqlens_q = [2i32, 3, 6, 7];
        let offsets = [0i32, 2, 3, 4, 8];
        let t_sq = raw_1d(seqlens_q.as_ptr().cast_mut().cast(), 4, dtype::I32);
        let t_cu = raw_1d(cu_seqlens_q.as_ptr().cast_mut().cast(), 4, dtype::I32);
        let t_table = raw_1d(table.as_ptr().cast_mut().cast(), 8, dtype::I32);
        let t_offsets = raw_1d(offsets.as_ptr().cast_mut().cast(), 5, dtype::I32);
        let mut t_out = raw_2d(clipped.as_mut_ptr().cast(), 7, 4, 4, dtype::I32);
        // SAFETY: every descriptor points at a live buffer that outlives the call.
        let code = unsafe {
            ffi::entry_copy_block_tables(
                &t_sq,
                &t_cu,
                &t_table,
                &t_offsets,
                &mut t_out,
                2,
                4,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_eq!(
            &clipped[6 * 4..6 * 4 + 4],
            &[40, 41, 42, 43],
            "a four-wide output sees all four blocks"
        );
        // The three-wide call above stopped at 42; this shows the clip is real.
        let wrapped = copy_block_tables(&seqlens_q, &cu_seqlens_q, &table, &offsets, 7, 2, 3)
            .expect("copy_block_tables");
        assert_eq!(&wrapped[6 * 3..6 * 3 + 3], &[40, 41, 42]);
    }

    #[test]
    fn copy_block_tables_rejects_an_offset_past_the_table() {
        let seqlens_q = [1i32];
        let cu_seqlens_q = [1i32];
        let table = [10i32, 11];
        let offsets = [0i32, 3]; // the table only holds two blocks
        let t_sq = raw_1d(seqlens_q.as_ptr().cast_mut().cast(), 1, dtype::I32);
        let t_cu = raw_1d(cu_seqlens_q.as_ptr().cast_mut().cast(), 1, dtype::I32);
        let t_table = raw_1d(table.as_ptr().cast_mut().cast(), 2, dtype::I32);
        let t_offsets = raw_1d(offsets.as_ptr().cast_mut().cast(), 2, dtype::I32);
        let mut out = [UNTOUCHED; 2];
        let mut t_out = raw_2d(out.as_mut_ptr().cast(), 1, 2, 2, dtype::I32);
        // SAFETY: every descriptor points at a live buffer that outlives the call.
        let code = unsafe {
            ffi::entry_copy_block_tables(
                &t_sq,
                &t_cu,
                &t_table,
                &t_offsets,
                &mut t_out,
                1,
                2,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_SHAPE);
        assert!(
            crate::last_error().contains("offsets"),
            "{}",
            crate::last_error()
        );
        assert_eq!(out, [UNTOUCHED; 2]);
    }

    #[test]
    fn copy_block_tables_rejects_a_width_mismatch() {
        // max_num_blocks is a runtime scalar here, so it must agree with the
        // output descriptor instead of silently reshaping the write.
        let seqlens_q = [1i32];
        let cu_seqlens_q = [1i32];
        let table = [10i32, 11];
        let offsets = [0i32, 2];
        let t_sq = raw_1d(seqlens_q.as_ptr().cast_mut().cast(), 1, dtype::I32);
        let t_cu = raw_1d(cu_seqlens_q.as_ptr().cast_mut().cast(), 1, dtype::I32);
        let t_table = raw_1d(table.as_ptr().cast_mut().cast(), 2, dtype::I32);
        let t_offsets = raw_1d(offsets.as_ptr().cast_mut().cast(), 2, dtype::I32);
        let mut out = [UNTOUCHED; 3];
        let mut t_out = raw_2d(out.as_mut_ptr().cast(), 1, 3, 3, dtype::I32);
        // SAFETY: every descriptor points at a live buffer that outlives the call.
        let code = unsafe {
            ffi::entry_copy_block_tables(
                &t_sq,
                &t_cu,
                &t_table,
                &t_offsets,
                &mut t_out,
                1,
                2,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_SHAPE);
        assert!(
            crate::last_error().contains("max_num_blocks"),
            "{}",
            crate::last_error()
        );
        assert_eq!(out, [UNTOUCHED; 3]);
    }

    // The CP-mirror call: cp_size = 1, ratios [1, 4], two sequences
    // (sq = [3, 1], sk = [5, 3]).
    const CU_Q: [i32; 3] = [0, 3, 4];
    const CU_K: [i32; 3] = [0, 5, 8];
    const RATIOS: [i32; 2] = [1, 4];
    /// rows 0..1 are the ratio prefixes, row 2 the mirrored block layout.
    const EXP_CU_LENS: [i32; 9] = [0, 5, 8, 0, 1, 2, 0, 4, 6];

    #[test]
    fn prepare_cp_mirror_prefix_writes_every_row() {
        let mut out = [UNTOUCHED; 9];
        let t_q = raw_1d(CU_Q.as_ptr().cast_mut().cast(), 3, dtype::I32);
        let t_k = raw_1d(CU_K.as_ptr().cast_mut().cast(), 3, dtype::I32);
        let mut t_lens = raw_2d(out.as_mut_ptr().cast(), 3, 3, 3, dtype::I32);
        let table = ffi::RatioTable {
            values: RATIOS.as_ptr(),
            count: 2,
        };
        // SAFETY: every descriptor points at a live buffer that outlives the call.
        let code = unsafe {
            ffi::entry_prepare_cp_mirror_prefix(
                &t_q,
                &t_k,
                &mut t_lens,
                1,
                &table,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_i32_table(&out, &EXP_CU_LENS, UNTOUCHED);
        let wrapped = prepare_cp_mirror_prefix(&CU_Q, &CU_K, &RATIOS, 1, 2).expect("prefix");
        assert_i32_table(&wrapped, &EXP_CU_LENS, 0);
    }

    #[test]
    fn prepare_cp_mirror_prefix_rejects_a_non_monotone_prefix() {
        let mut out = [UNTOUCHED; 9];
        let cu_q = [0i32, 3, 2]; // not a prefix sum
        let t_q = raw_1d(cu_q.as_ptr().cast_mut().cast(), 3, dtype::I32);
        let t_k = raw_1d(CU_K.as_ptr().cast_mut().cast(), 3, dtype::I32);
        let mut t_lens = raw_2d(out.as_mut_ptr().cast(), 3, 3, 3, dtype::I32);
        let table = ffi::RatioTable {
            values: RATIOS.as_ptr(),
            count: 2,
        };
        // SAFETY: every descriptor points at a live buffer that outlives the call.
        let code = unsafe {
            ffi::entry_prepare_cp_mirror_prefix(
                &t_q,
                &t_k,
                &mut t_lens,
                1,
                &table,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_INVALID);
        assert!(
            crate::last_error().contains("below the previous one"),
            "{}",
            crate::last_error()
        );
        assert_eq!(out, [UNTOUCHED; 9]);
    }

    /// Runs one scatter phase into caller-owned buffers, so a test can see which
    /// slots were written. `cp_rank` is the mirror rank, `output_len` the
    /// mirrored extent.
    struct ScatterCase {
        total_q: usize,
        output_len: usize,
        reverse: Vec<i32>,
        mirror: Vec<i32>,
        ks: Vec<i32>,
        ke: Vec<i32>,
        cp_rank: i32,
        cp_size: i32,
        cu_lens: Vec<i32>,
        ratios: Vec<i32>,
    }

    impl ScatterCase {
        fn filled(fill: i32) -> Self {
            Self {
                total_q: 4,
                output_len: 6,
                reverse: vec![fill; 4],
                mirror: vec![fill; 6],
                ks: vec![fill; 2 * 6],
                ke: vec![fill; 2 * 6],
                cp_rank: 0,
                cp_size: 1,
                cu_lens: EXP_CU_LENS.to_vec(),
                ratios: RATIOS.to_vec(),
            }
        }

        fn run(&mut self) -> i32 {
            let t_q = raw_1d(CU_Q.as_ptr().cast_mut().cast(), 3, dtype::I32);
            let t_k = raw_1d(CU_K.as_ptr().cast_mut().cast(), 3, dtype::I32);
            let t_lens = raw_2d(self.cu_lens.as_mut_ptr().cast(), 3, 3, 3, dtype::I32);
            let mut t_rev = raw_1d(
                self.reverse.as_mut_ptr().cast(),
                self.total_q as i64,
                dtype::I32,
            );
            let mut t_mirror = raw_1d(
                self.mirror.as_mut_ptr().cast(),
                self.output_len as i64,
                dtype::I32,
            );
            let mut t_ks = raw_2d(
                self.ks.as_mut_ptr().cast(),
                2,
                self.output_len as i64,
                self.output_len as i64,
                dtype::I32,
            );
            let mut t_ke = raw_2d(
                self.ke.as_mut_ptr().cast(),
                2,
                self.output_len as i64,
                self.output_len as i64,
                dtype::I32,
            );
            let table = ffi::RatioTable {
                values: self.ratios.as_ptr(),
                count: self.ratios.len() as i32,
            };
            // SAFETY: every descriptor points at a live field of `self`, which
            // outlives the call.
            unsafe {
                ffi::entry_prepare_cp_mirror_scatter(
                    &t_q,
                    &t_k,
                    &t_lens,
                    &mut t_rev,
                    &mut t_mirror,
                    &mut t_ks,
                    &mut t_ke,
                    self.cp_size,
                    self.cp_rank,
                    &table,
                    core::ptr::null_mut(),
                )
            }
        }
    }

    // Rank 0 of the mirror: the first half of every block is rank 0's, the second
    // half maps to block 1 (which does not exist here, so those slots are pads).
    const EXP_REVERSE: [i32; 4] = [0, 1, 2, 4];
    const EXP_MIRROR: [i32; 6] = [0, 1, 2, MIRROR_PAD, 3, MIRROR_PAD];
    const EXP_KS: [i32; 12] = [0, 0, 0, 0, 5, 5, 0, 0, 0, 0, 1, 1];
    const EXP_KE: [i32; 12] = [3, 4, 5, 0, 8, 5, 0, 1, 1, 0, 1, 1];

    #[test]
    fn prepare_cp_mirror_scatter_writes_every_output_element() {
        let mut case = ScatterCase::filled(UNTOUCHED);
        assert_eq!(case.run(), status::OK, "{}", crate::last_error());
        assert_i32_table(&case.reverse, &EXP_REVERSE, UNTOUCHED);
        assert_i32_table(&case.mirror, &EXP_MIRROR, UNTOUCHED);
        assert_i32_table(&case.ks, &EXP_KS, UNTOUCHED);
        assert_i32_table(&case.ke, &EXP_KE, UNTOUCHED);
        let wrapped = prepare_cp_mirror_scatter(&CU_Q, &CU_K, &EXP_CU_LENS, &RATIOS, 1, 0, 4, 6)
            .expect("scatter");
        assert_i32_table(&wrapped.reverse_index, &EXP_REVERSE, 0);
        assert_i32_table(&wrapped.mirror_cp_index, &EXP_MIRROR, 0);
        assert_i32_table(&wrapped.ks, &EXP_KS, 0);
        assert_i32_table(&wrapped.ke, &EXP_KE, 0);
    }

    #[test]
    fn prepare_cp_mirror_scatter_maps_the_other_rank() {
        // Rank 1 of the same call: its first half is block 1 (absent) and its
        // second half mirrors back to block 0.
        let mut case = ScatterCase::filled(UNTOUCHED);
        case.cp_rank = 1;
        assert_eq!(case.run(), status::OK, "{}", crate::last_error());
        assert_i32_table(&case.reverse, &EXP_REVERSE, UNTOUCHED);
        assert_i32_table(&case.reverse, &[0, 1, 2, 4], UNTOUCHED);
        assert_i32_table(
            &case.mirror,
            &[2, MIRROR_PAD, 0, 1, MIRROR_PAD, 3],
            UNTOUCHED,
        );
        assert_i32_table(&case.ks, &EXP_KS, UNTOUCHED);
        assert_i32_table(&case.ke, &[5, 0, 3, 4, 5, 8, 1, 0, 0, 1, 1, 1], UNTOUCHED);
    }

    #[test]
    fn negative_mirror_reverse_index_without_the_half_flip() {
        // The spec's negative case: dropping the `rank` flip in the reverse map
        // (rank = blk) leaves every slot intact except the mirrored half, which is
        // the only place the flip shows. Slot 2 is that token.
        let mut case = ScatterCase::filled(UNTOUCHED);
        assert_eq!(case.run(), status::OK, "{}", crate::last_error());
        let mut wrong = EXP_REVERSE;
        // rank * row_total + row_start + half * ps + (local - ps * blk) with the
        // unflipped rank 1 (row_total = 6, row_start = 0, half = 1, ps = 2).
        wrong[2] = 6 + 2;
        assert_ne!(case.reverse, wrong);
        assert_i32_table(&case.reverse, &EXP_REVERSE, UNTOUCHED);
        assert_eq!(case.reverse[2], 2);
    }

    #[test]
    fn negative_mirror_index_without_the_block_flip() {
        // The forward map's flip: `blk = cp_rank + half` (no `2 * cp_size - 1 -
        // 2 * cp_rank`) gives a different block for the second half of the block
        // whenever cp_rank != 0. Rank 1, slot 2 is where it diverges.
        let mut case = ScatterCase::filled(UNTOUCHED);
        case.cp_rank = 1;
        assert_eq!(case.run(), status::OK, "{}", crate::last_error());
        assert_eq!(case.mirror, [2, MIRROR_PAD, 0, 1, MIRROR_PAD, 3]);
        // The unflipped block index for slot 2 is 2 (out of range for sq = 3), so
        // the wrong map would report a pad instead of token 0.
        assert_ne!(case.mirror[2], MIRROR_PAD);
    }

    #[test]
    fn prepare_cp_mirror_scatter_rejects_a_stale_prefix_table() {
        // A cu_lens row whose total does not match the prefixes of these inputs
        // (phase 1 ran for another batch, or not at all) is refused, so the binary
        // searches never walk a foreign table.
        let mut case = ScatterCase::filled(UNTOUCHED);
        case.cu_lens[8] = 7; // row 2 total; recomputed value is 6
        assert_eq!(case.run(), status::ERR_INVALID);
        assert!(
            crate::last_error().contains("stale"),
            "{}",
            crate::last_error()
        );
        case.assert_untouched(UNTOUCHED);
    }

    #[test]
    fn prepare_cp_mirror_scatter_rejects_an_out_of_range_rank() {
        let mut case = ScatterCase::filled(UNTOUCHED);
        case.cp_rank = 2; // cp_size = 1, so ranks are 0 and 1
        assert_eq!(case.run(), status::ERR_INVALID);
        assert!(
            crate::last_error().contains("cp_rank"),
            "{}",
            crate::last_error()
        );
        case.assert_untouched(UNTOUCHED);
    }

    #[test]
    fn prepare_cp_mirror_scatter_rejects_an_overlong_output() {
        // output_len past the mirrored total would make the scatter read past the
        // last segment of cu_lens.
        let mut case = ScatterCase::filled(UNTOUCHED);
        case.output_len = 7;
        case.mirror = vec![UNTOUCHED; 7];
        case.ks = vec![UNTOUCHED; 2 * 7];
        case.ke = vec![UNTOUCHED; 2 * 7];
        assert_eq!(case.run(), status::ERR_SHAPE);
        assert!(
            crate::last_error().contains("output_len"),
            "{}",
            crate::last_error()
        );
        case.assert_untouched(UNTOUCHED);
    }

    impl ScatterCase {
        fn assert_untouched(&self, fill: i32) {
            assert!(self.reverse.iter().all(|v| *v == fill), "reverse");
            assert!(self.mirror.iter().all(|v| *v == fill), "mirror");
            assert!(self.ks.iter().all(|v| *v == fill), "ks");
            assert!(self.ke.iter().all(|v| *v == fill), "ke");
        }
    }

    #[test]
    fn wrappers_reject_length_mismatches() {
        // The safe wrappers check slice lengths before touching the ABI, so a
        // caller that miscomputes a shape gets an error naming the buffer.
        let layout = DecodeMetadataLayout {
            total_q: 8,
            max_seqlen_q: 4,
            max_num_blocks: 2,
            window_size: 4,
            swa_block_size: 8,
            block_size: 4,
            force_load_balance: true,
            klen_stride: 9,
            kv_ca_stride: 10,
            positions_c_stride: 9,
            slot_ca_stride: 10,
        };
        let ratios = DecodeRatios {
            ca: &[1, 4],
            dense: &[2],
            sparse: &[1, 4],
        };
        let err = prepare_decode_metadata(
            &[5, 1],
            &[6, 2, 3],
            &[5, 6],
            &[5, 7, 9, 2, 3, 11],
            &[0, 2, 3],
            &[2, 0],
            &[0, 1],
            &ratios,
            &layout,
        )
        .expect_err("seqlens_k is longer than seqlens_q");
        assert!(err.contains("seqlens_k"), "unexpected error: {err}");

        let err = copy_block_tables(&[2, 1], &[2], &[10, 11], &[0, 2, 2], 3, 2, 2)
            .expect_err("cu_seqlens_q must share n_seq");
        assert!(err.contains("cu_seqlens_q"), "unexpected error: {err}");

        let err = prepare_cp_mirror_prefix(&[0, 3, 4], &[0, 5], &[1, 4], 1, 2)
            .expect_err("cu_seqlens_k must be batch_size + 1");
        assert!(err.contains("cu_seqlens_k"), "unexpected error: {err}");

        let err = prepare_cp_mirror_scatter(&CU_Q, &CU_K, &EXP_CU_LENS[..8], &RATIOS, 1, 0, 4, 6)
            .expect_err("cu_lens must hold every row");
        assert!(err.contains("cu_lens"), "unexpected error: {err}");

        let err = prepare_cp_mirror_scatter(&CU_Q, &CU_K, &EXP_CU_LENS, &RATIOS, 1, 2, 4, 6)
            .expect_err("cp_rank 2 is outside [0, 2)");
        assert!(err.contains("cp_rank"), "unexpected error: {err}");
    }
}

/// CUDA-vs-reference parity harness for the four "decode" entries.
///
/// Same shape as the meta harness: deterministic host inputs, the host reference
/// (the oracle) on host buffers, the CUDA entry on device copies, then a
/// byte-exact comparison of every written output element. `#[ignore]`d because a
/// B200 (SM100) device is required.
#[cfg(all(test, ds41f_cuda_ops))]
mod cuda_parity {
    use super::*;
    use crate::w4a_meta::first_differing_byte;
    use core::ffi::c_void;

    extern "C" {
        fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
        fn cudaFree(ptr: *mut c_void) -> i32;
        fn d41f_cuda_ops_active() -> u32;
        fn d41f_cuda_last_variant() -> *const core::ffi::c_char;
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
            assert_eq!(src.len(), self.bytes);
            assert_eq!(
                unsafe { cudaMemcpy(self.ptr, src.as_ptr().cast(), self.bytes, H2D) },
                0
            );
        }
        fn get(&self, dst: &mut [u8]) {
            assert_eq!(dst.len(), self.bytes);
            assert_eq!(
                unsafe { cudaMemcpy(dst.as_mut_ptr().cast(), self.ptr, self.bytes, D2H) },
                0
            );
        }
    }

    impl Drop for Dev {
        fn drop(&mut self) {
            unsafe {
                cudaFree(self.ptr);
            }
        }
    }

    fn t1(ptr: *mut c_void, len: i64, dtype: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [len, 0, 0, 0],
            stride: [1, 0, 0, 0],
            ndim: 1,
            dtype,
        }
    }

    fn t2(ptr: *mut c_void, rows: i64, cols: i64, stride: i64, dtype: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [rows, cols, 0, 0],
            stride: [stride, 1, 0, 0],
            ndim: 2,
            dtype,
        }
    }

    fn t3(ptr: *mut c_void, d0: i64, d1: i64, d2: i64, dtype: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [d0, d1, d2, 0],
            stride: [d1 * d2, d2, 1, 0],
            ndim: 3,
            dtype,
        }
    }

    fn bytes<T: Copy>(values: &[T]) -> Vec<u8> {
        unsafe {
            core::slice::from_raw_parts(
                values.as_ptr().cast::<u8>(),
                core::mem::size_of_val(values),
            )
        }
        .to_vec()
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
        // 1 only comes from the nvcc-compiled launcher: a host-reference build
        // cannot make this true.
        assert_eq!(unsafe { d41f_cuda_ops_active() }, 1, "not a CUDA build");
    }

    fn assert_variant(expected: &str) {
        let ptr = unsafe { d41f_cuda_last_variant() };
        assert!(!ptr.is_null(), "no variant recorded");
        let got = unsafe { core::ffi::CStr::from_ptr(ptr) }
            .to_str()
            .expect("variant name is utf8");
        assert_eq!(got, expected, "dispatch selected the wrong variant");
    }

    fn device<T: Copy>(values: &[T]) -> Dev {
        let dev = Dev::new(bytes(values).len());
        dev.put(&bytes(values));
        dev
    }

    #[test]
    #[ignore = "needs an SM100 device (B200); CPU-only builds skip it"]
    fn prepare_decode_metadata_cuda_matches_the_reference_byte_for_byte() {
        assert_cuda_path();
        // full: max_seqlen_q 4, max_num_blocks 64, window 1024, swa 64, block 128,
        // force_load_balance false, ca [4, 8], dense [4], sparse [4, 128].
        let n_seq = 2usize;
        let total_q = 8usize;
        let seqlens_q = [1i32, 4];
        let seqlens_k = [4i32, 8];
        let cu_seqlens_q = [1i32, 5];
        let block_tables: Vec<i32> = (0..16).collect();
        let offsets = [0i32, 8, 16];
        let state_idx = [0i32, 1];
        let placeholder = [0u8, 1];
        let ca = [4i32, 8];
        let dense = [4i32];
        let sparse = [4i32, 128];
        let ca_t = ffi::RatioTable {
            values: ca.as_ptr(),
            count: 2,
        };
        let dense_t = ffi::RatioTable {
            values: dense.as_ptr(),
            count: 1,
        };
        let sparse_t = ffi::RatioTable {
            values: sparse.as_ptr(),
            count: 2,
        };

        let mut positions = vec![0i32; total_q];
        let mut vmask = vec![0u8; total_q];
        let mut gate = vec![0u8; total_q];
        let mut fix = vec![0u8; total_q];
        let mut ctx = vec![0i32; total_q];
        let mut klen = vec![0i32; 2 * total_q];
        let mut kv_ca = vec![0i32; total_q * 2];
        let mut kv_swa = vec![0i32; total_q * 2];
        let mut slot_swa = vec![0i32; total_q];
        let mut qidx = vec![0i32; total_q];
        let mut state_out = vec![0i32; total_q];
        let mut pos_c = vec![0i32; 2 * total_q];
        let mut slot_ca = vec![0i32; 2 * total_q];

        let ref_rc = unsafe {
            ffi::d41f_prepare_decode_metadata_ref(
                &t1(seqlens_q.as_ptr() as *mut c_void, 2, dtype::I32),
                &t1(seqlens_k.as_ptr() as *mut c_void, 2, dtype::I32),
                &t1(cu_seqlens_q.as_ptr() as *mut c_void, 2, dtype::I32),
                &t1(block_tables.as_ptr() as *mut c_void, 16, dtype::I32),
                &t1(offsets.as_ptr() as *mut c_void, 3, dtype::I32),
                &t1(state_idx.as_ptr() as *mut c_void, 2, dtype::I32),
                &t1(placeholder.as_ptr() as *mut c_void, 2, dtype::U8),
                &ca_t,
                &dense_t,
                &sparse_t,
                4,
                64,
                1024,
                64,
                128,
                0,
                &mut t1(positions.as_mut_ptr().cast(), 8, dtype::I32),
                &mut t1(vmask.as_mut_ptr().cast(), 8, dtype::U8),
                &mut t1(gate.as_mut_ptr().cast(), 8, dtype::U8),
                &mut t1(fix.as_mut_ptr().cast(), 8, dtype::U8),
                &mut t1(ctx.as_mut_ptr().cast(), 8, dtype::I32),
                &mut t2(klen.as_mut_ptr().cast(), 2, 8, 8, dtype::I32),
                &mut t3(kv_ca.as_mut_ptr().cast(), 1, 8, 2, dtype::I32),
                &mut t2(kv_swa.as_mut_ptr().cast(), 8, 2, 2, dtype::I32),
                &mut t1(slot_swa.as_mut_ptr().cast(), 8, dtype::I32),
                &mut t1(qidx.as_mut_ptr().cast(), 8, dtype::I32),
                &mut t1(state_out.as_mut_ptr().cast(), 8, dtype::I32),
                &mut t2(pos_c.as_mut_ptr().cast(), 2, 8, 8, dtype::I32),
                &mut t2(slot_ca.as_mut_ptr().cast(), 2, 8, 8, dtype::I32),
                crate::stream::entry_or_refuse("d41f_prepare_decode_metadata_ref"),
            )
        };
        assert_eq!(ref_rc, 0, "reference rejected the fixture");

        let d_sq = device(&seqlens_q);
        let d_sk = device(&seqlens_k);
        let d_cu = device(&cu_seqlens_q);
        let d_bt = device(&block_tables);
        let d_off = device(&offsets);
        let d_state = device(&state_idx);
        let d_ph = device(&placeholder);
        let d_positions = device(&positions);
        let d_vmask = device(&vmask);
        let d_gate = device(&gate);
        let d_fix = device(&fix);
        let d_ctx = device(&ctx);
        let d_klen = device(&klen);
        let d_kv_ca = device(&kv_ca);
        let d_kv_swa = device(&kv_swa);
        let d_slot_swa = device(&slot_swa);
        let d_qidx = device(&qidx);
        let d_state_out = device(&state_out);
        let d_pos_c = device(&pos_c);
        let d_slot_ca = device(&slot_ca);
        let rc = unsafe {
            ffi::d41f_prepare_decode_metadata(
                &t1(d_sq.ptr, 2, dtype::I32),
                &t1(d_sk.ptr, 2, dtype::I32),
                &t1(d_cu.ptr, 2, dtype::I32),
                &t1(d_bt.ptr, 16, dtype::I32),
                &t1(d_off.ptr, 3, dtype::I32),
                &t1(d_state.ptr, 2, dtype::I32),
                &t1(d_ph.ptr, 2, dtype::U8),
                &ca_t,
                &dense_t,
                &sparse_t,
                4,
                64,
                1024,
                64,
                128,
                0,
                &mut t1(d_positions.ptr, 8, dtype::I32),
                &mut t1(d_vmask.ptr, 8, dtype::U8),
                &mut t1(d_gate.ptr, 8, dtype::U8),
                &mut t1(d_fix.ptr, 8, dtype::U8),
                &mut t1(d_ctx.ptr, 8, dtype::I32),
                &mut t2(d_klen.ptr, 2, 8, 8, dtype::I32),
                &mut t3(d_kv_ca.ptr, 1, 8, 2, dtype::I32),
                &mut t2(d_kv_swa.ptr, 8, 2, 2, dtype::I32),
                &mut t1(d_slot_swa.ptr, 8, dtype::I32),
                &mut t1(d_qidx.ptr, 8, dtype::I32),
                &mut t1(d_state_out.ptr, 8, dtype::I32),
                &mut t2(d_pos_c.ptr, 2, 8, 8, dtype::I32),
                &mut t2(d_slot_ca.ptr, 2, 8, 8, dtype::I32),
                crate::stream::entry_or_refuse("d41f_prepare_decode_metadata"),
            )
        };
        assert_eq!(rc, 0, "cuda entry rejected the fixture");
        assert_variant("prepare_v4_decode_metadata_tl/full");

        let checks: [(&str, &[u8], &Dev); 13] = [
            ("positions", &bytes(&positions), &d_positions),
            ("valid_token_mask", &bytes(&vmask), &d_vmask),
            ("gate_force_random", &bytes(&gate), &d_gate),
            ("fix_routing_mask", &bytes(&fix), &d_fix),
            ("context_lens", &bytes(&ctx), &d_ctx),
            ("klen", &bytes(&klen), &d_klen),
            ("kv_ca_index_offset_len", &bytes(&kv_ca), &d_kv_ca),
            ("kv_swa_index_offset_len", &bytes(&kv_swa), &d_kv_swa),
            ("slot_mapping_store_swa", &bytes(&slot_swa), &d_slot_swa),
            ("query_indices", &bytes(&qidx), &d_qidx),
            ("state_block_idx_out", &bytes(&state_out), &d_state_out),
            ("positions_c", &bytes(&pos_c), &d_pos_c),
            ("slot_mapping_store_ca", &bytes(&slot_ca), &d_slot_ca),
        ];
        for (name, reference, dev) in checks {
            let mut got = vec![0u8; dev.bytes];
            dev.get(&mut got);
            assert_same(name, reference, &got);
        }
    }

    #[test]
    #[ignore = "needs an SM100 device (B200); CPU-only builds skip it"]
    fn copy_block_tables_cuda_matches_the_reference_byte_for_byte() {
        assert_cuda_path();
        // q4_b64: max_seqlen_q 4, max_num_blocks 64.
        let seqlens_q = [4i32, 4];
        let cu_seqlens_q = [4i32, 8];
        let block_tables: Vec<i32> = (100..116).collect();
        let offsets = [0i32, 8, 16];
        let mut out = vec![0i32; 8 * 64];
        let ref_rc = unsafe {
            ffi::d41f_copy_block_tables_ref(
                &t1(seqlens_q.as_ptr() as *mut c_void, 2, dtype::I32),
                &t1(cu_seqlens_q.as_ptr() as *mut c_void, 2, dtype::I32),
                &t1(block_tables.as_ptr() as *mut c_void, 16, dtype::I32),
                &t1(offsets.as_ptr() as *mut c_void, 3, dtype::I32),
                &mut t2(out.as_mut_ptr().cast(), 8, 64, 64, dtype::I32),
                4,
                64,
                crate::stream::entry_or_refuse("d41f_copy_block_tables_ref"),
            )
        };
        assert_eq!(ref_rc, 0, "reference rejected the fixture");
        let d_sq = device(&seqlens_q);
        let d_cu = device(&cu_seqlens_q);
        let d_bt = device(&block_tables);
        let d_off = device(&offsets);
        let d_out = device(&out);
        let rc = unsafe {
            ffi::d41f_copy_block_tables(
                &t1(d_sq.ptr, 2, dtype::I32),
                &t1(d_cu.ptr, 2, dtype::I32),
                &t1(d_bt.ptr, 16, dtype::I32),
                &t1(d_off.ptr, 3, dtype::I32),
                &mut t2(d_out.ptr, 8, 64, 64, dtype::I32),
                4,
                64,
                crate::stream::entry_or_refuse("d41f_copy_block_tables"),
            )
        };
        assert_eq!(rc, 0, "cuda entry rejected the fixture");
        assert_variant("copy_block_tables_tl/q4_b64");
        let mut got = vec![0u8; d_out.bytes];
        d_out.get(&mut got);
        assert_same("block_tables_out", &bytes(&out), &got);
    }

    #[test]
    #[ignore = "needs an SM100 device (B200); CPU-only builds skip it"]
    fn prepare_cp_mirror_cuda_matches_the_reference_byte_for_byte() {
        assert_cuda_path();
        // cp2_r4_128: cp_size 2, compress_ratios [4, 128]; batch 2, total_q 8.
        // The two entries are the two phases of one upstream prim_func, so this
        // test also pins the launch order: prefix, then scatter.
        let cu_q = [0i32, 4, 8];
        let cu_k = [0i32, 8, 16];
        let ratios = [4i32, 128];
        let ratios_t = ffi::RatioTable {
            values: ratios.as_ptr(),
            count: 2,
        };
        let batch = 2usize;
        let total_q = 8usize;
        let output_len = 4usize;

        let mut ref_lens = vec![0i32; 3 * 3];
        let mut ref_index = vec![0i32; output_len];
        let mut ref_reverse = vec![0i32; total_q];
        let mut ref_ks = vec![0i32; 2 * output_len];
        let mut ref_ke = vec![0i32; 2 * output_len];
        let ref_rc = unsafe {
            ffi::d41f_prepare_cp_mirror_prefix_ref(
                &t1(cu_q.as_ptr() as *mut c_void, 3, dtype::I32),
                &t1(cu_k.as_ptr() as *mut c_void, 3, dtype::I32),
                &mut t2(ref_lens.as_mut_ptr().cast(), 3, 3, 3, dtype::I32),
                2,
                &ratios_t,
                crate::stream::entry_or_refuse("d41f_prepare_cp_mirror_prefix_ref"),
            )
        };
        assert_eq!(ref_rc, 0, "reference prefix rejected the fixture");
        let ref_rc = unsafe {
            ffi::d41f_prepare_cp_mirror_scatter_ref(
                &t1(cu_q.as_ptr() as *mut c_void, 3, dtype::I32),
                &t1(cu_k.as_ptr() as *mut c_void, 3, dtype::I32),
                &t2(ref_lens.as_mut_ptr().cast(), 3, 3, 3, dtype::I32),
                &mut t1(ref_reverse.as_mut_ptr().cast(), 8, dtype::I32),
                &mut t1(ref_index.as_mut_ptr().cast(), 4, dtype::I32),
                &mut t2(ref_ks.as_mut_ptr().cast(), 2, 4, 4, dtype::I32),
                &mut t2(ref_ke.as_mut_ptr().cast(), 2, 4, 4, dtype::I32),
                2,
                0,
                &ratios_t,
                crate::stream::entry_or_refuse("d41f_prepare_cp_mirror_scatter_ref"),
            )
        };
        assert_eq!(ref_rc, 0, "reference scatter rejected the fixture");

        let d_q = device(&cu_q);
        let d_k = device(&cu_k);
        let d_lens = device(&ref_lens);
        let d_index = device(&ref_index);
        let d_reverse = device(&ref_reverse);
        let d_ks = device(&ref_ks);
        let d_ke = device(&ref_ke);
        let rc = unsafe {
            ffi::d41f_prepare_cp_mirror_prefix(
                &t1(d_q.ptr, 3, dtype::I32),
                &t1(d_k.ptr, 3, dtype::I32),
                &mut t2(d_lens.ptr, 3, 3, 3, dtype::I32),
                2,
                &ratios_t,
                crate::stream::entry_or_refuse("d41f_prepare_cp_mirror_prefix"),
            )
        };
        assert_eq!(rc, 0, "cuda prefix rejected the fixture");
        let rc = unsafe {
            ffi::d41f_prepare_cp_mirror_scatter(
                &t1(d_q.ptr, 3, dtype::I32),
                &t1(d_k.ptr, 3, dtype::I32),
                &t2(d_lens.ptr, 3, 3, 3, dtype::I32),
                &mut t1(d_reverse.ptr, 8, dtype::I32),
                &mut t1(d_index.ptr, 4, dtype::I32),
                &mut t2(d_ks.ptr, 2, 4, 4, dtype::I32),
                &mut t2(d_ke.ptr, 2, 4, 4, dtype::I32),
                2,
                0,
                &ratios_t,
                crate::stream::entry_or_refuse("d41f_prepare_cp_mirror_scatter"),
            )
        };
        assert_eq!(rc, 0, "cuda scatter rejected the fixture");
        assert_variant("prepare_cp_mirror_tl/cp2_r4_128");

        for (name, reference, dev) in [
            ("cu_lens", bytes(&ref_lens), &d_lens),
            ("mirror_cp_index", bytes(&ref_index), &d_index),
            ("mirror_cp_reverse_index", bytes(&ref_reverse), &d_reverse),
            ("ks_out", bytes(&ref_ks), &d_ks),
            ("ke_out", bytes(&ref_ke), &d_ke),
        ] {
            let mut got = vec![0u8; dev.bytes];
            dev.get(&mut got);
            assert_same(name, &reference, &got);
        }
        let _ = batch;
    }
}
