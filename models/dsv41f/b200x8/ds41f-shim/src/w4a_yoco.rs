//! w4a_yoco - safe Rust wrappers for the "yoco" operator group.
//!
//! Upstream modules: `prepare_cp_mirror.py::yoco_cp_boundary_fused_tl(cp_size)`
//! and `flash_mla_utils.py::convert_kv_index_tl(s, k, n, block_size)`. Contract:
//! `csrc/d41f_abi_w4a_yoco.h`.
//!
//! Both wrappers mirror the upstream Python wrappers: the YOCO entry takes the
//! two exclusive-prefix offset arrays plus the caller's `total_q_c` and
//! `contrib_pad_len` and returns the two index tables; the KV entry converts the
//! `[b, s, k]` top-k tensor in place, writing -1 for the slots at or past
//! `context_lens`.
//!
//! The YOCO entry is the pair of upstream kernels of one prim_func in one ABI
//! call (the private `cu_lens` table stays inside the callee, see the header):
//! run it once per `cp_rank`, with `contrib_pad_len` equal to the maximum
//! contribution count over the ranks.

#![allow(dead_code)]

#[cfg(not(ds41f_shim_stub))]
use core::ffi::c_void;

#[cfg(not(ds41f_shim_stub))]
use ds41f_sys::abi::{dtype, Tensor};

/// `yoco_contrib_index` value of a pad slot (no kept token at that position).
pub const YOCO_CONTRIB_PAD: i32 = -1;

/// The two redistribution tables of [`yoco_cp_boundary_fused`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct YocoBoundary {
    /// `contrib_pad_len` slots: this rank's slice of the all-gathered flat
    /// table (a full-mirror block position), or [`YOCO_CONTRIB_PAD`].
    pub contrib_index: Vec<i32>,
    /// `total_q_c` slots: compact token -> flat offset into the caller's
    /// `[cp_size, contrib_pad_len]` all-gathered table.
    pub gathered_reverse_index: Vec<i32>,
}

fn fits_i32(value: usize, what: &str) -> Result<i32, String> {
    i32::try_from(value).map_err(|_| format!("{what} {value} does not fit in i32"))
}

#[cfg(not(ds41f_shim_stub))]
mod ffi {
    use core::ffi::c_void;

    use ds41f_sys::abi::Tensor;

    extern "C" {
        #[allow(clippy::too_many_arguments)]
        pub fn d41f_yoco_cp_boundary_fused(
            cu_seqlens_q: *const Tensor,
            cu_seqlens_q_c: *const Tensor,
            yoco_contrib_index: *mut Tensor,
            yoco_gathered_reverse_index: *mut Tensor,
            cp_size: i32,
            cp_rank: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn d41f_convert_kv_index(
            context_lens: *const Tensor,
            block_tables: *const Tensor,
            topk_idxs: *mut Tensor,
            s: i32,
            k: i32,
            n: i32,
            block_size: i32,
            stream: *mut c_void,
        ) -> i32;

        /* Host-oracle aliases of the two entries above: same contract, computed
         * on the host. Always linked; the parity harness compares the two. */
        pub fn d41f_yoco_cp_boundary_fused_ref(
            cu_seqlens_q: *const Tensor,
            cu_seqlens_q_c: *const Tensor,
            yoco_contrib_index: *mut Tensor,
            yoco_gathered_reverse_index: *mut Tensor,
            cp_size: i32,
            cp_rank: i32,
            stream: *mut c_void,
        ) -> i32;

        pub fn d41f_convert_kv_index_ref(
            context_lens: *const Tensor,
            block_tables: *const Tensor,
            topk_idxs: *mut Tensor,
            s: i32,
            k: i32,
            n: i32,
            block_size: i32,
            stream: *mut c_void,
        ) -> i32;
    }

    #[cfg(all(ds41f_cuda_ops, not(test)))]
    pub use self::d41f_yoco_cp_boundary_fused as entry_yoco_cp_boundary_fused;
    #[cfg(any(not(ds41f_cuda_ops), test))]
    pub use self::d41f_yoco_cp_boundary_fused_ref as entry_yoco_cp_boundary_fused;
    #[cfg(all(ds41f_cuda_ops, not(test)))]
    pub use self::d41f_convert_kv_index as entry_convert_kv_index;
    #[cfg(any(not(ds41f_cuda_ops), test))]
    pub use self::d41f_convert_kv_index_ref as entry_convert_kv_index;
}

/// Builds the YOCO CP boundary tables for one rank.
///
/// `cu_seqlens_q` and `cu_seqlens_q_c` are `batch_size + 1` EXCLUSIVE prefix
/// sums (`cu[0] == 0`, non-decreasing; the full and the compact query layout).
/// `total_q_c` is the compact token count (must equal `cu_seqlens_q_c[batch]`)
/// and `contrib_pad_len` is the maximum contribution count over the CP ranks
/// (every rank's total must fit it). Returns the shim's message when the C++
/// side rejects the call; nothing is written in that case.
pub fn yoco_cp_boundary_fused(
    cu_seqlens_q: &[i32],
    cu_seqlens_q_c: &[i32],
    cp_size: usize,
    cp_rank: usize,
    total_q_c: usize,
    contrib_pad_len: usize,
) -> Result<YocoBoundary, String> {
    if cu_seqlens_q.len() < 2 || cu_seqlens_q.len() != cu_seqlens_q_c.len() {
        return Err(format!(
            "yoco_cp_boundary_fused: offsets are {} and {} long, expected the same batch_size + 1",
            cu_seqlens_q.len(),
            cu_seqlens_q_c.len()
        ));
    }
    if cp_size == 0 {
        return Err("yoco_cp_boundary_fused: cp_size must be positive".to_string());
    }
    if cp_rank >= cp_size {
        return Err(format!(
            "yoco_cp_boundary_fused: cp_rank {cp_rank} is outside [0, {cp_size})"
        ));
    }
    if total_q_c == 0 || contrib_pad_len == 0 {
        return Err("yoco_cp_boundary_fused: total_q_c and contrib_pad_len must be positive"
            .to_string());
    }
    let mut out = YocoBoundary {
        contrib_index: vec![0; contrib_pad_len],
        gathered_reverse_index: vec![0; total_q_c],
    };

    #[cfg(not(ds41f_shim_stub))]
    {
        let t_q = Tensor::contiguous_1d(
            cu_seqlens_q.as_ptr().cast_mut().cast(),
            cu_seqlens_q.len() as i64,
            dtype::I32,
        );
        let t_qc = Tensor::contiguous_1d(
            cu_seqlens_q_c.as_ptr().cast_mut().cast(),
            cu_seqlens_q_c.len() as i64,
            dtype::I32,
        );
        let mut t_contrib = Tensor::contiguous_1d(
            out.contrib_index.as_mut_ptr().cast(),
            contrib_pad_len as i64,
            dtype::I32,
        );
        let mut t_reverse = Tensor::contiguous_1d(
            out.gathered_reverse_index.as_mut_ptr().cast(),
            total_q_c as i64,
            dtype::I32,
        );
        let code = unsafe {
            ffi::entry_yoco_cp_boundary_fused(
                &t_q,
                &t_qc,
                &mut t_contrib,
                &mut t_reverse,
                fits_i32(cp_size, "cp_size")?,
                fits_i32(cp_rank, "cp_rank")?,
                crate::stream::entry_or_refuse("entry_yoco_cp_boundary_fused"),
            )
        };
        crate::status_result(code)?;
        return Ok(out);
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = &mut out;
        Err("shim not built".to_string())
    }
}

/// Converts `topk_idxs[b, s, k]` in place from logical token positions to
/// physical paged-KV slots.
///
/// `context_lens[b, s]` is the number of live top-k slots of the row; the slots
/// at or past it are overwritten with -1 (their previous content is not read).
/// `block_tables[b, n]` maps a logical block to its physical block id, and the
/// mapped slot is `block_tables[b, x / block_size] * block_size + x % block_size`.
/// `s`, `k` and `n` are the upstream factory arguments and must agree with the
/// slice lengths; `block_size` must be positive. Out-of-range live indices are
/// rejected, never clamped. The shim validates the whole call before the
/// in-place rewrite, so a rejected call leaves the tensor untouched.
pub fn convert_kv_index(
    topk_idxs: &mut [i32],
    context_lens: &[i32],
    block_tables: &[i32],
    s: usize,
    k: usize,
    n: usize,
    block_size: usize,
) -> Result<(), String> {
    if s == 0 || k == 0 || n == 0 || block_size == 0 {
        return Err("convert_kv_index: s, k, n and block_size must be positive".to_string());
    }
    let row = s
        .checked_mul(k)
        .ok_or_else(|| "convert_kv_index: s * k overflows".to_string())?;
    if topk_idxs.len() % row != 0 {
        return Err(format!(
            "convert_kv_index: topk_idxs has {} entries, not a multiple of s * k = {row}",
            topk_idxs.len()
        ));
    }
    let b = topk_idxs.len() / row;
    if context_lens.len() != b * s {
        return Err(format!(
            "convert_kv_index: context_lens has {} entries, expected b * s = {}",
            context_lens.len(),
            b * s
        ));
    }
    if block_tables.len() != b * n {
        return Err(format!(
            "convert_kv_index: block_tables has {} entries, expected b * n = {}",
            block_tables.len(),
            b * n
        ));
    }

    #[cfg(not(ds41f_shim_stub))]
    {
        let t_ctx = Tensor::contiguous_2d(
            context_lens.as_ptr().cast_mut().cast(),
            b as i64,
            s as i64,
            dtype::I32,
        );
        let t_bt = Tensor::contiguous_2d(
            block_tables.as_ptr().cast_mut().cast(),
            b as i64,
            n as i64,
            dtype::I32,
        );
        let mut t_topk = Tensor::contiguous(
            topk_idxs.as_mut_ptr().cast(),
            &[b as i64, s as i64, k as i64],
            dtype::I32,
        );
        let code = unsafe {
            ffi::entry_convert_kv_index(
                &t_ctx,
                &t_bt,
                &mut t_topk,
                fits_i32(s, "s")?,
                fits_i32(k, "k")?,
                fits_i32(n, "n")?,
                fits_i32(block_size, "block_size")?,
                crate::stream::entry_or_refuse("entry_convert_kv_index"),
            )
        };
        crate::status_result(code)?;
        return Ok(());
    }
    #[cfg(ds41f_shim_stub)]
    {
        Err("shim not built".to_string())
    }
}

#[cfg(all(test, not(ds41f_shim_stub)))]
mod tests {
    use super::*;
    use ds41f_sys::abi::status;

    /// Value a slot keeps when the call must not write it.
    const UNTOUCHED: i32 = 0x5A5A_5A5A;

    fn raw_1d(data: *mut c_void, len: i64) -> Tensor {
        Tensor::contiguous_1d(data, len, dtype::I32)
    }

    fn raw_2d(data: *mut c_void, rows: i64, cols: i64) -> Tensor {
        Tensor::contiguous_2d(data, rows, cols, dtype::I32)
    }

    fn raw_3d(data: *mut c_void, dims: &[i64]) -> Tensor {
        Tensor::contiguous(data, dims, dtype::I32)
    }

    /// The YOCO fixture: cp_size 2, batch 3.
    ///
    ///   seq 0: sq = 5, keep = 3 -> clip 2, ps 2; rank 1 owns blocks 1 and 2
    ///   seq 1: sq = 4, keep = 0 -> clip 4, ps 1; nothing is kept
    ///   seq 2: sq = 8, keep = 2 -> clip 6, ps 2; rank 0 owns block 3
    ///
    /// Row totals: rank 0 = 2, rank 1 = 3, full mirror = 10, so
    /// contrib_pad_len = 3 and total_q_c = 5. The three sequences differ, so the
    /// fixture also exercises the per-row binary search over the private table.
    fn yoco_fixture(cp_rank: usize) -> YocoBoundary {
        let cu_q = [0i32, 5, 9, 17];
        let cu_q_c = [0i32, 3, 3, 5];
        yoco_cp_boundary_fused(&cu_q, &cu_q_c, 2, cp_rank, 5, 3).expect("fixture rejected")
    }

    /// The KV-index fixture: b = 2, s = 2, k = 4, n = 4, block_size = 4 (a
    /// 16-slot logical capacity). Dead slots are pre-filled with [`UNTOUCHED`]
    /// so a missing -1 store is visible. The b0 s1 context (16) is the logical
    /// capacity, larger than k, so a scan that trusts it without clamping to k
    /// would walk past the row.
    fn kv_fixture() -> (Vec<i32>, Vec<i32>, Vec<i32>) {
        let topk = vec![
            0, 3, 4, 15, // (b0, s0), context 4 -> all four live
            1, 2, 5, 6, // (b0, s1), context 16 -> all four live
            9, 10, 11, 12, // (b1, s0), context 0 -> all dead
            9, 10, UNTOUCHED, UNTOUCHED, // (b1, s1), context 2 -> the first two live
        ];
        let context_lens = [4i32, 16, 0, 2];
        // b0: [5, 7, 9, 11]; b1: [1, 2, 3, 4].
        let block_tables = [5i32, 7, 9, 11, 1, 2, 3, 4];
        (topk, context_lens.to_vec(), block_tables.to_vec())
    }

    /// Every element of both YOCO tables, for both ranks.
    ///
    /// Hand-computed from the upstream definition:
    ///   row totals: rank0 = 0 + 0 + 2 = 2; rank1 = 3 + 0 + 0 = 3;
    ///               full mirror = 4 + 2 + 4 = 10;
    ///   reverse (rank independent): seq0 keeps local 2, 3, 4 of 5:
    ///     local 2 -> block 1 (rank 1), ordinal 0 -> 1 * 3 + 0 = 3
    ///     local 3 -> block 1 (rank 1), ordinal 1 -> 1 * 3 + 1 = 4
    ///     local 4 -> block 2 (rank 1), ordinal 2 -> 1 * 3 + 2 = 5
    ///     seq2 keeps local 6, 7 of 8:
    ///     local 6 -> block 3 (rank 0), ordinal 0 -> 0 * 3 + 0 = 0
    ///     local 7 -> block 3 (rank 0), ordinal 1 -> 0 * 3 + 1 = 1
    ///   contrib rank 1: seq0 blocks 1 (2 entries) and 2 (1 entry), full-mirror
    ///     base 0 -> [0, 1, 2];
    ///   contrib rank 0: seq2 block 3 (2 entries), full-mirror base
    ///     2 * ps(seq0) + 2 * ps(seq1) = 4 + 2 = 6, half 1 -> [8, 9, -1].
    #[test]
    fn yoco_cp_boundary_fused_all_elements() {
        let rank0 = yoco_fixture(0);
        assert_eq!(rank0.gathered_reverse_index, vec![3, 4, 5, 0, 1]);
        assert_eq!(rank0.contrib_index, vec![8, 9, YOCO_CONTRIB_PAD]);

        let rank1 = yoco_fixture(1);
        assert_eq!(rank1.gathered_reverse_index, vec![3, 4, 5, 0, 1]);
        assert_eq!(rank1.contrib_index, vec![0, 1, 2]);
    }

    /// The reverse index must map block `blk` to the mirrored rank, not to
    /// `blk` itself: compact token 3 of the fixture is block 3 of rank 0, so a
    /// non-mirrored kernel would produce 3 * contrib_pad_len + 0 = 9.
    #[test]
    fn yoco_reverse_index_uses_the_mirrored_block() {
        let out = yoco_fixture(0);
        assert_eq!(out.gathered_reverse_index[3], 0);
        assert_eq!(out.gathered_reverse_index[4], 1);
    }

    /// The private table is an EXCLUSIVE prefix: rank 1's first contribution has
    /// ordinal 0, so token 0 maps to 1 * 3 + 0 = 3. An inclusive prefix (or one
    /// that also counted the current sequence) would add 2 or 3 and give 5 or 6.
    #[test]
    fn yoco_prefix_is_exclusive() {
        let out = yoco_fixture(0);
        assert_eq!(out.gathered_reverse_index[0], 3);
        assert_ne!(out.gathered_reverse_index[0], 5);
        assert_ne!(out.gathered_reverse_index[0], 6);
    }

    /// Slots past the rank's own contribution total are pads, not stale data.
    #[test]
    fn yoco_contrib_pad_tail_is_minus_one() {
        let out = yoco_fixture(0);
        assert_eq!(out.contrib_index.len(), 3);
        assert_eq!(out.contrib_index[2], YOCO_CONTRIB_PAD);
        let rank1 = yoco_fixture(1);
        assert!(rank1.contrib_index.iter().all(|value| *value != YOCO_CONTRIB_PAD));
    }

    /// Rejections through the raw ABI, with sentinel-filled outputs: every call
    /// must leave both outputs untouched.
    #[test]
    fn yoco_cp_boundary_fused_rejects_bad_calls() {
        let cu_q = [0i32, 5, 9, 17];
        let good_c = [0i32, 3, 3, 5];
        let cases: [(&str, &[i32], &[i32], i32, i32, i64, i64); 6] = [
            // cp_rank must be < cp_size.
            ("cp_rank", &cu_q, &good_c, 2, 2, 5, 3),
            // A compact layout cannot keep more tokens than the full one.
            ("keep>sq", &cu_q, &[0, 6, 6, 8], 2, 0, 8, 3),
            // total_q_c must equal cu_seqlens_q_c[batch].
            ("total", &cu_q, &good_c, 2, 0, 6, 3),
            // contrib_pad_len must cover every rank's total (rank 1 has 3).
            ("pad", &cu_q, &good_c, 2, 0, 5, 2),
            // The offsets must be non-decreasing prefixes starting at 0.
            ("monotone", &cu_q, &[0, 3, 2, 5], 2, 0, 5, 3),
            ("origin", &[1, 5, 9, 17], &good_c, 2, 0, 5, 3),
        ];
        for (name, q, qc, cp_size, cp_rank, total_q_c, contrib_pad_len) in cases {
            let mut contrib = vec![UNTOUCHED; contrib_pad_len as usize];
            let mut reverse = vec![UNTOUCHED; total_q_c as usize];
            let mut t_q = raw_1d(q.as_ptr() as *mut c_void, q.len() as i64);
            let mut t_qc = raw_1d(qc.as_ptr() as *mut c_void, qc.len() as i64);
            let mut t_contrib = raw_1d(contrib.as_mut_ptr().cast(), contrib_pad_len);
            let mut t_reverse = raw_1d(reverse.as_mut_ptr().cast(), total_q_c);
            let code = unsafe {
                ffi::d41f_yoco_cp_boundary_fused_ref(
                    &mut t_q,
                    &mut t_qc,
                    &mut t_contrib,
                    &mut t_reverse,
                    cp_size,
                    cp_rank,
                    core::ptr::null_mut(),
                )
            };
            assert_ne!(code, status::OK, "case {name} must be rejected");
            assert!(
                contrib.iter().all(|value| *value == UNTOUCHED),
                "case {name} wrote contrib_index"
            );
            assert!(
                reverse.iter().all(|value| *value == UNTOUCHED),
                "case {name} wrote gathered_reverse_index"
            );
        }
    }

    /// Foreign dtypes and malformed descriptors are refused before any store.
    #[test]
    fn yoco_cp_boundary_fused_rejects_bad_descriptors() {
        let q = [0i32, 5, 9, 17];
        let qc = [0i32, 3, 3, 5];
        let mut contrib = vec![UNTOUCHED; 3];
        let mut reverse = vec![UNTOUCHED; 5];
        let mut t_q = raw_1d(q.as_ptr() as *mut c_void, q.len() as i64);
        let mut t_qc = raw_1d(qc.as_ptr() as *mut c_void, qc.len() as i64);
        let mut t_contrib = raw_1d(contrib.as_mut_ptr().cast(), 3);
        let mut t_reverse = raw_1d(reverse.as_mut_ptr().cast(), 5);
        t_contrib.dtype = dtype::F32;
        let code = unsafe {
            ffi::d41f_yoco_cp_boundary_fused_ref(
                &mut t_q,
                &mut t_qc,
                &mut t_contrib,
                &mut t_reverse,
                2,
                0,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_UNSUPPORTED, "a foreign dtype must be refused");
        assert!(contrib.iter().all(|value| *value == UNTOUCHED));
        assert!(reverse.iter().all(|value| *value == UNTOUCHED));
    }

    /// Every element of the KV-index conversion.
    ///
    ///   (b0, s0) context 4:  0 -> 5*4+0=20, 3 -> 5*4+3=23,
    ///                        4 -> 7*4+0=28, 15 -> 11*4+3=47
    ///   (b0, s1) context 16: 1 -> 21, 2 -> 22, 5 -> 29, 6 -> 30
    ///   (b1, s0) context 0:  all -1
    ///   (b1, s1) context 2:  9 -> 3*4+1=13, 10 -> 3*4+2=14, the rest -1
    #[test]
    fn convert_kv_index_all_elements() {
        let (mut topk, context, block_tables) = kv_fixture();
        convert_kv_index(&mut topk, &context, &block_tables, 2, 4, 4, 4)
            .expect("fixture rejected");
        assert_eq!(
            topk,
            vec![
                20, 23, 28, 47, // b0 s0
                21, 22, 29, 30, // b0 s1
                -1, -1, -1, -1, // b1 s0
                13, 14, -1, -1, // b1 s1
            ]
        );
    }

    /// The page stride is `block_size`, not 1: slot 0 of block 0 maps to 20,
    /// while a kernel that forgot the stride would write 5 (the raw table entry).
    #[test]
    fn convert_kv_index_page_stride_is_block_size() {
        let (mut topk, context, block_tables) = kv_fixture();
        convert_kv_index(&mut topk, &context, &block_tables, 2, 4, 4, 4)
            .expect("fixture rejected");
        assert_eq!(topk[0], 20);
        assert_ne!(topk[0], 5);
        assert_eq!(topk[3], 47);
        assert_ne!(topk[3], 11);
    }

    /// Dead slots become -1 even when they still hold a stale (sentinel) value.
    #[test]
    fn convert_kv_index_dead_slots_are_minus_one() {
        let (mut topk, context, block_tables) = kv_fixture();
        convert_kv_index(&mut topk, &context, &block_tables, 2, 4, 4, 4)
            .expect("fixture rejected");
        for row in [2usize, 3] {
            for slot in 0..4usize {
                if row == 3 && slot < 2 {
                    continue;
                }
                assert_eq!(topk[row * 4 + slot], -1, "row {row} slot {slot}");
            }
        }
        assert_eq!(topk[2 * 4], -1);
        assert_eq!(topk[3 * 4 + 2], -1);
    }

    /// Out-of-range live indices and impossible context lengths are rejected.
    /// Nothing is written, so the sentinel in the dead slots and the original
    /// live values survive.
    #[test]
    fn convert_kv_index_rejects_out_of_range() {
        let (topk, context, block_tables) = kv_fixture();
        let cases: [(&str, i32, i32); 3] = [
            // A live topk index at the logical capacity (16) cannot be mapped.
            ("topk=16", 16, 4),
            // A negative live index has no logical block.
            ("topk=-1", -1, 4),
            // More live slots than the paged capacity can hold.
            ("context", 3, 17),
        ];
        for (name, live_value, context0) in cases {
            let mut topk = topk.clone();
            topk[0] = live_value;
            let mut context = context.clone();
            context[0] = context0;
            let before = topk.clone();
            let code = {
                let mut t_ctx = raw_2d(context.as_ptr() as *mut c_void, 2, 2);
                let mut t_bt = raw_2d(block_tables.as_ptr() as *mut c_void, 2, 4);
                let mut t_topk = raw_3d(topk.as_mut_ptr().cast(), &[2, 2, 4]);
                unsafe {
                    ffi::d41f_convert_kv_index_ref(
                        &mut t_ctx,
                        &mut t_bt,
                        &mut t_topk,
                        2,
                        4,
                        4,
                        4,
                        core::ptr::null_mut(),
                    )
                }
            };
            assert_ne!(code, status::OK, "case {name} must be rejected");
            assert_eq!(topk, before, "case {name} wrote the tensor");
        }
    }

    /// The factory scalars must agree with the descriptor extents, and
    /// block_size must be positive; the C ABI rejects the mismatch.
    #[test]
    fn convert_kv_index_rejects_bad_scalars() {
        let (topk, context, block_tables) = kv_fixture();
        let cases: [(&str, i32, i32, i32, i32); 3] = [
            ("s", 3, 4, 4, 4),
            ("n", 2, 4, 5, 4),
            ("block_size", 2, 4, 4, 0),
        ];
        for (name, s, k, n, block_size) in cases {
            let mut topk = topk.clone();
            let before = topk.clone();
            let code = {
                let mut t_ctx = raw_2d(context.as_ptr() as *mut c_void, 2, 2);
                let mut t_bt = raw_2d(block_tables.as_ptr() as *mut c_void, 2, 4);
                let mut t_topk = raw_3d(topk.as_mut_ptr().cast(), &[2, 2, 4]);
                unsafe {
                    ffi::d41f_convert_kv_index_ref(
                        &mut t_ctx,
                        &mut t_bt,
                        &mut t_topk,
                        s,
                        k,
                        n,
                        block_size,
                        core::ptr::null_mut(),
                    )
                }
            };
            assert_ne!(code, status::OK, "case {name} must be rejected");
            assert_eq!(topk, before, "case {name} wrote the tensor");
        }
    }
}

/// Guard for the comparison the CUDA parity tests rely on: a mutated copy is
/// never equal, so a byte-exact assertion cannot pass by accident. Runs in the
/// sandbox (no CUDA, no `#[ignore]`).
#[cfg(test)]
mod parity_guard {
    #[test]
    fn parity_helper_detects_a_mutated_buffer() {
        let oracle: Vec<i32> = (0..64).map(|i| i * 3 - 7).collect();
        let mut cuda = oracle.clone();
        assert_eq!(oracle, cuda, "identical buffers must compare equal");
        cuda[17] = cuda[17].wrapping_add(1);
        assert_ne!(oracle, cuda, "a mutated buffer must be detected");
    }
}

/// CUDA vs host-oracle parity for this group's two dispatching entries
/// (`d41f_yoco_cp_boundary_fused`, `d41f_convert_kv_index`).
///
/// Compiled only in a `DS41F_WITH_CUDA_OPS=1` test build, so the sandbox
/// reports zero of these tests even under `--ignored`. On a GPU host run:
/// `cargo test -p ds41f-shim -- --ignored cuda_parity`.
///
/// Every test asserts `d41f_cuda_ops_active() == 1` first (that value can only
/// come from an nvcc-compiled launcher), then the group's variant count, then
/// after each dispatch the variant name recorded by the launcher, so a
/// host-reference fallback cannot masquerade as a CUDA run. Inputs and outputs
/// live in `cudaMalloc` memory and the oracle side is the always-linked
/// `_ref` alias, run on host copies of the same inputs.
#[cfg(all(test, ds41f_cuda_ops))]
mod cuda_parity {
    use super::*;
    use core::ffi::c_void;
    use ds41f_sys::abi::status;

    extern "C" {
        fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
        fn cudaFree(ptr: *mut c_void) -> i32;
        // nvcc-compiled probes. d41f_cuda_ops_active also exists strongly in the
        // meta/decode launcher; the weak copy in ours keeps a lone link resolvable.
        fn d41f_cuda_ops_active() -> u32;
        fn d41f_cuda_w4a_yoco_sched_variant_count() -> i32;
        fn d41f_cuda_w4a_yoco_sched_last_variant() -> *const core::ffi::c_char;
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

    fn t1(ptr: *mut c_void, len: i64, dtype_code: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [len, 0, 0, 0],
            stride: [1, 0, 0, 0],
            ndim: 1,
            dtype: dtype_code,
        }
    }

    fn t2(ptr: *mut c_void, rows: i64, cols: i64, dtype_code: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [rows, cols, 0, 0],
            stride: [cols, 1, 0, 0],
            ndim: 2,
            dtype: dtype_code,
        }
    }

    fn t3(ptr: *mut c_void, d0: i64, d1: i64, d2: i64, dtype_code: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [d0, d1, d2, 0],
            stride: [d1 * d2, d2, 1, 0],
            ndim: 3,
            dtype: dtype_code,
        }
    }

    fn assert_cuda_path() {
        assert_eq!(unsafe { d41f_cuda_ops_active() }, 1, "not a CUDA build");
        assert_eq!(
            unsafe { d41f_cuda_w4a_yoco_sched_variant_count() },
            5,
            "launcher variant count"
        );
    }

    fn assert_variant(expected: &str) {
        let ptr = unsafe { d41f_cuda_w4a_yoco_sched_last_variant() };
        assert!(!ptr.is_null(), "no variant recorded");
        let got = unsafe { core::ffi::CStr::from_ptr(ptr) }
            .to_str()
            .expect("variant name is utf8");
        assert_eq!(got, expected, "dispatch selected the wrong variant");
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_yoco_cp_boundary_fused() {
        assert_cuda_path();
        // Bound variant: yoco_cp_boundary_fused_tl/cp2, the unit-test fixture
        // (cp_size 2, batch 3, total_q_c 5, contrib_pad_len 3).
        let cu_q = [0i32, 5, 9, 17];
        let cu_q_c = [0i32, 3, 3, 5];
        let total_q_c = 5usize;
        let contrib_pad_len = 3usize;
        let d_q = Dev::new(core::mem::size_of_val(&cu_q[..]));
        d_q.put(&cu_q);
        let d_qc = Dev::new(core::mem::size_of_val(&cu_q_c[..]));
        d_qc.put(&cu_q_c);
        let d_contrib = Dev::new(contrib_pad_len * 4);
        let d_rev = Dev::new(total_q_c * 4);

        for rank in [0i32, 1i32] {
            let mut cuda_contrib = vec![0x5A5A_5A5Ai32; contrib_pad_len];
            let mut cuda_rev = vec![0x5A5A_5A5Ai32; total_q_c];
            let mut ref_contrib = cuda_contrib.clone();
            let mut ref_rev = cuda_rev.clone();
            d_contrib.put(&cuda_contrib);
            d_rev.put(&cuda_rev);

            let t_q = t1(d_q.ptr, cu_q.len() as i64, dtype::I32);
            let t_qc = t1(d_qc.ptr, cu_q_c.len() as i64, dtype::I32);
            let mut t_contrib = t1(d_contrib.ptr, contrib_pad_len as i64, dtype::I32);
            let mut t_rev = t1(d_rev.ptr, total_q_c as i64, dtype::I32);
            let code = unsafe {
                ffi::d41f_yoco_cp_boundary_fused(
                    &t_q,
                    &t_qc,
                    &mut t_contrib,
                    &mut t_rev,
                    2,
                    rank,
                    crate::stream::entry_or_refuse("d41f_yoco_cp_boundary_fused"),
                )
            };
            assert_eq!(code, status::OK, "rank {rank}: {}", crate::last_error());
            assert_variant("yoco_cp_boundary_fused_tl/cp2");
            d_contrib.get(&mut cuda_contrib);
            d_rev.get(&mut cuda_rev);

            let t_q = t1(cu_q.as_ptr() as *mut c_void, cu_q.len() as i64, dtype::I32);
            let t_qc = t1(cu_q_c.as_ptr() as *mut c_void, cu_q_c.len() as i64, dtype::I32);
            let mut t_contrib =
                t1(ref_contrib.as_mut_ptr().cast(), contrib_pad_len as i64, dtype::I32);
            let mut t_rev = t1(ref_rev.as_mut_ptr().cast(), total_q_c as i64, dtype::I32);
            let code = unsafe {
                ffi::d41f_yoco_cp_boundary_fused_ref(
                    &t_q,
                    &t_qc,
                    &mut t_contrib,
                    &mut t_rev,
                    2,
                    rank,
                    crate::stream::entry_or_refuse("d41f_yoco_cp_boundary_fused_ref"),
                )
            };
            assert_eq!(code, status::OK, "ref rank {rank}: {}", crate::last_error());
            assert_eq!(cuda_contrib, ref_contrib, "rank {rank}: contrib index mismatch");
            assert_eq!(cuda_rev, ref_rev, "rank {rank}: reverse index mismatch");
        }
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_convert_kv_index() {
        assert_cuda_path();
        // Bound variant: convert_kv_index_tl/s4_k8_n64_bs64.
        let (s, k, n, block_size) = (4i32, 8i32, 64i32, 64i32);
        let b = 3i64;
        let rows = (b * s as i64) as usize;
        let context_lens: Vec<i32> = vec![8, 4, 0, 8, 8, 8, 2, 0, 3, 1, 8, 8];
        let mut topk: Vec<i32> = (0..(b * s as i64 * k as i64) as usize)
            .map(|i| ((i * 37 + 5) % 4096) as i32)
            .collect();
        let block_tables: Vec<i32> = (0..(b * n as i64) as usize)
            .map(|i| 100 + i as i32)
            .collect();
        assert_eq!(context_lens.len(), rows);
        let mut cuda_topk = topk.clone();
        let mut ref_topk = topk.clone();

        let d_cl = Dev::new(core::mem::size_of_val(&context_lens[..]));
        d_cl.put(&context_lens);
        let d_bt = Dev::new(core::mem::size_of_val(&block_tables[..]));
        d_bt.put(&block_tables);
        let d_topk = Dev::new(core::mem::size_of_val(&topk[..]));
        d_topk.put(&topk);

        let t_cl = t2(d_cl.ptr, b, s as i64, dtype::I32);
        let t_bt = t2(d_bt.ptr, b, n as i64, dtype::I32);
        let mut t_topk = t3(d_topk.ptr, b, s as i64, k as i64, dtype::I32);
        let code = unsafe {
            ffi::d41f_convert_kv_index(
                &t_cl,
                &t_bt,
                &mut t_topk,
                s,
                k,
                n,
                block_size,
                crate::stream::entry_or_refuse("d41f_convert_kv_index"),
            )
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant("convert_kv_index_tl/s4_k8_n64_bs64");
        d_topk.get(&mut cuda_topk);

        let t_cl = t2(context_lens.as_ptr() as *mut c_void, b, s as i64, dtype::I32);
        let t_bt = t2(block_tables.as_ptr() as *mut c_void, b, n as i64, dtype::I32);
        let mut t_topk = t3(ref_topk.as_mut_ptr().cast(), b, s as i64, k as i64, dtype::I32);
        let code = unsafe {
            ffi::d41f_convert_kv_index_ref(
                &t_cl,
                &t_bt,
                &mut t_topk,
                s,
                k,
                n,
                block_size,
                crate::stream::entry_or_refuse("d41f_convert_kv_index_ref"),
            )
        };
        assert_eq!(code, status::OK, "ref: {}", crate::last_error());
        assert_eq!(cuda_topk, ref_topk, "element mismatch");
    }
}
