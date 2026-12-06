//! `d41f_mega_moe_fp8_ref` on the bytes the s18 arm stages - a diagnosis, not a path.
//!
//! Why this module exists rather than a call in `layer0.rs`: the driver must not be able
//! to pass a device step by computing it on the host, and
//! `layer0::tests::the_driver_never_links_a_host_oracle_entry` enforces that by refusing
//! any `_ref` symbol in the driver's source. That rule is about the *measured* path, and
//! this module keeps it: the switch (`LAYER0_MOE_ORACLE=1`) is off by default, the kernel
//! still runs and still publishes `t12_moe_out`, and the oracle's output is written only
//! as the diagnosis-only tap `d12_moe_out_oracle`, which `layer0-diff` skips and no
//! criterion reads.
//!
//! What it answers: the kernel reads its activations out of the symmetric buffer and its
//! weights from the ABI tensors, while the oracle reads both from the ABI tensors.
//! Running it on the same bytes therefore splits "the layout the driver stages is wrong"
//! from "the kernel consumes that layout differently". The first case is findable on the
//! host; the second is a kernel or staging question.

use core::ffi::c_void;

use ds41f_sys::abi::{dtype, status, Tensor};
use crate::layer0::DTYPE_I64;

use crate::layer0::{
    align_up, last_error, u32_bytes, Geo, MegaMoeArgs, MoeBlockMArgs, MoeWeightSf, SymBuffer,
    SymBufferConfig,
};

extern "C" {
    fn d41f_sym_buffer_create(config: *const SymBufferConfig, out: *mut SymBuffer, stream: *mut c_void) -> i32;
    fn d41f_sym_buffer_destroy(buffer: *mut SymBuffer, stream: *mut c_void) -> i32;
    fn d41f_moe_block_m(args: *const MoeBlockMArgs, out: *mut i32, stream: *mut c_void) -> i32;
    fn d41f_mega_moe_fp8_ref(
        args: *const MegaMoeArgs,
        weight_sf: *const MoeWeightSf,
        stream: *mut c_void,
    ) -> i32;
}

/// Whether this run also computes the MoE with the entry's own host oracle.
pub fn enabled() -> bool {
    crate::layer0::diag_mode(std::env::var("LAYER0_MOE_ORACLE").ok().as_deref())
}

/// One host `d41f_tensor` over bytes that are already in this process.
fn host_tensor(shape: &[i64], strides: &[i64], dt: i32, data: *mut c_void) -> Tensor {
    assert_eq!(shape.len(), strides.len(), "host_tensor: rank mismatch");
    let mut t = Tensor { data, shape: [0; 4], stride: [0; 4], ndim: shape.len() as i32, dtype: dt };
    for (i, (s, st)) in shape.iter().zip(strides).enumerate() {
        t.shape[i] = *s;
        t.stride[i] = *st;
    }
    t
}

/// Row-major strides for an extent.
fn contiguous(shape: &[i64]) -> Vec<i64> {
    let mut strides = vec![1i64; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// The shared expert's scale table as the entry reads it: the caller stages the
/// bytes, exactly as it does for the routed tables.
///
/// That is deliberate. The shared table's order is two moves
/// (`expand_rows` -> `interleave_gate_up` -> `mn_major_utccp_bytes`), and a
/// diagnosis that re-derived them here could agree with a wrong arm by sharing the
/// mistake. Passing the bytes keeps the oracle's comparison one-sided: the bytes are
/// what the device got, and the only thing under test is the entry's reader.
/// Everything the s18 arm hands the entry, computed on the host from the same bytes.
///
/// Returns the oracle's `y` as bf16 bytes, `[n, hidden]`.
#[allow(clippy::too_many_arguments)]
pub fn run(
    geo: &Geo,
    n: usize,
    x: &[u8],
    x_sf: &[u8],
    topk_idx: &[u8],
    topk_w: &[u8],
    l1: &[u8],
    l2: &[u8],
    sh_l1: &[u8],
    sh_l2: &[u8],
    l1_sf: &ds41f_weights::moe_layout::MegaMoeWeightSf,
    l2_sf: &ds41f_weights::moe_layout::MegaMoeWeightSf,
    sh_l1_sf: &[u8],
    sh_l2_sf: &[u8],
    block_m: i32,
) -> Result<Vec<u8>, String> {
    let config = geo.sym_buffer_config(n);
    // The argument gate requires an allocated handle and a matching rank pointer. The
    // oracle reads nothing from it, but a real one keeps the gate identical to the
    // kernel's call instead of relaxing it for the diagnosis.
    let mut handle = SymBuffer { base: std::ptr::null_mut(), num_bytes: 0, config, is_allocated: 0 };
    // SAFETY: `config` is a live plain struct and `handle` is writable.
    let code = unsafe { d41f_sym_buffer_create(&config, &mut handle, ds41f_shim::stream::entry_or_refuse("d41f_sym_buffer_create")) };
    if code != status::OK {
        return Err(format!("moe oracle: d41f_sym_buffer_create: {code}: {}", last_error()));
    }
    let result = run_with_handle(
        geo, n, x, x_sf, topk_idx, topk_w, l1, l2, sh_l1, sh_l2, l1_sf, l2_sf, sh_l1_sf, sh_l2_sf,
        block_m, &handle,
    );
    // SAFETY: `handle` came from create above and is not used again.
    let destroyed = unsafe { d41f_sym_buffer_destroy(&mut handle, ds41f_shim::stream::entry_or_refuse("d41f_sym_buffer_destroy")) };
    if destroyed != status::OK {
        return Err(format!("moe oracle: d41f_sym_buffer_destroy: {destroyed}: {}", last_error()));
    }
    result
}

/// [`run`] on a handle the caller already has; the test passes a stated dummy, because the
/// descriptor construction is host code and the sandbox has no CUDA to create one.
#[allow(clippy::too_many_arguments)]
pub fn run_with_handle(
    geo: &Geo,
    n: usize,
    x: &[u8],
    x_sf: &[u8],
    topk_idx: &[u8],
    topk_w: &[u8],
    l1: &[u8],
    l2: &[u8],
    sh_l1: &[u8],
    sh_l2: &[u8],
    l1_sf: &ds41f_weights::moe_layout::MegaMoeWeightSf,
    l2_sf: &ds41f_weights::moe_layout::MegaMoeWeightSf,
    sh_l1_sf: &[u8],
    sh_l2_sf: &[u8],
    block_m: i32,
    handle: &SymBuffer,
) -> Result<Vec<u8>, String> {
    let (experts, inter, hidden, topk) = (geo.n_routed, geo.moe_inter, geo.hidden, geo.topk);
    let shared = geo.shared_experts.min(1);
    // Something owns each byte range for the length of the call.
    let xb = x.to_vec();
    let xsfb = x_sf.to_vec();
    let idxb = topk_idx.to_vec();
    let wb = topk_w.to_vec();
    let l1b = l1.to_vec();
    let l2b = l2.to_vec();
    let shl1b = sh_l1.to_vec();
    let shl2b = sh_l2.to_vec();
    let sf1b = u32_bytes(&l1_sf.words);
    let sf2b = u32_bytes(&l2_sf.words);
    let shsf1b = sh_l1_sf.to_vec();
    let shsf2b = sh_l2_sf.to_vec();
    let mut yb = vec![0u8; n * hidden * 2];

    // The same extents and strides the arm gives the kernel: contiguous activations,
    // MN-major TMA-pitched scale tables.
    let mut x_t = host_tensor(&[n as i64, hidden as i64], &[hidden as i64, 1], dtype::FP8_E4M3, xb.as_ptr() as *mut c_void);
    let mut xsf_t = host_tensor(&[n as i64, (hidden / 128) as i64], &[(hidden / 128) as i64, 1], dtype::I32, xsfb.as_ptr() as *mut c_void);
    let mut idx_t = host_tensor(&[n as i64, topk as i64], &[topk as i64, 1], DTYPE_I64, idxb.as_ptr() as *mut c_void);
    let mut w_t = host_tensor(&[n as i64, topk as i64], &[topk as i64, 1], dtype::F32, wb.as_ptr() as *mut c_void);
    let l1_shape = [experts as i64, (2 * inter) as i64, (hidden / 2) as i64];
    let l2_shape = [experts as i64, hidden as i64, (inter / 2) as i64];
    let mut l1_t = host_tensor(&l1_shape, &contiguous(&l1_shape), dtype::FP4, l1b.as_ptr() as *mut c_void);
    let mut l2_t = host_tensor(&l2_shape, &contiguous(&l2_shape), dtype::FP4, l2b.as_ptr() as *mut c_void);
    let mut shl1_t = host_tensor(&[(2 * shared * inter) as i64, hidden as i64], &[hidden as i64, 1], dtype::FP8_E4M3, shl1b.as_ptr() as *mut c_void);
    let mut shl2_t = host_tensor(&[hidden as i64, (shared * inter) as i64], &[(shared * inter) as i64, 1], dtype::FP8_E4M3, shl2b.as_ptr() as *mut c_void);
    let p1 = align_up(2 * inter, 4) as i64;
    let p2 = align_up(hidden, 4) as i64;
    let mut sf1_t = host_tensor(&[experts as i64, (2 * inter) as i64, (hidden / 128) as i64], &[p1 * (hidden / 128) as i64, 1, p1], dtype::I32, sf1b.as_ptr() as *mut c_void);
    let mut sf2_t = host_tensor(&[experts as i64, hidden as i64, (inter / 128) as i64], &[p2 * (inter / 128) as i64, 1, p2], dtype::I32, sf2b.as_ptr() as *mut c_void);
    let mut shsf1_t = host_tensor(&[(2 * shared * inter) as i64, (hidden / 128) as i64], &[1, align_up(2 * shared * inter, 4) as i64], dtype::I32, shsf1b.as_ptr() as *mut c_void);
    let mut shsf2_t = host_tensor(&[hidden as i64, (shared * inter / 128) as i64], &[1, align_up(hidden, 4) as i64], dtype::I32, shsf2b.as_ptr() as *mut c_void);
    let mut y_t = host_tensor(&[n as i64, hidden as i64], &[hidden as i64, 1], dtype::BF16, yb.as_ptr() as *mut c_void);
    let weight_sf = MoeWeightSf {
        l1_weights_sf: &sf1_t,
        l2_weights_sf: &sf2_t,
        shared_l1_weights_sf: if shared > 0 { &shsf1_t } else { std::ptr::null() },
        shared_l2_weights_sf: if shared > 0 { &shsf2_t } else { std::ptr::null() },
        block_m,
    };
    let ptrs = [handle.base as i64];
    let args = MegaMoeArgs {
        x: &x_t,
        x_sf: &xsf_t,
        topk_idx: &idx_t,
        topk_weights: &w_t,
        l1_weights: &l1_t,
        l2_weights: &l2_t,
        shared_l1_weights: if shared > 0 { &shl1_t } else { std::ptr::null() },
        shared_l2_weights: if shared > 0 { &shl2_t } else { std::ptr::null() },
        y: &mut y_t,
        sym_buffer: handle,
        sym_buffer_ptrs: ptrs.as_ptr(),
        num_sym_ranks: 1,
        rank_idx: 0,
        num_experts: experts as i32,
        num_topk: topk as i32,
        activation_clamp: 10.0,
        fast_math: 0,
    };
    // SAFETY: every descriptor in `args` points at a live local byte range, and the
    // oracle is host code that writes only `y`.
    let code = unsafe { d41f_mega_moe_fp8_ref(&args, &weight_sf, ds41f_shim::stream::entry_or_refuse("d41f_mega_moe_fp8_ref")) };
    if code != status::OK {
        return Err(format!("d41f_mega_moe_fp8_ref: {code}: {}", last_error()));
    }
    Ok(std::mem::take(&mut yb))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The switch is off unless it is asked for, and its off state is what the delivery
    /// path runs.
    #[test]
    fn the_oracle_switch_defaults_off() {
        assert!(!crate::layer0::diag_mode(None));
        assert!(!crate::layer0::diag_mode(Some("0")));
        assert!(crate::layer0::diag_mode(Some("1")));
        assert!(!enabled(), "LAYER0_MOE_ORACLE must not be set in the test environment");
    }


    /// Which of two shape-, stride- and size-identical conventions the staging used.
    ///
    /// Both variants are things a loader can plausibly do, and neither is visible to
    /// any extent, stride or byte-count check. The default the arm must use is
    /// [`GateUpOrder::VendorInterleave`]; the other exists so this test can go red.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum GateUpOrder {
        /// `_interleave_weights(gran = 8)`: `[g0..7, u0..7, g8..15, u8..15, ...]`.
        VendorInterleave,
        /// The checkpoint's `[w1 | w3]` stacking: `[g0..I-1, u0..I-1]`.
        Concatenated,
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum SharedSlotOrder {
        /// `_transpose_sf_for_utccp`: row `m` at slot `p(m)`.
        Utccp,
        /// The compact `[w][mn]` table: row `m` at slot `m`.
        Compact,
    }

    /// Rows of the L1 table in the chosen order.
    fn l1_rows(order: GateUpOrder, inter: usize, row_bytes: usize, gate: &[u8], up: &[u8]) -> Vec<u8> {
        let mut joined = gate.to_vec();
        joined.extend_from_slice(up);
        match order {
            GateUpOrder::Concatenated => joined,
            GateUpOrder::VendorInterleave => {
                let _ = row_bytes;
                ds41f_weights::moe_layout::interleave_gate_up_bytes(2 * inter, row_bytes, &joined)
                    .expect("the L1 interleave accepts every V4.1 slab")
            }
        }
    }

    /// The shared table's bytes in the chosen order, still `[mn][words]` rows.
    fn shared_rows(
        order: GateUpOrder,
        slot: SharedSlotOrder,
        table: &ds41f_weights::moe_layout::SharedBlockSf,
    ) -> Vec<u8> {
        let table = match order {
            GateUpOrder::Concatenated => table.clone(),
            GateUpOrder::VendorInterleave => table
                .interleave_gate_up()
                .expect("the shared L1 table interleaves like the routed one"),
        };
        let words = table.words_per_row();
        let mut out = vec![0u32; table.rows.len()];
        for row in 0..table.mn {
            let at = match slot {
                SharedSlotOrder::Compact => row,
                SharedSlotOrder::Utccp => ds41f_weights::moe_layout::utccp_index(row),
            };
            for word in 0..words {
                out[word * table.mn + at] = table.rows[row * words + word];
            }
        }
        u32_bytes(&out)
    }

    /// Packs a synthetic checkpoint with the arm's packing and compares the entry's
    /// host oracle against a from-first-principles dequantisation of the *checkpoint*
    /// data, returning `worst |diff| / largest |y|`.
    ///
    /// The truth below never mentions a packed row index: `gate_i` comes from `w1`
    /// row `i` and `up_i` from `w3` row `i`, which is the checkpoint's own layout
    /// and the definition of the expert. So a packing that agrees with the oracle
    /// *and* with the checkpoint has to be the right packing, and the two convention
    /// arguments pick which one is under test.
    fn staged_gap_against_the_row_major_truth(
        gate_up: GateUpOrder,
        shared_slot: SharedSlotOrder,
    ) -> Result<f64, String> {
        // ---- geometry -------------------------------------------------------
        let (n, hidden, inter, experts, topk) = (2usize, 256usize, 128usize, 2usize, 1usize);
        let shared = 1usize;
        let shared_inter = inter * shared;

        // ---- the "checkpoint", row-major, in its own layout ------------------
        // Signed e2m1 magnitudes 0.5..1.5 in both nibbles, varying per row and k, so
        // a row permutation and a nibble swap both move the answer.
        const NIBBLES: [u8; 6] = [1, 2, 3, 9, 10, 11];
        let packed_byte = |seed: usize, row: usize, byte_col: usize| -> u8 {
            let low = NIBBLES[(seed + row * 5 + byte_col * 2) % 6];
            let high = NIBBLES[(seed + row * 5 + byte_col * 2 + 3) % 6];
            low | (high << 4)
        };
        let w_row = |rows: usize, k: usize, seed: usize| -> Vec<u8> {
            (0..rows)
                .flat_map(|row| (0..k / 2).map(move |col| (row, col)).map(|(row, col): (usize, usize)| (row, col)))
                .map(|(row, col)| packed_byte(seed, row, col))
                .collect()
        };
        // Shared weights and activations: signed e4m3, |v| in 0.5..1.
        const FP8: [u8; 6] = [0x38, 0xB8, 0x30, 0xB0, 0x34, 0xB4];
        let fp8_bytes = |len: usize, seed: usize| -> Vec<u8> {
            (0..len).map(|i| FP8[(seed + i * 5 + i / 7) % 6]).collect()
        };
        // One exponent per (row, 32-value group), distinct per row so the row moves
        // are load-bearing. 2^-2..2^1 after the 127 bias.
        let row_scales = |rows: usize, k: usize, seed: usize| -> Vec<u8> {
            (0..rows)
                .flat_map(|row| (0..k / 32).map(move |g| (row, g)))
                .map(|(row, g)| (125 + (seed + row * 3 + g * 2) % 4) as u8)
                .collect()
        };
        // The shared expert's checkpoint scales are per 32x32 block, and the block
        // exponent differs between blocks so a 32-row move is visible.
        let block_scales = |rows: usize, k: usize, seed: usize| -> Vec<u8> {
            (0..rows / 32)
                .flat_map(|block| (0..k / 32).map(move |g| (block, g)))
                .map(|(block, g)| (123 + (seed + block * 3 + g) % 5) as u8)
                .collect()
        };
        let w1: Vec<Vec<u8>> = (0..experts).map(|e| w_row(inter, hidden, 1 + e * 7)).collect();
        let w3: Vec<Vec<u8>> = (0..experts).map(|e| w_row(inter, hidden, 3 + e * 5)).collect();
        let w2: Vec<Vec<u8>> = (0..experts).map(|e| w_row(hidden, inter, 5 + e * 3)).collect();
        let s1: Vec<Vec<u8>> = (0..experts).map(|e| row_scales(inter, hidden, 1 + e)).collect();
        let s3: Vec<Vec<u8>> = (0..experts).map(|e| row_scales(inter, hidden, 2 + e)).collect();
        let s2: Vec<Vec<u8>> = (0..experts).map(|e| row_scales(hidden, inter, 3 + e)).collect();
        let sw1 = fp8_bytes(inter * hidden, 11);
        let sw3 = fp8_bytes(inter * hidden, 13);
        let sw2 = fp8_bytes(hidden * shared_inter, 17);
        let sh1_blocks = block_scales(2 * shared_inter, hidden, 1);
        let sh2_blocks = block_scales(hidden, shared_inter, 2);
        let x_codes = fp8_bytes(n * hidden, 3);
        let x_sf_bytes: Vec<u8> = (0..n * hidden / 32).map(|g| (124 + (g * 3) % 3) as u8).collect();

        // ---- the same packing the s18 arm does ------------------------------
        let mut l1_bytes = Vec::new();
        let mut l1_loader = Vec::new();
        for e in 0..experts {
            l1_bytes.extend_from_slice(&l1_rows(gate_up, inter, hidden / 2, &w1[e], &w3[e]));
            let scales = l1_rows(gate_up, inter, hidden / 32, &s1[e], &s3[e]);
            let packed = ds41f_weights::layout::MnMajorPackedSf::from_row_major(
                2 * inter,
                hidden / 32,
                &scales,
            )
            .expect("l1 sf packing");
            l1_loader.extend_from_slice(&packed.words);
        }
        let mut l2_bytes = Vec::new();
        let mut l2_loader = Vec::new();
        for e in 0..experts {
            l2_bytes.extend_from_slice(&w2[e]);
            let packed = ds41f_weights::layout::MnMajorPackedSf::from_row_major(
                hidden,
                inter / 32,
                &s2[e],
            )
            .expect("l2 sf packing");
            l2_loader.extend_from_slice(&packed.words);
        }
        let l1_sf = ds41f_weights::moe_layout::MegaMoeWeightSf::new(experts, 2 * inter, hidden, &l1_loader)?;
        let l2_sf = ds41f_weights::moe_layout::MegaMoeWeightSf::new(experts, hidden, inter, &l2_loader)?;
        let sh_l1 = l1_rows(gate_up, inter, hidden, &sw1, &sw3);
        let sh_l1_table = ds41f_weights::moe_layout::SharedBlockSf::expand_rows(2 * shared_inter, hidden, &sh1_blocks)?;
        let sh_l2_table = ds41f_weights::moe_layout::SharedBlockSf::expand_rows(hidden, shared_inter, &sh2_blocks)?;
        let sh_l1_sf_bytes = shared_rows(gate_up, shared_slot, &sh_l1_table);
        let sh_l2_sf_bytes = shared_rows(GateUpOrder::Concatenated, shared_slot, &sh_l2_table);
        let x_sf = crate::layer0::ue8m0_words_bytes(&x_sf_bytes)?;
        // Token `t` routes to expert `t` (top-k of one), weight 1.0.
        let mut idx = Vec::new();
        let mut weights = Vec::new();
        for token in 0..n {
            idx.extend_from_slice(&(token as i64).to_le_bytes());
            weights.extend_from_slice(&1.0f32.to_le_bytes());
        }
        let block_m = {
            let args = crate::layer0::MoeBlockMArgs {
                num_ranks: 1,
                num_experts: experts as i32,
                num_max_tokens_per_rank: n as i32,
                num_topk: topk as i32,
                num_tokens: n as i32,
                with_sf: 1,
            };
            let mut out = 0i32;
            // SAFETY: local inputs and outputs, no pointers inside.
            let code = unsafe { d41f_moe_block_m(&args, &mut out, std::ptr::null_mut()) };
            assert_eq!(code, 0, "d41f_moe_block_m: {}", crate::layer0::last_error());
            out
        };

        // ---- the entry's own host oracle on those bytes ---------------------
        let mut geo = Geo {
            hidden: 5120, heads: 64, head_dim: 512, rope_dim: 64, q_lora: 1280, o_lora: 1024,
            o_groups: 8, moe_inter: 2048, n_routed: 384, topk: 6, shared_experts: 1, m: 4,
            vocab: 129280, window: 128, routed_scale: 2.5, eps: 1e-20,
            layers: 1, nextn: 0,
            compress_ratios: vec![0],
            rope: crate::layer0::RopeConfig {
                theta: 10000.0, compress_theta: 160_000.0,
                factor: 16.0, beta_fast: 32.0, beta_slow: 1.0,
                orig_max: 65536.0, scaled: true,
            },
        };
        geo.hidden = hidden;
        geo.moe_inter = inter;
        geo.n_routed = experts;
        geo.topk = topk;
        geo.shared_experts = shared;
        // The oracle never dereferences the handle; only the argument gate looks at it.
        let dummy = SymBuffer {
            base: 0x1000 as *mut c_void,
            num_bytes: 0,
            config: geo.sym_buffer_config(n),
            is_allocated: 1,
        };
        let oracle = run_with_handle(
            &geo, n, &x_codes, &x_sf, &idx, &weights, &l1_bytes, &l2_bytes, &sh_l1, &sw2,
            &l1_sf, &l2_sf, &sh_l1_sf_bytes, &sh_l2_sf_bytes, block_m, &dummy,
        )?;
        assert_eq!(oracle.len(), n * hidden * 2);

        // ---- the truth, dequantised from the row-major checkpoint -----------
        let scale = |b: u8| 2f64.powi(i32::from(b) - 127);
        let fp4 = |bytes: &[u8], k: usize, row: usize, col: usize| -> f64 {
            let byte = bytes[row * (k / 2) + col / 2];
            let nibble = if col % 2 == 0 { byte & 0x0f } else { byte >> 4 };
            f64::from(crate::ref_layer0::fp4_e2m1_to_f32(nibble))
        };
        let sf1 = |bytes: &[u8], k: usize, row: usize, col: usize| -> f64 {
            scale(bytes[row * (k / 32) + col / 32])
        };
        let fp8 = |bytes: &[u8], row: usize, col: usize, cols: usize| -> f64 {
            f64::from(crate::ref_layer0::fp8_e4m3_to_f32(bytes[row * cols + col]))
        };
        let block_sf = |bytes: &[u8], k: usize, row: usize, col: usize| -> f64 {
            scale(bytes[(row / 32) * (k / 32) + col / 32])
        };
        let mut got = vec![0f64; n * hidden];
        for (index, pair) in oracle.chunks_exact(2).enumerate() {
            got[index] = f64::from(crate::tapio::bf16_to_f32(u16::from_le_bytes([pair[0], pair[1]])));
        }
        let x: Vec<Vec<f64>> = (0..n)
            .map(|t| {
                (0..hidden)
                    .map(|k| {
                        f64::from(crate::ref_layer0::fp8_e4m3_to_f32(x_codes[t * hidden + k]))
                            * scale(x_sf_bytes[t * hidden / 32 + k / 32])
                    })
                    .collect()
            })
            .collect();
        let mut want = vec![0f64; n * hidden];
        for t in 0..n {
            let e = t; // token `t` routes to expert `t`
            let mut act = vec![0f64; inter];
            for i in 0..inter {
                let mut gate = 0f64;
                let mut up = 0f64;
                for k in 0..hidden {
                    gate += fp4(&w1[e], hidden, i, k) * sf1(&s1[e], hidden, i, k) * x[t][k];
                    up += fp4(&w3[e], hidden, i, k) * sf1(&s3[e], hidden, i, k) * x[t][k];
                }
                let gate = gate.min(10.0);
                let up = up.min(10.0);
                act[i] = gate / (1.0 + (-gate).exp()) * up;
            }
            for h in 0..hidden {
                let mut value = 0f64;
                for i in 0..inter {
                    value += fp4(&w2[e], inter, h, i) * sf1(&s2[e], inter, h, i) * act[i];
                }
                want[t * hidden + h] += value;
            }
            let mut sact = vec![0f64; shared_inter];
            for i in 0..shared_inter {
                let mut gate = 0f64;
                let mut up = 0f64;
                for k in 0..hidden {
                    gate += fp8(&sw1, i, k, hidden) * block_sf(&sh1_blocks, hidden, i, k) * x[t][k];
                    up += fp8(&sw3, i, k, hidden) * block_sf(&sh1_blocks, hidden, inter + i, k) * x[t][k];
                }
                let gate = gate.min(10.0);
                let up = up.min(10.0);
                sact[i] = gate / (1.0 + (-gate).exp()) * up;
            }
            for h in 0..hidden {
                let mut value = 0f64;
                for i in 0..shared_inter {
                    value += fp8(&sw2, h, i, shared_inter)
                        * block_sf(&sh2_blocks, shared_inter, h, i)
                        * sact[i];
                }
                want[t * hidden + h] += value;
            }
        }
        let largest = want.iter().fold(0f64, |m, v| m.max(v.abs()));
        if largest <= 1e-9 {
            return Err(format!("the fixture is degenerate: largest |y| = {largest:e}"));
        }
        let mut worst = 0f64;
        for (g, w) in got.iter().zip(&want) {
            worst = worst.max((g - w).abs());
        }
        let gap = worst / largest;
        if std::env::var_os("MOE_LAYOUT_GAP").is_some() {
            eprintln!("MOE_LAYOUT_GAP gate_up={gate_up:?} shared_slot={shared_slot:?} gap={gap:e}");
        }
        Ok(gap)
    }

    /// The driver's staged layout, checked against the entry's own oracle.
    ///
    /// This is the experiment the device run cannot do: the oracle is host code, so a
    /// synthetic checkpoint can be pushed through *the same packing the arm uses* and
    /// the result compared against a from-first-principles dequantisation of the
    /// original row-major data. The two conventions under test are the ones no extent,
    /// stride or byte-count check can see:
    ///
    ///   * the L1 gate/up row order (`_interleave_weights`, gran 8) - the kernel's
    ///     SwiGLU epilogue pairs data paths `n` and `n + 8`;
    ///   * the shared scale-factor UTCCP slot move (`_transpose_sf_for_utccp`).
    ///
    /// Every value in the fixture is chosen so those moves are load-bearing: `w1` and
    /// `w3` differ row by row (a concatenated table then pairs a gate with a gate),
    /// every scale row has its own exponent, the shared block exponents differ between
    /// blocks, and both FP4 nibbles of a byte are non-zero and different.
    #[test]
    fn the_staged_weight_and_activation_layouts_agree_with_the_entrys_oracle() {
        let gap = staged_gap_against_the_row_major_truth(
            GateUpOrder::VendorInterleave,
            SharedSlotOrder::Utccp,
        )
        .expect("the oracle runs on the staged bytes");
        assert!(
            gap <= 1e-2,
            "the staged layout does not reproduce the row-major truth: worst |diff| / largest |y| \
             = {gap:e} (a gate/up row order or UTCCP slot error moves this by orders of magnitude)"
        );
    }

    /// The negative control: the same fixture with the *concatenated* L1 row order is
    /// rejected by the very same comparison.
    ///
    /// Without this the positive test could pass on a vacuous fixture - it did for
    /// three rounds, because it used `w1 == w3` and no shared expert, which is exactly
    /// the pair of blind spots that let the device disagreement live.
    #[test]
    fn the_concatenated_gate_up_order_is_rejected() {
        let gap = staged_gap_against_the_row_major_truth(
            GateUpOrder::Concatenated,
            SharedSlotOrder::Utccp,
        )
        .expect("the oracle runs on the concatenated bytes too");
        assert!(
            gap > 1e-2,
            "the concatenated [w1 | w3] order agrees with the row-major truth to {gap:e}, so this \
             fixture cannot tell the two conventions apart and the positive test is vacuous"
        );
    }

    /// The negative control for the shared scale factors: a compact `[w][mn]` table has
    /// the same extents, the same pitch and the same multiset of words as the UTCCP
    /// one, and must still be rejected.
    #[test]
    fn the_compact_shared_slot_order_is_rejected() {
        let gap = staged_gap_against_the_row_major_truth(
            GateUpOrder::VendorInterleave,
            SharedSlotOrder::Compact,
        )
        .expect("the oracle runs on the compact shared table too");
        assert!(
            gap > 1e-2,
            "a compact shared scale-factor table agrees with the row-major truth to {gap:e}; the \
             block exponents in this fixture are not distinct enough to make the slot move visible"
        );
    }

    /// A rank-2/3 extent gets row-major strides, and the tensor carries them.
    #[test]
    fn host_tensors_carry_the_extents_they_are_given() {
        let mut bytes = vec![0u8; 2 * 3 * 4];
        let shape = [2i64, 3, 4];
        let strides = contiguous(&shape);
        assert_eq!(strides, vec![12, 4, 1]);
        let t = host_tensor(&shape, &strides, dtype::F32, bytes.as_mut_ptr() as *mut c_void);
        assert_eq!(t.ndim, 3);
        assert_eq!(&t.shape[..3], &[2, 3, 4]);
        assert_eq!(&t.stride[..3], &[12, 4, 1]);
    }
}
