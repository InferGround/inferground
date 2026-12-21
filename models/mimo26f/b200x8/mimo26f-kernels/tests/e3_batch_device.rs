//! The device kernels on the `seq_len > 1` (prefill) paths, judged against
//! their host twins on the same inputs at the tolerance row each primitive's contract
//! declares.
//!
//! # What runs where
//!
//! Sandbox (`IG_NO_CUDA=1`, declarations-only):
//!   * the host twins themselves on `rows > 1` against independent references, so the
//!     node comparison has a reference that was checked without a device;
//!   * the discriminating negatives the mutations name: a wrong row stride on the norm
//!     model, a wrong score stride on the top-k model, a future-leaking mask, a
//!     `T_max`-shaped mask over a short sequence, a shared index row on the attention
//!     reference, a wrong `rows_per_expert` on the grouped GEMM (all red without a GPU);
//!   * the declarations-only surface: every device entry named in this file returns a
//!     named `Unsupported`, which is what makes a "green" device line impossible on a
//!     stub build.
//!
//! Node (`IG_MIMO26F_REQUIRE_DEVICE=1` turns the loud SKIP into a hard failure):
//!   * RMSNorm with `rows > 1`, the element-wise entries, the causal mask, the top-k
//!     parameter path with `T > topk`, the indexer scores, sparse MLA with `S > 1`, the
//!     grouped GEMM with multi-row groups, and the indexer-K row encode/decode/gather at
//!     several rows, each against its host twin on the same bytes.
//!
//! Bands come from the GLM-5.3 numeric contract document (the D1/D5/D8/D10 rows) and the
//! primitive host-twin rows: EXACT where the contract says so (add / narrow / fill / concat /
//! mask / top-k set / indexer-K rows), D1 3e-2 for RMSNorm, D5 5e-4 for the indexer
//! scores, D8 3e-2 for sparse MLA, D10 3e-2 for the FP8 grouped GEMM.

#![allow(clippy::needless_range_loop)]

use std::cmp::Ordering;

use mimo26f_kernels::decode::StepParams;
use mimo26f_kernels::dequant::{dequant_block_f32_host, f32_to_e4m3_rne};
use mimo26f_kernels::elementwise;
use mimo26f_kernels::fp8_layout::scale_shape;
use mimo26f_kernels::grouped_gemm::{grouped_gemm_device, grouped_gemm_host, GroupedGemmKind, GroupedWeight};
use mimo26f_kernels::host::{DeviceBuf, Event, Stream};
use mimo26f_kernels::indexer::{
    causal_mask, indexer_scores_only_device, indexer_scores_only_host, topk_indices,
    topk_indices_host, topk_indices_params,
};
use mimo26f_kernels::indexer_k::{
    decode_row, decode_row_bf16, decode_row_device, encode_row, encode_row_bf16,
    encode_row_device, gather_rows_device, gather_rows_host, IndexerKRow,
};
use mimo26f_kernels::kv_dev::KvGeometry;
use mimo26f_kernels::norm::{rms_norm_device, rms_norm_host};
use mimo26f_kernels::sparse::{sparse_mla_attention, sparse_mla_attention_host};
use mimo26f_kernels::{Fp8Error, Fp8Result};

/// Contract bands (numeric contract D1/D5/D8/D10 and the primitive host-twin rows).
const NORM_D1_BAND: f32 = 3.0e-2;
const INDEX_D5_BAND: f32 = 5.0e-4;
const ATTENTION_D8_BAND: f32 = 3.0e-2;
const GEMM_D10_BAND: f32 = 3.0e-2;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Pinned (mapped) buffer: usable in a declarations-only build and device-visible on
/// hardware, so one fixture spans both sides of the stub/device boundary (the host-twin pattern).
fn dev_buf(bytes: usize) -> DeviceBuf {
    DeviceBuf::alloc_pinned(bytes).expect("pinned allocation")
}

/// `true` when a real device is present; otherwise skip loudly, or fail hard when the lane
/// demands device numerics (`IG_MIMO26F_REQUIRE_DEVICE=1`).
fn device_or_skip(name: &str) -> bool {
    if !mimo26f_kernels::is_stub_build() {
        return true;
    }
    if std::env::var("IG_MIMO26F_REQUIRE_DEVICE").as_deref() == Ok("1") {
        panic!(
            "mimo26f-e3-11-{name}: device numerics are required (IG_MIMO26F_REQUIRE_DEVICE=1) but \
             this is a declarations-only build"
        );
    }
    eprintln!(
        "mimo26f-e3-11-{name} SKIP: declarations-only build; the device numerics need a node GPU run"
    );
    false
}

/// Order the explicit stream's work before a blocking host read.
fn sync_stream(stream: &Stream) {
    let ev = Event::new_disable_timing().expect("event");
    ev.record(stream).expect("record");
    ev.sync().expect("event sync");
}

fn signal(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let u = ((s >> 8) & 0xFFFF) as f32 / 32768.0 - 1.0;
            u * (1.0 + (s & 7) as f32)
        })
        .collect()
}

fn max_rel(a: &[f32], b: &[f32]) -> f32 {
    let mut m = 0.0f32;
    for (x, y) in a.iter().zip(b) {
        m = m.max((x - y).abs() / y.abs().max(1.0e-6));
    }
    m
}

fn to_bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn as_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn as_bytes_f64(v: &[f64]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn sorted(mut v: Vec<u32>) -> Vec<u32> {
    v.sort_unstable();
    v
}

/// Read `n` little-endian u32 values back from a device buffer.
fn read_u32(buf: &DeviceBuf, n: usize) -> Vec<u32> {
    let mut raw = vec![0u8; n * 4];
    buf.read(0, &mut raw).unwrap();
    raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

// ---------------------------------------------------------------------------
// Rust models of the device arithmetic (the sandbox red vehicles)
// ---------------------------------------------------------------------------

/// `cuda/mimo26f_norm.cu` with an explicit row **stride** so a perturbed row length is a
/// one-argument change: 256-lane f32 tree reduction, then `x / sqrt(mean + eps) * w`.
/// `stride == width` is the real kernel.
fn rms_norm_device_model(x: &[f32], w: &[f32], rows: u32, width: u32, eps: f32, stride: u32) -> Vec<f32> {
    const THREADS: usize = 256;
    let (r, c, st) = (rows as usize, width as usize, stride as usize);
    let mut out = vec![0.0f32; r * c];
    for row in 0..r {
        let mut red = [0.0f32; THREADS];
        for i in 0..c {
            let v = x[row * st + i];
            red[i % THREADS] += v * v;
        }
        let mut off = THREADS / 2;
        while off > 0 {
            for t in 0..off {
                red[t] += red[t + off];
            }
            off >>= 1;
        }
        let mean = red[0] / width as f32;
        let denom = (mean + eps).sqrt();
        for i in 0..c {
            out[row * c + i] = (x[row * st + i] / denom) * w[i];
        }
    }
    out
}

/// `mimo26f_add_in_place_kernel` over only `n - 1` elements: the "wrong length" mutation.
fn add_in_place_short_model(dst: &mut [f32], src: &[f32], n: usize) {
    for i in 0..n.saturating_sub(1) {
        dst[i] += src[i];
    }
}

/// The bf16 payload written at one byte per element instead of the two-byte slot (the
/// "wrong stride" family).
fn narrow_bf16_stride_one_bad(x: &[f32]) -> Vec<u8> {
    let mut row = vec![0u8; x.len() * 2];
    for (i, v) in x.iter().enumerate() {
        row[i] = mimo26f_kernels::dequant::f32_to_bf16_rne(*v).to_le_bytes()[0];
    }
    row
}

/// `causal_mask` with the future-key leak (`<= qpos + 1`) that negative N-E3-1 names.
fn causal_mask_future_leak(seq_len: u32, key_len: u32, query_offset: u32) -> Vec<u8> {
    let mut mask = vec![0u8; seq_len as usize * key_len as usize];
    for q in 0..seq_len as usize {
        let qpos = q as u64 + query_offset as u64;
        for k in 0..key_len as usize {
            mask[q * key_len as usize + k] = if (k as u64) <= qpos + 1 { 1 } else { 0 };
        }
    }
    mask
}

/// `topk_indices_host`'s algorithm with an explicit row **stride**, so `stride != key_len`
/// is the wrong-stride mutation the device kernel would show if `stride` and the score row
/// length disagreed.
fn topk_with_stride(scores: &[f32], mask: &[u8], seq_len: u32, stride: u32, topk: u32) -> Vec<u32> {
    let s = seq_len as usize;
    let t = stride as usize;
    let k = (topk as usize).min(t);
    let mut out = Vec::with_capacity(s * k);
    for row in 0..s {
        let key_score = |c: usize| -> f32 {
            if mask[row * t + c] != 0 {
                scores[row * t + c]
            } else {
                f32::NEG_INFINITY
            }
        };
        let mut order: Vec<usize> = (0..t).collect();
        order.sort_by(|&a, &b| match key_score(b).partial_cmp(&key_score(a)) {
            Some(Ordering::Equal) | None => a.cmp(&b),
            Some(ord) => ord,
        });
        let mut picked: Vec<u32> = order[..k].iter().map(|&c| c as u32).collect();
        picked.sort_unstable();
        out.extend_from_slice(&picked);
    }
    out
}

/// Independent f64 reference for the sparse MLA attention, written from the formula so
/// the host twin is not compared against itself. `shared_row` reproduces the ragged-batch
/// defect where every query row uses row 0's index set.
#[allow(clippy::too_many_arguments)]
fn sparse_reference(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    allowed: &[u32],
    valid: &[u32],
    seq_len: u32,
    key_len: u32,
    topk: u32,
    n_heads: u32,
    head_dim: u32,
    v_dim: u32,
    shared_row: bool,
) -> Vec<f32> {
    let (s, h, d, dv) = (seq_len as usize, n_heads as usize, head_dim as usize, v_dim as usize);
    let kk = (topk as usize).min(key_len as usize);
    let scale = 1.0f64 / (d as f64).sqrt();
    let mut out = vec![0.0f32; s * h * dv];
    for row in 0..s {
        let src = if shared_row { 0 } else { row };
        let count = valid[src] as usize;
        let idx = &allowed[src * kk..src * kk + count];
        for head in 0..h {
            let mut sc = vec![0.0f64; count];
            let mut mx = f64::NEG_INFINITY;
            for (j, &key) in idx.iter().enumerate() {
                let mut dot = 0.0f64;
                for i in 0..d {
                    dot += q[(row * h + head) * d + i] as f64 * k[(key as usize * h + head) * d + i] as f64;
                }
                sc[j] = dot * scale;
                mx = mx.max(sc[j]);
            }
            let mut sum = 0.0f64;
            for x in sc.iter_mut() {
                *x = (*x - mx).exp();
                sum += *x;
            }
            for (j, &key) in idx.iter().enumerate() {
                let p = sc[j] / sum;
                for i in 0..dv {
                    out[(row * h + head) * dv + i] +=
                        (p * v[(key as usize * h + head) * dv + i] as f64) as f32;
                }
            }
        }
    }
    out
}

/// Build an FP8 weight `[out, in]` with F32 block scales (the grouped-GEMM fixture form).
fn make_weight(out_dim: u32, in_dim: u32, seed: f32) -> (Vec<u8>, Vec<f32>) {
    let n = (out_dim * in_dim) as usize;
    let bytes: Vec<u8> = (0..n)
        .map(|i| f32_to_e4m3_rne(((i % 37) as f32 * 0.11 - 2.0) * seed))
        .collect();
    let (rows, cols) = scale_shape(out_dim, in_dim);
    let scales: Vec<f32> = (0..(rows * cols) as usize)
        .map(|i| 0.25 * (1.0 + (i % 5) as f32) * seed)
        .collect();
    (bytes, scales)
}

// ===========================================================================
// Sandbox: host twins on rows > 1 and the discriminating negatives
// ===========================================================================

/// G-E3-11 host half: RMSNorm with `rows > 1` against the f32 kernel model, plus the
/// perturbed-row-length negative (a wrong row stride must exceed D1).
#[test]
fn e3_batch_host_rms_norm_rows_gt_one_matches_the_f32_model() {
    let rows = 4u32;
    for width in [512u32, 2048] {
        let eps = if width == 2048 { 1.0e-6 } else { 1.0e-5 };
        // Rows with very different magnitudes: a wrong stride then mixes two scales and
        // the difference cannot hide inside the band.
        let mut x = Vec::with_capacity((rows * width) as usize);
        for r in 0..rows {
            let row: Vec<f32> = signal(width as usize, 0x51A7 + r)
                .into_iter()
                .map(|v| v * 3.0e-3 * 2.0f32.powi(r as i32))
                .collect();
            x.extend_from_slice(&row);
        }
        let w: Vec<f32> = signal(width as usize, 0xBEEF)
            .into_iter()
            .map(|v| 0.5 + 0.1 * v)
            .collect();
        let mut host = vec![0.0f32; (rows * width) as usize];
        rms_norm_host(&x, &w, rows, width, eps, &mut host).unwrap();
        let model = rms_norm_device_model(&x, &w, rows, width, eps, width);
        let rel = max_rel(&model, &host);
        assert!(
            rel <= 1.0e-4,
            "rms norm rows={rows} width={width}: the f32 kernel model must stay inside the \
             tight band 1e-4; rel={rel}"
        );
        let wrong = rms_norm_device_model(&x, &w, rows, width, eps, width - 1);
        let rel_wrong = max_rel(&wrong, &host);
        assert!(
            rel_wrong > NORM_D1_BAND,
            "rms norm rows={rows} width={width}: the perturbed row length (stride=width-1) must \
             exceed D1 {NORM_D1_BAND}; rel={rel_wrong}"
        );
        eprintln!(
            "mimo26f-e3-11-host-norm OK rows={rows} width={width} eps={eps} max_rel={rel} \
             wrong_stride_rel={rel_wrong} band={NORM_D1_BAND}"
        );
    }
}

/// G-E3-11 host half: the element-wise entries at multi-row lengths are EXACT, and the
/// wrong-length / wrong-stride negatives differ.
#[test]
fn e3_batch_host_elementwise_entries_are_bit_exact() {
    let n = 4usize * 64;
    let src = signal(n, 0x1234);
    let dst0 = signal(n, 0x9876);

    // add_in_place
    let mut host = dst0.clone();
    elementwise::add_in_place_host(&mut host, &src).unwrap();
    let mut model = dst0.clone();
    for (d, s) in model.iter_mut().zip(&src) {
        *d += *s;
    }
    assert_eq!(to_bits(&host), to_bits(&model), "add_in_place must be bit-exact");

    // The wrong length leaves the last element untouched.
    let mut short = dst0.clone();
    add_in_place_short_model(&mut short, &src, n);
    assert_ne!(
        short[n - 1].to_bits(),
        host[n - 1].to_bits(),
        "the short add must differ at the last element"
    );

    // accumulate_scaled + narrow (two slots)
    let weights = [0.37f64, -1.9f64];
    let mut acc = vec![0.0f64; n];
    for w in weights {
        elementwise::accumulate_scaled_host(&mut acc, &src, w).unwrap();
    }
    let mut narrowed = vec![0.0f32; n];
    elementwise::narrow_host(&acc, &mut narrowed).unwrap();
    let mut model_acc = vec![0.0f64; n];
    for w in weights {
        for (a, s) in model_acc.iter_mut().zip(&src) {
            *a += w * (*s as f64);
        }
    }
    let mut model_narrow = vec![0.0f32; n];
    elementwise::narrow_host(&model_acc, &mut model_narrow).unwrap();
    assert_eq!(to_bits(&narrowed), to_bits(&model_narrow), "accumulate+narrow must be bit-exact");

    // narrow_f32_bf16
    let mut host_bf16 = vec![0u16; n];
    elementwise::narrow_f32_bf16_host(&src, &mut host_bf16).unwrap();
    let model_bf16: Vec<u16> = src
        .iter()
        .map(|v| mimo26f_kernels::dequant::f32_to_bf16_rne(*v))
        .collect();
    assert_eq!(host_bf16, model_bf16, "bf16 narrowing must be bit-exact");
    let bad = narrow_bf16_stride_one_bad(&src);
    let first_diff = (0..bad.len()).find(|&i| bad[i] != src[i].to_le_bytes()[0] && i >= 2);
    assert!(first_diff.is_some(), "the stride-1 bf16 payload must differ somewhere");

    // fill_f32
    let mut filled = vec![0.0f32; n];
    elementwise::fill_f32_host(&mut filled, -3.5);
    assert!(filled.iter().all(|v| *v == -3.5), "fill must write the constant");

    // concat_k_nope_rot at rows > 1
    let (rows, heads, nope, rope, vdim) = (3u32, 2u32, 5u32, 2u32, 3u32);
    let per_head = (nope + vdim) as usize;
    let expanded = signal(rows as usize * heads as usize * per_head, 0xABCD);
    let rot = signal(rows as usize * rope as usize, 0xFEED);
    let mut keys = vec![0.0f32; rows as usize * heads as usize * (nope + rope) as usize];
    let mut values = vec![0.0f32; rows as usize * heads as usize * vdim as usize];
    elementwise::concat_k_nope_rot_host(
        &expanded, &rot, &mut keys, &mut values, rows, heads, nope, rope, vdim,
    )
    .unwrap();
    for r in 0..rows as usize {
        for h in 0..heads as usize {
            for i in 0..nope as usize {
                assert_eq!(
                    keys[(r * heads as usize + h) * (nope + rope) as usize + i],
                    expanded[(r * heads as usize + h) * per_head + i]
                );
            }
            for i in 0..rope as usize {
                assert_eq!(
                    keys[(r * heads as usize + h) * (nope + rope) as usize + nope as usize + i],
                    rot[r * rope as usize + i]
                );
            }
        }
    }
    eprintln!(
        "mimo26f-e3-11-host-elementwise OK add=EXACT accumulate=EXACT narrow64=EXACT \
         narrow16=EXACT fill=EXACT concat_rows={rows}=EXACT"
    );
}

/// G-E3-11 host half: the causal mask is per-sequence EXACT (D7), the future-leak mutation
/// differs, and a `T_max`-shaped mask over a short sequence exposes future keys.
#[test]
fn e3_batch_host_causal_mask_is_exact_and_the_leak_is_visible() {
    let (seq, key, offset) = (3u32, 6u32, 2u32);
    let good = causal_mask(seq, key, offset);
    let model: Vec<u8> = (0..seq as usize)
        .flat_map(|q| {
            (0..key as usize)
                .map(move |k| if k as u64 <= q as u64 + offset as u64 { 1u8 } else { 0u8 })
        })
        .collect();
    assert_eq!(good, model, "causal mask must be per-bit EXACT");
    assert_eq!(good.iter().filter(|v| **v != 0).count(), 3 + 4 + 5);

    let leak = causal_mask_future_leak(seq, key, offset);
    let leaked = (0..seq as usize * key as usize).filter(|&i| leak[i] != 0 && good[i] == 0).count();
    assert_eq!(leaked, seq as usize, "the future-leak mutation must add one key per row");

    // A long prefix with a short key axis: `T_b` (4) is correct, `T_max` (9) is the flat
    // ragged defect and must expose keys at `p >= T_b`.
    let (t_b, t_max, off) = (4u32, 9u32, 6u32);
    let mask_b = causal_mask(seq, t_b, off);
    let mask_max = causal_mask(seq, t_max, off);
    let total_b = mask_b.iter().filter(|v| **v != 0).count();
    let total_max = mask_max.iter().filter(|v| **v != 0).count();
    assert!(
        total_max > total_b,
        "the T_max-shaped mask must expose more keys than T_b (T_b={t_b}, T_max={t_max})"
    );
    let beyond = (0..seq as usize)
        .flat_map(|q| (t_b as usize..t_max as usize).map(move |k| q * t_max as usize + k))
        .filter(|&i| mask_max[i] != 0)
        .count();
    assert!(beyond > 0, "the mis-specified key axis must show a key at p >= T_b");
    eprintln!(
        "mimo26f-e3-11-host-mask OK seq={seq} key={key} offset={offset} compare=EXACT \
         leak_diff={leaked} ragged_keys_beyond_tb={beyond} t_b={t_b} t_max={t_max}"
    );
}

/// G-E3-11 host half: the top-k parameter path at `T > topk` selects, the set is EXACT
/// against the host twin, the selection respects the causal bound, and a wrong score
/// stride produces a different set.
#[test]
fn e3_batch_host_topk_selects_above_the_width_and_stride_matters() {
    let (seq, t, topk, offset) = (3u32, 16u32, 4u32, 13u32);
    let scores = signal((seq * t) as usize, 0x70C4);
    let mask = causal_mask(seq, t, offset);
    let want = sorted(topk_indices_host(&scores, &mask, seq, t, topk).unwrap());
    assert_eq!(want.len(), (seq * topk) as usize, "fixed width k=min(topk,T)");
    let plain = sorted(topk_with_stride(&scores, &mask, seq, t, topk));
    assert_eq!(plain, want, "the host twin must select exactly the threshold/strided set");

    // The k width must be a real selection: T > topk.
    assert!(topk < t, "the fixture must have T > topk or top-k is vacuous");
    for row in 0..seq as usize {
        let qpos = row as u64 + offset as u64;
        for &idx in &want[row * topk as usize..(row + 1) * topk as usize] {
            assert!(
                (idx as u64) <= qpos,
                "top-k row {row} selected key {idx} past its causal bound {qpos}"
            );
            assert!((idx as u64) < t as u64, "top-k row {row} selected key {idx} >= T={t}");
        }
    }

    let wrong = sorted(topk_with_stride(&scores, &mask, seq, t - 1, topk));
    assert_ne!(
        wrong, want,
        "the wrong score stride (T-1) must select a different set; if not the stride gate is blind"
    );
    eprintln!(
        "mimo26f-e3-11-host-topk OK seq={seq} T={t} topk={topk} k={} set=EXACT wrong_stride_diff=1",
        topk
    );
}

/// G-E3-11 host half: sparse MLA with `S > 1` against an independent f64 reference, with
/// the shared-index-row ragged defect shown to be distinguishable, and a `T_max` axis
/// shown to change the result.
#[test]
fn e3_batch_host_sparse_attention_rows_gt_one_matches_the_reference() {
    let (seq, t, topk, heads, head_dim, v_dim, offset) = (3u32, 8u32, 4u32, 2u32, 4u32, 4u32, 5u32);
    let scores = signal((seq * t) as usize, 0x5A17);
    let mask = causal_mask(seq, t, offset);
    let allowed = topk_indices_host(&scores, &mask, seq, t, topk).unwrap();
    let kk = topk.min(t) as usize;
    let valid: Vec<u32> = (0..seq)
        .map(|r| (kk as u32).min(offset + r + 1))
        .collect();
    let q = signal((seq * heads * head_dim) as usize, 0x0A11);
    let k = signal((t * heads * head_dim) as usize, 0x0A22);
    let v = signal((t * heads * v_dim) as usize, 0x0A33);

    let host =
        sparse_mla_attention_host(&q, &k, &v, &allowed, &valid, seq, t, topk, heads, head_dim, v_dim)
            .unwrap();
    let reference = sparse_reference(
        &q, &k, &v, &allowed, &valid, seq, t, topk, heads, head_dim, v_dim, false,
    );
    let rel = max_rel(&host, &reference);
    assert!(rel <= 1.0e-6, "sparse MLA host twin vs the independent reference rel={rel}");

    // The per-row index sets must differ, otherwise the shared-row defect is invisible.
    assert_ne!(
        &allowed[..kk],
        &allowed[2 * kk..3 * kk],
        "rows 0 and 2 must select different sets"
    );
    let shared = sparse_reference(
        &q, &k, &v, &allowed, &valid, seq, t, topk, heads, head_dim, v_dim, true,
    );
    let rel_bad = max_rel(&shared, &reference);
    assert!(
        rel_bad > ATTENTION_D8_BAND,
        "the shared-index-row defect must exceed D8 {ATTENTION_D8_BAND}; rel={rel_bad}"
    );

    // A mis-specified key axis (T_max = 8 instead of the sequence's T_b = offset + seq = 8)
    // is only distinguishable when a row sees fewer keys; show it with a shorter axis.
    let short_t = offset + 1;
    let mask_short = causal_mask(seq, short_t, offset);
    let allowed_short = topk_indices_host(&scores[..(seq * short_t) as usize], &mask_short, seq, short_t, topk)
        .unwrap();
    let valid_short: Vec<u32> = (0..seq).map(|r| (kk as u32).min(offset + r + 1)).collect();
    let host_short = sparse_mla_attention_host(
        &q,
        &k,
        &v,
        &allowed_short,
        &valid_short,
        seq,
        t,
        topk,
        heads,
        head_dim,
        v_dim,
    )
    .unwrap();
    assert_ne!(
        to_bits(&host),
        to_bits(&host_short),
        "a short key axis must change the attention output"
    );
    eprintln!(
        "mimo26f-e3-11-host-attention OK S={seq} T={t} heads={heads} topk={topk} \
         compare=REF rel={rel} shared_row_diff={rel_bad} short_axis_diff=1"
    );
}

/// G-E3-11 host half: the grouped GEMM with multi-row groups against the independent
/// per-expert f64 reference, the zero-row no-op, and the wrong `rows_per_expert` negative.
#[test]
fn e3_batch_host_grouped_gemm_multi_row_groups_match_the_reference() {
    let in_dim = 128u32;
    let out_dim = 128u32;
    let rows = [2u32, 3, 1, 2];
    let mut weights = Vec::new();
    let mut inputs: Vec<Vec<f32>> = Vec::new();
    for (e, &r) in rows.iter().enumerate() {
        let seed = 0.5 + e as f32;
        let (w, s) = make_weight(out_dim, in_dim, seed);
        weights.push((w, s));
        inputs.push(signal(r as usize * in_dim as usize, 0x9000 + e as u32));
    }
    let wrefs: Vec<GroupedWeight<'_>> = weights
        .iter()
        .map(|(w, s)| GroupedWeight { weight: w, scale: s, out_dim, in_dim })
        .collect();
    let input_refs: Vec<&[f32]> = inputs.iter().map(|v| v.as_slice()).collect();
    let total: usize = rows.iter().map(|r| *r as usize * out_dim as usize).sum();
    let mut out = vec![0.0f32; total];
    grouped_gemm_host(&input_refs, &wrefs, &mut out, &rows, GroupedGemmKind::Plain).unwrap();

    let mut off = 0usize;
    for (e, &r) in rows.iter().enumerate() {
        let (w, s) = &weights[e];
        let mut dq = vec![0.0f32; (out_dim * in_dim) as usize];
        dequant_block_f32_host(w, s, out_dim, in_dim, scale_shape(out_dim, in_dim), &mut dq).unwrap();
        for row in 0..r as usize {
            for o in 0..out_dim as usize {
                let mut acc = 0.0f64;
                for c in 0..in_dim as usize {
                    acc += inputs[e][row * in_dim as usize + c] as f64
                        * dq[o * in_dim as usize + c] as f64;
                }
                let got = out[off + row * out_dim as usize + o];
                assert!(
                    (got as f64 - acc).abs() <= 1e-6 * acc.abs().max(1.0),
                    "group {e} row {row} out {o}: host={got} ref={acc}"
                );
            }
        }
        off += r as usize * out_dim as usize;
    }

    // A zero-row group is a no-op: its block writes nothing and its weight is never read,
    // so the result is the same as a run whose zero group carries a blanked weight. The
    // zero group contributes no output block (the host loop skips its offset).
    let zero_rows = [2u32, 0, 1];
    let zero_total = (2 + 1) * out_dim as usize;
    let zero_inputs: [&[f32]; 3] = [&inputs[0], &inputs[1], &inputs[2]];
    let mut out_zero = vec![0.0f32; zero_total];
    grouped_gemm_host(&zero_inputs, &wrefs[..3], &mut out_zero, &zero_rows, GroupedGemmKind::Plain)
        .expect("zero-row group");
    let (blank_w, blank_s) = weights[1].clone();
    let blank = vec![0u8; blank_w.len()];
    let blank_ref = GroupedWeight { weight: &blank, scale: &blank_s, out_dim, in_dim };
    let mut out_blank = vec![0.0f32; zero_total];
    let refs_blank = [wrefs[0], blank_ref, wrefs[2]];
    grouped_gemm_host(&zero_inputs, &refs_blank, &mut out_blank, &zero_rows, GroupedGemmKind::Plain)
        .expect("zero-row group with a blanked weight");
    assert_eq!(
        to_bits(&out_zero),
        to_bits(&out_blank),
        "a zero-row group must not read its weight"
    );

    // Wrong group sizes shift every later group's output window.
    let wrong_rows = [1u32, 3, 1, 2];
    let mut out_wrong = vec![0.0f32; total];
    grouped_gemm_host(&input_refs, &wrefs, &mut out_wrong, &wrong_rows, GroupedGemmKind::Plain)
        .expect("wrong group sizes still form a valid call");
    assert_ne!(
        to_bits(&out),
        to_bits(&out_wrong),
        "a wrong rows_per_expert must change the grouped result; if not the offset gate is blind"
    );
    eprintln!(
        "mimo26f-e3-11-host-gemm OK groups={} rows=8 in_dim={in_dim} out_dim={out_dim} \
         compare=REF zero_row_noop=1 wrong_rows_diff=1",
        rows.len()
    );
}

/// G-E3-11 host half: the indexer-K encode/decode/gather at several rows is EXACT, and a
/// row-width disagreement is refused.
#[test]
fn e3_batch_host_indexer_k_rows_are_exact() {
    for kind in [IndexerKRow::Fp8E4m3Ue8m0, IndexerKRow::Bf16UnitScale] {
        let row_bytes = kind.row_bytes() as u32;
        // block_tokens = 1: each global position is its own physical block, so the table
        // resolution is observable.
        let geom = KvGeometry {
            blocks: 3,
            table_stride: 3,
            block_tokens: 1,
            layers: 1,
            full_layers: 1,
            per_token_mla: 12,
            pass_bytes: 4,
            scale_bytes: 4,
            rot_bytes: 4,
            mla_region_bytes: 12,
            row_bytes,
            block_bytes: 12 + row_bytes as u64,
        };
        geom.validate().unwrap();
        let mut arena = vec![0u8; geom.block_bytes as usize * 3];
        let table = [0u32, 1, 2];
        let mut expected = vec![0.0f32; 3 * 128];
        for p in 0..3u32 {
            let k = signal(128, 0x5000 + p);
            let mut row = vec![0u8; row_bytes as usize];
            match kind {
                IndexerKRow::Fp8E4m3Ue8m0 => {
                    encode_row(&k, &mut row).unwrap();
                }
                IndexerKRow::Bf16UnitScale => {
                    encode_row_bf16(&k, &mut row).unwrap();
                }
            }
            let off = geom.indexer_offset(p, 0, 0).unwrap() as usize;
            arena[off..off + row.len()].copy_from_slice(&row);
            let dst = &mut expected[p as usize * 128..(p as usize + 1) * 128];
            match kind {
                IndexerKRow::Fp8E4m3Ue8m0 => decode_row(&row, dst).unwrap(),
                IndexerKRow::Bf16UnitScale => decode_row_bf16(&row, dst).unwrap(),
            }
        }
        let mut got = vec![0.0f32; 3 * 128];
        gather_rows_host(&arena, &table, &geom, 0, 0, 3, kind, &mut got).unwrap();
        assert_eq!(to_bits(&got), to_bits(&expected), "gather rows mismatch for {kind:?}");

        // A row-format / arena-geometry disagreement is refused (the wrong row length).
        let other = match kind {
            IndexerKRow::Fp8E4m3Ue8m0 => IndexerKRow::Bf16UnitScale,
            IndexerKRow::Bf16UnitScale => IndexerKRow::Fp8E4m3Ue8m0,
        };
        assert!(
            gather_rows_host(&arena, &table, &geom, 0, 0, 3, other, &mut got).is_err(),
            "a row-width mismatch must be refused for {kind:?}"
        );
        eprintln!("mimo26f-e3-11-host-indexer-k OK kind={kind:?} rows=3 exact=1 width_mismatch_refused=1");
    }
}

/// The declarations-only surface: every device entry named in this file returns a named
/// `Unsupported`, so a green device line requires a real CUDA build.
#[test]
fn e3_batch_device_entries_are_named_in_stub() {
    if !mimo26f_kernels::is_stub_build() {
        eprintln!("mimo26f-e3-11-stub SKIP: this is a CUDA build; the device lines are the node gate");
        return;
    }
    let stream = Stream::new_nonblocking().unwrap();
    let src = dev_buf(64 * 4);
    let mut dst = dev_buf(64 * 4);
    let w = dev_buf(64 * 4);
    let mut mask = dev_buf(64);
    let mut idx = dev_buf(64 * 4);
    let scores = dev_buf(64 * 4);
    let mut out = dev_buf(64 * 4);
    let k32 = dev_buf(512 * 4);
    let mut row = dev_buf(260);
    let mut scratch = dev_buf(256);
    let arena = dev_buf(1024);
    let table = dev_buf(8);
    let geom = KvGeometry {
        blocks: 1,
        table_stride: 1,
        block_tokens: 1,
        layers: 1,
        full_layers: 1,
        per_token_mla: 12,
        pass_bytes: 4,
        scale_bytes: 4,
        rot_bytes: 4,
        mla_region_bytes: 12,
        row_bytes: 132,
        block_bytes: 12 + 132,
    };
    let entries: [(&str, Fp8Result<()>); 9] = [
        ("rms_norm_device", rms_norm_device(&stream, &src, &w, &mut dst, 1, 64, 1.0e-5)),
        ("add_in_place_device", elementwise::add_in_place_device(&stream, &mut dst, &src, 64)),
        (
            "causal_mask_device",
            mimo26f_kernels::indexer::causal_mask_device(&stream, &mut mask, 4, 4, 0),
        ),
        (
            "topk_indices_params",
            topk_indices_params(
                &stream,
                &scores,
                &mask,
                &src,
                &mut idx,
                1,
                4,
                4,
            ),
        ),
        (
            "indexer_scores_only_device",
            indexer_scores_only_device(&stream, &src, &src, &src, &src, &mut out, 1, 1, 64),
        ),
        (
            "sparse_mla_attention",
            sparse_mla_attention(&stream, &src, &src, &src, &idx, &src, &mut out, 1, 4, 4, 1, 4, 4),
        ),
        (
            "grouped_gemm_device",
            grouped_gemm_device(&stream, &src, &src, &src, &mut out, 1, 128, 128, GroupedGemmKind::Plain),
        ),
        (
            "encode_row_device",
            encode_row_device(&stream, &k32, &mut row, &mut scratch, IndexerKRow::Bf16UnitScale),
        ),
        (
            "gather_rows_device",
            gather_rows_device(&stream, &arena, &table, &mut out, &geom, 0, 0, 1, IndexerKRow::Fp8E4m3Ue8m0),
        ),
    ];
    let mut named = 0;
    for (name, res) in entries {
        match res {
            Err(Fp8Error::Unsupported(msg)) => {
                assert!(!msg.is_empty(), "{name}: empty stub message");
                named += 1;
            }
            other => panic!("{name}: a declarations-only build must refuse it, got {other:?}"),
        }
    }
    eprintln!("mimo26f-e3-11-stub OK entries={named}");
}

// ===========================================================================
// Node: device vs host twin on the same inputs
// ===========================================================================

#[test]
fn e3_batch_norm_device_matches_host_within_d1() {
    if !device_or_skip("norm") {
        return;
    }
    let stream = Stream::new_nonblocking().unwrap();
    let rows = 4u32;
    for width in [512u32, 2048] {
        let eps = if width == 2048 { 1.0e-6 } else { 1.0e-5 };
        let mut x = Vec::with_capacity((rows * width) as usize);
        for r in 0..rows {
            let row: Vec<f32> = signal(width as usize, 0x51A7 + r)
                .into_iter()
                .map(|v| v * 3.0e-3 * 2.0f32.powi(r as i32))
                .collect();
            x.extend_from_slice(&row);
        }
        let w: Vec<f32> = signal(width as usize, 0xBEEF)
            .into_iter()
            .map(|v| 0.5 + 0.1 * v)
            .collect();
        let mut host = vec![0.0f32; (rows * width) as usize];
        rms_norm_host(&x, &w, rows, width, eps, &mut host).unwrap();

        let mut xd = dev_buf(x.len() * 4);
        let mut wd = dev_buf(w.len() * 4);
        let mut od = dev_buf(host.len() * 4);
        xd.write(0, as_bytes(&x)).unwrap();
        wd.write(0, as_bytes(&w)).unwrap();
        rms_norm_device(&stream, &xd, &wd, &mut od, rows, width, eps).unwrap();
        sync_stream(&stream);
        let got = od.read_f32(host.len()).unwrap();
        let rel = max_rel(&got, &host);
        assert!(rel <= NORM_D1_BAND, "rows={rows} width={width} max_rel={rel} > D1");
        eprintln!("mimo26f-e3-11-norm detail rows={rows} width={width} eps={eps} compare=D1 max_rel={rel}");
    }
}

#[test]
fn e3_batch_elementwise_device_matches_host_exactly() {
    if !device_or_skip("elementwise") {
        return;
    }
    let stream = Stream::new_nonblocking().unwrap();
    let n = 4usize * 64;
    let src = signal(n, 0x1234);
    let dst0 = signal(n, 0x9876);

    let mut host_dst = dst0.clone();
    elementwise::add_in_place_host(&mut host_dst, &src).unwrap();
    let mut sd = dev_buf(n * 4);
    let mut dd = dev_buf(n * 4);
    sd.write(0, as_bytes(&src)).unwrap();
    dd.write(0, as_bytes(&dst0)).unwrap();
    elementwise::add_in_place_device(&stream, &mut dd, &sd, n).unwrap();
    sync_stream(&stream);
    assert_eq!(to_bits(&dd.read_f32(n).unwrap()), to_bits(&host_dst), "device add must be EXACT");

    let mut host_acc = vec![0.0f64; n];
    for w in [0.37f64, -1.9f64] {
        elementwise::accumulate_scaled_host(&mut host_acc, &src, w).unwrap();
    }
    let mut host_narrow = vec![0.0f32; n];
    elementwise::narrow_host(&host_acc, &mut host_narrow).unwrap();
    let mut accd = dev_buf(n * 8);
    accd.write(0, as_bytes_f64(&vec![0.0f64; n])).unwrap();
    for w in [0.37f64, -1.9f64] {
        elementwise::accumulate_scaled_device(&stream, &mut accd, &sd, w, n).unwrap();
    }
    let mut narrowd = dev_buf(n * 4);
    elementwise::narrow_f64_f32_device(&stream, &accd, &mut narrowd, n).unwrap();
    sync_stream(&stream);
    assert_eq!(
        to_bits(&narrowd.read_f32(n).unwrap()),
        to_bits(&host_narrow),
        "device f64 accumulate+narrow must be EXACT"
    );

    let mut host_bf16 = vec![0u16; n];
    elementwise::narrow_f32_bf16_host(&src, &mut host_bf16).unwrap();
    let mut bf16d = dev_buf(n * 2);
    elementwise::narrow_f32_bf16_device(&stream, &sd, &mut bf16d, n).unwrap();
    sync_stream(&stream);
    let mut raw = vec![0u8; n * 2];
    bf16d.read(0, &mut raw).unwrap();
    let got_bf16: Vec<u16> = raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    assert_eq!(got_bf16, host_bf16, "device bf16 narrowing must be EXACT");

    let mut filld = dev_buf(n * 4);
    elementwise::fill_f32_device(&stream, &mut filld, -3.5, n).unwrap();
    sync_stream(&stream);
    assert!(filld.read_f32(n).unwrap().iter().all(|v| *v == -3.5), "device fill must be EXACT");

    let (rows, heads, nope, rope, vdim) = (3u32, 2u32, 5u32, 2u32, 3u32);
    let per_head = (nope + vdim) as usize;
    let expanded = signal(rows as usize * heads as usize * per_head, 0xABCD);
    let rot = signal(rows as usize * rope as usize, 0xFEED);
    let mut host_keys = vec![0.0f32; rows as usize * heads as usize * (nope + rope) as usize];
    let mut host_values = vec![0.0f32; rows as usize * heads as usize * vdim as usize];
    elementwise::concat_k_nope_rot_host(
        &expanded, &rot, &mut host_keys, &mut host_values, rows, heads, nope, rope, vdim,
    )
    .unwrap();
    let mut ed = dev_buf(expanded.len() * 4);
    let mut rd = dev_buf(rot.len() * 4);
    let mut kd = dev_buf(host_keys.len() * 4);
    let mut vd = dev_buf(host_values.len() * 4);
    ed.write(0, as_bytes(&expanded)).unwrap();
    rd.write(0, as_bytes(&rot)).unwrap();
    elementwise::concat_k_nope_rot_device(&stream, &ed, &rd, &mut kd, &mut vd, rows, heads, nope, rope, vdim)
        .unwrap();
    sync_stream(&stream);
    assert_eq!(to_bits(&kd.read_f32(host_keys.len()).unwrap()), to_bits(&host_keys));
    assert_eq!(to_bits(&vd.read_f32(host_values.len()).unwrap()), to_bits(&host_values));
    eprintln!("mimo26f-e3-11-elementwise detail ops=5 compare=EXACT rows={rows}");
}

#[test]
fn e3_batch_mask_device_matches_host_exactly() {
    if !device_or_skip("mask") {
        return;
    }
    let stream = Stream::new_nonblocking().unwrap();
    for (seq, key, offset) in [(3u32, 6u32, 2u32), (4, 4, 0)] {
        let host = causal_mask(seq, key, offset);
        let mut md = dev_buf(host.len());
        mimo26f_kernels::indexer::causal_mask_device(&stream, &mut md, seq, key, offset).unwrap();
        sync_stream(&stream);
        let mut got = vec![0u8; host.len()];
        md.read(0, &mut got).unwrap();
        assert_eq!(got, host, "device mask seq={seq} key={key} offset={offset} must be EXACT");
    }
    eprintln!("mimo26f-e3-11-mask detail seq=3/4 key=6/4 offset=2/0 compare=EXACT");
}

#[test]
fn e3_batch_topk_device_matches_host_exactly() {
    if !device_or_skip("topk") {
        return;
    }
    let stream = Stream::new_nonblocking().unwrap();
    let (seq, t, topk, offset) = (3u32, 16u32, 4u32, 13u32);
    let scores = signal((seq * t) as usize, 0x70C4);
    let mask = causal_mask(seq, t, offset);
    let want = sorted(topk_indices_host(&scores, &mask, seq, t, topk).unwrap());

    let mut sd = dev_buf(scores.len() * 4);
    let mut md = dev_buf(mask.len());
    let mut od = dev_buf((seq * topk) as usize * 4);
    sd.write(0, as_bytes(&scores)).unwrap();
    md.write(0, &mask).unwrap();
    topk_indices(&stream, &sd, &md, &mut od, seq, t, topk).unwrap();
    sync_stream(&stream);
    let got = sorted(read_u32(&od, (seq * topk) as usize));
    assert_eq!(got, want, "device top-k set must equal the host twin exactly");

    // The parameter path: one captured-width row with valid_len in the slot.
    let params = StepParams { request: 0, position: t - 1, valid_len: t };
    let mut pd = dev_buf(16);
    pd.write(0, &params.to_le_bytes()).unwrap();
    let mut od2 = dev_buf((seq * topk) as usize * 4);
    topk_indices_params(&stream, &sd, &md, &pd, &mut od2, seq, t, topk).unwrap();
    sync_stream(&stream);
    let got2 = sorted(read_u32(&od2, (seq * topk) as usize));
    assert_eq!(got2, want, "topk_indices_params set must equal the host twin exactly");
    eprintln!("mimo26f-e3-11-topk detail seq={seq} T={t} topk={topk} set=EXACT params_path=EXACT");
}

#[test]
fn e3_batch_indexer_scores_device_matches_host_within_d5() {
    if !device_or_skip("indexer-scores") {
        return;
    }
    let stream = Stream::new_nonblocking().unwrap();
    let (seq, t, hidden_dim) = (3u32, 8u32, 64u32);
    let nh = 32u32;
    let d = 128u32;
    let hidden = signal((seq * hidden_dim) as usize, 0x3001);
    let weights_proj = signal((nh * hidden_dim) as usize, 0x3002);
    let q_scratch = signal((seq * nh * d) as usize, 0x3003);
    let k_scratch = signal((t * d) as usize, 0x3004);
    let host =
        indexer_scores_only_host(&hidden, &weights_proj, &q_scratch, &k_scratch, seq, t, hidden_dim)
            .unwrap();

    let mut hd = dev_buf(hidden.len() * 4);
    let mut wd = dev_buf(weights_proj.len() * 4);
    let mut qd = dev_buf(q_scratch.len() * 4);
    let mut kd = dev_buf(k_scratch.len() * 4);
    let mut od = dev_buf(host.len() * 4);
    hd.write(0, as_bytes(&hidden)).unwrap();
    wd.write(0, as_bytes(&weights_proj)).unwrap();
    qd.write(0, as_bytes(&q_scratch)).unwrap();
    kd.write(0, as_bytes(&k_scratch)).unwrap();
    indexer_scores_only_device(&stream, &hd, &wd, &qd, &kd, &mut od, seq, t, hidden_dim).unwrap();
    sync_stream(&stream);
    let got = od.read_f32(host.len()).unwrap();
    let rel = max_rel(&got, &host);
    assert!(rel <= INDEX_D5_BAND, "indexer scores S={seq} T={t} max_rel={rel} > D5");
    eprintln!("mimo26f-e3-11-indexer-scores detail S={seq} T={t} compare=D5 max_rel={rel}");
}

#[test]
fn e3_batch_attention_device_matches_host_within_d8() {
    if !device_or_skip("attention") {
        return;
    }
    let stream = Stream::new_nonblocking().unwrap();
    let (seq, t, topk, heads, head_dim, v_dim, offset) = (3u32, 8u32, 4u32, 2u32, 4u32, 4u32, 5u32);
    let scores = signal((seq * t) as usize, 0x5A17);
    let mask = causal_mask(seq, t, offset);
    let allowed = topk_indices_host(&scores, &mask, seq, t, topk).unwrap();
    let kk = topk.min(t) as usize;
    let valid: Vec<u32> = (0..seq).map(|r| (kk as u32).min(offset + r + 1)).collect();
    let q = signal((seq * heads * head_dim) as usize, 0x0A11);
    let k = signal((t * heads * head_dim) as usize, 0x0A22);
    let v = signal((t * heads * v_dim) as usize, 0x0A33);
    let host = sparse_mla_attention_host(
        &q, &k, &v, &allowed, &valid, seq, t, topk, heads, head_dim, v_dim,
    )
    .unwrap();

    let mut qd = dev_buf(q.len() * 4);
    let mut kd = dev_buf(k.len() * 4);
    let mut vd = dev_buf(v.len() * 4);
    let mut ad = dev_buf(allowed.len() * 4);
    let mut vald = dev_buf(valid.len() * 4);
    let mut od = dev_buf(host.len() * 4);
    qd.write(0, as_bytes(&q)).unwrap();
    kd.write(0, as_bytes(&k)).unwrap();
    vd.write(0, as_bytes(&v)).unwrap();
    ad.write(0, unsafe {
        std::slice::from_raw_parts(allowed.as_ptr() as *const u8, std::mem::size_of_val(&allowed[..]))
    })
    .unwrap();
    vald.write(0, unsafe {
        std::slice::from_raw_parts(valid.as_ptr() as *const u8, std::mem::size_of_val(&valid[..]))
    })
    .unwrap();
    sparse_mla_attention(&stream, &qd, &kd, &vd, &ad, &vald, &mut od, seq, t, topk, heads, head_dim, v_dim)
        .unwrap();
    sync_stream(&stream);
    let got = od.read_f32(host.len()).unwrap();
    let rel = max_rel(&got, &host);
    assert!(rel <= ATTENTION_D8_BAND, "sparse MLA S={seq} T={t} max_rel={rel} > D8");
    eprintln!("mimo26f-e3-11-attention detail S={seq} T={t} topk={topk} compare=D8 max_rel={rel}");
}

#[test]
fn e3_batch_gemm_device_matches_host_within_d10() {
    if !device_or_skip("gemm") {
        return;
    }
    let stream = Stream::new_nonblocking().unwrap();
    let in_dim = 128u32;
    let out_dim = 128u32;
    let rows = [2u32, 3, 1];
    let mut weights = Vec::new();
    let mut inputs: Vec<Vec<f32>> = Vec::new();
    for (e, &r) in rows.iter().enumerate() {
        let (w, s) = make_weight(out_dim, in_dim, 0.5 + e as f32);
        weights.push((w, s));
        inputs.push(signal(r as usize * in_dim as usize, 0x9000 + e as u32));
    }
    let wrefs: Vec<GroupedWeight<'_>> = weights
        .iter()
        .map(|(w, s)| GroupedWeight { weight: w, scale: s, out_dim, in_dim })
        .collect();
    let input_refs: Vec<&[f32]> = inputs.iter().map(|v| v.as_slice()).collect();
    let total: usize = rows.iter().map(|r| *r as usize * out_dim as usize).sum();
    let mut host = vec![0.0f32; total];
    grouped_gemm_host(&input_refs, &wrefs, &mut host, &rows, GroupedGemmKind::Plain).unwrap();

    let mut got = vec![0.0f32; total];
    let mut off = 0usize;
    for (e, &r) in rows.iter().enumerate() {
        let (w, s) = &weights[e];
        let mut xd = dev_buf(inputs[e].len() * 4);
        let mut wd = dev_buf(w.len());
        let mut sd = dev_buf(s.len() * 4);
        let mut od = dev_buf(r as usize * out_dim as usize * 4);
        xd.write(0, as_bytes(&inputs[e])).unwrap();
        wd.write(0, w).unwrap();
        sd.write(0, as_bytes(s)).unwrap();
        grouped_gemm_device(&stream, &xd, &wd, &sd, &mut od, r, in_dim, out_dim, GroupedGemmKind::Plain)
            .unwrap();
        sync_stream(&stream);
        let part = od.read_f32(r as usize * out_dim as usize).unwrap();
        got[off..off + part.len()].copy_from_slice(&part);
        off += part.len();
    }
    let rel = max_rel(&got, &host);
    assert!(rel <= GEMM_D10_BAND, "grouped GEMM rows={rows:?} max_rel={rel} > D10");
    eprintln!("mimo26f-e3-11-gemm detail groups={} rows=6 compare=D10 max_rel={rel}", rows.len());
}

#[test]
fn e3_batch_indexer_k_device_matches_host_exactly() {
    if !device_or_skip("indexer-k") {
        return;
    }
    let stream = Stream::new_nonblocking().unwrap();
    for kind in [IndexerKRow::Fp8E4m3Ue8m0, IndexerKRow::Bf16UnitScale] {
        let row_bytes = kind.row_bytes() as u32;
        let geom = KvGeometry {
            blocks: 3,
            table_stride: 3,
            block_tokens: 1,
            layers: 1,
            full_layers: 1,
            per_token_mla: 12,
            pass_bytes: 4,
            scale_bytes: 4,
            rot_bytes: 4,
            mla_region_bytes: 12,
            row_bytes,
            block_bytes: 12 + row_bytes as u64,
        };
        geom.validate().unwrap();
        let mut arena = vec![0u8; geom.block_bytes as usize * 3];
        let table = [0u32, 1, 2];
        let mut expected = vec![0.0f32; 3 * 128];
        let mut scratch = dev_buf(256);
        for p in 0..3u32 {
            let k = signal(128, 0x5000 + p);
            let mut kd = dev_buf(128 * 4);
            kd.write(0, as_bytes(&k)).unwrap();
            let mut row = dev_buf(row_bytes as usize);
            encode_row_device(&stream, &kd, &mut row, &mut scratch, kind).unwrap();
            sync_stream(&stream);
            let mut row_host = vec![0u8; row_bytes as usize];
            match kind {
                IndexerKRow::Fp8E4m3Ue8m0 => {
                    encode_row(&k, &mut row_host).unwrap();
                }
                IndexerKRow::Bf16UnitScale => {
                    encode_row_bf16(&k, &mut row_host).unwrap();
                }
            }
            let mut got_row = vec![0u8; row_bytes as usize];
            row.read(0, &mut got_row).unwrap();
            assert_eq!(got_row, row_host, "device encode row {p} kind={kind:?} must be byte-exact");

            let mut decoded = dev_buf(128 * 4);
            decode_row_device(&stream, &row, &mut decoded, kind).unwrap();
            sync_stream(&stream);
            let mut want = vec![0.0f32; 128];
            match kind {
                IndexerKRow::Fp8E4m3Ue8m0 => decode_row(&row_host, &mut want).unwrap(),
                IndexerKRow::Bf16UnitScale => decode_row_bf16(&row_host, &mut want).unwrap(),
            }
            assert_eq!(
                to_bits(&decoded.read_f32(128).unwrap()),
                to_bits(&want),
                "device decode row {p} kind={kind:?} must be bit-exact"
            );
            let off = geom.indexer_offset(p, 0, 0).unwrap() as usize;
            arena[off..off + got_row.len()].copy_from_slice(&got_row);
            expected[p as usize * 128..(p as usize + 1) * 128].copy_from_slice(&want);
        }
        let mut ad = dev_buf(arena.len());
        let mut td = dev_buf(table.len() * 4);
        let mut od = dev_buf(3 * 128 * 4);
        ad.write(0, &arena).unwrap();
        td.write(0, unsafe {
            std::slice::from_raw_parts(table.as_ptr() as *const u8, std::mem::size_of_val(&table[..]))
        })
        .unwrap();
        gather_rows_device(&stream, &ad, &td, &mut od, &geom, 0, 0, 3, kind).unwrap();
        sync_stream(&stream);
        assert_eq!(
            to_bits(&od.read_f32(3 * 128).unwrap()),
            to_bits(&expected),
            "device gather kind={kind:?} must match the host twin"
        );
        eprintln!("mimo26f-e3-11-indexer-k detail kind={kind:?} rows=3 compare=EXACT bytes={row_bytes}");
    }
}

/// The plain grouped-GEMM device path with a `GateUpFused` weight (multi-row), kept in the
/// same gate so the fused form is not silently untested.
#[test]
fn e3_batch_gemm_gate_up_device_matches_host_within_d11() {
    if !device_or_skip("gemm-gate-up") {
        return;
    }
    let stream = Stream::new_nonblocking().unwrap();
    let in_dim = 128u32;
    let out_dim = 256u32; // gate || up
    let rows = 3u32;
    let (w, s) = make_weight(out_dim, in_dim, 1.5);
    let x = signal(rows as usize * in_dim as usize, 0x9100);
    let width = out_dim / 2;
    let mut host = vec![0.0f32; rows as usize * width as usize];
    let weight = GroupedWeight { weight: &w, scale: &s, out_dim, in_dim };
    grouped_gemm_host(
        &[x.as_slice()],
        &[weight],
        &mut host,
        &[rows],
        GroupedGemmKind::GateUpFused,
    )
    .unwrap();

    let mut xd = dev_buf(x.len() * 4);
    let mut wd = dev_buf(w.len());
    let mut sd = dev_buf(s.len() * 4);
    let mut od = dev_buf(host.len() * 4);
    xd.write(0, as_bytes(&x)).unwrap();
    wd.write(0, &w).unwrap();
    sd.write(0, as_bytes(&s)).unwrap();
    grouped_gemm_device(&stream, &xd, &wd, &sd, &mut od, rows, in_dim, out_dim, GroupedGemmKind::GateUpFused)
        .unwrap();
    sync_stream(&stream);
    let got = od.read_f32(host.len()).unwrap();
    let rel = max_rel(&got, &host);
    assert!(rel <= GEMM_D10_BAND, "gate/up rows={rows} max_rel={rel} > D10/D11");
    eprintln!("mimo26f-e3-11-gemm-gate-up detail rows={rows} out_dim={out_dim} compare=D10 max_rel={rel}");
}
