//! The device layouts of the weights (src/layout.rs) give the same float64 math as the
//! checkpoint's unpadded weights.
//!
//! Without data (always run): random weights at full size; the padded q/k/v, attention and
//! o_proj equal the unpadded ones bit for bit in float64 (the padding only adds exact zeros at
//! the end of each head's dot products, and zero columns), and the reordered merger weight is a
//! permutation that gives the 2x2 convolution as two GEMMs over contiguous runs.
//!
//! With data (`--ignored`, HY4F_P6_CKPT and HY4F_P6_ORACLE): the real weights of blocks 00 and 39
//! and of the merger, fed the oracle's float64 truth (image A), against the oracle's float64
//! truth of the next stage: relative error at float64 rounding level, and the padded paths bit
//! for bit equal to the unpadded ones.

mod common;

use common::{ckpt, oracle, Npy};
use hy4f_vit::config::{ATTN_PAD, HEADS, HEAD_DIM, HEAD_DIM_PAD, HIDDEN, MERGER_HIDDEN, QKV_PAD};
use hy4f_vit::layout::{
    bf16_to_f32, f32_to_bf16, pack_qkv_bias, pack_qkv_weight, pad_o_proj, padding_is_zero, reorder_merger_conv, to_f32,
    unpad_heads,
};
use hy4f_vit::safetensors::VitIndex;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
    fn bf16(&mut self, n: usize, scale: f64) -> Vec<u16> {
        (0..n).map(|_| f32_to_bf16((self.next() * scale) as f32)).collect()
    }
    fn f64s(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.next()).collect()
    }
}

fn w(v: &[u16]) -> Vec<f64> {
    v.iter().map(|&b| bf16_to_f32(b) as f64).collect()
}

/// out[r][j] = sum_k x[r][k] * w[j][k] (sequential sum over k) + bias[j].
fn linear(x: &[f64], rows: usize, k: usize, wt: &[f64], n: usize, bias: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; rows * n];
    for r in 0..rows {
        let xr = &x[r * k..(r + 1) * k];
        for j in 0..n {
            let wj = &wt[j * k..(j + 1) * k];
            let mut s = 0.0;
            for t in 0..k {
                s += xr[t] * wj[t];
            }
            out[r * n + j] = s + bias[j];
        }
    }
    out
}

/// Non-causal softmax(q k^T * scale) v for query rows `qrows` of one head; q, k, v rows of `dim`
/// values with `stride` per row, head columns starting at `col`.
#[allow(clippy::too_many_arguments)]
fn attention_rows(q: &[f64], k: &[f64], v: &[f64], keys: usize, qrows: &[usize], stride: usize, col: usize, dim: usize, scale: f64) -> Vec<Vec<f64>> {
    qrows
        .iter()
        .map(|&r| {
            let qr = &q[r * stride + col..r * stride + col + dim];
            let s: Vec<f64> = (0..keys)
                .map(|t| {
                    let kt = &k[t * stride + col..t * stride + col + dim];
                    let mut d = 0.0;
                    for i in 0..dim {
                        d += qr[i] * kt[i];
                    }
                    d * scale
                })
                .collect();
            let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let p: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
            let z: f64 = p.iter().sum();
            (0..dim)
                .map(|i| {
                    let mut acc = 0.0;
                    for t in 0..keys {
                        acc += p[t] * v[t * stride + col + i];
                    }
                    acc / z
                })
                .collect()
        })
        .collect()
}

fn max_rel(got: &[f64], want: &[f64]) -> f64 {
    let scale = want.iter().map(|x| x.abs()).fold(0.0, f64::max).max(1e-300);
    got.iter().zip(want).map(|(a, b)| (a - b).abs() / scale).fold(0.0, f64::max)
}

#[test]
fn padded_qkv_attention_and_o_proj_equal_the_unpadded_math_bit_for_bit() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let (wq, wk, wv, wo) = (rng.bf16(HIDDEN * HIDDEN, 0.05), rng.bf16(HIDDEN * HIDDEN, 0.05), rng.bf16(HIDDEN * HIDDEN, 0.05), rng.bf16(HIDDEN * HIDDEN, 0.05));
    let (bq, bk, bv) = (rng.bf16(HIDDEN, 0.1), rng.bf16(HIDDEN, 0.1), rng.bf16(HIDDEN, 0.1));
    let rows = 24;
    let x = rng.f64s(rows * HIDDEN);
    // q | k | v from the packed, padded weight.
    let packed = linear(&x, rows, HIDDEN, &w(&pack_qkv_weight(&wq, &wk, &wv)), QKV_PAD, &w(&pack_qkv_bias(&bq, &bk, &bv)));
    for (part, (wt, b)) in [(&wq, &bq), (&wk, &bk), (&wv, &bv)].into_iter().enumerate() {
        let plain = linear(&x, rows, HIDDEN, &w(wt), HIDDEN, &w(b));
        for r in 0..rows {
            for h in 0..HEADS {
                for d in 0..HEAD_DIM_PAD {
                    let got = packed[r * QKV_PAD + part * ATTN_PAD + h * HEAD_DIM_PAD + d];
                    if d < HEAD_DIM {
                        assert_eq!(got.to_bits(), plain[r * HIDDEN + h * HEAD_DIM + d].to_bits(), "part {part} row {r} head {h} dim {d}");
                    } else {
                        assert_eq!(got, 0.0, "padding of part {part} row {r} head {h} dim {d}");
                    }
                }
            }
        }
    }
    // Attention over the padded heads (128 dims) against the unpadded ones (96 dims).
    let scale = (HEAD_DIM as f64).powf(-0.5);
    let q_pad: Vec<f64> = (0..rows).flat_map(|r| packed[r * QKV_PAD..r * QKV_PAD + ATTN_PAD].to_vec()).collect();
    let k_pad: Vec<f64> = (0..rows).flat_map(|r| packed[r * QKV_PAD + ATTN_PAD..r * QKV_PAD + 2 * ATTN_PAD].to_vec()).collect();
    let v_pad: Vec<f64> = (0..rows).flat_map(|r| packed[r * QKV_PAD + 2 * ATTN_PAD..r * QKV_PAD + 3 * ATTN_PAD].to_vec()).collect();
    let unpad = |m: &[f64]| -> Vec<f64> { (0..rows).flat_map(|r| (0..HEADS).flat_map(move |h| m[r * ATTN_PAD + h * HEAD_DIM_PAD..r * ATTN_PAD + h * HEAD_DIM_PAD + HEAD_DIM].to_vec())).collect() };
    let (q, k, v) = (unpad(&q_pad), unpad(&k_pad), unpad(&v_pad));
    let qrows: Vec<usize> = (0..rows).collect();
    let mut attn_pad = vec![0.0; rows * ATTN_PAD];
    let mut attn = vec![0.0; rows * HIDDEN];
    for h in 0..HEADS {
        let a_pad = attention_rows(&q_pad, &k_pad, &v_pad, rows, &qrows, ATTN_PAD, h * HEAD_DIM_PAD, HEAD_DIM_PAD, scale);
        let a = attention_rows(&q, &k, &v, rows, &qrows, HIDDEN, h * HEAD_DIM, HEAD_DIM, scale);
        for r in 0..rows {
            for d in 0..HEAD_DIM_PAD {
                if d < HEAD_DIM {
                    assert_eq!(a_pad[r][d].to_bits(), a[r][d].to_bits(), "attention row {r} head {h} dim {d}");
                } else {
                    assert_eq!(a_pad[r][d], 0.0, "attention padding row {r} head {h} dim {d}");
                }
                attn_pad[r * ATTN_PAD + h * HEAD_DIM_PAD + d] = a_pad[r][d];
            }
            attn[r * HIDDEN + h * HEAD_DIM..r * HIDDEN + (h + 1) * HEAD_DIM].copy_from_slice(&a[r][..HEAD_DIM]);
        }
    }
    // o_proj over the padded input dimension against the unpadded one.
    let bo = vec![0.0; HIDDEN];
    let o_pad = linear(&attn_pad, rows, ATTN_PAD, &w(&pad_o_proj(&wo)), HIDDEN, &bo);
    let o = linear(&attn, rows, HIDDEN, &w(&wo), HIDDEN, &bo);
    for i in 0..o.len() {
        assert_eq!(o_pad[i].to_bits(), o[i].to_bits(), "o_proj element {i}");
    }
}

#[test]
fn unpad_and_padding_check_round_trip() {
    let mut rng = Rng(7);
    let rows = 3;
    let mut buf = vec![0u16; rows * QKV_PAD];
    for r in 0..rows {
        for part in 0..3 {
            for h in 0..HEADS {
                for d in 0..HEAD_DIM {
                    buf[r * QKV_PAD + part * ATTN_PAD + h * HEAD_DIM_PAD + d] = f32_to_bf16(rng.next() as f32 + 2.0);
                }
            }
        }
    }
    for part in 0..3 {
        assert!(padding_is_zero(&buf, rows, QKV_PAD, part * ATTN_PAD));
        let u = unpad_heads(&buf, rows, QKV_PAD, part * ATTN_PAD);
        assert_eq!(u.len(), rows * HIDDEN);
        assert_eq!(u[HIDDEN + 5 * HEAD_DIM + 7], buf[QKV_PAD + part * ATTN_PAD + 5 * HEAD_DIM_PAD + 7]);
    }
    buf[2 * QKV_PAD + ATTN_PAD + 3 * HEAD_DIM_PAD + 100] = 0x3f80;
    assert!(!padding_is_zero(&buf, rows, QKV_PAD, ATTN_PAD));
    buf[2 * QKV_PAD + ATTN_PAD + 3 * HEAD_DIM_PAD + 100] = 0x8000; // -0 counts as zero
    assert!(padding_is_zero(&buf, rows, QKV_PAD, ATTN_PAD));
}

#[test]
fn merger_reorder_is_a_permutation_giving_the_conv_as_two_contiguous_gemms() {
    let mut rng = Rng(99);
    let k = 4 * HIDDEN;
    let wc = rng.bf16(MERGER_HIDDEN * k, 0.02);
    let wr = reorder_merger_conv(&wc);
    for m in [0, 1, 777, MERGER_HIDDEN - 1] {
        for c in [0, 5, HIDDEN - 1] {
            for ky in 0..2 {
                for kx in 0..2 {
                    assert_eq!(wr[m * k + (ky * 2 + kx) * HIDDEN + c], wc[m * k + c * 4 + ky * 2 + kx]);
                }
            }
        }
    }
    let mut a = wc.clone();
    let mut b = wr.clone();
    a.sort_unstable();
    b.sort_unstable();
    assert_eq!(a, b, "the reorder is a permutation");
    // A 4 x 6 patch grid (row-major tower output), the conv of merged token (1, 2).
    let (gw, i, j) = (6usize, 1usize, 2usize);
    let tower = rng.f64s(4 * gw * HIDDEN);
    for m in [3usize, 4000] {
        let mut direct = 0.0;
        for c in 0..HIDDEN {
            for ky in 0..2 {
                for kx in 0..2 {
                    direct += tower[((2 * i + ky) * gw + 2 * j + kx) * HIDDEN + c] * bf16_to_f32(wc[m * k + c * 4 + ky * 2 + kx]) as f64;
                }
            }
        }
        let mut gemms = 0.0;
        for ky in 0..2 {
            // One contiguous run of 2 x 1536 values per ky (vit_gemm.h: ldx 3072, batch over i).
            let start = ((2 * i + ky) * gw + 2 * j) * HIDDEN;
            let run = &tower[start..start + 2 * HIDDEN];
            let wrow = &wr[m * k + ky * 2 * HIDDEN..m * k + (ky + 1) * 2 * HIDDEN];
            gemms += run.iter().zip(wrow).map(|(x, &w)| x * bf16_to_f32(w) as f64).sum::<f64>();
        }
        assert!((gemms - direct).abs() <= 1e-12 * direct.abs().max(1.0), "token output {m}: {gemms} vs {direct}");
    }
}

#[test]
fn layernorm_parameters_convert_exactly() {
    let v: Vec<u16> = (0..=u16::MAX).filter(|b| b & 0x7f80 != 0x7f80).collect();
    for (f, b) in to_f32(&v).into_iter().zip(&v) {
        assert_eq!(f.to_bits(), (*b as u32) << 16);
    }
}

// ---------------------------------------------------------------------------- real data

fn read(index: &VitIndex, name: &str) -> Vec<u16> {
    index.read_bf16(name).unwrap()
}

fn npy(stage: &str) -> Npy {
    Npy::read(&oracle().join("A/truth").join(format!("{stage}.npy")))
}

fn rows_of(m: &[f64], cols: usize, rows: &[usize]) -> Vec<f64> {
    rows.iter().flat_map(|&r| m[r * cols..(r + 1) * cols].to_vec()).collect()
}

#[test]
#[ignore = "needs HY4F_P6_CKPT and HY4F_P6_ORACLE"]
fn real_blocks_padded_layout_matches_the_oracle_truth() {
    let index = VitIndex::open(&ckpt()).unwrap();
    let p = 768; // image A: 24 x 32 patches
    let sample: Vec<usize> = (0..p).step_by(53).collect();
    for layer in [0usize, 39] {
        let pre = format!("vit.layers.{layer}.");
        let t = |s: &str| read(&index, &format!("{pre}{s}"));
        let tag = |s: &str| format!("block.{layer:02}.{s}");
        // LayerNorm with the F32 parameters against the oracle's ln1 (from the block input).
        let input = if layer == 0 { npy("embed.out") } else { npy("block.38.out") }.as_f64();
        let (g, b) = (to_f32(&t("input_layernorm.weight")), to_f32(&t("input_layernorm.bias")));
        let ln1 = npy(&tag("ln1")).as_f64();
        let mut ln = vec![0.0; sample.len() * HIDDEN];
        for (si, &r) in sample.iter().enumerate() {
            let x = &input[r * HIDDEN..(r + 1) * HIDDEN];
            let mu = x.iter().sum::<f64>() / HIDDEN as f64;
            let var = x.iter().map(|v| (v - mu) * (v - mu)).sum::<f64>() / HIDDEN as f64;
            let rs = 1.0 / (var + 1e-5).sqrt();
            for c in 0..HIDDEN {
                ln[si * HIDDEN + c] = (x[c] - mu) * rs * g[c] as f64 + b[c] as f64;
            }
        }
        let e = max_rel(&ln, &rows_of(&ln1, HIDDEN, &sample));
        assert!(e < 1e-12, "block {layer} ln1 from F32 parameters: max rel {e:e}");
        // q | k | v from the packed, padded weights against the oracle's q, k, v.
        let x = rows_of(&ln1, HIDDEN, &sample);
        let packed = linear(&x, sample.len(), HIDDEN, &w(&pack_qkv_weight(&t("self_attn.q_proj.weight"), &t("self_attn.k_proj.weight"), &t("self_attn.v_proj.weight"))), QKV_PAD,
                            &w(&pack_qkv_bias(&t("self_attn.q_proj.bias"), &t("self_attn.k_proj.bias"), &t("self_attn.v_proj.bias"))));
        for (part, name) in ["q", "k", "v"].into_iter().enumerate() {
            let plain = linear(&x, sample.len(), HIDDEN, &w(&t(&format!("self_attn.{name}_proj.weight"))), HIDDEN, &w(&t(&format!("self_attn.{name}_proj.bias"))));
            let mut got = vec![0.0; sample.len() * HIDDEN];
            for r in 0..sample.len() {
                for h in 0..HEADS {
                    for d in 0..HEAD_DIM_PAD {
                        let v = packed[r * QKV_PAD + part * ATTN_PAD + h * HEAD_DIM_PAD + d];
                        if d < HEAD_DIM {
                            got[r * HIDDEN + h * HEAD_DIM + d] = v;
                        } else {
                            assert_eq!(v, 0.0);
                        }
                    }
                }
            }
            assert!(got.iter().zip(&plain).all(|(a, b)| a.to_bits() == b.to_bits()), "block {layer} {name}: padded != unpadded");
            let e = max_rel(&got, &rows_of(&npy(&tag(name)).as_f64(), HIDDEN, &sample));
            assert!(e < 1e-12, "block {layer} {name}: max rel {e:e}");
        }
        // Attention over padded heads from the oracle's q, k, v against the oracle's attn.
        let (q, k, v) = (npy(&tag("q")).as_f64(), npy(&tag("k")).as_f64(), npy(&tag("v")).as_f64());
        let pad = |m: &[f64]| -> Vec<f64> {
            let mut o = vec![0.0; p * ATTN_PAD];
            for r in 0..p {
                for h in 0..HEADS {
                    o[r * ATTN_PAD + h * HEAD_DIM_PAD..r * ATTN_PAD + h * HEAD_DIM_PAD + HEAD_DIM].copy_from_slice(&m[r * HIDDEN + h * HEAD_DIM..r * HIDDEN + (h + 1) * HEAD_DIM]);
                }
            }
            o
        };
        let (qp, kp, vp) = (pad(&q), pad(&k), pad(&v));
        let scale = (HEAD_DIM as f64).powf(-0.5);
        let attn_truth = npy(&tag("attn")).as_f64();
        let few: Vec<usize> = sample.iter().take(6).cloned().collect();
        let mut got = vec![0.0; few.len() * HIDDEN];
        for h in 0..HEADS {
            let a_pad = attention_rows(&qp, &kp, &vp, p, &few, ATTN_PAD, h * HEAD_DIM_PAD, HEAD_DIM_PAD, scale);
            let a = attention_rows(&q, &k, &v, p, &few, HIDDEN, h * HEAD_DIM, HEAD_DIM, scale);
            for r in 0..few.len() {
                for d in 0..HEAD_DIM_PAD {
                    if d < HEAD_DIM {
                        assert_eq!(a_pad[r][d].to_bits(), a[r][d].to_bits(), "block {layer} attention head {h}");
                        got[r * HIDDEN + h * HEAD_DIM + d] = a_pad[r][d];
                    } else {
                        assert_eq!(a_pad[r][d], 0.0);
                    }
                }
            }
        }
        let e = max_rel(&got, &rows_of(&attn_truth, HIDDEN, &few));
        assert!(e < 1e-11, "block {layer} attn: max rel {e:e}");
        // o_proj over the padded input against the oracle's o_proj.
        let attn_rows = rows_of(&attn_truth, HIDDEN, &sample);
        let attn_pad: Vec<f64> = (0..sample.len())
            .flat_map(|r| (0..HEADS).flat_map(|h| { let mut v = attn_rows[r * HIDDEN + h * HEAD_DIM..r * HIDDEN + (h + 1) * HEAD_DIM].to_vec(); v.resize(HEAD_DIM_PAD, 0.0); v }).collect::<Vec<_>>())
            .collect();
        let wo = t("self_attn.o_proj.weight");
        let bo = w(&t("self_attn.o_proj.bias"));
        let o_pad = linear(&attn_pad, sample.len(), ATTN_PAD, &w(&pad_o_proj(&wo)), HIDDEN, &bo);
        let o = linear(&attn_rows, sample.len(), HIDDEN, &w(&wo), HIDDEN, &bo);
        assert!(o_pad.iter().zip(&o).all(|(a, b)| a.to_bits() == b.to_bits()), "block {layer} o_proj padded != unpadded");
        let e = max_rel(&o_pad, &rows_of(&npy(&tag("o_proj")).as_f64(), HIDDEN, &sample));
        assert!(e < 1e-12, "block {layer} o_proj: max rel {e:e}");
    }
}

#[test]
#[ignore = "needs HY4F_P6_CKPT and HY4F_P6_ORACLE"]
fn real_merger_conv_as_two_gemms_matches_the_oracle_truth() {
    let index = VitIndex::open(&ckpt()).unwrap();
    let (gh, gw) = (24usize, 32usize);
    let (cols0, k) = (gw / 2, 4 * HIDDEN);
    let rms = npy("merger.rmsnorm").as_f64();
    let conv1 = npy("merger.conv1").as_f64();
    let wr = reorder_merger_conv(&read(&index, "vit.perceive.proj.0.weight"));
    let bias = w(&read(&index, "vit.perceive.proj.0.bias"));
    let mut worst: f64 = 0.0;
    for (i, j) in [(0usize, 0usize), (3, 7), (11, 15), (gh / 2 - 1, 0)] {
        let token = i * cols0 + j;
        let scale = conv1[token * MERGER_HIDDEN..(token + 1) * MERGER_HIDDEN].iter().map(|x| x.abs()).fold(0.0, f64::max);
        for m in (0..MERGER_HIDDEN).step_by(97) {
            let mut s = bias[m];
            for ky in 0..2 {
                let start = ((2 * i + ky) * gw + 2 * j) * HIDDEN;
                let wrow = &wr[m * k + ky * 2 * HIDDEN..m * k + (ky + 1) * 2 * HIDDEN];
                s += rms[start..start + 2 * HIDDEN].iter().zip(wrow).map(|(x, &w)| x * bf16_to_f32(w) as f64).sum::<f64>();
            }
            worst = worst.max((s - conv1[token * MERGER_HIDDEN + m]).abs() / scale);
        }
    }
    assert!(worst < 1e-12, "merger conv1 as two GEMMs over the reordered weight: max rel {worst:e}");
}
