//! R1 S4a: `MiniMaxH3DiTModel.refine_prompt_embeds` (condition_proj + the 2-block token refiner + final
//! norm), op for op as SGLang 0.5.23 runs it on every rank (minimax_h3.py:1575-1630, 2564-2597):
//!   x = condition_proj(text)                 F.linear with bias -> cuBLASLt gemm_and_bias (bf16)
//!   per block:
//!     h = norm1(x)                           nn.RMSNorm(5376, eps 1e-5) -> ATen fused rms_norm
//!     qkv = qkv_proj(h)                      F.linear, rows reordered to [Q | K | V] at load
//!     qknorm(q, k) in place                  SGLang JIT fused_inplace_qknorm (half-warp, eps 1e-5)
//!     a = sdpa(q, k, v)                      cuDNN SDPA (non-causal, scale 128^-0.5), q/k/v as views of
//!                                            qkv in [b, s, h, d] (strides 2*21504, 21504, 128, 1), out
//!                                            [b, s, h, d] contiguous
//!     x = x + out_proj(a)                    F.linear, then torch add on bf16
//!     h = norm2(x)
//!     f = fc1(h)                             F.linear [L, 28672] = [gate | up]
//!     silu_and_mul in place                  SGLang JIT act_and_mul (rounding, reuse input)
//!     x = x + fc2(f[:, :14336])              F.linear on the strided view (ldx 28672), torch add
//!   out = final_norm(x)
//! The refiner has no RoPE, no AdaLN and no Ulysses exchange: each rank computes it whole.
//! English-only code.

pub const TEXT_DIM: usize = 5120; // Qwen3-VL-32B hidden (encoder output width)
pub const BLOCKS: usize = 2; // token_refiner_num_layers
pub const NORM_EPS: f32 = 1e-5; // norm_eps / final_norm_eps / qk_norm_eps

#[cfg(all(feature = "sgl-gate", feature = "nccl-a2a"))]
pub mod device {
    use super::*;
    use crate::sgl_r1::device::{off, ptr, upload};
    use crate::sgl_r1::{reorder_qkv_into, Checkpoint, DI, FFN, H, HEADS, HEAD_DIM, QKV};
    use mxh3_kernels::ops::{DeviceBuf, Ops};
    use mxh3_kernels::sgl::{aten, DevPtr, Mx, Sgl};
    use crate::sgl_mx::device::{self as mxd, MxA, MxW};

    /// R2 FP8 step 1 (IG_MXH3_MXFP8): condition_proj and the blocks' four linears, quantized.
    struct MxRefiner {
        mx: Mx,
        proj: MxW,
        blocks: Vec<[MxW; 4]>, // qkv, out_proj, fc1, fc2
        a_text: MxA,           // [max_rows, TEXT_DIM]
        a_h: MxA,              // [max_rows, H]
        a_attn: MxA,           // [max_rows, DI]
        a_act: MxA,            // [max_rows, FFN]
    }

    struct BlockW {
        norm1: DeviceBuf,
        qkv: DeviceBuf,
        q_norm: DeviceBuf,
        k_norm: DeviceBuf,
        out: DeviceBuf,
        norm2: DeviceBuf,
        fc1: DeviceBuf,
        fc2: DeviceBuf,
    }

    /// Weights and scratch for prompts of up to `max_rows` tokens.
    pub struct Refiner {
        proj_w: DeviceBuf,
        proj_b: DeviceBuf,
        blocks: Vec<BlockW>,
        final_norm: DeviceBuf,
        max_rows: usize,
        x: DeviceBuf,
        h: DeviceBuf,
        qkv: DeviceBuf,
        attn: DeviceBuf,
        proj: DeviceBuf,
        fc1: DeviceBuf,
        mx: Option<MxRefiner>,
    }

    /// Called after each op with (stage name, device buffer, byte offset, row bytes, rows, row stride bytes):
    /// the gate downloads and compares; the request path passes None.
    pub type Tap<'a> = &'a mut dyn FnMut(&str, &DeviceBuf, usize, usize, usize, usize) -> Result<(), String>;

    impl Refiner {
        pub fn load(ops: &Ops, ck: &Checkpoint, max_rows: usize) -> Result<Refiner, String> {
            Refiner::load_mx(ops, ck, max_rows, None)
        }

        /// `load` with SGLang's mxfp8 linears when `mx` is given (IG_MXH3_MXFP8): the bf16 weights of the
        /// quantized linears are quantized on the device and not kept.
        pub fn load_mx(ops: &Ops, ck: &Checkpoint, max_rows: usize, mx: Option<Mx>) -> Result<Refiner, String> {
            let buf = std::cell::RefCell::new(Vec::new()); // reused host staging (see Checkpoint::tensor_into)
            let mut qkv_buf = Vec::new();
            let up = |name: &str, numel: usize| -> Result<DeviceBuf, String> {
                let mut b = buf.borrow_mut();
                ck.tensor_into(name, "BF16", numel, &mut b)?;
                upload(ops, &b)
            };
            // A quantized linear keeps only its e4m3 weight + scales; the bf16 slot then holds one byte.
            let mut q: Vec<MxW> = Vec::new();
            let mut lin = |host: &[u8], n: usize, k: usize| -> Result<DeviceBuf, String> {
                match &mx {
                    Some(m) => {
                        q.push(MxW::from_host(ops, m, host, n, k)?);
                        ops.alloc(1)
                    }
                    None => upload(ops, host),
                }
            };
            let mut blocks = Vec::with_capacity(BLOCKS);
            for b in 0..BLOCKS {
                let pre = format!("token_refiner.blocks.{b}");
                let mut wt = |name: &str, n: usize, k: usize, reorder: bool| -> Result<DeviceBuf, String> {
                    let mut b = buf.borrow_mut();
                    ck.tensor_into(name, "BF16", n * k, &mut b)?;
                    if reorder {
                        reorder_qkv_into(&b, H, &mut qkv_buf);
                        lin(&qkv_buf, n, k)
                    } else {
                        lin(&b, n, k)
                    }
                };
                let qkv = wt(&format!("{pre}.attn.qkv_proj.weight"), QKV, H, true)?;
                let out = wt(&format!("{pre}.attn.out_proj.weight"), H, DI, false)?;
                let fc1 = wt(&format!("{pre}.mlp.fc1.weight"), 2 * FFN, H, false)?;
                let fc2 = wt(&format!("{pre}.mlp.fc2.weight"), H, FFN, false)?;
                blocks.push(BlockW {
                    norm1: up(&format!("{pre}.norm1.weight"), H)?,
                    qkv,
                    q_norm: up(&format!("{pre}.attn.q_norm.weight"), HEAD_DIM)?,
                    k_norm: up(&format!("{pre}.attn.k_norm.weight"), HEAD_DIM)?,
                    out,
                    norm2: up(&format!("{pre}.norm2.weight"), H)?,
                    fc1,
                    fc2,
                });
            }
            let proj_w = {
                let mut b = buf.borrow_mut();
                ck.tensor_into("condition_proj.weight", "BF16", H * TEXT_DIM, &mut b)?;
                lin(&b, H, TEXT_DIM)?
            };
            let m = max_rows.max(1);
            let mx = match mx {
                Some(handle) => {
                    // q order: per block qkv, out, fc1, fc2; then condition_proj
                    let proj = q.pop().ok_or("mx refiner: condition_proj")?;
                    let mut it = q.into_iter();
                    let mut bw = Vec::with_capacity(BLOCKS);
                    for _ in 0..BLOCKS {
                        let four: Vec<MxW> = it.by_ref().take(4).collect();
                        bw.push(<[MxW; 4]>::try_from(four).map_err(|_| "mx refiner: four linears per block")?);
                    }
                    Some(MxRefiner {
                        proj,
                        blocks: bw,
                        a_text: MxA::new(ops, m, TEXT_DIM)?,
                        a_h: MxA::new(ops, m, H)?,
                        a_attn: MxA::new(ops, m, DI)?,
                        a_act: MxA::new(ops, m, FFN)?,
                        mx: handle,
                    })
                }
                None => None,
            };
            Ok(Refiner {
                proj_w,
                proj_b: up("condition_proj.bias", H)?,
                final_norm: up("token_refiner.final_norm.weight", H)?,
                blocks,
                max_rows: m,
                x: ops.alloc_scratch(m * H * 2)?,
                h: ops.alloc_scratch(m * H * 2)?,
                qkv: ops.alloc_scratch(m * QKV * 2)?,
                attn: ops.alloc_scratch(m * DI * 2)?,
                proj: ops.alloc_scratch(m * H * 2)?,
                fc1: ops.alloc_scratch(m * 2 * FFN * 2)?,
                mx,
            })
        }

        /// text [rows, 5120] bf16 (device) -> out [rows, 5376] bf16 (device), on the ops stream.
        /// Returns the cuDNN plan names of the attention segments.
        pub fn run(&self, ops: &Ops, sgl: &Sgl, text: DevPtr, rows: usize, out: DevPtr, mut tap: Option<Tap>)
            -> Result<Vec<String>, String> {
            if rows == 0 || rows > self.max_rows {
                return Err(format!("refiner: {rows} rows (max {})", self.max_rows));
            }
            let s = ops.stream_ptr();
            let m = rows as i64;
            let (hs, row) = (H as i64, H * 2);
            let mut t = |name: &str, buf: &DeviceBuf, at: usize, bytes: usize, stride: usize| -> Result<(), String> {
                match tap.as_mut() {
                    Some(f) => f(name, buf, at, bytes, rows, stride),
                    None => Ok(()),
                }
            };
            match &self.mx {
                Some(x) => mxd::linear(&x.mx, s, ptr(&self.x), text, &x.a_text, &x.proj, ptr(&self.proj_b), rows)?,
                None => sgl.linear_bias(s, ptr(&self.x), text, ptr(&self.proj_w), ptr(&self.proj_b), m, hs,
                                        TEXT_DIM as i64, TEXT_DIM as i64)?,
            }
            t("ref.cp", &self.x, 0, row, row)?;
            let mut plans = Vec::new();
            let scale = (HEAD_DIM as f64).powf(-0.5) as f32;
            for (b, w) in self.blocks.iter().enumerate() {
                aten::rms_norm_bf16(s, ptr(&self.h), ptr(&self.x), ptr(&w.norm1), m, hs, NORM_EPS)?;
                t(&format!("b{b}.norm1"), &self.h, 0, row, row)?;
                match &self.mx {
                    Some(x) => mxd::linear(&x.mx, s, ptr(&self.qkv), ptr(&self.h), &x.a_h, &x.blocks[b][0], mxd::NULL,
                                           rows)?,
                    None => sgl.linear(s, ptr(&self.qkv), ptr(&self.h), ptr(&w.qkv), m, QKV as i64, hs, hs)?,
                }
                t(&format!("b{b}.qkv"), &self.qkv, 0, QKV * 2, QKV * 2)?;
                let (q, k, v) = (ptr(&self.qkv), off(&self.qkv, DI * 2), off(&self.qkv, 2 * DI * 2));
                sgl.qknorm(s, q, k, ptr(&w.q_norm), ptr(&w.k_norm), m, HEADS as i64, HEADS as i64, QKV as i64,
                           QKV as i64, NORM_EPS)?;
                t(&format!("b{b}.qn_q"), &self.qkv, 0, DI * 2, QKV * 2)?;
                t(&format!("b{b}.qn_k"), &self.qkv, DI * 2, DI * 2, QKV * 2)?;
                // [b, h, s, d] views: q/k/v rows of qkv, output [b, s, h, d] contiguous
                let dims = [1, HEADS as i64, m, HEAD_DIM as i64];
                let qs = [m * QKV as i64, HEAD_DIM as i64, QKV as i64, 1];
                let os = [m * DI as i64, HEAD_DIM as i64, DI as i64, 1];
                plans.push(sgl.sdpa_bf16(s, q, k, v, ptr(&self.attn), dims, qs, os, scale)?);
                t(&format!("b{b}.sdpa"), &self.attn, 0, DI * 2, DI * 2)?;
                match &self.mx {
                    Some(x) => mxd::linear(&x.mx, s, ptr(&self.proj), ptr(&self.attn), &x.a_attn, &x.blocks[b][1],
                                           mxd::NULL, rows)?,
                    None => sgl.linear(s, ptr(&self.proj), ptr(&self.attn), ptr(&w.out), m, hs, DI as i64, DI as i64)?,
                }
                t(&format!("b{b}.out_proj"), &self.proj, 0, row, row)?;
                aten::add_bf16(s, ptr(&self.x), ptr(&self.x), ptr(&self.proj), m * hs)?;
                t(&format!("b{b}.res1"), &self.x, 0, row, row)?;
                aten::rms_norm_bf16(s, ptr(&self.h), ptr(&self.x), ptr(&w.norm2), m, hs, NORM_EPS)?;
                t(&format!("b{b}.norm2"), &self.h, 0, row, row)?;
                match &self.mx {
                    Some(x) => mxd::linear(&x.mx, s, ptr(&self.fc1), ptr(&self.h), &x.a_h, &x.blocks[b][2], mxd::NULL,
                                           rows)?,
                    None => sgl.linear(s, ptr(&self.fc1), ptr(&self.h), ptr(&w.fc1), m, (2 * FFN) as i64, hs, hs)?,
                }
                t(&format!("b{b}.fc1"), &self.fc1, 0, 2 * FFN * 2, 2 * FFN * 2)?;
                match &self.mx {
                    // MiniMaxH3MLP.forward: fc2(silu_mul_mxfp8(fc1 out)); no bf16 activation exists to tap
                    Some(x) => {
                        x.mx.silu_mul(s, ptr(&self.fc1), x.a_act.q(), x.a_act.s(), m, FFN as i64, (2 * FFN) as i64)?;
                        mxd::gemm(&x.mx, s, ptr(&self.proj), &x.a_act, &x.blocks[b][3], mxd::NULL, rows)?;
                    }
                    None => {
                        sgl.silu_and_mul_inplace(s, ptr(&self.fc1), m, FFN as i64)?;
                        t(&format!("b{b}.act"), &self.fc1, 0, FFN * 2, 2 * FFN * 2)?;
                        sgl.linear(s, ptr(&self.proj), ptr(&self.fc1), ptr(&w.fc2), m, hs, FFN as i64,
                                   (2 * FFN) as i64)?;
                    }
                }
                t(&format!("b{b}.fc2"), &self.proj, 0, row, row)?;
                aten::add_bf16(s, ptr(&self.x), ptr(&self.x), ptr(&self.proj), m * hs)?;
                t(&format!("b{b}.out"), &self.x, 0, row, row)?;
            }
            aten::rms_norm_bf16(s, out, ptr(&self.x), ptr(&self.final_norm), m, hs, NORM_EPS)?;
            Ok(plans)
        }
    }
}
