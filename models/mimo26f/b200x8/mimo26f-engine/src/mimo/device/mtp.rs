//! The three MTP draft heads of MiMo-V2.6-Flash on one rank, as SGLang 0.5.23's multi-layer EAGLE runs them
//! (`srt/speculative/multi_layer_eagle_worker_v2.py` `MultiLayerEagleDraftWorker`, `srt/models/mimo_v2_nextn.py`
//! `MiMoV2MTP`), with the draft KV pages each head writes and reads.
//!
//! Head `k` is its own draft runner: the checkpoint's `model.mtp.layers.{k}.` tensors (the loader keeps that
//! layer only and maps it to layer 0), the target's embedding and LM head. The heads are not chained: each one
//! gets the target's hidden states of the extend (`spec_info.hidden_states`, the target's last hidden before its
//! final norm) and the input ids the worker rotated for it. One head's forward over `T` rows:
//!
//! ```text
//! e   = embed_tokens(ids.clamp(0, V - 1))             row gather
//! x   = eh_proj(cat(enorm(e), hnorm(h_target)))      RMSNorm x2, cat, nn.Linear (torch's F.linear, cuBLAS)
//! a   = input_layernorm(x); residual = x             RMSNorm (the first layer of a model)
//! qkv = qkv_proj(a)                                   FP8 block linear (DeepGEMM)
//! o   = o_proj(attention(qkv))                        sliding-window attention with its sink, the head's pool
//! o, residual = post_attention_layernorm(o, residual) fused add + RMSNorm
//! m   = down(silu_and_mul(gate_up(o)))                dense FFN at TP 1 (FP8 block linears)
//! m, residual = final_layernorm(m, residual)          fused add + RMSNorm (residual: the hidden before norm)
//! logits = lm_head(m[last row of each request])       torch.matmul in bf16, widened to fp32
//! probs = softmax(logits); p, index = max(probs, -1, keepdim=True)
//! ```
//!
//! The attention is the target's sliding-window attention (64 query heads over 8 KV heads, head dim 192 / 128,
//! RoPE theta 1e4, `v * 0.707`, window (128, 0), the head's sink, FA4 through the head's page table). eh_proj is
//! a plain `nn.Linear`, not a SGLang linear, so it always goes through cuBLAS with the path the competitor's
//! torch takes for that expression (`F.linear` of `[T, 8192]` by `[4096, 8192]`, the o_proj arm's expression);
//! o_proj itself follows the target's rule (the TGV GEMM up to 16 rows, cuBLAS above).
//!
//! Each head owns a KV pool of the sliding-window geometry, zeroed when it is made (the competitor's pools are
//! `torch.zeros`); a request's draft keys live at the slots its page table names. Placement changes no value:
//! every kernel reads a pool through the page table and `seqused_k`.

use super::backend::{rmsnorm_args, upload_bf16, upload_linear, upload_weight, DeviceAct, DeviceLayer0, DeviceLinear, Launch, PAGE, RMS_EPS_ARG};
use super::s2::Arms;
use super::s5::{attention_on, AttnIn, AttnPool, HostMeta};
use super::{BlasOut, BlasPath, DevPtr, Device, Entry};
use crate::mimo::checkpoint::Checkpoint;
use crate::mimo::layer0::{AttnShape, DENSE_INTER, HIDDEN, QK_DIM, Q_HEADS, SWA_KEYS, VOCAB, V_DIM};
use crate::mimo::load::{load_dense_down, load_dense_gate_up, load_qkv, QkvLayout, Ue8m0Linear};
use crate::weights::safetensors::Dtype;
use crate::{Error, Result};

/// The draft heads (`num_nextn_predict_layers`, EAGLE steps 3).
pub const MTP_HEADS: usize = 3;

fn err(m: impl Into<String>) -> Error {
    Error::new(format!("mtp: {}", m.into()))
}

/// The attention shape of every MTP head: sliding window with its sink (the competitor's `MiMoV2MTPLayer`
/// always builds the sliding-window attention).
pub fn head_shape(head: usize) -> AttnShape {
    AttnShape { layer: crate::mimo::device::s2::LAYERS + head, kv_heads: 8, rope_theta: 1e4, window_keys: Some(SWA_KEYS), sink: true }
}

/// Bytes of one slot of a head's pool: (k, v).
pub fn slot_bytes() -> (usize, usize) {
    (8 * QK_DIM * 2, 8 * V_DIM * 2)
}

/// One head's weights after the load transforms (host copies).
pub struct HostMtpHead {
    pub head: usize,
    pub enorm: Vec<u16>,
    pub hnorm: Vec<u16>,
    /// bf16 `[4096, 8192]`.
    pub eh_proj: Vec<u8>,
    pub input_ln: Vec<u16>,
    /// The checkpoint's `pre_mlp_layernorm` (SGLang's `post_attention_layernorm`).
    pub post_ln: Vec<u16>,
    pub final_ln: Vec<u16>,
    pub qkv: Ue8m0Linear,
    /// bf16 `[4096, 8192]`.
    pub o_proj: Vec<u8>,
    /// bf16 `[64]`.
    pub sink: Vec<u16>,
    pub gate_up: Ue8m0Linear,
    pub down: Ue8m0Linear,
}

impl HostMtpHead {
    /// Head `head`'s tensors (`model.mtp.layers.{head}.`): the qkv resolved with the sliding-window shard
    /// geometry, the dense FFN at TP 1, as the competitor's loader leaves them.
    pub fn load(ck: &Checkpoint, head: usize) -> Result<Self> {
        if head >= MTP_HEADS {
            return Err(err(format!("head {head} of {MTP_HEADS}")));
        }
        let p = format!("model.mtp.layers.{head}");
        let h = HIDDEN as u64;
        let norm = |name: &str| ck.bf16(&format!("{p}.{name}.weight"), &[h]);
        let shape = head_shape(head);
        let qkv = load_qkv(&ck.fp8(&format!("{p}.self_attn.qkv_proj"), shape.qkv_rows(), HIDDEN)?, QkvLayout::SWA);
        let gate = ck.fp8(&format!("{p}.mlp.gate_proj"), DENSE_INTER, HIDDEN)?;
        let up = ck.fp8(&format!("{p}.mlp.up_proj"), DENSE_INTER, HIDDEN)?;
        let gate_up = load_dense_gate_up(&gate, &up);
        drop((gate, up));
        let down = load_dense_down(&ck.fp8(&format!("{p}.mlp.down_proj"), HIDDEN, DENSE_INTER)?);
        Ok(Self {
            head,
            enorm: norm("enorm")?,
            hnorm: norm("hnorm")?,
            eh_proj: ck.bytes(&format!("{p}.eh_proj.weight"), Dtype::BF16, &[h, 2 * h])?,
            input_ln: norm("input_layernorm")?,
            post_ln: norm("pre_mlp_layernorm")?,
            final_ln: norm("final_layernorm")?,
            qkv,
            o_proj: ck.bytes(&format!("{p}.self_attn.o_proj.weight"), Dtype::BF16, &[h, (Q_HEADS * V_DIM) as u64])?,
            sink: ck.bf16(&format!("{p}.self_attn.attention_sink_bias"), &[Q_HEADS as u64])?,
            gate_up,
            down,
        })
    }
}

/// One head on the device.
struct MtpHead {
    enorm: DevPtr,
    hnorm: DevPtr,
    eh_proj: DevPtr,
    input_ln: DevPtr,
    post_ln: DevPtr,
    final_ln: DevPtr,
    qkv: DeviceLinear,
    o_proj: DevPtr,
    sink: DevPtr,
    gate_up: DeviceLinear,
    down: DeviceLinear,
    k_pool: DevPtr,
    v_pool: DevPtr,
}

/// What a head's forward reads besides its own weights: the sliding-window RoPE table (bf16 `[rows, 64]`,
/// theta 1e4, the target's), the target's LM head (bf16 `[VOCAB, 4096]`) and the cuBLAS arms (`o_proj` for
/// eh_proj at every row count and o_proj above 16 rows, `lm_head` at the request count).
pub struct HeadEnv<'e> {
    pub swa_rope: DevPtr,
    pub swa_rope_rows: usize,
    pub lm_head: DevPtr,
    pub arms: &'e Arms,
}

/// The target's tables a head reads, on the device.
#[derive(Clone, Copy, Debug)]
pub struct HeadTables {
    pub swa_rope: DevPtr,
    pub swa_rope_rows: usize,
    pub lm_head: DevPtr,
}

impl HeadTables {
    /// Uploads the sliding-window RoPE table (bf16 `[rows, 64]`) and the checkpoint's LM head.
    pub fn upload<D: Device>(dev: &mut D, ck: &Checkpoint, swa_rope: &[u16]) -> Result<Self> {
        if swa_rope.is_empty() || !swa_rope.len().is_multiple_of(64) {
            return Err(err("the RoPE table must be [rows, 64] bf16"));
        }
        let rope = upload_bf16(dev, swa_rope)?;
        let head = ck.bytes("lm_head.weight", Dtype::BF16, &[VOCAB as u64, HIDDEN as u64])?;
        let lm_head = upload_weight(dev, &head)?;
        Ok(Self { swa_rope: rope, swa_rope_rows: swa_rope.len() / 64, lm_head })
    }

    pub fn env<'e>(&self, arms: &'e Arms) -> HeadEnv<'e> {
        HeadEnv { swa_rope: self.swa_rope, swa_rope_rows: self.swa_rope_rows, lm_head: self.lm_head, arms }
    }
}

/// A tensor a forward shows its recorder: `rows` rows of `cols` elements of `elem` bytes, `pitch` elements apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Site {
    pub ptr: DevPtr,
    pub rows: usize,
    pub cols: usize,
    pub elem: usize,
    pub pitch: usize,
}

impl Site {
    fn bf16(x: &DeviceAct) -> Site {
        Site { ptr: x.ptr, rows: x.rows, cols: x.cols, elem: 2, pitch: x.cols }
    }
}

/// The device results of one head's forward (valid until the caller releases the step's memory).
#[derive(Clone, Copy, Debug)]
pub struct HeadOut {
    /// The requests' logits rows, bf16 `[requests, VOCAB]`, and widened, fp32.
    pub logits: DevPtr,
    pub logits_f32: DevPtr,
    /// `softmax(logits)`, fp32 `[requests, VOCAB]`; its maximum per row, fp32 `[requests]`, and the index,
    /// int64 `[requests]` (the draft token).
    pub probs: DevPtr,
    pub p: DevPtr,
    pub index: DevPtr,
    /// Every row after the final norm, and the hidden before it (the residual sum), bf16 `[rows, 4096]`.
    pub hidden: DeviceAct,
    pub before_norm: DeviceAct,
    pub requests: usize,
}

/// The three heads and their draft pools.
pub struct MtpHeads {
    heads: Vec<MtpHead>,
    pool_pages: usize,
}

impl MtpHeads {
    /// No head yet; each head's pool will hold `pool_pages` pages of 128 slots (page 0 reserved).
    pub fn new(pool_pages: usize) -> Result<Self> {
        if pool_pages < 2 {
            return Err(err("a draft pool needs the reserved page and at least one more"));
        }
        Ok(Self { heads: Vec::new(), pool_pages })
    }

    pub fn pool_pages(&self) -> usize {
        self.pool_pages
    }

    pub fn heads(&self) -> usize {
        self.heads.len()
    }

    /// Uploads one head (heads in order 0, 1, 2) and makes its zeroed draft pool; returns the pool's bytes.
    pub fn upload<D: Device>(&mut self, dev: &mut D, h: &HostMtpHead) -> Result<usize> {
        if h.head != self.heads.len() {
            return Err(err(format!("head {} uploaded out of order", h.head)));
        }
        let slots = self.pool_pages * PAGE;
        let (kb, vb) = slot_bytes();
        let (k_pool, v_pool) = (dev.alloc_weight(slots * kb)?, dev.alloc_weight(slots * vb)?);
        dev.memset_zero(k_pool, slots * kb)?;
        dev.memset_zero(v_pool, slots * vb)?;
        self.heads.push(MtpHead {
            enorm: upload_bf16(dev, &h.enorm)?,
            hnorm: upload_bf16(dev, &h.hnorm)?,
            eh_proj: upload_weight(dev, &h.eh_proj)?,
            input_ln: upload_bf16(dev, &h.input_ln)?,
            post_ln: upload_bf16(dev, &h.post_ln)?,
            final_ln: upload_bf16(dev, &h.final_ln)?,
            qkv: upload_linear(dev, &h.qkv)?,
            o_proj: upload_weight(dev, &h.o_proj)?,
            sink: upload_bf16(dev, &h.sink)?,
            gate_up: upload_linear(dev, &h.gate_up)?,
            down: upload_linear(dev, &h.down)?,
            k_pool,
            v_pool,
        });
        Ok(slots * (kb + vb))
    }

    /// Head `head`'s draft pool `(k, v)`.
    pub fn pool(&self, head: usize) -> Result<(DevPtr, DevPtr)> {
        let h = self.heads.get(head).ok_or_else(|| err(format!("head {head} is not loaded")))?;
        Ok((h.k_pool, h.v_pool))
    }

    /// Zeroes pages 1..`pages` of head `head`'s pool (keys and values), before a forward places its requests
    /// there: what an earlier forward left in them is not read as another request's keys.
    pub fn zero_pages<D: Device>(&self, dev: &mut D, head: usize, pages: usize) -> Result<()> {
        if pages > self.pool_pages {
            return Err(err(format!("{pages} pages of a pool of {}", self.pool_pages)));
        }
        let (kp, vp) = self.pool(head)?;
        let (kb, vb) = slot_bytes();
        if pages > 1 {
            dev.memset_zero(kp + (PAGE * kb) as u64, (pages - 1) * PAGE * kb)?;
            dev.memset_zero(vp + (PAGE * vb) as u64, (pages - 1) * PAGE * vb)?;
        }
        Ok(())
    }

    /// Writes key and value rows (bf16 `[n, 8, 192]` and `[n, 8, 128]`, `n = slots.len()`) into head `head`'s
    /// pool at `slots` (the draft keys an earlier forward left there).
    pub fn write_kv<D: Device>(&self, dev: &mut D, head: usize, slots: &[i64], k: &[u8], v: &[u8]) -> Result<()> {
        let (kb, vb) = slot_bytes();
        if k.len() != slots.len() * kb || v.len() != slots.len() * vb {
            return Err(err("key or value rows disagree with the slots"));
        }
        let (kp, vp) = self.pool(head)?;
        let limit = (self.pool_pages * PAGE) as i64;
        let mut i = 0;
        while i < slots.len() {
            // One upload per run of consecutive slots.
            let mut j = i + 1;
            while j < slots.len() && slots[j] == slots[j - 1] + 1 {
                j += 1;
            }
            if slots[i] < PAGE as i64 || slots[j - 1] >= limit {
                return Err(err(format!("slots {}..={} outside the pool's pages 1..{}", slots[i], slots[j - 1], self.pool_pages)));
            }
            let s = slots[i] as usize;
            dev.upload(kp + (s * kb) as u64, &k[i * kb..j * kb])?;
            dev.upload(vp + (s * vb) as u64, &v[i * vb..j * vb])?;
            i = j;
        }
        Ok(())
    }

    /// Head `head`'s forward over one draft extend of a batch: `ids` the rows' input ids (rotated by the
    /// worker), `h_target` the target's hidden states of the same rows (bf16 `[rows, 4096]` on the device),
    /// `meta` the rows' positions and the head pool's slots and page table (one piece per request, the
    /// request's rows contiguous, in order). The logits are taken at each request's last row. `rec` sees every
    /// site by the competitor dump's name (`enorm.x`, `attn_in.out`, `attn.q`, `ffn_in.residual`,
    /// `final.res_out`, `logits`, `top1.index`, ...) before the next launch can change the tensor.
    pub fn forward<'a, D: Device>(
        &self,
        l0: &mut DeviceLayer0<'a, D>,
        head: usize,
        ids: &[i64],
        h_target: DevPtr,
        meta: &HostMeta,
        env: &HeadEnv,
        rec: Option<&mut dyn FnMut(&mut DeviceLayer0<'a, D>, &str, Site) -> Result<()>>,
    ) -> Result<HeadOut> {
        self.forward_picked(l0, head, ids, h_target, meta, env, None, rec)
    }

    /// Head `head`'s layer over `t` rows from the embedding's output `emb` (bf16 `[t, 4096]`): enorm, hnorm of
    /// `h_target`, the cat, eh_proj, the decoder layer and the final norm, with the attention inputs `a`. Returns
    /// the final norm's output and the hidden before it. `site` sees every site as in [`MtpHeads::forward`].
    #[allow(clippy::too_many_arguments)]
    fn layer<'a, D: Device>(
        &self,
        l0: &mut DeviceLayer0<'a, D>,
        head: usize,
        emb: DeviceAct,
        h_target: DevPtr,
        a: &AttnIn,
        env: &HeadEnv,
        recording: bool,
        site: &mut dyn FnMut(&mut DeviceLayer0<'a, D>, &str, Site) -> Result<()>,
    ) -> Result<(DeviceAct, DeviceAct)> {
        let w = self.heads.get(head).ok_or_else(|| err(format!("head {head} is not loaded")))?;
        let t = emb.rows;
        site(l0, "enorm.x", Site::bf16(&emb))?;
        let e = rmsnorm(l0, &emb, w.enorm)?;
        site(l0, "enorm.out", Site::bf16(&e))?;
        let ht = DeviceAct { ptr: h_target, rows: t, cols: HIDDEN };
        let h = rmsnorm(l0, &ht, w.hnorm)?;
        site(l0, "hnorm.out", Site::bf16(&h))?;
        // torch.cat((e, h), dim=-1): two strided copies into a new [rows, 8192] tensor.
        let cat = l0.act(t, 2 * HIDDEN)?;
        l0.dev.copy_2d(cat.ptr, 4 * HIDDEN, e.ptr, 2 * HIDDEN, 2 * HIDDEN, t)?;
        l0.dev.copy_2d(cat.ptr + (2 * HIDDEN) as u64, 4 * HIDDEN, h.ptr, 2 * HIDDEN, 2 * HIDDEN, t)?;
        l0.launches.push(Launch { op: "cat", detail: "copy".into() });
        let eh_path = env.arms.get("o_proj", t)?;
        let x = DeviceAct { ptr: l0.blas_linear("eh_proj", cat.ptr, t, 2 * HIDDEN, w.eh_proj, HIDDEN, eh_path, BlasOut::Bf16)?, rows: t, cols: HIDDEN };
        // The layer: input_layernorm with no residual yet (residual = x), attention, the fused norms, the FFN.
        site(l0, "attn_in.x", Site::bf16(&x))?;
        let normed = rmsnorm(l0, &x, w.input_ln)?;
        site(l0, "attn_in.out", Site::bf16(&normed))?;
        let residual = crate::mimo::layer0::Layer0Ops::copy(l0, &x)?;
        let qkv = l0.fp8_linear_on(&normed, w.qkv)?;
        let shape = head_shape(head);
        let pool = AttnPool { k: w.k_pool, v: w.v_pool, pages: self.pool_pages, sink: Some(w.sink), rope: env.swa_rope, rope_rows: env.swa_rope_rows };
        let (attn, _) = attention_on(l0, &qkv, a, &shape, pool, a.slots, a.table)?;
        if recording {
            // q and k after RoPE are qkv's own columns; v * 0.707 is made again by the same kernel from the
            // same columns, which is what the KV store received.
            let pitch = shape.qkv_rows();
            site(l0, "attn.q", Site { ptr: qkv.ptr, rows: t, cols: Q_HEADS * QK_DIM, elem: 2, pitch })?;
            site(l0, "attn.k", Site { ptr: qkv.ptr + (Q_HEADS * QK_DIM * 2) as u64, rows: t, cols: 8 * QK_DIM, elem: 2, pitch })?;
            let v = l0.act(t, 8 * V_DIM)?;
            l0.dev.v_scale(qkv.ptr + ((Q_HEADS * QK_DIM + 8 * QK_DIM) * 2) as u64, pitch, v.ptr, t, 8 * V_DIM)?;
            site(l0, "attn.v", Site::bf16(&v))?;
        }
        site(l0, "attn.out", Site::bf16(&attn))?;
        let o_path = if t <= 16 { BlasPath::GemmEx } else { env.arms.get("o_proj", t)? };
        let o = l0.oproj_on(&attn, w.o_proj, o_path)?;
        site(l0, "ffn_in.x", Site::bf16(&o))?;
        site(l0, "ffn_in.residual", Site::bf16(&residual))?;
        l0.fused_add_rmsnorm_on(&o, &residual, w.post_ln)?;
        site(l0, "ffn_in.out", Site::bf16(&o))?;
        site(l0, "ffn_in.res_out", Site::bf16(&residual))?;
        let gu = l0.fp8_linear_on(&o, w.gate_up)?;
        let act = crate::mimo::layer0::Layer0Ops::silu_and_mul(l0, &gu)?;
        let m = l0.fp8_linear_on(&act, w.down)?;
        site(l0, "final.x", Site::bf16(&m))?;
        site(l0, "final.residual", Site::bf16(&residual))?;
        l0.fused_add_rmsnorm_on(&m, &residual, w.final_ln)?;
        site(l0, "final.out", Site::bf16(&m))?;
        site(l0, "final.res_out", Site::bf16(&residual))?;
        Ok((m, residual))
    }

    /// [`MtpHeads::forward`] with the logits taken at the rows `pick` names, one per request and inside it,
    /// instead of each request's last row (SGLang's `select_index` of the decode draft extend: the request's
    /// last accepted row).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_picked<'a, D: Device>(
        &self,
        l0: &mut DeviceLayer0<'a, D>,
        head: usize,
        ids: &[i64],
        h_target: DevPtr,
        meta: &HostMeta,
        env: &HeadEnv,
        pick: Option<&[usize]>,
        mut rec: Option<&mut dyn FnMut(&mut DeviceLayer0<'a, D>, &str, Site) -> Result<()>>,
    ) -> Result<HeadOut> {
        if head >= self.heads.len() {
            return Err(err(format!("head {head} is not loaded")));
        }
        let t = ids.len();
        if t == 0 || meta.positions.len() != t || meta.slots.len() != t || meta.cu.last().copied() != Some(t as i32) {
            return Err(err("ids, positions, slots and the query lengths disagree"));
        }
        let rows: Vec<usize> = match pick {
            None => meta.cu.windows(2).map(|c| c[1] as usize - 1).collect(),
            Some(p) => {
                if p.len() != meta.seqused.len() || p.iter().zip(meta.cu.windows(2)).any(|(&r, c)| r < c[0] as usize || r >= c[1] as usize) {
                    return Err(err("a picked row outside its request's rows"));
                }
                p.to_vec()
            }
        };
        if meta.swa.is_some() {
            return Err(err("a head's pool is one pool: no separate sliding-window placement"));
        }
        if meta.positions.iter().any(|&p| p < 0 || p as usize >= env.swa_rope_rows) {
            return Err(err("a position is outside the sliding-window RoPE table"));
        }
        let limit = (self.pool_pages * PAGE) as i64;
        if meta.slots.iter().any(|&s| s < PAGE as i64 || s >= limit) || meta.table.iter().any(|&p| p < 0 || p as usize >= self.pool_pages) {
            return Err(err("a slot or page outside the head's pool"));
        }
        let recording = rec.is_some();
        let mut site = |l0: &mut DeviceLayer0<'a, D>, name: &str, s: Site| -> Result<()> {
            match rec.as_mut() {
                Some(r) => r(l0, name, s),
                None => Ok(()),
            }
        };
        let a = AttnIn {
            batch: meta.seqused.len(),
            max_q: meta.max_q,
            pos: l0.upload_i64(&meta.positions)?,
            slots: l0.upload_i64(&meta.slots)?,
            cu: l0.upload_i32(&meta.cu)?,
            seqused: l0.upload_i32(&meta.seqused)?,
            table: l0.upload_i32(&meta.table)?,
            width: meta.width,
            swa: None,
            fused: false,
        };
        // embed_tokens(input_ids.clamp(0, vocab - 1)).
        let clamped: Vec<i64> = ids.iter().map(|&i| i.clamp(0, VOCAB as i64 - 1)).collect();
        let emb = crate::mimo::layer0::Layer0Ops::embed(l0, &clamped)?;
        let (m, residual) = self.layer(l0, head, emb, h_target, &a, env, recording, &mut site)?;
        // The logits of each request's last (or picked) row: hidden_states[last_index] (a new contiguous
        // tensor), then torch.matmul with the LM head in bf16, then `.float()`.
        let requests = meta.seqused.len();
        let last = l0.act(requests, HIDDEN)?;
        for (i, &row) in rows.iter().enumerate() {
            l0.dev.copy_2d(last.ptr + (i * HIDDEN * 2) as u64, HIDDEN * 2, m.ptr + (row * HIDDEN * 2) as u64, HIDDEN * 2, HIDDEN * 2, 1)?;
        }
        let lm_path = env.arms.get("lm_head", requests)?;
        let logits = l0.blas_linear("lm_head", last.ptr, requests, HIDDEN, env.lm_head, VOCAB, lm_path, BlasOut::Bf16)?;
        let logits_f32 = l0.dev.alloc(requests * VOCAB * 4)?;
        l0.dev.widen_bf16(logits, logits_f32, requests * VOCAB)?;
        l0.launches.push(Launch { op: "logits_float", detail: "widen".into() });
        site(l0, "logits", Site { ptr: logits_f32, rows: requests, cols: VOCAB, elem: 4, pitch: VOCAB })?;
        let probs = l0.dev.alloc(requests * VOCAB * 4)?;
        let p = l0.dev.alloc(requests * 4)?;
        let index = l0.dev.alloc(requests * 8)?;
        l0.dev.draft_top1(logits_f32, requests, VOCAB, probs, p, index)?;
        l0.launches.push(Launch { op: "draft_top1", detail: "shim softmax + max".into() });
        site(l0, "top1.probs", Site { ptr: probs, rows: requests, cols: VOCAB, elem: 4, pitch: VOCAB })?;
        site(l0, "top1.p", Site { ptr: p, rows: requests, cols: 1, elem: 4, pitch: 1 })?;
        site(l0, "top1.index", Site { ptr: index, rows: requests, cols: 1, elem: 8, pitch: 1 })?;
        Ok(HeadOut { logits, logits_f32, probs, p, index, hidden: m, before_norm: residual, requests })
    }

    /// Head `head`'s step inside the draft-extend graph after a verify (the competitor's single-graph runner,
    /// whose logits processor keeps every row under the DP gathered buffer): `ids` int64 `[a.batch * a.max_q]` on
    /// the device (rotated in place between heads), `h_target` the verify's hidden rows, `a` the graph's static
    /// attention inputs over the head's pool. The embedding is torch's on the device ids (`embedding` the target's
    /// bf16 `[VOCAB, 4096]` table), the LM head runs over every row and `.float()` widens it, then each request's
    /// draft token is taken at the row `select` names (int64 `[a.batch]`): `index` (int64 `[a.batch]`) gets it.
    /// Every launch may be captured (the torch ops inside the torch capture pool).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::mimo::device) fn forward_graph<'a, D: Device>(
        &self,
        l0: &mut DeviceLayer0<'a, D>,
        head: usize,
        ids: DevPtr,
        h_target: DevPtr,
        a: &AttnIn,
        env: &HeadEnv,
        embedding: DevPtr,
        select: DevPtr,
        index: DevPtr,
    ) -> Result<()> {
        let requests = a.batch;
        let rows = requests * a.max_q;
        if requests == 0 || a.swa.is_some() || a.fused {
            return Err(err("a draft graph step needs requests and the head pool's own attention inputs"));
        }
        let clamped = l0.dev.alloc(rows * 8)?;
        let emb = l0.act(rows, HIDDEN)?;
        l0.dev.embed_rows(embedding, VOCAB, ids, rows, clamped, emb.ptr)?;
        l0.launches.push(Launch { op: "embed", detail: "torch clamp + index_select".into() });
        let mut none = |_: &mut DeviceLayer0<'a, D>, _: &str, _: Site| -> Result<()> { Ok(()) };
        let (m, _) = self.layer(l0, head, emb, h_target, a, env, false, &mut none)?;
        let lm_path = env.arms.get("lm_head", rows)?;
        let logits = l0.blas_linear("lm_head", m.ptr, rows, HIDDEN, env.lm_head, VOCAB, lm_path, BlasOut::Bf16)?;
        let logits_f32 = l0.dev.alloc(rows * VOCAB * 4)?;
        l0.dev.widen_bf16(logits, logits_f32, rows * VOCAB)?;
        l0.launches.push(Launch { op: "logits_float", detail: "widen".into() });
        let picked = l0.dev.alloc(requests * VOCAB * 4)?;
        let probs = l0.dev.alloc(requests * VOCAB * 4)?;
        let p = l0.dev.alloc(requests * 4)?;
        l0.dev.draft_top1_rows(logits_f32, rows, VOCAB, select, requests, picked, probs, p, index)?;
        l0.launches.push(Launch { op: "draft_top1", detail: "shim index + softmax + max".into() });
        Ok(())
    }
}

/// RMSNorm of `x` with weight `w` into a new tensor (SGLang's `RMSNorm.forward` with no residual).
fn rmsnorm<D: Device>(l0: &mut DeviceLayer0<'_, D>, x: &DeviceAct, w: DevPtr) -> Result<DeviceAct> {
    let y = l0.act(x.rows, x.cols)?;
    l0.call("rmsnorm", Entry::RmsNorm, rmsnorm_args(&x.view(), w, &y.view(), RMS_EPS_ARG))?;
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_head_is_a_sliding_window_layer_with_a_sink() {
        for k in 0..MTP_HEADS {
            let s = head_shape(k);
            assert_eq!((s.kv_heads, s.window_keys, s.sink, s.qkv_rows()), (8, Some(129), true, 64 * 192 + 8 * (192 + 128)));
            assert_eq!(s.qkv_layout(), QkvLayout::SWA);
        }
        assert_eq!(slot_bytes(), (8 * 192 * 2, 8 * 128 * 2));
    }

    fn one_head(dev: &mut crate::mimo::device::fake::FakeDevice, pages: usize) -> MtpHeads {
        let (kb, vb) = slot_bytes();
        let slots = pages * PAGE;
        let (k_pool, v_pool) = (dev.alloc(slots * kb).unwrap(), dev.alloc(slots * vb).unwrap());
        dev.memset_zero(k_pool, slots * kb).unwrap();
        dev.memset_zero(v_pool, slots * vb).unwrap();
        let lin = DeviceLinear { weight: 0, scales: 0, n: 0, k: 0 };
        let head = MtpHead {
            enorm: 0,
            hnorm: 0,
            eh_proj: 0,
            input_ln: 0,
            post_ln: 0,
            final_ln: 0,
            qkv: lin,
            o_proj: 0,
            sink: 0,
            gate_up: lin,
            down: lin,
            k_pool,
            v_pool,
        };
        MtpHeads { heads: vec![head], pool_pages: pages }
    }

    /// Key and value rows land at their slots (one upload per run of consecutive slots); every other slot
    /// stays zero; slots in the reserved page or past the pool and rows that disagree with the slots are refused.
    #[test]
    fn injected_draft_keys_land_at_their_slots() {
        let mut dev = crate::mimo::device::fake::FakeDevice::new();
        let heads = one_head(&mut dev, 3);
        let (kb, vb) = slot_bytes();
        let slots = [128i64, 129, 130, 260];
        let k: Vec<u8> = (0..slots.len() * kb).map(|i| (i % 251) as u8 + 1).collect();
        let v: Vec<u8> = (0..slots.len() * vb).map(|i| (i % 241) as u8 + 1).collect();
        heads.write_kv(&mut dev, 0, &slots, &k, &v).unwrap();
        let (kp, vp) = heads.pool(0).unwrap();
        let mut kall = vec![0u8; 3 * PAGE * kb];
        let mut vall = vec![0u8; 3 * PAGE * vb];
        dev.download(kp, &mut kall).unwrap();
        dev.download(vp, &mut vall).unwrap();
        for (i, &s) in slots.iter().enumerate() {
            let s = s as usize;
            assert_eq!(&kall[s * kb..(s + 1) * kb], &k[i * kb..(i + 1) * kb], "k slot {s}");
            assert_eq!(&vall[s * vb..(s + 1) * vb], &v[i * vb..(i + 1) * vb], "v slot {s}");
        }
        let written: Vec<usize> = slots.iter().map(|&s| s as usize).collect();
        for s in (0..3 * PAGE).filter(|s| !written.contains(s)) {
            assert!(kall[s * kb..(s + 1) * kb].iter().all(|&b| b == 0), "k slot {s} touched");
            assert!(vall[s * vb..(s + 1) * vb].iter().all(|&b| b == 0), "v slot {s} touched");
        }
        assert!(heads.write_kv(&mut dev, 0, &[127], &k[..kb], &v[..vb]).is_err());
        assert!(heads.write_kv(&mut dev, 0, &[384], &k[..kb], &v[..vb]).is_err());
        assert!(heads.write_kv(&mut dev, 0, &[200, 201], &k[..kb], &v[..2 * vb]).is_err());
        assert!(heads.write_kv(&mut dev, 1, &[200], &k[..kb], &v[..vb]).is_err());
        assert!(heads.pool(1).is_err());
        // Zeroing pages 1..3 clears the rows again; page 0 is never touched.
        heads.zero_pages(&mut dev, 0, 3).unwrap();
        dev.download(kp, &mut kall).unwrap();
        dev.download(vp, &mut vall).unwrap();
        assert!(kall.iter().all(|&b| b == 0) && vall.iter().all(|&b| b == 0));
        assert!(heads.zero_pages(&mut dev, 0, 4).is_err());
    }

    #[test]
    fn a_draft_pool_needs_two_pages() {
        assert!(MtpHeads::new(1).is_err());
        let h = MtpHeads::new(2).unwrap();
        assert_eq!((h.pool_pages(), h.heads()), (2, 0));
    }
}
