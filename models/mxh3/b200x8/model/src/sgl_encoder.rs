//! R1 S4c: the MiniMax-H3 text encoder (Qwen3-VL-32B text model, first 50 of 64 layers, TP 8), op for op
//! as SGLang 0.5.23 runs it on each rank (qwen3_vl text model under the H3 prompt encoder):
//!   x = embed_tokens(ids)                      nn.Embedding, replicated (no all-reduce)
//!   per layer (Qwen3VLTextDecoderLayer):
//!     h = input_layernorm(x)                   sglang RMSNorm forward_native (eps 1e-6, cast before mul)
//!     q = q_proj(h)  [L, 1024]                 ColumnParallelLinear (rows 1024r..), F.linear -> cuBLASLt
//!     q = q_norm(q.view(L, 8, 128))            RMSNorm forward_native per head (n = 128)
//!     k = k_norm(k_proj(h).view(L, 1, 128))    rows 128r..
//!     v = v_proj(h)
//!     q, k = mrope(positions, q, k)            MRotaryEmbedding forward_native; text positions = token
//!                                              index on all three axes, so the interleave is the identity;
//!                                              fl2va (R3 G2a): 3-D positions from get_rope_index, rows
//!                                              gathered per lane axis (sgl_mrope::gather_rows)
//!     a = fa4(q, k, v, causal)                 flash_attn_varlen_func (FA4 CuTe DSL, the vendored objects)
//!     o = o_proj(a)                            RowParallelLinear (columns 1024r..), then the TP all-reduce
//!                                              (torch.distributed -> ncclAllReduce bf16 sum)
//!     x = x + o                                torch add on bf16
//!     h = post_attention_layernorm(x)
//!     m = down_proj(silu(gate_proj(h)) * up_proj(h))   SiLU then mul in bf16; down is row parallel
//!                                              (columns 3200r..) + all-reduce
//!     x = x + m
//!   out = x                                    language_model.norm is Identity for the truncated encoder
//! fl2va (R3 G2a A3, Qwen3VLModel.forward with pixel_values):
//!   x = embed_tokens(ids); x.masked_scatter_(image_mask, pooler)   the vision tower's merger rows replace the
//!                                              image placeholder rows in order (a copy)
//!   after layer i < 3: x[image_mask] = x[image_mask].add_(deepstack[i])   _deepstack_process: torch add_ on
//!                                              bf16, the same elementwise add as the residual (aten::add_bf16)
//! English-only code.

pub const LAYERS: usize = 50;
pub const HIDDEN: usize = 5120;
pub const HEADS: usize = 64;
pub const KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const FFN: usize = 25600;
pub const VOCAB: usize = 151936;
pub const EPS: f32 = 1e-6;
pub const ROPE_BASE: f32 = 5_000_000.0;
pub const TP: usize = 8;
/// The t2va prompt cap (tokens) and the default encoder capacity ([`device::Encoder::load`]).
pub const MAX_ROWS: usize = 512;
/// fl2va text rows per key frame beyond its Qwen tokens: "<Picture i>: " (6 tokens) + vision_start + vision_end.
pub const FL2VA_TAG_ROWS: usize = 8;
/// The most Qwen tokens one fl2va key frame can have over the accepted canvases (1856x576 / 576x1856, 116x36
/// patches / 4; reports/mxh3/r3/g2/h0prep/canvases.json).
pub const FL2VA_MAX_KF_TOKENS: usize = 1044;
/// The largest fl2va text_len: two key frames at the most tokens each plus a 512-token prompt.
pub const FL2VA_MAX_ROWS: usize = 2 * (FL2VA_MAX_KF_TOKENS + FL2VA_TAG_ROWS) + MAX_ROWS;
/// R3 G8a: the largest ref2va text_len (the front door's L_max, the ref2va row maximum of the segments ledger).
pub const REF2VA_MAX_ROWS: usize = 170_000;

/// Per-rank widths under TP 8.
pub const Q_LOCAL: usize = HEADS / TP * HEAD_DIM; // 1024
pub const KV_LOCAL: usize = KV_HEADS / TP * HEAD_DIM; // 128
pub const FFN_LOCAL: usize = FFN / TP; // 3200

/// Qwen3-VL's image placeholder token (`image_token_id` of the text encoder config).
pub const IMAGE_TOKEN_ID: i64 = 151655;
/// Qwen3-VL's video placeholder token (`video_token_id`).
pub const VIDEO_TOKEN_ID: i64 = 151656;
/// Layers after which the deepstack features are added (one per vision deepstack merger).
pub const DEEPSTACK_LAYERS: usize = 3;

/// The contiguous runs (start, len) of `token` in `ids`, in order: masked_scatter fills the mask's rows in row
/// order, so run k takes the next `len` rows of the vision output.
pub fn token_runs(ids: &[i64], token: i64) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (i, &t) in ids.iter().enumerate() {
        if t != token {
            continue;
        }
        match runs.last_mut() {
            Some((s, n)) if *s + *n == i => *n += 1,
            _ => runs.push((i, 1)),
        }
    }
    runs
}

/// R3 G8a, ref2va: the placeholder runs of `ids` with the vision-output row each run starts at, in sequence
/// order, as (start, len, source row). SGLang (qwen3vl.py:958-1010) masked_scatters the image call's merger
/// rows into the image placeholder rows in row order and the video call's into the video rows; the deepstack
/// features go through the joint mask the same way (image rows from the image call, video rows from the video
/// call, in sequence order). mxh3's vision tower writes the image call's rows at 0 and the video call's from
/// `image_rows` (`Vision::run_at`), so an image run reads from its running image offset and a video run from
/// `image_rows` plus its running video offset. The placeholder counts must equal the calls' rows (SGLang's
/// get_placeholder_mask raises otherwise).
pub fn ref2va_visual_runs(ids: &[i64], image_rows: usize, video_rows: usize)
    -> Result<Vec<(usize, usize, usize)>, String> {
    let mut runs = Vec::new();
    let (mut oi, mut ov) = (0usize, 0usize);
    let mut all: Vec<(usize, usize, bool)> = token_runs(ids, IMAGE_TOKEN_ID).into_iter().map(|(s, n)| (s, n, true))
        .chain(token_runs(ids, VIDEO_TOKEN_ID).into_iter().map(|(s, n)| (s, n, false))).collect();
    all.sort();
    for (s, n, image) in all {
        if image {
            runs.push((s, n, oi));
            oi += n;
        } else {
            runs.push((s, n, image_rows + ov));
            ov += n;
        }
    }
    if oi != image_rows || ov != video_rows {
        return Err(format!("encoder: {oi} image / {ov} video placeholder rows, the vision calls gave {image_rows} / \
                            {video_rows}"));
    }
    Ok(runs)
}

/// SGLang's weight name for layer `l`.
pub fn weight_name(layer: usize, short: &str) -> String {
    format!("model.language_model.layers.{layer}.{short}")
}

#[cfg(all(feature = "sgl-gate", feature = "nccl-a2a"))]
pub mod device {
    use super::*;
    use crate::sgl_r1::device::{ptr, upload};
    use crate::sgl_r1::Checkpoint;
    use mxh3_kernels::a2a::Exchange;
    use mxh3_kernels::ops::{DeviceBuf, Ops};
    use mxh3_kernels::sgl::fa4::Fa4;
    use mxh3_kernels::sgl::{aten, DevPtr, Sgl};

    pub use crate::sgl_refiner::device::Tap;

    /// The vision tower's outputs for an fl2va prompt (device, bf16): `embeds` [M, 5120] (merger), `ds` the three
    /// deepstack features [M, 5120], `runs` the image placeholder runs of the ids ([`token_runs`]), whose lengths
    /// sum to M.
    pub struct Visual<'a> {
        pub embeds: &'a DeviceBuf,
        pub ds: [&'a DeviceBuf; DEEPSTACK_LAYERS],
        pub runs: Vec<(usize, usize)>,
    }

    /// The visual rows as the layers use them: (start, len, source row) per placeholder run.
    struct VisualRows<'a> {
        embeds: &'a DeviceBuf,
        ds: [&'a DeviceBuf; DEEPSTACK_LAYERS],
        runs: Vec<(usize, usize, usize)>,
    }

    struct LayerW {
        in_norm: DeviceBuf,
        q: DeviceBuf,
        k: DeviceBuf,
        v: DeviceBuf,
        q_norm: DeviceBuf,
        k_norm: DeviceBuf,
        o: DeviceBuf,
        post_norm: DeviceBuf,
        gate: DeviceBuf,
        up: DeviceBuf,
        down: DeviceBuf,
    }

    /// One rank's encoder weights and scratch for sequences of up to `cap` rows ([`MAX_ROWS`] by default).
    pub struct Encoder {
        rank: usize,
        cap: usize,
        /// The device rotary table ([cap, 128] f32) copied to the host once, for 3-D (MRoPE) positions.
        table_host: Vec<f32>,
        /// Per-request [rows, 128] cos / sin rows gathered from `table_host` for 3-D positions.
        req_table: DeviceBuf,
        embed: DeviceBuf,
        layers: Vec<LayerW>,
        fa4: Fa4,
        table: DeviceBuf,
        ids: DeviceBuf,
        x: DeviceBuf,
        h: DeviceBuf,
        q: DeviceBuf,
        k: DeviceBuf,
        v: DeviceBuf,
        attn: DeviceBuf,
        proj: DeviceBuf,
        gate: DeviceBuf,
        up: DeviceBuf,
        act: DeviceBuf,
    }

    impl Encoder {
        /// Load rank `rank`'s tensor-parallel slices (of 8) of the first `layers` layers, for up to
        /// [`MAX_ROWS`] rows (t2va).
        pub fn load(ops: &Ops, ck: &Checkpoint, rank: usize, device: i32, layers: usize) -> Result<Encoder, String> {
            Self::load_with_capacity(ops, ck, rank, device, layers, MAX_ROWS)
        }

        /// As [`Encoder::load`], with scratch and rotary table for up to `cap` rows (fl2va: [`FL2VA_MAX_ROWS`]).
        /// `cap` is bounded by the FA4 object check (sgl::fa4::MAX_SEQ).
        pub fn load_with_capacity(ops: &Ops, ck: &Checkpoint, rank: usize, device: i32, layers: usize, cap: usize)
            -> Result<Encoder, String> {
            if rank >= TP || layers == 0 || layers > LAYERS {
                return Err(format!("encoder: rank {rank} layers {layers} (TP {TP}, at most {LAYERS} layers)"));
            }
            if cap == 0 || cap as i64 > mxh3_kernels::sgl::fa4::MAX_SEQ {
                return Err(format!("encoder: capacity {cap} (1..={})", mxh3_kernels::sgl::fa4::MAX_SEQ));
            }
            let s = ops.stream_ptr();
            // One host staging buffer reused for every tensor (it only grows, to the largest slice); column
            // slices are read row by row into place, so no rank ever stages a whole RowParallel weight.
            let buf = std::cell::RefCell::new(Vec::new());
            let whole = |name: &str, numel: usize| -> Result<DeviceBuf, String> {
                let mut b = buf.borrow_mut();
                ck.tensor_into(name, "BF16", numel, &mut b)?;
                upload(ops, &b)
            };
            let rows = |name: &str, shape: [usize; 2], local: usize| -> Result<DeviceBuf, String> {
                let mut b = buf.borrow_mut();
                ck.shard_of(name, "BF16", &shape)?.read_rows_into(name, rank * local, local, &mut b)?;
                upload(ops, &b)
            };
            let cols = |name: &str, shape: [usize; 2], local: usize| -> Result<DeviceBuf, String> {
                let mut b = buf.borrow_mut();
                ck.shard_of(name, "BF16", &shape)?.read_cols_into(name, rank * local, local, &mut b)?;
                upload(ops, &b)
            };
            let mut ws = Vec::with_capacity(layers);
            for l in 0..layers {
                let n = |short: &str| weight_name(l, short);
                ws.push(LayerW {
                    in_norm: whole(&n("input_layernorm.weight"), HIDDEN)?,
                    q: rows(&n("self_attn.q_proj.weight"), [HEADS * HEAD_DIM, HIDDEN], Q_LOCAL)?,
                    k: rows(&n("self_attn.k_proj.weight"), [KV_HEADS * HEAD_DIM, HIDDEN], KV_LOCAL)?,
                    v: rows(&n("self_attn.v_proj.weight"), [KV_HEADS * HEAD_DIM, HIDDEN], KV_LOCAL)?,
                    q_norm: whole(&n("self_attn.q_norm.weight"), HEAD_DIM)?,
                    k_norm: whole(&n("self_attn.k_norm.weight"), HEAD_DIM)?,
                    o: cols(&n("self_attn.o_proj.weight"), [HIDDEN, HEADS * HEAD_DIM], Q_LOCAL)?,
                    post_norm: whole(&n("post_attention_layernorm.weight"), HIDDEN)?,
                    gate: rows(&n("mlp.gate_proj.weight"), [FFN, HIDDEN], FFN_LOCAL)?,
                    up: rows(&n("mlp.up_proj.weight"), [FFN, HIDDEN], FFN_LOCAL)?,
                    down: cols(&n("mlp.down_proj.weight"), [HIDDEN, FFN], FFN_LOCAL)?,
                });
            }
            let embed = whole("model.language_model.embed_tokens.weight", VOCAB * HIDDEN)?;
            let table = ops.alloc(cap * HEAD_DIM * 4)?;
            aten::mrope_table(s as DevPtr, ptr(&table), cap as i32, ROPE_BASE)?;
            ops.sync()?;
            let mut raw = vec![0u8; cap * HEAD_DIM * 4];
            ops.download(&mut raw, &table)?;
            let table_host = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            let m = cap;
            let enc = Encoder {
                rank,
                cap,
                table_host,
                req_table: ops.alloc_scratch(cap * HEAD_DIM * 4)?,
                embed,
                layers: ws,
                fa4: Fa4::open(device)?,
                table,
                ids: ops.alloc_scratch(m * 8)?,
                x: ops.alloc_scratch(m * HIDDEN * 2)?,
                h: ops.alloc_scratch(m * HIDDEN * 2)?,
                q: ops.alloc_scratch(m * Q_LOCAL * 2)?,
                k: ops.alloc_scratch(m * KV_LOCAL * 2)?,
                v: ops.alloc_scratch(m * KV_LOCAL * 2)?,
                attn: ops.alloc_scratch(m * Q_LOCAL * 2)?,
                proj: ops.alloc_scratch(m * HIDDEN * 2)?,
                gate: ops.alloc_scratch(m * FFN_LOCAL * 2)?,
                up: ops.alloc_scratch(m * FFN_LOCAL * 2)?,
                act: ops.alloc_scratch(m * FFN_LOCAL * 2)?,
            };
            ops.sync()?;
            Ok(enc)
        }

        pub fn rank(&self) -> usize {
            self.rank
        }

        /// The row capacity this encoder was loaded for.
        pub fn capacity(&self) -> usize {
            self.cap
        }

        /// The device MRoPE cos/sin table ([capacity, 128] f32), for the gate.
        pub fn rope_table(&self) -> &DeviceBuf {
            &self.table
        }

        /// ids (raw token ids) -> out [L, 5120] bf16 (device), on the ops stream; every rank of the TP group
        /// must call it with the same ids (the all-reduces pair up). Returns the FA4 q_stage that ran.
        /// Tap names follow the SGLang module paths (`l<N>.<op>`); the request path passes None.
        pub fn run(&self, ops: &Ops, sgl: &Sgl, ex: &Exchange, ids: &[i64], out: DevPtr, tap: Option<Tap>)
            -> Result<u8, String> {
            self.run_with_positions(ops, sgl, ex, ids, None, out, tap)
        }

        /// As [`Encoder::run`]; `positions` = the 3-D MRoPE position ids (t, h, w) of a sequence with image
        /// blocks (`sgl_mrope::rope_index`), or None for text-only arange positions. With positions, each
        /// token's cos / sin row is gathered on the host from the device table's copy (`gather_rows`: a copy,
        /// as SGLang's forward_native indexes the cache and interleaves) and uploaded; the rotary kernel then
        /// reads row i for token i.
        pub fn run_with_positions(&self, ops: &Ops, sgl: &Sgl, ex: &Exchange, ids: &[i64],
                                  positions: Option<&[Vec<i64>; 3]>, out: DevPtr, tap: Option<Tap>)
            -> Result<u8, String> {
            self.run_inner(ops, sgl, ex, ids, positions, None, out, tap)
        }

        /// The fl2va form: 3-D positions plus the vision tower's merger rows and deepstack features
        /// (module notes). Every image placeholder row of `ids` must be covered by `visual.runs`.
        #[allow(clippy::too_many_arguments)]
        pub fn run_fl2va(&self, ops: &Ops, sgl: &Sgl, ex: &Exchange, ids: &[i64], positions: &[Vec<i64>; 3],
                         visual: &Visual, out: DevPtr, tap: Option<Tap>) -> Result<u8, String> {
            if token_runs(ids, IMAGE_TOKEN_ID) != visual.runs {
                return Err("encoder: visual runs do not match the image placeholder rows of the ids".into());
            }
            let mut o = 0;
            let runs = visual.runs.iter().map(|&(s, n)| { o += n; (s, n, o - n) }).collect();
            let v = VisualRows { embeds: visual.embeds, ds: visual.ds, runs };
            self.run_inner(ops, sgl, ex, ids, Some(positions), Some(&v), out, tap)
        }

        /// R3 G8a, the ref2va form: as [`Encoder::run_fl2va`] with image and video placeholders. `embeds` /
        /// `ds` hold the image call's `image_rows` rows from row 0 and the video call's `video_rows` rows after
        /// them ([`ref2va_visual_runs`]); either count may be 0 (no such call).
        #[allow(clippy::too_many_arguments)]
        pub fn run_ref2va(&self, ops: &Ops, sgl: &Sgl, ex: &Exchange, ids: &[i64], positions: &[Vec<i64>; 3],
                          embeds: &DeviceBuf, ds: [&DeviceBuf; DEEPSTACK_LAYERS], image_rows: usize, video_rows: usize,
                          out: DevPtr, tap: Option<Tap>) -> Result<u8, String> {
            let runs = ref2va_visual_runs(ids, image_rows, video_rows)?;
            let v = VisualRows { embeds, ds, runs };
            self.run_inner(ops, sgl, ex, ids, Some(positions), Some(&v), out, tap)
        }

        #[allow(clippy::too_many_arguments)]
        fn run_inner(&self, ops: &Ops, sgl: &Sgl, ex: &Exchange, ids: &[i64], positions: Option<&[Vec<i64>; 3]>,
                     visual: Option<&VisualRows>, out: DevPtr, mut tap: Option<Tap>) -> Result<u8, String> {
            let rows = ids.len();
            if rows == 0 || rows > self.cap {
                return Err(format!("encoder: {rows} tokens (1..={})", self.cap));
            }
            let table = match positions {
                None => &self.table,
                Some(p) => {
                    if p[0].len() != rows {
                        return Err(format!("encoder: {} positions for {rows} tokens", p[0].len()));
                    }
                    let g = crate::sgl_mrope::gather_rows(&self.table_host, p)?;
                    let bytes: Vec<u8> = g.iter().flat_map(|v| v.to_le_bytes()).collect();
                    ops.upload(&self.req_table.view(0, bytes.len())?, &bytes)?;
                    &self.req_table
                }
            };
            if let Some(bad) = ids.iter().find(|&&t| t < 0 || t as usize >= VOCAB) {
                return Err(format!("encoder: token id {bad} outside the vocabulary ({VOCAB})"));
            }
            let s = ops.stream_ptr();
            let sp = s as DevPtr;
            let m = rows as i64;
            let (hs, row) = (HIDDEN as i64, HIDDEN * 2);
            let mut t = |name: &str, buf: &DeviceBuf, bytes: usize| -> Result<(), String> {
                match tap.as_mut() {
                    Some(f) => f(name, buf, 0, bytes, rows, bytes),
                    None => Ok(()),
                }
            };
            let bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
            ops.upload(&self.ids.view(0, bytes.len())?, &bytes)?;
            aten::embedding_bf16(sp, ptr(&self.x), ptr(&self.embed), ptr(&self.ids), m, hs)?;
            t("embed", &self.x, row)?;
            let at = |b: &DeviceBuf, r: usize| crate::sgl_r1::device::off(b, r * row);
            if let Some(v) = visual {
                for &(start, len, o) in &v.runs {
                    aten::copy_rows(sp, 2, at(&self.x, start), hs, None, at(v.embeds, o), hs, None, len as i64, hs)?;
                }
                t("embed_scatter", &self.x, row)?;
            }
            let scale = (HEAD_DIM as f64).powf(-0.5);
            let (ql, kl, fl) = (Q_LOCAL as i64, KV_LOCAL as i64, FFN_LOCAL as i64);
            let mut q_stage = 0;
            for (l, w) in self.layers.iter().enumerate() {
                aten::rmsnorm_native_bf16(sp, ptr(&self.h), ptr(&self.x), ptr(&w.in_norm), m, hs, EPS)?;
                t(&format!("l{l}.input_layernorm"), &self.h, row)?;
                sgl.linear(sp, ptr(&self.q), ptr(&self.h), ptr(&w.q), m, ql, hs, hs)?;
                t(&format!("l{l}.q_proj"), &self.q, Q_LOCAL * 2)?;
                let hd = HEAD_DIM as i64;
                aten::rmsnorm_native_bf16(sp, ptr(&self.q), ptr(&self.q), ptr(&w.q_norm), m * ql / hd, hd, EPS)?;
                t(&format!("l{l}.q_norm"), &self.q, Q_LOCAL * 2)?;
                sgl.linear(sp, ptr(&self.k), ptr(&self.h), ptr(&w.k), m, kl, hs, hs)?;
                t(&format!("l{l}.k_proj"), &self.k, KV_LOCAL * 2)?;
                aten::rmsnorm_native_bf16(sp, ptr(&self.k), ptr(&self.k), ptr(&w.k_norm), m * kl / hd, hd, EPS)?;
                t(&format!("l{l}.k_norm"), &self.k, KV_LOCAL * 2)?;
                sgl.linear(sp, ptr(&self.v), ptr(&self.h), ptr(&w.v), m, kl, hs, hs)?;
                t(&format!("l{l}.v_proj"), &self.v, KV_LOCAL * 2)?;
                aten::mrope_neox_bf16(sp, ptr(&self.q), ptr(table), rows as i32, (ql / hd) as i32, ql)?;
                aten::mrope_neox_bf16(sp, ptr(&self.k), ptr(table), rows as i32, (kl / hd) as i32, kl)?;
                t(&format!("l{l}.mrope_q"), &self.q, Q_LOCAL * 2)?;
                t(&format!("l{l}.mrope_k"), &self.k, KV_LOCAL * 2)?;
                q_stage = self.fa4.causal(sp, ptr(&self.q), ptr(&self.k), ptr(&self.v), ptr(&self.attn), m, ql / hd,
                                          kl / hd, hd, scale)?;
                t(&format!("l{l}.fa4"), &self.attn, Q_LOCAL * 2)?;
                sgl.linear(sp, ptr(&self.proj), ptr(&self.attn), ptr(&w.o), m, hs, ql, ql)?;
                t(&format!("l{l}.o_partial"), &self.proj, row)?;
                ex.all_reduce_sum_bf16_async(ptr(&self.proj), ptr(&self.proj), rows * HIDDEN, s)?;
                t(&format!("l{l}.o_proj"), &self.proj, row)?;
                aten::add_bf16(sp, ptr(&self.x), ptr(&self.x), ptr(&self.proj), m * hs)?;
                t(&format!("l{l}.res1"), &self.x, row)?;
                aten::rmsnorm_native_bf16(sp, ptr(&self.h), ptr(&self.x), ptr(&w.post_norm), m, hs, EPS)?;
                t(&format!("l{l}.post_attention_layernorm"), &self.h, row)?;
                sgl.linear(sp, ptr(&self.gate), ptr(&self.h), ptr(&w.gate), m, fl, hs, hs)?;
                t(&format!("l{l}.gate_proj"), &self.gate, FFN_LOCAL * 2)?;
                sgl.linear(sp, ptr(&self.up), ptr(&self.h), ptr(&w.up), m, fl, hs, hs)?;
                t(&format!("l{l}.up_proj"), &self.up, FFN_LOCAL * 2)?;
                aten::silu_mul_bf16(sp, ptr(&self.act), ptr(&self.gate), ptr(&self.up), m, fl, fl, fl, fl)?;
                t(&format!("l{l}.act_mul"), &self.act, FFN_LOCAL * 2)?;
                sgl.linear(sp, ptr(&self.proj), ptr(&self.act), ptr(&w.down), m, hs, fl, fl)?;
                t(&format!("l{l}.down_partial"), &self.proj, row)?;
                ex.all_reduce_sum_bf16_async(ptr(&self.proj), ptr(&self.proj), rows * HIDDEN, s)?;
                t(&format!("l{l}.down_proj"), &self.proj, row)?;
                aten::add_bf16(sp, ptr(&self.x), ptr(&self.x), ptr(&self.proj), m * hs)?;
                t(&format!("l{l}.out"), &self.x, row)?;
                if let Some(v) = visual.filter(|_| l < DEEPSTACK_LAYERS) {
                    for &(start, len, o) in &v.runs {
                        aten::add_bf16(sp, at(&self.x, start), at(&self.x, start), at(v.ds[l], o), (len * HIDDEN) as i64)?;
                    }
                    t(&format!("l{l}.deepstack"), &self.x, row)?;
                }
            }
            aten::copy_rows(sp, 2, out, hs, None, ptr(&self.x), hs, None, m, hs)?;
            Ok(q_stage)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_runs_in_order() {
        let p = IMAGE_TOKEN_ID;
        assert_eq!(token_runs(&[1, p, p, p, 2, 3, p, p, 4], p), vec![(1, 3), (6, 2)]);
        assert_eq!(token_runs(&[p], p), vec![(0, 1)]);
        assert!(token_runs(&[1, 2, 3], p).is_empty());
    }

    #[test]
    fn ref2va_runs_take_image_rows_then_video_rows() {
        let (i, v) = (IMAGE_TOKEN_ID, VIDEO_TOKEN_ID);
        // video block first, then two images, then a second video block
        let ids = [1, v, v, 2, i, i, i, 3, i, 4, v, v, v, 5];
        assert_eq!(ref2va_visual_runs(&ids, 4, 5).unwrap(), vec![(1, 2, 4), (4, 3, 0), (8, 1, 3), (10, 3, 6)]);
        assert!(ref2va_visual_runs(&ids, 4, 4).is_err());
        assert!(ref2va_visual_runs(&ids, 5, 5).is_err());
        assert_eq!(ref2va_visual_runs(&[1, i, i], 2, 0).unwrap(), vec![(1, 2, 0)]);
        assert_eq!(ref2va_visual_runs(&[v, 1], 0, 1).unwrap(), vec![(0, 1, 0)]);
        assert_eq!(ref2va_visual_runs(&[1, 2], 0, 0).unwrap(), vec![]);
    }
}
