//! R1 S3b-2: the MiniMax-H3 video-VAE tile forward on SGLang 0.5.23's own device kernels.
//!
//! One call = one `ViT3DDecoder` forward over a batch of B complete latent tiles [B, 24, 7, 16, 16] f32
//! (post_quant_conv included), exactly as SGLang runs it on the fused block path
//! (`vae_vit.py` forward / `_run_fused_transformer_blocks`, fp16 autocast, the four block linears
//! pre-cast to fp16). Every op is one S3b-1 gated op or a pure data movement / cast:
//!   post_quant_conv  fp16 casts -> cuDNN conv3d eng58 -> fp16 bias add
//!   pack + .to(f32)  the permuted view keeps the conv output's layout, so an elementwise cast
//!   x_embedder       cublasSgemmStridedBatched (T, T) + fp32 bias add, then .to(fp16)
//!   cat              [f16 hidden | f32 register tokens | f16 zero cls] -> f32 [B, 1797, 2048]
//!   36 blocks        SGLang Triton _rmsnorm_kernel (block 0) / _scale_add_rmsnorm_kernel; attention =
//!                    fp16 cast, cuBLASLt to_qkv, SGLang qknorm_rope, cuDNN SDPA, cuBLASLt to_out; FFN =
//!                    fp16 cast, cuBLASLt w1, SGLang rounded silu_and_mul, cuBLASLt w2; tail residual =
//!                    SGLang Triton _fused_scaled_residual_add_exact_kernel
//!   norm_out         ATen LayerNorm fp32;  proj_out cuBLASLt fp32 gemm_and_bias
//!   unpack           [:, :1792] view -> permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous() -> [B, 3, 28, 256, 256]
//! The RoPE cache (`prepare_rotary_pos_emb`) is built once like SGLang's: inv_freq on the host (CPU torch
//! in SGLang; equal to the correctly rounded 1 / 100^x for these eight exponents), the length-normalised
//! token ids in fp16 and the angles in f32 (the same sequence of rounded ops, see `rope_angles`), then
//! device cos / sin and the fp16 cast.
//! English-only code.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::safetensors::{StDtype, StFile};
use crate::safetensors_sharded::size_to;
use mxh3_kernels::ops::{DeviceBuf, Ops};
use mxh3_kernels::sgl::{aten, dec, vae::Vae, DevPtr, Sgl};

pub const TOKENS: i64 = 1797;
pub const PATCHES: i64 = 1792;
pub const REGISTERS: i64 = 4;
pub const WIDTH: i64 = 2048;
pub const HEADS: i64 = 32;
pub const HEAD_DIM: i64 = 64;
pub const ROPE_HALF: i64 = 24;
pub const FFN: i64 = 8192;
pub const OUT_C: i64 = 3072;
pub const LATENT_C: i64 = 24;
pub const LATENT_DIMS: [i64; 3] = [7, 16, 16];
pub const LAYERS: usize = 36;
pub const EPS: f32 = 1e-5;
const LATENT_VOL: i64 = 7 * 16 * 16;
const ROPE_THETA: f64 = 100.0;
const WS_BYTES: usize = 64 << 20;

/// Reads single tensors of a safetensors file without making the whole file resident.
pub struct StReader {
    file: File,
    st: StFile,
    /// Host staging reused by every [`StReader::f32`] read (grows to the largest tensor, never re-zeroed).
    buf: Vec<u8>,
}

impl StReader {
    pub fn open(path: &Path) -> Result<StReader, String> {
        let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let file_len = file.metadata().map_err(|e| e.to_string())?.len() as usize;
        let mut head = [0u8; 8];
        file.read_exact(&mut head).map_err(|e| e.to_string())?;
        let data_start = 8 + u64::from_le_bytes(head) as usize;
        // alloc_zeroed: only the header pages are touched; StFile::parse checks offsets against the length.
        let mut buf = vec![0u8; file_len];
        file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
        file.read_exact(&mut buf[..data_start]).map_err(|e| e.to_string())?;
        let st = StFile::parse(&buf)?;
        Ok(StReader { file, st, buf: Vec::new() })
    }

    /// The raw bytes of an F32 tensor of `shape`, in the reader's reused staging buffer (valid until the next
    /// read).
    pub fn f32(&mut self, name: &str, shape: &[usize]) -> Result<&[u8], String> {
        let t = self.st.tensor(name).ok_or(format!("safetensors has no {name}"))?;
        if t.dtype != StDtype::F32 || t.shape != shape {
            return Err(format!("{name}: {} {:?}, expected F32 {shape:?}", t.dtype.name(), t.shape));
        }
        let (a, b) = (self.st.data_start + t.begin, self.st.data_start + t.end);
        size_to(&mut self.buf, b - a);
        if crate::safetensors_sharded::skip_weight_reads() {
            self.buf.fill(0);
            return Ok(&self.buf);
        }
        self.file.seek(SeekFrom::Start(a as u64)).map_err(|e| e.to_string())?;
        self.file.read_exact(&mut self.buf).map_err(|e| format!("{name}: {e}"))?;
        Ok(&self.buf)
    }
}

/// inv_freq of RotaryEmbeddingND(dim 48, base 100, n_dim 3): 1 / 100 ** arange(0, 1, 0.125) in f32.
pub fn rope_inv_freq() -> [f32; 8] {
    let mut out = [0f32; 8];
    for (i, v) in out.iter_mut().enumerate() {
        let p = ROPE_THETA.powf(i as f64 * 0.125) as f32; // CPU torch pow, correctly rounded here
        *v = 1.0f32 / p;
    }
    out
}

/// f32 -> fp16 bits, round to nearest even (torch's float -> Half cast, __float2half_rn).
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rem = m & ((1u32 << shift) - 1);
        let mut out = m >> shift;
        if rem > half || (rem == half && (out & 1) == 1) {
            out += 1;
        }
        return sign | out as u16;
    }
    let mut out = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (out & 1) == 1) {
        out += 1; // may carry into the exponent, which is the correct rounding
    }
    sign | out as u16
}

fn round_half(x: f32) -> f32 {
    crate::safetensors::half_to_f32(f32_to_f16_bits(x))
}

/// The f32 rotary angles [TOKENS, 24] of one tile. The decoder input is post_quant_conv's fp16 output, so
/// create_token_ids builds the ids in fp16: arange(0.5, n) / n (CPU-scalar division = f32 multiply by
/// the f32 reciprocal, rounded to fp16), 2.0 * c and - 1.0 (each rounded to fp16); RotaryEmbeddingND
/// (use_angle: angle_scale = 2 pi, a float scalar) rounds angle_scale * id to fp16, then multiplies by
/// the f32 inv_freq into f32 (index d * 8 + f). The 5 suffix tokens have zero ids.
pub fn rope_angles() -> Vec<f32> {
    let inv = rope_inv_freq();
    let scale = (2.0 * std::f64::consts::PI) as f32;
    let coord = |i: i64, n: i64| -> f32 {
        let scaled = round_half(round_half(0.5f32 + i as f32) * (1.0f32 / n as f32));
        let doubled = round_half(2.0f32 * scaled);
        round_half(doubled - 1.0f32)
    };
    let mut out = vec![0f32; (TOKENS * ROPE_HALF) as usize];
    let [nt, nh, nw] = LATENT_DIMS;
    for n in 0..PATCHES {
        let ids = [coord(n / (nh * nw), nt), coord((n / nw) % nh, nh), coord(n % nw, nw)];
        for (d, id) in ids.iter().enumerate() {
            let s = round_half(scale * id);
            for (f, fr) in inv.iter().enumerate() {
                out[(n * ROPE_HALF) as usize + d * 8 + f] = s * fr;
            }
        }
    }
    out
}

struct Block {
    norm1: DeviceBuf,
    norm2: DeviceBuf,
    scale1: DeviceBuf,
    scale2: DeviceBuf,
    qkv: (DeviceBuf, DeviceBuf),
    out: (DeviceBuf, DeviceBuf),
    w1: (DeviceBuf, DeviceBuf),
    w2: (DeviceBuf, DeviceBuf),
}

/// Per-batch scratch, sized for the largest tile batch.
struct Scratch {
    x16: DeviceBuf,
    pq16: DeviceBuf,
    pq32: DeviceBuf,
    xe32: DeviceBuf,
    xe16: DeviceBuf,
    hid: [DeviceBuf; 2],
    normed: DeviceBuf,
    n16: DeviceBuf,
    qkv: DeviceBuf,
    attn: DeviceBuf,
    upd: DeviceBuf,
    ff1: DeviceBuf,
    act: DeviceBuf,
    pending: DeviceBuf,
    ln: DeviceBuf,
    proj: DeviceBuf,
}

pub struct VideoDecoder<'a> {
    ops: &'a Ops,
    sgl: &'a Sgl,
    vae: &'a Vae,
    blocks: Vec<Block>,
    pq_w: DeviceBuf,
    pq_b: DeviceBuf,
    xe_w: DeviceBuf,
    xe_b: DeviceBuf,
    registers: DeviceBuf,
    ln_w: DeviceBuf,
    ln_b: DeviceBuf,
    po_w: DeviceBuf,
    po_b: DeviceBuf,
    unit: DeviceBuf,
    pub cos_sin: DeviceBuf,
    positions: DeviceBuf,
    ws: DeviceBuf,
    max_batch: i64,
    s: Scratch,
}

fn p(b: &DeviceBuf) -> DevPtr {
    b.as_ptr() as DevPtr
}

fn off(b: &DeviceBuf, bytes: i64) -> DevPtr {
    unsafe { (b.as_ptr() as *mut u8).add(bytes as usize) as DevPtr }
}

impl<'a> VideoDecoder<'a> {
    /// Loads the decoder weights from the video VAE safetensors (fp32), casting the four block linears to
    /// fp16 on the device, and builds the RoPE cache for tile batches up to `max_batch`.
    pub fn load(ops: &'a Ops, sgl: &'a Sgl, vae: &'a Vae, weights: &Path, max_batch: i64) -> Result<Self, String> {
        let mut st = StReader::open(weights)?;
        let s = ops.stream_ptr() as DevPtr;
        let up = |bytes: &[u8]| -> Result<DeviceBuf, String> {
            let b = ops.alloc(bytes.len())?;
            ops.upload(&b, bytes)?;
            Ok(b)
        };
        let half = |bytes: &[u8]| -> Result<DeviceBuf, String> {
            let f = up(bytes)?;
            let n = (bytes.len() / 4) as i64;
            let h = ops.alloc((n * 2) as usize)?;
            dec::cast_f32_f16(s, p(&h), p(&f), n)?;
            ops.sync()?; // `f` is freed on return
            Ok(h)
        };
        let w = WIDTH as usize;
        let mut blocks = Vec::with_capacity(LAYERS);
        for l in 0..LAYERS {
            let pre = format!("decoder.transformer_blocks.{l}");
            let mut lin = |name: &str, n: usize, k: usize| -> Result<(DeviceBuf, DeviceBuf), String> {
                Ok((half(&st.f32(&format!("{pre}.{name}.weight"), &[n, k])?)?,
                    half(&st.f32(&format!("{pre}.{name}.bias"), &[n])?)?))
            };
            let qkv = lin("attn.to_qkv", 3 * w, w)?;
            let out = lin("attn.to_out", w, w)?;
            let w1 = lin("ff.w1", 2 * FFN as usize, w)?;
            let w2 = lin("ff.w2", w, FFN as usize)?;
            blocks.push(Block {
                norm1: up(&st.f32(&format!("{pre}.norm1.weight"), &[w])?)?,
                norm2: up(&st.f32(&format!("{pre}.norm2.weight"), &[w])?)?,
                scale1: up(&st.f32(&format!("{pre}.scale1"), &[w])?)?,
                scale2: up(&st.f32(&format!("{pre}.scale2"), &[w])?)?,
                qkv,
                out,
                w1,
                w2,
            });
        }
        let pq_w = half(&st.f32("post_quant_conv.weight", &[24, 24, 1, 1, 1])?)?;
        let pq_b = half(&st.f32("post_quant_conv.bias", &[24])?)?;
        let xe_w = up(&st.f32("decoder.x_embedder.weight", &[w, 24])?)?;
        let xe_b = up(&st.f32("decoder.x_embedder.bias", &[w])?)?;
        let registers = up(&st.f32("decoder.register_tokens", &[1, REGISTERS as usize, w])?)?;
        let ln_w = up(&st.f32("decoder.norm_out.weight", &[w])?)?;
        let ln_b = up(&st.f32("decoder.norm_out.bias", &[w])?)?;
        let po_w = up(&st.f32("decoder.proj_out.weight", &[OUT_C as usize, w])?)?;
        let po_b = up(&st.f32("decoder.proj_out.bias", &[OUT_C as usize])?)?;
        let unit = up(&0x3c00u16.to_le_bytes().repeat(HEAD_DIM as usize))?; // torch.ones(64, fp16)

        let angles: Vec<u8> = rope_angles().iter().flat_map(|v| v.to_le_bytes()).collect();
        let angles_dev = up(&angles)?;
        let cos_sin = ops.alloc((TOKENS * 2 * ROPE_HALF * 2) as usize)?;
        dec::cos_sin_f16(s, p(&cos_sin), p(&angles_dev), TOKENS, ROPE_HALF)?;
        // positions = arange(TOKENS).repeat(B): one copy per tile, sized for max_batch
        let pos: Vec<u8> = (0..max_batch).flat_map(|_| (0..TOKENS).flat_map(|t| t.to_le_bytes())).collect();
        let positions = up(&pos)?;
        ops.sync()?;

        let rows = max_batch * TOKENS;
        let a = |bytes: i64| ops.alloc(bytes as usize);
        let sc = Scratch {
            x16: a(max_batch * LATENT_C * LATENT_VOL * 2)?,
            pq16: a(max_batch * LATENT_C * LATENT_VOL * 2)?,
            pq32: a(max_batch * LATENT_C * LATENT_VOL * 4)?,
            xe32: a(max_batch * PATCHES * WIDTH * 4)?,
            xe16: a(max_batch * PATCHES * WIDTH * 2)?,
            hid: [a(rows * WIDTH * 4)?, a(rows * WIDTH * 4)?],
            normed: a(rows * WIDTH * 4)?,
            n16: a(rows * WIDTH * 2)?,
            qkv: a(rows * 3 * WIDTH * 2)?,
            attn: a(rows * WIDTH * 2)?,
            upd: a(rows * WIDTH * 2)?,
            ff1: a(rows * 2 * FFN * 2)?,
            act: a(rows * FFN * 2)?,
            pending: a(rows * WIDTH * 2)?,
            ln: a(rows * WIDTH * 4)?,
            proj: a(rows * OUT_C * 4)?,
        };
        let ws = ops.alloc(WS_BYTES)?;
        Ok(VideoDecoder {
            ops, sgl, vae, blocks, pq_w, pq_b, xe_w, xe_b, registers, ln_w, ln_b, po_w, po_b, unit, cos_sin,
            positions, ws, max_batch, s: sc,
        })
    }

    fn st(&self) -> DevPtr {
        self.ops.stream_ptr() as DevPtr
    }

    fn lin16(&self, out: DevPtr, x: DevPtr, w: &(DeviceBuf, DeviceBuf), rows: i64, n: i64, k: i64) -> Result<(), String> {
        self.sgl.linear_bias_cfg(self.st(), true, out, x, p(&w.0), p(&w.1), rows, n, k, k).map(|_| ())
    }

    /// `x`: [b, 24, 7, 16, 16] f32 on the device -> `out`: [b, 3, 28, 256, 256] f32 (contiguous).
    pub fn forward(&self, x: DevPtr, b: i64, out: DevPtr) -> Result<(), String> {
        if b < 1 || b > self.max_batch {
            return Err(format!("tile batch {b} outside 1..={}", self.max_batch));
        }
        let (s, sc) = (self.st(), &self.s);
        let rows = b * TOKENS;
        // post_quant_conv (fp16 autocast)
        let nvol = b * LATENT_C * LATENT_VOL;
        dec::cast_f32_f16(s, p(&sc.x16), x, nvol)?;
        let dims = [b, LATENT_C, 7, 16, 16];
        let strides = [LATENT_C * LATENT_VOL, LATENT_VOL, 256, 16, 1];
        let conv = dec::Conv {
            op: 0,
            dtype: 2,
            x: (&dims, &strides),
            w: (&[LATENT_C, LATENT_C, 1, 1, 1], &[LATENT_C, 1, 1, 1, 1]),
            y: (&dims, &strides),
            pad: &[0, 0, 0],
            stride: &[1, 1, 1],
            dilation: &[1, 1, 1],
            engine: 58,
            knobs: "WORKSPACE=0",
        };
        dec::conv(s, &conv, p(&sc.x16), p(&self.pq_w), p(&sc.pq16), p(&self.ws), WS_BYTES as i64)?;
        dec::add_channel_f16(s, p(&sc.pq16), p(&sc.pq16), p(&self.pq_b), nvol, LATENT_C, LATENT_VOL)?;
        // pack (view) + .to(f32): same storage layout, elementwise cast
        dec::cast_f16_f32(s, p(&sc.pq32), p(&sc.pq16), nvol)?;
        // x_embedder: bmm over the strided [b, 1792, 24] view (strides [43008, 1, 1792]) + bias, then .to(f16)
        self.sgl.sgemm_strided_batched(s, (true, true), [WIDTH, PATCHES, LATENT_C, b], p(&self.xe_w), (LATENT_C, 0),
                                       p(&sc.pq32), (PATCHES, LATENT_C * PATCHES), p(&sc.xe32),
                                       (WIDTH, PATCHES * WIDTH))?;
        let nxe = b * PATCHES * WIDTH;
        dec::add_channel(s, p(&sc.xe32), p(&sc.xe32), p(&self.xe_b), nxe, WIDTH, 1)?;
        dec::cast_f32_f16(s, p(&sc.xe16), p(&sc.xe32), nxe)?;
        // cat([hidden f16, register_tokens f32, zeros f16 cls], dim 1) -> f32
        let hid0 = &sc.hid[0];
        for i in 0..b {
            let row0 = i * TOKENS * WIDTH;
            dec::cast_f16_f32(s, off(hid0, row0 * 4), off(&sc.xe16, i * PATCHES * WIDTH * 2), PATCHES * WIDTH)?;
            aten::copy_rows(s, 4, off(hid0, (row0 + PATCHES * WIDTH) * 4), WIDTH, None, p(&self.registers), WIDTH,
                            None, REGISTERS, WIDTH)?;
            aten::zero(s, off(hid0, (row0 + (PATCHES + REGISTERS) * WIDTH) * 4), WIDTH * 4)?;
        }
        // 36 blocks, fused path
        let mut cur = 0usize;
        let row = 3 * WIDTH;
        for (l, blk) in self.blocks.iter().enumerate() {
            if l == 0 {
                self.vae.rmsnorm(s, p(&sc.normed), p(&sc.hid[cur]), p(&blk.norm1), rows, EPS)?;
            } else {
                let prev = &self.blocks[l - 1];
                self.vae.scale_add_rmsnorm(s, p(&sc.hid[cur]), p(&sc.pending), p(&sc.hid[1 - cur]), p(&sc.normed),
                                           p(&prev.scale2), p(&blk.norm1), rows, EPS)?;
                cur = 1 - cur;
            }
            // attention
            dec::cast_f32_f16(s, p(&sc.n16), p(&sc.normed), rows * WIDTH)?;
            self.lin16(p(&sc.qkv), p(&sc.n16), &blk.qkv, rows, 3 * WIDTH, WIDTH)?;
            self.vae.qknorm_rope(s, p(&sc.qkv), off(&sc.qkv, HEAD_DIM * 2), p(&self.unit), p(&self.unit),
                                 p(&self.cos_sin), p(&self.positions), rows, HEADS, HEADS, row, row, 3 * HEAD_DIM,
                                 EPS)?;
            self.sgl.sdpa_f16(s, p(&sc.qkv), off(&sc.qkv, HEAD_DIM * 2), off(&sc.qkv, 2 * HEAD_DIM * 2), p(&sc.attn),
                              [b, HEADS, TOKENS, HEAD_DIM], [TOKENS * row, 3 * HEAD_DIM, row, 1],
                              [TOKENS * WIDTH, HEAD_DIM, WIDTH, 1], 1.0 / (HEAD_DIM as f32).sqrt())?;
            self.lin16(p(&sc.upd), p(&sc.attn), &blk.out, rows, WIDTH, WIDTH)?;
            self.vae.scale_add_rmsnorm(s, p(&sc.hid[cur]), p(&sc.upd), p(&sc.hid[1 - cur]), p(&sc.normed),
                                       p(&blk.scale1), p(&blk.norm2), rows, EPS)?;
            cur = 1 - cur;
            // feed-forward -> pending (added by the next block's norm1, or the tail residual)
            dec::cast_f32_f16(s, p(&sc.n16), p(&sc.normed), rows * WIDTH)?;
            self.lin16(p(&sc.ff1), p(&sc.n16), &blk.w1, rows, 2 * FFN, WIDTH)?;
            self.vae.silu_and_mul(s, p(&sc.act), p(&sc.ff1), rows, FFN)?;
            self.lin16(p(&sc.pending), p(&sc.act), &blk.w2, rows, WIDTH, FFN)?;
        }
        let last = &self.blocks[LAYERS - 1];
        self.vae.scaled_residual_add(s, p(&sc.hid[1 - cur]), p(&sc.hid[cur]), p(&sc.pending), p(&last.scale2),
                                     rows * WIDTH)?;
        cur = 1 - cur;
        // norm_out, proj_out (fp32, autocast off)
        dec::layer_norm(s, p(&sc.ln), p(&sc.hid[cur]), p(&self.ln_w), p(&self.ln_b), rows, WIDTH, EPS)?;
        self.sgl.linear_bias_cfg(s, false, p(&sc.proj), p(&sc.ln), p(&self.po_w), p(&self.po_b), rows, OUT_C, WIDTH,
                                 WIDTH)?;
        // output[:, :1792] -> view [b, 7, 16, 16, 3, 4, 16, 16] -> permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        let sizes = [b, 3, 7, 4, 16, 16, 16, 16];
        let strides = [TOKENS * OUT_C, 1024, 256 * OUT_C, 256, 16 * OUT_C, 16, OUT_C, 1];
        dec::permute_copy_f32(s, out, p(&sc.proj), &sizes, &strides)
    }
}

// ---- window assembly and streaming output (klvae.tiled_decode / _decode_temporal_streaming) ----------

/// Decoder tiling of the video VAE (klvae defaults: decoder_tile_size = tile_size = 256 pixels,
/// decoder_tile_overlap_min = 64, vae_ratio 16, vae_ratio_t 4).
pub const DECODER_TILE: i64 = 256;
pub const TILE_OVERLAP_MIN: i64 = 64;
pub const VAE_RATIO: i64 = 16;
pub const VAE_RATIO_T: i64 = 4;
/// Temporal windowing (klvae.setup_forward for this checkpoint): tokens_chunk_size 5, token_overlap 2,
/// token_drop 3, frame_pre_padding = (-clip_length) % 4 = 3, frame_overlap = 2 * 4 - 3 = 5, no isolated
/// first / last frame.
pub const TOKENS_CHUNK: i64 = 5;
pub const TOKEN_OVERLAP: i64 = 2;
pub const TOKEN_DROP: i64 = 3;
pub const FRAME_PRE_PADDING: i64 = 3;
pub const FRAME_OVERLAP: i64 = 5;
/// Tile-parallel world of SGLang's decode (round-robin ownership: tile k on rank k % 8).
pub const TILE_WORLD: i64 = 8;
/// processor revert: torchvision Normalize(mean = -m / s, std = 1 / s) with ImageNet m, s, as the
/// Python doubles SGLang passes to minimax_h3_vae_denorm_clamp (narrowed to float by its launcher).
pub const DENORM_MEAN: [f64; 3] = [-2.1179039301310043, -2.0357142857142856, -1.8044444444444445];
pub const DENORM_STD: [f64; 3] = [4.366812227074235, 4.464285714285714, 4.444444444444445];

/// klvae.split_tiles(input_len, is_decoder=True) -> (starts, overlaps), every tile `DECODER_TILE` long.
pub fn split_tiles(input_len: i64) -> (Vec<i64>, Vec<i64>) {
    let tile = DECODER_TILE;
    if tile >= input_len {
        return (vec![0], vec![]);
    }
    let mut n = (input_len + tile - 1) / tile;
    let (mut overlaps, remaining) = loop {
        let overlaps = vec![TILE_OVERLAP_MIN; (n - 1) as usize];
        let remaining = tile * n - overlaps.iter().sum::<i64>() - input_len;
        if remaining < 0 {
            n += 1;
        } else {
            break (overlaps, remaining);
        }
    };
    for i in 0..(remaining / VAE_RATIO) as usize {
        let k = i % (n as usize - 1);
        overlaps[k] += VAE_RATIO;
    }
    let mut starts = vec![0];
    for o in &overlaps {
        starts.push(starts.last().unwrap() + tile - o);
    }
    (starts, overlaps)
}

/// decode_temporal for an untrimmed latent of `tokens` frames: (windows, output frames). Only the
/// configuration this checkpoint uses (no isolated frames, no token padding) is supported.
pub fn temporal_plan(tokens: i64) -> Result<(i64, i64), String> {
    let pseudo = tokens + TOKEN_DROP;
    if pseudo % TOKENS_CHUNK != 0 {
        return Err(format!("{tokens} latent frames need temporal token padding, which is not implemented"));
    }
    let windows = pseudo / TOKENS_CHUNK - 1;
    let chunk_dec = TOKENS_CHUNK * VAE_RATIO_T;
    let mut total = 0;
    let mut tail = 0;
    for i in 0..windows {
        let start = i * TOKENS_CHUNK;
        let len = (start + TOKENS_CHUNK + TOKEN_OVERLAP).min(tokens) - start.min(tokens);
        if len != TOKENS_CHUNK + TOKEN_OVERLAP {
            return Err(format!("window {i} has {len} latent frames, expected {}", TOKENS_CHUNK + TOKEN_OVERLAP));
        }
        let frames = len * VAE_RATIO_T;
        total += (chunk_dec.min(frames) - FRAME_PRE_PADDING).max(0);
        tail = ((2 * chunk_dec).min(frames) - chunk_dec - FRAME_PRE_PADDING).max(0);
    }
    Ok((windows, total + tail))
}

/// Frame counts of the successive `write_part` calls of _decode_temporal_streaming (each one is handed to
/// `on_frames` as soon as it is written): every window's first chunk, then the last window's tail.
pub fn temporal_writes(tokens: i64) -> Result<Vec<i64>, String> {
    let (windows, frames) = temporal_plan(tokens)?;
    let chunk_dec = TOKENS_CHUNK * VAE_RATIO_T;
    let win = (TOKENS_CHUNK + TOKEN_OVERLAP) * VAE_RATIO_T;
    let mut out = vec![chunk_dec.min(win) - FRAME_PRE_PADDING; windows as usize];
    out.push((2 * chunk_dec).min(win) - chunk_dec - FRAME_PRE_PADDING);
    if out.iter().sum::<i64>() != frames {
        return Err("temporal writes do not add up to the planned frames".into());
    }
    Ok(out)
}

/// Whole-video decode on one device: every window's 28 tiles (the eight ranks' round-robin tile
/// batches run one after another), the spatial assembly, and the streaming temporal write.
pub struct VideoVae<'a> {
    pub dec: VideoDecoder<'a>,
    lat_h: i64,
    lat_w: i64,
    y0: Vec<i64>,
    x0: Vec<i64>,
    yov: Vec<i64>,
    xov: Vec<i64>,
    tile_in: DeviceBuf,
    tiles: DeviceBuf,
    pub window: DeviceBuf,
    overlap: DeviceBuf,
    per_rank: i64,
    /// tile-parallel world of the current canvas: TILE_WORLD, or 1 when the canvas has fewer tiles than
    /// ranks (klvae.tiled_decode: every rank then decodes every tile locally, no gather)
    world: i64,
    rank: Option<i64>,
    cap_hw: i64,
    cap_slots: i64,
}

/// klvae.tiled_decode's tile ownership for a canvas of `n` tiles: (world, tiles per rank).
pub fn tile_world(n: i64) -> (i64, i64) {
    let world = if TILE_WORLD > n { 1 } else { TILE_WORLD };
    (world, (n + world - 1) / world)
}

/// (tile-batch sizes run on each rank, gather slots) for a canvas of `h` x `w` pixels: the b values the
/// decoder forward sees (R3 G1: each needs its residual-add specialization).
pub fn canvas_tile_batches(h: i64, w: i64) -> (Vec<i64>, i64) {
    let n = (split_tiles(h).0.len() * split_tiles(w).0.len()) as i64;
    let (world, per_rank) = tile_world(n);
    let mut bs: Vec<i64> = (0..world.min(n)).map(|r| (n - r + world - 1) / world).collect();
    bs.sort();
    bs.dedup();
    (bs, world * per_rank)
}

/// klvae `_all_gather_tiled_results`: an in-place equal-shape all-gather of `count` f32 per rank into
/// `recv` (rank r's block at element r * count), enqueued on `stream`.
pub type TileGather<'g> = &'g dyn Fn(DevPtr, usize, DevPtr) -> Result<(), String>;

const WINDOW_LATENT: i64 = TOKENS_CHUNK + TOKEN_OVERLAP;
const WINDOW_FRAMES: i64 = WINDOW_LATENT * VAE_RATIO_T;
const TILE_ELEMS: i64 = 3 * WINDOW_FRAMES * DECODER_TILE * DECODER_TILE;

impl<'a> VideoVae<'a> {
    /// For latents of spatial size `lat_h` x `lat_w` (pixels x16).
    pub fn new(dec: VideoDecoder<'a>, lat_h: i64, lat_w: i64) -> Result<Self, String> {
        let (_, slots) = canvas_tile_batches(lat_h * VAE_RATIO, lat_w * VAE_RATIO);
        Self::with_capacity(dec, lat_h, lat_w, lat_h * lat_w * VAE_RATIO * VAE_RATIO, slots)
    }

    /// Buffers for canvases of up to `cap_hw` pixels and `cap_slots` gathered tiles, set up for `lat_h` x
    /// `lat_w` (R3 G1: one decoder for every accepted canvas, `set_geometry` per request).
    pub fn with_capacity(dec: VideoDecoder<'a>, lat_h: i64, lat_w: i64, cap_hw: i64, cap_slots: i64)
                         -> Result<Self, String> {
        let ops = dec.ops;
        let tile_in = ops.alloc((dec.max_batch * LATENT_C * LATENT_VOL * 4) as usize)?;
        // padded to per_rank tiles for every rank (the equal-shape gather layout)
        let tiles = ops.alloc((cap_slots * TILE_ELEMS * 4) as usize)?;
        let window = ops.alloc((3 * WINDOW_FRAMES * cap_hw * 4) as usize)?;
        let overlap = ops.alloc((3 * FRAME_OVERLAP * cap_hw * 4) as usize)?;
        let mut v = VideoVae { dec, lat_h: 0, lat_w: 0, y0: vec![], x0: vec![], yov: vec![], xov: vec![], tile_in, tiles,
                               window, overlap, per_rank: 0, world: TILE_WORLD, rank: None, cap_hw, cap_slots };
        v.set_geometry(lat_h, lat_w)?;
        Ok(v)
    }

    /// Re-targets the tiling at latents of spatial size `lat_h` x `lat_w`; fails (unchanged) when the canvas
    /// exceeds the buffers or needs a tile batch the decoder was not built for.
    pub fn set_geometry(&mut self, lat_h: i64, lat_w: i64) -> Result<(), String> {
        let (h, w) = (lat_h * VAE_RATIO, lat_w * VAE_RATIO);
        let (y0, yov) = split_tiles(h);
        let (x0, xov) = split_tiles(w);
        if y0.iter().chain(x0.iter()).any(|v| v % VAE_RATIO != 0) {
            return Err("tile starts are not multiples of the VAE ratio".into());
        }
        if h < DECODER_TILE || w < DECODER_TILE {
            return Err(format!("canvas {w}x{h}: a side under {DECODER_TILE} px decodes as a smaller tile, \
                                which is not implemented"));
        }
        let n = (y0.len() * x0.len()) as i64;
        let (world, per_rank) = tile_world(n);
        if per_rank > self.dec.max_batch {
            return Err(format!("{per_rank} tiles per rank exceed the decoder batch {}", self.dec.max_batch));
        }
        if h * w > self.cap_hw || world * per_rank > self.cap_slots {
            return Err(format!("canvas {w}x{h} exceeds the decoder buffers ({} px, {} tiles)", self.cap_hw,
                               self.cap_slots));
        }
        (self.lat_h, self.lat_w, self.y0, self.x0, self.yov, self.xov) = (lat_h, lat_w, y0, x0, yov, xov);
        (self.world, self.per_rank) = (world, per_rank);
        Ok(())
    }

    /// Decode as `rank` of TILE_WORLD processes: only this rank's round-robin tiles run here, and the
    /// gather passed to `decode_video_streamed` (NCCL all-gather) brings every rank's tile batch into
    /// the tile buffer, as SGLang's parallel tiling does; every rank then assembles the whole window.
    pub fn distribute(&mut self, rank: i64) {
        self.rank = Some(rank);
    }

    pub fn height(&self) -> i64 {
        self.lat_h * VAE_RATIO
    }

    pub fn width(&self) -> i64 {
        self.lat_w * VAE_RATIO
    }

    /// One temporal window: `z` points at latent [1, 24, 7, lat_h, lat_w] read through element strides
    /// `zs` = (c, t, y, x). Writes the assembled window [1, 3, 28, H, W] (contiguous) to `self.window`.
    pub fn decode_window(&self, z: DevPtr, zs: [i64; 4]) -> Result<(), String> {
        self.decode_window_with(z, zs, None)
    }

    fn decode_window_with(&self, z: DevPtr, zs: [i64; 4], gather: Option<TileGather>) -> Result<(), String> {
        let s = self.dec.st();
        if self.rank.is_some() != gather.is_some() {
            return Err("a distributed decode needs the tile gather (and only it)".into());
        }
        let (rows, cols) = (self.y0.len(), self.x0.len());
        let n = (rows * cols) as i64;
        let tile_lat = DECODER_TILE / VAE_RATIO;
        let world = self.world;
        let mut slot = vec![0i64; n as usize];
        for rank in 0..world.min(n) {
            let local: Vec<i64> = (rank..n).step_by(world as usize).collect();
            let base = rank * self.per_rank;
            for (b, &k) in local.iter().enumerate() {
                slot[k as usize] = (base + b as i64) * TILE_ELEMS;
            }
            if world > 1 && self.rank.is_some_and(|r| r != rank) {
                continue; // another process decodes these tiles
            }
            for (b, &k) in local.iter().enumerate() {
                let (i, j) = ((k as usize) / cols, (k as usize) % cols);
                let src = (self.y0[i] / VAE_RATIO) * zs[2] + (self.x0[j] / VAE_RATIO) * zs[3];
                let src = unsafe { (z as *mut f32).add(src as usize) as DevPtr };
                dec::permute_copy_f32(s, off(&self.tile_in, b as i64 * LATENT_C * LATENT_VOL * 4), src,
                                      &[LATENT_C, WINDOW_LATENT, tile_lat, tile_lat], &zs)?;
            }
            self.dec.forward(p(&self.tile_in), local.len() as i64, off(&self.tiles, base * TILE_ELEMS * 4))?;
        }
        if let (Some(gather), true) = (gather, world > 1) {
            // the padding tiles of short ranks are gathered too but never read by the assembly; a canvas of
            // fewer tiles than ranks is decoded whole on every rank (no gather), as klvae does
            gather(p(&self.tiles), (self.per_rank * TILE_ELEMS) as usize, s)?;
        }
        let i32s = |v: &[i64]| v.iter().map(|&x| x as i32).collect::<Vec<i32>>();
        dec::tile_assemble_f32(s, p(&self.window), p(&self.tiles), (DECODER_TILE as i32, DECODER_TILE as i32),
                               &i32s(&self.y0), &i32s(&self.x0), &i32s(&self.yov), &i32s(&self.xov), &slot,
                               3 * WINDOW_FRAMES)
    }

    /// decode_base / _decode_temporal_streaming: `z` contiguous latent [1, 24, tokens, lat_h, lat_w] ->
    /// `out` contiguous [1, 3, frames, H, W]; returns `frames`.
    pub fn decode_video(&self, z: DevPtr, tokens: i64, out: DevPtr) -> Result<i64, String> {
        self.decode_video_streamed(z, tokens, out, None, &mut |_, _| Ok(()))
    }

    /// decode_video with `on_frames(start, count)` called after each write of frames [start, start +
    /// count) to `out` has been enqueued (decode_base's `on_frames` hand-over).
    pub fn decode_video_streamed(&self, z: DevPtr, tokens: i64, out: DevPtr, gather: Option<TileGather>,
                                 on_frames: &mut dyn FnMut(i64, i64) -> Result<(), String>) -> Result<i64, String> {
        let (windows, frames) = temporal_plan(tokens)?;
        let s = self.dec.st();
        let (h, w) = (self.height(), self.width());
        let hw = h * w;
        let zs = [tokens * self.lat_h * self.lat_w, self.lat_h * self.lat_w, self.lat_w, 1];
        let win_strides = [3 * WINDOW_FRAMES * hw, WINDOW_FRAMES * hw, hw, w, 1];
        let out_sizes = [1, 3, frames, h, w];
        let out_strides = [3 * frames * hw, frames * hw, hw, w, 1];
        let ov_sizes = [1, 3, FRAME_OVERLAP, h, w];
        let ov_strides = [3 * FRAME_OVERLAP * hw, FRAME_OVERLAP * hw, hw, w, 1];
        let chunk_dec = TOKENS_CHUNK * VAE_RATIO_T;
        let mut write_pos = 0i64;
        let mut have_overlap = false;
        let mut write = |part: DevPtr, sizes: &[i64; 5], strides: &[i64; 5], blend: bool| -> Result<(), String> {
            let count = sizes[2].min(frames - write_pos).max(0);
            if count == 0 {
                return Ok(());
            }
            let (ov, extent) = if blend {
                ((p(&self.overlap), &ov_sizes, &ov_strides), FRAME_OVERLAP.min(sizes[2]))
            } else {
                ((part, sizes, strides), 0)
            };
            self.dec.vae.temporal_blend_write(s, (part, sizes, strides), ov, (out, &out_sizes, &out_strides),
                                              write_pos, count, extent)?;
            on_frames(write_pos, count)?;
            write_pos += count;
            Ok(())
        };
        for i in 0..windows {
            let zi = unsafe { (z as *mut f32).add((i * TOKENS_CHUNK * zs[1]) as usize) as DevPtr };
            self.decode_window_with(zi, zs, gather)?;
            // j = 0: frames [0, 20)[3:] written (blended with the previous window's tail); j = 1: frames
            // [20, 28)[3:] become the next overlap (.contiguous()).
            let first = [1, 3, chunk_dec.min(WINDOW_FRAMES) - FRAME_PRE_PADDING, h, w];
            write(off(&self.window, FRAME_PRE_PADDING * hw * 4), &first, &win_strides, have_overlap)?;
            let rest = WINDOW_FRAMES.min(2 * chunk_dec) - chunk_dec - FRAME_PRE_PADDING;
            if rest != FRAME_OVERLAP {
                return Err(format!("window tail of {rest} frames, expected {FRAME_OVERLAP}"));
            }
            dec::permute_copy_f32(s, p(&self.overlap), off(&self.window, (chunk_dec + FRAME_PRE_PADDING) * hw * 4),
                                  &[3, rest, h, w], &win_strides[1..])?;
            have_overlap = true;
        }
        if have_overlap {
            write(p(&self.overlap), &ov_sizes, &ov_strides, false)?;
        }
        if write_pos != frames {
            return Err(format!("wrote {write_pos} frames, planned {frames}"));
        }
        Ok(frames)
    }

    /// The streaming consumer's de-normalisation of frames [start, start + count) of the decoded video
    /// `dec` ([1, 3, frames, H, W] contiguous) into a fresh contiguous `out` [1, 3, count, H, W].
    pub fn denorm_frames(&self, dec: DevPtr, frames: i64, start: i64, count: i64, out: DevPtr) -> Result<(), String> {
        let (h, w) = (self.height(), self.width());
        let hw = h * w;
        let sizes = [1, 3, count, h, w];
        let strides = [3 * frames * hw, frames * hw, hw, w, 1];
        let v = unsafe { (dec as *mut f32).add((start * hw) as usize) as DevPtr };
        self.dec.vae.denorm_clamp(self.dec.st(), (v, &sizes, &strides), out, DENORM_MEAN, DENORM_STD)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_of_the_768x1344_canvas() {
        assert_eq!(split_tiles(768), (vec![0, 160, 336, 512], vec![96, 80, 80]));
        assert_eq!(split_tiles(1344), (vec![0, 176, 352, 528, 704, 896, 1088], vec![80, 80, 80, 80, 64, 64]));
        assert_eq!(split_tiles(256), (vec![0], vec![]));
    }

    #[test]
    fn temporal_plan_of_37_tokens() {
        assert_eq!(temporal_plan(37), Ok((7, 124)));
        assert_eq!(temporal_writes(37), Ok(vec![17, 17, 17, 17, 17, 17, 17, 5]));
        assert!(temporal_plan(36).is_err());
    }

    #[test]
    fn denorm_constants_are_the_python_doubles() {
        let (m, s) = ([0.485f64, 0.456, 0.406], [0.229f64, 0.224, 0.225]);
        for c in 0..3 {
            assert_eq!(DENORM_MEAN[c], -m[c] / s[c]);
            assert_eq!(DENORM_STD[c], 1.0 / s[c]);
        }
        let bits: Vec<u32> = DENORM_MEAN.iter().chain(DENORM_STD.iter()).map(|&v| (v as f32).to_bits()).collect();
        assert_eq!(bits, [3221719997, 3221375269, 3219585033, 1082899693, 1083104110, 1083062500]);
    }

    #[test]
    fn inv_freq_matches_torch_cpu() {
        // torch: 1 / 100.0 ** torch.arange(0, 1, 6 / 48, dtype=torch.float32) (venv 0.5.23, CPU)
        let want = [1.0f32, 0.5623413324356079, 0.3162277638912201, 0.17782793939113617, 0.10000000149011612,
                    0.05623412877321243, 0.03162277862429619, 0.017782794311642647];
        assert_eq!(rope_inv_freq(), want);
    }

    #[test]
    fn f16_rounding() {
        assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xc000);
        assert_eq!(f32_to_f16_bits(65504.0), 0x7bff);
        assert_eq!(f32_to_f16_bits(65520.0), 0x7c00); // rounds up to inf
        assert_eq!(f32_to_f16_bits(1.0 + 1.0 / 2048.0), 0x3c00); // tie -> even
        assert_eq!(f32_to_f16_bits(1.0 + 3.0 / 2048.0), 0x3c02); // tie -> even (up)
        assert_eq!(f32_to_f16_bits(5.960_464_5e-8), 0x0001); // smallest subnormal
        assert_eq!(f32_to_f16_bits(0.1), 0x2e66);
    }

    #[test]
    fn angles_follow_the_fp16_id_chain() {
        let a = rope_angles();
        assert_eq!(a.len(), (TOKENS * ROPE_HALF) as usize);
        // token 0, t axis: id = h(h(2 * h(0.5 * (1/7))) - 1), angle = h(2pi * id) * inv_freq[0]
        let id = round_half(round_half(2.0 * round_half(0.5f32 * (1.0f32 / 7.0))) - 1.0);
        assert_eq!(a[0], round_half((2.0 * std::f64::consts::PI) as f32 * id));
        assert!(a[(PATCHES * ROPE_HALF) as usize..].iter().all(|&v| v == 0.0));
    }
}
