//! R3 G2a A2, host side of the fl2va key-frame VAE encoding (SGLang 0.5.23 klvae `encode_images` under
//! `minimax_h3_encode_keyframe_cond_rows`), the parts that reproduce bit for bit on the host
//! (reports/mxh3/r3/g2/vae-enc/INVENTORY.md, host_checks.json):
//!   preprocess   u8 HWC -> f32 [3, H, W]: x * (float)(1/255) (CUDA div by a CPU scalar = mul by its reciprocal),
//!                then (x - mean) / std per channel (Normalize: sub_ / div_, IEEE division)
//!   split_tiles  klvae.split_tiles(is_decoder=False): tile 256, overlap_min 64, vae_ratio 16
//!   ownership    tiles round-robin over the tile-parallel world (8); fewer tiles than 8 -> local (world 1)
//!   assemble     klvae._assemble_tiles on the moments [48, H/16, W/16]: vertical blend with the original tile
//!                above, then horizontal blend with the original tile to the left, crop, copy; blend weights
//!                wb = pos * (float)(1/ext), wa = 1 - wb; out = a*wa, out += b*wb (two roundings, no FMA)
//!   posterior    mean, logvar = chunk(moments); logvar.clamp(-30, 20); std = exp(0.5 * logvar) — the exp runs on
//!                the device (host exp differs); z = noise * std, then + mean (two roundings); noise = CPU randn
//!                seed 42 [1, 24, 1, h, w]
//!   rows         fp16 latent = RNE(z); rows = patchify((float(fp16) - latents_mean) / latents_std) -> [n, 96]
//! English-only code.

pub const TILE: usize = 256;
pub const TILE_OVERLAP_MIN: usize = 64;
pub const VAE_RATIO: usize = 16;
pub const TILE_WORLD: usize = 8;
pub const MOMENTS: usize = 48;
pub const LATENT: usize = 24;
pub const POSTERIOR_SEED: u64 = 42;
pub const PIXEL_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const PIXEL_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// klvae.split_tiles(input_len, is_decoder=False) -> (starts, lens, overlaps).
pub fn split_tiles(input_len: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    if TILE >= input_len {
        return (vec![0], vec![input_len], vec![]);
    }
    let mut n = input_len.div_ceil(TILE);
    let (mut overlaps, remaining) = loop {
        let overlaps = vec![TILE_OVERLAP_MIN; n - 1];
        let total = TILE * n;
        let used = overlaps.iter().sum::<usize>() + input_len;
        if total < used {
            n += 1;
        } else {
            break (overlaps, total - used);
        }
    };
    for i in 0..remaining / VAE_RATIO {
        let k = i % (n - 1);
        overlaps[k] += VAE_RATIO;
    }
    let mut starts = vec![0];
    for o in &overlaps {
        starts.push(starts.last().unwrap() + TILE - o);
    }
    (starts, vec![TILE; n], overlaps)
}

/// The tile grid of one key frame (pixel units) and the tile-parallel world it is encoded with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TilePlan {
    pub width: usize,
    pub height: usize,
    pub ys: Vec<usize>,
    pub yl: Vec<usize>,
    pub yo: Vec<usize>,
    pub xs: Vec<usize>,
    pub xl: Vec<usize>,
    pub xo: Vec<usize>,
    /// TILE_WORLD, or 1 when there are fewer tiles than ranks (every rank encodes all, no gather).
    pub world: usize,
}

impl TilePlan {
    pub fn new(width: usize, height: usize) -> Result<TilePlan, String> {
        if width % VAE_RATIO != 0 || height % VAE_RATIO != 0 || width == 0 || height == 0 {
            return Err(format!("vae encode: canvas {width}x{height} is not a multiple of {VAE_RATIO}"));
        }
        let (ys, yl, yo) = split_tiles(height);
        let (xs, xl, xo) = split_tiles(width);
        let n = ys.len() * xs.len();
        let world = if n >= TILE_WORLD { TILE_WORLD } else { 1 };
        Ok(TilePlan { width, height, ys, yl, yo, xs, xl, xo, world })
    }
    pub fn tiles(&self) -> usize {
        self.ys.len() * self.xs.len()
    }
    /// Global tile ids rank `rank` encodes, in order (k = m * world + rank).
    pub fn owned(&self, rank: usize) -> Vec<usize> {
        let r = if self.world == 1 { 0 } else { rank };
        (r..self.tiles()).step_by(self.world).collect()
    }
    /// Tile k's pixel window (y0, x0, h, w).
    pub fn window(&self, k: usize) -> (usize, usize, usize, usize) {
        let (i, j) = (k / self.xs.len(), k % self.xs.len());
        (self.ys[i], self.xs[j], self.yl[i], self.xl[j])
    }
    pub fn latent_hw(&self) -> (usize, usize) {
        (self.height / VAE_RATIO, self.width / VAE_RATIO)
    }
}

/// u8 HWC (RGB) -> f32 [3, H, W], as SGLang's processor feeds the encoder.
pub fn preprocess(rgb: &[u8], width: usize, height: usize) -> Result<Vec<f32>, String> {
    if rgb.len() != width * height * 3 {
        return Err(format!("vae encode: {} bytes for a {width}x{height} RGB frame", rgb.len()));
    }
    let inv = (1.0f64 / 255.0) as f32;
    let plane = width * height;
    let mut out = vec![0f32; 3 * plane];
    for (p, px) in rgb.chunks_exact(3).enumerate() {
        for c in 0..3 {
            let x = px[c] as f32 * inv;
            out[c * plane + p] = (x - PIXEL_MEAN[c]) / PIXEL_STD[c];
        }
    }
    Ok(out)
}

/// klvae.blend along one axis of [C, h, w] tiles: returns b with its first `ext` lines blended with a's last.
fn blend(a: &[f32], ah: usize, aw: usize, b: &[f32], bh: usize, bw: usize, ext: usize, vertical: bool) -> Vec<f32> {
    let ext = if vertical { ext.min(ah).min(bh) } else { ext.min(aw).min(bw) };
    let inv = (1.0f64 / ext as f64) as f32;
    let wb: Vec<f32> = (0..ext).map(|p| p as f32 * inv).collect();
    let wa: Vec<f32> = wb.iter().map(|w| 1.0 - w).collect();
    let c = b.len() / (bh * bw);
    let mut out = b.to_vec();
    for ch in 0..c {
        for y in 0..bh {
            for x in 0..bw {
                let (p, ay, ax) = if vertical {
                    if y >= ext {
                        continue;
                    }
                    (y, ah - ext + y, x)
                } else {
                    if x >= ext {
                        continue;
                    }
                    (x, y, aw - ext + x)
                };
                let av = a[(ch * ah + ay) * aw + ax];
                let bv = b[(ch * bh + y) * bw + x];
                let t = av * wa[p];
                let u = bv * wb[p];
                out[(ch * bh + y) * bw + x] = t + u;
            }
        }
    }
    out
}

/// klvae._assemble_tiles on the moments of every tile (global order, each [48, th, tw] in latent units) ->
/// [48, H/16, W/16].
pub fn assemble(plan: &TilePlan, tiles: &[Vec<f32>]) -> Result<Vec<f32>, String> {
    if tiles.len() != plan.tiles() {
        return Err(format!("vae encode: {} tiles, plan has {}", tiles.len(), plan.tiles()));
    }
    let (ny, nx) = (plan.ys.len(), plan.xs.len());
    let th: Vec<usize> = plan.yl.iter().map(|v| v / VAE_RATIO).collect();
    let tw: Vec<usize> = plan.xl.iter().map(|v| v / VAE_RATIO).collect();
    let yo: Vec<usize> = plan.yo.iter().map(|v| v / VAE_RATIO).collect();
    let xo: Vec<usize> = plan.xo.iter().map(|v| v / VAE_RATIO).collect();
    for (k, t) in tiles.iter().enumerate() {
        if t.len() != MOMENTS * th[k / nx] * tw[k % nx] {
            return Err(format!("vae encode: tile {k} has {} values", t.len()));
        }
    }
    let (oh, ow) = plan.latent_hw();
    let mut out = vec![0f32; MOMENTS * oh * ow];
    let mut y0 = 0;
    for i in 0..ny {
        let row_h = th[i] - if i + 1 < ny { yo[i] } else { 0 };
        let mut x0 = 0;
        for j in 0..nx {
            let k = i * nx + j;
            let (mut t, h, w) = (tiles[k].clone(), th[i], tw[j]);
            if i > 0 {
                t = blend(&tiles[k - nx], th[i - 1], tw[j], &t, h, w, yo[i - 1], true);
            }
            if j > 0 {
                t = blend(&tiles[k - 1], th[i], tw[j - 1], &t, h, w, xo[j - 1], false);
            }
            let ch = h - if i + 1 < ny { yo[i] } else { 0 };
            let cw = w - if j + 1 < nx { xo[j] } else { 0 };
            for c in 0..MOMENTS {
                for y in 0..ch {
                    let src = (c * h + y) * w;
                    let dst = (c * oh + y0 + y) * ow + x0;
                    out[dst..dst + cw].copy_from_slice(&t[src..src + cw]);
                }
            }
            x0 += cw;
        }
        y0 += row_h;
    }
    Ok(out)
}

/// The exp argument of the posterior: 0.5 * clamp(logvar, -30, 20), [24, h, w] (moments channels 24..48).
pub fn half_logvar(moments: &[f32]) -> Vec<f32> {
    let half = moments.len() / 2;
    moments[half..].iter().map(|&v| v.clamp(-30.0, 20.0) * 0.5).collect()
}

/// z = noise * std, then + mean (two roundings), with std = exp(half_logvar) from the device.
pub fn posterior_z(moments: &[f32], std: &[f32], noise: &[f32]) -> Result<Vec<f32>, String> {
    let half = moments.len() / 2;
    if std.len() != half || noise.len() != half {
        return Err(format!("vae encode: posterior sizes {} / {} / {}", moments.len(), std.len(), noise.len()));
    }
    Ok((0..half).map(|i| {
        let t = noise[i] * std[i];
        t + moments[i]
    }).collect())
}

/// The posterior noise: torch.manual_seed(42); torch.randn(1, 24, 1, h, w) on the CPU.
#[cfg(feature = "sgl-gate")]
pub fn posterior_noise(h: usize, w: usize) -> Vec<f32> {
    crate::sgl_noise::randn(LATENT * h * w, POSTERIOR_SEED)
}

/// f32 -> IEEE half, round to nearest even (torch .to(float16)).
pub fn f16_rne(x: f32) -> u16 {
    half_from_f32(x)
}

fn half_from_f32(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 | (man >> 13) as u16 } else { 0 };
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
        let half = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let mid = 1 << (shift - 1);
        let up = rem > mid || (rem == mid && (half & 1) == 1);
        return sign | (half + up as u32) as u16;
    }
    let half = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    let up = rem > 0x1000 || (rem == 0x1000 && (half & 1) == 1);
    sign | (half + up as u32) as u16
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            let mut e = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// fp16 latent [24, h, w] -> cond rows [(h/2) * (w/2), 96]: (x - mean_c) / std_c, then patchify (1, 2, 2)
/// with the channel-major (c, r=1, p, q) feature order (einsum nctrhpwq -> nthwcrpq).
pub fn cond_rows(latent_f16: &[u16], h: usize, w: usize, lmean: &[f32], lstd: &[f32]) -> Result<Vec<f32>, String> {
    if latent_f16.len() != LATENT * h * w || lmean.len() != LATENT || lstd.len() != LATENT || h % 2 != 0 || w % 2 != 0 {
        return Err(format!("vae encode: rows of a {}-value latent {h}x{w}", latent_f16.len()));
    }
    let (hh, wh) = (h / 2, w / 2);
    let mut out = vec![0f32; hh * wh * LATENT * 4];
    for y in 0..hh {
        for x in 0..wh {
            let row = (y * wh + x) * LATENT * 4;
            for c in 0..LATENT {
                for p in 0..2 {
                    for q in 0..2 {
                        let v = f16_to_f32(latent_f16[(c * h + 2 * y + p) * w + 2 * x + q]);
                        out[row + c * 4 + p * 2 + q] = (v - lmean[c]) / lstd[c];
                    }
                }
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------------------------
// The per-tile encoder program (EncoderFCN3D + quant_conv on one [1, 3, 1, 256, 256] tile, every D = 1), as the
// ATen op sequence SGLang runs (reports/mxh3/r3/g2/vae-enc/INVENTORY.md 1.1-1.4, tile_ops_256x256.json):
//   3x3x3 conv (Same3): reflection_pad3d (1,1,1,1) -> constant_pad_nd 2 leading zero frames (zero + copy) ->
//                       cudnn conv -> bias add_
//   Downsample (Down):  reflection_pad3d (0,1,0,1) -> zero-width reflection_pad3d copy -> 2 zero frames ->
//                       strided conv -> bias add_
//   nin 1x1 (Nin):      zero-width reflection_pad3d copy -> conv -> bias add_
//   quant_conv (Plain): conv -> bias add_
//   norm_silu:          GroupNorm(32, eps 1e-6) out of place, then SiLU in place
//   resnet tail:        h.add_(x) (x through nin_shortcut where the width changes)
// ---------------------------------------------------------------------------------------------------------------

pub const GN_GROUPS: i64 = 32;
pub const GN_EPS: f32 = 1e-6;
pub const TILE_MOMENTS: usize = MOMENTS * 16 * 16;
const CH: [usize; 6] = [128, 256, 256, 512, 512, 1024];
const SPACE_DOWN: [usize; 6] = [2, 2, 2, 2, 1, 1];
const TIME_DOWN: [usize; 6] = [1, 2, 2, 1, 1, 1];

/// One conv plan of the H0a cuDNN ledger (backend_ledger.json engine + knobs, frontend_ledger.json workspace and
/// plan name; identical on all 8 ranks, one config per signature, history-independent).
#[derive(Debug)]
pub struct Plan {
    pub layer: &'static str,
    pub x: [i64; 5],
    pub w: [i64; 5],
    pub stride: [i64; 3],
    pub engine: i64,
    pub knobs: &'static str,
    pub ws: i64,
    pub tag: &'static str,
}

pub const PLANS: [Plan; 19] = [
    Plan { layer: "conv_in", x: [1, 3, 3, 258, 258], w: [128, 3, 3, 3, 3], stride: [1, 1, 1], engine: 48, knobs: "LDGA=0,LDGC=1,STAGES=0,TILEK=2,TILE_SIZE=2", ws: 35992224, tag: "ConvFwd_eng48_k2=2_k6=0_k13=2_k14=0_k22=1" },
    Plan { layer: "c128", x: [1, 128, 3, 258, 258], w: [128, 128, 3, 3, 3], stride: [1, 1, 1], engine: 73, knobs: "CTA_COUNT=1,SPLIT_K_SLC=1,STREAM_K=0,TILEK=2,TILE_CGA_M=2,TILE_CGA_N=1,TILE_M=4,TILE_N=3", ws: 137566224, tag: "ConvFwd_eng73_k13=2_k17=1_k27=2_k28=1_k37=1_k38=0_k40=4_k41=3" },
    Plan { layer: "c128", x: [1, 128, 3, 257, 257], w: [128, 128, 3, 3, 3], stride: [1, 2, 2], engine: 73, knobs: "CTA_COUNT=1,SPLIT_K_SLC=1,STREAM_K=0,TILEK=2,TILE_CGA_M=2,TILE_CGA_N=1,TILE_M=4,TILE_N=3", ws: 111609360, tag: "ConvFwd_eng73_k13=2_k17=1_k27=2_k28=1_k37=1_k38=0_k40=4_k41=3" },
    Plan { layer: "c128_256", x: [1, 128, 3, 130, 130], w: [256, 128, 3, 3, 3], stride: [1, 1, 1], engine: 73, knobs: "CTA_COUNT=1,SPLIT_K_SLC=1,STREAM_K=0,TILEK=2,TILE_CGA_M=2,TILE_CGA_N=1,TILE_M=4,TILE_N=3", ws: 46274576, tag: "ConvFwd_eng73_k13=2_k17=1_k27=2_k28=1_k37=1_k38=0_k40=4_k41=3" },
    Plan { layer: "c256", x: [1, 256, 3, 130, 130], w: [256, 256, 3, 3, 3], stride: [1, 1, 1], engine: 73, knobs: "CTA_COUNT=1,SPLIT_K_SLC=1,STREAM_K=1,TILEK=2,TILE_CGA_M=2,TILE_CGA_N=1,TILE_M=4,TILE_N=3", ws: 92550224, tag: "ConvFwd_eng73_k13=2_k17=1_k27=2_k28=1_k37=1_k38=1_k40=4_k41=3" },
    Plan { layer: "nin128_256", x: [1, 128, 1, 128, 128], w: [256, 128, 1, 1, 1], stride: [1, 1, 1], engine: 58, knobs: "WORKSPACE=0", ws: 0, tag: "ConvFwd_eng58_k25=0" },
    Plan { layer: "c256", x: [1, 256, 3, 129, 129], w: [256, 256, 3, 3, 3], stride: [2, 2, 2], engine: 73, knobs: "CTA_COUNT=1,SPLIT_K_SLC=1,STREAM_K=0,TILEK=2,TILE_CGA_M=2,TILE_CGA_N=1,TILE_M=3,TILE_N=3", ws: 62393360, tag: "ConvFwd_eng73_k13=2_k17=1_k27=2_k28=1_k37=1_k38=0_k40=3_k41=3" },
    Plan { layer: "c256", x: [1, 256, 3, 66, 66], w: [256, 256, 3, 3, 3], stride: [1, 1, 1], engine: 73, knobs: "CTA_COUNT=1,SPLIT_K_SLC=1,STREAM_K=1,TILEK=2,TILE_CGA_M=2,TILE_CGA_N=1,TILE_M=4,TILE_N=3", ws: 28848464, tag: "ConvFwd_eng73_k13=2_k17=1_k27=2_k28=1_k37=1_k38=1_k40=4_k41=3" },
    Plan { layer: "c256", x: [1, 256, 3, 65, 65], w: [256, 256, 3, 3, 3], stride: [2, 2, 2], engine: 73, knobs: "CTA_COUNT=1,SPLIT_K_SLC=1,STREAM_K=0,TILEK=2,TILE_CGA_M=2,TILE_CGA_N=1,TILE_M=3,TILE_N=3", ws: 21105680, tag: "ConvFwd_eng73_k13=2_k17=1_k27=2_k28=1_k37=1_k38=0_k40=3_k41=3" },
    Plan { layer: "c256_512", x: [1, 256, 3, 34, 34], w: [512, 256, 3, 3, 3], stride: [1, 1, 1], engine: 73, knobs: "CTA_COUNT=1,SPLIT_K_SLC=1,STREAM_K=0,TILEK=2,TILE_CGA_M=2,TILE_CGA_N=1,TILE_M=3,TILE_N=3", ws: 19804176, tag: "ConvFwd_eng73_k13=2_k17=1_k27=2_k28=1_k37=1_k38=0_k40=3_k41=3" },
    Plan { layer: "c512", x: [1, 512, 3, 34, 34], w: [512, 512, 3, 3, 3], stride: [1, 1, 1], engine: 73, knobs: "CTA_COUNT=1,SPLIT_K_SLC=1,STREAM_K=0,TILEK=2,TILE_CGA_M=2,TILE_CGA_N=1,TILE_M=3,TILE_N=3", ws: 37511184, tag: "ConvFwd_eng73_k13=2_k17=1_k27=2_k28=1_k37=1_k38=0_k40=3_k41=3" },
    Plan { layer: "nin256_512", x: [1, 256, 1, 32, 32], w: [512, 256, 1, 1, 1], stride: [1, 1, 1], engine: 58, knobs: "WORKSPACE=2", ws: 0, tag: "ConvFwd_eng58_k25=2" },
    Plan { layer: "c512", x: [1, 512, 3, 33, 33], w: [512, 512, 3, 3, 3], stride: [1, 2, 2], engine: 73, knobs: "CTA_COUNT=1,SPLIT_K_SLC=1,STREAM_K=0,TILEK=2,TILE_CGA_M=2,TILE_CGA_N=1,TILE_M=3,TILE_N=3", ws: 35526672, tag: "ConvFwd_eng73_k13=2_k17=1_k27=2_k28=1_k37=1_k38=0_k40=3_k41=3" },
    Plan { layer: "c512", x: [1, 512, 3, 18, 18], w: [512, 512, 3, 3, 3], stride: [1, 1, 1], engine: 73, knobs: "CTA_COUNT=1,SPLIT_K_SLC=1,STREAM_K=0,TILEK=2,TILE_CGA_M=2,TILE_CGA_N=1,TILE_M=3,TILE_N=2", ws: 30826512, tag: "ConvFwd_eng73_k13=2_k17=1_k27=2_k28=1_k37=1_k38=0_k40=3_k41=2" },
    Plan { layer: "c512_1024", x: [1, 512, 3, 18, 18], w: [1024, 512, 3, 3, 3], stride: [1, 1, 1], engine: 73, knobs: "CTA_COUNT=1,SPLIT_K_SLC=1,STREAM_K=0,TILEK=2,TILE_CGA_M=2,TILE_CGA_N=1,TILE_M=3,TILE_N=2", ws: 59662352, tag: "ConvFwd_eng73_k13=2_k17=1_k27=2_k28=1_k37=1_k38=0_k40=3_k41=2" },
    Plan { layer: "c1024", x: [1, 1024, 3, 18, 18], w: [1024, 1024, 3, 3, 3], stride: [1, 1, 1], engine: 73, knobs: "CTA_COUNT=1,SPLIT_K_SLC=1,STREAM_K=1,TILEK=2,TILE_CGA_M=2,TILE_CGA_N=1,TILE_M=4,TILE_N=3", ws: 129810640, tag: "ConvFwd_eng73_k13=2_k17=1_k27=2_k28=1_k37=1_k38=1_k40=4_k41=3" },
    Plan { layer: "nin512_1024", x: [1, 512, 1, 16, 16], w: [1024, 512, 1, 1, 1], stride: [1, 1, 1], engine: 58, knobs: "WORKSPACE=2", ws: 0, tag: "ConvFwd_eng58_k25=2" },
    Plan { layer: "conv_out", x: [1, 1024, 3, 18, 18], w: [48, 1024, 3, 3, 3], stride: [1, 1, 1], engine: 73, knobs: "CTA_COUNT=1,SPLIT_K_SLC=1,STREAM_K=1,TILEK=2,TILE_CGA_M=2,TILE_CGA_N=1,TILE_M=4,TILE_N=3", ws: 19300560, tag: "ConvFwd_eng73_k13=2_k17=1_k27=2_k28=1_k37=1_k38=1_k40=4_k41=3" },
    Plan { layer: "quant_conv", x: [1, 48, 1, 16, 16], w: [48, 48, 1, 1, 1], stride: [1, 1, 1], engine: 58, knobs: "WORKSPACE=2", ws: 590080, tag: "ConvFwd_eng58_k25=2" },
];

/// Largest plan workspace (bytes).
pub fn plans_max_ws() -> i64 {
    PLANS.iter().map(|p| p.ws).max().unwrap_or(0)
}

/// Engine + sorted knob set of a cuDNN plan tag ("ConvFwd_eng48_k2=2_..." or "eng48_k2=2_..."): the knob order
/// differs between the frontend log and `getTag`.
pub fn plan_key(tag: &str) -> (String, Vec<String>) {
    let t = tag.strip_prefix("ConvFwd_").unwrap_or(tag);
    let mut parts = t.split('_');
    let engine = parts.next().unwrap_or_default().to_string();
    let mut knobs: Vec<String> = parts.map(str::to_string).collect();
    knobs.sort();
    (engine, knobs)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Buf {
    /// the tile input [3, 256, 256]
    In,
    X,
    U,
    T,
    S,
    /// the tile's moments [48, 16, 16]
    Out,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pad {
    Same3,
    Down,
    Nin,
    Plain,
}

/// G8b C-2: the TensorIterator layouts of the encoder's glue copies and bias add (sgl::loops::iter_layout over the
/// tensors SGLang's EncoderFCN3D builds; H and W are written as one plane dim, which TensorIterator coalesces
/// anyway: both are contiguous in every operand).
/// `x.permute(0, 2, 1, 3, 4).contiguous()` of x [1, C, T, HW]: output [1, T, C, HW].
#[cfg(feature = "sgl-gate")]
pub fn merge_time_layout(c: i64, t: i64, hw: i64) -> Result<mxh3_kernels::sgl::loops::Layout, String> {
    use mxh3_kernels::sgl::loops::{contiguous, iter_layout, F32};
    let xs = contiguous(&[1, c, t, hw]);
    let out = [1, t, c, hw];
    let (o, cs, xp): (&[i64], Vec<i64>, [i64; 4]) = (&out, contiguous(&out), [xs[0], xs[2], xs[1], xs[3]]);
    iter_layout(o, &[o, o], &[&cs, &xp], F32)
}

/// `y.view(1, T, C, HW).permute(0, 2, 1, 3, 4).contiguous()`: output [1, C, T, HW].
#[cfg(feature = "sgl-gate")]
pub fn split_time_layout(c: i64, t: i64, hw: i64) -> Result<mxh3_kernels::sgl::loops::Layout, String> {
    use mxh3_kernels::sgl::loops::{contiguous, iter_layout, F32};
    let ys = contiguous(&[1, t, c, hw]);
    let out = [1, c, t, hw];
    let (o, cs, yp): (&[i64], Vec<i64>, [i64; 4]) = (&out, contiguous(&out), [ys[0], ys[2], ys[1], ys[3]]);
    iter_layout(o, &[o, o], &[&cs, &yp], F32)
}

/// constant_pad_nd's `output.narrow(2, 2, T).copy_(pad)`: output view of [1, C, T + 2, P] (frames 2..), input
/// pad [1, C, T, P] contiguous.
#[cfg(feature = "sgl-gate")]
pub fn zero_frames_layout(c: i64, t: i64, plane: i64) -> Result<mxh3_kernels::sgl::loops::Layout, String> {
    use mxh3_kernels::sgl::loops::{contiguous, iter_layout, F32};
    let shape = [1, c, t, plane];
    let o: &[i64] = &shape;
    iter_layout(o, &[o, o], &[&contiguous(&[1, c, t + 2, plane]), &contiguous(o)], F32)
}

/// `output.add_(bias.reshape(1, C, 1, 1, 1))` over the conv output `yd` [1, C, T, H, W]: operands (out, out, bias).
#[cfg(feature = "sgl-gate")]
pub fn bias_layout(yd: &[i64; 5]) -> Result<mxh3_kernels::sgl::loops::Layout, String> {
    use mxh3_kernels::sgl::loops::{contiguous, iter_layout, F32};
    let cs = contiguous(yd);
    let bs = [1, yd[1], 1, 1, 1];
    let (y, b): (&[i64], &[i64]) = (yd, &bs);
    iter_layout(y, &[y, y, b], &[&cs, &cs, &contiguous(b)], F32)
}

/// G8b C-2: the kind of one glue call of the encoder (what SGLang's EncoderFCN3D runs there).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum GlueKind {
    /// `x.permute(0, 2, 1, 3, 4).contiguous()` before a time-isolated GroupNorm
    MergeTime,
    /// `.permute(0, 2, 1, 3, 4).contiguous()` after it
    SplitTime,
    /// constant_pad_nd's narrow + copy_ of the causal time padding (two zero frames in front)
    ZeroFrames,
    /// the conv's `output.add_(bias.reshape(1, C, 1, 1, 1))`
    Bias,
    /// F.silu(inplace)
    Silu,
    /// the residual `h.add_(x)`
    Add,
}

impl GlueKind {
    pub fn name(self) -> &'static str {
        match self {
            GlueKind::MergeTime => "merge_time",
            GlueKind::SplitTime => "split_time",
            GlueKind::ZeroFrames => "zero_frames",
            GlueKind::Bias => "bias",
            GlueKind::Silu => "silu",
            GlueKind::Add => "add",
        }
    }
}

/// One glue call: kind and the torch-side shape, all five dims [1, C, T, H, W] (Merge / Split / Silu: the norm's
/// input; ZeroFrames: the reflection-padded input `pad` (H, W padded); Bias: the conv output; Add: the residual).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Glue {
    pub kind: GlueKind,
    pub c: i64,
    pub t: i64,
    pub h: i64,
    pub w: i64,
}

impl Glue {
    pub fn numel(&self) -> i64 {
        self.c * self.t * self.h * self.w
    }
}

/// The glue calls of `pr`, in the order [`device::Encoder::run`] makes them (one NormSilu: Silu when T = 1, else
/// MergeTime, SplitTime, Silu; one Conv: ZeroFrames for the Same3 / Down paddings, then Bias; one AddInto: Add).
pub fn glue_calls(pr: &Program) -> Vec<Glue> {
    let mut v = Vec::new();
    for (i, st) in pr.steps.iter().enumerate() {
        match *st {
            Step::NormSilu { c, t, hw, .. } => {
                let (h, w) = norm_hw(pr, i, hw);
                let g = Glue { kind: GlueKind::Silu, c: c as i64, t: t as i64, h, w };
                if t > 1 {
                    v.push(Glue { kind: GlueKind::MergeTime, ..g });
                    v.push(Glue { kind: GlueKind::SplitTime, ..g });
                }
                v.push(g);
            }
            Step::Conv { cin, cout, t, h, w, pad, plan, .. } => {
                let (t, h, w) = (t as i64, h as i64, w as i64);
                match pad {
                    Pad::Same3 => v.push(Glue { kind: GlueKind::ZeroFrames, c: cin as i64, t, h: h + 2, w: w + 2 }),
                    Pad::Down => v.push(Glue { kind: GlueKind::ZeroFrames, c: cin as i64, t, h: h + 1, w: w + 1 }),
                    Pad::Nin | Pad::Plain => {}
                }
                let pl = &vc_plans()[plan];
                let yd = [(pl.x[2] - pl.w[2]) / pl.stride[0] + 1, (pl.x[3] - pl.w[3]) / pl.stride[1] + 1,
                          (pl.x[4] - pl.w[4]) / pl.stride[2] + 1];
                v.push(Glue { kind: GlueKind::Bias, c: cout as i64, t: yd[0], h: yd[1], w: yd[2] });
            }
            Step::AddInto { n, .. } => {
                // the residual's shape is the current activation's; the add only sees n (flat), recorded as
                // [1, C, T, H, W] from the norm before it
                let last = v.iter().rev().find(|g| g.kind == GlueKind::Bias).copied();
                let g = last.map(|b| Glue { kind: GlueKind::Add, ..b })
                    .filter(|g| g.numel() == n as i64)
                    .unwrap_or(Glue { kind: GlueKind::Add, c: 1, t: 1, h: 1, w: n as i64 });
                v.push(g);
            }
            Step::Swap => {}
        }
    }
    v
}

/// The layout [`device::Encoder::run`] hands the glue for `g` (the 4-D helpers above: H and W as one plane dim).
#[cfg(feature = "sgl-gate")]
pub fn glue_layout(g: &Glue) -> Result<mxh3_kernels::sgl::loops::Layout, String> {
    use mxh3_kernels::sgl::loops::flat;
    let plane = g.h * g.w;
    match g.kind {
        GlueKind::MergeTime => merge_time_layout(g.c, g.t, plane),
        GlueKind::SplitTime => split_time_layout(g.c, g.t, plane),
        GlueKind::ZeroFrames => zero_frames_layout(g.c, g.t, plane),
        GlueKind::Bias => bias_layout(&[1, g.c, g.t, g.h, g.w]),
        GlueKind::Silu => Ok(flat(g.numel(), 2)),
        GlueKind::Add => Ok(flat(g.numel(), 3)),
    }
}

/// The same layout straight from the five-dim tensors SGLang builds (the cross-check of [`glue_layout`]).
#[cfg(feature = "sgl-gate")]
pub fn glue_layout_5d(g: &Glue) -> Result<mxh3_kernels::sgl::loops::Layout, String> {
    use mxh3_kernels::sgl::loops::{contiguous, iter_layout, F32};
    let (c, t, h, w) = (g.c, g.t, g.h, g.w);
    let x: [i64; 5] = [1, c, t, h, w];
    let xs = contiguous(&x);
    match g.kind {
        GlueKind::MergeTime => {
            let out = [1, t, c, h, w];
            let (o, cs, xp): (&[i64], Vec<i64>, [i64; 5]) = (&out, contiguous(&out), [xs[0], xs[2], xs[1], xs[3], xs[4]]);
            iter_layout(o, &[o, o], &[&cs, &xp], F32)
        }
        GlueKind::SplitTime => {
            let ys = contiguous(&[1, t, c, h, w]);
            let (o, yp): (&[i64], [i64; 5]) = (&x, [ys[0], ys[2], ys[1], ys[3], ys[4]]);
            iter_layout(o, &[o, o], &[&xs, &yp], F32)
        }
        GlueKind::ZeroFrames => {
            let o: &[i64] = &x;
            iter_layout(o, &[o, o], &[&contiguous(&[1, c, t + 2, h, w]), &xs], F32)
        }
        GlueKind::Bias => {
            let bs = [1, c, 1, 1, 1];
            let (o, b): (&[i64], &[i64]) = (&x, &bs);
            iter_layout(o, &[o, o, b], &[&xs, &xs, &contiguous(b)], F32)
        }
        GlueKind::Silu => {
            let o: &[i64] = &x;
            iter_layout(o, &[o, o], &[&xs, &xs], F32)
        }
        GlueKind::Add => {
            let o: &[i64] = &x;
            iter_layout(o, &[o, o, o], &[&xs, &xs, &xs], F32)
        }
    }
}

/// What the replaced kernels computed, per output element (the "current implementation" side of the C-2 CPU
/// comparison): for output element `o` (element offset from the glue's output pointer) the input element offsets
/// (copies: the source; bias: out and bias; silu / add: o itself). `None` = `o` is not written.
pub fn glue_old_map(g: &Glue, o: i64) -> Option<[i64; 2]> {
    let (c, t, plane) = (g.c, g.t, g.h * g.w);
    match g.kind {
        // aten::copy_rows(perm <- src, dst rows idx[r] = (r % t) * c + r / t for src row r = ci * T + ti)
        GlueKind::MergeTime => {
            let (ti, ci, j) = (o / (c * plane), (o / plane) % c, o % plane);
            (o < g.numel()).then_some([(ci * t + ti) * plane + j, 0])
        }
        // aten::copy_rows(perm <- t, src rows idx[r] for dst row r = ci * T + ti)
        GlueKind::SplitTime => {
            let (ci, ti, j) = (o / (t * plane), (o / plane) % t, o % plane);
            (o < g.numel()).then_some([(ti * c + ci) * plane + j, 0])
        }
        // aten::copy_rows(framed + 2 plane, ld (t + 2) plane <- pad, ld t plane, rows c, width t plane)
        GlueKind::ZeroFrames => {
            let (r, k) = (o / ((t + 2) * plane), o % ((t + 2) * plane));
            (r < c && k < t * plane).then_some([r * t * plane + k, 0])
        }
        // dec::add_channel: y[e] = x[e] + 1.0f * b[(e / len) % channels]
        GlueKind::Bias => (o < g.numel()).then_some([o, (o / (t * g.h * g.w)) % c]),
        GlueKind::Silu | GlueKind::Add => (o < g.numel()).then_some([o, o]),
    }
}

/// H and W of the norm at step `i`: every NormSilu is followed directly by the conv on its output.
fn norm_hw(pr: &Program, i: usize, hw: usize) -> (i64, i64) {
    match pr.steps.get(i + 1) {
        Some(Step::Conv { h, w, .. }) if h * w == hw => (*h as i64, *w as i64),
        _ => (1, hw as i64),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    /// T = silu(group_norm(src)); `t` frames, each normalized on its own (`TemporalIsolatedGroupNorm`:
    /// use_t_isolated_gn = true in the Ref2VA / FL2VA video_vae config; one frame is plain GroupNorm)
    NormSilu { norm: usize, src: Buf, c: usize, t: usize, hw: usize },
    /// dst = conv(pad(src)) + bias; `t` input frames (before the causal time padding), plan = index into
    /// [`vc_plans`]
    Conv { conv: usize, src: Buf, dst: Buf, cin: usize, cout: usize, t: usize, h: usize, w: usize, pad: Pad, plan: usize },
    /// U = U + b
    AddInto { b: Buf, n: usize },
    /// X <-> U
    Swap,
}

/// The encoder weights the program refers to: convs (name, cout, cin, k) and norms (name, c).
#[derive(Debug, Default)]
pub struct Program {
    /// the tile this program encodes: input frames, height, width (pixels)
    pub frames: usize,
    pub th: usize,
    pub tw: usize,
    pub steps: Vec<Step>,
    pub convs: Vec<(String, usize, usize, usize)>,
    pub norms: Vec<(String, usize)>,
    pub labels: Vec<String>,
    /// largest C * T * H * W of an activation, of a padded input, and of the framed conv input (floats)
    pub act: usize,
    pub pad: usize,
    pub framed: usize,
    /// the most frames a GroupNorm sees (its scratch) and the moments of one tile [48, t_out, th/16, tw/16]
    pub gn_frames: usize,
    pub out: usize,
}

/// One conv plan of the H0b vc ledger (`sgl_vae_enc_plans_ref2va.txt`, scripts/mxh3/r3/g8a_vc_plans.py):
/// engine + knobs (A == B), peak bytes above the inputs (output + workspace) and the frontend plan name.
#[derive(Debug, Clone)]
pub struct VcPlan {
    pub x: [i64; 5],
    pub w: [i64; 5],
    pub stride: [i64; 3],
    pub engine: i64,
    pub knobs: String,
    pub peak: i64,
    pub tag: String,
}

impl VcPlan {
    /// Workspace bound: the peak above the inputs less the output.
    pub fn ws_bound(&self) -> i64 {
        let (to, ho, wo) = ((self.x[2] - self.w[2]) / self.stride[0] + 1, (self.x[3] - self.w[3]) / self.stride[1] + 1,
                            (self.x[4] - self.w[4]) / self.stride[2] + 1);
        (self.peak - self.w[0] * to * ho * wo * 4).max(0)
    }
}

const VC_PLANS: &str = include_str!("sgl_vae_enc_plans_ref2va.txt");

/// Every video VAE encoder conv the ref2va / fl2va requests run (1-frame image tiles of every edge size and
/// 17-frame video clip tiles).
pub fn vc_plans() -> &'static [VcPlan] {
    static T: std::sync::OnceLock<Vec<VcPlan>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let dims = |s: &str| -> Vec<i64> { s.split(',').map(|v| v.parse().expect("vc plan dims")).collect() };
        VC_PLANS.lines().filter(|l| l.starts_with("vc ")).map(|l| {
            let f: Vec<&str> = l.split(' ').collect();
            assert_eq!(f.len(), 8, "vc plan line {l}");
            VcPlan {
                x: dims(f[1]).try_into().expect("x"),
                w: dims(f[2]).try_into().expect("w"),
                stride: dims(f[3]).try_into().expect("stride"),
                engine: f[4].parse().expect("engine"),
                knobs: if f[5] == "-" { String::new() } else { f[5].to_string() },
                peak: f[6].parse().expect("peak"),
                tag: f[7].to_string(),
            }
        }).collect()
    })
}

fn find_plan(x: [i64; 5], w: [i64; 5], stride: [i64; 3]) -> Result<usize, String> {
    vc_plans().iter().position(|p| p.x == x && p.w == w && p.stride == stride)
        .ok_or(format!("vae encode: no ledger plan for x={x:?} w={w:?} stride={stride:?}"))
}

/// The output frames of a causal 3x3x3 conv (2 leading padding frames) with time stride `ts`.
fn frames_out(t: usize, ts: usize) -> usize {
    (t + 2 - 3) / ts + 1
}

impl Program {
    #[allow(clippy::too_many_arguments)]
    fn conv(&mut self, label: String, name: String, src: Buf, dst: Buf, cin: usize, cout: usize, t: usize, h: usize,
            w: usize, pad: Pad, time_stride: usize, space_stride: usize) -> Result<(usize, usize, usize), String> {
        let (cin_, cout_, t_) = (cin as i64, cout as i64, t as i64);
        let (x, k, to, ho, wo) = match pad {
            Pad::Same3 => ([1, cin_, t_ + 2, h as i64 + 2, w as i64 + 2], 3, frames_out(t, 1), h, w),
            Pad::Down => ([1, cin_, t_ + 2, h as i64 + 1, w as i64 + 1], 3, frames_out(t, time_stride),
                          (h + 1 - 3) / space_stride + 1, (w + 1 - 3) / space_stride + 1),
            Pad::Nin | Pad::Plain => ([1, cin_, t_, h as i64, w as i64], 1, t, h, w),
        };
        let kk = k as i64;
        let plan = find_plan(x, [cout_, cin_, kk, kk, kk], [time_stride as i64, space_stride as i64, space_stride as i64])?;
        // FAKE-SKIP-CHECKS A26: the glue refuses knobs outside kKnobs; check every plan when the program is built,
        // on the fake device too (the glue exists only with sgl-gate).
        #[cfg(feature = "sgl-gate")]
        mxh3_kernels::sgl::dec::conv_knobs_check(&vc_plans()[plan].knobs)
            .map_err(|e| format!("vae encode: {} x {} x {} tile, {label}: {e}", self.frames, self.th, self.tw))?;
        self.convs.push((name, cout, cin, k));
        self.steps.push(Step::Conv { conv: self.convs.len() - 1, src, dst, cin, cout, t, h, w, pad, plan });
        self.labels.push(label);
        let plane = (x[3] * x[4]) as usize;
        self.act = self.act.max(cin * t * h * w).max(cout * to * ho * wo);
        if pad != Pad::Plain {
            self.pad = self.pad.max(cin * t * plane);
        }
        if k == 3 {
            self.framed = self.framed.max(cin * (t + 2) * plane);
        }
        Ok((to, ho, wo))
    }

    fn norm_silu(&mut self, label: String, name: String, src: Buf, c: usize, t: usize, hw: usize) -> Result<(), String> {
        // FAKE-SKIP-CHECKS A43: the GroupNorm runs with N = t frames over hw pixels (TemporalIsolatedGroupNorm)
        #[cfg(feature = "sgl-gate")]
        mxh3_kernels::sgl::dec::group_norm_check(t as i64, c as i64, hw as i64, GN_GROUPS)
            .map_err(|e| format!("vae encode: {} x {} x {} tile, {label}: {e}", self.frames, self.th, self.tw))?;
        self.norms.push((name, c));
        self.steps.push(Step::NormSilu { norm: self.norms.len() - 1, src, c, t, hw });
        self.labels.push(label);
        self.gn_frames = self.gn_frames.max(t);
        Ok(())
    }

    fn push(&mut self, label: String, s: Step) {
        self.steps.push(s);
        self.labels.push(label);
    }

    /// The program of one 256 x 256 key-frame / image tile (1 frame).
    pub fn tile() -> Result<Program, String> {
        Program::clip(1, TILE, TILE)
    }

    /// The program of one tile of `frames` frames (1: an image tile; 17: a video clip tile) and th x tw pixels
    /// (256, or the image side when it is shorter: `split_tiles` keeps a short side whole).
    pub fn clip(frames: usize, th: usize, tw: usize) -> Result<Program, String> {
        if frames == 0 || th % VAE_RATIO != 0 || tw % VAE_RATIO != 0 || th == 0 || tw == 0 || th > TILE || tw > TILE {
            return Err(format!("vae encode: no program for a {frames} x {th} x {tw} tile"));
        }
        let mut p = Program { frames, th, tw, ..Program::default() };
        let (mut t, mut h, mut w) = (frames, th, tw);
        (t, h, w) = p.conv("conv_in".into(), "encoder.conv_in".into(), Buf::In, Buf::X, 3, CH[0], t, h, w, Pad::Same3, 1, 1)?;
        let mut cin = CH[0];
        for (i, &cout) in CH.iter().enumerate() {
            for b in 0..2 {
                let pre = format!("encoder.down.{i}.block.{b}");
                let lab = format!("down{i}.block{b}");
                let c0 = if b == 0 { cin } else { cout };
                p.norm_silu(format!("{lab}.norm1"), format!("{pre}.norm1"), Buf::X, c0, t, h * w)?;
                p.conv(format!("{lab}.conv1"), format!("{pre}.conv1"), Buf::T, Buf::U, c0, cout, t, h, w, Pad::Same3, 1, 1)?;
                p.norm_silu(format!("{lab}.norm2"), format!("{pre}.norm2"), Buf::U, cout, t, h * w)?;
                p.conv(format!("{lab}.conv2"), format!("{pre}.conv2"), Buf::T, Buf::U, cout, cout, t, h, w, Pad::Same3, 1, 1)?;
                if c0 != cout {
                    p.conv(format!("{lab}.nin_shortcut"), format!("{pre}.nin_shortcut"), Buf::X, Buf::S, c0, cout, t, h, w,
                           Pad::Nin, 1, 1)?;
                    p.push(format!("{lab}.add"), Step::AddInto { b: Buf::S, n: cout * t * h * w });
                } else {
                    p.push(format!("{lab}.add"), Step::AddInto { b: Buf::X, n: cout * t * h * w });
                }
                p.push(format!("{lab}.out"), Step::Swap);
            }
            cin = cout;
            if SPACE_DOWN[i] * TIME_DOWN[i] > 1 {
                (t, h, w) = p.conv(format!("down{i}.downsample"), format!("encoder.down.{i}.downsample.conv"), Buf::X,
                                   Buf::U, cout, cout, t, h, w, Pad::Down, TIME_DOWN[i], SPACE_DOWN[i])?;
                p.push(format!("down{i}.downsample.out"), Step::Swap);
            }
        }
        let c = CH[5];
        p.norm_silu("norm_out".into(), "encoder.norm_out".into(), Buf::X, c, t, h * w)?;
        p.conv("conv_out".into(), "encoder.conv_out".into(), Buf::T, Buf::U, c, MOMENTS, t, h, w, Pad::Same3, 1, 1)?;
        p.conv("quant_conv".into(), "quant_conv".into(), Buf::U, Buf::Out, MOMENTS, MOMENTS, t, h, w, Pad::Plain, 1, 1)?;
        if (h, w) != (th / VAE_RATIO, tw / VAE_RATIO) || t != clip_latents(frames) {
            return Err(format!("vae encode: program ends at {t} x {h} x {w}"));
        }
        p.out = MOMENTS * t * h * w;
        Ok(p)
    }

    /// The vc plans this program runs, in step order.
    pub fn plan_ids(&self) -> Vec<usize> {
        self.steps.iter().filter_map(|s| match s { Step::Conv { plan, .. } => Some(*plan), _ => None }).collect()
    }

    /// The workspace the program's plans need at most (ledger bound).
    pub fn ws_bound(&self) -> i64 {
        self.plan_ids().iter().map(|&i| vc_plans()[i].ws_bound()).max().unwrap_or(0)
    }
}

/// The latent frames of a clip of `frames` frames (1 -> 1; 17 -> 5: two time-stride-2 downsamples).
pub fn clip_latents(frames: usize) -> usize {
    let mut t = frames;
    for (i, &d) in TIME_DOWN.iter().enumerate() {
        if d > 1 || SPACE_DOWN[i] > 1 {
            t = frames_out(t, d);
        }
    }
    t
}

// ---------------------------------------------------------------------------------------------------------------
// Reference videos (klvae.encode_videos -> encode_base -> encode_temporal, Ref2VA video_vae config: clip 17,
// token_drop 3, no isolated frames, encoder_tiling + parallel_tiling):
//   frames     the first `used` decoded frames, u8 -> f32 / 255 -> Normalize per frame (the [`preprocess`] ops),
//              cropped top-left to multiples of 32 (`_align_to_total_patch_size`, crop_mode top_left)
//   clips      ceil(used / 17) clips of 17 frames; the last one padded with the video's last frame
//   tiles      each clip through tiled_encode (the key-frame tile split, round-robin over 8 ranks, all_gather,
//              _assemble_tiles over the 48 x 5 latent planes); clips concatenated, the last 3 latents dropped
//   posterior  over the whole video: noise = CPU randn(1, 24, vt, h, w) seed 42, z = noise * std + mean
//   rows       fp16 latent [24, vt, h, w] -> per latent frame the key-frame rows, frames outermost
// ---------------------------------------------------------------------------------------------------------------

pub const CLIP_FRAMES: usize = 17;
pub const CLIP_TOKEN_DROP: usize = 3;
/// `_align_to_total_patch_size`: latent_patch_size (2) * vae_ratio (16).
pub const VIDEO_ALIGN: usize = 32;

/// One pixel of [`preprocess`]: x * (float)(1/255), then (x - mean_c) / std_c.
#[inline]
fn norm_px(v: u8, c: usize) -> f32 {
    let inv = (1.0f64 / 255.0) as f32;
    (v as f32 * inv - PIXEL_MEAN[c]) / PIXEL_STD[c]
}

/// The geometry of one reference video's encode: the aligned (cropped) canvas, its tile plan, the clips and the
/// latent extent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoPlan {
    /// the decoded frame size (the rgb row stride) and the frames the VAE keeps
    pub width: usize,
    pub height: usize,
    pub used: usize,
    pub tiles: TilePlan,
    pub clips: usize,
    pub latent_t: usize,
}

impl VideoPlan {
    pub fn new(width: usize, height: usize, used: usize) -> Result<VideoPlan, String> {
        let (aw, ah) = (width / VIDEO_ALIGN * VIDEO_ALIGN, height / VIDEO_ALIGN * VIDEO_ALIGN);
        if aw == 0 || ah == 0 || used == 0 {
            return Err(format!("vae encode: video {width}x{height} with {used} frames"));
        }
        let tiles = TilePlan::new(aw, ah)?;
        let clips = used.div_ceil(CLIP_FRAMES);
        let per = clip_latents(CLIP_FRAMES);
        if clips * per <= CLIP_TOKEN_DROP {
            return Err(format!("vae encode: {used} frames leave no latent after the token drop"));
        }
        Ok(VideoPlan { width, height, used, tiles, clips, latent_t: clips * per - CLIP_TOKEN_DROP })
    }
    /// (latent_t, latent h, latent w)
    pub fn latent_thw(&self) -> (usize, usize, usize) {
        let (h, w) = self.tiles.latent_hw();
        (self.latent_t, h, w)
    }
    /// The latent frames clip `i` contributes after the drop.
    pub fn clip_keep(&self, i: usize) -> usize {
        let per = clip_latents(CLIP_FRAMES);
        per.min(self.latent_t.saturating_sub(i * per))
    }
}

/// The encoder input of tile window (y0, x0, th, tw) of clip `clip`: [3, 17, th, tw] f32 (the contiguous bytes of
/// the [1, 3, 17, th, tw] tensor klvae.encode receives), from the RGB24 frames [used, height, width, 3].
pub fn video_tile_input(rgb: &[u8], vp: &VideoPlan, clip: usize, window: (usize, usize, usize, usize))
                        -> Result<Vec<f32>, String> {
    let (y0, x0, th, tw) = window;
    let fb = vp.width * vp.height * 3;
    if rgb.len() < vp.used * fb || clip >= vp.clips || y0 + th > vp.height || x0 + tw > vp.width {
        return Err(format!("vae encode: tile input of clip {clip} window {window:?} out of range"));
    }
    let mut out = vec![0f32; 3 * CLIP_FRAMES * th * tw];
    for j in 0..CLIP_FRAMES {
        let f = (clip * CLIP_FRAMES + j).min(vp.used - 1);
        let frame = &rgb[f * fb..(f + 1) * fb];
        for y in 0..th {
            let row = &frame[((y0 + y) * vp.width + x0) * 3..((y0 + y) * vp.width + x0 + tw) * 3];
            for c in 0..3 {
                let dst = &mut out[((c * CLIP_FRAMES + j) * th + y) * tw..((c * CLIP_FRAMES + j) * th + y + 1) * tw];
                for (x, d) in dst.iter_mut().enumerate() {
                    *d = norm_px(row[x * 3 + c], c);
                }
            }
        }
    }
    Ok(out)
}

/// G8b P1a diagnosis: `IG_MXH3_CACHE_TRACE` = 0 off (unset), 1 (`1`: phase wall times printed), 2 (`sync`: the
/// same with a stream drain after each phase, attribution only). Anything else is refused as off with a line.
pub fn cache_trace_mode() -> u8 {
    match std::env::var("IG_MXH3_CACHE_TRACE").as_deref() {
        Err(_) | Ok("") | Ok("0") => 0,
        Ok("1") => 1,
        Ok("sync") => 2,
        Ok(v) => {
            eprintln!("CACHE_TRACE_BAD value={v} (want 1 or sync); tracing off");
            0
        }
    }
}

/// The video posterior noise: torch.randn(1, 24, vt, h, w) on the CPU under seed 42.
#[cfg(feature = "sgl-gate")]
pub fn posterior_noise_video(t: usize, h: usize, w: usize) -> Vec<f32> {
    crate::sgl_noise::randn(LATENT * t * h * w, POSTERIOR_SEED)
}

/// fp16 latent [24, t, h, w] -> rows [t * (h/2) * (w/2), 96]: patchify (1, 2, 2), latent frames outermost.
pub fn video_cond_rows(latent_f16: &[u16], t: usize, h: usize, w: usize, lmean: &[f32], lstd: &[f32])
                       -> Result<Vec<f32>, String> {
    if latent_f16.len() != LATENT * t * h * w {
        return Err(format!("vae encode: rows of a {}-value video latent {t}x{h}x{w}", latent_f16.len()));
    }
    let plane = h * w;
    let mut out = Vec::with_capacity(t * plane * LATENT);
    let mut frame = vec![0u16; LATENT * plane];
    for f in 0..t {
        for c in 0..LATENT {
            frame[c * plane..(c + 1) * plane].copy_from_slice(&latent_f16[(c * t + f) * plane..(c * t + f + 1) * plane]);
        }
        out.extend(cond_rows(&frame, h, w, lmean, lstd)?);
    }
    Ok(out)
}

/// The device side: the tile programs on the ATen-equivalent kernels (cuDNN plans pinned from [`vc_plans`]), the
/// round-robin tile split with an NCCL all_gather of the moments, klvae's tile assembly on the device
/// (`dec::tile_assemble_f32`) and the posterior chain (clamp, * 0.5, exp, noise * std, + mean, fp16).
#[cfg(all(feature = "sgl-gate", feature = "nccl-a2a"))]
pub mod device {
    use super::*;
    use crate::sgl_vae::StReader;
    use mxh3_kernels::a2a::Exchange;
    use mxh3_kernels::ops::{DeviceBuf, Ops};
    use mxh3_kernels::sgl::{aten, dec, loops, rt, DevPtr};
    use std::collections::HashMap;
    use std::path::Path;
    use std::sync::Arc;

    fn p(b: &DeviceBuf) -> DevPtr {
        b.as_ptr() as DevPtr
    }
    fn at(b: &DeviceBuf, floats: usize) -> DevPtr {
        unsafe { (b.as_ptr() as *mut u8).add(floats * 4) as DevPtr }
    }
    fn floats(b: &[u8]) -> Vec<f32> {
        b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    }
    fn bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
    /// The in-memory bytes of `v`: on a little-endian target exactly what [`bytes`] copies out (G8b P1a: the video
    /// tile inputs upload from here, without the 13.4 MB copy per tile).
    fn le_bytes(v: &[f32]) -> &[u8] {
        #[cfg(not(target_endian = "little"))]
        compile_error!("le_bytes reads the in-memory bytes as little-endian");
        // SAFETY: f32 has no padding and any byte pattern is a valid u8; the length covers exactly v's bytes
        unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
    }

    /// One key frame's encode results (every rank holds the same).
    pub struct FrameOut {
        /// assembled moments [48, h, w]
        pub moments: Vec<f32>,
        /// posterior sample [24, h, w]
        pub z: Vec<f32>,
        /// fp16 latent [24, h, w]
        pub latent: Vec<u16>,
        /// cuDNN plan tags of the first encoded tile, in program order
        pub tags: Vec<String>,
    }

    /// One reference video's encode results (every rank holds the same, except `tiles`).
    pub struct VideoOut {
        /// assembled moments after the token drop [48, vt, h, w]
        pub moments: Vec<f32>,
        /// posterior sample [24, vt, h, w]
        pub z: Vec<f32>,
        /// fp16 latent [24, vt, h, w]
        pub latent: Vec<u16>,
        /// this rank's tile moments in encode order (clip-major), each [48, 5, th/16, tw/16] (when asked for)
        pub tiles: Vec<Vec<f32>>,
        /// cuDNN plan tags of the first encoded tile, in program order
        pub tags: Vec<String>,
    }

    /// Buffer sizes (floats, GroupNorm scratch in bytes) a program needs.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct Need {
        act: usize,
        pad: usize,
        framed: usize,
        s: usize,
        gn: usize,
        input: usize,
    }

    fn need(pr: &Program) -> Need {
        let mut n = Need { act: pr.act, pad: pr.pad, framed: pr.framed, input: 3 * pr.frames * pr.th * pr.tw,
                           ..Need::default() };
        for st in &pr.steps {
            match *st {
                Step::Conv { dst: Buf::S, cout, t, h, w, .. } => n.s = n.s.max(cout * t * h * w),
                Step::NormSilu { c, t, .. } => {
                    n.gn = n.gn.max(dec::group_norm_scratch_bytes(t as i64, c as i64, GN_GROUPS))
                }
                _ => {}
            }
        }
        n
    }

    pub struct Encoder {
        progs: HashMap<(usize, usize, usize), Arc<Program>>,
        /// the weight layout every program shares (the first program's convs / norms)
        layout: (Vec<(String, usize, usize, usize)>, Vec<(String, usize)>),
        cap: Need,
        convs: Vec<(DeviceBuf, DeviceBuf)>,
        norms: Vec<(DeviceBuf, DeviceBuf)>,
        x: DeviceBuf,
        u: DeviceBuf,
        t: DeviceBuf,
        sbuf: DeviceBuf,
        /// the frame-major copy a multi-frame GroupNorm runs on ([T, C, HW])
        perm: DeviceBuf,
        pad: DeviceBuf,
        framed: DeviceBuf,
        input: DeviceBuf,
        ws: DeviceBuf,
        ws_bytes: i64,
        gn: DeviceBuf,
        /// this rank's tile moments, [tasks, tile moments] (all tiles when encoding locally)
        send: DeviceBuf,
        send_floats: usize,
        gathered: DeviceBuf,
        /// one assembled video clip [48 * 5, h, w]
        clip: DeviceBuf,
        moments: DeviceBuf,
        /// K2: the blocked tile assembly's temporary (grids beyond dec::TILE_AXIS_MAX tiles per axis: reference
        /// images / videos at their own size; empty on t2va / fl2va servers, whose grids stay <= 11)
        asm_tmp: DeviceBuf,
        asm_tmp_floats: usize,
        logvar: DeviceBuf,
        noise: DeviceBuf,
        latent: DeviceBuf,
        max_tiles: usize,
        max_latent: usize,
        max_video: usize,
        /// G8b M: two page-locked staging buffers for the video tile inputs (empty when `max_video` is 0). An
        /// upload from pageable memory returns only once the stream has drained, so every tile left the GPU
        /// idle for its pageable copy (about 3.2 ms per 13.4 MB tile, 28 per P1a request on rank 0); from
        /// page-locked memory the same copy is enqueued without waiting.
        stage: Vec<rt::Pinned>,
    }

    impl Encoder {
        /// Loads the encoder + quant_conv weights (fp32) from the video VAE safetensors and sizes the buffers for
        /// key frames / images of up to `max_tiles` tiles and `max_latent` latent pixels (h * w).
        pub fn load(ops: &Ops, weights: &Path, max_tiles: usize, max_latent: usize) -> Result<Encoder, String> {
            Encoder::load_with_video(ops, weights, max_tiles, max_latent, 0)
        }

        /// As [`Encoder::load`], plus reference videos of up to `max_video` latent values per channel
        /// (vt * h * w; 0: no videos, only 1-frame programs).
        pub fn load_with_video(ops: &Ops, weights: &Path, max_tiles: usize, max_latent: usize, max_video: usize)
                               -> Result<Encoder, String> {
            let sizing = Program::clip(if max_video > 0 { CLIP_FRAMES } else { 1 }, TILE, TILE)?;
            let base = Program::tile()?;
            let mut cap = need(&sizing);
            let nb = need(&base);
            cap = Need { act: cap.act.max(nb.act), pad: cap.pad.max(nb.pad), framed: cap.framed.max(nb.framed),
                         s: cap.s.max(nb.s), gn: cap.gn.max(nb.gn), input: cap.input.max(nb.input) };
            let mut st = StReader::open(weights)?;
            // through the shared upload helper (G8b: a combined server's two encoder instances share these)
            let up = |bytes: &[u8]| -> Result<DeviceBuf, String> { crate::sgl_r1::device::upload(ops, bytes) };
            let mut convs = Vec::with_capacity(base.convs.len());
            for (name, cout, cin, k) in &base.convs {
                let w = up(st.f32(&format!("{name}.weight"), &[*cout, *cin, *k, *k, *k])?)?;
                let b = up(st.f32(&format!("{name}.bias"), &[*cout])?)?;
                convs.push((w, b));
            }
            let mut norms = Vec::with_capacity(base.norms.len());
            for (name, c) in &base.norms {
                let g = up(st.f32(&format!("{name}.weight"), &[*c])?)?;
                let b = up(st.f32(&format!("{name}.bias"), &[*c])?)?;
                norms.push((g, b));
            }
            ops.sync()?;
            // working buffers of the encode phase in the scratch arena when the server sets one (ops::scratch)
            let a = |floats: usize| ops.alloc_scratch(floats.max(1) * 4);
            let tile_moments = if max_video > 0 { MOMENTS * clip_latents(CLIP_FRAMES) * 256 } else { TILE_MOMENTS };
            let tasks = max_tiles.div_ceil(TILE_WORLD).max(1);
            let send_floats = max_tiles.max(tasks) * tile_moments;
            // every plan of the ledger fits (tile sizes are request dependent)
            let ws_bytes = vc_plans().iter().map(|p| p.ws_bound()).max().unwrap_or(0);
            let lat = max_latent.max(max_video);
            let asm_tmp_floats = if max_video > 0 {
                dec::tile_blocked_tmp_floats((TILE / VAE_RATIO, TILE / VAE_RATIO), MOMENTS * clip_latents(CLIP_FRAMES))
            } else {
                0
            };
            let mut e = Encoder {
                x: a(cap.act)?,
                u: a(cap.act)?,
                t: a(cap.act)?,
                sbuf: a(cap.s)?,
                perm: a(if max_video > 0 { cap.act } else { 0 })?,
                pad: a(cap.pad)?,
                framed: a(cap.framed)?,
                input: a(cap.input)?,
                ws: ops.alloc_scratch(ws_bytes.max(1) as usize)?,
                ws_bytes,
                gn: ops.alloc_scratch(cap.gn.max(1))?,
                send: a(send_floats)?,
                send_floats,
                gathered: a(TILE_WORLD * tasks * tile_moments)?,
                clip: a(if max_video > 0 { MOMENTS * clip_latents(CLIP_FRAMES) * max_latent } else { 0 })?,
                moments: a(MOMENTS * lat)?,
                asm_tmp: a(asm_tmp_floats)?,
                asm_tmp_floats,
                logvar: a(LATENT * lat)?,
                noise: a(LATENT * lat)?,
                latent: ops.alloc_scratch(LATENT * lat * 2)?,
                stage: if max_video > 0 {
                    vec![rt::Pinned::new(cap.input * 4)?, rt::Pinned::new(cap.input * 4)?]
                } else {
                    Vec::new()
                },
                layout: (base.convs.clone(), base.norms.clone()),
                progs: HashMap::new(),
                cap,
                convs,
                norms,
                max_tiles,
                max_latent,
                max_video,
            };
            e.insert(ops, base)?;
            if max_video > 0 {
                e.insert(ops, sizing)?;
            }
            Ok(e)
        }

        fn insert(&mut self, _ops: &Ops, pr: Program) -> Result<Arc<Program>, String> {
            if (&pr.convs, &pr.norms) != (&self.layout.0, &self.layout.1) {
                return Err(format!("vae encode: program {}x{}x{} has another weight layout", pr.frames, pr.th, pr.tw));
            }
            let n = need(&pr);
            let c = self.cap;
            if n.act > c.act || n.pad > c.pad || n.framed > c.framed || n.s > c.s || n.gn > c.gn || n.input > c.input
                || (pr.frames > 1 && self.max_video == 0) {
                return Err(format!("vae encode: program {}x{}x{} exceeds the encoder's buffers", pr.frames, pr.th,
                                   pr.tw));
            }
            let key = (pr.frames, pr.th, pr.tw);
            let arc = Arc::new(pr);
            self.progs.insert(key, arc.clone());
            Ok(arc)
        }

        /// The program of a frames x th x tw tile (built on first use).
        pub fn program_for(&mut self, ops: &Ops, frames: usize, th: usize, tw: usize) -> Result<Arc<Program>, String> {
            if let Some(p) = self.progs.get(&(frames, th, tw)) {
                return Ok(p.clone());
            }
            let pr = Program::clip(frames, th, tw)?;
            self.insert(ops, pr)
        }

        /// The 256 x 256 key-frame tile program.
        pub fn program(&self) -> &Program {
            &self.progs[&(1, TILE, TILE)]
        }

        fn buf(&self, b: Buf, out: DevPtr) -> DevPtr {
            match b {
                Buf::In => p(&self.input),
                Buf::X => p(&self.x),
                Buf::U => p(&self.u),
                Buf::T => p(&self.t),
                Buf::S => p(&self.sbuf),
                Buf::Out => out,
            }
        }

        /// The 256 x 256 key-frame tile program on `self.input` (see [`Encoder::run`]).
        pub fn encode_tile(&mut self, s: DevPtr, out: DevPtr,
                           tap: Option<&mut dyn FnMut(&str, DevPtr, usize) -> Result<(), String>>)
                           -> Result<Vec<String>, String> {
            let pr = self.progs[&(1, TILE, TILE)].clone();
            self.run(&pr, s, out, tap)
        }

        /// Program `pr` on the tile in `self.input` ([3, frames, th, tw] f32, already uploaded); the moments go to
        /// `out` ([48, t_out, th/16, tw/16]). `tap(label, ptr, floats)` sees every conv / norm output (for
        /// locating). Returns the cuDNN plan tags in program order.
        pub fn run(&mut self, pr: &Program, s: DevPtr, out: DevPtr,
                   mut tap: Option<&mut dyn FnMut(&str, DevPtr, usize) -> Result<(), String>>)
                   -> Result<Vec<String>, String> {
            let mut tags = Vec::new();
            for (i, step) in pr.steps.iter().enumerate() {
                match *step {
                    Step::NormSilu { norm, src, c, t, hw } => {
                        let (g, b) = &self.norms[norm];
                        let n = (c * t * hw) as i64;
                        // G8b C-2: the copies and the SiLU go through ATen's launch templates (sgl::loops)
                        if t == 1 {
                            dec::group_norm_f32(s, p(&self.t), self.buf(src, out), p(g), p(b), 1, c as i64, hw as i64,
                                                GN_GROUPS, GN_EPS, p(&self.gn))?;
                            loops::silu_f32(s, p(&self.t), p(&self.t), &loops::flat(n, 2))?;
                        } else {
                            // TemporalIsolatedGroupNorm (VAE/norm.py:11-37): x.permute(0, 2, 1, 3, 4).contiguous()
                            // [C, T, HW] -> [T, C, HW], GroupNorm with N = T, then .permute(0, 2, 1, 3, 4).contiguous()
                            // back, then F.silu(inplace) on that contiguous result
                            let (cc, tt, w) = (c as i64, t as i64, hw as i64);
                            loops::copy_f32(s, p(&self.perm), self.buf(src, out), &merge_time_layout(cc, tt, w)?)?;
                            dec::group_norm_f32(s, p(&self.t), p(&self.perm), p(g), p(b), tt, cc, w, GN_GROUPS, GN_EPS,
                                                p(&self.gn))?;
                            loops::copy_f32(s, p(&self.perm), p(&self.t), &split_time_layout(cc, tt, w)?)?;
                            loops::silu_f32(s, p(&self.t), p(&self.perm), &loops::flat(n, 2))?;
                        }
                        if let Some(f) = tap.as_mut() {
                            f(&pr.labels[i], p(&self.t), n as usize)?;
                        }
                    }
                    Step::Conv { conv, src, dst, cin, cout, t, h, w, pad, plan } => {
                        let pl = &vc_plans()[plan];
                        let (c, d, hi, wi) = (cin as i64, t as i64, h as i64, w as i64);
                        let x = match pad {
                            Pad::Same3 => {
                                dec::reflection_pad3d_f32(s, p(&self.pad), self.buf(src, out), 1, c, d, hi, wi,
                                                          [1, 1, 1, 1, 0, 0])?;
                                self.frames(s, cin, t, ((hi + 2) * (wi + 2)) as usize)?;
                                p(&self.framed)
                            }
                            Pad::Down => {
                                // F.pad (0,1,0,1) then the causal time padding; SGLang's extra zero-width
                                // reflection copy in between is an exact copy and is skipped
                                dec::reflection_pad3d_f32(s, p(&self.pad), self.buf(src, out), 1, c, d, hi, wi,
                                                          [0, 1, 0, 1, 0, 0])?;
                                self.frames(s, cin, t, ((hi + 1) * (wi + 1)) as usize)?;
                                p(&self.framed)
                            }
                            // the zero-width reflection copy before a 1x1 conv is exact and skipped
                            Pad::Nin | Pad::Plain => self.buf(src, out),
                        };
                        let xs = strides(&pl.x);
                        let ws_ = strides(&pl.w);
                        let yd = [1, cout as i64, (pl.x[2] - pl.w[2]) / pl.stride[0] + 1,
                                  (pl.x[3] - pl.w[3]) / pl.stride[1] + 1, (pl.x[4] - pl.w[4]) / pl.stride[2] + 1];
                        let ys = strides(&yd);
                        let cv = dec::Conv {
                            op: 0,
                            dtype: dec::CONV_F32,
                            x: (&pl.x, &xs),
                            w: (&pl.w, &ws_),
                            y: (&yd, &ys),
                            pad: &[0, 0, 0],
                            stride: &pl.stride,
                            dilation: &[1, 1, 1],
                            engine: pl.engine,
                            knobs: &pl.knobs,
                        };
                        let (wt, bias) = &self.convs[conv];
                        let y = self.buf(dst, out);
                        let (tag, _) = dec::conv(s, &cv, x, p(wt), y, p(&self.ws), self.ws_bytes)?;
                        let plane = yd[2] * yd[3] * yd[4];
                        let n = cout as i64 * plane;
                        // Convolution.cpp:1612 output.add_(reshape_bias(5, bias)) (G8b C-2: ATen's launch)
                        loops::add_f32(s, y, y, p(bias), 1.0, &bias_layout(&yd)?)?;
                        tags.push(tag);
                        if let Some(f) = tap.as_mut() {
                            f(&pr.labels[i], y, n as usize)?;
                        }
                    }
                    Step::AddInto { b, n } => {
                        // the residual h.add_(x) (G8b C-2: ATen's launch)
                        loops::add_f32(s, p(&self.u), p(&self.u), self.buf(b, out), 1.0, &loops::flat(n as i64, 3))?;
                    }
                    Step::Swap => std::mem::swap(&mut self.x, &mut self.u),
                }
            }
            Ok(tags)
        }

        /// constant_pad_nd(pad, (0,0,0,0,2,0)): `framed` = [c, t + 2, plane] with frames 0, 1 zero and frames
        /// 2.. = pad [c, t, plane].
        /// (PadNd.cpp:29-108: empty, fill_(0), narrow, copy_; the copy goes through ATen's launch, G8b C-2).
        fn frames(&self, s: DevPtr, c: usize, t: usize, plane: usize) -> Result<(), String> {
            aten::zero(s, p(&self.framed), (c * (t + 2) * plane * 4) as i64)?;
            loops::copy_f32(s, at(&self.framed, 2 * plane), p(&self.pad),
                            &zero_frames_layout(c as i64, t as i64, plane as i64)?)
        }

        /// Gathers the tiles of one plan (every rank's `send` -> `gathered`) and assembles `planes` latent planes
        /// of (th/16, tw/16) tiles into `dst`.
        #[allow(clippy::too_many_arguments)]
        fn gather_assemble(&self, ex: &Exchange, s: DevPtr, plan: &TilePlan, tile_floats: usize, planes: usize,
                           dst: DevPtr) -> Result<(), String> {
            let ntiles = plan.tiles();
            let (tiles_ptr, slot): (DevPtr, Vec<i64>) = if plan.world == TILE_WORLD {
                let tasks = ntiles.div_ceil(TILE_WORLD);
                ex.all_gather_f32_async(p(&self.send) as *const _, p(&self.gathered) as *mut _, tasks * tile_floats,
                                        s as *mut _)?;
                (p(&self.gathered),
                 (0..ntiles).map(|k| (((k % TILE_WORLD) * tasks + k / TILE_WORLD) * tile_floats) as i64).collect())
            } else {
                (p(&self.send), (0..ntiles).map(|k| (k * tile_floats) as i64).collect())
            };
            let r = VAE_RATIO;
            let y0: Vec<i32> = plan.ys.iter().map(|v| (v / r) as i32).collect();
            let x0: Vec<i32> = plan.xs.iter().map(|v| (v / r) as i32).collect();
            let yov: Vec<i32> = plan.yo.iter().map(|v| (v / r) as i32).collect();
            let xov: Vec<i32> = plan.xo.iter().map(|v| (v / r) as i32).collect();
            let tl = ((plan.yl[0] / r) as i32, (plan.xl[0] / r) as i32);
            // up to dec::TILE_AXIS_MAX tiles per axis this is the single tile_assemble_f32 call (fl2va key frames,
            // video tiles of a canvas); larger grids (reference images at their own size) assemble in blocks (K2)
            dec::tile_assemble_blocked_f32(s, dst, tiles_ptr, tl, &y0, &x0, &yov, &xov, &slot, planes as i64,
                                           p(&self.asm_tmp), self.asm_tmp_floats)
        }

        /// The posterior over `half` = 24 * (latent values per channel) of `self.moments`: logvar = clamp(
        /// moments[half..], -30, 20); std = exp(0.5 * logvar); z = noise * std + mean; latent = fp16(z).
        /// Returns (moments, z, latent) downloaded.
        fn posterior(&self, ops: &Ops, s: DevPtr, half: usize, noise: &[f32])
                     -> Result<(Vec<f32>, Vec<f32>, Vec<u16>), String> {
            let h = half as i64;
            aten::copy_rows(s, 4, p(&self.logvar), h, None, at(&self.moments, half), h, None, 1, h)?;
            dec::clamp(s, p(&self.logvar), h, -30.0, 20.0)?;
            dec::mul_scalar(s, p(&self.logvar), p(&self.logvar), h, 0.5)?;
            dec::exp(s, p(&self.logvar), p(&self.logvar), h)?;
            let nb = bytes(noise);
            // the buffer is sized for the largest input; upload into this one's prefix (exact-size upload)
            ops.upload(&self.noise.view(0, nb.len()).map_err(|e| e.to_string())?, &nb)?;
            dec::mul_channel(s, p(&self.noise), p(&self.noise), p(&self.logvar), h, h, 1)?;
            dec::add(s, p(&self.noise), p(&self.noise), p(&self.moments), h)?;
            dec::cast_f32_f16(s, p(&self.latent), p(&self.noise), h)?;
            ops.sync()?;
            let mut mb = vec![0u8; 2 * half * 4];
            let n_mb = mb.len();
            ops.download(&mut mb, &self.moments.view(0, n_mb).map_err(|e| e.to_string())?)?;
            let mut zb = vec![0u8; half * 4];
            let n_zb = zb.len();
            ops.download(&mut zb, &self.noise.view(0, n_zb).map_err(|e| e.to_string())?)?;
            let mut lb = vec![0u8; half * 2];
            let n_lb = lb.len();
            ops.download(&mut lb, &self.latent.view(0, n_lb).map_err(|e| e.to_string())?)?;
            Ok((floats(&mb), floats(&zb), lb.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()))
        }

        /// One key frame / reference image: `canvas` is the normalized frame [3, height, width] (host,
        /// [`preprocess`]); `noise` the posterior noise [24, h, w] ([`posterior_noise`]). Tiles (256, or the
        /// side when it is shorter) are encoded round-robin over the 8 ranks and all-gathered (every rank encodes
        /// every tile when there are fewer than 8).
        pub fn encode_frame(&mut self, ops: &Ops, ex: &Exchange, rank: usize, canvas: &[f32], plan: &TilePlan,
                            noise: &[f32]) -> Result<FrameOut, String> {
            let s = ops.stream_ptr() as DevPtr;
            let (lh, lw) = plan.latent_hw();
            let n_lat = lh * lw;
            let ntiles = plan.tiles();
            let (th, tw) = (plan.yl[0], plan.xl[0]);
            let tile_floats = MOMENTS * (th / VAE_RATIO) * (tw / VAE_RATIO);
            if ntiles > self.max_tiles || n_lat > self.max_latent || canvas.len() != 3 * plan.width * plan.height
                || noise.len() != LATENT * n_lat || plan.owned(rank).len() * tile_floats > self.send_floats {
                return Err(format!("vae encode: frame {}x{} ({ntiles} tiles) exceeds the encoder's sizing or inputs \
                                    disagree", plan.width, plan.height));
            }
            let pr = self.program_for(ops, 1, th, tw)?;
            let mut tags = Vec::new();
            let mut crop = vec![0f32; 3 * th * tw];
            for (m, &k) in plan.owned(rank).iter().enumerate() {
                let (y0, x0, h_, w_) = plan.window(k);
                debug_assert_eq!((h_, w_), (th, tw));
                for c in 0..3 {
                    for y in 0..th {
                        let src = (c * plan.height + y0 + y) * plan.width + x0;
                        crop[(c * th + y) * tw..(c * th + y + 1) * tw].copy_from_slice(&canvas[src..src + tw]);
                    }
                }
                ops.upload(&self.input.view(0, crop.len() * 4).map_err(|e| e.to_string())?, &bytes(&crop))?;
                let t = self.run(&pr, s, at(&self.send, m * tile_floats), None)?;
                if m == 0 {
                    tags = t;
                }
            }
            self.gather_assemble(ex, s, plan, tile_floats, MOMENTS, p(&self.moments))?;
            let (moments, z, latent) = self.posterior(ops, s, LATENT * n_lat, noise)?;
            Ok(FrameOut { moments, z, latent, tags })
        }

        /// One reference video: `rgb` the decoded frames [>= used, height, width, 3] (RGB24), `noise` the
        /// posterior noise [24, vt, h, w] ([`posterior_noise_video`]). Per clip, the tiles are encoded
        /// round-robin over the 8 ranks, all-gathered and assembled; clips land in the moments with the token
        /// drop. `keep_tiles` downloads this rank's tile moments (gate).
        pub fn encode_video(&mut self, ops: &Ops, ex: &Exchange, rank: usize, rgb: &[u8], vp: &VideoPlan,
                            noise: &[f32], keep_tiles: bool) -> Result<VideoOut, String> {
            let s = ops.stream_ptr() as DevPtr;
            let plan = &vp.tiles;
            let (vt, lh, lw) = vp.latent_thw();
            let plane = lh * lw;
            let per = clip_latents(CLIP_FRAMES);
            let (th, tw) = (plan.yl[0], plan.xl[0]);
            let tile_floats = MOMENTS * per * (th / VAE_RATIO) * (tw / VAE_RATIO);
            let owned = plan.owned(rank);
            if self.max_video == 0 || plan.tiles() > self.max_tiles || plane > self.max_latent
                || vt * plane > self.max_video || noise.len() != LATENT * vt * plane
                || owned.len() * tile_floats > self.send_floats {
                return Err(format!("vae encode: video {}x{} x {} frames exceeds the encoder's sizing or inputs \
                                    disagree", vp.width, vp.height, vp.used));
            }
            let pr = self.program_for(ops, CLIP_FRAMES, th, tw)?;
            let (mut tags, mut tiles) = (Vec::new(), Vec::new());
            // G8b P1a diagnosis (IG_MXH3_CACHE_TRACE): per-phase wall time of this encode; "sync" also drains the
            // stream after every tile and every clip's gather (attribution only; outputs unchanged)
            let trace = cache_trace_mode();
            let (t_all, mut acc) = (std::time::Instant::now(), [0f64; 6]);
            let lap = |t: &mut std::time::Instant| {
                let v = t.elapsed().as_secs_f64() * 1e3;
                *t = std::time::Instant::now();
                v
            };
            // G8b P1a: the tile inputs are built on a helper thread, in the same order, at most two ahead. Each input
            // is the same `video_tile_input` call as before; `build_ms` now counts this thread's wait for it.
            // G8b M: each input goes through one of two page-locked staging buffers (alternating), so its upload is
            // enqueued without waiting for the stream to drain: the same bytes into the same `input` buffer on the
            // same stream, ahead of the same launches (outputs unchanged). A staging buffer is rewritten only after
            // the event recorded behind its previous upload has completed (`upload_ms` counts that wait).
            let mut stage = std::mem::take(&mut self.stage);
            if stage.len() != 2 || stage.iter().any(|b| b.bytes() < self.input.bytes()) {
                self.stage = stage;
                return Err("vae encode: the video staging buffers are missing or too small".into());
            }
            let mut staged: [Option<rt::Event>; 2] = [None, None];
            let mut n_tile = 0usize;
            let r = std::thread::scope(|sc| -> Result<(), String> {
                let (tx, rx) = std::sync::mpsc::sync_channel::<Result<Vec<f32>, String>>(2);
                let owned_ref = &owned;
                sc.spawn(move || {
                    for i in 0..vp.clips {
                        for &k in owned_ref.iter() {
                            let x = video_tile_input(rgb, vp, i, plan.window(k));
                            let stop = x.is_err();
                            if tx.send(x).is_err() || stop {
                                return;
                            }
                        }
                    }
                });
                for i in 0..vp.clips {
                    for (m, _) in owned.iter().enumerate() {
                        let mut t0 = std::time::Instant::now();
                        let x = rx.recv().map_err(|_| "vae encode: the tile-input thread stopped".to_string())??;
                        acc[0] += lap(&mut t0);
                        let j = n_tile % 2;
                        n_tile += 1;
                        if let Some(ev) = staged[j].take() {
                            ev.sync()?;
                        }
                        let nb = x.len() * 4;
                        stage[j].slice_mut(nb).copy_from_slice(le_bytes(&x));
                        ops.upload(&self.input.view(0, nb).map_err(|e| e.to_string())?, stage[j].slice(nb))?;
                        staged[j] = Some(rt::Event::record(s)?);
                        acc[1] += lap(&mut t0);
                        let t = self.run(&pr, s, at(&self.send, m * tile_floats), None)?;
                        acc[2] += lap(&mut t0);
                        if trace == 2 {
                            ops.sync()?;
                            acc[3] += lap(&mut t0);
                        }
                        if tags.is_empty() {
                            tags = t;
                        }
                        if keep_tiles {
                            ops.sync()?;
                            let mut b = vec![0u8; tile_floats * 4];
                            let nb = b.len();
                            ops.download(&mut b, &self.send.view(m * tile_floats * 4, nb).map_err(|e| e.to_string())?)?;
                            tiles.push(floats(&b));
                        }
                    }
                    let mut t0 = std::time::Instant::now();
                    self.gather_assemble(ex, s, plan, tile_floats, MOMENTS * per, p(&self.clip))?;
                    // clip i -> latent frames 5i.. of every channel (the last clip loses the dropped tokens)
                    let keep = vp.clip_keep(i);
                    aten::copy_rows(s, 4, at(&self.moments, i * per * plane), (vt * plane) as i64, None, p(&self.clip),
                                    (per * plane) as i64, None, MOMENTS as i64, (keep * plane) as i64)?;
                    // the next clip's tiles overwrite `send` / `gathered` / `clip`: same stream, ordered
                    if trace == 2 {
                        ops.sync()?;
                    }
                    acc[4] += lap(&mut t0);
                }
                Ok(())
            });
            // the staging buffers go back only once no enqueued upload still reads them
            let drained = staged.iter().flatten().try_for_each(|ev| ev.sync());
            self.stage = stage;
            r?;
            drained?;
            let mut t0 = std::time::Instant::now();
            let (moments, z, latent) = self.posterior(ops, s, LATENT * vt * plane, noise)?;
            acc[5] += lap(&mut t0);
            if trace > 0 {
                println!("VAE_TRACE rank={rank} mode={} clips={} tiles={} build_ms={:.1} upload_ms={:.1} \
                          launch_ms={:.1} tile_sync_ms={:.1} gather_ms={:.1} posterior_ms={:.1} total_ms={:.1}",
                         if trace == 2 { "sync" } else { "on" }, vp.clips, vp.clips * owned.len(), acc[0], acc[1],
                         acc[2], acc[3], acc[4], acc[5], t_all.elapsed().as_secs_f64() * 1e3);
            }
            Ok(VideoOut { moments, z, latent, tiles, tags })
        }

        /// Uploads one contiguous 256 x 256 key-frame tile input [3, 256, 256] (gate entry: the H0a tile inputs).
        pub fn upload_tile(&self, ops: &Ops, tile: &[f32]) -> Result<(), String> {
            if tile.len() != 3 * TILE * TILE {
                return Err(format!("vae encode: tile of {} floats", tile.len()));
            }
            ops.upload(&self.input.view(0, tile.len() * 4).map_err(|e| e.to_string())?, &bytes(tile))
        }

        /// Uploads one contiguous tile input [3, frames, th, tw] of any size the encoder's buffers hold (gate entry:
        /// R3 closeout B, the reachable small tiles; run it with [`Encoder::program_for`] + [`Encoder::run`]).
        pub fn upload_input(&self, ops: &Ops, frames: usize, th: usize, tw: usize, tile: &[f32]) -> Result<(), String> {
            if tile.len() != 3 * frames * th * tw || tile.len() > self.cap.input {
                return Err(format!("vae encode: tile {frames}x{th}x{tw} of {} floats (buffer {})", tile.len(),
                                   self.cap.input));
            }
            ops.upload(&self.input.view(0, tile.len() * 4).map_err(|e| e.to_string())?, &bytes(tile))
        }
    }

    /// Contiguous strides of a 5-D shape.
    fn strides(d: &[i64; 5]) -> [i64; 5] {
        let mut s = [1i64; 5];
        for i in (0..4).rev() {
            s[i] = s[i + 1] * d[i + 1];
        }
        s
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// R3 closeout B: every single-frame tile program fits the buffers of an image-only encoder
        /// (`Encoder::load`, sized by the 256 x 256 program), so `program_for` never refuses a reachable small tile.
        #[test]
        fn small_tiles_fit_the_image_encoder_buffers() {
            let cap = need(&Program::tile().unwrap());
            let mut n = 0;
            for th in (32..=TILE).step_by(32) {
                for tw in (32..=TILE).step_by(32) {
                    let Ok(pr) = Program::clip(1, th, tw) else { continue };
                    let q = need(&pr);
                    assert!(q.act <= cap.act && q.pad <= cap.pad && q.framed <= cap.framed && q.s <= cap.s
                            && q.gn <= cap.gn && q.input <= cap.input, "{th}x{tw}: {q:?} > {cap:?}");
                    n += 1;
                }
            }
            assert_eq!(n, 60);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// G8b C-2: the glue calls of the key-frame tile and of the video clip have one layout whether written from
    /// the 4-D helpers `Encoder::run` uses or from SGLang's 5-D tensors, and on a small tile every output element
    /// reads the same input elements as the replaced kernels (OffsetCalculator walk vs `glue_old_map`; the
    /// exhaustive run over every program is g8b_c2_cases --exhaustive).
    #[cfg(feature = "sgl-gate")]
    #[test]
    fn glue_layouts_match_torch_and_the_replaced_kernels() {
        for (f, th, tw) in [(1, 256, 256), (CLIP_FRAMES, 256, 256), (1, 32, 64)] {
            let pr = Program::clip(f, th, tw).unwrap();
            let gs = glue_calls(&pr);
            let norms = pr.steps.iter().filter(|s| matches!(s, Step::NormSilu { .. })).count();
            assert_eq!(gs.iter().filter(|g| g.kind == GlueKind::Silu).count(), norms);
            assert_eq!(gs.iter().filter(|g| g.kind == GlueKind::Bias).count(), pr.plan_ids().len());
            let merges = gs.iter().filter(|g| g.kind == GlueKind::MergeTime).count();
            assert_eq!(merges > 0, f > 1, "{f}x{th}x{tw}");
            for g in &gs {
                assert_eq!(glue_layout(g).unwrap(), glue_layout_5d(g).unwrap(), "{g:?}");
                assert!(glue_layout(g).unwrap().can_use_32bit_indexing(), "{g:?}");
            }
        }
        // element maps on the 1 x 32 x 64 tile and on small time-isolated shapes
        let mut gs = glue_calls(&Program::clip(1, 32, 64).unwrap());
        for kind in [GlueKind::MergeTime, GlueKind::SplitTime] {
            gs.push(Glue { kind, c: 6, t: 5, h: 3, w: 2 });
            gs.push(Glue { kind, c: 4, t: 3, h: 1, w: 1 });
        }
        gs.push(Glue { kind: GlueKind::ZeroFrames, c: 3, t: 3, h: 4, w: 5 });
        for g in gs {
            let l = glue_layout(&g).unwrap();
            let st: Vec<Vec<i64>> = l.strides.iter().map(|s| s.iter().map(|b| b / 4).collect()).collect();
            let mut seen = std::collections::HashSet::new();
            for lin in 0..l.numel() {
                let (mut r, mut off) = (lin, vec![0i64; st.len()]);
                for (d, &n) in l.sizes.iter().enumerate() {
                    for (a, o) in off.iter_mut().enumerate() {
                        *o += (r % n) * st[a][d];
                    }
                    r /= n;
                }
                assert!(seen.insert(off[0]), "{g:?}: output {} twice", off[0]);
                let m = glue_old_map(&g, off[0]).unwrap_or_else(|| panic!("{g:?}: {} not written before", off[0]));
                assert_eq!(off[1], m[0], "{g:?} at {}", off[0]);
                if g.kind == GlueKind::Bias || g.kind == GlueKind::Add {
                    assert_eq!(off[2], m[1], "{g:?} at {}", off[0]);
                }
            }
        }
    }

    #[test]
    fn tiles_match_the_measured_layouts() {
        // FACTS.md 3: 1344x768 -> y starts 0/160/336/512 (overlaps 96, 80, 80), x 0/176/352/528/704/896/1088
        let p = TilePlan::new(1344, 768).unwrap();
        assert_eq!(p.ys, vec![0, 160, 336, 512]);
        assert_eq!(p.yo, vec![96, 80, 80]);
        assert_eq!(p.xs, vec![0, 176, 352, 528, 704, 896, 1088]);
        assert_eq!(p.xo, vec![80, 80, 80, 80, 64, 64]);
        assert_eq!((p.tiles(), p.world), (28, 8));
        assert_eq!(p.owned(0), vec![0, 8, 16, 24]);
        assert_eq!(p.owned(7), vec![7, 15, 23]);
        assert_eq!(TilePlan::new(768, 1152).unwrap().tiles(), 24);
        assert_eq!(TilePlan::new(768, 768).unwrap().tiles(), 16);
        // the widest fl2va canvas: 11 tiles on one axis
        assert_eq!(TilePlan::new(2016, 512).unwrap().xs.len(), 11);
        let small = TilePlan::new(256, 512).unwrap();
        assert_eq!((small.tiles(), small.world, small.owned(5)), (3, 1, vec![0, 1, 2]));
    }

    /// FAKE-SKIP-CHECKS A35: the checks of the shared tile_assemble kernel (h3-aten-decode.cu:544-565), which the
    /// fake device skips, on the latent-unit grid `encode_frame` passes (16 x 16 latent tiles), for every fl2va
    /// canvas (not only the widest): 1..=12 tiles per axis, every start and overlap a whole latent (/ 16), the
    /// first tile at 0, each next start = start + 16 - overlap, and the assembled extent (last start + 16) = the
    /// canvas' latent size (the moments buffer).
    #[test]
    #[cfg(feature = "sgl-gate")]
    fn tile_assemble_grid_holds_on_every_fl2va_canvas() {
        let canvases = crate::sgl_serve::fl2va_canvases().unwrap();
        assert_eq!(canvases.len(), 1317);
        let lat_tile = TILE / VAE_RATIO;
        let mut widest = 0;
        for &(w, h) in &canvases {
            let p = TilePlan::new(w as usize, h as usize).unwrap();
            let (lh, lw) = p.latent_hw();
            for (starts, overlaps, extent, axis) in [(&p.ys, &p.yo, lh, "y"), (&p.xs, &p.xo, lw, "x")] {
                let at = format!("{w}x{h} {axis}");
                let n = starts.len();
                assert!((1..=crate::sgl_serve::MAX_TILE_AXIS).contains(&n), "{at}: {n} tiles");
                assert_eq!(overlaps.len(), n - 1, "{at}");
                assert!(starts.iter().chain(overlaps.iter()).all(|v| v % VAE_RATIO == 0), "{at}: {starts:?} {overlaps:?}");
                let s0: Vec<usize> = starts.iter().map(|v| v / VAE_RATIO).collect();
                assert_eq!(s0[0], 0, "{at}");
                for i in 0..n - 1 {
                    assert_eq!(s0[i + 1], s0[i] + lat_tile - overlaps[i] / VAE_RATIO, "{at}: tile {i}");
                }
                assert_eq!(s0[n - 1] + lat_tile, extent, "{at}: assembled extent");
                widest = widest.max(n);
            }
        }
        assert_eq!(widest, 11);
    }

    /// K2 / FAKE-SKIP-CHECKS A35 for ref2va (E1 of a1cb2333a: a 2048 x 8192 reference image is 11 x 43 tiles):
    /// every reference image / video shape the ref2va server can resolve -- multiples of 32, short edge <= 2048,
    /// long edge <= 4 x short (+ the rounding of each edge to 32) -- assembles through
    /// `dec::tile_assemble_blocked_f32`: a grid of up to 12 tiles per axis passes the kernel's checks as is;
    /// a larger one splits into blocks that each pass them and fit the encoder's temporary (sized as
    /// `load_with_video` sizes it); and every shape fits the server's tile capacity (2048 x 8192).
    #[test]
    #[cfg(feature = "sgl-gate")]
    fn small_reference_tiles_have_programs() {
        // R3 G8a (FAKE-SKIP-CHECKS A26 / A43, fixed): every tile with a ledger plan builds, including the small
        // reference-image tiles (engine 41 knobs now in kKnobs; GroupNorm D * HxW < 512 runs ATen's 32-thread launch).
        let (mut ok, mut noplan) = (Vec::new(), Vec::new());
        for th in (32..=TILE).step_by(32) {
            for tw in (32..=TILE).step_by(32) {
                match Program::clip(1, th, tw) {
                    Ok(_) => ok.push((th, tw)),
                    Err(e) if e.contains("no ledger plan") => noplan.push((th, tw)),
                    Err(e) => panic!("{th}x{tw}: {e}"),
                }
            }
        }
        // the 4 tiles without a plan are beyond the 1:4 aspect bound of a reference image
        assert_eq!((ok.len(), noplan.len()), (60, 4));
        assert_eq!(noplan, vec![(32, 224), (32, 256), (224, 32), (256, 32)]);
        assert!(Program::clip(CLIP_FRAMES, TILE, TILE).is_ok());
        // the small GroupNorms these tiles run, e.g. 64 x 64 at c = 512: D * HxW = 16 * 16 = 256 < 512
        mxh3_kernels::sgl::dec::group_norm_check(1, 512, (64 / 16) * (64 / 16), GN_GROUPS).unwrap();
    }

    #[test]
    #[cfg(feature = "sgl-gate")]
    fn ref2va_reference_shapes_assemble_in_blocks() {
        use mxh3_kernels::sgl::dec;
        let lt = (TILE / VAE_RATIO) as i32;
        let cap = [(2048usize, 8192usize), (8192, 2048)].map(|(w, h)| TilePlan::new(w, h).unwrap().tiles());
        let max_tiles = cap[0].max(cap[1]);
        let tmp = dec::tile_blocked_tmp_floats((TILE / VAE_RATIO, TILE / VAE_RATIO), MOMENTS * clip_latents(CLIP_FRAMES));
        let (mut blocked, mut widest, mut shapes) = (0usize, 0usize, 0usize);
        for short in (32..=2048usize).step_by(32) {
            for long in (short..=(4 * short + 64).min(8192)).step_by(32) {
                for (w, h) in [(short, long), (long, short)] {
                    let p = TilePlan::new(w, h).unwrap();
                    assert!(p.tiles() <= max_tiles, "{w}x{h}: {} tiles > {max_tiles}", p.tiles());
                    let r = VAE_RATIO;
                    let y0: Vec<i32> = p.ys.iter().map(|v| (v / r) as i32).collect();
                    let x0: Vec<i32> = p.xs.iter().map(|v| (v / r) as i32).collect();
                    let yov: Vec<i32> = p.yo.iter().map(|v| (v / r) as i32).collect();
                    let xov: Vec<i32> = p.xo.iter().map(|v| (v / r) as i32).collect();
                    let tl = ((p.yl[0] / r) as i32, (p.xl[0] / r) as i32);
                    assert!(tl.0 <= lt && tl.1 <= lt, "{w}x{h}");
                    let slot: Vec<i64> = (0..p.tiles() as i64).collect();
                    let (lh, lw) = p.latent_hw();
                    assert_eq!(((y0[y0.len() - 1] + tl.0) as usize, (x0[x0.len() - 1] + tl.1) as usize), (lh, lw),
                               "{w}x{h}: assembled extent");
                    widest = widest.max(y0.len()).max(x0.len());
                    shapes += 1;
                    if y0.len() <= dec::TILE_AXIS_MAX && x0.len() <= dec::TILE_AXIS_MAX {
                        dec::tile_grid_check(tl, &y0, &x0, &yov, &xov, &slot).unwrap_or_else(|e| panic!("{w}x{h}: {e}"));
                        continue;
                    }
                    blocked += 1;
                    for b in dec::tile_blocks(tl, &y0, &x0, &yov, &xov, &slot, dec::TILE_AXIS_MAX - 1).unwrap() {
                        dec::tile_grid_check(tl, &b.y0, &b.x0, &b.yov, &b.xov, &b.slot)
                            .unwrap_or_else(|e| panic!("{w}x{h} block at ({}, {}): {e}", b.dy, b.dx));
                        let need = MOMENTS * clip_latents(CLIP_FRAMES) * b.out_h * b.out_w;
                        assert!(need <= tmp, "{w}x{h}: block needs {need} floats > {tmp}");
                    }
                }
            }
        }
        assert_eq!(widest, 43);
        assert!(blocked > 0 && shapes > blocked, "{blocked} of {shapes}");
    }

    #[test]
    fn tile_program_matches_the_ledger() {
        let p = Program::tile().unwrap();
        let convs = p.plan_ids();
        let norms = p.steps.iter().filter(|s| matches!(s, Step::NormSilu { .. })).count();
        assert_eq!((convs.len(), norms), (34, 25));
        // the vc ledger plans of the 1-frame tile are the 19 G2 plans (same signature, engine, knobs)
        let g2: Vec<usize> = convs.iter().map(|&i| {
            let v = &vc_plans()[i];
            let k = PLANS.iter().position(|q| q.x == v.x && q.w == v.w && q.stride == v.stride).expect("G2 plan");
            assert_eq!((v.engine, v.knobs.as_str()), (PLANS[k].engine, PLANS[k].knobs), "{}", PLANS[k].layer);
            assert_eq!(plan_key(&v.tag), plan_key(PLANS[k].tag), "{}", PLANS[k].layer);
            k
        }).collect();
        // INVENTORY 3: calls per signature (ledger order)
        let want = [1, 4, 1, 1, 3, 1, 1, 4, 1, 1, 3, 1, 1, 4, 1, 3, 1, 1, 1];
        let got: Vec<usize> = (0..19).map(|i| g2.iter().filter(|&&c| c == i).count()).collect();
        assert_eq!(got, want);
        assert_eq!(plans_max_ws(), 137_566_224);
        // GroupNorm shapes (INVENTORY 1.4)
        let mut gn: Vec<(usize, usize)> = p.steps.iter().filter_map(|s| match s {
            Step::NormSilu { c, t: 1, hw, .. } => Some((*c, *hw)),
            _ => None,
        }).collect();
        gn.sort();
        let mut want_gn = vec![];
        for (c, side, n) in [(128, 256, 4), (128, 128, 1), (256, 128, 3), (256, 64, 4), (256, 32, 1), (512, 32, 3),
                             (512, 16, 5), (1024, 16, 4)] {
            want_gn.extend(std::iter::repeat((c, side * side)).take(n));
        }
        want_gn.sort();
        assert_eq!(gn, want_gn);
        assert!(gn.iter().all(|(c, hw)| (*c as i64 / GN_GROUPS) as usize * hw >= 512));
        assert_eq!(p.convs.len(), 34);
        assert_eq!((p.act, p.pad, p.framed), (128 * 256 * 256, 128 * 258 * 258, 3 * 128 * 258 * 258));
        assert_eq!(p.out, TILE_MOMENTS);
        assert_eq!(plan_key("ConvFwd_eng48_k2=2_k6=0"), plan_key("eng48_k6=0_k2=2"));
    }

    /// The 17-frame video clip tile: time 17 -> 9 -> 5 through the two time-stride downsamples, every conv in
    /// the vc ledger, the same weight layout as the key-frame tile, per-frame GroupNorm on 17 / 9 / 5 frames.
    #[test]
    fn clip_program_matches_the_ledger() {
        let p = Program::clip(CLIP_FRAMES, TILE, TILE).unwrap();
        let base = Program::tile().unwrap();
        assert_eq!((&p.convs, &p.norms), (&base.convs, &base.norms));
        assert_eq!(clip_latents(CLIP_FRAMES), 5);
        assert_eq!(clip_latents(1), 1);
        assert_eq!(p.out, MOMENTS * 5 * 16 * 16);
        let ts: std::collections::BTreeSet<usize> = p.steps.iter().filter_map(|s| match s {
            Step::NormSilu { t, .. } => Some(*t),
            _ => None,
        }).collect();
        assert_eq!(ts.into_iter().collect::<Vec<_>>(), vec![5, 9, 17]);
        assert_eq!((p.act, p.framed), (128 * 17 * 256 * 256, 128 * 19 * 258 * 258));
        assert_eq!(p.gn_frames, 17);
        // the conv inputs carry the 2 causal frames: conv_in sees [1, 3, 19, 258, 258]
        assert_eq!(vc_plans()[p.plan_ids()[0]].x, [1, 3, 19, 258, 258]);
        assert!(p.ws_bound() > 0);
        // every image tile size of the ledger has a 1-frame program
        let mut sizes = std::collections::BTreeSet::new();
        for v in vc_plans() {
            if v.w[1] == 3 && v.x[2] == 3 {
                sizes.insert(((v.x[3] - 2) as usize, (v.x[4] - 2) as usize));
            }
        }
        assert_eq!(sizes.len(), 60);
        for &(th, tw) in &sizes {
            Program::clip(1, th, tw).unwrap_or_else(|e| panic!("{th}x{tw}: {e}"));
        }
        assert!(Program::clip(CLIP_FRAMES, 128, 256).is_err() || sizes.contains(&(128, 256)));
    }

    #[test]
    #[cfg(feature = "sgl-gate")]
    fn video_plan_and_tile_inputs() {
        // H0a-1 req4: 768x1344, 73 used frames -> 5 clips, 22 latents, 28 tiles per clip
        let vp = VideoPlan::new(1344, 768, 73).unwrap();
        assert_eq!((vp.clips, vp.latent_thw(), vp.tiles.tiles()), (5, (22, 48, 84), 28));
        assert_eq!((0..5).map(|i| vp.clip_keep(i)).collect::<Vec<_>>(), vec![5, 5, 5, 5, 2]);
        assert_eq!(VideoPlan::new(1344, 768, 90).unwrap().latent_t, 27);
        // top-left crop to multiples of 32
        let odd = VideoPlan::new(1000, 600, 22).unwrap();
        assert_eq!((odd.tiles.width, odd.tiles.height, odd.latent_t), (992, 576, 7));
        // the last clip repeats the last used frame; values are the preprocess ones
        let (w, h, used) = (64usize, 32usize, 20usize);
        let rgb: Vec<u8> = (0..used * w * h * 3).map(|i| (i * 7 % 251) as u8).collect();
        let vp = VideoPlan::new(w, h, used).unwrap();
        let x = video_tile_input(&rgb, &vp, 1, (0, 32, 32, 32)).unwrap();
        let fb = w * h * 3;
        for j in 0..CLIP_FRAMES {
            let f = (17 + j).min(used - 1);
            let pre = preprocess(&rgb[f * fb..(f + 1) * fb], w, h).unwrap();
            for c in 0..3 {
                for y in 0..32 {
                    for xx in 0..32 {
                        assert_eq!(x[((c * 17 + j) * 32 + y) * 32 + xx].to_bits(),
                                   pre[(c * h + y) * w + 32 + xx].to_bits());
                    }
                }
            }
        }
        // rows: latent frames outermost, each the key-frame rows
        let (t, lh, lw) = (2, 4, 6);
        let lat: Vec<u16> = (0..LATENT * t * lh * lw).map(|i| f16_rne(i as f32 * 0.01)).collect();
        let (m, sd) = (vec![0.5f32; LATENT], vec![2.0f32; LATENT]);
        let rows = video_cond_rows(&lat, t, lh, lw, &m, &sd).unwrap();
        for f in 0..t {
            let fr: Vec<u16> = (0..LATENT).flat_map(|c| lat[(c * t + f) * lh * lw..(c * t + f + 1) * lh * lw].to_vec())
                .collect();
            let one = cond_rows(&fr, lh, lw, &m, &sd).unwrap();
            assert_eq!(&rows[f * one.len()..(f + 1) * one.len()], &one[..]);
        }
        assert_eq!(posterior_noise_video(1, 4, 6), posterior_noise(4, 6));
        // the host constants agree with the ref2va module's
        assert_eq!((CLIP_FRAMES, CLIP_TOKEN_DROP), (crate::sgl_ref2va_host::VAE_CLIP, crate::sgl_ref2va_host::VAE_TOKEN_DROP));
        assert_eq!(clip_latents(CLIP_FRAMES), crate::sgl_ref2va_host::VAE_TOKENS_PER_CLIP);
        for n in [22usize, 39, 73, 90, 200] {
            let used = crate::sgl_ref2va_host::video_used_frames(n).unwrap();
            assert_eq!(VideoPlan::new(1344, 768, used).unwrap().latent_t,
                       crate::sgl_ref2va_host::video_latent_t(n).unwrap());
        }
    }

    #[test]
    fn half_precision_rounding() {
        for (x, h) in [(1.0f32, 0x3c00u16), (65504.0, 0x7bff), (65520.0, 0x7c00), (-2.0, 0xc000),
                       (5.960464477539063e-8, 0x0001), (2.980232238769531e-8, 0x0000), (1.0009765625, 0x3c01),
                       (1.00048828125, 0x3c00), (1.00146484375, 0x3c02)] {
            assert_eq!(f16_rne(x), h, "{x}");
        }
        for h in [0u16, 1, 0x3ff, 0x400, 0x3c00, 0x7bff, 0x8001, 0xfbff] {
            assert_eq!(f16_rne(f16_to_f32(h)), h);
        }
    }

    #[test]
    fn blend_two_tiles_by_hand() {
        // 1 channel, two 1x4 tiles side by side with a 2-wide overlap (latent units)
        let plan = TilePlan { width: 96, height: 16, ys: vec![0], yl: vec![16], yo: vec![], xs: vec![0, 32],
                              xl: vec![64, 64], xo: vec![32], world: 1 };
        let a: Vec<f32> = (0..MOMENTS * 4).map(|i| (i % 4) as f32).collect();
        let b: Vec<f32> = vec![10.0; MOMENTS * 4];
        let out = assemble(&plan, &[a, b]).unwrap();
        // first 2 columns from a, then blend(ext 2): pos 0 -> a[2]*1 + 10*0 = 2, pos 1 -> a[3]*0.5 + 10*0.5 = 6.5
        assert_eq!(&out[..6], &[0.0, 1.0, 2.0, 6.5, 10.0, 10.0]);
    }
}
