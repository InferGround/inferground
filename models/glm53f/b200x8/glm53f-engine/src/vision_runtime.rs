//! Rank-local 24-layer `Glm5NextVisionModel` CUDA runtime.
//!
//! Loads all 347 BF16 `model.visual.*` tensors from the safetensors checkpoint onto the
//! rank's GPU (~840 MiB total), pre-permuting `downsample.weight [4096, 1024, 2, 2]` to
//! `[4096, 2, 2, 1024]` once at load time so both `patch_embed` and `downsample` execute
//! as direct BF16 GEMMs with zero runtime permutation.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use glm53f_kernels::glm53f::vit_ops;
use glm53f_kernels::host::{DeviceBuf, Stream};
use serde_json::Value;

use crate::forward_device::r5_native_head;
use crate::r5_native_mla::packed::{Decoder, Dense, DENSE_HEAD_DIM};
use crate::{Error, Result};

const VIT_DEPTH: usize = 24;
const VIT_HIDDEN: usize = 1024;
const VIT_HEADS: usize = 16;
const VIT_HEAD_DIM: usize = 64;
/// Row width of Q, K, V and the attention output: each 64-wide head sits in 128 (the upper half zero),
/// the head width of FlashInfer's kernel for separate dense Q, K and V.
const VIT_ATTN_WIDTH: usize = VIT_HEADS * DENSE_HEAD_DIM;
/// 1 / sqrt(VIT_HEAD_DIM), the unpadded head width.
const VIT_ATTN_SCALE: f64 = 0.125;
const VIT_INTER: usize = 4096;
const VIT_OUT_HIDDEN: usize = 4096;
const VIT_MERGER_INTER: usize = 10240;
const VIT_PATCH: usize = 14;
const VIT_MERGE: usize = 2;
const VIT_PATCH_DIM: usize = 3 * 2 * VIT_PATCH * VIT_PATCH; // 1176
const VIT_RMS_EPS: f32 = 1e-5;
const VIT_SWIGLU_LIMIT: f32 = 10.0;
const VIT_ROPE_THETA: f32 = 10000.0;
const VIT_GEMM_CHUNK: usize = 4096;

const CLIP_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const CLIP_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];
const RESCALE_FACTOR: f32 = 1.0 / 255.0;

fn error(message: impl std::fmt::Display) -> Error {
    Error::new(format!("vision-runtime: {message}"))
}

fn alloc(bytes: usize) -> Result<DeviceBuf> {
    DeviceBuf::alloc(bytes.max(16)).map_err(error)
}

fn view_at(buf: &DeviceBuf, offset: usize, bytes: usize) -> DeviceBuf {
    DeviceBuf::from_dev_ptr(buf.ptr_at(offset).cast_mut(), bytes)
}

struct VitBlockWeights {
    norm1_w: DeviceBuf,
    norm2_w: DeviceBuf,
    qkv_w: DeviceBuf,
    qkv_b: DeviceBuf,
    q_norm_w: DeviceBuf,
    k_norm_w: DeviceBuf,
    /// `[1024, VIT_ATTN_WIDTH]`: the checkpoint's columns at the padded heads' places, zeros between.
    proj_w: DeviceBuf,
    proj_b: DeviceBuf,
    gate_w: DeviceBuf,
    gate_b: DeviceBuf,
    up_w: DeviceBuf,
    up_b: DeviceBuf,
    down_w: DeviceBuf,
    down_b: DeviceBuf,
}

struct VitScratch {
    cap_patches: usize,
    rgb_u8: DeviceBuf,
    patches: DeviceBuf,
    h: DeviceBuf,
    x_norm: DeviceBuf,
    qkv: DeviceBuf,
    k: DeviceBuf,
    lengths: DeviceBuf,
    proj_o: DeviceBuf,
    /// The attention half of a block uses these three too, before the MLP half writes them: Q, V and
    /// the attention output (VIT_ATTN_WIDTH <= VIT_INTER).
    mlp_g: DeviceBuf,
    mlp_u: DeviceBuf,
    mlp_act: DeviceBuf,
    rope_cos: DeviceBuf,
    rope_sin: DeviceBuf,
    m_h: DeviceBuf,
    m_proj: DeviceBuf,
    m_gate: DeviceBuf,
    m_up: DeviceBuf,
}

impl VitScratch {
    fn allocate(cap_patches: usize) -> Result<Self> {
        let cap_merged = (cap_patches / 4).max(1);
        let max_rgb = cap_patches * VIT_PATCH * VIT_PATCH * 3;
        Ok(Self {
            cap_patches,
            rgb_u8: alloc(max_rgb)?,
            patches: alloc(cap_patches * VIT_PATCH_DIM * 2)?,
            h: alloc(cap_patches * VIT_HIDDEN * 2)?,
            x_norm: alloc(cap_patches * VIT_HIDDEN * 2)?,
            qkv: alloc(cap_patches * 3 * VIT_HIDDEN * 2)?,
            k: alloc(cap_patches * VIT_ATTN_WIDTH * 2)?,
            lengths: alloc(12)?,
            proj_o: alloc(cap_patches * VIT_HIDDEN * 2)?,
            mlp_g: alloc(cap_patches * VIT_INTER * 2)?,
            mlp_u: alloc(cap_patches * VIT_INTER * 2)?,
            mlp_act: alloc(cap_patches * VIT_INTER * 2)?,
            rope_cos: alloc(cap_patches * VIT_HEAD_DIM * 4)?,
            rope_sin: alloc(cap_patches * VIT_HEAD_DIM * 4)?,
            m_h: alloc(cap_merged * VIT_OUT_HIDDEN * 2)?,
            m_proj: alloc(cap_merged * VIT_OUT_HIDDEN * 2)?,
            m_gate: alloc(cap_merged * VIT_MERGER_INTER * 2)?,
            m_up: alloc(cap_merged * VIT_MERGER_INTER * 2)?,
        })
    }
}

/// Resident 24-layer `Glm5NextVisionModel` tower on one GPU rank.
pub struct VisionRuntime {
    patch_w: DeviceBuf,
    patch_b: DeviceBuf,
    blocks: Vec<VitBlockWeights>,
    post_ln_w: DeviceBuf,
    /// Pre-permuted from `[4096, 1024, 2, 2]` to `[4096, 2, 2, 1024]` (`[4096, 4096]` BF16).
    downsample_w: DeviceBuf,
    downsample_b: DeviceBuf,
    merger_proj_w: DeviceBuf,
    merger_ln_w: DeviceBuf,
    merger_ln_b: DeviceBuf,
    merger_gate_w: DeviceBuf,
    merger_up_w: DeviceBuf,
    merger_down_w: DeviceBuf,
    scratch: Option<VitScratch>,
}

struct ShardReader {
    dir: std::path::PathBuf,
    weight_map: BTreeMap<String, String>,
    headers: BTreeMap<String, (u64, Value)>,
}

impl ShardReader {
    fn open(checkpoint_dir: &Path) -> Result<Self> {
        let idx_bytes =
            std::fs::read(checkpoint_dir.join("model.safetensors.index.json")).map_err(error)?;
        let idx: Value = serde_json::from_slice(&idx_bytes).map_err(error)?;
        let map_obj = idx
            .get("weight_map")
            .and_then(Value::as_object)
            .ok_or_else(|| error("model.safetensors.index.json missing weight_map"))?;
        let mut weight_map = BTreeMap::new();
        for (k, v) in map_obj {
            if k.starts_with("model.visual.") {
                if let Some(s) = v.as_str() {
                    weight_map.insert(k.clone(), s.to_owned());
                }
            }
        }
        Ok(Self {
            dir: checkpoint_dir.to_path_buf(),
            weight_map,
            headers: BTreeMap::new(),
        })
    }

    fn read_bf16(&mut self, name: &str, expected_elems: usize) -> Result<Vec<u8>> {
        let shard = self
            .weight_map
            .get(name)
            .ok_or_else(|| error(format!("checkpoint missing visual tensor {name}")))?
            .clone();
        if !self.headers.contains_key(&shard) {
            let mut f = File::open(self.dir.join(&shard)).map_err(error)?;
            let mut len_buf = [0u8; 8];
            f.read_exact(&mut len_buf).map_err(error)?;
            let hdr_len = u64::from_le_bytes(len_buf);
            let mut hdr_bytes = vec![0u8; hdr_len as usize];
            f.read_exact(&mut hdr_bytes).map_err(error)?;
            let hdr: Value = serde_json::from_slice(&hdr_bytes).map_err(error)?;
            self.headers.insert(shard.clone(), (8 + hdr_len, hdr));
        }
        let (data_base, hdr) = self.headers.get(&shard).expect("inserted above");
        let entry = hdr
            .get(name)
            .ok_or_else(|| error(format!("{shard} header missing {name}")))?;
        let dtype = entry.get("dtype").and_then(Value::as_str).unwrap_or("");
        if dtype != "BF16" {
            return Err(error(format!("{name} has dtype {dtype}, expected BF16")));
        }
        let offsets = entry
            .get("data_offsets")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 2)
            .ok_or_else(|| error(format!("{name} missing data_offsets")))?;
        let start = offsets[0].as_u64().ok_or_else(|| error("bad offset"))?;
        let end = offsets[1].as_u64().ok_or_else(|| error("bad offset"))?;
        let want_bytes = (expected_elems * 2) as u64;
        if end - start != want_bytes {
            return Err(error(format!(
                "{name} has {} bytes, expected {want_bytes}",
                end - start
            )));
        }
        let mut f = File::open(self.dir.join(&shard)).map_err(error)?;
        f.seek(SeekFrom::Start(data_base + start)).map_err(error)?;
        let mut buf = vec![0u8; want_bytes as usize];
        f.read_exact(&mut buf).map_err(error)?;
        Ok(buf)
    }

    fn upload_bf16(&mut self, name: &str, expected_elems: usize) -> Result<DeviceBuf> {
        let host = self.read_bf16(name, expected_elems)?;
        let mut dev = alloc(host.len())?;
        dev.write(0, &host).map_err(error)?;
        Ok(dev)
    }
}

/// Permute BF16 `downsample.weight` from `[O=4096, C=1024, KH=2, KW=2]` to
/// `[O=4096, KH=2, KW=2, C=1024]` so `[N_merged, 2, 2, 1024]` patches multiply directly
/// as a single GEMM with zero runtime permutation.
fn permute_downsample_bf16(src: &[u8]) -> Vec<u8> {
    let mut dst = vec![0u8; src.len()];
    let c_dim = VIT_HIDDEN;
    for o in 0..VIT_OUT_HIDDEN {
        for c in 0..c_dim {
            for kh in 0..VIT_MERGE {
                for kw in 0..VIT_MERGE {
                    let src_idx = (((o * c_dim + c) * VIT_MERGE + kh) * VIT_MERGE + kw) * 2;
                    let dst_idx = (((o * VIT_MERGE + kh) * VIT_MERGE + kw) * c_dim + c) * 2;
                    dst[dst_idx] = src[src_idx];
                    dst[dst_idx + 1] = src[src_idx + 1];
                }
            }
        }
    }
    dst
}

/// `attn.proj.weight` `[1024, 16 * 64]` with 64 zero columns after each head's 64.
fn pad_proj_bf16(src: &[u8]) -> Vec<u8> {
    let (head, padded) = (VIT_HEAD_DIM * 2, DENSE_HEAD_DIM * 2);
    let mut dst = vec![0u8; src.len() / head * padded];
    for (from, to) in src.chunks_exact(head).zip(dst.chunks_exact_mut(padded)) {
        to[..head].copy_from_slice(from);
    }
    dst
}

/// Chunked BF16 GEMM (`D[m, n] = A[m, k] @ B[n, k]^T`) respecting `head.bf16_gemm_nt`'s
/// `<= 4096` row capacity per call.
#[allow(clippy::too_many_arguments)]
fn gemm_bf16_chunked(
    stream: &Stream,
    head: &r5_native_head::Runtime,
    weight: &DeviceBuf,
    input: &DeviceBuf,
    output: &mut DeviceBuf,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    for first in (0..m).step_by(VIT_GEMM_CHUNK) {
        let rows = (m - first).min(VIT_GEMM_CHUNK);
        head.bf16_gemm_nt(
            stream,
            weight.ptr().cast(),
            input.ptr_at(first * k * 2).cast(),
            output.ptr_at(first * n * 2).cast_mut().cast(),
            rows,
            n,
            k,
            false,
        )?;
    }
    Ok(())
}

impl VisionRuntime {
    /// Load all 347 `model.visual.*` BF16 tensors from `checkpoint_dir` onto the active GPU.
    pub fn open(checkpoint_dir: &Path) -> Result<Self> {
        let mut r = ShardReader::open(checkpoint_dir)?;
        let patch_w = r.upload_bf16("model.visual.patch_embed.proj.weight", VIT_HIDDEN * VIT_PATCH_DIM)?;
        let patch_b = r.upload_bf16("model.visual.patch_embed.proj.bias", VIT_HIDDEN)?;

        let mut blocks = Vec::with_capacity(VIT_DEPTH);
        for i in 0..VIT_DEPTH {
            let p = format!("model.visual.blocks.{i}");
            let proj = pad_proj_bf16(&r.read_bf16(&format!("{p}.attn.proj.weight"), VIT_HIDDEN * VIT_HIDDEN)?);
            let mut proj_w = alloc(proj.len())?;
            proj_w.write(0, &proj).map_err(error)?;
            blocks.push(VitBlockWeights {
                norm1_w: r.upload_bf16(&format!("{p}.norm1.weight"), VIT_HIDDEN)?,
                norm2_w: r.upload_bf16(&format!("{p}.norm2.weight"), VIT_HIDDEN)?,
                qkv_w: r.upload_bf16(&format!("{p}.attn.qkv.weight"), 3 * VIT_HIDDEN * VIT_HIDDEN)?,
                qkv_b: r.upload_bf16(&format!("{p}.attn.qkv.bias"), 3 * VIT_HIDDEN)?,
                q_norm_w: r.upload_bf16(&format!("{p}.attn.q_norm.weight"), VIT_HEAD_DIM)?,
                k_norm_w: r.upload_bf16(&format!("{p}.attn.k_norm.weight"), VIT_HEAD_DIM)?,
                proj_w,
                proj_b: r.upload_bf16(&format!("{p}.attn.proj.bias"), VIT_HIDDEN)?,
                gate_w: r.upload_bf16(&format!("{p}.mlp.gate_proj.weight"), VIT_INTER * VIT_HIDDEN)?,
                gate_b: r.upload_bf16(&format!("{p}.mlp.gate_proj.bias"), VIT_INTER)?,
                up_w: r.upload_bf16(&format!("{p}.mlp.up_proj.weight"), VIT_INTER * VIT_HIDDEN)?,
                up_b: r.upload_bf16(&format!("{p}.mlp.up_proj.bias"), VIT_INTER)?,
                down_w: r.upload_bf16(&format!("{p}.mlp.down_proj.weight"), VIT_HIDDEN * VIT_INTER)?,
                down_b: r.upload_bf16(&format!("{p}.mlp.down_proj.bias"), VIT_HIDDEN)?,
            });
        }

        let post_ln_w = r.upload_bf16("model.visual.post_layernorm.weight", VIT_HIDDEN)?;
        let ds_raw = r.read_bf16(
            "model.visual.downsample.weight",
            VIT_OUT_HIDDEN * VIT_HIDDEN * VIT_MERGE * VIT_MERGE,
        )?;
        let ds_perm = permute_downsample_bf16(&ds_raw);
        let mut downsample_w = alloc(ds_perm.len())?;
        downsample_w.write(0, &ds_perm).map_err(error)?;
        let downsample_b = r.upload_bf16("model.visual.downsample.bias", VIT_OUT_HIDDEN)?;

        let merger_proj_w =
            r.upload_bf16("model.visual.merger.proj.weight", VIT_OUT_HIDDEN * VIT_OUT_HIDDEN)?;
        let merger_ln_w =
            r.upload_bf16("model.visual.merger.post_projection_norm.weight", VIT_OUT_HIDDEN)?;
        let merger_ln_b =
            r.upload_bf16("model.visual.merger.post_projection_norm.bias", VIT_OUT_HIDDEN)?;
        let merger_gate_w = r.upload_bf16(
            "model.visual.merger.gate_proj.weight",
            VIT_MERGER_INTER * VIT_OUT_HIDDEN,
        )?;
        let merger_up_w = r.upload_bf16(
            "model.visual.merger.up_proj.weight",
            VIT_MERGER_INTER * VIT_OUT_HIDDEN,
        )?;
        let merger_down_w = r.upload_bf16(
            "model.visual.merger.down_proj.weight",
            VIT_OUT_HIDDEN * VIT_MERGER_INTER,
        )?;

        Ok(Self {
            patch_w,
            patch_b,
            blocks,
            post_ln_w,
            downsample_w,
            downsample_b,
            merger_proj_w,
            merger_ln_w,
            merger_ln_b,
            merger_gate_w,
            merger_up_w,
            merger_down_w,
            scratch: None,
        })
    }

    /// Encode one aligned `[height, width, 3]` u8 RGB image into `[N_merged, 4096]` BF16
    /// vision embeddings on `stream`, returning a dedicated device buffer.
    pub(crate) fn encode(
        &mut self,
        stream: &Stream,
        head: &r5_native_head::Runtime,
        attention: &mut Decoder,
        height: u32,
        width: u32,
        rgb_u8: &[u8],
    ) -> Result<DeviceBuf> {
        let h = height as usize;
        let w = width as usize;
        let factor = VIT_PATCH * VIT_MERGE;
        if h == 0 || w == 0 || !h.is_multiple_of(factor) || !w.is_multiple_of(factor) {
            return Err(error(format!(
                "image dimensions {w}x{h} must be positive multiples of {factor}"
            )));
        }
        if rgb_u8.len() != h * w * 3 {
            return Err(error(format!(
                "rgb byte length {} != {}",
                rgb_u8.len(),
                h * w * 3
            )));
        }
        let gh = h / VIT_PATCH;
        let gw = w / VIT_PATCH;
        let n_patches = gh * gw;
        let n_merged = n_patches / (VIT_MERGE * VIT_MERGE);

        let need_alloc = self
            .scratch
            .as_ref()
            .is_none_or(|s| s.cap_patches < n_patches);
        if need_alloc {
            let cap = n_patches.next_power_of_two().max(1024);
            self.scratch = Some(VitScratch::allocate(cap)?);
        }
        let sc = self.scratch.as_mut().expect("scratch initialized");

        // 1. Upload RGB u8 and patchify directly on GPU into block-major [N_patches, 1176] BF16.
        sc.rgb_u8.write(0, rgb_u8).map_err(error)?;
        let mut patches = view_at(&sc.patches, 0, n_patches * VIT_PATCH_DIM * 2);
        vit_ops::vit_patchify_bf16(
            stream,
            &sc.rgb_u8,
            &mut patches,
            h,
            w,
            RESCALE_FACTOR,
            CLIP_MEAN,
            CLIP_STD,
        )
        .map_err(error)?;

        // 2. Patch embed GEMM + bias -> h [N_patches, 1024] BF16.
        let mut hidden = view_at(&sc.h, 0, n_patches * VIT_HIDDEN * 2);
        gemm_bf16_chunked(
            stream,
            head,
            &self.patch_w,
            &patches,
            &mut hidden,
            n_patches,
            VIT_HIDDEN,
            VIT_PATCH_DIM,
        )?;
        vit_ops::vit_bias_add_bf16(stream, &mut hidden, &self.patch_b, n_patches, VIT_HIDDEN)
            .map_err(error)?;

        // 3. 2D axial RoPE cos/sin [N_patches, 64] FP32.
        let mut cos = view_at(&sc.rope_cos, 0, n_patches * VIT_HEAD_DIM * 4);
        let mut sin = view_at(&sc.rope_sin, 0, n_patches * VIT_HEAD_DIM * 4);
        vit_ops::vit_build_rope_2d(stream, &mut cos, &mut sin, gh, gw, VIT_ROPE_THETA)
            .map_err(error)?;

        // 4. 24 Transformer blocks.
        let mut x_norm = view_at(&sc.x_norm, 0, n_patches * VIT_HIDDEN * 2);
        let mut qkv = view_at(&sc.qkv, 0, n_patches * 3 * VIT_HIDDEN * 2);
        let mut q = view_at(&sc.mlp_g, 0, n_patches * VIT_ATTN_WIDTH * 2);
        let mut k = view_at(&sc.k, 0, n_patches * VIT_ATTN_WIDTH * 2);
        let mut v = view_at(&sc.mlp_u, 0, n_patches * VIT_ATTN_WIDTH * 2);
        let mut attn_o = view_at(&sc.mlp_act, 0, n_patches * VIT_ATTN_WIDTH * 2);
        let tokens = n_patches as i32;
        let lengths: Vec<u8> = [0, tokens, tokens].iter().flat_map(|n| n.to_le_bytes()).collect();
        sc.lengths.write(0, &lengths).map_err(error)?;
        let mut proj_o = view_at(&sc.proj_o, 0, n_patches * VIT_HIDDEN * 2);
        let mut mlp_g = view_at(&sc.mlp_g, 0, n_patches * VIT_INTER * 2);
        let mut mlp_u = view_at(&sc.mlp_u, 0, n_patches * VIT_INTER * 2);
        let mut mlp_act = view_at(&sc.mlp_act, 0, n_patches * VIT_INTER * 2);

        for blk in &self.blocks {
            // Attention sublayer
            vit_ops::vit_rmsnorm_bf16(
                stream,
                &hidden,
                &blk.norm1_w,
                &mut x_norm,
                n_patches,
                VIT_HIDDEN,
                VIT_RMS_EPS,
            )
            .map_err(error)?;
            gemm_bf16_chunked(
                stream,
                head,
                &blk.qkv_w,
                &x_norm,
                &mut qkv,
                n_patches,
                3 * VIT_HIDDEN,
                VIT_HIDDEN,
            )?;
            vit_ops::vit_qkv_norm_rope(
                stream,
                &qkv,
                &blk.qkv_b,
                &blk.q_norm_w,
                &blk.k_norm_w,
                &cos,
                &sin,
                &mut q,
                &mut k,
                &mut v,
                n_patches,
                VIT_RMS_EPS,
            )
            .map_err(error)?;
            // The scratch and the padded inputs outlive the caller's wait for this encode.
            unsafe {
                attention.attend_dense(
                    stream,
                    Dense {
                        query: &q,
                        key: &k,
                        value: &v,
                        out: &mut attn_o,
                        lengths: &sc.lengths,
                        tokens: n_patches,
                        heads: VIT_HEADS,
                        scale: VIT_ATTN_SCALE,
                    },
                )?;
            }
            gemm_bf16_chunked(
                stream,
                head,
                &blk.proj_w,
                &attn_o,
                &mut proj_o,
                n_patches,
                VIT_HIDDEN,
                VIT_ATTN_WIDTH,
            )?;
            vit_ops::vit_bias_add_bf16(stream, &mut proj_o, &blk.proj_b, n_patches, VIT_HIDDEN)
                .map_err(error)?;
            vit_ops::vit_residual_add_bf16(stream, &mut hidden, &proj_o, n_patches * VIT_HIDDEN)
                .map_err(error)?;

            // Clamped SwiGLU MLP sublayer
            vit_ops::vit_rmsnorm_bf16(
                stream,
                &hidden,
                &blk.norm2_w,
                &mut x_norm,
                n_patches,
                VIT_HIDDEN,
                VIT_RMS_EPS,
            )
            .map_err(error)?;
            gemm_bf16_chunked(
                stream,
                head,
                &blk.gate_w,
                &x_norm,
                &mut mlp_g,
                n_patches,
                VIT_INTER,
                VIT_HIDDEN,
            )?;
            gemm_bf16_chunked(
                stream,
                head,
                &blk.up_w,
                &x_norm,
                &mut mlp_u,
                n_patches,
                VIT_INTER,
                VIT_HIDDEN,
            )?;
            vit_ops::vit_clamped_swiglu_bf16(
                stream,
                &mlp_g,
                Some(&blk.gate_b),
                &mlp_u,
                Some(&blk.up_b),
                &mut mlp_act,
                n_patches,
                VIT_INTER,
                VIT_SWIGLU_LIMIT,
            )
            .map_err(error)?;
            gemm_bf16_chunked(
                stream,
                head,
                &blk.down_w,
                &mlp_act,
                &mut proj_o,
                n_patches,
                VIT_HIDDEN,
                VIT_INTER,
            )?;
            vit_ops::vit_bias_add_bf16(stream, &mut proj_o, &blk.down_b, n_patches, VIT_HIDDEN)
                .map_err(error)?;
            vit_ops::vit_residual_add_bf16(stream, &mut hidden, &proj_o, n_patches * VIT_HIDDEN)
                .map_err(error)?;
        }

        // 5. post_layernorm -> downsample Conv2d (pre-permuted GEMM) -> merger.
        vit_ops::vit_rmsnorm_bf16(
            stream,
            &hidden,
            &self.post_ln_w,
            &mut x_norm,
            n_patches,
            VIT_HIDDEN,
            VIT_RMS_EPS,
        )
        .map_err(error)?;
        let mut m_h = view_at(&sc.m_h, 0, n_merged * VIT_OUT_HIDDEN * 2);
        gemm_bf16_chunked(
            stream,
            head,
            &self.downsample_w,
            &x_norm,
            &mut m_h,
            n_merged,
            VIT_OUT_HIDDEN,
            VIT_OUT_HIDDEN,
        )?;
        vit_ops::vit_bias_add_bf16(stream, &mut m_h, &self.downsample_b, n_merged, VIT_OUT_HIDDEN)
            .map_err(error)?;

        let mut m_proj = view_at(&sc.m_proj, 0, n_merged * VIT_OUT_HIDDEN * 2);
        gemm_bf16_chunked(
            stream,
            head,
            &self.merger_proj_w,
            &m_h,
            &mut m_proj,
            n_merged,
            VIT_OUT_HIDDEN,
            VIT_OUT_HIDDEN,
        )?;
        vit_ops::vit_layernorm_gelu_bf16(
            stream,
            &m_proj,
            &self.merger_ln_w,
            &self.merger_ln_b,
            &mut m_h,
            n_merged,
            VIT_OUT_HIDDEN,
            VIT_RMS_EPS,
        )
        .map_err(error)?;

        let mut m_gate = view_at(&sc.m_gate, 0, n_merged * VIT_MERGER_INTER * 2);
        let mut m_up = view_at(&sc.m_up, 0, n_merged * VIT_MERGER_INTER * 2);
        gemm_bf16_chunked(
            stream,
            head,
            &self.merger_gate_w,
            &m_h,
            &mut m_gate,
            n_merged,
            VIT_MERGER_INTER,
            VIT_OUT_HIDDEN,
        )?;
        gemm_bf16_chunked(
            stream,
            head,
            &self.merger_up_w,
            &m_h,
            &mut m_up,
            n_merged,
            VIT_MERGER_INTER,
            VIT_OUT_HIDDEN,
        )?;
        let mut m_gate_out = view_at(&sc.m_gate, 0, n_merged * VIT_MERGER_INTER * 2);
        vit_ops::vit_clamped_swiglu_bf16(
            stream,
            &m_gate,
            None,
            &m_up,
            None,
            &mut m_gate_out,
            n_merged,
            VIT_MERGER_INTER,
            VIT_SWIGLU_LIMIT,
        )
        .map_err(error)?;

        let mut out = alloc(n_merged * VIT_OUT_HIDDEN * 2)?;
        gemm_bf16_chunked(
            stream,
            head,
            &self.merger_down_w,
            &m_gate_out,
            &mut out,
            n_merged,
            VIT_OUT_HIDDEN,
            VIT_MERGER_INTER,
        )?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_projection_reads_each_padded_head_where_the_attention_writes_it() {
        // Two rows of 16 heads x 64 BF16, every value its own index.
        let src: Vec<u8> = (0..2 * VIT_HIDDEN as u16).flat_map(u16::to_le_bytes).collect();
        let dst = pad_proj_bf16(&src);
        assert_eq!(dst.len(), 2 * VIT_ATTN_WIDTH * 2);
        let at = |i: usize| u16::from_le_bytes([dst[2 * i], dst[2 * i + 1]]) as usize;
        for row in 0..2 {
            for column in 0..VIT_ATTN_WIDTH {
                let (head, d) = (column / DENSE_HEAD_DIM, column % DENSE_HEAD_DIM);
                let want = if d < VIT_HEAD_DIM { row * VIT_HIDDEN + head * VIT_HEAD_DIM + d } else { 0 };
                assert_eq!(at(row * VIT_ATTN_WIDTH + column), want, "row {row} column {column}");
            }
        }
    }

    #[test]
    fn the_attention_half_of_a_block_fits_the_mlp_buffers_it_borrows() {
        assert_eq!(VIT_HEADS * VIT_HEAD_DIM, VIT_HIDDEN);
        assert!(VIT_ATTN_WIDTH <= VIT_INTER && VIT_HEAD_DIM <= DENSE_HEAD_DIM);
        assert_eq!(VIT_ATTN_SCALE, (VIT_HEAD_DIM as f64).powf(-0.5));
    }
}
