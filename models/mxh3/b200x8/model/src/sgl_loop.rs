//! R1 S3a: the 50-step denoise loop of the standard request (moved from bin/s3_loop_gate.rs so the
//! S3b-3 end-to-end binary can run the same loop; code unchanged apart from visibility).
//!
//! R1 S3a loop gate: the whole 50-step denoise loop of the standard request, run the way SGLang 0.5.23
//! runs it (Ulysses 8, one process per rank), checked against SGLang's latents after every step and at
//! the end, bit for bit.
//!
//! Per step, on each rank (SGLang denoise_loop.py and
//! minimax_h3.py forward):
//!   X1  index_copy_ the latent rows into the packed fp32 buffers (all image/audio rows on step 0,
//!       the target rows afterwards; identical for t2va where every row is a target)
//!   P   embed: zero the dead tail rows, copy the refined text rows, index_select own image/audio rows
//!       -> fp32 patch projection (cuBLASLt, bias epilogue) -> bf16 -> index_copy_ into the hidden rows
//!   T   time embedding: t * freqs -> cos | sin -> proj_in (fp32 GEMM) -> SiLU -> proj_out -> SiLU -> bf16
//!   B   the 50 DiT blocks (sgl_r1::device::Blocks; gated in S1 per kernel and in S2 per block)
//!   F   final layer: AdaLN GEMM (bf16) -> RMSNorm (ATen) -> indexed scale/shift (SGLang Triton) -> fp32
//!       -> video_out / audio_out (fp32 GEMMs) -> cat -> NCCL all-gather -> index_select live rows
//!   E   Euler (eta 0) on the video and audio target rows, five fp32 ops each
//! The ATen ops are the S3a kernels (ig-kernels/cuda/h3-aten-kernels.cu).
//!
//! Per-request inputs that SGLang prepares once before the loop are taken from the S0 refpack:
//! the refined prompt rows, the RoPE table, the packed layout. The timestep plan (unique timesteps,
//! inverse / combined indices) and the sigma scalars are recomputed here from the sigma schedule with
//! SGLang's float semantics, and step 0's are checked against the refpack.
//!
//! English-only code.

use crate::sgl_r1::*;

pub const VW: usize = 96; // video latent row width
pub const AW: usize = 32; // audio latent row width
pub const OUT_W: usize = VW + AW; // final logits row (video | audio)
pub const T_DIM: usize = 256; // frequency_embedding_size
pub const FINAL_OUT: usize = 2 * H; // final AdaLN: shift | scale
pub const ADALN_MODALITY_NUM: i64 = 3; // MINIMAX_H3_ADALN_MODALITY_NUM
/// Most unique timesteps in one step: video, audio and (fl2va) the key-frame cond rows.
pub const MAX_M: usize = MAX_M_REF2VA;

/// The timestep plan of one step, as `_expand_step_timesteps` builds it.
#[derive(Debug, Clone, PartialEq)]
pub struct StepPlan {
    pub unique: Vec<f32>,   // sorted unique timesteps (M of them, M <= 3)
    pub pattern: Vec<i64>,  // slot -> unique index: [video slot, audio slot] (+ [imgvid cond slot] for fl2va)
    pub sigma_t: [f32; 2],  // 1 - t (video, audio), fp32
    pub ratio: [f32; 2],    // sigma[s+1] / sigma[s], fp32
    pub omr: [f32; 2],      // 1 - ratio, fp32
    pub update: [bool; 2],  // sigma_curr != 0
}

/// torch.unique(tensor(candidates, float32), sorted=True, return_inverse=True) over the step's candidates
/// [t_video (text / pad / video rows), t_cond (imgvid cond rows, fl2va), t_audio (audio target rows)];
/// returns (unique, [video slot, audio slot, (cond slot)]). Exact fp32 collision semantics.
pub fn unique_and_pattern(tv: f32, ta: f32, cond: Option<f32>) -> (Vec<f32>, Vec<i64>) {
    let mut unique = vec![tv, ta];
    unique.extend(cond);
    unique.sort_by(|a, b| a.partial_cmp(b).unwrap());
    unique.dedup();
    let slot = |t: f32| unique.iter().position(|&u| u == t).unwrap() as i64;
    let mut pattern = vec![slot(tv), slot(ta)];
    pattern.extend(cond.map(slot));
    (unique, pattern)
}

/// Recompute every step's plan from the Python-float sigma schedules (t2va: no condition rows).
pub fn plan_steps(sv: &[f64], sa: &[f64]) -> Vec<StepPlan> {
    plan_steps_cond(sv, sa, None)
}

/// Every step's plan; `imgvid_cond` is the fl2va request's imgvid_cond_noise_aug (Python float, the profile
/// default 0.999 when not given). Each step's cond-row timestep is `max(t_video, noise_aug)` in Python floats
/// (`prepare_timestep_plan`), then fp32 like the other candidates.
pub fn plan_steps_cond(sv: &[f64], sa: &[f64], imgvid_cond: Option<f64>) -> Vec<StepPlan> {
    let steps = sv.len() - 1;
    let sv32: Vec<f32> = sv.iter().map(|&v| v as f32).collect();
    let sa32: Vec<f32> = sa.iter().map(|&v| v as f32).collect();
    (0..steps)
        .map(|s| {
            // video_timesteps = [1.0 - sigma ...] in Python floats, then torch.tensor(..., float32).
            let tv = (1.0f64 - sv[s]) as f32;
            let ta = (1.0f64 - sa[s]) as f32;
            // Python max(t_video, aug): the first argument when they are equal (same value either way)
            let cond = imgvid_cond.map(|aug| {
                let t = 1.0f64 - sv[s];
                (if aug > t { aug } else { t }) as f32
            });
            let (unique, pattern) = unique_and_pattern(tv, ta, cond);
            let ratio = [sv32[s + 1] / sv32[s], sa32[s + 1] / sa32[s]];
            StepPlan {
                sigma_t: [1.0f32 - tv, 1.0f32 - ta],
                omr: [1.0f32 - ratio[0], 1.0f32 - ratio[1]],
                ratio,
                update: [sv[s] != 0.0, sa[s] != 0.0],
                unique,
                pattern,
            }
        })
        .collect()
}

/// inverse_indices for the whole packed sequence: the video slot everywhere, the audio slot on the
/// audio target rows (index_fill_).
pub fn inverse_indices(seq: usize, audio_pos: &[i64], pattern: &[i64]) -> Vec<i64> {
    inverse_indices_cond(seq, audio_pos, &[], pattern)
}

/// fl2va: additionally the cond slot (pattern[2]) on the imgvid cond rows (img_pos[..cond_rows]).
pub fn inverse_indices_cond(seq: usize, audio_pos: &[i64], cond_pos: &[i64], pattern: &[i64]) -> Vec<i64> {
    let mut inv = vec![pattern[0]; seq];
    if !cond_pos.is_empty() {
        for &p in cond_pos {
            inv[p as usize] = pattern[2];
        }
    }
    for &p in audio_pos {
        inv[p as usize] = pattern[1];
    }
    inv
}

/// Most unique timesteps in one ref2va step: video, imgvid cond, audio target and audio reference rows.
pub const MAX_M_REF2VA: usize = 4;

/// ref2va's step plans (`prepare_timestep_plan` with all four candidate groups). `imgvid_cond` is Some when the
/// layout has imgvid cond rows (key frames / reference images and videos), `audio_ref` when it has audio
/// reference rows; each is the request's noise aug (Python float; profile defaults 0.999 / 1.0). Candidates in
/// SGLang's order [t_video, max(t_video, imgvid), t_audio, max(t_audio, audio_ref)], absent groups skipped;
/// `pattern` is [video slot, audio slot, imgvid slot or -1, audio ref slot or -1].
pub fn plan_steps_ref2va(sv: &[f64], sa: &[f64], imgvid_cond: Option<f64>, audio_ref: Option<f64>) -> Vec<StepPlan> {
    let steps = sv.len() - 1;
    let sv32: Vec<f32> = sv.iter().map(|&v| v as f32).collect();
    let sa32: Vec<f32> = sa.iter().map(|&v| v as f32).collect();
    // Python max(t, aug): t unless aug > t
    let pymax = |t: f64, aug: f64| if aug > t { aug } else { t };
    (0..steps)
        .map(|s| {
            let (tv64, ta64) = (1.0f64 - sv[s], 1.0f64 - sa[s]);
            let (tv, ta) = (tv64 as f32, ta64 as f32);
            let cond = imgvid_cond.map(|aug| pymax(tv64, aug) as f32);
            let aref = audio_ref.map(|aug| pymax(ta64, aug) as f32);
            let mut unique: Vec<f32> = [Some(tv), cond, Some(ta), aref].into_iter().flatten().collect();
            unique.sort_by(|a, b| a.partial_cmp(b).unwrap());
            unique.dedup();
            let slot = |t: f32| unique.iter().position(|&u| u == t).unwrap() as i64;
            let pattern = vec![slot(tv), slot(ta), cond.map_or(-1, slot), aref.map_or(-1, slot)];
            let ratio = [sv32[s + 1] / sv32[s], sa32[s + 1] / sa32[s]];
            StepPlan {
                sigma_t: [1.0f32 - tv, 1.0f32 - ta],
                omr: [1.0f32 - ratio[0], 1.0f32 - ratio[1]],
                ratio,
                update: [sv[s] != 0.0, sa[s] != 0.0],
                unique,
                pattern,
            }
        })
        .collect()
}

/// ref2va inverse_indices: the video slot everywhere, then index_fill_ of the imgvid cond rows
/// (img_pos[..cond_rows]), the audio target rows (audio_pos[audio_cond_rows..]) and the audio reference rows
/// (audio_pos[..audio_cond_rows]); the three sets are disjoint.
pub fn inverse_indices_ref2va(seq: usize, img_pos: &[i64], cond_rows: usize, audio_pos: &[i64], audio_cond_rows: usize,
                              pattern: &[i64]) -> Vec<i64> {
    let mut inv = vec![pattern[0]; seq];
    for &p in &img_pos[..cond_rows] {
        inv[p as usize] = pattern[2];
    }
    for &p in &audio_pos[audio_cond_rows..] {
        inv[p as usize] = pattern[1];
    }
    for &p in &audio_pos[..audio_cond_rows] {
        inv[p as usize] = pattern[3];
    }
    inv
}

pub fn i64s(bytes: &[u8]) -> Vec<i64> {
    bytes.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()
}

pub fn i64_bytes(v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Host-only check of the step-0 timestep plan against the SGLang kwargs (runs before any device
/// work, so a CPU rehearsal exercises it): unique timesteps, inverse indices, combined indices.
pub fn preflight(rank: usize, world: usize, li: &Index, lm: &Meta) -> Result<(), String> {
    let get = |name: &str| read_entry(li, name);
    let cu: Vec<i64> = get("lay.cu")?.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64).collect();
    let seq = cu[2] as usize;
    let rows = seq / world;
    let plan = plan_steps(&floats(lm, "sigmas_video")?, &floats(lm, "sigmas_audio")?);
    let audio_pos = i64s(&get("lay.audio_pos")?);
    let tags = i64s(&get("lay.tags")?);
    let p0 = &plan[0];
    let unique: Vec<f32> = get("s0.unique")?.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let inv = inverse_indices(seq, &audio_pos, &p0.pattern);
    let want_inv = i64s(&get("s0.inverse")?);
    let local = &inv[rank * rows..(rank + 1) * rows];
    let combined: Vec<i64> = tags.iter().zip(local).map(|(t, i)| t + ADALN_MODALITY_NUM * i).collect();
    let want_combined = i64s(&get("s0.combined")?);
    let ok_u = unique.iter().map(|v| v.to_bits()).eq(p0.unique.iter().map(|v| v.to_bits()));
    let ok_i = inv == want_inv;
    let ok_c = combined == want_combined;
    let m: Vec<usize> = plan.iter().map(|p| p.unique.len()).collect();
    println!("PREFLIGHT rank={rank} steps={} m0={} m_last={} unique={} inverse={} combined={}", plan.len(), m[0],
             m[m.len() - 1], ok_u, ok_i, ok_c);
    if ok_u && ok_i && ok_c { Ok(()) } else { Err("step-0 plan differs from the SGLang kwargs".into()) }
}

/// Which rows (of `width` f32) differ: "rows=<count> first=[r0,r1,...]" (up to 8 row indices).
pub fn diff_rows(got: &[u8], want: &[u8], width: usize) -> String {
    let rows: Vec<usize> = got.chunks_exact(width * 4).zip(want.chunks_exact(width * 4)).enumerate()
        .filter(|(_, (a, b))| a != b).map(|(i, _)| i).collect();
    let first: Vec<String> = rows.iter().take(8).map(|r| r.to_string()).collect();
    format!("rows={} first=[{}]", rows.len(), first.join(","))
}

pub fn floats(meta: &Meta, key: &str) -> Result<Vec<f64>, String> {
    meta.get(key).ok_or(format!("loop meta has no {key}"))?.iter()
        .map(|s| s.parse::<f64>().map_err(|e| format!("{key}: {e}"))).collect()
}

/// R3-1 varlen: the largest request a loop's buffers hold (packed sequence and prompt tokens). A loop opened
/// without one holds exactly its opening request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capacity {
    pub seq: usize,
    pub text: usize,
    /// R3 G1: the most image / audio rows a request may have (resolution and duration per request)
    pub nv: usize,
    pub na: usize,
}

/// Whether a request (seq, used, nv, na, text_len) fits a loop opened with `cap`. R3-1 varlen: the prompt
/// length moves seq / used / the rank row split; R3 G1: so do the resolution and duration (nv / na), which
/// the loop takes per request as SGLang does, up to the capacity.
pub fn check_request(cap: Capacity, world: usize, req: (usize, usize, usize, usize, usize)) -> Result<(), String> {
    let (seq, used, nv, na, text_len) = req;
    if nv == 0 || na == 0 || nv > cap.nv || na > cap.na {
        return Err(format!("request image / audio rows ({nv}, {na}); the loop holds 1..={} / 1..={}", cap.nv,
                           cap.na));
    }
    if text_len == 0 || text_len > cap.text {
        return Err(format!("request of {text_len} prompt tokens; the loop holds 1..={}", cap.text));
    }
    if used != text_len + nv + na {
        return Err(format!("request used length {used} != {text_len} + {nv} + {na}"));
    }
    check_geometry(world, seq, used, cap.seq)
}

#[cfg(all(feature = "sgl-gate", feature = "nccl-a2a"))]
pub mod device {
    use super::*;
    use crate::sgl_r1::device::{off, ptr, upload, Blocks, StepInputs};
    use mxh3_kernels::a2a::Exchange;
    use mxh3_kernels::ops::{DeviceBuf, Ops};
    use mxh3_kernels::sgl::{aten, Mx, Sgl};
    use crate::sgl_mx::device::{self as mxd, MxA, MxW};
    use std::collections::BTreeMap;
    use std::time::Instant;

    /// R3 G4: the denoising progress of the request being run: one event per enqueued step, in stream
    /// order, so the completed steps are the leading events that have completed. Queried by the HTTP
    /// threads (after `rt::set_device`); the loop never waits on them.
    #[derive(Default)]
    pub struct StepEvents {
        inner: std::sync::Mutex<(usize, Vec<mxh3_kernels::sgl::rt::Event>)>,
    }

    impl StepEvents {
        fn start(&self, total: usize) {
            let mut g = self.inner.lock().unwrap();
            g.0 = total;
            g.1.clear();
        }

        /// Forget the previous request's events (the caller is about to start the next one).
        pub fn clear(&self) {
            self.start(0);
        }

        fn push(&self, e: mxh3_kernels::sgl::rt::Event) {
            self.inner.lock().unwrap().1.push(e);
        }

        /// Waits (host polling, no stream sync) until step `idx` of the current request has completed.
        fn wait(&self, idx: usize) -> Result<(), String> {
            loop {
                let done = {
                    let g = self.inner.lock().unwrap();
                    match g.1.get(idx) {
                        Some(e) => e.done()?,
                        None => return Err(format!("no event for step {idx}")),
                    }
                };
                if done {
                    return Ok(());
                }
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
        }

        /// (completed steps, total steps) of the current request.
        pub fn done(&self) -> Result<(usize, usize), String> {
            let g = self.inner.lock().unwrap();
            let mut n = 0;
            for e in &g.1 {
                if !e.done()? {
                    break;
                }
                n += 1;
            }
            Ok((n, g.0))
        }
    }

    struct Weights {
        final_adaln_w: DeviceBuf, final_adaln_b: DeviceBuf, final_norm: DeviceBuf,
        video_out_w: DeviceBuf, video_out_b: DeviceBuf, audio_out_w: DeviceBuf, audio_out_b: DeviceBuf,
        video_patch_w: DeviceBuf, video_patch_b: DeviceBuf, audio_patch_w: DeviceBuf, audio_patch_b: DeviceBuf,
        t_in_w: DeviceBuf, t_in_b: DeviceBuf, t_out_w: DeviceBuf, t_out_b: DeviceBuf,
    }

    impl Weights {
        fn load(ops: &Ops, ck: &Checkpoint) -> Result<Weights, String> {
            let buf = std::cell::RefCell::new(Vec::new()); // reused host staging (see Checkpoint::tensor_into)
            let up = |name: &str, dtype: &str, numel: usize| -> Result<DeviceBuf, String> {
                let mut b = buf.borrow_mut();
                ck.tensor_into(name, dtype, numel, &mut b)?;
                upload(ops, &b)
            };
            Ok(Weights {
                final_adaln_w: up("final_layer.adaln_proj.linear.weight", "BF16", FINAL_OUT * ADALN_IN)?,
                final_adaln_b: up("final_layer.adaln_proj.linear.bias", "BF16", FINAL_OUT)?,
                final_norm: up("final_layer.norm.weight", "BF16", H)?,
                video_out_w: up("final_layer.video_out.weight", "F32", VW * H)?,
                video_out_b: up("final_layer.video_out.bias", "F32", VW)?,
                audio_out_w: up("final_layer.audio_out.weight", "F32", AW * H)?,
                audio_out_b: up("final_layer.audio_out.bias", "F32", AW)?,
                video_patch_w: up("video_patch_proj.weight", "F32", H * VW)?,
                video_patch_b: up("video_patch_proj.bias", "F32", H)?,
                audio_patch_w: up("audio_patch_proj.weight", "F32", H * AW)?,
                audio_patch_b: up("audio_patch_proj.bias", "F32", H)?,
                t_in_w: up("time_embedder.proj_in.weight", "F32", H * T_DIM)?,
                t_in_b: up("time_embedder.proj_in.bias", "F32", H)?,
                t_out_w: up("time_embedder.proj_out.weight", "F32", ADALN_IN * H)?,
                t_out_b: up("time_embedder.proj_out.bias", "F32", ADALN_IN)?,
            })
        }
    }

    /// G8b: one DiT's weights apart from a loop (block weights, final / patch / time tensors): a combined server's
    /// second DiT, exchanged with the loop's own by [`Loop::swap_dit`]. The refiner is the caller's.
    pub struct DitWeights {
        blocks: Vec<Vec<DeviceBuf>>,
        w: Weights,
    }

    /// Device index set of one timestep pattern.
    struct Pattern {
        combined: DeviceBuf,      // block_combined_indices [rows]
        block_inverse: DeviceBuf, // inverse_indices[row_start:row_stop] [rows]
        combined_host: Vec<i64>,
    }

    /// The per-request part of the loop's inputs (host plan + device layout), built from named entries.
    struct ReqInputs {
        text_len: usize,
        seq: usize,
        rows: usize,
        used: usize,
        nv: usize,
        na: usize,
        /// fl2va: the key-frame cond rows at the front of the image rows (0 for t2va); the target rows are
        /// `nv - cond` (`img_out_pos`)
        cond: usize,
        /// ref2va (G8a-3): the reference audio rows at the front of the audio rows (0 otherwise); the target
        /// rows are `na - acond` (`audio_out_pos`)
        acond: usize,
        ni: usize,
        nal: usize,
        live: usize,
        text_rows: (usize, usize),
        plan: Vec<StepPlan>,
        patterns: BTreeMap<Vec<i64>, Pattern>,
        tsched: DeviceBuf,
        img_pos: DeviceBuf, audio_pos: DeviceBuf, img_out_pos: DeviceBuf, audio_out_pos: DeviceBuf,
        img_global: DeviceBuf, img_row: DeviceBuf, audio_global: DeviceBuf, audio_row: DeviceBuf,
        positions: DeviceBuf,
        video_init: Vec<u8>,
        audio_init: Vec<u8>,
    }

    impl ReqInputs {
        fn build(ops: &Ops, rank: usize, world: usize, get: &dyn Fn(&str) -> Result<Vec<u8>, String>, sv: &[f64],
                 sa: &[f64]) -> Result<ReqInputs, String> {
            // cu_seqlens_q is int32 in the kwargs
            let cu: Vec<i64> =
                get("lay.cu")?.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64).collect();
            let (used, seq) = (cu[1] as usize, cu[2] as usize);
            let rows = seq / world;
            let img_pos_h = i64s(&get("lay.img_pos")?);
            let audio_pos_h = i64s(&get("lay.audio_pos")?);
            let text_len = get("lay.text_pos")?.len() / 8;
            let (nv, na) = (img_pos_h.len(), audio_pos_h.len());
            let ni = get("lay.img_global")?.len() / 8;
            let nal = get("lay.audio_global")?.len() / 8;
            let row_start = rank * rows;
            let used_len = text_len + nv + na;
            let live = used_len.saturating_sub(row_start).min(rows);
            let text_rows = (row_start.min(text_len), (row_start + rows).min(text_len));
            // fl2va: img_pos = [cond | target], img_out_pos = img_pos[update_mask] = the target part
            let img_out_h = i64s(&get("lay.img_out_pos")?);
            if img_out_h.is_empty() || img_out_h.len() > nv || img_out_h[..] != img_pos_h[nv - img_out_h.len()..] {
                return Err(format!("img_out_pos ({} rows) is not the tail of img_pos ({nv} rows)", img_out_h.len()));
            }
            let cond = nv - img_out_h.len();
            let f64_entry = |name: &str| -> Result<f64, String> {
                let b = get(name)?;
                Ok(f64::from_le_bytes(b.as_slice().try_into().map_err(|_| format!("{name} is not one f64"))?))
            };
            let imgvid_cond = if cond == 0 { None } else { Some(f64_entry("prep.imgvid_cond")?) };
            // ref2va (G8a-3) carries `lay.audio_out_pos` = audio_pos[audio_update_mask], the tail after the
            // reference audio rows; t2va / fl2va requests do not (every audio row a target)
            let ref2va = get("prep.task").map(|t| t == b"ref2va").unwrap_or(false);
            let (acond, audio_out_name) = if ref2va {
                let ao = i64s(&get("lay.audio_out_pos")?);
                if ao.is_empty() || ao.len() > na || ao[..] != audio_pos_h[na - ao.len()..] {
                    return Err(format!("audio_out_pos ({} rows) is not the tail of audio_pos ({na} rows)", ao.len()));
                }
                (na - ao.len(), "lay.audio_out_pos")
            } else {
                (0, "lay.audio_pos")
            };
            let plan = if ref2va {
                let audio_ref = if acond == 0 { None } else { Some(f64_entry("prep.audio_ref_cond")?) };
                plan_steps_ref2va(sv, sa, imgvid_cond, audio_ref)
            } else {
                plan_steps_cond(sv, sa, imgvid_cond)
            };
            let tags = i64s(&get("lay.tags")?);
            let mut patterns = BTreeMap::new();
            for p in &plan {
                if patterns.contains_key(&p.pattern) {
                    continue;
                }
                let inv = if ref2va {
                    inverse_indices_ref2va(seq, &img_pos_h, cond, &audio_pos_h, acond, &p.pattern)
                } else {
                    inverse_indices_cond(seq, &audio_pos_h, &img_pos_h[..cond], &p.pattern)
                };
                let block_inverse = inv[row_start..row_start + rows].to_vec();
                let combined: Vec<i64> = tags.iter().zip(&block_inverse).map(|(t, i)| t + ADALN_MODALITY_NUM * i).collect();
                patterns.insert(p.pattern.clone(), Pattern {
                    combined: upload(ops, &i64_bytes(&combined))?,
                    block_inverse: upload(ops, &i64_bytes(&block_inverse))?,
                    combined_host: combined,
                });
            }
            // timestep schedule: [steps, MAX_M] fp32 (unused slots 0.0; fl2va's cond timestep makes M up to 3,
            // ref2va's audio reference timestep up to 4)
            let mut sched = Vec::with_capacity(plan.len() * MAX_M);
            for p in &plan {
                if p.unique.is_empty() || p.unique.len() > MAX_M {
                    return Err(format!("{} unique timesteps in a step (1..={MAX_M})", p.unique.len()));
                }
                sched.extend((0..MAX_M).map(|i| *p.unique.get(i).unwrap_or(&0.0)));
            }
            let up = |name: &str| -> Result<DeviceBuf, String> { upload(ops, &get(name)?) };
            Ok(ReqInputs {
                text_len, seq, rows, used, nv, na, cond, acond, ni, nal, live, text_rows,
                tsched: upload(ops, &f32_bytes(&sched))?,
                plan, patterns,
                img_pos: up("lay.img_pos")?, audio_pos: up("lay.audio_pos")?, img_out_pos: up("lay.img_out_pos")?,
                audio_out_pos: up(audio_out_name)?,
                img_global: up("lay.img_global")?, img_row: up("lay.img_row")?,
                audio_global: up("lay.audio_global")?, audio_row: up("lay.audio_row")?,
                positions: up("lay.positions")?,
                video_init: get("lat.initial.video")?,
                audio_init: get("lat.initial.audio")?,
            })
        }
    }

    pub struct Loop {
        ops: Ops,
        sgl: Sgl,
        ex: Exchange,
        blocks: Blocks,
        w: Weights,
        /// R2 FP8 step 1 (IG_MXH3_MXFP8): the final layer's quantized AdaLN linear and its input scratch.
        fmx: Option<(Mx, MxW, MxA)>,
        rank: usize,
        world: usize,
        rows: usize,
        seq: usize,
        used: usize,
        nv: usize,
        na: usize,
        cond: usize, // fl2va key-frame cond rows at the front of `video_rows` (0 for t2va)
        acond: usize, // ref2va reference audio rows at the front of `audio_rows` (0 otherwise)
        ni: usize, // own image rows
        nal: usize, // own audio rows
        live: usize, // own live rows (the rest is zeroed)
        text_rows: (usize, usize),
        /// R3-1 varlen: what the buffers hold; `ni_cap` bounds the own image / audio rows (patch scratch).
        cap: Capacity,
        ni_cap: usize,
        plan: Vec<StepPlan>,
        patterns: BTreeMap<Vec<i64>, Pattern>,
        /// R3 G4: one event per step of the current `run`, for progress (queried, never waited on).
        steps: std::sync::Arc<StepEvents>,
        // layout
        img_pos: DeviceBuf, audio_pos: DeviceBuf, img_out_pos: DeviceBuf, audio_out_pos: DeviceBuf,
        img_global: DeviceBuf, img_row: DeviceBuf, audio_global: DeviceBuf, audio_row: DeviceBuf,
        prompt: DeviceBuf, cos_sin: DeviceBuf, positions: DeviceBuf,
        // state
        x_buf: DeviceBuf, ax_buf: DeviceBuf, video_rows: DeviceBuf, audio_rows: DeviceBuf,
        video_init: Vec<u8>, audio_init: Vec<u8>,
        // scratch
        hidden: DeviceBuf, patch_v: DeviceBuf, patch_a: DeviceBuf, embed_f32: DeviceBuf, embed_bf16: DeviceBuf,
        tsched: DeviceBuf, freqs: DeviceBuf, tfreq: DeviceBuf, tin: DeviceBuf, tsilu: DeviceBuf, temb: DeviceBuf,
        adaln_in: DeviceBuf, ftab: DeviceBuf, hn: DeviceBuf, hf: DeviceBuf, vout: DeviceBuf, aout: DeviceBuf,
        cat: DeviceBuf, gathered: DeviceBuf, v_video: DeviceBuf, v_audio: DeviceBuf,
    }

    impl Loop {
        pub fn open(rank: usize, world: usize, device: usize, li: &Index, lm: &Meta, ck: &Checkpoint, nblocks: usize)
            -> Result<Loop, String> {
            if lm.get("update_mask_all").map(|v| v[0].as_str()) != Some("1") {
                return Err("the gate covers t2va only (every image row a target)".into());
            }
            let get = |name: &str| read_entry(li, name);
            Loop::open_with(rank, world, device, &get, &floats(lm, "sigmas_video")?, &floats(lm, "sigmas_audio")?, ck,
                            nblocks)
        }

        /// R1 S4b: open from any source of per-request entries (the S3a loop index, or the request
        /// preparation of `sgl_prep` plus the refined prompt / RoPE table buffers). `get` must also
        /// return `lay.prompt` [text_len, H] bf16 and `lay.cos_sin` [rows, 96] bf16 (the request path
        /// passes zeros and overwrites them through `prompt_buf` / `cos_sin_buf` before each run).
        /// t2va only (every image row a target).
        #[allow(clippy::too_many_arguments)]
        pub fn open_with(rank: usize, world: usize, device: usize, get: &dyn Fn(&str) -> Result<Vec<u8>, String>,
                         sv: &[f64], sa: &[f64], ck: &Checkpoint, nblocks: usize) -> Result<Loop, String> {
            Loop::open_with_capacity(rank, world, device, get, sv, sa, ck, nblocks, None)
        }

        /// R3-1 varlen: `open_with` with every request-sized buffer allocated for `cap` (None: exactly the
        /// opening request, as before). `lay.prompt` / `lay.cos_sin` fill the front of their buffers.
        #[allow(clippy::too_many_arguments)]
        pub fn open_with_capacity(rank: usize, world: usize, device: usize,
                                  get: &dyn Fn(&str) -> Result<Vec<u8>, String>, sv: &[f64], sa: &[f64],
                                  ck: &Checkpoint, nblocks: usize, cap: Option<Capacity>) -> Result<Loop, String> {
            let ops = Ops::open(device as i32)?;
            let sgl = Sgl::open(device as i32)?;
            // G8b: the request's inputs never go to an upload sink (a slab holds a DiT's weights only)
            let r = crate::sgl_r1::device::without_sink(|| ReqInputs::build(&ops, rank, world, get, sv, sa))?;
            let (seq, rows, used) = (r.seq, r.rows, r.used);
            let (nv, na, ni, nal) = (r.nv, r.na, r.ni, r.nal);
            let given = cap.is_some();
            let cap = cap.unwrap_or(Capacity { seq, text: r.text_len, nv, na });
            check_request(cap, world, (seq, used, nv, na, r.text_len))?;
            let rows_cap = cap.seq / world;
            // own image / audio rows never exceed the rank's rows
            let ni_max = if given { rows_cap } else { ni.max(nal).max(1) };
            // a request entry of `n` rows into a buffer of `n_cap` rows (exact size without a capacity)
            let up_cap = |name: &str, n: usize, n_cap: usize| -> Result<DeviceBuf, String> {
                let bytes = get(name)?;
                if n == 0 || bytes.len() % n != 0 {
                    return Err(format!("{name}: {} bytes is not {n} rows", bytes.len()));
                }
                let buf = ops.alloc((bytes.len() / n * n_cap).max(1))?;
                ops.upload(&buf.view(0, bytes.len())?, &bytes)?;
                Ok(buf)
            };
            let t0 = Instant::now();
            let mut blocks = Blocks::load_mx_cap(&ops, ck, nblocks, world, seq, used, cap.seq, MAX_M,
                                                 mxd::open_if_enabled(device as i32)?)?;
            // R2 FP8 step 2: IG_MXH3_FP8_ATTN=1 puts the blocks' main attention segment on cuDNN FP8 SDPA.
            blocks.enable_fa8_if_enabled(&ops, device as i32)?;
            blocks.open_fallback(device as i32)?;
            // R4: IG_MXH3_A2A_GROUPS (unset: one all-to-all each way, as SGLang)
            let groups = blocks.set_a2a_from_env()?;
            if rank == 0 {
                println!("A2A_GROUPS rank=0 {}", groups.map(|g| g.iter().map(|n| n.to_string()).collect::<Vec<_>>()
                    .join(",")).unwrap_or_else(|| "off".into()));
            }
            let w = Weights::load(&ops, ck)?;
            let fmx = match mxd::open_if_enabled(device as i32)? {
                Some(mx) => {
                    let host = ck.tensor("final_layer.adaln_proj.linear.weight", "BF16", FINAL_OUT * ADALN_IN)?;
                    let fw = MxW::from_host(&ops, &mx, &host, FINAL_OUT, ADALN_IN)?;
                    let fa = MxA::new(&ops, MAX_M, ADALN_IN)?;
                    Some((mx, fw, fa))
                }
                None => None,
            };
            let (prompt, cos_sin) = (up_cap("lay.prompt", r.text_len, cap.text)?, up_cap("lay.cos_sin", rows, rows_cap)?);
            let (x_buf, ax_buf) = (ops.alloc(cap.seq * VW * 4)?, ops.alloc(cap.seq * AW * 4)?);
            // R3 G1: sized for the capacity; the request's rows fill the front
            let (video_rows, audio_rows) = (ops.alloc(cap.nv * VW * 4)?, ops.alloc(cap.na * AW * 4)?);
            ops.upload(&video_rows.view(0, r.video_init.len())?, &r.video_init)?;
            ops.upload(&audio_rows.view(0, r.audio_init.len())?, &r.audio_init)?;
            let hidden = ops.alloc(rows_cap * H * 2)?;
            let (patch_v, patch_a) = (ops.alloc(ni_max * VW * 4)?, ops.alloc(ni_max * AW * 4)?);
            let (embed_f32, embed_bf16) = (ops.alloc(ni_max * H * 4)?, ops.alloc(ni_max * H * 2)?);
            let freqs = ops.alloc(T_DIM / 2 * 4)?;
            let (tfreq, tin, tsilu) =
                (ops.alloc(MAX_M * T_DIM * 4)?, ops.alloc(MAX_M * H * 4)?, ops.alloc(MAX_M * H * 4)?);
            let (temb, adaln_in) = (ops.alloc(MAX_M * ADALN_IN * 4)?, ops.alloc(MAX_M * ADALN_IN * 2)?);
            let (ftab, hn, hf) =
                (ops.alloc(MAX_M * FINAL_OUT * 2)?, ops.alloc(rows_cap * H * 2)?, ops.alloc(rows_cap * H * 4)?);
            let (vout, aout, cat) =
                (ops.alloc(rows_cap * VW * 4)?, ops.alloc(rows_cap * AW * 4)?, ops.alloc(rows_cap * OUT_W * 4)?);
            let gathered = ops.alloc(cap.seq * OUT_W * 4)?;
            let (v_video, v_audio) = (ops.alloc(cap.nv * VW * 4)?, ops.alloc(cap.na * AW * 4)?);
            // MiniMaxH3TimeEmbedder._frequency_cache: built once on the device.
            let neg_log_base = (-(10000.0f64).ln()) as f32;
            let inv_half = (1.0f64 / (T_DIM / 2) as f64) as f32;
            aten::time_freqs(ops.stream_ptr(), ptr(&freqs), (T_DIM / 2) as i32, neg_log_base, inv_half)?;
            ops.sync()?;
            println!("LOADED rank={rank} blocks={nblocks} load_s={:.1} rows={rows} seq={seq} used={used} nv={nv} na={na} \
                      own_img={ni} own_audio={nal} live={} text={:?} patterns={} cap_seq={} cap_text={}",
                     t0.elapsed().as_secs_f64(), r.live, r.text_rows, r.patterns.len(), cap.seq, cap.text);
            // The communicator last: every rank has its weights resident before the first collective.
            let ex = Exchange::open(rank, world, device)?;
            let (cond, acond) = (r.cond, r.acond);
            let ReqInputs {
                live, text_rows, plan, patterns, tsched, img_pos, audio_pos, img_out_pos, audio_out_pos, img_global,
                img_row, audio_global, audio_row, positions, video_init, audio_init, ..
            } = r;
            Ok(Loop {
                ops, sgl, ex, blocks, w, fmx, rank, world, rows, seq, used, nv, na, cond, acond, ni, nal, live,
                text_rows, cap, ni_cap: ni_max, plan, patterns,
                img_pos, audio_pos, img_out_pos, audio_out_pos, img_global, img_row, audio_global, audio_row,
                prompt, cos_sin, positions, x_buf, ax_buf, video_rows, audio_rows, video_init, audio_init,
                hidden, patch_v, patch_a, embed_f32, embed_bf16, tsched, freqs, tfreq, tin, tsilu, temb, adaln_in,
                ftab, hn, hf, vout, aout, cat, gathered, v_video, v_audio,
                steps: std::sync::Arc::new(StepEvents::default()),
            })
        }

        /// R1 S4b: replace the per-request inputs (layout, initial latent rows, timestep plan) with those
        /// of a new request. R3-1 varlen: the request may have another prompt length (so another seq /
        /// used / rank row split) as long as it fits the capacity the loop was opened with; the blocks
        /// switch to its geometry and the cuDNN plans follow its segment lengths (cached per length).
        /// The refined prompt and the RoPE table are written separately through `prompt_buf` /
        /// `cos_sin_buf`, for this request's text_len / rows: call this first.
        pub fn set_request(&mut self, get: &dyn Fn(&str) -> Result<Vec<u8>, String>, sv: &[f64], sa: &[f64])
            -> Result<(), String> {
            let r = ReqInputs::build(&self.ops, self.rank, self.world, get, sv, sa)?;
            check_request(self.cap, self.world, (r.seq, r.used, r.nv, r.na, r.text_len))?;
            if r.video_init.len() != r.nv * VW * 4 || r.audio_init.len() != r.na * AW * 4 {
                return Err("initial latent rows do not match the request's image / audio rows".into());
            }
            if r.ni.max(r.nal) > self.ni_cap {
                return Err(format!("request own image / audio rows ({}, {}) > the opened {}", r.ni, r.nal,
                                   self.ni_cap));
            }
            self.blocks.set_geometry(r.seq, r.used)?;
            (self.seq, self.rows, self.used, self.ni, self.nal) = (r.seq, r.rows, r.used, r.ni, r.nal);
            (self.nv, self.na, self.cond, self.acond) = (r.nv, r.na, r.cond, r.acond);
            self.live = r.live;
            self.text_rows = r.text_rows;
            self.plan = r.plan;
            self.patterns = r.patterns;
            self.tsched = r.tsched;
            self.img_pos = r.img_pos;
            self.audio_pos = r.audio_pos;
            self.img_out_pos = r.img_out_pos;
            self.audio_out_pos = r.audio_out_pos;
            self.img_global = r.img_global;
            self.img_row = r.img_row;
            self.audio_global = r.audio_global;
            self.audio_row = r.audio_row;
            self.positions = r.positions;
            self.video_init = r.video_init;
            self.audio_init = r.audio_init;
            Ok(())
        }

        /// G8b: loads another DiT's weights (bf16) through the loop's context; with [`upload`]'s sink set to a slab
        /// they land in it.
        pub fn load_dit(&self, ck: &Checkpoint, nblocks: usize) -> Result<DitWeights, String> {
            if self.fmx.is_some() {
                return Err("loop: a second DiT is for bf16 loops (IG_MXH3_MXFP8 off)".into());
            }
            Ok(DitWeights { blocks: Blocks::load_weights(&self.ops, ck, nblocks)?, w: Weights::load(&self.ops, ck)? })
        }

        /// G8b: the loop runs on `other`'s weights from now on, and `other` holds the ones it ran on.
        pub fn swap_dit(&mut self, other: &mut DitWeights) -> Result<(), String> {
            if self.fmx.is_some() {
                return Err("loop: weight swapping is for bf16 loops (IG_MXH3_MXFP8 off)".into());
            }
            self.blocks.swap_weights(&mut other.blocks)?;
            std::mem::swap(&mut self.w, &mut other.w);
            Ok(())
        }

        /// G8b: reallocates every capacity-sized buffer for `cap` (old buffers freed first). Their contents are
        /// dead between requests: the next request goes through [`Loop::set_request`], `prompt_buf` /
        /// `cos_sin_buf` and the run's reset, as after `open_with_capacity`.
        pub fn resize(&mut self, cap: Capacity) -> Result<(), String> {
            if self.fmx.is_some() {
                return Err("loop: resizing is for bf16 loops (IG_MXH3_MXFP8 off)".into());
            }
            if cap.seq == 0 || cap.seq % self.world != 0 || cap.text == 0 || cap.nv == 0 || cap.na == 0 {
                return Err(format!("loop: bad capacity {cap:?}"));
            }
            let ops = &self.ops;
            let rows_cap = cap.seq / self.world;
            for b in [&mut self.prompt, &mut self.cos_sin, &mut self.x_buf, &mut self.ax_buf, &mut self.video_rows,
                      &mut self.audio_rows, &mut self.hidden, &mut self.patch_v, &mut self.patch_a,
                      &mut self.embed_f32, &mut self.embed_bf16, &mut self.hn, &mut self.hf, &mut self.vout,
                      &mut self.aout, &mut self.cat, &mut self.gathered, &mut self.v_video, &mut self.v_audio] {
                *b = ops.alloc(1)?;
            }
            self.blocks.resize(ops, cap.seq)?;
            self.prompt = ops.alloc(cap.text * H * 2)?;
            self.cos_sin = ops.alloc(rows_cap * 96 * 2)?; // [rows, 96] bf16
            self.x_buf = ops.alloc(cap.seq * VW * 4)?;
            self.ax_buf = ops.alloc(cap.seq * AW * 4)?;
            self.video_rows = ops.alloc(cap.nv * VW * 4)?;
            self.audio_rows = ops.alloc(cap.na * AW * 4)?;
            self.hidden = ops.alloc(rows_cap * H * 2)?;
            // own image / audio rows never exceed the rank's rows (as `open_with_capacity` with a capacity)
            let ni_max = rows_cap;
            self.patch_v = ops.alloc(ni_max * VW * 4)?;
            self.patch_a = ops.alloc(ni_max * AW * 4)?;
            self.embed_f32 = ops.alloc(ni_max * H * 4)?;
            self.embed_bf16 = ops.alloc(ni_max * H * 2)?;
            self.hn = ops.alloc(rows_cap * H * 2)?;
            self.hf = ops.alloc(rows_cap * H * 4)?;
            self.vout = ops.alloc(rows_cap * VW * 4)?;
            self.aout = ops.alloc(rows_cap * AW * 4)?;
            self.cat = ops.alloc(rows_cap * OUT_W * 4)?;
            self.gathered = ops.alloc(cap.seq * OUT_W * 4)?;
            self.v_video = ops.alloc(cap.nv * VW * 4)?;
            self.v_audio = ops.alloc(cap.na * AW * 4)?;
            self.cap = cap;
            self.ni_cap = ni_max;
            Ok(())
        }

        /// The refined prompt rows [text_len, H] bf16 the loop copies into the hidden rows (at the front of
        /// a [capacity.text, H] buffer).
        pub fn prompt_buf(&self) -> &DeviceBuf {
            &self.prompt
        }

        /// This rank's RoPE table [rows, 96] bf16 (at the front of a [capacity rows, 96] buffer).
        pub fn cos_sin_buf(&self) -> &DeviceBuf {
            &self.cos_sin
        }

        /// The current request's packed geometry: (seq, own rows, used).
        pub fn geometry(&self) -> (usize, usize, usize) {
            (self.seq, self.rows, self.used)
        }

        /// What the buffers hold (R3-1 varlen).
        pub fn capacity(&self) -> Capacity {
            self.cap
        }

        pub fn sgl(&self) -> &Sgl {
            &self.sgl
        }

        /// Back to the state at loop entry: zeroed packed buffers, the initial latent rows.
        /// Every loop (request) starts here: the entry rows, and R3-1 no attention layer pinned to FA4.
        fn reset(&mut self) -> Result<(), String> {
            self.blocks.clear_fallback();
            let s = self.ops.stream_ptr();
            aten::zero(s, ptr(&self.x_buf), (self.seq * VW * 4) as i64)?;
            aten::zero(s, ptr(&self.ax_buf), (self.seq * AW * 4) as i64)?;
            self.ops.upload(&self.video_rows.view(0, self.video_init.len())?, &self.video_init)?;
            self.ops.upload(&self.audio_rows.view(0, self.audio_init.len())?, &self.audio_init)?;
            self.ops.sync()
        }

        /// Steps X1, P and T of step `step` (everything before the blocks).
        fn embed(&self, step: usize) -> Result<(), String> {
            let s = self.ops.stream_ptr();
            let p = &self.plan[step];
            let m = p.unique.len();
            let h = H as i64;
            // X1: step 0 writes every image / audio row, later steps the target rows (all rows for t2va; fl2va's
            // cond rows stay as step 0 wrote them, which is what SGLang's per-step copy-back restores).
            let (img_dst, src, n) = if step == 0 {
                (&self.img_pos, ptr(&self.video_rows), self.nv)
            } else {
                (&self.img_out_pos, off(&self.video_rows, self.cond * VW * 4), self.nv - self.cond)
            };
            aten::copy_rows(s, 4, ptr(&self.x_buf), VW as i64, Some(ptr(img_dst)), src, VW as i64, None, n as i64,
                VW as i64)?;
            aten::copy_rows(s, 4, ptr(&self.ax_buf), AW as i64, Some(ptr(&self.audio_pos)), ptr(&self.audio_rows),
                AW as i64, None, self.na as i64, AW as i64)?;
            // P: the hidden rows of this rank.
            if self.live < self.rows {
                aten::zero(s, off(&self.hidden, self.live * H * 2), ((self.rows - self.live) * H * 2) as i64)?;
            }
            let (t0, t1) = self.text_rows;
            if t1 > t0 {
                aten::copy_rows(s, 2, ptr(&self.hidden), h, None, off(&self.prompt, t0 * H * 2), h, None,
                    (t1 - t0) as i64, h)?;
            }
            for (n, width, buf, src, global, row, wt, bias) in [
                (self.ni, VW, &self.patch_v, &self.x_buf, &self.img_global, &self.img_row, &self.w.video_patch_w,
                 &self.w.video_patch_b),
                (self.nal, AW, &self.patch_a, &self.ax_buf, &self.audio_global, &self.audio_row, &self.w.audio_patch_w,
                 &self.w.audio_patch_b),
            ] {
                if n == 0 {
                    continue;
                }
                let (n, wd) = (n as i64, width as i64);
                aten::copy_rows(s, 4, ptr(buf), wd, None, ptr(src), wd, Some(ptr(global)), n, wd)?;
                self.sgl.linear_bias_f32(s, ptr(&self.embed_f32), ptr(buf), ptr(wt), ptr(bias), n, h, wd, wd)?;
                aten::cast_f32_bf16(s, ptr(&self.embed_bf16), ptr(&self.embed_f32), n * h)?;
                aten::copy_rows(s, 2, ptr(&self.hidden), h, Some(ptr(row)), ptr(&self.embed_bf16), h, None, n, h)?;
            }
            // T: time embedding of the M unique timesteps.
            let t = off(&self.tsched, step * MAX_M * 4);
            let mi = m as i64;
            aten::time_sincos(s, ptr(&self.tfreq), t, ptr(&self.freqs), m as i32, (T_DIM / 2) as i32)?;
            self.sgl.linear_bias_f32(s, ptr(&self.tin), ptr(&self.tfreq), ptr(&self.w.t_in_w), ptr(&self.w.t_in_b), mi, h,
                T_DIM as i64, T_DIM as i64)?;
            aten::silu_f32(s, ptr(&self.tsilu), ptr(&self.tin), mi * h, false)?;
            self.sgl.linear_bias_f32(s, ptr(&self.temb), ptr(&self.tsilu), ptr(&self.w.t_out_w), ptr(&self.w.t_out_b), mi,
                ADALN_IN as i64, h, h)?;
            aten::silu_f32(s, ptr(&self.adaln_in), ptr(&self.temb), mi * ADALN_IN as i64, true)
        }

        /// Step F and E: final layer, all-gather, live rows, Euler.
        fn finish(&self, step: usize) -> Result<(), String> {
            let s = self.ops.stream_ptr();
            let p = &self.plan[step];
            let pat = &self.patterns[&p.pattern];
            let (rows, h, mi) = (self.rows as i64, H as i64, p.unique.len() as i64);
            match &self.fmx {
                Some((mx, fw, fa)) => mxd::linear(mx, s, ptr(&self.ftab), ptr(&self.adaln_in), fa, fw,
                    ptr(&self.w.final_adaln_b), mi as usize)?,
                None => self.sgl.linear_bias(s, ptr(&self.ftab), ptr(&self.adaln_in), ptr(&self.w.final_adaln_w),
                    ptr(&self.w.final_adaln_b), mi, FINAL_OUT as i64, ADALN_IN as i64, ADALN_IN as i64)?,
            }
            aten::rms_norm_bf16(s, ptr(&self.hn), ptr(&self.hidden), ptr(&self.w.final_norm), rows, h, 1e-5)?;
            // shift = chunk 0, scale = chunk 1 of the [M, 2H] table (row stride 2H).
            self.sgl.indexed_scale_shift_bf16(s, ptr(&self.hn), ptr(&self.hn), ptr(&self.ftab), off(&self.ftab, H * 2),
                ptr(&pat.block_inverse), rows, h, [h, FINAL_OUT as i64, FINAL_OUT as i64])?;
            aten::cast_bf16_f32(s, ptr(&self.hf), ptr(&self.hn), rows * h)?;
            self.sgl.linear_bias_f32(s, ptr(&self.vout), ptr(&self.hf), ptr(&self.w.video_out_w), ptr(&self.w.video_out_b),
                rows, VW as i64, h, h)?;
            self.sgl.linear_bias_f32(s, ptr(&self.aout), ptr(&self.hf), ptr(&self.w.audio_out_w), ptr(&self.w.audio_out_b),
                rows, AW as i64, h, h)?;
            let ow = OUT_W as i64;
            aten::copy_rows(s, 4, ptr(&self.cat), ow, None, ptr(&self.vout), VW as i64, None, rows, VW as i64)?;
            aten::copy_rows(s, 4, off(&self.cat, VW * 4), ow, None, ptr(&self.aout), AW as i64, None, rows, AW as i64)?;
            self.ex.all_gather_f32_async(ptr(&self.cat), ptr(&self.gathered), self.rows * OUT_W, s)?;
            // the velocity of the target rows only; fl2va's cond rows (the front of video_rows) are never updated
            let nt = self.nv - self.cond;
            aten::copy_rows(s, 4, ptr(&self.v_video), VW as i64, None, ptr(&self.gathered), ow, Some(ptr(&self.img_out_pos)),
                nt as i64, VW as i64)?;
            // likewise the audio target rows only; ref2va's reference audio rows (the front of audio_rows) stay
            // pinned (`audio_target_slice`); audio_out_pos = audio_pos for t2va / fl2va
            let nat = self.na - self.acond;
            aten::copy_rows(s, 4, ptr(&self.v_audio), AW as i64, None, off(&self.gathered, VW * 4), ow,
                Some(ptr(&self.audio_out_pos)), nat as i64, AW as i64)?;
            aten::euler_f32(s, off(&self.video_rows, self.cond * VW * 4), ptr(&self.v_video), (nt * VW) as i64, p.sigma_t[0], p.omr[0],
                p.ratio[0], p.update[0])?;
            aten::euler_f32(s, off(&self.audio_rows, self.acond * AW * 4), ptr(&self.v_audio), (nat * AW) as i64, p.sigma_t[1],
                p.omr[1], p.ratio[1], p.update[1])
        }

        fn step(&mut self, step: usize) -> Result<(), String> {
            self.embed(step)?;
            let p = &self.plan[step];
            let inp = StepInputs {
                hidden: ptr(&self.hidden), adaln_in: ptr(&self.adaln_in), m: p.unique.len(),
                idx: ptr(&self.patterns[&p.pattern].combined), cos_sin: ptr(&self.cos_sin), positions: ptr(&self.positions),
            };
            let s = self.ops.stream_ptr();
            for b in 0..self.blocks.len() {
                self.blocks.block(&self.sgl, &self.ex, s, b, inp)?;
            }
            self.finish(step)
        }

        fn rows_verdict(&self, li: &Index, tag: &str) -> Result<(bool, String, String), String> {
            let mut v = vec![0u8; self.nv * VW * 4];
            let mut a = vec![0u8; self.na * AW * 4];
            let (nvb, nab) = (v.len(), a.len());
            self.ops.download(&mut v, &self.video_rows.view(0, nvb)?)?;
            self.ops.download(&mut a, &self.audio_rows.view(0, nab)?)?;
            self.ops.sync()?;
            let wv = read_entry(li, &format!("lat.{tag}.video"))?;
            let wa = read_entry(li, &format!("lat.{tag}.audio"))?;
            let (sv, nv) = verdict_f32(&v, &wv);
            let (sa, na) = verdict_f32(&a, &wa);
            let nv = if sv { nv } else { format!("{nv} {}", diff_rows(&v, &wv, VW)) };
            let na = if sa { na } else { format!("{na} {}", diff_rows(&a, &wa, AW)) };
            Ok((sv && sa, nv, na))
        }

        /// Step-0 diagnostics (each localizes a failure): plan vs refpack, packed buffer, hidden after
        /// the embed, AdaLN input, and with an S2 index the block outputs. Returns the failure count.
        fn check_step0(&mut self, li: &Index, s2: Option<&Index>) -> Result<usize, String> {
            let mut failed = 0;
            let mut note = |name: &str, (same, v): (bool, String)| {
                failed += (!same) as usize;
                println!("STEP00 {name} {v}");
            };
            let p = &self.plan[0];
            let want_combined = i64s(&read_entry(li, "s0.combined")?);
            let pat = &self.patterns[&p.pattern];
            note("combined_indices", (pat.combined_host == want_combined,
                if pat.combined_host == want_combined { "IDENTICAL".into() } else { "DIFF".into() }));
            note("unique_timesteps", verdict_f32(&f32_bytes(&p.unique), &read_entry(li, "s0.unique")?));
            self.embed(0)?;
            self.ops.sync()?;
            let mut x = vec![0u8; self.seq * VW * 4];
            self.ops.download(&mut x, &self.x_buf)?;
            self.ops.sync()?;
            note("x_buffer", verdict_f32(&x, &read_entry(li, "s0.x")?));
            let mut ax = vec![0u8; self.seq * AW * 4];
            self.ops.download(&mut ax, &self.ax_buf)?;
            self.ops.sync()?;
            note("audio_x_buffer", verdict_f32(&ax, &read_entry(li, "s0.audio_x")?));
            if let Some(s2) = s2 {
                let mut hid = vec![0u8; self.rows * H * 2];
                self.ops.download(&mut hid, &self.hidden)?;
                let m = p.unique.len();
                let mut ada = vec![0u8; 2 * ADALN_IN * 2];
                self.ops.download(&mut ada, &self.adaln_in)?;
                self.ops.sync()?;
                note("hidden_in", verdict(&hid, &read_entry(s2, "in.hidden")?));
                note("adaln_input", verdict(&ada[..m * ADALN_IN * 2], &read_entry(s2, "in.adaln_input")?));
            }
            Ok(failed)
        }

        /// The full loop with a bitwise check after every step. Returns the failure count.
        pub fn check(&mut self, li: &Index, s2: Option<&Index>) -> Result<usize, String> {
            self.reset()?;
            let mut failed = self.check_step0(li, s2)?;
            self.reset()?;
            for step in 0..self.plan.len() {
                let t0 = Instant::now();
                self.step(step)?;
                self.ops.sync()?;
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                let (same, v, a) = self.rows_verdict(li, &format!("{step:02}"))?;
                failed += (!same) as usize;
                println!("STEP {step:02} m={} video={v} audio={a} ms={ms:.1}", self.plan[step].unique.len());
            }
            let (same, v, a) = self.rows_verdict(li, "final")?;
            failed += (!same) as usize;
            println!("FINAL video={v} audio={a}");
            for (len, plan) in &self.blocks.plans {
                println!("SDPA_PLAN len={len} {plan}");
            }
            for ((heads, len), plan) in &self.blocks.plans_grouped {
                println!("SDPA_PLAN_GROUPED heads={heads} len={len} {plan}");
            }
            Ok(failed)
        }

        /// One timed loop (barrier, 50 steps enqueued back to back, one synchronization) and its final check.
        pub fn time(&mut self, li: &Index) -> Result<(f64, bool), String> {
            self.reset()?;
            self.ex.barrier()?;
            self.ops.sync()?;
            let t0 = Instant::now();
            for step in 0..self.plan.len() {
                self.step(step)?;
            }
            self.ops.sync()?;
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let (same, _, _) = self.rows_verdict(li, "final")?;
            Ok((ms, same))
        }

        pub fn rank(&self) -> usize {
            self.rank
        }

        /// R2 C5: one step from the open-time state at server start, so the first request does not pay
        /// the one-time costs inside its loop: NCCL's lazy peer connections on the first all-to-all
        /// (8.6 s in the R2 nsys capture) and the cuDNN SDPA plan builds of both segment lengths (0.9 s),
        /// plus first kernel loads and cuBLAS heuristics. Every rank must call it (the step has two
        /// all-to-alls per block). The result is discarded: `set_request` rewrites the request inputs and
        /// `run` -> `reset` rewrites the working rows before every request.
        pub fn warm_up(&mut self) -> Result<f64, String> {
            self.reset()?;
            self.ex.barrier()?;
            self.ops.sync()?;
            let t0 = Instant::now();
            self.step(0)?;
            self.ops.sync()?;
            Ok(t0.elapsed().as_secs_f64() * 1e3)
        }

        /// R1 S3b-3: the whole loop from the entry state, enqueued after a barrier, with no host
        /// synchronization at the end (the caller syncs or keeps enqueueing on `stream()`).
        /// Returns the start instant (taken after the barrier).
        pub fn run(&mut self) -> Result<Instant, String> {
            self.run_gated(0, &mut || Ok(true)).map(|t| t.expect("an ungated loop always finishes"))
        }

        /// [`Self::run`] with an abort gate (the product server's DELETE). Before steps `every`, 2 `every`, ...
        /// the host first waits until the device is at most one segment behind (so no bubble, and an abort stops
        /// within two segments), then asks `gate`; every rank asks at the same steps and rank 0 decides over the
        /// control channel. false: nothing more is enqueued, the stream is drained and None is returned.
        /// `every` = 0: no gate (the whole loop is enqueued at once, as before).
        pub fn run_gated(&mut self, every: usize, gate: &mut dyn FnMut() -> Result<bool, String>)
                         -> Result<Option<Instant>, String> {
            self.reset()?;
            self.ex.barrier()?;
            self.ops.sync()?;
            self.steps.start(self.plan.len());
            let t0 = Instant::now();
            for step in 0..self.plan.len() {
                if every > 0 && step > 0 && step % every == 0 {
                    if step >= 2 * every {
                        self.steps.wait(step - every - 1)?;
                    }
                    if !gate()? {
                        self.ops.sync()?;
                        return Ok(None);
                    }
                }
                self.step(step)?;
                // R3 G4: progress; an event record does not synchronize the host or the stream
                self.steps.push(mxh3_kernels::sgl::rt::Event::record(self.ops.stream_ptr() as _)?);
                if (step == 0 || step + 1 == self.plan.len()) && crate::seg_dump::active() {
                    // G8a job a, point 4: every packed latent row (cond rows first) after the first and the last step
                    self.dump_rows(if step == 0 { "step0" } else { "final" })?;
                }
            }
            Ok(Some(t0))
        }

        /// G8a job a: the video rows [nv, 96] and audio rows [na, 32] (fp32, every rank holds all of them).
        fn dump_rows(&self, tag: &str) -> Result<(), String> {
            self.ops.sync()?;
            let mut v = vec![0u8; self.nv * VW * 4];
            let nb = v.len();
            self.ops.download(&mut v, &self.video_rows.view(0, nb)?)?;
            crate::seg_dump::write(&format!("{tag}_video_rows"), &v, "f32", &[self.nv, VW])?;
            let mut a = vec![0u8; self.na * AW * 4];
            if !a.is_empty() {
                let nb = a.len();
                self.ops.download(&mut a, &self.audio_rows.view(0, nb)?)?;
            }
            crate::seg_dump::write(&format!("{tag}_audio_rows"), &a, "f32", &[self.na, AW])?;
            let meta = format!("{{\"cond\": {}, \"acond\": {}}}\n", self.cond, self.acond);
            crate::seg_dump::write(&format!("{tag}_rows_meta"), meta.as_bytes(), "u8", &[meta.len()])
        }

        /// R3 G4: the per-step events of the current request, for progress queries from other threads.
        pub fn step_events(&self) -> std::sync::Arc<StepEvents> {
            self.steps.clone()
        }

        /// The final packed latent rows (every rank holds all of them): the target video rows [nv - cond, 96]
        /// (all image rows for t2va; fl2va / ref2va cond rows are not decoded) and the target audio rows
        /// [na - acond, 32] fp32 (ref2va's reference audio rows are not decoded).
        pub fn final_rows(&self) -> (mxh3_kernels::sgl::DevPtr, mxh3_kernels::sgl::DevPtr, usize, usize) {
            (off(&self.video_rows, self.cond * VW * 4), off(&self.audio_rows, self.acond * AW * 4), self.nv - self.cond,
             self.na - self.acond)
        }

        pub fn ops(&self) -> &Ops {
            &self.ops
        }

        pub fn exchange(&self) -> &Exchange {
            &self.ex
        }

        /// Bitwise check of the current final rows against the loop index's `final` latents.
        pub fn final_verdict(&self, li: &Index) -> Result<(bool, String, String), String> {
            self.rows_verdict(li, "final")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varlen_requests_fit_the_capacity() {
        // the standard geometry: 37296 image + 414 audio rows; capacity for 512 prompt tokens
        let (nv, na) = (37296, 414);
        let cap = Capacity { seq: crate::sgl_prep::packed_seq_len(512 + nv + na), text: 512, nv, na };
        assert_eq!(cap.seq, 38272);
        let req = |t: usize| (crate::sgl_prep::packed_seq_len(t + nv + na), t + nv + na, nv, na, t);
        for t in [1, 2, 3, 50, 51, 77, 142, 200, 512] {
            check_request(cap, 8, req(t)).unwrap_or_else(|e| panic!("t {t}: {e}"));
        }
        assert!(check_request(cap, 8, req(513)).is_err(), "over the prompt capacity");
        assert!(check_request(cap, 8, (37760, 37710, nv, na, 0)).is_err(), "empty prompt");
        assert!(check_request(cap, 8, (37824, 37712 + 1, nv + 1, na, 1)).is_err(), "more image rows than the capacity");
        assert!(check_request(cap, 8, (37760, 37713, nv, na, 2)).is_err(), "used != text + media");
        // without a capacity (R1 / the gates): exactly the opening request's sequence or a shorter prompt in it
        let own = Capacity { seq: 37760, text: 2, nv, na };
        check_request(own, 8, req(2)).unwrap();
        check_request(own, 8, req(1)).unwrap();
        assert!(check_request(own, 8, req(3)).is_err());
        assert!(check_request(own, 8, req(51)).is_err());
    }

    #[test]
    fn per_request_geometry_fits_the_largest_capacity() {
        // R3 G1: capacity for the largest accepted shape (1024x1024, 15 s: 107 x 32 x 32 image rows, 2 x 603
        // audio rows, 512 tokens -> seq 111296, k0-enum.json seq_capacity); smaller shapes run in it
        let (nv_max, na_max) = (107 * 32 * 32, 2 * 603);
        let cap = Capacity { seq: crate::sgl_prep::packed_seq_len(512 + nv_max + na_max), text: 512, nv: nv_max,
                             na: na_max };
        assert_eq!(cap.seq, 111296);
        for (nv, na, t) in [(nv_max, na_max, 512), (37296, 414, 2), (37 * 8 * 8, 2 * 207, 2), (32 * 8 * 8, 2 * 178, 9)] {
            let used = t + nv + na;
            check_request(cap, 8, (crate::sgl_prep::packed_seq_len(used), used, nv, na, t))
                .unwrap_or_else(|e| panic!("{nv} {na} {t}: {e}"));
        }
        assert!(check_request(cap, 8, (111360, nv_max + na_max + 2 + 1, nv_max, na_max + 1, 2)).is_err());
    }

    #[test]
    fn plan_follows_sglang_float_semantics() {
        let sv = [1.0, 0.75, 0.0];
        let sa = [1.0, 0.5, 0.0];
        let p = plan_steps(&sv, &sa);
        // step 0: both timesteps 0 -> one unique value, both slots 0
        assert_eq!(p[0].unique, vec![0.0]);
        assert_eq!(p[0].pattern, vec![0, 0]);
        // step 1: t_video 0.25 < t_audio 0.5 -> sorted [0.25, 0.5]
        assert_eq!(p[1].unique, vec![0.25, 0.5]);
        assert_eq!(p[1].pattern, vec![0, 1]);
        assert_eq!(p[1].ratio, [0.0, 0.0]);
        assert_eq!(p[1].omr, [1.0, 1.0]);
        assert_eq!(p[1].sigma_t, [0.75, 0.5]);
        assert_eq!(p[1].update, [true, true]);
    }

    #[test]
    fn diff_rows_lists_differing_rows() {
        let a: Vec<u8> = [1f32, 2., 3., 4., 5., 6.].iter().flat_map(|x| x.to_le_bytes()).collect();
        let b: Vec<u8> = [1f32, 2., 3., 9., 5., 6.].iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(diff_rows(&a, &b, 2), "rows=1 first=[1]");
    }

    #[test]
    fn inverse_indices_fill_audio_rows() {
        let inv = inverse_indices(6, &[2, 3], &[0, 1]);
        assert_eq!(inv, vec![0, 0, 1, 1, 0, 0]);
    }

    #[test]
    fn fl2va_cond_timestep_slot() {
        // H0a request 1 (one step, t_video = t_audio = 0): unique [0, 0.999], cond rows -> 1
        let (u, pat) = unique_and_pattern(0.0, 0.0, Some(0.999f64 as f32));
        assert_eq!((u, pat.clone()), (vec![0.0, 0.999f64 as f32], vec![0, 0, 1]));
        let inv = inverse_indices_cond(8, &[5, 6], &[2, 3], &pat);
        assert_eq!(inv, vec![0, 0, 1, 1, 0, 0, 0, 0]);
        // a cond timestep equal to the video timestep collapses to one slot
        let (u, pat) = unique_and_pattern(1.0, 0.5, Some(1.0));
        assert_eq!((u, pat), (vec![0.5, 1.0], vec![1, 0, 1]));
        // three distinct values
        let (u, pat) = unique_and_pattern(0.98, 0.97, Some(0.999));
        assert_eq!((u.len(), pat), (3, vec![1, 0, 2]));
        assert_eq!(plan_steps_cond(&[1.0, 0.5, 0.0], &[1.0, 0.5, 0.0], Some(0.999))[0].unique, vec![0.0, 0.999f64 as f32]);
        // noise_aug 0.5 (H0a request 5's value): once t_video passes 0.5 the cond timestep is t_video and M is 2
        let p = plan_steps_cond(&[1.0, 0.75, 0.25, 0.0], &[1.0, 0.8, 0.3, 0.0], Some(0.5));
        assert_eq!(p[1].unique, vec![0.2f64 as f32, 0.25, 0.5]);
        assert_eq!(p[2].unique, vec![0.7f64 as f32, 0.75]);
        assert_eq!(p[2].pattern, vec![1, 0, 1]);
    }

    #[test]
    fn ref2va_four_candidate_slots() {
        // step 0 of a fresh schedule: t_video = t_audio = 0, cond 0.999, audio ref 1.0 -> M = 3
        let p = plan_steps_ref2va(&[1.0, 0.5, 0.0], &[1.0, 0.5, 0.0], Some(0.999), Some(1.0));
        assert_eq!(p[0].unique, vec![0.0, 0.999f64 as f32, 1.0]);
        assert_eq!(p[0].pattern, vec![0, 0, 1, 2]);
        // step 0: t_video = t_audio collapse; step 1: all four distinct
        let p = plan_steps_ref2va(&[1.0, 0.75, 0.0], &[1.0, 0.8, 0.0], Some(0.5), Some(0.9));
        assert_eq!((p[0].unique.clone(), p[0].pattern.clone()), (vec![0.0, 0.5, 0.9f64 as f32], vec![0, 0, 1, 2]));
        assert_eq!(p[1].unique, vec![(1.0f64 - 0.8) as f32, 0.25, 0.5, 0.9f64 as f32]);
        assert_eq!(p[1].pattern, vec![1, 0, 2, 3]);
        // audio-only references: no imgvid group
        let p = plan_steps_ref2va(&[1.0, 0.0], &[1.0, 0.0], None, Some(1.0));
        assert_eq!((p[0].unique.clone(), p[0].pattern.clone()), (vec![0.0, 1.0], vec![0, 0, -1, 1]));
        let inv = inverse_indices_ref2va(10, &[3, 4, 5, 6], 2, &[7, 8, 9], 1, &[0, 0, 2, 1]);
        assert_eq!(inv, vec![0, 0, 0, 2, 2, 0, 0, 1, 0, 0]);
    }
}
