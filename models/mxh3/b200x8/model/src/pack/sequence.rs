//! fl2va / ref2va packed-sequence builders.
//!
//! # What this is
//!
//! Slice P4.2-c8 of the H3 Phase 4 construction plan. These two builders turn a
//! request's geometry into the whole packed token layout: the placeholder
//! `input_ids`, the AdaLN `token_tags`, the `img_pos` / `audio_pos` row lists,
//! the per-row `update_mask` / `audio_update_mask`, `cu_seqlens`,
//! `document_id`, the two modality masks, and the fp64 `(t, h, w)` position
//! grid.
//!
//! Ported from the vendored C++ reference
//! `scripts/mxh3/upstream/cpp/minimax_h3_packing.cpp:259-391` (fl2va) and
//! `:397-600` (ref2va), with the Python host twin
//! `scripts/mxh3/h3_ref_pack.py:193 (packed_sequence_fl2va)-311 (packed_sequence_fl2va)` and `:317-504` as the executable
//! cross-check. The five `l1.packed_sequence.*` cases pin every key both
//! builders return.
//!
//! # Where the arithmetic lives
//!
//! Every fp64 value comes from [`crate::pack::grid`]: the axis grids, the frame
//! mesh, the temporal span, the per-frame t grid and the document alignment.
//! This module owns only the ROW ACCOUNTING and the ROW ORDER -- plus the two
//! summation strategies the reference deliberately keeps apart (see
//! [`crate::pack::grid::temporal_position_span`] vs
//! [`crate::pack::grid::video_t_span`]).
//!
//! The builders consume those primitives through [`GridOps`] so the
//! negative-mutation harness can substitute a known-wrong strategy WITHOUT a
//! second copy of the builder; production callers use [`GridOps::REFERENCE`]
//! through [`packed_sequence_fl2va`] / [`packed_sequence_ref2va`].
//!
//! # The two load-bearing row-order facts
//!
//! 1. fl2va places the condition block FIRST, then audio, then target video,
//!    and pads to [`grid::SEQ_ALIGN`]. The last-keyframe anchor is the only
//!    consumer of the PAIRWISE `TemporalPositionSpan` in the whole engine
//!    (`minimax_h3_packing.cpp:344-345`).
//! 2. ref2va consumes the reference blocks IN REQUEST ORDER. A video-bearing
//!    block packs its audio rows IMMEDIATELY BEFORE its video rows, and the
//!    temporal cursor advances by the LONGER of the audio span and
//!    `VideoTSpan(latent_t)` -- the SEQUENTIAL span
//!    (`minimax_h3_packing.cpp:537`; twin `h3_ref_pack.py:440 (packed_sequence_ref2va)`).

use crate::pack::grid;
use crate::pack::presentation::{TAG_AUDIO, TAG_PADDING, TAG_TEXT, TAG_VIDEO};

/// Padding-row placeholder id (`kMiniMaxH3PadId`; `minimax_h3.h:127`; twin
/// `h3_ref_pack.py:32 (PAD_ID)`).
pub const PAD_ID: i64 = -1;
/// Text-row placeholder id (`kMiniMaxH3TextId`; `minimax_h3.h:119`; twin `:33`).
pub const TEXT_ID: i64 = -5;
/// Reference/keyframe visual placeholder id (`kMiniMaxH3ImgVidCondId`;
/// `minimax_h3.h:120`; twin `:34`).
pub const IMGVID_COND_ID: i64 = -11;
/// Target-audio placeholder id (`kMiniMaxH3AudioId`; `minimax_h3.h:123`; twin
/// `:35`).
pub const AUDIO_ID: i64 = -14;
/// First target-audio row (`kMiniMaxH3AudioFirstId`; `minimax_h3.h:122`; twin
/// `:36`).
pub const AUDIO_FIRST_ID: i64 = -15;
/// Reference-audio placeholder id (`kMiniMaxH3AudioRefCondId`;
/// `minimax_h3.h:121`; twin `:37`).
pub const AUDIO_REF_COND_ID: i64 = -17;
/// Target-video placeholder id (`kMiniMaxH3VideoId`; `minimax_h3.h:125`; twin
/// `:38`).
pub const VIDEO_ID: i64 = -2;
/// First target-video row (`kMiniMaxH3VideoFirstId`; `minimax_h3.h:124`; twin
/// `:39`).
pub const VIDEO_FIRST_ID: i64 = -3;
/// Last target-video row (`kMiniMaxH3VideoLastId`; `minimax_h3.h:126`; twin
/// `:40`).
pub const VIDEO_LAST_ID: i64 = -4;

/// The four fp64 primitives (plus document alignment) the builders consume.
///
/// [`GridOps::REFERENCE`] is the ported arithmetic. The struct exists so the
/// slice's negative-mutation harness can pass a known-wrong strategy into the
/// REAL builder: every consumer inside the builder, including the
/// `t_cursor += max(ref_audio_t, video_t_span(latent_t))` advance, then picks
/// the substitution up. No second copy of the row accounting is needed to
/// express those arms.
#[derive(Clone, Copy)]
pub struct GridOps {
    /// [`grid::temporal_position_span`] (numpy PAIRWISE sum).
    pub temporal_position_span: fn(i64) -> f64,
    /// [`grid::video_t_span`] (Python SEQUENTIAL `sum()`).
    pub video_t_span: fn(i64) -> f64,
    /// [`grid::axis_from_sqrt_area`].
    pub axis_from_sqrt_area: fn(i64, i64, f64) -> Vec<f64>,
    /// [`grid::frame_grid`].
    pub frame_grid: fn(&[f64], &[f64]) -> Vec<f64>,
    /// [`grid::align_up`].
    pub align_up: fn(i64) -> i64,
}

impl GridOps {
    /// The ported reference arithmetic; the default for both builders.
    pub const REFERENCE: GridOps = GridOps {
        temporal_position_span: grid::temporal_position_span,
        video_t_span: grid::video_t_span,
        axis_from_sqrt_area: grid::axis_from_sqrt_area,
        frame_grid: grid::frame_grid,
        align_up: grid::align_up,
    };
}

/// One ref2va reference block (`MiniMaxH3RefBlock`; `minimax_h3.h:198-206`;
/// twin `h3_ref_pack.py:32 (PAD_ID)0-339`).
///
/// The layout key set of a `video_audio` block is
/// `ref_audio_t * audio_channel` condition-audio rows followed immediately by
/// `latent_t * (latent_h/2) * (latent_w/2)` condition-video rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefKind {
    /// A single reference image: `(h/2) * (w/2)` condition rows, `+1.0` cursor.
    Image,
    /// Reference audio only: `ref_audio_t * audio_channel` rows.
    Audio,
    /// Reference video with its audio: audio rows, then video rows.
    VideoAudio,
}

/// A reference block of a ref2va request, in request order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefBlock {
    /// Which of the three block families this is.
    pub kind: RefKind,
    /// Reference audio length in latent steps (audio and video_audio blocks).
    pub ref_audio_t: i64,
    /// Reference video latent frames (video_audio blocks).
    pub latent_t: i64,
    /// Reference visual latent height (image and video_audio blocks).
    pub latent_h: i64,
    /// Reference visual latent width (image and video_audio blocks).
    pub latent_w: i64,
}

impl RefBlock {
    /// A reference-image block.
    pub const fn image(latent_h: i64, latent_w: i64) -> RefBlock {
        RefBlock {
            kind: RefKind::Image,
            ref_audio_t: 0,
            latent_t: 0,
            latent_h,
            latent_w,
        }
    }

    /// A reference-audio-only block.
    pub const fn audio(ref_audio_t: i64) -> RefBlock {
        RefBlock {
            kind: RefKind::Audio,
            ref_audio_t,
            latent_t: 0,
            latent_h: 0,
            latent_w: 0,
        }
    }

    /// A reference video block carrying its own audio.
    pub const fn video_audio(
        ref_audio_t: i64,
        latent_t: i64,
        latent_h: i64,
        latent_w: i64,
    ) -> RefBlock {
        RefBlock {
            kind: RefKind::VideoAudio,
            ref_audio_t,
            latent_t,
            latent_h,
            latent_w,
        }
    }
}

/// The fl2va / t2va request geometry (`BuildMiniMaxH3PackedSequence`;
/// `minimax_h3_packing.cpp:259-262`; twin `h3_ref_pack.py:193 (packed_sequence_fl2va)-194`).
#[derive(Clone, Copy, Debug)]
pub struct Fl2vaCfg<'a> {
    /// Prompt token count.
    pub text_len: i64,
    /// Target video latent frames.
    pub latent_t: i64,
    /// Target video latent height.
    pub latent_h: i64,
    /// Target video latent width.
    pub latent_w: i64,
    /// Target audio latent steps.
    pub audio_t: i64,
    /// Target audio channels.
    pub audio_channel: i64,
    /// Whether a keyframe condition block is part of the request.
    pub include_keyframe_cond: bool,
    /// The keyframe anchors, in request order: `{0}`, `{-1}` or `{0, -1}`.
    pub keyframe_frame_indices: &'a [i64],
    /// The request's frame count, needed to resolve a `-1` anchor.
    pub frame_count: i64,
}

/// The ref2va request geometry (`BuildMiniMaxH3PackedSequenceRef2va`;
/// `minimax_h3_packing.cpp:397-399`; twin `h3_ref_pack.py:317-318 (packed_sequence_ref2va)`).
#[derive(Clone, Copy, Debug)]
pub struct Ref2vaCfg<'a> {
    /// Prompt token count.
    pub text_len: i64,
    /// Target video latent frames.
    pub latent_t: i64,
    /// Target video latent height.
    pub latent_h: i64,
    /// Target video latent width.
    pub latent_w: i64,
    /// Target audio latent steps.
    pub audio_t: i64,
    /// Target audio channels.
    pub audio_channel: i64,
    /// The reference blocks, consumed in request order.
    pub ref_blocks: &'a [RefBlock],
}

/// Everything a packed sequence carries, in the reference's own key set.
///
/// `img_position_ids` is the `(seq_len, 3)` fp64 grid flattened row-major, which
/// is the shape the L1 candidate channel stores. `audio_update_mask` is
/// `Some` only for the ref2va family: the reference's fl2va dict has no such
/// key (`h3_ref_pack.py:298-311 (packed_sequence_fl2va)` vs `:490-504`).
#[derive(Clone, Debug, PartialEq)]
pub struct PackedSequence {
    /// Aligned document length.
    pub seq_len: i64,
    /// `[seq_len]` placeholder input ids.
    pub input_ids: Vec<i64>,
    /// `[seq_len]` AdaLN token tags.
    pub token_tags: Vec<i64>,
    /// `[cond + target]` visual row indices, condition rows first.
    pub img_pos: Vec<i64>,
    /// `[ref + target]` audio row indices, reference rows first.
    pub audio_pos: Vec<i64>,
    /// `[0, text_len)`.
    pub text_pos: Vec<i64>,
    /// `[img_pos.len()]`: is this visual row a denoise target?
    pub update_mask: Vec<i64>,
    /// `[audio_pos.len()]`, ref2va only: is this audio row a denoise target?
    pub audio_update_mask: Option<Vec<i64>>,
    /// `{0, used, seq_len}`.
    pub cu_seqlens: Vec<i64>,
    /// `[seq_len]`: 1 on the padding document.
    pub document_id: Vec<i64>,
    /// `[seq_len * 3]` fp64 `(t, h, w)` grid, row-major.
    pub img_position_ids: Vec<f64>,
    /// `[seq_len]` visual rows (condition and target).
    pub image_mask: Vec<i64>,
    /// `[seq_len]` audio rows (reference and target).
    pub audio_mask: Vec<i64>,
}

/// The fl2va / t2va layout with the reference arithmetic.
pub fn packed_sequence_fl2va(cfg: &Fl2vaCfg) -> PackedSequence {
    packed_sequence_fl2va_with(cfg, &GridOps::REFERENCE)
}

/// The ref2va layout with the reference arithmetic.
pub fn packed_sequence_ref2va(cfg: &Ref2vaCfg) -> PackedSequence {
    packed_sequence_ref2va_with(cfg, &GridOps::REFERENCE)
}

/// The fl2va / t2va layout (`BuildMiniMaxH3PackedSequence`; twin
/// `packed_sequence_fl2va`).
///
/// The parameterized form exists for the negative-mutation harness; production
/// callers use [`packed_sequence_fl2va`].
pub fn packed_sequence_fl2va_with(cfg: &Fl2vaCfg, ops: &GridOps) -> PackedSequence {
    let cond_frames: Vec<i64> = if cfg.include_keyframe_cond {
        assert!(
            !cfg.keyframe_frame_indices.is_empty(),
            "minimax_h3 fl2va: keyframe cond requires keyframe_frame_indices"
        );
        let indices = cfg.keyframe_frame_indices;
        let allowed = (indices.len() == 1 && (indices[0] == 0 || indices[0] == -1))
            || (indices.len() == 2 && indices[0] == 0 && indices[1] == -1);
        assert!(
            allowed,
            "minimax_h3 fl2va: keyframe_frame_indices must be {{0}}, {{-1}} or {{0,-1}}"
        );
        assert!(
            cfg.frame_count > 0,
            "minimax_h3 fl2va: frame_count required with keyframes"
        );
        indices.to_vec()
    } else {
        assert!(
            cfg.keyframe_frame_indices.is_empty(),
            "minimax_h3 fl2va: keyframe_frame_indices must be empty without keyframe cond"
        );
        Vec::new()
    };

    let ph = cfg.latent_h / grid::PATCH_H;
    let pw = cfg.latent_w / grid::PATCH_W;
    let frame_rows = ph * pw;
    let cond_rows = cond_frames.len() as i64 * frame_rows;
    let video_rows = cfg.latent_t * frame_rows;
    let audio_rows = cfg.audio_t * cfg.audio_channel;
    let used = cfg.text_len + cond_rows + audio_rows + video_rows;
    let seq_len = (ops.align_up)(used);
    let len = seq_len as usize;

    let text_begin = 0;
    let text_end = cfg.text_len;
    let cond_begin = text_end;
    let cond_end = cond_begin + cond_rows;
    let audio_begin = cond_end;
    let audio_end = audio_begin + audio_rows;
    let video_begin = audio_end;
    let video_end = video_begin + video_rows;

    let mut input_ids = vec![PAD_ID; len];
    input_ids[text_begin as usize..text_end as usize].fill(TEXT_ID);
    input_ids[cond_begin as usize..cond_end as usize].fill(IMGVID_COND_ID);
    input_ids[audio_begin as usize..audio_end as usize].fill(AUDIO_ID);
    if audio_rows > 0 {
        input_ids[audio_begin as usize] = AUDIO_FIRST_ID;
    }
    input_ids[video_begin as usize..video_end as usize].fill(VIDEO_ID);
    if video_rows > 0 {
        input_ids[video_begin as usize] = VIDEO_FIRST_ID;
        input_ids[(video_end - 1) as usize] = VIDEO_LAST_ID;
    }

    let mut image_mask = vec![0_i64; len];
    let mut audio_mask = vec![0_i64; len];
    image_mask[cond_begin as usize..cond_end as usize].fill(1);
    image_mask[video_begin as usize..video_end as usize].fill(1);
    audio_mask[audio_begin as usize..audio_end as usize].fill(1);

    let mut img_pos = Vec::with_capacity((cond_rows + video_rows) as usize);
    img_pos.extend(cond_begin..cond_end);
    img_pos.extend(video_begin..video_end);
    let mut update_mask = vec![0_i64; img_pos.len()];
    update_mask[cond_rows as usize..].fill(1);
    let audio_pos: Vec<i64> = (audio_begin..audio_end).collect();
    let text_pos: Vec<i64> = (0..cfg.text_len).collect();

    // --- fp64 position grid (`h3_ref_pack.py:248 (packed_sequence_fl2va)`; upstream
    // `packed_sequence.py:181-216`) ---
    let mut position = vec![0.0_f64; len * 3];
    let mut i = 0;
    while i < cfg.text_len {
        position[(i * 3) as usize] = i as f64;
        i += 1;
    }

    let t_grid = grid::video_t_grid(cfg.latent_t, cfg.text_len as f64);
    let sqrt_area = ((cfg.latent_h * cfg.latent_w) as f64).sqrt();
    let h_grid = (ops.axis_from_sqrt_area)(cfg.latent_h, grid::PATCH_H, sqrt_area);
    let w_grid = (ops.axis_from_sqrt_area)(cfg.latent_w, grid::PATCH_W, sqrt_area);
    let frame = (ops.frame_grid)(&h_grid, &w_grid);

    for (block_index, &semantic) in cond_frames.iter().enumerate() {
        let resolved = if semantic == -1 {
            cfg.frame_count - 1
        } else {
            semantic
        };
        let cond_t = if resolved == 0 {
            cfg.text_len as f64
        } else if resolved == cfg.frame_count - 1 {
            cfg.text_len as f64 + (ops.temporal_position_span)(cfg.latent_t) - grid::FRAME_RESCALE
        } else {
            panic!("minimax_h3 fl2va: only first/last keyframe anchors are supported");
        };
        let begin = cond_begin + block_index as i64 * frame_rows;
        let mut r = 0;
        while r < frame_rows {
            let base = (begin + r) * 3;
            position[base as usize] = cond_t;
            position[(base + 1) as usize] = frame[(r * 2) as usize];
            position[(base + 2) as usize] = frame[(r * 2 + 1) as usize];
            r += 1;
        }
    }

    let mut ti = 0;
    while ti < cfg.latent_t {
        let mut r = 0;
        while r < frame_rows {
            let base = (video_begin + ti * frame_rows + r) * 3;
            position[base as usize] = t_grid[ti as usize];
            position[(base + 1) as usize] = frame[(r * 2) as usize];
            position[(base + 2) as usize] = frame[(r * 2 + 1) as usize];
            r += 1;
        }
        ti += 1;
    }

    // Audio rows are channel-major over the same t counter and are pinned to the
    // extremes of the w grid (`h3_ref_pack.py:280-281 (packed_sequence_fl2va)`; upstream
    // `packed_sequence.py:209-216`).
    let mut c = 0;
    while c < cfg.audio_channel {
        let mut s = 0;
        while s < cfg.audio_t {
            let base = (audio_begin + c * cfg.audio_t + s) * 3;
            position[base as usize] = cfg.text_len as f64 + s as f64;
            s += 1;
        }
        c += 1;
    }
    let mut i = 0;
    while i < audio_rows {
        let base = (audio_begin + i) * 3 + 2;
        position[base as usize] = if i < cfg.audio_t {
            w_grid[0]
        } else {
            w_grid[w_grid.len() - 1]
        };
        i += 1;
    }

    let mut token_tags = vec![TAG_PADDING; len];
    token_tags[text_begin as usize..text_end as usize].fill(TAG_TEXT);
    token_tags[audio_begin as usize..audio_end as usize].fill(TAG_AUDIO);
    for pos in &img_pos {
        token_tags[*pos as usize] = TAG_VIDEO;
    }

    let mut document_id = vec![0_i64; len];
    document_id[video_end as usize..len].fill(1);

    PackedSequence {
        seq_len,
        input_ids,
        token_tags,
        img_pos,
        audio_pos,
        text_pos,
        update_mask,
        audio_update_mask: None,
        cu_seqlens: vec![0, used, seq_len],
        document_id,
        img_position_ids: position,
        image_mask,
        audio_mask,
    }
}

/// The ref2va block family (`BuildMiniMaxH3PackedSequenceRef2va`; twin
/// `packed_sequence_ref2va`).
///
/// The parameterized form exists for the negative-mutation harness; production
/// callers use [`packed_sequence_ref2va`].
pub fn packed_sequence_ref2va_with(cfg: &Ref2vaCfg, ops: &GridOps) -> PackedSequence {
    let mut ref_visual_rows: i64 = 0;
    let mut ref_audio_rows: i64 = 0;
    for block in cfg.ref_blocks {
        match block.kind {
            RefKind::Image => {
                assert!(
                    block.latent_h > 0 && block.latent_w > 0,
                    "minimax_h3 ref2va: image block dims"
                );
                ref_visual_rows +=
                    (block.latent_h / grid::PATCH_H) * (block.latent_w / grid::PATCH_W);
            }
            RefKind::Audio => {
                assert!(
                    block.ref_audio_t >= 0,
                    "minimax_h3 ref2va: audio block ref_audio_t"
                );
                ref_audio_rows += block.ref_audio_t * cfg.audio_channel;
            }
            RefKind::VideoAudio => {
                assert!(
                    block.latent_t > 0 && block.latent_h > 0 && block.latent_w > 0,
                    "minimax_h3 ref2va: video block dims"
                );
                ref_audio_rows += block.ref_audio_t * cfg.audio_channel;
                ref_visual_rows += block.latent_t
                    * (block.latent_h / grid::PATCH_H)
                    * (block.latent_w / grid::PATCH_W);
            }
        }
    }

    let ph = cfg.latent_h / grid::PATCH_H;
    let pw = cfg.latent_w / grid::PATCH_W;
    let frame_rows = ph * pw;
    let video_rows = cfg.latent_t * frame_rows;
    let audio_rows = cfg.audio_t * cfg.audio_channel;
    let used = cfg.text_len + ref_visual_rows + ref_audio_rows + audio_rows + video_rows;
    let seq_len = (ops.align_up)(used);
    let len = seq_len as usize;

    let mut input_ids = vec![PAD_ID; len];
    let mut image_mask = vec![0_i64; len];
    let mut audio_mask = vec![0_i64; len];
    let mut position = vec![0.0_f64; len * 3];
    let mut token_tags = vec![TAG_PADDING; len];

    let mut i = 0;
    while i < cfg.text_len {
        input_ids[i as usize] = TEXT_ID;
        token_tags[i as usize] = TAG_TEXT;
        position[(i * 3) as usize] = i as f64;
        i += 1;
    }
    let text_pos: Vec<i64> = (0..cfg.text_len).collect();

    let target_area = ((cfg.latent_h * cfg.latent_w) as f64).sqrt();
    let h_grid = (ops.axis_from_sqrt_area)(cfg.latent_h, grid::PATCH_H, target_area);
    let w_grid = (ops.axis_from_sqrt_area)(cfg.latent_w, grid::PATCH_W, target_area);
    let target_frame = (ops.frame_grid)(&h_grid, &w_grid);

    // Reference blocks are consumed in request order; each advances the temporal
    // cursor by its own span (`h3_ref_pack.py:365-366 (packed_sequence_ref2va)`; upstream
    // `packed_sequence.py:416-498`).
    let mut ref_img_pos: Vec<i64> = Vec::new();
    let mut ref_audio_pos: Vec<i64> = Vec::new();
    let mut cursor = cfg.text_len;
    let mut t_cursor = cfg.text_len as f64;
    for block in cfg.ref_blocks {
        let block_ph = block.latent_h / grid::PATCH_H;
        let block_pw = block.latent_w / grid::PATCH_W;
        let block_frame_rows = block_ph * block_pw;
        match block.kind {
            RefKind::Image => {
                let rows = block_frame_rows;
                let begin = cursor;
                let end = cursor + rows;
                cursor = end;
                let area = ((block.latent_h * block.latent_w) as f64).sqrt();
                let rh = (ops.axis_from_sqrt_area)(block.latent_h, grid::PATCH_H, area);
                let rw = (ops.axis_from_sqrt_area)(block.latent_w, grid::PATCH_W, area);
                let ref_frame = (ops.frame_grid)(&rh, &rw);
                let mut row = begin;
                while row < end {
                    input_ids[row as usize] = IMGVID_COND_ID;
                    image_mask[row as usize] = 1;
                    let base = row * 3;
                    position[base as usize] = t_cursor;
                    position[(base + 1) as usize] = ref_frame[((row - begin) * 2) as usize];
                    position[(base + 2) as usize] = ref_frame[((row - begin) * 2 + 1) as usize];
                    row += 1;
                }
                ref_img_pos.extend(begin..end);
                t_cursor += 1.0;
            }
            RefKind::Audio => {
                let rows = block.ref_audio_t * cfg.audio_channel;
                let begin = cursor;
                let end = cursor + rows;
                cursor = end;
                let mut row = begin;
                while row < end {
                    input_ids[row as usize] = AUDIO_REF_COND_ID;
                    audio_mask[row as usize] = 1;
                    row += 1;
                }
                let mut c = 0;
                while c < cfg.audio_channel {
                    let mut s = 0;
                    while s < block.ref_audio_t {
                        let base = (begin + c * block.ref_audio_t + s) * 3;
                        position[base as usize] = t_cursor + s as f64;
                        s += 1;
                    }
                    c += 1;
                }
                let mut row = 0;
                while row < rows {
                    let base = (begin + row) * 3 + 2;
                    position[base as usize] = if row < block.ref_audio_t {
                        w_grid[0]
                    } else {
                        w_grid[w_grid.len() - 1]
                    };
                    row += 1;
                }
                ref_audio_pos.extend(begin..end);
                t_cursor += block.ref_audio_t as f64;
            }
            RefKind::VideoAudio => {
                // A video-bearing block packs its audio rows immediately before
                // its video rows; both share a temporal origin and advance by
                // the LONGER span.
                let a_rows = block.ref_audio_t * cfg.audio_channel;
                let v_rows = block.latent_t * block_frame_rows;
                let a_begin = cursor;
                let a_end = cursor + a_rows;
                let v_begin = a_end;
                let v_end = a_end + v_rows;
                cursor = v_end;

                let ref_area = ((block.latent_h * block.latent_w) as f64).sqrt();
                let rv_h = (ops.axis_from_sqrt_area)(block.latent_h, grid::PATCH_H, ref_area);
                let rv_w = (ops.axis_from_sqrt_area)(block.latent_w, grid::PATCH_W, ref_area);
                let rv_frame = (ops.frame_grid)(&rv_h, &rv_w);

                let mut row = a_begin;
                while row < a_end {
                    input_ids[row as usize] = AUDIO_REF_COND_ID;
                    audio_mask[row as usize] = 1;
                    row += 1;
                }
                let mut c = 0;
                while c < cfg.audio_channel {
                    let mut s = 0;
                    while s < block.ref_audio_t {
                        let base = (a_begin + c * block.ref_audio_t + s) * 3;
                        position[base as usize] = t_cursor + s as f64;
                        s += 1;
                    }
                    c += 1;
                }
                let mut row = 0;
                while row < a_rows {
                    let base = (a_begin + row) * 3 + 2;
                    position[base as usize] = if row < block.ref_audio_t {
                        rv_w[0]
                    } else {
                        rv_w[rv_w.len() - 1]
                    };
                    row += 1;
                }
                ref_audio_pos.extend(a_begin..a_end);

                let rv_t_grid = grid::video_t_grid(block.latent_t, t_cursor);
                let mut row = v_begin;
                while row < v_end {
                    input_ids[row as usize] = IMGVID_COND_ID;
                    image_mask[row as usize] = 1;
                    row += 1;
                }
                let mut ti = 0;
                while ti < block.latent_t {
                    let mut r = 0;
                    while r < block_frame_rows {
                        let base = (v_begin + ti * block_frame_rows + r) * 3;
                        position[base as usize] = rv_t_grid[ti as usize];
                        position[(base + 1) as usize] = rv_frame[(r * 2) as usize];
                        position[(base + 2) as usize] = rv_frame[(r * 2 + 1) as usize];
                        r += 1;
                    }
                    ti += 1;
                }
                ref_img_pos.extend(v_begin..v_end);
                t_cursor += (block.ref_audio_t as f64).max((ops.video_t_span)(block.latent_t));
            }
        }
    }

    let audio_begin = cursor;
    let audio_end = cursor + audio_rows;
    let video_begin = audio_end;
    let video_end = audio_end + video_rows;

    let mut row = audio_begin;
    while row < audio_end {
        input_ids[row as usize] = AUDIO_ID;
        audio_mask[row as usize] = 1;
        row += 1;
    }
    if audio_rows > 0 {
        input_ids[audio_begin as usize] = AUDIO_FIRST_ID;
    }
    let mut row = video_begin;
    while row < video_end {
        input_ids[row as usize] = VIDEO_ID;
        image_mask[row as usize] = 1;
        row += 1;
    }
    if video_rows > 0 {
        input_ids[video_begin as usize] = VIDEO_FIRST_ID;
        input_ids[(video_end - 1) as usize] = VIDEO_LAST_ID;
    }

    let mut c = 0;
    while c < cfg.audio_channel {
        let mut s = 0;
        while s < cfg.audio_t {
            let base = (audio_begin + c * cfg.audio_t + s) * 3;
            position[base as usize] = t_cursor + s as f64;
            s += 1;
        }
        c += 1;
    }
    let mut row = 0;
    while row < audio_rows {
        let base = (audio_begin + row) * 3 + 2;
        position[base as usize] = if row < cfg.audio_t {
            w_grid[0]
        } else {
            w_grid[w_grid.len() - 1]
        };
        row += 1;
    }

    let t_grid = grid::video_t_grid(cfg.latent_t, t_cursor);
    let mut ti = 0;
    while ti < cfg.latent_t {
        let mut r = 0;
        while r < frame_rows {
            let base = (video_begin + ti * frame_rows + r) * 3;
            position[base as usize] = t_grid[ti as usize];
            position[(base + 1) as usize] = target_frame[(r * 2) as usize];
            position[(base + 2) as usize] = target_frame[(r * 2 + 1) as usize];
            r += 1;
        }
        ti += 1;
    }

    let mut img_pos = ref_img_pos;
    img_pos.extend(video_begin..video_end);
    let mut audio_pos = ref_audio_pos;
    audio_pos.extend(audio_begin..audio_end);

    let mut update_mask = vec![0_i64; img_pos.len()];
    update_mask[ref_visual_rows as usize..].fill(1);
    let mut audio_update_mask = vec![0_i64; audio_pos.len()];
    audio_update_mask[ref_audio_rows as usize..].fill(1);

    for pos in &audio_pos {
        token_tags[*pos as usize] = TAG_AUDIO;
    }
    let mut row = audio_begin;
    while row < audio_end {
        token_tags[row as usize] = TAG_AUDIO;
        row += 1;
    }
    for pos in &img_pos {
        token_tags[*pos as usize] = TAG_VIDEO;
    }

    let mut document_id = vec![0_i64; len];
    document_id[video_end as usize..len].fill(1);

    PackedSequence {
        seq_len,
        input_ids,
        token_tags,
        img_pos,
        audio_pos,
        text_pos,
        update_mask,
        audio_update_mask: Some(audio_update_mask),
        cu_seqlens: vec![0, used, seq_len],
        document_id,
        img_position_ids: position,
        image_mask,
        audio_mask,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pinned `l1.packed_sequence.fl2va` geometry (`cases.py:167 (ISOGN_GOLDENS)`, `:173-177`).
    const FL2VA: Fl2vaCfg = Fl2vaCfg {
        text_len: 7,
        latent_t: 3,
        latent_h: 4,
        latent_w: 6,
        audio_t: 5,
        audio_channel: 2,
        include_keyframe_cond: true,
        keyframe_frame_indices: &[0],
        frame_count: 9,
    };

    /// The pinned `l1.packed_sequence.fl2va_last_keyframe` geometry
    /// (`cases.py:198-200 (_producer_fl2va)`).
    const FL2VA_LAST: Fl2vaCfg = Fl2vaCfg {
        text_len: 7,
        latent_t: 16,
        latent_h: 4,
        latent_w: 6,
        audio_t: 5,
        audio_channel: 2,
        include_keyframe_cond: true,
        keyframe_frame_indices: &[-1],
        frame_count: 9,
    };

    /// The pinned `l1.packed_sequence.ref2va` blocks (case `l1.packed_sequence.ref2va`).
    const REF2VA_BLOCKS: &[RefBlock] = &[RefBlock::image(4, 4), RefBlock::video_audio(2, 2, 4, 4)];

    /// The pinned `l1.packed_sequence.ref2va_long_video_audio` block
    /// (`cases.py:272-274 (_property_fl2va_pairwise_span_is_load_bearing)`).
    const REF2VA_LONG_BLOCKS: &[RefBlock] = &[RefBlock::video_audio(2, 16, 4, 4)];

    const REF2VA: Ref2vaCfg = Ref2vaCfg {
        text_len: 5,
        latent_t: 2,
        latent_h: 4,
        latent_w: 4,
        audio_t: 3,
        audio_channel: 2,
        ref_blocks: REF2VA_BLOCKS,
    };

    const REF2VA_LONG: Ref2vaCfg = Ref2vaCfg {
        text_len: 5,
        latent_t: 2,
        latent_h: 4,
        latent_w: 4,
        audio_t: 3,
        audio_channel: 2,
        ref_blocks: REF2VA_LONG_BLOCKS,
    };

    fn bits(value: f64) -> u64 {
        value.to_bits()
    }

    #[test]
    fn fl2va_row_counts_match_the_pinned_case() {
        let packed = packed_sequence_fl2va(&FL2VA);
        // (4/2) * (6/2) = 6 frame rows; 1 keyframe -> 6 cond rows;
        // 3 * 6 = 18 target video rows; 5 * 2 = 10 audio rows;
        // used = 7 + 6 + 10 + 18 = 41 -> aligned to 64.
        assert_eq!(packed.seq_len, 64);
        assert_eq!(packed.input_ids.len(), 64);
        assert_eq!(packed.token_tags.len(), 64);
        assert_eq!(packed.img_pos.len(), 24);
        assert_eq!(packed.audio_pos.len(), 10);
        assert_eq!(packed.text_pos, (0..7).collect::<Vec<i64>>());
        assert_eq!(packed.update_mask.len(), 24);
        assert_eq!(packed.update_mask.iter().sum::<i64>(), 18);
        assert_eq!(packed.cu_seqlens, vec![0, 41, 64]);
        assert_eq!(packed.img_position_ids.len(), 64 * 3);
        assert_eq!(packed.audio_update_mask, None);
        // The condition block comes first, then audio, then target video.
        assert_eq!(packed.img_pos, (7..13).chain(23..41).collect::<Vec<i64>>());
        assert_eq!(packed.audio_pos, (13..23).collect::<Vec<i64>>());
        // Every update_mask 1 is a target video row.
        assert_eq!(
            packed.update_mask[..6].to_vec(),
            vec![0_i64; 6],
            "only the keyframe condition rows are pinned"
        );
        // The placeholder ids: text, keyframe cond, audio (first marked), video
        // (first and last marked).
        assert_eq!(packed.input_ids[0], TEXT_ID);
        assert_eq!(packed.input_ids[6], TEXT_ID);
        assert_eq!(packed.input_ids[7], IMGVID_COND_ID);
        assert_eq!(packed.input_ids[12], IMGVID_COND_ID);
        assert_eq!(packed.input_ids[13], AUDIO_FIRST_ID);
        assert_eq!(packed.input_ids[22], AUDIO_ID);
        assert_eq!(packed.input_ids[23], VIDEO_FIRST_ID);
        assert_eq!(packed.input_ids[40], VIDEO_LAST_ID);
        assert_eq!(packed.input_ids[41], PAD_ID);
        // document_id is 1 only on the padding document [41, 64).
        assert_eq!(packed.document_id.iter().sum::<i64>(), 23);
        assert_eq!(packed.document_id[40], 0);
        assert_eq!(packed.document_id[41], 1);
        // Tags: text 1, video 0, audio 2, padding -1.
        assert_eq!(packed.token_tags[0], TAG_TEXT);
        assert_eq!(packed.token_tags[7], TAG_VIDEO);
        assert_eq!(packed.token_tags[13], TAG_AUDIO);
        assert_eq!(packed.token_tags[23], TAG_VIDEO);
        assert_eq!(packed.token_tags[41], TAG_PADDING);
        // The two modalities' own masks.
        assert_eq!(packed.image_mask.iter().sum::<i64>(), 24);
        assert_eq!(packed.audio_mask.iter().sum::<i64>(), 10);
    }

    #[test]
    fn fl2va_position_grid_pins_the_first_keyframe_anchor() {
        let packed = packed_sequence_fl2va(&FL2VA);
        // Text rows are the raw index in the t column.
        assert_eq!(packed.img_position_ids[0], 0.0);
        assert_eq!(packed.img_position_ids[6 * 3], 6.0);
        // A leading keyframe is anchored at cond_t == text_len, and the target
        // video t grid starts there too (the anchor is the first frame).
        assert_eq!(packed.img_position_ids[7 * 3], 7.0);
        assert_eq!(packed.img_position_ids[23 * 3], 7.0);
        // Audio rows carry text_len + s in t and the w extremes in w.
        let w = grid::axis_from_sqrt_area(6, grid::PATCH_W, 24.0_f64.sqrt());
        assert_eq!(packed.img_position_ids[13 * 3], 7.0);
        assert_eq!(packed.img_position_ids[17 * 3], 11.0);
        // The first audio_t = 5 rows of the block pin w[0]; the rest pin w[-1].
        assert_eq!(packed.img_position_ids[13 * 3 + 2], w[0]);
        assert_eq!(packed.img_position_ids[17 * 3 + 2], w[0]);
        assert_eq!(packed.img_position_ids[18 * 3 + 2], w[w.len() - 1]);
        assert_eq!(packed.img_position_ids[22 * 3 + 2], w[w.len() - 1]);
        // Row-major (t, h, w): the frame grid repeats every frame_rows rows.
        let h = grid::axis_from_sqrt_area(4, grid::PATCH_H, 24.0_f64.sqrt());
        assert_eq!(packed.img_position_ids[23 * 3 + 1], h[0]);
        assert_eq!(packed.img_position_ids[24 * 3 + 1], h[0]);
        assert_eq!(packed.img_position_ids[24 * 3 + 2], w[1]);
    }

    #[test]
    fn fl2va_last_keyframe_anchor_is_the_pairwise_span() {
        let packed = packed_sequence_fl2va(&FL2VA_LAST);
        let pairwise = grid::temporal_position_span(16);
        let sequential = grid::video_t_span(16);
        // The two strategies really diverge at latent_t = 16.
        assert_ne!(bits(pairwise), bits(sequential));
        let cond_t = 7.0 + pairwise - grid::FRAME_RESCALE;
        // The anchor is the PAIRWISE value; the sequential one is 1 ulp away.
        assert_eq!(packed.img_position_ids[7 * 3], cond_t);
        assert_ne!(
            packed.img_position_ids[7 * 3],
            7.0 + sequential - grid::FRAME_RESCALE
        );
        // The whole condition block shares the anchor.
        for r in 0..6 {
            assert_eq!(packed.img_position_ids[(7 + r) * 3], cond_t);
        }
        // The target video grid still starts at text_len, and the last target row
        // ends at the anchor: t_grid[15] == text_len + span - FRAME_RESCALE.
        // Layout: text 0..7, keyframe cond 7..13, audio 13..23, video 23..119.
        assert_eq!(packed.seq_len, 128);
        assert_eq!(packed.img_pos.len(), 102);
        assert_eq!(packed.img_position_ids[23 * 3], 7.0);
        let t_grid = grid::video_t_grid(16, 7.0);
        assert_eq!(packed.img_position_ids[(23 + 15 * 6) * 3], t_grid[15]);
        // The target grid's last frame is accumulated SEQUENTIALLY and the anchor
        // is the PAIRWISE formula: at latent_t = 16 the two are 1 ulp apart, so
        // the last target frame does NOT sit exactly on the last-keyframe anchor.
        assert_ne!(t_grid[15], cond_t);
        assert_eq!(bits(t_grid[15] - cond_t), bits(sequential - pairwise));
    }

    #[test]
    fn fl2va_without_a_keyframe_condition_has_no_condition_rows() {
        let cfg = Fl2vaCfg {
            include_keyframe_cond: false,
            keyframe_frame_indices: &[],
            ..FL2VA
        };
        let packed = packed_sequence_fl2va(&cfg);
        // 7 + 0 + 10 + 18 = 35 -> 64; no IMGVID_COND_ID row, no pinned row.
        assert_eq!(packed.seq_len, 64);
        assert_eq!(packed.cu_seqlens, vec![0, 35, 64]);
        assert!(packed.input_ids.iter().all(|id| *id != IMGVID_COND_ID));
        assert_eq!(packed.img_pos.len(), 18);
        assert_eq!(packed.update_mask.iter().sum::<i64>(), 18);
        assert_eq!(packed.img_position_ids[7 * 3], 7.0);
    }

    #[test]
    #[should_panic(expected = "keyframe cond requires keyframe_frame_indices")]
    fn fl2va_rejects_an_empty_keyframe_list_with_the_flag_on() {
        let cfg = Fl2vaCfg {
            keyframe_frame_indices: &[],
            ..FL2VA
        };
        let _ = packed_sequence_fl2va(&cfg);
    }

    #[test]
    #[should_panic(expected = "must be {0}, {-1} or {0,-1}")]
    fn fl2va_rejects_an_interior_keyframe() {
        let cfg = Fl2vaCfg {
            keyframe_frame_indices: &[3],
            ..FL2VA
        };
        let _ = packed_sequence_fl2va(&cfg);
    }

    #[test]
    #[should_panic(expected = "must be empty without keyframe cond")]
    fn fl2va_rejects_keyframes_with_the_flag_off() {
        let cfg = Fl2vaCfg {
            include_keyframe_cond: false,
            ..FL2VA
        };
        let _ = packed_sequence_fl2va(&cfg);
    }

    #[test]
    #[should_panic(expected = "frame_count required with keyframes")]
    fn fl2va_rejects_a_missing_frame_count() {
        let cfg = Fl2vaCfg {
            frame_count: 0,
            ..FL2VA
        };
        let _ = packed_sequence_fl2va(&cfg);
    }

    #[test]
    fn ref2va_row_counts_match_the_pinned_cases() {
        let packed = packed_sequence_ref2va(&REF2VA);
        // image(4x4) = 4 rows; video_audio(ref_audio_t=2, latent_t=2, 4x4) =
        // 4 audio rows + 8 video rows; target audio 3*2 = 6; target video
        // 2 * 4 = 8; used = 5 + 4 + 4 + 8 + 6 + 8 = 35 -> 64.
        assert_eq!(packed.seq_len, 64);
        assert_eq!(packed.cu_seqlens, vec![0, 35, 64]);
        assert_eq!(packed.img_pos, {
            let mut want: Vec<i64> = (5..9).collect();
            want.extend(13..21);
            want.extend(27..35);
            want
        });
        assert_eq!(packed.audio_pos, {
            let mut want: Vec<i64> = (9..13).collect();
            want.extend(21..27);
            want
        });
        assert_eq!(packed.update_mask[..12].to_vec(), vec![0_i64; 12]);
        assert_eq!(packed.update_mask[12..].to_vec(), vec![1_i64; 8]);
        assert_eq!(
            packed.audio_update_mask.as_deref(),
            Some([vec![0_i64; 4], vec![1_i64; 6]].concat().as_slice())
        );
        assert_eq!(packed.document_id.iter().sum::<i64>(), 64 - 35);
        assert_eq!(packed.token_tags[5], TAG_VIDEO);
        assert_eq!(packed.token_tags[9], TAG_AUDIO);
        assert_eq!(packed.token_tags[13], TAG_VIDEO);
        assert_eq!(packed.token_tags[21], TAG_AUDIO);
        assert_eq!(packed.token_tags[27], TAG_VIDEO);
        assert_eq!(packed.input_ids[5], IMGVID_COND_ID);
        assert_eq!(packed.input_ids[9], AUDIO_REF_COND_ID);
        assert_eq!(packed.input_ids[13], IMGVID_COND_ID);
        assert_eq!(packed.input_ids[21], AUDIO_FIRST_ID);
        assert_eq!(packed.input_ids[27], VIDEO_FIRST_ID);
        assert_eq!(packed.input_ids[34], VIDEO_LAST_ID);

        let long = packed_sequence_ref2va(&REF2VA_LONG);
        // video_audio(ref_audio_t=2, latent_t=16, 4x4) = 4 + 64 = 68 rows;
        // used = 5 + 68 + 6 + 8 = 87 -> 128.
        assert_eq!(long.seq_len, 128);
        assert_eq!(long.cu_seqlens, vec![0, 87, 128]);
        assert_eq!(long.img_pos.len(), 72);
        assert_eq!(long.audio_pos.len(), 10);
        assert_eq!(long.update_mask[..64].to_vec(), vec![0_i64; 64]);
        assert_eq!(long.update_mask[64..].to_vec(), vec![1_i64; 8]);
        assert_eq!(
            long.audio_update_mask.as_deref(),
            Some([vec![0_i64; 4], vec![1_i64; 6]].concat().as_slice())
        );
    }

    /// The block-order fact: inside a `video_audio` block the AUDIO rows sit
    /// immediately before the VIDEO rows, and the block's video rows follow the
    /// preceding blocks. Reversing the request order is a different layout.
    #[test]
    fn ref2va_video_audio_block_packs_audio_immediately_before_video() {
        let packed = packed_sequence_ref2va(&REF2VA);
        // Rows 9..13 are the block's audio, 13..21 its video.
        for row in 9..13 {
            assert_eq!(packed.input_ids[row], AUDIO_REF_COND_ID);
            assert_eq!(packed.audio_mask[row], 1);
            assert_eq!(packed.image_mask[row], 0);
            assert_eq!(packed.img_position_ids[row * 3 + 1], 0.0);
        }
        for row in 13..21 {
            assert_eq!(packed.input_ids[row], IMGVID_COND_ID);
            assert_eq!(packed.image_mask[row], 1);
            assert_eq!(packed.audio_mask[row], 0);
        }
        // img_pos lists the block's VIDEO rows (not its audio rows) at the
        // position of the block in request order.
        assert_eq!(&packed.img_pos[4..12], &(13..21).collect::<Vec<i64>>()[..]);
        assert_eq!(&packed.audio_pos[..4], &(9..13).collect::<Vec<i64>>()[..]);

        // The reversed request is a different row order: the same row count,
        // different img_pos / audio_pos.
        let reversed = Ref2vaCfg {
            ref_blocks: &[RefBlock::video_audio(2, 2, 4, 4), RefBlock::image(4, 4)],
            ..REF2VA
        };
        let swapped = packed_sequence_ref2va(&reversed);
        assert_eq!(swapped.seq_len, packed.seq_len);
        assert_ne!(swapped.img_pos, packed.img_pos);
        assert_ne!(swapped.audio_pos, packed.audio_pos);
        assert_ne!(swapped.img_position_ids, packed.img_position_ids);
    }

    /// The cursor rule: a `video_audio` block advances the temporal cursor by
    /// `max(ref_audio_t, VideoTSpan(latent_t))` -- the SEQUENTIAL span, which is
    /// what the target rows inherit.
    #[test]
    fn ref2va_cursor_advances_by_the_longer_sequential_span() {
        let packed = packed_sequence_ref2va(&REF2VA);
        let span2 = grid::video_t_span(2);
        // 5 (text) + 1 (image block) + span(2) = the target temporal origin; the
        // block's own ref_audio_t = 2 is shorter, so the span wins.
        assert!(span2 > 2.0);
        let target_t = 5.0 + 1.0 + span2;
        let audio_begin = 21;
        let video_begin = 27;
        assert_eq!(packed.img_position_ids[audio_begin * 3], target_t);
        assert_eq!(packed.img_position_ids[video_begin * 3], target_t);

        let long = packed_sequence_ref2va(&REF2VA_LONG);
        let sequential = grid::video_t_span(16);
        let pairwise = grid::temporal_position_span(16);
        // The two strategies disagree at latent_t = 16, and the cursor uses the
        // SEQUENTIAL one, so the pairwise substitution moves the target origin.
        assert_ne!(bits(sequential), bits(pairwise));
        let long_origin = 5.0 + sequential;
        assert_eq!(long.img_position_ids[73 * 3], long_origin);
        assert_eq!(long.img_position_ids[79 * 3], long_origin);
        assert_ne!(long_origin, 5.0 + pairwise);

        let wrong = GridOps {
            video_t_span: grid::temporal_position_span,
            ..GridOps::REFERENCE
        };
        let mutated = packed_sequence_ref2va_with(&REF2VA_LONG, &wrong);
        assert_ne!(mutated, long);
        assert_eq!(mutated.img_position_ids[79 * 3], 5.0 + pairwise);
    }

    /// The `GridOps` seam is load-bearing: substituting the document alignment
    /// moves the integer layout keys and the grid length, and nothing else.
    #[test]
    fn substituting_the_alignment_moves_the_integer_layout_keys() {
        let wrong = GridOps {
            align_up: |used| used,
            ..GridOps::REFERENCE
        };
        let packed = packed_sequence_fl2va(&FL2VA);
        let mutated = packed_sequence_fl2va_with(&FL2VA, &wrong);
        assert_eq!(packed.seq_len, 64);
        assert_eq!(mutated.seq_len, 41);
        assert_eq!(mutated.input_ids.len(), 41);
        assert_eq!(mutated.cu_seqlens, vec![0, 41, 41]);
        assert_eq!(mutated.img_position_ids.len(), 41 * 3);
        // The used rows themselves are untouched.
        assert_eq!(mutated.img_pos, packed.img_pos);
        assert_eq!(mutated.audio_pos, packed.audio_pos);
        assert_eq!(mutated.update_mask, packed.update_mask);
        assert_eq!(
            mutated.img_position_ids[..41 * 3],
            packed.img_position_ids[..41 * 3]
        );
    }

    #[test]
    #[should_panic(expected = "image block dims")]
    fn ref2va_rejects_an_empty_image_block() {
        let cfg = Ref2vaCfg {
            ref_blocks: &[RefBlock::image(0, 4)],
            ..REF2VA
        };
        let _ = packed_sequence_ref2va(&cfg);
    }

    #[test]
    #[should_panic(expected = "video block dims")]
    fn ref2va_rejects_an_empty_video_block() {
        let cfg = Ref2vaCfg {
            ref_blocks: &[RefBlock::video_audio(1, 0, 4, 4)],
            ..REF2VA
        };
        let _ = packed_sequence_ref2va(&cfg);
    }

    /// An audio-only block is supported by the reference even though no L1 case
    /// pins one; it advances the cursor by its own length and adds no visual row.
    #[test]
    fn ref2va_audio_only_block_advances_the_cursor_by_its_own_length() {
        let cfg = Ref2vaCfg {
            ref_blocks: &[RefBlock::image(4, 4), RefBlock::audio(3)],
            ..REF2VA
        };
        let packed = packed_sequence_ref2va(&cfg);
        // 5 + 4 + 6 + 6 + 8 = 29 -> 64.
        assert_eq!(packed.seq_len, 64);
        assert_eq!(packed.cu_seqlens, vec![0, 29, 64]);
        assert_eq!(packed.img_pos.len(), 12);
        assert_eq!(packed.audio_pos.len(), 12);
        // The target video origin is text_len + 1 (image block) + 3 (audio block).
        let video_begin = 21;
        assert_eq!(packed.img_position_ids[video_begin * 3], 9.0);
    }
}
