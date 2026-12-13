//! R1 S3b-3: the MiniMax-H3 decode stage end to end, from the denoised latents to the outputs SGLang
//! 0.5.23 hands on (minimax_h3 `decoding.py` forward with EncodeWhileDecoding):
//!   latents         `_reverse_normalize_latents`: latents * std.view(1, C, ..) + mean.view(1, C, ..), mul
//!                   then add (two rounded ops; mean / std are config.json values as float32 tensors)
//!   audio           AudioDecoder (sgl_audio) -> waveform [2, 1, L] = output [1, 2, L] (same bytes)
//!   video           VideoVae::decode_video (sgl_vae); each write_part hand-over is split into chunks of
//!                   max(1, (256 MiB / 4) / (3 * H * W * 4)) frames, each chunk goes through
//!                   processor.revert_tensor (SGLang denorm_clamp kernel) and CudaVideoEncoder.write's uint8
//!                   conversion ((x * 255).clamp_(0, 255).to(uint8).permute(1, 2, 3, 0)) -> MP4 encoder input
//! English-only code.

use mxh3_kernels::sgl::{dec, DevPtr};

/// encode_while_decoding._STREAMED_VIDEO_QUEUE_BYTES
pub const STREAMED_VIDEO_QUEUE_BYTES: i64 = 256 * 1024 * 1024;

/// EncodeWhileDecoding.__call__: the (start, count) frame chunks of the f32 hand-overs `writes`.
pub fn finish_chunks(writes: &[i64], h: i64, w: i64) -> Vec<(i64, i64)> {
    let per = ((STREAMED_VIDEO_QUEUE_BYTES / 4) / (3 * h * w * 4)).max(1);
    let mut out = Vec::new();
    let mut start = 0;
    for &n in writes {
        let mut done = 0;
        while done < n {
            let c = per.min(n - done);
            out.push((start + done, c));
            done += c;
        }
        start += n;
    }
    out
}

/// `_reverse_normalize_latents`: `out` = x * std[c] + mean[c] over [batch, channels, inner] (contiguous),
/// as two ATen ops (mul, then add), so each result is rounded twice exactly as SGLang's.
#[allow(clippy::too_many_arguments)]
pub fn reverse_normalize(s: DevPtr, out: DevPtr, x: DevPtr, std_dev: DevPtr, mean: DevPtr, batch: i64, channels: i64,
                         inner: i64) -> Result<(), String> {
    let total = batch * channels * inner;
    dec::mul_channel(s, out, x, std_dev, total, channels, inner)?;
    dec::add_channel(s, out, out, mean, total, channels, inner)
}

/// CudaVideoEncoder.write on a contiguous [1, 3, n, h, w] chunk -> `out` [n, h, w, 3] u8 (rgb24 frames).
pub fn frames_u8(s: DevPtr, out: DevPtr, chunk: DevPtr, n: i64, h: i64, w: i64) -> Result<(), String> {
    dec::frames_u8(s, out, chunk, n, h, w, (n * h * w, h * w, w))
}

/// denoising.py `_publish_full_loop_outputs` -> `minimax_h3_unpatchify_video_tokens`: target rows
/// [t * h * w, c * 1 * 2 * 2] -> latents [1, c, t, 2h, 2w] (reshape, einsum "nthwcrpq->nctrhpwq",
/// reshape, contiguous: one data-movement copy).
pub fn unpatchify_video(s: DevPtr, out: DevPtr, rows: DevPtr, c: i64, t: i64, h: i64, w: i64) -> Result<(), String> {
    let row = c * 4;
    dec::permute_copy_f32(s, out, rows, &[c, t, h, 2, w, 2], &[4, h * w * row, w * row, 2, row, 1])
}

/// `minimax_h3_unpack_audio_tokens`: rows [channels * t, dim] -> [channels, dim, t]
/// (reshape(channels, t, dim).permute(0, 2, 1).contiguous()).
pub fn unpack_audio(s: DevPtr, out: DevPtr, rows: DevPtr, channels: i64, t: i64, dim: i64) -> Result<(), String> {
    dec::permute_copy_f32(s, out, rows, &[channels, dim, t], &[t * dim, 1, dim])
}

/// CudaVideoEncoder.open's audio: `_normalize_audio_to_numpy(waveform[0])` ([C, L] -> clamp(-1, 1) ->
/// [L, C]) written by scipy.io.wavfile.write as IEEE-float WAV (fmt chunk of 18 bytes, fact chunk).
/// `wave` holds [C, L] f32.
pub fn wav_f32(wave: &[f32], channels: usize, sample_rate: u32) -> Vec<u8> {
    let len = wave.len() / channels;
    let data = (len * channels * 4) as u32;
    let mut out = Vec::with_capacity(58 + data as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(4 + 26 + 12 + 8 + data).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&18u32.to_le_bytes());
    out.extend_from_slice(&3u16.to_le_bytes()); // WAVE_FORMAT_IEEE_FLOAT
    out.extend_from_slice(&(channels as u16).to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * channels as u32 * 4).to_le_bytes());
    out.extend_from_slice(&(channels as u16 * 4).to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // cbSize
    out.extend_from_slice(b"fact");
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&(len as u32).to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data.to_le_bytes());
    for i in 0..len {
        for c in 0..channels {
            out.extend_from_slice(&wave[c * len + i].clamp(-1.0, 1.0).to_le_bytes());
        }
    }
    out
}

/// `_x264_auto_thread_count` (SGLang 0.5.23 entrypoints/utils.py): x264's auto frame-thread count, which
/// SGLang passes as `-threads`: min(1.5 x the caller's allowed CPUs, macroblock rows / 2, 128). x264's
/// output depends on its thread count, so this must be SGLang's number for every height.
pub fn x264_auto_thread_count(height: i64, cpu_count: usize) -> i64 {
    let cpu_limit = ((cpu_count as i64) * 3 / 2).max(1);
    let macroblock_rows = ((height + 15) / 16).max(1);
    let row_limit = (macroblock_rows / 2).max(1);
    cpu_limit.min(row_limit).min(128)
}

/// `os.sched_getaffinity(0)` of the calling thread (the thread that spawns ffmpeg, like SGLang's worker),
/// falling back to the available parallelism as Python falls back to `os.cpu_count()`.
pub fn affinity_cpu_count() -> usize {
    extern "C" {
        fn sched_getaffinity(pid: i32, size: usize, mask: *mut u64) -> i32;
    }
    let mut mask = [0u64; 1024 / 64];
    if unsafe { sched_getaffinity(0, std::mem::size_of_val(&mask), mask.as_mut_ptr()) } == 0 {
        return mask.iter().map(|w| w.count_ones() as usize).sum::<usize>().max(1);
    }
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// `X264_PRESETS` (SGLang 0.5.23 configs/sample/sampling_params.py), in SGLang's order (its error text lists them).
pub const X264_PRESETS: [&str; 10] =
    ["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow", "placebo"];
/// `X264_PRESET` (entrypoints/utils.py): the preset when the request gives none.
pub const DEFAULT_X264_PRESET: &str = "fast";

/// A request's x264 settings: SGLang's `output_compression` (after the `output_quality` mapping) and preset.
#[derive(Clone, Debug, PartialEq)]
pub struct Encode {
    pub compression: Option<i64>,
    pub preset: Option<String>,
}

impl Default for Encode {
    /// The video API's default: `output_quality="default"` -> compression 50 (crf 25), preset `fast`.
    fn default() -> Self {
        Encode { compression: Some(50), preset: None }
    }
}

impl Encode {
    /// `CudaVideoEncoder.open`: quality = compression / 10 (5 when None); the streamed encoder takes only
    /// 1 <= quality <= 10, and then crf = int((1 - quality / 10.0) * 51). None outside that range: SGLang's
    /// fallback save path then fails the job ("video quality must be between 1 and 10", R3-G346-PLAN 9.2).
    pub fn crf(&self) -> Option<i64> {
        let quality = match self.compression {
            Some(c) => c as f64 / 10.0,
            None => 5.0,
        };
        if !(1.0..=10.0).contains(&quality) {
            return None;
        }
        Some(((1.0 - quality / 10.0) * 51.0) as i64)
    }

    pub fn preset(&self) -> &str {
        self.preset.as_deref().unwrap_or(DEFAULT_X264_PRESET)
    }
}

/// `_cuda_video_ffmpeg_command` (SGLang 0.5.23, imageio-ffmpeg v4.2.2) for rgb24 frames on stdin, AAC audio from
/// `wav`; `preset` / `crf` from [`Encode`]; `threads` = `x264_auto_thread_count`. A side that is not a multiple
/// of 16 gets SGLang's scale filter up to the next multiple.
#[allow(clippy::too_many_arguments)]
pub fn ffmpeg_args(out: &str, wav: Option<&str>, width: i64, height: i64, fps: i64, threads: i64, preset: &str,
                   crf: i64) -> Vec<String> {
    let mut v: Vec<String> = ["-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", &format!("{width}x{height}"),
                              "-pix_fmt", "rgb24", "-r", &format!("{fps}.00"), "-i", "pipe:0"]
        .iter().map(|x| x.to_string()).collect();
    // H3 always has audio; the -an branch is SGLang's command for a video without it (R3 G6 C1 compares both)
    match wav {
        Some(w) => v.extend(["-i".to_string(), w.to_string()]),
        None => v.push("-an".into()),
    }
    for x in ["-vcodec", "libx264", "-preset", preset, "-pix_fmt", "yuv420p", "-crf", &crf.to_string()] {
        v.push(x.to_string());
    }
    let up = |x: i64| if x % 16 == 0 { x } else { x + 16 - x % 16 };
    if width % 16 != 0 || height % 16 != 0 {
        v.push("-vf".into());
        v.push(format!("scale={}:{}", up(width), up(height)));
    }
    v.extend(["-threads".to_string(), threads.to_string()]);
    if wav.is_some() {
        for x in ["-acodec", "aac", "-map", "0:v:0", "-map", "1:a:0"] {
            v.push(x.to_string());
        }
    }
    for x in ["-v", "warning", out] {
        v.push(x.to_string());
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_header_matches_scipy() {
        // the first 0x3a bytes of scipy.io.wavfile.write(path, 32000, float32 [165600, 2])
        let want: [u8; 58] = [
            0x52, 0x49, 0x46, 0x46, 0x32, 0x37, 0x14, 0x00, 0x57, 0x41, 0x56, 0x45, 0x66, 0x6d, 0x74, 0x20,
            0x12, 0x00, 0x00, 0x00, 0x03, 0x00, 0x02, 0x00, 0x00, 0x7d, 0x00, 0x00, 0x00, 0xe8, 0x03, 0x00,
            0x08, 0x00, 0x20, 0x00, 0x00, 0x00, 0x66, 0x61, 0x63, 0x74, 0x04, 0x00, 0x00, 0x00, 0xe0, 0x86,
            0x02, 0x00, 0x64, 0x61, 0x74, 0x61, 0x00, 0x37, 0x14, 0x00,
        ];
        let wave = vec![0.5f32; 2 * 165600];
        let got = wav_f32(&wave, 2, 32000);
        assert_eq!(&got[..58], &want[..]);
        assert_eq!(got.len(), 1324858);
    }

    #[test]
    fn wav_interleaves_and_clamps() {
        let got = wav_f32(&[0.25, 2.0, -3.0, -0.5], 2, 32000);
        let s: Vec<f32> = got[58..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(s, vec![0.25, -1.0, 1.0, -0.5]);
    }

    #[test]
    fn ffmpeg_command_is_sglangs() {
        let a = ffmpeg_args("/x/out.mp4", Some("/x/a.wav"), 1344, 768, 24, 24, "fast", 25).join(" ");
        assert_eq!(a, "-y -f rawvideo -vcodec rawvideo -s 1344x768 -pix_fmt rgb24 -r 24.00 -i pipe:0 -i /x/a.wav \
-vcodec libx264 -preset fast -pix_fmt yuv420p -crf 25 -threads 24 -acodec aac -map 0:v:0 -map 1:a:0 -v warning /x/out.mp4");
        let b = ffmpeg_args("/x/out.mp4", Some("/x/a.wav"), 1000, 600, 24, 18, "veryslow", 0).join(" ");
        assert!(b.contains("-preset veryslow -pix_fmt yuv420p -crf 0 -vf scale=1008:608 -threads 18 -acodec"), "{b}");
        let c = ffmpeg_args("/x/out.mp4", None, 512, 512, 24, 16, "fast", 25).join(" ");
        assert_eq!(c, "-y -f rawvideo -vcodec rawvideo -s 512x512 -pix_fmt rgb24 -r 24.00 -i pipe:0 -an -vcodec libx264 \
-preset fast -pix_fmt yuv420p -crf 25 -threads 16 -v warning /x/out.mp4");
    }

    /// SGLang's crf for each compression (python: int((1 - c / 10 / 10.0) * 51)), and the output_quality
    /// names' compressions (maximum 100, high 90, medium 55, low 35, default 50).
    #[test]
    fn crf_is_sglangs() {
        let crf = |c: Option<i64>| Encode { compression: c, preset: None }.crf();
        for (c, want) in [(100, 0), (90, 5), (55, 22), (35, 33), (50, 25), (73, 13), (10, 45)] {
            assert_eq!(crf(Some(c)), Some(want), "compression {c}");
        }
        assert_eq!(crf(None), Some(25));
        for c in [-10, 0, 5, 9, 101, 150] {
            assert_eq!(crf(Some(c)), None, "compression {c}");
        }
        assert_eq!(Encode::default().crf(), Some(25));
        assert_eq!(Encode::default().preset(), "fast");
    }

    /// The `threads=` SGLang's x264 wrote into the MP4s of K2 / H0 (SEI user data), per height; SGLang's
    /// worker had more than enough CPUs, so the row limit decides.
    #[test]
    fn x264_threads_are_sglangs() {
        for (h, want) in [(256, 8), (288, 9), (512, 16), (672, 21), (768, 24), (1024, 32), (1344, 42)] {
            assert_eq!(x264_auto_thread_count(h, 64), want, "height {h}");
        }
        assert_eq!(x264_auto_thread_count(1344, 16), 24); // the CPU limit
        assert_eq!(x264_auto_thread_count(8000, 1000), 128);
        assert!(affinity_cpu_count() >= 1);
    }

    #[test]
    fn chunks_of_the_124_frame_video() {
        let writes = crate::sgl_vae::temporal_writes(37).unwrap();
        let c = finish_chunks(&writes, 768, 1344);
        assert_eq!(c.len(), 29);
        assert_eq!(&c[..5], &[(0, 5), (5, 5), (10, 5), (15, 2), (17, 5)]);
        assert_eq!(c[7], (32, 2));
        assert_eq!(c[28], (119, 5));
        assert_eq!(c.iter().map(|x| x.1).sum::<i64>(), 124);
    }
}
