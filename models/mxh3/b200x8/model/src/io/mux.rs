//! Video-frame serialization and the MP4 mux command line.
//!
//! Ported from the vendored upstream `scripts/mxh3/upstream/cpp/minimax_h3_mux.cpp`
//! (slice P4.2-c6, domain D8):
//!
//! * [`write_ppm_frame`] mirrors `MiniMaxH3WritePpmFrame` (`:35-58`): one frame of a
//!   planar `[C, T, H, W]` f32 tensor as binary PPM (P6, 8-bit RGB, values clamped
//!   from [-1, 1]).
//! * [`build_mp4_mux_args`] mirrors `MiniMaxH3BuildMp4MuxArgs` (`:66-90`): pure
//!   argv assembly, mirroring upstream's container choice (H.264 yuv420p + AAC,
//!   `+faststart`).
//!
//! This module NEVER spawns a process. The split is a ratified project decision
//! (`minimax_h3_mux.cpp:17-19`): the library produces artifacts and the argv, and
//! the caller performs the invocation.

/// Planar frame-buffer geometry (`minimax_h3.h`, `MiniMaxH3VideoFrameShape`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoFrameShape {
    pub channels: usize,
    pub t: usize,
    pub h: usize,
    pub w: usize,
}

/// The mux invocation request (`minimax_h3.h`, `MiniMaxH3MuxRequest`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MuxRequest {
    /// printf-style frame path, e.g. `/out/frame_%06d.ppm`.
    pub frame_pattern: String,
    /// Destination container path.
    pub output_path: String,
    /// Optional WAV path; empty means video-only.
    pub audio_path: String,
    pub fps: u32,
    pub crf: u32,
}

/// Serialize one video frame as a binary PPM (P6) image.
pub fn write_ppm_frame(
    frames: &[f32],
    shape: &VideoFrameShape,
    frame_index: usize,
) -> Result<Vec<u8>, String> {
    if shape.channels != 3 {
        return Err(format!(
            "write_ppm_frame: expected 3 (RGB) channels, got {}",
            shape.channels
        ));
    }
    if frame_index >= shape.t {
        return Err(format!(
            "write_ppm_frame: frame index {frame_index} out of range (t = {})",
            shape.t
        ));
    }
    let plane = shape
        .h
        .checked_mul(shape.w)
        .ok_or_else(|| "write_ppm_frame: h x w overflows".to_string())?;
    let expected = shape
        .channels
        .checked_mul(shape.t)
        .and_then(|n| n.checked_mul(plane))
        .ok_or_else(|| "write_ppm_frame: frame buffer size overflows".to_string())?;
    if frames.len() != expected {
        return Err(format!(
            "write_ppm_frame: {} values do not match the shape {expected}",
            frames.len()
        ));
    }

    let mut out = format!("P6\n{} {}\n255\n", shape.w, shape.h).into_bytes();
    out.reserve(plane * 3);
    for y in 0..shape.h {
        for x in 0..shape.w {
            for c in 0..3usize {
                let index = (c * shape.t + frame_index) * plane + y * shape.w + x;
                // The VAE emits roughly [-1, 1]; map to [0, 255] and clamp
                // (`mux.cpp:50-53`, computed in f64 like upstream's double).
                let value = (frames[index] as f64).clamp(-1.0, 1.0);
                let byte = ((value + 1.0) * 0.5 * 255.0).round();
                out.push(byte.clamp(0.0, 255.0) as u8);
            }
        }
    }
    Ok(out)
}

/// Build the argv the caller runs to mux frames + audio into MP4.
pub fn build_mp4_mux_args(request: &MuxRequest) -> Result<Vec<String>, String> {
    if request.frame_pattern.is_empty() {
        return Err("build_mp4_mux_args: frame_pattern is required".to_string());
    }
    if request.output_path.is_empty() {
        return Err("build_mp4_mux_args: output_path is required".to_string());
    }
    if request.fps == 0 {
        return Err("build_mp4_mux_args: fps must be positive".to_string());
    }

    let mut argv: Vec<String> = vec![
        "ffmpeg".to_string(),
        "-y".to_string(),
        "-loglevel".to_string(),
        "error".to_string(),
        "-framerate".to_string(),
        request.fps.to_string(),
        "-i".to_string(),
        request.frame_pattern.clone(),
    ];
    if !request.audio_path.is_empty() {
        argv.push("-i".to_string());
        argv.push(request.audio_path.clone());
    }
    argv.extend(
        ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf"]
            .iter()
            .map(|s| s.to_string()),
    );
    argv.push(request.crf.to_string());
    if !request.audio_path.is_empty() {
        argv.extend(
            // Stop at the shorter stream so trailing silence or video never leaks
            // in (`mux.cpp:84-85`).
            ["-c:a", "aac", "-b:a", "192k", "-shortest"]
                .iter()
                .map(|s| s.to_string()),
        );
    }
    argv.push("-movflags".to_string());
    argv.push("+faststart".to_string());
    argv.push(request.output_path.clone());
    Ok(argv)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `[C, T, H, W] = [3, 1, 1, 2]`: two pixels, three channels. The hand-derived
    /// bytes below come from `lround((clamp(v) + 1) * 0.5 * 255)`.
    fn two_pixel_frame() -> Vec<f32> {
        vec![-1.0, 0.0, 0.5, 1.0, -0.5, 2.0]
    }

    #[test]
    fn write_ppm_frame_header_and_pixels_match_the_hand_derived_bytes() {
        let shape = VideoFrameShape {
            channels: 3,
            t: 1,
            h: 1,
            w: 2,
        };
        let bytes = write_ppm_frame(&two_pixel_frame(), &shape, 0).expect("ppm");
        assert_eq!(&bytes[..11], b"P6\n2 1\n255\n");
        assert_eq!(&bytes[11..], &[0u8, 191, 64, 128, 255, 255]);
    }

    #[test]
    fn write_ppm_frame_indexes_channels_by_plane_and_honours_the_frame_index() {
        // [3, 2, 1, 1]: channel c of frame t sits at (c * t + frame) * plane.
        let shape = VideoFrameShape {
            channels: 3,
            t: 2,
            h: 1,
            w: 1,
        };
        let frames = vec![
            1.0, 0.0, // channel 0, frames 0 and 1
            0.0, 1.0, // channel 1
            0.0, 1.0, // channel 2
        ];
        // Frame 1 reads the second entry of every channel: (0.0+1)*0.5*255 = 128,
        // then two 255s.
        let bytes = write_ppm_frame(&frames, &shape, 1).expect("ppm");
        assert_eq!(&bytes[11..], &[128u8, 255, 255]);
        // Frame 0 reads the first: 255, 128, 128.
        let bytes = write_ppm_frame(&frames, &shape, 0).expect("ppm");
        assert_eq!(&bytes[11..], &[255u8, 128, 128]);
    }

    #[test]
    fn write_ppm_frame_rejects_wrong_shape_and_out_of_range_requests() {
        let shape = VideoFrameShape {
            channels: 3,
            t: 1,
            h: 1,
            w: 2,
        };
        let frames = two_pixel_frame();
        let error = write_ppm_frame(&frames, &shape, 1).expect_err("index");
        assert!(error.contains("out of range"), "{error}");
        let rgbx = VideoFrameShape {
            channels: 4,
            ..shape
        };
        let error = write_ppm_frame(&frames, &rgbx, 0).expect_err("channels");
        assert!(error.contains("expected 3 (RGB) channels"), "{error}");
        let error = write_ppm_frame(&frames[..5], &shape, 0).expect_err("size");
        assert!(error.contains("do not match the shape"), "{error}");
    }

    fn base_request() -> MuxRequest {
        MuxRequest {
            frame_pattern: "/out/frame_%06d.ppm".to_string(),
            output_path: "/out/clip.mp4".to_string(),
            audio_path: String::new(),
            fps: 24,
            crf: 18,
        }
    }

    #[test]
    fn build_mp4_mux_args_without_audio_is_exactly_upstream_order() {
        let argv = build_mp4_mux_args(&base_request()).expect("argv");
        assert_eq!(
            argv,
            vec![
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                "24",
                "-i",
                "/out/frame_%06d.ppm",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                "-movflags",
                "+faststart",
                "/out/clip.mp4",
            ]
        );
    }

    #[test]
    fn build_mp4_mux_args_with_audio_adds_the_shortest_guard() {
        let request = MuxRequest {
            audio_path: "/out/clip.wav".to_string(),
            ..base_request()
        };
        let argv = build_mp4_mux_args(&request).expect("argv");
        assert_eq!(
            argv,
            vec![
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                "24",
                "-i",
                "/out/frame_%06d.ppm",
                "-i",
                "/out/clip.wav",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                "-movflags",
                "+faststart",
                "/out/clip.mp4",
            ]
        );
        // The audio codec group must precede the container flags, and `-shortest`
        // must be present or a shorter stream silently pads the output.
        let shortest = argv
            .iter()
            .position(|a| a == "-shortest")
            .expect("-shortest");
        let faststart = argv
            .iter()
            .position(|a| a == "+faststart")
            .expect("+faststart");
        assert!(shortest < faststart);
    }

    #[test]
    fn build_mp4_mux_args_rejects_incomplete_requests() {
        let mut request = base_request();
        request.frame_pattern.clear();
        let error = build_mp4_mux_args(&request).expect_err("pattern");
        assert!(error.contains("frame_pattern is required"), "{error}");
        let mut request = base_request();
        request.output_path.clear();
        let error = build_mp4_mux_args(&request).expect_err("output");
        assert!(error.contains("output_path is required"), "{error}");
        let mut request = base_request();
        request.fps = 0;
        let error = build_mp4_mux_args(&request).expect_err("fps");
        assert!(error.contains("fps must be positive"), "{error}");
    }
}
