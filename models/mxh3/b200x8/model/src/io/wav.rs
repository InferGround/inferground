//! RIFF/WAVE serialization of a decoded waveform.
//!
//! Ported from the vendored upstream `scripts/mxh3/upstream/cpp/minimax_h3_wav.cpp`
//! (slice P4.2-c6, domain D8):
//!
//! * [`write_wav`] mirrors `MiniMaxH3WriteWav` (`:39-79`): a canonical 44-byte
//!   header, CHANNEL-MAJOR input turned INTERLEAVED, values clamped to [-1, 1] and
//!   scaled by 32767 with round-half-away-from-zero (so +1.0 and -1.0 hit the
//!   extremes and -32768 is never produced).
//! * [`read_wav`] mirrors `MiniMaxH3ReadWav` (`:89-148`): it walks the chunk list
//!   instead of assuming a 44-byte header (real files carry `LIST`/`fact` chunks
//!   before `data`), accepts only 16-bit uncompressed PCM, REFUSES a sample-rate
//!   mismatch rather than pretending to resample (`:84-88`), and maps a mono
//!   source onto every wanted channel while truncating a wider one (`:134-136`).
//!
//! The VAE emits channel-major audio; every consumer wants interleaved PCM, so the
//! interleave lives here with the container.

/// A decoded RIFF/WAVE payload in the model's channel-major layout:
/// `samples[channel * frames + frame]`.
#[derive(Clone, Debug, PartialEq)]
pub struct WavRead {
    /// Channel-major f32 samples, `want_channels * frames` of them.
    pub samples: Vec<f32>,
    /// Frames per channel.
    pub frames: usize,
    /// Channels declared by the file's `fmt` chunk (may differ from `want_channels`).
    pub source_channels: usize,
    /// Sample rate declared by the file's `fmt` chunk.
    pub sample_rate: u32,
}

/// Bytes of the canonical PCM header this module writes (`wav.cpp:50-64`).
pub const WAV_HEADER_BYTES: usize = 44;

fn put_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn u16_at(bytes: &[u8], at: usize) -> u32 {
    bytes[at] as u32 | ((bytes[at + 1] as u32) << 8)
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u16_at(bytes, at) | (u16_at(bytes, at + 2) << 16)
}

/// Serialize channel-major samples as a 16-bit PCM RIFF/WAVE file.
pub fn write_wav(
    waveform: &[f32],
    channels: usize,
    samples_per_channel: usize,
    sample_rate: u32,
) -> Result<Vec<u8>, String> {
    if channels == 0 || samples_per_channel == 0 {
        return Err(format!(
            "write_wav: channels ({channels}) and samples_per_channel ({samples_per_channel}) must be positive"
        ));
    }
    if sample_rate == 0 {
        return Err("write_wav: sample_rate must be positive".to_string());
    }
    let total = channels
        .checked_mul(samples_per_channel)
        .ok_or_else(|| "write_wav: channel x sample count overflows".to_string())?;
    if waveform.len() != total {
        return Err(format!(
            "write_wav: {} samples do not match {channels} x {samples_per_channel}",
            waveform.len()
        ));
    }

    // 16-bit PCM: two bytes per sample, so the data chunk holds `total * 2` bytes.
    let data_bytes = u32::try_from(total)
        .ok()
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| "write_wav: payload does not fit a RIFF chunk length".to_string())?;
    let block_align = u32::try_from(channels)
        .ok()
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| "write_wav: channel count does not fit the header".to_string())?;

    let mut out = Vec::with_capacity(WAV_HEADER_BYTES + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    put_u32(&mut out, 36 + data_bytes); // header remainder + payload
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    put_u32(&mut out, 16); // PCM fmt chunk size
    put_u16(&mut out, 1); // format = PCM
    put_u16(&mut out, channels as u16);
    put_u32(&mut out, sample_rate);
    put_u32(&mut out, sample_rate.wrapping_mul(block_align)); // byte rate (upstream is u32 too)
    put_u16(&mut out, block_align as u16);
    put_u16(&mut out, 16); // bits per sample
    out.extend_from_slice(b"data");
    put_u32(&mut out, data_bytes);

    // Channel-major -> interleaved. Getting this backwards produces audio that
    // plays but with the channels time-smeared into each other (`wav.cpp:66-67`).
    for s in 0..samples_per_channel {
        for c in 0..channels {
            let value = waveform[c * samples_per_channel + s].clamp(-1.0, 1.0);
            put_u16(&mut out, (value * 32767.0f32).round() as i16 as u16);
        }
    }
    Ok(out)
}

/// Parse a 16-bit PCM RIFF/WAVE payload into channel-major f32 samples.
///
/// `want_channels` is the model's channel count and `want_sample_rate == 0` means
/// "accept any rate"; a non-zero rate must match the file's exactly.
pub fn read_wav(
    bytes: &[u8],
    want_channels: usize,
    want_sample_rate: u32,
) -> Result<WavRead, String> {
    if want_channels == 0 {
        return Err("read_wav: want_channels must be positive".to_string());
    }
    if bytes.len() < WAV_HEADER_BYTES {
        return Err(format!(
            "read_wav: {} bytes is too short to be a RIFF/WAVE file",
            bytes.len()
        ));
    }
    if &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("read_wav: not a RIFF/WAVE file".to_string());
    }

    let mut channels = 0usize;
    let mut sample_rate = 0u32;
    let mut bits = 0u32;
    let mut have_fmt = false;
    let mut data_at: Option<usize> = None;
    let mut data_len = 0usize;
    let mut at = 12usize;
    while at + 8 <= bytes.len() {
        let len = u32_at(bytes, at + 4) as usize;
        let body = at + 8;
        if &bytes[at..at + 4] == b"fmt " && len >= 16 && body + 16 <= bytes.len() {
            if u16_at(bytes, body) != 1 {
                return Err("read_wav: only uncompressed PCM is supported".to_string());
            }
            channels = u16_at(bytes, body + 2) as usize;
            sample_rate = u32_at(bytes, body + 4);
            bits = u16_at(bytes, body + 14);
            have_fmt = true;
        } else if &bytes[at..at + 4] == b"data" {
            data_at = Some(body);
            data_len = len.min(bytes.len() - body);
            break;
        }
        at = body + len + (len & 1); // chunks are word-aligned
    }

    if !have_fmt {
        return Err("read_wav: no fmt chunk".to_string());
    }
    let data_at = data_at.ok_or_else(|| "read_wav: no data chunk".to_string())?;
    if bits != 16 {
        return Err("read_wav: only 16-bit PCM is supported".to_string());
    }
    if channels == 0 {
        return Err("read_wav: the fmt chunk declares no channels".to_string());
    }
    if want_sample_rate > 0 && sample_rate != want_sample_rate {
        return Err(format!(
            "read_wav: sample rate {sample_rate} does not match the model's {want_sample_rate} \
             (resample the file first; this reader deliberately does not)"
        ));
    }

    let frames = data_len / (2 * channels);
    if frames == 0 {
        return Err("read_wav: the data chunk holds no samples".to_string());
    }

    let mut samples = vec![0f32; want_channels * frames];
    for t in 0..frames {
        for c in 0..want_channels {
            let src = if channels == 1 {
                0
            } else {
                c.min(channels - 1)
            };
            let offset = data_at + (t * channels + src) * 2;
            let pcm = u16_at(bytes, offset) as u16 as i16;
            samples[c * frames + t] = pcm as f32 / 32768.0;
        }
    }
    Ok(WavRead {
        samples,
        frames,
        source_channels: channels,
        sample_rate,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two channels, three frames: the interleave and the symmetric scale are the
    /// two things this writer can silently get wrong (`wav.cpp:68-75`).
    fn stereo_fixture() -> Vec<f32> {
        vec![1.0, 0.5, -1.0, -1.0, -0.5, 1.0]
    }

    #[test]
    fn write_wav_header_is_the_canonical_44_bytes() {
        let bytes = write_wav(&stereo_fixture(), 2, 3, 32_000).expect("write");
        assert_eq!(bytes.len(), WAV_HEADER_BYTES + 12);
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(u32_at(&bytes, 4), 36 + 12);
        assert_eq!(&bytes[8..12], b"WAVE");
        assert_eq!(&bytes[12..16], b"fmt ");
        assert_eq!(u32_at(&bytes, 16), 16);
        assert_eq!(u16_at(&bytes, 20), 1);
        assert_eq!(u16_at(&bytes, 22), 2);
        assert_eq!(u32_at(&bytes, 24), 32_000);
        assert_eq!(u32_at(&bytes, 28), 32_000 * 4);
        assert_eq!(u16_at(&bytes, 32), 4);
        assert_eq!(u16_at(&bytes, 34), 16);
        assert_eq!(&bytes[36..40], b"data");
        assert_eq!(u32_at(&bytes, 40), 12);
    }

    #[test]
    fn write_wav_interleaves_channel_major_input() {
        let bytes = write_wav(&stereo_fixture(), 2, 3, 32_000).expect("write");
        let samples: Vec<i16> = bytes[WAV_HEADER_BYTES..]
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        // Channel-major in, interleaved out: (ch0[0], ch1[0]), (ch0[1], ch1[1]), ...
        assert_eq!(samples, vec![32767, -32767, 16384, -16384, -32767, 32767]);
    }

    #[test]
    fn write_wav_clamps_and_never_produces_the_wrapping_extreme() {
        let bytes = write_wav(&[2.0, -2.0, 1.0, -1.0], 2, 2, 8_000).expect("write");
        let samples: Vec<i16> = bytes[WAV_HEADER_BYTES..]
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        // `[2.0, -2.0, 1.0, -1.0]` is channel-major for 2 channels: channel 0 is
        // [2.0, -2.0] and channel 1 is [1.0, -1.0], so the interleave pairs the two
        // clamped extremes on each frame.
        assert_eq!(samples, vec![32767, 32767, -32767, -32767]);
        assert!(!samples.contains(&i16::MIN));
        assert!(write_wav(&[0.0], 2, 1, 8_000).is_err());
        assert!(write_wav(&[0.0], 1, 1, 0).is_err());
        assert!(write_wav(&[0.0; 3], 2, 2, 8_000).is_err());
    }

    #[test]
    fn read_wav_round_trips_within_one_quantisation_step() {
        let source = stereo_fixture();
        let bytes = write_wav(&source, 2, 3, 32_000).expect("write");
        let read = read_wav(&bytes, 2, 32_000).expect("read");
        assert_eq!(read.frames, 3);
        assert_eq!(read.source_channels, 2);
        assert_eq!(read.sample_rate, 32_000);
        assert_eq!(read.samples.len(), 6);
        let bound = 1.0f32 / 32768.0 + 1e-7;
        for (a, b) in source.iter().zip(&read.samples) {
            assert!((a - b).abs() <= bound, "{a} vs {b}");
        }
        // The round trip must not be the identity -- otherwise the quantiser is
        // untested. +1.0 becomes 32767/32768, and -1.0 becomes -32767/32768.
        assert_ne!(read.samples[0], 1.0);
        assert_eq!(read.samples[0], 32767.0 / 32768.0);
    }

    #[test]
    fn read_wav_walks_the_chunk_list_past_a_junk_chunk() {
        // A real file may carry LIST/fact chunks before `data` (`wav.cpp:105-106`);
        // a fixed 44-byte offset would read that metadata as audio.
        let mut bytes = write_wav(&[0.25, -0.25, 0.5, -0.5], 2, 2, 16_000).expect("write");
        let data_at = WAV_HEADER_BYTES;
        let payload: Vec<u8> = bytes.split_off(data_at);
        bytes.truncate(36); // drop the `data` tag + length and the payload
        bytes.extend_from_slice(b"LIST");
        bytes.extend_from_slice(&5u32.to_le_bytes());
        bytes.extend_from_slice(b"INFOx"); // odd length, padded below
        bytes.push(0);
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&payload);
        let read = read_wav(&bytes, 2, 0).expect("read");
        assert_eq!(read.frames, 2);
        assert_eq!(read.sample_rate, 16_000);
        assert!((read.samples[0] - 0.25).abs() < 1e-6);
        assert!((read.samples[2] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn read_wav_refuses_a_rate_mismatch_instead_of_resampling() {
        let bytes = write_wav(&[0.0, 0.0], 1, 2, 44_100).expect("write");
        let error = read_wav(&bytes, 1, 32_000).expect_err("must refuse");
        assert!(
            error.contains("does not match the model's 32000"),
            "{error}"
        );
        // want_sample_rate == 0 means "accept any rate".
        assert_eq!(read_wav(&bytes, 1, 0).expect("read").sample_rate, 44_100);
    }

    #[test]
    fn read_wav_maps_mono_up_and_truncates_wider_sources() {
        let mono = write_wav(&[0.5, 0.25], 1, 2, 32_000).expect("write");
        let read = read_wav(&mono, 2, 32_000).expect("read");
        assert_eq!(read.source_channels, 1);
        assert!((read.samples[0] - read.samples[2]).abs() < 1e-9);
        assert!((read.samples[1] - read.samples[3]).abs() < 1e-9);

        // Four source channels into two wanted: the first two, channel-major.
        let quad =
            write_wav(&[1.0, 0.0, 0.5, 0.0, -1.0, 0.0, -0.5, 0.0], 4, 2, 32_000).expect("write");
        let read = read_wav(&quad, 2, 32_000).expect("read");
        assert_eq!(read.source_channels, 4);
        assert_eq!(read.frames, 2);
        assert!(read.samples[0] > 0.9);
        assert!(read.samples[1] == 0.0);
        assert!(read.samples[2] > 0.49 && read.samples[2] < 0.51);
        assert!(read.samples[3] == 0.0);
    }

    #[test]
    fn read_wav_rejects_non_pcm_short_and_incomplete_files() {
        let good = write_wav(&[0.0, 0.0], 1, 2, 32_000).expect("write");
        assert!(read_wav(&good, 1, 32_000).is_ok());

        let mut compressed = good.clone();
        compressed[20] = 3; // fmt tag 3 = IEEE float
        let error = read_wav(&compressed, 1, 0).expect_err("must reject");
        assert!(error.contains("only uncompressed PCM"), "{error}");

        let mut eight_bit = good.clone();
        eight_bit[34] = 8;
        let error = read_wav(&eight_bit, 1, 0).expect_err("must reject");
        assert!(error.contains("only 16-bit PCM"), "{error}");

        // A 44-byte file whose second chunk is not `data`: the walk reaches the end
        // with no payload rather than reading the header as audio.
        let mut no_data = good.clone();
        no_data[36..40].copy_from_slice(b"junk");
        let error = read_wav(&no_data, 1, 0).expect_err("must reject");
        assert!(error.contains("no data chunk"), "{error}");

        let error = read_wav(&good[..10], 1, 0).expect_err("must reject");
        assert!(error.contains("too short"), "{error}");
        let mut not_riff = good.clone();
        not_riff[0..4].copy_from_slice(b"XXXX");
        let error = read_wav(&not_riff, 1, 0).expect_err("must reject");
        assert!(error.contains("not a RIFF/WAVE"), "{error}");
        assert!(read_wav(&good, 0, 0).is_err());
    }
}
