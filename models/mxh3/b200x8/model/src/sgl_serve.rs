//! R1 S4b: the pieces of the resident `/v1/videos` server that are not the model itself, each as
//! SGLang 0.5.23 does it:
//!   key      the conditioning-cache key of the text encoder call (`ConditioningCache.run`,
//!            runtime/cache/conditioning.py): model identity, namespace, method, share_in_group,
//!            parameter dtype, both autocast states, and the fingerprints of the call's args / kwargs
//!            (`input_ids` and `attention_mask`: dtype, device, shape, stride, sha256 of the bytes).
//!            The prompt string is not part of the key; the token ids are.
//!   cache    one bounded LRU per rank (bytes and entries), host values; a hit copies the value back
//!            to the device (`t.data.to(device, non_blocking=True)` from pinned memory).
//!            A miss runs the text encoder on the device (S4c, sgl_encoder); the S4b seeding deviation
//!            (sha-pinned SGLang encoder outputs) is withdrawn.
//!   probe    `_probe_minimax_h3_output_fields` (minimax_h3/video_adapter.py) on the MP4 container
//!            header, read in-process like SGLang's PyAV path: exactly one h264 yuv420p video stream and
//!            one aac audio stream, size, 24 fps average rate, frame count, 32 kHz stereo, A/V drift.
//!   http     the three routes the timing client uses (POST /v1/videos, GET /v1/videos/{id},
//!            GET /v1/videos/{id}/content) plus /health, HTTP/1.1 with `Connection: close`.
//! The device half (decode + MP4) is the S3b-3 pipeline (bin/s3b_loop_decode_gate.rs) without the
//! reference checks. English-only code.

use std::collections::VecDeque;
use std::io::{Read, Write};

use crate::sha256::sha256_hex;

/// `MiniMaxH3PipelineConfig` / SGLang server defaults that the server checks against.
pub const HIDDEN: usize = 5120; // encoder output width
pub const CACHE_MAX_BYTES: usize = 512 << 20;
pub const CACHE_MAX_ENTRIES: usize = 128;
pub const SAMPLE_RATE: u32 = 32000;
pub const CHANNELS: u32 = 2;
pub const FPS: u64 = 24;
pub const AV_DRIFT_TOLERANCE_S: f64 = 0.25;
/// The text encoder as the cache's first registered model (identity 0) of each rank.
pub const ENCODER_IDENTITY: &str = "MiniMaxH3Qwen3VLEncoder#0";

/// The conditioning-cache key of `encode_ids(ids)` on `cuda:<device>` (hex sha256 of a canonical
/// rendering of SGLang's key tuple; the fields and their values are SGLang's, the byte encoding is ours).
pub fn cache_key(ids: &[u32], device: usize) -> String {
    let l = ids.len();
    let ids_bytes: Vec<u8> = ids.iter().flat_map(|&v| (v as i64).to_le_bytes()).collect();
    let mask_bytes: Vec<u8> = (0..l).flat_map(|_| 1i64.to_le_bytes()).collect();
    let tensor = |bytes: &[u8]| {
        format!("tensor,torch.int64,cuda:{device},(1, {l}),({l}, 1),{}", sha256_hex(bytes))
    };
    let text = format!(
        "ig-mxh3-conditioning-key-v1\nmodel={ENCODER_IDENTITY}\nnamespace=None\nmethod=forward\n\
         share_in_group=False\nprecision=torch.bfloat16\nautocast_cuda=False,torch.float16\n\
         autocast_cpu=False,torch.bfloat16\nargs=()\nkwargs.input_ids={}\nkwargs.attention_mask={}\n",
        tensor(&ids_bytes), tensor(&mask_bytes));
    sha256_hex(text.as_bytes())
}

/// The image inputs of an fl2va `encode_ids` call, as SGLang passes them to the encoder forward:
/// `pixel_values` bf16 `[patches, 1536]` on `cuda:<device>` (row-major bytes), `image_grid_thw` int64
/// `[images, 3]` on the host, and the MRoPE `position_ids` int64 `[3, 1, len]` on `cuda:<device>`.
pub struct Fl2vaKeyInputs<'a> {
    pub pixel_bf16: &'a [u8],
    pub patches: usize,
    pub grid_thw: &'a [[i64; 3]],
    pub positions: &'a [Vec<i64>; 3],
}

/// The conditioning-cache key of the fl2va `encode_ids(ids, pixel_values, image_grid_thw)` call on
/// `cuda:<device>`. SGLang's key holds the forward kwargs in call order (input_ids, attention_mask,
/// position_ids, pixel_values, image_grid_thw), each tensor as (dtype, device, shape, stride, digest of the
/// bytes), so two requests share an entry exactly when the ids, the bf16 pixel bytes, the grid and the
/// positions are equal. Same canonical rendering as [`cache_key`]; the version line keeps the two
/// key spaces apart.
pub fn cache_key_fl2va(ids: &[u32], img: &Fl2vaKeyInputs, device: usize) -> Result<String, String> {
    let l = ids.len();
    if img.pixel_bf16.len() != img.patches * 1536 * 2 {
        return Err(format!("pixel_values bytes {} != {} patches x 1536 bf16", img.pixel_bf16.len(), img.patches));
    }
    if img.positions.iter().any(|p| p.len() != l) {
        return Err(format!("position_ids rows must have {l} entries"));
    }
    let sig = |dtype: &str, dev: &str, shape: &str, stride: &str, bytes: &[u8]| {
        format!("tensor,torch.{dtype},{dev},{shape},{stride},{}", sha256_hex(bytes))
    };
    let cuda = format!("cuda:{device}");
    let ids_bytes: Vec<u8> = ids.iter().flat_map(|&v| (v as i64).to_le_bytes()).collect();
    let mask_bytes: Vec<u8> = (0..l).flat_map(|_| 1i64.to_le_bytes()).collect();
    let pos_bytes: Vec<u8> = img.positions.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    let grid_bytes: Vec<u8> = img.grid_thw.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    let n = img.grid_thw.len();
    let text = format!(
        "ig-mxh3-conditioning-key-v1-fl2va\nmodel={ENCODER_IDENTITY}\nnamespace=None\nmethod=forward\n\
         share_in_group=False\nprecision=torch.bfloat16\nautocast_cuda=False,torch.float16\n\
         autocast_cpu=False,torch.bfloat16\nargs=()\nkwargs.input_ids={}\nkwargs.attention_mask={}\n\
         kwargs.position_ids={}\nkwargs.pixel_values={}\nkwargs.image_grid_thw={}\n",
        sig("int64", &cuda, &format!("(1, {l})"), &format!("({l}, 1)"), &ids_bytes),
        sig("int64", &cuda, &format!("(1, {l})"), &format!("({l}, 1)"), &mask_bytes),
        sig("int64", &cuda, &format!("(3, 1, {l})"), &format!("({l}, {l}, 1)"), &pos_bytes),
        sig("bfloat16", &cuda, &format!("({}, 1536)", img.patches), "(1536, 1)", img.pixel_bf16),
        sig("int64", "cpu", &format!("({n}, 3)"), "(3, 1)", &grid_bytes));
    Ok(sha256_hex(text.as_bytes()))
}

/// Bounded LRU (bytes and entries), oldest first; `get` moves the entry to the end.
pub struct Lru<V> {
    max_bytes: usize,
    max_entries: usize,
    bytes: usize,
    entries: VecDeque<(String, usize, V)>,
}

impl<V> Lru<V> {
    pub fn new(max_bytes: usize, max_entries: usize) -> Lru<V> {
        Lru { max_bytes, max_entries, bytes: 0, entries: VecDeque::new() }
    }

    pub fn contains(&self, key: &str) -> bool {
        self.entries.iter().any(|e| e.0 == key)
    }

    pub fn get(&mut self, key: &str) -> Option<&V> {
        let i = self.entries.iter().position(|e| e.0 == key)?;
        let e = self.entries.remove(i).unwrap();
        self.entries.push_back(e);
        self.entries.back().map(|e| &e.2)
    }

    /// Inserts (replacing an old value of the key); entries larger than the capacity are not kept.
    /// Returns the evicted keys.
    pub fn insert(&mut self, key: String, size: usize, value: V) -> Vec<String> {
        if let Some(i) = self.entries.iter().position(|e| e.0 == key) {
            let old = self.entries.remove(i).unwrap();
            self.bytes -= old.1;
        }
        if size > self.max_bytes {
            return Vec::new();
        }
        let mut evicted = Vec::new();
        while !self.entries.is_empty()
            && (self.bytes + size > self.max_bytes || self.entries.len() + 1 > self.max_entries)
        {
            let old = self.entries.pop_front().unwrap();
            self.bytes -= old.1;
            evicted.push(old.0);
        }
        self.bytes += size;
        self.entries.push_back((key, size, value));
        evicted
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

// ---------------------------------------------------------------- MP4 container header

#[derive(Debug, Default, Clone, PartialEq)]
pub struct Track {
    pub handler: String,     // "vide" / "soun" / ...
    pub codec: String,       // "h264" / "aac" / sample entry fourcc otherwise
    pub timescale: u64,
    pub duration: u64,       // mdhd duration (timescale units)
    pub samples: u64,        // stsz sample_count (PyAV `stream.frames`)
    pub stts_duration: u64,  // sum of stts deltas (mov demuxer's duration_for_fps)
    pub width: u32,
    pub height: u32,
    pub pix_fmt: String,     // from the SPS: "yuv420p" for 4:2:0 8-bit
    pub sample_rate: u32,    // from the AudioSpecificConfig
    pub channels: u32,
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct Probe {
    pub has_ftyp: bool,
    pub tracks: Vec<Track>,
}

fn be(b: &[u8], at: usize, n: usize) -> Result<u64, String> {
    let s = b.get(at..at + n).ok_or("mp4: truncated box")?;
    Ok(s.iter().fold(0u64, |a, &x| (a << 8) | x as u64))
}

/// Child boxes of `b`: (fourcc, payload).
fn boxes(b: &[u8]) -> Result<Vec<([u8; 4], &[u8])>, String> {
    let mut out = Vec::new();
    let mut at = 0usize;
    while at + 8 <= b.len() {
        let size = be(b, at, 4)? as usize;
        let kind: [u8; 4] = b[at + 4..at + 8].try_into().unwrap();
        let (head, total) = match size {
            0 => (8, b.len() - at),
            1 => (16, be(b, at + 8, 8)? as usize),
            n => (8, n),
        };
        if total < head || at + total > b.len() {
            return Err(format!("mp4: box {} overruns its parent", String::from_utf8_lossy(&kind)));
        }
        out.push((kind, &b[at + head..at + total]));
        at += total;
    }
    Ok(out)
}

fn child<'a>(b: &'a [u8], kind: &[u8; 4]) -> Result<Option<&'a [u8]>, String> {
    Ok(boxes(b)?.into_iter().find(|(k, _)| k == kind).map(|(_, p)| p))
}

struct Bits<'a> {
    b: &'a [u8],
    pos: usize,
}

impl Bits<'_> {
    fn bit(&mut self) -> Result<u32, String> {
        let byte = *self.b.get(self.pos / 8).ok_or("sps: truncated")?;
        let v = (byte >> (7 - self.pos % 8)) & 1;
        self.pos += 1;
        Ok(v as u32)
    }
    fn bits(&mut self, n: usize) -> Result<u32, String> {
        let mut v = 0;
        for _ in 0..n {
            v = (v << 1) | self.bit()?;
        }
        Ok(v)
    }
    fn ue(&mut self) -> Result<u32, String> {
        let mut zeros = 0;
        while self.bit()? == 0 {
            zeros += 1;
            if zeros > 31 {
                return Err("sps: bad exp-golomb".into());
            }
        }
        Ok((1u32 << zeros) - 1 + self.bits(zeros)?)
    }
}

/// libavcodec's pix_fmt for an H.264 SPS: chroma_format_idc and bit depths (4:2:0 8-bit = yuv420p).
fn sps_pix_fmt(nal: &[u8]) -> Result<String, String> {
    // NAL header byte, then the RBSP with emulation-prevention bytes removed
    let mut rbsp = Vec::with_capacity(nal.len());
    let mut zeros = 0;
    for &x in nal.iter().skip(1) {
        if zeros >= 2 && x == 3 {
            zeros = 0;
            continue;
        }
        zeros = if x == 0 { zeros + 1 } else { 0 };
        rbsp.push(x);
    }
    let mut r = Bits { b: &rbsp, pos: 0 };
    let profile = r.bits(8)?;
    r.bits(16)?; // constraint flags, level
    r.ue()?; // seq_parameter_set_id
    let (mut chroma, mut depth_l, mut depth_c) = (1, 0, 0);
    if [100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135].contains(&profile) {
        chroma = r.ue()?;
        if chroma == 3 {
            r.bit()?;
        }
        depth_l = r.ue()?;
        depth_c = r.ue()?;
    }
    Ok(match (chroma, depth_l, depth_c) {
        (1, 0, 0) => "yuv420p".into(),
        (c, l, _) => format!("chroma{c}_depth{}", l + 8),
    })
}

/// ES descriptor length (MPEG-4 expandable size).
fn desc(b: &[u8], at: &mut usize) -> Result<(u8, usize), String> {
    let tag = *b.get(*at).ok_or("esds: truncated")?;
    *at += 1;
    let mut len = 0usize;
    for _ in 0..4 {
        let x = *b.get(*at).ok_or("esds: truncated")?;
        *at += 1;
        len = (len << 7) | (x & 0x7f) as usize;
        if x & 0x80 == 0 {
            break;
        }
    }
    Ok((tag, len))
}

/// (object type indication, sample rate, channels) from an esds payload.
fn esds_audio(b: &[u8]) -> Result<(u8, u32, u32), String> {
    const RATES: [u32; 13] = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];
    let mut at = 4; // version / flags
    let (tag, _) = desc(b, &mut at)?;
    if tag != 3 {
        return Err("esds: no ES descriptor".into());
    }
    let flags = be(b, at + 2, 1)? as u8;
    at += 3;
    if flags & 0x80 != 0 {
        at += 2;
    }
    if flags & 0x40 != 0 {
        at += 1 + be(b, at, 1)? as usize;
    }
    if flags & 0x20 != 0 {
        at += 2;
    }
    let (tag, _) = desc(b, &mut at)?;
    if tag != 4 {
        return Err("esds: no decoder config".into());
    }
    let oti = be(b, at, 1)? as u8;
    at += 13;
    let (tag, len) = desc(b, &mut at)?;
    if tag != 5 || len < 2 {
        return Err("esds: no AudioSpecificConfig".into());
    }
    let asc = b.get(at..at + len).ok_or("esds: truncated")?;
    let mut r = Bits { b: asc, pos: 0 };
    let mut aot = r.bits(5)?;
    if aot == 31 {
        aot = 32 + r.bits(6)?;
    }
    let _ = aot;
    let fi = r.bits(4)?;
    let rate = if fi == 15 { r.bits(24)? } else { *RATES.get(fi as usize).ok_or("asc: bad rate index")? };
    let ch = r.bits(4)?;
    Ok((oti, rate, ch))
}

fn track(trak: &[u8]) -> Result<Track, String> {
    let mut t = Track::default();
    let mdia = child(trak, b"mdia")?.ok_or("mp4: trak without mdia")?;
    let hdlr = child(mdia, b"hdlr")?.ok_or("mp4: mdia without hdlr")?;
    t.handler = String::from_utf8_lossy(hdlr.get(8..12).ok_or("mp4: short hdlr")?).into_owned();
    let mdhd = child(mdia, b"mdhd")?.ok_or("mp4: mdia without mdhd")?;
    if be(mdhd, 0, 1)? == 1 {
        t.timescale = be(mdhd, 20, 4)?;
        t.duration = be(mdhd, 24, 8)?;
    } else {
        t.timescale = be(mdhd, 12, 4)?;
        t.duration = be(mdhd, 16, 4)?;
    }
    let stbl = child(mdia, b"minf")?.and_then(|m| child(m, b"stbl").ok().flatten()).ok_or("mp4: no stbl")?;
    if let Some(stsz) = child(stbl, b"stsz")? {
        t.samples = be(stsz, 8, 4)?;
    }
    if let Some(stts) = child(stbl, b"stts")? {
        let n = be(stts, 4, 4)? as usize;
        for i in 0..n {
            t.stts_duration += be(stts, 8 + i * 8, 4)? * be(stts, 12 + i * 8, 4)?;
        }
    }
    let stsd = child(stbl, b"stsd")?.ok_or("mp4: no stsd")?;
    let entries = boxes(stsd.get(8..).ok_or("mp4: short stsd")?)?;
    let (kind, entry) = entries.first().ok_or("mp4: empty stsd")?;
    match kind {
        b"avc1" | b"avc3" => {
            t.codec = "h264".into();
            t.width = be(entry, 24, 2)? as u32;
            t.height = be(entry, 26, 2)? as u32;
            let avcc = child(entry.get(78..).ok_or("mp4: short avc1")?, b"avcC")?.ok_or("mp4: avc1 without avcC")?;
            if be(avcc, 5, 1)? & 0x1f == 0 {
                return Err("mp4: avcC without SPS".into());
            }
            let n = be(avcc, 6, 2)? as usize;
            t.pix_fmt = sps_pix_fmt(avcc.get(8..8 + n).ok_or("mp4: short SPS")?)?;
        }
        b"mp4a" => {
            let esds = child(entry.get(28..).ok_or("mp4: short mp4a")?, b"esds")?.ok_or("mp4: mp4a without esds")?;
            let (oti, rate, ch) = esds_audio(esds)?;
            t.codec = if oti == 0x40 || oti == 0x66 || oti == 0x67 || oti == 0x68 { "aac".into() } else { format!("mp4a-{oti:02x}") };
            t.sample_rate = rate;
            t.channels = ch;
        }
        other => t.codec = String::from_utf8_lossy(other).into_owned(),
    }
    Ok(t)
}

pub fn probe_mp4(bytes: &[u8]) -> Result<Probe, String> {
    let top = boxes(bytes)?;
    let mut p = Probe { has_ftyp: top.iter().any(|(k, _)| k == b"ftyp"), tracks: Vec::new() };
    let moov = top.iter().find(|(k, _)| k == b"moov").map(|(_, b)| *b).ok_or("mp4: no moov")?;
    for (k, b) in boxes(moov)? {
        if &k == b"trak" {
            p.tracks.push(track(b)?);
        }
    }
    Ok(p)
}

/// `_probe_minimax_h3_output_fields`: Ok((size, seconds)) or the same failures.
pub fn check_output(bytes: &[u8], width: u32, height: u32, frames: u64) -> Result<(String, String), String> {
    let p = probe_mp4(bytes)?;
    let v: Vec<&Track> = p.tracks.iter().filter(|t| t.handler == "vide").collect();
    let a: Vec<&Track> = p.tracks.iter().filter(|t| t.handler == "soun").collect();
    if p.tracks.len() != 2 || v.len() != 1 || a.len() != 1 {
        return Err(format!("MP4 must contain exactly one video and one audio stream, got {} video, {} audio, {} total",
                           v.len(), a.len(), p.tracks.len()));
    }
    let (v, a) = (v[0], a[0]);
    if (v.width, v.height) != (width, height) {
        return Err(format!("MP4 size {}x{} does not match the resolved {width}x{height}", v.width, v.height));
    }
    // mov demuxer: avg_frame_rate = timescale * sample_count / duration_for_fps
    if v.stts_duration == 0 || v.timescale * v.samples != FPS * v.stts_duration {
        return Err(format!("MP4 frame rate must be {FPS} fps, got {}*{}/{}", v.timescale, v.samples, v.stts_duration));
    }
    if (a.sample_rate, a.channels) != (SAMPLE_RATE, CHANNELS) {
        return Err(format!("MP4 audio must be {SAMPLE_RATE} Hz stereo, got {} Hz {} ch", a.sample_rate, a.channels));
    }
    if v.samples != frames {
        return Err(format!("MP4 frame count {} does not match the resolved {frames}", v.samples));
    }
    let duration = v.samples as f64 / FPS as f64;
    let audio_duration = if a.timescale > 0 { a.duration as f64 / a.timescale as f64 } else { 0.0 };
    if audio_duration <= 0.0 {
        return Err("MP4 has no positive audio duration".into());
    }
    if (audio_duration - duration).abs() > AV_DRIFT_TOLERANCE_S {
        return Err(format!("MP4 A/V drift: video={duration:.6}s audio={audio_duration:.6}s"));
    }
    if !p.has_ftyp {
        return Err("output container must be MP4-family".into());
    }
    if v.codec != "h264" || a.codec != "aac" || v.pix_fmt != "yuv420p" {
        return Err(format!("MP4 codecs {} / {} / {} (want h264 / aac / yuv420p)", v.codec, a.codec, v.pix_fmt));
    }
    Ok((format!("{width}x{height}"), format_seconds(duration)))
}

/// `_format_video_seconds`: an integer when whole, else 6 decimals without trailing zeros.
pub fn format_seconds(s: f64) -> String {
    if (s - s.round_ties_even()).abs() < 1e-9 {
        format!("{}", s.round_ties_even() as i64)
    } else {
        let t = format!("{s:.6}");
        t.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// The error of an output whose denoise loop stopped at an abort gate (DELETE of a running job).
pub const ABORTED_DENOISE: &str = "job aborted in the denoise loop";

// ---------------------------------------------------------------- HTTP

pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub body: Vec<u8>,
}

pub fn read_request(stream: &mut impl Read) -> Result<HttpRequest, String> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 8192];
    let head_end = loop {
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break i + 4;
        }
        if buf.len() > 1 << 20 {
            return Err("request head too large".into());
        }
        let n = stream.read(&mut tmp).map_err(|e| format!("read: {e}"))?;
        if n == 0 {
            return Err("connection closed in the request head".into());
        }
        buf.extend_from_slice(&tmp[..n]);
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
    let mut lines = head.split("\r\n");
    let first: Vec<&str> = lines.next().unwrap_or("").split(' ').collect();
    if first.len() < 2 {
        return Err("bad request line".into());
    }
    let mut len = 0usize;
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                len = v.trim().parse().map_err(|_| "bad content-length".to_string())?;
            }
        }
    }
    if len > 16 << 20 {
        return Err("request body too large".into());
    }
    let mut body = buf[head_end..].to_vec();
    while body.len() < len {
        let n = stream.read(&mut tmp).map_err(|e| format!("read: {e}"))?;
        if n == 0 {
            return Err("connection closed in the request body".into());
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(len);
    Ok(HttpRequest { method: first[0].to_string(), path: first[1].to_string(), body })
}

pub fn write_response(stream: &mut impl Write, status: u16, ctype: &str, body: &[u8]) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        422 => "Unprocessable Entity",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Status",
    };
    let head = format!("HTTP/1.1 {status} {reason}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\n\
                        Connection: close\r\n\r\n", body.len());
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

/// A random UUID (version 4 layout), like `generate_request_id`.
pub fn uuid4() -> String {
    let mut b = [0u8; 16];
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        let _ = f.read_exact(&mut b);
    }
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    let h: String = b.iter().map(|x| format!("{x:02x}")).collect();
    format!("{}-{}-{}-{}-{}", &h[0..8], &h[8..12], &h[12..16], &h[16..20], &h[20..32])
}

/// The query of a request target as Starlette's `QueryParams` reads it (urlencoded, `+` is a space; a key
/// given twice keeps its last value), in order of appearance.
pub fn query_pairs(target: &str) -> Vec<(String, String)> {
    fn decode(s: &str) -> String {
        let b = s.as_bytes();
        let mut out = Vec::with_capacity(b.len());
        let mut i = 0;
        while i < b.len() {
            let hex = if b[i] == b'%' && i + 2 < b.len() {
                std::str::from_utf8(&b[i + 1..i + 3]).ok().and_then(|h| u8::from_str_radix(h, 16).ok())
            } else {
                None
            };
            match (b[i], hex) {
                (_, Some(v)) => {
                    out.push(v);
                    i += 2;
                }
                (b'+', None) => out.push(b' '),
                (c, None) => out.push(c),
            }
            i += 1;
        }
        String::from_utf8_lossy(&out).into_owned()
    }
    let Some((_, q)) = target.split_once('?') else { return Vec::new() };
    q.split('&').filter(|kv| !kv.is_empty()).map(|kv| {
        let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
        (decode(k), decode(v))
    }).collect()
}

/// The last value of `key` in a query.
pub fn query_get<'a>(q: &'a [(String, String)], key: &str) -> Option<&'a str> {
    q.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
}

/// `GET /v1/videos` (video_api.list_videos): `after: Optional[str]`, `limit: int = Query(20, ge=1, le=100)`,
/// `order: Literal["asc", "desc"] = Query("desc")`. Ok = (after, limit, ascending); Err = FastAPI's 422 body
/// (pydantic's error list, in parameter order).
pub fn list_params(q: &[(String, String)]) -> Result<(Option<String>, usize, bool), Vec<u8>> {
    let mut errors = Vec::new();
    let after = query_get(q, "after").map(str::to_string);
    let mut limit = 20usize;
    if let Some(raw) = query_get(q, "limit") {
        let t = raw.trim();
        let digits = t.strip_prefix(['+', '-']).unwrap_or(t);
        let parsed = if !digits.is_empty() && digits.bytes().all(|c| c.is_ascii_digit()) {
            t.parse::<i64>().ok()
        } else {
            None
        };
        match parsed {
            None => errors.push(serde_json::json!({
                "type": "int_parsing", "loc": ["query", "limit"],
                "msg": "Input should be a valid integer, unable to parse string as an integer", "input": raw,
            })),
            Some(v) if v < 1 => errors.push(serde_json::json!({
                "type": "greater_than_equal", "loc": ["query", "limit"],
                "msg": "Input should be greater than or equal to 1", "input": raw, "ctx": { "ge": 1 },
            })),
            Some(v) if v > 100 => errors.push(serde_json::json!({
                "type": "less_than_equal", "loc": ["query", "limit"],
                "msg": "Input should be less than or equal to 100", "input": raw, "ctx": { "le": 100 },
            })),
            Some(v) => limit = v as usize,
        }
    }
    let mut asc = false;
    if let Some(raw) = query_get(q, "order") {
        match raw {
            "asc" => asc = true,
            "desc" => asc = false,
            _ => errors.push(serde_json::json!({
                "type": "literal_error", "loc": ["query", "order"],
                "msg": "Input should be 'asc' or 'desc'", "input": raw, "ctx": { "expected": "'asc' or 'desc'" },
            })),
        }
    }
    if errors.is_empty() {
        Ok((after, limit, asc))
    } else {
        Err(serde_json::to_vec(&serde_json::json!({ "detail": errors })).unwrap())
    }
}

/// The request fields of the timing client (`request_sglang`) mapped onto `sgl_prep::Request`, with the
/// R1 server's limits: t2va, no conditions, one output, quality `lossless` (the tier R1 aligns).
#[cfg(feature = "sgl-gate")]

/// SGLang's t2va aspect ratios (`task_profiles.MINIMAX_H3_FINITE_ASPECT_RATIOS`, in its order) and what
/// `auto` resolves to for t2va (the task profile's policy default).
pub const T2VA_ASPECT_RATIOS: [&str; 6] = ["21:9", "16:9", "4:3", "1:1", "3:4", "9:16"];
pub const AUTO_ASPECT_RATIO: &str = "16:9";
/// R3 G1: the smallest short_edge mxh3 serves. Below it a canvas side resolves under the 256 px decoder tile,
/// which SGLang decodes as one smaller tile (a VAE shape with no bitwise evidence here); such requests get 400.
pub const SHORT_EDGE_MIN: i64 = 240;
/// G0: SGLang's defaults for omitted fields (MiniMaxH3SamplingParams.num_inference_steps, the t2va task
/// profile's shifts, latent_preparation's seed, SamplingParams.quality).
pub const DEFAULT_STEPS: usize = 50;
pub const DEFAULT_FLOW_SHIFT: f64 = 12.0;
pub const DEFAULT_AUDIO_FLOW_SHIFT: f64 = 3.0;
pub const DEFAULT_SEED: u64 = 42;
pub const DEFAULT_QUALITY: &str = "lossless";
const QUALITY_LEVELS: [&str; 3] = ["exact", "lossless", "high"];
const MAX_SIGNED_SEED: u64 = (1u64 << 63) - 1;

/// The tile batches b the vendored video-VAE residual-add builds cover (ig-kernels vae::IMAGES), all decoded.
/// R3 G1: 1, 2, 3, 4, 6 (every t2va canvas). R3 G2: 5 (the 14 fl2va canvases such as 1024x256), regenerated from
/// SGLang's source with only the constexpr b changed and released after E1 (job 20261207-085649-4271): SGLang's
/// runtime build is the same cubin and IR, and the 1024x256 MP4 is byte-identical to SGLang's (T5 RELEASE PASS).
pub const VAE_TILE_BATCHES: [i64; 6] = [1, 2, 3, 4, 5, 6];

/// cuDNN names one plan two ways: SGLang's log (and so the vision ledger) keeps the engine's knob order
/// (`eng10_k40=3_k41=2_k24=1_k38=0_k27=0`), the frontend's `get_plan_name` sorts the knobs
/// (`eng10_k24=1_k27=0_k38=0_k40=3_k41=2`; G2A-NOTES, whole-tower gate). Same plan = same engine and the
/// same set of knob settings.
pub fn same_cudnn_plan(a: &str, b: &str) -> bool {
    let canon = |s: &str| {
        let mut parts: Vec<&str> = s.split('_').collect();
        let engine = parts.remove(0);
        parts.sort_unstable();
        (engine.to_string(), parts.join("_"))
    };
    canon(a) == canon(b)
}

/// Whether this server decodes tile batch b.
pub fn vae_tile_batch_served(b: i64) -> bool {
    VAE_TILE_BATCHES.contains(&b)
}

/// Every canvas the server accepts (251, sorted; K0 k0-enum.json `canvases`).
/// Computed once per process (a pure function of the constants above).
pub fn accepted_canvases() -> Result<Vec<(i64, i64)>, String> {
    static CANVASES: std::sync::OnceLock<Result<Vec<(i64, i64)>, String>> = std::sync::OnceLock::new();
    CANVASES.get_or_init(|| crate::sgl_prep::accepted_canvases(&T2VA_ASPECT_RATIOS, SHORT_EDGE_MIN)).clone()
}

const FL2VA_CANVASES: &str = include_str!("sgl_fl2va_canvases.txt");

/// G2b: every fl2va canvas the server serves (1,317, sorted): H0's enumeration of SGLang's own resolver at
/// short_edge >= 240 (`scripts/mxh3/r3/g2_fl2va_canvases.py`), the set H0b took DiT main-segment, VAE-encoder
/// conv3d and vision-SDPA evidence for. Computed once per process.
pub fn fl2va_canvases() -> Result<Vec<(i64, i64)>, String> {
    static CANVASES: std::sync::OnceLock<Result<Vec<(i64, i64)>, String>> = std::sync::OnceLock::new();
    CANVASES.get_or_init(|| {
        let mut v = Vec::new();
        for l in FL2VA_CANVASES.lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
            let (w, h) = l.split_once('x').ok_or(format!("fl2va canvas list: bad line {l:?}"))?;
            v.push((w.parse::<i64>().map_err(|e| format!("{l}: {e}"))?, h.parse::<i64>().map_err(|e| format!("{l}: {e}"))?));
        }
        if !v.windows(2).all(|p| p[0] < p[1]) {
            return Err("fl2va canvas list is not sorted and unique".into());
        }
        Ok(v)
    }).clone()
}

/// The longest prompt t2va serves (refiner scratch, encoder FA4 objects, MRoPE table).
pub const MAX_TEXT: usize = 512;

/// The resident server's buffer sizing (s4b_serve `rank`): the longest text, the most video and audio rows, and
/// the packed sequence they make. Every per-request bound (front door, `host_part`, `check_geometry`) is checked
/// against these, so the kernels' integer limits only need to hold at these values (FAKE-SKIP-CHECKS A06/A09/A10).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServeCaps {
    pub text_cap: usize,
    pub nv_cap: usize,
    pub na_cap: usize,
    pub seq_cap: usize,
}

/// R3-1 varlen + R3 G1: buffers for the longest prompt at the largest accepted shape (most image rows: the canvas
/// with the most latent patches, at the longest duration; most audio rows at that duration). G2b, with `fl2va`:
/// they cover every fl2va canvas (not only those with evidence today: the vision ledger widens what is served
/// without a restart of the sizing), two key-frame cond frames on top of the target rows, and the longest
/// presentation text (FL2VA_MAX_ROWS).
pub fn serve_caps(fl2va: bool) -> Result<ServeCaps, String> {
    let frames_max = *crate::sgl_prep::accepted_frame_counts().last().ok_or("no accepted frame counts")?;
    let (lat_t_max, audio_t_max) = crate::sgl_prep::temporal_latents(frames_max);
    let patches = |v: &[(i64, i64)]| v.iter().map(|&(w, h)| (h / 16 / 2) * (w / 16 / 2)).max().unwrap_or(0);
    let (mut nv_cap, na_cap) = ((lat_t_max * patches(&accepted_canvases()?)) as usize, (2 * audio_t_max) as usize);
    let text_cap = if fl2va { crate::sgl_encoder::FL2VA_MAX_ROWS } else { MAX_TEXT };
    if fl2va {
        nv_cap = nv_cap.max(((lat_t_max + 2) * patches(&fl2va_canvases()?)) as usize);
    }
    let seq_cap = crate::sgl_prep::packed_seq_len(text_cap + nv_cap + na_cap);
    Ok(ServeCaps { text_cap, nv_cap, na_cap, seq_cap })
}

/// G8a: the largest ref2va packed sequence the server holds: README worst case B (9 images 2048 x 8192, 3 videos
/// 576 x 1856 with soundtracks, 3 audios, 1024 x 1024 at 15 s; reports/mxh3/r3/g8a/H0-GATES.md: used 537,234,
/// seq 537,280 = 67,160 rows per rank). POST refuses more (`sgl_reserve::Reservation`).
pub const REF2VA_SEQ_CAP: usize = 537_280;

/// G8a: buffers of the Ref2VA server: text = `sgl_encoder::REF2VA_MAX_ROWS`; image / audio rows up to the whole
/// sequence (condition blocks make either side reach far beyond a target canvas; 96 / 32 floats per row).
pub fn serve_caps_ref2va() -> ServeCaps {
    ServeCaps { text_cap: crate::sgl_encoder::REF2VA_MAX_ROWS, nv_cap: REF2VA_SEQ_CAP, na_cap: REF2VA_SEQ_CAP,
                seq_cap: REF2VA_SEQ_CAP }
}

/// The most decoder tiles per canvas axis the shared tile-blend kernel takes (h3-aten-decode.cu kMaxTileAxis,
/// raised to 12 in A2). fl2va canvases reach 11.
pub const MAX_TILE_AXIS: usize = 12;

/// G2b: every canvas some served task decodes (sorted, unique): the t2va set and the fl2va canvases whose
/// decode passes the tile checks of [`shape_has_evidence_for`]. The decode buffers are sized for these.
pub fn decode_canvases() -> Result<Vec<(i64, i64)>, String> {
    let mut v = accepted_canvases()?;
    for (w, h) in fl2va_canvases()? {
        let (bs, _) = crate::sgl_vae::canvas_tile_batches(h, w);
        let axis = crate::sgl_vae::split_tiles(h).0.len().max(crate::sgl_vae::split_tiles(w).0.len());
        if bs.iter().all(|&b| vae_tile_batch_served(b)) && axis <= MAX_TILE_AXIS {
            v.push((w, h));
        }
    }
    v.sort();
    v.dedup();
    Ok(v)
}

/// R3 G1: a resolved shape is served only when every device-side specialization it
/// selects has bitwise evidence: an accepted canvas and frame count, a vendored residual-add build for each
/// tile batch its decode runs, and a recorded audio-VAE plan set for its audio length. t2va.
pub fn shape_has_evidence(g: &crate::sgl_prep::Geometry) -> Result<(), String> {
    shape_has_evidence_for(crate::sgl_reserve::Task::T2va, g, 0)
}

/// [`shape_has_evidence`] for the request's task and key-frame count. G2b fl2va: the canvas must be in
/// [`fl2va_canvases`], and the visual() call of its `keyframes` key frames must have recorded vision vendor
/// plans (`sgl_vision::vision_plan_missing`); the decode-side checks are the same (decoder, audio VAE and
/// their specializations are shared), plus the tile-blend kernel's per-axis limit. G8a ref2va: the canvas comes from
/// the same resolver (`minimax_h3_resolve_spatial_shape`), so the same set; its visual() calls are checked per call
/// when the materials are decoded (`sgl_vision::ref2va_plan_missing`), the decode side as here.
pub fn shape_has_evidence_for(task: crate::sgl_reserve::Task, g: &crate::sgl_prep::Geometry, keyframes: usize)
                              -> Result<(), String> {
    use crate::sgl_reserve::Task;
    let shape = format!("{}x{} / {} frames", g.width, g.height, g.frame_count);
    let set = match task {
        Task::T2va => accepted_canvases()?,
        Task::Fl2va | Task::Ref2va => fl2va_canvases()?,
    };
    if set.binary_search(&(g.width, g.height)).is_err() {
        return Err(format!("canvas {}x{} is not in the served set", g.width, g.height));
    }
    if task == Task::Fl2va {
        if !(1..=2).contains(&keyframes) {
            return Err(format!("fl2va takes one or two key frames, got {keyframes}"));
        }
        let (rh, rw) = crate::sgl_image::qwen_smart_resize(g.height as usize, g.width as usize)
            .map_err(|e| format!("{shape}: {e:?}"))?;
        let l = (rh / 16) * (rw / 16);
        if let Some(why) = crate::sgl_vision::vision_plan_missing(keyframes, l)? {
            return Err(format!("{}x{} with {keyframes} key frame(s): {why}", g.width, g.height));
        }
    }
    let axis = crate::sgl_vae::split_tiles(g.height).0.len().max(crate::sgl_vae::split_tiles(g.width).0.len());
    if axis > MAX_TILE_AXIS {
        return Err(format!("{shape}: {axis} decoder tiles per axis > {MAX_TILE_AXIS}"));
    }
    if !crate::sgl_prep::accepted_frame_counts().contains(&g.frame_count) {
        return Err(format!("{shape}: frame count not in the served set"));
    }
    let (bs, _) = crate::sgl_vae::canvas_tile_batches(g.height, g.width);
    if let Some(&b) = bs.iter().find(|&&b| !vae_tile_batch_served(b)) {
        return Err(format!("{shape}: video-VAE tile batch {b} has no vendored build"));
    }
    if crate::sgl_audio::covered_lengths()?.binary_search(&g.audio_latent_t).is_err() {
        return Err(format!("{shape}: audio latent length {} has no recorded cuDNN plans", g.audio_latent_t));
    }
    Ok(())
}

/// `str.strip()`: Python's whitespace is Unicode White_Space plus the separators U+001C..U+001F.
pub fn py_strip(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

/// Code points Python 3.12's `str.isprintable()` rejects (Unicode 15.0), other than the unassigned ones (category
/// Cn, about 680 more ranges, which `py_repr` prints as they are): controls, format characters, separators other than
/// the space, surrogates and private use. `repr` escapes these.
const PY_NON_PRINTABLE: [(u32, u32); 28] = [
    (0x0, 0x1f), (0x7f, 0xa0), (0xad, 0xad), (0x600, 0x605), (0x61c, 0x61c), (0x6dd, 0x6dd), (0x70f, 0x70f),
    (0x890, 0x891), (0x8e2, 0x8e2), (0x1680, 0x1680), (0x180e, 0x180e), (0x2000, 0x200f), (0x2028, 0x202f),
    (0x205f, 0x2064), (0x2066, 0x206f), (0x3000, 0x3000), (0xd800, 0xf8ff), (0xfeff, 0xfeff), (0xfff9, 0xfffb),
    (0x110bd, 0x110bd), (0x110cd, 0x110cd), (0x13430, 0x1343f), (0x1bca0, 0x1bca3), (0x1d173, 0x1d17a),
    (0xe0001, 0xe0001), (0xe0020, 0xe007f), (0xf0000, 0xffffd), (0x100000, 0x10fffd),
];

fn py_printable(c: char) -> bool {
    let n = c as u32;
    !PY_NON_PRINTABLE.iter().any(|&(lo, hi)| (lo..=hi).contains(&n))
}

/// Python `repr` of a JSON value, for error texts that SGLang formats with `!r` (dict keys in request order).
pub fn py_repr(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::Null => "None".into(),
        serde_json::Value::Bool(b) => if *b { "True".into() } else { "False".into() },
        serde_json::Value::Number(_) => py_str(v),
        serde_json::Value::String(t) => {
            let q = if t.contains('\'') && !t.contains('"') { '"' } else { '\'' };
            let mut out = String::from(q);
            for c in t.chars() {
                match c {
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if c == q => {
                        out.push('\\');
                        out.push(c);
                    }
                    c if !py_printable(c) => {
                        let n = c as u32;
                        out.push_str(&if n < 0x100 {
                            format!("\\x{n:02x}")
                        } else if n < 0x10000 {
                            format!("\\u{n:04x}")
                        } else {
                            format!("\\U{n:08x}")
                        });
                    }
                    c => out.push(c),
                }
            }
            out.push(q);
            out
        }
        serde_json::Value::Array(a) => format!("[{}]", a.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        serde_json::Value::Object(m) => {
            format!("{{{}}}", m.iter().map(|(k, x)| format!("{}: {}", py_repr(&serde_json::Value::String(k.clone())),
                                                              py_repr(x))).collect::<Vec<_>>().join(", "))
        }
    }
}

/// Python `str` of a JSON number (an int stays an int; a float prints like Python's float repr).
pub fn py_str(v: &serde_json::Value) -> String {
    if let Some(i) = v.as_i64() {
        return i.to_string();
    }
    if let Some(u) = v.as_u64() {
        return u.to_string();
    }
    match v.as_f64() {
        Some(f) if f.is_nan() => "nan".into(),
        Some(f) if f.is_infinite() => if f > 0.0 { "inf".into() } else { "-inf".into() },
        Some(f) => {
            let a = f.abs();
            if a != 0.0 && !(1e-4..1e16).contains(&a) {
                let e = format!("{f:e}"); // e.g. 1e20, 1.5e-5
                let (m, x) = e.split_once('e').unwrap();
                let x: i32 = x.parse().unwrap();
                format!("{m}e{}{:02}", if x < 0 { '-' } else { '+' }, x.abs())
            } else if f.fract() == 0.0 {
                format!("{f:.1}")
            } else {
                format!("{f}")
            }
        }
        None => v.to_string(),
    }
}

/// A key-frame condition of an fl2va request as SGLang lowers it (`_validate_conditions`, then the resolved
/// plan's material item): request order, the semantic index (0 or -1) and the pixel frame it binds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Keyframe {
    /// Index in the request's `conditions` (SGLang's `condition_index`).
    pub condition_index: usize,
    pub uri: String,
    /// The request's `frame_index`: 0 (first frame) or -1 (last frame).
    pub frame_index: i64,
    /// The pixel frame after 17n+5 alignment: `frame_index`, or frame_count - 1 for -1.
    pub resolved_frame_index: i64,
}

/// One POST /v1/videos request after SGLang's checks (R3 G3 / G4 / G6, G2b fl2va): the per-output seeds
/// (SGLang's `expand_request_outputs`), the x264 settings, what the job record echoes, and for fl2va the
/// key-frame conditions. For fl2va the canvas is resolved by the front door (`sgl_front`), which needs
/// the images (explicit ratios are any integer W:H; `auto` takes the first key frame's display size).
#[derive(Clone, Debug)]
pub struct VideoJob {
    pub task: crate::sgl_reserve::Task,
    /// The request with `seed` = the first output's seed. `aspect_ratio` is "16:9" for a t2va `auto`; for
    /// fl2va it is the request's string (`auto` or W:H as given) and the canvas comes from `sgl_front`.
    pub req: crate::sgl_prep::Request,
    /// The resolved quality tier (only "lossless" is served).
    pub quality: String,
    /// One seed per output: seed + i for a scalar seed, else the given list.
    pub seeds: Vec<u64>,
    pub encode: crate::sgl_decode::Encode,
    /// `quality` as the job record shows it: the request's explicit value, else SGLang's "standard".
    pub quality_echo: String,
    /// The request's `model`, which SGLang's job record echoes instead of the served model name.
    pub model: Option<String>,
    /// fl2va: the key frames in request order (one or two; signature [0], [-1] or [0, -1]). Empty for t2va.
    pub keyframes: Vec<Keyframe>,
    /// `imgvid_cond_noise_aug_for_inference` / `audio_cond_noise_aug_for_inference` as given (None = the
    /// task profile's default, applied by the pipeline).
    pub imgvid_noise_aug: Option<f64>,
    pub audio_noise_aug: Option<f64>,
}

impl VideoJob {
    pub fn outputs(&self) -> usize {
        self.seeds.len()
    }

    /// The request of output `i` (SGLang runs output i as the same request with seed = seeds[i]).
    pub fn output(&self, i: usize) -> crate::sgl_prep::Request {
        crate::sgl_prep::Request { seed: self.seeds[i], ..self.req.clone() }
    }
}

/// The video API's output count: `num_outputs_per_prompt`, else `n or 1`, clamped to [1, 10] (video_api.py).
const MAX_OUTPUTS: i64 = 10;

/// `OUTPUT_QUALITY_MAPPER` (+ "default" -> 50 for video), openai/utils.py `adjust_output_quality`.
fn output_quality_compression(q: &str) -> Option<i64> {
    match q {
        "maximum" => Some(100),
        "high" => Some(90),
        "medium" => Some(55),
        "low" => Some(35),
        "default" => Some(50),
        _ => None,
    }
}

/// `parse_video_job` without the per-output and encoding parts: output 0's request and the quality tier.
pub fn parse_video_request(body: &[u8]) -> Result<(crate::sgl_prep::Request, String), String> {
    parse_video_job(body).map(|j| (j.req, j.quality))
}

/// The body of POST /v1/videos -> the job, without touching any file or network: SGLang's synchronous
/// checks ([`parse_video_draft`]), then [`VideoDraft::finish`]. For t2va this is the whole POST surface
/// except the shape / prompt-length checks of `sgl_front::admit_video_post`; for fl2va SGLang's material
/// and geometry checks (prequeue) come between the two halves, so the server's POST handler must use
/// `sgl_front::admit_video_post`, which runs them in SGLang's order.
pub fn parse_video_job(body: &[u8]) -> Result<VideoJob, String> {
    parse_video_draft(body)?.finish()
}

/// `_parse_extra_value`: a string field holding JSON is decoded (`json.loads`), anything else is kept.
fn extra_value(v: &serde_json::Value, k: &str) -> Option<serde_json::Value> {
    match v.get(k) {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(s)) => match serde_json::from_str::<serde_json::Value>(s) {
            Ok(serde_json::Value::Null) => None,
            Ok(p) => Some(p),
            Err(_) => Some(serde_json::Value::String(s.clone())),
        },
        Some(x) => Some(x.clone()),
    }
}

/// `_require_int`: a JSON integer (not a bool, not a float).
fn require_int(x: Option<&serde_json::Value>, path: &str) -> Result<i64, String> {
    match x {
        Some(n) if n.is_i64() => Ok(n.as_i64().unwrap()),
        Some(n) if n.is_u64() => Ok(i64::MAX),
        _ => Err(format!("{path} must be an integer")),
    }
}

/// `_require_str`: a non-empty string.
fn require_str(x: Option<&serde_json::Value>, path: &str) -> Result<String, String> {
    match x {
        Some(serde_json::Value::String(s)) if !s.is_empty() => Ok(s.clone()),
        _ => Err(format!("{path} must be a non-empty string")),
    }
}

/// `_optional_unit_float` (build_request_extra).
fn optional_unit_float(x: Option<&serde_json::Value>, name: &str) -> Result<Option<f64>, String> {
    match x {
        None => Ok(None),
        Some(n) if n.is_number() => {
            let f = n.as_f64().unwrap();
            if !(0.0..=1.0).contains(&f) {
                return Err(format!("{name} must be in [0, 1]"));
            }
            Ok(Some(f))
        }
        Some(_) => Err(format!("{name} must be a number")),
    }
}

/// `minimax_h3_align_frame_count(int(round(duration * 24)))`.
fn aligned_frame_count(duration: f64) -> i64 {
    let c = (duration * crate::sgl_prep::FPS as f64).round_ties_even() as i64;
    if c <= 0 { 1 } else { c + (5 - c).rem_euclid(17) }
}

/// `MiniMaxH3TaskProfile.rule_for` of SGLang's task table: whether (role, type) is admitted for the task and
/// whether it requires a frame_index.
fn condition_rule(task: crate::sgl_reserve::Task, role: &str, ty: &str) -> Option<bool> {
    use crate::sgl_reserve::Task;
    match (task, role, ty) {
        (Task::Fl2va | Task::Ref2va, "keyframe", "image") => Some(true),
        (Task::Ref2va, "reference", "image" | "video" | "video_audio" | "audio") => Some(false),
        _ => None,
    }
}

/// One condition after `_validate_conditions`.
struct CondEntry {
    ty: String,
    uri: String,
    role: String,
    frame_index: Option<i64>,
    resolved: Option<i64>,
    start_time_seconds: f64,
}

/// One ref2va condition in request order (`MiniMaxH3Material` fields the pre-queue and stages read).
#[derive(Clone, Debug, PartialEq)]
pub struct RefCondition {
    pub condition_index: usize,
    /// image | audio | video | video_audio
    pub ty: String,
    /// keyframe | reference
    pub role: String,
    pub uri: String,
    pub frame_index: Option<i64>,
    pub resolved_frame_index: Option<i64>,
    pub start_time_seconds: f64,
}

impl RefCondition {
    /// `rule.material_chain` (task_profiles.py): image keyframe -> image.target_canvas; image reference ->
    /// image.reference_preserve; audio -> audio; video / video_audio -> <type>.reference_preserve.
    pub fn material_chain(&self) -> &'static str {
        match (self.role.as_str(), self.ty.as_str()) {
            ("keyframe", _) => "image.target_canvas",
            (_, "image") => "image.reference_preserve",
            (_, "audio") => "audio",
            (_, "video") => "video.reference_preserve",
            _ => "video_audio.reference_preserve",
        }
    }
}

/// `_validate_conditions` (request_validation.py) for SGLang's three task profiles; texts verbatim.
fn validate_conditions(task: crate::sgl_reserve::Task, conditions: Option<&serde_json::Value>,
                       frame_count: Option<i64>) -> Result<Vec<CondEntry>, String> {
    use crate::sgl_reserve::Task;
    let name = py_repr(&serde_json::Value::String(task_name(task).into()));
    let list: &[serde_json::Value] = match conditions {
        None => &[],
        Some(serde_json::Value::Array(a)) => a,
        Some(_) => return Err("conditions must be a list".into()),
    };
    if task == Task::T2va {
        if !list.is_empty() {
            return Err(format!("conditions must be empty for task {name} (got {} entries)", list.len()));
        }
        return Ok(Vec::new());
    }
    if list.is_empty() {
        return Err(format!("conditions requires at least one entry for task {name}"));
    }
    if task == Task::Fl2va && list.len() > 2 {
        return Err(format!("conditions allows at most 2 entries for task {name}, got {}", list.len()));
    }
    let aligned = frame_count.map(|c| if c <= 0 { 1 } else { c + (5 - c).rem_euclid(17) });
    let mut out = Vec::with_capacity(list.len());
    let mut seen: Vec<(i64, usize)> = Vec::new();
    for (i, c) in list.iter().enumerate() {
        let cpath = format!("conditions[{i}]");
        let obj = c.as_object().ok_or_else(|| format!("{cpath} must be an object"))?;
        let mut unknown: Vec<&String> =
            obj.keys().filter(|k| !["type", "uri", "role", "frame_index", "start_time_seconds"].contains(&k.as_str())).collect();
        if !unknown.is_empty() {
            unknown.sort();
            let l = serde_json::Value::Array(unknown.into_iter().map(|k| serde_json::Value::String(k.clone())).collect());
            return Err(format!("{cpath} has unknown fields: {}", py_repr(&l)));
        }
        let field = |k: &str| obj.get(k).filter(|x| !x.is_null());
        let role = require_str(obj.get("role"), &format!("{cpath}.role"))?;
        if role != "keyframe" && role != "reference" {
            return Err(format!("{cpath}.role must be keyframe or reference, got {}",
                               py_repr(&serde_json::Value::String(role))));
        }
        let ty = require_str(obj.get("type"), &format!("{cpath}.type"))?;
        let requires_fi = condition_rule(task, &role, &ty).ok_or_else(|| {
            format!("{cpath}: task {name} does not allow condition role={} type={}",
                    py_repr(&serde_json::Value::String(role.clone())), py_repr(&serde_json::Value::String(ty.clone())))
        })?;
        let uri = require_str(obj.get("uri"), &format!("{cpath}.uri"))?;
        let (mut frame_index, mut resolved) = (None, None);
        if requires_fi {
            let fi = require_int(obj.get("frame_index"), &format!("{cpath}.frame_index"))?;
            let n = aligned.ok_or_else(|| format!("{cpath}.frame_index requires a resolved target duration"))?;
            let r = if fi == -1 {
                n - 1
            } else if (0..n).contains(&fi) {
                fi
            } else {
                return Err(format!("{cpath}.frame_index must be -1 or in [0, {n}) after 17n+5 frame alignment, got {}",
                                   py_str(obj.get("frame_index").unwrap())));
            };
            if let Some((_, j)) = seen.iter().find(|(x, _)| *x == r) {
                return Err(format!("{cpath}.frame_index resolves to {r}, already bound by conditions[{j}]"));
            }
            seen.push((r, i));
            frame_index = Some(fi);
            resolved = Some(r);
        } else if field("frame_index").is_some() {
            return Err(format!("{cpath}.frame_index is not allowed for role={}", py_repr(&serde_json::Value::String(role))));
        }
        // _optional_nonnegative_finite_float, then the type rule
        let mut start_time_seconds = 0.0;
        match field("start_time_seconds") {
            None => {}
            Some(x) if !x.is_number() => return Err(format!("{cpath}.start_time_seconds must be a number")),
            Some(x) => {
                let f = x.as_f64().unwrap();
                if !f.is_finite() || f < 0.0 {
                    return Err(format!("{cpath}.start_time_seconds must be a non-negative finite number"));
                }
                if ty != "video" && ty != "video_audio" {
                    return Err(format!("{cpath}.start_time_seconds is only allowed for video or video_audio references"));
                }
                start_time_seconds = f;
            }
        }
        out.push(CondEntry { ty, uri, role, frame_index, resolved, start_time_seconds });
    }
    Ok(out)
}

/// The model card's input limits for H3-Base-Ref2VA (README "Model Variants and Input Specifications"): at most 9
/// images, 3 videos and 3 audio clips, and at most 12 files in all. Every condition is one file: an image (key frame
/// or reference), a video (`video` or `video_audio`, its soundtrack inside the same file) or an audio clip.
pub const REF2VA_MAX_IMAGES: usize = 9;
pub const REF2VA_MAX_VIDEOS: usize = 3;
pub const REF2VA_MAX_AUDIOS: usize = 3;
pub const REF2VA_MAX_FILES: usize = 12;

/// ref2va's reference counts against the model card's limits, checked on the request body alone (before any work
/// directory, media download or queue): each kind first, then the total, as vLLM-Omni 0.34.0's
/// `_validate_ref2va_reference_counts` (encoder_processing.py); the text names the kind, its limit and the count.
/// SGLang 0.5.23 has no such check (it accepts 15 files); this is mxh3's rejection, HTTP 400.
fn validate_reference_counts(conds: &[CondEntry]) -> Result<(), String> {
    let count = |tys: &[&str]| conds.iter().filter(|c| tys.contains(&c.ty.as_str())).count();
    let (images, videos, audios) = (count(&["image"]), count(&["video", "video_audio"]), count(&["audio"]));
    for (kind, n, max) in [("image", images, REF2VA_MAX_IMAGES), ("video", videos, REF2VA_MAX_VIDEOS),
                           ("audio", audios, REF2VA_MAX_AUDIOS)] {
        if n > max {
            return Err(format!("ref2va accepts at most {max} {kind} references (model card limit), got {n}"));
        }
    }
    if conds.len() > REF2VA_MAX_FILES {
        return Err(format!("ref2va accepts at most {REF2VA_MAX_FILES} reference files in total (images, videos and \
                            audio; model card limit), got {} ({images} images, {videos} videos, {audios} audio)",
                           conds.len()));
    }
    Ok(())
}

fn task_name(t: crate::sgl_reserve::Task) -> &'static str {
    match t {
        crate::sgl_reserve::Task::T2va => "t2va",
        crate::sgl_reserve::Task::Fl2va => "fl2va",
        crate::sgl_reserve::Task::Ref2va => "ref2va",
    }
}

/// `_validate_keyframe_conditions`: the ordered first / last signature, and ref2va's reference rule.
fn validate_keyframe_signature(task: crate::sgl_reserve::Task, conds: &[CondEntry]) -> Result<(), String> {
    let fis: Vec<i64> = conds.iter().filter(|c| c.role == "keyframe").map(|c| c.frame_index.unwrap_or_default()).collect();
    if !crate::sgl_prep::FL2VA_KEYFRAME_SIGNATURES.contains(&fis.as_slice()) {
        let l = format!("[{}]", fis.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", "));
        return Err(format!("conditions for task {} must include one or two ordered image/keyframe entries with \
                            frame_index [0], [-1], or [0, -1], got {l}",
                           py_repr(&serde_json::Value::String(task_name(task).into()))));
    }
    if task == crate::sgl_reserve::Task::Ref2va && !conds.iter().any(|c| c.role == "reference") {
        return Err("ref2va keyframes require at least one reference condition; use task 'fl2va' for keyframe-only \
                    generation".into());
    }
    Ok(())
}

/// A request after SGLang's synchronous checks, before its pre-queue material / geometry checks and the
/// output expansion (see [`VideoDraft::finish`]).
#[derive(Clone, Debug)]
pub struct VideoDraft {
    pub task: crate::sgl_reserve::Task,
    pub prompt: String,
    pub short_edge: i64,
    /// `target.aspect_ratio` as given.
    pub aspect_ratio: String,
    /// 0 while `duration_deferred` (ref2va without target.duration_seconds; the pre-queue sets it).
    pub duration_seconds: f64,
    /// `minimax_h3_align_frame_count(round(duration * 24))`; 0 while deferred.
    pub frame_count: i64,
    /// ref2va: the duration comes from the one audio-bearing reference (`deferred_from_audio_reference`).
    pub duration_deferred: bool,
    pub keyframes: Vec<Keyframe>,
    /// ref2va: every condition in request order (key frames included); empty for t2va / fl2va.
    pub ref_conditions: Vec<RefCondition>,
    /// `reference_resize_mode` as SGLang normalizes it (strip + lower); "diffusers" when absent.
    pub reference_resize_mode: String,
    steps: usize,
    flow_shift: Option<f64>,
    audio_flow_shift: Option<f64>,
    seed: u64,
    seed_list: Option<Vec<u64>>,
    outputs: usize,
    quality: String,
    quality_echo: String,
    model: Option<String>,
    preset: Option<String>,
    compression: Option<i64>,
    imgvid_noise_aug: Option<f64>,
    audio_noise_aug: Option<f64>,
}

/// pydantic 2.14's documentation links (the version in SGLang 0.5.23's environment), as its error texts print them.
const PYDANTIC_ERRORS_URL: &str = "https://errors.pydantic.dev/2.14/v/";

/// pydantic-core's `input_value` in an error text: the Python repr, cut to its first 25 and last 24 UTF-8 bytes
/// around "..." when it is longer than 50 bytes (the head ends and the tail starts on a character boundary: the
/// head rounds down, the tail up).
pub fn pydantic_input_value(repr: &str) -> String {
    if repr.len() <= 50 {
        return repr.to_string();
    }
    let mut head = 25;
    while !repr.is_char_boundary(head) {
        head -= 1;
    }
    let mut tail = repr.len() - 24;
    while !repr.is_char_boundary(tail) {
        tail += 1;
    }
    format!("{}...{}", &repr[..head], &repr[tail..])
}

/// Python's type name of a JSON value as `json.loads` gives it.
fn py_type_name(v: &serde_json::Value) -> &'static str {
    match v {
        serde_json::Value::Null => "NoneType",
        serde_json::Value::Bool(_) => "bool",
        serde_json::Value::Number(n) if n.is_i64() || n.is_u64() => "int",
        serde_json::Value::Number(_) => "float",
        serde_json::Value::String(_) => "str",
        serde_json::Value::Array(_) => "list",
        serde_json::Value::Object(_) => "dict",
    }
}

/// Python truthiness of a JSON value.
fn py_truthy(v: &serde_json::Value) -> bool {
    match v {
        serde_json::Value::Null => false,
        serde_json::Value::Bool(b) => *b,
        serde_json::Value::Number(n) => n.as_f64() != Some(0.0),
        serde_json::Value::String(t) => !t.is_empty(),
        serde_json::Value::Array(a) => !a.is_empty(),
        serde_json::Value::Object(m) => !m.is_empty(),
    }
}

/// `video_api._is_probably_video_source` for a JSON value: a `data:video` URL, or a path whose extension (query and
/// fragment cut, as `os.path.splitext` finds it) is a video one. Only strings can be sources here.
fn sglang_is_video_source(v: Option<&serde_json::Value>) -> bool {
    let Some(serde_json::Value::String(src)) = v else { return false };
    if src.to_lowercase().starts_with("data:video") {
        return true;
    }
    let name = src.split('?').next().unwrap_or("").split('#').next().unwrap_or("");
    let base = name.rsplit('/').next().unwrap_or("");
    let stem = base.trim_start_matches('.');
    let ext = match stem.rfind('.') {
        Some(i) => stem[i..].to_lowercase(),
        None => return false,
    };
    [".avi", ".gif", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".webm"].contains(&ext.as_str())
}

/// `video_api.flatten_extra_params`: `extra_params` (an object, or a string holding one) merged under the keys
/// already there, and `guardrails` copied to `use_guardrails` unless that is set.
fn sglang_flatten_extra_params(m: &mut serde_json::Map<String, serde_json::Value>) {
    let ep = match m.remove("extra_params") {
        Some(serde_json::Value::String(t)) => serde_json::from_str::<serde_json::Value>(&t).ok(),
        other => other,
    };
    let guardrails = match ep {
        Some(serde_json::Value::Object(ep)) => {
            let g = ep.get("guardrails").cloned();
            for (k, x) in ep {
                m.entry(k).or_insert(x);
            }
            g
        }
        _ => m.get("guardrails").cloned(),
    };
    if let Some(g) = guardrails {
        m.entry("use_guardrails").or_insert(g);
    }
}

/// SGLang 0.5.23's JSON body up to `VideoGenerationsRequest(**payload)` (`video_api.create_video`, the non-multipart
/// branch), with its texts: `request.json()`, where a body that does not parse is `{}`; `dict(body or {})`, whose
/// errors and pairs follow Python's `dict` of a JSON value; `extra_body`, then `extra_json` (each an object or a
/// string holding one, flattened) merged under the keys already there; `flatten_extra_params`; `video_url` to
/// `video_path`, and `reference_url` / `input_reference` to `video_path` when they look like video; then pydantic's
/// check of `prompt` (required, a string). Returns the body as an object (`dict(body or {})`) and the merged payload.
///
/// Not reproduced: an `extra_body` / `extra_json` string that is not JSON (SGLang answers with Python's JSON
/// decoder text; here it is not merged), `reference_url` image downloads, pydantic's errors on fields other than
/// `prompt` (SGLang lists them in the same text), JSON that Python reads and serde_json does not (NaN, Infinity) or
/// reads differently (integers past 64 bits become floats).
pub fn sglang_json_payload(body: &[u8])
    -> Result<(serde_json::Map<String, serde_json::Value>, serde_json::Map<String, serde_json::Value>), String> {
    use serde_json::Value;
    let bad = |e: String| format!("Invalid request body: {e}");
    let parsed: Value = serde_json::from_slice(body).unwrap_or(Value::Object(Default::default()));
    // dict(body or {})
    let mut obj = serde_json::Map::new();
    let mut non_str_key = false;
    if py_truthy(&parsed) {
        match &parsed {
            Value::Object(m) => obj = m.clone(),
            Value::Number(_) | Value::Bool(_) => {
                return Err(bad(format!("'{}' object is not iterable", py_type_name(&parsed))));
            }
            Value::String(_) => {
                // a str's elements are its characters, each of length 1
                return Err(bad("dictionary update sequence element #0 has length 1; 2 is required".into()));
            }
            Value::Array(items) => {
                for (i, item) in items.iter().enumerate() {
                    let pair: Vec<Value> = match item {
                        Value::String(t) => t.chars().map(|c| Value::String(c.to_string())).collect(),
                        Value::Array(a) => a.clone(),
                        Value::Object(m) => m.keys().map(|k| Value::String(k.clone())).collect(),
                        _ => return Err(bad(format!("cannot convert dictionary update sequence element #{i} to a sequence"))),
                    };
                    if pair.len() != 2 {
                        return Err(bad(format!("dictionary update sequence element #{i} has length {}; 2 is required",
                                               pair.len())));
                    }
                    match &pair[0] {
                        Value::String(k) => {
                            obj.insert(k.clone(), pair[1].clone());
                        }
                        Value::Array(_) | Value::Object(_) => {
                            return Err(bad(format!("unhashable type: '{}'", py_type_name(&pair[0]))));
                        }
                        _ => non_str_key = true,
                    }
                }
            }
            Value::Null => {}
        }
    }
    let mut payload = obj.clone();
    for key in ["extra_body", "extra_json"] {
        let extra = match payload.shift_remove(key) {
            Some(Value::String(t)) => serde_json::from_str::<Value>(&t).ok(),
            other => other,
        };
        if let Some(Value::Object(mut extra)) = extra {
            sglang_flatten_extra_params(&mut extra);
            for (k, x) in extra {
                payload.entry(k).or_insert(x);
            }
        }
    }
    sglang_flatten_extra_params(&mut payload);
    let truthy = |m: &serde_json::Map<String, Value>, k: &str| m.get(k).is_some_and(py_truthy);
    if truthy(&payload, "video_url") && !truthy(&payload, "video_path") {
        let url = payload["video_url"].clone();
        payload.insert("video_path".into(), url);
    }
    for key in ["reference_url", "input_reference"] {
        if sglang_is_video_source(payload.get(key)) {
            let src = payload[key].clone();
            payload.entry("video_path").or_insert(src);
        }
    }
    if non_str_key {
        return Err(bad("keywords must be strings".into()));
    }
    // pydantic: prompt is a required str
    let (msg, kind, input) = match payload.get("prompt") {
        None => ("Field required", "missing", Value::Object(payload.clone())),
        Some(Value::String(_)) => return Ok((obj, payload)),
        Some(x) => ("Input should be a valid string", "string_type", x.clone()),
    };
    Err(bad(format!("1 validation error for VideoGenerationsRequest\nprompt\n  {msg} [type={kind}, input_value={}, \
                     input_type={}]\n    For further information visit {PYDANTIC_ERRORS_URL}{kind}",
                    pydantic_input_value(&py_repr(&input)), py_type_name(&input))))
}

/// SGLang 0.5.23's synchronous POST /v1/videos checks, in its order (texts verbatim):
/// the body and pydantic's `prompt` check ([`sglang_json_payload`]);
/// `MiniMaxH3VideoAdapter.validate_transport_options` and `lower_video_request_kwargs`;
/// `build_sampling_params` (`_validate_positive_int`); `SamplingParams._validate` (seed, x264_preset,
/// num_inference_steps) and `MiniMaxH3SamplingParams._validate` (flow_shift, the int64 seed bounds,
/// reference_resize_mode); output_quality; `build_request_extra` (the two noise-augmentation fields, then
/// `minimax_h3_validate_canonical_request`: prompt, target, conditions, key-frame signature). ref2va is then
/// refused (not served by mxh3). Pydantic's own type errors on the transport fields are not reproduced.
pub fn parse_video_draft(body: &[u8]) -> Result<VideoDraft, String> {
    use crate::sgl_reserve::Task;
    let (obj, payload) = sglang_json_payload(body)?;
    // The checks below read the body's own fields; the payload's merged extra fields only give the prompt.
    let v = serde_json::Value::Object(obj);
    let field = |k: &str| v.get(k).filter(|x| !x.is_null());
    let positive_float = |k: &str, msg: &str| -> Result<Option<f64>, String> {
        match field(k) {
            None => Ok(None),
            Some(x) if x.is_boolean() => Err(msg.to_string()),
            Some(x) => {
                let f = x.as_f64().or_else(|| x.as_str().and_then(|s| s.trim().parse::<f64>().ok())).ok_or(msg)?;
                if f.is_finite() && f > 0.0 { Ok(Some(f)) } else { Err(msg.to_string()) }
            }
        }
    };
    // validate_transport_options
    let task_s = match v.get("task") {
        None | Some(serde_json::Value::Null) => {
            return Err("task is required for MiniMax H3; supported tasks: fl2va, ref2va, t2va".into())
        }
        Some(serde_json::Value::String(t)) if !t.trim().is_empty() => t.clone(),
        Some(_) => return Err("task must be a non-empty string for MiniMax H3".into()),
    };
    let task = match Task::parse(&task_s) {
        Some(t) => t,
        None => {
            return Err(format!("unsupported MiniMax H3 task {}; supported tasks: fl2va, ref2va, t2va",
                               py_repr(&serde_json::Value::String(task_s))))
        }
    };
    let audio_flow_shift = positive_float("audio_flow_shift", "audio_flow_shift must be a positive finite float")?;
    if field("audio_guidance_scale").is_some() {
        return Err("audio_guidance_scale is not supported: MiniMax H3 serves only the CFG-distilled \
                    single-positive-branch checkpoint".into());
    }
    if let Some(m) = field("output_mode") {
        if m.as_str() != Some("decoded_files") {
            return Err(format!("MiniMax H3 SGLang backend only supports output_mode='decoded_files', got {}",
                               py_repr(m)));
        }
    }
    if field("enable_frame_interpolation").and_then(|x| x.as_bool()).unwrap_or(false) {
        return Err("MiniMax H3 does not support enable_frame_interpolation: the accepted delivery contract is \
                    the canonical 24 fps output".into());
    }
    if field("enable_upscaling").and_then(|x| x.as_bool()).unwrap_or(false) {
        return Err("MiniMax H3 does not support enable_upscaling: the accepted delivery contract is the resolved \
                    target canvas".into());
    }
    // lower_video_request_kwargs
    for k in ["num_frames", "fps"] {
        if field(k).is_some() {
            return Err(format!("{k} is not supported: MiniMax H3 derives the temporal shape from \
                                target.duration_seconds"));
        }
    }
    for k in ["guidance_scale", "guidance_scale_2", "true_cfg_scale", "negative_prompt"] {
        if field(k).is_some() {
            return Err(format!("{k} is not supported: MiniMax H3 serves only the CFG-distilled \
                                single-positive-branch checkpoint"));
        }
    }
    let quality = match field("quality") {
        None => DEFAULT_QUALITY.to_string(),
        Some(q) => match q.as_str() {
            Some(s) if QUALITY_LEVELS.contains(&s) => s.to_string(),
            _ => return Err(format!("quality must be one of ['exact', 'lossless', 'high'], got {}", py_repr(q))),
        },
    };
    // the output count (video_api: num_outputs_per_prompt, else n or 1, clamped to [1, 10])
    let count = |x: &serde_json::Value| -> Result<i64, String> {
        match x {
            serde_json::Value::Number(n) if n.is_i64() || n.is_u64() => Ok(n.as_i64().unwrap_or(i64::MAX)),
            _ => Err(format!("num_outputs_per_prompt must be an integer, got {}", py_repr(x))),
        }
    };
    let outputs = match field("num_outputs_per_prompt") {
        Some(x) => count(x)?,
        None => match field("n") {
            None => 1,
            Some(x) => match count(x)? {
                0 => 1,
                k => k,
            },
        },
    }
    .clamp(1, MAX_OUTPUTS) as usize;
    // build_sampling_params: _validate_positive_int (pydantic has already made a bool an int)
    if let Some(x) = field("num_inference_steps") {
        let i = match x {
            serde_json::Value::Bool(b) => Some(*b as i64),
            n if n.is_i64() => n.as_i64(),
            _ => None,
        };
        if matches!(i, Some(i) if i <= 0) {
            return Err("num_inference_steps must be positive".into());
        }
    }
    // SamplingParams._validate: seed, then x264_preset, then num_inference_steps
    let seed_list: Option<Vec<u64>> = match field("seed") {
        Some(serde_json::Value::Array(a)) => {
            if a.is_empty() {
                return Err("seed list must not be empty".into());
            }
            let mut out = Vec::with_capacity(a.len());
            for x in a {
                match x.as_u64() {
                    Some(u) if !x.is_boolean() => out.push(u),
                    _ => return Err(format!("seed list must contain non-negative ints, got {}", py_repr(&v["seed"]))),
                }
            }
            Some(out)
        }
        _ => None,
    };
    let seed = match field("seed") {
        None => DEFAULT_SEED,
        Some(serde_json::Value::Array(_)) => seed_list.as_ref().unwrap()[0],
        Some(x) if x.is_boolean() || !(x.is_i64() || x.is_u64()) => return Err("seed must be an integer".into()),
        Some(x) => match (x.as_i64(), x.as_u64()) {
            (Some(i), _) if i < 0 => {
                return Err(format!("seed must be a non-negative int or list of ints, got {i}"))
            }
            (_, Some(u)) => u,
            _ => return Err("seed must be an integer".into()),
        },
    };
    let preset = match field("x264_preset") {
        None => None,
        Some(serde_json::Value::String(p)) if crate::sgl_decode::X264_PRESETS.contains(&p.as_str()) => Some(p.clone()),
        Some(p) => {
            return Err(format!("x264_preset must be one of {}, got {}", crate::sgl_decode::X264_PRESETS.join(", "),
                               py_repr(p)))
        }
    };
    let steps = match field("num_inference_steps") {
        None => DEFAULT_STEPS,
        Some(serde_json::Value::Bool(true)) => 1,
        Some(x) => match x.as_u64() {
            Some(n) if n > 0 => n as usize,
            _ => return Err(format!("num_inference_steps must be a positive int, got {}", py_repr(x))),
        },
    };
    // MiniMaxH3SamplingParams._validate: flow_shift, the int64 seed bound, seed + outputs, reference_resize_mode
    let flow_shift = match field("flow_shift") {
        None => None,
        Some(x) if x.is_boolean() || !x.is_number() => return Err("flow_shift must be a number".into()),
        Some(x) => {
            let f = x.as_f64().unwrap();
            if !f.is_finite() || f <= 0.0 {
                return Err("flow_shift must be a positive finite number".into());
            }
            Some(f)
        }
    };
    let all_seeds: Vec<u64> = seed_list.clone().unwrap_or_else(|| vec![seed]);
    if let Some(u) = all_seeds.iter().find(|&&u| u > MAX_SIGNED_SEED) {
        return Err(format!("MiniMax H3 seed must not exceed the signed int64 maximum, got {u}"));
    }
    if seed_list.is_none() && seed.checked_add(outputs as u64 - 1).is_none_or(|top| top > MAX_SIGNED_SEED) {
        return Err("MiniMax H3 scalar seed plus output index must fit the signed int64 upper bound".into());
    }
    let mut reference_resize_mode = "diffusers".to_string();
    if let Some(m) = extra_value(&v, "reference_resize_mode") {
        let s = match &m {
            serde_json::Value::String(s) => s.clone(),
            other => py_repr(other),
        };
        let s = py_strip(&s).to_lowercase();
        if !["match", "max", "diffusers"].contains(&s.as_str()) {
            return Err(format!("reference_resize_mode must be one of {{'match', 'max', 'diffusers'}}, got {}",
                               py_repr(&serde_json::Value::String(s))));
        }
        reference_resize_mode = s;
    }
    // output_quality -> output_compression (build_sampling_params)
    let compression = match field("output_compression") {
        Some(x) => match x.as_i64() {
            Some(c) if !x.is_boolean() => Some(c),
            _ => return Err(format!("output_compression must be an integer, got {}", py_repr(x))),
        },
        None => match field("output_quality") {
            None => None,
            Some(q) => match q.as_str().and_then(output_quality_compression) {
                Some(c) => Some(c),
                None => {
                    return Err(format!("Invalid output_quality {}. Expected one of: ['maximum', 'high', 'medium', \
                                        'low', 'default']", py_repr(q)))
                }
            },
        },
    };
    // build_request_extra: the noise-augmentation fields, then minimax_h3_validate_canonical_request
    let imgvid_noise_aug = optional_unit_float(extra_value(&v, "imgvid_cond_noise_aug_for_inference").as_ref(),
                                               "imgvid_cond_noise_aug_for_inference")?;
    let audio_noise_aug = optional_unit_float(extra_value(&v, "audio_cond_noise_aug_for_inference").as_ref(),
                                              "audio_cond_noise_aug_for_inference")?;
    let prompt = match payload.get("prompt") {
        Some(serde_json::Value::String(p)) if !p.is_empty() => p.clone(),
        _ => return Err("prompt must be a non-empty string".into()),
    };
    // _validate_target
    let target = extra_value(&v, "target");
    let t = match &target {
        Some(t) if t.is_object() => t,
        _ => return Err("target is required and must be an object".into()),
    };
    let short_edge = match t.get("short_edge") {
        Some(x) if !x.is_boolean() && (x.is_i64() || x.is_u64()) => x.as_i64().unwrap_or(i64::MAX),
        _ => return Err("target.short_edge must be an integer".into()),
    };
    if short_edge <= 0 {
        return Err(format!("target.short_edge must be positive, got {short_edge}"));
    }
    let aspect = match t.get("aspect_ratio") {
        Some(serde_json::Value::String(a)) if !a.is_empty() => a.clone(),
        _ => return Err("target.aspect_ratio must be a non-empty string".into()),
    };
    if task != Task::Fl2va && aspect != "auto" && !T2VA_ASPECT_RATIOS.contains(&aspect.as_str()) {
        return Err(format!("target.aspect_ratio for task {} must be 'auto' or one of ['21:9', '16:9', '4:3', \
                            '1:1', '3:4', '9:16'], got {}", py_repr(&serde_json::Value::String(task_name(task).into())),
                           py_repr(&serde_json::Value::String(aspect))));
    }
    let duration = match t.get("duration_seconds").filter(|x| !x.is_null()) {
        // ref2va may derive its duration from an audio reference
        None if task == Task::Ref2va => None,
        None => return Err("target.duration_seconds is required".into()),
        Some(d) if d.is_boolean() || !d.is_number() => return Err("target.duration_seconds must be a number".into()),
        Some(d) => {
            let f = d.as_f64().unwrap();
            if f <= 0.0 {
                return Err("target.duration_seconds must be positive".into());
            }
            if !(crate::sgl_prep::MIN_DURATION_S..=crate::sgl_prep::MAX_DURATION_S).contains(&f) {
                return Err(format!("target.duration_seconds must be in [4, 15], got {}", py_str(d)));
            }
            Some(f)
        }
    };
    let frame_count = duration.map(aligned_frame_count);
    let requested = duration.map(|d| (d * crate::sgl_prep::FPS as f64).round_ties_even() as i64);
    let conditions = extra_value(&v, "conditions");
    let conds = validate_conditions(task, conditions.as_ref(), requested)?;
    if task == Task::Ref2va {
        validate_reference_counts(&conds)?;
    }
    if task == Task::Fl2va || (task == Task::Ref2va && conds.iter().any(|c| c.role == "keyframe")) {
        validate_keyframe_signature(task, &conds)?;
    }
    if duration.is_none() {
        let sources = conds.iter().filter(|c| ["audio", "video", "video_audio"].contains(&c.ty.as_str())).count();
        if sources == 0 {
            return Err("target.duration_seconds is required, or exactly one audio reference to derive duration from \
                        (including video/video_audio soundtracks; task 'ref2va')".into());
        }
        if sources > 1 {
            return Err("target.duration_seconds is required when multiple audio-bearing references are provided".into());
        }
    }
    let keyframes = conds
        .iter()
        .enumerate()
        .filter(|(_, c)| c.role == "keyframe")
        .map(|(i, c)| Keyframe { condition_index: i, uri: c.uri.clone(), frame_index: c.frame_index.unwrap(),
                                 resolved_frame_index: c.resolved.unwrap() })
        .collect();
    let ref_conditions = if task == Task::Ref2va {
        conds
            .iter()
            .enumerate()
            .map(|(i, c)| RefCondition { condition_index: i, ty: c.ty.clone(), role: c.role.clone(), uri: c.uri.clone(),
                                         frame_index: c.frame_index, resolved_frame_index: c.resolved,
                                         start_time_seconds: c.start_time_seconds })
            .collect()
    } else {
        Vec::new()
    };
    let quality_echo = match field("quality") {
        Some(serde_json::Value::String(q)) => q.clone(),
        _ => "standard".to_string(),
    };
    let model = match field("model") {
        Some(serde_json::Value::String(m)) => Some(m.clone()),
        _ => None,
    };
    Ok(VideoDraft {
        task,
        prompt,
        short_edge,
        aspect_ratio: aspect,
        duration_seconds: duration.unwrap_or(0.0),
        frame_count: frame_count.unwrap_or(0),
        duration_deferred: duration.is_none(),
        keyframes,
        ref_conditions,
        reference_resize_mode,
        steps,
        flow_shift,
        audio_flow_shift,
        seed,
        seed_list,
        outputs,
        quality,
        quality_echo,
        model,
        preset,
        compression,
        imgvid_noise_aug,
        audio_noise_aug,
    })
}

impl VideoDraft {
    /// After SGLang's pre-queue checks: `expand_request_outputs` (the seed list length), then what mxh3 does
    /// not serve (400 as well): quality other than lossless, short_edge under SHORT_EDGE_MIN, and
    /// output_compression outside 10..=100 (SGLang accepts it and fails the job after generation: "video
    /// quality must be between 1 and 10"). `auto` resolves to 16:9 for t2va here.
    pub fn finish(self) -> Result<VideoJob, String> {
        let outputs = self.outputs;
        let seeds: Vec<u64> = match self.seed_list {
            Some(l) if l.len() == outputs => l,
            Some(l) => {
                return Err(format!("seed list length must match num_outputs_per_prompt ({outputs}) or total outputs \
                                    ({outputs}), got {}", l.len()))
            }
            None => (0..outputs as u64).map(|i| self.seed + i).collect(),
        };
        if self.quality != "lossless" {
            return Err(format!("quality {} is not served by mxh3 (the lossless tier only)",
                               py_repr(&serde_json::Value::String(self.quality))));
        }
        let short_edge = self.short_edge;
        if short_edge < SHORT_EDGE_MIN {
            return Err(format!("target.short_edge {short_edge} is not served by mxh3: the smallest is {SHORT_EDGE_MIN} \
                                (below it a canvas side is under the 256 px video-VAE tile)"));
        }
        let encode = crate::sgl_decode::Encode { compression: self.compression, preset: self.preset };
        if encode.crf().is_none() {
            return Err(format!("output_compression {} is not served: video quality must be between 1 and 10, i.e. \
                                output_compression 10-100 (SGLang accepts this request and fails the job after \
                                generation with that error)", self.compression.unwrap_or_default()));
        }
        let t2va_auto = self.task == crate::sgl_reserve::Task::T2va && self.aspect_ratio == "auto";
        let req = crate::sgl_prep::Request {
            prompt: self.prompt,
            short_edge,
            aspect_ratio: if t2va_auto { AUTO_ASPECT_RATIO.to_string() } else { self.aspect_ratio },
            duration_seconds: self.duration_seconds,
            steps: self.steps,
            flow_shift: self.flow_shift.unwrap_or(DEFAULT_FLOW_SHIFT),
            audio_flow_shift: self.audio_flow_shift.unwrap_or(DEFAULT_AUDIO_FLOW_SHIFT),
            seed: seeds[0],
        };
        Ok(VideoJob {
            task: self.task,
            req,
            quality: self.quality,
            seeds,
            encode,
            quality_echo: self.quality_echo,
            model: self.model,
            keyframes: self.keyframes,
            imgvid_noise_aug: self.imgvid_noise_aug,
            audio_noise_aug: self.audio_noise_aug,
        })
    }
}

#[cfg(all(feature = "sgl-gate", feature = "nccl-a2a"))]
pub mod device {
    //! S3b-3's decode + MP4 stage (bin/s3b_loop_decode_gate.rs, gated bitwise down to the MP4 bytes) as
    //! a reusable object: every rank decodes its video tiles, rank 0 decodes the audio and encodes.
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::process::{Child, Command, Stdio};
    use std::sync::mpsc;
    use std::thread::JoinHandle;
    use std::time::Instant;

    use crate::sgl_audio::AudioDecoder;
    use crate::sgl_decode::{
        ffmpeg_args, finish_chunks, frames_u8, reverse_normalize, unpack_audio, unpatchify_video, wav_f32,
        STREAMED_VIDEO_QUEUE_BYTES,
    };
    use crate::sgl_loop::device::Loop;
    use crate::sgl_prep::Geometry;
    use crate::sgl_vae::{canvas_tile_batches, temporal_plan, temporal_writes, VideoDecoder, VideoVae, TILE_WORLD};
    use mxh3_kernels::ops::{DeviceBuf, Ops};
    use mxh3_kernels::sgl::{rt, vae::Vae, DevPtr, Sgl};

    const AUDIO_CH: i64 = 2;
    const AUDIO_DIM: i64 = 32;

    /// R3 G8b N3 (12-09): `IG_MXH3_ENCODER_NO_THP=1` starts the ffmpeg child with PR_SET_THP_DISABLE (kept over
    /// execve), so the encoder's buffers take no transparent huge pages and its page faults never enter direct
    /// compaction. Default: on for the combined server (`IG_MXH3_DIT=combined`, whose 61.7 GiB of pinned host
    /// memory fragments what is left), off otherwise; `=0` / `=1` override. This is the lane's development default;
    /// the release default goes to the user with the idle grace. The output bytes do not
    /// depend on it (page size only).
    pub const ENV_ENCODER_NO_THP: &str = "IG_MXH3_ENCODER_NO_THP";
    /// R4 S1a: `IG_MXH3_ASYNC_FINISH` (on unless `=0`) lets rank 0 hand a request's encoder close (ffmpeg's exit)
    /// and the MP4 check to a thread, so the next request starts while x264 finishes; the output bytes are the same.
    /// On by default: bitwise identical and faster in the 4-against-4 check (t2va and fl2va).
    pub const ENV_ASYNC_FINISH: &str = "IG_MXH3_ASYNC_FINISH";

    /// `IG_MXH3_ASYNC_FINISH`: 0 or 1, unset = 1.
    pub fn async_finish_from_env() -> Result<bool, String> {
        env_flag_or(ENV_ASYNC_FINISH, true)
    }
    /// `IG_MXH3_HOSTMEM_TRACE=1`: per request, read-only host memory counters (diagnostics, default 0):
    /// every rank prints its own process's minor / major faults over the request; rank 0 adds the system
    /// vmstat deltas (compaction, THP fault alloc / fallback) of three windows (loop, decode up to the encoder
    /// opening, encoder lifetime) and the ffmpeg child's rusage, AnonHugePages and THP_enabled.
    pub const ENV_HOSTMEM_TRACE: &str = "IG_MXH3_HOSTMEM_TRACE";
    /// R4 E1 (diagnostics; unset = `alloc`): `IG_MXH3_ENCODER_STAGING=memfd` stages the frames for ffmpeg the way
    /// SGLang's CudaVideoEncoder does (a memfd mapping, MAP_SHARED, page-locked in place with cudaHostRegister)
    /// instead of cudaHostAlloc. Read once at load; the output bytes do not depend on it.
    pub const ENV_ENCODER_STAGING: &str = "IG_MXH3_ENCODER_STAGING";
    /// R4 E1: `IG_MXH3_ENCODER_PIPE_BYTES=<n>` sizes ffmpeg's stdin pipe with F_SETPIPE_SZ; unset = 1 MiB
    /// (`DEFAULT_ENCODER_PIPE_BYTES`), 0 = leave the system default (64 KiB). With 64 KiB the writer and ffmpeg's
    /// reader hand over a 3 MB frame in ~48 wake-ups and the input rate swings between 250 and 830 MB/s from one
    /// request to the next; 1 MiB holds it at ~750 MB/s. The kernel rounds up and caps an unprivileged size at
    /// fs.pipe-max-size (1 MiB by default); a refused size (a user over fs.pipe-user-pages-soft) leaves the pipe as
    /// it was and prints one line. Read once at load; the output bytes do not depend on it.
    pub const ENV_ENCODER_PIPE_BYTES: &str = "IG_MXH3_ENCODER_PIPE_BYTES";
    pub const DEFAULT_ENCODER_PIPE_BYTES: usize = 1 << 20;

    /// IG_MXH3_ENCODER_STAGING: unset, empty or `alloc` -> false; `memfd` -> true.
    fn parse_staging_memfd(v: Option<&str>) -> Result<bool, String> {
        match v {
            None | Some("") | Some("alloc") => Ok(false),
            Some("memfd") => Ok(true),
            Some(v) => Err(format!("{ENV_ENCODER_STAGING}={v}: want alloc or memfd")),
        }
    }

    /// IG_MXH3_ENCODER_PIPE_BYTES: unset or empty -> `DEFAULT_ENCODER_PIPE_BYTES`; otherwise a byte count up to
    /// 1 GiB (0: the system default).
    fn parse_pipe_bytes(v: Option<&str>) -> Result<usize, String> {
        match v {
            None | Some("") => Ok(DEFAULT_ENCODER_PIPE_BYTES),
            Some(v) => v.parse::<usize>().ok().filter(|&n| n <= 1 << 30)
                .ok_or_else(|| format!("{ENV_ENCODER_PIPE_BYTES}={v}: want a byte count up to 1 GiB")),
        }
    }

    fn env_staging_memfd() -> Result<bool, String> {
        parse_staging_memfd(std::env::var(ENV_ENCODER_STAGING).ok().as_deref())
    }

    fn env_pipe_bytes() -> Result<usize, String> {
        parse_pipe_bytes(std::env::var(ENV_ENCODER_PIPE_BYTES).ok().as_deref())
    }

    /// The encoder's page-locked staging (R4 E1): cudaHostAlloc, or SGLang's form, a memfd mapping page-locked in
    /// place with cudaHostRegister (`IG_MXH3_ENCODER_STAGING=memfd`). On the fake device neither is locked.
    pub enum Staging {
        Alloc(rt::Pinned),
        Memfd { ptr: *mut u8, bytes: usize, fd: libc::c_int, registered: bool },
    }
    // SAFETY: the mapping belongs to this value alone, as rt::Pinned's allocation does.
    unsafe impl Send for Staging {}

    impl Staging {
        pub fn new(bytes: usize, memfd: bool) -> Result<Staging, String> {
            if !memfd {
                return Ok(Staging::Alloc(rt::Pinned::new(bytes)?));
            }
            let os = |what: &str| format!("staging {what}: {}", std::io::Error::last_os_error());
            // SAFETY: plain syscalls on a NUL-terminated name; every early return drops `s`, which unmaps and
            // closes what was made so far.
            let fd = unsafe { libc::memfd_create(c"mxh3-video-frames".as_ptr(), libc::MFD_CLOEXEC) };
            if fd < 0 {
                return Err(os("memfd_create"));
            }
            let mut s = Staging::Memfd { ptr: std::ptr::null_mut(), bytes, fd, registered: false };
            let len = bytes.max(1);
            if unsafe { libc::ftruncate(fd, len as libc::off_t) } != 0 {
                return Err(os("ftruncate"));
            }
            let p = unsafe {
                libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0)
            };
            if p == libc::MAP_FAILED {
                return Err(os("mmap"));
            }
            if let Staging::Memfd { ptr, registered, .. } = &mut s {
                *ptr = p as *mut u8;
                // SAFETY: `p` .. `p + len` is the mapping just made; Drop unregisters it before unmapping
                unsafe { rt::host_register(p, len)? };
                *registered = true;
            }
            Ok(s)
        }

        pub fn kind(&self) -> &'static str {
            match self {
                Staging::Alloc(_) => "alloc",
                Staging::Memfd { .. } => "memfd",
            }
        }

        pub fn bytes(&self) -> usize {
            match self {
                Staging::Alloc(p) => p.bytes(),
                Staging::Memfd { bytes, .. } => *bytes,
            }
        }

        fn as_mut_ptr(&mut self) -> *mut std::ffi::c_void {
            match self {
                Staging::Alloc(p) => p.as_mut_ptr(),
                Staging::Memfd { ptr, .. } => *ptr as *mut std::ffi::c_void,
            }
        }

        /// The first `n` bytes (call only after the copy that filled them has completed).
        fn slice(&self, n: usize) -> &[u8] {
            match self {
                Staging::Alloc(p) => p.slice(n),
                Staging::Memfd { ptr, bytes, .. } => {
                    assert!(n <= *bytes);
                    // SAFETY: within the live mapping
                    unsafe { std::slice::from_raw_parts(*ptr as *const u8, n) }
                }
            }
        }
    }

    impl Drop for Staging {
        fn drop(&mut self) {
            if let Staging::Memfd { ptr, bytes, fd, registered } = *self {
                // no copy into it is enqueued any more (the writer synchronizes every copy before it moves on)
                if registered {
                    // SAFETY: registered by host_register above; no enqueued copy uses it any more.
                    unsafe { rt::host_unregister(ptr as *mut std::ffi::c_void) };
                }
                // SAFETY: this value's own mapping and descriptor
                unsafe {
                    if !ptr.is_null() {
                        libc::munmap(ptr as *mut std::ffi::c_void, bytes.max(1));
                    }
                    libc::close(fd);
                }
            }
        }
    }

    fn env_flag(name: &str) -> Result<bool, String> {
        env_flag_or(name, false)
    }

    /// `name` unset or empty: `default`; otherwise exactly 0 or 1.
    fn env_flag_or(name: &str, default: bool) -> Result<bool, String> {
        match std::env::var(name) {
            Err(_) => Ok(default),
            Ok(v) if v.is_empty() => Ok(default),
            Ok(v) if v == "0" => Ok(false),
            Ok(v) if v == "1" => Ok(true),
            Ok(v) => Err(format!("{name}={v}: want 0 or 1")),
        }
    }

    /// System vmstat counters and this process's fault counts at one moment.
    #[derive(Debug, Clone, Copy, Default, PartialEq)]
    pub struct VmSnap {
        pub compact_stall: u64,
        pub compact_fail: u64,
        pub compact_success: u64,
        pub thp_fault_alloc: u64,
        pub thp_fault_fallback: u64,
        pub pgmajfault: u64,
        pub self_minflt: u64,
        pub self_majflt: u64,
    }

    impl VmSnap {
        pub fn parse(vmstat: &str, self_stat: &str) -> VmSnap {
            let mut v = VmSnap::default();
            for line in vmstat.lines() {
                let mut it = line.split_whitespace();
                let (Some(k), Some(n)) = (it.next(), it.next().and_then(|n| n.parse::<u64>().ok())) else { continue };
                match k {
                    "compact_stall" => v.compact_stall = n,
                    "compact_fail" => v.compact_fail = n,
                    "compact_success" => v.compact_success = n,
                    "thp_fault_alloc" => v.thp_fault_alloc = n,
                    "thp_fault_fallback" => v.thp_fault_fallback = n,
                    "pgmajfault" => v.pgmajfault = n,
                    _ => {}
                }
            }
            // /proc/<pid>/stat: fields after the ")" closing comm; minflt is field 10, majflt field 12
            if let Some(i) = self_stat.rfind(')') {
                let f: Vec<&str> = self_stat[i + 1..].split_whitespace().collect();
                v.self_minflt = f.get(7).and_then(|x| x.parse().ok()).unwrap_or(0);
                v.self_majflt = f.get(9).and_then(|x| x.parse().ok()).unwrap_or(0);
            }
            v
        }

        pub fn now() -> VmSnap {
            VmSnap::parse(&std::fs::read_to_string("/proc/vmstat").unwrap_or_default(),
                          &std::fs::read_to_string("/proc/self/stat").unwrap_or_default())
        }

        /// `a -> self` as `key=+n` pairs; `system` adds the vmstat counters.
        pub fn delta(&self, a: &VmSnap, system: bool) -> String {
            let d = |x: u64, y: u64| x.saturating_sub(y);
            let mut o = format!("self_minflt=+{} self_majflt=+{}", d(self.self_minflt, a.self_minflt),
                                d(self.self_majflt, a.self_majflt));
            if system {
                o += &format!(" compact_stall=+{} compact_fail=+{} compact_success=+{} thp_fault_alloc=+{} \
                               thp_fault_fallback=+{} pgmajfault=+{}",
                              d(self.compact_stall, a.compact_stall), d(self.compact_fail, a.compact_fail),
                              d(self.compact_success, a.compact_success), d(self.thp_fault_alloc, a.thp_fault_alloc),
                              d(self.thp_fault_fallback, a.thp_fault_fallback), d(self.pgmajfault, a.pgmajfault));
            }
            o
        }
    }

    /// The encoder's open / write / close path on its own (no decode): `chunks` chunks of `bytes` bytes from
    /// `src`, then close. Returns the trace line (Some only with `trace`). For the no-CUDA test
    /// (tests/encoder_trace.rs, fake device: the copies are counted, the staging bytes are zeros).
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn encoder_roundtrip(program: &str, out: &Path, w: i64, h: i64, chunks: usize, src: DevPtr, stream: DevPtr,
                             no_thp: bool, trace: bool) -> Result<Option<String>, String> {
        let knobs = EncoderKnobs { no_thp, ..EncoderKnobs::default() };
        encoder_roundtrip_knobs(program, out, w, h, chunks, src, stream, knobs, trace).map(|(hostmem, _)| hostmem)
    }

    /// `encoder_roundtrip` with every encoder knob (R4 E1): returns the HOSTMEM line (Some with `trace`) and the
    /// ENCTRACE line (Some with `knobs.chunk_trace`).
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn encoder_roundtrip_knobs(program: &str, out: &Path, w: i64, h: i64, chunks: usize, src: DevPtr,
                                   stream: DevPtr, knobs: EncoderKnobs, trace: bool)
                                   -> Result<(Option<String>, Option<String>), String> {
        let bytes = (w * h * 3) as usize;
        let staging = Staging::new(bytes, knobs.memfd)?;
        let enc = crate::sgl_decode::Encode::default();
        let tr = trace.then(|| (Instant::now(), VmSnap::now()));
        let e = Encoder::open(program, out, &out.with_extension("wav"), &[0.0f32; 64], w, h, 0, staging, 2, &enc,
                              knobs, tr)?;
        for _ in 0..chunks {
            e.write(Chunk { src, bytes, ready: rt::Event::record(stream)? })?;
        }
        e.close().1
    }

    /// R4 S1a: the round trip with the close on its own thread, the way an async finish runs it, while this
    /// thread goes on (`meanwhile`, the next request's work in the server). Returns whether the staging buffer
    /// came back, whether ffmpeg was still closing when `meanwhile` returned, and the close's result: on Ok, the
    /// output file's length read as soon as the result arrived.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn encoder_roundtrip_async(program: &str, out: &Path, w: i64, h: i64, chunks: usize, src: DevPtr,
                                   stream: DevPtr, meanwhile: impl FnOnce())
                                   -> Result<(bool, bool, Result<u64, String>), String> {
        let bytes = (w * h * 3) as usize;
        let staging = Staging::new(bytes, false)?;
        let enc = crate::sgl_decode::Encode::default();
        let e = Encoder::open(program, out, &out.with_extension("wav"), &[0.0f32; 64], w, h, 0, staging, 2, &enc,
                              EncoderKnobs::default(), None)?;
        for _ in 0..chunks {
            e.write(Chunk { src, bytes, ready: rt::Event::record(stream)? })?;
        }
        let (handle, done) = close_async(e, None);
        meanwhile();
        let overlapped = !handle.is_finished();
        let r = done.recv().map_err(|_| "close thread sent no result".to_string())?
            .and_then(|()| std::fs::metadata(out).map(|m| m.len()).map_err(|e| format!("{}: {e}", out.display())));
        let st = handle.join().map_err(|_| "close thread panicked".to_string())?;
        Ok((st.is_some(), overlapped, r))
    }

    /// R4 S1a: closes `enc` on its own thread (EOF, ffmpeg's exit, the trace lines printed there). The handle
    /// gives the staging buffer back; the receiver gets the outcome once ffmpeg has exited (the MP4 is complete).
    /// `dectrace`: (rank, the request's start) for the "ffmpeg closed" DECTRACE line.
    fn close_async(enc: Encoder, dectrace: Option<(usize, Instant)>)
                   -> (JoinHandle<Option<Staging>>, mpsc::Receiver<Result<(), String>>) {
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            let (st, r) = enc.close();
            let r = r.map(|(line, chunk_line)| {
                for l in [line, chunk_line].into_iter().flatten() {
                    println!("{l}");
                }
            });
            if let Some((rank, t_run)) = dectrace {
                println!("DECTRACE rank={rank} t_ms={:.1} ffmpeg closed", t_run.elapsed().as_secs_f64() * 1e3);
            }
            let _ = tx.send(r);
            st
        });
        (handle, rx)
    }

    /// The encoder child's command (no `pre_exec`: std starts it with posix_spawn, see crate::sgl_spawn); THP is
    /// handled at the spawn (`crate::sgl_spawn::spawn`, IG_MXH3_ENCODER_NO_THP).
    pub fn encoder_command(program: &str, args: &[String]) -> Command {
        let mut cmd = Command::new(program);
        cmd.args(args);
        cmd
    }

    /// `AnonHugePages` (kB, smaps_rollup) and `THP_enabled` (status) of a live process, as `key=value` pairs.
    pub fn proc_thp(smaps_rollup: &str, status: &str) -> String {
        let field = |text: &str, key: &str| -> String {
            text.lines().find_map(|l| l.strip_prefix(key)).map(|v| v.split_whitespace().next().unwrap_or("?").to_string())
                .unwrap_or_else(|| "?".into())
        };
        format!("anon_huge_kib={} rss_kib={} thp_enabled={}", field(smaps_rollup, "AnonHugePages:"),
                field(smaps_rollup, "Rss:"), field(status, "THP_enabled:"))
    }
    const HOP: i64 = 800;
    /// the decoder's opening geometry (1344x768, 5 s); every request re-targets it
    const OPEN_LAT: (i64, i64) = (48, 84);
    const OPEN_AUDIO_T: i64 = 207;

    /// R3 G1: what the decode buffers hold, from the accepted shape set (every canvas `super::accepted`
    /// lists, 4..15 s).
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct DecodeCap {
        /// largest canvas area (pixels) and latent area (pixels / 256)
        pub hw: i64,
        /// most gathered tile slots of any canvas (world x tiles per rank)
        pub slots: i64,
        /// largest tile batch b of any canvas on any rank
        pub max_b: i64,
        pub lat_t: i64,
        pub frames: i64,
        pub audio_t: i64,
    }

    impl DecodeCap {
        /// G2b: over every canvas a served task decodes (t2va's and fl2va's, [`super::decode_canvases`]).
        pub fn of_accepted() -> Result<DecodeCap, String> {
            let canvases = super::decode_canvases()?;
            let frames = *crate::sgl_prep::accepted_frame_counts().last().ok_or("no frame counts")?;
            let (lat_t, audio_t) = crate::sgl_prep::temporal_latents(frames);
            let (mut hw, mut slots, mut max_b) = (0, 0, 0);
            for &(w, h) in &canvases {
                let (bs, sl) = canvas_tile_batches(h, w);
                hw = hw.max(w * h);
                slots = slots.max(sl);
                max_b = max_b.max(*bs.last().unwrap());
            }
            Ok(DecodeCap { hw, slots, max_b, lat_t, frames, audio_t })
        }
    }

    fn p(b: &DeviceBuf) -> DevPtr {
        b.as_ptr() as DevPtr
    }

    fn off(b: &DeviceBuf, bytes: i64) -> DevPtr {
        unsafe { (b.as_ptr() as *mut u8).add(bytes as usize) as DevPtr }
    }

    struct Chunk {
        src: DevPtr,
        bytes: usize,
        ready: rt::Event,
    }
    unsafe impl Send for Chunk {}

    /// How the encoder hands frames to ffmpeg: IG_MXH3_ENCODER_NO_THP, IG_MXH3_ENCODER_STAGING,
    /// IG_MXH3_ENCODER_PIPE_BYTES (read once at load), and the per-chunk writer timing (IG_MXH3_TRACE_DECODE).
    #[derive(Debug, Clone, Copy, Default, PartialEq)]
    pub struct EncoderKnobs {
        pub no_thp: bool,
        pub memfd: bool,
        pub pipe_bytes: usize,
        pub chunk_trace: bool,
    }

    /// The writer thread's timing (ms since the encoder opened): per chunk [received, copied, written], then when
    /// it closed ffmpeg's stdin.
    #[derive(Default)]
    struct WriterTimes {
        chunks: Vec<[f64; 3]>,
        eof_ms: f64,
    }

    type WriterResult = (Staging, Result<(), String>, Option<String>, WriterTimes);

    /// CudaVideoEncoder: ffmpeg child, bounded queue, writer thread (event wait on its own copy stream,
    /// reused pinned staging, ffmpeg stdin). The decoding thread never synchronizes for the encoder.
    struct Encoder {
        child: Child,
        tx: Option<mpsc::SyncSender<Chunk>>,
        writer: Option<JoinHandle<WriterResult>>,
        /// IG_MXH3_HOSTMEM_TRACE: the snapshot at the opening (None: trace off)
        trace: Option<(Instant, VmSnap)>,
        knobs: EncoderKnobs,
        /// the opening (Instant and wall clock), ffmpeg spawned (ms after it), the stdin pipe size after the knob
        opened: (Instant, f64),
        spawn_ms: f64,
        pipe_size: i64,
        staging_kind: &'static str,
        /// the audio input written next to the output; removed when the encoder goes (after ffmpeg is reaped on
        /// close), so a job's store holds only its MP4
        wav: PathBuf,
    }

    impl Drop for Encoder {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.wav);
        }
    }

    impl Encoder {
        #[allow(clippy::too_many_arguments)]
        fn open(ffmpeg: &str, out: &Path, wav: &Path, wave: &[f32], w: i64, h: i64, device: i32,
                mut staging: Staging, queued_chunks: usize, enc: &crate::sgl_decode::Encode, knobs: EncoderKnobs,
                trace: Option<(Instant, VmSnap)>) -> Result<Encoder, String> {
            let t_open = Instant::now();
            let epoch = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs_f64()).unwrap_or(0.0);
            let since = move || t_open.elapsed().as_secs_f64() * 1e3;
            std::fs::write(wav, wav_f32(wave, AUDIO_CH as usize, super::SAMPLE_RATE)).map_err(|e| format!("wav: {e}"))?;
            let threads = crate::sgl_decode::x264_auto_thread_count(h, crate::sgl_decode::affinity_cpu_count());
            println!("ENCODER {}x{} x264 threads={threads} preset={} crf={:?}", w, h, enc.preset(), enc.crf());
            let crf = enc.crf().ok_or("video quality must be between 1 and 10")?;
            let args = ffmpeg_args(out.to_str().unwrap(), Some(wav.to_str().unwrap()), w, h, super::FPS as i64, threads,
                                   enc.preset(), crf);
            let mut cmd = encoder_command(ffmpeg, &args);
            cmd.stdin(Stdio::piped());
            // G8b C-1: posix_spawn (no fork of this large process); no_thp: PR_SET_THP_DISABLE taken by the child
            let mut child = crate::sgl_spawn::spawn(&mut cmd, knobs.no_thp).map_err(|e| format!("spawn {ffmpeg}: {e}"))?;
            let spawn_ms = since();
            let pid = child.id();
            let traced = trace.is_some();
            let mut stdin = child.stdin.take().ok_or("ffmpeg has no stdin")?;
            let pipe_size = {
                use std::os::fd::AsRawFd;
                let fd = stdin.as_raw_fd();
                // SAFETY: fcntl on our own pipe descriptor; a refused size leaves the pipe as it was and never fails
                // the request
                let want = knobs.pipe_bytes.min(i32::MAX as usize) as libc::c_int;
                let set = if want > 0 { unsafe { libc::fcntl(fd, libc::F_SETPIPE_SZ, want) } } else { 0 };
                let err = (set < 0).then(std::io::Error::last_os_error);
                let size = unsafe { libc::fcntl(fd, libc::F_GETPIPE_SZ) } as i64;
                if let Some(e) = err {
                    println!("ENCODER pipe resize to {want} bytes refused ({e}); using {size}");
                }
                size
            };
            let staging_kind = staging.kind();
            let chunk_trace = knobs.chunk_trace;
            let (tx, rx) = mpsc::sync_channel::<Chunk>(queued_chunks);
            let writer = std::thread::spawn(move || {
                let mut times = WriterTimes::default();
                let run = |staging: &mut Staging| -> Result<(), String> {
                    rt::set_device(device)?;
                    let copy = rt::Stream::new()?;
                    for c in rx {
                        let t_recv = since();
                        if c.bytes > staging.bytes() {
                            return Err(format!("chunk of {} bytes exceeds the staging buffer", c.bytes));
                        }
                        copy.wait(&c.ready)?;
                        // SAFETY: staging holds c.bytes (checked above) and is read only after copy.sync() below
                        unsafe { copy.copy_d2h(staging.as_mut_ptr(), c.src, c.bytes)? };
                        copy.sync()?;
                        let t_copied = since();
                        stdin.write_all(staging.slice(c.bytes)).map_err(|e| format!("ffmpeg stdin: {e}"))?;
                        if chunk_trace {
                            times.chunks.push([t_recv, t_copied, since()]);
                        }
                    }
                    Ok(())
                };
                let r = run(&mut staging);
                // trace: the child's memory with every frame written (its buffers at their largest), before EOF
                let mem = traced.then(|| {
                    proc_thp(&std::fs::read_to_string(format!("/proc/{pid}/smaps_rollup")).unwrap_or_default(),
                             &std::fs::read_to_string(format!("/proc/{pid}/status")).unwrap_or_default())
                });
                drop(stdin); // EOF to ffmpeg
                times.eof_ms = since();
                (staging, r, mem, times)
            });
            Ok(Encoder { child, tx: Some(tx), writer: Some(writer), trace, knobs, opened: (t_open, epoch), spawn_ms,
                         pipe_size, staging_kind, wav: wav.to_path_buf() })
        }

        /// The ENCTRACE line (R4 E1): the opening's wall clock, the knobs, the writer's totals (waiting for a
        /// chunk, event wait + D2H, pipe write) and every chunk's [received / copied / written] ms since the opening.
        fn chunk_line(&self, t: &WriterTimes, exit_ms: f64) -> String {
            let (mut wait, mut copy, mut write, mut prev) = (0.0, 0.0, 0.0, 0.0);
            let mut per = Vec::with_capacity(t.chunks.len());
            for c in &t.chunks {
                wait += c[0] - prev;
                copy += c[1] - c[0];
                write += c[2] - c[1];
                prev = c[2];
                per.push(format!("{:.1}/{:.1}/{:.1}", c[0], c[1], c[2]));
            }
            format!("ENCTRACE rank=0 open_epoch={:.6} staging={} pipe_bytes={} spawn_ms={:.1} chunks={} wait_ms={:.1} \
                     copy_ms={:.1} write_ms={:.1} eof_ms={:.1} exit_ms={:.1} c={}",
                    self.opened.1, self.staging_kind, self.pipe_size, self.spawn_ms, t.chunks.len(), wait, copy, write,
                    t.eof_ms, exit_ms, per.join(";"))
        }

        fn write(&self, c: Chunk) -> Result<(), String> {
            self.tx.as_ref().unwrap().send(c).map_err(|_| "encoder writer is gone".to_string())
        }

        /// Closes the encoder; with the traces on, also the `HOSTMEM ... window=encoder` line and the ENCTRACE line
        /// (printed by the caller). The staging buffer comes back whatever the outcome (None only when the writer
        /// thread panicked); a failed writer kills and reaps ffmpeg.
        fn close(mut self) -> (Option<Staging>, Result<(Option<String>, Option<String>), String>) {
            drop(self.tx.take());
            let Ok((staging, r, mem, times)) = self.writer.take().unwrap().join() else {
                let _ = self.child.kill();
                let _ = self.child.wait();
                return (None, Err("writer panicked".to_string()));
            };
            if let Err(e) = r {
                let _ = self.child.kill();
                let _ = self.child.wait();
                return (Some(staging), Err(e));
            }
            (Some(staging), self.reap(mem, times))
        }

        /// ffmpeg's exit after EOF (close): the lines the traces asked for.
        fn reap(&mut self, mem: Option<String>, times: WriterTimes) -> Result<(Option<String>, Option<String>), String> {
            let chunk = |e: &Encoder| {
                e.knobs.chunk_trace.then(|| e.chunk_line(&times, e.opened.0.elapsed().as_secs_f64() * 1e3))
            };
            let Some((t_open, vm_open)) = self.trace.take() else {
                let st = self.child.wait().map_err(|e| format!("ffmpeg wait: {e}"))?;
                let line = chunk(self);
                return if st.success() { Ok((None, line)) } else { Err(format!("ffmpeg exited with {st}")) };
            };
            // trace on: reap with wait4 for the child's rusage (faults, max RSS, CPU)
            let pid = self.child.id() as libc::pid_t;
            let mut status: libc::c_int = 0;
            // SAFETY: plain syscall on our own child; `ru` is a valid out-pointer.
            let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
            let got = unsafe { libc::wait4(pid, &mut status, 0, &mut ru) };
            if got != pid {
                return Err(format!("ffmpeg wait4: {}", std::io::Error::last_os_error()));
            }
            let chunk_line = chunk(self);
            let vm = VmSnap::now();
            let tv = |t: libc::timeval| t.tv_sec as f64 * 1e3 + t.tv_usec as f64 / 1e3;
            let line = format!("HOSTMEM rank=0 window=encoder ms={:.1} no_thp={} {} ffmpeg_minflt={} ffmpeg_majflt={} \
                                ffmpeg_maxrss_kib={} ffmpeg_utime_ms={:.0} ffmpeg_stime_ms={:.0} {}",
                               t_open.elapsed().as_secs_f64() * 1e3, self.knobs.no_thp as u8, vm.delta(&vm_open, true),
                               ru.ru_minflt, ru.ru_majflt, ru.ru_maxrss, tv(ru.ru_utime), tv(ru.ru_stime),
                               mem.unwrap_or_else(|| "mem=?".into()).split_whitespace()
                                   .map(|t| format!("ffmpeg_{t}")).collect::<Vec<_>>().join(" "));
            if libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0 {
                Ok((Some(line), chunk_line))
            } else {
                Err(format!("ffmpeg exited with status {status:#x}"))
            }
        }
    }

    /// Phase timings of one request (ms, rank-local): loop, decode, encode tail.
    #[derive(Debug, Clone, Copy, Default)]
    pub struct Times {
        pub loop_ms: f64,
        pub decode_ms: f64,
        pub total_ms: f64,
    }

    pub struct Decoder {
        rank: usize,
        lead: bool,
        device: i32,
        ffmpeg: String,
        dops: &'static Ops,
        vv: VideoVae<'static>,
        adec: Option<AudioDecoder<'static>>,
        vmean: DeviceBuf, vstd: DeviceBuf, amean: DeviceBuf, astd: DeviceBuf,
        lat: DeviceBuf, alat: DeviceBuf, z: DeviceBuf, az: DeviceBuf, wav: DeviceBuf, video: DeviceBuf,
        f32_frames: DeviceBuf, rgb: DeviceBuf,
        cap: DecodeCap,
        staging: Option<Staging>,
        /// IG_MXH3_ENCODER_NO_THP / _STAGING / _PIPE_BYTES and IG_MXH3_HOSTMEM_TRACE (read once at load)
        knobs: EncoderKnobs,
        hm_trace: bool,
        /// R4 S1a (rank 0, `set_async_finish`): run() returns once the decode is synced and every chunk is with the
        /// writer; the encoder closes on its own thread (`pending`), its outcome goes to `finish` for the caller
        async_finish: bool,
        pending: Option<JoinHandle<Option<Staging>>>,
        finish: Option<mpsc::Receiver<Result<(), String>>>,
    }

    impl Decoder {
        /// `stats` = latents_mean / latents_std of video_vae (24) then audio_vae (32), f32 LE.
        /// `combined`: the server runs both DiTs (IG_MXH3_DIT=combined); it sets IG_MXH3_ENCODER_NO_THP's default.
        #[allow(clippy::too_many_arguments)]
        pub fn load(rank: usize, world: usize, device: usize, video_weights: &Path, audio_weights: &Path,
                    stats: &[u8], ffmpeg: &str, combined: bool) -> Result<Decoder, String> {
            if world as i64 != TILE_WORLD {
                return Err(format!("the decode tiling is laid out for {TILE_WORLD} ranks"));
            }
            if stats.len() != (24 + 24 + 32 + 32) * 4 {
                return Err("bad VAE stats".into());
            }
            let lead = rank == 0;
            let dev = device as i32;
            let (no_thp, hm_trace) = (env_flag_or(ENV_ENCODER_NO_THP, combined)?, env_flag(ENV_HOSTMEM_TRACE)?);
            let knobs = EncoderKnobs { no_thp, memfd: env_staging_memfd()?, pipe_bytes: env_pipe_bytes()?,
                                       chunk_trace: false };
            let cap = DecodeCap::of_accepted()?;
            // The resident server never drops its decoder: the handles live for the process (the video
            // decoder borrows them).
            let dops: &'static Ops = Box::leak(Box::new(Ops::open(dev)?));
            let sgl: &'static Sgl = Box::leak(Box::new(Sgl::open(dev)?));
            let vae: &'static Vae = Box::leak(Box::new(Vae::open(dev)?));
            let vdec = VideoDecoder::load(dops, sgl, vae, video_weights, cap.max_b)?;
            let mut vv = VideoVae::with_capacity(vdec, OPEN_LAT.0, OPEN_LAT.1, cap.hw, cap.slots)?;
            vv.distribute(rank as i64);
            let adec = if lead { Some(AudioDecoder::load(dops, audio_weights, OPEN_AUDIO_T)?) } else { None };
            let up = |b: &[u8]| -> Result<DeviceBuf, String> {
                let d = dops.alloc(b.len())?;
                dops.upload(&d, b)?;
                Ok(d)
            };
            let (vmean, vstd) = (up(&stats[0..96])?, up(&stats[96..192])?);
            let (amean, astd) = (up(&stats[192..320])?, up(&stats[320..448])?);
            // sized for the largest accepted shape; each request uses the front
            let frame_bytes = 3 * cap.hw * 4;
            let a = |n: i64| dops.alloc(n as usize);
            let lat_bytes = 24 * cap.lat_t * (cap.hw / 256) * 4;
            let alat_bytes = AUDIO_CH * AUDIO_DIM * cap.audio_t * 4;
            let (lat, alat, z, az) = (a(lat_bytes)?, a(alat_bytes)?, a(lat_bytes)?, a(alat_bytes)?);
            let wav = a(AUDIO_CH * cap.audio_t * HOP * 4)?;
            let video = a(cap.frames * frame_bytes)?;
            let f32_frames = a(if lead { cap.frames * frame_bytes } else { 4 })?;
            let rgb = a(if lead { cap.frames * cap.hw * 3 } else { 4 })?;
            // a chunk is at most one temporal write (17 frames, finish_chunks)
            let max_write = temporal_writes(cap.lat_t)?.into_iter().max().unwrap();
            let staging = if lead { Some(Staging::new((max_write * cap.hw * 3) as usize, knobs.memfd)?) } else { None };
            dops.sync()?;
            println!("DECODER rank={rank} cap={cap:?} encoder_no_thp={} hostmem_trace={} encoder_staging={} \
                      encoder_pipe_bytes={}", no_thp as u8, hm_trace as u8, if knobs.memfd { "memfd" } else { "alloc" },
                     knobs.pipe_bytes);
            Ok(Decoder {
                rank, lead, device: dev, ffmpeg: ffmpeg.to_string(), dops, vv, adec,
                vmean, vstd, amean, astd, lat, alat, z, az, wav, video, f32_frames, rgb, cap, staging, knobs, hm_trace,
                async_finish: false, pending: None, finish: None,
            })
        }

        /// R4 S1a: rank 0 returns from run() before ffmpeg has exited; the caller takes the outcome with
        /// `take_finish` after each run and must not read the MP4 before it arrives. Off by default.
        pub fn set_async_finish(&mut self, on: bool) {
            self.async_finish = on && self.lead;
        }

        /// R4 S1a: the outcome of the last run's encoder close (Some only with the async finish on rank 0): Ok once
        /// ffmpeg has exited 0, so the MP4 is complete.
        pub fn take_finish(&mut self) -> Option<mpsc::Receiver<Result<(), String>>> {
            self.finish.take()
        }

        /// R4 S1a: waits for the previous request's encoder close and takes its staging buffer back. run() calls it
        /// after its loop, before the decode writes `rgb` (the writer may still be copying the previous frames from
        /// it); the server calls it before a state switch (which may resize these buffers) and before it exits.
        pub fn finish_pending(&mut self) -> Result<(), String> {
            let Some(h) = self.pending.take() else { return Ok(()) };
            let running = !h.is_finished();
            let t = Instant::now();
            let st = h.join().map_err(|_| "the previous encoder's close thread panicked".to_string())?;
            if running {
                println!("ASYNC_FINISH rank={} waited_ms={:.1} for the previous encoder", self.rank,
                         t.elapsed().as_secs_f64() * 1e3);
            }
            self.staging = Some(st.ok_or("the previous encoder lost the staging buffer")?);
            Ok(())
        }

        pub fn capacity(&self) -> DecodeCap {
            self.cap
        }

        /// Re-targets the video tiling and the audio plans at a request's shape (R3 G1); fails, unchanged,
        /// when the shape is outside what the buffers and the vendored specializations cover.
        pub fn set_shape(&mut self, g: &Geometry) -> Result<(), String> {
            let (t, frames) = (g.video_latent_t, g.frame_count);
            if temporal_plan(t)?.1 != frames {
                return Err(format!("{t} latent frames do not decode to {frames} frames"));
            }
            if t > self.cap.lat_t || frames > self.cap.frames || g.audio_latent_t > self.cap.audio_t
                || g.width * g.height > self.cap.hw {
                return Err(format!("shape {}x{} / {frames} frames exceeds the decoder capacity {:?}", g.width,
                                   g.height, self.cap));
            }
            self.vv.set_geometry(g.latent_h, g.latent_w)?;
            if let Some(adec) = self.adec.as_mut() {
                adec.set_length(g.audio_latent_t)?;
            }
            Ok(())
        }

        /// The loop (already set up for the request) and the whole decode at the request's shape `g`;
        /// rank 0 writes `mp4` (and the WAV next to it). Every rank returns when its part is done (rank 0:
        /// MP4 closed).
        /// `gate`: the loop's abort gate ([`Loop::run_gated`]); an aborted loop returns Err([`ABORTED_DENOISE`]).
        pub fn run(&mut self, lp: &mut Loop, mp4: &Path, g: &Geometry, encode: &crate::sgl_decode::Encode,
                   gate: Option<(usize, &mut dyn FnMut() -> Result<bool, String>)>) -> Result<Times, String> {
            // IG_MXH3_TRACE_DECODE=1: per-phase timestamps of this request on every rank (diagnostics only).
            let trace_on = std::env::var_os("IG_MXH3_TRACE_DECODE").is_some();
            let t_run = Instant::now();
            let rank_t = self.rank;
            if trace_on {
                // the wall clock of t_ms=0, to place the trace against host samplers
                let epoch = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs_f64()).unwrap_or(0.0);
                println!("DECTRACE rank={rank_t} t_ms=0.0 run start epoch={epoch:.6}");
            }
            let trace = |label: &str| {
                if trace_on {
                    println!("DECTRACE rank={rank_t} t_ms={:.1} {label}", t_run.elapsed().as_secs_f64() * 1e3);
                }
            };
            if let Some(h) = &self.pending {
                // R4 S1a: whether this request starts while the previous one's ffmpeg is still closing
                println!("ASYNC_FINISH rank={rank_t} previous_closing_at_start={}", !h.is_finished() as u8);
            }
            // the shape first, so an uncovered one fails before any device work
            self.set_shape(g)?;
            let (h, w) = (g.height, g.width);
            let (lat_h, lat_w, tokens, audio_t, frames) =
                (g.latent_h, g.latent_w, g.video_latent_t, g.audio_latent_t, g.frame_count);
            let frame_bytes = 3 * h * w * 4;
            let chunks = finish_chunks(&temporal_writes(tokens)?, h, w);
            let chunk_frames = chunks.iter().map(|c| c.1).max().unwrap();
            let max_queued_frames = STREAMED_VIDEO_QUEUE_BYTES / (3 * h * w);
            let queued = ((max_queued_frames + chunk_frames - 1) / chunk_frames).max(1) as usize;
            let s = self.dops.stream_ptr() as DevPtr;
            let hm = self.hm_trace;
            let vm_run = hm.then(VmSnap::now);
            let start = match gate {
                None => lp.run()?,
                Some((every, g)) => lp.run_gated(every, g)?.ok_or_else(|| super::ABORTED_DENOISE.to_string())?,
            };
            lp.ops().sync()?;
            let loop_ms = start.elapsed().as_secs_f64() * 1e3;
            trace("loop synced");
            self.finish_pending()?;
            let vm_loop = hm.then(VmSnap::now);
            let (vrows, arows, nv, na) = lp.final_rows();
            if nv as i64 != tokens * (lat_h / 2) * (lat_w / 2) || na as i64 != AUDIO_CH * audio_t {
                return Err(format!("final rows nv={nv} na={na} do not match the decode geometry"));
            }
            unpatchify_video(s, p(&self.lat), vrows, 24, tokens, lat_h / 2, lat_w / 2)?;
            unpack_audio(s, p(&self.alat), arows, AUDIO_CH, audio_t, AUDIO_DIM)?;
            let mut wave = Vec::new();
            if let Some(adec) = &self.adec {
                reverse_normalize(s, p(&self.az), p(&self.alat), p(&self.astd), p(&self.amean), AUDIO_CH, AUDIO_DIM,
                                  audio_t)?;
                adec.decode(p(&self.az), p(&self.wav))?;
                let mut bytes = vec![0u8; (AUDIO_CH * audio_t * HOP * 4) as usize];
                let nb = bytes.len();
                self.dops.download(&mut bytes, &self.wav.view(0, nb)?)?;
                wave = bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                trace("audio decoded + downloaded");
            }
            reverse_normalize(s, p(&self.z), p(&self.lat), p(&self.vstd), p(&self.vmean), 1, 24, tokens * lat_h * lat_w)?;
            let rank = self.rank;
            let ex = lp.exchange();
            let gather = |recv: DevPtr, count: usize, st: DevPtr| -> Result<(), String> {
                let send = unsafe { (recv as *mut f32).add(rank * count) as DevPtr };
                ex.all_gather_f32_async(send, recv, count, st)
            };
            let wav_path: PathBuf = mp4.with_extension("wav");
            let lead = self.lead;
            let knobs = EncoderKnobs { chunk_trace: trace_on && self.lead, ..self.knobs };
            let (chunks, ffmpeg, device) = (&chunks, &self.ffmpeg, self.device);
            let (video, f32_frames, rgb) = (&self.video, &self.f32_frames, &self.rgb);
            let staging = &mut self.staging;
            let vv = &self.vv;
            let mut enc: Option<Encoder> = None;
            let mut next = 0usize;
            let res = {
                let mut on_frames = |wstart: i64, wcount: i64| -> Result<(), String> {
                    trace(&format!("frames window {wstart}+{wcount} ready (host)"));
                    if !lead {
                        return Ok(());
                    }
                    while next < chunks.len() && chunks[next].0 < wstart + wcount {
                        let (cs, cn) = chunks[next];
                        let fo = off(f32_frames, cs * frame_bytes);
                        vv.denorm_frames(p(video), frames, cs, cn, fo)?;
                        let ro = cs * h * w * 3;
                        frames_u8(s, off(rgb, ro), fo, cn, h, w)?;
                        let ready = rt::Event::record(s)?;
                        if enc.is_none() {
                            trace("first frames: opening the encoder");
                            let st = staging.take().ok_or("staging buffer missing")?;
                            let tr = hm.then(|| {
                                let v = VmSnap::now();
                                if let Some(l) = vm_loop.as_ref() {
                                    println!("HOSTMEM rank=0 window=decode_to_encoder {}", v.delta(l, true));
                                }
                                (Instant::now(), v)
                            });
                            enc = Some(Encoder::open(ffmpeg, mp4, &wav_path, &wave, w, h, device, st, queued, encode,
                                                     knobs, tr)?);
                            trace("encoder open (wav written, ffmpeg spawned)");
                        }
                        enc.as_ref().unwrap().write(Chunk { src: off(rgb, ro), bytes: (cn * h * w * 3) as usize, ready })?;
                        trace(&format!("chunk {next} queued (frames {cs}+{cn})"));
                        next += 1;
                    }
                    Ok(())
                };
                vv.decode_video_streamed(p(&self.z), tokens, p(video), Some(&gather), &mut on_frames)
            };
            res?;
            trace("decode issued");
            self.dops.sync()?;
            trace("decode synced");
            let decode_ms = start.elapsed().as_secs_f64() * 1e3 - loop_ms;
            if lead {
                if next != chunks.len() {
                    return Err(format!("handed {next} of {} chunks to the encoder", chunks.len()));
                }
                let enc = enc.take().ok_or("encoder never opened")?;
                if self.async_finish {
                    let (h, rx) = close_async(enc, trace_on.then_some((rank_t, t_run)));
                    self.pending = Some(h);
                    self.finish = Some(rx);
                    trace("encoder closing (async)");
                } else {
                    let (st, r) = enc.close();
                    *staging = st;
                    let (line, chunk_line) = r?;
                    for l in [line, chunk_line].into_iter().flatten() {
                        println!("{l}");
                    }
                    trace("ffmpeg closed");
                }
            }
            if let (Some(a), Some(l)) = (vm_run.as_ref(), vm_loop.as_ref()) {
                let v = VmSnap::now();
                if lead {
                    println!("HOSTMEM rank=0 window=loop {}", l.delta(a, true));
                }
                println!("HOSTMEM rank={rank} window=request {}", v.delta(a, lead));
            }
            Ok(Times { loop_ms, decode_ms, total_ms: start.elapsed().as_secs_f64() * 1e3 })
        }

        pub fn elapsed_since(t: Instant) -> f64 {
            t.elapsed().as_secs_f64() * 1e3
        }
    }

    #[cfg(test)]
    mod hostmem_tests {
        use super::*;

        #[test]
        fn encoder_knob_values() {
            for (v, want) in [(None, Some(false)), (Some(""), Some(false)), (Some("alloc"), Some(false)),
                              (Some("memfd"), Some(true)), (Some("register"), None), (Some("1"), None)] {
                assert_eq!(parse_staging_memfd(v).ok(), want, "{v:?}");
            }
            assert!(parse_staging_memfd(Some("x")).unwrap_err().starts_with("IG_MXH3_ENCODER_STAGING=x"));
            for (v, want) in [(None, Some(1usize << 20)), (Some(""), Some(1 << 20)), (Some("0"), Some(0)),
                              (Some("65536"), Some(65536)), (Some("1048576"), Some(1 << 20)),
                              (Some("1073741824"), Some(1 << 30)), (Some("1073741825"), None), (Some("-1"), None),
                              (Some("1M"), None)] {
                assert_eq!(parse_pipe_bytes(v).ok(), want, "{v:?}");
            }
            assert!(parse_pipe_bytes(Some("x")).unwrap_err().starts_with("IG_MXH3_ENCODER_PIPE_BYTES=x"));
        }

        #[test]
        fn vmsnap_parses_and_subtracts() {
            let vm = "nr_free_pages 1\ncompact_stall 100\ncompact_fail 7\ncompact_success 3\nthp_fault_alloc 50\n\
                      thp_fault_fallback 9\npgmajfault 4\n";
            // comm with spaces and a ')' inside, as /proc allows
            let st = "123 (s4b (x) serve) S 1 2 3 4 5 6 70 8 90 10 11 12 13";
            let a = VmSnap::parse(vm, st);
            assert_eq!((a.compact_stall, a.compact_fail, a.compact_success), (100, 7, 3));
            assert_eq!((a.thp_fault_alloc, a.thp_fault_fallback, a.pgmajfault), (50, 9, 4));
            assert_eq!((a.self_minflt, a.self_majflt), (70, 90));
            let b = VmSnap { compact_stall: 112, self_minflt: 75, ..a };
            assert_eq!(b.delta(&a, false), "self_minflt=+5 self_majflt=+0");
            let full = b.delta(&a, true);
            assert!(full.contains("compact_stall=+12 ") && full.contains("thp_fault_fallback=+0"), "{full}");
            // a counter going backwards (never in practice) saturates at 0
            assert!(a.delta(&b, true).contains("compact_stall=+0 "));
            // the live files parse to something on Linux
            let now = VmSnap::now();
            assert!(now.self_minflt > 0, "{now:?}");
        }

        #[test]
        fn proc_thp_reads_the_fields() {
            let sr = "55a0-7ff [rollup]\nRss:              1234 kB\nAnonHugePages:    2048 kB\n";
            let st = "Name:\tffmpeg\nTHP_enabled:\t0\n";
            assert_eq!(proc_thp(sr, st), "anon_huge_kib=2048 rss_kib=1234 thp_enabled=0");
            assert_eq!(proc_thp("", ""), "anon_huge_kib=? rss_kib=? thp_enabled=?");
        }

        #[test]
        fn env_flag_accepts_only_0_and_1() {
            // a name no other test or the environment sets
            let k = "IG_MXH3_TEST_FLAG_HOSTMEM_7F3A";
            std::env::remove_var(k);
            assert_eq!(env_flag(k), Ok(false));
            std::env::set_var(k, "1");
            assert_eq!(env_flag(k), Ok(true));
            std::env::set_var(k, "0");
            assert_eq!(env_flag(k), Ok(false));
            std::env::set_var(k, "yes");
            assert!(env_flag(k).unwrap_err().contains("want 0 or 1"));
            // the default applies only when unset or empty; 0 / 1 override it either way
            std::env::remove_var(k);
            assert_eq!((env_flag_or(k, true), env_flag_or(k, false)), (Ok(true), Ok(false)));
            std::env::set_var(k, "");
            assert_eq!(env_flag_or(k, true), Ok(true));
            std::env::set_var(k, "0");
            assert_eq!(env_flag_or(k, true), Ok(false));
            std::env::set_var(k, "1");
            assert_eq!(env_flag_or(k, false), Ok(true));
            std::env::remove_var(k);
        }

        #[test]
        fn encoder_command_disables_thp_in_the_child_only_when_asked() {
            let status = |no_thp: bool| -> String {
                let mut cmd = encoder_command("/bin/cat", &["/proc/self/status".to_string()]);
                cmd.stdout(Stdio::piped());
                let out = crate::sgl_spawn::spawn(&mut cmd, no_thp).unwrap().wait_with_output().unwrap();
                assert!(out.status.success());
                let text = String::from_utf8(out.stdout).unwrap();
                text.lines().find_map(|l| l.strip_prefix("THP_enabled:")).unwrap_or("?").trim().to_string()
            };
            assert_eq!(status(true), "0");
            // without the flag the child inherits this process's mode (1 unless the test runner disabled THP); the
            // process flag is back to off after the flagged spawn (unless the runner started with it on)
            if !crate::sgl_spawn::thp_disabled().unwrap() {
                assert_eq!(status(false), "1");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(v: serde_json::Value) -> Vec<u8> {
        serde_json::to_vec(&v).unwrap()
    }

    fn base() -> serde_json::Value {
        serde_json::json!({"task": "t2va", "prompt": "a cat",
                           "target": {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": 5}})
    }

    fn err(v: serde_json::Value) -> String {
        parse_video_request(&body(v)).map(|_| ()).unwrap_err()
    }

    #[test]
    fn g0_defaults_are_sglangs() {
        let (r, q) = parse_video_request(&body(base())).unwrap();
        assert_eq!((r.steps, r.flow_shift, r.audio_flow_shift, r.seed, q.as_str()), (50, 12.0, 3.0, 42, "lossless"));
        let mut v = base();
        v["target"]["aspect_ratio"] = "auto".into();
        let (r, _) = parse_video_request(&body(v)).unwrap();
        assert_eq!(r.aspect_ratio, "16:9");
        let mut v = base();
        for (k, x) in [("num_inference_steps", serde_json::json!(30)), ("flow_shift", 8.into()),
                       ("audio_flow_shift", 2.into()), ("seed", 7.into()), ("quality", "lossless".into()),
                       ("n", 1.into()), ("size", "1280x720".into()), ("seconds", "4".into())] {
            v[k] = x;
        }
        let (r, _) = parse_video_request(&body(v)).unwrap();
        assert_eq!((r.steps, r.flow_shift, r.audio_flow_shift, r.seed), (30, 8.0, 2.0, 7));
        let mut v = base();
        v["seed"] = serde_json::json!(9223372036854775807u64);
        assert_eq!(parse_video_request(&body(v)).unwrap().0.seed, (1u64 << 63) - 1);
    }

    #[test]
    fn g0_rejections_carry_sglangs_texts() {
        let with = |k: &str, x: serde_json::Value| {
            let mut v = base();
            v[k] = x;
            err(v)
        };
        let tgt = |k: &str, x: serde_json::Value| {
            let mut v = base();
            v["target"][k] = x;
            err(v)
        };
        let mut v = base();
        v.as_object_mut().unwrap().remove("task");
        assert_eq!(err(v), "task is required for MiniMax H3; supported tasks: fl2va, ref2va, t2va");
        assert_eq!(with("task", "i2v".into()), "unsupported MiniMax H3 task 'i2v'; supported tasks: fl2va, ref2va, t2va");
        assert_eq!(with("task", "".into()), "task must be a non-empty string for MiniMax H3");
        for k in ["guidance_scale", "guidance_scale_2", "true_cfg_scale"] {
            assert_eq!(with(k, 5.0.into()),
                       format!("{k} is not supported: MiniMax H3 serves only the CFG-distilled single-positive-branch checkpoint"));
        }
        assert_eq!(with("negative_prompt", "blurry".into()),
                   "negative_prompt is not supported: MiniMax H3 serves only the CFG-distilled single-positive-branch checkpoint");
        assert_eq!(with("audio_guidance_scale", 2.0.into()),
                   "audio_guidance_scale is not supported: MiniMax H3 serves only the CFG-distilled single-positive-branch checkpoint");
        for k in ["num_frames", "fps"] {
            assert_eq!(with(k, 24.into()),
                       format!("{k} is not supported: MiniMax H3 derives the temporal shape from target.duration_seconds"));
        }
        assert_eq!(with("output_mode", "latents".into()),
                   "MiniMax H3 SGLang backend only supports output_mode='decoded_files', got 'latents'");
        assert!(with("enable_frame_interpolation", true.into()).starts_with("MiniMax H3 does not support enable_frame_interpolation"));
        assert!(with("enable_upscaling", true.into()).starts_with("MiniMax H3 does not support enable_upscaling"));
        assert_eq!(with("quality", "best".into()), "quality must be one of ['exact', 'lossless', 'high'], got 'best'");
        assert_eq!(with("audio_flow_shift", 0.into()), "audio_flow_shift must be a positive finite float");
        assert_eq!(with("flow_shift", (-1.0).into()), "flow_shift must be a positive finite number");
        assert_eq!(with("flow_shift", "x".into()), "flow_shift must be a number");
        // SGLang probe 12-07 (C-a): SamplingParams._validate / MiniMaxH3SamplingParams._validate texts
        assert_eq!(with("seed", (-1).into()), "seed must be a non-negative int or list of ints, got -1");
        assert_eq!(with("seed", serde_json::json!(9223372036854775808u64)),
                   "MiniMax H3 seed must not exceed the signed int64 maximum, got 9223372036854775808");
        assert_eq!(with("seed", 1.5.into()), "seed must be an integer");
        assert_eq!(with("num_inference_steps", 0.into()), "num_inference_steps must be positive");
        assert_eq!(with("num_inference_steps", 2.5.into()), "num_inference_steps must be a positive int, got 2.5");
        assert_eq!(with("prompt", "".into()), "prompt must be a non-empty string");
        assert_eq!(with("target", serde_json::Value::Null), "target is required and must be an object");
        assert_eq!(tgt("short_edge", 768.5.into()), "target.short_edge must be an integer");
        assert_eq!(tgt("short_edge", 0.into()), "target.short_edge must be positive, got 0");
        assert_eq!(tgt("aspect_ratio", "2:1".into()),
                   "target.aspect_ratio for task 't2va' must be 'auto' or one of ['21:9', '16:9', '4:3', '1:1', '3:4', '9:16'], got '2:1'");
        assert_eq!(tgt("duration_seconds", 16.into()), "target.duration_seconds must be in [4, 15], got 16");
        assert_eq!(tgt("duration_seconds", 3.5.into()), "target.duration_seconds must be in [4, 15], got 3.5");
        assert_eq!(tgt("duration_seconds", "5".into()), "target.duration_seconds must be a number");
        let mut v = base();
        v["target"].as_object_mut().unwrap().remove("duration_seconds");
        assert_eq!(err(v), "target.duration_seconds is required");
        // what mxh3 does not serve
        assert_eq!(with("task", "ref2va".into()), "conditions requires at least one entry for task 'ref2va'");
        assert!(with("quality", "exact".into()).contains("not served by mxh3"));
        assert!(with("quality", "high".into()).contains("not served by mxh3"));
        assert!(with("conditions", serde_json::json!([{"type": "image"}])).starts_with("conditions must be empty"));
        assert!(tgt("short_edge", 239.into()).contains("not served by mxh3: the smallest is 240"));
        let mut v = base();
        v["target"]["short_edge"] = 240.into();
        assert!(parse_video_request(&body(v)).is_ok());
    }

    /// R3 G2b C-a: fl2va request schema and SGLang's texts (reports/mxh3/r3/g2/FACTS.md 1.4, probe e01-e31).
    #[test]
    fn json_body_and_prompt_follow_sglang() {
        // SGLang 0.5.23's answers to each body, recorded by testdata/gen_sglang_json_body_errors.py
        let cases: Vec<(String, String)> =
            serde_json::from_str(include_str!("testdata/sglang_json_body_errors.json")).unwrap();
        // not reproduced (sglang_json_payload): Python's JSON decoder text for an extra_body string that is not JSON,
        // and an integer past 64 bits (serde_json reads it as a float)
        let skip = ["{\"prompt\": \"x\", \"extra_body\": \"not json\"}",
                    "{\"k\": 1e16, \"j\": 1.5e-7, \"i\": 123456789012345678901, \"h\": -0.0, \"g\": 0.1}"];
        let mut checked = 0;
        for (b, want) in &cases {
            if skip.contains(&b.as_str()) {
                continue;
            }
            let got = match sglang_json_payload(b.as_bytes()) {
                Ok(_) => "OK".to_string(),
                Err(e) => e,
            };
            assert_eq!(&got, want, "body {b}");
            checked += 1;
        }
        assert_eq!(checked, cases.len() - skip.len());
        assert!(checked >= 60);
        // testkit's video.api cases post_not_json, post_array and post_no_prompt, through the whole POST check
        let missing = |input: &str| format!("Invalid request body: 1 validation error for VideoGenerationsRequest\nprompt\n  \
                                             Field required [type=missing, input_value={input}, input_type=dict]\n    \
                                             For further information visit https://errors.pydantic.dev/2.14/v/missing");
        assert_eq!(parse_video_draft(b"{").map(|_| ()).unwrap_err(), missing("{}"));
        assert_eq!(parse_video_draft(b"[1]").map(|_| ()).unwrap_err(),
                   "Invalid request body: cannot convert dictionary update sequence element #0 to a sequence");
        let mut v = base();
        v.as_object_mut().unwrap().shift_remove("prompt");
        v["model"] = "MiniMaxAI/MiniMax-H3".into();
        let want = missing(&pydantic_input_value(&py_repr(&v)));
        assert_eq!(err(v), want);
        // the merged payload gives the prompt, as in SGLang
        let mut v = base();
        let p = v.as_object_mut().unwrap().shift_remove("prompt").unwrap();
        v["extra_body"] = serde_json::json!({"prompt": p});
        assert!(parse_video_draft(&body(v)).is_ok());
    }

    #[test]
    fn pydantic_input_value_cuts_on_character_boundaries() {
        assert_eq!(pydantic_input_value(&"x".repeat(50)), "x".repeat(50));
        assert_eq!(pydantic_input_value(&"x".repeat(51)), format!("{}...{}", "x".repeat(25), "x".repeat(24)));
        // 'ü' is 2 bytes: the head stops before a split character, the tail starts after one
        let r = format!("{{'model': '{}'}}", "aü".repeat(20));
        assert_eq!(pydantic_input_value(&r), "{'model': 'aüaüaüaüa...aüaüaüaüaüaüaü'}");
    }

    #[test]
    fn ref2va_reference_counts_follow_the_model_card() {
        // conditions of the given kinds (image / video / video_audio / audio), all references
        let req = |kinds: &[(&str, usize)]| {
            let conds: Vec<serde_json::Value> = kinds
                .iter()
                .flat_map(|(ty, n)| (0..*n).map(move |i| serde_json::json!({"type": ty, "uri": format!("/{ty}{i}"),
                                                                               "role": "reference"})))
                .collect();
            serde_json::json!({"task": "ref2va", "prompt": "a fox", "conditions": conds,
                               "target": {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": 15}})
        };
        let ok = |kinds: &[(&str, usize)]| parse_video_draft(&body(req(kinds))).map(|d| d.ref_conditions.len());
        let e = |kinds: &[(&str, usize)]| parse_video_draft(&body(req(kinds))).map(|_| ()).unwrap_err();
        // exactly 12 files, each kind at its limit or under it
        assert_eq!(ok(&[("image", 6), ("video_audio", 3), ("audio", 3)]), Ok(12));
        assert_eq!(ok(&[("image", 9), ("video", 1), ("video_audio", 1), ("audio", 1)]), Ok(12));
        assert_eq!(ok(&[("image", 9), ("video", 3)]), Ok(12));
        // 13 files with every kind within its limit
        assert_eq!(e(&[("image", 7), ("video_audio", 3), ("audio", 3)]),
                   "ref2va accepts at most 12 reference files in total (images, videos and audio; model card limit), \
                    got 13 (7 images, 3 videos, 3 audio)");
        // one kind over its limit (a video with a soundtrack counts as a video)
        assert_eq!(e(&[("image", 10)]), "ref2va accepts at most 9 image references (model card limit), got 10");
        assert_eq!(e(&[("image", 1), ("video", 2), ("video_audio", 2)]),
                   "ref2va accepts at most 3 video references (model card limit), got 4");
        assert_eq!(e(&[("image", 1), ("audio", 4)]), "ref2va accepts at most 3 audio references (model card limit), got 4");
        // a key frame image counts as an image file
        let mut v = req(&[("image", 9)]);
        v["conditions"].as_array_mut().unwrap().push(serde_json::json!({"type": "image", "uri": "/k", "role": "keyframe",
                                                                         "frame_index": 0}));
        assert_eq!(parse_video_draft(&body(v)).map(|_| ()).unwrap_err(),
                   "ref2va accepts at most 9 image references (model card limit), got 10");
        // the whole POST surface rejects it (admit_video_post answers PostError::bad, HTTP 400), with no media read
        assert_eq!(err(req(&[("image", 13)])), "ref2va accepts at most 9 image references (model card limit), got 13");
    }

    #[test]
    fn g2_fl2va_schema_and_texts() {
        use crate::sgl_reserve::Task;
        let kf = |uri: &str, fi: serde_json::Value| serde_json::json!({"type": "image", "uri": uri, "role": "keyframe", "frame_index": fi});
        let fl = |conds: serde_json::Value| {
            serde_json::json!({"task": "fl2va", "prompt": "a fox", "conditions": conds,
                               "target": {"short_edge": 768, "aspect_ratio": "7:4", "duration_seconds": 5}})
        };
        let j = parse_video_job(&body(fl(serde_json::json!([kf("/a.png", 0.into()), kf("/b.png", (-1).into())])))).unwrap();
        assert_eq!(j.task, Task::Fl2va);
        assert_eq!(j.req.aspect_ratio, "7:4");
        assert_eq!(j.keyframes, vec![
            Keyframe { condition_index: 0, uri: "/a.png".into(), frame_index: 0, resolved_frame_index: 0 },
            Keyframe { condition_index: 1, uri: "/b.png".into(), frame_index: -1, resolved_frame_index: 123 },
        ]);
        assert_eq!(j.imgvid_noise_aug, None);
        let e = |v: serde_json::Value| err(v);
        let one = |c: serde_json::Value| fl(serde_json::json!([c]));
        assert_eq!(e(fl(serde_json::json!([kf("/a", (-1).into()), kf("/b", 0.into())]))),
                   "conditions for task 'fl2va' must include one or two ordered image/keyframe entries with frame_index \
                    [0], [-1], or [0, -1], got [-1, 0]");
        assert!(e(one(kf("/a", 5.into()))).ends_with("got [5]"));
        assert_eq!(e(fl(serde_json::json!([kf("/a", 0.into()), kf("/b", 0.into())]))),
                   "conditions[1].frame_index resolves to 0, already bound by conditions[0]");
        assert_eq!(e(fl(serde_json::json!([kf("/a", 0.into()), kf("/b", (-1).into()), kf("/c", 7.into())]))),
                   "conditions allows at most 2 entries for task 'fl2va', got 3");
        assert_eq!(e(fl(serde_json::json!([]))), "conditions requires at least one entry for task 'fl2va'");
        assert_eq!(e(fl(serde_json::Value::Null)), "conditions requires at least one entry for task 'fl2va'");
        assert_eq!(e(fl(serde_json::json!({"a": 1}))), "conditions must be a list");
        assert_eq!(e(fl(serde_json::json!(["x"]))), "conditions[0] must be an object");
        assert_eq!(e(one(serde_json::json!({"type": "image", "uri": "/a", "role": "keyframe"}))),
                   "conditions[0].frame_index must be an integer");
        assert_eq!(e(one(kf("/a", true.into()))), "conditions[0].frame_index must be an integer");
        assert_eq!(e(one(kf("/a", 0.0.into()))), "conditions[0].frame_index must be an integer");
        assert_eq!(e(one(serde_json::json!({"type": "image", "uri": "/a", "role": "reference"}))),
                   "conditions[0]: task 'fl2va' does not allow condition role='reference' type='image'");
        assert_eq!(e(one(serde_json::json!({"type": "video", "uri": "/a", "role": "keyframe", "frame_index": 0}))),
                   "conditions[0]: task 'fl2va' does not allow condition role='keyframe' type='video'");
        assert_eq!(e(one(serde_json::json!({"type": "image", "uri": "/a", "role": "keyframe", "frame_index": 0, "weight": 1, "a": 2}))),
                   "conditions[0] has unknown fields: ['a', 'weight']");
        assert_eq!(e(one(serde_json::json!({"type": "image", "uri": "/a", "role": "subject"}))),
                   "conditions[0].role must be keyframe or reference, got 'subject'");
        assert_eq!(e(one(serde_json::json!({"type": "", "uri": "/a", "role": "keyframe"}))),
                   "conditions[0].type must be a non-empty string");
        assert_eq!(e(one(serde_json::json!({"type": "image", "uri": 3, "role": "keyframe"}))),
                   "conditions[0].uri must be a non-empty string");
        assert_eq!(e(one(kf("/a", 124.into()))),
                   "conditions[0].frame_index must be -1 or in [0, 124) after 17n+5 frame alignment, got 124");
        assert_eq!(e(one(kf("/a", (-2).into()))),
                   "conditions[0].frame_index must be -1 or in [0, 124) after 17n+5 frame alignment, got -2");
        let mut c = kf("/a", 0.into());
        c["start_time_seconds"] = 1.0.into();
        assert_eq!(e(one(c.clone())), "conditions[0].start_time_seconds is only allowed for video or video_audio references");
        c["start_time_seconds"] = (-1.0).into();
        assert_eq!(e(one(c.clone())), "conditions[0].start_time_seconds must be a non-negative finite number");
        c["start_time_seconds"] = "x".into();
        assert_eq!(e(one(c)), "conditions[0].start_time_seconds must be a number");
        let with = |k: &str, x: serde_json::Value| {
            let mut v = one(kf("/a", 0.into()));
            v[k] = x;
            v
        };
        assert_eq!(e(with("imgvid_cond_noise_aug_for_inference", 1.5.into())), "imgvid_cond_noise_aug_for_inference must be in [0, 1]");
        assert_eq!(e(with("imgvid_cond_noise_aug_for_inference", "abc".into())), "imgvid_cond_noise_aug_for_inference must be a number");
        assert_eq!(e(with("imgvid_cond_noise_aug_for_inference", true.into())), "imgvid_cond_noise_aug_for_inference must be a number");
        assert_eq!(e(with("audio_cond_noise_aug_for_inference", 2.into())), "audio_cond_noise_aug_for_inference must be in [0, 1]");
        assert_eq!(parse_video_job(&body(with("imgvid_cond_noise_aug_for_inference", "1".into()))).unwrap().imgvid_noise_aug, Some(1.0));
        assert_eq!(e(with("reference_resize_mode", "x".into())), "reference_resize_mode must be one of {'match', 'max', 'diffusers'}, got 'x'");
        assert!(parse_video_job(&body(with("reference_resize_mode", " MATCH ".into()))).is_ok());
        // conditions / target as JSON strings (_parse_extra_value)
        let mut v = one(kf("/a", 0.into()));
        v["conditions"] = serde_json::Value::String(v["conditions"].to_string());
        v["target"] = serde_json::Value::String(v["target"].to_string());
        assert_eq!(parse_video_job(&body(v)).unwrap().keyframes.len(), 1);
        let mut v = one(kf("/a", 0.into()));
        v["target"].as_object_mut().unwrap().remove("duration_seconds");
        assert_eq!(e(v), "target.duration_seconds is required");
        let mut v = one(kf("/a", 0.into()));
        v["task"] = "t2va".into();
        assert_eq!(e(v), "target.aspect_ratio for task 't2va' must be 'auto' or one of ['21:9', '16:9', '4:3', '1:1', '3:4', \
                          '9:16'], got '7:4'");
        let mut v = one(kf("/a", 0.into()));
        v["task"] = "t2va".into();
        v["target"]["aspect_ratio"] = "16:9".into();
        assert_eq!(e(v), "conditions must be empty for task 't2va' (got 1 entries)");
        // ref2va: SGLang's checks first, then not served
        let mut v = one(kf("/a", 0.into()));
        v["task"] = "ref2va".into();
        v["target"]["aspect_ratio"] = "16:9".into();
        assert_eq!(e(v.clone()), "ref2va keyframes require at least one reference condition; use task 'fl2va' for \
                                  keyframe-only generation");
        v["conditions"] = serde_json::json!([{"type": "image", "uri": "/r", "role": "reference"}]);
        let d = parse_video_draft(&serde_json::to_vec(&v).unwrap()).unwrap();
        assert_eq!((d.ref_conditions.len(), d.ref_conditions[0].material_chain(), d.duration_deferred),
                   (1, "image.reference_preserve", false));
        v["target"].as_object_mut().unwrap().remove("duration_seconds");
        assert!(e(v).starts_with("target.duration_seconds is required, or exactly one audio reference"));
        // SGLang's order: sampling-parameter checks before the canonical request, the seed list length after it
        let mut v = one(kf("/a", 9.into()));
        v["num_inference_steps"] = 0.into();
        assert_eq!(e(v), "num_inference_steps must be positive");
        let mut v = one(kf("/a", 0.into()));
        v["prompt"] = "".into();
        v["seed"] = serde_json::json!([1, 2]);
        v["n"] = 3.into();
        assert_eq!(e(v), "prompt must be a non-empty string");
        let mut v = one(kf("/a", 0.into()));
        v["quality"] = "exact".into();
        v["seed"] = serde_json::json!([1, 2]);
        v["n"] = 3.into();
        assert_eq!(e(v), "seed list length must match num_outputs_per_prompt (3) or total outputs (3), got 2");
    }

    /// R3 G3 / G6: SGLang's output count and seeds (video_api, expand_request_outputs), the x264 settings
    /// (adjust_output_quality, X264_PRESETS) and the record echoes; texts verbatim.
    #[test]
    fn g3_g6_outputs_seeds_and_encoding() {
        let job = |pairs: &[(&str, serde_json::Value)]| {
            let mut v = base();
            for (k, x) in pairs {
                v[*k] = x.clone();
            }
            parse_video_job(&body(v))
        };
        let seeds = |pairs: &[(&str, serde_json::Value)]| job(pairs).unwrap().seeds;
        assert_eq!(seeds(&[]), vec![42]);
        assert_eq!(seeds(&[("n", 3.into()), ("seed", 11.into())]), vec![11, 12, 13]);
        assert_eq!(seeds(&[("n", 0.into())]), vec![42]);
        assert_eq!(seeds(&[("n", (-3).into())]), vec![42]);
        assert_eq!(seeds(&[("n", 12.into())]).len(), 10);
        assert_eq!(seeds(&[("n", 5.into()), ("num_outputs_per_prompt", 2.into())]), vec![42, 43]);
        assert_eq!(seeds(&[("num_outputs_per_prompt", 0.into())]), vec![42]);
        assert_eq!(seeds(&[("num_outputs_per_prompt", 2.into()), ("seed", serde_json::json!([5, 99]))]), vec![5, 99]);
        assert_eq!(seeds(&[("n", 1.into()), ("seed", serde_json::json!([21]))]), vec![21]);
        let j = job(&[("n", 2.into()), ("seed", 7.into())]).unwrap();
        assert_eq!((j.output(0).seed, j.output(1).seed, j.req.seed), (7, 8, 7));
        let e = |pairs: &[(&str, serde_json::Value)]| job(pairs).map(|_| ()).unwrap_err();
        assert_eq!(e(&[("n", 3.into()), ("seed", serde_json::json!([1, 2]))]),
                   "seed list length must match num_outputs_per_prompt (3) or total outputs (3), got 2");
        assert_eq!(e(&[("seed", serde_json::json!([]))]), "seed list must not be empty");
        assert_eq!(e(&[("seed", serde_json::json!([5, -1]))]), "seed list must contain non-negative ints, got [5, -1]");
        assert_eq!(e(&[("seed", serde_json::json!([9223372036854775808u64]))]),
                   "MiniMax H3 seed must not exceed the signed int64 maximum, got 9223372036854775808");
        assert_eq!(e(&[("n", 2.into()), ("seed", serde_json::json!(9223372036854775807u64))]),
                   "MiniMax H3 scalar seed plus output index must fit the signed int64 upper bound");
        // encoding: output_compression wins over output_quality; crf = int((1 - c / 100) * 51)
        let crf = |pairs: &[(&str, serde_json::Value)]| job(pairs).unwrap().encode.crf().unwrap();
        assert_eq!(crf(&[]), 25);
        assert_eq!(crf(&[("output_quality", "high".into())]), 5);
        assert_eq!(crf(&[("output_quality", "low".into())]), 33);
        assert_eq!(crf(&[("output_quality", "maximum".into())]), 0);
        assert_eq!(crf(&[("output_quality", "default".into())]), 25);
        assert_eq!(crf(&[("output_compression", 73.into()), ("output_quality", "medium".into())]), 13);
        assert_eq!(job(&[("x264_preset", "veryslow".into())]).unwrap().encode.preset(), "veryslow");
        assert_eq!(job(&[]).unwrap().encode.preset(), "fast");
        assert_eq!(e(&[("output_quality", "best".into())]),
                   "Invalid output_quality 'best'. Expected one of: ['maximum', 'high', 'medium', 'low', 'default']");
        assert_eq!(e(&[("x264_preset", "x".into())]),
                   "x264_preset must be one of ultrafast, superfast, veryfast, faster, fast, medium, slow, slower, \
                    veryslow, placebo, got 'x'");
        for c in [-10, 0, 5, 9, 101, 150] {
            assert_eq!(e(&[("output_compression", c.into())]),
                       format!("output_compression {c} is not served: video quality must be between 1 and 10, i.e. \
                                output_compression 10-100 (SGLang accepts this request and fails the job after \
                                generation with that error)"));
        }
        for c in [10, 100] {
            assert!(job(&[("output_compression", c.into())]).is_ok());
        }
        // record echoes
        let j = job(&[]).unwrap();
        assert_eq!((j.quality_echo.as_str(), j.model.as_deref()), ("standard", None));
        let j = job(&[("quality", "lossless".into()), ("model", "m".into())]).unwrap();
        assert_eq!((j.quality_echo.as_str(), j.model.as_deref()), ("lossless", Some("m")));
    }

    /// R3 G4: the list query (FastAPI / pydantic 422 texts) and the query parser.
    #[test]
    fn g4_list_query() {
        let q = |t: &str| query_pairs(t);
        assert_eq!(q("/v1/videos"), vec![]);
        assert_eq!(q("/v1/videos?after=a%2Db&limit=5&order=asc&x=1+2&limit=6"),
                   vec![("after".to_string(), "a-b".to_string()), ("limit".into(), "5".into()), ("order".into(), "asc".into()),
                        ("x".into(), "1 2".into()), ("limit".into(), "6".into())]);
        assert_eq!(list_params(&q("/v1/videos")).unwrap(), (None, 20, false));
        assert_eq!(list_params(&q("/v1/videos?limit=5&limit=7&order=asc&after=z")).unwrap(), (Some("z".into()), 7, true));
        assert_eq!(list_params(&q("/v1/videos?limit=100&order=desc")).unwrap(), (None, 100, false));
        let detail = |t: &str| -> serde_json::Value {
            serde_json::from_slice::<serde_json::Value>(&list_params(&q(t)).unwrap_err()).unwrap()["detail"].clone()
        };
        assert_eq!(detail("/v1/videos?limit=0")[0]["type"], "greater_than_equal");
        assert_eq!(detail("/v1/videos?limit=101")[0]["msg"], "Input should be less than or equal to 100");
        assert_eq!(detail("/v1/videos?limit=abc")[0]["type"], "int_parsing");
        assert_eq!(detail("/v1/videos?order=up")[0]["msg"], "Input should be 'asc' or 'desc'");
        assert_eq!(detail("/v1/videos?limit=abc&order=up").as_array().unwrap().len(), 2);
    }

    #[test]
    fn python_number_formatting() {
        let f = |x: serde_json::Value| py_str(&x);
        assert_eq!(f(16.into()), "16");
        assert_eq!(f(16.0.into()), "16.0");
        assert_eq!(f(15.25.into()), "15.25");
        assert_eq!(f(1e20.into()), "1e+20");
        assert_eq!(f(0.00001.into()), "1e-05");
        assert_eq!(py_repr(&"it's".into()), "\"it's\"");
    }

    /// SGLang's own shape code enumerated (canvases, frame counts, tile batches, audio lengths): the shapes
    /// this server accepts must be exactly these.
    const K0_ENUM: &str = include_str!("testdata/k0-enum.json");

    #[test]
    fn accepted_shapes_match_k0() {
        let k0: serde_json::Value = serde_json::from_str(K0_ENUM).unwrap();
        let canvases: Vec<String> = accepted_canvases().unwrap().iter().map(|(w, h)| format!("{w}x{h}")).collect();
        let want: Vec<String> = k0["canvases"].as_array().unwrap().iter().map(|c| c.as_str().unwrap().to_string()).collect();
        assert_eq!(canvases, want);
        assert_eq!(canvases.len(), 251);
        let frames: Vec<i64> = k0["frame_counts"].as_array().unwrap().iter().map(|t| t["frames"].as_i64().unwrap()).collect();
        assert_eq!(crate::sgl_prep::accepted_frame_counts(), frames);
        for t in k0["frame_counts"].as_array().unwrap() {
            let (lt, at) = crate::sgl_prep::temporal_latents(t["frames"].as_i64().unwrap());
            assert_eq!((lt, at), (t["video_latent_t"].as_i64().unwrap(), t["audio_latent_t"].as_i64().unwrap()));
        }
        // per canvas: the tile batches SGLang's tiled_decode runs
        let mut bset = std::collections::BTreeSet::new();
        for (c, bs) in k0["video_vae_b_by_canvas"].as_object().unwrap() {
            let (w, h) = c.split_once('x').map(|(w, h)| (w.parse::<i64>().unwrap(), h.parse::<i64>().unwrap())).unwrap();
            let want: Vec<i64> = bs.as_array().unwrap().iter().map(|b| b.as_i64().unwrap()).collect();
            assert_eq!(crate::sgl_vae::canvas_tile_batches(h, w).0, want, "{c}");
            bset.extend(want);
        }
        // the t2va canvases need 1, 2, 3, 4, 6 (5 only comes with the fl2va canvases)
        assert_eq!(bset.into_iter().collect::<Vec<_>>(), vec![1, 2, 3, 4, 6]);
        // short_edge from SHORT_EDGE_STABLE up no longer changes the canvas (K0 checked to 20000)
        for ar in T2VA_ASPECT_RATIOS {
            let at = |se: i64| crate::sgl_prep::resolve_t2va(se, ar, 5.0).map(|g| (g.width, g.height)).unwrap();
            let fixed = at(crate::sgl_prep::SHORT_EDGE_STABLE);
            assert_eq!(fixed, at(20000), "{ar}");
            assert_eq!(k0["short_edge_finiteness"][ar]["canvas"], serde_json::json!([fixed.0, fixed.1]));
        }
    }

    #[test]
    fn every_accepted_shape_has_evidence() {
        let mut n = 0;
        for ar in T2VA_ASPECT_RATIOS {
            for se in SHORT_EDGE_MIN..=crate::sgl_prep::SHORT_EDGE_STABLE + 8 {
                for f in crate::sgl_prep::accepted_frame_counts() {
                    let d = if f == 362 { 15.0 } else { f as f64 / 24.0 };
                    let g = crate::sgl_prep::resolve_t2va(se, ar, d).unwrap();
                    assert_eq!(g.frame_count, f);
                    shape_has_evidence(&g).unwrap_or_else(|e| panic!("{ar} {se} {f}: {e}"));
                    n += 1;
                }
            }
        }
        assert!(n > 4016);
        // just below the floor: a side under 256 px
        let g = crate::sgl_prep::resolve_t2va(SHORT_EDGE_MIN - 1, "1:1", 5.0).unwrap();
        assert!(shape_has_evidence(&g).is_err());
    }

    #[test]
    fn cudnn_plan_names_compare_as_engine_and_knob_set() {
        // E1 job 20261207-083113-8536: the picked plan and its ledger entry, one plan in two knob orders
        let picked = "eng10_k24=1_k27=0_k38=0_k40=3_k41=2";
        assert!(same_cudnn_plan(picked, "eng10_k40=3_k41=2_k24=1_k38=0_k27=0"));
        assert!(!same_cudnn_plan(picked, "eng10_k40=3_k41=2_k24=1_k38=1_k27=0")); // STREAM_K differs
        assert!(!same_cudnn_plan(picked, "eng11_k40=3_k41=2_k24=1_k38=0_k27=0")); // engine differs
        assert!(!same_cudnn_plan(picked, "eng10_k40=3_k41=2_k24=1_k38=0")); // a knob missing
    }

    #[test]
    fn vae_tile_batches_served() {
        // tile batch 5 released after E1; 7 and up have no vendored build (MAX_TILE_AXIS caps the canvases)
        assert!((1..=6).all(vae_tile_batch_served));
        assert!(!vae_tile_batch_served(0) && !vae_tile_batch_served(7));
    }

    /// FAKE-SKIP-CHECKS A06 / A09 / A10: the fake device skips the kernels' integer checks, and every request is
    /// bounded on the host by the resident sizing (`serve_caps`; the front door, `host_part` and `check_geometry`
    /// refuse anything longer). So the kernel limits must hold at that sizing:
    ///   A06 pack_qkv      max(rows · QKV, rows · DI) <= INT32_MAX (h3-sgl-glue.cpp:352)
    ///   A09 silu_and_mul  hidden % 16 == 0 and rows · FFN <= UINT32_MAX (h3-sgl-glue.cpp:461, 466)
    ///   A10 linear/sgemm  m, n, k and the leading dimensions fit i32 (h3-sgl-glue.cpp:487, 610): DiT m = rows,
    ///                     encoder / refiner m = FL2VA_MAX_ROWS, vision m = FL2VA_MAX_PATCHES; n, k constants
    /// The fl2va sizing is the one every G2 job's PREFLIGHT printed (text_cap 2616, seq_cap 117632, rows_cap 14704).
    #[test]
    fn serve_caps_fit_the_kernel_integer_limits() {
        use crate::sgl_r1::{DI, FFN, QKV};
        let i32m = i32::MAX as usize;
        let fl = serve_caps(true).unwrap();
        assert_eq!(fl, ServeCaps { text_cap: 2616, nv_cap: 113_796, na_cap: 1206, seq_cap: 117_632 });
        let t2 = serve_caps(false).unwrap();
        assert_eq!(t2.text_cap, MAX_TEXT);
        assert!(t2.seq_cap <= fl.seq_cap && t2.nv_cap <= fl.nv_cap && t2.na_cap == fl.na_cap);
        for caps in [t2, fl] {
            assert_eq!(caps.seq_cap % 8, 0, "{caps:?}");
            let rows = caps.seq_cap / 8;
            assert!(rows * QKV.max(DI) <= i32m, "A06 {caps:?}");
            assert!(FFN % 16 == 0 && rows * FFN <= u32::MAX as usize, "A09 {caps:?}");
            // A10: each of m, n, k, ld must fit i32 (the products are not checked there); the largest n / k of any
            // DiT linear is 2 · FFN (gate and up fused) or QKV, and ld is k or n
            for m in [rows, crate::sgl_encoder::FL2VA_MAX_ROWS, crate::sgl_vision::FL2VA_MAX_PATCHES] {
                assert!(m <= i32m, "A10 m={m} {caps:?}");
            }
            assert!((2 * FFN).max(QKV) <= i32m, "A10 n/k");
        }
    }

    /// FAKE-SKIP-CHECKS A18: denorm_clamp needs 3 channels and its element count <= UINT32_MAX
    /// (h3-sgl-vae-glue.cpp:404, 410). `denorm_frames` passes 3 · count · H · W with count <= the video's frames, so
    /// it holds when the whole longest video of every decoded canvas fits (the source tensor too: same count).
    #[test]
    fn denorm_clamp_counts_fit_u32_on_every_decoded_canvas() {
        let frames_max = *crate::sgl_prep::accepted_frame_counts().last().unwrap() as u64;
        let canvases = decode_canvases().unwrap();
        assert!(!canvases.is_empty());
        let (worst, &(w, h)) = canvases.iter().map(|c| (3 * frames_max * (c.0 * c.1) as u64, c)).max().unwrap();
        assert!(worst <= u32::MAX as u64, "A18 {w}x{h}: 3 x {frames_max} x {w} x {h} = {worst}");
    }

    /// G2b: the fl2va canvas list is H0's enumeration (the generator's --check) and includes the t2va set. The
    /// decode-side checks accept every canvas: 14 need tile batch 5 (released after E1), 122 decode 9..=11 tiles on
    /// an axis (E1 covers both kinds). The vision ledger (H0a + the G2L job, merged by g2_vision_plans.py) covers every fl2va canvas with
    /// one and with two key frames.
    #[test]
    fn fl2va_canvases_and_their_evidence() {
        use crate::sgl_reserve::Task;
        let fl = fl2va_canvases().unwrap();
        assert_eq!(fl.len(), 1317);
        let t2 = accepted_canvases().unwrap();
        assert!(t2.iter().all(|c| fl.binary_search(c).is_ok()), "every t2va canvas is an fl2va canvas");
        let geo = |w: i64, h: i64, f: i64| {
            let d = if f == 362 { 15.0 } else { f as f64 / 24.0 };
            let g = crate::sgl_prep::resolve_t2va(768, "1:1", d).unwrap();
            crate::sgl_prep::Geometry { width: w, height: h, latent_h: h / 16, latent_w: w / 16, ..g }
        };
        let (mut tile5, mut wide, mut vision) = (0, 0, [0usize; 2]);
        for &(w, h) in &fl {
            let (bs, _) = crate::sgl_vae::canvas_tile_batches(h, w);
            let axis = crate::sgl_vae::split_tiles(h).0.len().max(crate::sgl_vae::split_tiles(w).0.len());
            tile5 += bs.contains(&5) as usize;
            wide += (axis > 8 && !bs.contains(&5)) as usize;
            for kf in 1..=2usize {
                let covered = crate::sgl_vision::vision_plan_missing(kf, (w / 16 * (h / 16)) as usize).unwrap().is_none();
                vision[kf - 1] += covered as usize;
                for f in crate::sgl_prep::accepted_frame_counts() {
                    match shape_has_evidence_for(Task::Fl2va, &geo(w, h, f), kf) {
                        Ok(()) => assert!(covered, "{w}x{h}"),
                        Err(e) => assert!(!covered && e.contains("no recorded cuDNN plan"), "{w}x{h}: {e}"),
                    }
                }
            }
        }
        assert_eq!((tile5, wide, vision), (14, 122, [1317, 1317]));
        assert_eq!(decode_canvases().unwrap().len(), 1317);
        // H0a request 8's shape: outside t2va, served for fl2va with two key frames
        assert!(shape_has_evidence_for(Task::T2va, &geo(1856, 576, 241), 0).is_err());
        assert!(shape_has_evidence_for(Task::Fl2va, &geo(1856, 576, 241), 2).is_ok());
        assert!(shape_has_evidence_for(Task::Fl2va, &geo(1856, 576, 241), 1).is_ok());
        // a (B, L) outside the ledgers stays refused (three key frames are refused before the plan lookup: the
        // ref2va rows of the G2L ledger do list some B = 3 shapes)
        assert!(crate::sgl_vision::vision_plan_missing(1, 7).unwrap().unwrap().contains("no recorded cuDNN plan"));
        assert!(shape_has_evidence_for(Task::Fl2va, &geo(1856, 576, 241), 3).is_err());
        // G8a-3: ref2va is served on the fl2va canvas set (its vision / VAE plans are per request, checked by the
        // ref2va front end); a canvas outside the set stays refused
        assert!(shape_has_evidence_for(Task::Ref2va, &geo(1024, 576, 121), 1).is_ok());
        assert!(shape_has_evidence_for(Task::Ref2va, &geo(1856, 576, 241), 0).is_ok());
        assert!(shape_has_evidence_for(Task::Ref2va, &geo(1000, 576, 121), 0).unwrap_err().contains("served set"));
        // the lists match their generators
        for script in ["g2_fl2va_canvases.py", "g2_vision_plans.py"] {
            let path = format!("{}/../../../../scripts/mxh3/r3/{script}", env!("CARGO_MANIFEST_DIR"));
            if std::path::Path::new(&path).exists() {
                let st = std::process::Command::new("python3").args([path.as_str(), "--check"]).status().unwrap();
                assert!(st.success(), "the list {script} writes is stale: rerun {path}");
            }
        }
    }

    /// K4: every DiT rows-per-rank value an accepted request can produce (seq / 8 for every canvas, frame
    /// count and prompt length 1..=512) has its vendored mxfp8 specializations, or is listed here (those get
    /// 400 under IG_MXH3_MXFP8=1).
    #[test]
    fn mxfp8_covers_every_accepted_row_count() {
        let mut rows = std::collections::BTreeSet::new();
        let frames = crate::sgl_prep::accepted_frame_counts();
        for (w, h) in accepted_canvases().unwrap() {
            for &f in &frames {
                let (lt, at) = crate::sgl_prep::temporal_latents(f);
                let media = (lt * (h / 32) * (w / 32) + 2 * at) as usize;
                for t in 1..=512usize {
                    rows.insert(crate::sgl_prep::packed_seq_len(t + media) / 8);
                }
            }
        }
        assert_eq!((*rows.first().unwrap(), *rows.last().unwrap()), (304, 13912));
        let missing: Vec<usize> = rows.iter().copied().filter(|&r| !mxh3_kernels::sgl::mx_table::block_rows_covered(r as i64)).collect();
        assert!(missing.is_empty(), "{} row counts without mxfp8 specializations, first {:?}", missing.len(),
                &missing[..missing.len().min(8)]);
    }

    #[test]
    fn cache_key_depends_on_ids_and_device_only() {
        let a = cache_key(&[64, 8251], 0);
        assert_eq!(a.len(), 64);
        assert_eq!(a, cache_key(&[64, 8251], 0));
        assert_ne!(a, cache_key(&[64, 8252], 0));
        assert_ne!(a, cache_key(&[64, 8251], 1));
        assert_ne!(a, cache_key(&[64], 0));
    }

    #[test]
    fn fl2va_cache_key_covers_every_image_input() {
        let ids = [64u32, 8251, 151655, 151655];
        let pos = [vec![0i64, 1, 2, 2], vec![0, 1, 2, 2], vec![0, 1, 2, 3]];
        let px = vec![7u8; 2 * 1536 * 2];
        let grid = [[1i64, 2, 4]];
        let k = |ids: &[u32], px: &[u8], grid: &[[i64; 3]], pos: &[Vec<i64>; 3], dev| {
            cache_key_fl2va(ids, &Fl2vaKeyInputs { pixel_bf16: px, patches: px.len() / 3072, grid_thw: grid,
                                                   positions: pos }, dev).unwrap()
        };
        let a = k(&ids, &px, &grid, &pos, 0);
        assert_eq!(a, k(&ids, &px, &grid, &pos, 0));
        assert_ne!(a, cache_key(&ids, 0), "fl2va and t2va keys never collide");
        let mut px2 = px.clone();
        px2[100] ^= 1;
        assert_ne!(a, k(&ids, &px2, &grid, &pos, 0), "one pixel bit");
        assert_ne!(a, k(&ids, &px, &[[1, 4, 2]], &pos, 0), "grid");
        let mut pos2 = pos.clone();
        pos2[1][3] = 3;
        assert_ne!(a, k(&ids, &px, &grid, &pos2, 0), "positions");
        assert_ne!(a, k(&ids, &px, &grid, &pos, 1), "device");
        assert_ne!(a, k(&[64, 8251, 151655, 151656], &px, &grid, &pos, 0), "ids");
        assert!(cache_key_fl2va(&ids, &Fl2vaKeyInputs { pixel_bf16: &px[1..], patches: 2, grid_thw: &grid,
                                                        positions: &pos }, 0).is_err());
    }

    #[test]
    fn lru_evicts_oldest_and_refreshes_on_get() {
        let mut c: Lru<u8> = Lru::new(10, 3);
        assert!(c.insert("a".into(), 4, 1).is_empty());
        assert!(c.insert("b".into(), 4, 2).is_empty());
        assert_eq!(c.get("a"), Some(&1)); // a is now the newest
        assert_eq!(c.insert("c".into(), 4, 3), vec!["b".to_string()]);
        assert!(c.contains("a") && c.contains("c") && !c.contains("b"));
        assert!(c.insert("big".into(), 11, 9).is_empty());
        assert!(!c.contains("big"));
        c.insert("d".into(), 1, 4);
        c.insert("e".into(), 1, 5);
        assert_eq!(c.len(), 3); // entry cap
    }

    #[test]
    fn seconds_format() {
        assert_eq!(format_seconds(5.0), "5");
        assert_eq!(format_seconds(124.0 / 24.0), "5.166667");
        assert_eq!(format_seconds(2.5), "2.5");
    }

    #[test]
    fn sps_pix_fmt_high_420() {
        // x264 High profile SPS for 1344x768 4:2:0 8-bit: 67 64 00 20 ac d9 ...
        let sps = [0x67, 0x64, 0x00, 0x20, 0xac, 0xd9, 0x40, 0x54, 0x06, 0x1e, 0xc0];
        assert_eq!(sps_pix_fmt(&sps).unwrap(), "yuv420p");
    }

    #[test]
    fn http_request_roundtrip() {
        let raw = b"POST /v1/videos HTTP/1.1\r\nHost: x\r\nContent-Length: 4\r\n\r\nabcd";
        let r = read_request(&mut &raw[..]).unwrap();
        assert_eq!((r.method.as_str(), r.path.as_str(), r.body.as_slice()), ("POST", "/v1/videos", &b"abcd"[..]));
        let mut out = Vec::new();
        write_response(&mut out, 404, "application/json", b"{}").unwrap();
        assert!(out.starts_with(b"HTTP/1.1 404 Not Found\r\n"));
    }
}
