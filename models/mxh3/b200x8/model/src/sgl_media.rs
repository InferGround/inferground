//! R3 G8a: the audio / video material probe of SGLang 0.5.23's front door
//! (minimax_h3/material_io.py:219-534 `_parse_frame_rate`, `_parse_display_ratio`, `_stream_rotation_degrees`,
//! `_display_geometry`, `_ffprobe_media`, `_validate_localized_media`): the ffprobe command line, and the facts
//! SGLang derives from ffprobe's JSON. The server runs the pinned /usr/bin/ffprobe (sha256 checked at start, like
//! ffmpeg; it is called as an external program, never linked); this module only builds the argv and reads the JSON.
//! English-only code.

use serde_json::Value;

pub const TEXT_MEDIA_INVALID: &str = "MiniMax H3 media material is invalid";

const STREAM_ENTRIES: &str = "stream=codec_type,width,height,duration,sample_rate,channels,\
                              avg_frame_rate,r_frame_rate,nb_frames,sample_aspect_ratio,display_aspect_ratio\
                              :stream_tags=rotate";
const FORMAT_WHITELIST: &str = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,wav,mp3,flac,ogg";
const ALLOWED_FORMATS: [&str; 12] =
    ["mov", "mp4", "m4a", "3gp", "3g2", "mj2", "matroska", "webm", "wav", "mp3", "flac", "ogg"];

/// `_FFPROBE_ENTRY_VARIANTS`: the first needs ffprobe >= 6.0 (stream_side_data); SGLang retries with the second
/// only when ffprobe says "No match for section".
pub fn ffprobe_entry_variants() -> [String; 2] {
    [format!("{STREAM_ENTRIES}:stream_side_data=rotation:format=format_name,duration"),
     format!("{STREAM_ENTRIES}:format=format_name,duration")]
}

/// `_ffprobe_media`'s argv for one entry variant (argv[0] as SGLang names the program).
pub fn ffprobe_argv(path: &str, entries: &str) -> Vec<String> {
    ["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-format_whitelist", FORMAT_WHITELIST, "-show_entries",
     entries, "-of", "json", "-i", path]
        .map(String::from)
        .to_vec()
}

/// Python `float(s)` on a str (strip, optional sign, decimal / exponent, inf / infinity / nan, `_` between digits).
/// None where Python raises ValueError.
pub fn py_float_str(s: &str) -> Option<f64> {
    let t = s.trim_matches(|c: char| c.is_whitespace() || ('\x1c'..='\x1f').contains(&c));
    if t.is_empty() {
        return None;
    }
    let (sign, body) = match t.as_bytes()[0] {
        b'+' => (1.0, &t[1..]),
        b'-' => (-1.0, &t[1..]),
        _ => (1.0, t),
    };
    let low = body.to_ascii_lowercase();
    if low == "inf" || low == "infinity" {
        return Some(sign * f64::INFINITY);
    }
    if low == "nan" {
        return Some(f64::NAN);
    }
    // underscores only between digits
    let b = body.as_bytes();
    for (i, &c) in b.iter().enumerate() {
        if c == b'_' && (i == 0 || i + 1 == b.len() || !b[i - 1].is_ascii_digit() || !b[i + 1].is_ascii_digit()) {
            return None;
        }
    }
    let clean: String = body.chars().filter(|&c| c != '_').collect();
    // Rust accepts "inf" / "nan" spellings Python also accepts (handled above) and nothing Python rejects here,
    // except a bare "." or exponent-only forms, which both reject.
    if !clean.bytes().all(|c| c.is_ascii_digit() || matches!(c, b'.' | b'e' | b'E' | b'+' | b'-')) {
        return None;
    }
    clean.parse::<f64>().ok().map(|v| sign * v)
}

/// Python `float(value)` on a JSON value (int / float / str); None where Python raises.
fn py_float(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => py_float_str(s),
        Value::Bool(b) => Some(*b as i64 as f64),
        _ => None,
    }
}

/// Python `int(value or 0)`: None where Python raises (a non-integral str, a float str, ...).
fn py_int_or0(v: Option<&Value>) -> Option<i64> {
    match v {
        None | Some(Value::Null) => Some(0),
        Some(Value::Bool(b)) => Some(*b as i64),
        Some(Value::Number(n)) => n.as_i64().or_else(|| n.as_f64().map(|f| f.trunc() as i64)),
        Some(Value::String(s)) if s.is_empty() => Some(0),
        Some(Value::String(s)) => {
            let t = s.trim();
            let (neg, d) = match t.as_bytes().first() {
                Some(b'+') => (false, &t[1..]),
                Some(b'-') => (true, &t[1..]),
                _ => (false, t),
            };
            if d.is_empty() || !d.bytes().all(|c| c.is_ascii_digit() || c == b'_') || d.starts_with('_')
                || d.ends_with('_') || d.contains("__") {
                return None;
            }
            let x: i64 = d.replace('_', "").parse().ok()?;
            Some(if neg { -x } else { x })
        }
        _ => None,
    }
}

fn is_missing(v: Option<&Value>, extra: &[&str]) -> bool {
    match v {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) => s.is_empty() || s == "N/A" || extra.contains(&s.as_str()),
        _ => false,
    }
}

/// `_parse_frame_rate`.
pub fn parse_frame_rate(v: Option<&Value>) -> f64 {
    if is_missing(v, &["0/0"]) {
        return 0.0;
    }
    let raw = match v.unwrap() {
        Value::String(s) => s.clone(),
        other => crate::sgl_serve::py_str(other),
    };
    let parsed = if let Some((n, d)) = raw.split_once('/') {
        match (py_float_str(n), py_float_str(d)) {
            (Some(n), Some(d)) => if d != 0.0 { n / d } else { 0.0 },
            _ => return 0.0,
        }
    } else {
        match py_float_str(&raw) {
            Some(x) => x,
            None => return 0.0,
        }
    };
    if parsed.is_finite() { parsed } else { 0.0 }
}

/// `_parse_display_ratio`.
pub fn parse_display_ratio(v: Option<&Value>) -> f64 {
    if is_missing(v, &["0:1", "0/1"]) {
        return 0.0;
    }
    let raw = match v.unwrap() {
        Value::String(s) => s.trim().to_string(),
        other => crate::sgl_serve::py_str(other).trim().to_string(),
    };
    let sep = if raw.contains(':') { Some(':') } else if raw.contains('/') { Some('/') } else { None };
    let ratio = match sep {
        None => match py_float_str(&raw) {
            Some(x) => x,
            None => return 0.0,
        },
        Some(c) => {
            let (n, d) = raw.split_once(c).unwrap();
            match (py_float_str(n), py_float_str(d)) {
                (Some(_), Some(d)) if d == 0.0 => return 0.0,
                (Some(n), Some(d)) => n / d,
                _ => return 0.0,
            }
        }
    };
    if ratio.is_finite() && ratio > 0.0 { ratio } else { 0.0 }
}

/// Python `x % 360.0` (result has the sign of the divisor).
fn py_mod(x: f64, m: f64) -> f64 {
    let r = x % m;
    if r != 0.0 && (r < 0.0) != (m < 0.0) { r + m } else { r }
}

/// `_stream_rotation_degrees`.
pub fn stream_rotation_degrees(stream: &Value) -> f64 {
    let mut values: Vec<Option<&Value>> = Vec::new();
    if let Some(Value::Array(sd)) = stream.get("side_data_list") {
        for item in sd {
            if item.is_object() {
                values.push(item.get("rotation"));
            }
        }
    }
    if let Some(tags) = stream.get("tags").filter(|t| t.is_object()) {
        values.push(tags.get("rotate"));
    }
    for v in values {
        if is_missing(v, &[]) {
            continue;
        }
        if let Some(r) = py_float(v.unwrap()) {
            if r.is_finite() {
                return py_mod(r, 360.0);
            }
        }
    }
    0.0
}

/// `_display_geometry` -> (display width, display height, sar, rotation).
pub fn display_geometry(stream: &Value) -> Result<(f64, f64, f64, f64), String> {
    let coded_w = py_int_or0(stream.get("width")).ok_or(TEXT_MEDIA_INVALID)? as f64;
    let coded_h = py_int_or0(stream.get("height")).ok_or(TEXT_MEDIA_INVALID)? as f64;
    let sar = match parse_display_ratio(stream.get("sample_aspect_ratio")) {
        x if x != 0.0 => x,
        _ => 1.0,
    };
    let dar = parse_display_ratio(stream.get("display_aspect_ratio"));
    let ph = coded_h;
    let pw = if dar > 0.0 { dar * ph } else { coded_w * sar };
    let rotation = stream_rotation_degrees(stream);
    let qt = (rotation / 90.0).round_ties_even();
    if (rotation - qt * 90.0).abs() <= 1e-6 {
        if (qt as i64).rem_euclid(2) == 1 {
            return Ok((ph, pw, sar, rotation));
        }
        return Ok((pw, ph, sar, rotation));
    }
    let rad = rotation.to_radians_py();
    let (c, s) = (rad.cos().abs(), rad.sin().abs());
    Ok((pw * c + ph * s, pw * s + ph * c, sar, rotation))
}

trait ToRadiansPy {
    fn to_radians_py(self) -> f64;
}

impl ToRadiansPy for f64 {
    /// CPython `math.radians(x)` = x * (pi / 180) (degToRad = Py_MATH_PI / 180.0).
    fn to_radians_py(self) -> f64 {
        self * (std::f64::consts::PI / 180.0)
    }
}

/// The facts of one audio / video material (the subset of SGLang's dict the ref2va front door and pre-queue read).
#[derive(Clone, Debug, PartialEq)]
pub struct MediaFacts {
    pub duration_seconds: f64,
    pub has_audio: bool,
    /// video: (display width, display height)
    pub display: Option<(f64, f64)>,
    pub fps: Option<f64>,
    pub frame_count: Option<i64>,
    pub video_duration_seconds: Option<f64>,
    pub audio_sample_rate: Option<i64>,
    pub audio_channels: Option<i64>,
    pub audio_duration_seconds: Option<f64>,
}

/// `_validate_localized_media` for condition types audio / video / video_audio, from ffprobe's JSON output
/// (`json.loads(stdout)`). Errors carry SGLang's texts.
pub fn facts_from_ffprobe(payload: &Value, condition_type: &str) -> Result<MediaFacts, String> {
    let empty = Vec::new();
    let streams: &Vec<Value> = match payload.get("streams") {
        Some(Value::Array(a)) => a,
        None | Some(Value::Null) => &empty,
        _ => return Err(TEXT_MEDIA_INVALID.into()),
    };
    let fmt = payload.get("format").filter(|f| f.is_object());
    let fmt_name = match fmt.and_then(|f| f.get("format_name")) {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => crate::sgl_serve::py_str(other),
    };
    // set("".split(",")) == {""}: never a subset of the allowed formats
    if !fmt_name.split(',').all(|n| ALLOWED_FORMATS.contains(&n)) {
        return Err("MiniMax H3 media container format is not allowed".into());
    }
    let kind = |s: &Value| s.get("codec_type").and_then(|c| c.as_str()).map(String::from);
    let video: Vec<&Value> = streams.iter().filter(|s| kind(s).as_deref() == Some("video")).collect();
    let audio: Vec<&Value> = streams.iter().filter(|s| kind(s).as_deref() == Some("audio")).collect();
    if (condition_type == "video" || condition_type == "video_audio") && video.is_empty() {
        return Err("MiniMax H3 video material has no video stream".into());
    }
    if (condition_type == "audio" || condition_type == "video_audio") && audio.is_empty() {
        return Err("MiniMax H3 audio material has no audio stream".into());
    }
    for s in &video {
        let w = py_int_or0(s.get("width")).ok_or("MiniMax H3 video material has invalid dimensions")?;
        let h = py_int_or0(s.get("height")).ok_or("MiniMax H3 video material has invalid dimensions")?;
        if w <= 0 || h <= 0 {
            return Err("MiniMax H3 video material has no positive dimensions".into());
        }
        let fps = match parse_frame_rate(s.get("avg_frame_rate")) {
            x if x != 0.0 => x,
            _ => parse_frame_rate(s.get("r_frame_rate")),
        };
        if fps <= 0.0 {
            return Err("MiniMax H3 video material has no usable frame rate".into());
        }
    }
    for s in &audio {
        let sr = py_int_or0(s.get("sample_rate")).ok_or("MiniMax H3 audio material has invalid metadata")?;
        let ch = py_int_or0(s.get("channels")).ok_or("MiniMax H3 audio material has invalid metadata")?;
        if sr <= 0 {
            return Err("MiniMax H3 audio material has no usable sample rate".into());
        }
        if ch <= 0 {
            return Err("MiniMax H3 audio material has no usable channel count".into());
        }
    }
    let mut durations = Vec::new();
    let mut cands: Vec<Option<&Value>> = vec![fmt.and_then(|f| f.get("duration"))];
    cands.extend(streams.iter().map(|s| s.get("duration")));
    for v in cands {
        if is_missing(v, &[]) {
            continue;
        }
        if let Some(d) = py_float(v.unwrap()) {
            if d.is_finite() && d > 0.0 {
                durations.push(d);
            }
        }
    }
    if durations.is_empty() {
        return Err("MiniMax H3 media material has no positive duration".into());
    }
    let duration = durations.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut f = MediaFacts {
        duration_seconds: duration,
        has_audio: !audio.is_empty(),
        display: None,
        fps: None,
        frame_count: None,
        video_duration_seconds: None,
        audio_sample_rate: None,
        audio_channels: None,
        audio_duration_seconds: None,
    };
    if let Some(pv) = video.first() {
        let (dw, dh, _sar, _rot) = display_geometry(pv)?;
        let fps = match parse_frame_rate(pv.get("avg_frame_rate")) {
            x if x > 0.0 => x,
            _ => parse_frame_rate(pv.get("r_frame_rate")),
        };
        let fallback = || 1i64.max((duration * fps).round_ties_even() as i64);
        let fc = match pv.get("nb_frames") {
            Some(Value::String(s)) => py_int_or0(Some(&Value::String(s.clone()))).filter(|_| !s.is_empty()),
            Some(v @ (Value::Number(_) | Value::Bool(_))) => py_int_or0(Some(v)),
            _ => None,
        };
        let fc = match fc {
            Some(c) if c > 0 => c,
            _ => fallback(),
        };
        let vd = match pv.get("duration").and_then(py_float) {
            Some(d) if d.is_finite() && d > 0.0 => d,
            _ => fc as f64 / fps,
        };
        f.display = Some((dw, dh));
        f.fps = Some(fps);
        f.frame_count = Some(fc);
        f.video_duration_seconds = Some(vd);
    }
    if let Some(a) = audio.first() {
        f.audio_sample_rate = py_int_or0(a.get("sample_rate"));
        f.audio_channels = py_int_or0(a.get("channels"));
        f.audio_duration_seconds = Some(match a.get("duration").and_then(py_float) {
            Some(d) if d.is_finite() && d > 0.0 => d,
            _ => duration,
        });
    }
    Ok(f)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn python_float_parsing() {
        assert_eq!(py_float_str(" 4.000000 "), Some(4.0));
        assert_eq!(py_float_str("1_000.5"), Some(1000.5));
        assert_eq!(py_float_str("_1"), None);
        assert_eq!(py_float_str("N/A"), None);
        assert_eq!(py_float_str("-Infinity"), Some(f64::NEG_INFINITY));
        assert_eq!(py_float_str("1e3"), Some(1000.0));
    }

    #[test]
    fn rates_ratios_rotation() {
        assert_eq!(parse_frame_rate(Some(&json!("24000/1001"))), 24000.0 / 1001.0);
        assert_eq!(parse_frame_rate(Some(&json!("0/0"))), 0.0);
        assert_eq!(parse_frame_rate(Some(&json!("30/0"))), 0.0);
        assert_eq!(parse_display_ratio(Some(&json!("16:9"))), 16.0 / 9.0);
        assert_eq!(parse_display_ratio(Some(&json!("0:1"))), 0.0);
        let s = json!({"width": 1920, "height": 1080, "side_data_list": [{"rotation": -90}]});
        assert_eq!(stream_rotation_degrees(&s), 270.0);
        assert_eq!(display_geometry(&s).unwrap(), (1080.0, 1920.0, 1.0, 270.0));
    }

    #[test]
    fn facts_of_a_video_with_audio() {
        let p = json!({"streams": [
            {"codec_type": "video", "width": 1280, "height": 720, "avg_frame_rate": "24/1", "nb_frames": "120",
             "duration": "5.000000", "sample_aspect_ratio": "1:1", "display_aspect_ratio": "16:9"},
            {"codec_type": "audio", "sample_rate": "44100", "channels": 2, "duration": "5.015000"}],
            "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2", "duration": "5.015000"}});
        let f = facts_from_ffprobe(&p, "video_audio").unwrap();
        assert_eq!((f.duration_seconds, f.has_audio, f.frame_count), (5.015, true, Some(120)));
        assert_eq!(f.display, Some((1280.0, 720.0)));
        assert_eq!((f.audio_sample_rate, f.audio_duration_seconds), (Some(44100), Some(5.015)));
        assert!(facts_from_ffprobe(&json!({"streams": [], "format": {"format_name": "avi"}}), "audio").is_err());
        assert!(facts_from_ffprobe(&json!({"streams": [], "format": {}}), "audio").is_err());
    }
}
