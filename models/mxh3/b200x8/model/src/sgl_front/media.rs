//! R3 G8a C-a: localizing and probing one ref2va audio / video material as SGLang 0.5.23's pre-queue does
//! (minimax_h3/material_io.py:200-206 `_safe_suffix`, 555-571 `_material_output_paths`, 742-801 the http copy,
//! 803-920 `minimax_h3_localize_material_uri`, 313-353 `_ffprobe_media`, 356-534 `_validate_localized_media`).
//! - Local paths and file:// URIs are probed in place (never read into memory here).
//! - http(s), data / base64 and tar members are written to `<workdir>/condition_<i:04>{suffix}`, the suffix from
//!   the source name (URL path / tar member), else the media type, else the condition type's default, because
//!   ffprobe's format probe may weigh the file name.
//! - ffprobe is the pinned [`FFPROBE`], run as an external program; its JSON goes through
//!   `sgl_media::facts_from_ffprobe`.
//! English-only code.

use std::path::{Path, PathBuf};
use std::process::Command;

use super::{base64_material, checked_local, expanduser, http, py_repr, tar, urlsplit, FrontDoor, PostError, Source,
            TEXT_REMOTE_OFF, with_i};
use crate::sgl_media::{facts_from_ffprobe, ffprobe_argv, ffprobe_entry_variants, MediaFacts, TEXT_MEDIA_INVALID};

/// The ffprobe the release was validated with (Ubuntu 24.04's package); the default of [`ffprobe`].
pub const FFPROBE: &str = "/usr/bin/ffprobe";

/// The ffprobe that reads ref2va reference media: `IG_MXH3_FFPROBE` (the launcher's `media.ffprobe`), else
/// [`FFPROBE`].
pub fn ffprobe() -> String {
    std::env::var(crate::sgl_ref2va::ENV_FFPROBE).ok().filter(|s| !s.is_empty()).unwrap_or_else(|| FFPROBE.to_string())
}

/// `_DEFAULT_SUFFIX_BY_TYPE`
fn default_suffix(ty: &str) -> &'static str {
    match ty {
        "image" => ".png",
        "video" | "video_audio" => ".mp4",
        "audio" => ".wav",
        _ => ".bin",
    }
}

/// `_SUFFIX_BY_MEDIA_TYPE`
fn suffix_by_media_type(mt: &str) -> Option<&'static str> {
    Some(match mt {
        "image/jpeg" => ".jpg",
        "image/png" => ".png",
        "image/webp" => ".webp",
        "video/mp4" => ".mp4",
        "video/quicktime" => ".mov",
        "audio/mpeg" => ".mp3",
        "audio/mp4" => ".m4a",
        "audio/wav" | "audio/x-wav" => ".wav",
        "audio/flac" => ".flac",
        _ => return None,
    })
}

/// `_safe_suffix(value)`: `Path(urlsplit(value).path).suffix.lower()` when it is at most 10 characters and
/// alphanumeric after the dot.
pub fn safe_suffix(value: Option<&str>) -> Result<Option<String>, String> {
    let Some(v) = value.filter(|v| !v.is_empty()) else { return Ok(None) };
    let path = urlsplit(v)?.path;
    // pathlib: the last non-empty component ("a/b/" -> "b"); suffix = name[rfind('.'):] when 0 < i < len - 1
    let name = path.split('/').filter(|c| !c.is_empty() && *c != ".").next_back().unwrap_or("");
    let suffix = match name.rfind('.') {
        Some(i) if i > 0 && i < name.len() - 1 => name[i..].to_lowercase(),
        _ => return Ok(None),
    };
    let rest: Vec<char> = suffix.chars().skip(1).collect();
    if suffix.chars().count() <= 10 && !rest.is_empty() && rest.iter().all(|c| c.is_alphanumeric()) {
        Ok(Some(suffix))
    } else {
        Ok(None)
    }
}

/// `_base64_uri_payload_start`'s media type (the caller has already validated the URI's header).
fn data_uri_media_type(uri: &str) -> Option<String> {
    let header = if let Some(rest) = uri.strip_prefix("data:") {
        rest.split(',').next()?
    } else {
        let rest = uri.strip_prefix("base64://")?;
        rest.split_once(',')?.0
    };
    let mt = header.split(';').next().unwrap_or("").to_lowercase();
    if mt.is_empty() { None } else { Some(mt) }
}

/// One localized audio / video material.
pub struct MediaMaterial {
    pub source: Source,
    /// what ffprobe (and later ffmpeg) opens
    pub path: PathBuf,
    pub facts: MediaFacts,
}

/// Write a fetched material as SGLang does (`.partial`, then rename).
fn write_copy(workdir: &Path, i: usize, suffix: &str, bytes: &[u8]) -> Result<PathBuf, PostError> {
    let out = workdir.join(format!("condition_{i:04}{suffix}"));
    let partial = workdir.join(format!("condition_{i:04}{suffix}.partial"));
    std::fs::write(&partial, bytes).map_err(|e| PostError::internal(format!("{}: {e}", partial.display())))?;
    std::fs::rename(&partial, &out).map_err(|e| PostError::internal(format!("{}: {e}", out.display())))?;
    Ok(out)
}

/// `_ffprobe_media(path)`: the first entry variant; the second only when ffprobe reports "No match for section".
/// Any other failure (exit status, spawn error, bad JSON) is SGLang's "media material is invalid".
pub fn run_ffprobe(program: &str, path: &Path) -> Result<serde_json::Value, PostError> {
    let p = path.to_string_lossy();
    for entries in ffprobe_entry_variants() {
        let out = crate::sgl_ref2va::media_command(program).args(&ffprobe_argv(&p, &entries)[1..]).output()
            .map_err(|_| PostError::bad(TEXT_MEDIA_INVALID))?;
        if !out.status.success() {
            if String::from_utf8_lossy(&out.stderr).contains("No match for section") {
                continue;
            }
            return Err(PostError::bad(TEXT_MEDIA_INVALID));
        }
        return serde_json::from_slice(&out.stdout).map_err(|_| PostError::bad(TEXT_MEDIA_INVALID));
    }
    Err(PostError::bad(TEXT_MEDIA_INVALID))
}

/// `minimax_h3_localize_material_uri` + `_validate_localized_media` for condition `i` of type `ty`
/// (audio / video / video_audio). Fetched copies go to `workdir` (request-owned, removed with the request).
pub fn localize_media(fd: &FrontDoor, i: usize, uri: &str, ty: &str, workdir: &Path, program: &str)
                      -> Result<MediaMaterial, PostError> {
    let special = ["data", "base64", "tar+offset", "tar+b64header"].into_iter().find(|s| uri.starts_with(&format!("{s}:")));
    let (scheme, split) = match special {
        Some(s) => (s.to_string(), None),
        None => {
            let sp = urlsplit(uri).map_err(PostError::bad)?;
            (sp.scheme.clone(), Some(sp))
        }
    };
    let (source, path) = match scheme.as_str() {
        "file" => {
            let sp = split.unwrap();
            if !sp.netloc.is_empty() && sp.netloc != "localhost" {
                return Err(PostError::bad(format!("file URI host must be local, got {}",
                                                  py_repr(&serde_json::Value::String(sp.netloc)))));
            }
            let p = checked_local(fd, i, &http::unquote(&sp.path))?;
            (Source::Local(p.clone()), p)
        }
        "" => {
            let p = checked_local(fd, i, &expanduser(uri).map_err(PostError::internal)?)?;
            (Source::Local(p.clone()), p)
        }
        "s3" => return Err(PostError::internal("MiniMax H3 s3:// material URIs require a configured artifact resolver")),
        "http" | "https" => {
            if !fd.remote_media {
                return Err(PostError::bad(with_i(TEXT_REMOTE_OFF, i)));
            }
            let (b, ct) = match http::urlopen_typed(uri, fd.http_timeout) {
                Ok((b, _)) if b.is_empty() => return Err(PostError::bad(format!("HTTP material body is empty: {uri}"))),
                Ok(x) => x,
                Err(http::FetchError::Value(m)) => return Err(PostError::bad(m)),
                Err(http::FetchError::Server(m)) => return Err(PostError::internal(m)),
            };
            let suffix = match safe_suffix(Some(uri)).map_err(PostError::bad)? {
                Some(s) => s,
                None => suffix_by_media_type(&ct).unwrap_or(default_suffix(ty)).to_string(),
            };
            (Source::Fetched, write_copy(workdir, i, &suffix, &b)?)
        }
        "data" | "base64" => {
            let b = base64_material(uri).map_err(PostError::bad)?;
            let suffix = data_uri_media_type(uri).as_deref().and_then(suffix_by_media_type)
                .unwrap_or(default_suffix(ty)).to_string();
            (Source::Fetched, write_copy(workdir, i, &suffix, &b)?)
        }
        "tar+offset" | "tar+b64header" => {
            let (b, member) = tar::read_tar_member_named(fd, i, uri)?;
            let suffix = match safe_suffix(member.as_deref()).map_err(PostError::bad)? {
                Some(s) => s,
                None => default_suffix(ty).to_string(),
            };
            (Source::Fetched, write_copy(workdir, i, &suffix, &b)?)
        }
        s => {
            return Err(PostError::internal(format!("MiniMax H3 material localization does not support URI scheme {}",
                                                   py_repr(&serde_json::Value::String(s.into())))))
        }
    };
    let payload = run_ffprobe(program, &path)?;
    let facts = facts_from_ffprobe(&payload, ty).map_err(PostError::bad)?;
    Ok(MediaMaterial { source, path, facts })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix_rules() {
        assert_eq!(safe_suffix(Some("https://h/x/clip.MP4?a=1")).unwrap(), Some(".mp4".into()));
        assert_eq!(safe_suffix(Some("https://h/x/clip")).unwrap(), None);
        assert_eq!(safe_suffix(Some("https://h/x/.hidden")).unwrap(), None);
        assert_eq!(safe_suffix(Some("a/b.tar.gz")).unwrap(), Some(".gz".into()));
        assert_eq!(safe_suffix(Some("a/b.verylongext1")).unwrap(), None);
        assert_eq!(safe_suffix(Some("a/b.m-4")).unwrap(), None);
        assert_eq!(data_uri_media_type("data:Audio/WAV;base64,AAAA"), Some("audio/wav".into()));
        assert_eq!(data_uri_media_type("base64://AAAA"), None);
        assert_eq!(http::content_type(Some("Video/MP4; charset=x")), "video/mp4");
        assert_eq!(http::content_type(None), "text/plain");
    }
}
