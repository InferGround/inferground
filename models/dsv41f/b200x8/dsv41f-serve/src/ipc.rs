//! Frontend <-> worker protocol.
//!
//! One Unix stream per worker, frames of `u32` little-endian length plus a
//! JSON body. Traffic is small (token ids and control), a few thousand frames
//! per second per rank at full load, so JSON keeps the protocol inspectable.

use std::io::{self, Read, Write};

use serde::ser::SerializeStruct;
use serde::{Deserialize, Serialize, Serializer};

pub use inferground_backend::RankLoad;
use inferground_backend::{Finish, RequestId, Sampling, TokenLogprob, Usage};

/// Largest accepted frame: the images the frontend takes in one request (216 MiB resized, 288 MiB
/// as base64) and 32 MiB for the rest of it (a prompt of 1 Mi token ids is at most 8 MiB as JSON).
pub const MAX_FRAME_BYTES: usize = 320 << 20;

/// A request as the worker receives it (already admitted by the frontend).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkerRequest {
    pub rid: RequestId,
    pub input_ids: Vec<u32>,
    pub max_new_tokens: u32,
    pub min_new_tokens: u32,
    pub stop_token_ids: Vec<u32>,
    pub sampling: Sampling,
    pub logprobs: Option<u8>,
    /// Cache namespace (`cache_salt`): requests with different salts never share
    /// a prefix. The rank's cache tree is matched in the worker at admission.
    pub cache_salt: Option<String>,
    /// The request is grammar-constrained: its matcher stays in the frontend
    /// and every step of it goes through `Drafts` / `Mask`.
    #[serde(default)]
    pub grammar: bool,
    /// The request's images (`MmInput`), ascending and disjoint; empty for text.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<WireImage>,
}

/// One image of a request on the wire: the frontend's `MmInput` as the engine takes it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireImage {
    /// First prompt row of the image's span (`token_range.start`).
    pub start: u32,
    /// Rows of the span (`token_range`'s length, start and end markers included).
    pub span: u32,
    /// Delivered size (`shape` `[height, width, 3]`).
    pub width: u32,
    pub height: u32,
    /// The decoded source image's `(width, height)` (`orig_size`), which the layout is planned from.
    pub source: [u32; 2],
    /// HWC `uint8` RGB at the delivered size, base64 (standard alphabet, padded).
    pub rgb: String,
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Standard padded base64 of `bytes` (images are megabytes; JSON number arrays would be 4x).
pub fn base64_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = (u32::from(chunk[0]) << 16) | (u32::from(*chunk.get(1).unwrap_or(&0)) << 8) | u32::from(*chunk.get(2).unwrap_or(&0));
        for i in 0..4 {
            out.push(if i <= chunk.len() { B64[(n >> (18 - 6 * i)) as usize & 63] as char } else { '=' });
        }
    }
    out
}

/// Inverse of [`base64_encode`]; rejects anything else.
pub fn base64_decode(text: &str) -> Result<Vec<u8>, String> {
    let text = text.as_bytes();
    if !text.len().is_multiple_of(4) {
        return Err("base64 length is not a multiple of 4".into());
    }
    let value = |c: u8| B64.iter().position(|&b| b == c).map(|v| v as u32);
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    for (i, quad) in text.chunks(4).enumerate() {
        let last = i + 1 == text.len() / 4;
        let pad = quad.iter().rev().take_while(|&&c| c == b'=').count();
        if pad > 2 || (pad > 0 && !last) {
            return Err("misplaced base64 padding".into());
        }
        let mut n = 0u32;
        for &c in &quad[..4 - pad] {
            n = (n << 6) | value(c).ok_or("invalid base64 character")?;
        }
        n <<= 6 * pad as u32;
        out.extend_from_slice(&n.to_be_bytes()[1..4 - pad]);
    }
    Ok(out)
}

/// Mask metadata of one constrained request in a step; the bitmap rows
/// themselves are in the rank's shared mask region (`mask_buffer`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MaskRow {
    pub rid: RequestId,
    /// First bitmap row (rank-local): row `row + i` is the mask after the
    /// first `i` draft tokens, for `i` in `0..=legal_draft`.
    pub row: u32,
    /// How many leading draft tokens the grammar allows.
    pub legal_draft: u32,
    /// The matcher accepted the tokens committed since the last step. When
    /// false the frontend has ended the request with an error; its rows are
    /// not written and nothing may be committed for it.
    pub accepted: bool,
    /// The grammar allows only stop tokens from here on.
    pub terminated: bool,
}

/// `Finish` on the wire (the C2 type carries no serde derive).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum WireFinish {
    Length,
    Stop(u32),
    Abort,
    Error(String),
}

impl From<Finish> for WireFinish {
    fn from(finish: Finish) -> Self {
        match finish {
            Finish::Length => Self::Length,
            Finish::Stop(id) => Self::Stop(id),
            Finish::Abort => Self::Abort,
            Finish::Error(reason) => Self::Error(reason),
        }
    }
}

impl From<WireFinish> for Finish {
    fn from(finish: WireFinish) -> Self {
        match finish {
            WireFinish::Length => Self::Length,
            WireFinish::Stop(id) => Self::Stop(id),
            WireFinish::Abort => Self::Abort,
            WireFinish::Error(reason) => Self::Error(reason),
        }
    }
}

/// Frontend to worker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ToWorker {
    Submit(WorkerRequest),
    Cancel(RequestId),
    /// Some rank of the group got work; idle ranks must rejoin the group vote.
    Wake,
    /// Stop after in-flight work finished or `drain_ms` elapsed.
    Shutdown { drain_ms: u64 },
    /// The masks of step `step` (answer to `ToFrontend::Drafts`), one row
    /// per constrained request of that step, in the order of the drafts.
    Mask { step: u64, rows: Vec<MaskRow> },
    /// `/flush_cache`: drop the rank's cached prefixes of the device tier, the host tier or
    /// both if the rank is idle; answered with `ToFrontend::Flushed` of the same `id`.
    Flush {
        id: u64,
        #[serde(default = "flush_device_default")]
        device: bool,
        #[serde(default)]
        host: bool,
    },
}

fn flush_device_default() -> bool {
    true
}

/// Cumulative prefix-cache counters of one rank (`ToFrontend::CacheStats`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheTierCounters {
    /// Prompt tokens looked up: each request's whole prompt, once. Absent in frames of builds
    /// that do not send it.
    #[serde(default)]
    pub queried_tokens: u64,
    /// Prompt tokens served from the device tier.
    pub device_hit_tokens: u64,
    /// Prompt tokens hit on the host tier and loaded back.
    pub host_hit_tokens: u64,
    /// Tokens and bytes written through to the host tier.
    pub host_backup_tokens: u64,
    pub host_backup_bytes: u64,
    /// Bytes loaded back from the host tier.
    pub host_load_back_bytes: u64,
    /// Tokens prefetched from the disk tier into the host tier.
    pub disk_prefetched_tokens: u64,
    /// Tokens found on the disk tier that a prefetch could not load.
    pub disk_prefetch_unfulfilled_tokens: u64,
    /// Pages written to the disk tier.
    pub disk_backup_pages: u64,
}

/// What a frame carries for a log probability that is not finite: the lowest finite `f32`, like
/// SGLang. A token a grammar mask forbids has -inf, and JSON has no such number: it would be
/// written as `null`, which the frontend cannot read back as a number.
pub const LOGPROB_FLOOR: f32 = f32::MIN;

/// `value` as a frame carries it.
fn finite_logprob(value: f32) -> f32 {
    if value.is_finite() { value } else { LOGPROB_FLOOR }
}

/// A [`TokenLogprob`] written with finite values only.
struct FiniteLogprob<'a>(&'a TokenLogprob);

impl Serialize for FiniteLogprob<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // Exhaustive, so that a new field of the shared type has to be handled here.
        let TokenLogprob { token, logprob, top } = self.0;
        let top: Vec<(u32, f32)> = top.iter().map(|&(id, value)| (id, finite_logprob(value))).collect();
        let mut entry = serializer.serialize_struct("TokenLogprob", 3)?;
        entry.serialize_field("token", token)?;
        entry.serialize_field("logprob", &finite_logprob(*logprob))?;
        entry.serialize_field("top", &top)?;
        entry.end()
    }
}

fn finite_logprobs<S: Serializer>(entries: &Option<Vec<TokenLogprob>>, serializer: S) -> Result<S::Ok, S::Error> {
    entries.as_ref().map(|list| list.iter().map(FiniteLogprob).collect::<Vec<_>>()).serialize(serializer)
}

fn finite_stop_logprob<S: Serializer>(entry: &Option<TokenLogprob>, serializer: S) -> Result<S::Ok, S::Error> {
    entry.as_ref().map(FiniteLogprob).serialize(serializer)
}

/// Worker to frontend.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ToFrontend {
    /// First frame of a connection: which rank this stream belongs to.
    Hello { rank: u16 },
    /// The worker loaded and joined the group.
    Ready { rank: u16 },
    /// New tokens of one request, in order. The first message of a request
    /// carries the cache hit length (`Event::Tokens.cached_tokens`).
    Tokens {
        rid: RequestId,
        ids: Vec<u32>,
        cached_tokens: Option<u32>,
        /// One entry per id when the request asked for logprobs.
        /// Absent in frames of builds without logprobs.
        #[serde(default, skip_serializing_if = "Option::is_none", serialize_with = "finite_logprobs")]
        logprobs: Option<Vec<TokenLogprob>>,
    },
    /// The rank's constrained requests of step `step` and their draft tokens
    /// (empty without speculation, or at prefill). The worker then waits
    /// for `ToWorker::Mask` of the same step. Sent after the `Tokens` of the
    /// previous step, on the same stream, so the frontend has every committed
    /// token when it computes the masks.
    Drafts { step: u64, rows: Vec<(RequestId, Vec<u32>)> },
    /// The request ended and its resources are released.
    End {
        rid: RequestId,
        finish: WireFinish,
        usage: Usage,
        /// The logprob entry of the stop token that ended a request with logprobs
        /// (the frontend counts that token as output). Absent otherwise, and in
        /// frames of builds that do not send it.
        #[serde(default, skip_serializing_if = "Option::is_none", serialize_with = "finite_stop_logprob")]
        stop_logprob: Option<TokenLogprob>,
    },
    /// Periodic load report.
    Load { rank: u16, load: RankLoad },
    /// Periodic prefix-cache counters (ranks with a prefix cache, with the load report).
    CacheStats { rank: u16, counters: CacheTierCounters },
    /// The worker hit an unrecoverable error and is exiting.
    Failed { rank: u16, reason: String },
    /// Answer to `ToWorker::Flush`: `error` is `None` when the rank flushed, a reason starting
    /// with `busy: ` when it had requests, any other reason when it could not flush.
    Flushed { rank: u16, id: u64, error: Option<String> },
}

/// Write one frame.
pub fn write_frame<W: Write, T: Serialize>(out: &mut W, message: &T) -> io::Result<()> {
    let body = serde_json::to_vec(message).map_err(io::Error::other)?;
    if body.len() > MAX_FRAME_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "IPC frame too large"));
    }
    out.write_all(&(body.len() as u32).to_le_bytes())?;
    out.write_all(&body)?;
    out.flush()
}

/// Read one frame; `Ok(None)` on a clean end of stream between frames.
pub fn read_frame<R: Read, T: for<'de> Deserialize<'de>>(input: &mut R) -> io::Result<Option<T>> {
    let mut header = [0u8; 4];
    let mut filled = 0;
    while filled < header.len() {
        match input.read(&mut header[filled..]) {
            Ok(0) if filled == 0 => return Ok(None),
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => filled += n,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    let len = u32::from_le_bytes(header) as usize;
    if len > MAX_FRAME_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "IPC frame too large"));
    }
    let mut body = vec![0u8; len];
    input.read_exact(&mut body)?;
    serde_json::from_slice(&body).map(Some).map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::net::UnixStream;

    #[test]
    fn frames_round_trip_and_end_cleanly() {
        let (mut a, mut b) = UnixStream::pair().unwrap();
        let request = ToWorker::Submit(WorkerRequest {
            rid: RequestId(9),
            input_ids: vec![0, 5, 129_279],
            max_new_tokens: 17,
            min_new_tokens: 1,
            stop_token_ids: vec![1],
            sampling: Sampling::GREEDY,
            logprobs: Some(3),
            cache_salt: Some("tenant-a".into()),
            grammar: true,
            images: vec![WireImage { start: 1, span: 2, width: 2, height: 1, source: [3, 1], rgb: base64_encode(&[1, 2, 3, 4, 5, 6]) }],
        });
        write_frame(&mut a, &request).unwrap();
        write_frame(&mut a, &ToWorker::Cancel(RequestId(9))).unwrap();
        drop(a);
        assert_eq!(read_frame::<_, ToWorker>(&mut b).unwrap(), Some(request));
        assert_eq!(read_frame::<_, ToWorker>(&mut b).unwrap(), Some(ToWorker::Cancel(RequestId(9))));
        assert_eq!(read_frame::<_, ToWorker>(&mut b).unwrap(), None);
    }

    /// Images travel as padded base64; every length and byte value round-trips, and a
    /// text request's frame has no `images` field (as builds before images wrote it).
    #[test]
    fn image_bytes_round_trip_as_base64() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
        let all: Vec<u8> = (0..=255u8).chain((0..=255u8).rev()).collect();
        for len in 0..all.len() {
            assert_eq!(base64_decode(&base64_encode(&all[..len])).unwrap(), &all[..len], "{len}");
        }
        for bad in ["Zg=", "Z===", "Zg==Zm9v", "Zm9*"] {
            assert!(base64_decode(bad).is_err(), "{bad}");
        }
        let text = serde_json::to_value(WorkerRequest {
            rid: RequestId(1), input_ids: vec![1], max_new_tokens: 1, min_new_tokens: 0, stop_token_ids: vec![],
            sampling: Sampling::GREEDY, logprobs: None, cache_salt: None, grammar: false, images: vec![],
        }).unwrap();
        assert!(text.get("images").is_none(), "{text}");
    }

    /// Every message a worker sends, with `value` wherever it carries a floating-point number.
    fn every_worker_message(value: f32) -> Vec<ToFrontend> {
        let entry = |token| TokenLogprob { token, logprob: value, top: vec![(token, -0.25), (3, value)] };
        let rid = RequestId(4);
        let messages = vec![
            ToFrontend::Hello { rank: 1 },
            ToFrontend::Ready { rank: 1 },
            ToFrontend::Tokens { rid, ids: vec![17, 18], cached_tokens: Some(0), logprobs: Some(vec![entry(17), entry(18)]) },
            ToFrontend::Drafts { step: 2, rows: vec![(rid, vec![5, 6])] },
            ToFrontend::End { rid, finish: Finish::Stop(1).into(), usage: Usage::default(), stop_logprob: Some(entry(1)) },
            ToFrontend::Load { rank: 1, load: RankLoad::default() },
            ToFrontend::CacheStats { rank: 1, counters: CacheTierCounters::default() },
            ToFrontend::Failed { rank: 1, reason: "reason".into() },
            ToFrontend::Flushed { rank: 1, id: 7, error: None },
        ];
        // A new message fails to compile here until it is in the list above.
        for message in &messages {
            match message {
                ToFrontend::Hello { .. } | ToFrontend::Ready { .. } | ToFrontend::Tokens { .. } | ToFrontend::Drafts { .. }
                | ToFrontend::End { .. } | ToFrontend::Load { .. } | ToFrontend::CacheStats { .. } | ToFrontend::Failed { .. }
                | ToFrontend::Flushed { .. } => {}
            }
        }
        messages
    }

    #[test]
    fn values_json_cannot_write_reach_the_frontend_as_the_floor() {
        let (mut a, mut b) = UnixStream::pair().unwrap();
        // The mask sets forbidden tokens to -inf, so a row with few allowed tokens has it in `top`.
        for value in [f32::NEG_INFINITY, f32::INFINITY, f32::NAN, f32::MIN] {
            for (sent, expected) in every_worker_message(value).iter().zip(every_worker_message(LOGPROB_FLOOR)) {
                write_frame(&mut a, sent).unwrap();
                let read = read_frame::<_, ToFrontend>(&mut b).unwrap_or_else(|error| panic!("{sent:?}: {error}"));
                assert_eq!(read, Some(expected), "{sent:?}");
            }
        }
        // Ordinary values are written as the shared type writes them.
        let entry = TokenLogprob { token: 17, logprob: -0.1, top: vec![(17, -0.1), (3, -9998.5)] };
        assert_eq!(serde_json::to_string(&FiniteLogprob(&entry)).unwrap(), serde_json::to_string(&entry).unwrap());
        assert_eq!(finite_logprob(0.0), 0.0);
    }

    #[test]
    fn grammar_and_logprobs_frames_round_trip() {
        let (mut a, mut b) = UnixStream::pair().unwrap();
        let tokens = ToFrontend::Tokens {
            rid: RequestId(4),
            ids: vec![17, 18],
            cached_tokens: None,
            logprobs: Some(vec![
                TokenLogprob { token: 17, logprob: -0.25, top: vec![(17, -0.25), (3, -1.5)] },
                TokenLogprob { token: 18, logprob: 0.0, top: vec![(18, 0.0), (4, -2.0)] },
            ]),
        };
        let drafts = ToFrontend::Drafts { step: 41, rows: vec![(RequestId(4), vec![5, 5, 5, 5, 5]), (RequestId(6), vec![])] };
        let mask = ToWorker::Mask {
            step: 41,
            rows: vec![
                MaskRow { rid: RequestId(4), row: 0, legal_draft: 3, accepted: true, terminated: false },
                MaskRow { rid: RequestId(6), row: 6, legal_draft: 0, accepted: false, terminated: true },
            ],
        };
        let end = ToFrontend::End {
            rid: RequestId(4),
            finish: Finish::Stop(1).into(),
            usage: Usage { prompt_tokens: 5, completion_tokens: 3, ..Usage::default() },
            stop_logprob: Some(TokenLogprob { token: 1, logprob: -0.5, top: vec![(1, -0.5), (18, -1.0)] }),
        };
        write_frame(&mut a, &tokens).unwrap();
        write_frame(&mut a, &drafts).unwrap();
        write_frame(&mut a, &end).unwrap();
        write_frame(&mut b, &mask).unwrap();
        assert_eq!(read_frame::<_, ToFrontend>(&mut b).unwrap(), Some(tokens));
        assert_eq!(read_frame::<_, ToFrontend>(&mut b).unwrap(), Some(drafts));
        assert_eq!(read_frame::<_, ToFrontend>(&mut b).unwrap(), Some(end));
        assert_eq!(read_frame::<_, ToWorker>(&mut a).unwrap(), Some(mask));
    }

    #[test]
    fn frames_without_the_new_fields_still_parse() {
        // A `Tokens` frame and a `Submit` as builds before structured output and logprobs wrote them.
        let old: ToFrontend = serde_json::from_str(r#"{"Tokens":{"rid":3,"ids":[9],"cached_tokens":7}}"#).unwrap();
        assert_eq!(old, ToFrontend::Tokens { rid: RequestId(3), ids: vec![9], cached_tokens: Some(7), logprobs: None });
        // Without logprobs the field is not written at all.
        let text = serde_json::to_string(&old).unwrap();
        assert!(!text.contains("logprobs"), "{text}");
        let submit = serde_json::json!({"Submit": {
            "rid": 1, "input_ids": [5], "max_new_tokens": 2, "min_new_tokens": 0, "stop_token_ids": [1],
            "sampling": serde_json::to_value(Sampling::GREEDY).unwrap(), "logprobs": null, "cache_salt": null,
        }});
        let ToWorker::Submit(request) = serde_json::from_value::<ToWorker>(submit).unwrap() else { panic!("not a submit") };
        assert!(!request.grammar);
        // An `End` as builds before the stop token's logprob entry wrote it; without the
        // entry the field is not written.
        let finish = serde_json::to_value(WireFinish::from(Finish::Stop(1))).unwrap();
        let usage = serde_json::to_value(Usage::default()).unwrap();
        let old: ToFrontend =
            serde_json::from_value(serde_json::json!({"End": {"rid": 3, "finish": finish, "usage": usage}})).unwrap();
        let end = ToFrontend::End { rid: RequestId(3), finish: Finish::Stop(1).into(), usage: Usage::default(), stop_logprob: None };
        assert_eq!(old, end);
        let text = serde_json::to_string(&old).unwrap();
        assert!(!text.contains("stop_logprob"), "{text}");
    }

    #[test]
    fn truncated_frames_are_errors() {
        let (mut a, mut b) = UnixStream::pair().unwrap();
        a.write_all(&10u32.to_le_bytes()).unwrap();
        a.write_all(b"{}").unwrap();
        drop(a);
        assert!(read_frame::<_, ToWorker>(&mut b).is_err());
    }
}
