//! HTTP/1.1 front end of the Rust Pro service (R2 A1).
//!
//! Mirrors scripts/dsv4/pro-http-server.py `Handler` (continuous mode) plus the R2 d5
//! wrapper (scripts/dsv4/r2/r2_d5_serve.py): GET /health and /get_server_info, GET
//! /v1/models, POST /generate with SSE frames whose bytes match
//! `"data: " + json.dumps(final, separators=(",", ":")) + "\n\n"` after the wrapper's
//! `"text":"x"` substitution. One thread per connection, like ThreadingHTTPServer.
use super::batcher::{Event, Shared, Sink};
use super::wire::{input_key, OWNERS};
use serde_json::Value;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::fd::FromRawFd;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const MAX_HEADER: usize = 64 * 1024;
const MAX_BODY: usize = 2_000_000;
const VOCAB: i64 = 129_280;
const MODELS: &[u8] = br#"{"object": "list", "data": [{"id": "dsv4-pro", "object": "model", "owned_by": "inferground"}]}"#;

pub struct Front {
    pub shared: Arc<Shared>,
    pub ready_models: Value,
    pub checkpoint: String,
    pub max_context: u64,
    pub prefill_rows: usize,
    pub idle_timeout: Duration,
    pub token_log: Option<Mutex<BufWriter<File>>>,
    pub keyed: bool,
}

/// `socket` + SO_REUSEADDR + `bind` + `listen(512)` on 127.0.0.1, as ThreadingHTTPServer
/// with `request_queue_size = 512` and `allow_reuse_address = True`.
pub fn listen(port: u16) -> Result<TcpListener, String> {
    // SAFETY: plain BSD socket calls on a fresh descriptor; errors are checked.
    unsafe {
        let fd = libc::socket(libc::AF_INET, libc::SOCK_STREAM | libc::SOCK_CLOEXEC, 0);
        if fd < 0 {
            return Err(format!("socket: {}", std::io::Error::last_os_error()));
        }
        let one: libc::c_int = 1;
        libc::setsockopt(fd, libc::SOL_SOCKET, libc::SO_REUSEADDR, (&one as *const libc::c_int).cast(),
                         std::mem::size_of::<libc::c_int>() as libc::socklen_t);
        let address = libc::sockaddr_in {
            sin_family: libc::AF_INET as libc::sa_family_t,
            sin_port: port.to_be(),
            sin_addr: libc::in_addr { s_addr: u32::from_be_bytes([127, 0, 0, 1]).to_be() },
            sin_zero: [0; 8],
        };
        if libc::bind(fd, (&address as *const libc::sockaddr_in).cast(),
                      std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t) != 0 {
            let error = std::io::Error::last_os_error();
            libc::close(fd);
            return Err(format!("bind 127.0.0.1:{port}: {error}"));
        }
        if libc::listen(fd, 512) != 0 {
            let error = std::io::Error::last_os_error();
            libc::close(fd);
            return Err(format!("listen: {error}"));
        }
        Ok(TcpListener::from_raw_fd(fd))
    }
}

impl Front {
    pub fn serve(self: &Arc<Self>, listener: TcpListener, stop: &AtomicBool) {
        listener.set_nonblocking(true).expect("nonblocking listener");
        while !stop.load(Ordering::SeqCst) {
            match listener.accept() {
                Ok((stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_nodelay(true);
                    let front = Arc::clone(self);
                    let _ = std::thread::Builder::new()
                        .name("pro-serve-http".into())
                        .spawn(move || front.connection(stream));
                }
                Err(_) => std::thread::sleep(Duration::from_millis(2)),
            }
        }
    }

    fn connection(&self, stream: TcpStream) {
        let mut reader = BufReader::new(match stream.try_clone() {
            Ok(clone) => clone,
            Err(_) => return,
        });
        let mut writer = stream;
        let request = match read_request(&mut reader) {
            Ok(request) => request,
            Err(Some((code, message))) => {
                let _ = writer.write_all(&error_response(code, &message));
                return;
            }
            Err(None) => return,
        };
        let response = match (request.method.as_str(), request.path.as_str()) {
            ("GET", "/v1/models") => json_response(MODELS),
            ("GET", "/health" | "/get_server_info") => match self.shared.failure.lock().unwrap().clone() {
                Some(failure) => error_response(503, &failure),
                None => {
                    let body = format!("{{\"status\": \"ready\", \"model_path\": {}, \"runtime\": {}}}",
                                       py_string(&self.checkpoint), self.ready_models);
                    json_response(body.as_bytes())
                }
            },
            ("GET", _) => error_response(404, "Not Found"),
            ("POST", "/generate") => {
                self.generate(&request.body, &mut writer);
                return;
            }
            ("POST", _) => error_response(404, "Not Found"),
            (method, _) => error_response(501, &format!("Unsupported method ('{method}')")),
        };
        let _ = writer.write_all(&response);
    }

    fn generate(&self, body: &[u8], writer: &mut TcpStream) {
        let admitted = match self.admit(body) {
            Ok(admitted) => admitted,
            Err(message) => {
                let _ = writer.write_all(&error_response(400, &message));
                return;
            }
        };
        let Admitted { receiver, cancelled, rid, prompt_tokens, key, stream } = admitted;
        let header: &[u8] = if stream {
            b"HTTP/1.1 200 OK\r\nServer: ig-pro-serve\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
        } else {
            b"HTTP/1.1 200 OK\r\nServer: ig-pro-serve\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n"
        };
        let mut ids_text = String::with_capacity(8 * 1024);
        let mut generated: Vec<i64> = Vec::new();
        let mut last: Option<(bool, Option<String>, usize)> = None;
        let outcome: Result<(), String> = (|| {
            writer.write_all(header).map_err(|_| String::new())?;
            loop {
                let event = match receiver.recv_timeout(self.idle_timeout) {
                    Ok(event) => event,
                    Err(RecvTimeoutError::Timeout) => return Err("Empty()".into()),
                    Err(RecvTimeoutError::Disconnected) => break,
                };
                match event {
                    Event::End => break,
                    // Form B: the native HTTP frames carry no cached-token count.
                    Event::Cached { .. } => {}
                    Event::Error(message) | Event::Refused(message) => return Err(format!("RuntimeError({})", py_repr_str(&message))),
                    Event::Token { rank, token, done, finish, .. } => {
                        if !generated.is_empty() {
                            ids_text.push(',');
                        }
                        ids_text.push_str(&token.to_string());
                        generated.push(token);
                        last = Some((done, finish, rank));
                        if stream {
                            let frame = frame(&ids_text, prompt_tokens, generated.len(), last.as_ref().unwrap(), &rid, true);
                            writer.write_all(frame.as_bytes()).and_then(|()| writer.flush()).map_err(|_| String::new())?;
                        }
                    }
                }
            }
            if stream {
                writer.write_all(b"data: [DONE]\n\n").map_err(|_| String::new())?;
                if let (Some(log), Some(key), false) = (&self.token_log, &key, generated.is_empty()) {
                    let row = serde_json::json!({"key": key, "n_in": prompt_tokens, "out": generated});
                    let _ = writeln!(log.lock().unwrap(), "{row}");
                }
            } else if let Some(state) = &last {
                let body = frame(&ids_text, prompt_tokens, generated.len(), state, &rid, false);
                writer.write_all(body.as_bytes()).map_err(|_| String::new())?;
            }
            Ok(())
        })();
        if let Err(message) = outcome {
            if !message.is_empty() {
                let _ = writer.write_all(format!("data: {{\"error\": {}}}\n\n", py_string(&message)).as_bytes());
            }
        }
        cancelled.store(true, Ordering::SeqCst);
    }

    fn admit(&self, body: &[u8]) -> Result<Admitted, String> {
        if body.is_empty() || body.len() >= MAX_BODY {
            return Err("invalid request size".into());
        }
        let mut packet: Value = serde_json::from_slice(body).map_err(|e| e.to_string())?;
        if !packet["rid"].as_str().is_some_and(|rid| !rid.is_empty()) {
            packet["rid"] = Value::String(random_hex());
        }
        let ids = packet.get("input_ids").ok_or("'input_ids'")?;
        let sampling = packet.get("sampling_params").ok_or("'sampling_params'")?;
        let temperature = sampling.get("temperature");
        if !temperature.is_none_or(|value| value.as_f64() == Some(0.0) || *value == Value::Bool(false)) {
            return Err("native Pro entry supports greedy sampling".into());
        }
        let ids: Vec<i64> = match ids.as_array() {
            Some(items) if !items.is_empty() => items.iter()
                .map(|item| item.as_i64().filter(|token| (0..VOCAB).contains(token)))
                .collect::<Option<Vec<_>>>().ok_or("input_ids must be a nonempty token list")?,
            _ => return Err("input_ids must be a nonempty token list".into()),
        };
        let maximum = sampling.get("max_new_tokens").ok_or("'max_new_tokens'")?;
        let maximum = maximum.as_u64().filter(|&m| m > 0 && ids.len() as u64 + m <= self.max_context)
            .ok_or("request exceeds qualified context")?;
        let ignore_eos = match sampling.get("ignore_eos") {
            None => false,
            Some(Value::Bool(flag)) => *flag,
            Some(_) => return Err("ignore_eos must be Boolean".into()),
        };
        if packet.get("return_logprob").is_some_and(truthy) || packet.get("benchmark_cohort").is_some_and(|v| !v.is_null()) {
            return Err("Continuous Pro supports token-ID output and per-request DP routing".into());
        }
        let routed = match packet.get("routed_dp_rank") {
            None | Some(Value::Null) => None,
            Some(value) => Some(value.as_u64().filter(|&o| (o as usize) < OWNERS && value.is_u64())
                .ok_or("Invalid routed_dp_rank")? as usize),
        };
        let rid = packet["rid"].as_str().unwrap_or_default().to_string();
        let stream = packet.get("stream").is_some_and(truthy);
        let prompt_tokens = ids.len();
        let key = self.keyed.then(|| input_key(&ids));
        let (sender, receiver) = channel();
        let cancelled = self.shared.submit(
            routed, Arc::new(ids), maximum, if ignore_eos { None } else { Some(1) }, rid.clone(),
            key.clone().unwrap_or_default(), Sink::Channel(sender), self.prefill_rows)?;
        Ok(Admitted { receiver, cancelled, rid, prompt_tokens, key, stream })
    }
}

struct Admitted {
    receiver: std::sync::mpsc::Receiver<Event>,
    cancelled: Arc<AtomicBool>,
    rid: String,
    prompt_tokens: usize,
    key: Option<String>,
    stream: bool,
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|x| x != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// The `final` object of pro-http-server.py in its key order; `compact` selects the SSE
/// separators (",", ":") or json.dumps defaults (", ", ": ") for the non-stream body.
fn frame(ids_text: &str, prompt_tokens: usize, completion: usize, state: &(bool, Option<String>, usize),
         rid: &str, compact: bool) -> String {
    let (done, finish, rank) = state;
    let (comma, colon) = if compact { (",", ":") } else { (", ", ": ") };
    let ids = if compact { ids_text.to_string() } else { ids_text.replace(',', ", ") };
    let finish_reason = match (done, finish) {
        (true, Some(reason)) if reason == "length" =>
            format!("{{\"type\"{colon}\"length\"{comma}\"length\"{colon}{completion}}}"),
        (true, Some(reason)) => format!("{{\"type\"{colon}{}}}", py_string(reason)),
        (true, None) => format!("{{\"type\"{colon}null}}"),
        (false, _) => "null".to_string(),
    };
    let text = if compact { "\"x\"" } else { "\"\"" };
    let body = format!(
        "{{\"text\"{colon}{text}{comma}\"output_ids\"{colon}[{ids}]{comma}\"meta_info\"{colon}{{\"prompt_tokens\"{colon}{prompt_tokens}{comma}\"completion_tokens\"{colon}{completion}{comma}\"finish_reason\"{colon}{finish_reason}{comma}\"native_dp_rank\"{colon}{rank}{comma}\"output_token_logprobs\"{colon}[]{comma}\"output_top_logprobs\"{colon}[]{comma}\"id\"{colon}{}}}}}",
        py_string(rid));
    if compact { format!("data: {body}\n\n") } else { body }
}

/// Python `json.dumps(str)` (ensure_ascii=True).
pub fn py_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Python `repr(str)` for the error frame, single-quoted unless the text has a quote.
fn py_repr_str(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
    let mut out = String::new();
    out.push(quote);
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

fn random_hex() -> String {
    let mut bytes = [0u8; 16];
    ring::rand::SecureRandom::fill(&ring::rand::SystemRandom::new(), &mut bytes).expect("system random");
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn json_response(body: &[u8]) -> Vec<u8> {
    let mut out = format!(
        "HTTP/1.1 200 OK\r\nServer: ig-pro-serve\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()).into_bytes();
    out.extend_from_slice(body);
    out
}

/// Like Python's `send_error`: the message in the status line and a short HTML body.
fn error_response(code: u16, message: &str) -> Vec<u8> {
    let reason: String = message.chars().filter(|c| !c.is_control()).collect();
    let body = format!(
        "<!DOCTYPE HTML>\n<html lang=\"en\">\n    <head>\n        <meta charset=\"utf-8\">\n        <title>Error response</title>\n    </head>\n    <body>\n        <h1>Error response</h1>\n        <p>Error code: {code}</p>\n        <p>Message: {reason}.</p>\n    </body>\n</html>\n");
    format!(
        "HTTP/1.1 {code} {reason}\r\nServer: ig-pro-serve\r\nConnection: close\r\nContent-Type: text/html;charset=utf-8\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()).into_bytes()
}

struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

/// Request line, headers, then `Content-Length` bytes. `Err(None)`: the client left.
fn read_request(reader: &mut impl BufRead) -> Result<HttpRequest, Option<(u16, String)>> {
    let mut head = Vec::new();
    loop {
        let mut line = Vec::new();
        let read = Read::take(&mut *reader, MAX_HEADER as u64).read_until(b'\n', &mut line).map_err(|_| None)?;
        if read == 0 {
            return Err(None);
        }
        head.extend_from_slice(&line);
        if head.len() > MAX_HEADER {
            return Err(Some((431, "Request header fields too large".into())));
        }
        if line == b"\r\n" || line == b"\n" {
            break;
        }
    }
    let text = String::from_utf8_lossy(&head);
    let mut lines = text.lines();
    let mut first = lines.next().unwrap_or("").split_whitespace();
    let (method, path) = match (first.next(), first.next()) {
        (Some(method), Some(path)) => (method.to_owned(), path.to_owned()),
        _ => return Err(Some((400, "Bad request syntax".into()))),
    };
    let mut length: Option<usize> = None;
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                length = value.trim().parse().ok();
            }
        }
    }
    let mut body = Vec::new();
    if method == "POST" {
        let length = length.ok_or(Some((400, "invalid literal for int() with base 10: 'None'".into())))?;
        if length >= MAX_BODY {
            return Err(Some((400, "invalid request size".into())));
        }
        body.resize(length, 0);
        reader.read_exact(&mut body).map_err(|_| None)?;
    }
    Ok(HttpRequest { method, path, body })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_frame_matches_python_bytes() {
        // python3 -c 'import json;print(json.dumps({"text":"x","output_ids":[5,7],"meta_info":{"prompt_tokens":3,
        //   "completion_tokens":2,"finish_reason":{"type":"length","length":2},"native_dp_rank":4,
        //   "output_token_logprobs":[],"output_top_logprobs":[],"id":"ab"}},separators=(",",":")))'
        let state = (true, Some("length".to_string()), 4usize);
        assert_eq!(
            frame("5,7", 3, 2, &state, "ab", true),
            "data: {\"text\":\"x\",\"output_ids\":[5,7],\"meta_info\":{\"prompt_tokens\":3,\"completion_tokens\":2,\"finish_reason\":{\"type\":\"length\",\"length\":2},\"native_dp_rank\":4,\"output_token_logprobs\":[],\"output_top_logprobs\":[],\"id\":\"ab\"}}\n\n"
        );
        let running = (false, None, 0usize);
        assert_eq!(
            frame("9", 8192, 1, &running, "r", true),
            "data: {\"text\":\"x\",\"output_ids\":[9],\"meta_info\":{\"prompt_tokens\":8192,\"completion_tokens\":1,\"finish_reason\":null,\"native_dp_rank\":0,\"output_token_logprobs\":[],\"output_top_logprobs\":[],\"id\":\"r\"}}\n\n"
        );
        let stop = (true, Some("stop".to_string()), 1usize);
        assert!(frame("1", 2, 1, &stop, "q", true).contains("\"finish_reason\":{\"type\":\"stop\"},"));
        // Negative: a different separator must not match.
        assert_ne!(frame("5,7", 3, 2, &state, "ab", false), frame("5,7", 3, 2, &state, "ab", true));
    }

    #[test]
    fn python_string_escapes() {
        assert_eq!(py_string("a\"b\\c\n\u{e9}"), "\"a\\\"b\\\\c\\n\\u00e9\"");
        assert_eq!(py_string("\u{1f600}"), "\"\\ud83d\\ude00\"");
        assert_eq!(py_repr_str("it's"), "\"it's\"");
        assert_eq!(py_repr_str("plain"), "'plain'");
    }

    #[test]
    fn request_parse_bounds() {
        let raw = b"POST /generate HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}";
        let request = read_request(&mut &raw[..]).unwrap_or_else(|_| panic!("parse"));
        assert_eq!((request.method.as_str(), request.path.as_str(), request.body.as_slice()), ("POST", "/generate", &b"{}"[..]));
        let huge = format!("POST /generate HTTP/1.1\r\nContent-Length: {MAX_BODY}\r\n\r\n");
        assert!(matches!(read_request(&mut huge.as_bytes()), Err(Some((400, _)))));
    }
}
