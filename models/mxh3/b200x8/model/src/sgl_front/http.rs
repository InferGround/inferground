//! `urllib.request.urlopen(uri, timeout=120)` as SGLang's material localization uses it
//! (`material_io._stream_http_material`), for http and https, without a Python interpreter.
//!
//! Reproduced: `Request` URL handling (`unwrap`, fragment, `_splittype`, `_splithost`, host unquote),
//! `http.client` host / port parsing, the request-line checks (`_validate_path` -> InvalidURL; non-ASCII
//! -> UnicodeEncodeError, a ValueError, i.e. HTTP 400 in SGLang, with Python's text), the headers urllib
//! sends, status / header / body framing (Content-Length, chunked, read to close), `HTTPRedirectHandler`
//! (301 / 302 / 303 / 307 / 308, at most 10 redirects and 4 visits per URL), `HTTPErrorProcessor`
//! (anything outside 2xx fails). https uses the system OpenSSL 3 (`libssl.so.3`, the library SGLang's
//! Python links) through dlopen with Python's `ssl.create_default_context()` policy: default verify paths
//! (`SSL_CERT_FILE` / `SSL_CERT_DIR` honoured), peer verification, host name / IP check, TLS 1.2 minimum,
//! SNI for host names; a ragged EOF reads as end of stream (`suppress_ragged_eofs`).
//! Not reproduced: proxies from the environment (`http_proxy`, ...), ftp redirects, IDNA host names (a
//! non-ASCII host is refused as a connection failure), and the exact exception texts of failures that
//! SGLang turns into HTTP 500 anyway.
//! English-only code.

use std::ffi::{c_char, c_int, c_long, c_void, CString};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::os::fd::AsRawFd;
use std::sync::OnceLock;
use std::time::Duration;

/// How a fetch failed, by the HTTP status SGLang's video API gives it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FetchError {
    /// A ValueError / TypeError in SGLang: HTTP 400 with this text.
    Value(String),
    /// Any other exception (URLError, HTTPError, socket and TLS errors, InvalidURL): HTTP 500.
    Server(String),
}

fn server(m: impl Into<String>) -> FetchError {
    FetchError::Server(m.into())
}

/// Python `repr` of one character as a UnicodeEncodeError text shows it.
fn py_char_escape(c: char) -> String {
    let u = c as u32;
    if u < 0x100 {
        format!("\\x{u:02x}")
    } else if u < 0x10000 {
        format!("\\u{u:04x}")
    } else {
        format!("\\U{u:08x}")
    }
}

/// `str.encode("ascii")` failure text, or None when `s` is ASCII.
pub fn ascii_encode_error(s: &str) -> Option<String> {
    let chars: Vec<char> = s.chars().collect();
    let start = chars.iter().position(|c| !c.is_ascii())?;
    let mut end = start;
    while end < chars.len() && !chars[end].is_ascii() {
        end += 1;
    }
    Some(if end - start == 1 {
        format!("'ascii' codec can't encode character '{}' in position {start}: ordinal not in range(128)",
                py_char_escape(chars[start]))
    } else {
        format!("'ascii' codec can't encode characters in position {start}-{}: ordinal not in range(128)", end - 1)
    })
}

/// `urllib.parse.unquote` (UTF-8, errors="replace").
pub fn unquote(s: &str) -> String {
    if !s.contains('%') {
        return s.to_string();
    }
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() && b[i + 1].is_ascii_hexdigit() && b[i + 2].is_ascii_hexdigit() {
            let h = std::str::from_utf8(&b[i + 1..i + 3]).unwrap();
            out.push(u8::from_str_radix(h, 16).unwrap());
            i += 3;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// `urllib.request.unwrap`.
fn unwrap(url: &str) -> String {
    let mut u = url.trim().to_string();
    if u.starts_with('<') && u.ends_with('>') && u.len() >= 2 {
        u = u[1..u.len() - 1].trim().to_string();
    }
    if let Some(r) = u.strip_prefix("URL:") {
        u = r.trim().to_string();
    }
    u
}

struct Target {
    https: bool,
    host: String,
    port: u16,
    host_header: String,
    selector: String,
}

/// `Request(url)` + `HTTPConnection(host)`: scheme, host, port, selector.
fn parse_target(full_url: &str) -> Result<Target, FetchError> {
    let url = full_url.split('#').next().unwrap_or("");
    // _splittype: ([^/:]+):(.*)
    let colon = url.find(':').ok_or_else(|| server(format!("unknown url type: {url:?}")))?;
    let scheme = &url[..colon];
    if scheme.is_empty() || scheme.contains('/') {
        return Err(server(format!("unknown url type: {url:?}")));
    }
    let https = match scheme.to_ascii_lowercase().as_str() {
        "http" => false,
        "https" => true,
        s => return Err(server(format!("<urlopen error unknown url type: {s}>"))),
    };
    let rest = &url[colon + 1..];
    // _splithost: //([^/#?]*)(.*)
    let (host, selector) = match rest.strip_prefix("//") {
        Some(r) => {
            let end = r.find(['/', '?', '#']).unwrap_or(r.len());
            (unquote(&r[..end]), r[end..].to_string())
        }
        None => (String::new(), rest.to_string()),
    };
    if host.is_empty() {
        return Err(server("<urlopen error no host given>"));
    }
    // http.client _get_hostport
    let default = if https { 443 } else { 80 };
    let (mut h, port) = match (host.rfind(':'), host.rfind(']')) {
        (Some(i), j) if j.is_none_or(|j| i > j) => {
            let p = &host[i + 1..];
            if p.is_empty() {
                (host[..i].to_string(), default as i64)
            } else {
                match py_int(p) {
                    Some(v) => (host[..i].to_string(), v),
                    None => return Err(server(format!("nonnumeric port: '{p}'"))),
                }
            }
        }
        _ => (host.clone(), default as i64),
    };
    if !(0..=65535).contains(&port) {
        return Err(server("getsockaddrarg: port must be 0-65535."));
    }
    if h.starts_with('[') && h.ends_with(']') && h.len() >= 2 {
        h = h[1..h.len() - 1].to_string();
    }
    let selector = if selector.is_empty() { "/".to_string() } else { selector };
    if selector.chars().any(|c| (c as u32) <= 0x20 || c == '\x7f') {
        return Err(server(format!("URL can't contain control characters. {selector:?}")));
    }
    if let Some(e) = ascii_encode_error(&format!("GET {selector} HTTP/1.1")) {
        return Err(FetchError::Value(e));
    }
    if !h.is_ascii() || h.chars().any(|c| c.is_ascii_control()) {
        return Err(server("<urlopen error host name not served (non-ASCII or control characters)>"));
    }
    let bracket = if h.contains(':') { format!("[{h}]") } else { h.clone() };
    let host_header = if port == default as i64 { bracket } else { format!("{bracket}:{port}") };
    Ok(Target { https, host: h, port: port as u16, host_header, selector })
}

/// Python `int(s)` for a port: optional whitespace and sign, ASCII digits with single underscores.
fn py_int(s: &str) -> Option<i64> {
    let t = s.trim();
    let (neg, d) = match t.as_bytes().first() {
        Some(b'+') => (false, &t[1..]),
        Some(b'-') => (true, &t[1..]),
        _ => (false, t),
    };
    if d.is_empty() || d.starts_with('_') || d.ends_with('_') || d.contains("__") {
        return None;
    }
    let digits: String = d.chars().filter(|&c| c != '_').collect();
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let v: i64 = digits.parse().unwrap_or(i64::MAX);
    Some(if neg { -v } else { v })
}

enum Conn {
    Plain(TcpStream),
    Tls(Box<Tls>),
}

impl Read for Conn {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Conn::Plain(s) => s.read(buf),
            Conn::Tls(t) => t.read(buf),
        }
    }
}

impl Write for Conn {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Conn::Plain(s) => s.write(buf),
            Conn::Tls(t) => t.write(buf),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn connect(t: &Target, timeout: Duration) -> Result<Conn, FetchError> {
    let addrs: Vec<_> = (t.host.as_str(), t.port)
        .to_socket_addrs()
        .map_err(|e| server(format!("<urlopen error {e}>")))?
        .collect();
    let mut last = None;
    for a in addrs {
        match TcpStream::connect_timeout(&a, timeout) {
            Ok(s) => {
                let _ = s.set_read_timeout(Some(timeout));
                let _ = s.set_write_timeout(Some(timeout));
                return if t.https { Ok(Conn::Tls(Box::new(Tls::connect(s, &t.host)?))) } else { Ok(Conn::Plain(s)) };
            }
            Err(e) => last = Some(e),
        }
    }
    Err(server(format!("<urlopen error {}>", last.map(|e| e.to_string()).unwrap_or_else(|| "no address".into()))))
}

struct Response {
    code: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

fn header<'a>(h: &'a [(String, String)], name: &str) -> Option<&'a str> {
    h.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
}

struct Reader<R: Read> {
    r: R,
    buf: Vec<u8>,
    pos: usize,
    eof: bool,
}

impl<R: Read> Reader<R> {
    fn fill(&mut self) -> Result<bool, FetchError> {
        if self.eof {
            return Ok(false);
        }
        let mut b = [0u8; 65536];
        let n = self.r.read(&mut b).map_err(|e| server(format!("read: {e}")))?;
        if n == 0 {
            self.eof = true;
            return Ok(false);
        }
        self.buf.drain(..self.pos);
        self.pos = 0;
        self.buf.extend_from_slice(&b[..n]);
        Ok(true)
    }

    /// One line including its "\n" (http.client readline, 65536 + 1 bytes at most).
    fn line(&mut self) -> Result<Vec<u8>, FetchError> {
        loop {
            if let Some(i) = self.buf[self.pos..].iter().position(|&c| c == b'\n') {
                let l = self.buf[self.pos..self.pos + i + 1].to_vec();
                self.pos += i + 1;
                if l.len() > 65537 {
                    return Err(server("got more than 65536 bytes when reading line"));
                }
                return Ok(l);
            }
            if self.buf.len() - self.pos > 65537 {
                return Err(server("got more than 65536 bytes when reading line"));
            }
            if !self.fill()? {
                let l = self.buf[self.pos..].to_vec();
                self.pos = self.buf.len();
                return Ok(l);
            }
        }
    }

    fn exact(&mut self, n: usize) -> Result<Vec<u8>, FetchError> {
        while self.buf.len() - self.pos < n {
            if !self.fill()? {
                return Err(server(format!("IncompleteRead({} bytes read, {} more expected)",
                                          self.buf.len() - self.pos, n - (self.buf.len() - self.pos))));
            }
        }
        let v = self.buf[self.pos..self.pos + n].to_vec();
        self.pos += n;
        Ok(v)
    }

    fn rest(&mut self) -> Result<Vec<u8>, FetchError> {
        while self.fill()? {}
        let v = self.buf[self.pos..].to_vec();
        self.pos = self.buf.len();
        Ok(v)
    }
}

fn read_response(conn: Conn) -> Result<Response, FetchError> {
    let mut r = Reader { r: conn, buf: Vec::new(), pos: 0, eof: false };
    let (code, headers) = loop {
        let line = r.line()?;
        if line.is_empty() {
            return Err(server("Remote end closed connection without response"));
        }
        let text = String::from_utf8_lossy(&line).trim_end_matches(['\r', '\n']).to_string();
        let mut parts = text.splitn(3, ' ');
        let version = parts.next().unwrap_or("");
        let status = parts.next().unwrap_or("");
        if !version.starts_with("HTTP/") || status.len() != 3 || !status.bytes().all(|b| b.is_ascii_digit()) {
            return Err(server(format!("BadStatusLine({text:?})")));
        }
        let code: u16 = status.parse().unwrap();
        if !(100..=999).contains(&code) {
            return Err(server(format!("BadStatusLine({text:?})")));
        }
        let mut headers = Vec::new();
        loop {
            let l = r.line()?;
            if l == b"\r\n" || l == b"\n" || l.is_empty() {
                break;
            }
            if headers.len() >= 100 {
                return Err(server("got more than 100 headers"));
            }
            let s = String::from_utf8_lossy(&l).trim_end_matches(['\r', '\n']).to_string();
            if let Some((k, v)) = s.split_once(':') {
                headers.push((k.trim().to_string(), v.trim().to_string()));
            }
        }
        if code != 100 {
            break (code, headers);
        }
    };
    let body = if code == 204 || code == 304 || (100..200).contains(&code) {
        Vec::new()
    } else if header(&headers, "transfer-encoding").is_some_and(|v| v.eq_ignore_ascii_case("chunked")) {
        let mut out = Vec::new();
        loop {
            let l = r.line()?;
            let s = String::from_utf8_lossy(&l);
            let s = s.split(';').next().unwrap_or("").trim();
            let n = usize::from_str_radix(s, 16).map_err(|_| server("IncompleteRead (chunk size)"))?;
            if n == 0 {
                // trailers until the blank line (or EOF)
                loop {
                    let t = r.line()?;
                    if t.is_empty() || t == b"\r\n" || t == b"\n" {
                        break;
                    }
                }
                break;
            }
            out.extend(r.exact(n)?);
            r.exact(2)?;
        }
        out
    } else {
        match header(&headers, "content-length").and_then(|v| v.trim().parse::<i64>().ok()).filter(|&n| n >= 0) {
            Some(n) => r.exact(n as usize)?,
            None => r.rest()?,
        }
    };
    Ok(Response { code, headers, body })
}

/// `urljoin(base, url)` for redirect targets (RFC 3986 reference resolution, as urllib.parse does it for the
/// usual forms).
fn urljoin(base: &str, url: &str) -> String {
    let has_scheme = url.find(':').is_some_and(|i| {
        i > 0 && url.as_bytes()[0].is_ascii_alphabetic()
            && url[..i].bytes().all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'-' || b == b'.')
    });
    if has_scheme {
        return url.to_string();
    }
    let colon = base.find(':').unwrap_or(0);
    let scheme = &base[..colon];
    let after = &base[colon + 1..];
    if url.starts_with("//") {
        return format!("{scheme}:{url}");
    }
    let (netloc, path) = match after.strip_prefix("//") {
        Some(r) => {
            let e = r.find(['/', '?', '#']).unwrap_or(r.len());
            (&r[..e], &r[e..])
        }
        None => ("", after),
    };
    let path = path.split(['?', '#']).next().unwrap_or("");
    let joined = if url.is_empty() {
        return base.to_string();
    } else if url.starts_with('/') {
        url.to_string()
    } else if url.starts_with('?') {
        format!("{path}{url}")
    } else {
        let dir = match path.rfind('/') {
            Some(i) => &path[..=i],
            None => "/",
        };
        format!("{dir}{url}")
    };
    // remove dot segments in the path part
    let (p, q) = match joined.find(['?', '#']) {
        Some(i) => (joined[..i].to_string(), joined[i..].to_string()),
        None => (joined.clone(), String::new()),
    };
    let mut segs: Vec<&str> = Vec::new();
    let parts: Vec<&str> = p.split('/').collect();
    for (k, s) in parts.iter().enumerate() {
        match *s {
            "." => {
                if k == parts.len() - 1 {
                    segs.push("");
                }
            }
            ".." => {
                if segs.len() > 1 {
                    segs.pop();
                }
                if k == parts.len() - 1 {
                    segs.push("");
                }
            }
            s => segs.push(s),
        }
    }
    format!("{scheme}://{netloc}{}{q}", segs.join("/"))
}

/// `quote(newurl, encoding="iso-8859-1", safe=string.punctuation)`.
fn quote_redirect(url: &str) -> Result<String, FetchError> {
    let mut out = String::new();
    for c in url.chars() {
        let u = c as u32;
        if c.is_ascii_alphanumeric() || (c.is_ascii_punctuation()) || c == '_' || c == '.' || c == '-' || c == '~' {
            out.push(c);
        } else if u < 0x100 {
            out.push_str(&format!("%{u:02X}"));
        } else {
            return Err(server("redirect target not encodable in iso-8859-1"));
        }
    }
    Ok(out)
}

/// `urlopen(uri, timeout)` -> the response body of the final 2xx response.
pub fn urlopen(uri: &str, timeout: Duration) -> Result<Vec<u8>, FetchError> {
    urlopen_typed(uri, timeout).map(|(b, _)| b)
}

/// `email.message.Message.get_content_type()` of a Content-Type header value: the main type lowercased, or
/// "text/plain" when the header is missing or not `type/subtype`.
pub fn content_type(value: Option<&str>) -> String {
    let v = value.map(|v| v.split(';').next().unwrap_or("").trim().to_lowercase()).unwrap_or_default();
    if v.matches('/').count() == 1 { v } else { "text/plain".into() }
}

/// [`urlopen`] plus the final response's `headers.get_content_type()` (SGLang's `_http_media_type`).
pub fn urlopen_typed(uri: &str, timeout: Duration) -> Result<(Vec<u8>, String), FetchError> {
    let mut url = unwrap(uri);
    let mut visited: Vec<(String, u32)> = Vec::new();
    loop {
        let t = parse_target(&url)?;
        let mut conn = connect(&t, timeout)?;
        let req = format!("GET {} HTTP/1.1\r\nAccept-Encoding: identity\r\nHost: {}\r\nUser-Agent: Python-urllib/3.12\r\n\
                           Connection: close\r\n\r\n", t.selector, t.host_header);
        conn.write_all(req.as_bytes()).map_err(|e| server(format!("<urlopen error {e}>")))?;
        let resp = read_response(conn)?;
        if (200..300).contains(&resp.code) {
            let ct = content_type(header(&resp.headers, "content-type"));
            return Ok((resp.body, ct));
        }
        if [301, 302, 303, 307, 308].contains(&resp.code) {
            let loc = header(&resp.headers, "location").or_else(|| header(&resp.headers, "uri"));
            if let Some(loc) = loc {
                let lower = loc.to_ascii_lowercase();
                let scheme_ok = match loc.find(':') {
                    Some(i) if loc[..i].bytes().all(|b| b.is_ascii_alphanumeric() || b"+-.".contains(&b))
                        && loc.as_bytes()[0].is_ascii_alphabetic() =>
                    {
                        ["http:", "https:", "ftp:"].iter().any(|s| lower.starts_with(s))
                    }
                    _ => true,
                };
                if !scheme_ok {
                    return Err(server(format!("HTTP Error {}: redirection to url '{loc}' is not allowed", resp.code)));
                }
                let mut target = loc.replace(' ', "%20");
                // a netloc without a path gets "/"
                if let Some(r) = target.split_once("://").map(|(_, r)| r.to_string()) {
                    if !r.contains(['/', '?', '#']) {
                        target.push('/');
                    }
                }
                let target = urljoin(&url, &quote_redirect(&target)?);
                let seen = visited.iter().find(|(u, _)| *u == target).map(|(_, n)| *n).unwrap_or(0);
                if seen >= 4 || visited.len() >= 10 {
                    return Err(server(format!("HTTP Error {}: The HTTP server returned a redirect error that would lead \
                                               to an infinite loop.", resp.code)));
                }
                match visited.iter_mut().find(|(u, _)| *u == target) {
                    Some(e) => e.1 += 1,
                    None => visited.push((target.clone(), 1)),
                }
                if !target.to_ascii_lowercase().starts_with("http:") && !target.to_ascii_lowercase().starts_with("https:") {
                    return Err(server("<urlopen error ftp redirects are not served>"));
                }
                url = target;
                continue;
            }
        }
        return Err(server(format!("HTTP Error {}", resp.code)));
    }
}

// ---------------------------------------------------------------------------------------------
// OpenSSL 3 through dlopen.

extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

const RTLD_NOW: c_int = 2;
const RTLD_GLOBAL: c_int = 0x100;
const SSL_VERIFY_PEER: c_int = 1;
const SSL_CTRL_SET_TLSEXT_HOSTNAME: c_int = 55;
const SSL_CTRL_SET_MIN_PROTO_VERSION: c_int = 123;
const TLS1_2_VERSION: c_long = 0x0303;
const SSL_OP_IGNORE_UNEXPECTED_EOF: u64 = 1 << 7;
const SSL_ERROR_ZERO_RETURN: c_int = 6;
const SSL_ERROR_SYSCALL: c_int = 5;

#[allow(non_snake_case)]
struct SslFns {
    TLS_client_method: unsafe extern "C" fn() -> *const c_void,
    SSL_CTX_new: unsafe extern "C" fn(*const c_void) -> *mut c_void,
    SSL_CTX_free: unsafe extern "C" fn(*mut c_void),
    SSL_CTX_set_default_verify_paths: unsafe extern "C" fn(*mut c_void) -> c_int,
    SSL_CTX_set_verify: unsafe extern "C" fn(*mut c_void, c_int, *const c_void),
    SSL_CTX_set_options: unsafe extern "C" fn(*mut c_void, u64) -> u64,
    SSL_CTX_ctrl: unsafe extern "C" fn(*mut c_void, c_int, c_long, *mut c_void) -> c_long,
    SSL_new: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
    SSL_free: unsafe extern "C" fn(*mut c_void),
    SSL_set_fd: unsafe extern "C" fn(*mut c_void, c_int) -> c_int,
    SSL_ctrl: unsafe extern "C" fn(*mut c_void, c_int, c_long, *mut c_void) -> c_long,
    SSL_set1_host: unsafe extern "C" fn(*mut c_void, *const c_char) -> c_int,
    SSL_get0_param: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
    SSL_connect: unsafe extern "C" fn(*mut c_void) -> c_int,
    SSL_read: unsafe extern "C" fn(*mut c_void, *mut c_void, c_int) -> c_int,
    SSL_write: unsafe extern "C" fn(*mut c_void, *const c_void, c_int) -> c_int,
    SSL_get_error: unsafe extern "C" fn(*const c_void, c_int) -> c_int,
    SSL_shutdown: unsafe extern "C" fn(*mut c_void) -> c_int,
    X509_VERIFY_PARAM_set1_ip_asc: unsafe extern "C" fn(*mut c_void, *const c_char) -> c_int,
    ERR_clear_error: unsafe extern "C" fn(),
}

fn ssl_fns() -> Result<&'static SslFns, FetchError> {
    static FNS: OnceLock<Result<SslFns, String>> = OnceLock::new();
    FNS.get_or_init(|| unsafe {
        let open = |n: &str| {
            let c = CString::new(n).unwrap();
            let h = dlopen(c.as_ptr(), RTLD_NOW | RTLD_GLOBAL);
            if h.is_null() { Err(format!("dlopen {n} failed")) } else { Ok(h) }
        };
        let ssl = open("libssl.so.3")?;
        let crypto = open("libcrypto.so.3")?;
        macro_rules! sym {
            ($h:expr, $n:literal) => {{
                let c = CString::new($n).unwrap();
                let p = dlsym($h, c.as_ptr());
                if p.is_null() {
                    return Err(format!("dlsym {} failed", $n));
                }
                std::mem::transmute::<*mut c_void, _>(p)
            }};
        }
        Ok(SslFns {
            TLS_client_method: sym!(ssl, "TLS_client_method"),
            SSL_CTX_new: sym!(ssl, "SSL_CTX_new"),
            SSL_CTX_free: sym!(ssl, "SSL_CTX_free"),
            SSL_CTX_set_default_verify_paths: sym!(ssl, "SSL_CTX_set_default_verify_paths"),
            SSL_CTX_set_verify: sym!(ssl, "SSL_CTX_set_verify"),
            SSL_CTX_set_options: sym!(ssl, "SSL_CTX_set_options"),
            SSL_CTX_ctrl: sym!(ssl, "SSL_CTX_ctrl"),
            SSL_new: sym!(ssl, "SSL_new"),
            SSL_free: sym!(ssl, "SSL_free"),
            SSL_set_fd: sym!(ssl, "SSL_set_fd"),
            SSL_ctrl: sym!(ssl, "SSL_ctrl"),
            SSL_set1_host: sym!(ssl, "SSL_set1_host"),
            SSL_get0_param: sym!(ssl, "SSL_get0_param"),
            SSL_connect: sym!(ssl, "SSL_connect"),
            SSL_read: sym!(ssl, "SSL_read"),
            SSL_write: sym!(ssl, "SSL_write"),
            SSL_get_error: sym!(ssl, "SSL_get_error"),
            SSL_shutdown: sym!(ssl, "SSL_shutdown"),
            X509_VERIFY_PARAM_set1_ip_asc: sym!(crypto, "X509_VERIFY_PARAM_set1_ip_asc"),
            ERR_clear_error: sym!(crypto, "ERR_clear_error"),
        })
    })
    .as_ref()
    .map_err(|e| server(e.clone()))
}

struct Tls {
    f: &'static SslFns,
    ctx: *mut c_void,
    ssl: *mut c_void,
    _sock: TcpStream,
}

// The handles are owned by one fetch on one thread at a time.
unsafe impl Send for Tls {}

impl Tls {
    fn connect(sock: TcpStream, host: &str) -> Result<Tls, FetchError> {
        let f = ssl_fns()?;
        unsafe {
            (f.ERR_clear_error)();
            let ctx = (f.SSL_CTX_new)((f.TLS_client_method)());
            if ctx.is_null() {
                return Err(server("SSL_CTX_new failed"));
            }
            let mut t = Tls { f, ctx, ssl: std::ptr::null_mut(), _sock: sock };
            (f.SSL_CTX_set_verify)(ctx, SSL_VERIFY_PEER, std::ptr::null());
            (f.SSL_CTX_set_default_verify_paths)(ctx);
            (f.SSL_CTX_ctrl)(ctx, SSL_CTRL_SET_MIN_PROTO_VERSION, TLS1_2_VERSION, std::ptr::null_mut());
            (f.SSL_CTX_set_options)(ctx, SSL_OP_IGNORE_UNEXPECTED_EOF);
            t.ssl = (f.SSL_new)(ctx);
            if t.ssl.is_null() {
                return Err(server("SSL_new failed"));
            }
            (f.SSL_set_fd)(t.ssl, t._sock.as_raw_fd());
            let chost = CString::new(host).map_err(|_| server("host name with NUL"))?;
            if host.parse::<std::net::IpAddr>().is_ok() {
                let param = (f.SSL_get0_param)(t.ssl);
                if (f.X509_VERIFY_PARAM_set1_ip_asc)(param, chost.as_ptr()) != 1 {
                    return Err(server("X509_VERIFY_PARAM_set1_ip_asc failed"));
                }
            } else {
                (f.SSL_ctrl)(t.ssl, SSL_CTRL_SET_TLSEXT_HOSTNAME, 0, chost.as_ptr() as *mut c_void);
                if (f.SSL_set1_host)(t.ssl, chost.as_ptr()) != 1 {
                    return Err(server("SSL_set1_host failed"));
                }
            }
            if (f.SSL_connect)(t.ssl) != 1 {
                return Err(server("<urlopen error [SSL: CERTIFICATE_VERIFY_FAILED or handshake failure]>"));
            }
            Ok(t)
        }
    }
}

impl Read for Tls {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = buf.len().min(i32::MAX as usize) as c_int;
        let r = unsafe { (self.f.SSL_read)(self.ssl, buf.as_mut_ptr() as *mut c_void, n) };
        if r > 0 {
            return Ok(r as usize);
        }
        let e = unsafe { (self.f.SSL_get_error)(self.ssl, r) };
        if e == SSL_ERROR_ZERO_RETURN || (e == SSL_ERROR_SYSCALL && r == 0) {
            return Ok(0);
        }
        Err(std::io::Error::other(format!("SSL_read error {e}")))
    }
}

impl Write for Tls {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = buf.len().min(i32::MAX as usize) as c_int;
        let r = unsafe { (self.f.SSL_write)(self.ssl, buf.as_ptr() as *const c_void, n) };
        if r > 0 {
            return Ok(r as usize);
        }
        Err(std::io::Error::other("SSL_write failed"))
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Drop for Tls {
    fn drop(&mut self) {
        unsafe {
            if !self.ssl.is_null() {
                (self.f.SSL_shutdown)(self.ssl);
                (self.f.SSL_free)(self.ssl);
            }
            (self.f.SSL_CTX_free)(self.ctx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_line_and_host_parsing() {
        assert_eq!(ascii_encode_error("GET /\u{e9}.png HTTP/1.1").unwrap(),
                   "'ascii' codec can't encode character '\\xe9' in position 5: ordinal not in range(128)");
        assert_eq!(ascii_encode_error("GET /\u{4e2d}\u{6587} HTTP/1.1").unwrap(),
                   "'ascii' codec can't encode characters in position 5-6: ordinal not in range(128)");
        let t = parse_target("http://127.0.0.1:8080/a/b.png?x=1#frag").unwrap();
        assert_eq!((t.host.as_str(), t.port, t.host_header.as_str(), t.selector.as_str()),
                   ("127.0.0.1", 8080, "127.0.0.1:8080", "/a/b.png?x=1"));
        let t = parse_target("https://[::1]/x").unwrap();
        assert_eq!((t.host.as_str(), t.port, t.host_header.as_str(), t.https), ("::1", 443, "[::1]", true));
        let t = parse_target("HTTP://h:/").unwrap();
        assert_eq!((t.port, t.selector.as_str()), (80, "/"));
        assert!(matches!(parse_target("http://h:abc/x"), Err(FetchError::Server(_))));
        assert!(matches!(parse_target("http:///x"), Err(FetchError::Server(_))));
        assert!(matches!(parse_target("http://h/a b"), Err(FetchError::Server(_))));
        assert!(matches!(parse_target("http://h/\u{e9}"), Err(FetchError::Value(_))));
    }

    #[test]
    fn redirect_join() {
        assert_eq!(urljoin("http://h:1/a/b.png", "c.png"), "http://h:1/a/c.png");
        assert_eq!(urljoin("http://h:1/a/b.png", "/c.png"), "http://h:1/c.png");
        assert_eq!(urljoin("http://h:1/a/b.png", "../c.png"), "http://h:1/c.png");
        assert_eq!(urljoin("http://h:1/a/b.png", "//g/x"), "http://g/x");
        assert_eq!(urljoin("http://h:1/a/b.png", "https://g/x"), "https://g/x");
        assert_eq!(unquote("/a%20b%zz%e4%b8%ad"), "/a b%zz\u{4e2d}");
    }

    #[test]
    fn fetch_from_a_local_server() {
        use std::net::TcpListener;
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let h = std::thread::spawn(move || {
            let answers: [&[u8]; 4] = [
                b"HTTP/1.1 302 Found\r\nLocation: /two\r\nContent-Length: 0\r\n\r\n",
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n2\r\nde\r\n0\r\n\r\n",
                b"HTTP/1.0 404 Not Found\r\n\r\nnope",
                b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n",
            ];
            for a in answers {
                let (mut s, _) = l.accept().unwrap();
                let mut buf = [0u8; 4096];
                let _ = s.read(&mut buf).unwrap();
                s.write_all(a).unwrap();
            }
        });
        let t = Duration::from_secs(10);
        assert_eq!(urlopen(&format!("http://127.0.0.1:{port}/one"), t).unwrap(), b"abcde");
        assert!(matches!(urlopen(&format!("http://127.0.0.1:{port}/x"), t), Err(FetchError::Server(_))));
        assert_eq!(urlopen(&format!("http://127.0.0.1:{port}/empty"), t).unwrap(), b"");
        h.join().unwrap();
    }
}
