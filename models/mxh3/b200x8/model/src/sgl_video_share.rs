//! R3 G8b: SGLang's shared reference-video decode (`reference_encoding.py:486-640`,
//! `_decode_reference_video_shared` / `_write_reference_video_to_fd`): one process per host runs ffmpeg once per
//! reference video, writing the RGB24 stream straight into an anonymous memfd (`pipe:<fd>`, the descriptor passed
//! to the child as `pass_fds` does), and every worker rank maps the same pages through `/proc/<pid>/fd/<fd>`.
//! mxh3: rank 0 decodes, sends each memfd's path and size on the control channel, every rank maps it read-only,
//! and rank 0 closes its descriptors only after the status round trip that says every rank has mapped (a mapping
//! keeps the pages alive after the close). There is no per-rank decode fallback in the server: a memfd, ffmpeg or
//! mapping failure fails the request. The bytes are ffmpeg's, so the frames are the ones each
//! rank decoded on its own before (same program, same argv up to the output target).
//! G8b C-1: the memfd reaches the child as its stdout (output target `pipe:1`) instead of a descriptor whose
//! close-on-exec flag a `pre_exec` closure cleared: without the closure std starts ffmpeg with posix_spawn, not fork
//! (crate::sgl_spawn). ffmpeg's pipe protocol writes the same bytes whatever the descriptor number; its log goes to
//! stderr as before.
//! Linux only. English-only code.

use std::collections::BTreeMap;
use std::ffi::CString;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

/// One decode rank 0 holds: the memfd (closed on drop) and the bytes ffmpeg wrote.
pub struct SharedDecode {
    fd: OwnedFd,
    pub size: usize,
    /// G8b C-1: wall time of starting the ffmpeg child (the spawn call alone), ms
    pub spawn_ms: f64,
}

impl SharedDecode {
    /// The path another process of the same user maps it through.
    pub fn proc_path(&self) -> String {
        format!("/proc/{}/fd/{}", std::process::id(), self.fd.as_raw_fd())
    }
}

/// Run `program` with `argv[1..]` plus the output target `pipe:1` into a new memfd given to the child as its stdout
/// (SGLang's `_write_reference_video_to_fd` passes the memfd with `pass_fds` and names it `pipe:<fd>`; stderr is
/// captured; a non-zero exit is an error carrying the tail of stderr, as `run_ffmpeg` reports it). LD_LIBRARY_PATH /
/// LD_PRELOAD are removed as for every ffmpeg run. No `pre_exec`: the child is started with posix_spawn.
pub fn decode_to_memfd(program: &str, argv: &[String]) -> Result<SharedDecode, String> {
    let name = CString::new("mxh3-ref2va-video").unwrap();
    // SAFETY: memfd_create with a valid NUL-terminated name; the result is checked.
    let raw = unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC) };
    if raw < 0 {
        return Err(format!("memfd_create for the shared reference video: {}", std::io::Error::last_os_error()));
    }
    // SAFETY: `raw` is a fresh descriptor this function owns.
    let fd = unsafe { OwnedFd::from_raw_fd(raw) };
    // the child's stdout: a duplicate sharing the file description (and so the offset the lseek below reads)
    let child_out = fd.try_clone().map_err(|e| format!("dup of the shared reference video memfd: {e}"))?;
    let mut cmd = crate::sgl_ref2va::media_command(program);
    cmd.args(&argv[1..]).arg("pipe:1")
        .stdin(std::process::Stdio::null()).stdout(std::process::Stdio::from(child_out))
        .stderr(std::process::Stdio::piped());
    let t = std::time::Instant::now();
    let child = crate::sgl_spawn::spawn(&mut cmd, false).map_err(|e| format!("{program}: {e}"))?;
    let spawn_ms = t.elapsed().as_secs_f64() * 1e3;
    drop(cmd); // the parent's copy of the stdout duplicate
    let out = child.wait_with_output().map_err(|e| format!("{program}: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let tail: String = err.chars().rev().take(400).collect::<Vec<_>>().into_iter().rev().collect();
        return Err(format!("ffmpeg exited with {}: {tail}", out.status));
    }
    // SGLang: os.lseek(fd, 0, SEEK_CUR) after the child wrote through the shared file description
    // SAFETY: lseek on a descriptor this function owns.
    let pos = unsafe { libc::lseek(fd.as_raw_fd(), 0, libc::SEEK_CUR) };
    if pos < 0 {
        return Err(format!("lseek on the shared reference video: {}", std::io::Error::last_os_error()));
    }
    Ok(SharedDecode { fd, size: pos as usize, spawn_ms })
}

/// A read-only mapping of another process's memfd (unmapped on drop); size 0 maps nothing.
pub struct Mapped {
    ptr: *mut libc::c_void,
    len: usize,
}

// SAFETY: a read-only shared mapping; nothing writes through it in this process.
unsafe impl Send for Mapped {}
unsafe impl Sync for Mapped {}

impl Mapped {
    pub fn bytes(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `ptr` maps `len` readable bytes for the lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }
}

impl Drop for Mapped {
    fn drop(&mut self) {
        if self.len > 0 {
            // SAFETY: the mapping created in `map` with this pointer and length.
            unsafe { libc::munmap(self.ptr, self.len) };
        }
    }
}

/// Map `path` (`/proc/<pid>/fd/<fd>`) read-only; its size must be `size` (what rank 0 sent).
pub fn map(path: &str, size: usize) -> Result<Mapped, String> {
    if size == 0 {
        return Ok(Mapped { ptr: std::ptr::null_mut(), len: 0 });
    }
    let f = std::fs::File::open(path).map_err(|e| format!("open {path}: {e}"))?;
    let len = f.metadata().map_err(|e| format!("stat {path}: {e}"))?.len() as usize;
    if len != size {
        return Err(format!("{path}: {len} bytes, rank 0 sent {size}"));
    }
    // SAFETY: a fresh read-only shared mapping of `size` bytes of an open file; checked below.
    let ptr = unsafe {
        libc::mmap(std::ptr::null_mut(), size, libc::PROT_READ, libc::MAP_SHARED, f.as_raw_fd(), 0)
    };
    if ptr == libc::MAP_FAILED {
        return Err(format!("mmap {path}: {}", std::io::Error::last_os_error()));
    }
    Ok(Mapped { ptr, len: size })
}

/// The reference videos of one output as every rank sees them: condition index -> RGB24 bytes.
#[derive(Default)]
pub struct SharedVideos {
    maps: BTreeMap<usize, std::sync::Arc<Mapped>>,
}

impl SharedVideos {
    pub fn insert(&mut self, index: usize, m: Mapped) {
        self.maps.insert(index, std::sync::Arc::new(m));
    }

    pub fn get(&self, index: usize) -> Option<&[u8]> {
        self.maps.get(&index).map(|m| m.bytes())
    }

    /// The mapping itself (G8b P1a: the VAE input reads the shared decode in place, as SGLang's encoder reads the
    /// shared RGB array; the mapping lives as long as its last holder).
    pub fn get_shared(&self, index: usize) -> Option<std::sync::Arc<Mapped>> {
        self.maps.get(&index).cloned()
    }

    pub fn len(&self) -> usize {
        self.maps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.maps.is_empty()
    }

    pub fn total_bytes(&self) -> usize {
        self.maps.values().map(|m| m.len).sum()
    }

    /// (index, bytes) in index order.
    pub fn iter(&self) -> impl Iterator<Item = (usize, &[u8])> {
        self.maps.iter().map(|(&i, m)| (i, m.bytes()))
    }
}

/// The control-channel line rank 0 sends: `vshare ok <index>:<path>:<size>,...` or `vshare err <message>`.
pub fn encode_line(decodes: &Result<Vec<(usize, SharedDecode)>, String>) -> String {
    match decodes {
        Ok(v) => {
            let items: Vec<String> = v.iter().map(|(i, d)| format!("{i}:{}:{}", d.proc_path(), d.size)).collect();
            format!("vshare ok {}", items.join(","))
        }
        Err(e) => format!("vshare err {}", e.replace('\n', " ")),
    }
}

/// Parse rank 0's line: Ok(list of (index, path, size)) or Err(rank 0's message).
pub fn decode_line(line: &str) -> Result<Result<Vec<(usize, String, usize)>, String>, String> {
    if let Some(e) = line.strip_prefix("vshare err ") {
        return Ok(Err(e.to_string()));
    }
    let rest = line.strip_prefix("vshare ok").ok_or(format!("expected a vshare line, got {line:?}"))?.trim();
    if rest.is_empty() {
        return Ok(Ok(Vec::new()));
    }
    let mut out = Vec::new();
    for item in rest.split(',') {
        let mut p = item.rsplitn(2, ':');
        let size = p.next().and_then(|s| s.parse().ok()).ok_or(format!("bad vshare item {item:?}"))?;
        let head = p.next().ok_or(format!("bad vshare item {item:?}"))?;
        let (idx, path) = head.split_once(':').ok_or(format!("bad vshare item {item:?}"))?;
        out.push((idx.parse().map_err(|_| format!("bad vshare index {item:?}"))?, path.to_string(), size));
    }
    Ok(Ok(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memfd_decode_maps_the_same_bytes() {
        // a stand-in for ffmpeg: `sh -c 'printf ... > /proc/self/fd/N'` is not argv-compatible, so use a tiny
        // shell script that writes to the target given as its last argument ("pipe:<fd>")
        let script = "t=${1#pipe:}; printf 'abcdefgh' >&$t";
        let argv = vec!["sh".to_string(), "-c".to_string(), script.to_string(), "sh".to_string()];
        let d = decode_to_memfd("/bin/sh", &argv).expect("decode");
        assert_eq!(d.size, 8);
        let m = map(&d.proc_path(), d.size).expect("map");
        drop(d); // the mapping outlives rank 0's descriptor
        assert_eq!(m.bytes(), b"abcdefgh");
    }

    #[test]
    fn failing_program_is_an_error_with_stderr() {
        let argv = vec!["sh".to_string(), "-c".to_string(), "echo boom >&2; exit 3".to_string(), "sh".to_string()];
        let e = decode_to_memfd("/bin/sh", &argv).err().expect("error");
        assert!(e.contains("boom") && e.contains("exit"), "{e}");
    }

    #[test]
    fn size_mismatch_and_empty() {
        let argv = vec!["sh".to_string(), "-c".to_string(), "t=${1#pipe:}; printf 'xy' >&$t".to_string(),
                        "sh".to_string()];
        let d = decode_to_memfd("/bin/sh", &argv).unwrap();
        assert!(map(&d.proc_path(), 3).is_err());
        assert_eq!(map("/nonexistent", 0).unwrap().bytes(), b"");
    }

    #[test]
    fn line_round_trip() {
        let l = "vshare ok 9:/proc/12/fd/40:371589120,11:/proc/12/fd/41:0";
        assert_eq!(decode_line(l).unwrap().unwrap(),
                   vec![(9, "/proc/12/fd/40".to_string(), 371589120), (11, "/proc/12/fd/41".to_string(), 0)]);
        assert_eq!(decode_line("vshare ok").unwrap().unwrap(), vec![]);
        assert_eq!(decode_line("vshare err ffmpeg exited with 1: x").unwrap().unwrap_err(), "ffmpeg exited with 1: x");
        assert!(decode_line("status 0").is_err());
        assert_eq!(encode_line(&Err("a\nb".into())), "vshare err a b");
    }
}
