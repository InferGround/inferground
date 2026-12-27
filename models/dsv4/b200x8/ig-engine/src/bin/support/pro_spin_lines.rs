//! R2 D-3e: newline-delimited reads that spin instead of sleeping.
//!
//! A control thread that blocks between steps lets its core drop to the idle
//! frequency (intel_pstate powersave, 0.8 GHz here), and the next step's host
//! work then runs about 2.7x slower while the core ramps back up (measured by
//! `pro_schedule::tests::bench_idle_wake_cost`). Reading a non-blocking pipe in
//! a spin loop keeps the core at full speed.
#![allow(dead_code)]

use std::io;
use std::os::fd::{AsRawFd, RawFd};

thread_local! {
    /// R2 E-19b: on this thread an empty pipe waits in poll(2) instead.
    static PATIENT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// R2 E-19b: let the calling thread's reads wait in poll(2) (a helper whose
/// line is not on the critical path) instead of spinning.
pub fn set_patient(patient: bool) {
    PATIENT.with(|cell| cell.set(patient));
}

/// Whether `variable` asks for spinning reads.
pub fn enabled(variable: &str) -> bool {
    ig_engine::pro_host::settings::on(variable)
}

/// Lines of a pipe read with `O_NONBLOCK` in a spin loop. The source keeps the
/// descriptor open for the iterator's lifetime.
pub struct SpinLines<S> {
    _source: S,
    fd: RawFd,
    buffer: Vec<u8>,
    scanned: usize,
    closed: bool,
}

impl<S: AsRawFd> SpinLines<S> {
    pub fn new(source: S) -> io::Result<Self> {
        let fd = source.as_raw_fd();
        // SAFETY: fcntl on a descriptor `source` owns for our lifetime.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags < 0 || unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { _source: source, fd, buffer: Vec::with_capacity(1 << 20), scanned: 0, closed: false })
    }

    fn take_line(&mut self) -> Option<io::Result<String>> {
        let at = self.buffer[self.scanned..].iter().position(|&byte| byte == b'\n')? + self.scanned;
        let rest = self.buffer.split_off(at + 1);
        let mut line = std::mem::replace(&mut self.buffer, rest);
        line.pop();
        self.scanned = 0;
        Some(String::from_utf8(line).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e)))
    }
}

impl<S: AsRawFd> Iterator for SpinLines<S> {
    type Item = io::Result<String>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(line) = self.take_line() {
                return Some(line);
            }
            self.scanned = self.buffer.len();
            if self.closed {
                if self.buffer.is_empty() {
                    return None;
                }
                let line = std::mem::take(&mut self.buffer);
                self.scanned = 0;
                return Some(String::from_utf8(line).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e)));
            }
            let mut chunk = [0u8; 65536];
            // SAFETY: read into a stack buffer of the stated length.
            let read = unsafe { libc::read(self.fd, chunk.as_mut_ptr().cast(), chunk.len()) };
            match read {
                0 => self.closed = true,
                n if n > 0 => self.buffer.extend_from_slice(&chunk[..n as usize]),
                _ => {
                    let error = io::Error::last_os_error();
                    match error.kind() {
                        io::ErrorKind::WouldBlock if PATIENT.with(std::cell::Cell::get) => {
                            let mut ready = libc::pollfd { fd: self.fd, events: libc::POLLIN, revents: 0 };
                            // SAFETY: poll on one descriptor this reader owns, 100 ms at most.
                            unsafe { libc::poll(&mut ready, 1, 100) };
                        }
                        io::ErrorKind::WouldBlock => std::hint::spin_loop(),
                        io::ErrorKind::Interrupted => {}
                        _ => return Some(Err(error)),
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SpinLines;
    use std::io::Write;
    use std::os::fd::FromRawFd;

    #[test]
    fn spin_lines_split_partial_writes_and_end_without_newline() {
        let mut fds = [0; 2];
        // SAFETY: pipe writes two fresh descriptors into the array.
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        // SAFETY: each descriptor is owned by exactly one File.
        let (reader, mut writer) = unsafe { (std::fs::File::from_raw_fd(fds[0]), std::fs::File::from_raw_fd(fds[1])) };
        let feeder = std::thread::spawn(move || {
            for piece in [&b"a\nb"[..], b"b\n", b"", b"ccc"] {
                writer.write_all(piece).unwrap();
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        });
        let lines: Vec<String> = SpinLines::new(reader).unwrap().map(Result::unwrap).collect();
        feeder.join().unwrap();
        assert_eq!(lines, ["a", "bb", "ccc"]);
    }

    /// A thread's state letter and the CPU ticks it has used, from its stat file.
    fn thread_stat(tid: libc::pid_t) -> (char, u64) {
        let stat = std::fs::read_to_string(format!("/proc/self/task/{tid}/stat")).unwrap();
        let fields: Vec<&str> = stat[stat.rfind(')').unwrap() + 1..].split_whitespace().collect();
        (fields[0].chars().next().unwrap(), fields[11].parse::<u64>().unwrap() + fields[12].parse::<u64>().unwrap())
    }

    #[test]
    fn patient_reads_wait_in_poll_and_return_the_same_lines() {
        let mut fds = [0; 2];
        // SAFETY: pipe writes two fresh descriptors into the array.
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        // SAFETY: each descriptor is owned by exactly one File.
        let (reader, mut writer) = unsafe { (std::fs::File::from_raw_fd(fds[0]), std::fs::File::from_raw_fd(fds[1])) };
        let (send, receive) = std::sync::mpsc::channel();
        let reading = std::thread::spawn(move || {
            super::set_patient(true);
            // SAFETY: gettid has no arguments and cannot fail.
            send.send(unsafe { libc::gettid() }).unwrap();
            SpinLines::new(reader).unwrap().map(Result::unwrap).collect::<Vec<String>>()
        });
        let tid = receive.recv().unwrap();
        for piece in [&b"a\nb"[..], b"b\n", b"", b"ccc"] {
            // Each piece is written once the reader sleeps. A reader that spins never does: it
            // fails here by the CPU time it uses itself (5 s at 100 ticks a second), which other
            // load on the host does not add to.
            loop {
                let (state, ticks) = thread_stat(tid);
                if state == 'S' {
                    break;
                }
                assert!(ticks < 500, "the reader spins on an empty pipe");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            writer.write_all(piece).unwrap();
        }
        drop(writer);
        assert_eq!(reading.join().unwrap(), ["a", "bb", "ccc"]);
    }
}
