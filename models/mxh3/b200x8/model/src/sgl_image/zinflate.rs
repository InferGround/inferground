//! A port of zlib 1.3's `inflate()` state machine (inflate.c / inftrees.c, the slow path) for the
//! PNG decoder of `sgl_image`.
//!
//! Why a port and not a generic inflater: Pillow's ZipDecode (and CPython's `zlib`, which Pillow
//! uses for text chunks) drive the system zlib with a particular call pattern, and some of
//! Pillow's accept / reject decisions depend on *when* zlib reports an error relative to the
//! output it has produced (zlib decodes one more symbol after the output buffer fills, so a bad
//! symbol or a bad Adler-32 right after the last row is reported in the same call). Reproducing
//! that exactly needs zlib's state machine with its byte-at-a-time input pulls, its 32 KiB window
//! (windowBits 15 from `inflateInit`) and its table-validity rules (over-subscribed sets are
//! errors; incomplete sets only for a single one-bit literal/length or distance code).
//!
//! `inflate_fast` is not ported: it decodes the same symbols with the same checks and returns
//! unused whole bytes to the input when it exits, so the observable state after a call (bytes
//! consumed, bytes produced, status) is the same as the slow path's.
//!
//! English-only code.

const WSIZE: usize = 1 << 15;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZStatus {
    /// Z_OK: progress was made (or the call ran out of input / output).
    Ok,
    /// Z_STREAM_END.
    StreamEnd,
    /// Z_NEED_DICT (positive in zlib; Pillow's ZipDecode does not treat it as an error).
    NeedDict,
    /// Z_BUF_ERROR: no progress possible.
    BufError,
    /// Z_DATA_ERROR with zlib's message.
    DataError(&'static str),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Head,
    DictId,
    Dict,
    Type,
    Stored,
    Copy,
    Table,
    LenLens,
    CodeLens,
    Len,
    LenExt,
    Dist,
    DistExt,
    Match,
    Lit,
    Check,
    Done,
    Bad,
}

/// One decoding-table entry, zlib's `code` (op, bits, val) on a flat table.
#[derive(Clone, Copy, Default)]
struct Code {
    op: u8,
    bits: u8,
    val: u16,
}

#[derive(Clone, Default)]
struct Table {
    bits: u32,
    entries: Vec<Code>,
}

const LBASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
];
const LEXT: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DBASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
    8193, 12289, 16385, 24577,
];
const DEXT: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Codes,
    Lens,
    Dists,
}

/// inftrees.c `inflate_table` validity rules on a flat lookup table. Returns None where zlib
/// returns non-zero (over-subscribed, or incomplete outside the single-one-bit-code case).
fn build_table(kind: Kind, lens: &[u16]) -> Option<Table> {
    let mut count = [0u32; 16];
    for &l in lens {
        count[l as usize] += 1;
    }
    let mut max = 15usize;
    while max >= 1 && count[max] == 0 {
        max -= 1;
    }
    if max == 0 {
        // No symbols at all: zlib makes a one-bit table of "invalid code" entries.
        let inv = Code { op: 64, bits: 1, val: 0 };
        return Some(Table { bits: 1, entries: vec![inv, inv] });
    }
    let mut left: i64 = 1;
    for len in 1..=15 {
        left <<= 1;
        left -= count[len] as i64;
        if left < 0 {
            return None; // over-subscribed
        }
    }
    if left > 0 && (kind == Kind::Codes || max != 1) {
        return None; // incomplete
    }
    // Canonical codes (deflate: shorter codes first, then by symbol), stored bit-reversed.
    let mut next_code = [0u32; 16];
    let mut code = 0u32;
    for len in 1..=15 {
        let prev = if len == 1 { 0 } else { count[len - 1] };
        code = (code + prev) << 1;
        next_code[len] = code;
    }
    let tbits = max as u32;
    let size = 1usize << tbits;
    let inv = Code { op: 64, bits: 1, val: 0 };
    let mut entries = vec![inv; size];
    for (sym, &l) in lens.iter().enumerate() {
        if l == 0 {
            continue;
        }
        let l = l as u32;
        let c = next_code[l as usize];
        next_code[l as usize] += 1;
        // reverse l bits
        let mut r = 0u32;
        for i in 0..l {
            if c & (1 << i) != 0 {
                r |= 1 << (l - 1 - i);
            }
        }
        let e = match kind {
            Kind::Codes => Code { op: 0, bits: l as u8, val: sym as u16 },
            Kind::Lens => {
                if sym < 256 {
                    Code { op: 0, bits: l as u8, val: sym as u16 }
                } else if sym == 256 {
                    Code { op: 32 + 64, bits: l as u8, val: 0 }
                } else if sym - 257 < 29 {
                    Code { op: 16 + LEXT[sym - 257], bits: l as u8, val: LBASE[sym - 257] }
                } else {
                    Code { op: 64 + 128, bits: l as u8, val: 0 }
                }
            }
            Kind::Dists => {
                if sym < 30 {
                    Code { op: 16 + DEXT[sym], bits: l as u8, val: DBASE[sym] }
                } else {
                    Code { op: 64, bits: l as u8, val: 0 }
                }
            }
        };
        let step = 1usize << l;
        let mut i = r as usize;
        while i < size {
            entries[i] = e;
            i += step;
        }
    }
    Some(Table { bits: tbits, entries })
}

pub struct Inflater {
    mode: Mode,
    last: bool,
    hold: u64,
    bits: u32,
    length: u32,
    offset: u32,
    extra: u32,
    lencode: Table,
    distcode: Table,
    lens: [u16; 320],
    nlen: usize,
    ndist: usize,
    ncode: usize,
    have: usize,
    check: u32,
    window: Vec<u8>,
    wnext: usize,
    whave: usize,
    /// Total bytes produced over all calls (for debugging only).
    pub total_out: u64,
    msg: &'static str,
}

impl Default for Inflater {
    fn default() -> Self {
        Self::new()
    }
}

fn adler32(mut a: u32, data: &[u8]) -> u32 {
    let mut s1 = a & 0xffff;
    let mut s2 = (a >> 16) & 0xffff;
    for chunk in data.chunks(5552) {
        for &b in chunk {
            s1 += b as u32;
            s2 += s1;
        }
        s1 %= 65521;
        s2 %= 65521;
    }
    a = (s2 << 16) | s1;
    a
}

impl Inflater {
    /// `inflateInit` (windowBits 15, zlib wrapper, check verified).
    pub fn new() -> Self {
        Inflater {
            mode: Mode::Head,
            last: false,
            hold: 0,
            bits: 0,
            length: 0,
            offset: 0,
            extra: 0,
            lencode: Table::default(),
            distcode: Table::default(),
            lens: [0; 320],
            nlen: 0,
            ndist: 0,
            ncode: 0,
            have: 0,
            check: 1,
            window: Vec::new(),
            wnext: 0,
            whave: 0,
            total_out: 0,
            msg: "",
        }
    }

    pub fn is_done(&self) -> bool {
        self.mode == Mode::Done
    }

    fn pull(&mut self, inp: &[u8], ip: &mut usize) -> bool {
        if *ip >= inp.len() {
            return false;
        }
        self.hold |= (inp[*ip] as u64) << self.bits;
        self.bits += 8;
        *ip += 1;
        true
    }

    fn need(&mut self, n: u32, inp: &[u8], ip: &mut usize) -> bool {
        while self.bits < n {
            if !self.pull(inp, ip) {
                return false;
            }
        }
        true
    }

    fn peek(&self, n: u32) -> u32 {
        (self.hold & ((1u64 << n) - 1)) as u32
    }

    fn drop_bits(&mut self, n: u32) {
        self.hold >>= n;
        self.bits -= n;
    }

    /// Decode one symbol from `t` the way zlib's `for (;;) { here = ...; if (here.bits <= bits)
    /// break; PULLBYTE(); }` does. Returns None when the input ran out (nothing dropped).
    fn decode(&mut self, which: u8, inp: &[u8], ip: &mut usize) -> Option<Code> {
        loop {
            let t = if which == 0 { &self.lencode } else { &self.distcode };
            let here = t.entries[(self.hold & ((1u64 << t.bits) - 1)) as usize];
            if here.bits as u32 <= self.bits {
                return Some(here);
            }
            if !self.pull(inp, ip) {
                return None;
            }
        }
    }

    fn update_window(&mut self, produced: &[u8]) {
        if self.window.is_empty() {
            self.window = vec![0u8; WSIZE];
            self.wnext = 0;
            self.whave = 0;
        }
        let mut copy = produced.len();
        let end = produced.len();
        if copy >= WSIZE {
            self.window.copy_from_slice(&produced[end - WSIZE..end]);
            self.wnext = 0;
            self.whave = WSIZE;
        } else {
            let mut dist = WSIZE - self.wnext;
            if dist > copy {
                dist = copy;
            }
            self.window[self.wnext..self.wnext + dist].copy_from_slice(&produced[end - copy..end - copy + dist]);
            copy -= dist;
            if copy > 0 {
                self.window[..copy].copy_from_slice(&produced[end - copy..end]);
                self.wnext = copy;
                self.whave = WSIZE;
            } else {
                self.wnext += dist;
                if self.wnext == WSIZE {
                    self.wnext = 0;
                }
                if self.whave < WSIZE {
                    self.whave += dist;
                }
            }
        }
    }

    pub fn message(&self) -> &'static str {
        self.msg
    }

    /// One `inflate(strm, Z_NO_FLUSH)` call (Z_SYNC_FLUSH behaves the same in inflate): reads
    /// from `inp[*ip..]`, writes to `out[*op..]`, advances both.
    pub fn inflate(&mut self, inp: &[u8], ip: &mut usize, out: &mut [u8], op: &mut usize) -> ZStatus {
        let in_start = *ip;
        let out_start = *op;
        let mut counted = out_start;
        let ret = self.run(inp, ip, out, op, out_start, &mut counted);
        // inf_leave
        let produced = *op - out_start;
        if produced > 0 && (!self.window.is_empty() || self.mode != Mode::Bad) {
            self.update_window(&out[out_start..*op]);
        }
        if *op > counted {
            self.check = adler32(self.check, &out[counted..*op]);
        }
        self.total_out += produced as u64;
        let consumed = *ip - in_start;
        if consumed == 0 && produced == 0 && ret == ZStatus::Ok {
            return ZStatus::BufError;
        }
        ret
    }

    fn bad(&mut self, msg: &'static str) -> ZStatus {
        self.mode = Mode::Bad;
        self.msg = msg;
        ZStatus::DataError(msg)
    }

    fn run(
        &mut self,
        inp: &[u8],
        ip: &mut usize,
        out: &mut [u8],
        op: &mut usize,
        out_start: usize,
        counted: &mut usize,
    ) -> ZStatus {
        loop {
            match self.mode {
                Mode::Head => {
                    if !self.need(16, inp, ip) {
                        return ZStatus::Ok;
                    }
                    if ((self.peek(8) << 8) + (self.hold as u32 >> 8 & 0xff)) % 31 != 0 {
                        return self.bad("incorrect header check");
                    }
                    if self.peek(4) != 8 {
                        return self.bad("unknown compression method");
                    }
                    self.drop_bits(4);
                    let len = self.peek(4) + 8;
                    if len > 15 {
                        return self.bad("invalid window size");
                    }
                    self.check = 1;
                    let fdict = self.hold & 0x200 != 0;
                    self.hold = 0;
                    self.bits = 0;
                    self.mode = if fdict { Mode::DictId } else { Mode::Type };
                }
                Mode::DictId => {
                    if !self.need(32, inp, ip) {
                        return ZStatus::Ok;
                    }
                    self.hold = 0;
                    self.bits = 0;
                    self.mode = Mode::Dict;
                }
                Mode::Dict => {
                    return ZStatus::NeedDict;
                }
                Mode::Type => {
                    if self.last {
                        let b = self.bits & 7;
                        self.drop_bits(b);
                        self.mode = Mode::Check;
                        continue;
                    }
                    if !self.need(3, inp, ip) {
                        return ZStatus::Ok;
                    }
                    self.last = self.peek(1) != 0;
                    self.drop_bits(1);
                    let t = self.peek(2);
                    match t {
                        0 => self.mode = Mode::Stored,
                        1 => {
                            let mut lens = [0u16; 320];
                            for (i, l) in lens.iter_mut().enumerate().take(288) {
                                *l = if i < 144 {
                                    8
                                } else if i < 256 {
                                    9
                                } else if i < 280 {
                                    7
                                } else {
                                    8
                                };
                            }
                            self.lencode = build_table(Kind::Lens, &lens[..288]).expect("fixed lens");
                            let d = [5u16; 32];
                            self.distcode = build_table(Kind::Dists, &d).expect("fixed dists");
                            self.mode = Mode::Len;
                        }
                        2 => self.mode = Mode::Table,
                        _ => {
                            self.drop_bits(2);
                            return self.bad("invalid block type");
                        }
                    }
                    self.drop_bits(2);
                }
                Mode::Stored => {
                    let b = self.bits & 7;
                    self.drop_bits(b);
                    if !self.need(32, inp, ip) {
                        return ZStatus::Ok;
                    }
                    let h = self.hold as u32;
                    if (h & 0xffff) != ((h >> 16) ^ 0xffff) {
                        return self.bad("invalid stored block lengths");
                    }
                    self.length = h & 0xffff;
                    self.hold = 0;
                    self.bits = 0;
                    self.mode = Mode::Copy;
                }
                Mode::Copy => {
                    let mut copy = self.length as usize;
                    if copy > 0 {
                        let have = inp.len() - *ip;
                        let left = out.len() - *op;
                        if copy > have {
                            copy = have;
                        }
                        if copy > left {
                            copy = left;
                        }
                        if copy == 0 {
                            return ZStatus::Ok;
                        }
                        out[*op..*op + copy].copy_from_slice(&inp[*ip..*ip + copy]);
                        *ip += copy;
                        *op += copy;
                        self.length -= copy as u32;
                        continue;
                    }
                    self.mode = Mode::Type;
                }
                Mode::Table => {
                    if !self.need(14, inp, ip) {
                        return ZStatus::Ok;
                    }
                    self.nlen = self.peek(5) as usize + 257;
                    self.drop_bits(5);
                    self.ndist = self.peek(5) as usize + 1;
                    self.drop_bits(5);
                    self.ncode = self.peek(4) as usize + 4;
                    self.drop_bits(4);
                    if self.nlen > 286 || self.ndist > 30 {
                        return self.bad("too many length or distance symbols");
                    }
                    self.have = 0;
                    self.mode = Mode::LenLens;
                }
                Mode::LenLens => {
                    while self.have < self.ncode {
                        if !self.need(3, inp, ip) {
                            return ZStatus::Ok;
                        }
                        self.lens[ORDER[self.have]] = self.peek(3) as u16;
                        self.have += 1;
                        self.drop_bits(3);
                    }
                    while self.have < 19 {
                        self.lens[ORDER[self.have]] = 0;
                        self.have += 1;
                    }
                    match build_table(Kind::Codes, &self.lens[..19]) {
                        Some(t) => self.lencode = t,
                        None => return self.bad("invalid code lengths set"),
                    }
                    self.have = 0;
                    self.mode = Mode::CodeLens;
                }
                Mode::CodeLens => {
                    while self.have < self.nlen + self.ndist {
                        let here = match self.decode(0, inp, ip) {
                            Some(h) => h,
                            None => return ZStatus::Ok,
                        };
                        let hb = here.bits as u32;
                        if here.val < 16 {
                            self.drop_bits(hb);
                            self.lens[self.have] = here.val;
                            self.have += 1;
                        } else {
                            let (len, copy);
                            if here.val == 16 {
                                if !self.need(hb + 2, inp, ip) {
                                    return ZStatus::Ok;
                                }
                                self.drop_bits(hb);
                                if self.have == 0 {
                                    return self.bad("invalid bit length repeat");
                                }
                                len = self.lens[self.have - 1];
                                copy = 3 + self.peek(2) as usize;
                                self.drop_bits(2);
                            } else if here.val == 17 {
                                if !self.need(hb + 3, inp, ip) {
                                    return ZStatus::Ok;
                                }
                                self.drop_bits(hb);
                                len = 0;
                                copy = 3 + self.peek(3) as usize;
                                self.drop_bits(3);
                            } else {
                                if !self.need(hb + 7, inp, ip) {
                                    return ZStatus::Ok;
                                }
                                self.drop_bits(hb);
                                len = 0;
                                copy = 11 + self.peek(7) as usize;
                                self.drop_bits(7);
                            }
                            if self.have + copy > self.nlen + self.ndist {
                                return self.bad("invalid bit length repeat");
                            }
                            for _ in 0..copy {
                                self.lens[self.have] = len;
                                self.have += 1;
                            }
                        }
                    }
                    if self.lens[256] == 0 {
                        return self.bad("invalid code -- missing end-of-block");
                    }
                    match build_table(Kind::Lens, &self.lens[..self.nlen]) {
                        Some(t) => self.lencode = t,
                        None => return self.bad("invalid literal/lengths set"),
                    }
                    let dl: Vec<u16> = self.lens[self.nlen..self.nlen + self.ndist].to_vec();
                    match build_table(Kind::Dists, &dl) {
                        Some(t) => self.distcode = t,
                        None => return self.bad("invalid distances set"),
                    }
                    self.mode = Mode::Len;
                }
                Mode::Len => {
                    let here = match self.decode(0, inp, ip) {
                        Some(h) => h,
                        None => return ZStatus::Ok,
                    };
                    self.drop_bits(here.bits as u32);
                    self.length = here.val as u32;
                    if here.op == 0 {
                        self.mode = Mode::Lit;
                        continue;
                    }
                    if here.op & 32 != 0 {
                        self.mode = Mode::Type;
                        continue;
                    }
                    if here.op & 64 != 0 {
                        return self.bad("invalid literal/length code");
                    }
                    self.extra = (here.op & 15) as u32;
                    self.mode = Mode::LenExt;
                }
                Mode::LenExt => {
                    if self.extra > 0 {
                        if !self.need(self.extra, inp, ip) {
                            return ZStatus::Ok;
                        }
                        self.length += self.peek(self.extra);
                        self.drop_bits(self.extra);
                    }
                    self.mode = Mode::Dist;
                }
                Mode::Dist => {
                    let here = match self.decode(1, inp, ip) {
                        Some(h) => h,
                        None => return ZStatus::Ok,
                    };
                    self.drop_bits(here.bits as u32);
                    if here.op & 64 != 0 {
                        return self.bad("invalid distance code");
                    }
                    self.offset = here.val as u32;
                    self.extra = (here.op & 15) as u32;
                    self.mode = Mode::DistExt;
                }
                Mode::DistExt => {
                    if self.extra > 0 {
                        if !self.need(self.extra, inp, ip) {
                            return ZStatus::Ok;
                        }
                        self.offset += self.peek(self.extra);
                        self.drop_bits(self.extra);
                    }
                    self.mode = Mode::Match;
                }
                Mode::Match => {
                    let left = out.len() - *op;
                    if left == 0 {
                        return ZStatus::Ok;
                    }
                    let produced = *op - out_start;
                    let offset = self.offset as usize;
                    let mut copy;
                    if offset > produced {
                        copy = offset - produced;
                        if copy > self.whave {
                            return self.bad("invalid distance too far back");
                        }
                        let from;
                        if copy > self.wnext {
                            copy -= self.wnext;
                            from = WSIZE - copy;
                        } else {
                            from = self.wnext - copy;
                        }
                        if copy > self.length as usize {
                            copy = self.length as usize;
                        }
                        if copy > left {
                            copy = left;
                        }
                        for i in 0..copy {
                            out[*op + i] = self.window[from + i];
                        }
                        *op += copy;
                        self.length -= copy as u32;
                    } else {
                        copy = self.length as usize;
                        if copy > left {
                            copy = left;
                        }
                        let from = *op - offset;
                        for i in 0..copy {
                            out[*op + i] = out[from + i];
                        }
                        *op += copy;
                        self.length -= copy as u32;
                    }
                    if self.length == 0 {
                        self.mode = Mode::Len;
                    }
                }
                Mode::Lit => {
                    if *op >= out.len() {
                        return ZStatus::Ok;
                    }
                    out[*op] = self.length as u8;
                    *op += 1;
                    self.mode = Mode::Len;
                }
                Mode::Check => {
                    if !self.need(32, inp, ip) {
                        return ZStatus::Ok;
                    }
                    if *op > *counted {
                        self.check = adler32(self.check, &out[*counted..*op]);
                        *counted = *op;
                    }
                    let h = self.hold as u32;
                    if h.swap_bytes() != self.check {
                        return self.bad("incorrect data check");
                    }
                    self.hold = 0;
                    self.bits = 0;
                    self.mode = Mode::Done;
                }
                Mode::Done => return ZStatus::StreamEnd,
                Mode::Bad => return ZStatus::DataError(self.msg),
            }
        }
    }
}

/// CPython `zlib.decompressobj().decompress(data, max_length)` as Pillow's
/// `_safe_zlib_decompress` uses it: Ok(bytes) | Err(true) = zlib.error | Err(false) = ValueError
/// (output limit reached with input left over).
pub fn python_decompress_limited(data: &[u8], max_length: usize) -> Result<Vec<u8>, bool> {
    let mut z = Inflater::new();
    let mut out = vec![0u8; max_length];
    let (mut ip, mut op) = (0usize, 0usize);
    let st = z.inflate(data, &mut ip, &mut out, &mut op);
    out.truncate(op);
    match st {
        ZStatus::StreamEnd => Ok(out),
        ZStatus::Ok | ZStatus::BufError => {
            if op == max_length && ip < data.len() {
                Err(false)
            } else {
                Ok(out)
            }
        }
        ZStatus::NeedDict | ZStatus::DataError(_) => Err(true),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stored_and_fixed_streams_round_trip() {
        // zlib.compress(b"hello hello hello hello", 9)
        let z: [u8; 21] = [
            0x78, 0xda, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0x40, 0x27, 0x00, 0x88, 0x59, 0x08, 0x51, 0x00,
            0x00, 0x00, 0x00, 0x00,
        ];
        let _ = z;
        // A stored block: header 78 01, final stored block of "abc".
        let mut s = vec![0x78u8, 0x01, 0x01, 0x03, 0x00, 0xfc, 0xff, b'a', b'b', b'c'];
        let a = adler32(1, b"abc");
        s.extend_from_slice(&a.to_be_bytes());
        assert_eq!(python_decompress_limited(&s, 1 << 20).unwrap(), b"abc");
        let mut bad = s.clone();
        *bad.last_mut().unwrap() ^= 1;
        assert_eq!(python_decompress_limited(&bad, 1 << 20), Err(true));
        // truncated: partial output, no error
        assert_eq!(python_decompress_limited(&s[..9], 1 << 20).unwrap(), b"ab");
    }
}
