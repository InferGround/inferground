//! Hy4f's stage A kernel group (`inferground-kernels/hy4f/stage-a`):
//! four Triton cubins compiled ahead of time from upstream SGLang (by an internal build script)
//! and their host launch wrapper `libhy4f_stage_a.so` (native/r5_stage_a/stage_a.c, built by
//! the group's internal build script):
//!   * SGLang's `fused_hy4_ihc_pre`, per-token path for every row count (stage 1, then stage 2);
//!   * SGLang's `fused_hy4_ihc_post`;
//!   * SGLang's `fused_sigmoid_mul` (BLOCK_H 1024 for every row count, launched with PDL).
//!
//! The loader pins the cubins the way the router group pins its top-k images: the group manifest's
//! rows must be one set of identities compiled in below ([`CUBIN_SETS`]), and every file a regular
//! file of that size, fnv1a64 and sha256; the library is opened through the qualified loader with the
//! manifest's identity. The wrapper reads the cubins once more and loads exactly the bytes it checks
//! (size and fnv1a64 of the same sets, its own copy of the pins; a test keeps the tables equal).
//!
//! Not called by the forward yet: the output gate and the iHC runtime wire it.
use crate::r4_qualified_library::{Identity, Module};
use crate::{Error, Result};
use hy4f_kernels::host::{current_device_index, DeviceBuf, Stream};
use serde_json::Value;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Component, Path};

/// The group's directory under `inferground-kernels/hy4f/` (`serve_launch::KERNEL_GROUPS`).
pub(crate) const GROUP: &str = "stage-a";
const KIND: &str = "HY4F_STAGE_A_TRITON_AOT";
const LIBRARY: &str = "libhy4f_stage_a.so";
const ABI: i32 = 1;
/// The row bound every kernel was derived and exported for (T in 1..=4096).
pub(crate) const MAX_ROWS: usize = 4096;
const HC_MULT: usize = 4;
const HIDDEN: usize = 6144;
const NSPLIT: usize = 24;
const PART_STRIDE: usize = 1 + 2 * HC_MULT;
const GATE_WIDTH: usize = 16384;
/// The kernels were specialized for 16-byte aligned pointers.
const ALIGN: usize = 16;

/// Bytes per row of the row-major operands, and the fixed per-layer weights.
const X_ROW: usize = HC_MULT * HIDDEN * 2;
const HIDDEN_ROW: usize = HIDDEN * 2;
const PART_ROW: usize = NSPLIT * PART_STRIDE * 4;
const POST_ROW: usize = HC_MULT * 4;
const GATE_ROW: usize = GATE_WIDTH * 2;
const HC_FN_BYTES: usize = 2 * HC_MULT * HC_MULT * HIDDEN * 4;
const HC_SCALE_BYTES: usize = 2 * 4;
const HC_BASE_BYTES: usize = 2 * HC_MULT * 4;

/// One exported cubin as the engine pins it (the export manifest's file, entry, size and sha256;
/// the fnv1a64 of the same bytes).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cubin {
    pub(crate) name: &'static str,
    pub(crate) function: &'static str,
    pub(crate) bytes: u64,
    pub(crate) fnv1a64: u64,
    pub(crate) sha256: &'static str,
}

/// The MEASURED set: the four cubins of export schema hy4f-stage-a-triton/1 (Triton 3.8.0, sm_100a).
pub(crate) const CUBINS_MEASURED: [Cubin; 4] = [
    Cubin {
        name: "ihc_pre_stage1",
        function: "_hy4_ihc_pre_stage1",
        bytes: 36424,
        fnv1a64: 0x2650_8fc2_f194_c36b,
        sha256: "636cbb2ed0fb3308cf80845609c176c0e854afdbfa0ef23c22b702b641f9a335",
    },
    Cubin {
        name: "ihc_pre_stage2",
        function: "_hy4_ihc_pre_stage2",
        bytes: 38840,
        fnv1a64: 0x64c0_bc2b_fce7_0ed8,
        sha256: "3031863c792ef7452342aee813a330fe3e7f035a175ff85e643aa41c7f863c34",
    },
    Cubin {
        name: "ihc_post",
        function: "_hy4_ihc_post_kernel",
        bytes: 21064,
        fnv1a64: 0x5961_65d9_8e63_785c,
        sha256: "94d58eddfcdc51e94c4e56e59fb0f8d6af288a4711c3d20b93189e85b56196bb",
    },
    Cubin {
        name: "sigmoid_mul",
        function: "_fused_sigmoid_mul_kernel",
        bytes: 17816,
        fnv1a64: 0x81b0_2e20_0696_3d39,
        sha256: "c4d9e64012de1f4a4ec66fd91e7bce7e25ef1e24a6aad9c84db0776119a3b6ae",
    },
];

/// The wrapper's named refusals (native/r5_stage_a/stage_a.h); a positive value is a CUresult.
const CODES: [(i32, &str); 9] = [
    (-1, "HY4F_STAGE_A_E_ARGUMENT"),
    (-2, "HY4F_STAGE_A_E_ROWS"),
    (-3, "HY4F_STAGE_A_E_NULL"),
    (-4, "HY4F_STAGE_A_E_ALIGN"),
    (-5, "HY4F_STAGE_A_E_STREAM"),
    (-6, "HY4F_STAGE_A_E_OVERLAP"),
    (-7, "HY4F_STAGE_A_E_FILE"),
    (-8, "HY4F_STAGE_A_E_IMAGE"),
    (-9, "HY4F_STAGE_A_E_KERNEL"),
];

type Raw = *mut c_void;
type Count = unsafe extern "C" fn() -> i32;
type Open = unsafe extern "C" fn(*const c_char, *mut Raw) -> i32;
type Pre = unsafe extern "C" fn(Raw, Raw, Raw, Raw, Raw, Raw, Raw, Raw, Raw, i32) -> i32;
type Post = unsafe extern "C" fn(Raw, Raw, Raw, Raw, Raw, Raw, i32) -> i32;
type Sigmoid = unsafe extern "C" fn(Raw, Raw, Raw, Raw, Raw, i32) -> i32;
type LastError = unsafe extern "C" fn() -> *const c_char;

fn error(message: impl std::fmt::Display) -> Error {
    Error::new(format!("r5-native-stage-a: {message}"))
}

fn code_name(code: i32) -> &'static str {
    match CODES.iter().find(|(c, _)| *c == code) {
        Some((_, name)) => name,
        None if code > 0 => "CUresult",
        None => "unknown status",
    }
}

fn integer(row: &Value, key: &str) -> Result<u64> {
    row[key].as_u64().ok_or_else(|| error(format!("manifest entry without {key}")))
}

/// The group manifest and the cubin files against `pins`: kind, ABI, row bound, exactly the pinned
/// cubins with the pinned identities, and every file a regular file (no symbolic link) of that size,
/// fnv1a64 and sha256. Returns the library identity the manifest records.
fn verify_group(directory: &Path, pins: &[Cubin]) -> Result<Identity> {
    if !directory.is_absolute() || directory.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(error("the group directory must be an absolute path"));
    }
    let manifest: Value = serde_json::from_slice(&std::fs::read(directory.join("manifest.json")).map_err(error)?)
        .map_err(error)?;
    if manifest["kind"] != KIND || manifest["abi"] != ABI || manifest["max_rows"] != MAX_ROWS {
        return Err(error("not a stage A group of this ABI and row bound"));
    }
    let rows = manifest["cubins"].as_object().ok_or_else(|| error("the manifest lists no cubins"))?;
    if rows.len() != pins.len() || pins.iter().any(|p| !rows.contains_key(p.name)) {
        return Err(error("the manifest's cubins are not the pinned set"));
    }
    for pin in pins {
        let row = &rows[pin.name];
        let file = format!("{}.cubin", pin.name);
        if row["file"] != file.as_str()
            || row["function"] != pin.function
            || integer(row, "bytes")? != pin.bytes
            || integer(row, "fnv1a64")? != pin.fnv1a64
            || row["sha256"] != pin.sha256
        {
            return Err(error(format!("the manifest's {} is not the pinned cubin", pin.name)));
        }
        let path = directory.join(&file);
        let info = std::fs::symlink_metadata(&path).map_err(|e| error(format!("{file}: {e}")))?;
        if !info.file_type().is_file() || info.len() != pin.bytes {
            return Err(error(format!("{file} is not a regular file of {} bytes", pin.bytes)));
        }
        let data = std::fs::read(&path).map_err(error)?;
        if data.len() as u64 != pin.bytes
            || crate::forward_device::fnv1a64_bytes(&data) != pin.fnv1a64
            || crate::mtp_head::sha256_hex(&data) != pin.sha256
        {
            return Err(error(format!("{file} is not the pinned cubin")));
        }
    }
    let module = &manifest["modules"][LIBRARY];
    Ok(Identity {
        file: LIBRARY,
        bytes: usize::try_from(integer(module, "bytes")?).map_err(error)?,
        fnv1a64: integer(module, "fnv1a64")?,
    })
}

/// A device operand: its address and byte extent.
#[derive(Clone, Copy, Debug)]
struct Span {
    name: &'static str,
    addr: usize,
    bytes: usize,
}

impl Span {
    fn of(name: &'static str, buf: &DeviceBuf) -> Self {
        Self { name, addr: buf.ptr() as usize, bytes: buf.bytes() }
    }
}

fn overlap(a: &Span, b: &Span) -> bool {
    if a.addr >= b.addr {
        a.addr - b.addr < b.bytes
    } else {
        b.addr - a.addr < a.bytes
    }
}

/// Rows in 1..=MAX_ROWS; every operand's extent exactly its `want`, non-null and 16-byte aligned;
/// every output (the operands from `first_output` on) disjoint from every other operand, except the
/// in-place pair (output, input) when both are the same span. The wrapper repeats all but the
/// extents, which only the buffers know.
fn check(rows: usize, spans: &[Span], want: &[usize], first_output: usize, inplace: Option<(usize, usize)>) -> Result<()> {
    if !(1..=MAX_ROWS).contains(&rows) {
        return Err(error(format!("rows {rows} outside 1..={MAX_ROWS}")));
    }
    for (span, &bytes) in spans.iter().zip(want) {
        if span.bytes != bytes {
            return Err(error(format!("{} holds {} bytes, {rows} rows need {bytes}", span.name, span.bytes)));
        }
        if span.addr == 0 || span.addr % ALIGN != 0 {
            return Err(error(format!("{} is null or not {ALIGN}-byte aligned", span.name)));
        }
    }
    for (o, out) in spans.iter().enumerate().skip(first_output) {
        for (j, other) in spans.iter().enumerate().filter(|&(j, _)| j != o) {
            let same = out.addr == other.addr && out.bytes == other.bytes;
            if overlap(out, other) && !(inplace == Some((o, j)) && same) {
                return Err(error(format!("{} overlaps {}", out.name, other.name)));
            }
        }
    }
    Ok(())
}

/// [x, hc_fn, hc_scale, hc_base, part, y, post]: the outputs from part on.
fn check_pre(spans: &[Span; 7], rows: usize) -> Result<()> {
    let r = rows;
    let want = [r * X_ROW, HC_FN_BYTES, HC_SCALE_BYTES, HC_BASE_BYTES, r * PART_ROW, r * HIDDEN_ROW, r * POST_ROW];
    check(rows, spans, &want, 4, None)
}

/// [output, residual, post, y]: y written, in place on the residual allowed.
fn check_post(spans: &[Span; 4], rows: usize) -> Result<()> {
    let r = rows;
    check(rows, spans, &[r * HIDDEN_ROW, r * X_ROW, r * POST_ROW, r * X_ROW], 3, Some((3, 1)))
}

/// [attn, gate, out]: out written, in place on attn allowed.
fn check_sigmoid(spans: &[Span; 3], rows: usize) -> Result<()> {
    let r = rows;
    check(rows, spans, &[r * GATE_ROW, r * GATE_ROW, r * GATE_ROW], 2, Some((2, 0)))
}

/// The operands of [`StageA::ihc_pre`] (SGLang's `fused_hy4_ihc_pre`, per-token path).
pub(crate) struct PreOperands<'a> {
    /// The residual streams, [rows, 4, 6144] BF16.
    pub(crate) x: &'a DeviceBuf,
    /// The layer's hc_fn, [8, 24576] F32.
    pub(crate) hc_fn: &'a DeviceBuf,
    /// The layer's hc_scale, [2] F32.
    pub(crate) hc_scale: &'a DeviceBuf,
    /// The layer's hc_base, [8] F32.
    pub(crate) hc_base: &'a DeviceBuf,
    /// Stage 1's partial sums, [rows, 24, 9] F32 (workspace).
    pub(crate) part: &'a mut DeviceBuf,
    /// The sublayer input, [rows, 6144] BF16 (written).
    pub(crate) y: &'a mut DeviceBuf,
    /// The post weights, [rows, 4] F32 (written).
    pub(crate) post: &'a mut DeviceBuf,
}

fn raw(buf: &DeviceBuf) -> Raw {
    buf.ptr().cast_mut()
}

/// The stage A kernels of one rank: the library and its loaded modules, bound to the opening
/// thread (the qualified module's actor) and device.
pub(crate) struct StageA {
    module: Module,
    handle: Raw,
    rank: i32,
    pre: Pre,
    post: Post,
    sigmoid: Sigmoid,
    last_error: LastError,
}

impl StageA {
    /// Opens the group directory on the current device: the manifest and the cubins against the
    /// pins, then the library, its ABI and row bound, then the wrapper's own open (the four
    /// modules into the current context).
    pub(crate) fn open(directory: &Path) -> Result<Self> {
        let (library, _set) = verify_set(directory, &CUBIN_SETS)?;
        let rank = current_device_index();
        if !(0..8).contains(&rank) {
            return Err(error("a rank's device must be current"));
        }
        let module = Module::open(directory, library)?;
        macro_rules! symbol {
            ($name:literal, $type:ty) => {
                unsafe { std::mem::transmute::<Raw, $type>(module.symbol($name)?) }
            };
        }
        let abi = symbol!(b"hy4f_stage_a_abi\0", Count);
        let max_rows = symbol!(b"hy4f_stage_a_max_rows\0", Count);
        if unsafe { abi() } != ABI || unsafe { max_rows() } != MAX_ROWS as i32 {
            return Err(error("the library is not of this ABI and row bound"));
        }
        let open = symbol!(b"hy4f_stage_a_open\0", Open);
        let pre = symbol!(b"hy4f_stage_a_ihc_pre\0", Pre);
        let post = symbol!(b"hy4f_stage_a_ihc_post\0", Post);
        let sigmoid = symbol!(b"hy4f_stage_a_sigmoid_mul\0", Sigmoid);
        let last_error = symbol!(b"hy4f_stage_a_last_error\0", LastError);
        let path = directory.to_str().ok_or_else(|| error("the group directory must be UTF-8"))?;
        let path = CString::new(path).map_err(error)?;
        let mut handle = std::ptr::null_mut();
        let code = unsafe { open(path.as_ptr(), &mut handle) };
        if code != 0 || handle.is_null() {
            return Err(error(format!("open returned {code} ({}): {}", code_name(code), diagnostic(last_error))));
        }
        Ok(Self { module, handle, rank, pre, post, sigmoid, last_error })
    }

    fn ready(&self, stream: &Stream) -> Result<()> {
        self.module.check_owner()?;
        if self.rank != current_device_index() || stream.as_raw().is_null() {
            return Err(error("a foreign device or a null stream"));
        }
        Ok(())
    }

    fn status(&self, what: &str, code: i32) -> Result<()> {
        if code == 0 {
            return Ok(());
        }
        Err(error(format!("{what} returned {code} ({}): {}", code_name(code), diagnostic(self.last_error))))
    }

    /// SGLang's `fused_hy4_ihc_pre` on `rows` tokens (stage 1, then stage 2, on `stream`).
    pub(crate) fn ihc_pre(&self, stream: &Stream, io: PreOperands<'_>, rows: usize) -> Result<()> {
        self.ready(stream)?;
        let spans = [
            Span::of("x", io.x),
            Span::of("hc_fn", io.hc_fn),
            Span::of("hc_scale", io.hc_scale),
            Span::of("hc_base", io.hc_base),
            Span::of("part", io.part),
            Span::of("y", io.y),
            Span::of("post", io.post),
        ];
        check_pre(&spans, rows)?;
        let code = unsafe {
            (self.pre)(
                self.handle,
                stream.as_raw(),
                raw(io.x),
                raw(io.hc_fn),
                raw(io.hc_scale),
                raw(io.hc_base),
                io.part.ptr_mut(),
                io.y.ptr_mut(),
                io.post.ptr_mut(),
                rows as i32,
            )
        };
        self.status("iHC pre", code)
    }

    /// SGLang's `fused_hy4_ihc_post`: y [rows, 4, 6144] BF16 = post * output + residual, from the
    /// sublayer output [rows, 6144] BF16, the residual streams [rows, 4, 6144] BF16 and post
    /// [rows, 4] F32. `y` may be a view of the residual's own span (in place).
    pub(crate) fn ihc_post(
        &self,
        stream: &Stream,
        output: &DeviceBuf,
        residual: &DeviceBuf,
        post: &DeviceBuf,
        y: &mut DeviceBuf,
        rows: usize,
    ) -> Result<()> {
        self.ready(stream)?;
        let spans = [Span::of("output", output), Span::of("residual", residual), Span::of("post", post), Span::of("y", y)];
        check_post(&spans, rows)?;
        let code = unsafe {
            (self.post)(self.handle, stream.as_raw(), raw(output), raw(residual), raw(post), y.ptr_mut(), rows as i32)
        };
        self.status("iHC post", code)
    }

    /// SGLang's `fused_sigmoid_mul`: out = attn * sigmoid(gate), all [rows, 16384] BF16, gate
    /// contiguous. `out` may be a view of attn's own span (in place). Launched with PDL.
    pub(crate) fn sigmoid_mul(
        &self,
        stream: &Stream,
        out: &mut DeviceBuf,
        attn: &DeviceBuf,
        gate: &DeviceBuf,
        rows: usize,
    ) -> Result<()> {
        self.ready(stream)?;
        check_sigmoid(&[Span::of("attn", attn), Span::of("gate", gate), Span::of("out", out)], rows)?;
        let code = unsafe { (self.sigmoid)(self.handle, stream.as_raw(), out.ptr_mut(), raw(attn), raw(gate), rows as i32) };
        self.status("sigmoid mul", code)
    }
}

fn diagnostic(get: LastError) -> String {
    let text = unsafe { get() };
    if text.is_null() {
        return "no native diagnostic".into();
    }
    unsafe { CStr::from_ptr(text) }.to_string_lossy().into_owned()
}

/// The RELEASE set: the same four kernels exported with their line tables naming the sources by
/// import path instead of the build host's paths (the release asset; a release asset must not carry
/// host paths). Every section except the debug sections (line tables, embedded PTX text) is
/// byte-identical to [`CUBINS_MEASURED`]'s, so they run the same device code.
pub(crate) const CUBINS_RELEASE: [Cubin; 4] = [
    Cubin {
        name: "ihc_pre_stage1",
        function: "_hy4_ihc_pre_stage1",
        bytes: 36064,
        fnv1a64: 0x83b2_169f_0f16_2365,
        sha256: "7a6f212d1b4080811ae811160eea9fa9fa8ca41fe7460b3d48ef32806ba7c51b",
    },
    Cubin {
        name: "ihc_pre_stage2",
        function: "_hy4_ihc_pre_stage2",
        bytes: 38608,
        fnv1a64: 0x7afb_b53d_4a14_1d93,
        sha256: "2ce4cf3bb18c3cf6570ec5586bf5c1fe51031b233356f7c18d9bbe7350646886",
    },
    Cubin {
        name: "ihc_post",
        function: "_hy4_ihc_post_kernel",
        bytes: 20824,
        fnv1a64: 0x5cd4_dfdd_ea3b_cfa0,
        sha256: "baecf0b862f2d886e1d62409e79dc0bb993981136462e2793a07a87a6abfb80c",
    },
    Cubin {
        name: "sigmoid_mul",
        function: "_fused_sigmoid_mul_kernel",
        bytes: 17584,
        fnv1a64: 0x97f9_fd28_a03d_89eb,
        sha256: "1772413a930de186573b07a138b869c4bff2b6d6441996c8cd3a3952aa4c8051",
    },
];

/// The cubin sets a group may hold; its four files must all be one set's. Two exist because only the
/// line tables changed: the internal stage trees the measured runs and today's leases use hold
/// MEASURED (whose line tables name build-host paths), the release asset holds RELEASE, and the
/// device code of the two is byte-identical. The wrapper (stage_a.c IMAGES) accepts the same sets.
pub(crate) const CUBIN_SETS: [(&str, [Cubin; 4]); 2] = [("MEASURED", CUBINS_MEASURED), ("RELEASE", CUBINS_RELEASE)];

/// [`verify_group`] against each set in turn: the first set the whole group matches, with the library
/// identity; a group matching none (an altered file, or files of two sets) is refused with each
/// set's reason.
fn verify_set<'a>(directory: &Path, sets: &'a [(&'a str, [Cubin; 4])]) -> Result<(Identity, &'a str)> {
    let mut reasons = Vec::new();
    for (name, pins) in sets {
        match verify_group(directory, pins) {
            Ok(identity) => return Ok((identity, name)),
            Err(e) => reasons.push(format!("{name}: {}", e.to_string().trim_start_matches("r5-native-stage-a: "))),
        }
    }
    Err(error(format!("the group is not one pinned cubin set ({})", reasons.join("; "))))
}

// The wrapper's modules are not unloaded on drop: they stay with the rank's context until it exits
// (as the MoE loader's exact cubins do), so a captured graph that names the kernels stays valid.
// The library itself closes with `module`.

#[cfg(test)]
mod tests {
    use super::*;

    const WRAPPER: &str = include_str!("../../native/r5_stage_a/stage_a.c");
    const HEADER: &str = include_str!("../../native/r5_stage_a/stage_a.h");

    fn span(name: &'static str, addr: usize, bytes: usize) -> Span {
        Span { name, addr, bytes }
    }

    const G: usize = 1 << 30;

    fn pre(rows: usize) -> [Span; 7] {
        [
            span("x", G, rows * X_ROW),
            span("hc_fn", 2 * G, HC_FN_BYTES),
            span("hc_scale", 3 * G, 8),
            span("hc_base", 4 * G, 32),
            span("part", 5 * G, rows * 24 * 9 * 4),
            span("y", 6 * G, rows * 6144 * 2),
            span("post", 7 * G, rows * 16),
        ]
    }

    #[test]
    fn extents_follow_the_sglang_shapes() {
        assert_eq!((X_ROW, HIDDEN_ROW, PART_ROW, POST_ROW, GATE_ROW), (49152, 12288, 864, 16, 32768));
        assert_eq!((HC_FN_BYTES, HC_SCALE_BYTES, HC_BASE_BYTES), (8 * 24576 * 4, 8, 32));
        for rows in [1, 2, 63, 64, 1000, MAX_ROWS] {
            check_pre(&pre(rows), rows).unwrap();
            let post = [span("output", G, rows * 12288), span("residual", 2 * G, rows * 49152), span("post", 3 * G, rows * 16),
                        span("y", 4 * G, rows * 49152)];
            check_post(&post, rows).unwrap();
            let gate = [span("attn", G, rows * 32768), span("gate", 2 * G, rows * 32768), span("out", 3 * G, rows * 32768)];
            check_sigmoid(&gate, rows).unwrap();
        }
    }

    #[test]
    fn rows_outside_the_exported_range_are_refused() {
        for rows in [0, MAX_ROWS + 1] {
            assert!(check_pre(&pre(rows), rows).is_err(), "rows {rows}");
        }
        // Buffers of 4,096 rows passed with another row count: the extent check refuses them.
        assert!(check_pre(&pre(MAX_ROWS), 64).is_err());
    }

    #[test]
    fn every_operand_extent_is_exact() {
        for i in 0..7 {
            for delta in [-1isize, 16] {
                let mut spans = pre(3);
                spans[i].bytes = spans[i].bytes.checked_add_signed(delta).unwrap();
                let message = check_pre(&spans, 3).unwrap_err().to_string();
                assert!(message.contains(spans[i].name), "{message}");
            }
        }
        let short_y = [span("output", G, 12288), span("residual", 2 * G, 49152), span("post", 3 * G, 16), span("y", 4 * G, 12288)];
        assert!(check_post(&short_y, 1).is_err(), "y holds four streams, not one");
        let short_gate = [span("attn", G, 32768), span("gate", 2 * G, 16384), span("out", 3 * G, 32768)];
        assert!(check_sigmoid(&short_gate, 1).is_err());
    }

    #[test]
    fn null_and_unaligned_pointers_are_refused() {
        for i in 0..7 {
            for addr in [0, 8, 4 * G + 4] {
                let mut spans = pre(1);
                spans[i].addr = addr;
                assert!(check_pre(&spans, 1).is_err(), "operand {i} at {addr:#x}");
            }
        }
        let gate = [span("attn", G + 2, 32768), span("gate", 2 * G, 32768), span("out", 3 * G, 32768)];
        assert!(check_sigmoid(&gate, 1).is_err());
    }

    #[test]
    fn outputs_overlapping_an_operand_are_refused_except_in_place() {
        // part over the end of x (2 rows: 98,304 bytes), then just past it.
        let mut spans = pre(2);
        spans[4].addr = G + 98304 - 16;
        assert!(check_pre(&spans, 2).is_err());
        spans[4].addr = G + 98304;
        check_pre(&spans, 2).unwrap();
        // y onto post, post inside part: refused; inputs may share memory.
        let mut spans = pre(1);
        spans[5].addr = spans[6].addr;
        assert!(check_pre(&spans, 1).is_err());
        let mut spans = pre(1);
        spans[6].addr = spans[4].addr + 16;
        assert!(check_pre(&spans, 1).is_err());
        let mut spans = pre(1);
        spans[2].addr = spans[3].addr;
        check_pre(&spans, 1).unwrap();

        // Post: y on the residual itself is in place; shifted, or on the sublayer output, refused.
        let post = |y: usize| [span("output", G, 12288), span("residual", 2 * G, 49152), span("post", 3 * G, 16), span("y", y, 49152)];
        check_post(&post(2 * G), 1).unwrap();
        assert!(check_post(&post(2 * G + 16), 1).is_err());
        assert!(check_post(&post(G), 1).is_err());
        assert!(check_post(&post(3 * G - 16), 1).is_err());

        // Sigmoid: out on attn itself is in place; on the gate, or shifted, refused.
        let gate = |out: usize| [span("attn", G, 32768), span("gate", 2 * G, 32768), span("out", out, 32768)];
        check_sigmoid(&gate(G), 1).unwrap();
        assert!(check_sigmoid(&gate(2 * G), 1).is_err());
        assert!(check_sigmoid(&gate(G + 32), 1).is_err());
    }

    /// A group directory of fixture "cubins" and the pins of those bytes.
    struct Fixture {
        directory: std::path::PathBuf,
        pins: Vec<Cubin>,
        manifest: Value,
    }

    impl Fixture {
        fn new(tag: &str) -> Self {
            let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
            let directory = std::env::temp_dir().join(format!("hy4f-stage-a-{tag}-{}-{unique}", std::process::id()));
            std::fs::create_dir(&directory).unwrap();
            let mut pins = Vec::new();
            let mut rows = serde_json::Map::new();
            for (i, real) in CUBINS_MEASURED.iter().enumerate() {
                let data = format!("fixture image {i} of {}, never loaded", real.name).into_bytes();
                std::fs::write(directory.join(format!("{}.cubin", real.name)), &data).unwrap();
                let sha256: &'static str = Box::leak(crate::mtp_head::sha256_hex(&data).into_boxed_str());
                let pin = Cubin { bytes: data.len() as u64, fnv1a64: crate::forward_device::fnv1a64_bytes(&data), sha256, ..*real };
                rows.insert(real.name.into(), serde_json::json!({"file": format!("{}.cubin", real.name), "function": real.function,
                    "bytes": pin.bytes, "fnv1a64": pin.fnv1a64, "sha256": pin.sha256}));
                pins.push(pin);
            }
            let mut modules = serde_json::Map::new();
            modules.insert(LIBRARY.into(), serde_json::json!({"bytes": 11, "fnv1a64": 7, "sha256": "0".repeat(64)}));
            let manifest = serde_json::json!({"kind": KIND, "abi": ABI, "max_rows": MAX_ROWS, "cubins": rows, "modules": modules});
            let fixture = Self { directory, pins, manifest };
            fixture.write(&fixture.manifest);
            fixture
        }

        fn write(&self, manifest: &Value) {
            std::fs::write(self.directory.join("manifest.json"), serde_json::to_vec(manifest).unwrap()).unwrap();
        }

        fn verify(&self) -> Result<Identity> {
            verify_group(&self.directory, &self.pins)
        }

        fn refusal(&self) -> String {
            match self.verify() {
                Ok(_) => panic!("the group was accepted"),
                Err(e) => e.to_string(),
            }
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            // Only the files this fixture wrote, then its own directory.
            for pin in &CUBINS_MEASURED {
                let _ = std::fs::remove_file(self.directory.join(format!("{}.cubin", pin.name)));
            }
            let _ = std::fs::remove_file(self.directory.join("manifest.json"));
            let _ = std::fs::remove_file(self.directory.join("linked.cubin"));
            let _ = std::fs::remove_dir(&self.directory);
        }
    }

    #[test]
    fn the_group_files_must_be_the_pinned_cubins() {
        let f = Fixture::new("files");
        let identity = f.verify().unwrap();
        assert_eq!((identity.file, identity.bytes, identity.fnv1a64), (LIBRARY, 11, 7));

        // One byte changed, same size: refused by the hashes.
        let path = f.directory.join("ihc_post.cubin");
        let good = std::fs::read(&path).unwrap();
        let mut bad = good.clone();
        bad[3] ^= 1;
        std::fs::write(&path, &bad).unwrap();
        assert!(f.refusal().contains("ihc_post.cubin is not the pinned cubin"));
        // One byte short: refused by the size.
        std::fs::write(&path, &good[..good.len() - 1]).unwrap();
        assert!(f.refusal().contains("not a regular file"));
        std::fs::write(&path, &good).unwrap();
        f.verify().unwrap();

        // A missing file, then a symbolic link to the right bytes: refused.
        let path = f.directory.join("sigmoid_mul.cubin");
        let data = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(f.refusal().contains("sigmoid_mul.cubin"));
        let linked = f.directory.join("linked.cubin");
        std::fs::write(&linked, &data).unwrap();
        std::os::unix::fs::symlink(&linked, &path).unwrap();
        assert!(f.verify().is_err());
        std::fs::remove_file(&path).unwrap();
        std::fs::write(&path, &data).unwrap();
        f.verify().unwrap();

        // The engine's own sets refuse the fixture bytes.
        assert!(verify_set(&f.directory, &CUBIN_SETS).is_err());
        // A relative directory is refused before anything is read.
        assert!(verify_group(Path::new("relative/stage-a"), &f.pins).is_err());
    }

    #[test]
    fn the_manifest_must_name_the_pinned_cubins() {
        let f = Fixture::new("manifest");
        f.verify().unwrap();
        type Mutation = (&'static str, fn(&mut Value));
        let mutations: [Mutation; 9] = [
            ("kind", |m| m["kind"] = "HY4F_SGLANG_ROUTER_AOT".into()),
            ("abi", |m| m["abi"] = 2.into()),
            ("row bound", |m| m["max_rows"] = 2048.into()),
            ("bytes", |m| m["cubins"]["ihc_pre_stage1"]["bytes"] = 1.into()),
            ("fnv1a64", |m| m["cubins"]["ihc_pre_stage2"]["fnv1a64"] = 1.into()),
            ("sha256", |m| m["cubins"]["sigmoid_mul"]["sha256"] = "0".repeat(64).into()),
            ("function", |m| m["cubins"]["ihc_post"]["function"] = "_hy4_ihc_post_pre_kernel".into()),
            ("missing cubin", |m| {
                m["cubins"].as_object_mut().unwrap().remove("ihc_post");
            }),
            ("missing library", |m| {
                m["modules"].as_object_mut().unwrap().remove(LIBRARY);
            }),
        ];
        for (what, mutate) in mutations {
            let mut manifest = f.manifest.clone();
            mutate(&mut manifest);
            f.write(&manifest);
            assert!(f.verify().is_err(), "a manifest with a wrong {what} was accepted");
        }
        let mut manifest = f.manifest.clone();
        manifest["cubins"]["extra"] = manifest["cubins"]["ihc_post"].clone();
        f.write(&manifest);
        assert!(f.verify().is_err(), "an extra cubin was accepted");
        std::fs::remove_file(f.directory.join("manifest.json")).unwrap();
        assert!(f.verify().is_err(), "a group without manifest.json was accepted");
    }

    /// Fixture images of the four kernels under a set label.
    fn fixture_images(label: &str) -> Vec<Vec<u8>> {
        CUBINS_MEASURED
            .iter()
            .enumerate()
            .map(|(i, real)| format!("fixture image {i} of {}, set {label}, never loaded", real.name).into_bytes())
            .collect()
    }

    /// The pins of `images` (names and functions the engine's).
    fn pins_of(images: &[Vec<u8>]) -> [Cubin; 4] {
        let mut pins = CUBINS_MEASURED;
        for (pin, data) in pins.iter_mut().zip(images) {
            pin.bytes = data.len() as u64;
            pin.fnv1a64 = crate::forward_device::fnv1a64_bytes(data);
            pin.sha256 = Box::leak(crate::mtp_head::sha256_hex(data).into_boxed_str());
        }
        pins
    }

    impl Fixture {
        /// The group's four files are `images`, and its manifest describes them as `rows`.
        fn install(&self, images: &[Vec<u8>], rows: &[Cubin; 4]) {
            let mut manifest = self.manifest.clone();
            for ((pin, data), row) in CUBINS_MEASURED.iter().zip(images).zip(rows) {
                std::fs::write(self.directory.join(format!("{}.cubin", pin.name)), data).unwrap();
                manifest["cubins"][pin.name] = serde_json::json!({"file": format!("{}.cubin", pin.name),
                    "function": pin.function, "bytes": row.bytes, "fnv1a64": row.fnv1a64, "sha256": row.sha256});
            }
            self.write(&manifest);
        }
    }

    /// Both sets are accepted, each as itself; a third set (one byte altered, its manifest describing
    /// the altered bytes) and a group mixing the two sets are refused. Fixture sets stand in for
    /// MEASURED and RELEASE (the real images are build outputs, not repository files; the ignored test
    /// below takes a built group).
    #[test]
    fn each_cubin_set_is_accepted_and_no_other() {
        let f = Fixture::new("sets");
        let (measured, release) = (fixture_images("measured"), fixture_images("release"));
        let sets = [("MEASURED", pins_of(&measured)), ("RELEASE", pins_of(&release))];
        f.install(&measured, &sets[0].1);
        assert_eq!(verify_set(&f.directory, &sets).unwrap().1, "MEASURED");
        f.install(&release, &sets[1].1);
        assert_eq!(verify_set(&f.directory, &sets).unwrap().1, "RELEASE");

        let mut altered = release.clone();
        altered[3][5] ^= 1;
        f.install(&altered, &pins_of(&altered));
        let refusal = match verify_set(&f.directory, &sets) {
            Ok((_, set)) => panic!("an altered set was accepted as {set}"),
            Err(e) => e.to_string(),
        };
        assert!(refusal.contains("not one pinned cubin set") && refusal.contains("MEASURED:") && refusal.contains("RELEASE:"),
                "{refusal}");

        let mut mixed = measured.clone();
        mixed[3] = release[3].clone();
        let mut rows = sets[0].1;
        rows[3] = sets[1].1[3];
        f.install(&mixed, &rows);
        assert!(verify_set(&f.directory, &sets).is_err(), "a group mixing the two sets was accepted");

        f.install(&measured, &sets[0].1);
        assert_eq!(verify_set(&f.directory, &sets).unwrap().1, "MEASURED");
    }

    /// The engine's two sets name the same kernels in the same order and differ in every image.
    #[test]
    fn the_two_cubin_sets_differ_only_in_their_images() {
        assert_eq!(CUBIN_SETS.map(|(set, _)| set), ["MEASURED", "RELEASE"]);
        for (m, r) in CUBINS_MEASURED.iter().zip(&CUBINS_RELEASE) {
            assert_eq!((m.name, m.function), (r.name, r.function));
            assert!(m.bytes != r.bytes && m.fnv1a64 != r.fnv1a64 && m.sha256 != r.sha256, "{}", m.name);
            for pin in [m, r] {
                assert!(pin.sha256.len() == 64 && pin.sha256.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
            }
        }
    }

    /// A built or assembled group (build-stage-a-group.py's OUT, or `<tree>/hy4f/stage-a`) passes the
    /// engine's own pins as one of its sets (HY4F_STAGE_A_SET, when set, names the set expected);
    /// nothing is opened or loaded.
    #[test]
    #[ignore = "needs a built group: HY4F_STAGE_A_GROUP=<absolute directory>"]
    fn a_built_group_passes_the_engine_pins() {
        let directory = std::env::var("HY4F_STAGE_A_GROUP").expect("HY4F_STAGE_A_GROUP names the group directory");
        let (identity, set) = verify_set(Path::new(&directory), &CUBIN_SETS).unwrap_or_else(|e| panic!("{e}"));
        eprintln!("stage-a group {directory}: the {set} cubin set");
        if let Ok(want) = std::env::var("HY4F_STAGE_A_SET") {
            assert_eq!(set, want, "the group holds the {set} set");
        }
        let library = std::fs::read(Path::new(&directory).join(LIBRARY)).unwrap();
        assert_eq!((identity.bytes, identity.fnv1a64), (library.len(), crate::forward_device::fnv1a64_bytes(&library)));
    }

    /// The wrapper's tables (stage_a.c PINS and both IMAGES sets) and constants (stage_a.h) are the
    /// engine's.
    #[test]
    fn the_wrapper_pins_and_codes_are_the_engines() {
        let fields = |line: &str| -> Vec<String> {
            line.trim_start_matches('{').trim_end_matches("},").split(", ").map(|f| f.trim_matches('"').to_owned()).collect()
        };
        let mut pins = Vec::new();
        let mut images: Vec<(String, Vec<Vec<String>>)> = Vec::new();
        for line in WRAPPER.lines().map(str::trim) {
            if let Some(set) = line.strip_prefix('[').and_then(|l| l.strip_suffix("] = {")) {
                images.push((set.to_owned(), Vec::new()));
            } else if line.starts_with("{\"") && line.contains(".cubin\"") {
                let row = fields(line);
                match row.len() {
                    7 => pins.push(row),
                    3 => images.last_mut().expect("an image row outside a set").1.push(row),
                    n => panic!("a wrapper row of {n} fields: {line}"),
                }
            }
        }
        assert_eq!(pins.len(), CUBINS_MEASURED.len());
        for (row, pin) in pins.iter().zip(&CUBINS_MEASURED) {
            assert_eq!(row[0], format!("{}.cubin", pin.name));
            assert_eq!(row[1], pin.function);
        }
        assert_eq!(images.iter().map(|(set, _)| set.as_str()).collect::<Vec<_>>(), CUBIN_SETS.map(|(set, _)| set));
        for ((_, rows), (set, cubins)) in images.iter().zip(&CUBIN_SETS) {
            assert_eq!(rows.len(), cubins.len(), "{set}");
            for (row, pin) in rows.iter().zip(cubins) {
                assert_eq!(row[0], format!("{}.cubin", pin.name), "{set}");
                assert_eq!(row[1].parse::<u64>().unwrap(), pin.bytes, "{set} {}", pin.name);
                let fnv = u64::from_str_radix(row[2].trim_start_matches("0x").trim_end_matches("ULL"), 16).unwrap();
                assert_eq!(fnv, pin.fnv1a64, "{set} {}", pin.name);
            }
        }
        let define = |name: &str| -> i64 {
            let line = HEADER.lines().find(|l| l.starts_with(&format!("#define {name} "))).unwrap();
            line.rsplit(' ').next().unwrap().parse().unwrap()
        };
        assert_eq!(define("HY4F_STAGE_A_ABI"), i64::from(ABI));
        assert_eq!(define("HY4F_STAGE_A_MAX_ROWS"), MAX_ROWS as i64);
        assert_eq!(define("HY4F_STAGE_A_HC_MULT"), HC_MULT as i64);
        assert_eq!(define("HY4F_STAGE_A_HIDDEN"), HIDDEN as i64);
        assert_eq!(define("HY4F_STAGE_A_NSPLIT"), NSPLIT as i64);
        assert_eq!(define("HY4F_STAGE_A_PART_STRIDE"), PART_STRIDE as i64);
        assert_eq!(define("HY4F_STAGE_A_GATE_WIDTH"), GATE_WIDTH as i64);
        for (code, name) in CODES {
            assert!(HEADER.contains(&format!("{name} = {code},")), "{name} is not {code} in stage_a.h");
            assert_eq!(code_name(code), name);
        }
        assert_eq!(code_name(700), "CUresult");
        assert!(crate::serve_launch::KERNEL_GROUPS.contains(&GROUP));
    }
}
