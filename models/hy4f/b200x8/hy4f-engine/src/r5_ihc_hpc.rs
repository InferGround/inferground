//! Hy4f's hpc iHC kernel group (`inferground-kernels/hy4f/ihc`): hpc-ops' CUDA iHC (`src/iHC/iHC.cu`
//! of the pinned commit, compiled unchanged) behind the extern "C" host shell
//! `native/r5_ihc_hpc/ihc_hpc.cc`, as `libhy4f_ihc_hpc.so` (scripts/hy4f/build-ihc-hpc.py).
//!
//! The forward uses it only with `[scheduler] ihc_hpc` on (off by default): the layer-0 pre on
//! hpc-ops' pre, every later post-then-pre pair on its fused post_pre (one fixed two-stage path for
//! every row count, so a row's arithmetic never depends on the step's rows), and the head on its
//! head entry. Its numbers are not the stage A kernels' (another reduction order), so the switch
//! changes the outputs; with it off nothing here is opened.
//!
//! The loader checks the group manifest (kind, ABI, row bound, shape, the fixed post_pre path and
//! its scratch) and the library file (regular file of the recorded size, sha256 and fnv1a64), then
//! opens the library through the qualified loader with that identity and checks its ABI, row bound
//! and scratch size again from the library itself.
use crate::r4_qualified_library::{Identity, Module};
use crate::{Error, Result};
use hy4f_kernels::host::{current_device_index, DeviceBuf, Stream};
use serde_json::Value;
use std::ffi::{c_char, c_void, CStr};
use std::path::{Component, Path};

/// The group's directory under `inferground-kernels/hy4f/` (`serve_launch::IHC_GROUP`).
pub(crate) const GROUP: &str = "ihc";
const KIND: &str = "HY4F_IHC_HPC";
const LIBRARY: &str = "libhy4f_ihc_hpc.so";
const ABI: i32 = 1;
/// The row bound of every entry (T in 1..=4096).
pub(crate) const MAX_ROWS: usize = 4096;
const HC_MULT: usize = 4;
const HIDDEN: usize = crate::hy4f_contract::HIDDEN;
/// post_pre's scratch: 3 chunks of 2 x 4 dot products and one square sum per row.
pub(crate) const SCRATCH_ROW_FLOATS: usize = 27;
/// Every operand is passed 16-byte aligned (the vector operands need it; the scalar ones need 4).
const ALIGN: usize = 16;

/// Hy4f's numbers (`crate::hy4f_contract`): the norm's epsilon, the gates' epsilon and the post
/// gates' magnitude, as the f32 the entries take.
const NORM_EPS: f32 = crate::hy4f_contract::RMS_NORM_EPS as f32;
const HC_EPS: f32 = crate::hy4f_contract::HC_EPS as f32;
const MAGNITUDE: f32 = crate::hy4f_contract::HC_MAGNITUDE as f32;
/// Programmatic dependent launch, hpc-ops' own default and the measured form.
const USE_PDL: i32 = 1;

const X_ROW: usize = HC_MULT * HIDDEN * 2;
const HIDDEN_ROW: usize = HIDDEN * 2;
const POST_ROW: usize = HC_MULT * 4;
const SCRATCH_ROW: usize = SCRATCH_ROW_FLOATS * 4;
const HC_FN_BYTES: usize = 2 * HC_MULT * HC_MULT * HIDDEN * 4;
const HC_SCALE_BYTES: usize = 2 * 4;
const HC_BASE_BYTES: usize = 2 * HC_MULT * 4;
const HEAD_FN_BYTES: usize = HC_MULT * HC_MULT * HIDDEN * 4;
const HEAD_SCALE_BYTES: usize = 4;
const HEAD_BASE_BYTES: usize = HC_MULT * 4;

/// The shell's named refusals (native/r5_ihc_hpc/ihc_hpc.h); a positive value is a cudaError_t.
const CODES: [(i32, &str); 7] = [
    (-1, "HY4F_IHC_HPC_E_ARGUMENT"),
    (-2, "HY4F_IHC_HPC_E_ROWS"),
    (-3, "HY4F_IHC_HPC_E_NULL"),
    (-4, "HY4F_IHC_HPC_E_ALIGN"),
    (-5, "HY4F_IHC_HPC_E_STREAM"),
    (-6, "HY4F_IHC_HPC_E_OVERLAP"),
    (-7, "HY4F_IHC_HPC_E_PENDING"),
];

type Raw = *mut c_void;
type Count = unsafe extern "C" fn() -> i32;
type ScratchBytes = unsafe extern "C" fn(i32) -> usize;
type Pre = unsafe extern "C" fn(Raw, Raw, Raw, Raw, Raw, Raw, Raw, i32, f32, f32, f32, i32) -> i32;
type PostPre =
    unsafe extern "C" fn(Raw, Raw, Raw, Raw, Raw, Raw, Raw, Raw, Raw, Raw, Raw, i32, f32, f32, f32, i32) -> i32;
type Head = unsafe extern "C" fn(Raw, Raw, Raw, Raw, Raw, Raw, i32, f32, f32, i32) -> i32;
type LastError = unsafe extern "C" fn() -> *const c_char;

fn error(message: impl std::fmt::Display) -> Error {
    Error::new(format!("r5-ihc-hpc: {message}"))
}

fn code_name(code: i32) -> &'static str {
    match CODES.iter().find(|(c, _)| *c == code) {
        Some((_, name)) => name,
        None if code > 0 => "cudaError_t",
        None => "unknown status",
    }
}

fn integer(row: &Value, key: &str) -> Result<u64> {
    row[key].as_u64().ok_or_else(|| error(format!("manifest entry without {key}")))
}

/// The group manifest and the library file: kind, ABI, row bound, shape, the fixed two-stage
/// post_pre with its scratch, and the library a regular file (no symbolic link) of the recorded
/// size, sha256 and fnv1a64. Returns the library identity. Reads files only (nothing is opened).
pub(crate) fn verify_group(directory: &Path) -> Result<Identity> {
    if !directory.is_absolute() || directory.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(error("the group directory must be an absolute path"));
    }
    let manifest: Value = serde_json::from_slice(&std::fs::read(directory.join("manifest.json")).map_err(error)?)
        .map_err(error)?;
    if manifest["kind"] != KIND
        || manifest["abi"] != ABI
        || manifest["max_rows"] != MAX_ROWS
        || manifest["hc_mult"] != HC_MULT
        || manifest["hidden"] != HIDDEN
    {
        return Err(error("not an hpc iHC group of this ABI, row bound and shape"));
    }
    if manifest["post_pre"]["path"] != "two-stage" || manifest["post_pre"]["scratch_row_floats"] != SCRATCH_ROW_FLOATS {
        return Err(error("the group's post_pre is not the fixed two-stage path"));
    }
    let row = &manifest["modules"][LIBRARY];
    if row["file"] != LIBRARY {
        return Err(error(format!("the manifest names no {LIBRARY}")));
    }
    let bytes = integer(row, "bytes")?;
    let fnv1a64 = integer(row, "fnv1a64")?;
    let sha256 = row["sha256"].as_str().ok_or_else(|| error("manifest entry without sha256"))?;
    let path = directory.join(LIBRARY);
    let info = std::fs::symlink_metadata(&path).map_err(|e| error(format!("{LIBRARY}: {e}")))?;
    if !info.file_type().is_file() || info.len() != bytes {
        return Err(error(format!("{LIBRARY} is not a regular file of {bytes} bytes")));
    }
    let data = std::fs::read(&path).map_err(error)?;
    if data.len() as u64 != bytes
        || crate::forward_device::fnv1a64_bytes(&data) != fnv1a64
        || crate::mtp_head::sha256_hex(&data) != sha256
    {
        return Err(error(format!("{LIBRARY} is not the library the manifest records")));
    }
    Ok(Identity { file: LIBRARY, bytes: usize::try_from(bytes).map_err(error)?, fnv1a64 })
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
/// in-place pairs (output, input) when both are the same span. The shell repeats all but the
/// extents, which only the buffers know.
fn check(rows: usize, spans: &[Span], want: &[usize], first_output: usize, inplace: &[(usize, usize)]) -> Result<()> {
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
            if overlap(out, other) && !(inplace.contains(&(o, j)) && same) {
                return Err(error(format!("{} overlaps {}", out.name, other.name)));
            }
        }
    }
    Ok(())
}

/// [x, hc_fn, hc_scale, hc_base, y, post]: y and post written.
fn check_pre(spans: &[Span; 6], rows: usize) -> Result<()> {
    let r = rows;
    check(rows, spans, &[r * X_ROW, HC_FN_BYTES, HC_SCALE_BYTES, HC_BASE_BYTES, r * HIDDEN_ROW, r * POST_ROW], 4, &[])
}

/// [xa, residual, post_in, hc_fn, hc_scale, hc_base, scratch, y, z, post_out]: scratch, y, z and
/// post_out written; y in place on the residual allowed (post_out on post_in is allowed by the shell,
/// but the forward never asks for it: the two sets' post weights are separate buffers).
fn check_post_pre(spans: &[Span; 10], rows: usize) -> Result<()> {
    let r = rows;
    let want = [
        r * HIDDEN_ROW,
        r * X_ROW,
        r * POST_ROW,
        HC_FN_BYTES,
        HC_SCALE_BYTES,
        HC_BASE_BYTES,
        r * SCRATCH_ROW,
        r * X_ROW,
        r * HIDDEN_ROW,
        r * POST_ROW,
    ];
    check(rows, spans, &want, 6, &[(7, 1)])
}

/// [x, hc_fn, hc_scale, hc_base, out]: out written.
fn check_head(spans: &[Span; 5], rows: usize) -> Result<()> {
    let r = rows;
    check(rows, spans, &[r * X_ROW, HEAD_FN_BYTES, HEAD_SCALE_BYTES, HEAD_BASE_BYTES, r * HIDDEN_ROW], 4, &[])
}

/// One iHC weight set on the device: hc_fn, hc_scale, hc_base.
pub(crate) type Set<'a> = (&'a DeviceBuf, &'a DeviceBuf, &'a DeviceBuf);

fn raw(buf: &DeviceBuf) -> Raw {
    buf.ptr().cast_mut()
}

/// The hpc iHC of one rank: the library, bound to the opening thread (the qualified module's actor)
/// and device. The shell keeps no state: every call launches on the stream it is given.
pub(crate) struct IhcHpc {
    module: Module,
    rank: i32,
    pre: Pre,
    post_pre: PostPre,
    head: Head,
    last_error: LastError,
}

impl IhcHpc {
    /// Opens the group directory on the current device: the manifest and the library against it,
    /// then the library's ABI, row bound and scratch size.
    pub(crate) fn open(directory: &Path) -> Result<Self> {
        let library = verify_group(directory)?;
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
        let abi = symbol!(b"hy4f_ihc_hpc_abi\0", Count);
        let max_rows = symbol!(b"hy4f_ihc_hpc_max_rows\0", Count);
        let scratch = symbol!(b"hy4f_ihc_hpc_post_pre_scratch_bytes\0", ScratchBytes);
        if unsafe { abi() } != ABI
            || unsafe { max_rows() } != MAX_ROWS as i32
            || unsafe { scratch(1) } != SCRATCH_ROW
            || unsafe { scratch(MAX_ROWS as i32) } != MAX_ROWS * SCRATCH_ROW
        {
            return Err(error("the library is not of this ABI, row bound and scratch"));
        }
        let pre = symbol!(b"hy4f_ihc_hpc_pre\0", Pre);
        let post_pre = symbol!(b"hy4f_ihc_hpc_post_pre\0", PostPre);
        let head = symbol!(b"hy4f_ihc_hpc_head\0", Head);
        let last_error = symbol!(b"hy4f_ihc_hpc_last_error\0", LastError);
        Ok(Self { module, rank, pre, post_pre, head, last_error })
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

    /// hpc-ops' `fuse_ihc_pre_async`: y [rows, 6144] BF16 (the sublayer input) and post [rows, 4]
    /// F32 from the residual streams x [rows, 4, 6144] BF16 and one pre set.
    pub(crate) fn pre(
        &self,
        stream: &Stream,
        x: &DeviceBuf,
        (hc_fn, hc_scale, hc_base): Set<'_>,
        y: &mut DeviceBuf,
        post: &mut DeviceBuf,
        rows: usize,
    ) -> Result<()> {
        self.ready(stream)?;
        let spans = [
            Span::of("x", x),
            Span::of("hc_fn", hc_fn),
            Span::of("hc_scale", hc_scale),
            Span::of("hc_base", hc_base),
            Span::of("y", y),
            Span::of("post", post),
        ];
        check_pre(&spans, rows)?;
        let code = unsafe {
            (self.pre)(
                stream.as_raw(),
                raw(x),
                raw(hc_fn),
                raw(hc_scale),
                raw(hc_base),
                y.ptr_mut(),
                post.ptr_mut(),
                rows as i32,
                NORM_EPS,
                HC_EPS,
                MAGNITUDE,
                USE_PDL,
            )
        };
        self.status("iHC pre", code)
    }

    /// hpc-ops' `fuse_ihc_post_pre_async`, two-stage path: the residual streams become
    /// post_in * xa + residual in place (xa the sublayer output [rows, 6144] BF16, post_in the
    /// previous set's post weights), then the next set's pre of them: z [rows, 6144] BF16 and
    /// post_out [rows, 4] F32. `residual` is read and written (in place).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn post_pre(
        &self,
        stream: &Stream,
        xa: &DeviceBuf,
        residual: &mut DeviceBuf,
        post_in: &DeviceBuf,
        (hc_fn, hc_scale, hc_base): Set<'_>,
        scratch: &mut DeviceBuf,
        z: &mut DeviceBuf,
        post_out: &mut DeviceBuf,
        rows: usize,
    ) -> Result<()> {
        self.ready(stream)?;
        let spans = [
            Span::of("xa", xa),
            Span::of("residual", residual),
            Span::of("post_in", post_in),
            Span::of("hc_fn", hc_fn),
            Span::of("hc_scale", hc_scale),
            Span::of("hc_base", hc_base),
            Span::of("scratch", scratch),
            Span::of("y", residual),
            Span::of("z", z),
            Span::of("post_out", post_out),
        ];
        check_post_pre(&spans, rows)?;
        let y = residual.ptr_mut();
        let code = unsafe {
            (self.post_pre)(
                stream.as_raw(),
                raw(xa),
                y,
                raw(post_in),
                raw(hc_fn),
                raw(hc_scale),
                raw(hc_base),
                scratch.ptr_mut(),
                y,
                z.ptr_mut(),
                post_out.ptr_mut(),
                rows as i32,
                NORM_EPS,
                HC_EPS,
                MAGNITUDE,
                USE_PDL,
            )
        };
        self.status("iHC post_pre", code)
    }

    /// hpc-ops' `fuse_ihc_head_async`: out [rows, 6144] BF16 from the residual streams x and the
    /// head set (hc_fn [4, 24576], hc_scale [1], hc_base [4] F32).
    pub(crate) fn head(
        &self,
        stream: &Stream,
        x: &DeviceBuf,
        (hc_fn, hc_scale, hc_base): Set<'_>,
        out: &mut DeviceBuf,
        rows: usize,
    ) -> Result<()> {
        self.ready(stream)?;
        let spans = [
            Span::of("x", x),
            Span::of("hc_fn", hc_fn),
            Span::of("hc_scale", hc_scale),
            Span::of("hc_base", hc_base),
            Span::of("out", out),
        ];
        check_head(&spans, rows)?;
        let code = unsafe {
            (self.head)(
                stream.as_raw(),
                raw(x),
                raw(hc_fn),
                raw(hc_scale),
                raw(hc_base),
                out.ptr_mut(),
                rows as i32,
                NORM_EPS,
                HC_EPS,
                USE_PDL,
            )
        };
        self.status("iHC head", code)
    }
}

fn diagnostic(get: LastError) -> String {
    let text = unsafe { get() };
    if text.is_null() {
        return "no native diagnostic".into();
    }
    unsafe { CStr::from_ptr(text) }.to_string_lossy().into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADER: &str = include_str!("../../native/r5_ihc_hpc/ihc_hpc.h");
    const G: usize = 1 << 30;

    fn span(name: &'static str, addr: usize, bytes: usize) -> Span {
        Span { name, addr, bytes }
    }

    fn post_pre(rows: usize) -> [Span; 10] {
        [
            span("xa", G, rows * HIDDEN_ROW),
            span("residual", 2 * G, rows * X_ROW),
            span("post_in", 3 * G, rows * POST_ROW),
            span("hc_fn", 4 * G, HC_FN_BYTES),
            span("hc_scale", 5 * G, 8),
            span("hc_base", 6 * G, 32),
            span("scratch", 7 * G, rows * 108),
            span("y", 2 * G, rows * X_ROW),
            span("z", 8 * G, rows * HIDDEN_ROW),
            span("post_out", 9 * G, rows * POST_ROW),
        ]
    }

    #[test]
    fn the_constants_are_the_headers_and_hy4s() {
        for (name, value) in [
            ("HY4F_IHC_HPC_ABI", ABI as usize),
            ("HY4F_IHC_HPC_MAX_ROWS", MAX_ROWS),
            ("HY4F_IHC_HPC_HC_MULT", HC_MULT),
            ("HY4F_IHC_HPC_HIDDEN", HIDDEN),
            ("HY4F_IHC_HPC_POST_PRE_CHUNKS", 3),
        ] {
            assert!(HEADER.contains(&format!("#define {name} {value}\n")), "{name}");
        }
        for (code, name) in CODES {
            assert!(HEADER.contains(&format!("{name} = {code},")), "{name}");
        }
        assert_eq!(SCRATCH_ROW_FLOATS, 3 * (2 * HC_MULT + 1));
        assert_eq!((NORM_EPS, HC_EPS, MAGNITUDE, USE_PDL), (1e-5, 1e-6, 2.0, 1));
        assert_eq!((HEAD_FN_BYTES, HEAD_SCALE_BYTES, HEAD_BASE_BYTES), (4 * crate::hy4f_contract::HC_DIM * 4, 4, 16));
    }

    #[test]
    fn extents_follow_the_shapes_and_y_may_be_the_residual() {
        for rows in [1, 6, 48, 192, 2240, MAX_ROWS] {
            check_post_pre(&post_pre(rows), rows).unwrap();
            let pre = [span("x", G, rows * X_ROW), span("hc_fn", 2 * G, HC_FN_BYTES), span("hc_scale", 3 * G, 8),
                       span("hc_base", 4 * G, 32), span("y", 5 * G, rows * HIDDEN_ROW), span("post", 6 * G, rows * 16)];
            check_pre(&pre, rows).unwrap();
            let head = [span("x", G, rows * X_ROW), span("hc_fn", 2 * G, HEAD_FN_BYTES), span("hc_scale", 3 * G, 4),
                        span("hc_base", 4 * G, 16), span("out", 5 * G, rows * HIDDEN_ROW)];
            check_head(&head, rows).unwrap();
        }
        for rows in [0, MAX_ROWS + 1] {
            assert!(check_post_pre(&post_pre(rows), rows).is_err(), "rows {rows}");
        }
    }

    #[test]
    fn every_extent_is_exact_and_outputs_overlap_nothing_else() {
        for i in 0..10 {
            let mut spans = post_pre(3);
            spans[i].bytes += 16;
            if i == 1 || i == 7 {
                // Changing one side of the in-place pair breaks both the extent and the pair.
                assert!(check_post_pre(&spans, 3).is_err());
                continue;
            }
            let message = check_post_pre(&spans, 3).unwrap_err().to_string();
            assert!(message.contains(spans[i].name), "{message}");
        }
        // z on the sublayer output, post_out on post_in, scratch on the residual: refused.
        for (o, j) in [(8, 0), (9, 2), (6, 1)] {
            let mut spans = post_pre(3);
            spans[o].addr = spans[j].addr;
            assert!(check_post_pre(&spans, 3).unwrap_err().to_string().contains("overlaps"), "{o} on {j}");
        }
        // Misaligned operand.
        let mut spans = post_pre(3);
        spans[4].addr += 4;
        assert!(check_post_pre(&spans, 3).unwrap_err().to_string().contains("aligned"));
    }

    fn group(dir: &Path, library: &[u8], edit: impl Fn(&mut Value)) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join(LIBRARY), library).unwrap();
        let mut m = serde_json::json!({
            "kind": KIND, "abi": 1, "max_rows": 4096, "hc_mult": 4, "hidden": HIDDEN,
            "post_pre": {"path": "two-stage", "scratch_row_floats": 27},
            "modules": {LIBRARY: {"file": LIBRARY, "bytes": library.len(),
                                  "fnv1a64": crate::forward_device::fnv1a64_bytes(library),
                                  "sha256": crate::mtp_head::sha256_hex(library)}},
        });
        edit(&mut m);
        std::fs::write(dir.join("manifest.json"), serde_json::to_vec(&m).unwrap()).unwrap();
    }

    #[test]
    fn the_group_check_refuses_another_kind_path_or_library() {
        let root = std::env::temp_dir().join(format!("r5-ihc-hpc-{}", std::process::id()));
        let lib = b"stand-in of libhy4f_ihc_hpc.so";
        let good = root.join("good");
        group(&good, lib, |_| {});
        let id = verify_group(&good).unwrap();
        assert_eq!((id.file, id.bytes, id.fnv1a64), (LIBRARY, lib.len(), crate::forward_device::fnv1a64_bytes(lib)));
        type Edit = Box<dyn Fn(&mut Value)>;
        let cases: [(&str, Edit); 6] = [
            ("kind", Box::new(|m| m["kind"] = "HY4F_STAGE_A_TRITON_AOT".into())),
            ("rows", Box::new(|m| m["max_rows"] = 2048.into())),
            ("path", Box::new(|m| m["post_pre"]["path"] = "single".into())),
            ("scratch", Box::new(|m| m["post_pre"]["scratch_row_floats"] = 0.into())),
            ("sha", Box::new(|m| m["modules"][LIBRARY]["sha256"] = "0".repeat(64).into())),
            ("fnv", Box::new(|m| m["modules"][LIBRARY]["fnv1a64"] = 1.into())),
        ];
        for (name, edit) in cases {
            let dir = root.join(name);
            group(&dir, lib, edit);
            assert!(verify_group(&dir).is_err(), "{name}");
        }
        assert!(verify_group(Path::new("relative/ihc")).is_err());
        std::fs::remove_dir_all(&root).unwrap();
    }
}
