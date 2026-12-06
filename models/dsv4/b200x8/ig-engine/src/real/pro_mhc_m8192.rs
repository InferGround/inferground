//! Fixed DeepSeek-V4-Pro M8192 mHC operators backed by sealed AOT artifacts.
use super::pro_megamoe_abi::{checked, pt_stream, verified_elf, ErrorFn, Library};
use super::{
    DeviceBuf, ProBf16Activation, ProHcContext, ProOperatorOwner, ProPackedArtifact, Result,
};
use std::{
    ffi::{c_char, c_int, c_void},
    io::Write,
    process::{Command, Stdio},
    ptr::{null_mut, NonNull},
};

const ROWS: usize = 8192;
const HIDDEN: usize = 7168;
const HC: usize = 4;
const MIXES: usize = HC * (2 + HC);
const WIDTH: usize = HC * HIDDEN;
const MHC_PRIOR_SPLIT_ONE_CUBIN_SHA: &str =
    "ed5293c52ca84b54a29e5f256687a3496f817dcc78e07ef8c822fe5299dbf0f4";
const DG_BYTES: usize = 56664;

/// One plan's rows, SGLang's split count for them and its prenorm cubin's size
/// (the bridge's table, `pro_mhc_m8192.cpp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MhcGeometry {
    pub(super) rows: usize,
    pub(super) splits: usize,
    pub(super) cubin_bytes: usize,
}

const OFFICIAL: MhcGeometry = MhcGeometry { rows: ROWS, splits: 1, cubin_bytes: DG_BYTES };

/// Varlen prefill: the row buckets with an mHC plan (SGLang's n_splits per bucket).
pub(super) const VARLEN_MHC: [MhcGeometry; 5] = [
    MhcGeometry { rows: 256, splits: 37, cubin_bytes: 53696 },
    MhcGeometry { rows: 512, splits: 18, cubin_bytes: 77672 },
    MhcGeometry { rows: 1024, splits: 9, cubin_bytes: 62864 },
    MhcGeometry { rows: 2048, splits: 4, cubin_bytes: 57672 },
    MhcGeometry { rows: 4096, splits: 2, cubin_bytes: 57672 },
];

/// sglang `_compute_num_split_for_mhc_pre` on B200 (148 SMs, k = 4 x 7168); the
/// bucket table above is checked against it.
#[cfg(test)]
fn sglang_mhc_splits(rows: usize) -> usize {
    const SMS: usize = 148;
    let grid = rows.div_ceil(64).max(1);
    (SMS / grid).min(WIDTH.div_ceil(64) / 4).max(1)
}

impl MhcGeometry {
    pub(super) fn varlen(rows: usize) -> Option<Self> {
        VARLEN_MHC.into_iter().find(|geometry| geometry.rows == rows)
    }
    fn residual_bytes(self) -> usize { self.rows * WIDTH * 2 }
    fn hidden_bytes(self) -> usize { self.rows * HIDDEN * 2 }
    fn post_bytes(self) -> usize { self.rows * HC * 4 }
    fn comb_bytes(self) -> usize { self.post_bytes() * HC }
    fn mix_bytes(self) -> usize { self.splits * self.rows * MIXES * 4 }
    fn square_bytes(self) -> usize { self.splits * self.rows * 4 }
}

pub struct ProMhcM8192Artifacts<'a> {
    pub bridge: ProPackedArtifact<'a>,
    pub tvm_runtime: ProPackedArtifact<'a>,
    pub post: ProPackedArtifact<'a>,
    pub pre: ProPackedArtifact<'a>,
    pub deepgemm_cubin: ProPackedArtifact<'a>,
}

#[repr(C)]
struct Span {
    data: *mut c_void,
    bytes: u64,
}

impl Span {
    fn read(buffer: &DeviceBuf, bytes: usize, owner: &ProOperatorOwner) -> Result<Self> {
        if buffer.bytes() != bytes || buffer.is_pinned() || buffer.device() != owner.device {
            return Err("M8192 mHC requires exact resident CUDA spans".into());
        }
        Ok(Self {
            data: buffer.ptr().cast_mut(),
            bytes: bytes as u64,
        })
    }

    fn write(buffer: &mut DeviceBuf, bytes: usize, owner: &ProOperatorOwner) -> Result<Self> {
        let view = Self::read(buffer, bytes, owner)?;
        Ok(Self {
            data: buffer.ptr_mut(),
            ..view
        })
    }
}

#[repr(C)]
struct WeightsAbi {
    function: Span,
    scale: Span,
    base: Span,
    norm: Span,
}

#[repr(C)]
struct DestinationsAbi {
    partial_mix: Span,
    partial_squares: Span,
    post: Span,
    comb: Span,
    hidden: Span,
}

#[repr(C)]
struct PostInputsAbi {
    comb: Span,
    residual: Span,
    post: Span,
    branch: Span,
}

type OpenRows = unsafe extern "C" fn(
    *mut *mut c_void,
    u32,
    c_int,
    *const c_char,
    *const c_char,
    *const c_char,
    *const c_void,
    u64,
) -> c_int;
type Open = unsafe extern "C" fn(
    *mut *mut c_void,
    c_int,
    *const c_char,
    *const c_char,
    *const c_char,
    *const c_void,
    u64,
) -> c_int;
type Pre = unsafe extern "C" fn(
    *mut c_void,
    *const WeightsAbi,
    *const Span,
    *const DestinationsAbi,
    *mut c_void,
) -> c_int;
type PostPre = unsafe extern "C" fn(
    *mut c_void,
    *const WeightsAbi,
    *const PostInputsAbi,
    *const Span,
    *const DestinationsAbi,
    *mut c_void,
) -> c_int;
type Post =
    unsafe extern "C" fn(*mut c_void, *const PostInputsAbi, *const Span, *mut c_void) -> c_int;
type Close = unsafe extern "C" fn(*mut c_void);

pub(super) struct Weights<'a> {
    hc: &'a ProHcContext,
    norm_bf16: &'a DeviceBuf,
}

impl<'a> Weights<'a> {
    pub(super) fn bind(hc: &'a ProHcContext, norm_bf16: &'a DeviceBuf) -> Self {
        Self { hc, norm_bf16 }
    }

    fn raw(&self, owner: &ProOperatorOwner) -> Result<WeightsAbi> {
        Ok(WeightsAbi {
            function: Span::read(self.hc.function().buffer(), MIXES * WIDTH * 4, owner)?,
            scale: Span::read(self.hc.scale_buffer(), 3 * 4, owner)?,
            base: Span::read(self.hc.base_buffer(), MIXES * 4, owner)?,
            norm: Span::read(self.norm_bf16, HIDDEN * 2, owner)?,
        })
    }
}

pub(super) struct Destinations<'a> {
    pub(super) post: &'a mut DeviceBuf,
    pub(super) comb: &'a mut DeviceBuf,
    pub(super) hidden: &'a mut ProBf16Activation,
}

pub(super) struct Previous<'a> {
    pub(super) comb: &'a DeviceBuf,
    pub(super) residual: &'a ProBf16Activation,
    pub(super) post: &'a DeviceBuf,
    pub(super) branch: &'a ProBf16Activation,
}

impl Previous<'_> {
    fn raw(&self, owner: &ProOperatorOwner, g: MhcGeometry) -> Result<PostInputsAbi> {
        bf16(self.residual, WIDTH, owner, g)?;
        bf16(self.branch, HIDDEN, owner, g)?;
        Ok(PostInputsAbi {
            comb: Span::read(self.comb, g.comb_bytes(), owner)?,
            residual: Span::read(self.residual.buffer(), g.residual_bytes(), owner)?,
            post: Span::read(self.post, g.post_bytes(), owner)?,
            branch: Span::read(self.branch.buffer(), g.hidden_bytes(), owner)?,
        })
    }
}

fn bf16(buffer: &ProBf16Activation, cols: usize, owner: &ProOperatorOwner, g: MhcGeometry) -> Result<()> {
    buffer.owner.check()?;
    if buffer.rows != g.rows || buffer.cols != cols || buffer.owner.device != owner.device {
        return Err("M8192 mHC BF16 activation shape or owner differs".into());
    }
    Ok(())
}

// Pass the checked cubin bytes directly to cuModuleLoadData. Reading through
// the verified pathname into a sealed fingerprint avoids dynamic code lookup.
fn cubin(artifact: ProPackedArtifact<'_>, g: MhcGeometry) -> Result<Vec<u8>> {
    // The official plan pins its split-one cubin here; a varlen bucket's cubin is
    // pinned by its asset manifest (the artifact's sha256) and its exact size.
    if g == OFFICIAL && artifact.sha256 != MHC_PRIOR_SPLIT_ONE_CUBIN_SHA {
        return Err("M8192 mHC requires the pinned split-one DeepGEMM cubin".into());
    }
    verified_elf(artifact.path, artifact.sha256)?;
    let bytes = std::fs::read(artifact.path)?;
    if bytes.len() != g.cubin_bytes || !bytes.starts_with(b"\x7fELF") {
        return Err("M8192 mHC DeepGEMM cubin extent differs".into());
    }
    // Hash the bytes actually passed to CUDA, in addition to verifying the source path.
    let mut hash = Command::new("/usr/bin/sha256sum")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let write = hash
        .stdin
        .take()
        .expect("piped sha256 stdin")
        .write_all(&bytes);
    let digest = hash.wait_with_output()?;
    write?;
    if !digest.status.success()
        || std::str::from_utf8(&digest.stdout)?
            .split_ascii_whitespace()
            .next()
            != Some(artifact.sha256)
    {
        return Err("M8192 mHC loaded DeepGEMM cubin hash differs".into());
    }
    Ok(bytes)
}

/// Rank-local eager prefill owner. Construction reserves one reusable 800 KiB
/// workspace. Callers select the official attention or FFN controls and keep
/// all input/output allocations alive until their stream has drained.
pub(super) struct ProMhcM8192 {
    handle: NonNull<c_void>,
    close: Close,
    pre: Pre,
    post_pre: PostPre,
    post: Post,
    error: ErrorFn,
    owner: ProOperatorOwner,
    partial_mix: DeviceBuf,
    partial_squares: DeviceBuf,
    geometry: MhcGeometry,
    _library: Library,
}

impl ProMhcM8192 {
    pub(super) fn open(owner: &ProOperatorOwner, artifacts: ProMhcM8192Artifacts<'_>) -> Result<Self> {
        Self::open_geometry(owner, artifacts, OFFICIAL)
    }

    /// Varlen prefill: a plan for one row bucket (`VARLEN_MHC`), through the bridge's
    /// `ds_pro_mhc_m8192_open_rows`, with that bucket's prenorm cubin and TileLang pre.
    pub(super) fn open_rows(owner: &ProOperatorOwner, artifacts: ProMhcM8192Artifacts<'_>, rows: usize) -> Result<Self> {
        let geometry = MhcGeometry::varlen(rows).ok_or("Pro varlen mHC has no plan for this row count")?;
        Self::open_geometry(owner, artifacts, geometry)
    }

    pub(super) fn rows(&self) -> usize {
        self.geometry.rows
    }

    fn open_geometry(owner: &ProOperatorOwner, artifacts: ProMhcM8192Artifacts<'_>, geometry: MhcGeometry) -> Result<Self> {
        owner.check()?;
        if ig_kernels::capture_status() != 0 {
            return Err("M8192 mHC setup requires eager prefill".into());
        }
        owner.budget((geometry.mix_bytes() + geometry.square_bytes()) as u64)?;
        let partial_mix = DeviceBuf::alloc(geometry.mix_bytes())?;
        let partial_squares = DeviceBuf::alloc(geometry.square_bytes())?;
        let path = |asset: ProPackedArtifact<'_>| verified_elf(asset.path, asset.sha256);
        let bridge = Library::open(&path(artifacts.bridge)?)?;
        let tvm_runtime = path(artifacts.tvm_runtime)?;
        let post = path(artifacts.post)?;
        let pre = path(artifacts.pre)?;
        let binary = cubin(artifacts.deepgemm_cubin, geometry)?;
        let close: Close = unsafe { bridge.symbol(c"ds_pro_mhc_m8192_close")? };
        let pre_fn: Pre = unsafe { bridge.symbol(c"ds_pro_mhc_m8192_pre")? };
        let post_pre: PostPre = unsafe { bridge.symbol(c"ds_pro_mhc_m8192_post_pre")? };
        let post_fn: Post = unsafe { bridge.symbol(c"ds_pro_mhc_m8192_post")? };
        let error: ErrorFn = unsafe { bridge.symbol(c"ds_pro_mhc_m8192_last_error")? };
        let mut handle = null_mut();
        let status = if geometry == OFFICIAL {
            let open: Open = unsafe { bridge.symbol(c"ds_pro_mhc_m8192_open")? };
            unsafe {
                open(&mut handle, owner.device, tvm_runtime.as_ptr(), post.as_ptr(), pre.as_ptr(),
                     binary.as_ptr().cast(), binary.len() as u64)
            }
        } else {
            let open: OpenRows = unsafe { bridge.symbol(c"ds_pro_mhc_m8192_open_rows")? };
            unsafe {
                open(&mut handle, geometry.rows as u32, owner.device, tvm_runtime.as_ptr(), post.as_ptr(),
                     pre.as_ptr(), binary.as_ptr().cast(), binary.len() as u64)
            }
        };
        checked(status, error, "open M8192 mHC")?;
        Ok(Self {
            handle: NonNull::new(handle).ok_or("Missing M8192 mHC native owner")?,
            close,
            pre: pre_fn,
            post_pre,
            post: post_fn,
            error,
            owner: owner.child(),
            partial_mix,
            partial_squares,
            geometry,
            _library: bridge,
        })
    }

    fn destinations(&mut self, output: Destinations<'_>) -> Result<DestinationsAbi> {
        let g = self.geometry;
        bf16(output.hidden, HIDDEN, &self.owner, g)?;
        Ok(DestinationsAbi {
            partial_mix: Span::write(&mut self.partial_mix, g.mix_bytes(), &self.owner)?,
            partial_squares: Span::write(&mut self.partial_squares, g.square_bytes(), &self.owner)?,
            post: Span::write(output.post, g.post_bytes(), &self.owner)?,
            comb: Span::write(output.comb, g.comb_bytes(), &self.owner)?,
            hidden: Span::write(&mut output.hidden.data, g.hidden_bytes(), &self.owner)?,
        })
    }

    /// # Safety
    /// The official initial attention mHC read and all its inputs and outputs
    /// share this rank's per-thread stream. The caller drains before dropping
    /// or moving buffer ownership, including after a partial enqueue error.
    pub(super) unsafe fn pre(
        &mut self,
        weights: &Weights<'_>,
        residual: &ProBf16Activation,
        output: Destinations<'_>,
    ) -> Result<()> {
        self.owner.check()?;
        bf16(residual, WIDTH, &self.owner, self.geometry)?;
        let weights = weights.raw(&self.owner)?;
        let residual = Span::read(residual.buffer(), self.geometry.residual_bytes(), &self.owner)?;
        let output = self.destinations(output)?;
        let status = unsafe {
            (self.pre)(
                self.handle.as_ptr(),
                &weights,
                &residual,
                &output,
                pt_stream(),
            )
        };
        checked(status, self.error, "M8192 mHC pre")
    }

    /// # Safety
    /// Enqueue the neighboring V4-Pro post/pre roles on this rank's per-thread
    /// stream. The caller validates role transitions and drains all work before
    /// any operand owner is dropped, including after an enqueue error.
    pub(super) unsafe fn post_pre(
        &mut self,
        weights: &Weights<'_>,
        previous: Previous<'_>,
        updated: &mut ProBf16Activation,
        output: Destinations<'_>,
    ) -> Result<()> {
        self.owner.check()?;
        bf16(updated, WIDTH, &self.owner, self.geometry)?;
        let weights = weights.raw(&self.owner)?;
        let previous = previous.raw(&self.owner, self.geometry)?;
        let updated = Span::write(&mut updated.data, self.geometry.residual_bytes(), &self.owner)?;
        let output = self.destinations(output)?;
        let status = unsafe {
            (self.post_pre)(
                self.handle.as_ptr(),
                &weights,
                &previous,
                &updated,
                &output,
                pt_stream(),
            )
        };
        checked(status, self.error, "M8192 mHC post/pre")
    }
    /// # Safety
    /// Enqueue terminal residual update on the rank-local stream. All spans
    /// remain alive until this stream drains, including after an error.
    pub(super) unsafe fn post(
        &mut self,
        previous: Previous<'_>,
        updated: &mut ProBf16Activation,
    ) -> Result<()> {
        self.owner.check()?;
        bf16(updated, WIDTH, &self.owner, self.geometry)?;
        let previous = previous.raw(&self.owner, self.geometry)?;
        let updated = Span::write(&mut updated.data, self.geometry.residual_bytes(), &self.owner)?;
        let status = unsafe { (self.post)(self.handle.as_ptr(), &previous, &updated, pt_stream()) };
        checked(status, self.error, "M8192 terminal mHC post")
    }
}

impl Drop for ProMhcM8192 {
    fn drop(&mut self) {
        unsafe { (self.close)(self.handle.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    #[test]
    fn m8192_mhc_exact_ffi_extents() {
        assert_eq!((size_of::<Span>(), align_of::<Span>()), (16, 8));
        assert_eq!(
            [
                size_of::<WeightsAbi>(),
                size_of::<DestinationsAbi>(),
                size_of::<PostInputsAbi>()
            ],
            [64, 80, 64]
        );
        let g = OFFICIAL;
        assert_eq!(
            [g.residual_bytes(), g.hidden_bytes(), g.post_bytes(), g.comb_bytes(), g.mix_bytes(), g.square_bytes()],
            [469_762_048, 117_440_512, 131_072, 524_288, 786_432, 32_768]
        );
    }

    #[test]
    fn varlen_buckets_take_sglang_split_counts() {
        // The official plan is SGLang's one-split bucket; each varlen bucket's split
        // count is SGLang's for its rows, and the split-K workspace grows with it.
        assert_eq!(sglang_mhc_splits(ROWS), OFFICIAL.splits);
        assert_eq!((sglang_mhc_splits(64), sglang_mhc_splits(128)), (112, 74));
        for g in VARLEN_MHC {
            assert_eq!(sglang_mhc_splits(g.rows), g.splits, "{} rows", g.rows);
            assert_eq!(MhcGeometry::varlen(g.rows), Some(g));
            assert_eq!(g.mix_bytes(), g.splits * g.rows * 24 * 4);
        }
        assert_eq!(MhcGeometry::varlen(8192), None);
        assert_eq!(MhcGeometry::varlen(128), None);
    }
}
