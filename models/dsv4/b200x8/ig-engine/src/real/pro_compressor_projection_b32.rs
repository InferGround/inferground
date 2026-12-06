//! Pinned SGLang B32 BF16 compressor and C4 head-weight projections.
use super::{DeviceBuf, ProBf16Activation, ProBf16Matrix, ProCompressor, ProOperatorOwner, Result};
use crate::real::pro_megamoe_abi::{verified_elf, Library};
use crate::ProPackedArtifact;
use ig_kernels::SideStream;
use std::ffi::{c_int, c_void};

const ROWS: usize = 32;
const HIDDEN: usize = 7168;
const HEADS: usize = 64;
#[cfg(test)]
const INPUT_BYTES: usize = ROWS * HIDDEN * 2;

#[repr(C)]
struct Span {
    data: *mut c_void,
    bytes: usize,
}

impl Span {
    fn new(value: &DeviceBuf) -> Self {
        Self {
            data: value.ptr().cast_mut(),
            bytes: value.bytes(),
        }
    }
}

#[repr(C)]
struct Buffers {
    input: Span,
    weight: Span,
    output: Span,
}

const _: () = assert!(size_of::<Buffers>() == 48);
type Launch = unsafe extern "C" fn(u32, *const Buffers, c_int, *mut c_void) -> c_int;
type LaunchRows = unsafe extern "C" fn(u32, u32, *const Buffers, c_int, *mut c_void) -> c_int;

enum ProjectionLaunch {
    B32 { joined: Launch, index_weights: Launch },
    Bucket { joined: LaunchRows, index_weights: LaunchRows, rows: usize },
}


/// R2 E-10 (`IG_PRO_PROJECTION_SINGLE_PASS=1`): the 64-row MTP verify graph runs
/// its BF16 compressor and C4 head-weight projections once over both 32-row lanes,
/// as SGLang's single 64-row `torch.mm` / `linear` does, instead of once per lane.
/// The bridge must admit 64 rows (staged override `assets/projection-e10/`).
pub(in crate::real) fn projection_single_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_PRO_PROJECTION_SINGLE_PASS").as_deref() == Ok("1"))
}

#[allow(dead_code)]
pub(in crate::real) struct ProB32CompressorProjection {
    owner: ProOperatorOwner,
    stream: *mut c_void,
    launch: ProjectionLaunch,
    _library: Library,
}

#[allow(dead_code)]
pub(in crate::real) struct ProB32CompressorOutputs<'a> {
    pub(in crate::real) main: &'a mut DeviceBuf,
    pub(in crate::real) index: Option<&'a mut DeviceBuf>,
    pub(in crate::real) index_weights: Option<&'a mut DeviceBuf>,
}

#[allow(dead_code)]
impl ProB32CompressorProjection {
    pub(in crate::real) fn load(
        owner: &ProOperatorOwner,
        artifact: ProPackedArtifact<'_>,
        stream: &SideStream,
    ) -> Result<Self> {
        Self::load_rows(owner, artifact, stream, ROWS)
    }

    pub(in crate::real) fn load_rows(
        owner: &ProOperatorOwner, artifact: ProPackedArtifact<'_>, stream: &SideStream, rows: usize,
    ) -> Result<Self> {
        // R2 E-10: the MTP verify graph's single-pass projection covers both lanes.
        if !(crate::pro_schedule::DECODE_GRAPH_BUCKETS.contains(&rows)
            || (rows == crate::pro_schedule::MTP_VERIFY_GRAPH_ROWS && projection_single_pass()))
        {
            return Err("Pro compressor requires a physical decode bucket".into());
        }
        owner.check()?;
        if stream.capture_status() != 0 || ig_kernels::capture_status() != 0 {
            return Err("Load B32 compressor projections outside CUDA capture".into());
        }
        let library = Library::open(&verified_elf(artifact.path, artifact.sha256)?)?;
        let launch = unsafe {
            if rows == ROWS {
                ProjectionLaunch::B32 {
                    joined: library.symbol(c"ds_pro_joined_b32_mm")?,
                    index_weights: library.symbol(c"ds_pro_index_weights_b32")?,
                }
            } else {
                ProjectionLaunch::Bucket {
                    joined: library.symbol(c"ds_pro_joined_decode_mm")?,
                    index_weights: library.symbol(c"ds_pro_index_weights_decode")?,
                    rows,
                }
            }
        };
        Ok(Self { owner: owner.child(), stream: stream.raw(), launch, _library: library })
    }

    pub(in crate::real) fn rows(&self) -> usize {
        match self.launch {
            ProjectionLaunch::B32 { .. } => ROWS,
            ProjectionLaunch::Bucket { rows, .. } => rows,
        }
    }

    pub(in crate::real) fn check_inputs(
        &self,
        hidden: &ProBf16Activation,
        stream: &SideStream,
    ) -> Result<()> {
        self.owner.check()?;
        hidden.owner.check()?;
        if stream.raw() != self.stream
            || (hidden.rows, hidden.cols) != (self.rows(), HIDDEN)
            || !self.resident(hidden.buffer(), self.rows() * HIDDEN * 2)
        {
            return Err(
                "B32 compressor projections require the bound stream and BF16 input".into(),
            );
        }
        Ok(())
    }

    fn resident(&self, buffer: &DeviceBuf, bytes: usize) -> bool {
        buffer.device() == self.owner.device
            && !buffer.is_pinned()
            && !buffer.ptr().is_null()
            && buffer.bytes() == bytes
    }

    unsafe fn enqueue(
        &self,
        hidden: &ProBf16Activation,
        weight: &DeviceBuf,
        output: &mut DeviceBuf,
        columns: usize,
        index_weights: bool,
    ) -> Result<()> {
        let element_bytes = if index_weights { 2 } else { 4 };
        if !self.resident(weight, HIDDEN * columns * 2)
            || !self.resident(output, self.rows() * columns * element_bytes)
        {
            return Err("B32 compressor projection weight or output span differs".into());
        }
        let buffers = Buffers {
            input: Span::new(hidden.buffer()),
            weight: Span::new(weight),
            output: Span::new(output),
        };
        let status = unsafe {
            match self.launch {
                ProjectionLaunch::B32 { joined, index_weights: weights } => {
                    let launch = if index_weights { weights } else { joined };
                    launch(columns as u32, &buffers, self.owner.device, self.stream)
                }
                ProjectionLaunch::Bucket { joined, index_weights: weights, rows } => {
                    let launch = if index_weights { weights } else { joined };
                    launch(rows as u32, columns as u32, &buffers, self.owner.device, self.stream)
                }
            }
        };
        match status {
            0 => Ok(()),
            3 => Err("B32 compressor projections require Torch-managed graph capture".into()),
            status => Err(format!("Could not enqueue B32 compressor projection ({status})").into()),
        }
    }

    /// # Safety
    /// The fixed tensors and DSO remain live until stream completion and
    /// graph destruction. The caller has warmed this shape on the bound
    /// stream. The raw BF16 result is scaled by the C4 query consumer.
    pub(in crate::real) unsafe fn enqueue_index_weights(
        &self,
        hidden: &ProBf16Activation,
        weight: &ProBf16Matrix,
        output: &mut DeviceBuf,
        stream: &SideStream,
    ) -> Result<()> {
        self.check_inputs(hidden, stream)?;
        if (weight.groups, weight.n, weight.k) != (1, HEADS, HIDDEN)
            || !weight
                .source_name
                .ends_with(".attn.indexer.weights_proj.weight")
        {
            return Err("B32 C4 head weights require official bias-free BF16 projection".into());
        }
        unsafe { self.enqueue(hidden, weight.buffer(), output, HEADS, true) }
    }
}

fn joined_columns(dim: usize, ratio: usize) -> Result<usize> {
    match (dim, ratio) {
        (128, 4) => Ok(512),
        (512, 128) => Ok(1024),
        (512, 4) => Ok(2048),
        _ => Err("Unsupported pinned B32 joined compressor projection shape".into()),
    }
}

impl ProCompressor {
    /// # Safety
    /// The joined official checkpoint bank, fixed tensors, stream and DSO
    /// stay live through completion and graph destruction. Warm the exact
    /// shape before capture. If enqueue fails, abort capture or drain the
    /// stream before dropping buffers.
    #[allow(dead_code)]
    pub(in crate::real) unsafe fn enqueue_joined_b32(
        &self,
        runtime: &ProB32CompressorProjection,
        hidden: &ProBf16Activation,
        output: &mut DeviceBuf,
        stream: &SideStream,
    ) -> Result<()> {
        self.ready()?;
        runtime.check_inputs(hidden, stream)?;
        let shape = self.weights.geometry;
        let columns = joined_columns(shape.dim, shape.ratio)?;
        let weight = self
            .weights
            .joined_8192
            .as_ref()
            .ok_or("Official joined compressor BF16 weight bank is absent")?;
        unsafe { runtime.enqueue(hidden, weight, output, columns, false) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn official_b32_projection_extents() {
        assert_eq!(INPUT_BYTES, 458_752);
        for (dim, ratio, columns, bytes) in [
            (128, 4, 512, 65_536),
            (512, 128, 1024, 131_072),
            (512, 4, 2048, 262_144),
        ] {
            assert_eq!(joined_columns(dim, ratio).unwrap(), columns);
            assert_eq!(ROWS * columns * size_of::<f32>(), bytes);
        }
        assert_eq!(ROWS * HEADS * 2, 4_096);
        assert!(joined_columns(128, 128).is_err());
        assert!(joined_columns(512, 0).is_err());
    }
}
