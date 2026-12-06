//! Exact pinned SGLang joined BF16-to-F32 compressor projection for M8192.

use super::{ProBf16Activation, ProBf16Matrix, ProCompressor, ProF32Activation, ProOperatorOwner, Result};
use crate::real::pro_megamoe_abi::{pt_stream, verified_elf, Library};
use crate::ProPackedArtifact;
use ig_kernels::pro_copy_ops::{copy_row_words_async, ProF32RowCopy};
use ig_kernels::DeviceBuf;
use std::{
    ffi::{c_int, c_void},
    mem::size_of,
    rc::Rc,
};

const ROWS: usize = 8192;
const HIDDEN: usize = 7168;

#[repr(C)]
struct Span {
    data: *mut c_void,
    bytes: usize,
}
impl Span {
    fn buffer(value: &DeviceBuf) -> Self {
        Self {
            data: value.ptr().cast_mut(),
            bytes: value.bytes(),
        }
    }
}

#[repr(C)]
struct GemmInputs {
    input: Span,
    weight: Span,
    output: Span,
}

const _: () = {
    assert!(size_of::<GemmInputs>() == 48);
};
type Mm = unsafe extern "C" fn(u32, *const GemmInputs, c_int, *mut c_void) -> c_int;
type RowsMm = unsafe extern "C" fn(u32, u32, *const GemmInputs, c_int, *mut c_void) -> c_int;

/// Packed rows linear (`IG_PRO_PACKED_ROWS_LINEAR=1`): a packed (varlen) block's
/// compressor projections and MoE gate run SGLang's linear_bf16_fp32 once over the
/// block's own rows instead of the 16-row cuBLASLt tiles of the native BF16 matmul.
pub(crate) fn packed_rows_linear() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_PRO_PACKED_ROWS_LINEAR").as_deref() == Ok("1"))
}

/// The joined compressor library's `ds_pro_rows_mm_f32` (absent from the frozen
/// library): one aten::mm.dtype over `rows` BF16 rows into the caller's F32 output,
/// on the per-thread stream, queued under `DS_PRO_R3_PREFILL_NO_DRAIN=1`. The library
/// is opened RTLD_NODELETE, so the entry stays valid for the process.
#[derive(Clone, Copy)]
pub struct ProRowsLinear {
    device: c_int,
    mm: RowsMm,
}

impl ProRowsLinear {
    /// F32 `output` (rows x cols) = BF16 `input` (rows x 7168) x BF16 `weight` (cols x 7168)^T.
    /// The caller keeps every owner alive until the per-thread stream drains.
    pub(in crate::real) fn apply(
        &self, input: &DeviceBuf, rows: usize, weight: &DeviceBuf, cols: usize, output: &mut DeviceBuf,
    ) -> Result<()> {
        if [input, weight, &*output].iter().any(|b| b.device() != self.device || b.is_pinned())
            || input.bytes() != rows * HIDDEN * 2 || weight.bytes() != cols * HIDDEN * 2
            || output.bytes() != rows * cols * 4
        {
            return Err("Packed rows BF16-to-F32 linear needs compact resident operands".into());
        }
        let spans = GemmInputs {
            input: Span::buffer(input),
            weight: Span::buffer(weight),
            output: Span::buffer(output),
        };
        let status = unsafe { (self.mm)(u32::try_from(rows)?, u32::try_from(cols)?, &spans, self.device, pt_stream()) };
        if status == 3 {
            eprintln!("Packed rows BF16-to-F32 linear stream could not drain");
            std::process::abort();
        }
        if status != 0 {
            return Err(format!("Packed rows BF16-to-F32 linear failed ({status}, rows {rows}, cols {cols})").into());
        }
        Ok(())
    }
}

/// The joined compressor library's `ds_pro_index_weights_8192`: SGLang's indexer
/// `weights_proj` (`F.linear`, BF16 in and out, no bias) over 8,192 BF16 rows into the
/// caller's BF16 output, on the per-thread stream, queued under `DS_PRO_R3_PREFILL_NO_DRAIN=1`
/// (one drain otherwise). The library is opened RTLD_NODELETE, so the entry stays valid for
/// the process.
#[derive(Clone, Copy)]
pub struct ProIndexLinear {
    device: c_int,
    mm: Mm,
}

/// Rows of the one shape [`ProIndexLinear`] takes.
pub(in crate::real) const INDEX_LINEAR_ROWS: usize = ROWS;
/// Hidden columns of its input rows.
pub(in crate::real) const INDEX_LINEAR_HIDDEN: usize = HIDDEN;

impl ProIndexLinear {
    /// BF16 `output` (8192 x 64) = BF16 `input` (8192 x 7168) x BF16 `weight` (64 x 7168)^T.
    /// The caller keeps every owner alive until later work on the per-thread stream has read
    /// the output (stream-ordered owners satisfy this).
    pub(in crate::real) fn apply(&self, input: &DeviceBuf, weight: &DeviceBuf, output: &mut DeviceBuf) -> Result<()> {
        const HEADS: usize = 64;
        if [input, weight, &*output].iter().any(|b| b.device() != self.device || b.is_pinned())
            || input.bytes() != ROWS * HIDDEN * 2 || weight.bytes() != HEADS * HIDDEN * 2
            || output.bytes() != ROWS * HEADS * 2
        {
            return Err("Index head weights linear needs compact resident 8192-row operands".into());
        }
        let spans = GemmInputs {
            input: Span::buffer(input),
            weight: Span::buffer(weight),
            output: Span::buffer(output),
        };
        let status = unsafe { (self.mm)(HEADS as u32, &spans, self.device, pt_stream()) };
        if status == 3 {
            eprintln!("Index head weights linear stream could not drain");
            std::process::abort();
        }
        if status != 0 {
            return Err(format!("Index head weights linear failed ({status})").into());
        }
        Ok(())
    }
}

/// One checked operator on the rank's existing CUDA device and host thread.
pub struct ProCompressorJoined8192 {
    owner: ProOperatorOwner,
    mm: Mm,
    index_weights: Mm,
    rows_mm: Option<RowsMm>,
    _library: Library,
}

impl ProCompressorJoined8192 {
    pub fn load(device: i32, reserve: u64, artifact: ProPackedArtifact<'_>) -> Result<Self> {
        let owner = ProOperatorOwner::new(device, reserve)?;
        let library = Library::open(&verified_elf(artifact.path, artifact.sha256)?)?;
        let mm: Mm = unsafe { library.symbol(c"ds_pro_joined_8192_mm")? };
        let index_weights: Mm = unsafe { library.symbol(c"ds_pro_index_weights_8192")? };
        // Only the superset library carries the rows entry.
        let rows_mm: Option<RowsMm> = unsafe { library.symbol(c"ds_pro_rows_mm_f32") }.ok();
        Ok(Self {
            owner,
            mm,
            index_weights,
            rows_mm,
            _library: library,
        })
    }

    /// The rows entry of this library, when it has one.
    pub(in crate::real) fn rows_linear(&self) -> Option<ProRowsLinear> {
        self.rows_mm.map(|mm| ProRowsLinear { device: self.owner.device, mm })
    }

    /// This library's index head weights entry (every build has it).
    pub(in crate::real) fn index_linear(&self) -> ProIndexLinear {
        ProIndexLinear { device: self.owner.device, mm: self.index_weights }
    }

    pub(in crate::real) fn project_c4_index_weights(
        &self, hidden: &ProBf16Activation, weight: &ProBf16Matrix,
    ) -> Result<ProBf16Activation> {
        self.owner.check()?;
        hidden.owner.check()?;
        const HEADS: usize = 64;
        if (hidden.rows, hidden.cols) != (ROWS, HIDDEN)
            || (weight.groups, weight.n, weight.k) != (1, HEADS, HIDDEN)
            || !weight.source_name.ends_with(".attn.indexer.weights_proj.weight")
            || [hidden.buffer(), weight.buffer()].iter().any(|b| b.device() != self.owner.device || b.is_pinned())
            || hidden.buffer().bytes() != ROWS * HIDDEN * 2 || weight.buffer().bytes() != HEADS * HIDDEN * 2
        {
            return Err("Full C4 head weights need the official bias-free BF16 projection".into());
        }
        let bytes = ROWS * HEADS * 2;
        self.owner.budget((2 * bytes) as u64)?;
        let data = DeviceBuf::alloc(bytes)?;
        let spans = GemmInputs {
            input: Span::buffer(hidden.buffer()),
            weight: Span::buffer(weight.buffer()),
            output: Span::buffer(&data),
        };
        let status = unsafe { (self.index_weights)(HEADS as u32, &spans, self.owner.device, pt_stream()) };
        if status == 3 {
            eprintln!("Full C4 index head-weight stream could not drain");
            std::process::abort();
        }
        if status != 0 {
            return Err(format!("Pinned full C4 index head projection failed ({status})").into());
        }
        Ok(ProBf16Activation { data, rows: ROWS, cols: HEADS, owner: self.owner.child() })
    }
}

fn geometry(rows: usize, hidden: usize, dim: usize, ratio: usize) -> Result<(usize, usize, usize)> {
    if (rows, hidden) != (ROWS, HIDDEN) {
        return Err("Unsupported pinned full compressor projection shape".into());
    }
    let cols = joined_columns(dim, ratio)?;
    Ok((cols, cols * HIDDEN, rows * cols * 4))
}

/// The joined (wkv | wgate) projection width of an official compressor role.
fn joined_columns(dim: usize, ratio: usize) -> Result<usize> {
    Ok(match (dim, ratio) {
        (128, 4) => 512,
        (512, 128) => 1024,
        (512, 4) => 2048,
        _ => return Err("Unsupported pinned full compressor projection shape".into()),
    })
}

/// Rows the packed compressor projection's rows linear takes: 16-aligned, up to the largest
/// packed block (8192 rows: a long prefill block, the 1024-row linear over each 1024-row piece);
/// its [kv | score] split is one row copy of the block's rows (`ProF32RowCopy`, the same bound).
pub(crate) fn rows_linear_admitted(rows: usize) -> bool {
    rows != 0 && rows.is_multiple_of(16) && rows <= ig_kernels::pro_copy_ops::MAX_ROW_COPY_ROWS
}

impl ProCompressor {
    /// Duplicate the two resident official row-major weight slices into the
    /// concatenated bank. Do once per layer, before allocating refill slots.
    pub fn provision_joined_8192(&mut self, runtime: &ProCompressorJoined8192) -> Result<()> {
        self.ready()?;
        runtime.owner.check()?;
        if runtime.owner.device != self.weights.owner.device || self.state.next != 0 {
            return Err("Full compressor bank requires the fresh owning rank".into());
        }
        if self.weights.joined_8192.is_some() {
            return Ok(());
        }
        let weights = Rc::get_mut(&mut self.weights)
            .ok_or("Full compressor bank must precede slot sharing")?;
        let (_, half, _) = geometry(ROWS, HIDDEN, weights.geometry.dim, weights.geometry.ratio)?;
        for bank in [&weights.wkv, &weights.wgate] {
            let buf = bank.buffer();
            if (bank.groups, bank.k, bank.n) != (1, HIDDEN, half / (HIDDEN * 2))
                || buf.is_pinned()
                || buf.device() != runtime.owner.device
                || buf.bytes() != half
            {
                return Err("Official compressor BF16 weight matrices differ".into());
            }
        }
        runtime.owner.budget((2 * half) as u64)?;
        let mut combined = DeviceBuf::alloc(2 * half)?;
        let queued = (|| -> Result<()> {
            ig_kernels::copy_d2d_async(&mut combined, 0, weights.wkv.buffer(), 0, half)?;
            ig_kernels::copy_d2d_async(&mut combined, half, weights.wgate.buffer(), 0, half)?;
            Ok(())
        })();
        drain();
        queued?;
        weights.joined_8192 = Some(combined);
        weights.rows_linear = runtime.rows_linear();
        Ok(())
    }

    /// The packed block's (wkv, wgate) projections as one SGLang
    /// linear_bf16_fp32 over its rows with the joined bank, split into the two compact
    /// F32 arrays the reductions read. `None` (the caller keeps the native tiles) when
    /// the switch is off, the bank or rows entry is absent, or the rows are not 16-aligned
    /// ([`rows_linear_admitted`]).
    pub(super) fn project_rows_linear(
        &self, input: &ProBf16Activation,
    ) -> Result<Option<(ProF32Activation, ProF32Activation)>> {
        let (Some(linear), Some(weight)) = (self.weights.rows_linear, self.weights.joined_8192.as_ref()) else {
            return Ok(None);
        };
        let rows = input.rows;
        if !packed_rows_linear() || !rows_linear_admitted(rows) {
            return Ok(None);
        }
        input.owner.check()?;
        if input.cols != HIDDEN || input.buffer().bytes() != rows * HIDDEN * 2 {
            return Err("Packed compressor projection input extent differs".into());
        }
        let cols = joined_columns(self.weights.geometry.dim, self.weights.geometry.ratio)?;
        let half = cols / 2;
        self.weights.owner.budget((2 * rows * cols * 4) as u64)?;
        let mut joined = DeviceBuf::alloc(rows * cols * 4)?;
        if rows <= crate::real::pro_packed_attention::varlen::VARLEN_PIECE_ROWS {
            linear.apply(input.buffer(), rows, weight, cols, &mut joined)?;
        } else {
            // Varlen 2048: one linear over each 1024-row piece of the 2048-row block (the
            // launch a 1024-row block runs, so each row's projection is the same), into the
            // joined rows.
            for piece in crate::real::pro_packed_attention::varlen::big_varlen_pieces(rows)? {
                let rows = input.row_view(piece.clone())?;
                let mut out = crate::real::pro_packed_attention::varlen::row_bytes_view(&joined, &piece, cols * 4);
                linear.apply(rows.buffer(), piece.len(), weight, cols, &mut out)?;
            }
        }
        let split = |column: usize| -> Result<ProF32Activation> {
            let mut data = DeviceBuf::alloc(rows * half * 4)?;
            // Queued behind the linear on the per-thread stream. The joined owner goes
            // back to this thread's pool (reused only by later work on the same stream)
            // or to cudaFree, which waits for the queued copies.
            copy_row_words_async(&mut data, 0, &joined, ProF32RowCopy {
                rows, width: half, src_pitch: cols, dst_pitch: half, src_column: column,
            })?;
            Ok(ProF32Activation { data, rows, cols: half, owner: self.weights.owner.child() })
        };
        let kv = split(0)?;
        let score = split(half)?;
        Ok(Some((kv, score)))
    }

    /// One aten::mm.dtype invocation with the official joined weight bank.
    pub fn project_joined_8192(
        &self,
        runtime: &ProCompressorJoined8192,
        input: &ProBf16Activation,
    ) -> Result<ProF32Activation> {
        self.ready()?;
        runtime.owner.check()?;
        input.owner.check()?;
        self.plan_append(0, input.rows, true)?;
        let shape = self.weights.geometry;
        let (cols, half, bytes) = geometry(input.rows, input.cols, shape.dim, shape.ratio)?;
        let weight = self
            .weights
            .joined_8192
            .as_ref()
            .ok_or("Full compressor BF16 bank is absent")?;
        if self.weights.owner.device != runtime.owner.device
            || input.buffer().is_pinned()
            || input.buffer().device() != runtime.owner.device
            || input.buffer().bytes() != input.rows * input.cols * 2
            || weight.bytes() != 2 * half
        {
            return Err(
                "Full compressor projection buffer extent or resident owner differs".into(),
            );
        }
        // The exact Torch dispatcher creates a temporary of the same shape.
        runtime.owner.budget((2 * bytes) as u64)?;
        let output = DeviceBuf::alloc(bytes)?;
        let inputs = GemmInputs {
            input: Span::buffer(input.buffer()),
            weight: Span::buffer(weight),
            output: Span::buffer(&output),
        };
        let status =
            unsafe { (runtime.mm)(cols as u32, &inputs, runtime.owner.device, pt_stream()) };
        if status == 3 {
            eprintln!("Full compressor projection stream could not drain");
            std::process::exit(1);
        }
        if status != 0 {
            return Err(format!("Full compressor BF16-to-F32 projection failed ({status})").into());
        }
        Ok(ProF32Activation {
            data: output,
            rows: ROWS,
            cols,
            owner: runtime.owner.child(),
        })
    }
}

fn drain() {
    if let Err(error) = ig_kernels::sync_per_thread() {
        eprintln!("Joined compressor weight assembly could not drain: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_three_joined_8192_roles_have_one_weight_and_output_extent() {
        for (dim, ratio, cols) in [(128, 4, 512), (512, 128, 1024), (512, 4, 2048)] {
            assert_eq!(
                geometry(8192, 7168, dim, ratio).unwrap(),
                (cols, cols * 7168, 8192 * cols * 4),
            );
        }
        for (rows, hidden, dim, ratio) in [
            (8191, 7168, 128, 4),
            (8192, 7167, 512, 4),
            (8192, 7168, 128, 128),
        ] {
            assert!(geometry(rows, hidden, dim, ratio).is_err());
        }
    }

    #[test]
    fn packed_rows_linear_uses_the_same_joined_widths_at_any_row_count() {
        // The rows entry projects the three official roles with the
        // joined bank of the M8192 path; other roles have no joined width.
        for (dim, ratio, cols) in [(128, 4, 512), (512, 128, 1024), (512, 4, 2048)] {
            assert_eq!(joined_columns(dim, ratio).unwrap(), cols);
            assert_eq!(geometry(ROWS, HIDDEN, dim, ratio).unwrap().0, cols);
        }
        assert!(joined_columns(128, 128).is_err());
        assert!(joined_columns(512, 0).is_err());
        assert!(!packed_rows_linear(), "the switch is off unless IG_PRO_PACKED_ROWS_LINEAR=1");
    }
}
