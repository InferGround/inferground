//! Long geometry: a prefill step's C128 sparse prefill indices built on the device
//! (`IG_PRO_LONG_C128_DEVICE`, on unless `0`), the way SGLang's sparse prefill does
//! (`SparsePrefillChunkCache.ensure_c128`): once a step, SGLang's Triton
//! `_combine_topk_swa_indices_kernel` at compress ratio 128 writes every query row's indices and
//! its length from the step's per-request inputs. The host builds only the gather ids.
//!
//! The rows are the ones [`gather_plan_with`](super::bf16_prefill) builds on the host for C128:
//! the workspace holds each request's compressed rows padded to the step's top-k (the longest
//! span's C128 history), then each request's SWA union; a row reads
//! `[compressed_base + j for j < live | swa_base + pos - gather_start ... | -1]` with
//! `compressed_base = request * topk`. A long step's top-k reaches 8,192 at 1M positions, so its
//! index matrix (2,048 x 8,320 i32) is no longer built and uploaded from pageable memory a step.
//!
//! The kernel's row width is a compile-time constant: one cubin per width a long C128 layer can
//! have (topk 1..=8192, widths 256..=8320 in steps of 128), compiled from SGLang 297e54fd's
//! source with only WIDTH / PADDED_WIDTH changed and SEARCH_STEPS 6 (any step of up to 32
//! requests) from the specialization of SGLang's own C128 variant
//! (scripts/dsv4/native-c128-combine-long-build.py, receipt beside the cubins). The top-k input
//! is one `0..8192` row read with stride 0, the values of SGLang's materialized arange rows.
//!
//! `IG_PRO_LONG_C128_DEVICE_CHECK=1` also builds the host plan, reads the device rows back after
//! a drain and requires every integer equal (a diagnostic).

use super::c4_device::{input_bytes, input_offsets};
use super::{ProPackedArtifact, Result};
use crate::pro_flashmla_v4::SWA_WINDOW;
use crate::pro_geometry::LONG_C128_ENTRIES;
use crate::pro_schedule::SequenceSpan;
use crate::real::pro_d4a::{TritonKernel, TritonLib, TritonParam, TritonValue};
use ig_kernels::DeviceBuf;
use std::cell::RefCell;
use std::sync::Arc;

/// The Triton launch library and the C128 combine cubins, one per index width.
#[derive(Clone)]
pub struct ProC128CombineArtifacts<'a> {
    pub launcher: ProPackedArtifact<'a>,
    /// The SEARCH_STEPS the cubins were built with (6).
    pub search_steps: u32,
    /// (width, cubin) for every width of [`widths`].
    pub kernels: Vec<(usize, ProPackedArtifact<'a>)>,
}

const KERNEL: &str = "_combine_topk_swa_indices_kernel";
const RATIO: usize = 128;
const BLOCK_T: usize = 2;
const WARPS: u32 = 2;
/// The binary search over a step's requests (SGLang: `bit_length(requests)`); 6 covers any step.
pub(super) const SEARCH_STEPS: u32 = 6;
/// Requests of one rank's step (planner slots per owner).
pub(super) const MAX_REQUESTS: usize = 32;
/// Token rows of a long varlen block: the inputs' layout and the lengths are sized for the long
/// prefill blocks' 8192-row block (a long step's rows are within the long workspace's query
/// capacity: 2048, or 8192 with the long blocks).
pub(super) const CAPACITY: usize = crate::pro_schedule::LONG_VARLEN_PREFILL_ROWS;
const _: () = assert!(super::c4_device::MAX_REQUESTS == MAX_REQUESTS);
const _: () = assert!(usize::BITS - MAX_REQUESTS.leading_zeros() == SEARCH_STEPS);
/// The cubins' runtime parameters (the same specialization as the C4 combine's).
const PARAMS: [TritonParam; 15] = {
    use TritonParam::{Pointer as P, I32 as I};
    [P, I, P, P, I, P, P, P, P, P, P, I, I, I, I]
};

/// The switch: build long C128 indices on the device (on unless `0`).
pub(in crate::real) const SWITCH: &str = "IG_PRO_LONG_C128_DEVICE";
/// The diagnostic: compare the device rows with the host plan.
pub(in crate::real) const CHECK: &str = "IG_PRO_LONG_C128_DEVICE_CHECK";

/// Whether the switch is on: yes unless [`SWITCH`] is `0` (installed serving table first, then
/// the environment).
pub(in crate::real) fn switch_on() -> bool {
    switch_from(crate::pro_host::settings::var(SWITCH).as_deref())
}

fn switch_from(value: Option<&str>) -> bool {
    value != Some("0")
}

/// Whether this rank thread builds long C128 indices on the device: the cubins (installed only
/// with a long region) and the switch.
pub(super) fn enabled() -> bool {
    C128_DEVICE.with(|cell| cell.borrow().is_some()) && switch_on()
}

/// [`CHECK`]` = 1`.
pub(super) fn check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var(CHECK).as_deref() == Ok("1"))
}

/// The sparse prefill index width of a C128 layer reading `topk` compressed rows: the engine's
/// `prefill_index_width`, SGLang's `combined_topk_width`.
const fn width_for(topk: usize) -> usize {
    super::long_geometry::prefill_index_width(topk)
}

/// Every width a long C128 layer can have (topk 1..=8192): 256, 384, ..., 8320.
pub(super) fn widths() -> impl Iterator<Item = usize> {
    (width_for(1)..=width_for(LONG_C128_ENTRIES)).step_by(super::long_geometry::PREFILL_INDEX_ALIGNMENT)
}

struct C128Device {
    /// (width, kernel), ascending.
    combine: Vec<(usize, TritonKernel)>,
    /// `0..LONG_C128_ENTRIES` i32, read with stride 0.
    iota: DeviceBuf,
    /// The per-request inputs ([`C128Inputs::bytes`]).
    inputs: DeviceBuf,
    /// The step's lengths, `[block rows]` i32: the C128 layers keep them from the combine
    /// while the step's other layers rewrite the workspace's own.
    lengths: DeviceBuf,
    _lib: Arc<TritonLib>,
}

std::thread_local! {
    static C128_DEVICE: RefCell<Option<C128Device>> = const { RefCell::new(None) };
}

/// Open the combine cubins for this rank thread (once, at startup). Every width of [`widths`] must
/// be there, once.
pub(crate) fn install(owner: &crate::real::pro_ops::ProOperatorOwner, artifacts: &ProC128CombineArtifacts<'_>) -> Result<()> {
    let mut listed: Vec<usize> = artifacts.kernels.iter().map(|(width, _)| *width).collect();
    listed.sort_unstable();
    if !listed.iter().copied().eq(widths()) {
        return Err("Pro long C128 combine needs one cubin for each width 256..=8320 (multiples of 128)".into());
    }
    if artifacts.search_steps != SEARCH_STEPS {
        return Err(format!("Pro long C128 combine cubins need SEARCH_STEPS {SEARCH_STEPS}").into());
    }
    artifacts.launcher.verify()?;
    let lib = TritonLib::open(artifacts.launcher.path)?;
    let mut combine = Vec::with_capacity(artifacts.kernels.len());
    for (width, artifact) in &artifacts.kernels {
        artifact.verify()?;
        let cubin = std::fs::read(artifact.path)?;
        combine.push((*width, TritonKernel::from_cubin(Arc::clone(&lib), owner.device, &cubin, KERNEL, PARAMS.to_vec(), WARPS, 0)?));
    }
    combine.sort_by_key(|(width, _)| *width);
    let rows = CAPACITY;
    let bytes = LONG_C128_ENTRIES * 4 + input_bytes(rows) + rows * 4;
    owner.budget(bytes as u64)?;
    let mut iota = DeviceBuf::alloc(LONG_C128_ENTRIES * 4)?;
    let values: Vec<i32> = (0..LONG_C128_ENTRIES as i32).collect();
    iota.write(0, ig_kernels::as_bytes(&values))?;
    let inputs = DeviceBuf::alloc(input_bytes(rows))?;
    let lengths = DeviceBuf::alloc(rows * 4)?;
    ig_kernels::sync_per_thread()?;
    C128_DEVICE.with(|cell| {
        let mut cell = cell.borrow_mut();
        if cell.is_some() {
            return Err("Pro long C128 combine is already installed".into());
        }
        *cell = Some(C128Device { combine, iota, inputs, lengths, _lib: lib });
        Ok(())
    })
}

/// A view of the step's lengths the combine wrote (`rows` i32).
pub(super) fn lengths_view(rows: usize) -> Result<DeviceBuf> {
    C128_DEVICE.with(|cell| {
        let cell = cell.borrow();
        let device = cell.as_ref().ok_or("Pro long C128 combine is not installed")?;
        if rows * 4 > device.lengths.bytes() {
            return Err("Pro long C128 lengths exceed the block".into());
        }
        Ok(DeviceBuf::from_dev_ptr(device.lengths.ptr().cast_mut(), rows * 4))
    })
}

/// The per-request inputs of one step's C128 combine, in SGLang's layout (the C4 combine's
/// [`input_offsets`]): i32 `query_start_loc[requests + 1]`, `query_pos[rows]` (-1 for padding
/// rows, which then read nothing), and per request `seq_lens`, `gather_lens`,
/// `compressed_base = request * topk` and `swa_base` (every request's padded compressed rows,
/// then the SWA unions before it).
#[derive(Debug, PartialEq, Eq)]
pub(super) struct C128Inputs {
    pub(super) rows: usize,
    pub(super) requests: usize,
    /// The longest span's C128 rows (at least one): each request's compressed region.
    pub(super) topk: usize,
    pub(super) width: usize,
    /// Gathered rows: every request's `topk` compressed rows, then the SWA unions.
    pub(super) compressed_rows: usize,
    pub(super) swa_rows: usize,
    pub(super) query_start_loc: Vec<i32>,
    pub(super) query_pos: Vec<i32>,
    pub(super) seq_lens: Vec<i32>,
    pub(super) gather_lens: Vec<i32>,
    pub(super) compressed_base: Vec<i32>,
    pub(super) swa_base: Vec<i32>,
}

impl C128Inputs {
    /// `spans` in token order, contiguous from row 0 and covering the block's `rows` token rows
    /// (the plan's own rule), at most [`CAPACITY`].
    pub(super) fn new(spans: &[SequenceSpan], rows: usize) -> Result<Self> {
        if spans.is_empty() || spans.len() > MAX_REQUESTS || rows > CAPACITY {
            return Err("Pro long C128 combine step exceeds its requests or rows".into());
        }
        let topk = spans.iter().map(|span| span.positions.end / RATIO).max().unwrap_or(0).max(1);
        if topk > LONG_C128_ENTRIES {
            return Err("Pro long C128 combine history exceeds 1,048,576 positions".into());
        }
        let mut inputs = Self {
            rows,
            requests: spans.len(),
            topk,
            width: width_for(topk),
            compressed_rows: spans.len() * topk,
            swa_rows: 0,
            query_start_loc: Vec::with_capacity(spans.len() + 1),
            query_pos: vec![-1; rows],
            seq_lens: Vec::with_capacity(spans.len()),
            gather_lens: Vec::with_capacity(spans.len()),
            compressed_base: Vec::with_capacity(spans.len()),
            swa_base: Vec::with_capacity(spans.len()),
        };
        let mut next = 0;
        for (request, span) in spans.iter().enumerate() {
            if span.tokens.start != next || span.tokens.end > rows || span.positions.len() > span.tokens.len() {
                return Err("Pro long C128 combine spans are not contiguous token rows".into());
            }
            next = span.tokens.end;
            let first = span.positions.start.saturating_sub(SWA_WINDOW - 1);
            inputs.query_start_loc.push(i32::try_from(span.tokens.start)?);
            for (row, position) in span.tokens.clone().zip(span.positions.clone()) {
                inputs.query_pos[row] = i32::try_from(position)?;
            }
            inputs.seq_lens.push(i32::try_from(span.positions.end)?);
            inputs.gather_lens.push(i32::try_from(span.positions.end - first)?);
            inputs.compressed_base.push(i32::try_from(request * topk)?);
            inputs.swa_base.push(i32::try_from(inputs.compressed_rows + inputs.swa_rows)?);
            inputs.swa_rows += span.positions.end - first;
        }
        if next != rows {
            return Err("Pro long C128 combine spans do not cover the block's rows".into());
        }
        inputs.query_start_loc.push(i32::try_from(next)?);
        Ok(inputs)
    }

    /// The device layout ([`input_offsets`], [`input_bytes`] bytes of [`CAPACITY`] rows).
    pub(super) fn bytes(&self) -> Vec<u8> {
        let mut bytes = vec![0u8; input_bytes(CAPACITY)];
        for (offset, values) in input_offsets(CAPACITY).into_iter().zip([
            &self.query_start_loc, &self.query_pos, &self.seq_lens, &self.gather_lens, &self.compressed_base, &self.swa_base,
        ]) {
            let data = ig_kernels::as_bytes(values);
            bytes[offset..offset + data.len()].copy_from_slice(data);
        }
        bytes
    }
}

/// Upload `inputs` and launch the width's combine on this per-thread stream: `indices`
/// (`[rows, width]`) and the step's lengths ([`lengths_view`]) get every row whole.
pub(super) fn combine(inputs: &C128Inputs, indices: &DeviceBuf) -> Result<()> {
    if indices.bytes() < inputs.rows * inputs.width * 4 {
        return Err("Pro long C128 combine indices are smaller than the step's rows".into());
    }
    C128_DEVICE.with(|cell| {
        let mut cell = cell.borrow_mut();
        let device = cell.as_mut().ok_or("Pro long C128 combine is not installed")?;
        if inputs.rows > CAPACITY {
            return Err("Pro long C128 combine rows exceed the block".into());
        }
        let kernel = &device.combine.iter().find(|(width, _)| *width == inputs.width)
            .ok_or("Pro long C128 combine has no cubin for the step's width")?.1;
        // Stream-ordered after the previous step's combine read the inputs.
        device.inputs.write(0, &inputs.bytes())?;
        let offsets = input_offsets(CAPACITY);
        let base = device.inputs.ptr() as usize;
        let at = |index: usize| TritonValue::Pointer(base + offsets[index]);
        let values = [
            TritonValue::Pointer(indices.ptr() as usize),
            TritonValue::I32(i32::try_from(inputs.width)?),
            TritonValue::Pointer(device.lengths.ptr() as usize),
            TritonValue::Pointer(device.iota.ptr() as usize),
            TritonValue::I32(0),
            at(0), at(1), at(2), at(3), at(4), at(5),
            TritonValue::I32(0),
            TritonValue::I32(i32::try_from(inputs.rows)?),
            TritonValue::I32(i32::try_from(inputs.requests)?),
            TritonValue::I32(i32::try_from(inputs.topk)?),
        ];
        let grid = [u32::try_from(inputs.rows.div_ceil(BLOCK_T))?, 1, 1];
        // SAFETY: the outputs, the iota row and the inputs stay at these addresses until later
        // work on this stream consumes the outputs.
        unsafe { kernel.launch(grid, &values, super::PER_THREAD_STREAM) }
    })
}

/// The combine's arithmetic on the host (SGLang's kernel row by row, with the stride-0 top-k
/// row), for tests.
#[cfg(test)]
pub(super) fn combine_reference(inputs: &C128Inputs) -> (Vec<i32>, Vec<i32>) {
    let width = inputs.width;
    let mut indices = vec![-1; inputs.rows * width];
    let mut lengths = vec![0; inputs.rows];
    for row in 0..inputs.rows {
        let owned = (row as i32) < inputs.query_start_loc[inputs.requests];
        if !owned {
            continue;
        }
        let request = inputs.query_start_loc[1..].iter().filter(|&&start| start <= row as i32).count()
            .min(inputs.requests - 1);
        let pos = inputs.query_pos[row];
        let gather_start = inputs.seq_lens[request] - inputs.gather_lens[request];
        let topk_len = ((pos + 1) / RATIO as i32).min(inputs.topk as i32).max(0) as usize;
        let swa_len = (pos + 1).min(SWA_WINDOW as i32).max(0) as usize;
        let out = &mut indices[row * width..(row + 1) * width];
        // The top-k row is 0..LONG_C128_ENTRIES: every id is live.
        for (j, dst) in out[..topk_len].iter_mut().enumerate() {
            *dst = j as i32 + inputs.compressed_base[request];
        }
        let swa_start = inputs.swa_base[request] + pos - swa_len as i32 + 1 - gather_start;
        for (j, dst) in out[topk_len..topk_len + swa_len].iter_mut().enumerate() {
            *dst = swa_start + j as i32;
        }
        lengths[row] = (topk_len + swa_len) as i32;
    }
    (indices, lengths)
}

/// The first row (and column) where the device rows differ from the host plan's, for the check.
pub(super) fn first_difference(
    width: usize, device: (&[i32], &[i32]), host: (&[i32], &[i32]),
) -> Option<(usize, Option<usize>)> {
    let rows = host.1.len();
    if device.0.len() != host.0.len() || device.1.len() != rows || host.0.len() != rows * width {
        return Some((0, None));
    }
    (0..rows).find_map(|row| {
        if device.1[row] != host.1[row] {
            return Some((row, None));
        }
        let range = row * width..(row + 1) * width;
        device.0[range.clone()].iter().zip(&host.0[range]).position(|(a, b)| a != b).map(|column| (row, Some(column)))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pro_schedule::{RequestId, SlotId};

    fn span(index: usize, tokens: std::ops::Range<usize>, positions: std::ops::Range<usize>) -> SequenceSpan {
        SequenceSpan {
            request: RequestId { epoch: 1, ordinal: index as u64 + 1 },
            slot: SlotId { owner: 0, index, generation: 1 },
            positions,
            tokens,
            sample: true,
        }
    }

    #[test]
    fn the_switch_is_on_unless_zero() {
        assert!(switch_from(None) && switch_from(Some("1")));
        assert!(!switch_from(Some("0")));
    }

    /// The cubins cover every width a long C128 layer can have, each a width the long FlashMLA
    /// bridge admits (multiples of 128 up to kPrefillWidth), and nothing else.
    #[test]
    fn the_widths_are_every_long_c128_width() {
        let all: Vec<usize> = widths().collect();
        assert_eq!(all.len(), 64);
        assert_eq!((all[0], all[63]), (256, 8320));
        let produced: std::collections::BTreeSet<usize> = (1..=LONG_C128_ENTRIES).map(width_for).collect();
        assert!(produced.iter().copied().eq(all.iter().copied()));
        let bridge = super::super::long_geometry::LONG_PREFILL_INDEX_WIDTH;
        assert!(all.iter().all(|&width| width % 128 == 0 && width <= bridge));
        assert_eq!(bridge, 8320);
        // The first long block (2,400 C4 keys, across 9,472) and the block ending at 1M.
        assert_eq!(width_for(9600 / 128), 256);
        assert_eq!(width_for((1 << 20) / 128), 8320);
    }

    /// The inputs of a mixed step: compressed regions of the longest span's top-k per request,
    /// then the SWA unions; padding rows and rows past the spans read nothing.
    #[test]
    fn inputs_lay_out_padded_compressed_regions_then_the_swa_unions() {
        let spans = [span(0, 0..8, 600..605), span(1, 8..24, 10..20)];
        let inputs = C128Inputs::new(&spans, 24).unwrap();
        assert_eq!((inputs.topk, inputs.width, inputs.compressed_rows), (4, 256, 8));
        assert_eq!(inputs.query_start_loc, [0, 8, 24]);
        assert_eq!(&inputs.query_pos[..8], &[600, 601, 602, 603, 604, -1, -1, -1]);
        assert_eq!(inputs.compressed_base, [0, 4]);
        assert_eq!(inputs.gather_lens, [605 - 473, 20]);
        assert_eq!(inputs.swa_base, [8, 8 + 132]);
        assert_eq!(inputs.swa_rows, 132 + 20);
        let (indices, lengths) = combine_reference(&inputs);
        assert_eq!(lengths[0], 4 + 128);
        assert_eq!(&indices[..5], &[0, 1, 2, 3, 8 + 600 - 127 - 473]);
        assert!(lengths[5..8].iter().all(|&length| length == 0));
        assert_eq!(lengths[8], 11);
        assert_eq!(indices[8 * 256], 8 + 132);
        assert_eq!(inputs.bytes().len(), input_bytes(8192));
        assert!(input_offsets(CAPACITY).iter().all(|offset| offset % 16 == 0));
        // A long prefill block's 8192 rows fit; rows past the spans or the block, more requests
        // than a step holds and non-contiguous spans are refused.
        assert!(C128Inputs::new(&[span(0, 0..8192, 2048..10_240)], 8192).is_ok());
        assert!(C128Inputs::new(&spans, 32).is_err());
        assert!(C128Inputs::new(&[span(0, 0..8193, 0..8193)], 8193).is_err());
        assert!(C128Inputs::new(&[span(0, 1..8, 0..7)], 8).is_err());
        let many: Vec<_> = (0..33).map(|index| span(index, index..index + 1, 0..1)).collect();
        assert!(C128Inputs::new(&many, 33).is_err());
        assert!(C128Inputs::new(&many[..32], 32).is_ok());
    }

    #[test]
    fn the_first_difference_names_the_row_and_column() {
        let host = (vec![1, 2, -1, 3, 4, -1], vec![2, 2]);
        assert_eq!(first_difference(3, (&host.0, &host.1), (&host.0, &host.1)), None);
        let mut indices = host.0.clone();
        indices[4] = 9;
        assert_eq!(first_difference(3, (&indices, &host.1), (&host.0, &host.1)), Some((1, Some(1))));
        assert_eq!(first_difference(3, (&host.0, &[2, 3]), (&host.0, &host.1)), Some((1, None)));
        assert_eq!(first_difference(3, (&host.0[..3], &host.1), (&host.0, &host.1)), Some((0, None)));
    }
}
