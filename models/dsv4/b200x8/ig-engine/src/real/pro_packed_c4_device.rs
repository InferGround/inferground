//! Item B4, C4 part (`IG_PRO_C4_DEVICE_PLAN=1`, with `IG_PRO_VARLEN_RESIDENT_META=1`;
//! default off): a varlen prefill step's C4 layers select and plan on the device, the
//! way SGLang's sparse prefill does (`SGLANG_OPT_FLASHMLA_SPARSE_PREFILL`, on by
//! default in 297e54fd). The paged score and TopK write each token row's raw
//! request-local C4 ids into a device `[rows, 1024]` buffer (no host read-back), and
//! SGLang's Triton `_combine_topk_swa_indices_kernel` turns them, with the step's
//! per-request bases, into the BF16 sparse prefill's indices and lengths. Those are
//! the ones `gather_plan` builds on the host: workspace = each request's live
//! compressed rows, then each request's SWA union; a row reads
//! `[compressed_base + id ... | swa_base + pos - gather_start ... | -1]`.
//!
//! The per-request inputs depend only on the step's spans, so they are built once
//! a step and stay resident (with the score metadata) for all C4 layers.
//!
//! Kernels: SGLang 297e54fd's own cubins, rebuilt offline byte for byte from its
//! Triton cache (SEARCH_STEPS 1 to 5) and, for SEARCH_STEPS 6 (32 requests), compiled
//! from the same source and toolchain with only that constexpr changed.

use super::{ProPackedArtifact, Result};
use crate::pro_schedule::SequenceSpan;
use crate::real::pro_d4a::{TritonKernel, TritonLib, TritonParam, TritonValue};
use ig_kernels::DeviceBuf;
use std::cell::RefCell;
use std::sync::Arc;

/// The Triton launch library and the C4 combine cubins (ratio 4, width 1152,
/// window 128, BLOCK_T 2, two warps, no dynamic shared memory), one per SEARCH_STEPS.
pub struct ProC4CombineArtifacts<'a> {
    pub launcher: ProPackedArtifact<'a>,
    pub kernels: Vec<(u32, ProPackedArtifact<'a>)>,
}

const KERNEL: &str = "_combine_topk_swa_indices_kernel";
/// The combined row width: ceil_align(1024 + 128, 128).
pub(super) const WIDTH: usize = 1152;
pub(super) const TOPK: usize = 1024;
const WINDOW: usize = 128;
const RATIO: usize = 4;
const BLOCK_T: usize = 2;
/// Token rows of a varlen block (the admitted packed rows): the block capacity, 1024, or
/// 2048 with the 2048-row variable prefill (`varlen::block_capacity`, fixed at startup
/// before the install sizes the raw TopK buffer). The combine takes its rows at run time.
pub(super) fn max_rows() -> usize {
    super::varlen::block_capacity()
}
/// Requests of one rank's step (planner slots per owner).
pub(super) const MAX_REQUESTS: usize = 32;
/// Runtime parameters in the receipt's order (the two Triton scratch pointers are
/// appended by the launch library). swa_indices_ptr and swa_lengths_ptr are folded
/// (EXPLICIT_SWA is off); the three strides must be 0 mod 16 and every pointer 16-byte aligned.
const PARAMS: [TritonParam; 15] = {
    use TritonParam::{Pointer as P, I32 as I};
    [P, I, P, P, I, P, P, P, P, P, P, I, I, I, I]
};

struct C4Device {
    /// (SEARCH_STEPS, kernel), ascending.
    combine: Vec<(u32, TritonKernel)>,
    /// Raw TopK ids by token row, `[max_rows(), TOPK]` i32.
    ids: DeviceBuf,
    /// 0..TOPK, read with stride 0 by a step whose requests all select their whole prefix.
    iota: DeviceBuf,
    _lib: Arc<TritonLib>,
}

std::thread_local! {
    static C4_DEVICE: RefCell<Option<C4Device>> = const { RefCell::new(None) };
}

/// Open the combine cubins for this rank thread (once, at startup).
pub(crate) fn install(owner: &crate::real::pro_ops::ProOperatorOwner, artifacts: &ProC4CombineArtifacts<'_>) -> Result<()> {
    artifacts.launcher.verify()?;
    let lib = TritonLib::open(artifacts.launcher.path)?;
    let mut combine = Vec::with_capacity(artifacts.kernels.len());
    for (steps, artifact) in &artifacts.kernels {
        artifact.verify()?;
        let cubin = std::fs::read(artifact.path)?;
        combine.push((*steps, TritonKernel::from_cubin(Arc::clone(&lib), owner.device, &cubin, KERNEL, PARAMS.to_vec(), 2, 0)?));
    }
    combine.sort_by_key(|(steps, _)| *steps);
    let needed = search_steps(MAX_REQUESTS);
    if !combine.iter().any(|(steps, _)| *steps >= needed) {
        return Err(format!("Pro C4 combine needs a SEARCH_STEPS >= {needed} cubin").into());
    }
    let rows = max_rows();
    owner.budget(((rows + 1) * TOPK * 4) as u64)?;
    let ids = DeviceBuf::alloc(rows * TOPK * 4)?;
    let mut iota = DeviceBuf::alloc(TOPK * 4)?;
    let values: Vec<i32> = (0..TOPK as i32).collect();
    iota.write(0, ig_kernels::as_bytes(&values))?;
    ig_kernels::sync_per_thread()?;
    C4_DEVICE.with(|cell| {
        let mut cell = cell.borrow_mut();
        if cell.is_some() {
            return Err("Pro C4 combine is already installed".into());
        }
        *cell = Some(C4Device { combine, ids, iota, _lib: lib });
        Ok(())
    })
}

/// Whether this thread runs a varlen step's C4 layers on the device.
pub(crate) fn enabled() -> bool {
    super::varlen::resident_kind(super::varlen::ResidentKind::C4Score)
        && crate::pro_host::settings::on("IG_PRO_C4_DEVICE_PLAN")
        && C4_DEVICE.with(|cell| cell.borrow().is_some())
}

/// `IG_PRO_C4_DEVICE_PLAN_CHECK=1`: also select and plan on the host, read the device
/// indices and lengths back and require them equal (a diagnostic; it drains).
pub(crate) fn check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_PRO_C4_DEVICE_PLAN_CHECK").as_deref() == Ok("1"))
}

/// SGLang's `max(num_reqs, 1).bit_length()`.
pub(super) fn search_steps(requests: usize) -> u32 {
    usize::BITS - requests.max(1).leading_zeros()
}

/// The raw TopK buffer (`[max_rows(), TOPK]` i32) the device score writes by token row.
pub(super) fn ids_view() -> Result<DeviceBuf> {
    C4_DEVICE.with(|cell| {
        let cell = cell.borrow();
        let device = cell.as_ref().ok_or("Pro C4 combine is not installed")?;
        Ok(DeviceBuf::from_dev_ptr(device.ids.ptr().cast_mut(), device.ids.bytes()))
    })
}

/// Where a step's combine reads its raw ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TopkSource {
    /// The device score's `[rows, TOPK]` buffer.
    Scored,
    /// Every request selects its whole live prefix (`0..live`, live <= TOPK):
    /// one 0..TOPK row read with stride 0.
    Prefix,
}

/// One step's device selection, shared by its C4 layers: the combine inputs, the
/// device address of their resident copy and where the raw ids come from.
pub(super) struct DeviceStep {
    pub(super) inputs: CombineInputs,
    pub(super) base: *const std::ffi::c_void,
    pub(super) source: TopkSource,
}

impl DeviceStep {
    /// The resident score metadata's part offsets (positions, live, tables, combine inputs)
    /// for a block capacity of `rows` token rows.
    #[cfg(test)]
    const fn aligned_meta_offsets(rows: usize) -> [usize; 4] {
        [
            super::c4_index::DEVICE_META_POSITIONS, super::c4_index::device_meta_live(rows),
            super::c4_index::device_meta_table(rows), super::c4_index::device_meta_combine(rows),
        ]
    }
}

/// The per-request inputs of one step's combine, in SGLang's layout: i32
/// `query_start_loc[requests + 1]`, `query_pos[rows]` (-1 for padding rows, which
/// then read nothing), and per request `seq_lens`, `gather_lens`, `compressed_base`
/// and `swa_base`. Each array starts 16-byte aligned (the cubins assume it).
#[derive(Debug, PartialEq, Eq)]
pub(super) struct CombineInputs {
    pub(super) rows: usize,
    /// The block capacity whose resident layout [`Self::bytes`] fills ([`input_offsets`]).
    pub(super) capacity: usize,
    pub(super) requests: usize,
    pub(super) query_start_loc: Vec<i32>,
    pub(super) query_pos: Vec<i32>,
    pub(super) seq_lens: Vec<i32>,
    pub(super) gather_lens: Vec<i32>,
    pub(super) compressed_base: Vec<i32>,
    pub(super) swa_base: Vec<i32>,
}

/// Byte offsets of the six arrays in [`CombineInputs::bytes`] for a block capacity of `rows`.
pub(super) const fn input_offsets(rows: usize) -> [usize; 6] {
    let qsl = 0;
    let pos = qsl + (MAX_REQUESTS + 1).div_ceil(4) * 16;
    let seq = pos + rows * 4;
    let gather = seq + MAX_REQUESTS * 4;
    let compressed = gather + MAX_REQUESTS * 4;
    let swa = compressed + MAX_REQUESTS * 4;
    [qsl, pos, seq, gather, compressed, swa]
}
pub(super) const fn input_bytes(rows: usize) -> usize {
    input_offsets(rows)[5] + MAX_REQUESTS * 4
}

impl CombineInputs {
    /// `spans` in token order, contiguous from row 0 (the plan's own rule); `rows`
    /// the block's token rows.
    pub(super) fn new(spans: &[SequenceSpan], rows: usize) -> Result<Self> {
        let capacity = max_rows();
        if spans.is_empty() || spans.len() > MAX_REQUESTS || rows > capacity {
            return Err("Pro C4 combine step exceeds its requests or rows".into());
        }
        let mut inputs = Self {
            rows,
            capacity,
            requests: spans.len(),
            query_start_loc: Vec::with_capacity(spans.len() + 1),
            query_pos: vec![-1; rows],
            seq_lens: Vec::with_capacity(spans.len()),
            gather_lens: Vec::with_capacity(spans.len()),
            compressed_base: Vec::with_capacity(spans.len()),
            swa_base: Vec::with_capacity(spans.len()),
        };
        let mut next = 0;
        let mut compressed = 0;
        let mut swa = 0;
        for span in spans {
            if span.tokens.start != next || span.tokens.end > rows || span.positions.len() > span.tokens.len() {
                return Err("Pro C4 combine spans are not contiguous token rows".into());
            }
            next = span.tokens.end;
            let first = span.positions.start.saturating_sub(WINDOW - 1);
            inputs.query_start_loc.push(i32::try_from(span.tokens.start)?);
            for (row, position) in span.tokens.clone().zip(span.positions.clone()) {
                inputs.query_pos[row] = i32::try_from(position)?;
            }
            inputs.seq_lens.push(i32::try_from(span.positions.end)?);
            inputs.gather_lens.push(i32::try_from(span.positions.end - first)?);
            inputs.compressed_base.push(i32::try_from(compressed)?);
            inputs.swa_base.push(i32::try_from(swa)?);
            compressed += span.positions.end / RATIO;
            swa += span.positions.end - first;
        }
        inputs.query_start_loc.push(i32::try_from(next)?);
        // The workspace's SWA union follows every request's compressed rows.
        for base in &mut inputs.swa_base {
            *base += i32::try_from(compressed)?;
        }
        Ok(inputs)
    }

    /// The resident layout ([`input_offsets`], [`input_bytes`] bytes of the capacity).
    pub(super) fn bytes(&self) -> Vec<u8> {
        let mut bytes = vec![0u8; input_bytes(self.capacity)];
        for (offset, values) in input_offsets(self.capacity).into_iter().zip([
            &self.query_start_loc, &self.query_pos, &self.seq_lens, &self.gather_lens, &self.compressed_base, &self.swa_base,
        ]) {
            let data = ig_kernels::as_bytes(values);
            bytes[offset..offset + data.len()].copy_from_slice(data);
        }
        bytes
    }
}

/// Launch the combine on this per-thread stream: `inputs_base` is the device copy of
/// [`CombineInputs::bytes`]; `indices` (`[rows, WIDTH]`) and `lengths` (`[rows]`) the
/// sparse prefill workspace's.
pub(super) fn combine(
    inputs: &CombineInputs, inputs_base: *const std::ffi::c_void, source: TopkSource,
    indices: &DeviceBuf, lengths: &DeviceBuf,
) -> Result<()> {
    if indices.bytes() < inputs.rows * WIDTH * 4 || lengths.bytes() < inputs.rows * 4 {
        return Err("Pro C4 combine outputs are smaller than the step's rows".into());
    }
    C4_DEVICE.with(|cell| {
        let cell = cell.borrow();
        let device = cell.as_ref().ok_or("Pro C4 combine is not installed")?;
        let needed = search_steps(inputs.requests);
        let kernel = &device.combine.iter().find(|(steps, _)| *steps >= needed)
            .ok_or("Pro C4 combine has no cubin for the step's requests")?.1;
        let (topk, stride) = match source {
            TopkSource::Scored => (device.ids.ptr(), TOPK),
            TopkSource::Prefix => (device.iota.ptr(), 0),
        };
        let offsets = input_offsets(inputs.capacity);
        let at = |index: usize| TritonValue::Pointer(inputs_base as usize + offsets[index]);
        let values = [
            TritonValue::Pointer(indices.ptr() as usize),
            TritonValue::I32(WIDTH as i32),
            TritonValue::Pointer(lengths.ptr() as usize),
            TritonValue::Pointer(topk as usize),
            TritonValue::I32(stride as i32),
            at(0), at(1), at(2), at(3), at(4), at(5),
            TritonValue::I32(0),
            TritonValue::I32(inputs.rows as i32),
            TritonValue::I32(inputs.requests as i32),
            TritonValue::I32(TOPK as i32),
        ];
        let grid = [inputs.rows.div_ceil(BLOCK_T) as u32, 1, 1];
        // SAFETY: the outputs, the raw ids and the resident inputs stay at these
        // addresses until later work on this stream consumes the outputs.
        unsafe { kernel.launch(grid, &values, super::PER_THREAD_STREAM) }
    })
}

/// The combine's arithmetic on the host (SGLang's kernel, row by row), for tests:
/// `topk(row)` is the row's raw ids (at least its live count of them).
#[cfg(test)]
pub(super) fn combine_reference(inputs: &CombineInputs, topk: impl Fn(usize) -> Vec<i32>) -> (Vec<i32>, Vec<i32>) {
    let mut indices = vec![-1; inputs.rows * WIDTH];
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
        let topk_len = ((pos + 1) / RATIO as i32).min(TOPK as i32).max(0) as usize;
        let swa_len = (pos + 1).min(WINDOW as i32).max(0) as usize;
        let ids = topk(row);
        let out = &mut indices[row * WIDTH..(row + 1) * WIDTH];
        for (j, dst) in out[..topk_len].iter_mut().enumerate() {
            *dst = if ids[j] >= 0 { ids[j] + inputs.compressed_base[request] } else { -1 };
        }
        let swa_start = inputs.swa_base[request] + pos - swa_len as i32 + 1 - gather_start;
        for (j, dst) in out[topk_len..topk_len + swa_len].iter_mut().enumerate() {
            *dst = swa_start + j as i32;
        }
        lengths[row] = (topk_len + swa_len) as i32;
    }
    (indices, lengths)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pro_flashmla_v4::Compression;
    use crate::pro_schedule::{RequestId, SlotId};

    /// The combine inputs built from a step's spans, run through SGLang's arithmetic,
    /// give exactly the host `gather_plan`'s indices and lengths (same workspace layout).
    #[test]
    fn combine_inputs_reproduce_the_host_gather_plan() {
        let (pages, _, step) = super::super::tests::prepared_mixed_chunks();
        let spans = &step.ranks[super::super::tests::OWNER].sequences;
        let selections: Vec<_> = spans.iter().map(super::super::tests::causal_c4_rows).collect();
        let sequences: Vec<_> = spans.iter().zip(&selections)
            .map(|(span, ids)| super::super::ProPackedSequence { span, c4_selection: ids })
            .collect();
        let gather = super::super::bf16_prefill::make_bf16_gather(&pages, step.id, Compression::C4, &sequences).unwrap();
        let (swa, extra, width, lengths) = gather.geometry();
        assert_eq!(width, WIDTH);
        let rows = lengths.len();
        let inputs = CombineInputs::new(spans, rows).unwrap();
        assert_eq!(inputs.swa_base.last().map(|&base| base as usize), Some(extra + swa - inputs.gather_lens.last().copied().unwrap() as usize));
        let topk = |row: usize| {
            let (span, ids) = spans.iter().zip(&selections).find(|(span, _)| span.tokens.contains(&row)).unwrap();
            let stride = ids.len() / span.tokens.len();
            let local = row - span.tokens.start;
            ids[local * stride..(local + 1) * stride].to_vec()
        };
        let (indices, combined_lengths) = combine_reference(&inputs, topk);
        assert_eq!(combined_lengths, lengths);
        assert_eq!(indices, gather.indices());
        // Every request selecting its whole prefix reads one 0..TOPK row (stride 0).
        let prefix = |_row: usize| (0..TOPK as i32).collect::<Vec<_>>();
        let (prefix_indices, _) = combine_reference(&inputs, prefix);
        for row in 0..rows {
            let length = lengths[row] as usize;
            let live = ((inputs.query_pos[row] + 1) / 4).max(0) as usize;
            let request = spans.iter().position(|span| span.tokens.contains(&row)).unwrap();
            let base = inputs.compressed_base[request];
            assert!((0..live.min(TOPK)).all(|j| prefix_indices[row * WIDTH + j] == base + j as i32));
            assert_eq!(prefix_indices[row * WIDTH + live.min(TOPK)..row * WIDTH + length],
                       indices[row * WIDTH + live.min(TOPK)..row * WIDTH + length]);
        }
    }

    /// Padding rows (past a span's real positions) read nothing; rows past the last
    /// request too. SEARCH_STEPS follows SGLang's bit_length rule.
    #[test]
    fn padding_rows_read_nothing_and_search_steps_cover_the_requests() {
        let span = |positions: std::ops::Range<usize>, tokens: std::ops::Range<usize>| SequenceSpan {
            request: RequestId { epoch: 1, ordinal: 1 },
            slot: SlotId { owner: 0, index: 0, generation: 1 },
            positions,
            tokens,
            sample: true,
        };
        let spans = [span(600..605, 0..8), span(10..20, 8..24)];
        let inputs = CombineInputs::new(&spans, 32).unwrap();
        assert_eq!(inputs.query_start_loc, [0, 8, 24]);
        assert_eq!(&inputs.query_pos[..8], &[600, 601, 602, 603, 604, -1, -1, -1]);
        assert!(inputs.query_pos[24..].iter().all(|&pos| pos == -1));
        assert_eq!(inputs.compressed_base, [0, 151]);
        assert_eq!(inputs.gather_lens, [605 - 473, 20]);
        assert_eq!(inputs.swa_base, [156, 156 + 132]);
        let (_, lengths) = combine_reference(&inputs, |_| (0..TOPK as i32).collect());
        assert_eq!(lengths[0], 150 + 128);
        assert!(lengths[5..8].iter().chain(&lengths[24..]).all(|&length| length == 0));
        assert_eq!(lengths[8], 2 + 11);
        assert_eq!([1, 2, 3, 4, 5, 31, 32].map(search_steps), [1, 2, 2, 3, 3, 5, 6]);
        let bytes = inputs.bytes();
        assert_eq!(inputs.capacity, 1024);
        assert_eq!(bytes.len(), input_bytes(1024));
        // Varlen 2048's layout keeps every array 16-byte aligned too.
        for rows in [1024, 2048] {
            assert!(input_offsets(rows).iter().all(|offset| offset % 16 == 0), "{rows}");
        }
        assert_eq!(input_bytes(2048) - input_bytes(1024), 1024 * 4);
    }
}

#[cfg(test)]
mod resident_tests {
    /// Resident blobs keep every part at an allocation-like alignment (an odd count of
    /// i64 slots once put the fused K plan off its 16-byte alignment).
    #[test]
    fn resident_parts_start_aligned() {
        let slots = [1i64, 2, 3];
        let plan = [7u8; 48];
        let (bytes, offsets) = super::super::varlen::pack_resident_fixed(&[(ig_kernels::as_bytes(&slots), 300), (&plan, 64)]).unwrap();
        assert_eq!(offsets, [0, 2 * super::super::varlen::RESIDENT_ALIGN]);
        assert_eq!(&bytes[offsets[1]..offsets[1] + 48], &plan);
        assert!(bytes[24..offsets[1]].iter().all(|&byte| byte == 0), "the slots' unused capacity is zero");
        assert_eq!(bytes.len(), offsets[1] + 48);
        assert!(super::super::varlen::pack_resident_fixed(&[(&plan, 16)]).is_err());
        assert_eq!(super::super::varlen::resident_capacity(&[300, 64]), 3 * super::super::varlen::RESIDENT_ALIGN);
        for rows in [1024, 2048] {
            assert!(super::DeviceStep::aligned_meta_offsets(rows).iter().all(|offset| offset % super::super::varlen::RESIDENT_ALIGN == 0));
        }
    }
}
