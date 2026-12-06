//! Expert-parallel transport: the eight-pointer symmetric buffer, dispatch and
//! combine (the device transport).
//!
//! What this module is for
//! ----------------------
//! The port's fused MoE ABI already takes `sym_buffer_ptrs: *const i64`, one
//! device address per rank, but the driver fills a one-element array, which is
//! correct only for `num_ranks == 1` (`layer0.rs:4248`). A wrong element is not
//! an addressing fault: the kernel would read or write another rank's range and
//! the symptom would be a numbers difference. This module builds the array for
//! real -- one segment per rank, its cudaIpc handle exchanged with the peers,
//! every peer segment opened as a device pointer -- and then uses it for the
//! dispatch/combine row movement.
//!
//! The contract
//! ------------
//! The semantics are the stage-2.1 reference's (`ds41f-ops::ep_dispatch`), not a
//! second reading of DeepInfer, and the tests here call that module directly
//! (`crosscheck` below) as well as re-deriving the same layout independently
//! (`reference`):
//!
//! * expert `e` lives on rank `e / experts_per_rank` (contiguous blocks);
//! * `topk_idx[t][k] < 0` is DeepEP's `-1` sentinel: the slot selects nothing;
//! * a token produces one expanded row per selected local expert, so two
//!   selected experts on one rank are two rows, not two tokens;
//! * a rank's expanded rows are ordered by local expert ascending, then by
//!   `src_token_global = src_rank * max_tokens_per_rank + src_local` ascending,
//!   then by slot ascending;
//! * local expert `i` starts at `align_up(end of i-1, expert_alignment)`; there
//!   is no padding after the last expert;
//! * row `r` of rank `d` is at `ptrs[d] + layout.data_offset + r*row_stride`
//!   (this is the `RecvRegion` arithmetic of the reference);
//! * combine does not apply the router weight -- the expert stage does that --
//!   it sums each token's rows on one rank in expanded order into a partial,
//!   adds the partials in ascending rank order, then adds the optional bias.
//!
//! Two bodies, one ABI
//! -------------------
//! * mock build: the segment is a file mapped `MAP_SHARED`, so eight threads of
//!   one process get eight distinct addresses and real shared memory. Every row
//!   copy, plan and barrier in this module is then exercised without a GPU.
//! * CUDA-ops build: `csrc/cuda/d41f_ep_cuda.cu` is the only definition of the
//!   entries and the transport is cudaIpc/P2P. The same calls run as eight
//!   processes on the node; that test is `#[ignore]`d and driven by
//!   `scripts/dsv41f/ep-p2p-node-selftest.sh`.
//! * a device build without that translation unit refuses every entry and
//!   reports mode `None`; `mode_tests` asserts the three cases, so a build
//!   cannot silently contain the wrong body.

// This group is delivered before its consumer: stage 3's EP forward is the
// first caller of the transport. Until then a non-test build has no user of
// this surface, and every entry is exercised by the tests below instead. The
// allow is scoped to this module so it cannot hide a dead entry anywhere else.
#![allow(dead_code)]
#![allow(clippy::too_many_arguments)]

use core::ffi::{c_char, c_void, CStr};

use crate::Tensor;

/// Hard ceiling of the transport; the node is one eight-GPU NVLink island and
/// the mega-MoE ABI fills an eight-element array.
pub const MAX_RANKS: usize = 8;

/// The reference's `-1` sentinel for "this slot selects no expert".
pub const MASKED_SLOT: i64 = -1;

/// `d41f_abi_lib.h` defines `D41F_DTYPE_I64` as 7 (`d41f_abi.h`'s table stops at
/// u8 because the vendor's top-k index tensor is the only i64 in the library
/// ABI). Mirrored here rather than reusing `ds41f_sys::abi::dtype`, which has no
/// i64 constant.
pub const DTYPE_I64: i32 = 7;

/// Which transport body this build linked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Device build with no compiled transport: every entry refuses.
    None,
    /// File-mapped host segments (mock build).
    Host,
    /// cudaIpc/P2P over `cudaMalloc` segments (CUDA-ops build).
    CudaIpc,
}

impl Mode {
    fn from_raw(value: i32) -> Mode {
        match value {
            1 => Mode::Host,
            2 => Mode::CudaIpc,
            _ => Mode::None,
        }
    }
}

/// Session geometry. Every rank must pass byte-identical values.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub num_ranks: i32,
    pub num_experts: i32,
    pub num_topk: i32,
    pub hidden: i32,
    pub max_tokens_per_rank: i32,
    pub expert_alignment: i32,
    /// 0 means the worst case for routing that selects an expert at most once
    /// per token: `num_ranks*max_tokens + (num_local_experts-1)*(alignment-1)`.
    pub row_capacity: i32,
    pub reserved: i32,
}

impl Default for Geometry {
    fn default() -> Self {
        Geometry {
            num_ranks: 1,
            num_experts: 1,
            num_topk: 1,
            hidden: 1,
            max_tokens_per_rank: 1,
            expert_alignment: 1,
            row_capacity: 0,
            reserved: 0,
        }
    }
}

impl Geometry {
    /// Geometric convenience constructor; `row_capacity` and `reserved` default.
    pub fn new(
        num_ranks: i32,
        num_experts: i32,
        num_topk: i32,
        hidden: i32,
        max_tokens_per_rank: i32,
        expert_alignment: i32,
    ) -> Self {
        Geometry {
            num_ranks,
            num_experts,
            num_topk,
            hidden,
            max_tokens_per_rank,
            expert_alignment,
            row_capacity: 0,
            reserved: 0,
        }
    }

    /// Experts owned by one rank.
    pub fn experts_per_rank(&self) -> i32 {
        self.num_experts / self.num_ranks
    }
}

/// Byte layout of one rank's segment; every field is a byte offset or a stride
/// except `capacity_rows`, `max_tokens_per_rank`, `num_local_experts`, `hidden`
/// and `num_ranks`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    pub segment_bytes: i64,
    pub header_offset: i64,
    pub counts_offset: i64,
    pub offsets_offset: i64,
    pub plan_dst_offset: i64,
    pub plan_row_offset: i64,
    pub meta_offset: i64,
    pub data_offset: i64,
    pub combine_offset: i64,
    pub combine_flags_offset: i64,
    pub meta_stride: i64,
    pub row_stride: i64,
    pub combine_row_stride: i64,
    pub capacity_rows: i64,
    pub max_tokens_per_rank: i64,
    pub num_local_experts: i64,
    pub hidden: i64,
    pub num_ranks: i64,
    pub reserved: i64,
}

impl Layout {
    /// Byte offset of expanded row `row` from the segment base; the expression
    /// the kernels use (`d41f_ep_row_ptr`).
    pub fn row_offset(&self, row: usize) -> i64 {
        self.data_offset + row as i64 * self.row_stride
    }

    /// Byte offset of row `row`'s metadata.
    pub fn meta_offset_of(&self, row: usize) -> i64 {
        self.meta_offset + row as i64 * self.meta_stride
    }
}

/// Rendezvous parameters for one rank of one session.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PeerConfig {
    pub rendezvous_dir: *const c_char,
    pub session_tag: *const c_char,
    pub geometry: Geometry,
    pub rank: i32,
    /// Device build: `>= 0` selects the local device, `< 0` keeps the caller's.
    /// A host build rejects `>= 0` (there is no device to select).
    pub device: i32,
    /// 0 means 60000 ms.
    pub timeout_ms: i32,
    pub reserved: i32,
}

/// The transport handle; `ptrs` is the array the mega-MoE ABI calls
/// `sym_buffer_ptrs`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PeerSet {
    pub ptrs: [i64; MAX_RANKS],
    pub base: i64,
    pub segment_bytes: i64,
    pub session_cookie: i64,
    pub geometry: Geometry,
    pub num_ranks: i32,
    pub rank: i32,
    pub mode: i32,
    pub is_open: i32,
}

impl Default for PeerSet {
    fn default() -> Self {
        PeerSet {
            ptrs: [0; MAX_RANKS],
            base: 0,
            segment_bytes: 0,
            session_cookie: 0,
            geometry: Geometry::default(),
            num_ranks: 0,
            rank: 0,
            mode: 0,
            is_open: 0,
        }
    }
}

impl PeerSet {
    /// The pointer array in exactly the form `d41f_mega_moe_args` wants:
    /// `num_ranks` device addresses indexed by rank, `ptrs[rank] == base`.
    pub fn sym_buffer_ptrs(&self) -> *const i64 {
        self.ptrs.as_ptr()
    }

    /// The eight device pointers as a slice over `num_ranks` entries.
    pub fn rank_ptrs(&self) -> &[i64] {
        &self.ptrs[..self.num_ranks as usize]
    }
}

/// Dispatch arguments.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DispatchArgs {
    pub peers: *mut PeerSet,
    pub x: *const Tensor,
    pub topk_idx: *const Tensor,
    pub topk_weights: *const Tensor,
    pub num_tokens: i32,
    pub reserved: i32,
    pub num_expanded_rows: *mut i32,
}

/// Combine arguments.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CombineArgs {
    pub peers: *mut PeerSet,
    pub expert_out: *const Tensor,
    pub bias: *const Tensor,
    pub y: *mut Tensor,
    pub num_tokens: i32,
    pub reserved: i32,
}

extern "C" {
    fn d41f_ep_peer_mode() -> i32;
    fn d41f_ep_segment_layout(geometry: *const Geometry, out: *mut Layout) -> i32;
    fn d41f_ep_plan_compute(
        geometry: *const Geometry,
        local_rank: i32,
        counts: *const i32,
        recv_counts: *mut i32,
        block_base: *mut i32,
        total_rows: *mut i32,
    ) -> i32;
    fn d41f_ep_peer_create(config: *const PeerConfig, out: *mut PeerSet) -> i32;
    fn d41f_ep_peer_create_sized(
        config: *const PeerConfig,
        segment_bytes: i64,
        out: *mut PeerSet,
    ) -> i32;
    fn d41f_ep_peer_destroy(set: *mut PeerSet) -> i32;
    fn d41f_ep_peer_barrier(set: *mut PeerSet, phase: *const c_char) -> i32;
    fn d41f_ep_peer_selftest(set: *mut PeerSet, rounds: i32) -> i32;
    fn d41f_ep_dispatch(args: *const DispatchArgs, stream: *mut c_void) -> i32;
    fn d41f_ep_combine(args: *const CombineArgs, stream: *mut c_void) -> i32;
    /// The transport's two device rules for a peer handle. Shared host code
    /// (csrc/d41f_ep_ops.cpp) rather than statements inside the cudaIpc body, so
    /// the numbers a device produces can be replayed without a device.
    fn d41f_ep_handle_device_check(recorded: i32, allocation: i32) -> i32;
    fn d41f_ep_mapping_device_check(attributed: i32, peer: i32, current: i32) -> i32;
    fn d41f_last_error() -> *const c_char;
}

fn last_error() -> String {
    // SAFETY: the shim owns a thread-local NUL-terminated message.
    let pointer = unsafe { d41f_last_error() };
    if pointer.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(pointer) }.to_string_lossy().into_owned()
}

fn status(code: i32) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(last_error())
    }
}

/// Which transport body this build linked. See the module docs.
pub fn mode() -> Mode {
    // SAFETY: no arguments; returns a constant.
    Mode::from_raw(unsafe { d41f_ep_peer_mode() })
}

/// Byte layout of one rank's segment for `geometry`.
pub fn segment_layout(geometry: &Geometry) -> Result<Layout, String> {
    let mut layout = Layout::default();
    // SAFETY: both pointers are live POD for the call.
    status(unsafe { d41f_ep_segment_layout(geometry, &mut layout) })?;
    Ok(layout)
}

/// One rank's receive plan: the local expert offsets, the rows each source rank
/// contributes, and the absolute row where each source's block starts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// `[local_expert]` first row of each local expert (after alignment padding).
    pub offsets: Vec<usize>,
    /// `[local_expert]` rows received per local expert (padding excluded).
    pub counts: Vec<usize>,
    /// `[src][local_expert]` absolute row where `src`'s block starts.
    pub block_base: Vec<Vec<usize>>,
    /// `num_expanded_tokens`, including padding between experts.
    pub total_rows: usize,
}

/// Compute one rank's receive plan from the global send-count matrix
/// `counts[src][dst][local_expert]`. Pure host arithmetic: no transport, no
/// device. This is the address contract; `dispatch` uses the same function.
pub fn plan_compute(geometry: &Geometry, local_rank: usize, counts: &[i32]) -> Result<Plan, String> {
    let ranks = geometry.num_ranks.max(0) as usize;
    let local = geometry.experts_per_rank().max(0) as usize;
    if counts.len() != ranks * ranks * local {
        return Err(format!(
            "plan_compute: counts has {} entries, expected {} ranks^2 * {} local experts",
            counts.len(),
            ranks,
            local
        ));
    }
    let mut recv_counts = vec![0i32; ranks * local];
    let mut block_base = vec![0i32; ranks * local];
    let mut total = 0i32;
    // SAFETY: the vectors hold exactly the array lengths the entry expects.
    status(unsafe {
        d41f_ep_plan_compute(
            geometry,
            local_rank as i32,
            counts.as_ptr(),
            recv_counts.as_mut_ptr(),
            block_base.as_mut_ptr(),
            &mut total,
        )
    })?;
    let mut offsets = vec![0usize; local];
    let mut per_expert = vec![0usize; local];
    for expert in 0..local {
        offsets[expert] = block_base[expert] as usize;
        per_expert[expert] = (0..ranks)
            .map(|src| recv_counts[src * local + expert] as usize)
            .sum();
    }
    Ok(Plan {
        offsets,
        counts: per_expert,
        block_base: (0..ranks)
            .map(|src| {
                (0..local)
                    .map(|expert| block_base[src * local + expert] as usize)
                    .collect()
            })
            .collect(),
        total_rows: total as usize,
    })
}

/// Allocate this rank's segment, exchange handles with every peer, open all of
/// them, and return the eight-entry pointer array.
pub fn peer_create(config: &PeerConfig) -> Result<PeerSet, String> {
    let mut set = PeerSet::default();
    // SAFETY: `config` and `set` are live POD; the strings inside `config` are
    // NUL-terminated and outlive the call.
    status(unsafe { d41f_ep_peer_create(config, &mut set) })?;
    Ok(set)
}

/// The same allocation and exchange as [`peer_create`] with a caller-chosen
/// segment size, so a consumer whose buffer is larger than the dispatch layout
/// (the fused MoE's symmetric buffer) still gets the transport's pointer array.
///
/// `segment_bytes` must be at least `segment_layout(geometry).segment_bytes`;
/// the tail past the layout is not touched by the transport.
pub fn peer_create_sized(config: &PeerConfig, segment_bytes: i64) -> Result<PeerSet, String> {
    let mut set = PeerSet::default();
    // SAFETY: `config` and `set` are live POD; the strings inside `config` are
    // NUL-terminated and outlive the call.
    status(unsafe { d41f_ep_peer_create_sized(config, segment_bytes, &mut set) })?;
    Ok(set)
}

/// Barrier, close peer mappings, free the segment.
pub fn peer_destroy(set: &mut PeerSet) -> Result<(), String> {
    // SAFETY: `set` was produced by `peer_create`; a zeroed set is a no-op.
    status(unsafe { d41f_ep_peer_destroy(set) })
}

/// Rendezvous barrier with a diagnostic phase label.
pub fn peer_barrier(set: &mut PeerSet, phase: &str) -> Result<(), String> {
    let label = std::ffi::CString::new(phase).map_err(|_| "phase label contains a NUL".to_string())?;
    // SAFETY: the set is live and the label is NUL-terminated.
    status(unsafe { d41f_ep_peer_barrier(set, label.as_ptr()) })
}

/// Transport self-test: fill this rank's segment with a rank/round pattern,
/// barrier, read every peer through the pointer array, compare, barrier.
pub fn peer_selftest(set: &mut PeerSet, rounds: i32) -> Result<(), String> {
    // SAFETY: the set is live.
    status(unsafe { d41f_ep_peer_selftest(set, rounds) })
}

/// Outcome of one dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchOutcome {
    /// `num_expanded_tokens` this rank received, padding included.
    pub num_expanded_rows: i32,
}

/// Distribute this rank's tokens to their owning ranks.
pub fn dispatch(
    set: &mut PeerSet,
    x: &Tensor,
    topk_idx: &Tensor,
    topk_weights: &Tensor,
    num_tokens: i32,
) -> Result<DispatchOutcome, String> {
    let mut expanded = 0i32;
    let mut args = DispatchArgs {
        peers: set,
        x,
        topk_idx,
        topk_weights,
        num_tokens,
        reserved: 0,
        num_expanded_rows: &mut expanded,
    };
    // SAFETY: every descriptor and the set are live for the call; the entry
    // mutates the peer set's barrier sequence, not the arguments.
    status(unsafe { d41f_ep_dispatch(&mut args, crate::stream::entry_or_refuse("d41f_ep_dispatch")) })?;
    Ok(DispatchOutcome {
        num_expanded_rows: expanded,
    })
}

/// Sum the expert rows back onto their source tokens.
///
/// `expert_out` is `[rows, hidden]` already multiplied by the router weight, or
/// `None` to use the dispatched rows themselves (the in-place identity case).
/// `bias` is the optional shared-expert output; `y` is `[num_tokens, hidden]`.
pub fn combine(
    set: &mut PeerSet,
    expert_out: Option<&Tensor>,
    bias: Option<&Tensor>,
    y: &mut Tensor,
    num_tokens: i32,
) -> Result<(), String> {
    let mut args = CombineArgs {
        peers: set,
        expert_out: expert_out.map_or(core::ptr::null(), |t| t as *const Tensor),
        bias: bias.map_or(core::ptr::null(), |t| t as *const Tensor),
        y,
        num_tokens,
        reserved: 0,
    };
    // SAFETY: as `dispatch`.
    status(unsafe { d41f_ep_combine(&mut args, crate::stream::entry_or_refuse("d41f_ep_combine")) })
}

// ---------------------------------------------------------------------------
// Mode assertions: one per build configuration, all load-bearing.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod mode_tests {
    use super::*;

    /// A mock build must link the file transport. If a future edit made the
    /// host body compile in a device build, this is the side that is checked.
    #[test]
    #[cfg(not(any(ds41f_cuda_ops, ds41f_shim_vendor)))]
    fn a_host_build_links_the_file_transport() {
        assert_eq!(mode(), Mode::Host);
    }

    /// A CUDA-ops build must link the cudaIpc body. Without
    /// `csrc/cuda/d41f_ep_cuda.cu` this is `Mode::None` and every entry refuses:
    /// the host body would write host addresses from a kernel and device
    /// addresses from the CPU, so it must not exist in this build at all.
    #[test]
    #[cfg(ds41f_cuda_ops)]
    fn a_cuda_ops_build_links_the_ipc_transport() {
        assert_eq!(
            mode(),
            Mode::CudaIpc,
            "a CUDA-ops build must define d41f_ep_peer_* in csrc/cuda/d41f_ep_cuda.cu; \
             Mode::None means that translation unit was not compiled and the transport is \
             refusing rather than falling back to the host body"
        );
    }

    /// A vendor build without the CUDA-ops switch has no transport; it must say
    /// so instead of offering the host body, and every entry must refuse by
    /// naming the missing translation unit. This is the build shape that would
    /// otherwise put a mock body behind a device ABI.
    #[test]
    #[cfg(all(ds41f_shim_vendor, not(ds41f_cuda_ops)))]
    fn a_vendor_build_without_the_translation_unit_refuses() {
        assert_eq!(mode(), Mode::None);
        let config = PeerConfig {
            rendezvous_dir: core::ptr::null(),
            session_tag: core::ptr::null(),
            geometry: Geometry::default(),
            rank: 0,
            device: 0,
            timeout_ms: 0,
            reserved: 0,
        };
        let mut set = PeerSet::default();
        // SAFETY: the entry refuses before it reads the config; the pointers are
        // null on purpose, which a body that ran would have to dereference.
        let status = unsafe { d41f_ep_peer_create(&config, &mut set) };
        assert_ne!(status, 0, "a build with no transport must not succeed");
        let message = last_error();
        assert!(
            message.contains("d41f_ep_cuda.cu"),
            "the refusal must name the missing translation unit: {message}"
        );
        assert_eq!(set.is_open, 0, "a refusing create must leave the handle zeroed");
        assert_ne!(
            unsafe { d41f_ep_peer_destroy(&mut set) },
            0,
            "destroy must refuse too"
        );
    }

    /// The array this module exists to fill: eight entries, and the shape the
    /// mega_moe ABI validates (`ptrs[rank] == base`).
    #[test]
    fn the_pointer_array_has_eight_entries() {
        let mut set = PeerSet::default();
        assert_eq!(set.sym_buffer_ptrs(), set.ptrs.as_ptr());
        for (i, slot) in set.ptrs.iter_mut().enumerate() {
            *slot = 0x1000 + i as i64 * 0x1000;
        }
        set.base = set.ptrs[3];
        set.rank = 3;
        set.num_ranks = 8;
        set.is_open = 1;
        assert_eq!(set.rank_ptrs().len(), 8);
        assert_eq!(set.sym_buffer_ptrs() as usize, set.ptrs.as_ptr() as usize);
        // SAFETY: the array is eight i64 entries owned by `set`.
        let array = unsafe { core::slice::from_raw_parts(set.sym_buffer_ptrs(), MAX_RANKS) };
        assert_eq!(array, set.ptrs);
    }
}

// ---------------------------------------------------------------------------
// Pure layout and plan tests. These need no transport at all, which is the
// point: the address contract is checkable before any IPC exists.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod layout_tests {
    use super::*;

    #[test]
    fn the_layout_pins_every_region_offset() {
        let geometry = Geometry::new(8, 16, 2, 8, 3, 4);
        let layout = segment_layout(&geometry).expect("layout");
        // Values derived from the documented formula, not from the C++ code:
        // header 80 -> counts/offsets 2*4 each -> plan 2 * (3*2*4) ->
        // meta 27*32 -> data 27*8*4 -> combine 3*8*8*4 -> flags 3*8*4.
        // The capacity is 8*3 + (2-1)*(4-1) = 27.
        assert_eq!(layout.capacity_rows, 27);
        assert_eq!(layout.num_local_experts, 2);
        assert_eq!(layout.header_offset, 0);
        assert_eq!(layout.counts_offset, 128);
        assert_eq!(layout.offsets_offset, 192);
        assert_eq!(layout.plan_dst_offset, 256);
        assert_eq!(layout.plan_row_offset, 512);
        assert_eq!(layout.meta_offset, 768);
        assert_eq!(layout.data_offset, 1792);
        assert_eq!(layout.row_stride, 32);
        assert_eq!(layout.combine_offset, 2816);
        assert_eq!(layout.combine_flags_offset, 3584);
        assert_eq!(layout.segment_bytes, 3840);
        assert_eq!(layout.segment_bytes % 256, 0);
    }

    /// The failure this test exists for: two regions whose spans overlap read as
    /// a layout difference that no shape check can see. Assert the partition.
    #[test]
    fn the_regions_are_disjoint_and_ordered() {
        let geometry = Geometry::new(8, 384, 6, 5120, 16, 128);
        let layout = segment_layout(&geometry).expect("layout");
        let regions = [
            ("header", layout.header_offset, layout.header_offset + 80),
            ("counts", layout.counts_offset, layout.counts_offset + 48 * 4),
            ("offsets", layout.offsets_offset, layout.offsets_offset + 48 * 4),
            (
                "plan_dst",
                layout.plan_dst_offset,
                layout.plan_dst_offset + 16 * 6 * 4,
            ),
            (
                "plan_row",
                layout.plan_row_offset,
                layout.plan_row_offset + 16 * 6 * 4,
            ),
            (
                "meta",
                layout.meta_offset,
                layout.meta_offset + layout.capacity_rows * 32,
            ),
            (
                "data",
                layout.data_offset,
                layout.data_offset + layout.capacity_rows * 5120 * 4,
            ),
            (
                "combine",
                layout.combine_offset,
                layout.combine_offset + 16 * 8 * 5120 * 4,
            ),
            (
                "combine_flags",
                layout.combine_flags_offset,
                layout.combine_flags_offset + 16 * 8 * 4,
            ),
        ];
        for window in regions.windows(2) {
            let (a, _, a_end) = window[0];
            let (b, b_start, _) = window[1];
            assert!(
                a_end <= b_start,
                "{a} ends at {a_end} but {b} starts at {b_start}"
            );
        }
        let (_, _, last_end) = regions[regions.len() - 1];
        assert!(last_end <= layout.segment_bytes);
        // The capacity for this geometry: 8*16 rows plus 47 alignment gaps.
        assert_eq!(layout.capacity_rows, 8 * 16 + 47 * 127);
        // Every region is 64-byte aligned at least; the row regions are 256.
        for (name, offset, _) in regions {
            assert_eq!(offset % 64, 0, "{name} at {offset} is not 64-byte aligned");
        }
        assert_eq!(layout.meta_offset % 256, 0);
        assert_eq!(layout.data_offset % 256, 0);
    }

    #[test]
    fn an_explicit_capacity_is_used_and_zero_means_the_worst_case() {
        let mut geometry = Geometry::new(8, 16, 2, 8, 3, 4);
        let default_layout = segment_layout(&geometry).expect("default");
        geometry.row_capacity = 40;
        let explicit = segment_layout(&geometry).expect("explicit");
        assert_eq!(explicit.capacity_rows, 40);
        assert!(explicit.segment_bytes > default_layout.segment_bytes);
    }

    #[test]
    fn a_geometry_the_layout_cannot_express_is_rejected_by_name() {
        let cases: [(Geometry, &str); 4] = [
            (Geometry::new(8, 15, 2, 8, 3, 4), "not a positive multiple"),
            (Geometry::new(9, 18, 2, 8, 3, 4), "num_ranks"),
            (Geometry::new(8, 16, 17, 8, 3, 4), "num_topk"),
            (Geometry::new(8, 16, 2, 0, 3, 4), "hidden"),
        ];
        for (geometry, needle) in cases {
            let error = segment_layout(&geometry).expect_err("must be rejected");
            assert!(
                error.contains(needle),
                "error {error:?} does not name {needle:?}"
            );
        }
    }
}

#[cfg(test)]
mod plan_tests {
    use super::*;
    use crate::ep::reference;

    fn counts_for(geometry: &Geometry, seed: u64) -> Vec<i32> {
        // A deterministic routing fixture expressed as counts directly: the plan
        // only depends on counts, and testing it with counts exercises every
        // distribution without needing a dispatch.
        let ranks = geometry.num_ranks as usize;
        let local = geometry.experts_per_rank() as usize;
        let mut state = seed;
        let mut counts = vec![0i32; ranks * ranks * local];
        for src in 0..ranks {
            for slot in 0..ranks * local {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let value = ((state >> 33) % 7) as i32;
                counts[(src * ranks + (slot % ranks)) * local + (slot / ranks) % local] += value;
            }
        }
        counts
    }

    #[test]
    fn the_plan_matches_an_independent_computation() {
        for seed in 0..16u64 {
            let mut geometry = Geometry::new(8, 16, 2, 8, 3, 4);
            // These tests are about the arithmetic; a capacity large enough for
            // the random counts keeps the capacity check out of the way (it has
            // its own test below).
            geometry.row_capacity = 512;
            let counts = counts_for(&geometry, seed);
            for dst in 0..8usize {
                let plan = plan_compute(&geometry, dst, &counts).expect("plan");
                let want = reference::plan(&geometry, &counts, dst);
                assert_eq!(plan, want, "seed {seed} dst {dst}");
            }
        }
    }

    #[test]
    fn a_load_above_capacity_is_rejected_with_the_numbers() {
        let mut geometry = Geometry::new(8, 16, 2, 8, 3, 4);
        geometry.row_capacity = 4;
        // Every rank sends its tokens to rank 0's first expert.
        let mut counts = vec![0i32; 8 * 8 * 2];
        counts[0] = 9;
        let error = plan_compute(&geometry, 0, &counts).expect_err("must be rejected");
        // Expert 0 takes 9 rows, expert 1 starts at align_up(9, 4) = 12, so the
        // total is 12; the message must carry the total and the capacity.
        assert!(error.contains("row_capacity 4"), "{error}");
        assert!(error.contains("12 expanded rows"), "{error}");
    }

    #[test]
    fn a_negative_count_is_rejected() {
        let geometry = Geometry::new(2, 4, 1, 4, 1, 1);
        let mut counts = vec![0i32; 2 * 2 * 2];
        counts[0] = -1;
        let error = plan_compute(&geometry, 0, &counts).expect_err("must be rejected");
        assert!(error.contains("negative"), "{error}");
    }
}

// ---------------------------------------------------------------------------
// An independent model of the layout and the reduction, written from the
// contract in this file's header. It is not a copy of the C++ loops: it sorts
// row descriptors and reduces per (token, rank), which is the definition, and a
// divergence between the two is exactly what the tests are for.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod reference {
    use super::{Geometry, Plan};

    /// Round a row count up to the next multiple of `alignment`.
    pub fn align_up(value: usize, alignment: usize) -> usize {
        value.div_ceil(alignment) * alignment
    }

    /// `counts[src][dst][local_expert]`: how many rows `src` sends to `dst`.
    pub fn send_counts(
        geometry: &Geometry,
        tokens: &[usize],
        routing: &[Vec<i64>],
    ) -> Vec<i32> {
        let ranks = geometry.num_ranks as usize;
        let local = geometry.experts_per_rank() as usize;
        let topk = geometry.num_topk as usize;
        let mut counts = vec![0i32; ranks * ranks * local];
        for src in 0..ranks {
            for token in 0..tokens[src] {
                for slot in 0..topk {
                    let expert = routing[src][token * topk + slot];
                    if expert < 0 {
                        continue;
                    }
                    let dst = expert as usize / local;
                    let local_expert = expert as usize % local;
                    counts[(src * ranks + dst) * local + local_expert] += 1;
                }
            }
        }
        counts
    }

    /// One rank's receive plan, from the counts alone.
    pub fn plan(geometry: &Geometry, counts: &[i32], dst: usize) -> Plan {
        let ranks = geometry.num_ranks as usize;
        let local = geometry.experts_per_rank() as usize;
        let alignment = geometry.expert_alignment as usize;
        let mut offsets = vec![0usize; local];
        let mut per_expert = vec![0usize; local];
        let mut block_base = vec![vec![0usize; local]; ranks];
        let mut next = 0usize;
        for expert in 0..local {
            next = align_up(next, alignment);
            offsets[expert] = next;
            for src in 0..ranks {
                block_base[src][expert] = next;
                let count = counts[(src * ranks + dst) * local + expert] as usize;
                next += count;
                per_expert[expert] += count;
            }
        }
        Plan {
            offsets,
            counts: per_expert,
            block_base,
            total_rows: next,
        }
    }

    /// One expanded row, with its final position on its destination rank.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Row {
        pub dst: usize,
        pub row: usize,
        pub src: usize,
        pub token: usize,
        pub slot: usize,
        /// Global expert id, which is what the row metadata stores.
        pub expert: usize,
        /// `expert - expert_start(dst)`, the index inside the destination's
        /// expert offsets.
        pub local_expert: usize,
    }

    /// Every expanded row of the call, sorted by (destination rank, row).
    ///
    /// The sort key is the contract: local expert ascending, then the source
    /// token's global index ascending, then slot ascending. The reference's
    /// `src_token_global = src_rank * max_tokens_per_rank + src_local` is
    /// `(src, token)` compared lexicographically, which is why the key below
    /// uses `(expert, src, token, slot)`.
    pub fn expanded(
        geometry: &Geometry,
        tokens: &[usize],
        routing: &[Vec<i64>],
        plans: &[Plan],
    ) -> Vec<Row> {
        let ranks = geometry.num_ranks as usize;
        let local = geometry.experts_per_rank() as usize;
        let topk = geometry.num_topk as usize;
        let mut rows = Vec::new();
        for dst in 0..ranks {
            let mut pending = Vec::new();
            for src in 0..ranks {
                for token in 0..tokens[src] {
                    for slot in 0..topk {
                        let expert = routing[src][token * topk + slot];
                        if expert < 0 {
                            continue;
                        }
                        if expert as usize / local != dst {
                            continue;
                        }
                        pending.push((expert as usize % local, src, token, slot, expert as usize));
                    }
                }
            }
            pending.sort();
            let mut used = vec![0usize; local];
            for (local_expert, src, token, slot, expert) in pending {
                let row = plans[dst].offsets[local_expert] + used[local_expert];
                used[local_expert] += 1;
                rows.push(Row {
                    dst,
                    row,
                    src,
                    token,
                    slot,
                    expert,
                    local_expert,
                });
            }
        }
        rows.sort_by_key(|row| (row.dst, row.row));
        rows
    }

    /// The value combine must produce for `src_rank`, given the supplied
    /// per-row values: per (token, rank) partial in row order, then partials in
    /// ascending rank order, then the bias.
    pub fn combine<F>(
        geometry: &Geometry,
        tokens: &[usize],
        rows: &[Row],
        src_rank: usize,
        bias: Option<&[f32]>,
        value: F,
    ) -> Vec<f32>
    where
        F: Fn(&Row, usize) -> f32,
    {
        let hidden = geometry.hidden as usize;
        let ranks = geometry.num_ranks as usize;
        let mut y = vec![0.0f32; tokens[src_rank] * hidden];
        for token in 0..tokens[src_rank] {
            for h in 0..hidden {
                let mut acc = 0.0f32;
                for dst in 0..ranks {
                    let mut partial = 0.0f32;
                    let mut any = false;
                    for row in rows
                        .iter()
                        .filter(|row| row.dst == dst && row.src == src_rank && row.token == token)
                    {
                        partial += value(row, h);
                        any = true;
                    }
                    if any {
                        acc += partial;
                    }
                }
                if let Some(bias) = bias {
                    acc += bias[token * hidden + h];
                }
                y[token * hidden + h] = acc;
            }
        }
        y
    }
}

// ---------------------------------------------------------------------------
// The shared test fixture: geometry, routing, per-rank operands and the
// reference rows, used by the host test and by the node test.
// ---------------------------------------------------------------------------

#[cfg(test)]
// Shared by the host test (always compiled on a host) and the node test (only
// under cfg(ds41f_cuda_ops)); each build legitimately leaves some of it unused.
#[cfg_attr(not(ds41f_cuda_ops), allow(dead_code))]
mod fixture {
    use super::reference::{self, Row};
    use super::MASKED_SLOT;
    use super::{Geometry, Plan};

    pub const RANKS: usize = 8;

    /// Two local experts per rank, ragged token counts, an alignment that
    /// actually pads, and a top-k that can put two rows of one token on one
    /// rank.
    pub fn geometry() -> Geometry {
        Geometry::new(8, 16, 2, 8, 3, 4)
    }

    pub fn tokens() -> Vec<usize> {
        vec![3, 2, 3, 1, 3, 3, 2, 3]
    }

    /// A routing fixture with three deliberate properties: every rank's token 0
    /// selects experts 4 and 5 (both on rank 2, so one token produces two rows
    /// on one rank), several slots are the `-1` sentinel, and the remaining
    /// experts spread over the 16 ids so every rank receives rows from several
    /// sources.
    pub fn routing(geometry: &Geometry) -> Vec<Vec<i64>> {
        let topk = geometry.num_topk as usize;
        let tokens = tokens();
        let mut routing = Vec::new();
        for (rank, &count) in tokens.iter().enumerate() {
            let mut table = Vec::with_capacity(count * topk);
            for token in 0..count {
                if token == 0 {
                    table.push(4);
                    table.push(5);
                } else if (rank + token) % 5 == 0 {
                    table.push(MASKED_SLOT);
                    table.push(((rank * 3 + token) % 16) as i64);
                } else {
                    table.push(((rank * 3 + token * 5) % 16) as i64);
                    table.push(((rank * 7 + token * 3 + 1) % 16) as i64);
                }
            }
            routing.push(table);
        }
        routing
    }

    /// A rank's operands, the reference plan of every rank, and the expanded
    /// row list. All of it is a pure function of the routing above.
    pub struct Model {
        pub geometry: Geometry,
        pub tokens: Vec<usize>,
        pub routing: Vec<Vec<i64>>,
        pub counts: Vec<i32>,
        pub plans: Vec<Plan>,
        pub rows: Vec<Row>,
        pub x: Vec<Vec<f32>>,
        pub weights: Vec<Vec<f32>>,
        pub bias: Vec<Vec<f32>>,
    }

    impl Model {
        pub fn new() -> Model {
            let geometry = geometry();
            let tokens = tokens();
            let routing = routing(&geometry);
            let counts = reference::send_counts(&geometry, &tokens, &routing);
            let plans: Vec<Plan> = (0..RANKS)
                .map(|dst| reference::plan(&geometry, &counts, dst))
                .collect();
            let rows = reference::expanded(&geometry, &tokens, &routing, &plans);
            let hidden = geometry.hidden as usize;
            let topk = geometry.num_topk as usize;
            let mut x = Vec::new();
            let mut weights = Vec::new();
            let mut bias = Vec::new();
            for (rank, &count) in tokens.iter().enumerate() {
                let mut values = Vec::with_capacity(count * hidden);
                let mut w = Vec::with_capacity(count * topk);
                let mut b = Vec::with_capacity(count * hidden);
                for token in 0..count {
                    for h in 0..hidden {
                        values.push(
                            (rank as f32 + 1.0) * 0.25 + token as f32 * 0.5 + h as f32 * 0.125,
                        );
                        b.push(0.0625 * token as f32 - 0.015625 * h as f32);
                    }
                    for slot in 0..topk {
                        w.push(0.5 + 0.25 * slot as f32 + 0.03125 * rank as f32);
                    }
                }
                x.push(values);
                weights.push(w);
                bias.push(b);
            }
            Model {
                geometry,
                tokens,
                routing,
                counts,
                plans,
                rows,
                x,
                weights,
                bias,
            }
        }

        pub fn hidden(&self) -> usize {
            self.geometry.hidden as usize
        }

        pub fn topk(&self) -> usize {
            self.geometry.num_topk as usize
        }

        /// The value a row-specific expert stage would supply: the source
        /// activation scaled by its router weight (DeepEP applies the weight
        /// before combine) plus a term that depends on the row index, so that a
        /// permutation of rows inside one token cannot pass unnoticed.
        pub fn expert_value(&self, row: &Row, h: usize) -> f32 {
            let weight = self.weights[row.src][row.token * self.topk() + row.slot];
            let scaled = self.x[row.src][row.token * self.hidden() + h] * weight;
            scaled + (row.row as f32) * 0.25
        }

        /// The supplied rows for `rank`'s segment, in expanded order.
        pub fn expert_rows(&self, rank: usize) -> Vec<f32> {
            let hidden = self.hidden();
            let mut rows = vec![0.0f32; self.plans[rank].total_rows * hidden];
            for row in self.rows.iter().filter(|row| row.dst == rank) {
                for h in 0..hidden {
                    rows[row.row * hidden + h] = self.expert_value(row, h);
                }
            }
            rows
        }

        /// The in-place value: the dispatched row itself.
        pub fn dispatched_value(&self, row: &Row, h: usize) -> f32 {
            self.x[row.src][row.token * self.hidden() + h]
        }

        /// The combine result when the expert stage is the identity: combine
        /// sees `weight * x` for every row. Used to compare against the host reference's
        /// `run_weighted_experts`, which applies the weight the same way.
        pub fn expected_y_weighted_identity(&self, rank: usize) -> Vec<f32> {
            reference::combine(
                &self.geometry,
                &self.tokens,
                &self.rows,
                rank,
                Some(&self.bias[rank]),
                |row, h| {
                    let weight = self.weights[row.src][row.token * self.topk() + row.slot];
                    self.x[row.src][row.token * self.hidden() + h] * weight
                },
            )
        }

        pub fn expected_y(&self, rank: usize, expert_out: bool) -> Vec<f32> {
            if expert_out {
                reference::combine(
                    &self.geometry,
                    &self.tokens,
                    &self.rows,
                    rank,
                    Some(&self.bias[rank]),
                    |row, h| self.expert_value(row, h),
                )
            } else {
                reference::combine(
                    &self.geometry,
                    &self.tokens,
                    &self.rows,
                    rank,
                    Some(&self.bias[rank]),
                    |row, h| self.dispatched_value(row, h),
                )
            }
        }

        /// Writes the routing fixture the node test's children share. The
        /// format is intentionally trivial: magic, geometry, then per rank the
        /// token count and that rank's top-k table.
        pub fn write_routing_file(&self, path: &std::path::Path) {
            let mut bytes: Vec<u8> = Vec::new();
            bytes.extend_from_slice(&0x45504658u32.to_le_bytes()); // "EPFX"
            for value in [
                self.geometry.num_ranks,
                self.geometry.max_tokens_per_rank,
                self.geometry.num_topk,
                self.geometry.hidden,
                self.geometry.expert_alignment,
            ] {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            for (rank, &count) in self.tokens.iter().enumerate() {
                bytes.extend_from_slice(&(count as i32).to_le_bytes());
                for value in &self.routing[rank] {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
            std::fs::write(path, bytes).expect("write routing fixture");
        }

        /// Reads the fixture back. The node test's children each read it, so
        /// all eight derive the same reference from the same bytes.
        pub fn read_routing_file(
            path: &std::path::Path,
        ) -> (
            i32,
            i32,
            i32,
            i32,
            i32,
            Vec<usize>,
            Vec<Vec<i64>>,
        ) {
            struct Reader<'a> {
                bytes: &'a [u8],
                at: usize,
            }
            impl Reader<'_> {
                fn i32(&mut self) -> i32 {
                    let value =
                        i32::from_le_bytes(self.bytes[self.at..self.at + 4].try_into().unwrap());
                    self.at += 4;
                    value
                }
                fn i64(&mut self) -> i64 {
                    let value =
                        i64::from_le_bytes(self.bytes[self.at..self.at + 8].try_into().unwrap());
                    self.at += 8;
                    value
                }
            }
            let bytes = std::fs::read(path).expect("read routing fixture");
            let mut reader = Reader {
                bytes: &bytes,
                at: 0,
            };
            let magic = reader.i32();
            assert_eq!(magic, 0x45504658u32 as i32, "routing fixture magic");
            let num_ranks = reader.i32();
            let max_tokens = reader.i32();
            let topk = reader.i32();
            let hidden = reader.i32();
            let alignment = reader.i32();
            let mut tokens = Vec::new();
            let mut routing = Vec::new();
            for _ in 0..num_ranks {
                let count = reader.i32() as usize;
                tokens.push(count);
                let mut table = Vec::with_capacity(count * topk as usize);
                for _ in 0..count * topk as usize {
                    table.push(reader.i64());
                }
                routing.push(table);
            }
            assert_eq!(reader.at, bytes.len(), "routing fixture has trailing bytes");
            (num_ranks, max_tokens, topk, hidden, alignment, tokens, routing)
        }

        /// Rebuilds the reference from a routing file: the node test's children
        /// see the same global routing, so each can compute the same rows.
        pub fn from_routing_file(path: &std::path::Path) -> Model {
            let (num_ranks, max_tokens, topk, hidden, alignment, tokens, routing) =
                Model::read_routing_file(path);
            let geometry = Geometry::new(
                num_ranks,
                16,
                topk,
                hidden,
                max_tokens,
                alignment,
            );
            let counts = reference::send_counts(&geometry, &tokens, &routing);
            let plans: Vec<Plan> = (0..num_ranks as usize)
                .map(|dst| reference::plan(&geometry, &counts, dst))
                .collect();
            let rows = reference::expanded(&geometry, &tokens, &routing, &plans);
            let mut x = Vec::new();
            let mut weights = Vec::new();
            let mut bias = Vec::new();
            for (rank, &count) in tokens.iter().enumerate() {
                let mut values = Vec::with_capacity(count * hidden as usize);
                let mut w = Vec::with_capacity(count * topk as usize);
                let mut b = Vec::with_capacity(count * hidden as usize);
                for token in 0..count {
                    for h in 0..hidden as usize {
                        values.push(
                            (rank as f32 + 1.0) * 0.25 + token as f32 * 0.5 + h as f32 * 0.125,
                        );
                        b.push(0.0625 * token as f32 - 0.015625 * h as f32);
                    }
                    for slot in 0..topk as usize {
                        w.push(0.5 + 0.25 * slot as f32 + 0.03125 * rank as f32);
                    }
                }
                x.push(values);
                weights.push(w);
                bias.push(b);
            }
            Model {
                geometry,
                tokens,
                routing,
                counts,
                plans,
                rows,
                x,
                weights,
                bias,
            }
        }
    }

    /// Convenience: a `Tensor` descriptor over a mutable host vector.
    pub fn tensor_2d<T>(values: &mut [T], rows: i64, cols: i64, dtype: i32) -> crate::Tensor {
        crate::Tensor::contiguous_2d(
            values.as_mut_ptr() as *mut core::ffi::c_void,
            rows,
            cols,
            dtype,
        )
    }
}

// ---------------------------------------------------------------------------
// The GPU-free transport test: eight threads, one process, file-mapped
// segments. Everything except the CUDA API surface runs.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(any(ds41f_cuda_ops, ds41f_shim_vendor))))]
mod host_transport_tests {
    use super::fixture::{self, Model, RANKS};
    use super::*;
    use ds41f_sys::abi::dtype;
    use std::ffi::CString;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Arc;

    fn cstring(text: &str) -> CString {
        CString::new(text).expect("no NUL")
    }

    fn session_dir() -> PathBuf {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let unique = COUNTER.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!(
            "ds41f-ep-host-{}-{}-{}",
            std::process::id(),
            unique,
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&path).expect("create rendezvous dir");
        path
    }

    fn config(
        geometry: Geometry,
        dir: &PathBuf,
        tag: &CString,
        rank: i32,
        device: i32,
    ) -> PeerConfig {
        let dir_c = cstring(dir.to_str().expect("utf-8 temp path"));
        // The directory string must outlive the call; leak it into the test
        // process, which is short-lived, rather than thread it through.
        let dir_ptr = Box::leak(Box::new(dir_c));
        PeerConfig {
            rendezvous_dir: dir_ptr.as_ptr(),
            session_tag: tag.as_ptr(),
            geometry,
            rank,
            device,
            timeout_ms: 5000,
            reserved: 0,
        }
    }

    fn read_peer_row(layout: &Layout, set: &PeerSet, row: &super::reference::Row) -> Vec<f32> {
        let address = set.ptrs[row.dst] as usize + layout.row_offset(row.row) as usize;
        // SAFETY: the host transport maps the segment at this address for the
        // whole session and the row is inside capacity_rows by construction.
        unsafe { core::slice::from_raw_parts(address as *const f32, layout.hidden as usize) }
            .to_vec()
    }

    /// One rank's script. Eight threads run it concurrently; the exchange is
    /// what keeps them in step.
    fn run_rank(
        rank: usize,
        model: Arc<Model>,
        dir: PathBuf,
        tag: CString,
        expert_out: bool,
    ) -> Result<(), String> {
        let mut set = peer_create(&config(model.geometry, &dir, &tag, rank as i32, -1))?;
        assert_eq!(set.mode, Mode::Host as i32);
        assert_eq!(set.rank, rank as i32);
        assert_eq!(set.num_ranks, RANKS as i32);
        assert_eq!(
            set.ptrs[rank], set.base,
            "ptrs[rank] must be the local base; this is the invariant the mega_moe ABI checks"
        );
        let layout = segment_layout(&model.geometry)?;
        assert_eq!(layout.segment_bytes, set.segment_bytes);

        // 1. The pointer array itself, no compute involved.
        peer_selftest(&mut set, 2)?;

        // 1b. The array's own entry and the handle's base must be the same
        // segment, not merely equal numbers: write through ptrs[rank] and read
        // through every ptrs[peer]. The pattern test writes through `base`, so
        // without this step "ptrs[rank] is the local segment" would be an
        // assertion about a value rather than about the memory it addresses.
        assert_eq!(
            set.ptrs[rank], set.base,
            "rank {rank}: the array's own entry is not the handle's base"
        );
        const ALIAS_TAG: u64 = 0xA5A5_0000_0000_0000;
        let alias_offset = (set.segment_bytes - 8) as usize;
        let word = ALIAS_TAG | rank as u64;
        // SAFETY: the offset is inside this rank's segment, which the transport
        // mapped writable for the whole session.
        unsafe {
            core::ptr::write_volatile((set.ptrs[rank] as usize + alias_offset) as *mut u64, word);
        }
        peer_barrier(&mut set, "test.local_alias_write")?;
        for peer in 0..RANKS {
            // SAFETY: the offset is inside every mapped peer segment.
            let seen = unsafe {
                core::ptr::read_volatile((set.ptrs[peer] as usize + alias_offset) as *const u64)
            };
            assert_eq!(
                seen,
                ALIAS_TAG | peer as u64,
                "rank {rank}: reading rank {peer}'s own entry returned another rank's word"
            );
        }
        peer_barrier(&mut set, "test.local_alias_read")?;

        // 2. Dispatch this rank's tokens.
        let hidden = model.hidden();
        let topk = model.topk();
        let tokens = model.tokens[rank];
        let mut x = model.x[rank].clone();
        let mut weights = model.weights[rank].clone();
        let mut routing = model.routing[rank].clone();
        let x_tensor = fixture::tensor_2d(&mut x, tokens as i64, hidden as i64, dtype::F32);
        let weights_tensor =
            fixture::tensor_2d(&mut weights, tokens as i64, topk as i64, dtype::F32);
        let routing_tensor =
            fixture::tensor_2d(&mut routing, tokens as i64, topk as i64, DTYPE_I64);
        let outcome = dispatch(
            &mut set,
            &x_tensor,
            &routing_tensor,
            &weights_tensor,
            tokens as i32,
        )?;
        assert_eq!(
            outcome.num_expanded_rows as usize, model.plans[rank].total_rows,
            "rank {rank}: expanded row count"
        );
        // The same plan computed through the public entry, from the model's own
        // count matrix: the entry and the dispatch path must agree with the
        // model, not just with each other.
        assert_eq!(
            plan_compute(&model.geometry, rank, &model.counts)?,
            model.plans[rank],
            "rank {rank}: plan_compute disagrees with the model"
        );

        // 3. Read every rank's dispatched rows through the peer pointers and
        // compare them with the source tokens. A row written to the wrong rank,
        // expert or slot lands here as a mismatch; this is the direct check of
        // the row-order contract.
        for row in model.rows.iter().filter(|row| row.dst == rank) {
            let got = read_peer_row(&layout, &set, row);
            let want = &model.x[row.src][row.token * hidden..(row.token + 1) * hidden];
            assert_eq!(
                got, want,
                "rank {rank}: row {} on rank {} should carry token {} of rank {}",
                row.row, row.dst, row.token, row.src
            );
        }
        // The row metadata is what combine reads instead of the sender's plan.
        // Checking it here pins all eight words: a metadata row written one
        // slot off would make a later combine reverse the wrong mapping while
        // every activation looked right.
        for row in model.rows.iter().filter(|row| row.dst == rank) {
            let address = set.ptrs[rank] as usize + layout.meta_offset_of(row.row) as usize;
            // SAFETY: the metadata row is inside the segment for this session.
            let meta = unsafe { core::slice::from_raw_parts(address as *const i32, 8) };
            assert_eq!(meta[0], row.src as i32, "rank {rank} row {}: src_rank", row.row);
            assert_eq!(meta[1], row.token as i32, "rank {rank} row {}: token", row.row);
            assert_eq!(meta[2], row.slot as i32, "rank {rank} row {}: slot", row.row);
            assert_eq!(meta[3], row.expert as i32, "rank {rank} row {}: expert", row.row);
            let weight = f32::from_bits(meta[4] as u32);
            assert_eq!(
                weight.to_bits(),
                model.weights[row.src][row.token * topk + row.slot].to_bits(),
                "rank {rank} row {}: weight",
                row.row
            );
            assert_eq!(
                meta[5],
                (row.src * model.geometry.max_tokens_per_rank as usize + row.token) as i32,
                "rank {rank} row {}: src_token_global",
                row.row
            );
            assert_eq!(&meta[6..8], &[0, 0], "rank {rank} row {}: reserved", row.row);
        }
        // Every rank must be past the read before any rank may start the next
        // exchange; otherwise a fast rank's next dispatch could overwrite rows a
        // slow rank is still comparing.
        peer_barrier(&mut set, "test.rows_read")?;

        // 4. Combine.
        let mut y = vec![0.0f32; tokens * hidden];
        let mut y_tensor = fixture::tensor_2d(&mut y, tokens as i64, hidden as i64, dtype::F32);
        let mut bias = model.bias[rank].clone();
        let bias_tensor = fixture::tensor_2d(&mut bias, tokens as i64, hidden as i64, dtype::F32);
        let mut expert_rows = if expert_out {
            model.expert_rows(rank)
        } else {
            Vec::new()
        };
        let mut expert_tensor = None;
        if expert_out {
            expert_tensor = Some(fixture::tensor_2d(
                &mut expert_rows,
                model.plans[rank].total_rows as i64,
                hidden as i64,
                dtype::F32,
            ));
        }
        combine(
            &mut set,
            expert_tensor.as_ref(),
            Some(&bias_tensor),
            &mut y_tensor,
            tokens as i32,
        )?;
        let want = model.expected_y(rank, expert_out);
        for (index, (got, expected)) in y.iter().zip(want.iter()).enumerate() {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "rank {rank}: y[{index}] = {got} but the reference says {expected}"
            );
        }
        peer_destroy(&mut set)?;
        assert_eq!(set.is_open, 0);
        Ok(())
    }

    fn run_session(expert_out: bool) -> PathBuf {
        let model = Arc::new(Model::new());
        let dir = session_dir();
        let tag = cstring("stage22host");
        let mut handles = Vec::new();
        for rank in 0..RANKS {
            let model = Arc::clone(&model);
            let dir = dir.clone();
            let tag = tag.clone();
            handles.push(std::thread::spawn(move || {
                run_rank(rank, model, dir, tag, expert_out)
            }));
        }
        for (rank, handle) in handles.into_iter().enumerate() {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => panic!("rank {rank} failed: {error}"),
                Err(_) => panic!("rank {rank} panicked"),
            }
        }
        dir
    }

    /// The task's pointer test: eight segments, eight patterns, every peer read
    /// through the pointer array. No compute, no expert, no arithmetic.
    #[test]
    fn eight_threads_open_eight_segments_and_see_each_others_pattern() {
        let dir = run_session(true);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Bytes appended to the dispatch layout in the sized-segment test. Large
    /// enough to hold a marker word plus slack, small enough to stay cheap.
    const SIZED_TAIL: i64 = 8192;

    /// A sized segment is the same eight-pointer binding with a tail, which is
    /// what the fused MoE's symmetric buffer needs: its byte count is the
    /// vendor layout's, not the transport dispatch layout's, and the kernel
    /// still requires `ptrs[rank]` to be this rank's base and every entry to be
    /// a distinct, writable mapping.
    ///
    /// The tail is written through `ptrs[rank]` and read through every
    /// `ptrs[peer]`, so "the extra bytes are part of the mapped segment on every
    /// rank" is a statement about memory, not about a `segment_bytes` field.
    fn run_sized_rank(
        rank: usize,
        model: Arc<Model>,
        dir: PathBuf,
        tag: CString,
    ) -> Result<(), String> {
        let layout = segment_layout(&model.geometry)?;
        let request = layout.segment_bytes + SIZED_TAIL;
        let mut set = peer_create_sized(
            &config(model.geometry, &dir, &tag, rank as i32, -1),
            request,
        )?;
        assert_eq!(set.segment_bytes, request, "rank {rank}: sized segment");
        assert_eq!(
            set.ptrs[rank], set.base,
            "rank {rank}: the sized segment's own entry must be its base"
        );
        for a in 0..RANKS {
            assert_ne!(set.ptrs[a], 0, "rank {rank}: ptrs[{a}] is null");
            for b in a + 1..RANKS {
                assert_ne!(
                    set.ptrs[a], set.ptrs[b],
                    "rank {rank}: ptrs[{a}] and ptrs[{b}] alias"
                );
            }
        }
        /* The tail word lives past every dispatch region: writing it must not
         * touch the layout and reading a peer's must see that peer's value. */
        const TAIL_TAG: u64 = 0x7E57_0000_0000_0000;
        let at = set.base as usize + layout.segment_bytes as usize + 8;
        // SAFETY: the sized segment maps `request` bytes at `base`, and
        // `layout.segment_bytes + 16 <= request` by construction.
        unsafe {
            core::ptr::write_volatile(at as *mut u64, TAIL_TAG | rank as u64);
        }
        peer_barrier(&mut set, "test.sized_tail_write")?;
        for peer in 0..RANKS {
            let peer_at = set.ptrs[peer] as usize + layout.segment_bytes as usize + 8;
            // SAFETY: every peer's mapped segment is `request` bytes long.
            let word = unsafe { core::ptr::read_volatile(peer_at as *const u64) };
            assert_eq!(
                word,
                TAIL_TAG | peer as u64,
                "rank {rank}: the tail of rank {peer}'s segment is not that rank's own write"
            );
        }
        peer_barrier(&mut set, "test.sized_tail_read")?;
        peer_destroy(&mut set)?;
        assert_eq!(set.is_open, 0);
        Ok(())
    }

    #[test]
    fn a_sized_segment_is_the_same_pointer_array_with_a_writable_tail() {
        let model = Arc::new(Model::new());
        let dir = session_dir();
        let tag = cstring("sized");
        let mut handles = Vec::new();
        for rank in 0..RANKS {
            let model = Arc::clone(&model);
            let dir = dir.clone();
            let tag = tag.clone();
            handles.push(std::thread::spawn(move || run_sized_rank(rank, model, dir, tag)));
        }
        for (rank, handle) in handles.into_iter().enumerate() {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => panic!("rank {rank} failed: {error}"),
                Err(_) => panic!("rank {rank} panicked"),
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A segment below the dispatch layout is refused before anything is
    /// allocated or published: the regions are relative to the base, so a
    /// shorter segment would let a dispatch write past its end.
    #[test]
    fn a_segment_smaller_than_the_dispatch_layout_is_refused() {
        let model = Model::new();
        let layout = segment_layout(&model.geometry).expect("layout");
        let dir = session_dir();
        let tag = cstring("toosmall");
        let error = peer_create_sized(
            &config(model.geometry, &dir, &tag, 0, -1),
            layout.segment_bytes - 1,
        )
        .expect_err("a short segment must be refused");
        assert!(
            error.contains("smaller"),
            "the refusal must name the size relation, got: {error}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The full pipeline against an independent model, with row-specific expert
    /// output so a row permutation cannot hide.
    #[test]
    fn dispatch_and_combine_match_the_independent_model_with_expert_rows() {
        let dir = run_session(true);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The in-place case: combine reads the dispatched rows themselves. This is
    /// also the only form the node test can run without a second device buffer.
    #[test]
    fn the_in_place_round_trip_sums_the_dispatched_rows() {
        let dir = run_session(false);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Two dispatch/combine rounds on one session with different routing tables
    /// and different token counts. Every slot of one expert is selected, so the
    /// result is exactly topk copies of the source row; a stale count, offset or
    /// flag from the first round would change it.
    #[test]
    fn a_second_round_with_a_new_routing_table_does_not_reuse_the_first() {
        let model = Arc::new(Model::new());
        let dir = session_dir();
        let tag = cstring("rerun");
        let mut handles = Vec::new();
        for rank in 0..RANKS {
            let model = Arc::clone(&model);
            let dir = dir.clone();
            let tag = tag.clone();
            handles.push(std::thread::spawn(move || -> Result<(), String> {
                // Both slots of every token select the same expert, so this
                // round needs twice the default per-expert capacity: the default
                // is the worst case for routing that selects an expert at most
                // once per token (the gate's output).
                let mut geometry = model.geometry;
                geometry.row_capacity = 64;
                let mut set = peer_create(&config(geometry, &dir, &tag, rank as i32, -1))?;
                let hidden = model.hidden();
                let topk = model.topk();
                for (round, expert) in [(0i32, 0i64), (1i32, 1i64)].into_iter() {
                    let tokens = 1 + (rank + round as usize) % 3;
                    let mut x = vec![rank as f32 + round as f32 + 0.5; tokens * hidden];
                    let mut weights = vec![1.0f32; tokens * topk];
                    let mut routing = vec![expert; tokens * topk];
                    let x_tensor =
                        fixture::tensor_2d(&mut x, tokens as i64, hidden as i64, dtype::F32);
                    let weights_tensor =
                        fixture::tensor_2d(&mut weights, tokens as i64, topk as i64, dtype::F32);
                    let routing_tensor =
                        fixture::tensor_2d(&mut routing, tokens as i64, topk as i64, DTYPE_I64);
                    let outcome = dispatch(
                        &mut set,
                        &x_tensor,
                        &routing_tensor,
                        &weights_tensor,
                        tokens as i32,
                    )?;
                    // All ranks select the same expert on rank 0, so rank 0
                    // receives topk rows per token of every rank and no other
                    // rank receives anything.
                    // Every rank selects the same expert on rank 0, so rank 0
                    // receives topk rows for every token of every rank. The
                    // total includes the alignment padding before the unused
                    // second local expert, so it comes from the reference plan
                    // rather than from a hand-added count.
                    let mut counts = vec![0i32; RANKS * RANKS * 2];
                    for src in 0..RANKS {
                        let source_tokens = 1 + (src + round as usize) % 3;
                        for _token in 0..source_tokens {
                            for _slot in 0..topk {
                                let local_expert = expert as usize % 2;
                                counts[(src * RANKS + expert as usize / 2) * 2 + local_expert] += 1;
                            }
                        }
                    }
                    let plan = super::reference::plan(&geometry, &counts, rank);
                    assert_eq!(
                        outcome.num_expanded_rows as usize, plan.total_rows,
                        "rank {rank} round {round}: expanded rows"
                    );
                    let mut y = vec![0.0f32; tokens * hidden];
                    let mut y_tensor =
                        fixture::tensor_2d(&mut y, tokens as i64, hidden as i64, dtype::F32);
                    combine(&mut set, None, None, &mut y_tensor, tokens as i32)?;
                    for (index, value) in y.iter().enumerate() {
                        let want = x[index] * topk as f32;
                        assert_eq!(
                            value.to_bits(),
                            want.to_bits(),
                            "rank {rank} round {round}: y[{index}] = {value}, expected {want}"
                        );
                    }
                }
                peer_destroy(&mut set)?;
                Ok(())
            }));
        }
        for (rank, handle) in handles.into_iter().enumerate() {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => panic!("rank {rank} failed: {error}"),
                Err(_) => panic!("rank {rank} panicked"),
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A host build has no device to select; asking for one is a named error,
    /// not a silent fallback to the file transport.
    #[test]
    fn a_host_build_refuses_a_device_number() {
        let dir = session_dir();
        let tag = cstring("nodevice");
        let error = peer_create(&config(
            fixture::geometry(),
            &dir,
            &tag,
            0,
            0,
        ))
        .expect_err("a host build must refuse a device");
        assert!(error.contains("no device"), "{error}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The node's numbers, replayed: a handle that records device 0 for a
    /// segment allocated on device 4 must be refused where the handle is built.
    /// This is the assertion the transport's first device run did not have.
    #[test]
    fn a_handle_recording_device_0_for_a_segment_allocated_on_device_4_is_refused() {
        // SAFETY: a pure function of its two arguments; no device, no allocation.
        let accepted = status(unsafe { d41f_ep_handle_device_check(4, 4) });
        assert!(accepted.is_ok(), "device 4 and allocation 4 must agree: {accepted:?}");
        // SAFETY: as above.
        let rejected = status(unsafe { d41f_ep_handle_device_check(0, 4) })
            .expect_err("a handle recording device 0 for a segment on device 4 is inconsistent");
        assert!(
            rejected.contains("device 0") && rejected.contains("device 4"),
            "the refusal must name both numbers: {rejected}"
        );
    }

    /// The normal case of the node run: rank 4 opens rank 0's handle, so the
    /// handle names device 0 while the mapping is attributed to the importing
    /// device, 4. That pair is explained and must be accepted.
    #[test]
    fn a_mapping_attributed_to_device_4_with_peer_0_and_current_4_is_accepted() {
        // SAFETY: pure function of its three arguments.
        let imported = status(unsafe { d41f_ep_mapping_device_check(4, 0, 4) });
        assert!(
            imported.is_ok(),
            "the importing device is not the exporter's device: {imported:?}"
        );
        // SAFETY: as above. The exporter's device is the other attribution the
        // API can report for the same pair, and it is equally explained.
        let exported = status(unsafe { d41f_ep_mapping_device_check(0, 0, 4) });
        assert!(exported.is_ok(), "the exporter's device is explained: {exported:?}");
    }

    /// A mapping attributed to an unrelated device must still be refused, with
    /// all three numbers: the rule is corrected, not loosened.
    #[test]
    fn a_mapping_attributed_to_device_5_with_peer_0_and_current_4_is_refused() {
        // SAFETY: pure function of its three arguments.
        let rejected = status(unsafe { d41f_ep_mapping_device_check(5, 0, 4) })
            .expect_err("a mapping attributed to neither end's device is unexplained");
        assert!(
            rejected.contains("device 5")
                && rejected.contains("device 0")
                && rejected.contains("device 4"),
            "the refusal must name all three numbers: {rejected}"
        );
    }

    /// A leftover session directory is the one failure later readers cannot
    /// detect: its records are complete and well formed.
    #[test]
    fn a_stale_session_directory_is_refused_by_name() {
        let dir = session_dir();
        std::fs::create_dir_all(dir.join("stale")).expect("create stale session dir");
        let tag = cstring("stale");
        let error = peer_create(&config(fixture::geometry(), &dir, &tag, 0, -1))
            .expect_err("a leftover session must be refused");
        assert!(error.contains("already exists"), "{error}");
        assert!(error.contains("fresh session tag"), "{error}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A one-rank session still allocates a real segment and is the smallest
    /// place to exercise the dispatch/combine rejections.
    #[test]
    fn a_one_rank_session_checks_the_plan_and_the_rejections() {
        let geometry = Geometry::new(1, 2, 1, 4, 2, 2);
        let dir = session_dir();
        let tag = cstring("single");
        let mut set = peer_create(&config(geometry, &dir, &tag, 0, -1)).expect("create");
        assert_eq!(set.rank_ptrs().len(), 1);
        assert_eq!(set.ptrs[0], set.base);

        let hidden = 4usize;
        let mut x = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut weights = vec![1.0f32, 1.0];
        let mut routing = vec![0i64, -1];
        let x_tensor = fixture::tensor_2d(&mut x, 2, hidden as i64, dtype::F32);
        let weights_tensor = fixture::tensor_2d(&mut weights, 2, 1, dtype::F32);
        let routing_tensor = fixture::tensor_2d(&mut routing, 2, 1, DTYPE_I64);

        // An expert id outside -1..num_experts-1 is rejected before any row
        // moves, and the message names the slot.
        let mut bad_routing = vec![2i64, 0];
        let mut bad_weights = vec![1.0f32, 1.0];
        let bad_routing_tensor = fixture::tensor_2d(&mut bad_routing, 2, 1, DTYPE_I64);
        let bad_weights_tensor = fixture::tensor_2d(&mut bad_weights, 2, 1, dtype::F32);
        let error = dispatch(
            &mut set,
            &x_tensor,
            &bad_routing_tensor,
            &bad_weights_tensor,
            2,
        )
        .expect_err("expert 2 is outside 0..1");
        assert!(error.contains("topk_idx"), "{error}");

        let outcome =
            dispatch(&mut set, &x_tensor, &routing_tensor, &weights_tensor, 2).expect("dispatch");
        // Expert 0 holds one row, expert 1 none; the second expert starts at
        // align_up(1, 2) = 2, so the buffer is two rows.
        assert_eq!(outcome.num_expanded_rows, 2);

        let mut y = vec![0.0f32; 2 * hidden];
        let mut y_tensor = fixture::tensor_2d(&mut y, 2, hidden as i64, dtype::F32);
        // A token count that disagrees with the dispatch is refused: combine
        // reads the row mapping from the header the dispatch wrote. The tensor
        // is sized for the smaller count first, so the shape gate passes and the
        // header check is what refuses.
        let mut one_row = vec![0.0f32; hidden];
        let mut one_row_tensor = fixture::tensor_2d(&mut one_row, 1, hidden as i64, dtype::F32);
        let error = combine(&mut set, None, None, &mut one_row_tensor, 1)
            .expect_err("a different token count must be refused");
        assert!(error.contains("dispatched 2 tokens"), "{error}");

        combine(&mut set, None, None, &mut y_tensor, 2).expect("combine");
        // Token 0 selected expert 0 and token 1 selected nothing, so the first
        // row passes through and the second stays zero.
        assert_eq!(&y[0..4], &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(&y[4..8], &[0.0, 0.0, 0.0, 0.0]);
        peer_destroy(&mut set).expect("destroy");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

// ---------------------------------------------------------------------------
// Cross-check against the host reference (ds41f-ops::ep_dispatch). The independent model
// above and the module the launcher is specified against must agree; if they
// do not, the launcher's target is ambiguous and that has to fail here rather
// than on the device.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod crosscheck {
    use super::fixture::Model;
    use super::{segment_layout, MAX_RANKS};
    use ds41f_ops::ep_dispatch as ops;

    /// The row address this transport computes must be the address the host reference's
    /// `RecvRegion` computes, over eight distinct synthetic bases. This is the
    /// one arithmetic both sides implement, so agreement here is stronger than
    /// either side passing its own test.
    #[test]
    fn the_row_address_matches_stage_2_1_recv_region() {
        let model = Model::new();
        let layout = segment_layout(&model.geometry).expect("layout");
        let region = ops::RecvRegion {
            base_offset: layout.data_offset as usize,
            hidden: model.hidden(),
            elem_bytes: 4,
        };
        // Eight distinct bases, the shape the pointer array has on the node.
        let ptrs: Vec<u64> = (0..MAX_RANKS)
            .map(|rank| 0x1_0000_0000u64 + rank as u64 * 0x1000_0000u64)
            .collect();
        assert_eq!(ptrs.len(), 8);
        for row in &model.rows {
            let theirs = region
                .row_addr(&ptrs, row.dst, row.row)
                .expect("the host reference row_addr");
            let ours = ptrs[row.dst] + layout.row_offset(row.row) as u64;
            assert_eq!(
                theirs, ours,
                "row {} on rank {}: the host reference says {theirs:#x}, this transport says {ours:#x}",
                row.row, row.dst
            );
        }
        // And the bases are pairwise disjoint, as their own eight-buffer test
        // requires, so an address collision cannot be the reason they agree.
        for a in 0..ptrs.len() {
            for b in a + 1..ptrs.len() {
                assert_ne!(ptrs[a], ptrs[b]);
            }
        }
    }

    #[test]
    fn the_independent_model_agrees_with_stage_2_1() {
        let model = Model::new();
        let hidden = model.hidden();
        let ranks = model.geometry.num_ranks as usize;
        let layout = ops::EPLayout::new(
            model.geometry.num_experts as usize,
            ranks,
            model.topk(),
            hidden,
            model.geometry.expert_alignment as usize,
            model.geometry.max_tokens_per_rank as usize,
        )
        .expect("the host reference layout");

        let mut x_global = Vec::new();
        let mut topk_global = Vec::new();
        let mut weights_global = Vec::new();
        for rank in 0..ranks {
            x_global.extend_from_slice(&model.x[rank]);
            topk_global.extend_from_slice(&model.routing[rank]);
            weights_global.extend_from_slice(&model.weights[rank]);
        }
        let dispatched = ops::dispatch(
            &x_global,
            &model.tokens,
            &topk_global,
            &weights_global,
            &layout,
        )
        .expect("the host reference dispatch");

        // The plan: counts, alignment, offsets and the block bases agree.
        for dst in 0..ranks {
            let their_buffer = &dispatched.ranks[dst];
            assert_eq!(
                their_buffer.num_tokens_per_expert, model.plans[dst].counts,
                "rank {dst}: per-expert counts"
            );
            assert_eq!(
                their_buffer.expert_offsets, model.plans[dst].offsets,
                "rank {dst}: expert offsets"
            );
            assert_eq!(
                their_buffer.num_expanded_tokens, model.plans[dst].total_rows,
                "rank {dst}: expanded rows"
            );
            for row in model.rows.iter().filter(|row| row.dst == dst) {
                assert_eq!(
                    model.plans[dst].block_base[row.src][row.local_expert] + {
                        // position of this row inside its (src, expert) block
                        model
                            .rows
                            .iter()
                            .filter(|other| {
                                other.dst == dst
                                    && other.local_expert == row.local_expert
                                    && other.src == row.src
                                    && (other.token, other.slot) < (row.token, row.slot)
                            })
                            .count()
                    },
                    row.row,
                    "rank {dst}: row placement of (src {}, token {}, slot {})",
                    row.src,
                    row.token,
                    row.slot
                );
            }
            // The reference's own description of every valid row.
            let mut theirs: Vec<(usize, usize, usize)> = their_buffer
                .expanded_rows
                .iter()
                .map(|row| (row.token, row.slot, row.row))
                .collect();
            theirs.sort_unstable();
            // Their `ExpandedRow::token` is the index into the caller's GLOBAL
            // token array (the concatenation of the ranks' buffers), not the
            // source-local index and not src_token_global.
            let mut global_start = vec![0usize; ranks];
            for src in 1..ranks {
                global_start[src] = global_start[src - 1] + model.tokens[src - 1];
            }
            let mut mine: Vec<(usize, usize, usize)> = model
                .rows
                .iter()
                .filter(|row| row.dst == dst)
                .map(|row| (global_start[row.src] + row.token, row.slot, row.row))
                .collect();
            mine.sort_unstable();
            assert_eq!(theirs, mine, "rank {dst}: valid row set");
        }

        // Dispatch data: the reference stores each row's source activation.
        for dst in 0..ranks {
            for row in model.rows.iter().filter(|row| row.dst == dst) {
                let start = row.row * hidden;
                assert_eq!(
                    &dispatched.ranks[dst].x[start..start + hidden],
                    &model.x[row.src][row.token * hidden..(row.token + 1) * hidden],
                    "rank {dst}: dispatched row {}",
                    row.row
                );
            }
        }

        // Combine: the weighted expert rows and the sum in rank order.
        let weighted = ops::run_weighted_experts(&dispatched, |_expert, row| row.to_vec())
            .expect("the host reference weighted experts");
        let bias_global: Vec<f32> = model.bias.iter().flatten().copied().collect();
        let their_y = ops::combine(&dispatched, &weighted, Some(&bias_global))
            .expect("the host reference combine");
        let mut offset = 0usize;
        for rank in 0..ranks {
            let length = model.tokens[rank] * hidden;
            let mine = model.expected_y_weighted_identity(rank);
            for (index, (theirs, ours)) in their_y[offset..offset + length]
                .iter()
                .zip(mine.iter())
                .enumerate()
            {
                assert_eq!(
                    theirs.to_bits(),
                    ours.to_bits(),
                    "rank {rank} y[{index}]: the host reference {theirs} vs model {ours}"
                );
            }
            offset += length;
        }
    }
}

// ---------------------------------------------------------------------------
// The node test: eight processes, cudaIpc, one segment per rank. It is
// #[ignore]d because it needs eight B200s; scripts/dsv41f/ep-p2p-node-selftest.sh
// runs it under the broker, and the parent process refuses a run in which a
// child executed nothing.
// ---------------------------------------------------------------------------

#[cfg(all(test, ds41f_cuda_ops))]
mod node_transport {
    use super::fixture::{Model, RANKS};
    use super::*;
    use core::ffi::c_void;
    use ds41f_sys::abi::dtype;
    use std::ffi::CString;

    const TEST_PATH: &str = "ep::node_transport::eight_processes_open_each_others_segments_and_round_trip";
    const CHILD_ENV: &str = "DS41F_EP_NODE_RANK";
    const DIR_ENV: &str = "DS41F_EP_NODE_DIR";

    const CUDA_MEMCPY_HOST_TO_DEVICE: i32 = 1;
    const CUDA_MEMCPY_DEVICE_TO_HOST: i32 = 2;

    /// `cudaPointerAttributes`: the memory type, the device ordinal, and the
    /// device/host pointers, in that order. The `slack` tail is deliberate: the
    /// driver writes its own struct, and a future CUDA that grows it must not
    /// write past this Rust stack frame. Only `device` is read.
    #[repr(C)]
    #[allow(dead_code)]
    struct PointerAttributes {
        memory_type: i32,
        device: i32,
        device_pointer: *mut c_void,
        host_pointer: *mut c_void,
        slack: [u64; 16],
    }

    impl PointerAttributes {
        fn unknown() -> PointerAttributes {
            PointerAttributes {
                memory_type: -1,
                device: -1,
                device_pointer: core::ptr::null_mut(),
                host_pointer: core::ptr::null_mut(),
                slack: [0; 16],
            }
        }
    }

    extern "C" {
        fn cudaMalloc(pointer: *mut *mut c_void, bytes: usize) -> i32;
        fn cudaFree(pointer: *mut c_void) -> i32;
        fn cudaMemcpy(
            destination: *mut c_void,
            source: *const c_void,
            bytes: usize,
            kind: i32,
        ) -> i32;
        fn cudaPointerGetAttributes(
            attributes: *mut PointerAttributes,
            pointer: *const c_void,
        ) -> i32;
    }

    /// An owned device buffer. The shim exposes no allocator, so the test owns
    /// its operands the same way the driver does: cudaMalloc and a descriptor.
    struct DeviceBuffer {
        pointer: *mut c_void,
        bytes: usize,
    }

    impl DeviceBuffer {
        fn from_host<T>(values: &[T]) -> DeviceBuffer {
            let bytes = core::mem::size_of_val(values);
            let mut pointer = core::ptr::null_mut();
            // SAFETY: cudaMalloc writes the pointer; bytes is the slice size.
            let status = unsafe { cudaMalloc(&mut pointer, bytes) };
            assert_eq!(status, 0, "cudaMalloc({bytes}) failed with {status}");
            // SAFETY: both buffers are live and disjoint for `bytes`.
            let copied = unsafe {
                cudaMemcpy(
                    pointer,
                    values.as_ptr() as *const c_void,
                    bytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                )
            };
            assert_eq!(copied, 0, "cudaMemcpy(host->device) failed with {copied}");
            DeviceBuffer { pointer, bytes }
        }

        fn zeroed(bytes: usize) -> DeviceBuffer {
            let zeros = vec![0u8; bytes];
            DeviceBuffer::from_host(&zeros)
        }

        fn to_host_f32(&self, count: usize) -> Vec<f32> {
            assert_eq!(count * 4, self.bytes, "buffer is not `count` f32 values");
            let mut values = vec![0f32; count];
            // SAFETY: the destination holds `bytes` bytes and the device buffer
            // is `bytes` long.
            let copied = unsafe {
                cudaMemcpy(
                    values.as_mut_ptr() as *mut c_void,
                    self.pointer,
                    self.bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                )
            };
            assert_eq!(copied, 0, "cudaMemcpy(device->host) failed with {copied}");
            values
        }

        fn as_mut(&mut self) -> *mut c_void {
            self.pointer
        }
    }

    impl Drop for DeviceBuffer {
        fn drop(&mut self) {
            // SAFETY: the pointer came from cudaMalloc and is freed once.
            unsafe {
                cudaFree(self.pointer);
            }
        }
    }

    /// Copies `count` f32 from a device address (a peer segment included) to
    /// the host. This is the read side of the pointer array: if `base` were the
    /// wrong rank's segment the bytes would be another rank's rows.
    fn read_device_f32(base: i64, byte_offset: i64, count: usize) -> Vec<f32> {
        let mut values = vec![0f32; count];
        // SAFETY: the source is inside a mapped segment and the destination
        // holds `count * 4` bytes.
        let status = unsafe {
            cudaMemcpy(
                values.as_mut_ptr() as *mut c_void,
                (base as usize + byte_offset as usize) as *const c_void,
                count * 4,
                CUDA_MEMCPY_DEVICE_TO_HOST,
            )
        };
        assert_eq!(status, 0, "cudaMemcpy(peer row) failed with {status}");
        values
    }

    /// The child: one rank of the eight. Every child performs the whole
    /// pipeline and compares against the reference model, so a failure names its
    /// rank; the parent only has to see the eight markers.
    fn child(rank: usize, dir: &std::path::Path) {
        assert_eq!(mode(), Mode::CudaIpc, "a device child on the host body is a false green");
        let model = Model::from_routing_file(&dir.join("routing.bin"));
        let geometry = model.geometry;
        let hidden = model.hidden();
        let topk = model.topk();
        let tokens = model.tokens[rank];

        let dir_c = CString::new(dir.to_str().expect("utf-8")).expect("no NUL");
        let tag = CString::new("stage22node").expect("no NUL");
        let config = PeerConfig {
            rendezvous_dir: dir_c.as_ptr(),
            session_tag: tag.as_ptr(),
            geometry,
            rank: rank as i32,
            device: rank as i32,
            timeout_ms: 120000,
            reserved: 0,
        };
        let mut set = peer_create(&config).expect("peer create");
        assert_eq!(set.num_ranks, RANKS as i32);
        assert_eq!(set.ptrs[rank], set.base);
        let layout = segment_layout(&geometry).expect("layout");

        // Record which device the runtime attributes to a peer mapping. The
        // defect this test found was a disagreement about exactly this number:
        // the handle names the exporting device, and cudaPointerGetAttributes
        // on the mapped pointer reports the importing context's device. The
        // transport now accepts either end, so the run that proves the
        // transport works also carries the measured attribution in its marker
        // instead of leaving the rule's premise inferred.
        let probed_peer = (rank + 1) % RANKS;
        let mut attributes = PointerAttributes::unknown();
        // SAFETY: the pointer is inside a mapped peer segment and the struct is
        // the C layout, with slack past its end.
        let probed = unsafe {
            cudaPointerGetAttributes(&mut attributes, set.ptrs[probed_peer] as *const c_void)
        };
        assert_eq!(
            probed, 0,
            "rank {rank}: cudaPointerGetAttributes(peer {probed_peer}) failed with {probed}"
        );
        assert_eq!(
            attributes.memory_type, 2,
            "rank {rank}: peer {probed_peer} is memory type {}, not device memory",
            attributes.memory_type
        );

        peer_selftest(&mut set, 2).expect("pointer selftest");

        // Write through the array's own entry and read through every peer's:
        // the same check the host test makes, but the write is a cudaMemcpy to
        // ptrs[rank] and the reads are cudaMemcpy from ptrs[peer], i.e. the
        // aliasing claim is made through the pointers a kernel would use.
        assert_eq!(set.ptrs[rank], set.base, "rank {rank}: array entry vs base");
        let alias_offset = set.segment_bytes - 8;
        let tag: u64 = 0xA5A5_0000_0000_0000 | rank as u64;
        let tag_bytes = tag.to_le_bytes();
        let mut tag_device = DeviceBuffer::from_host(&tag_bytes);
        let mut tag_host = [0u8; 8];
        // SAFETY: the destination is inside this rank's mapped segment.
        let status = unsafe {
            cudaMemcpy(
                (set.ptrs[rank] as usize + alias_offset as usize) as *mut c_void,
                tag_device.as_mut(),
                8,
                CUDA_MEMCPY_HOST_TO_DEVICE,
            )
        };
        assert_eq!(status, 0, "alias write failed with {status}");
        peer_barrier(&mut set, "test.local_alias_write").expect("barrier");
        for peer in 0..RANKS {
            // SAFETY: the source is inside a mapped peer segment.
            let status = unsafe {
                cudaMemcpy(
                    tag_host.as_mut_ptr() as *mut c_void,
                    (set.ptrs[peer] as usize + alias_offset as usize) as *const c_void,
                    8,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                )
            };
            assert_eq!(status, 0, "alias read failed with {status}");
            let seen = u64::from_le_bytes(tag_host);
            assert_eq!(
                seen,
                0xA5A5_0000_0000_0000 | peer as u64,
                "rank {rank}: rank {peer}'s own entry did not read as rank {peer}'s word"
            );
        }
        peer_barrier(&mut set, "test.local_alias_read").expect("barrier");

        let x = model.x[rank].clone();
        let weights = model.weights[rank].clone();
        let routing = model.routing[rank].clone();
        let mut x_dev = DeviceBuffer::from_host(&x);
        let mut weights_dev = DeviceBuffer::from_host(&weights);
        let mut routing_dev = DeviceBuffer::from_host(&routing);
        let x_tensor = Tensor::contiguous_2d(
            x_dev.as_mut(),
            tokens as i64,
            hidden as i64,
            dtype::F32,
        );
        let weights_tensor = Tensor::contiguous_2d(
            weights_dev.as_mut(),
            tokens as i64,
            topk as i64,
            dtype::F32,
        );
        let routing_tensor = Tensor::contiguous_2d(
            routing_dev.as_mut(),
            tokens as i64,
            topk as i64,
            DTYPE_I64,
        );
        let outcome = dispatch(
            &mut set,
            &x_tensor,
            &routing_tensor,
            &weights_tensor,
            tokens as i32,
        )
        .expect("dispatch");
        assert_eq!(
            outcome.num_expanded_rows as usize, model.plans[rank].total_rows,
            "rank {rank}: expanded rows"
        );

        // Read every rank's rows through the pointer array: this is the
        // cross-process P2P read that the pointer array exists for.
        for row in model.rows.iter() {
            let got = read_device_f32(set.ptrs[row.dst], layout.row_offset(row.row), hidden);
            let want = &model.x[row.src][row.token * hidden..(row.token + 1) * hidden];
            assert_eq!(
                got, want,
                "rank {rank}: peer row {} on rank {} carries the wrong token",
                row.row, row.dst
            );
        }
        peer_barrier(&mut set, "test.rows_read").expect("barrier after row read");

        // Combine with row-specific expert rows, on the device.
        let expert_rows = model.expert_rows(rank);
        let mut expert_dev = DeviceBuffer::from_host(&expert_rows);
        let mut y_dev = DeviceBuffer::zeroed(tokens * hidden * 4);
        let bias = model.bias[rank].clone();
        let mut bias_dev = DeviceBuffer::from_host(&bias);
        let expert_tensor = Tensor::contiguous_2d(
            expert_dev.as_mut(),
            model.plans[rank].total_rows as i64,
            hidden as i64,
            dtype::F32,
        );
        let bias_tensor = Tensor::contiguous_2d(
            bias_dev.as_mut(),
            tokens as i64,
            hidden as i64,
            dtype::F32,
        );
        let mut y_tensor =
            Tensor::contiguous_2d(y_dev.as_mut(), tokens as i64, hidden as i64, dtype::F32);
        combine(
            &mut set,
            Some(&expert_tensor),
            Some(&bias_tensor),
            &mut y_tensor,
            tokens as i32,
        )
        .expect("combine");
        let y: Vec<f32> = y_dev.to_host_f32(tokens * hidden);
        let want = model.expected_y(rank, true);
        for (index, (got, expected)) in y.iter().zip(want.iter()).enumerate() {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "rank {rank}: y[{index}] = {got}, reference {expected}"
            );
        }
        peer_destroy(&mut set).expect("peer destroy");

        // The marker the parent requires. A child that skipped its test writes
        // nothing, and the parent then fails instead of reporting a green run
        // with no work in it. It also carries the measured mapping attribution:
        // peer_attributes_device is the importer's device, not the peer's.
        let marker = format!(
            "rank={rank} rows={} y={} peer={probed_peer} \
             peer_attributes_device={} local_device={rank}\n",
            model.plans[rank].total_rows,
            y.len(),
            attributes.device
        );
        std::fs::write(dir.join(format!("rank{rank}.ok")), marker).expect("write marker");
    }

    fn parent() {
        let dir = match std::env::var(DIR_ENV) {
            Ok(text) => std::path::PathBuf::from(text),
            Err(_) => {
                let path = std::env::temp_dir().join(format!(
                    "ds41f-ep-node-{}-{}",
                    std::process::id(),
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.subsec_nanos())
                        .unwrap_or(0)
                ));
                std::fs::create_dir_all(&path).expect("create node rendezvous dir");
                path
            }
        };
        let model = Model::new();
        model.write_routing_file(&dir.join("routing.bin"));

        // The child must be a real, ignored test: --list --ignored is the only
        // way to know before spawning that the exact name still exists. A
        // renamed test would otherwise make every child run zero tests and exit
        // zero, which is the false green this guard exists for.
        let exe = std::env::current_exe().expect("current exe");
        let listed = std::process::Command::new(&exe)
            .args(["--list", "--ignored"])
            .output()
            .expect("list tests");
        let listing = String::from_utf8_lossy(&listed.stdout);
        assert!(
            listing.contains(TEST_PATH),
            "{TEST_PATH} is not an ignored test in {}; the node run would execute nothing",
            exe.display()
        );

        let mut children: Vec<(usize, std::process::Child)> = Vec::new();
        for rank in 0..RANKS {
            // Spawn first, wait afterwards: a child blocks at the create
            // barrier until every other child has published its handle, so
            // waiting for one before starting the next would deadlock into the
            // timeout instead of running the test.
            let child = std::process::Command::new(&exe)
                .args([
                    "--exact",
                    TEST_PATH,
                    "--ignored",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CHILD_ENV, rank.to_string())
                .env(DIR_ENV, &dir)
                .spawn()
                .expect("spawn child");
            children.push((rank, child));
        }
        let mut failures = 0;
        for (rank, child) in children {
            let output = child.wait_with_output().expect("wait child");
            if !output.status.success() {
                failures += 1;
                eprintln!(
                    "EP-NODE rank {rank} FAILED:\n--- stdout ---\n{}\n--- stderr ---\n{}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
            }
        }
        let mut markers = 0;
        for rank in 0..RANKS {
            let path = dir.join(format!("rank{rank}.ok"));
            match std::fs::read_to_string(&path) {
                Ok(text) => {
                    assert!(
                        text.contains(&format!("rank={rank} ")),
                        "rank {rank}'s marker does not name its rank: {text:?}"
                    );
                    // Printed on the green path too: the marker carries the
                    // device the runtime attributed to a peer mapping, which is
                    // the number this transport was fixed on.
                    println!("EP-NODE marker rank {rank}: {}", text.trim_end());
                    markers += 1;
                }
                Err(error) => eprintln!("EP-NODE marker {} unreadable: {error}", path.display()),
            }
        }
        assert_eq!(failures, 0, "{failures} child process(es) failed");
        assert_eq!(
            markers, RANKS,
            "{markers} of {RANKS} children wrote a marker; a child that ran nothing is a false green"
        );
        println!(
            "EP-NODE OK ranks={RANKS} segments={} bytes={}",
            RANKS,
            set_segment_bytes(&model)
        );
    }

    fn set_segment_bytes(model: &Model) -> i64 {
        segment_layout(&model.geometry)
            .map(|layout| layout.segment_bytes)
            .unwrap_or(0)
    }

    /// Eight processes, eight cudaMalloc segments, one cudaIpc handle each,
    /// every rank opening all eight. It asserts the pointer array (pattern
    /// test), the dispatched row placement (peer reads), and the combine reverse
    /// (bitwise against the host reference's semantics), and it refuses to look green if
    /// a child ran nothing.
    #[test]
    #[ignore = "needs eight B200s and the cudaIpc transport; run \
                scripts/dsv41f/ep-p2p-node-selftest.sh under the broker"]
    fn eight_processes_open_each_others_segments_and_round_trip() {
        match std::env::var(CHILD_ENV) {
            Ok(text) => {
                let rank: usize = text.parse().expect("rank");
                let dir = std::env::var(DIR_ENV).expect("DS41F_EP_NODE_DIR");
                child(rank, std::path::Path::new(&dir));
            }
            Err(_) => parent(),
        }
    }
}
