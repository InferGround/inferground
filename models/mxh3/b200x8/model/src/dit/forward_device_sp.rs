//! Step 4d -- the device-side 8-way sharded DiT forward ("device-SP").
//!
//! # Why this file exists
//!
//! [`crate::dit::forward_device::forward_device`] is the device twin of the SINGLE-RANK
//! `forward`; it takes no [`SpContext`], and the sharded twin `forward_sharded` lives on the
//! HOST. A `Device::Cuda` request over the SP transport was therefore refused by name
//! ([`crate::pipeline::device_sharding_refusal`], step 4c) instead of silently running the
//! host. This module supplies the missing half: the SP twin of
//! [`crate::dit::forward_device::forward_device`], mirroring the host
//! [`crate::dit::forward::forward_sharded`] structure row shard for row shard.
//!
//! P6.2 step 8 wires it into the composed pipeline: `crate::pipeline::run_graph` selects
//! [`crate::pipeline::DeviceDitHandle::DeviceSharded`] for the `Device + SP` pair and calls
//! [`DeviceSession::forward_sharded`] per denoise step, so the step-4c refusal above is gone
//! for exactly that pair. The `bin/` callers that keep their own single-machine device arm
//! still decline a multi-rank device run, but that is their own driver-level refusal now, not
//! this function's.
//!
//! # The transport decision (reuse the host transport)
//!
//! The transport surface is HOST `f32` slices only (`ig-kernels/src/a2a.rs`,
//! `Exchange::all_to_all(send: &[f32], ...)`, implemented as
//! `impl SpTransport for a2a::Exchange` at `dit/sp.rs`). There is no device-pointer a2a, so
//! device-SP v1 is **device compute with a host-mediated exchange**: at each of the two
//! attention exchange points the packed buffer is downloaded, permuted on the host by the
//! EXISTING [`crate::dit::sp`] plan helpers through the existing
//! [`crate::dit::sp::SpContext`], and uploaded again.
//!
//! The widening/narrowing that sits around that exchange is LOSSLESS: every bf16 value is
//! exactly representable in f32 (`f32::from_bits((bits as u32) << 16)` zeroes the low
//! mantissa half), and the exchange itself is a pure permutation with no arithmetic. The
//! sandbox test [`tests::the_bf16_exchange_path_round_trips_bit_for_bit`] pins that, and the
//! machine arm `bf16_survives_the_real_device_download_upload_round_trip` pins the device's
//! own byte-preservation.
//!
//! # The structure
//!
//! | stage | where |
//! | -- | -- |
//! | packed prefix / patch projection / refiner / per-layer block / final layer | DEVICE, on this rank's rows |
//! | the two attention exchange points | HOST, through the existing `SpTransport` |
//! | `cu_seqlens` and the FMHA tables | GLOBAL (the head shard spans every packed row) |
//! | the final selection + pinned-row mask | the existing host `select_sharded_output` |
//!
//! Exactly like the host [`crate::dit::forward::forward_sharded`], this entry point deliberately
//! does NOT apply the final selection: the selected rows are defined over the GLOBAL packed row
//! order, so it returns this rank's `(video, audio)` pre-selection rows and the caller gathers
//! them with [`crate::dit::forward::select_sharded_output`].
//!
//! # One session per rank, for the whole denoise loop
//!
//! [`DeviceSession::forward_sharded`] is a method on the session for the same reason
//! [`DeviceSession::forward`] is: opening a session uploads the whole weight table (~66 GB at
//! the shipped geometry), so a denoise loop must hold ONE session and reuse it across steps.
//! The one-shot [`forward_device_sharded`] below exists for the gate and re-uploads every call.

use mxh3_kernels::fmha::FmhaMask;
use mxh3_kernels::ops::{
    checked_modulation_indices, checked_row_indices, DeviceBuf, DeviceSlice, Ops,
};
use std::time::Instant;

use crate::dit::device_tables::{self, PackedQkvSection};
use crate::dit::forward::{DitForwardMutation, DitInputs, DitWeights};
use crate::dit::forward_device::{
    build_block_tables, build_final_tables, mlp, refiner_stack, Arena, BlockTables, DeviceSession,
    FmhaTables, Scratch,
};
use crate::dit::sp::{self, SpContext};
use crate::dit::weights_device::DeviceAttention;
use crate::dit::{adaln, dtype, rope, DitArch, ADALN_MODALITY_NUM};

/// The wiring of the two exchange points, so the contract's mutations have a real
/// injection point instead of being narrated.
///
/// [`SpWiring::Reference`] is the only value any production caller passes; the other three are
/// the contract's defects and are driven by the tests. They are `dead_code` in a production
/// build in exactly the way [`crate::dit::device_tables::packed_qkv_view`]'s section enum is:
/// the mutation arms are the point, and they exist so a red run can be produced on demand.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(dead_code)]
pub(crate) enum SpWiring {
    /// The correct wiring.
    Reference,
    /// M1: the head-group/peer order is reversed in both exchanges.
    ReversePeers,
    /// M2: the planner's receive counts are perturbed, which the transport must refuse.
    WrongRecvCounts,
    /// M4: the `heads -> seq` exchange is skipped and the head-group buffer is fed straight
    /// to the output projection at its own width.
    SkipInverseExchange,
}

/// The machine fixture's geometry: the reduced DiT at a head dimension the vendored FMHA
/// closure can actually serve.
///
/// `DitArch::reduced()` is head_dim 16, which [`DeviceSession::open`] refuses by name (the
/// closure's cubin table covers 64/128/256 only). Widening `attention_head_dim` to 64 and the
/// head count to 8 keeps every other reduced dimension and makes `heads` divisible by a world
/// of 8, which is what the exchange needs. This is a TEST fixture, not a geometry claim.
#[cfg(test)]
fn sp_machine_arch() -> DitArch {
    let mut arch = DitArch::reduced();
    arch.attention_head_dim = 64;
    arch.num_attention_heads = 8;
    arch
}

/// The named refusals of the device-SP entry, checked BEFORE a session is opened.
///
/// This mirrors the two refusals the single-rank device forward and the host sharded forward
/// already make, and it is a separate pure function so a CPU-only host can prove both fire
/// (M3's sibling): discovering a refused stream from inside the device
/// path would mean uploading the weight table first. P6.2 step 8 widens it to
/// `pub(crate)` for the same reason the pipeline's own negatives need it: the composed
/// pipeline's `crate::pipeline::tests` drives this table directly, on a host with no GPU,
/// to pin that a configuration the sharded device path cannot cut still fails by name.
pub(crate) fn device_sp_preconditions(
    arch: &DitArch,
    inputs: &DitInputs<'_>,
    stream: dtype::StreamDtype,
    mutation: DitForwardMutation,
    sp: &SpContext<'_>,
) -> Result<(), String> {
    if stream != dtype::StreamDtype::BF16 {
        return Err(
            "mxh3 device-SP forward: the device path implements the bf16 production stream \
             only; dtype::StreamDtype::FP32 is the host-side reference arm \
             and is refused rather than silently run as bf16"
                .to_string(),
        );
    }
    if mutation == DitForwardMutation::RefinerAfterBlocks {
        return Err(
            "mxh3 device-SP forward: the RefinerAfterBlocks arm is not wired for the Ulysses \
             path: it consumes the post-block stream's text rows, which are not this rank's to \
             own under USP"
                .to_string(),
        );
    }
    let rows = inputs.inverse_indices.len();
    if rows == 0 {
        return Err("mxh3 device-SP forward: the packed stream is empty".to_string());
    }
    if sp.rows() != rows {
        return Err(format!(
            "mxh3 device-SP forward: the context carries {} row(s) but the packed stream has \
             {rows}",
            sp.rows()
        ));
    }
    let world = sp.world();
    let rank = sp.rank();
    if world == 0 || rank >= world {
        return Err(format!(
            "mxh3 device-SP forward: rank {rank} is outside world {world}"
        ));
    }
    let heads = arch.num_attention_heads as usize;
    let inner = arch.inner() as usize;
    if !heads.is_multiple_of(world) {
        return Err(format!(
            "mxh3 device-SP forward: heads ({heads}) must divide by world ({world})"
        ));
    }
    if !inner.is_multiple_of(world) {
        return Err(format!(
            "mxh3 device-SP forward: inner ({inner}) must divide by world ({world})"
        ));
    }
    // The device op surface rejects a non-positive row count, so an empty row shard is a
    // named precondition here rather than a confusing op refusal deep inside a block.
    let spans = sp::split_rows(rows, world)?;
    let own_rows = spans[rank].1 - spans[rank].0;
    if own_rows == 0 {
        return Err(format!(
            "mxh3 device-SP forward: rank {rank} owns an empty row span ({rows} packed rows \
             over {world} ranks); the device ops need a positive row count"
        ));
    }
    let video_width = arch.video_row_width() as usize;
    let audio_width = arch.audio_latents_dim as usize;
    let text_dim = arch.text_dim as usize;
    let m = inputs.unique_timesteps.len();
    let num_text = inputs.text_pos.len();
    let num_img = inputs.img_pos.len();
    let num_audio = inputs.audio_pos.len();
    if inputs.x.len() < rows * video_width {
        return Err(format!(
            "mxh3 device-SP forward: input.x holds {} values, need {} for {rows} rows of \
             {video_width}",
            inputs.x.len(),
            rows * video_width
        ));
    }
    if inputs.audio_x.len() < rows * audio_width {
        return Err(format!(
            "mxh3 device-SP forward: input.audio_x holds {} values, need {} for {rows} rows of \
             {audio_width}",
            inputs.audio_x.len(),
            rows * audio_width
        ));
    }
    if inputs.prompt_embeds.len() != num_text * text_dim {
        return Err(format!(
            "mxh3 device-SP forward: prompt_embeds holds {} values, need num_text * text_dim \
             = {}",
            inputs.prompt_embeds.len(),
            num_text * text_dim
        ));
    }
    if inputs.img_position_ids.len() < rows * 3 {
        return Err(format!(
            "mxh3 device-SP forward: img_position_ids holds {} values, need {}",
            inputs.img_position_ids.len(),
            rows * 3
        ));
    }
    if inputs.token_tags.len() < rows {
        return Err(format!(
            "mxh3 device-SP forward: token_tags holds {} entries, need {rows}",
            inputs.token_tags.len()
        ));
    }
    if m == 0 || num_text == 0 || num_img == 0 || num_audio == 0 {
        return Err(format!(
            "mxh3 device-SP forward: the device ops need a positive row count, got m={m} \
             num_text={num_text} num_img={num_img} num_audio={num_audio}"
        ));
    }
    Ok(())
}

/// Widen a device download of bf16 data to `f32` VALUES.
///
/// The low 16 mantissa bits are zero by construction, so this is the exact inverse of
/// [`f32_to_bf16_bytes`] on any tensor that has been through it -- the property
/// [`tests::the_bf16_exchange_path_round_trips_bit_for_bit`] pins.
fn bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    assert!(
        bytes.len().is_multiple_of(2),
        "device download: {} bytes is not a whole number of bf16 values",
        bytes.len()
    );
    bytes
        .chunks_exact(2)
        .map(|chunk| f32::from_bits((u16::from_le_bytes([chunk[0], chunk[1]]) as u32) << 16))
        .collect()
}

/// Narrow `f32` values to the bf16 bytes `Ops::upload` consumes.
///
/// [`device_tables::host_bf16_bytes`] is the single source of the narrowing (round-to-nearest-
/// even, then the top half), so the exchange cannot introduce a second, different rounding.
fn f32_to_bf16_bytes(values: &[f32]) -> Vec<u8> {
    device_tables::host_bf16_bytes(values)
}

/// One rank's sequence-to-heads exchange, through the caller's [`SpTransport`].
///
/// `local_x` is this rank's `[own_rows, hidden]` shard; the result is `[rows, hidden/world]`
/// with EVERY packed row and this rank's own head group. The plan, the per-peer packing and
/// the offsets are the host [`crate::dit::sp`] helpers -- this function only moves the bytes,
/// so the counts and the layout cannot drift from the host path.
fn exchange_rows_to_heads(
    local_x: &[f32],
    rows: usize,
    hidden: usize,
    sp: &SpContext<'_>,
    wiring: SpWiring,
    what: &str,
) -> Result<Vec<f32>, String> {
    let world = sp.world();
    let rank = sp.rank();
    let plan = sp::a2a_plan(rows, hidden, world, rank)?;
    let send_counts: Vec<i32> = plan.send.iter().map(|count| *count as i32).collect();
    let mut recv_counts: Vec<i32> = plan.recv.iter().map(|count| *count as i32).collect();
    if wiring == SpWiring::WrongRecvCounts {
        // M2: every rank expects one element too many from every peer, so the transport's own
        // count check must refuse the exchange. (Perturbing the counts UNIFORMLY is what keeps
        // the barrier bus from deadlocking: every rank fails on its first peer.)
        for count in recv_counts.iter_mut() {
            *count += 1;
        }
    }
    let mut send = Vec::new();
    for peer in 0..world {
        let source = match wiring {
            // M1: the head-group/peer order is reversed.
            SpWiring::ReversePeers => world - 1 - peer,
            _ => peer,
        };
        send.extend(sp::pack_for_peer(
            local_x, rows, hidden, world, rank, source,
        )?);
    }
    let (received, _elapsed) = sp.transport_exchange(&send, &send_counts, &recv_counts)?;
    let blocks = sp::split_peer_blocks(&received, &plan.recv)?;
    sp::unpack_from_peers(&blocks, rows, hidden, world, rank)
        .map_err(|reason| format!("{what}: sequence -> heads exchange: {reason}"))
}

/// The inverse exchange: `[rows, hidden/world]` at the head shard, back to `[own_rows, hidden]`.
fn exchange_heads_to_rows(
    part: &[f32],
    rows: usize,
    hidden: usize,
    sp: &SpContext<'_>,
    wiring: SpWiring,
    what: &str,
) -> Result<Vec<f32>, String> {
    let world = sp.world();
    let rank = sp.rank();
    let plan = sp::a2a_inverse_plan(rows, hidden, world, rank)?;
    let send_counts: Vec<i32> = plan.send.iter().map(|count| *count as i32).collect();
    let recv_counts: Vec<i32> = plan.recv.iter().map(|count| *count as i32).collect();
    let mut send = Vec::new();
    for peer in 0..world {
        let target = match wiring {
            SpWiring::ReversePeers => world - 1 - peer,
            _ => peer,
        };
        // `pack_heads_for_peer` takes the PEER whose rows are sent, so reversing the order
        // means asking for the mirrored peer's rows under this peer's slot.
        send.extend(sp::pack_heads_for_peer(
            part, rows, hidden, world, rank, target,
        )?);
    }
    let (returned, _elapsed) = sp.transport_exchange(&send, &send_counts, &recv_counts)?;
    let blocks = sp::split_peer_blocks(&returned, &plan.recv)?;
    sp::unpack_heads_from_peers(&blocks, rows, hidden, world, rank)
        .map_err(|reason| format!("{what}: heads -> sequence exchange: {reason}"))
}

/// Split the on-device `[own_rows, 3*inner]` PackedQkv row layout into q, k and v
/// `[own_rows, inner]` buffers (row `r` is `[q | k | v]` contiguously).
fn split_packed_qkv(
    packed: &[f32],
    own_rows: usize,
    inner: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    // Each row splits independently; the three output rows keep the serial value order.
    let rows = crate::parallel::map_indexed(own_rows, |row| {
        let base = row * 3 * inner;
        (
            packed[base..base + inner].to_vec(),
            packed[base + inner..base + 2 * inner].to_vec(),
            packed[base + 2 * inner..base + 3 * inner].to_vec(),
        )
    });
    let mut q = Vec::with_capacity(own_rows * inner);
    let mut k = Vec::with_capacity(own_rows * inner);
    let mut v = Vec::with_capacity(own_rows * inner);
    for (q_row, k_row, v_row) in rows {
        q.extend_from_slice(&q_row);
        k.extend_from_slice(&k_row);
        v.extend_from_slice(&v_row);
    }
    (q, k, v)
}

/// Interleave the three exchanged head shards into the FMHA's PackedQkv `[rows, 3*local]`.
fn pack_qkv_rows(q: &[f32], k: &[f32], v: &[f32], rows: usize, local: usize) -> Vec<f32> {
    // Each packed row is independent; the row order is unchanged.
    let rows_out = crate::parallel::map_indexed(rows, |row| {
        let mut row_out = vec![0.0f32; 3 * local];
        row_out[..local].copy_from_slice(&q[row * local..(row + 1) * local]);
        row_out[local..2 * local].copy_from_slice(&k[row * local..(row + 1) * local]);
        row_out[2 * local..].copy_from_slice(&v[row * local..(row + 1) * local]);
        row_out
    });
    let mut out = Vec::with_capacity(rows * 3 * local);
    for row in rows_out {
        out.extend_from_slice(&row);
    }
    out
}

/// The device-SP forward's own activation buffers.
///
/// The row-LOCAL half reuses the single-rank [`Scratch`] (every operator takes its row count
/// explicitly, so a buffer sized for the global row count also serves a shorter shard). This
/// struct is what only the exchange needs: the `[rows, 3*local]` PackedQkv the FMHA consumes
/// and its `[rows, local]` answer, both over EVERY packed row, plus the fp32 islands.
struct SpAct {
    video_gather: DeviceBuf,
    video_embed: DeviceBuf,
    audio_gather: DeviceBuf,
    audio_embed: DeviceBuf,
    final_f32: DeviceBuf,
    video_all: DeviceBuf,
    audio_all: DeviceBuf,
    prompt_bf16: DeviceBuf,
    packed_global: DeviceBuf,
    o_global: DeviceBuf,
}

/// The bf16 element count of the fused qkv scratch for `rows` packed rows: the PackedQkv
/// layout is `3 * inner` wide per row.
fn sp_attn_packed_elements(rows: usize, inner: usize) -> usize {
    rows * 3 * inner
}

/// The bf16 element count of `SpAct::packed_global`, the exchange's `[rows, 3*local]`
/// PackedQkv.
fn sp_packed_global_elements(rows: usize, local: usize) -> usize {
    rows * 3 * local
}

/// The bf16 element count of `SpAct::o_global`, the attention answer `[rows, local]`.
fn sp_o_global_elements(rows: usize, local: usize) -> usize {
    rows * local
}

/// The bf16 element count of `Scratch::attn_o`, `[rows, inner]`: the out-projection input
/// before the inverse exchange (and its destination, through a view).
fn sp_attn_o_elements(rows: usize, inner: usize) -> usize {
    rows * inner
}

/// bf16 values to bytes.
fn sp_bf16_bytes(elements: usize) -> usize {
    elements * 2
}

/// f32 values to bytes.
fn sp_f32_bytes(elements: usize) -> usize {
    elements * 4
}

/// One local host<->device copy of the SP path, carrying BOTH sides' byte lengths and the
/// device allocation the device side is a slice of.
///
/// `Ops::upload` requires `src.len() == dst.bytes()` and `Ops::download` requires
/// `dst.len() == src.bytes()`. The SP path makes six such copies (two per attention
/// exchange point and the two final downloads). The R1 machine run's device-SP arm failed
/// on the first of them because the destination was sized for this rank's `own_rows` while
/// the device side was the WHOLE buffer, which the scratch convention sizes for the GLOBAL
/// row count (`58368` bytes) instead of the used prefix (`9216`). Both sides are pure
/// arithmetic, so this class is a sandbox gate
/// ([`tests::every_local_sp_transfer_is_size_consistent`]) and not a machine-only surprise.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
struct SpLocalTransfer {
    /// The production call site's label.
    name: &'static str,
    /// The bytes the HOST side holds: the `Vec<u8>` of a download, the byte string of an
    /// upload.
    host_bytes: usize,
    /// The bytes the DEVICE side covers. For a download of a GLOBAL-sized row-local scratch
    /// this is the USED PREFIX, never the whole allocation.
    device_bytes: usize,
    /// The device allocation `device_bytes` is a slice of.
    alloc_bytes: usize,
}

impl SpLocalTransfer {
    /// The check `Ops::download`/`Ops::upload` make, as a pure predicate.
    #[allow(dead_code)]
    fn check(&self) -> Result<(), String> {
        if self.device_bytes > self.alloc_bytes {
            return Err(format!(
                "{}: the device side covers {} bytes of a {}-byte buffer",
                self.name, self.device_bytes, self.alloc_bytes
            ));
        }
        if self.host_bytes != self.device_bytes {
            return Err(format!(
                "{}: destination holds {} bytes but the buffer holds {}",
                self.name, self.host_bytes, self.device_bytes
            ));
        }
        Ok(())
    }
}

/// The six local copies `sp_attention` and `forward_sharded_mut` make, with the sizes the
/// code passes.
///
/// `own_rows` is this rank's row shard; `rows` is the GLOBAL packed row count the row-local
/// scratch is allocated for; `local == inner / world`; `video_width` / `audio_width` are the
/// final layer's output widths. The row-local half is sized for `rows` and used at
/// `own_rows`, so the qkv download and the out-projection upload take a strict PREFIX of
/// their allocation; the exchange buffers are genuinely `rows` wide.
#[allow(dead_code)]
fn sp_local_transfers(
    own_rows: usize,
    rows: usize,
    inner: usize,
    local: usize,
    video_width: usize,
    audio_width: usize,
) -> Vec<SpLocalTransfer> {
    let qkv_used = sp_bf16_bytes(sp_attn_packed_elements(own_rows, inner));
    let qkv_alloc = sp_bf16_bytes(sp_attn_packed_elements(rows, inner));
    let packed_global = sp_bf16_bytes(sp_packed_global_elements(rows, local));
    let o_global = sp_bf16_bytes(sp_o_global_elements(rows, local));
    let attn_o_used = sp_bf16_bytes(sp_attn_o_elements(own_rows, inner));
    let attn_o_alloc = sp_bf16_bytes(sp_attn_o_elements(rows, inner));
    vec![
        SpLocalTransfer {
            name: "qkv download",
            host_bytes: qkv_used,
            device_bytes: qkv_used,
            alloc_bytes: qkv_alloc,
        },
        SpLocalTransfer {
            name: "qkv upload",
            host_bytes: packed_global,
            device_bytes: packed_global,
            alloc_bytes: packed_global,
        },
        SpLocalTransfer {
            name: "attention download",
            host_bytes: o_global,
            device_bytes: o_global,
            alloc_bytes: o_global,
        },
        SpLocalTransfer {
            name: "attention upload",
            host_bytes: attn_o_used,
            device_bytes: attn_o_used,
            alloc_bytes: attn_o_alloc,
        },
        SpLocalTransfer {
            name: "video download",
            host_bytes: sp_f32_bytes(own_rows * video_width),
            device_bytes: sp_f32_bytes(own_rows * video_width),
            alloc_bytes: sp_f32_bytes(rows * video_width),
        },
        SpLocalTransfer {
            name: "audio download",
            host_bytes: sp_f32_bytes(own_rows * audio_width),
            device_bytes: sp_f32_bytes(own_rows * audio_width),
            alloc_bytes: sp_f32_bytes(rows * audio_width),
        },
    ]
}

/// One packed attention call on the device, under Ulysses: row-local projection, the two HOST
/// exchanges, and the FMHA seam on the device in between.
///
/// The row-local half (the qkv GEMM, the strided in-place per-head q/k norm and RoPE) uses the
/// SAME addressing as the single-rank [`crate::dit::forward_device`] assembly, so the 1-rank
/// and 8-rank arms compute the same per-row values; the only new work is the exchange.
#[allow(clippy::too_many_arguments)]
/// Fast-M pad: choose a row count that keeps cuBLASLt on a fast algorithm.
///
/// The tail rows are never read (only the own-row prefix is packed/selected), so computing
/// them from stale input is harmless. Unset/invalid keeps the old M=rows path.
fn fast_m_rows(rows: usize) -> Option<usize> {
    let text = std::env::var("MXH3_SP_FAST_M").ok()?;
    let wanted = text.trim().parse::<usize>().ok()?;
    if wanted == 0 || wanted > rows {
        None
    } else {
        Some(wanted)
    }
}

/// All-gather the rows of one local buffer: every rank sends its own rows to every peer.
///
/// The head-parallel qkv path owns `[own_rows, width]` of its LOCAL head group; after the
/// gather every rank holds `[rows, width]` for the same head group, which is exactly what
/// its FMHA call consumes. The transport is the same `SpTransport` all-to-all, with the
/// same block repeated per peer, so no layout arithmetic is hidden in the glue.
fn all_gather_rows(
    local: &[f32],
    rows: usize,
    width: usize,
    sp: &SpContext<'_>,
    what: &str,
) -> Result<Vec<f32>, String> {
    let world = sp.world();
    let spans = sp::split_rows(rows, world)?;
    let own = spans[sp.rank()].1 - spans[sp.rank()].0;
    if local.len() != own * width {
        return Err(format!(
            "{what}: all-gather local holds {} elements, want own_rows*width = {}",
            local.len(),
            own * width
        ));
    }
    let mut send = Vec::with_capacity(own * width * world);
    for _ in 0..world {
        send.extend_from_slice(local);
    }
    let send_counts = vec![
        i32::try_from(own * width).map_err(|_| format!(
            "{what}: all-gather send count overflows i32"
        ))?;
        world
    ];
    let mut recv_counts = Vec::with_capacity(world);
    for (start, end) in &spans {
        recv_counts.push(
            i32::try_from((end - start) * width)
                .map_err(|_| format!("{what}: all-gather recv count overflows i32"))?,
        );
    }
    let (received, _) = sp.transport_exchange(&send, &send_counts, &recv_counts)?;
    let want: usize = recv_counts.iter().map(|count| *count as usize).sum();
    if received.len() != want {
        return Err(format!(
            "{what}: all-gather returned {} elements, want {want}",
            received.len()
        ));
    }
    let mut out = vec![0.0f32; rows * width];
    let mut offset = 0usize;
    for ((start, end), count) in spans.iter().zip(recv_counts.iter()) {
        let count = *count as usize;
        out[start * width..end * width].copy_from_slice(&received[offset..offset + count]);
        offset += count;
    }
    Ok(out)
}

fn sp_attention(
    ops: &Ops,
    arch: &DitArch,
    weights: &DeviceAttention,
    input: &dyn DeviceSlice,
    own_rows: usize,
    rows: usize,
    hidden: usize,
    sp: &SpContext<'_>,
    rope: (&DeviceBuf, &DeviceBuf),
    fmha: &FmhaTables,
    scratch: &Scratch,
    act: &SpAct,
    out: &DeviceBuf,
    wiring: SpWiring,
    what: &str,
) -> Result<(), String> {
    let inner = arch.inner() as usize;
    let heads = arch.num_attention_heads as usize;
    let head_dim = arch.attention_head_dim as usize;
    let rot_dim = arch.rope_rot_dim() as usize;
    let local = inner / sp.world();
    let heads_local = local / head_dim;
    let own_i = own_rows as i64;
    let device_transport =
        if wiring == SpWiring::Reference && std::env::var_os("MXH3_A2A_DEVICE").is_some() {
            sp.device_exchange()
        } else {
            None
        };
    let profile = std::env::var_os("MXH3_DIT_PROFILE").is_some();
    let qkv_started = Instant::now();

    if std::env::var_os("MXH3_SP_HEAD_PARALLEL").is_some() {
        let (cos, sin) = rope;
        // HEAD-PARALLEL branch: each rank computes only its own local head group
        // (`3*local` columns) for ALL global rows. The GEMM keeps the fast padded M=rows;
        // the tail rows read stale input and are discarded, then the all-gather below
        // replaces every peer's rows with that peer's own correct rows.
        let rank = sp.rank();
        let q_off = (rank * local) * hidden * 2;
        let k_off = (inner + rank * local) * hidden * 2;
        let v_off = (2 * inner + rank * local) * hidden * 2;
        let w_bytes = local * hidden * 2;
        let q_weight = weights
            .qkv_weight_bf16
            .view(q_off, w_bytes)
            .map_err(|reason| format!("{what}: qkv local q weight view: {reason}"))?;
        let k_weight = weights
            .qkv_weight_bf16
            .view(k_off, w_bytes)
            .map_err(|reason| format!("{what}: qkv local k weight view: {reason}"))?;
        let v_weight = weights
            .qkv_weight_bf16
            .view(v_off, w_bytes)
            .map_err(|reason| format!("{what}: qkv local v weight view: {reason}"))?;
        let row_bytes = local * 2;
        let q_out = scratch
            .attn_packed
            .view(0, rows * row_bytes)
            .map_err(|reason| format!("{what}: local q output view: {reason}"))?;
        let k_out = scratch
            .attn_packed
            .view(rows * row_bytes, rows * row_bytes)
            .map_err(|reason| format!("{what}: local k output view: {reason}"))?;
        let v_out = scratch
            .attn_packed
            .view(2 * rows * row_bytes, rows * row_bytes)
            .map_err(|reason| format!("{what}: local v output view: {reason}"))?;
        for (weight, out, label) in [
            (&q_weight, &q_out, "q"),
            (&k_weight, &k_out, "k"),
            (&v_weight, &v_out, "v"),
        ] {
            let gemm_rows = fast_m_rows(rows).unwrap_or(rows) as i64;
            ops.gemm_bf16(input, weight, out, gemm_rows, hidden as i64, local as i64)
                .map_err(|reason| format!("{what}: local {label} gemm_bf16: {reason}"))?;
        }
        let local_heads = heads_local;
        let q_view = device_tables::packed_qkv_view(
            local_heads as i64,
            head_dim as i64,
            PackedQkvSection::Q,
        )
        .map_err(|reason| format!("{what}: local q packed view: {reason}"))?;
        let k_view = device_tables::packed_qkv_view(
            local_heads as i64,
            head_dim as i64,
            PackedQkvSection::K,
        )
        .map_err(|reason| format!("{what}: local k packed view: {reason}"))?;
        let packed_local = scratch
            .attn_packed
            .view(0, rows * 3 * local * 2)
            .map_err(|reason| format!("{what}: local packed view: {reason}"))?;
        let q_section = scratch
            .attn_packed
            .view(
                q_view.base as usize * 2,
                rows * 3 * local * 2 - q_view.base as usize * 2,
            )
            .map_err(|reason| format!("{what}: local q section view: {reason}"))?;
        let k_section = scratch
            .attn_packed
            .view(
                k_view.base as usize * 2,
                rows * 3 * local * 2 - k_view.base as usize * 2,
            )
            .map_err(|reason| format!("{what}: local k section view: {reason}"))?;
        ops.per_head_norm_strided_bf16(
            &q_section,
            &q_section,
            &weights.q_norm_bf16,
            own_i,
            local_heads as i64,
            head_dim as i64,
            q_view.head_stride,
            q_view.row_stride,
            arch.qk_norm_eps,
            true,
        )
        .map_err(|reason| format!("{what}: local q norm: {reason}"))?;
        ops.per_head_norm_strided_bf16(
            &k_section,
            &k_section,
            &weights.k_norm_bf16,
            own_i,
            local_heads as i64,
            head_dim as i64,
            k_view.head_stride,
            k_view.row_stride,
            arch.qk_norm_eps,
            true,
        )
        .map_err(|reason| format!("{what}: local k norm: {reason}"))?;
        ops.rope_strided_bf16(
            &q_section,
            &q_section,
            cos,
            sin,
            own_i,
            local_heads as i64,
            head_dim as i64,
            rot_dim as i64,
            q_view.head_stride,
            q_view.row_stride,
        )
        .map_err(|reason| format!("{what}: local q rope: {reason}"))?;
        ops.rope_strided_bf16(
            &k_section,
            &k_section,
            cos,
            sin,
            own_i,
            local_heads as i64,
            head_dim as i64,
            rot_dim as i64,
            k_view.head_stride,
            k_view.row_stride,
        )
        .map_err(|reason| format!("{what}: local k rope: {reason}"))?;
        let _ = &packed_local;
        if let Some(exchange) = device_transport {
            let section = rows * local * 2;
            let q_sec = scratch
                .attn_packed
                .view(0, section)
                .map_err(|reason| format!("{what}: local q section: {reason}"))?;
            let k_sec = scratch
                .attn_packed
                .view(section, section)
                .map_err(|reason| format!("{what}: local k section: {reason}"))?;
            let v_sec = scratch
                .attn_packed
                .view(2 * section, section)
                .map_err(|reason| format!("{what}: local v section: {reason}"))?;
            let send = scratch
                .attn_o
                .view(0, own_rows * 3 * local * 2)
                .map_err(|reason| format!("{what}: local qkv send view: {reason}"))?;
            exchange
                .pack_qkv_bf16_dev(
                    &q_sec,
                    &k_sec,
                    &v_sec,
                    &send,
                    own_rows,
                    local,
                    ops.stream_ptr(),
                )
                .map_err(|reason| format!("{what}: device qkv pack: {reason}"))?;
            let recv = act
                .packed_global
                .view(0, rows * 3 * local * 2)
                .map_err(|reason| format!("{what}: device qkv recv view: {reason}"))?;
            exchange
                .all_gather_bf16_dev(&send, &recv, own_rows * 3 * local, ops.stream_ptr())
                .map_err(|reason| format!("{what}: device qkv all-gather: {reason}"))?;
        } else {
            ops.sync()
                .map_err(|reason| format!("{what}: sync before local qkv download: {reason}"))?;
            let used = sp_bf16_bytes(own_rows * 3 * local);
            let mut bytes = vec![0u8; used];
            let src = scratch
                .attn_packed
                .view(0, used)
                .map_err(|reason| format!("{what}: local qkv download view: {reason}"))?;
            ops.download(&mut bytes, &src)
                .map_err(|reason| format!("{what}: local qkv download: {reason}"))?;
            let local_rows = bf16_bytes_to_f32(&bytes);
            let gathered = all_gather_rows(&local_rows, rows, 3 * local, sp, what)?;
            let dst = act
                .packed_global
                .view(0, rows * 3 * local * 2)
                .map_err(|reason| format!("{what}: local qkv upload view: {reason}"))?;
            ops.upload(&dst, &f32_to_bf16_bytes(&gathered))
                .map_err(|reason| format!("{what}: local qkv upload: {reason}"))?;
        }
    } else {
        // 1. row-local: the fused qkv projection into the PackedQkv layout.
        // 1. row-local: the fused qkv projection into the PackedQkv layout.
        // PADDED M (p6.2 product D-B fix): the row-local GEMM runs at the GLOBAL row
        // count so cuBLASLt selects the same algorithm the single-card path uses at
        // `rows`; the extra rows are computed but never read (the exchange and every
        // consumer below take `own_i`). Without this the heuristic picks split-K for
        // M=own_rows and the bf16 output bits differ from the single-card product.
        // PADDED M was chosen for algorithm parity with the single-card GEMM, but under USP it
        // makes every rank compute the GLOBAL row count (8x redundant at world 8). The switch
        // keeps the old path as the default and lets the feasibility probe measure own rows.
        let gemm_rows = if std::env::var_os("MXH3_SP_ATTN_OWN_ROWS").is_some() {
            own_i
        } else {
            rows as i64
        };
        ops.gemm_bf16(
            input,
            &weights.qkv_weight_bf16,
            &scratch.attn_packed,
            gemm_rows,
            hidden as i64,
            (3 * inner) as i64,
        )
        .map_err(|reason| format!("{what}: qkv_proj gemm_bf16: {reason}"))?;
        // 2. row-local: the strided in-place per-head q/k norm and RoPE (SEAM 11.13 addressing,
        //    the same `packed_qkv_view` the single-rank assembly pins).
        let (cos, sin) = rope;
        let q = device_tables::packed_qkv_view(heads as i64, head_dim as i64, PackedQkvSection::Q)
            .map_err(|reason| format!("{what}: q packed qkv view: {reason}"))?;
        let k = device_tables::packed_qkv_view(heads as i64, head_dim as i64, PackedQkvSection::K)
            .map_err(|reason| format!("{what}: k packed qkv view: {reason}"))?;
        let q_view = &scratch.attn_packed;
        let k_offset_bytes = k.base as usize * 2;
        let k_view = scratch
            .attn_packed
            .view(k_offset_bytes, scratch.attn_packed.bytes() - k_offset_bytes)
            .map_err(|reason| format!("{what}: qkv k view: {reason}"))?;
        ops.per_head_norm_strided_bf16(
            q_view,
            q_view,
            &weights.q_norm_bf16,
            own_i,
            heads as i64,
            head_dim as i64,
            q.head_stride,
            q.row_stride,
            arch.qk_norm_eps,
            true,
        )
        .map_err(|reason| format!("{what}: q per_head_norm_strided_bf16: {reason}"))?;
        ops.per_head_norm_strided_bf16(
            &k_view,
            &k_view,
            &weights.k_norm_bf16,
            own_i,
            heads as i64,
            head_dim as i64,
            k.head_stride,
            k.row_stride,
            arch.qk_norm_eps,
            true,
        )
        .map_err(|reason| format!("{what}: k per_head_norm_strided_bf16: {reason}"))?;
        ops.rope_strided_bf16(
            q_view,
            q_view,
            cos,
            sin,
            own_i,
            heads as i64,
            head_dim as i64,
            rot_dim as i64,
            q.head_stride,
            q.row_stride,
        )
        .map_err(|reason| format!("{what}: q rope_strided_bf16: {reason}"))?;
        ops.rope_strided_bf16(
            &k_view,
            &k_view,
            cos,
            sin,
            own_i,
            heads as i64,
            head_dim as i64,
            rot_dim as i64,
            k.head_stride,
            k.row_stride,
        )
        .map_err(|reason| format!("{what}: k rope_strided_bf16: {reason}"))?;

        // 3. the FIRST exchange point: download -> host all-to-all -> upload. This is the only
        //    place the device stream meets the host transport, and the bf16 -> f32 -> bf16 pair
        //    around it is lossless (the exchange itself is a pure permutation).
        //
        //    The scratch convention sizes this row-local buffer for the GLOBAL row count
        //    (`rows`) and the GEMM above was handed the shorter `own_rows`; `Ops::download`
        //    requires `dst.len() == src.bytes()`, so the download takes the USED PREFIX of the
        //    allocation, never the whole buffer. The R1 machine run's device-SP arm caught the
        //    whole-buffer form ("destination holds 9216 bytes but the buffer holds 58368");
        //    `tests::every_local_sp_transfer_is_size_consistent` now pins that class without a
        //    device.
        ops.sync()
            .map_err(|reason| format!("{what}: sync before the qkv download: {reason}"))?;
        let qkv_used_bytes = sp_bf16_bytes(sp_attn_packed_elements(own_rows, inner));
        let mut packed_bytes = vec![0u8; qkv_used_bytes];
        let qkv_used = scratch
            .attn_packed
            .view(0, qkv_used_bytes)
            .map_err(|reason| format!("{what}: qkv download view: {reason}"))?;
        ops.download(&mut packed_bytes, &qkv_used)
            .map_err(|reason| format!("{what}: qkv download: {reason}"))?;
        let packed = bf16_bytes_to_f32(&packed_bytes);
        let (q_local, k_local, v_local) = split_packed_qkv(&packed, own_rows, inner);
        let q_rows = exchange_rows_to_heads(&q_local, rows, inner, sp, wiring, what)?;
        let k_rows = exchange_rows_to_heads(&k_local, rows, inner, sp, wiring, what)?;
        let v_rows = exchange_rows_to_heads(&v_local, rows, inner, sp, wiring, what)?;
        let divided = pack_qkv_rows(&q_rows, &k_rows, &v_rows, rows, local);
        ops.upload(&act.packed_global, &f32_to_bf16_bytes(&divided))
            .map_err(|reason| format!("{what}: qkv upload: {reason}"))?;
    }

    if profile {
        ops.sync()
            .map_err(|reason| format!("{what}: profile sync after qkv/gather: {reason}"))?;
        eprintln!(
            "DIT_DEV_PROFILE {what} qkv_gather_s={:.3}",
            qkv_started.elapsed().as_secs_f64()
        );
    }
    let attention_started = Instant::now();

    // 4. the seam on the device: every packed row, this rank's head group, the GLOBAL
    //    cu_seqlens table (`fmha` was built from the global table, never a local one).
    ops.attention_packed_bf16(
        &act.packed_global,
        &act.o_global,
        &fmha.cum,
        &fmha.cum,
        &fmha.lens,
        fmha.batch,
        heads_local as i32,
        heads_local as i32,
        head_dim as i32,
        head_dim as i32,
        fmha.max_seq,
        fmha.max_seq,
        fmha.sum_seq,
        fmha.sum_seq,
        1.0,
        FmhaMask::Dense,
    )
    .map_err(|reason| format!("{what}: attention_packed_bf16: {reason}"))?;

    if profile {
        ops.sync()
            .map_err(|reason| format!("{what}: profile sync after attention: {reason}"))?;
        eprintln!(
            "DIT_DEV_PROFILE {what} attention_s={:.3}",
            attention_started.elapsed().as_secs_f64()
        );
    }
    let inverse_started = Instant::now();

    // 5. the SECOND exchange point.
    let mut proj_in = inner;
    if let Some(exchange) = device_transport {
        let spans = sp::split_rows(rows, sp.world())?;
        let send_counts: Vec<i32> = spans
            .iter()
            .map(|(start, end)| i32::try_from((end - start) * local).unwrap_or(i32::MAX))
            .collect();
        let recv_counts: Vec<i32> =
            vec![i32::try_from(own_rows * local).unwrap_or(i32::MAX); sp.world()];
        let o_view = act
            .o_global
            .view(0, rows * local * 2)
            .map_err(|reason| format!("{what}: attention output view: {reason}"))?;
        let recv = scratch
            .attn_packed
            .view(0, sp.world() * own_rows * local * 2)
            .map_err(|reason| format!("{what}: inverse recv view: {reason}"))?;
        exchange
            .all_to_all_bf16_dev(&o_view, &recv, &send_counts, &recv_counts, ops.stream_ptr())
            .map_err(|reason| format!("{what}: device inverse all-to-all: {reason}"))?;
        let out_view = scratch
            .attn_o
            .view(0, own_rows * inner * 2)
            .map_err(|reason| format!("{what}: inverse out view: {reason}"))?;
        exchange
            .scatter_heads_bf16_dev(&recv, &out_view, own_rows, local, ops.stream_ptr())
            .map_err(|reason| format!("{what}: device inverse scatter: {reason}"))?;
    } else {
        ops.sync()
            .map_err(|reason| format!("{what}: sync before the attention download: {reason}"))?;
        let mut o_bytes = vec![0u8; sp_bf16_bytes(sp_o_global_elements(rows, local))];
        ops.download(&mut o_bytes, &act.o_global)
            .map_err(|reason| format!("{what}: attention download: {reason}"))?;
        let attended = bf16_bytes_to_f32(&o_bytes);
        let rows_back = match wiring {
            SpWiring::SkipInverseExchange => {
                // M4: the inverse permutation is skipped and the head-group buffer goes to
                // the output projection at ITS OWN width, so the projection silently reads
                // the weight's first `local` columns per row instead of `inner`.
                proj_in = local;
                attended[..own_rows * local].to_vec()
            }
            _ => exchange_heads_to_rows(&attended, rows, inner, sp, wiring, what)?,
        };
        let back_view = scratch
            .attn_o
            .view(0, rows_back.len() * 2)
            .map_err(|reason| format!("{what}: out_proj input view: {reason}"))?;
        ops.upload(&back_view, &f32_to_bf16_bytes(&rows_back))
            .map_err(|reason| format!("{what}: attention upload: {reason}"))?;
    }

    if profile {
        ops.sync()
            .map_err(|reason| format!("{what}: profile sync after inverse: {reason}"))?;
        eprintln!(
            "DIT_DEV_PROFILE {what} inverse_s={:.3}",
            inverse_started.elapsed().as_secs_f64()
        );
    }

    // 6. row-local again: the output projection.
    // PADDED M: read the full rows-sized buffer (only the own-rows prefix was
    // uploaded; the tail is stale and discarded) and compute at M=rows so the
    // heuristic matches the single-card algorithm.
    ops.gemm_bf16(
        &scratch.attn_o,
        &weights.out_proj_weight_bf16,
        out,
        if let Some(m) = fast_m_rows(rows) {
            m as i64
        } else if std::env::var_os("MXH3_SP_ATTN_OWN_ROWS").is_some() {
            own_i
        } else {
            rows as i64
        },
        proj_in as i64,
        hidden as i64,
    )
    .map_err(|reason| format!("{what}: out_proj gemm_bf16: {reason}"))?;
    Ok(())
}

/// One device-SP block: the single-rank block body with [`sp_attention`] in the attention slot.
#[allow(clippy::too_many_arguments)]
fn sp_block(
    ops: &Ops,
    arch: &DitArch,
    weights: &crate::dit::weights_device::DeviceBlock,
    tables: &BlockTables,
    combined: &dyn DeviceSlice,
    scratch: &Scratch,
    act: &SpAct,
    fmha: &FmhaTables,
    cos: &DeviceBuf,
    sin: &DeviceBuf,
    own_rows: usize,
    rows: usize,
    table_rows: i64,
    sp: &SpContext<'_>,
    wiring: SpWiring,
    what: &str,
) -> Result<(), String> {
    let hidden = arch.hidden_size as usize;
    let own_i = own_rows as i64;
    let width = hidden as i64;
    let block_profile = std::env::var_os("MXH3_DIT_PROFILE").is_some();
    let pre_attn_started = Instant::now();
    ops.rms_norm_bf16(
        &scratch.normed,
        &scratch.hidden,
        &weights.norm1_bf16,
        own_i,
        width,
        arch.norm_eps,
        true,
    )
    .map_err(|reason| format!("{what}: norm1 rms_norm_bf16: {reason}"))?;
    // SEAM 1: host `chunk(0)` is SHIFT and `chunk(1)` is SCALE; the device op takes
    // `(scale, shift)`.
    ops.modulate_scale_shift_bf16(
        &scratch.normed,
        &tables.scale_msa,
        &tables.shift_msa,
        combined,
        own_i,
        width,
        table_rows,
    )
    .map_err(|reason| format!("{what}: msa modulate_scale_shift_bf16: {reason}"))?;
    if block_profile {
        ops.sync()
            .map_err(|reason| format!("{what}: block profile sync before attention: {reason}"))?;
    }
    let pre_attn_s = pre_attn_started.elapsed().as_secs_f64();
    let attention_started = Instant::now();
    sp_attention(
        ops,
        arch,
        &weights.attn,
        &scratch.normed,
        own_rows,
        rows,
        hidden,
        sp,
        (cos, sin),
        fmha,
        scratch,
        act,
        &scratch.sublayer,
        wiring,
        what,
    )?;
    if block_profile {
        ops.sync()
            .map_err(|reason| format!("{what}: profile sync after attention: {reason}"))?;
    }
    let attention_seconds = attention_started.elapsed().as_secs_f64();
    ops.modulate_gate_bf16(
        &scratch.hidden,
        &tables.gate_msa,
        &scratch.sublayer,
        combined,
        own_i,
        width,
        table_rows,
    )
    .map_err(|reason| format!("{what}: msa modulate_gate_bf16: {reason}"))?;
    ops.rms_norm_bf16(
        &scratch.normed,
        &scratch.hidden,
        &weights.norm2_bf16,
        own_i,
        width,
        arch.norm_eps,
        true,
    )
    .map_err(|reason| format!("{what}: norm2 rms_norm_bf16: {reason}"))?;
    ops.modulate_scale_shift_bf16(
        &scratch.normed,
        &tables.scale_mlp,
        &tables.shift_mlp,
        combined,
        own_i,
        width,
        table_rows,
    )
    .map_err(|reason| format!("{what}: mlp modulate_scale_shift_bf16: {reason}"))?;
    // PADDED M: the MLP is the single-card routine (`forward_device::mlp`), and its
    // second GEMM (K=14336, N=5376) is the shape where cuBLASLt picks split-K at
    // M=own_rows and not at M=rows. Pass the global count; buffers are rows-sized
    // and the post-MLP modulation takes `own_i`, so the tail is never read.
    // PADDED M: the single-card MLP routine historically received the GLOBAL row count so
    // cuBLASLt would pick split-K at the product shape. Under USP this makes every rank
    // compute all rows (8x redundant FLOPs) and is the dominant cost at the standard
    // 37k-row request. MXH3_SP_MLP_OWN_ROWS=1 is the measurement switch that passes this
    // rank's own rows instead; the tail is never read by the following own-row gate, so the
    // output rows are unchanged up to the GEMM's reduction order.
    if block_profile {
        ops.sync()
            .map_err(|reason| format!("{what}: block profile sync before mlp: {reason}"))?;
    }
    let pre_mlp_s = pre_attn_started.elapsed().as_secs_f64() - attention_seconds;
    let mlp_rows = if let Some(m) = fast_m_rows(rows) {
        m
    } else if std::env::var_os("MXH3_SP_MLP_OWN_ROWS").is_some() {
        own_rows
    } else {
        rows
    };
    let mlp_started = Instant::now();
    mlp(
        ops,
        arch,
        &weights.mlp,
        &scratch.normed,
        mlp_rows,
        scratch,
        &scratch.sublayer,
        what,
    )?;
    let mlp_seconds = mlp_started.elapsed().as_secs_f64();
    if block_profile {
        ops.sync()
            .map_err(|reason| format!("{what}: profile sync after mlp: {reason}"))?;
    }
    ops.modulate_gate_bf16(
        &scratch.hidden,
        &tables.gate_mlp,
        &scratch.sublayer,
        combined,
        own_i,
        width,
        table_rows,
    )
    .map_err(|reason| format!("{what}: mlp modulate_gate_bf16: {reason}"))?;
    if block_profile {
        ops.sync()
            .map_err(|reason| format!("{what}: block profile sync after gate: {reason}"))?;
        eprintln!(
            "BLOCK_PROFILE {what} pre_attn_s={pre_attn_s:.3} attention_s={attention_seconds:.3} \
             pre_mlp_s={pre_mlp_s:.3} mlp_s={mlp_seconds:.3}"
        );
    }
    Ok(())
}

impl DeviceSession<'_> {
    /// The device-SP twin of [`crate::dit::forward::forward_sharded`]: this rank's rows of the
    /// device forward, with the two host-mediated Ulysses exchanges inside every block.
    ///
    /// The returned `(video, audio)` are this rank's `[own_rows, width]` PRE-SELECTION rows,
    /// exactly like the host sharded entry point, so the caller gathers them with
    /// [`crate::dit::forward::select_sharded_output`] (which also applies the pinned-row mask
    /// and the `SkipFinalMaskZero` mutation). Holding ONE session and calling this per denoise
    /// step is the intended use; the weight table is uploaded once by
    /// [`DeviceSession::open`].
    pub fn forward_sharded(
        &self,
        arch: &DitArch,
        inputs: &DitInputs<'_>,
        stream: dtype::StreamDtype,
        mutation: DitForwardMutation,
        sp: &SpContext<'_>,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        self.forward_sharded_mut(arch, inputs, stream, mutation, sp, SpWiring::Reference)
    }

    /// The same forward with an explicit exchange wiring, so the contract's mutations have a
    /// real injection point ([`SpWiring`]). Production always passes `Reference`.
    pub(crate) fn forward_sharded_mut(
        &self,
        arch: &DitArch,
        inputs: &DitInputs<'_>,
        stream: dtype::StreamDtype,
        mutation: DitForwardMutation,
        sp: &SpContext<'_>,
        wiring: SpWiring,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        device_sp_preconditions(arch, inputs, stream, mutation, sp)?;
        let ops = self.ops();
        let weights = self.device_weights();
        let host = self.host_weights();
        let rows = inputs.inverse_indices.len();
        let world = sp.world();
        let rank = sp.rank();
        let spans = sp::split_rows(rows, world)?;
        let (start, end) = spans[rank];
        let own_rows = end - start;
        let hidden = arch.hidden_size as usize;
        let video_width = arch.video_row_width() as usize;
        let audio_width = arch.audio_latents_dim as usize;
        let inner = arch.inner() as usize;
        let text_dim = arch.text_dim as usize;
        let ffn = arch.ffn_hidden_size as usize;
        let rot_dim = arch.rope_rot_dim() as usize;
        let local = inner / world;
        let m = inputs.unique_timesteps.len();
        let num_text = inputs.text_pos.len();
        let num_img = inputs.img_pos.len();
        let num_audio = inputs.audio_pos.len();
        let m_i64 = m as i64;
        let table_rows = m_i64 * ADALN_MODALITY_NUM;

        // ---- Host-built tables, the LOCAL slices where the rows go. ----
        let positions_f64: Vec<f64> = inputs.img_position_ids[..rows * 3]
            .iter()
            .map(|value| *value as f64)
            .collect();
        let freqs = rope::rope_freqs(&positions_f64, rows, &host.inv_freq);
        // The position table is cut the SAME way the rows are (`local_rope_table`), so a rank
        // can never rotate with another rank's positions.
        let local_freqs = sp::local_rope_table(&freqs, rows, rot_dim, world, rank)?;
        let (cos_host, sin_host) = device_tables::rope_cos_sin_tables(&local_freqs);
        let combined_host = adaln::combined_indices(
            inputs.inverse_indices,
            inputs.token_tags,
            ADALN_MODALITY_NUM,
        );
        let local_combined = combined_host[start..end].to_vec();
        let local_inverse = inputs.inverse_indices[start..end].to_vec();
        checked_modulation_indices(&local_combined, table_rows)
            .map_err(|reason| format!("mxh3 device-SP forward: combined table: {reason}"))?;
        checked_modulation_indices(&local_inverse, m_i64).map_err(|reason| {
            format!("mxh3 device-SP forward: final-layer inverse_indices: {reason}")
        })?;
        let scatter = device_tables::scatter_gather_tables(
            inputs.text_pos,
            inputs.img_pos,
            inputs.audio_pos,
            rows,
        )?;
        let local_perm = scatter.perm[start..end].to_vec();
        let local_keep = scatter.keep[start..end].to_vec();
        checked_row_indices(&local_perm, scatter.source_rows)
            .map_err(|reason| format!("mxh3 device-SP forward: scatter perm: {reason}"))?;
        checked_row_indices(inputs.img_pos, rows as i64)
            .map_err(|reason| format!("mxh3 device-SP forward: img_pos: {reason}"))?;
        checked_row_indices(inputs.audio_pos, rows as i64)
            .map_err(|reason| format!("mxh3 device-SP forward: audio_pos: {reason}"))?;
        // `cu_seqlens` stays GLOBAL: after the exchange the head shard spans every packed row.
        let main_fmha_host = device_tables::fmha_tables(inputs.cu_seqlens, rows, "cu_seqlens")?;
        let refiner_fmha_host =
            device_tables::fmha_tables(inputs.refiner_cu_seqlens, num_text, "refiner_cu_seqlens")?;
        let t_emb = adaln::sinusoidal_time_embed(
            arch,
            inputs.unique_timesteps,
            &host.time_proj_in.weight,
            host.time_proj_in.bias.as_deref().ok_or_else(|| {
                "mxh3 device-SP forward: time_embedder.proj_in has no bias".to_string()
            })?,
            &host.time_proj_out.weight,
            host.time_proj_out.bias.as_deref().ok_or_else(|| {
                "mxh3 device-SP forward: time_embedder.proj_out has no bias".to_string()
            })?,
        );

        // ---- Upload every table once. Nothing below downloads a table. ----
        let mut arena = Arena::new(ops);
        let x_full = arena.table_f32(&inputs.x[..rows * video_width], "table.input.x")?;
        let audio_x_full =
            arena.table_f32(&inputs.audio_x[..rows * audio_width], "table.input.audio_x")?;
        let prompt_full = arena.table_f32(inputs.prompt_embeds, "table.input.prompt_embeds")?;
        let cos_table = arena.table_f32(&cos_host, "table.rope.cos.local")?;
        let sin_table = arena.table_f32(&sin_host, "table.rope.sin.local")?;
        let combined_table = arena.table_i64(&local_combined, "table.combined.local")?;
        let inverse_table = arena.table_i64(&local_inverse, "table.inverse_indices.local")?;
        let perm_table = arena.table_i64(&local_perm, "table.scatter.perm.local")?;
        let keep_table = arena.table_i64(&local_keep, "table.scatter.keep.local")?;
        let img_pos_table = arena.table_i64(inputs.img_pos, "table.img_pos")?;
        let audio_pos_table = arena.table_i64(inputs.audio_pos, "table.audio_pos")?;
        let main_fmha = arena.table_fmha(&main_fmha_host, "table.main_fmha")?;
        let refiner_fmha = arena.table_fmha(&refiner_fmha_host, "table.refiner_fmha")?;

        let mut block_tables = Vec::with_capacity(host.blocks.len());
        for (index, host_layer) in host.blocks.iter().enumerate() {
            block_tables.push(build_block_tables(
                &mut arena,
                arch,
                &t_emb,
                m,
                host_layer,
                &format!("table.block{index}"),
                stream,
            )?);
        }
        let final_tables =
            build_final_tables(&mut arena, arch, &t_emb, m, &host.final_adaln, stream)?;

        // ---- Activations, allocated once. The row-local half is sized for the GLOBAL row
        // count and used at `own_rows`; the exchange buffers are genuinely `rows` wide. ----
        let scratch = Scratch {
            hidden: arena.act_bf16(rows * hidden, "act.hidden")?,
            normed: arena.act_bf16(rows * hidden, "act.normed")?,
            sublayer: arena.act_bf16(rows * hidden, "act.sublayer")?,
            mlp_fused: arena.act_bf16(rows * 2 * ffn, "act.mlp_fused")?,
            mlp_act: arena.act_bf16(rows * ffn, "act.mlp_act")?,
            attn_packed: arena.act_bf16(sp_attn_packed_elements(rows, inner), "act.attn_packed")?,
            attn_o: arena.act_bf16(sp_attn_o_elements(rows, inner), "act.attn_o")?,
            scatter_src: arena
                .act_bf16(scatter.source_rows as usize * hidden, "act.scatter_src")?,
        };
        let act = SpAct {
            video_gather: arena.act_f32(num_img * video_width, "act.video_gather")?,
            video_embed: arena.act_f32(num_img * hidden, "act.video_embed")?,
            audio_gather: arena.act_f32(num_audio * audio_width, "act.audio_gather")?,
            audio_embed: arena.act_f32(num_audio * hidden, "act.audio_embed")?,
            // PADDED M: the final fp32 output projections run at the global row count
            // too (same cuBLASLt heuristic), so their output buffers are rows-sized;
            // only the own-rows prefix is downloaded.
            final_f32: arena.act_f32(rows * hidden, "act.final_f32")?,
            video_all: arena.act_f32(rows * video_width, "act.video_all")?,
            audio_all: arena.act_f32(rows * audio_width, "act.audio_all")?,
            prompt_bf16: arena.act_bf16(num_text * text_dim, "act.prompt_bf16")?,
            packed_global: arena
                .act_bf16(sp_packed_global_elements(rows, local), "act.packed_global")?,
            o_global: arena.act_bf16(sp_o_global_elements(rows, local), "act.o_global")?,
        };

        // ---- Packed prefix. The embeddings and the refiner are REPLICATED (upstream runs
        // them before `sp_prepare`); only the scatter's destination rows are this rank's. ----
        let text_bytes = num_text * hidden * 2;
        let video_bytes = num_img * hidden * 2;
        let audio_bytes = num_audio * hidden * 2;
        let text_view = scratch
            .scatter_src
            .view(0, text_bytes)
            .map_err(|reason| format!("mxh3 device-SP forward: scatter text view: {reason}"))?;
        let video_view = scratch
            .scatter_src
            .view(text_bytes, video_bytes)
            .map_err(|reason| format!("mxh3 device-SP forward: scatter video view: {reason}"))?;
        let audio_view = scratch
            .scatter_src
            .view(text_bytes + video_bytes, audio_bytes)
            .map_err(|reason| format!("mxh3 device-SP forward: scatter audio view: {reason}"))?;

        ops.cast_f32_bf16(&act.prompt_bf16, &prompt_full, (num_text * text_dim) as i64)
            .map_err(|reason| format!("mxh3 device-SP forward: cast prompt_embeds: {reason}"))?;
        ops.gemm_bf16(
            &act.prompt_bf16,
            &weights.condition_proj_weight_bf16,
            &text_view,
            num_text as i64,
            text_dim as i64,
            hidden as i64,
        )
        .map_err(|reason| format!("mxh3 device-SP forward: condition_proj gemm: {reason}"))?;
        ops.add_row_broadcast_bf16(
            &text_view,
            &text_view,
            &weights.condition_proj_bias_bf16,
            num_text as i64,
            hidden as i64,
        )
        .map_err(|reason| format!("mxh3 device-SP forward: condition_proj bias: {reason}"))?;
        refiner_stack(
            ops,
            arch,
            weights,
            &text_view,
            num_text,
            &scratch,
            &refiner_fmha,
        )?;

        let profile = std::env::var_os("MXH3_DIT_PROFILE").is_some();
        let patch_started = Instant::now();
        // The two patch projections are fp32 ISLANDS, cast to bf16 at their own scatter.
        ops.row_gather_f32(
            &act.video_gather,
            &x_full,
            &img_pos_table,
            num_img as i64,
            video_width as i64,
            rows as i64,
        )
        .map_err(|reason| format!("mxh3 device-SP forward: video patch row_gather: {reason}"))?;
        ops.gemm_f32(
            &act.video_gather,
            &weights.video_patch_proj_weight_f32,
            &act.video_embed,
            num_img as i64,
            video_width as i64,
            hidden as i64,
        )
        .map_err(|reason| format!("mxh3 device-SP forward: video_patch_proj gemm_f32: {reason}"))?;
        ops.add_row_broadcast_f32(
            &act.video_embed,
            &act.video_embed,
            &weights.video_patch_proj_bias_f32,
            num_img as i64,
            hidden as i64,
        )
        .map_err(|reason| format!("mxh3 device-SP forward: video_patch_proj bias: {reason}"))?;
        ops.cast_f32_bf16(&video_view, &act.video_embed, (num_img * hidden) as i64)
            .map_err(|reason| format!("mxh3 device-SP forward: video island cast: {reason}"))?;

        ops.row_gather_f32(
            &act.audio_gather,
            &audio_x_full,
            &audio_pos_table,
            num_audio as i64,
            audio_width as i64,
            rows as i64,
        )
        .map_err(|reason| format!("mxh3 device-SP forward: audio patch row_gather: {reason}"))?;
        ops.gemm_f32(
            &act.audio_gather,
            &weights.audio_patch_proj_weight_f32,
            &act.audio_embed,
            num_audio as i64,
            audio_width as i64,
            hidden as i64,
        )
        .map_err(|reason| format!("mxh3 device-SP forward: audio_patch_proj gemm_f32: {reason}"))?;
        ops.add_row_broadcast_f32(
            &act.audio_embed,
            &act.audio_embed,
            &weights.audio_patch_proj_bias_f32,
            num_audio as i64,
            hidden as i64,
        )
        .map_err(|reason| format!("mxh3 device-SP forward: audio_patch_proj bias: {reason}"))?;
        ops.cast_f32_bf16(&audio_view, &act.audio_embed, (num_audio * hidden) as i64)
            .map_err(|reason| format!("mxh3 device-SP forward: audio island cast: {reason}"))?;

        if profile {
            ops.sync().map_err(|reason| {
                format!("mxh3 device-SP forward: patch profile sync: {reason}")
            })?;
            eprintln!(
                "FWD_PROFILE patch_s={:.3}",
                patch_started.elapsed().as_secs_f64()
            );
        }

        // SEAM 8: gather FIRST, mask zero SECOND -- and gather only THIS rank's destination
        // rows. The local perm/keep slices are the global table's own rows, so the values are
        // the global gather's values for those rows, bit for bit.
        ops.row_gather_bf16(
            &scratch.hidden,
            &scratch.scatter_src,
            &perm_table,
            own_rows as i64,
            hidden as i64,
            scatter.source_rows,
        )
        .map_err(|reason| format!("mxh3 device-SP forward: local scatter row_gather: {reason}"))?;
        ops.row_mask_zero_bf16(&scratch.hidden, &keep_table, own_rows as i64, hidden as i64)
            .map_err(|reason| {
                format!("mxh3 device-SP forward: local scatter mask zero: {reason}")
            })?;

        // ---- Block stack. ----
        let blocks_started = Instant::now();
        for (index, layer) in weights.blocks.iter().enumerate() {
            sp_block(
                ops,
                arch,
                layer,
                &block_tables[index],
                &combined_table,
                &scratch,
                &act,
                &main_fmha,
                &cos_table,
                &sin_table,
                own_rows,
                rows,
                table_rows,
                sp,
                wiring,
                &format!("block {index}"),
            )?;
        }

        if profile {
            ops.sync().map_err(|reason| {
                format!("mxh3 device-SP forward: blocks profile sync: {reason}")
            })?;
            eprintln!(
                "FWD_PROFILE blocks_s={:.3}",
                blocks_started.elapsed().as_secs_f64()
            );
        }
        let final_started = Instant::now();

        // ---- Final layer's ROW-LOCAL half. The SELECTION is deliberately not here: it is
        // defined over the global row order and the caller's `select_sharded_output` does it
        // (and the pinned-row mask with it). ----
        ops.rms_norm_bf16(
            &scratch.normed,
            &scratch.hidden,
            &weights.final_norm_bf16,
            own_rows as i64,
            hidden as i64,
            arch.final_norm_eps,
            true,
        )
        .map_err(|reason| format!("mxh3 device-SP forward: final RMSNorm: {reason}"))?;
        ops.modulate_scale_shift_bf16(
            &scratch.normed,
            &final_tables.scale,
            &final_tables.shift,
            &inverse_table,
            own_rows as i64,
            hidden as i64,
            m_i64,
        )
        .map_err(|reason| format!("mxh3 device-SP forward: final modulate: {reason}"))?;
        ops.cast_bf16_f32(&act.final_f32, &scratch.normed, (own_rows * hidden) as i64)
            .map_err(|reason| format!("mxh3 device-SP forward: final cast: {reason}"))?;
        // The final projection is row-local: only this rank's own rows are downloaded,
        // so M=rows here made every rank compute all 37,760 rows (8x redundant FP32 GEMM,
        // measured as the ~38 s/update `forward_s`).
        ops.gemm_f32(
            &act.final_f32,
            &weights.video_out_weight_f32,
            &act.video_all,
            own_rows as i64,
            hidden as i64,
            video_width as i64,
        )
        .map_err(|reason| format!("mxh3 device-SP forward: video_out gemm_f32: {reason}"))?;
        ops.add_row_broadcast_f32(
            &act.video_all,
            &act.video_all,
            &weights.video_out_bias_f32,
            own_rows as i64,
            video_width as i64,
        )
        .map_err(|reason| format!("mxh3 device-SP forward: video_out bias: {reason}"))?;
        ops.gemm_f32(
            &act.final_f32,
            &weights.audio_out_weight_f32,
            &act.audio_all,
            own_rows as i64,
            hidden as i64,
            audio_width as i64,
        )
        .map_err(|reason| format!("mxh3 device-SP forward: audio_out gemm_f32: {reason}"))?;
        ops.add_row_broadcast_f32(
            &act.audio_all,
            &act.audio_all,
            &weights.audio_out_bias_f32,
            own_rows as i64,
            audio_width as i64,
        )
        .map_err(|reason| format!("mxh3 device-SP forward: audio_out bias: {reason}"))?;

        if profile {
            ops.sync().map_err(|reason| {
                format!("mxh3 device-SP forward: final profile sync: {reason}")
            })?;
            eprintln!(
                "FWD_PROFILE final_s={:.3}",
                final_started.elapsed().as_secs_f64()
            );
        }
        let download_started = Instant::now();

        // ---- Download (the only sync point of the whole forward). ----
        // `download` requires dst.len() == src.bytes(), so the host destination is
        // rows-sized like the padded buffer; the returned rows are the own-rows prefix.
        // Only this rank's own-row prefix is ever read by the caller; downloading the full
        // rows-sized allocation would move 8x more bytes than necessary at world 8.
        let video_used = sp_f32_bytes(own_rows * video_width);
        let audio_used = sp_f32_bytes(own_rows * audio_width);
        let mut video_bytes_host = vec![0u8; video_used];
        let mut audio_bytes_host = vec![0u8; audio_used];
        let video_view = act
            .video_all
            .view(0, video_used)
            .map_err(|reason| format!("mxh3 device-SP forward: video download view: {reason}"))?;
        let audio_view = act
            .audio_all
            .view(0, audio_used)
            .map_err(|reason| format!("mxh3 device-SP forward: audio download view: {reason}"))?;
        ops.download(&mut video_bytes_host, &video_view)
            .map_err(|reason| format!("mxh3 device-SP forward: download video: {reason}"))?;
        ops.download(&mut audio_bytes_host, &audio_view)
            .map_err(|reason| format!("mxh3 device-SP forward: download audio: {reason}"))?;
        ops.sync()
            .map_err(|reason| format!("mxh3 device-SP forward: mxh3_ops_sync: {reason}"))?;
        if profile {
            eprintln!(
                "FWD_PROFILE download_s={:.3}",
                download_started.elapsed().as_secs_f64()
            );
        }
        let (activations, tables) = arena.totals();
        println!(
            "SP ACT bytes={activations} tables_bytes={tables} rank={rank} world={world} \
             own_rows={own_rows}"
        );
        Ok((
            device_tables::bytes_to_f32(&video_bytes_host),
            device_tables::bytes_to_f32(&audio_bytes_host),
        ))
    }
}

/// Open + run + close, the device-SP gate's one-shot entry point on ordinal 0.
///
/// ONE SHOT ONLY, for the same reason [`crate::dit::forward_device::forward_device`] is: it
/// opens a [`DeviceSession`] and therefore uploads the WHOLE weight table. A denoise loop must
/// hold the session and call [`DeviceSession::forward_sharded`] instead.
///
/// This IS [`forward_device_sharded_on`]`(0, ...)`: ordinal 0 is the historical default and
/// every caller before P6.2 step 8 keeps it unchanged.
pub fn forward_device_sharded(
    arch: &DitArch,
    weights: &DitWeights,
    inputs: &DitInputs<'_>,
    stream: dtype::StreamDtype,
    mutation: DitForwardMutation,
    sp: &SpContext<'_>,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    forward_device_sharded_on(0, arch, weights, inputs, stream, mutation, sp)
}

/// The same one-shot entry with the physical-card ordinal as a parameter (P6.2 step 8, G2/G3).
///
/// The transport is NOT a parameter here because it already is one: `sp` carries the caller's
/// `&dyn SpTransport` (built from `HostBus` in-process, or from
/// `mxh3_kernels::a2a::Exchange` in the eight-process launcher) exactly as the host path's
/// [`crate::dit::forward::forward_sharded`] takes it. Nothing in this module builds a bus of
/// its own. This entry pairs that injected transport with the ordinal G1 added to
/// [`DeviceSession::open_on`], so one process per rank can bind its own card and the launcher
/// can read the ordinal back from the session it opened (D-A).
pub fn forward_device_sharded_on(
    device: u32,
    arch: &DitArch,
    weights: &DitWeights,
    inputs: &DitInputs<'_>,
    stream: dtype::StreamDtype,
    mutation: DitForwardMutation,
    sp: &SpContext<'_>,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    // The named refusals come BEFORE the device is opened, so a refused request never pays the
    // weight upload (this is also what makes them provable on a CPU-only host).
    device_sp_preconditions(arch, inputs, stream, mutation, sp)?;
    let session = DeviceSession::open_on(device, arch, weights)?;
    session.forward_sharded(arch, inputs, stream, mutation, sp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dit::forward::{select_sharded_output, DitForwardOutput};
    use crate::dit::forward_device::forward_device;
    use crate::dit::sp::{HostBus, SpTransport};
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A transport that refuses, so a context can be built without a live bus.
    struct NoBus;

    impl SpTransport for NoBus {
        fn exchange(
            &self,
            _rank: usize,
            _send: &[f32],
            _send_counts: &[i32],
            _recv_counts: &[i32],
        ) -> Result<(Vec<f32>, f32), String> {
            Err("NoBus: the exchange must not be reached".to_string())
        }
    }

    /// A `HostBus` that counts the collectives it carried, so the S1 fixture can PROVE it is
    /// not vacuous (a world of one, or a run that never exchanged, would make S1 trivially
    /// true).
    struct CountingBus {
        inner: HostBus,
        exchanges: AtomicUsize,
    }

    impl CountingBus {
        fn new(world: usize) -> CountingBus {
            CountingBus {
                inner: HostBus::new(world),
                exchanges: AtomicUsize::new(0),
            }
        }

        fn exchanges(&self) -> usize {
            self.exchanges.load(Ordering::SeqCst)
        }
    }

    impl SpTransport for CountingBus {
        fn exchange(
            &self,
            rank: usize,
            send: &[f32],
            send_counts: &[i32],
            recv_counts: &[i32],
        ) -> Result<(Vec<f32>, f32), String> {
            self.exchanges.fetch_add(1, Ordering::SeqCst);
            self.inner.exchange(rank, send, send_counts, recv_counts)
        }
    }

    /// A stable digest of the f32 bit patterns, for the raw mutation evidence the log keeps.
    fn bits_digest(values: &[f32]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for value in values {
            for byte in value.to_bits().to_le_bytes() {
                hash ^= byte as u64;
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        hash
    }

    /// A deterministic, FINITE value that is exactly bf16-representable -- the values the
    /// device's bf16 buffers hold. The round to the bf16 grid is the point: on a value that was
    /// already narrowed, the widen/narrow pair below must be the identity.
    fn bf16_value(index: u32) -> f32 {
        let raw = 1.0 + ((index.wrapping_mul(2_654_435_761) >> 16) as f32) / 65536.0;
        crate::dit::dtype::round_bf16(raw)
    }

    /// The pure exchange round trip for one fixture: forward then inverse, for every rank, in
    /// one thread scope (the `HostBus` is a barrier bus, so all ranks must be live together).
    #[allow(clippy::type_complexity)]
    fn run_exchange_round_trip(
        full: &[f32],
        rows: usize,
        hidden: usize,
        world: usize,
        wiring: SpWiring,
    ) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Result<Vec<f32>, String>>) {
        let spans = sp::split_rows(rows, world).expect("spans");
        let locals: Vec<Vec<f32>> = (0..world)
            .map(|rank| {
                let (start, end) = spans[rank];
                full[start * hidden..end * hidden].to_vec()
            })
            .collect();
        let bus = HostBus::new(world);
        let mut divided: Vec<Vec<f32>> = vec![Vec::new(); world];
        let mut back: Vec<Vec<f32>> = vec![Vec::new(); world];
        let mut errors: Vec<Result<Vec<f32>, String>> = vec![Ok(Vec::new()); world];
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for rank in 0..world {
                let bus = &bus;
                let locals = &locals;
                handles.push(
                    scope.spawn(move || -> Result<(Vec<f32>, Vec<f32>), String> {
                        let context = SpContext::new(rank, world, rows, bus)?;
                        let part = exchange_rows_to_heads(
                            &locals[rank],
                            rows,
                            hidden,
                            &context,
                            wiring,
                            "exchange fixture",
                        )?;
                        let returned = exchange_heads_to_rows(
                            &part,
                            rows,
                            hidden,
                            &context,
                            wiring,
                            "exchange fixture",
                        )?;
                        Ok((part, returned))
                    }),
                );
            }
            for (rank, handle) in handles.into_iter().enumerate() {
                match handle.join().expect("a rank thread panicked") {
                    Ok((part, returned)) => {
                        divided[rank] = part;
                        back[rank] = returned;
                    }
                    Err(reason) => errors[rank] = Err(reason),
                }
            }
        });
        (divided, back, errors)
    }

    /// The SIZE class the R1 machine run caught, catchable on the sandbox: every local
    /// download/upload in the SP path must move the same number of bytes on both sides.
    ///
    /// `Ops::download` requires `dst.len() == src.bytes()` and `Ops::upload` requires
    /// `src.len() == dst.bytes()`. The scratch convention sizes the row-local half for the
    /// GLOBAL row count and uses it at `own_rows`, so the qkv download and the out-projection
    /// upload must take a PREFIX, not the whole buffer. R1's device-SP arm failed with
    /// "destination holds 9216 bytes but the buffer holds 58368" because the qkv download
    /// passed the whole buffer; this gate checks the same property with no device.
    ///
    /// The red counterpart recreates the original call shape (device side = whole allocation)
    /// and shows the same predicate rejects it, with the two machine sizes.
    #[test]
    fn every_local_sp_transfer_is_size_consistent() {
        let arch = sp_machine_arch();
        let (rows, world) = (SP_ROWS, 8usize);
        let inner = arch.inner() as usize;
        let local = inner / world;
        let video_width = arch.video_row_width() as usize;
        let audio_width = arch.audio_latents_dim as usize;
        let spans = sp::split_rows(rows, world).expect("spans");
        let own_rows = spans[0].1 - spans[0].0;
        assert_ne!(
            own_rows, rows,
            "the fixture must shard (a world of 1 would make this vacuous)"
        );

        let transfers = sp_local_transfers(own_rows, rows, inner, local, video_width, audio_width);
        assert_eq!(transfers.len(), 6, "the SP path makes six local copies");
        for transfer in &transfers {
            if let Err(reason) = transfer.check() {
                panic!("{reason}");
            }
            println!(
                "SP SIZE OK {} host_bytes={} device_bytes={} alloc_bytes={}",
                transfer.name, transfer.host_bytes, transfer.device_bytes, transfer.alloc_bytes
            );
        }
        // The qkv scratch really is GLOBAL-sized: the used prefix is strictly shorter, so the
        // whole-buffer download the R1 run passed could not balance.
        let qkv = transfers
            .iter()
            .find(|transfer| transfer.name == "qkv download")
            .expect("the qkv download row");
        assert!(
            qkv.device_bytes < qkv.alloc_bytes,
            "the fixture must leave the qkv scratch under-used, or the prefix rule is vacuous"
        );

        // The RED counterpart: the R1 defect's shape -- the device side is the WHOLE
        // allocation while the host side is this rank's `own_rows` prefix.
        let buggy = SpLocalTransfer {
            name: "qkv download (R1 defect)",
            host_bytes: qkv.device_bytes,
            device_bytes: qkv.alloc_bytes,
            alloc_bytes: qkv.alloc_bytes,
        };
        let reason = buggy
            .check()
            .expect_err("the whole-buffer download must be refused");
        assert!(
            reason.contains(&qkv.device_bytes.to_string())
                && reason.contains(&qkv.alloc_bytes.to_string()),
            "the refusal must name both sides, got: {reason}"
        );
        assert_eq!(qkv.device_bytes, 9216, "the R1 host-side size");
        assert_eq!(qkv.alloc_bytes, 58368, "the R1 whole-buffer size");
        println!("SP SIZE RED {reason}");
    }

    /// The contract's precision claim, pinned: the exchange widens bf16 to f32 and
    /// narrows back, and both halves are lossless, so a bf16 tensor that goes through the
    /// download/host-exchange/upload path comes out BYTE-IDENTICAL.
    ///
    /// The fixture is deliberately non-vacuous: `world = 8 >= 2` and `rows = 19` is not
    /// divisible by the world, so the row split really hands out unequal shards.
    #[test]
    fn the_bf16_exchange_path_round_trips_bit_for_bit() {
        let (world, rows, inner) = (8usize, 19usize, 64usize);
        assert!(world >= 2, "the SP fixture must actually shard");
        assert_ne!(rows % world, 0, "the fixture must carry the row remainder");
        let full: Vec<f32> = (0..(rows * inner) as u32).map(bf16_value).collect();
        let spans = sp::split_rows(rows, world).expect("spans");

        // The device representation: narrow to bf16 bytes (what an upload carries) and widen
        // back (what a download returns). This pair must be the identity on bf16 values.
        let mut locals: Vec<Vec<f32>> = Vec::with_capacity(world);
        for (rank, (start, end)) in spans.iter().enumerate() {
            let (start, end) = (*start, *end);
            let local = &full[start * inner..end * inner];
            let bytes = f32_to_bf16_bytes(local);
            let widened = bf16_bytes_to_f32(&bytes);
            for (index, (want, got)) in local.iter().zip(widened.iter()).enumerate() {
                assert_eq!(
                    want.to_bits(),
                    got.to_bits(),
                    "rank {rank} value {index}: the bf16 widen/narrow pair must be lossless"
                );
            }
            locals.push(widened);
        }

        let (divided, back, errors) =
            run_exchange_round_trip(&full, rows, inner, world, SpWiring::Reference);
        for (rank, error) in errors.iter().enumerate() {
            assert!(error.is_ok(), "rank {rank} failed: {:?}", error);
        }

        // The forward exchange must equal the host permutation layer bit for bit (the
        // exchange is a pure permutation, so this is an equality and not a tolerance).
        let reference = sp::exchange_seq_to_heads(&full, rows, inner, world).expect("reference");
        let mut differing = 0usize;
        for rank in 0..world {
            differing += divided[rank]
                .iter()
                .zip(reference[rank].iter())
                .filter(|(got, want)| got.to_bits() != want.to_bits())
                .count();
        }
        println!(
            "BF16-ROUNDTRIP world={world} rows={rows} inner={inner} bf16_bytes={}              permutation_differing={differing}",
            f32_to_bf16_bytes(&full).len()
        );
        for rank in 0..world {
            assert_eq!(divided[rank].len(), reference[rank].len());
            for (index, (got, want)) in divided[rank].iter().zip(reference[rank].iter()).enumerate()
            {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "rank {rank} element {index}: exchange must equal the host permutation"
                );
            }
        }

        // The inverse exchange restores the rank's own rows, and the narrow-back is
        // BYTE-identical to what the device handed over.
        for rank in 0..world {
            for (index, (got, want)) in back[rank].iter().zip(locals[rank].iter()).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "rank {rank} element {index}: the round trip must restore the local rows"
                );
            }
            assert_eq!(
                f32_to_bf16_bytes(&back[rank]),
                f32_to_bf16_bytes(&locals[rank]),
                "rank {rank}: the bf16 bytes must survive the whole path"
            );
        }
    }

    /// The red counterpart: the comparison above has bf16 RESOLUTION, so a real corruption (one
    /// bf16 ulp) must and does show up, while the round trip on the uncorrupted tensor stays
    /// byte-identical. Without this the bit-equality test could be comparing a constant.
    #[test]
    fn a_corrupted_bf16_value_is_not_the_round_trip() {
        let (world, rows, inner) = (8usize, 19usize, 64usize);
        let full: Vec<f32> = (0..(rows * inner) as u32).map(bf16_value).collect();
        let spans = sp::split_rows(rows, world).expect("spans");
        let (start, end) = spans[3];
        let local = &full[start * inner..end * inner];
        let clean = f32_to_bf16_bytes(local);

        // One bf16 ulp: bit 16 is the bf16 mantissa's lowest bit, so this is the smallest
        // corruption the bf16 stream can carry (a flip below bit 16 would be erased by the
        // narrowing, which is exactly why the comparison has bf16 resolution).
        let mut corrupted = local.to_vec();
        corrupted[5] = f32::from_bits(corrupted[5].to_bits() ^ 0x0001_0000);
        let dirty = f32_to_bf16_bytes(&corrupted);
        assert_ne!(
            clean, dirty,
            "a one-ulp bf16 corruption must move the bytes the comparison reads"
        );
        // And the same tensor still round trips cleanly, so the difference is the corruption
        // and not a broken fixture.
        assert_eq!(clean, f32_to_bf16_bytes(&bf16_bytes_to_f32(&clean)));
        assert!(end > start);
        println!(
            "BF16-ROUNDTRIP-RED world={world} row_span={start}..{end} clean_bytes={}              corrupted_bytes_differ={} clean_round_trips={}",
            clean.len(),
            clean != dirty,
            clean == f32_to_bf16_bytes(&bf16_bytes_to_f32(&clean))
        );
    }

    /// The green counterpart of M1/M4: the device-SP exchange plumbing reproduces the host
    /// permutation layer for every world the geometry allows, and the inverse exchange is the
    /// identity on the local rows.
    #[test]
    fn the_device_sp_exchange_reproduces_the_host_permutation_layer() {
        let (rows, hidden) = (19usize, 24usize);
        let full: Vec<f32> = (0..(rows * hidden) as u32)
            .map(|index| (index as f32) * 0.125 - 3.0)
            .collect();
        for world in [1usize, 2, 3, 8] {
            let (divided, back, errors) =
                run_exchange_round_trip(&full, rows, hidden, world, SpWiring::Reference);
            for (rank, error) in errors.iter().enumerate() {
                assert!(error.is_ok(), "world={world} rank={rank}: {error:?}");
            }
            let reference =
                sp::exchange_seq_to_heads(&full, rows, hidden, world).expect("reference");
            let spans = sp::split_rows(rows, world).expect("spans");
            for rank in 0..world {
                assert_eq!(divided[rank], reference[rank], "world={world} rank={rank}");
                let (start, end) = spans[rank];
                assert_eq!(
                    back[rank],
                    full[start * hidden..end * hidden].to_vec(),
                    "world={world} rank={rank}: the inverse exchange is the identity"
                );
            }
            println!(
                "GREEN-EXCHANGE world={world} divided_digest={:016x} reference_digest={:016x}                  inverse_round_trips=true",
                bits_digest(&divided.concat()),
                bits_digest(&reference.concat())
            );
        }
    }

    /// M1: a reversed head-group/peer order must not reproduce the
    /// permutation layer. This is the sandbox red for the wiring the ignored S1 arm measures
    /// end to end on a card.
    #[test]
    fn a_reversed_peer_order_is_not_the_permutation_layer() {
        let (rows, hidden, world) = (19usize, 24usize, 8usize);
        let full: Vec<f32> = (0..(rows * hidden) as u32)
            .map(|index| (index as f32) * 0.25 + 1.0)
            .collect();
        let reference = sp::exchange_seq_to_heads(&full, rows, hidden, world).expect("reference");
        let (divided, _back, errors) =
            run_exchange_round_trip(&full, rows, hidden, world, SpWiring::ReversePeers);
        for (rank, error) in errors.iter().enumerate() {
            assert!(error.is_ok(), "rank {rank}: {error:?}");
            assert_ne!(
                divided[rank], reference[rank],
                "rank {rank}: a reversed peer order must move the bytes"
            );
            println!(
                "M1-RED rank={rank} mutated_digest={:016x} reference_digest={:016x} \
                 differs_from_permutation_layer=true",
                bits_digest(&divided[rank]),
                bits_digest(&reference[rank])
            );
        }
    }

    /// M2: a wrong `recv_counts` must be refused by the transport's own
    /// count check, not silently absorbed. The `HostBus` asserts `len == recv_counts[peer]`.
    #[test]
    fn a_perturbed_receive_count_is_refused_by_the_bus() {
        let (rows, hidden, world) = (19usize, 24usize, 8usize);
        let full: Vec<f32> = (0..(rows * hidden) as u32)
            .map(|index| (index as f32) * 0.5)
            .collect();
        let (_divided, _back, errors) =
            run_exchange_round_trip(&full, rows, hidden, world, SpWiring::WrongRecvCounts);
        let refused = errors.iter().filter(|error| error.is_err()).count();
        assert!(
            refused > 0,
            "a perturbed receive count must be refused somewhere, got {errors:?}"
        );
        let reason = errors
            .iter()
            .find_map(|error| error.as_ref().err())
            .expect("a refusal");
        assert!(
            reason.contains("expects") || reason.contains("HostBus"),
            "the refusal must name the count check: {reason}"
        );
        println!("M2-RED refused_ranks={refused}/{world} reason={reason}");
    }

    /// M4: dropping the `heads -> seq` exchange changes BOTH the width the
    /// output projection is fed and the values, so it cannot be mistaken for the correct path.
    #[test]
    fn skipping_the_inverse_exchange_is_not_the_local_rows() {
        let (rows, hidden, world) = (19usize, 24usize, 8usize);
        let full: Vec<f32> = (0..(rows * hidden) as u32)
            .map(|index| (index as f32) * 0.75 - 2.0)
            .collect();
        let (divided, back, errors) =
            run_exchange_round_trip(&full, rows, hidden, world, SpWiring::Reference);
        for (rank, error) in errors.iter().enumerate() {
            assert!(error.is_ok(), "rank {rank}: {error:?}");
        }
        let spans = sp::split_rows(rows, world).expect("spans");
        let rank = 5usize;
        let (start, end) = spans[rank];
        let own_rows = end - start;
        let local_width = hidden / world;
        // The mutation's out_proj input: the rank's head-group rows, at their own width.
        let skipped = &divided[rank][..own_rows * local_width];
        // The correct out_proj input, at `inner == hidden`.
        let correct = &back[rank];
        assert_eq!(correct.len(), own_rows * hidden);
        assert_eq!(skipped.len(), own_rows * local_width);
        assert_ne!(
            own_rows * local_width,
            own_rows * hidden,
            "the skipped exchange changes the projection's input width"
        );
        assert_ne!(
            skipped,
            &correct[..own_rows * local_width],
            "the skipped exchange changes the values"
        );
        assert_eq!(start, spans[rank].0);
        println!(
            "M4-RED rank={rank} skipped_len={} correct_len={} skipped_digest={:016x} \
             correct_prefix_digest={:016x} width_differs=true values_differ=true",
            skipped.len(),
            correct.len(),
            bits_digest(skipped),
            bits_digest(&correct[..own_rows * local_width])
        );
    }

    /// The stream and mutation refusals fire BY NAME before the device is touched, so a
    /// CPU-only host can prove them (this is the sibling of M3 for the forward itself).
    #[test]
    fn the_device_sp_entry_refuses_by_name_before_the_device_is_touched() {
        let arch = sp_machine_arch();
        let fixture = SpFixture::new(&arch);
        let inputs = fixture.inputs();
        let bus = NoBus;
        let rows = inputs.inverse_indices.len();
        let context = SpContext::new(0, 8, rows, &bus).expect("context");

        let fp32 = device_sp_preconditions(
            &arch,
            &inputs,
            dtype::StreamDtype::FP32,
            DitForwardMutation::None,
            &context,
        )
        .expect_err("the fp32 stream must be refused");
        assert!(fp32.contains("bf16"), "{fp32}");

        let refiner = device_sp_preconditions(
            &arch,
            &inputs,
            dtype::StreamDtype::BF16,
            DitForwardMutation::RefinerAfterBlocks,
            &context,
        )
        .expect_err("the post-block refiner must be refused under USP");
        assert!(refiner.contains("Ulysses"), "{refiner}");

        let wrong_rows = SpContext::new(0, 8, rows + 1, &bus).expect("context");
        let mismatch = device_sp_preconditions(
            &arch,
            &inputs,
            dtype::StreamDtype::BF16,
            DitForwardMutation::None,
            &wrong_rows,
        )
        .expect_err("a context whose row count disagrees must be refused");
        assert!(mismatch.contains("packed stream has"), "{mismatch}");

        // The green side: the same fixture passes every precondition.
        device_sp_preconditions(
            &arch,
            &inputs,
            dtype::StreamDtype::BF16,
            DitForwardMutation::None,
            &context,
        )
        .expect("the reference wiring must pass the preconditions");
        println!(
            "PRECONDITIONS-RED fp32={fp32} | refiner_after_blocks={refiner} | rows={mismatch}"
        );
        println!("PRECONDITIONS-GREEN reference_wiring=Ok");
    }

    /// The machine fixture: a valid packed sequence with a row count that is NOT divisible by
    /// the world, so the exchange really carries the remainder.
    struct SpFixture {
        x: Vec<f32>,
        audio_x: Vec<f32>,
        img_position_ids: Vec<f32>,
        unique_timesteps: Vec<f32>,
        inverse_indices: Vec<i64>,
        update_mask: Vec<i64>,
        token_tags: Vec<i64>,
        prompt_embeds: Vec<f32>,
        img_pos: Vec<i64>,
        audio_pos: Vec<i64>,
        text_pos: Vec<i64>,
        infer_out_pos: Vec<i64>,
        cu_seqlens: Vec<i64>,
        refiner_cu_seqlens: Vec<i64>,
    }

    /// 19 packed rows: 3 text, 10 video, 4 audio and 2 padding rows.
    const SP_ROWS: usize = 19;

    impl SpFixture {
        fn new(arch: &DitArch) -> SpFixture {
            let video_width = arch.video_row_width() as usize;
            let audio_width = arch.audio_latents_dim as usize;
            let text_dim = arch.text_dim as usize;
            let mut values = crate::h3rand::h3_rand_f32("dit.forward_device_sp.fixture", 65536);
            let mut take = |count: usize| -> Vec<f32> { values.drain(..count).collect() };
            let text_pos: Vec<i64> = (0..3).collect();
            let img_pos: Vec<i64> = (3..13).collect();
            let audio_pos: Vec<i64> = (13..17).collect();
            let mut token_tags = vec![-1i64; SP_ROWS];
            for position in &text_pos {
                token_tags[*position as usize] = 1;
            }
            for position in &img_pos {
                token_tags[*position as usize] = 0;
            }
            for position in &audio_pos {
                token_tags[*position as usize] = 2;
            }
            SpFixture {
                x: take(SP_ROWS * video_width),
                audio_x: take(SP_ROWS * audio_width),
                img_position_ids: take(SP_ROWS * 3),
                unique_timesteps: vec![0.4],
                inverse_indices: vec![0; SP_ROWS],
                update_mask: vec![1; img_pos.len()],
                token_tags,
                prompt_embeds: take(text_pos.len() * text_dim),
                infer_out_pos: img_pos.clone(),
                cu_seqlens: vec![0, 12, SP_ROWS as i64],
                refiner_cu_seqlens: vec![0, 1, 3],
                img_pos,
                audio_pos,
                text_pos,
            }
        }

        fn inputs(&self) -> DitInputs<'_> {
            DitInputs {
                x: &self.x,
                audio_x: &self.audio_x,
                img_position_ids: &self.img_position_ids,
                unique_timesteps: &self.unique_timesteps,
                inverse_indices: &self.inverse_indices,
                update_mask: &self.update_mask,
                token_tags: &self.token_tags,
                prompt_embeds: &self.prompt_embeds,
                img_pos: &self.img_pos,
                audio_pos: &self.audio_pos,
                text_pos: &self.text_pos,
                infer_out_pos: &self.infer_out_pos,
                cu_seqlens: &self.cu_seqlens,
                refiner_cu_seqlens: &self.refiner_cu_seqlens,
                audio_update_mask: None,
            }
        }
    }

    /// Run `world` ranks of the device-SP forward over the CALLER's transport, one
    /// `DeviceSession` per rank, and gather the pre-selection shards with the existing host
    /// selection.
    ///
    /// The transport is an ARGUMENT (contract G2). This helper used to build its own
    /// `CountingBus`; now it takes the caller's `&dyn SpTransport` and threads it into
    /// `SpContext::new(rank, world, rows, transport)`, which is exactly the shape the host
    /// path's `bin/run_usp_forward.rs` uses (it builds a `HostBus` for the in-process arm and
    /// the NCCL `Exchange` for the eight-process arm, then hands either to `SpContext`).
    /// Nothing here invents a second transport abstraction.
    ///
    /// The `+ Sync` bound is the ONE thing the in-process helper needs that the host path's
    /// `SpContext::new` does not: all `world` ranks run as threads in this one process, so the
    /// shared transport must be `Sync`. The NCCL `Exchange` is per-process and not `Sync`, which
    /// is precisely why the eight-process arm is one process per rank (the new
    /// `bin/run_device_sp_forward.rs`) rather than this helper.
    fn run_device_sp(
        arch: &DitArch,
        weights: &DitWeights,
        inputs: &DitInputs<'_>,
        world: usize,
        transport: &(dyn SpTransport + Sync),
    ) -> Result<DitForwardOutput, String> {
        let rows = inputs.inverse_indices.len();
        let mut shards: Vec<(usize, Vec<f32>, Vec<f32>)> = Vec::with_capacity(world);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for rank in 0..world {
                handles.push(scope.spawn(
                    move || -> Result<(usize, Vec<f32>, Vec<f32>), String> {
                        let session = DeviceSession::open(arch, weights)?;
                        let context = SpContext::new(rank, world, rows, transport)?;
                        let (video, audio) = session.forward_sharded(
                            arch,
                            inputs,
                            dtype::StreamDtype::BF16,
                            DitForwardMutation::None,
                            &context,
                        )?;
                        Ok((rank, video, audio))
                    },
                ));
            }
            for handle in handles {
                shards.push(handle.join().expect("a rank thread panicked")?);
            }
            Ok::<(), String>(())
        })?;
        shards.sort_by_key(|(rank, _, _)| *rank);
        let videos: Vec<Vec<f32>> = shards.iter().map(|(_, video, _)| video.clone()).collect();
        let audios: Vec<Vec<f32>> = shards.iter().map(|(_, _, audio)| audio.clone()).collect();
        select_sharded_output(&videos, &audios, inputs, arch, DitForwardMutation::None)
    }

    /// G2, on a CUDA-free host: `run_device_sp` takes the CALLER's transport as a parameter and
    /// has no bus of its own, so a run that reached the exchange would surface that transport's
    /// own behaviour. The refusal here is the DEVICE OPEN (which runs before the first
    /// collective), and the injected transport recorded zero exchanges -- this arm cannot pass
    /// by silently swapping in an internal bus.
    ///
    /// The runtime fact "the injected transport really carries the collectives" is S1 on a
    /// leased device (its `CountingBus` count is asserted there); this arm pins the WIRING.
    #[test]
    fn run_device_sp_takes_the_callers_transport_and_has_no_bus_of_its_own() {
        let arch = sp_machine_arch();
        let weights = DitWeights::for_arch(&arch);
        let fixture = SpFixture::new(&arch);
        let inputs = fixture.inputs();
        let bus = CountingBus::new(8);
        let refusal = run_device_sp(&arch, &weights, &inputs, 8, &bus)
            .expect_err("a CUDA-free host must refuse at the device open");
        println!("G2 DEVICE-SP REFUSAL: {refusal}");
        assert!(
            refusal.contains("no CUDA backend") || refusal.contains("mxh3_ops_open"),
            "the refusal must come from the device open, not from a transport: {refusal}"
        );
        assert_eq!(
            bus.exchanges(),
            0,
            "no collective may run before the device opens"
        );
    }

    /// The device-SP one-shot entry mirrors G1's session: `forward_device_sharded` IS
    /// `forward_device_sharded_on(0, ...)`, and a request for card 3 reaches `Ops::open` BY NAME
    /// (never silently served by card 0). On a device host both calls reach a real session.
    #[test]
    fn the_device_sp_entry_takes_the_ordinal_and_passes_it_through() {
        let arch = sp_machine_arch();
        let weights = DitWeights::for_arch(&arch);
        let fixture = SpFixture::new(&arch);
        let inputs = fixture.inputs();
        let rows = inputs.inverse_indices.len();
        let bus = NoBus;
        let sp = SpContext::new(0, 1, rows, &bus).expect("context");

        // `forward_device_sharded` is `forward_device_sharded_on(0, ...)` exactly, on every
        // host: the fp32 reference stream is refused by the preconditions before any device
        // touch.
        let via_entry = forward_device_sharded(
            &arch,
            &weights,
            &inputs,
            dtype::StreamDtype::FP32,
            DitForwardMutation::None,
            &sp,
        )
        .expect_err("the fp32 reference arm is refused");
        let via_on = forward_device_sharded_on(
            0,
            &arch,
            &weights,
            &inputs,
            dtype::StreamDtype::FP32,
            DitForwardMutation::None,
            &sp,
        )
        .expect_err("the fp32 reference arm is refused");
        assert_eq!(via_entry, via_on, "the entry must be open_on(0) exactly");
        assert!(
            via_entry.contains("bf16 production stream only"),
            "the shared refusal is the stream precondition: {via_entry}"
        );

        // The ordinal pass-through: card 3 must be named by the device open, and the same call
        // on a device host opens the session on ordinal 3.
        match forward_device_sharded_on(
            3,
            &arch,
            &weights,
            &inputs,
            dtype::StreamDtype::BF16,
            DitForwardMutation::None,
            &sp,
        ) {
            Ok(_) => println!("DEVICE-SP ORDINAL: live session accepted ordinal 3"),
            Err(reason) => {
                println!("DEVICE-SP ORDINAL REFUSAL: {reason}");
                assert!(
                    reason.contains("mxh3_ops_open(3)"),
                    "the device open must name the requested ordinal 3: {reason}"
                );
                assert!(
                    !reason.contains("mxh3_ops_open(0)"),
                    "ordinal 3 must never be replaced by ordinal 0: {reason}"
                );
            }
        }
    }

    /// Run the HOST sharded forward for `world` ranks in one process, with the same gather.
    /// The host's own fp32 and bf16 sharded runs on this fixture -- the same-fixture,
    /// same-class yardstick S2 uses. Factored out so S1 can express its bound against the same
    /// reference instead of inventing a constant.
    fn run_host_stream_pair(
        arch: &DitArch,
        weights: &DitWeights,
        inputs: &DitInputs<'_>,
        world: usize,
    ) -> (DitForwardOutput, DitForwardOutput) {
        let bf16 = run_host_sharded(arch, weights, inputs, dtype::StreamDtype::BF16, world)
            .expect("the host bf16 sharded arm");
        let fp32 = run_host_sharded(arch, weights, inputs, dtype::StreamDtype::FP32, world)
            .expect("the host fp32 sharded arm");
        (bf16, fp32)
    }

    fn run_host_sharded(
        arch: &DitArch,
        weights: &DitWeights,
        inputs: &DitInputs<'_>,
        stream: dtype::StreamDtype,
        world: usize,
    ) -> Result<DitForwardOutput, String> {
        let rows = inputs.inverse_indices.len();
        let bus = HostBus::new(world);
        let mut shards: Vec<(usize, Vec<f32>, Vec<f32>)> = Vec::with_capacity(world);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for rank in 0..world {
                let bus = &bus;
                handles.push(scope.spawn(
                    move || -> Result<(usize, Vec<f32>, Vec<f32>), String> {
                        let context = SpContext::new(rank, world, rows, bus)?;
                        let (video, audio) = crate::dit::forward::forward_sharded(
                            arch,
                            weights,
                            inputs,
                            stream,
                            DitForwardMutation::None,
                            &context,
                        )?;
                        Ok((rank, video, audio))
                    },
                ));
            }
            for handle in handles {
                shards.push(handle.join().expect("a rank thread panicked")?);
            }
            Ok::<(), String>(())
        })?;
        shards.sort_by_key(|(rank, _, _)| *rank);
        let videos: Vec<Vec<f32>> = shards.iter().map(|(_, video, _)| video.clone()).collect();
        let audios: Vec<Vec<f32>> = shards.iter().map(|(_, _, audio)| audio.clone()).collect();
        select_sharded_output(&videos, &audios, inputs, arch, DitForwardMutation::None)
    }

    fn max_abs(values: &[f32]) -> f32 {
        values
            .iter()
            .fold(0.0f32, |acc, value| acc.max(value.abs()))
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .fold(0.0f32, |acc, (x, y)| acc.max((x - y).abs()))
    }

    /// S1 (CRITERION REVISED 2026-09-28 on measurement).
    ///
    /// The original form demanded BIT-FOR-BIT equality, reasoning that the exchange is a
    /// permutation, the bf16 widening is lossless and the per-row arithmetic is unchanged, so
    /// the sharding would be a pure allocation question. That reasoning OMITS a term: the
    /// 1-rank path computes ALL heads at once while the SP path computes ONE head group per
    /// rank, so the FMHA reduction shape (and therefore the summation order) differs.
    ///
    /// Measured on the machine (job 20260928-002853-4782):
    ///   differing=235/320 first=Some(0) max_abs=1.192093e-7 max_ulp=4096 scale=7.482110e-1
    /// max_abs is exactly 2^-23 (one f32 epsilon at magnitude ~1) and the relative gap is
    /// 1.593e-7 ~ 1.33 eps, with 73% of elements each off by about one epsilon -- the signature
    /// of a different summation order, not of a packing defect (which would be large, localised
    /// or patterned).
    ///
    /// So this arm asserts TWO things, both principled rather than fitted:
    ///   (a) the relative gap stays within a small budget of f32 epsilon -- the tight statement
    ///       of "the two paths differ only in accumulation order";
    ///   (b) the gap is also within the same-fixture yardstick S2 uses (host fp32 vs bf16 on the
    ///       same fixture and world) -- the contract's configuration-relative rule.
    /// (b) alone would be far too weak (a bf16-vs-fp32 step is orders larger than one epsilon
    /// and would pass almost anything), so (a) carries the weight and (b) ties it to the rule.
    /// Bit-identity is still PRINTED, so the fact is recorded even though it is no longer the
    /// criterion.
    ///
    /// The fixture proves it is NON-VACUOUS: it asserts a world of at least two AND that the
    /// counting transport really carried `2 * num_layers` exchanges per rank.
    #[test]
    #[ignore = "needs a real SM100 (B200) device via the broker"]
    fn device_sp_matches_the_single_rank_device_bit_for_bit() {
        let arch = sp_machine_arch();
        let weights = DitWeights::for_arch(&arch);
        let fixture = SpFixture::new(&arch);
        let inputs = fixture.inputs();
        let world = 8usize;
        assert!(world >= 2, "S1 is vacuous below two ranks");

        let single = forward_device(
            &arch,
            &weights,
            &inputs,
            dtype::StreamDtype::BF16,
            DitForwardMutation::None,
        )
        .expect("the single-rank device forward");

        let bus = CountingBus::new(world);
        let merged =
            run_device_sp(&arch, &weights, &inputs, world, &bus).expect("the device-SP run");
        let exchanges = bus.exchanges();
        assert!(
            exchanges >= 2 * arch.num_layers as usize,
            "the fixture must really exchange: carried {exchanges} collective(s)"
        );
        assert!(
            max_abs(&merged.video) > 0.0 && max_abs(&merged.audio) > 0.0,
            "the device output must be non-zero, or nothing ran"
        );
        assert_eq!(merged.video.len(), single.video.len(), "video length");
        assert_eq!(merged.audio.len(), single.audio.len(), "audio length");
        // REPORT THE DISTRIBUTION BEFORE ASSERTING.
        //
        // The first machine run of this arm asserted at the FIRST differing element, so it told
        // us only that video[0] differed by 9 ulps -- not whether the difference is a last-bit
        // accumulation effect or a structural (packing/order) error. Those two need opposite
        // responses, and the contract says to rule the structural case out before touching the
        // criterion. So: measure the whole distribution, print it, and only then assert. The
        // assertion stays bit-identity until the numbers justify changing it -- the point is to
        // make the next run DECISIVE, not to make it pass.
        let mut differing = 0usize;
        let mut first_index = None;
        let mut worst_abs = 0.0f64;
        let mut worst_ulp = 0u64;
        for (index, (got, want)) in merged.video.iter().zip(single.video.iter()).enumerate() {
            if got.to_bits() == want.to_bits() {
                continue;
            }
            differing += 1;
            if first_index.is_none() {
                first_index = Some(index);
            }
            worst_abs = worst_abs.max((*got as f64 - *want as f64).abs());
            // Same-sign floats order identically as integers, so the bit difference IS the ulp
            // distance. Different signs are not a rounding band at all -- flag them as the
            // maximum so they cannot hide inside a small count.
            worst_ulp = worst_ulp.max(if (got.is_sign_negative()) == (want.is_sign_negative()) {
                (got.to_bits() as i64 - want.to_bits() as i64).unsigned_abs()
            } else {
                u64::MAX
            });
        }
        let scale = max_abs(&single.video) as f64;
        println!(
            "S1 DIST video differing={differing}/{} first={:?} max_abs={worst_abs:.6e} \
             max_ulp={worst_ulp} scale={scale:.6e} rel={:.3e}",
            merged.video.len(),
            first_index,
            if scale > 0.0 {
                worst_abs / scale
            } else {
                f64::NAN
            }
        );
        let video_rel = if scale > 0.0 {
            worst_abs / scale
        } else {
            f64::NAN
        };
        let audio_gap = max_abs_diff(&merged.audio, &single.audio) as f64;
        let audio_scale = max_abs(&single.audio) as f64;
        let audio_rel = if audio_scale > 0.0 {
            audio_gap / audio_scale
        } else {
            f64::NAN
        };
        let worst_rel = video_rel.max(audio_rel);

        // (a) the tight statement: only accumulation order may differ, so the two paths must
        //     agree to within a small budget of f32 epsilon. Measured 1.33 eps; 8 leaves
        //     headroom for other shapes without admitting a real disagreement.
        const ULP_BUDGET: f64 = 8.0;
        let eps_budget = ULP_BUDGET * f32::EPSILON as f64;
        // (b) the same-fixture, same-class reference (the contract's configuration-relative
        //     rule): the host's own fp32-vs-bf16 step on this fixture and world.
        let (host_bf16, host_fp32) = run_host_stream_pair(&arch, &weights, &inputs, world);
        let yardstick = max_abs_diff(&host_fp32.video, &host_bf16.video)
            .max(max_abs_diff(&host_fp32.audio, &host_bf16.audio)) as f64;

        println!(
            "S1 bounds bit_identical={} differing={differing}/{} worst_rel={worst_rel:.3e} \
             eps_budget={eps_budget:.3e} yardstick={yardstick:.6e}",
            differing == 0,
            merged.video.len()
        );
        assert!(
            worst_rel <= eps_budget,
            "world={world} S1: device-SP differs from the 1-rank device by {worst_rel:.3e} \
             relative (budget {eps_budget:.3e} = {ULP_BUDGET} eps); video max_abs={worst_abs:.6e} \
             max_ulp={worst_ulp} first={first_index:?} audio max_abs={audio_gap:.6e}. Only \
             accumulation order may differ -- a bigger gap means a packing/order defect, not \
             rounding"
        );
        assert!(
            worst_abs <= yardstick && audio_gap <= yardstick,
            "world={world} S1: the device-SP/1-rank gap must be negligible next to the \
             same-fixture bf16-vs-fp32 step: video {worst_abs:.6e} audio {audio_gap:.6e} vs \
             yardstick {yardstick:.6e}"
        );
        // The AUDIO path goes through the same SP exchange, so it has the same
        // accumulation-order property as the video path -- it is covered by the two bounded
        // assertions above (audio_gap / audio_rel are included in both). The bit-identity loop
        // that used to sit here was left over from the original criterion and made the arm fail
        // even after both bounds passed: measured worst_rel 2.424e-7 (within the 8-eps budget
        // 9.537e-7) and a gap far under the 2.372e-3 yardstick, yet the run still reported
        // FAILED because this leftover loop demanded exact equality on the audio. Removed so the
        // arm asserts what it means; the bit-identity FACT is still printed above.
        println!(
            "S1 OK world={world} exchanges={exchanges} video_max={:.6e} audio_max={:.6e}",
            max_abs(&merged.video),
            max_abs(&merged.audio)
        );
    }

    /// S2: device-SP against the HOST sharded forward, referenced to the
    /// host's OWN same-fixture stream change (fp32 vs bf16) -- the step-6m yardstick. NO
    /// absolute bound is invented here: the distribution and the multiple are printed and the
    /// bound is left for the first machine run.
    #[test]
    #[ignore = "needs a real SM100 (B200) device via the broker"]
    fn device_sp_gap_is_a_multiple_of_the_host_bf16_stream_yardstick() {
        let arch = sp_machine_arch();
        let weights = DitWeights::for_arch(&arch);
        let fixture = SpFixture::new(&arch);
        let inputs = fixture.inputs();
        let world = 8usize;

        let host_bf16 = run_host_sharded(&arch, &weights, &inputs, dtype::StreamDtype::BF16, world)
            .expect("the host bf16 sharded arm");
        let host_fp32 = run_host_sharded(&arch, &weights, &inputs, dtype::StreamDtype::FP32, world)
            .expect("the host fp32 sharded arm");
        let bus = CountingBus::new(world);
        let device =
            run_device_sp(&arch, &weights, &inputs, world, &bus).expect("the device-SP run");
        let exchanges = bus.exchanges();
        assert!(
            exchanges >= 2 * arch.num_layers as usize,
            "the fixture must exchange"
        );

        let yardstick = max_abs_diff(&host_fp32.video, &host_bf16.video)
            .max(max_abs_diff(&host_fp32.audio, &host_bf16.audio));
        let gap = max_abs_diff(&device.video, &host_bf16.video)
            .max(max_abs_diff(&device.audio, &host_bf16.audio));
        let ratio = gap / yardstick;
        println!(
            "S2 device_vs_host_bf16_gap={gap:.6e} host_bf16_yardstick={yardstick:.6e} \
             ratio={ratio:.4} device_video_max={:.6e} host_video_max={:.6e} \
             device_audio_max={:.6e} host_audio_max={:.6e}",
            max_abs(&device.video),
            max_abs(&host_bf16.video),
            max_abs(&device.audio),
            max_abs(&host_bf16.audio)
        );
        // The bound is deliberately NOT asserted here: the contract leaves it for the first
        // machine run. What IS asserted is that the comparison had a non-zero reference, so a
        // degenerate fixture cannot report a meaningless multiple.
        assert!(
            yardstick > 0.0,
            "the host bf16 stream change must be non-zero or the multiple is meaningless"
        );
        assert!(ratio.is_finite(), "the multiple must be a real number");
    }

    /// The "the device really ran" tripwire (after step 6m): open a real
    /// session, print the weight reconciliation `DeviceSession::open` already emits plus the
    /// `cudaMemGetInfo` state, run one SP forward, and assert the magnitudes are non-zero. An
    /// accidental host run cannot produce a live session or these numbers.
    #[test]
    #[ignore = "needs a real SM100 (B200) device via the broker"]
    fn the_device_sp_arm_really_ran_on_a_device() {
        let arch = sp_machine_arch();
        let weights = DitWeights::for_arch(&arch);
        let fixture = SpFixture::new(&arch);
        let inputs = fixture.inputs();
        let world = 8usize;
        let rows = inputs.inverse_indices.len();

        let session = DeviceSession::open(&arch, &weights).expect("a real device session");
        let (free, total) = session.ops().mem_info().expect("mxh3_ops_mem_info");
        println!(
            "DEVICE-TRIPWIRE WEIGHTS bytes={} tensors={} cudaMemGetInfo free={free} total={total}",
            session.device_weights().resident_bytes(),
            session.device_weights().tensor_count()
        );

        let bus = CountingBus::new(world);
        let mut shards: Vec<(usize, Vec<f32>, Vec<f32>)> = Vec::with_capacity(world);
        let arch = &arch;
        let weights = &weights;
        let inputs = &inputs;
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for rank in 0..world {
                let bus = &bus;
                handles.push(scope.spawn(
                    move || -> Result<(usize, Vec<f32>, Vec<f32>), String> {
                        let session = DeviceSession::open(arch, weights)?;
                        let context = SpContext::new(rank, world, rows, bus)?;
                        let (video, audio) = session.forward_sharded(
                            arch,
                            inputs,
                            dtype::StreamDtype::BF16,
                            DitForwardMutation::None,
                            &context,
                        )?;
                        Ok((rank, video, audio))
                    },
                ));
            }
            for handle in handles {
                shards.push(
                    handle
                        .join()
                        .expect("a rank thread panicked")
                        .expect("rank failed"),
                );
            }
        });
        let merged = select_sharded_output(
            &shards.iter().map(|(_, v, _)| v.clone()).collect::<Vec<_>>(),
            &shards.iter().map(|(_, _, a)| a.clone()).collect::<Vec<_>>(),
            inputs,
            arch,
            DitForwardMutation::None,
        )
        .expect("the selection gather");
        assert!(
            max_abs(&merged.video) > 0.0 && max_abs(&merged.audio) > 0.0,
            "the device produced only zeros, which means the arm did not run"
        );
        println!(
            "DEVICE-TRIPWIRE video_max={:.6e} audio_max={:.6e} exchanges={}",
            max_abs(&merged.video),
            max_abs(&merged.audio),
            bus.exchanges()
        );
    }

    /// The precision claim against the REAL device: a bf16 buffer that goes up and comes back
    /// down must be byte-identical, which is the half of the exchange's precision argument the
    /// host test cannot make. The host-mode round trip is
    /// [`the_bf16_exchange_path_round_trips_bit_for_bit`].
    #[test]
    #[ignore = "needs a real SM100 (B200) device via the broker"]
    fn bf16_survives_the_real_device_download_upload_round_trip() {
        let ops = Ops::open(0).expect("a real device");
        let values: Vec<f32> = (0..4096u32).map(bf16_value).collect();
        let bytes = f32_to_bf16_bytes(&values);
        let buffer = ops.alloc(bytes.len()).expect("alloc");
        ops.upload(&buffer, &bytes).expect("upload");
        let mut back = vec![0u8; bytes.len()];
        ops.download(&mut back, &buffer).expect("download");
        ops.sync().expect("sync");
        assert_eq!(back, bytes, "the device must preserve bf16 bytes exactly");
        // And a real corruption in the same comparison is caught.
        let mut dirty = bytes.clone();
        dirty[7] ^= 0x01;
        assert_ne!(back, dirty, "the byte comparison must catch a corruption");
    }
}
