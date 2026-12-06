//! The resident Engram row tables: one load at init, a device fetch per forward.
//!
//! What this is
//! ------------
//! The reference does not read the two Engram tables from the checkpoint in a
//! forward. At init it writes each rank's `[num_per_part, 256]` weight shard and
//! its `[num_per_part, 8]` packed-scale shard into a resident buffer
//! (`engram.py:195-212`; `vendor/DeepEP/csrc/buffers/engram.hpp:109-155`) and
//! every forward hashes on the device and calls `fetch` before the layer loop
//! (`engram.py:214-219`; `engram.hpp:157-249`). The prefill read of this port
//! instead opened the shard and issued one positioned read per row, 49,152 times
//! at 512 tokens; this module is the reference's structure in the port.
//!
//! Kept from the reference:
//!
//! * the padded, contiguous shard (`engram_parameters.py:26-34`): alignment
//!   `lcm(256, enp)`, `padded_rows`, `rows_per_rank`, `row_start = rank *
//!   rows_per_rank`; alignment rows past `master_rows` are zero weights with
//!   unit scales (`hugging_face/weights.py:379-382`) and the hash never names
//!   them;
//! * one storage window per rank per layer, resolved by
//!   `owner = master / rows_per_rank`, `local = master - owner * rows_per_rank`
//!   (`engram_fetch.cuh:118-126`);
//! * one fetch for every layer, into a per-layer receive region
//!   (`engram_fetch.cuh:55-57`), consumed by the layer that mounts the hook;
//!   the prefill forward takes that one-shot entry ([`EngramResident::fetch`])
//!   and decode's per-layer hook takes [`EngramResident::fetch_one`], which
//!   names its layer and so carries a one-layer request.
//!
//! Two fetch entries, one contract each
//! ------------------------------------
//! `fetch` is the forward's one-shot entry: its `indices` hold every resident
//! layer and it needs exactly one receive region per layer. `fetch_one` is the
//! per-layer entry the decode hook uses when a step reaches `e2_engram_fetch`
//! without a prefetch: it names the layer it serves and builds a one-layer
//! request, so it never has to invent a second layer's index set or region to
//! satisfy the all-layer guard. Both entries read the same windows and the same
//! self-checked bytes; only the request arity differs.
//!
//! The load barrier is per launch. The ready markers live beside the table,
//! whose path is stable per EP tag (so eight ranks can find it), not per
//! process; a marker left by a previous run on the same path therefore exists
//! before the barrier starts. Rank 0 publishes a per-run nonce in the create
//! marker, every rank writes that nonce into its ready marker, and a marker
//! with another nonce counts as not ready. Without that binding a rerun passes
//! the barrier on `wait_ms=0.1` and its self-check reads a peer's window while
//! that peer is still writing it.
//!
//! Parked: this module is opt-in (`DS41F_ENGRAM_RESIDENT=1`). The
//! load, the layout and the boundary self-check work on the real table, but the
//! first device fetch after the pin crashes the process on this machine, so the
//! default forward keeps the pre-change checkpoint reader and this module stays
//! as the attach point for a corrected transport.
//!
//! Changed, and recorded in the manifest: the link. This port has no DeepEP
//! comm context, no NCCL communicator and no DeepJIT: it deliberately links
//! neither, so the reference's `gin.get` becomes a read of the same bytes from
//! a pinned POSIX shared mapping (`csrc/d41f_abi_engram_table.h`). The eight ranks
//! run on one host, so the sharded table is one shared copy, not eight
//! replicated ones.
//!
//! What the old path cost, so the report can compare: 4 shard opens, 49,152
//! positioned reads, 48,943 distinct file pages and 200.47 MB of page traffic
//! for 6.49 MB of useful rows at 512 tokens (the CPU harness, and the B200
//! measurement: 5,367.7 ms, 32.2% of the forward). The load pays the table's
//! read once instead: 202,758,150,144 B of table, 183.1 GiB weights + 5.7 GiB
//! scales across the eight ranks.
//!
//! Boundary contract
//! -----------------
//! `fetch` and `fetch_one` refuse `master` at or past `master_rows` (the first
//! alignment row), for every layer. The init self-check crosses, per layer: row
//! 0; the real partition boundary (`rows_per_rank - 1`, `rows_per_rank`, `2 *
//! rows_per_rank - 1`, `2 * rows_per_rank`); the last master row; a row whose
//! checkpoint 256-byte read crosses a 4 KiB page; and a deterministic sample.
//! It compares the mapping against a direct read of the checkpoint at the
//! master row, then compares the fetch entry's output (weights and f32 scales)
//! against the same rows. Those checks are evidence, not a warm-up: a wrong
//! owner, a wrong `row_start` or a wrong row width fails at load with the layer
//! and row named. The self-check runs after the nonce-checked load barrier, so
//! a row in a peer's window is only read once that peer has written it.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(unix)]
use std::os::unix::fs::FileExt;

use serde_json::{json, Value};

use ds41f_shim::engram_table::{self, FetchArgs, FetchLayer};
use ds41f_weights::engram_shard::EngramTable;
use ds41f_weights::plan::Item;

use crate::cudamem;
use crate::layer0::{ue8m0_bytes_to_f32, Buffer};

/// Bytes of one weight row (`engram_head_dim` 256, F8_E4M3).
pub const ROW_BYTES: usize = 256;
/// Bytes of one packed scale row (`head_dim / 32` ue8m0 bytes).
pub const SF_ROW_BYTES: usize = 8;
/// Read size for the init load: one syscall per chunk instead of one per row.
const LOAD_CHUNK: usize = 64 << 20;

/// The switch that hoists the decode fetch's per-call work into a per-layer
/// cache and names the forward's stream for the launch (GD8).
///
/// Unset or `0` is the delivered path: every `fetch_one` builds its index
/// request, allocates both receive regions with `Buffer::zeros`, uploads and
/// launches, then drops them at the next step. Decode reaches this entry once
/// per Engram layer per token (`model40::engram_step`'s e2 arm; layers 1 and
/// 14, so twice per token), and the decode walk never prefetches
/// (`model40::prefetch_engram` is the prefill's), so those allocations, three
/// memsets, one upload and one launch per call all sit on the step's critical
/// path.
///
/// `1` gives the same call the same work with three differences, each of which
/// keeps the output bytes identical:
///
/// * the index buffer and the two receive regions are one per resident layer,
///   created on the first call and reused. The fetch writes every byte of the
///   requested span: `fetch_one` validates every row against `master_rows`
///   before the launch, so the kernel's own bound never skips a slot, and it
///   writes all eight scale columns of every slot. The `zeros` that used to
///   precede the write was therefore dead bytes, and the buffer's device
///   address is not part of the fetch's contract (the consumer reads the
///   descriptor `model40::engram_step` puts in scratch). The decode walk
///   brackets every step with `cudamem::device_sync`, so a region reused by the
///   next token cannot be rewritten under a reader of the previous one.
/// * the launch names the forward's stream instead of `null`. The pre-change
///   call passed no stream, which the driver reads as the legacy default
///   stream; the forward's stream is created non-blocking
///   (`cudamem::capture_stream_create`), so that launch was not ordered
///   against the step's uploads and kernels, although the `e2_engram_fetch`
///   arm's own comment already assumed it was. Naming the stream is
///   the ordering every other entry and copy already has, and the audit
///   records the call line (`ds41f_shim::stream::note_op_at`). A null stream
///   (no installed forward stream: a host build, the `stream-audit-legacy`
///   measurement build) stays the legacy default, which is the pre-change
///   behaviour.
/// * the same stream is passed by the prefill's all-layer [`EngramResident::fetch`],
///   so a switch-on run has one stream for both entries.
///
/// Fate: the fetch's inputs (row indices, owner windows, receive pointers) and
/// its output bytes are unchanged; only when the bytes are written and which
/// stream orders them change. Flipping it does not change the fate of any
/// tensor the forward consumes.
pub const ENV_FETCH_FAST: &str = "DS41F_ENGRAM_FETCH_FAST";

/// The pure half of [`fetch_fast`], so the switch is testable without a
/// process-wide variable.
fn fetch_fast_from_value(value: Option<&str>) -> bool {
    // On by default: its isolation arm and its arm in the four-way A/B kept the
    // expected tokens, and the reuse matrix after the position-table fix did too.
    // `0`/`off` restores the old path.
    match value {
        None | Some("") => true,
        Some(v) => matches!(v, "1" | "true" | "on"),
    }
}

/// Whether the cached, stream-ordered fetch is on.
fn fetch_fast() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| fetch_fast_from_value(std::env::var(ENV_FETCH_FAST).ok().as_deref()))
}

/// [`fetch_fast`] for callers outside this module.
///
/// The replay arm asks before it restages the index page: only the cached path
/// owns a standing destination, and the fresh path's per-step buffer is a page the
/// capture's plan cannot record.
pub fn fast_fetch_enabled() -> bool {
    fetch_fast()
}

/// The stream a fast-path fetch names, and the audit's record for the launch.
///
/// `cudamem::copy_stream()` is the same source every copy and memset in a step
/// already uses, which is what makes the fetch ordered with them. The record is
/// the enumeration's: before this, the fetch never appeared in the stream
/// audit, so an off-stream launch could not be seen.
fn fetch_launch_stream() -> Result<*mut core::ffi::c_void, String> {
    let stream = cudamem::copy_stream();
    if !stream.is_null() {
        ds41f_shim::stream::note_op_at(
            "d41f_engram_fetch",
            stream,
            core::panic::Location::caller(),
        )?;
    }
    Ok(stream)
}

/// One layer's two checkpoint tensors.
#[derive(Clone)]
pub struct TableSpec {
    pub layer: usize,
    pub weight: Item,
    pub scale: Item,
}

impl TableSpec {
    /// Checks the widths the resident layout assumes and takes the row count.
    pub fn new(layer: usize, weight: Item, scale: Item) -> Result<Self, String> {
        let weight_rows = *weight
            .shape
            .first()
            .ok_or_else(|| format!("layer {layer}: the Engram weight has no row axis"))?;
        let weight_cols = *weight
            .shape
            .get(1)
            .ok_or_else(|| format!("layer {layer}: the Engram weight has no column axis"))?;
        let scale_rows = *scale
            .shape
            .first()
            .ok_or_else(|| format!("layer {layer}: the Engram scale has no row axis"))?;
        let scale_cols = *scale
            .shape
            .get(1)
            .ok_or_else(|| format!("layer {layer}: the Engram scale has no column axis"))?;
        let weight_bytes = weight_cols * weight.dtype.size().unwrap_or(1);
        let scale_bytes = scale_cols * scale.dtype.size().unwrap_or(1);
        if weight_rows != scale_rows {
            return Err(format!(
                "layer {layer}: the Engram weight has {weight_rows} rows and the scale {scale_rows}"
            ));
        }
        if weight_bytes != ROW_BYTES || scale_bytes != SF_ROW_BYTES {
            return Err(format!(
                "layer {layer}: the Engram row is {weight_bytes} weight + {scale_bytes} scale \
                 bytes; the resident layout is {ROW_BYTES} + {SF_ROW_BYTES}"
            ));
        }
        Ok(Self { layer, weight, scale })
    }

    pub fn master_rows(&self) -> usize {
        self.weight.shape[0]
    }
}

/// One layer's place in the shared table.
#[derive(Clone, Debug)]
pub struct ResidentLayer {
    pub layer: usize,
    pub weight_offset: usize,
    pub scale_offset: usize,
    pub table: EngramTable,
}

impl ResidentLayer {
    pub fn rows_per_rank(&self) -> usize {
        self.table.rows_per_rank()
    }

    pub fn master_rows(&self) -> usize {
        self.table.master_rows()
    }

    /// The address of `master`'s weight row through its owner's window. The
    /// arithmetic is the reference's (`engram_fetch.cuh:118-126`), not
    /// `row * 256`, so an owner-resolution defect lands on a different address.
    pub fn weight_row_address(&self, base: *mut u8, master: usize) -> Result<*mut u8, String> {
        let at = self.row_offset(master)?;
        Ok(unsafe { base.add(self.weight_offset + at) })
    }

    /// The address of `master`'s packed scale row through its owner's window.
    pub fn scale_row_address(&self, base: *mut u8, master: usize) -> Result<*mut u8, String> {
        let place = self.table.place(master)?;
        Ok(unsafe {
            base.add(self.scale_offset + (place.owner * self.rows_per_rank() + place.local) * SF_ROW_BYTES)
        })
    }

    /// Byte offset of the weight row, relative to the layer's weight block.
    pub fn row_offset(&self, master: usize) -> Result<usize, String> {
        let place = self.table.place(master)?;
        Ok((place.owner * self.rows_per_rank() + place.local) * ROW_BYTES)
    }
}

/// One layer's decode fetch buffers, reused across calls under
/// [`ENV_FETCH_FAST`].
///
/// The three buffers are the whole per-call allocation set the delivered path
/// builds and drops: the index request the kernel reads, and the two receive
/// regions it writes. `entries` is the span they were built for, so a caller
/// that asks for a different row count (a step-level caller at `n` tokens
/// instead of decode's one) rebuilds them once rather than reading past the
/// end. A slot is created on the layer's first fast call, i.e. inside the first
/// measured step; the steady state allocates nothing.
struct FastRegions {
    entries: usize,
    indices: Buffer,
    fetched: Buffer,
    fetched_sf: Buffer,
}

impl FastRegions {
    fn new(n: usize, entries_per_token: usize) -> Self {
        let entries = n * entries_per_token;
        Self {
            entries,
            indices: Buffer::zeros(
                &[1, n, entries_per_token],
                ds41f_sys::abi::dtype::I32,
            ),
            fetched: Buffer::zeros(&[entries, ROW_BYTES], ds41f_sys::abi::dtype::FP8_E4M3),
            fetched_sf: Buffer::zeros(&[entries, SF_ROW_BYTES], ds41f_sys::abi::dtype::F32),
        }
    }
}

/// The resident tables of one process, and the load's evidence.
pub struct EngramResident {
    table: engram_table::ResidentTable,
    layers: Vec<ResidentLayer>,
    rank: usize,
    enp: usize,
    path: PathBuf,
    report: Value,
    /// One slot per resident layer, filled by the first fast `fetch_one`
    /// ([`ENV_FETCH_FAST`]). A `RefCell` because the entry takes `&self` (the
    /// caller holds `Weights` mutably) and the CLI drives the table from one
    /// thread; the load's own barrier is what makes that thread safe to read
    /// peers' windows.
    fast: RefCell<Vec<Option<FastRegions>>>,
}

impl EngramResident {
    /// Loads `specs` for this rank into one shared mapping at `path`.
    ///
    /// The path has one owner. Rank 0 removes a stale file, creates the new one
    /// and truncates it to the exact total; it then publishes a creation marker.
    /// The other ranks wait for that marker and only then open the same path (a
    /// peer that cannot attach to rank 0's inode fails by name, it never creates
    /// a private one). Each rank writes only its own storage windows, writes a
    /// readiness marker, waits for the other ranks' markers (a rank must not
    /// fetch a peer's window before it is written), and pins the mapping for the
    /// device. Rank 0 removes the path only after that load barrier, once every
    /// rank has mapped it. Nothing here is per forward.
    pub fn initialize(
        specs: Vec<TableSpec>,
        rank: usize,
        enp: usize,
        path: &Path,
    ) -> Result<Self, String> {
        if specs.is_empty() {
            return Err("engram resident: no table to load".to_string());
        }
        if enp == 0 || rank >= enp {
            return Err(format!("engram resident: rank {rank} is outside the width {enp}"));
        }
        if enp > engram_table::MAX_RANKS {
            return Err(format!(
                "engram resident: width {enp} exceeds the fetch's {} ranks",
                engram_table::MAX_RANKS
            ));
        }
        if specs.len() > engram_table::MAX_LAYERS {
            return Err(format!(
                "engram resident: {} layers exceeds the fetch's {}",
                specs.len(),
                engram_table::MAX_LAYERS
            ));
        }
        let started = Instant::now();
        let (layers, weight_bytes, scale_bytes) = Self::layout(&specs, enp)?;
        eprintln!(
            "ENGRAM-LOAD begin rank={rank}/{enp} bytes={} weights={weight_bytes} scales={scale_bytes} path={}",
            weight_bytes + scale_bytes,
            path.display()
        );
        let total_bytes = weight_bytes + scale_bytes;
        // The path belongs to rank 0. It alone removes a stale file and creates
        // the new inode; a peer that unlinked or truncated the same path would
        // split the eight ranks onto eight inodes (each rank then reads its own
        // zeros for a peer's rows), which is the failure this ordering removes.
        if rank == 0 {
            // A stale table must never be attached. Only rank 0 removes it, and
            // a failure other than "not there" is loud: continuing would let the
            // new load share an old inode.
            match std::fs::remove_file(path) {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => {
                    return Err(format!(
                        "engram resident: rank 0 cannot remove the stale table at {}: {err}",
                        path.display()
                    ))
                }
            }
            let _ = std::fs::remove_file(Self::created_marker(path));
            let _ = std::fs::remove_file(Self::created_staging(path));
            // The ready markers are beside the table, and the table path is
            // stable per EP tag rather than per process, so the previous run's
            // markers outlive it. Remove them before the create marker is
            // published: a peer cannot write one before it attaches, and a
            // stale one must never satisfy this run's barrier (the nonce check
            // below makes that true even if this cleanup is skipped).
            for peer in 0..enp {
                let _ = std::fs::remove_file(Self::ready_marker(path, peer));
            }
        }
        // The per-run nonce is what makes the ready markers this run's: rank 0
        // publishes it in the create marker, peers read it back and every rank
        // writes it into its own ready marker.
        let mut nonce = Self::run_nonce();
        let creator_inode = if rank == 0 {
            None
        } else {
            let (inode, published) = Self::wait_for_creator(path, total_bytes, rank, enp)?;
            nonce = published;
            Some(inode)
        };
        let mut table = engram_table::ResidentTable::open(path, total_bytes).map_err(|err| {
            format!(
                "engram resident: rank {rank}/{enp} cannot open the shared table at {} that rank 0 \
                 creates; refusing the private-file fallback: {err}",
                path.display()
            )
        })?;
        if rank == 0 {
            Self::publish_creator(path, total_bytes, enp, &nonce)?;
        }
        // A peer proved the inode before the mapping; repeat the proof after it.
        // If the path now names another inode, this rank would read its own
        // zeros for every peer row -- fail instead of running on a private file.
        if let (Some(expected), Some(got)) = (creator_inode, Self::inode_of(path)) {
            if expected != got {
                return Err(format!(
                    "engram resident: rank {rank}/{enp} mapped inode {got} at {}, but rank 0 \
                     created inode {expected}; the ranks do not share one table",
                    path.display()
                ));
            }
        }
        eprintln!(
            "ENGRAM-LOAD mapped rank={rank}/{enp} bytes={total_bytes} host={:p} inode={}",
            table.host_ptr(),
            Self::inode_text(path)
        );

        let load_started = Instant::now();
        let base = table.host_ptr() as *mut u8;
        for (spec, resident) in specs.iter().zip(layers.iter()) {
            Self::load_shard(resident, &spec.weight, rank, base, resident.weight_offset, ROW_BYTES)?;
            Self::load_shard(resident, &spec.scale, rank, base, resident.scale_offset, SF_ROW_BYTES)?;
            Self::fill_padding(resident, rank, base)?;
        }
        let load_ms = load_started.elapsed().as_secs_f64() * 1e3;
        eprintln!("ENGRAM-LOAD shards-done rank={rank}/{enp} load_ms={load_ms:.1}");

        let wait_started = Instant::now();
        Self::wait_for_peers(path, rank, enp, &nonce)?;
        let wait_ms = wait_started.elapsed().as_secs_f64() * 1e3;
        eprintln!("ENGRAM-LOAD barrier-done rank={rank}/{enp} wait_ms={wait_ms:.1}");

        // Every rank has mapped this inode and written its own windows, so the
        // path is no longer needed. Only rank 0 removes it, and only here: the
        // barrier is what proves all eight mappings are in place, and an earlier
        // or per-rank removal is the bug that split the table.
        if rank == 0 {
            std::fs::remove_file(path).map_err(|err| {
                format!(
                    "engram resident: rank 0 cannot remove the shared table at {} after the load \
                     barrier (all ranks have mapped it): {err}",
                    path.display()
                )
            })?;
            let _ = std::fs::remove_file(Self::created_marker(path));
            eprintln!(
                "ENGRAM-LOAD unlink-done rank=0/{enp} path={} (all ranks mapped the same inode)",
                path.display()
            );
        }

        Self::finish(
            specs, layers, table, rank, enp, path, weight_bytes, scale_bytes, load_ms, wait_ms,
            started,
        )
    }

    /// The padded layout, independent of any file: layer blocks in checkpoint
    /// order, weights first and then scales.
    fn layout(
        specs: &[TableSpec],
        enp: usize,
    ) -> Result<(Vec<ResidentLayer>, usize, usize), String> {
        let tables = specs
            .iter()
            .map(|spec| {
                EngramTable::new(spec.master_rows(), enp)
                    .map_err(|err| format!("layer {}: {err}", spec.layer))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let weight_bytes: usize = tables.iter().map(|t| t.padded_rows() * ROW_BYTES).sum();
        let scale_bytes: usize = tables.iter().map(|t| t.padded_rows() * SF_ROW_BYTES).sum();
        let mut layers = Vec::with_capacity(specs.len());
        let mut weight_offset = 0usize;
        let mut scale_offset = weight_bytes;
        for (spec, table) in specs.iter().zip(tables.iter()) {
            layers.push(ResidentLayer {
                layer: spec.layer,
                weight_offset,
                scale_offset,
                table: table.clone(),
            });
            weight_offset += table.padded_rows() * ROW_BYTES;
            scale_offset += table.padded_rows() * SF_ROW_BYTES;
        }
        Ok((layers, weight_bytes, scale_bytes))
    }

    /// Everything after the bytes are in place: the self-check, the pin and the
    /// report. Shared by the eight-rank load and the single-process test loader.
    #[allow(clippy::too_many_arguments)]
    fn finish(
        specs: Vec<TableSpec>,
        layers: Vec<ResidentLayer>,
        mut table: engram_table::ResidentTable,
        rank: usize,
        enp: usize,
        path: &Path,
        weight_bytes: usize,
        scale_bytes: usize,
        load_ms: f64,
        wait_ms: f64,
        started: Instant,
    ) -> Result<Self, String> {
        let total_bytes = weight_bytes + scale_bytes;
        // The self-check runs before the pin: it goes through the host body of
        // the same C entry the forward uses, so it can compare the real bytes
        // without a device. Doing it before the pin also means a corrupt table is
        // found before any device memory is committed.
        eprintln!("ENGRAM-LOAD selfcheck-begin rank={rank}/{enp} layers={}", layers.len());
        let selfcheck = if self_check_enabled() {
            Some(Self::self_check(&specs, &layers, table.host_ptr() as *mut u8)?)
        } else {
            None
        };
        if let Some(check) = selfcheck.as_ref() {
            // Printed before the pin on purpose: if the registration is what
            // kills the process, the resident-vs-pread evidence is already in
            // the log and the failure point is the next line.
            eprintln!(
                "ENGRAM-SELFCHECK {}",
                serde_json::to_string(check).unwrap_or_else(|_| "{}".to_string())
            );
            eprintln!(
                "ENGRAM-LOAD selfcheck-done rank={rank}/{enp} rows={} layers={}",
                check["rows_checked"],
                check["layers"].as_array().map(|v| v.len()).unwrap_or(0)
            );
        }
        let pin_skipped = no_pin();
        let pin_started = Instant::now();
        if pin_skipped {
            eprintln!("ENGRAM-LOAD pin-skipped rank={rank}/{enp} (DS41F_ENGRAM_NO_PIN=1)");
        } else {
            eprintln!("ENGRAM-LOAD pin-begin rank={rank}/{enp} bytes={total_bytes}");
            table.pin()?;
            eprintln!(
                "ENGRAM-LOAD pin-done rank={rank}/{enp} pinned={} ms={:.1}",
                table.pinned(),
                pin_started.elapsed().as_secs_f64() * 1e3
            );
        }
        let pin_ms = if pin_skipped { 0.0 } else { pin_started.elapsed().as_secs_f64() * 1e3 };
        if cudamem::device_mode() && !table.pinned() {
            return Err(format!(
                "engram resident: this is a device run but {} could not be pinned for the device; \
                 a fetch would fall back to a host copy, which is the per-forward path this item \
                 exists to delete",
                path.display()
            ));
        }
        let total_ms = started.elapsed().as_secs_f64() * 1e3;
        let report = json!({
            "enabled": true,
            "path": path.display().to_string(),
            "bytes": total_bytes,
            "weight_bytes": weight_bytes,
            "scale_bytes": scale_bytes,
            "rank_bytes": total_bytes / enp,
            "rank": rank,
            "enp": enp,
            "rank_rows": layers.iter().map(|l| l.rows_per_rank()).collect::<Vec<_>>(),
            "pinned": table.pinned(),
            "pin_skipped": pin_skipped,
            "device_fetch": table.pinned(),
            "load_ms": load_ms,
            "wait_ms": wait_ms,
            "pin_ms": pin_ms,
            "total_ms": total_ms,
            "layers": layers.iter().map(|l| json!({
                "layer": l.layer,
                "master_rows": l.master_rows(),
                "padded_rows": l.table.padded_rows(),
                "rows_per_rank": l.rows_per_rank(),
                "padding_rows": l.table.padding_rows(),
                "weight_offset": l.weight_offset,
                "scale_offset": l.scale_offset,
            })).collect::<Vec<_>>(),
            "selfcheck": selfcheck,
            "note": "one shared POSIX mapping pinned for the device instead of DeepEP's NCCL-GIN \
                     RDMA: the reference's sharded layout, owner windows and receive regions, the \
                     port's link (the port deliberately links neither NCCL nor DeepJIT)",
        });
        // One slot per resident layer for the fast fetch; empty here, because a
        // receive region only exists once a caller names the row count it wants
        // (`fetch_one`'s `n`), and the load must not guess one.
        let fast = RefCell::new(layers.iter().map(|_| None).collect());
        Ok(Self { table, layers, rank, enp, path: path.to_path_buf(), report, fast })
    }

    /// Loads every rank's windows into one mapping and pins it, in one process.
    ///
    /// This is not a production path: it exists so the boundary tests can build
    /// a real eight-way table small enough to fit in a test and then cross the
    /// owner boundary the device fetch would cross. The load itself is the same
    /// `load_shard` / `fill_padding` pair the eight-rank init runs.
    #[cfg(test)]
    pub fn initialize_all_ranks(
        specs: Vec<TableSpec>,
        enp: usize,
        path: &Path,
    ) -> Result<Self, String> {
        let started = Instant::now();
        let (layers, weight_bytes, scale_bytes) = Self::layout(&specs, enp)?;
        let total_bytes = weight_bytes + scale_bytes;
        let table = engram_table::ResidentTable::open(path, total_bytes)?;
        let load_started = Instant::now();
        let base = table.host_ptr() as *mut u8;
        for rank in 0..enp {
            for (spec, resident) in specs.iter().zip(layers.iter()) {
                Self::load_shard(resident, &spec.weight, rank, base, resident.weight_offset, ROW_BYTES)?;
                Self::load_shard(resident, &spec.scale, rank, base, resident.scale_offset, SF_ROW_BYTES)?;
                Self::fill_padding(resident, rank, base)?;
            }
        }
        let load_ms = load_started.elapsed().as_secs_f64() * 1e3;
        Self::finish(
            specs, layers, table, 0, enp, path, weight_bytes, scale_bytes, load_ms, 0.0, started,
        )
    }

    /// Reads this rank's real rows of one tensor from the checkpoint into its
    /// storage window. The padding past `master_rows` is not in the checkpoint
    /// and is filled by [`Self::fill_padding`].
    fn load_shard(
        resident: &ResidentLayer,
        item: &Item,
        rank: usize,
        base: *mut u8,
        offset: usize,
        row_bytes: usize,
    ) -> Result<(), String> {
        let table = &resident.table;
        let row_start = table
            .row_start(rank)
            .map_err(|err| format!("layer {}: {err}", resident.layer))?;
        let rows = table
            .real_rows(rank)
            .map_err(|err| format!("layer {}: {err}", resident.layer))?;
        if rows == 0 {
            return Ok(());
        }
        let bytes = rows * row_bytes;
        let at = item.data_start + item.begin as u64 + row_start as u64 * row_bytes as u64;
        let file = std::fs::File::open(&item.shard).map_err(|err| {
            format!("layer {}: open {}: {err}", resident.layer, item.shard.display())
        })?;
        // SAFETY: `offset + row_start * row_bytes + bytes` is inside the mapping,
        // which the caller sized from this same table geometry; the slice is live
        // for the read loop and the file supplies exactly its bytes.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(base.add(offset + row_start * row_bytes), bytes)
        };
        let mut done = 0usize;
        while done < bytes {
            let end = (done + LOAD_CHUNK).min(bytes);
            file.read_exact_at(&mut dst[done..end], at + done as u64).map_err(|err| {
                format!(
                    "layer {}: read rows of {} at {} + {}: {err}",
                    resident.layer,
                    item.shard.display(),
                    at + done as u64,
                    row_bytes
                )
            })?;
            done = end;
        }
        Ok(())
    }

    /// Fills this rank's alignment rows: zero weights, unit scales, as the
    /// reference's loader does when the checkpoint does not store them
    /// (`hugging_face/weights.py:379-382`). A unit ue8m0 scale is byte 127.
    fn fill_padding(resident: &ResidentLayer, rank: usize, base: *mut u8) -> Result<(), String> {
        let table = &resident.table;
        let padding = table
            .padding_locals(rank)
            .map_err(|err| format!("layer {}: {err}", resident.layer))?;
        if padding.is_empty() {
            return Ok(());
        }
        let rows_per_rank = table.rows_per_rank();
        let weight_at = resident.weight_offset + (rank * rows_per_rank + padding.start) * ROW_BYTES;
        let scale_at =
            resident.scale_offset + (rank * rows_per_rank + padding.start) * SF_ROW_BYTES;
        // SAFETY: both ranges are inside this rank's windows, which the mapping
        // was sized for.
        unsafe {
            std::ptr::write_bytes(base.add(weight_at), 0, padding.len() * ROW_BYTES);
            std::ptr::write_bytes(base.add(scale_at), 127, padding.len() * SF_ROW_BYTES);
        }
        Ok(())
    }

    /// The marker beside the table that says rank 0 has created and sized the
    /// shared file. It is written after rank 0's own `open` returns and is the
    /// only thing a peer waits for before it opens the path.
    fn created_marker(path: &Path) -> PathBuf {
        let mut name = path.as_os_str().to_owned();
        name.push(".created");
        PathBuf::from(name)
    }

    /// The staging name for [`Self::created_marker`]: the marker is written here
    /// and then renamed, so a peer never reads a half-written marker.
    fn created_staging(path: &Path) -> PathBuf {
        let mut name = path.as_os_str().to_owned();
        name.push(".created.tmp");
        PathBuf::from(name)
    }

    /// The readiness marker of one rank. It is beside the table, whose path is
    /// stable per EP tag, so the file outlives the run that wrote it; the nonce
    /// inside is what says whether it belongs to this launch.
    fn ready_marker(path: &Path, rank: usize) -> PathBuf {
        let mut name = path.as_os_str().to_owned();
        name.push(format!(".ready{rank}"));
        PathBuf::from(name)
    }

    /// This launch's identity: a process id and a nanosecond stamp. Rank 0
    /// publishes it, peers read it back from the create marker, and every rank
    /// writes it into its ready marker, so a marker from a previous run on the
    /// same table path can never satisfy this run's barrier.
    fn run_nonce() -> String {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|elapsed| elapsed.as_nanos())
            .unwrap_or(0);
        format!("{}-{nanos}", std::process::id())
    }

    /// The inode of `path`, or `None` on a platform without it. The eight ranks'
    /// `mapped` lines must all name the same inode; that line is the evidence
    /// this load did not split the table again.
    #[cfg(unix)]
    fn inode_of(path: &Path) -> Option<u64> {
        use std::os::unix::fs::MetadataExt;
        std::fs::metadata(path).ok().map(|info| info.ino())
    }

    #[cfg(not(unix))]
    fn inode_of(_path: &Path) -> Option<u64> {
        None
    }

    fn inode_text(path: &Path) -> String {
        Self::inode_of(path).map(|ino| ino.to_string()).unwrap_or_else(|| "?".to_string())
    }

    fn ready_timeout_s() -> u64 {
        std::env::var("DS41F_ENGRAM_READY_TIMEOUT_S")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(900)
    }

    /// Publishes the table's identity after rank 0's `open` has created and
    /// truncated the file. The rename is the create barrier: the peers block on
    /// this marker, never on a sleep, so nobody can open the path before the
    /// final size exists. The run's nonce travels with it: it is the only thing
    /// that distinguishes this launch's ready markers from a previous run's on
    /// the same, tag-stable table path.
    fn publish_creator(
        path: &Path,
        total_bytes: usize,
        enp: usize,
        nonce: &str,
    ) -> Result<(), String> {
        // A platform without inodes publishes 0; the peers' inode check is then
        // the size-only check, which the C++ open already enforces.
        let inode = Self::inode_of(path).unwrap_or(0);
        let marker = Self::created_marker(path);
        let staging = Self::created_staging(path);
        std::fs::write(&staging, format!("{inode} {total_bytes} {nonce}\n")).map_err(|err| {
            format!(
                "engram resident: rank 0 cannot write the create marker {}: {err}",
                staging.display()
            )
        })?;
        std::fs::rename(&staging, &marker).map_err(|err| {
            format!(
                "engram resident: rank 0 cannot publish the create marker {}: {err}",
                marker.display()
            )
        })?;
        eprintln!(
            "ENGRAM-LOAD created rank=0/{enp} bytes={total_bytes} inode={inode} nonce={nonce} \
             path={}",
            path.display()
        );
        Ok(())
    }

    /// The create barrier for a peer. It waits for rank 0's marker, then proves
    /// it can attach to rank 0's inode with an open that does *not* create: a
    /// missing path or a different inode is a loud failure naming the rank and
    /// the path, never a silent private file. Returns the inode rank 0 created
    /// (so the caller can repeat the proof after the mapping) and the run's
    /// nonce (so the peer's ready marker belongs to this launch).
    fn wait_for_creator(
        path: &Path,
        total_bytes: usize,
        rank: usize,
        enp: usize,
    ) -> Result<(u64, String), String> {
        Self::wait_for_creator_with(path, total_bytes, rank, enp, Self::ready_timeout_s())
    }

    /// [`Self::wait_for_creator`] with the timeout handed in, so a test can prove
    /// that a marker from the previous format is waited out (it is not this
    /// launch's table) without waiting out the production deadline.
    fn wait_for_creator_with(
        path: &Path,
        total_bytes: usize,
        rank: usize,
        enp: usize,
        timeout_s: u64,
    ) -> Result<(u64, String), String> {
        let marker = Self::created_marker(path);
        let deadline = Instant::now() + std::time::Duration::from_secs(timeout_s);
        loop {
            let text = std::fs::read_to_string(&marker).ok();
            if let Some(text) = text.as_deref() {
                let mut fields = text.split_whitespace();
                let inode = fields.next().and_then(|value| value.parse::<u64>().ok());
                let bytes = fields.next().and_then(|value| value.parse::<u64>().ok());
                let nonce = fields.next().map(str::to_string);
                if let (Some(inode), Some(bytes), Some(nonce)) = (inode, bytes, nonce) {
                    if bytes != total_bytes as u64 {
                        return Err(format!(
                            "engram resident: rank {rank}/{enp} found rank 0's table {} at {bytes} \
                             bytes, this rank's geometry is {total_bytes}",
                            path.display()
                        ));
                    }
                    let file = std::fs::OpenOptions::new()
                        .read(true)
                        .write(true)
                        .open(path)
                        .map_err(|err| {
                            format!(
                                "engram resident: rank {rank}/{enp} cannot open the shared table \
                                 {} that rank 0 created: {err}",
                                path.display()
                            )
                        })?;
                    let info = file.metadata().map_err(|err| {
                        format!(
                            "engram resident: rank {rank}/{enp} cannot stat the shared table {} \
                             that rank 0 created: {err}",
                            path.display()
                        )
                    })?;
                    if info.len() != total_bytes as u64 {
                        return Err(format!(
                            "engram resident: rank {rank}/{enp} sees {} bytes at {}, rank 0 \
                             created {total_bytes}",
                            info.len(),
                            path.display()
                        ));
                    }
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::MetadataExt;
                        if info.ino() != inode {
                            return Err(format!(
                                "engram resident: rank {rank}/{enp} opened {} but its inode {} is \
                                 not the inode {inode} rank 0 created; the ranks are not sharing \
                                 one table",
                                path.display(),
                                info.ino()
                            ));
                        }
                    }
                    eprintln!(
                        "ENGRAM-LOAD attach rank={rank}/{enp} inode={inode} nonce={nonce} \
                         bytes={total_bytes} path={}",
                        path.display()
                    );
                    return Ok((inode, nonce));
                }
                // Anything else (an empty staging window, or a marker from the
                // previous format that carries no nonce) is not this launch's
                // table: keep waiting. Rank 0 removes a stale marker before it
                // publishes the new one, so this is a wait, not an error.
            }
            if Instant::now() > deadline {
                let state = match text.as_deref() {
                    Some(text) if !text.trim().is_empty() => format!(
                        "contains {text:?}, which is not an \"<inode> <bytes> <nonce>\" triple (a \
                         marker without a run nonce predates this binary's format)"
                    ),
                    _ => "is absent".to_string(),
                };
                return Err(format!(
                    "engram resident: rank {rank}/{enp} waited {timeout_s}s for rank 0 to create \
                     the shared table {} (marker {} {state}); a rank that cannot attach to rank 0's \
                     table must fail instead of using a private one",
                    path.display(),
                    marker.display()
                ));
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }

    /// A rank must not read a peer's window before the peer has written it. The
    /// marker is a file beside the table, whose path is stable per EP tag rather
    /// than per launch, so the marker's content must be this run's nonce: a file
    /// left by a previous run is not readiness. Waiting for the *file* alone is
    /// the bug that let a rerun pass this barrier at `wait_ms=0.1` and read a
    /// peer's still-unwritten windows in the self-check.
    fn wait_for_peers(path: &Path, rank: usize, enp: usize, nonce: &str) -> Result<(), String> {
        Self::wait_for_peers_with(path, rank, enp, nonce, Self::ready_timeout_s())
    }

    /// [`Self::wait_for_peers`] with the timeout handed in, so a test can prove
    /// the stale-marker refusal without waiting out the production deadline.
    fn wait_for_peers_with(
        path: &Path,
        rank: usize,
        enp: usize,
        nonce: &str,
        timeout_s: u64,
    ) -> Result<(), String> {
        let marker = |r: usize| Self::ready_marker(path, r);
        std::fs::write(marker(rank), nonce)
            .map_err(|err| format!("engram resident: write {}: {err}", marker(rank).display()))?;
        if enp == 1 {
            return Ok(());
        }
        let deadline = Instant::now() + std::time::Duration::from_secs(timeout_s);
        for peer in 0..enp {
            loop {
                let text = std::fs::read_to_string(marker(peer)).ok();
                if text.as_deref().map(str::trim) == Some(nonce) {
                    break;
                }
                if Instant::now() > deadline {
                    let state = match text.as_deref().map(str::trim) {
                        Some(other) => {
                            format!("names another run's nonce {other:?}, this run's is {nonce:?}")
                        }
                        None => format!("is absent, this run's nonce is {nonce:?}"),
                    };
                    return Err(format!(
                        "engram resident: rank {rank} waited {timeout_s}s for rank {peer}'s table \
                         at {}; its ready marker {} {state}. A marker from a previous run does not \
                         prove this run's window was written; the ranks must load the same \
                         geometry in the same launch",
                        path.display(),
                        marker(peer).display()
                    ));
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }
        Ok(())
    }

    /// Load-time boundary evidence on the real geometry. Every row comparison
    /// reads the checkpoint at the *master* offset, not through the resident
    /// windows, so a `row_start` error is caught instead of repeated.
    fn self_check(specs: &[TableSpec], layers: &[ResidentLayer], base: *mut u8) -> Result<Value, String> {
        let mut total_rows = 0usize;
        let mut report_layers = Vec::new();
        for (spec, resident) in specs.iter().zip(layers.iter()) {
            let master_rows = resident.master_rows();
            let rows_per_rank = resident.rows_per_rank();
            let mut rows: Vec<usize> = vec![0];
            let mut boundary_rows = Vec::new();
            for row in [
                rows_per_rank.saturating_sub(1),
                rows_per_rank,
                2 * rows_per_rank - 1,
                2 * rows_per_rank,
            ] {
                if row > 0 && row < master_rows {
                    rows.push(row);
                    boundary_rows.push(row);
                }
            }
            rows.push(master_rows - 1);
            // The real eight-way partition boundaries, named explicitly so the
            // single-rank check crosses them too (enp = 1 has no partition of its
            // own to derive them from): 48,000,799/48,000,800 for layer 1 and
            // 48,002,111/48,002,112 for layer 14.
            for row in [48_000_799usize, 48_000_800, 48_002_111, 48_002_112] {
                if row < master_rows {
                    rows.push(row);
                    boundary_rows.push(row);
                }
            }
            let crossing = Self::page_crossing_row(spec, master_rows);
            if let Some(row) = crossing {
                rows.push(row);
            }
            for i in 0..16usize {
                rows.push(i.wrapping_mul(0x9E37_79B9) % master_rows);
            }
            rows.sort_unstable();
            rows.dedup();
            total_rows += rows.len();

            let weight_file = std::fs::File::open(&spec.weight.shard).map_err(|err| {
                format!("layer {}: self-check open {}: {err}", resident.layer, spec.weight.shard.display())
            })?;
            let scale_file = std::fs::File::open(&spec.scale.shard).map_err(|err| {
                format!("layer {}: self-check open {}: {err}", resident.layer, spec.scale.shard.display())
            })?;
            let mut expected_weight = Vec::with_capacity(rows.len() * ROW_BYTES);
            let mut expected_scale = Vec::with_capacity(rows.len() * SF_ROW_BYTES);
            for &row in &rows {
                let mut weight = vec![0u8; ROW_BYTES];
                let mut scale = vec![0u8; SF_ROW_BYTES];
                weight_file
                    .read_exact_at(
                        &mut weight,
                        spec.weight.data_start + spec.weight.begin as u64 + row as u64 * ROW_BYTES as u64,
                    )
                    .map_err(|err| format!("layer {}: self-check read row {row}: {err}", resident.layer))?;
                scale_file
                    .read_exact_at(
                        &mut scale,
                        spec.scale.data_start + spec.scale.begin as u64 + row as u64 * SF_ROW_BYTES as u64,
                    )
                    .map_err(|err| format!("layer {}: self-check read row {row}: {err}", resident.layer))?;
                expected_weight.extend_from_slice(&weight);
                expected_scale.extend_from_slice(&scale);
            }
            for (index, &row) in rows.iter().enumerate() {
                let at = resident.weight_row_address(base, row)?;
                // SAFETY: the row address is inside the mapping and the row width
                // is the layout's.
                let got = unsafe { std::slice::from_raw_parts(at, ROW_BYTES) };
                let want = &expected_weight[index * ROW_BYTES..(index + 1) * ROW_BYTES];
                if got != want {
                    return Err(format!(
                        "engram resident: layer {} master row {row}: the resident weight bytes are \
                         not the checkpoint's row",
                        resident.layer
                    ));
                }
                let at = resident.scale_row_address(base, row)?;
                // SAFETY: same as above.
                let got = unsafe { std::slice::from_raw_parts(at, SF_ROW_BYTES) };
                let want = &expected_scale[index * SF_ROW_BYTES..(index + 1) * SF_ROW_BYTES];
                if got != want {
                    return Err(format!(
                        "engram resident: layer {} master row {row}: the resident scale bytes are \
                         not the checkpoint's row",
                        resident.layer
                    ));
                }
            }

            // The same rows through the fetch entry, weights and f32 scales.
            let indices: Vec<i32> = rows.iter().map(|&row| row as i32).collect();
            let fetched = Self::fetch_host_one(resident, base, &indices)?;
            if fetched.0 != expected_weight {
                return Err(format!(
                    "engram resident: layer {}: the fetch entry's weight rows are not the \
                     checkpoint's rows",
                    resident.layer
                ));
            }
            let expected_f32 = ue8m0_bytes_to_f32(&expected_scale);
            if fetched.1 != expected_f32 {
                return Err(format!(
                    "engram resident: layer {}: the fetch entry's f32 scales are not the ue8m0 \
                     bytes' powers of two",
                    resident.layer
                ));
            }
            // The first alignment row is refused, by name, for this layer.
            let refusal = Self::fetch_host_one(resident, base, &[master_rows as i32]);
            match refusal {
                Err(message) if message.contains("alignment padding") => {}
                Err(message) => {
                    return Err(format!(
                        "engram resident: layer {}: the first padding row was refused for the \
                         wrong reason: {message}",
                        resident.layer
                    ))
                }
                Ok(_) => {
                    return Err(format!(
                        "engram resident: layer {}: master row {master_rows} (the first padding \
                         row) was fetched instead of refused",
                        resident.layer
                    ))
                }
            }
            report_layers.push(json!({
                "layer": resident.layer,
                "rows_checked": rows.len(),
                "first_row": rows.first().copied(),
                "partition_boundary_rows": boundary_rows,
                "last_master_row": master_rows - 1,
                "page_crossing_row": crossing,
                "first_padding_row": master_rows,
                "first_padding_row_refused": true,
                "fetch_matches": true,
            }));
        }
        Ok(json!({
            "rows_checked": total_rows,
            "layers": report_layers,
        }))
    }

    /// The first row in `[0, min(master_rows, 4096))` whose 256-byte read in the
    /// checkpoint crosses a 4 KiB page. 256 divides the page size, so the
    /// residue cycles through 16 values and a crossing exists unless the tensor
    /// starts exactly on a page boundary.
    fn page_crossing_row(spec: &TableSpec, master_rows: usize) -> Option<usize> {
        let start = spec.weight.data_start + spec.weight.begin as u64;
        (0..master_rows.min(4096)).find(|row| {
            (start + *row as u64 * ROW_BYTES as u64) % 4096 + ROW_BYTES as u64 > 4096
        })
    }

    /// One layer through the CPU fetch entry, returning `(weights, f32 scales)`.
    fn fetch_host_one(
        resident: &ResidentLayer,
        base: *mut u8,
        rows: &[i32],
    ) -> Result<(Vec<u8>, Vec<f32>), String> {
        let mut args = FetchArgs::empty();
        args.num_layers = 1;
        args.num_tokens = 1;
        args.entries_per_token = rows.len() as i32;
        args.indices = rows.as_ptr();
        let mut fetched = vec![0u8; rows.len() * ROW_BYTES];
        let mut scales = vec![0f32; rows.len() * SF_ROW_BYTES];
        let layer = &mut args.layers[0];
        let rows_per_rank = resident.rows_per_rank() as i64;
        for (owner, slot) in layer.weight_window.iter_mut().enumerate() {
            *slot = unsafe {
                base.add(resident.weight_offset + owner * rows_per_rank as usize * ROW_BYTES)
                    as *const core::ffi::c_void
            };
        }
        for (owner, slot) in layer.scale_window.iter_mut().enumerate() {
            *slot = unsafe {
                base.add(resident.scale_offset + owner * rows_per_rank as usize * SF_ROW_BYTES)
                    as *const core::ffi::c_void
            };
        }
        layer.fetched = fetched.as_mut_ptr() as *mut core::ffi::c_void;
        layer.fetched_sf = scales.as_mut_ptr();
        layer.rows_per_rank = rows_per_rank;
        layer.master_rows = resident.master_rows() as i64;
        engram_table::fetch_host(&args)?;
        Ok((fetched, scales))
    }

    /// Whether the mapping is device-visible (false in host builds and when the
    /// pin was skipped).
    pub fn pinned(&self) -> bool {
        self.table.pinned()
    }

    /// The layer's position in the resident table, in checkpoint order.
    pub fn position_of(&self, layer: usize) -> Option<usize> {
        self.layers.iter().position(|entry| entry.layer == layer)
    }

    pub fn layers(&self) -> &[ResidentLayer] {
        &self.layers
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn enp(&self) -> usize {
        self.enp
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn report(&self) -> &Value {
        &self.report
    }

    /// One fetch for every resident layer, into the caller's per-layer receive
    /// regions: the prefill forward's one-shot entry.
    ///
    /// `indices` holds `layers.len() * n * entries_per_token` i32 in resident
    /// layer order; each `fetched[i]` / `fetched_sf[i]` is one layer's region,
    /// so the two slices must have exactly one entry per resident layer. A
    /// caller that serves one layer (decode's `e2_engram_fetch`) uses
    /// [`Self::fetch_one`], which names its layer, rather than handing this
    /// entry a partial set. Device build: one kernel over all layers. Host
    /// build: the CPU body. The caller has already validated every index
    /// against `master_rows` (the fetch entry repeats the bound, but it is not
    /// the only guard).
    pub fn fetch(
        &self,
        indices: &Buffer,
        n: usize,
        fetched: &mut [Buffer],
        fetched_sf: &mut [Buffer],
    ) -> Result<(), String> {
        if fetched.len() != self.layers.len() || fetched_sf.len() != self.layers.len() {
            return Err(format!(
                "engram fetch: {} resident layers but {} weight and {} scale regions; this entry \
                 is the all-layer prefill fetch and needs one region per layer (use fetch_one for \
                 a single layer)",
                self.layers.len(),
                fetched.len(),
                fetched_sf.len()
            ));
        }
        let entries = n * crate::engram_tables::ENTRIES_PER_TOKEN;
        let expected_indices = self.layers.len() * entries * 4;
        if indices.bytes_len() != expected_indices {
            return Err(format!(
                "engram fetch: the index buffer is {} bytes, expected {expected_indices} \
                 ({} layers x {entries} entries)",
                indices.bytes_len(),
                self.layers.len()
            ));
        }
        let device = cudamem::device_mode();
        if device {
            if !self.table.pinned() {
                return Err("engram fetch: the resident table is not pinned for the device".to_string());
            }
            if !indices.is_device() {
                return Err("engram fetch: the index buffer is host memory in a device run".to_string());
            }
        }
        let mut args = FetchArgs::empty();
        args.indices = indices.tensor.data as *const i32;
        args.num_layers = self.layers.len() as i32;
        args.num_tokens = n as i32;
        args.entries_per_token = crate::engram_tables::ENTRIES_PER_TOKEN as i32;
        let base = self.table.fetch_base() as *mut u8;
        for (position, layer) in self.layers.iter().enumerate() {
            let weight_at = fetched[position].bytes_len();
            let sf_at = fetched_sf[position].bytes_len();
            if weight_at != entries * ROW_BYTES || sf_at != entries * SF_ROW_BYTES * 4 {
                return Err(format!(
                    "engram fetch: layer {} regions are {weight_at} + {sf_at} bytes, expected \
                     {} + {}",
                    layer.layer,
                    entries * ROW_BYTES,
                    entries * SF_ROW_BYTES * 4
                ));
            }
            if device && (!fetched[position].is_device() || !fetched_sf[position].is_device()) {
                return Err(format!(
                    "engram fetch: layer {}'s receive region is host memory in a device run",
                    layer.layer
                ));
            }
            let spec = &mut args.layers[position];
            for owner in 0..self.enp {
                spec.weight_window[owner] = unsafe {
                    base.add(layer.weight_offset + owner * layer.rows_per_rank() * ROW_BYTES)
                        as *const core::ffi::c_void
                };
                spec.scale_window[owner] = unsafe {
                    base.add(layer.scale_offset + owner * layer.rows_per_rank() * SF_ROW_BYTES)
                        as *const core::ffi::c_void
                };
            }
            spec.fetched = fetched[position].tensor.data;
            spec.fetched_sf = fetched_sf[position].tensor.data as *mut f32;
            spec.rows_per_rank = layer.rows_per_rank() as i64;
            spec.master_rows = layer.master_rows() as i64;
        }
        // The prefill's one fetch is issued before layer 0 and consumed by
        // layers 1 and 14, so it is ordered against the step's copies and
        // kernels by the same stream the rest of the step names. The switch
        // keeps the delivered call (no stream = the legacy default) intact.
        let stream = if fetch_fast() { fetch_launch_stream()? } else { core::ptr::null_mut() };
        // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
        unsafe { engram_table::fetch(&args, stream) }
    }

    /// One layer's fetch, named by the caller: the decode hook's entry.
    ///
    /// Uploads one step's row index into the layer's standing fetch region.
    ///
    /// e1 hashes the token's n-gram window on the host and e2 hands the rows to
    /// this module's fetch; that upload is the step's input, and the destination
    /// is the layer's run-lifetime buffer (a fresh destination per step would be a
    /// page a capture's plan cannot record). Both the eager fetch and the replay
    /// arm's restage call this one statement, so a replayed step fetches its own
    /// rows instead of the capture step's.
    ///
    /// The slot is created on first use, which is the warm-up step, never a
    /// capture (a capture cannot allocate).
    pub(crate) fn stage_index_rows(
        &self,
        layer: usize,
        rows: &[i32],
        n: usize,
    ) -> Result<(), String> {
        let position = self
            .position_of(layer)
            .ok_or_else(|| format!("engram resident: layer {layer} does not mount the hook"))?;
        let entries_per_token = crate::engram_tables::ENTRIES_PER_TOKEN;
        if rows.len() != n * entries_per_token {
            return Err(format!(
                "engram fetch: layer {layer} has {} rows, expected {}",
                rows.len(),
                n * entries_per_token
            ));
        }
        let master_rows = self.layers[position].master_rows();
        if let Some(&row) = rows.iter().find(|row| **row < 0 || **row as usize >= master_rows) {
            return Err(format!(
                "engram fetch: layer {layer} row {row} is outside the {master_rows}-row table \
                 (rows [{master_rows}, ...) are alignment padding and not data)"
            ));
        }
        let mut index_bytes = Vec::with_capacity(rows.len() * 4);
        for row in rows {
            index_bytes.extend_from_slice(&row.to_le_bytes());
        }
        let entries = rows.len();
        let mut cache = self.fast.borrow_mut();
        let slot = cache
            .get_mut(position)
            .ok_or_else(|| format!("engram resident: no fast slot for layer {layer}"))?;
        if !matches!(slot.as_ref(), Some(regions) if regions.entries == entries) {
            *slot = Some(FastRegions::new(n, entries_per_token));
        }
        let regions = slot.as_mut().expect("the slot was just filled");
        regions.indices.upload(&index_bytes)
    }

    /// Used when a forward reaches `e2_engram_fetch` without a prefetch (the
    /// decode walk and the step-level tests take this path). The request carries
    /// `num_layers = 1`: the layer's own windows, its own `master_rows`, and
    /// `rows` as `[1, n, entries_per_token]`. It does not go through
    /// [`Self::fetch`], whose contract is one receive region per resident layer
    /// for the prefill's all-layer call; a decode step has only the current
    /// layer's rows and must not have to invent another layer's index set or
    /// region to satisfy that guard.
    ///
    /// The decode walk calls this once per Engram layer per token with no
    /// prefetch ahead of it (`model40::prefetch_engram` is the prefill's, and
    /// `model40::engram_step`'s e2 arm takes this branch when no receive region
    /// was prefetched), so everything here is per-token work. [`ENV_FETCH_FAST`]
    /// hoists the allocations out of that call and names the forward's stream;
    /// the default keeps the delivered call exactly as it was.
    pub fn fetch_one(
        &self,
        layer: usize,
        rows: &[i32],
        n: usize,
    ) -> Result<(Buffer, Buffer), String> {
        self.fetch_one_with(layer, rows, n, fetch_fast())
    }

    /// [`Self::fetch_one`] with the switch named, so a test can drive both paths
    /// in one process.
    ///
    /// `fast` reuses the layer's index buffer and receive regions
    /// ([`FastRegions`]) and launches on the forward's stream. Both paths build
    /// the same request from the same windows and the same validated rows, so
    /// the bytes the kernel writes are the same bytes: the kernel writes every
    /// slot of the span (the bound check above is what makes the in-kernel
    /// bound unreachable) and all eight scale columns of every slot, which is
    /// why the reused region needs no `zeros` before the launch.
    fn fetch_one_with(
        &self,
        layer: usize,
        rows: &[i32],
        n: usize,
        fast: bool,
    ) -> Result<(Buffer, Buffer), String> {
        let position = self
            .position_of(layer)
            .ok_or_else(|| format!("engram resident: layer {layer} does not mount the hook"))?;
        let entries_per_token = crate::engram_tables::ENTRIES_PER_TOKEN;
        if rows.len() != n * entries_per_token {
            return Err(format!(
                "engram fetch: layer {layer} has {} rows, expected {}",
                rows.len(),
                n * entries_per_token
            ));
        }
        let resident = &self.layers[position];
        let master_rows = resident.master_rows();
        if let Some(&row) = rows.iter().find(|row| **row < 0 || **row as usize >= master_rows) {
            return Err(format!(
                "engram fetch: layer {layer} row {row} is outside the {master_rows}-row table \
                 (rows [{master_rows}, ...) are alignment padding and not data)"
            ));
        }
        let entries = rows.len();
        let mut index_bytes = Vec::with_capacity(entries * 4);
        for row in rows {
            index_bytes.extend_from_slice(&row.to_le_bytes());
        }
        let device = cudamem::device_mode();
        if device && !self.table.pinned() {
            return Err("engram fetch: the resident table is not pinned for the device".to_string());
        }
        if fast {
            // The request is the same 4 bytes per row the fresh path uploads;
            // the destination is the layer's standing index buffer instead of a
            // new one, and the upload lives in one helper so the replay arm's
            // restage can write the same page (WP5-h).
            self.stage_index_rows(layer, rows, n)?;
            let mut cache = self.fast.borrow_mut();
            let slot = cache
                .get_mut(position)
                .ok_or_else(|| format!("engram resident: no fast slot for layer {layer}"))?;
            let regions = slot.as_mut().expect("the slot was just filled");
            if device
                && (!regions.indices.is_device()
                    || !regions.fetched.is_device()
                    || !regions.fetched_sf.is_device())
            {
                return Err(format!(
                    "engram fetch: layer {layer}'s cached fetch buffers are host memory in a \
                     device run"
                ));
            }
            let args = self.one_layer_args(
                resident,
                regions.indices.tensor.data as *const i32,
                regions.fetched.tensor.data,
                regions.fetched_sf.tensor.data as *mut f32,
                n,
            );
            // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
            unsafe { engram_table::fetch(&args, fetch_launch_stream()?) }?;
            // Non-owning handles over the standing regions: the consumer reads
            // them this step, and the step's device synchronisation is what
            // makes the next token's write safe.
            return Ok((
                Buffer::borrowed(&regions.fetched),
                Buffer::borrowed(&regions.fetched_sf),
            ));
        }
        let indices =
            Buffer::from_bytes(&[1, n, entries_per_token], ds41f_sys::abi::dtype::I32, index_bytes);
        let fetched = Buffer::zeros(&[entries, ROW_BYTES], ds41f_sys::abi::dtype::FP8_E4M3);
        let fetched_sf = Buffer::zeros(&[entries, SF_ROW_BYTES], ds41f_sys::abi::dtype::F32);
        // The same shape and pointer-class rules the all-layer entry applies,
        // for the one region this call owns.
        if device {
            if !indices.is_device() {
                return Err("engram fetch: the index buffer is host memory in a device run".to_string());
            }
            if !fetched.is_device() || !fetched_sf.is_device() {
                return Err(format!(
                    "engram fetch: layer {layer}'s receive region is host memory in a device run"
                ));
            }
        }
        let args = self.one_layer_args(
            resident,
            indices.tensor.data as *const i32,
            fetched.tensor.data,
            fetched_sf.tensor.data as *mut f32,
            n,
        );
        // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
        unsafe { engram_table::fetch(&args, core::ptr::null_mut()) }?;
        Ok((fetched, fetched_sf))
    }

    /// The one-layer request both paths build: the layer's owner windows from
    /// the mapping's base, the caller's index pointer and receive regions.
    ///
    /// Factored out so the fast path cannot disagree with the delivered path
    /// about a window, a row count or the receive pointers; only the buffers
    /// the pointers come from differ.
    fn one_layer_args(
        &self,
        resident: &ResidentLayer,
        indices: *const i32,
        fetched: *mut core::ffi::c_void,
        fetched_sf: *mut f32,
        n: usize,
    ) -> FetchArgs {
        let mut args = FetchArgs::empty();
        args.indices = indices;
        args.num_layers = 1;
        args.num_tokens = n as i32;
        args.entries_per_token = crate::engram_tables::ENTRIES_PER_TOKEN as i32;
        let base = self.table.fetch_base() as *mut u8;
        let spec = &mut args.layers[0];
        for owner in 0..self.enp {
            spec.weight_window[owner] = unsafe {
                base.add(resident.weight_offset + owner * resident.rows_per_rank() * ROW_BYTES)
                    as *const core::ffi::c_void
            };
            spec.scale_window[owner] = unsafe {
                base.add(resident.scale_offset + owner * resident.rows_per_rank() * SF_ROW_BYTES)
                    as *const core::ffi::c_void
            };
        }
        spec.fetched = fetched;
        spec.fetched_sf = fetched_sf;
        spec.rows_per_rank = resident.rows_per_rank() as i64;
        spec.master_rows = resident.master_rows() as i64;
        args
    }
}

/// One forward's prefetched rows and receive regions.
///
/// The reference's `EngramRuntime.fetch` returns one hook per layer
/// (`engram.py:214-219`); this is the same hand-off without closures: the index
/// tensor for every layer, plus one receive region per layer that the layer's
/// `e2_engram_fetch` takes. `indices` stays alive after the regions are taken
/// because the fetch kernel reads it asynchronously.
pub struct EngramPrefetch {
    layers: Vec<usize>,
    pub indices: Buffer,
    pub n: usize,
    fetched: Vec<Option<Buffer>>,
    fetched_sf: Vec<Option<Buffer>>,
}

impl EngramPrefetch {
    /// The resident position of `layer`, if this prefetch covers it.
    pub fn position_of(&self, layer: usize) -> Option<usize> {
        self.layers.iter().position(|entry| *entry == layer)
    }

    /// Whether this layer's receive region has not been handed out yet.
    pub fn has_receive(&self, position: usize) -> bool {
        self.fetched.get(position).is_some_and(|slot| slot.is_some())
    }

    /// Takes one layer's receive region. A region is handed out once; a second
    /// call for the same layer returns `None` instead of the buffer a previous
    /// consumer already owns.
    pub fn take_receive(&mut self, position: usize) -> Option<(Buffer, Buffer)> {
        let fetched = self.fetched.get_mut(position)?.take()?;
        let fetched_sf = self.fetched_sf.get_mut(position)?.take()?;
        Some((fetched, fetched_sf))
    }

    /// The layers this prefetch covers, in resident order.
    pub fn layers(&self) -> &[usize] {
        &self.layers
    }
}

/// The prefill buffer-cache role for the fetch's index table
/// (`EngramResident::prefetch`, `[layers, entries]` i32).
///
/// Served by `DS41F_PREFILL_BUFFER_ROLES` alone (`crate::decbuf::prefill_selected`),
/// like the other prefill roles, and not a decode name. `entries` is
/// `n * ENTRIES_PER_TOKEN`, so the shape is constant at the 512-token prefill.
pub(crate) const ENGRAM_PREFETCH_INDICES_ROLE: &str = "engram.prefetch_indices";

// ---------------------------------------------------------------------------
// The fetch receive regions, one role per resident layer
// ---------------------------------------------------------------------------
//
// The two regions are live together: both layers' rows are fetched by one call
// and each layer takes its own region afterwards. A shared role would hand the
// second layer the first layer's rows, so the names are built from the layer id
// and leaked once per process. The fetch kernel writes every slot of every
// region (`w6_engram_fetch_cuda.cu:63-87`: slot < entries, and `prefetch`
// validates every index against `master_rows` first), so the fate is
// `Overwritten`. The shape is `[n * ENTRIES_PER_TOKEN, ...]`, constant at the
// 512-token prefill, so no capacity is needed.

/// The number of layer ids a leaked per-layer table covers.
const FETCH_ROLE_TABLE: usize = 64;

/// The `(weight, scale)` fetch-region roles for `layer`.
///
/// The names are `engram.fetched.{layer}` and `engram.fetched_sf.{layer}`; neither
/// is a decode role (the decode fast path's standing regions are owned by the
/// weights, not by this cache). The table is built on first use and leaked, so a
/// hand-out path keeps `&'static str` and allocates nothing per call.
pub(crate) fn engram_fetch_roles(layer: usize) -> (&'static str, &'static str) {
    assert!(
        layer < FETCH_ROLE_TABLE,
        "engram fetch role: layer {layer} is outside the {FETCH_ROLE_TABLE}-entry table"
    );
    static ROLES: std::sync::OnceLock<Vec<(&'static str, &'static str)>> =
        std::sync::OnceLock::new();
    let roles = ROLES.get_or_init(|| {
        (0..FETCH_ROLE_TABLE)
            .map(|index| {
                let weight =
                    Box::leak(format!("engram.fetched.{index}").into_boxed_str()) as &'static str;
                let scale = Box::leak(format!("engram.fetched_sf.{index}").into_boxed_str())
                    as &'static str;
                (weight, scale)
            })
            .collect()
    });
    roles[layer]
}

/// The selected fetch roles for `layer`, or `(None, None)` when the prefill list
/// does not name them.
///
/// The empty-list check runs before [`engram_fetch_roles`], so a decode run's
/// prompt forward with no prefill roles does not build the leaked table.
fn selected_engram_fetch_roles(layer: usize) -> (Option<&'static str>, Option<&'static str>) {
    if !crate::decbuf::prefill_any_named() {
        return (None, None);
    }
    let (weight, scale) = engram_fetch_roles(layer);
    (
        crate::decbuf::prefill_selected(weight).then_some(weight),
        crate::decbuf::prefill_selected(scale).then_some(scale),
    )
}

impl EngramResident {
    /// Computes both layers' rows and issues the one fetch.
    ///
    /// `rows[i]` is layer `i`'s `n * entries_per_token` master rows, in resident
    /// order. Every row is checked against its layer's `master_rows` before the
    /// index buffer is built, so the fetch entry never sees an alignment row.
    pub fn prefetch(&self, n: usize, rows: &[Vec<i32>]) -> Result<EngramPrefetch, String> {
        if rows.len() != self.layers.len() {
            return Err(format!(
                "engram prefetch: {} row sets for {} resident layers",
                rows.len(),
                self.layers.len()
            ));
        }
        let entries = n * crate::engram_tables::ENTRIES_PER_TOKEN;
        let mut index_bytes = Vec::with_capacity(self.layers.len() * entries * 4);
        for (position, layer_rows) in rows.iter().enumerate() {
            let resident = &self.layers[position];
            if layer_rows.len() != entries {
                return Err(format!(
                    "engram prefetch: layer {} has {} rows, expected {entries}",
                    resident.layer,
                    layer_rows.len()
                ));
            }
            if let Some(&row) = layer_rows
                .iter()
                .find(|row| **row < 0 || **row as usize >= resident.master_rows())
            {
                return Err(format!(
                    "engram prefetch: layer {} row {row} is outside the {}-row table",
                    resident.layer,
                    resident.master_rows()
                ));
            }
            for row in layer_rows {
                index_bytes.extend_from_slice(&row.to_le_bytes());
            }
        }
        // `layers * entries * 4` bytes for the `[layers, entries]` i32 descriptor:
        // the upload writes every word of it, and the reader is the fetch entry
        // this function calls next (`self.fetch(&indices, ..)`). The buffer stays
        // alive after the receive regions are taken because that kernel reads it
        // asynchronously; a cached block outlives the forward, so a later upload
        // into it is ordered behind that read like any other.
        let indices = if crate::decbuf::prefill_selected(ENGRAM_PREFETCH_INDICES_ROLE) {
            crate::decbuf::uploaded(
                ENGRAM_PREFETCH_INDICES_ROLE,
                &[self.layers.len(), entries],
                ds41f_sys::abi::dtype::I32,
                index_bytes,
            )
        } else {
            Buffer::from_bytes(
                &[self.layers.len(), entries],
                ds41f_sys::abi::dtype::I32,
                index_bytes,
            )
        };
        let mut fetched = Vec::with_capacity(self.layers.len());
        let mut fetched_sf = Vec::with_capacity(self.layers.len());
        for position in 0..self.layers.len() {
            let (weight_role, scale_role) =
                selected_engram_fetch_roles(self.layers[position].layer);
            fetched.push(match weight_role {
                Some(role) => crate::decbuf::buffer(
                    role,
                    &[entries, ROW_BYTES],
                    ds41f_sys::abi::dtype::FP8_E4M3,
                    crate::decbuf::Fate::Overwritten,
                ),
                None => Buffer::zeros(
                    &[entries, ROW_BYTES],
                    ds41f_sys::abi::dtype::FP8_E4M3,
                ),
            });
            fetched_sf.push(match scale_role {
                Some(role) => crate::decbuf::buffer(
                    role,
                    &[entries, SF_ROW_BYTES],
                    ds41f_sys::abi::dtype::F32,
                    crate::decbuf::Fate::Overwritten,
                ),
                None => Buffer::zeros(
                    &[entries, SF_ROW_BYTES],
                    ds41f_sys::abi::dtype::F32,
                ),
            });
        }
        self.fetch(&indices, n, &mut fetched, &mut fetched_sf)?;
        Ok(EngramPrefetch {
            layers: self.layers.iter().map(|layer| layer.layer).collect(),
            indices,
            n,
            fetched: fetched.into_iter().map(Some).collect(),
            fetched_sf: fetched_sf.into_iter().map(Some).collect(),
        })
    }

    /// One synchronous fetch with all-zero indices at `n` tokens: the device
    /// fetch's cost with no layer around it, measured once at load.
    ///
    /// Every index is 0, so the reads land in the first row of each owner's
    /// window: the traffic is the same shape as a forward's (one 256 B read and
    /// one 8 B read per entry) but the addresses are the worst case for cache
    /// locality, not the best. The number is an upper bound, and the report says
    /// so.
    pub fn warmup_fetch_ms(&self, n: usize) -> Result<f64, String> {
        let entries = n * crate::engram_tables::ENTRIES_PER_TOKEN;
        let mut index_bytes = Vec::with_capacity(self.layers.len() * entries * 4);
        for _ in 0..self.layers.len() * entries {
            index_bytes.extend_from_slice(&0i32.to_le_bytes());
        }
        let indices = Buffer::from_bytes(
            &[self.layers.len(), entries],
            ds41f_sys::abi::dtype::I32,
            index_bytes,
        );
        let mut fetched = Vec::with_capacity(self.layers.len());
        let mut fetched_sf = Vec::with_capacity(self.layers.len());
        for _ in 0..self.layers.len() {
            fetched.push(Buffer::zeros(
                &[entries, ROW_BYTES],
                ds41f_sys::abi::dtype::FP8_E4M3,
            ));
            fetched_sf.push(Buffer::zeros(&[entries, SF_ROW_BYTES], ds41f_sys::abi::dtype::F32));
        }
        let started = Instant::now();
        self.fetch(&indices, n, &mut fetched, &mut fetched_sf)?;
        cudamem::device_sync()?;
        Ok(started.elapsed().as_secs_f64() * 1e3)
    }
}

fn self_check_enabled() -> bool {
    match std::env::var("DS41F_ENGRAM_SELFCHECK") {
        Ok(value) => !(value == "0" || value.eq_ignore_ascii_case("false")),
        Err(_) => true,
    }
}

/// `DS41F_ENGRAM_NO_PIN=1` skips the device registration. A diagnostic switch,
/// not a mode: the forward's fetch refuses an unpinned table, so the only useful
/// caller is the load-only self-check on a machine whose registration is suspect.
pub fn no_pin() -> bool {
    std::env::var("DS41F_ENGRAM_NO_PIN").is_ok_and(|value| value == "1")
}

/// `DS41F_ENGRAM_LOAD_ONLY=1` prints the resident report and stops before the
/// forward. It is the single-rank correctness check: the report's self-check is
/// the resident fetch against direct preads of the checkpoint, including the
/// real partition boundaries, so it answers the row question without a device run's
/// worth of forward.
pub fn load_only() -> bool {
    std::env::var("DS41F_ENGRAM_LOAD_ONLY").is_ok_and(|value| value == "1")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layer0::Weights;

    /// One weight row whose first eight bytes are the layer and row, so a row
    /// read from the wrong layer or the wrong owner is visible in its first
    /// byte; the rest mixes both.
    fn weight_row(layer: usize, row: usize) -> Vec<u8> {
        (0..ROW_BYTES)
            .map(|column| {
                if column < 8 {
                    return if column < 4 { (row >> (8 * column)) as u8 } else { (layer >> (8 * (column - 4))) as u8 };
                }
                let mut value = (row as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ (layer as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)
                    ^ (column as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
                value ^= value >> 29;
                value = value.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                value ^= value >> 32;
                value as u8
            })
            .collect()
    }

    /// One scale row: eight ue8m0 bytes that depend on layer and row. Kept away
    /// from 0xff, which is NaN rather than a power of two.
    fn scale_row(layer: usize, row: usize) -> Vec<u8> {
        (0..SF_ROW_BYTES)
            .map(|column| ((layer * 7 + row * 3 + column) % 200 + 20) as u8)
            .collect()
    }

    /// Writes a two-layer shard in the checkpoint's own layout and returns its
    /// tensor start (the safetensors header length plus eight).
    fn write_shard(dir: &Path, layers: &[(usize, usize)]) -> u64 {
        let mut header = String::from("{");
        let mut offset = 0u64;
        let mut payload = Vec::new();
        for (layer, rows) in layers {
            for (kind, dtype, width) in
                [("weight", "F8_E4M3", ROW_BYTES), ("scale", "F8_E8M0", SF_ROW_BYTES)]
            {
                if header.len() > 1 {
                    header.push(',');
                }
                let bytes = rows * width;
                header.push_str(&format!(
                    "\"layers.{layer}.engram.embed.{kind}\":{{\"dtype\":\"{dtype}\",\
                     \"shape\":[{rows},{width}],\"data_offsets\":[{offset},{}]}}",
                    offset + bytes as u64
                ));
                offset += bytes as u64;
            }
            for row in 0..*rows {
                payload.extend_from_slice(&weight_row(*layer, row));
            }
            for row in 0..*rows {
                payload.extend_from_slice(&scale_row(*layer, row));
            }
        }
        header.push('}');
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&payload);
        std::fs::write(dir.join("model.safetensors"), &bytes).expect("write fixture");
        8 + header.len() as u64
    }

    fn specs_for(dir: &Path, layers: &[(usize, usize)]) -> Vec<TableSpec> {
        let mut weights = Weights::open_engram(
            dir,
            layers.iter().map(|(layer, _)| *layer).max().unwrap_or(0) + 1,
            layers.iter().map(|(layer, _)| *layer).collect(),
        )
        .expect("plan");
        layers
            .iter()
            .map(|(layer, _)| {
                let weight = weights
                    .payload(&format!("layers.{layer}.engram.embed.weight"))
                    .expect("weight payload");
                let scale = weights
                    .payload(&format!("layers.{layer}.engram.embed.scale"))
                    .expect("scale payload");
                TableSpec::new(*layer, weight, scale).expect("table spec")
            })
            .collect()
    }

    struct Fixture {
        dir: PathBuf,
        table: PathBuf,
        layers: Vec<(usize, usize)>,
        data_start: u64,
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.table);
            for rank in 0..engram_table::MAX_RANKS {
                let mut ready = self.table.as_os_str().to_owned();
                ready.push(format!(".ready{rank}"));
                let _ = std::fs::remove_file(PathBuf::from(ready));
            }
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn fixture(name: &str, layers: &[(usize, usize)]) -> Fixture {
        let dir = std::env::temp_dir().join(format!(
            "ds41f-resident-{}-{}-{}",
            name,
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let data_start = write_shard(&dir, layers);
        let table = dir.join("resident.bin");
        Fixture { dir, table, layers: layers.to_vec(), data_start }
    }

    /// The page, table and owner boundaries, crossed on a table small enough to
    /// build in a test. Both layers are present and have different row counts, so
    /// a single-layer or single-padding assumption fails.
    #[test]
    fn the_resident_fetch_crosses_the_page_table_and_owner_boundaries() {
        let fixture = fixture("boundaries", &[(1, 1000), (14, 1100)]);
        assert_eq!(fixture.layers, vec![(1, 1000), (14, 1100)]);
        // The fixture starts at 404 (two layers of two tensors), which leaves a
        // crossing in every sixteen rows: (404 + 14*256) % 4096 + 256 > 4096.
        assert_eq!(fixture.data_start, 404);
        let specs = specs_for(&fixture.dir, &fixture.layers);
        for spec in &specs {
            let layer = spec.layer;
            let crossing = EngramResident::page_crossing_row(spec, spec.master_rows())
                .expect("a crossing row in this fixture");
            let expected = (0..spec.master_rows())
                .find(|row| {
                    (spec.weight.data_start
                        + spec.weight.begin as u64
                        + *row as u64 * ROW_BYTES as u64)
                        % 4096
                        + ROW_BYTES as u64
                        > 4096
                })
                .expect("the fixture crosses a page");
            assert_eq!(crossing, expected, "layer {layer}");
        }
        let resident = EngramResident::initialize_all_ranks(specs.clone(), 8, &fixture.table)
            .expect("resident table");
        assert_eq!(resident.enp(), 8);
        for (position, spec) in specs.iter().enumerate() {
            let layer = spec.layer;
            let table = &resident.layers()[position].table;
            assert_eq!(table.rows_per_rank(), if layer == 1 { 128 } else { 160 });
            let master_rows = spec.master_rows();
            let crossing = EngramResident::page_crossing_row(spec, master_rows).unwrap();
            let mut rows = vec![
                0usize,
                1,
                table.rows_per_rank() - 1,
                table.rows_per_rank(),
                2 * table.rows_per_rank() - 1,
                2 * table.rows_per_rank(),
                master_rows - 1,
                crossing,
            ];
            rows.sort_unstable();
            rows.dedup();
            let indices: Vec<i32> = rows.iter().map(|row| *row as i32).collect();
            let base = resident.table.host_ptr() as *mut u8;
            let (fetched, scales) =
                EngramResident::fetch_host_one(&resident.layers()[position], base, &indices)
                    .expect("fetch");
            for (slot, row) in rows.iter().enumerate() {
                assert_eq!(
                    &fetched[slot * ROW_BYTES..(slot + 1) * ROW_BYTES],
                    weight_row(layer, *row).as_slice(),
                    "layer {layer} master {row} weight through the owner window"
                );
                let expected = ue8m0_bytes_to_f32(&scale_row(layer, *row));
                assert_eq!(
                    &scales[slot * SF_ROW_BYTES..(slot + 1) * SF_ROW_BYTES],
                    expected.as_slice(),
                    "layer {layer} master {row} scale through the owner window"
                );
            }
            // The first padding row is not data: the fetch refuses it by name.
            let err = EngramResident::fetch_host_one(
                &resident.layers()[position],
                base,
                &[master_rows as i32],
            )
            .unwrap_err();
            assert!(err.contains("alignment padding"), "{err}");
            // The last master row is readable and the padding's stored bytes are
            // the reference's zero weights and unit scales.
            let last = &resident.layers()[position];
            let at = last.weight_row_address(base, master_rows - 1).unwrap();
            assert_eq!(unsafe { std::slice::from_raw_parts(at, ROW_BYTES) }, weight_row(layer, master_rows - 1).as_slice());
            if table.padding_rows() > 0 {
                let padding = table.padding_locals(7).unwrap();
                assert!(!padding.is_empty(), "layer {layer} must have padding on rank 7");
                let at = unsafe {
                    base.add(last.weight_offset + (7 * table.rows_per_rank() + padding.start) * ROW_BYTES)
                };
                assert!(unsafe { std::slice::from_raw_parts(at, padding.len() * ROW_BYTES) }
                    .iter()
                    .all(|byte| *byte == 0), "layer {layer}: padding weights are not zero");
            }
        }
    }

    /// The per-layer receive region: one fetch for both layers must put layer 1's
    /// rows in layer 1's region and layer 14's in layer 14's. A shared offset or
    /// a swapped destination fails here even though each layer's bytes are right.
    #[test]
    fn one_fetch_fills_one_receive_region_per_layer() {
        let fixture = fixture("regions", &[(1, 1000), (14, 1100)]);
        let specs = specs_for(&fixture.dir, &fixture.layers);
        let resident = EngramResident::initialize_all_ranks(specs, 8, &fixture.table)
            .expect("resident table");
        let entries = crate::engram_tables::ENTRIES_PER_TOKEN;
        let rows: Vec<Vec<i32>> = resident
            .layers()
            .iter()
            .map(|layer| {
                (0..entries)
                    .map(|i| ((i * 37 + layer.layer * 11) % layer.master_rows()) as i32)
                    .collect()
            })
            .collect();
        let mut prefetch = resident.prefetch(1, &rows).expect("prefetch");
        let mut regions = Vec::new();
        for position in 0..resident.layers().len() {
            let (fetched, scales) = prefetch
                .take_receive(position)
                .expect("one region per layer");
            regions.push((fetched, scales));
        }
        assert!(!prefetch.has_receive(0), "a handed-out region must read as consumed");
        assert!(
            prefetch.take_receive(0).is_none(),
            "a receive region must be handed out once"
        );
        for (position, (fetched, scales)) in regions.iter().enumerate() {
            let layer = resident.layers()[position].layer;
            let weight = fetched.read().expect("read region");
            let scale = scales.f32().expect("read scale region");
            for (slot, row) in rows[position].iter().enumerate() {
                assert_eq!(
                    &weight[slot * ROW_BYTES..(slot + 1) * ROW_BYTES],
                    weight_row(layer, *row as usize).as_slice(),
                    "layer {layer} slot {slot}"
                );
                let expected = ue8m0_bytes_to_f32(&scale_row(layer, *row as usize));
                assert_eq!(
                    &scale[slot * SF_ROW_BYTES..(slot + 1) * SF_ROW_BYTES],
                    expected.as_slice(),
                    "layer {layer} slot {slot} scale"
                );
            }
        }
    }

    /// The decode entry names its layer: a two-layer table serves one layer's
    /// fetch without a second index set or receive region. The one-layer
    /// request used to go through the all-layer `fetch` guard, which refused it
    /// with "2 resident layers but 1 weight and 1 scale regions" on the first
    /// decode layer.
    #[test]
    fn the_decode_fetch_names_its_layer() {
        let fixture = fixture("decode-one-layer", &[(1, 1000), (14, 1100)]);
        let specs = specs_for(&fixture.dir, &fixture.layers);
        let resident = EngramResident::initialize_all_ranks(specs, 8, &fixture.table)
            .expect("resident table");
        let entries = crate::engram_tables::ENTRIES_PER_TOKEN;
        for layer in [1usize, 14] {
            let master_rows = resident
                .layers()
                .iter()
                .find(|resident| resident.layer == layer)
                .expect("layer")
                .master_rows();
            let rows: Vec<i32> =
                (0..entries).map(|i| ((i * 53 + layer * 7) % master_rows) as i32).collect();
            // The delivered path explicitly: the fast fetch needs a CUDA stream,
            // which this fake-backend test does not have.
            let (fetched, scales) =
                resident.fetch_one_with(layer, &rows, 1, false).expect("one-layer fetch");
            let weight = fetched.read().expect("weight region");
            let scale = scales.f32().expect("scale region");
            for (slot, row) in rows.iter().enumerate() {
                assert_eq!(
                    &weight[slot * ROW_BYTES..(slot + 1) * ROW_BYTES],
                    weight_row(layer, *row as usize).as_slice(),
                    "layer {layer} slot {slot} weight"
                );
                let expected = ue8m0_bytes_to_f32(&scale_row(layer, *row as usize));
                assert_eq!(
                    &scale[slot * SF_ROW_BYTES..(slot + 1) * SF_ROW_BYTES],
                    expected.as_slice(),
                    "layer {layer} slot {slot} scale"
                );
            }
        }
        // The entry names the layer it serves, and the padding bound still
        // refuses the first alignment row through this path.
        let err = resident.fetch_one(2, &[0], 1).err().expect("layer 2 must be refused");
        assert!(err.contains("does not mount the hook"), "{err}");
        let mut padding = vec![0i32; entries];
        padding[3] = 1000;
        let err = resident.fetch_one(1, &padding, 1).err().expect("the padding row must be refused");
        assert!(err.contains("alignment padding"), "{err}");
    }

    /// The fast-fetch switch is the value it says: on unless explicitly off.
    #[test]
    fn the_fetch_switch_is_on_unless_explicitly_cleared() {
        for value in [None, Some("")] {
            assert!(fetch_fast_from_value(value), "{value:?} must default to the fast fetch");
        }
        for value in [Some("0"), Some("off"), Some("false")] {
            assert!(!fetch_fast_from_value(value), "{value:?} must restore the delivered path");
        }
        for value in [Some("1"), Some("true"), Some("on")] {
            assert!(fetch_fast_from_value(value), "{value:?} must turn the fast fetch on");
        }
    }

    /// The cached fetch writes the same bytes the per-call fetch writes, and it
    /// reuses the layer's region instead of allocating one per call.
    ///
    /// This is the fate argument in executable form: the second call's rows
    /// overwrite the first call's in the same buffer (a stale slot would read
    /// back the first row set), and the switch-off call still allocates its own
    /// region, so "same bytes, different owner" is the only difference between
    /// the two paths.
    #[test]
    fn the_fast_fetch_reuses_the_layer_region_and_serves_the_same_bytes() {
        let fixture = fixture("decode-fast-region", &[(1, 1000), (14, 1100)]);
        let specs = specs_for(&fixture.dir, &fixture.layers);
        let resident = EngramResident::initialize_all_ranks(specs, 8, &fixture.table)
            .expect("resident table");
        let entries = crate::engram_tables::ENTRIES_PER_TOKEN;
        let master_rows = resident
            .layers()
            .iter()
            .find(|resident| resident.layer == 1)
            .expect("layer")
            .master_rows();
        let rows_a: Vec<i32> =
            (0..entries).map(|i| ((i * 41 + 7) % master_rows) as i32).collect();
        let rows_b: Vec<i32> =
            (0..entries).map(|i| ((i * 71 + 13) % master_rows) as i32).collect();
        assert_ne!(rows_a, rows_b, "the two row sets must differ for this test to mean anything");
        let (first, first_sf) =
            resident.fetch_one_with(1, &rows_a, 1, true).expect("first cached fetch");
        let address = first.address();
        // The scale region is the second cached buffer: a swapped pair would
        // hand the consumer the weight bytes as scales.
        assert_ne!(first_sf.address(), address, "the two regions must be distinct buffers");
        let (second, _) =
            resident.fetch_one_with(1, &rows_b, 1, true).expect("second cached fetch");
        assert_eq!(second.address(), address, "the fast fetch must reuse the layer's region");
        // The region must now carry the second row set: the fetch rewrites every
        // slot, which is what makes the deleted `zeros` dead work rather than a
        // read of stale bytes.
        if !cudamem::device_mode() {
            // SAFETY: in a host build the handle points at the cached buffer's
            // own bytes, which the resident table keeps alive for the test.
            let bytes = unsafe {
                std::slice::from_raw_parts(address as *const u8, entries * ROW_BYTES)
            };
            for (slot, row) in rows_b.iter().enumerate() {
                assert_eq!(
                    &bytes[slot * ROW_BYTES..(slot + 1) * ROW_BYTES],
                    weight_row(1, *row as usize).as_slice(),
                    "slot {slot} of the reused region must hold the second call's row"
                );
            }
        }
        // The delivered path still allocates per call, so its region is not the
        // cached one and its bytes are the first row set again.
        let (fresh, _) =
            resident.fetch_one_with(1, &rows_a, 1, false).expect("per-call fetch");
        assert_ne!(fresh.address(), address, "the switch-off path must not hand out the cache");
        if !cudamem::device_mode() {
            let bytes = fresh.read().expect("fresh region").to_vec();
            for (slot, row) in rows_a.iter().enumerate() {
                assert_eq!(
                    &bytes[slot * ROW_BYTES..(slot + 1) * ROW_BYTES],
                    weight_row(1, *row as usize).as_slice(),
                    "slot {slot} of the per-call region"
                );
            }
        }
    }

    /// The load barrier is bound to this run, not to the file. A ready marker
    /// left by a previous launch on the same (tag-stable) table path must not
    /// read as readiness: without the nonce a rerun passes at `wait_ms=0.1` and
    /// its self-check reads a peer's still-unwritten layer-14 scale block.
    #[test]
    fn a_previous_runs_ready_marker_is_not_this_runs_barrier() {
        let dir = std::env::temp_dir().join(format!(
            "ds41f-resident-markers-{}-{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let table = dir.join("resident.bin");
        let peer = EngramResident::ready_marker(&table, 1);
        std::fs::write(&peer, "1234-0").expect("stale marker");
        let err = EngramResident::wait_for_peers_with(&table, 0, 2, "5678-1", 0).unwrap_err();
        assert!(err.contains("another run's nonce"), "{err}");
        assert!(err.contains("5678-1"), "the refusal must name this run: {err}");
        // The same marker is readiness for the run it names.
        std::fs::write(&peer, "5678-1\n").expect("fresh marker");
        EngramResident::wait_for_peers_with(&table, 0, 2, "5678-1", 5).expect("fresh marker");
        // A peer that has not written yet is not readiness either, and its
        // absence is named rather than mistaken for a stale value.
        std::fs::remove_file(&peer).expect("remove marker");
        let err = EngramResident::wait_for_peers_with(&table, 0, 2, "5678-1", 0).unwrap_err();
        assert!(err.contains("is absent"), "{err}");
        let _ = std::fs::remove_file(EngramResident::ready_marker(&table, 0));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The create marker is the only place a peer learns the run's nonce, so it
    /// must carry it; a marker from the previous format (no nonce) is refused
    /// instead of being attached as if it were this launch's table.
    #[test]
    fn the_create_marker_carries_the_run_nonce() {
        let dir = std::env::temp_dir().join(format!(
            "ds41f-resident-create-{}-{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let table = dir.join("resident.bin");
        std::fs::write(&table, vec![0u8; 64]).expect("table placeholder");
        let nonce = EngramResident::run_nonce();
        EngramResident::publish_creator(&table, 64, 8, &nonce).expect("publish creator");
        let (_inode, attached) =
            EngramResident::wait_for_creator(&table, 64, 1, 8).expect("attach");
        assert_eq!(attached, nonce);
        let marker = EngramResident::created_marker(&table);
        std::fs::write(&marker, "1 64\n").expect("old-format marker");
        let err = EngramResident::wait_for_creator_with(&table, 64, 1, 8, 0)
            .err()
            .expect("a marker without a nonce is not this launch's table");
        assert!(err.contains("without a run nonce"), "{err}");
        let _ = std::fs::remove_file(&marker);
        let _ = std::fs::remove_file(EngramResident::created_staging(&table));
        let _ = std::fs::remove_file(&table);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The production single-rank entry: it opens the mapping, loads the one
    /// owner's rows, writes its readiness marker (no peers to wait for), runs the
    /// self-check and pins (a host build leaves `pinned = false`).
    #[test]
    fn the_single_rank_initialize_loads_checks_and_reports() {
        let fixture = fixture("single", &[(1, 100)]);
        let specs = specs_for(&fixture.dir, &fixture.layers);
        let resident = EngramResident::initialize(specs, 0, 1, &fixture.table).expect("resident");
        assert_eq!(resident.enp(), 1);
        assert_eq!(resident.layers()[0].table.padded_rows(), 256);
        assert_eq!(resident.layers()[0].table.padding_rows(), 156);
        let report = resident.report();
        assert_eq!(report["bytes"], ROW_BYTES * 256 + SF_ROW_BYTES * 256);
        assert_eq!(report["pinned"], json!(false), "a host build has no device to pin for");
        assert!(report["selfcheck"]["rows_checked"].as_u64().unwrap_or(0) > 0);
        let base = resident.table.host_ptr() as *mut u8;
        let (fetched, scales) =
            EngramResident::fetch_host_one(&resident.layers()[0], base, &[0, 99]).expect("fetch");
        assert_eq!(&fetched[..ROW_BYTES], weight_row(1, 0).as_slice());
        assert_eq!(&fetched[ROW_BYTES..], weight_row(1, 99).as_slice());
        assert_eq!(&scales[..SF_ROW_BYTES], ue8m0_bytes_to_f32(&scale_row(1, 0)).as_slice());
        let err = EngramResident::fetch_host_one(&resident.layers()[0], base, &[100]).unwrap_err();
        assert!(err.contains("alignment padding"), "{err}");
    }

    /// The real checkpoint geometry: the per-partition boundary rows of both
    /// layers resolve through the owner window at their master-row addresses, and
    /// the last master row is the last readable row. No allocation: the check is
    /// the arithmetic the device fetch performs.
    #[test]
    fn the_real_partition_boundaries_are_the_reference_arithmetic() {
        for (layer, master_rows, rows_per_rank) in
            [(1usize, 384_006_168usize, 48_000_800usize), (14, 384_016_682, 48_002_112)]
        {
            let table = EngramTable::new(master_rows, 8).unwrap();
            assert_eq!(table.rows_per_rank(), rows_per_rank);
            let resident = ResidentLayer {
                layer,
                weight_offset: 0,
                scale_offset: 0,
                table,
            };
            for row in [rows_per_rank - 1, rows_per_rank, 2 * rows_per_rank - 1, 2 * rows_per_rank] {
                assert_eq!(
                    resident.row_offset(row).unwrap(),
                    row * ROW_BYTES,
                    "layer {layer}: row {row} must resolve to its master-row address"
                );
            }
            let before = resident.table.place(rows_per_rank - 1).unwrap();
            let after = resident.table.place(rows_per_rank).unwrap();
            assert_eq!(before.owner, 0);
            assert_eq!(before.local, rows_per_rank - 1);
            assert_eq!(after.owner, 1);
            assert_eq!(after.local, 0);
            assert_eq!(resident.row_offset(master_rows - 1).unwrap(), (master_rows - 1) * ROW_BYTES);
            assert!(resident.table.place(master_rows).is_err());
        }
    }
}
