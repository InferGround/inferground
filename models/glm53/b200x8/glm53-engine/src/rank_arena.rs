//! Per-rank KV arena placement -- the `BlockPool` <-> device row bridge.
//!
//! One axis, one source, one translation point. [`BlockPool`] deliberately keeps
//! its local `[0, blocks)` id space and knows nothing about a rank; the device
//! row table is keyed by the **global** request id. This module is the only place
//! the two are joined:
//!
//! * block id: `global = rank_base(rank) + local`, `rank_base(r) = r * b_max`,
//!   with `b_max` the per-rank block capacity upper bound from shared geometry
//!   (identical on every rank, so the translation is zero-communication);
//! * request row: the global request id **is** the device table row, and also the
//!   key [`ReqOwnership::gate_read`] checks, so the same `u32` travels from the
//!   gate to the device and cannot drift;
//! * registration: `local pool slot <-> global request id`, held here, because the
//!   pool slot is a local resource vector and the global request id is the machine
//!   wide admission id -- only the bridge may translate between them.
//!
//! The placement gate is the **first** statement of both [`RankArena::attach`]
//! and [`RankArena::alloc`]: the one frozen [`ReqOwnership::gate_read`] refusal,
//! so a foreign request never reaches the device table and the stage, read and
//! placement refusal points cannot drift apart. Every refusal past the gate names
//! the exact number that failed.

use std::collections::{BTreeMap, BTreeSet};

use glm53_kernels::decode::DECODE_PARAM_BYTES;
use glm53_kernels::host::{DeviceBuf, Stream};
use glm53_kernels::kv_dev::{KvDevice, KvGeometry};
use glm53_kernels::Fp8Result;

use crate::device_step::step_param_bytes;
use crate::dp_attn::{DpAttnError, DpAttnResult, ReqOwnership};
use crate::graph::DecodeParams;
use crate::kv::KvConfig;
use crate::ownership::{BlockPool, BlockSet};
use crate::Error;

/// The block-id translation: the base of `rank`'s global block
/// window. `b_max` is the per-rank block capacity upper bound from shared
/// geometry, so every rank derives the same partition with no communication.
///
/// Callers that can see an untrusted `b_max` use [`ArenaBridge::new`], which
/// checks the product for overflow; this pure function is the gate-side twin.
pub const fn rank_base(rank: u8, b_max: u32) -> u32 {
    rank as u32 * b_max
}

/// The solution of the joint condition for the conflated
/// `table_stride` axis.
///
/// `table_stride` is both the per-request block cap and the device row count
/// (`table_bytes = table_stride^2 * 4`), so per-rank arena assembly must solve
/// `table_stride >= max(blocks_per_request(), global_req_bound)`, where
/// `global_req_bound` is one past the largest global request id this rank may
/// address. When `global_req_bound <= blocks_per_request()` this returns
/// `blocks_per_request()` unchanged: the small-bound case is a zero-cost no-op
/// and the arena is byte-identical to the old single-request assembly.
pub const fn joint_table_stride(blocks_per_request: u32, global_req_bound: u32) -> u32 {
    if blocks_per_request > global_req_bound {
        blocks_per_request
    } else {
        global_req_bound
    }
}

/// One rank's **device geometry**, derived from that rank's own bounds.
///
/// B1 pinned the translation (`global = rank_base(rank) + local`) and named the
/// open item this type closes: the device row tables are keyed by **global**
/// request ids and their entries are **global** block ids, while the kernel's
/// guard (`KvGeometry::padded_table_row` / `physical_block`: `entry < blocks`)
/// reads one geometry's `blocks`. A rank whose `rank_base(rank)` is non-zero
/// therefore cannot be served by the local pool geometry alone: its device
/// geometry must cover `[rank_base(rank), rank_base(rank) + b_max)`.
///
/// The two halves are deliberately two geometries from one derivation:
///
/// * [`Self::local_geometry`] is the pool/bridge half (`blocks == b_max`), which
///   is what [`RankArena::new`] takes, so the pool keeps its local `[0, b_max)`
///   id space and the bridge window is exactly this rank's window;
/// * [`Self::device_geometry`] is the device half (`blocks == rank_base + b_max`),
///   which is what the `KvDevice` arena must be built with so the kernel guard
///   holds for this rank's global ids;
/// * [`Self::table_stride`] is the joint condition's solution
///   `max(blocks_per_request(), global_req_bound)`.
///
/// Deriving them from one place is what stops an assembly from building a pool
/// for `b_max` blocks and a device for `b_max` blocks while placing global ids:
/// [`Self::check_device_geometry`] is the named refusal for exactly that arena,
/// and [`Self::check_global_entries`] is the kernel guard run on this rank's own
/// global ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RankGeometry {
    rank: u8,
    cards: u8,
    b_max: u32,
    blocks_per_request: u32,
    global_req_bound: u32,
}

impl RankGeometry {
    /// Derive `rank`'s geometry from its own bounds. `b_max` is the shared
    /// per-rank block capacity upper bound, `blocks_per_request()` the per-request
    /// block cap, and `global_req_bound` one past the largest global request id
    /// this rank may address (the launcher's admission bound, not a per-rank one).
    pub fn derive(
        rank: u8,
        cards: u8,
        b_max: u32,
        blocks_per_request: u32,
        global_req_bound: u32,
    ) -> DpAttnResult<Self> {
        if cards == 0 {
            return Err(named(
                "a per-rank geometry needs a non-zero card count".to_string(),
            ));
        }
        if rank >= cards {
            return Err(DpAttnError::OwnerRange {
                what: "rank",
                value: rank as i64,
                cards,
            });
        }
        if b_max == 0 {
            return Err(named(format!(
                "rank {rank} has no per-card KV arena geometry (b_max=0)"
            )));
        }
        (rank as u32).checked_mul(b_max).ok_or_else(|| {
            named(format!(
                "rank {rank} block window base overflows (b_max={b_max})"
            ))
        })?;
        Ok(Self {
            rank,
            cards,
            b_max,
            blocks_per_request,
            global_req_bound,
        })
    }

    pub const fn rank(&self) -> u8 {
        self.rank
    }

    pub const fn cards(&self) -> u8 {
        self.cards
    }

    pub const fn b_max(&self) -> u32 {
        self.b_max
    }

    pub const fn blocks_per_request(&self) -> u32 {
        self.blocks_per_request
    }

    pub const fn global_req_bound(&self) -> u32 {
        self.global_req_bound
    }

    /// The base of this rank's global block window.
    pub const fn base(&self) -> u32 {
        rank_base(self.rank, self.b_max)
    }

    /// One past the end of this rank's global block window.
    pub const fn window_end(&self) -> u32 {
        self.base() + self.b_max
    }

    /// The joint condition's solution for this rank: the device row count is also
    /// the per-request block cap, so it must cover both axes.
    pub const fn table_stride(&self) -> u32 {
        joint_table_stride(self.blocks_per_request, self.global_req_bound)
    }

    /// The block count this rank's device geometry must cover: its own window's
    /// global ids, `rank_base(rank) + b_max`. [`Self::derive`] checked the base,
    /// and the base plus a non-zero `b_max` cannot overflow.
    pub const fn device_blocks(&self) -> u32 {
        self.window_end()
    }

    /// The pool/bridge half: the local `[0, b_max)` id space and the joint stride.
    pub fn local_geometry(&self, cfg: &KvConfig) -> DpAttnResult<KvGeometry> {
        cfg.geometry(self.b_max, self.table_stride())
            .map_err(DpAttnError::from)
    }

    /// The device half: `blocks` covers this rank's global ids, the stride is the
    /// joint solution. This is the geometry the per-rank `KvDevice` is built with.
    pub fn device_geometry(&self, cfg: &KvConfig) -> DpAttnResult<KvGeometry> {
        cfg.geometry(self.device_blocks(), self.table_stride())
            .map_err(DpAttnError::from)
    }

    /// The named refusal for an under-sized geometry: a device arena whose
    /// `blocks` does not cover this rank's global ids would make the kernel guard
    /// (`entry < blocks`) reject this rank's own entries -- or, worse, alias them
    /// into another rank's window. The stride half is the joint condition.
    pub fn check_device_geometry(&self, geom: &KvGeometry) -> DpAttnResult<()> {
        let need = self.device_blocks();
        if geom.blocks < need {
            return Err(named(format!(
                "rank {} device geometry covers {} block(s), but its global ids need {} \
                 (base={} + b_max={})",
                self.rank,
                geom.blocks,
                need,
                self.base(),
                self.b_max
            )));
        }
        let stride = self.table_stride();
        if geom.table_stride < stride {
            return Err(named(format!(
                "rank {} device table stride {} is below the joint condition \
                 max(blocks_per_request={}, global_req_bound={})",
                self.rank, geom.table_stride, self.blocks_per_request, self.global_req_bound
            )));
        }
        Ok(())
    }

    /// The kernel's own guard run on **this rank's** global ids: the entries must
    /// be live blocks of the device geometry, which is only true when the geometry
    /// covers this rank's window. This is the executable form of B1's open item.
    pub fn check_global_entries(&self, geom: &KvGeometry, globals: &[u32]) -> DpAttnResult<()> {
        self.check_device_geometry(geom)?;
        for &global in globals {
            if global < self.base() || global >= self.window_end() {
                return Err(named(format!(
                    "global block {global} is outside rank {}'s id window [{}, {})",
                    self.rank,
                    self.base(),
                    self.window_end()
                )));
            }
        }
        geom.padded_table_row(globals)
            .map_err(|e| named(format!("rank {}: {}", self.rank, e)))?;
        Ok(())
    }

    /// The per-rank geometry line the lane judge can recompute.
    pub fn line(&self) -> String {
        format!(
            "glm53-p5d5-rank-geometry detail=cards={} rank={} base={} b_max={} \
             device_blocks={} table_stride={} window=<{},{}>",
            self.cards,
            self.rank,
            self.base(),
            self.b_max,
            self.device_blocks(),
            self.table_stride(),
            self.base(),
            self.window_end(),
        )
    }
}

/// A named refusal carried as the frozen [`DpAttnError::Chain`] variant.
///
/// [`DpAttnError`] has exactly 9 variants and is frozen; `Chain` is the variant
/// that carries an engine message, and its `Display` prefixes `glm53-dp-attn: `.
/// The message passed here therefore omits that prefix, so the rendered text is
/// exactly the named refusal line.
fn named(message: String) -> DpAttnError {
    DpAttnError::Chain(message)
}

/// The placement half's witnesses for one rank, carried as a value.
///
/// A per-rank [`RankArena`] reports these through [`RankArena::installed`] and
/// [`RankArena::placement_refusals`]. Carrying them as a value (rather than a
/// borrow of the arena) is what lets a forward hold the placement state without
/// owning the device the arena borrowed; the two accessors stay the only source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PlacementWitness {
    installed: bool,
    placement_refusals: u64,
    kv_rows: u64,
}

impl PlacementWitness {
    /// No per-rank arena is installed: the single-card / one-process-wide-arena
    /// state, which must keep the attention scope `replicated`.
    pub const fn not_installed() -> Self {
        Self {
            installed: false,
            placement_refusals: 0,
            kv_rows: 0,
        }
    }

    pub const fn new(installed: bool, placement_refusals: u64, kv_rows: u64) -> Self {
        Self {
            installed,
            placement_refusals,
            kv_rows,
        }
    }

    /// Whether a per-rank arena is installed **and live** for this rank.
    pub const fn installed(&self) -> bool {
        self.installed
    }

    /// The named refusals this rank's placement gate has produced. It is the
    /// arena's own counter, never the read-gate entry closure's.
    pub const fn placement_refusals(&self) -> u64 {
        self.placement_refusals
    }

    /// The KV + indexer-K rows this rank's device actually served (wrote) through
    /// the row route. Zero means the arena is a placement plan only, which is why
    /// the scope derivation cannot reach `owned` on it.
    pub const fn kv_rows(&self) -> u64 {
        self.kv_rows
    }
}

/// The five witnesses the attention-scope claim derives from.
///
/// The claim is `owned` only when every one of the five holds; any missing one
/// keeps it `replicated`. The witnesses, their sources, and the constructive
/// negative that falsifies each:
///
/// | # | witness | source | falsified by |
/// | -- | -- | -- | -- |
/// | 1 | `cards > 1` | the installed `ReqOwnership` | a one-card table |
/// | 2 | `foreign_count(my_rank) > 0` | the same table | a local-only table |
/// | 3 | `RankArena::installed()` | this rank's per-rank arena | no arena installed |
/// | 4 | `RankArena::placement_refusals() > 0` | the arena's placement gate | an installed arena that never refused |
/// | 5 | `attention_gated_steps > 0` | the stage gate's call path | no attention stage admitted yet |
///
/// The gate half ([`Self::gate_owned`]) and the placement half
/// ([`Self::placement_owned`]) are **orthogonal**: a live gate over a
/// process-wide arena is exactly `gate=owned, scope=replicated`, and the gate's
/// own progress never inflates the placement claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionScopeWitness {
    cards: u8,
    foreign_count: usize,
    placement: PlacementWitness,
    attention_gated_steps: u64,
}

impl AttentionScopeWitness {
    pub const fn new(
        cards: u8,
        foreign_count: usize,
        placement: PlacementWitness,
        attention_gated_steps: u64,
    ) -> Self {
        Self {
            cards,
            foreign_count,
            placement,
            attention_gated_steps,
        }
    }

    pub const fn cards(&self) -> u8 {
        self.cards
    }

    pub const fn foreign_count(&self) -> usize {
        self.foreign_count
    }

    pub const fn placement(&self) -> PlacementWitness {
        self.placement
    }

    pub const fn attention_gated_steps(&self) -> u64 {
        self.attention_gated_steps
    }

    /// The gate half: a multi-card table, a real foreign request for the gate to
    /// refuse, and at least one attention stage admitted through the stage gate.
    pub const fn gate_owned(&self) -> bool {
        self.cards > 1 && self.foreign_count > 0 && self.attention_gated_steps > 0
    }

    /// The placement half: this rank's arena is installed, its placement gate has
    /// actually refused (not merely been wrapped around a request that could not
    /// be foreign), and its device has served the rank's KV / indexer-K rows. The
    /// last conjunct is the per-rank KV wiring step: a block-placement plan is not the
    /// storage the attention reads, so it cannot carry an `owned` claim.
    pub const fn placement_owned(&self) -> bool {
        self.placement.installed()
            && self.placement.placement_refusals() > 0
            && self.placement.kv_rows() > 0
    }

    /// The derived scope: `owned` only when both halves hold, `replicated`
    /// otherwise. It is a pure function of the five witnesses, so it can never
    /// report a placement the numbers contradict.
    pub const fn scope(&self) -> &'static str {
        if self.gate_owned() && self.placement_owned() {
            "owned"
        } else {
            "replicated"
        }
    }

    /// The first witness that keeps the scope `replicated`, by name. `none` when
    /// every witness holds. The order is the derivation's own order, so the name a
    /// refusal carries is the same order a reader checks.
    pub fn missing_witness(&self) -> &'static str {
        if self.cards <= 1 {
            "cards>1"
        } else if self.foreign_count == 0 {
            "foreign_count>0"
        } else if !self.placement.installed() {
            "rank_arena.installed"
        } else if self.placement.placement_refusals() == 0 {
            "rank_arena.placement_refusals>0"
        } else if self.attention_gated_steps == 0 {
            "attention_gated_steps>0"
        } else if self.placement.kv_rows() == 0 {
            "rank_arena.kv_rows>0"
        } else {
            "none"
        }
    }

    /// Refuse a scope claim the witnesses contradict, by name, instead of letting
    /// it print. It is the judge the rendered `attention_line` is checked with: a
    /// bare `owned` over a placement that never refused is the named
    /// `glm53-dp-attn: attention scope claim ...` refusal, and an under-claim is
    /// refused too.
    pub fn check_claim(&self, claimed: &str) -> DpAttnResult<()> {
        let derived = self.scope();
        if claimed == derived {
            return Ok(());
        }
        Err(named(format!(
            "attention scope claim '{claimed}' contradicts the placement witnesses \
             (derived={derived}, first missing witness: {})",
            self.missing_witness()
        )))
    }
}

/// The device row surface the bridge needs: the additive named-row attach the
/// V-3 work order landed, plus the per-rank KV row entries the attention step
/// drives (the last wiring step of the per-rank KV ledger).
///
/// The production implementation is [`glm53_kernels::kv_dev::KvDevice`]; the
/// sandbox gates supply a recording double, so "no device row was written" is
/// observable without a GPU (the declarations-only build refuses allocation by
/// name, which is why the bridge is generic over this surface rather than over
/// the concrete device).
///
/// The four row entries are the **same** device addresses the trunk's
/// `kv_write` / `read_mla` / `read_indexer_k` steps use -- the request row in the
/// arena's block table plus the packed row offset inside that block -- so a
/// per-rank arena that serves them is the arena the attention path reads. They
/// take `(request, layer/full-index, position)` rather than payload buffers so a
/// host double can record the addressing without allocating device memory; the
/// concrete device implementation owns the payload staging.
pub trait ArenaDevice {
    /// Attach `table` at the named device row.
    fn attach_request_at(&mut self, row: u32, table: &[u32]) -> Fp8Result<()>;

    /// Clear one retired placement row after every GPU reader has completed.
    /// A device without this separately qualified surface must refuse recycling.
    fn clear_request_at(&mut self, _row: u32) -> Fp8Result<()> {
        Err(glm53_kernels::Fp8Error::Unsupported(
            "this arena device has no quiescent request retirement surface",
        ))
    }

    /// Write one packed MLA row of `req` at `(layer, pos)`.
    ///
    /// The default is a **named refusal**, not a silent success: an arena device
    /// that only serves placement rows (the B1 double, or a build whose device
    /// cannot address rows) must say so, because the whole point of this entry is
    /// that "the rows were served" cannot be claimed without serving them.
    fn write_kv_row(
        &mut self,
        _req: u32,
        _layer: u32,
        _pos: u32,
        _valid_len: u32,
    ) -> Fp8Result<()> {
        Err(glm53_kernels::Fp8Error::Unsupported(
            "this arena device has no per-rank KV row surface",
        ))
    }

    /// Read one packed MLA row of `req` at `(layer, pos)` back.
    fn read_kv_row(&mut self, _req: u32, _layer: u32, _pos: u32) -> Fp8Result<()> {
        Err(glm53_kernels::Fp8Error::Unsupported(
            "this arena device has no per-rank KV row surface",
        ))
    }

    /// Write one indexer-K row of `req` at `(full_index, pos)`.
    ///
    /// `full_index` is the layer's **position in the trunk's full-layer set**
    /// (`0..full_layers`), exactly the address `KvDevice::write_indexer_k_params`
    /// takes from the trunk's `full_layer_index`; it is never the layer id, which
    /// reaches 74 in the official 21-full-layer schedule while one block carries
    /// 21 indexer-K rows per token. [`RankArena::write_request_rows`] is the one
    /// translation from the caller's layer ids to this index.
    fn write_indexer_row(
        &mut self,
        _req: u32,
        _full_index: u32,
        _pos: u32,
    ) -> Fp8Result<()> {
        Err(glm53_kernels::Fp8Error::Unsupported(
            "this arena device has no per-rank indexer-K row surface",
        ))
    }

    /// Read one indexer-K row of `req` at `(full_index, pos)` back, with
    /// `full_index` the full-layer position (see [`Self::write_indexer_row`]).
    fn read_indexer_row(&mut self, _req: u32, _full_index: u32, _pos: u32) -> Fp8Result<()> {
        Err(glm53_kernels::Fp8Error::Unsupported(
            "this arena device has no per-rank indexer-K row surface",
        ))
    }
}

/// The concrete device's row surface: the four entries the trunk's attention
/// steps call, addressed by the **global request id** the arena's table row is
/// keyed on.
///
/// The payload buffers are allocated per call on purpose. This entry is the
/// per-rank *stage* route (one launch per row, the same address the trunk's hot
/// path uses); the trunk keeps its own long-lived arena and buffers, so no
/// per-row allocation moves onto it. A row is written and read through
/// `write_mla_params` / `read_mla_params` / `write_indexer_k_params` /
/// `read_indexer_k`, i.e. the device resolves the row through its own block
/// table, which is exactly what makes the arena the one this path reads.
impl ArenaDevice for KvDevice {
    fn attach_request_at(&mut self, row: u32, table: &[u32]) -> Fp8Result<()> {
        KvDevice::attach_request_at(self, row, table)
    }

    fn write_kv_row(&mut self, req: u32, layer: u32, pos: u32, valid_len: u32) -> Fp8Result<()> {
        let geom = *self.geometry();
        let stream = Stream::new_nonblocking()?;
        let params = row_params(req, pos, valid_len)?;
        let pass = DeviceBuf::alloc(geom.pass_bytes.max(4) as usize)?;
        let scale = DeviceBuf::alloc(geom.scale_bytes.max(4) as usize)?;
        let rot = DeviceBuf::alloc(geom.rot_bytes.max(4) as usize)?;
        KvDevice::write_mla_params(self, &stream, &params, layer, &pass, &scale, &rot)
    }

    fn read_kv_row(&mut self, req: u32, layer: u32, pos: u32) -> Fp8Result<()> {
        let geom = *self.geometry();
        let stream = Stream::new_nonblocking()?;
        let params = row_params(req, pos, pos + 1)?;
        let mut pass = DeviceBuf::alloc(geom.pass_bytes.max(4) as usize)?;
        let mut scale = DeviceBuf::alloc(geom.scale_bytes.max(4) as usize)?;
        let mut rot = DeviceBuf::alloc(geom.rot_bytes.max(4) as usize)?;
        KvDevice::read_mla_params(self, &stream, &params, layer, &mut pass, &mut scale, &mut rot)
    }

    fn write_indexer_row(&mut self, req: u32, full_index: u32, pos: u32) -> Fp8Result<()> {
        let geom = *self.geometry();
        let stream = Stream::new_nonblocking()?;
        let params = row_params(req, pos, pos + 1)?;
        let row = DeviceBuf::alloc(geom.row_bytes.max(4) as usize)?;
        KvDevice::write_indexer_k_params(self, &stream, &params, full_index, &row)
    }

    fn read_indexer_row(&mut self, req: u32, full_index: u32, pos: u32) -> Fp8Result<()> {
        let geom = *self.geometry();
        let stream = Stream::new_nonblocking()?;
        let mut row = DeviceBuf::alloc(geom.row_bytes.max(4) as usize)?;
        KvDevice::read_indexer_k(self, &stream, req, full_index, pos, &mut row)
    }
}

/// The 16-byte `(request, position, valid_len)` parameter slot one row entry is
/// addressed by: the same encoding the trunk's `stage_prompt_position` writes, so
/// a per-rank row and a trunk row are addressed by one scheme.
fn row_params(req: u32, pos: u32, valid_len: u32) -> Fp8Result<DeviceBuf> {
    if valid_len <= pos {
        return Err(glm53_kernels::Fp8Error::InvalidArgument(
            "kv row: the visible length must cover the row's position",
        ));
    }
    let mut params = DeviceBuf::alloc(DECODE_PARAM_BYTES)?;
    params
        .write(
            0,
            &step_param_bytes(&DecodeParams {
                request: req,
                position: pos,
                valid_len,
            }),
        )
        .map_err(glm53_kernels::Fp8Error::from)?;
    Ok(params)
}

/// The bridge's placement bookkeeping: the only translator between the local
/// pool id space and the global device-row/block id space.
///
/// It holds no storage and no device handle: it judges placement and records the
/// `slot <-> global request` registration plus every global block this rank has
/// placed. The invariants it judges are the ones the pool cannot judge because
/// the pool has no rank:
///
/// * every global block id lies in `[rank_base(rank), rank_base(rank)+b_max)`;
/// * the global request row is inside the device table (`row < table_stride`);
/// * no global block is placed twice (by this rank or by a replayed window);
/// * one local slot never aliases two global requests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArenaBridge {
    rank: u8,
    b_max: u32,
    table_stride: u32,
    /// smallest local pool slot never bound to a request.
    next_slot: u32,
    /// local pool slot -> global request id (device row).
    slot_to_req: BTreeMap<u32, u32>,
    /// global request id (device row) -> local pool slot.
    req_to_slot: BTreeMap<u32, u32>,
    /// global block id -> the global request that placed it.
    block_owner: BTreeMap<u32, u32>,
    /// per-request global block table, so a repeat is idempotent and a changed
    /// table is named rather than silently overwritten.
    req_blocks: BTreeMap<u32, Vec<u32>>,
    /// every global block id placed so far, in placement order.
    blocks: Vec<u32>,
}

impl ArenaBridge {
    /// Build a bridge for `rank` with a per-rank block window of `b_max` blocks
    /// and a device table of `table_stride` request rows (also the local pool's
    /// slot capacity).
    pub fn new(rank: u8, b_max: u32, table_stride: u32) -> DpAttnResult<Self> {
        if b_max == 0 {
            return Err(named(
                "a per-rank arena needs a non-zero block window".to_string(),
            ));
        }
        if table_stride == 0 {
            return Err(named(
                "a per-rank arena needs a non-zero device table stride".to_string(),
            ));
        }
        (rank as u32).checked_mul(b_max).ok_or_else(|| {
            named(format!(
                "rank {rank} block window base overflows (b_max={b_max})"
            ))
        })?;
        Ok(Self {
            rank,
            b_max,
            table_stride,
            next_slot: 0,
            slot_to_req: BTreeMap::new(),
            req_to_slot: BTreeMap::new(),
            block_owner: BTreeMap::new(),
            req_blocks: BTreeMap::new(),
            blocks: Vec::new(),
        })
    }

    pub const fn rank(&self) -> u8 {
        self.rank
    }

    pub const fn b_max(&self) -> u32 {
        self.b_max
    }

    pub const fn table_stride(&self) -> u32 {
        self.table_stride
    }

    /// The base of this rank's global block window.
    pub const fn base(&self) -> u32 {
        rank_base(self.rank, self.b_max)
    }

    /// One past the end of this rank's global block window. `new` checked the
    /// base, and the base plus one non-zero `b_max` cannot overflow.
    pub const fn window_end(&self) -> u32 {
        self.base() + self.b_max
    }

    /// The joint condition's device half, judged before any local allocation or
    /// device call: a global row the table stride cannot hold is named with its
    /// exact numbers -- `glm53-dp-attn: global request <r> exceeds this rank's
    /// device table (table_stride=<n>)` -- rather than aliased onto another
    /// request's row.
    fn check_row(&self, row: u32) -> DpAttnResult<()> {
        if row >= self.table_stride {
            return Err(named(format!(
                "global request {row} exceeds this rank's device table (table_stride={})",
                self.table_stride
            )));
        }
        Ok(())
    }

    /// Register `req` and return its local pool slot. Idempotent for the same
    /// request; a request the table cannot hold is the named joint-condition
    /// refusal, and a fully bound slot vector is a named refusal too (the device
    /// table and the pool have the same `table_stride` capacity).
    pub fn register(&mut self, req: u32) -> DpAttnResult<u32> {
        if let Some(&existing) = self.req_to_slot.get(&req) {
            return Ok(existing);
        }
        self.check_row(req)?;
        while self.slot_to_req.contains_key(&self.next_slot) && self.next_slot < self.table_stride {
            self.next_slot += 1;
        }
        if self.next_slot >= self.table_stride {
            return Err(named(format!(
                "rank {} has no free local slot for global request {req} (table_stride={})",
                self.rank, self.table_stride
            )));
        }
        let slot = self.next_slot;
        self.next_slot += 1;
        self.slot_to_req.insert(slot, req);
        self.req_to_slot.insert(req, slot);
        Ok(slot)
    }

    fn remove_retired(&mut self, req: u32, slot: u32, globals: &[u32]) {
        self.req_to_slot.remove(&req);
        self.slot_to_req.remove(&slot);
        self.req_blocks.remove(&req);
        for block in globals {
            // Only the blocks this request placed as its own; a borrowed prefix block
            // (prefix cache) was never recorded under it.
            if self.block_owner.get(block) == Some(&req) {
                self.block_owner.remove(block);
            }
        }
        // `globals` were placed, so they lie in this rank's id window.
        let (base, mut gone) = (self.base(), vec![false; self.b_max as usize]);
        for &block in globals {
            gone[(block - base) as usize] = true;
        }
        self.blocks.retain(|&block| !gone[(block - base) as usize]);
        self.next_slot = self.next_slot.min(slot);
    }

    pub fn slot_of(&self, req: u32) -> Option<u32> {
        self.req_to_slot.get(&req).copied()
    }

    pub fn request_of(&self, slot: u32) -> Option<u32> {
        self.slot_to_req.get(&slot).copied()
    }

    pub fn registered(&self) -> usize {
        self.req_to_slot.len()
    }

    /// Every global block id placed so far, in placement order.
    pub fn blocks(&self) -> &[u32] {
        &self.blocks
    }

    pub fn block_owner(&self, global: u32) -> Option<u32> {
        self.block_owner.get(&global).copied()
    }

    /// Translate one local block id to its global id, judging the id-space
    /// invariant: a local id outside `[0, b_max)` would map outside this rank's
    /// window and is refused by name instead.
    pub fn global_block(&self, local: u32) -> DpAttnResult<u32> {
        if local >= self.b_max {
            return Err(named(format!(
                "local block {local} is outside rank {}'s block window (b_max={})",
                self.rank, self.b_max
            )));
        }
        Ok(self.base() + local)
    }

    /// Translate and record `locals` as `req`'s global block table.
    pub fn place_blocks(&mut self, req: u32, locals: &[u32]) -> DpAttnResult<Vec<u32>> {
        let mut globals = Vec::with_capacity(locals.len());
        for &local in locals {
            globals.push(self.global_block(local)?);
        }
        self.place_globals(req, &globals)
    }

    /// Record an already-global block table for `req`, judging the id-space and
    /// collision invariants. This is the judge the translation delegates to, so a
    /// caller (or a replayed window) that hands over another rank's global id is
    /// refused here rather than silently accepted.
    ///
    /// A duplicate inside the list, or a global id already placed by a different
    /// request, is a named collision: two requests (or two ranks whose windows
    /// were replayed) must never claim one physical block. A repeat of the same
    /// request with an identical table is idempotent; a changed table is named.
    pub fn place_globals(&mut self, req: u32, globals: &[u32]) -> DpAttnResult<Vec<u32>> {
        self.place_globals_shared(req, globals, 0)
    }

    /// [`Self::place_globals`] for a table whose first `shared` blocks are a borrowed
    /// prefix (prefix cache): they lie in this rank's window and appear once in the
    /// table, but other requests may list them too, so they are neither collision-checked
    /// against nor recorded as this request's own. With `shared == 0` this is the
    /// original placement.
    pub fn place_globals_shared(&mut self, req: u32, globals: &[u32], shared: usize) -> DpAttnResult<Vec<u32>> {
        if globals.is_empty() {
            return Err(named(format!(
                "global request {req} has an empty block table"
            )));
        }
        self.check_row(req)?;
        let mut seen = BTreeSet::new();
        for &global in globals {
            if global < self.base() || global >= self.window_end() {
                return Err(named(format!(
                    "global block {global} is outside rank {}'s id window [{}, {})",
                    self.rank,
                    self.base(),
                    self.window_end()
                )));
            }
            if !seen.insert(global) {
                return Err(named(format!(
                    "global request {req} lists global block {global} twice"
                )));
            }
            if seen.len() <= shared {
                continue;
            }
            if let Some(&owner) = self.block_owner.get(&global) {
                if owner != req {
                    return Err(named(format!(
                        "global block {global} is already placed by global request {owner}"
                    )));
                }
            }
        }
        if let Some(existing) = self.req_blocks.get(&req) {
            if existing == globals {
                return Ok(globals.to_vec());
            }
            return Err(named(format!(
                "global request {req} is already placed with a different block table"
            )));
        }
        for &global in &globals[shared..] {
            self.block_owner.insert(global, req);
            self.blocks.push(global);
        }
        self.req_blocks.insert(req, globals.to_vec());
        Ok(globals.to_vec())
    }
}

/// One rank's KV arena placement view: the local [`BlockPool`], the device row
/// table, and the [`ArenaBridge`] that is the only translator between them.
///
/// The arena is per card (`rank == my_rank` from the launcher binding) and holds
/// the global block ids it has placed, so `overlap`/`ownership_line` see the
/// global id space while the pool keeps its local one.
///
/// # Device table entries (per-rank assembly, B5)
///
/// The device row is the global request id and its entries are the bridge's
/// **global** block ids, which is what the placement-side id space
/// uses. The kernel's own entry guard
/// (`KvGeometry::padded_table_row` / `physical_block`: `entry < geom.blocks`) is
/// per-rank, so a rank whose `rank_base(rank)` is non-zero must be assembled with
/// a device arena whose `blocks` covers its global ids. [`RankGeometry`] is that
/// derivation: its [`RankGeometry::local_geometry`] is what `RankArena::new`
/// takes (`blocks == b_max`, the per-rank pool capacity), its
/// [`RankGeometry::device_geometry`] is what the `KvDevice` is built with
/// (`blocks == rank_base(rank) + b_max`), and
/// [`RankGeometry::check_device_geometry`] is the named refusal for an
/// under-sized assembly.
#[derive(Debug)]
pub struct RankArena<D> {
    rank: u8,
    bridge: ArenaBridge,
    pool: BlockPool,
    dev: D,
    /// The geometry this arena was assembled with (the pool/bridge half). It is
    /// the arithmetic authority the row route judges **before** it calls the
    /// device: a request whose row shape the arena cannot hold is a named refusal
    /// with no partial write, never a device error halfway through the positions.
    geom: KvGeometry,
    /// device rows already written, with the global table written, so a repeat is
    /// idempotent and a changed table is named instead of silently aliased.
    written: BTreeMap<u32, Vec<u32>>,
    /// Named refusals this arena's own placement gate has produced. It is the
    /// arena's witness that the placement gate is live (witness
    /// 4), kept apart from the read-gate entry closure so the two cannot be
    /// conflated.
    placement_refusals: u64,
    /// KV and indexer-K rows this rank's device actually wrote / read through the
    /// arena (the B7 row witness). Zero means the arena is a placement plan
    /// only, which is what the placement line reports as `plan-only`.
    kv_rows_written: u64,
    indexer_rows_written: u64,
    kv_rows_read: u64,
    indexer_rows_read: u64,
    /// Named refusals the **row** route produced (a foreign request reaching the
    /// row entries, or a device that cannot serve rows). Kept apart from the
    /// placement gate's counter so neither can be read as the other.
    row_refusals: u64,
}

impl<D: ArenaDevice> RankArena<D> {
    /// Build the arena for `rank` from the per-rank geometry and the device.
    ///
    /// `geom.blocks` is this rank's block capacity upper bound (`b_max`) and
    /// `geom.table_stride` is the device row count (and the pool slot capacity);
    /// the pool and the bridge take both from the same geometry, so the bridge's
    /// window and the pool's local id space agree by construction.
    pub fn new(rank: u8, geom: KvGeometry, dev: D) -> DpAttnResult<Self> {
        let pool = BlockPool::new(&geom).map_err(DpAttnError::from)?;
        let bridge = ArenaBridge::new(rank, geom.blocks, geom.table_stride)?;
        Ok(Self {
            rank,
            bridge,
            pool,
            dev,
            geom,
            written: BTreeMap::new(),
            placement_refusals: 0,
            kv_rows_written: 0,
            indexer_rows_written: 0,
            kv_rows_read: 0,
            indexer_rows_read: 0,
            row_refusals: 0,
        })
    }

    pub const fn rank(&self) -> u8 {
        self.rank
    }

    /// The geometry this arena was assembled with (the per-rank pool half). It is
    /// the arithmetic authority the row route judges a request's shape against
    /// before it writes anything.
    pub const fn geometry(&self) -> KvGeometry {
        self.geom
    }

    /// Whether a per-rank arena is installed **and live**: it has registered a
    /// request through the placement gate and written at least one named device
    /// row. A constructed-but-unused arena, and the single-card driver that holds
    /// no per-rank arena at all, are both `false` -- the honest `replicated` state.
    pub fn installed(&self) -> bool {
        !self.written.is_empty()
    }

    /// The named refusals this arena's placement gate has produced (`attach` or
    /// `alloc` on a foreign or unadmitted request). They are the gate's liveness witness:
    /// an installed arena that never refused proves only that it was wrapped, not
    /// that the gate is live.
    pub const fn placement_refusals(&self) -> u64 {
        self.placement_refusals
    }

    /// The placement half's witnesses as a value (witnesses 3-4).
    pub fn witness(&self) -> PlacementWitness {
        PlacementWitness::new(
            self.installed(),
            self.placement_refusals,
            self.kv_rows_written + self.indexer_rows_written,
        )
    }

    /// The one placement gate, with its witness: the frozen
    /// [`ReqOwnership::gate_read`] refusal, returned **unchanged**, and the
    /// arena's own refusal counter. The gate is still the first statement of both
    /// [`Self::attach`] and [`Self::alloc`]; only the count moves.
    fn placement_gate(&mut self, req: u32, own: &ReqOwnership) -> DpAttnResult<()> {
        match own.gate_read(req, self.rank) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.placement_refusals += 1;
                Err(e)
            }
        }
    }

    pub fn bridge(&self) -> &ArenaBridge {
        &self.bridge
    }

    /// KV rows this rank's device has actually written through the row route.
    pub const fn kv_rows_written(&self) -> u64 {
        self.kv_rows_written
    }

    /// Indexer-K rows this rank's device has actually written through the row route.
    pub const fn indexer_k_rows_written(&self) -> u64 {
        self.indexer_rows_written
    }

    pub const fn kv_rows_read(&self) -> u64 {
        self.kv_rows_read
    }

    pub const fn indexer_k_rows_read(&self) -> u64 {
        self.indexer_rows_read
    }

    /// Named refusals the row route itself produced.
    pub const fn row_refusals(&self) -> u64 {
        self.row_refusals
    }

    /// Whether the arena has served a real KV/indexer-K row. This is the honest
    /// `per-rank` predicate: a constructed arena that only placed blocks is a
    /// plan, not the storage the attention path reads.
    pub const fn kv_wired(&self) -> bool {
        self.kv_rows_written > 0 && self.indexer_rows_written > 0
    }

    /// The row-route witness line: the rows this rank's own device wrote and read,
    /// the refusals the route produced, and whether that makes the arena the one
    /// the attention path reads. `judge=fit` only when the arena is wired; a
    /// plan-only arena says so instead of printing a zero row as a claim.
    pub fn row_witness_line(&self, cards: u8) -> String {
        // The two row kinds are reported separately, by name, with the address
        // geometry and the bytes the arena reserved for each kind. A lease reads
        // this line to tell "which kind of row was served" from "the run failed on
        // the indexer side", and the counters are the same ones `kv_wired` derives
        // its witness from -- never a flag.
        format!(
            "glm53-p5d5-kv-rows detail cards={} rank={} base={} kv_rows_written={} \
             indexer_k_rows_written={} kv_rows_read={} indexer_k_rows_read={} \
             row_refusals={} kv_layers={} indexer_positions={} kv_row_bytes={} \
             indexer_row_bytes={} kv_reserved_bytes={} indexer_reserved_bytes={} \
             arena_blocks={} witness={} judge={}",
            cards,
            self.rank,
            self.bridge.base(),
            self.kv_rows_written,
            self.indexer_rows_written,
            self.kv_rows_read,
            self.indexer_rows_read,
            self.row_refusals,
            self.geom.layers,
            self.geom.full_layers,
            self.geom.per_token_mla,
            self.geom.row_bytes,
            self.geom.blocks as u64 * self.geom.mla_region_bytes,
            self.geom.blocks as u64 * (self.geom.block_bytes - self.geom.mla_region_bytes),
            self.geom.blocks,
            if self.kv_wired() { "per-rank" } else { "plan-only" },
            if self.kv_wired() { "fit" } else { "none" },
        )
    }

    /// Write one owned request's KV and indexer-K rows in **this rank's** arena,
    /// at this rank's geometry, addressed by the global request id.
    ///
    /// Ordering, always: the frozen [`ReqOwnership::gate_read`] runs first, so a
    /// foreign request is the named refusal before any row is addressed and the
    /// arena's `row_refusals` moves. Only then does the route walk the request's
    /// positions, writing one MLA row per trunk layer and one indexer-K row per
    /// full layer per position -- the row counts the B7 ledger accounts as
    /// `kv_rows = positions * layers` and `indexer_k_rows = positions *
    /// full_layers`, which is what lets the producer cross-check them.
    ///
    /// A device that cannot serve rows (the B1 placement double, or a
    /// declarations-only build) is a named refusal, never a silent downgrade to
    /// the process-wide arena: the caller asked for the rank arena and gets the
    /// rank arena or an error.
    pub fn write_request_rows(
        &mut self,
        req: u32,
        own: &ReqOwnership,
        positions: u32,
        layers: u32,
        full_layers: &[u16],
    ) -> DpAttnResult<(u64, u64)> {
        if positions == 0 {
            return Err(named(format!(
                "global request {req} has zero KV rows; an empty request cannot be routed"
            )));
        }
        if layers == 0 || full_layers.is_empty() {
            return Err(named(format!(
                "rank {} has no row shape (layers={layers}, full_layers={})",
                self.rank,
                full_layers.len()
            )));
        }
        self.row_gate(req, own)?;
        // The arena's own arithmetic, judged **before** the first device call: the
        // row shape and the placed blocks must cover the route, or the refusal is
        // named here instead of leaving a half-written request behind (B7 would
        // otherwise account rows the arena never served).
        self.check_row_shape(req, layers, full_layers)
            .map_err(|message| self.row_refusal(message))?;
        self.check_position_capacity(req, positions)
            .map_err(|message| self.row_refusal(message))?;
        for pos in 0..positions {
            for layer in 0..layers {
                if let Err(e) = self.dev.write_kv_row(req, layer, pos, positions) {
                    return Err(self.row_refusal(format!(
                        "rank {} could not write global request {req}'s KV row \
                         (kind=kv, layer={layer}, pos={pos}, valid_len={positions}): {e}",
                        self.rank
                    )));
                }
                self.kv_rows_written += 1;
            }
            // `full_index` is the position in the full-layer set, never the layer
            // id: the trunk's `full_layer_index` addresses the very same row. The
            // official schedule's ids reach 74 while one block holds 21 indexer-K
            // rows per token, so an id address is either the wrong row or the
            // device's `kv: full layer index out of range`.
            for (full_index, &full_layer) in full_layers.iter().enumerate() {
                let full_index = full_index as u32;
                if let Err(e) = self.dev.write_indexer_row(req, full_index, pos) {
                    return Err(self.row_refusal(format!(
                        "rank {} could not write global request {req}'s indexer-K row \
                         (kind=indexer_k, layer={full_layer}, full_index={full_index}, \
                         pos={pos}, indexer_positions={}): {e}",
                        self.rank, self.geom.full_layers
                    )));
                }
                self.indexer_rows_written += 1;
            }
        }
        Ok((
            u64::from(positions) * u64::from(layers),
            u64::from(positions) * full_layers.len() as u64,
        ))
    }

    /// Read one owned request's last KV row and last indexer-K row **back** from
    /// this rank's arena. The read path is gated by the same frozen refusal, and
    /// the reads prove the rows are addressable where they were written -- a
    /// write into another arena would leave this one refusing or empty.
    pub fn read_request_rows(
        &mut self,
        req: u32,
        own: &ReqOwnership,
        positions: u32,
        layers: u32,
        full_layers: &[u16],
    ) -> DpAttnResult<(u64, u64)> {
        if positions == 0 || layers == 0 || full_layers.is_empty() {
            return Err(named(format!(
                "global request {req} has no row shape to read (positions={positions}, \
                 layers={layers}, full_layers={})",
                full_layers.len()
            )));
        }
        self.row_gate(req, own)?;
        self.check_row_shape(req, layers, full_layers)
            .map_err(|message| self.row_refusal(message))?;
        self.check_position_capacity(req, positions)
            .map_err(|message| self.row_refusal(message))?;
        let pos = positions - 1;
        if let Err(e) = self.dev.read_kv_row(req, layers - 1, pos) {
            return Err(self.row_refusal(format!(
                "rank {} could not read global request {req}'s KV row back \
                 (kind=kv, layer={}, pos={pos}, valid_len={positions}): {e}",
                self.rank,
                layers - 1
            )));
        }
        self.kv_rows_read += 1;
        let full_index = (full_layers.len() - 1) as u32;
        let full_layer = full_layers[full_layers.len() - 1];
        if let Err(e) = self.dev.read_indexer_row(req, full_index, pos) {
            return Err(self.row_refusal(format!(
                "rank {} could not read global request {req}'s indexer-K row back \
                 (kind=indexer_k, layer={full_layer}, full_index={full_index}, pos={pos}, \
                 indexer_positions={}): {e}",
                self.rank, self.geom.full_layers
            )));
        }
        self.indexer_rows_read += 1;
        Ok((1, 1))
    }

    /// Judge a request's row shape against this arena's geometry before any row is
    /// written: the trunk layer count, each full layer id, the set's order (a
    /// full-layer position is only well defined when the ids are strictly
    /// ascending), and the indexer-K capacity -- the rows one block reserves per
    /// token. Returns the plain message; the caller wraps it in the row route's
    /// own named refusal.
    fn check_row_shape(&self, req: u32, layers: u32, full_layers: &[u16]) -> Result<(), String> {
        if layers > self.geom.layers {
            return Err(format!(
                "global request {req} asks for {layers} trunk layer(s) of KV rows, but rank {}'s \
                 arena holds {} layer(s) per token",
                self.rank, self.geom.layers
            ));
        }
        let mut previous: Option<u16> = None;
        for &layer in full_layers {
            if u32::from(layer) >= self.geom.layers {
                return Err(format!(
                    "global request {req} lists full layer {layer}, outside rank {}'s {} trunk \
                     layer(s)",
                    self.rank, self.geom.layers
                ));
            }
            if let Some(previous) = previous {
                if layer <= previous {
                    return Err(format!(
                        "global request {req}'s full layers must be strictly ascending (the \
                         indexer-K address is the position in the set): {layer} follows \
                         {previous}"
                    ));
                }
            }
            previous = Some(layer);
        }
        let needed = full_layers.len() as u64;
        let reserved = u64::from(self.geom.full_layers);
        if needed > reserved {
            let row_bytes = u64::from(self.geom.row_bytes);
            // The first layer whose position falls outside the reserved region is
            // the one the route would have to drop, so the refusal names it too.
            let first_outside = full_layers[reserved as usize];
            return Err(format!(
                "global request {req} needs {needed} indexer-K position(s) per token \
                 ({} B), but rank {}'s arena reserves {reserved} ({} B): full layer \
                 {first_outside} at full_index={reserved} would fall outside the block \
                 ({} row(s) per token over the reserved region)",
                needed * row_bytes,
                self.rank,
                reserved * row_bytes,
                needed - reserved
            ));
        }
        Ok(())
    }

    /// Judge the position count against the blocks this request's slot actually
    /// placed: a position past the placed table would be a device refusal after the
    /// earlier positions were already written. The slot is the bridge's own
    /// translation of the global request id.
    fn check_position_capacity(&self, req: u32, positions: u32) -> Result<(), String> {
        let slot = self.bridge.slot_of(req).ok_or_else(|| {
            format!(
                "global request {req} is not registered in rank {}'s arena; its rows have no \
                 device row to resolve through",
                self.rank
            )
        })?;
        let placed = self.pool.owned(slot).map(|set| set.blocks.len()).unwrap_or(0);
        let needed = positions.div_ceil(self.geom.block_tokens) as usize;
        if placed < needed {
            return Err(format!(
                "global request {req}'s {positions} position(s) need {needed} block(s) of {} \
                 token(s), but rank {}'s arena placed {placed}",
                self.geom.block_tokens, self.rank
            ));
        }
        Ok(())
    }

    /// The row route's ownership gate: the same frozen refusal the placement gate
    /// returns, counted on the row route's own counter.
    fn row_gate(&mut self, req: u32, own: &ReqOwnership) -> DpAttnResult<()> {
        match own.gate_read(req, self.rank) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.row_refusals += 1;
                Err(e)
            }
        }
    }

    /// Count a device-side row refusal and render it as the named engine error.
    fn row_refusal(&mut self, message: String) -> DpAttnError {
        self.row_refusals += 1;
        named(message)
    }

    pub fn pool(&self) -> &BlockPool {
        &self.pool
    }

    /// Submit one real trunk payload write through the retained arena's gate.
    /// The callback receives this arena's device only after ownership and capacity
    /// pass. A failed launch never increments a successful row witness.
    pub(crate) fn submit_trunk_write<F>(
        &mut self, req: u32, own: &ReqOwnership, position: u32, indexer: bool, write: F,
    ) -> DpAttnResult<()>
    where F: FnOnce(&mut D) -> Fp8Result<()> {
        self.row_gate(req, own)?;
        self.check_position_capacity(req, position.checked_add(1)
            .ok_or_else(|| named("trunk position overflow".into()))?)
            .map_err(|message| self.row_refusal(message))?;
        write(&mut self.dev).map_err(|e| self.row_refusal(format!("trunk payload write: {e}")))?;
        if indexer { self.indexer_rows_written += 1; } else { self.kv_rows_written += 1; }
        Ok(())
    }

    /// Submit one actual graph containing one MLA write and optionally one
    /// indexer write. Both original write scopes pass before submission; neither
    /// successful row witness is advanced when the actual graph callback fails.
    pub(crate) fn submit_trunk_graph_write<F,E>(&mut self,req:u32,own:&ReqOwnership,position:u32,indexer:bool,submit:F)->DpAttnResult<()>
    where F:FnOnce(&mut D)->std::result::Result<(),E>,E:std::fmt::Display {
        self.row_gate(req,own)?;
        let positions=position.checked_add(1).ok_or_else(||named("trunk graph position overflow".into()))?;
        self.check_position_capacity(req,positions).map_err(|message|self.row_refusal(message))?;
        if indexer {
            self.row_gate(req,own)?;
            self.check_position_capacity(req,positions).map_err(|message|self.row_refusal(message))?;
        }
        let kv=self.kv_rows_written.checked_add(1).ok_or_else(||named("trunk graph MLA row counter overflow".into()))?;
        let indices=if indexer {self.indexer_rows_written.checked_add(1).ok_or_else(||named("trunk graph indexer row counter overflow".into()))?}else{self.indexer_rows_written};
        submit(&mut self.dev).map_err(|e|self.row_refusal(format!("trunk graph payload writes: {e}")))?;
        self.kv_rows_written=kv;self.indexer_rows_written=indices;
        Ok(())
    }

    pub fn device(&self) -> &D {
        &self.dev
    }

    /// The global block ids this rank has placed, in placement order.
    pub fn blocks(&self) -> &[u32] {
        self.bridge.blocks()
    }

    /// The placement gate plus the request's device-row registration.
    ///
    /// The **first** statement is [`ReqOwnership::gate_read`], so a foreign or
    /// unadmitted request is refused (the frozen [`DpAttnError::CrossRank`] /
    /// [`DpAttnError::NotAdmitted`]) before any rank-local state or device row is
    /// touched. Registration also judges the joint condition's device half (`row
    /// < table_stride`) and the local slot capacity. When the pool already holds
    /// the request's blocks the device row is registered here; otherwise the row
    /// is written by the first [`Self::alloc`] that gives the request blocks.
    pub fn attach(&mut self, req: u32, own: &ReqOwnership) -> DpAttnResult<()> {
        self.placement_gate(req, own)?;
        let slot = self.bridge.register(req)?;
        let locals = self
            .pool
            .owned(slot)
            .map(|set| set.blocks.clone())
            .unwrap_or_default();
        if locals.is_empty() {
            return Ok(());
        }
        self.place_row(req, &locals)?;
        Ok(())
    }

    /// The placement gate plus a block allocation, returning **global** block ids.
    ///
    /// The gate runs first, so a foreign request never allocates a block and
    /// never writes a device row. The pool still allocates in its local id space;
    /// the bridge translates the result and registers the device row under the
    /// global request id (the gate key).
    pub fn alloc(&mut self, req: u32, n: u32, own: &ReqOwnership) -> DpAttnResult<Vec<u32>> {
        self.placement_gate(req, own)?;
        let slot = self.bridge.register(req)?;
        let locals = self.pool.alloc(n).map_err(DpAttnError::from)?;
        let set = BlockSet {
            req_slot: slot,
            epoch: self.pool.slot_epoch(slot),
            blocks: locals.clone(),
        };
        self.pool
            .attach_owned(&set)
            .map_err(DpAttnError::from)?;
        self.place_row(req, &locals)
    }

    /// [`Self::alloc`] for a request whose table starts with `borrowed` local blocks the
    /// prefix cache holds: `n` fresh blocks follow them. Returns the global table.
    pub fn alloc_with_borrowed(
        &mut self,
        req: u32,
        borrowed: &[u32],
        n: u32,
        own: &ReqOwnership,
    ) -> DpAttnResult<Vec<u32>> {
        if borrowed.is_empty() {
            return self.alloc(req, n, own);
        }
        self.placement_gate(req, own)?;
        let slot = self.bridge.register(req)?;
        let fresh = self.pool.alloc(n).map_err(DpAttnError::from)?;
        let mut locals = borrowed.to_vec();
        locals.extend_from_slice(&fresh);
        let set = BlockSet { req_slot: slot, epoch: self.pool.slot_epoch(slot), blocks: locals.clone() };
        if let Err(e) = self.pool.attach_with_borrowed(&set, borrowed.len() as u32) {
            // Nothing is attached: give the fresh blocks back before refusing.
            let back = BlockSet { req_slot: slot, epoch: set.epoch, blocks: fresh };
            let _ = self.pool.free(&back);
            return Err(DpAttnError::from(e));
        }
        let globals = locals.iter().map(|&p| self.bridge.global_block(p)).collect::<DpAttnResult<Vec<_>>>()?;
        let globals = self.bridge.place_globals_shared(req, &globals, borrowed.len())?;
        self.write_row(req, &globals)?;
        Ok(globals)
    }

    /// The pool, for the prefix cache's holds (`tree_take` / `tree_drop` / `tree_alloc`).
    pub fn pool_mut(&mut self) -> &mut BlockPool {
        &mut self.pool
    }

    /// Retire the exact live request after all of its actual device readers end.
    ///
    /// # Safety
    /// No GPU operation may still read this request, its placement row, or any
    /// owned page. The owner must drain every participating stream first and
    /// permanently poison the service if a device clear fails. Do not call from
    /// capture or while an in-flight plan retains an external device pointer.
    pub unsafe fn retire_quiescent(
        &mut self,
        req: u32,
        set: &BlockSet,
        own: &ReqOwnership,
    ) -> DpAttnResult<()> {
        self.placement_gate(req, own)?;
        self.pool
            .check_retire_owned(set)
            .map_err(DpAttnError::from)?;
        let globals = set
            .blocks
            .iter()
            .map(|&p| self.bridge.global_block(p))
            .collect::<DpAttnResult<Vec<_>>>()?;
        if self.bridge.slot_of(req) != Some(set.req_slot)
            || self.bridge.request_of(set.req_slot) != Some(req)
            || self.bridge.req_blocks.get(&req) != Some(&globals)
            || self.written.get(&req) != Some(&globals)
            || globals
                .iter()
                .skip(self.pool.borrowed_len(set.req_slot) as usize)
                .any(|&p| self.bridge.block_owner(p) != Some(req))
        {
            return Err(named(
                "retirement request, generation, pool and actual placement row disagree".into(),
            ));
        }
        self.dev
            .clear_request_at(req)
            .map_err(|e| named(format!("request retirement device clear: {e}")))?;
        self.pool.retire_owned(set).map_err(DpAttnError::from)?;
        self.bridge.remove_retired(req, set.req_slot, &globals);
        self.written.remove(&req);
        Ok(())
    }

    /// Translate one request's local blocks, record them, and write its device
    /// row under the global request id (== the gate key).
    fn place_row(&mut self, req: u32, locals: &[u32]) -> DpAttnResult<Vec<u32>> {
        let globals = self.bridge.place_blocks(req, locals)?;
        self.write_row(req, &globals)?;
        Ok(globals)
    }

    /// The single device-row write: the id-space invariant is re-judged here (the
    /// bridge is the judge) and the device is called only after it passes. A
    /// repeat with the identical table is idempotent; a changed table is named.
    fn write_row(&mut self, row: u32, globals: &[u32]) -> DpAttnResult<()> {
        if row >= self.bridge.table_stride() {
            return Err(named(format!(
                "global request {row} exceeds this rank's device table (table_stride={})",
                self.bridge.table_stride()
            )));
        }
        if let Some(existing) = self.written.get(&row) {
            if existing.as_slice() == globals {
                return Ok(());
            }
            return Err(named(format!(
                "global request {row} is already registered with a different block table"
            )));
        }
        self.dev
            .attach_request_at(row, globals)
            .map_err(|e| DpAttnError::from(Error::new(e.to_string())))?;
        self.written.insert(row, globals.to_vec());
        Ok(())
    }
}

#[cfg(test)]
mod r1_payload_tests {
    use super::*;
    struct Device;
    impl ArenaDevice for Device {
        fn attach_request_at(&mut self, _: u32, _: &[u32]) -> Fp8Result<()> { Ok(()) }
    }
    #[test]
    fn retained_payload_gate_precedes_callback_and_counts_only_success() {
        let cfg = KvConfig { layers: 4, full_layers: vec![1, 3], block_tokens: 128,
            max_tokens: 128, dtype: crate::kv::KvDtype::Bf16 };
        let mut own = ReqOwnership::new(8).unwrap();
        own.admit(0, 0).unwrap(); own.admit(7, 7).unwrap();
        let geometry = RankGeometry::derive(7, 8, 1, 1, 8).unwrap();
        let mut arena = RankArena::new(7, geometry.local_geometry(&cfg).unwrap(), Device).unwrap();
        assert_eq!(arena.alloc(7, 1, &own).unwrap(), vec![7]);
        assert!(arena.submit_trunk_write(0, &own, 0, false, |_| panic!("foreign callback ran")).is_err());
        assert!(arena.submit_trunk_write(7, &own, 128, false, |_| panic!("capacity callback ran")).is_err());
        assert!(arena.submit_trunk_write(7, &own, 0, false, |_| Err(
            glm53_kernels::Fp8Error::Unsupported("negative payload probe"))).is_err());
        assert_eq!(arena.witness().kv_rows(), 0);
        arena.submit_trunk_write(7, &own, 0, false, |_| Ok(())).unwrap();
        arena.submit_trunk_write(7, &own, 0, true, |_| Ok(())).unwrap();
        assert_eq!(arena.kv_rows_written(), 1);
        assert_eq!(arena.indexer_k_rows_written(), 1);
        assert_eq!(arena.witness().kv_rows(), 2);
    }
}

#[cfg(test)]
mod paired_graph_write_tests {
    use super::*;
    #[derive(Default)]struct Device {submissions:Vec<(u32,bool)>}
    impl ArenaDevice for Device {fn attach_request_at(&mut self,_:u32,_:&[u32])->Fp8Result<()> {Ok(())}}
    fn setup()->(RankArena<Device>,ReqOwnership){
        let cfg=KvConfig{layers:78,full_layers:vec![0,4],block_tokens:128,max_tokens:128,dtype:crate::kv::KvDtype::Bf16};
        let mut own=ReqOwnership::new(8).unwrap();own.admit(0,0).unwrap();own.admit(7,7).unwrap();
        let geometry=RankGeometry::derive(7,8,1,1,8).unwrap();let mut arena=RankArena::new(7,geometry.local_geometry(&cfg).unwrap(),Device::default()).unwrap();arena.alloc(7,1,&own).unwrap();(arena,own)
    }
    #[test]fn graph_ownership_capacity_and_failure_precede_successful_row_witnesses(){
        let(mut arena,own)=setup();
        for indexer in [false,true] {
            assert!(arena.submit_trunk_graph_write::<_,&str>(0,&own,0,indexer,|_|panic!("foreign graph callback ran")).is_err());
            for position in [128,u32::MAX] {assert!(arena.submit_trunk_graph_write::<_,&str>(7,&own,position,indexer,|_|panic!("invalid-capacity graph callback ran")).is_err());}
            assert!(arena.submit_trunk_graph_write(7,&own,0,indexer,|_|Err("explicit failed graph submission")).is_err());
            assert_eq!((arena.kv_rows_written(),arena.indexer_k_rows_written()),(0,0));
        }
        assert!(arena.device().submissions.is_empty());
    }
    #[test]fn one_actual_callback_records_exactly_its_real_mla_and_optional_indexer_writes(){
        let(mut arena,own)=setup();
        for position in [0,3,127] {for indexer in [false,true] {
            arena.submit_trunk_graph_write(7,&own,position,indexer,|device|{device.submissions.push((position,indexer));Ok::<_,&str>(())}).unwrap();
        }}
        assert_eq!(arena.device().submissions,vec![(0,false),(0,true),(3,false),(3,true),(127,false),(127,true)]);
        assert_eq!((arena.kv_rows_written(),arena.indexer_k_rows_written(),arena.witness().kv_rows()),(6,3,9));
    }
}

#[cfg(test)]
mod quiescent_retirement_tests {
    use super::*;
    #[derive(Default)]
    struct Device {
        rows: BTreeMap<u32, Vec<u32>>,
        fail_clear: bool,
        clears: u32,
    }
    impl ArenaDevice for Device {
        fn attach_request_at(&mut self, row: u32, table: &[u32]) -> Fp8Result<()> {
            assert!(!self.rows.contains_key(&row));
            self.rows.insert(row, table.to_vec());
            Ok(())
        }
        fn clear_request_at(&mut self, row: u32) -> Fp8Result<()> {
            if self.fail_clear {
                return Err(glm53_kernels::Fp8Error::Unsupported(
                    "explicit clear failure",
                ));
            }
            assert!(self.rows.remove(&row).is_some());
            self.clears += 1;
            Ok(())
        }
    }
    fn setup() -> (RankArena<Device>, ReqOwnership) {
        let cfg = KvConfig {
            layers: 78,
            full_layers: vec![0, 4],
            block_tokens: 128,
            max_tokens: 256,
            dtype: crate::kv::KvDtype::Bf16,
        };
        let geometry = RankGeometry::derive(7, 8, 4, 2, 16).unwrap();
        (
            RankArena::new(7, geometry.local_geometry(&cfg).unwrap(), Device::default()).unwrap(),
            ReqOwnership::new(8).unwrap(),
        )
    }
    fn snapshot(arena: &RankArena<Device>) -> String {
        format!("{:?}/{:?}/{:?}", arena.pool, arena.bridge, arena.written)
    }
    #[test]
    fn repeated_real_page_slot_and_request_reuse_keeps_a_live_neighbour_unchanged() {
        let (mut arena, mut own) = setup();
        own.admit(15, 7).unwrap();
        arena.alloc(15, 2, &own).unwrap();
        let neighbour = arena.pool.owned(0).unwrap().clone();
        let neighbour_row = arena.device().rows[&15].clone();
        let mut old = None;
        for turn in 0..128 {
            let seq = 15 + turn * 8;
            own.admit(7, seq).unwrap();
            let blocks = arena.alloc(7, 2, &own).unwrap();
            let slot = arena.bridge.slot_of(7).unwrap();
            let set = arena.pool.owned(slot).unwrap().clone();
            assert_eq!(slot, 1);
            assert_eq!(set.epoch, turn as u32);
            if let Some(previous) = &old {
                let before = snapshot(&arena);
                assert!(unsafe { arena.retire_quiescent(7, previous, &own) }.is_err());
                assert_eq!(snapshot(&arena), before);
            }
            assert_eq!(blocks, vec![30, 31]);
            unsafe { arena.retire_quiescent(7, &set, &own) }.unwrap();
            own.retire(7, seq).unwrap();
            assert_eq!(arena.pool.owned(0), Some(&neighbour));
            assert_eq!(arena.device().rows[&15], neighbour_row);
            assert_eq!(arena.bridge.registered(), 1);
            assert_eq!(arena.pool.free_count(), 2);
            assert_eq!(arena.bridge.blocks(), neighbour_row);
            assert_eq!(arena.device().clears, turn as u32 + 1);
            assert!(own.gate_read(7, 7).is_err());
            old = Some(set);
        }
    }
    #[test]
    fn refusal_and_device_failure_preserve_all_cpu_pool_and_bridge_state() {
        let (mut arena, mut own) = setup();
        own.admit(0, 0).unwrap();
        own.admit(7, 7).unwrap();
        arena.alloc(7, 2, &own).unwrap();
        let set = arena.pool.owned(0).unwrap().clone();
        let before = snapshot(&arena);
        assert!(unsafe { arena.retire_quiescent(0, &set, &own) }.is_err());
        let mut wrong = set.clone();
        wrong.blocks.reverse();
        assert!(unsafe { arena.retire_quiescent(7, &wrong, &own) }.is_err());
        let mut wrong = set.clone();
        wrong.req_slot = 1;
        assert!(unsafe { arena.retire_quiescent(7, &wrong, &own) }.is_err());
        assert_eq!(snapshot(&arena), before);
        assert_eq!(arena.device().clears, 0);
        arena.dev.fail_clear = true;
        assert!(unsafe { arena.retire_quiescent(7, &set, &own) }.is_err());
        assert_eq!(snapshot(&arena), before);
        assert_eq!(arena.device().rows.len(), 1);
        arena.dev.fail_clear = false;
        unsafe { arena.retire_quiescent(7, &set, &own) }.unwrap();
        assert_eq!(arena.pool.free_count(), 4);
    }
    #[test]
    fn admission_sequence_retirement_cannot_remove_a_reused_identity() {
        let mut own = ReqOwnership::new(8).unwrap();
        own.admit(7, 7).unwrap();
        assert!(own.retire(7, 15).is_err());
        assert_eq!(own.admission_seq(7), Some(7));
        assert_eq!(own.owner_rank(7).unwrap(), 7);
        own.retire(7, 7).unwrap();
        assert!(own.retire(7, 7).is_err());
        own.admit(7, 15).unwrap();
        assert!(own.retire(7, 7).is_err());
        assert_eq!(own.admission_seq(7), Some(15));
        assert!(own.admit(15, 8).is_err());
    }
}
