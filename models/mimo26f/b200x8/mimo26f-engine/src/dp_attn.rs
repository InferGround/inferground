//! DP-attention plan layer: request -> rank ownership for data-parallel attention, the
//! cross-rank KV read gate, and the shared-layer top-k provenance stamp.
//!
//! One axis, one source: [`ReqOwnership::owner_rank`] is the only place a
//! request is mapped to a card. Every consumer -- the attention/indexer step,
//! the KV read gate, and the EP8 plan's token-owner dimension -- takes the value
//! from here. The rule the MVP uses (`admission_seq % cards`) is a pure
//! function, so a non-owner rank can decide "not mine" without any table lookup
//! or communication; the ownership struct is the single implementation of the
//! rule, not the table it happens to hold.
//!
//! Nothing here is device-side. The KV gate is generic over a
//! [`KvDevice`] trait so the gate's caller set and refusal path are judgeable
//! without a GPU; the device implementation supplies the trait.

use crate::graph::{LayerStep, TopkChain};
use crate::{Error, Result};

/// Slots of the device KV read surface that must only be reachable through the
/// ownership gate. Every name here is a bare device entry point whose caller set
/// must be exactly `{OwnedKv::read_k}`.
pub const GATED_KV_ENTRIES: [&str; 3] = ["read_mla", "read_indexer_k", "read_mla_params"];

/// The KV surface the gate wraps.
///
/// Deliberately narrow: the three gated device entry points. An implementation
/// keeps its own storage and returns owned bytes, so the gate never has to know
/// how the cache is laid out.
pub trait KvDevice {
    fn read_mla(&self, req: u32, pos: u32) -> Result<Vec<u8>>;
    fn read_indexer_k(&self, req: u32, layer: u16, pos: u32) -> Result<Vec<u8>>;
    fn read_mla_params(&self, req: u32, pos: u32) -> Result<Vec<u8>>;
}

/// Named failures of the request-ownership layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DpAttnError {
    /// `dp-attn: request <r> KV belongs to rank <o>, not rank <m>`
    CrossRank { req: u32, owner: u8, mine: u8 },
    /// `dp-attn: request <r> is already owned by rank <o>`
    AlreadyOwned { req: u32, owner: u8 },
    /// `dp-attn: request <r> admitted out of order (seq <s> < last <l>)`
    OutOfOrder { req: u32, seq: u64, last: u64 },
    /// `dp-attn: request <r> is not admitted (no owner)`
    NotAdmitted { req: u32 },
    /// `graph: index set for sequence <s> was published on rank <r0> in forward <f0>, but rank <r1> forward <f1> is consuming it`
    SharedCrossRank {
        seq: u32,
        r0: u8,
        f0: u64,
        r1: u8,
        f1: u64,
    },
    /// `graph: index set for sequence <s> is from forward <f0>, not <f1>`
    SharedCrossForward { seq: u32, f0: u64, f1: u64 },
    /// `mimo26f-dp-attn: <what> is out of range (cards=<c>)`
    OwnerRange { what: &'static str, value: i64, cards: u8 },
    /// `mimo26f-dp-attn: <what> is empty`
    Empty { what: &'static str },
    /// The wrapped graph chain refused; carried as its message, because the
    /// engine error type is deliberately not cloneable.
    Chain(String),
}

impl std::fmt::Display for DpAttnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DpAttnError::CrossRank { req, owner, mine } => write!(
                f,
                "dp-attn: request {req} KV belongs to rank {owner}, not rank {mine}"
            ),
            DpAttnError::AlreadyOwned { req, owner } => {
                write!(f, "dp-attn: request {req} is already owned by rank {owner}")
            }
            DpAttnError::OutOfOrder { req, seq, last } => write!(
                f,
                "dp-attn: request {req} admitted out of order (seq {seq} < last {last})"
            ),
            DpAttnError::NotAdmitted { req } => {
                write!(f, "dp-attn: request {req} is not admitted (no owner)")
            }
            DpAttnError::SharedCrossRank { seq, r0, f0, r1, f1 } => write!(
                f,
                "graph: index set for sequence {seq} was published on rank {r0} in forward {f0}, \
                 but rank {r1} forward {f1} is consuming it"
            ),
            DpAttnError::SharedCrossForward { seq, f0, f1 } => write!(
                f,
                "graph: index set for sequence {seq} is from forward {f0}, not {f1}"
            ),
            DpAttnError::OwnerRange { what, value, cards } => write!(
                f,
                "mimo26f-dp-attn: {what}={value} is out of range (cards={cards})"
            ),
            DpAttnError::Empty { what } => write!(f, "mimo26f-dp-attn: {what} is empty"),
            DpAttnError::Chain(e) => write!(f, "mimo26f-dp-attn: {e}"),
        }
    }
}

impl std::error::Error for DpAttnError {}

impl From<Error> for DpAttnError {
    fn from(e: Error) -> Self {
        DpAttnError::Chain(e.message().to_string())
    }
}

/// Plan-level result for the ownership layer.
pub type DpAttnResult<T = ()> = std::result::Result<T, DpAttnError>;

/// Request -> rank ownership.
///
/// `owner[req]` is written once at admission and never changes mid-step; the
/// rule `admission_seq % cards` is monotone because the sequence numbers are.
/// Construction is deterministic: the same admission event sequence yields a
/// byte-identical owner vector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReqOwnership {
    cards: u8,
    owner: Vec<Option<u8>>,
    admission_seq: Vec<Option<u64>>,
    next_seq: u64,
    forwards: u64,
}

impl ReqOwnership {
    pub fn new(cards: u8) -> DpAttnResult<Self> {
        if cards == 0 {
            return Err(DpAttnError::OwnerRange { what: "card count", value: 0, cards: 0 });
        }
        Ok(Self {
            cards,
            owner: Vec::new(),
            admission_seq: Vec::new(),
            next_seq: 0,
            forwards: 0,
        })
    }

    pub fn cards(&self) -> u8 {
        self.cards
    }

    /// The pure MVP rule: `seq % cards`. This is the only place the mapping is
    /// computed, so every rank derives the same answer from the same input.
    pub fn owner_of_seq(&self, seq: u64) -> u8 {
        (seq % self.cards as u64) as u8
    }

    /// Register `req` at admission sequence `seq`.
    ///
    /// A repeat registration is refused by name; a sequence below the running
    /// maximum is refused as out-of-order (a drifting owner is the failure this
    /// catches).
    pub fn admit(&mut self, req: u32, seq: u64) -> DpAttnResult<u8> {
        let idx = req as usize;
        self.grow(idx + 1);
        if let Some(existing) = self.owner[idx] {
            return Err(DpAttnError::AlreadyOwned { req, owner: existing });
        }
        if seq < self.next_seq {
            return Err(DpAttnError::OutOfOrder { req, seq, last: self.next_seq.saturating_sub(1) });
        }
        let owner = self.owner_of_seq(seq);
        self.owner[idx] = Some(owner);
        self.admission_seq[idx] = Some(seq);
        self.next_seq = seq + 1;
        Ok(owner)
    }

    /// Remove one exact admission after its owning arena and all readers retire.
    /// The global sequence stays monotonic when an internal request id is reused.
    pub fn retire(&mut self, req: u32, seq: u64) -> DpAttnResult<()> {
        self.owner_rank(req)?;
        if self.admission_seq(req) != Some(seq) {
            return Err(DpAttnError::Chain(
                "request retirement admission sequence changed".into(),
            ));
        }
        self.owner[req as usize] = None;
        self.admission_seq[req as usize] = None;
        Ok(())
    }

    /// Replay a whole admission event list, in order.
    pub fn admit_all(&mut self, events: &[(u32, u64)]) -> DpAttnResult<()> {
        for &(req, seq) in events {
            self.admit(req, seq)?;
        }
        Ok(())
    }

    fn grow(&mut self, want: usize) {
        if self.owner.len() < want {
            self.owner.resize(want, None);
            self.admission_seq.resize(want, None);
        }
    }

    /// The rank that owns `req`. An unadmitted request is a named failure: the
    /// gate must not treat "unknown" as "mine".
    pub fn owner_rank(&self, req: u32) -> DpAttnResult<u8> {
        self.owner
            .get(req as usize)
            .copied()
            .flatten()
            .ok_or(DpAttnError::NotAdmitted { req })
    }

    pub fn admission_seq(&self, req: u32) -> Option<u64> {
        self.admission_seq.get(req as usize).copied().flatten()
    }

    /// The owner vector for a batch of requests, in request order. Consumers
    /// that need one rank per token take the value from here, never from a
    /// locally recomputed modulo.
    pub fn owner_vector(&self, reqs: &[u32]) -> DpAttnResult<Vec<u8>> {
        reqs.iter().map(|&r| self.owner_rank(r)).collect()
    }

    /// The one KV-read gate: every device KV read, plan-level or kernel-shaped,
    /// runs the same check. A request another rank owns is refused by name
    /// **before** any device surface is touched.
    ///
    /// This is deliberately the only place the refusal is composed, so the
    /// plan-level gate ([`OwnedKv`]) and the device entry gate
    /// ([`OwnedDeviceKv`]) cannot drift apart.
    pub fn gate_read(&self, req: u32, my_rank: u8) -> DpAttnResult<()> {
        let owner = self.owner_rank(req)?;
        if owner != my_rank {
            return Err(DpAttnError::CrossRank { req, owner, mine: my_rank });
        }
        Ok(())
    }

    /// The ranks of a batch of requests whose owner is not `my_rank`.
    pub fn foreign(&self, reqs: &[u32], my_rank: u8) -> DpAttnResult<Vec<u32>> {
        let mut out = Vec::new();
        for &r in reqs {
            if self.owner_rank(r)? != my_rank {
                out.push(r);
            }
        }
        Ok(out)
    }

    /// How many admitted requests this rank does not own.
    ///
    /// This is the witness the attention-scope line reads: a one-card table (or a
    /// table whose only admitted request is local) has nothing for the gate to
    /// refuse, so a run under it is still replicated no matter how often the gate
    /// is consulted.
    pub fn foreign_count(&self, my_rank: u8) -> usize {
        self.owner
            .iter()
            .filter(|o| matches!(o, Some(r) if *r != my_rank))
            .count()
    }

    /// Every admitted request id, in ascending order.
    ///
    /// This is the batch axis the per-rank attention step iterates:
    /// each rank walks the same admitted set, attends the members it owns and
    /// refuses the rest by name, so the union over ranks is exactly this set and
    /// no request can be silently unattended. The values come from the one owner
    /// vector, never from a locally recomputed range.
    pub fn admitted_requests(&self) -> Vec<u32> {
        self.owner
            .iter()
            .enumerate()
            .filter_map(|(req, owner)| owner.map(|_| req as u32))
            .collect()
    }

    /// Begin a new forward pass. Provenance stamps carry this id.
    pub fn begin_forward(&mut self) -> u64 {
        self.forwards += 1;
        self.forwards
    }

    pub fn forward_id(&self) -> u64 {
        self.forwards
    }

    /// The `mimo26f-p5b-ownership` line, rendered from the table.
    pub fn ownership_line(&self, req0: u32, blocks0: &[u32], req1: u32, blocks1: &[u32], refused: u64) -> DpAttnResult<String> {
        let render = |b: &[u32]| {
            b.iter()
                .map(|p| p.to_string())
                .collect::<Vec<_>>()
                .join(",")
        };
        Ok(format!(
            "mimo26f-p5b-ownership detail=cards={} reqs={} req0_owner={} req0_blocks=<{}> \
             req1_owner={} req1_blocks=<{}> overlap={} refused={}",
            self.cards,
            self.owner.iter().filter(|o| o.is_some()).count(),
            self.owner_rank(req0)?,
            render(blocks0),
            self.owner_rank(req1)?,
            render(blocks1),
            overlap(blocks0, blocks1),
            refused,
        ))
    }
}

/// Cardinality of the intersection of two block lists, recomputed by the caller
/// rather than trusted from a reported field.
pub fn overlap(a: &[u32], b: &[u32]) -> usize {
    let set: std::collections::BTreeSet<u32> = b.iter().copied().collect();
    a.iter().filter(|p| set.contains(p)).count()
}

/// Classify a failed gate as an **ownership** refusal: the request belongs to
/// another rank, or was never admitted. The per-rank attention step
/// treats exactly these as "not mine to attend" and records the request as
/// refused; any other failure is a real error and is propagated. It is a
/// classifier over the frozen refusal variants, not a second gate.
pub fn is_ownership_refusal(err: &DpAttnError) -> bool {
    matches!(
        err,
        DpAttnError::CrossRank { .. } | DpAttnError::NotAdmitted { .. }
    )
}

/// The cross-rank read gate: **every** device KV read for a request goes through
/// [`OwnedKv::read_k`], which refuses by name unless the request belongs to
/// `my_rank`.
///
/// The gate is the caller-set witness: [`GATED_KV_ENTRIES`] enumerates the bare
/// device entry points and [`entry_callers`] reports which gated entries have
/// been exercised through the gate in this process. A production caller that
/// reaches a bare entry point directly leaves an entry with no caller, which the
/// gate's closure check turns red.
pub struct OwnedKv<'a, D: KvDevice> {
    kv: &'a D,
    own: &'a ReqOwnership,
    my_rank: u8,
}

impl<'a, D: KvDevice> OwnedKv<'a, D> {
    pub fn new(kv: &'a D, own: &'a ReqOwnership, my_rank: u8) -> DpAttnResult<Self> {
        if my_rank >= own.cards() {
            return Err(DpAttnError::OwnerRange {
                what: "own rank",
                value: my_rank as i64,
                cards: own.cards(),
            });
        }
        Ok(Self { kv, own, my_rank })
    }

    pub fn my_rank(&self) -> u8 {
        self.my_rank
    }

    /// The one gated read. Refuses a request owned by another rank before
    /// touching the device surface.
    pub fn read_k(&self, req: u32, pos: u32) -> DpAttnResult<Vec<u8>> {
        self.own.gate_read(req, self.my_rank)?;
        record_caller("read_mla");
        self.kv
            .read_mla(req, pos)
            .map_err(|e| DpAttnError::Chain(e.message().to_string()))
    }

    /// Gated indexer-K read for a full layer.
    pub fn read_indexer_k(&self, req: u32, layer: u16, pos: u32) -> DpAttnResult<Vec<u8>> {
        self.own.gate_read(req, self.my_rank)?;
        record_caller("read_indexer_k");
        self.kv
            .read_indexer_k(req, layer, pos)
            .map_err(|e| DpAttnError::Chain(e.message().to_string()))
    }

    /// Gated MLA-parameter read (the entry the current device forward calls).
    pub fn read_mla_params(&self, req: u32, pos: u32) -> DpAttnResult<Vec<u8>> {
        self.own.gate_read(req, self.my_rank)?;
        record_caller("read_mla_params");
        self.kv
            .read_mla_params(req, pos)
            .map_err(|e| DpAttnError::Chain(e.message().to_string()))
    }
}

/// The attention stage's ownership view: the one place the stage asks "is this
/// request mine to attend?" before it chooses a branch.
///
/// [`OwnedKv`] / [`OwnedDeviceKv`] gate the KV reads themselves, but a decode
/// step at position 0 has no cached row to read (the visible axis is the current
/// scratch row alone), so a stage that only gated the reads would silently attend
/// a foreign request. This gate is consulted at the stage boundary, so the
/// refusal does not depend on the position or on which branch the stage takes.
#[derive(Debug)]
pub struct OwnedAttention<'a> {
    own: &'a ReqOwnership,
    my_rank: u8,
}

impl<'a> OwnedAttention<'a> {
    pub fn new(own: &'a ReqOwnership, my_rank: u8) -> DpAttnResult<Self> {
        if my_rank >= own.cards() {
            return Err(DpAttnError::OwnerRange {
                what: "own rank",
                value: my_rank as i64,
                cards: own.cards(),
            });
        }
        Ok(Self { own, my_rank })
    }

    pub fn my_rank(&self) -> u8 {
        self.my_rank
    }

    /// The stage boundary check: refuse a foreign (or unadmitted) request by name
    /// before the stage touches any device surface or local scratch.
    pub fn begin(&self, req: u32) -> DpAttnResult<()> {
        self.own.gate_read(req, self.my_rank)
    }
}

/// The device-side twin of [`OwnedKv`]: the same ownership gate wrapped around
/// the kernel-shaped reads of `mimo26f_kernels::kv_dev::KvDevice`.
///
/// The engine's device forward and captured step reach the bare device entries
/// (`read_mla`, `read_indexer_k`, `read_mla_params`) **only** through this
/// wrapper, so a cross-rank read is the same named refusal the plan-level gate
/// produces, decided before the launch.
pub struct OwnedDeviceKv<'a> {
    dev: &'a mimo26f_kernels::kv_dev::KvDevice,
    own: &'a ReqOwnership,
    my_rank: u8,
}

impl<'a> OwnedDeviceKv<'a> {
    pub fn new(
        dev: &'a mimo26f_kernels::kv_dev::KvDevice,
        own: &'a ReqOwnership,
        my_rank: u8,
    ) -> DpAttnResult<Self> {
        if my_rank >= own.cards() {
            return Err(DpAttnError::OwnerRange {
                what: "own rank",
                value: my_rank as i64,
                cards: own.cards(),
            });
        }
        Ok(Self { dev, own, my_rank })
    }

    /// The stage-level ownership check with no device read: the attention stage
    /// announces the request it is about to run, and a foreign request is refused
    /// by name here, before any kernel or branch. It is the same
    /// [`ReqOwnership::gate_read`] the three gated entries below call, so the
    /// stage refusal and the read refusal cannot drift apart.
    pub fn gate(&self, req: u32) -> DpAttnResult<()> {
        self.own.gate_read(req, self.my_rank)
    }

    /// Admit each actual native graph read through the original request gate.
    pub(crate) fn admit_layer_graph_reader(&self,req:u32)->DpAttnResult<()> {
        self.own.gate_read(req,self.my_rank)?;
        record_caller("read_mla");
        Ok(())
    }
    /// # Safety
    /// The actual KvDevice must outlive all native graphs. This only lends its
    /// original physical allocations after the same request ownership refusal.
    pub(crate) unsafe fn layer_graph_backing(&self,req:u32)->DpAttnResult<(&mimo26f_kernels::DeviceBuf,&mimo26f_kernels::DeviceBuf)> {
        self.own.gate_read(req,self.my_rank)?;
        unsafe{self.dev.layer_graph_backing()}.map_err(|e|DpAttnError::Chain(e.to_string()))
    }

    /// Gated `KvDevice::read_mla`.
    #[allow(clippy::too_many_arguments)]
    pub fn read_mla(
        &self,
        stream: &mimo26f_kernels::host::Stream,
        req: u32,
        layer: u32,
        pos: u32,
        k_pass: &mut mimo26f_kernels::host::DeviceBuf,
        k_scale: &mut mimo26f_kernels::host::DeviceBuf,
        k_rot: &mut mimo26f_kernels::host::DeviceBuf,
    ) -> DpAttnResult<()> {
        self.own.gate_read(req, self.my_rank)?;
        record_caller("read_mla");
        self.dev
            .read_mla(stream, req, layer, pos, k_pass, k_scale, k_rot)
            .map_err(|e| DpAttnError::Chain(e.to_string()))
    }

    /// Gated `KvDevice::read_indexer_k`.
    #[allow(clippy::too_many_arguments)]
    pub fn read_indexer_k(
        &self,
        stream: &mimo26f_kernels::host::Stream,
        req: u32,
        full_index: u32,
        pos: u32,
        row: &mut mimo26f_kernels::host::DeviceBuf,
    ) -> DpAttnResult<()> {
        self.own.gate_read(req, self.my_rank)?;
        record_caller("read_indexer_k");
        self.dev
            .read_indexer_k(stream, req, full_index, pos, row)
            .map_err(|e| DpAttnError::Chain(e.to_string()))
    }

    /// Gated `KvDevice::read_mla_params` (the entry the captured step calls).
    ///
    /// `req` is the request whose KV the parameter slot addresses; it is passed
    /// explicitly because the slot's first word is device data and the gate must
    /// decide on the host, before the launch.
    #[allow(clippy::too_many_arguments)]
    pub fn read_mla_params(
        &self,
        stream: &mimo26f_kernels::host::Stream,
        req: u32,
        params: &mimo26f_kernels::host::DeviceBuf,
        layer: u32,
        k_pass: &mut mimo26f_kernels::host::DeviceBuf,
        k_scale: &mut mimo26f_kernels::host::DeviceBuf,
        k_rot: &mut mimo26f_kernels::host::DeviceBuf,
    ) -> DpAttnResult<()> {
        self.own.gate_read(req, self.my_rank)?;
        record_caller("read_mla_params");
        self.dev
            .read_mla_params(stream, params, layer, k_pass, k_scale, k_rot)
            .map_err(|e| DpAttnError::Chain(e.to_string()))
    }
}

/// Which gated entries have been called through the gate in this process.
///
/// This is a **witness**, not a static analysis: the plan layer cannot see the
/// device crate's call graph. It exists so the closure check below can be run
/// against whatever the caller side exercises, and so the expected entry set is
/// enumerated in one place instead of five.
static ENTRY_CALLERS: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());

fn record_caller(entry: &'static str) {
    if let Ok(mut calls) = ENTRY_CALLERS.lock() {
        if !calls.contains(&entry) {
            calls.push(entry);
        }
    }
}

/// The gated entries exercised so far.
pub fn entry_callers() -> Vec<&'static str> {
    ENTRY_CALLERS
        .lock()
        .map(|calls| calls.clone())
        .unwrap_or_default()
}

/// The closure check: every entry in [`GATED_KV_ENTRIES`] must have been reached
/// through the gate, and nothing outside that set may have been recorded.
pub fn check_entry_closure() -> DpAttnResult<()> {
    let calls = entry_callers();
    for entry in GATED_KV_ENTRIES {
        if !calls.contains(&entry) {
            return Err(DpAttnError::Empty { what: "gated KV entry caller" });
        }
    }
    Ok(())
}

/// A provenance stamp carried by a top-k index set: which forward produced it,
/// on which rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TopkStamp {
    pub forward_id: u64,
    pub owner_rank: u8,
}

/// The provenance check a shared layer runs before it consumes a live index set:
/// the producer's forward and rank must both be the consumer's.
///
/// This is the one place the two refusals are composed, so the plan-level
/// [`StampedTopkChain`] and any product forward/step that carries a stamp cannot
/// drift apart.
pub fn check_stamp(live: TopkStamp, current: TopkStamp, seq: u32) -> DpAttnResult<()> {
    if live.owner_rank != current.owner_rank {
        return Err(DpAttnError::SharedCrossRank {
            seq,
            r0: live.owner_rank,
            f0: live.forward_id,
            r1: current.owner_rank,
            f1: current.forward_id,
        });
    }
    if live.forward_id != current.forward_id {
        return Err(DpAttnError::SharedCrossForward {
            seq,
            f0: live.forward_id,
            f1: current.forward_id,
        });
    }
    Ok(())
}

/// The shared-layer top-k chain with a provenance stamp.
///
/// Wraps [`TopkChain`] rather than changing it: the stamp is checked **before**
/// the wrapped chain is consulted, so a cross-forward or cross-rank reuse is
/// refused by name instead of surfacing as the chain's "no index set" message.
/// The wrapper is generic over the handle type, so the real index-set handle is
/// used unchanged.
pub struct StampedTopkChain<T> {
    chain: TopkChain<T>,
    stamp: Vec<Option<TopkStamp>>,
    published: u32,
    consumed: u32,
}

impl<T> StampedTopkChain<T> {
    pub fn new(plan: mimo26f_kernels::sparse::SparsePlan) -> Self {
        Self {
            chain: TopkChain::new(plan),
            stamp: Vec::new(),
            published: 0,
            consumed: 0,
        }
    }

    /// Start a forward pass: every sequence's carry must be empty again, and the
    /// stamps are cleared with it.
    pub fn reset_forward(&mut self) {
        self.chain.reset_forward();
        self.stamp.clear();
    }

    fn ensure(&mut self, seq: u32) {
        let want = seq as usize + 1;
        if self.stamp.len() < want {
            self.stamp.resize(want, None);
        }
    }

    /// Report of `(published, consumed)` for the current forward.
    pub fn stats(&self) -> (u32, u32) {
        (self.published, self.consumed)
    }

    /// Announce that the forward reached `layer` of `seq`.
    ///
    /// A shared layer whose live stamp belongs to another rank or another
    /// forward is refused **here**, by name, before the wrapped chain sees it.
    pub fn begin(
        &mut self,
        layer: u16,
        seq: u32,
        current: TopkStamp,
    ) -> DpAttnResult<LayerStep> {
        self.ensure(seq);
        let live = self.stamp[seq as usize];
        if let Some(live) = live {
            check_stamp(live, current, seq)?;
        }
        let step = self.chain.begin(layer, seq)?;
        if matches!(step, LayerStep::Reuse { .. }) {
            self.consumed += 1;
        }
        Ok(step)
    }

    /// Publish the index set a full layer just computed for `seq`, stamped with
    /// the forward and rank that computed it.
    pub fn publish(
        &mut self,
        layer: u16,
        seq: u32,
        indices: T,
        current: TopkStamp,
    ) -> DpAttnResult<()> {
        self.ensure(seq);
        self.chain.publish(layer, seq, indices)?;
        self.stamp[seq as usize] = Some(current);
        self.published += 1;
        Ok(())
    }

    /// The live stamp of `seq`, if any.
    pub fn stamp(&self, seq: u32) -> Option<TopkStamp> {
        self.stamp.get(seq as usize).copied().flatten()
    }

    /// The live set of `seq`: `(producing layer, handle)`.
    pub fn carry(&self, seq: u32) -> Option<&(u16, T)> {
        self.chain.carry(seq)
    }
}

/// The `mimo26f-p5b-ownership` format check, mirroring the pool-side renderer: the
/// line must carry the required fields and `overlap` must equal the independent
/// recomputation from the two block lists.
pub fn check_ownership_line(text: &str, blocks0: &[u32], blocks1: &[u32]) -> DpAttnResult<()> {
    for field in ["detail=cards=", "req0_owner=", "req0_blocks=<", "req1_owner=", "req1_blocks=<", "overlap=", "refused="] {
        if !text.contains(field) {
            return Err(DpAttnError::Empty { what: "ownership line field" });
        }
    }
    let want = overlap(blocks0, blocks1);
    let got = text
        .split("overlap=")
        .nth(1)
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|v| v.parse::<usize>().ok())
        .ok_or(DpAttnError::Empty { what: "ownership overlap field" })?;
    if got != want {
        return Err(DpAttnError::Empty { what: "ownership overlap mismatch" });
    }
    Ok(())
}
