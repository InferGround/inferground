//! Expert-parallel lease producer: the eight-card expert-parallel data plane and the
//! device-memory closing ledger.
//!
//! This module is the missing producer for the expert-parallel lease legs. It owns three
//! facts, each emitted as one of the named lines the lane judge already
//! understands:
//!
//!   * **byte-exact dispatch/combine** (`mimo26f-p5b-exact`): the symmetric
//!     batched path and the per-segment fallback move the *same* rows and the
//!     two destination buffers are compared byte for byte, against a host-side
//!     expectation built from the same segment list. The segment list itself is
//!     produced by the plan layer ([`crate::ep8::WirePlan`]) so the data plane
//!     consumes the one owner table rather than a second one.
//!   * **the communication observation** (`mimo26f-p5b-comm`): the wire byte
//!     calibre, recomputed from the model geometry, plus the measured dispatch
//!     and combine wall clock. It is an observation: nothing here thresholds it.
//!   * **the resident closing ledger** (`mimo26f-p5b-resident-close`): a real
//!     `cudaMemGetInfo` reading, the measured workspace delta, and the derived
//!     `KV_resident = measured_usable - per_card_weights - measured_workspace`.
//!
//! The equivalence legs (`mimo26f-p5b-equiv` / `mimo26f-p5b-drift`) belong to the
//! producer that owns the checkpoint handle: `ig-cli-mimo26f p5b-forward` runs the
//! single-card eager reference and the same eager trunk with the sharded
//! routed-expert step installed, in one process and one lease, and prints both
//! token lists. This byte-plane producer only moves bytes and closes the ledger,
//! so it refuses those legs by name (with the run's `tokens=` count) instead of
//! printing a token identity it did not compute. [`ArmShardWitness`] is the
//! producer-side proof that the eight-card arm actually drove the sharded step.
//!
//! Everything device-facing goes through [`mimo26f_kernels`]: the module compiles
//! in a declarations-only build too and then refuses at the first device call
//! ([`mimo26f_kernels::is_stub_build`]), never fabricating a reading.

use std::time::Instant;

use mimo26f_kernels::sym::{self, SymSeg, SymSlotTable};
use mimo26f_kernels::{
    can_access_peer, clear_latched, d2d_sync, device_count, device_memory_info,
    enable_peer_access, set_device, DeviceBuf,
};

use crate::dp_attn::ReqOwnership;
use crate::ep8::{
    ExpertSplitPlan, WireBytes, WireDtype, WirePlan, EP8_EXPERTS_PER_LAYER, EP8_HIDDEN,
    EP8_MOE_INTER, EP8_PER_CARD_WEIGHTS, FP8_BLOCK,
};
use crate::{Error, Result, DEVICE_USABLE_FRACTION, ROUTED_TOP_K};

/// The placeholder the capacity amendment names for an unsourced workspace
/// estimate. The closing ledger refuses to report it as a measurement.
pub const UNSOURCED_WORKSPACE_BYTES: u64 = 8_589_934_592;

/// The expert-parallel equivalence token count: sixteen greedy decode tokens.
///
/// This is the single source of truth for the lane. The `p5b-forward` producer
/// decodes this many tokens on both arms, the byte-plane producer labels its
/// round with it, and `p5b-accept.sh` refuses any judged line below it. A token
/// count of one is the pre-P5-D6 evidence shape and can never satisfy the gate.
pub const EQUIV_TOKENS: u32 = 16;

/// The environment switch that may raise, but never lower, [`EQUIV_TOKENS`].
pub const EQUIV_TOKENS_ENV: &str = "IG_MIMO26F_P5B_TOKENS";

/// Parse the equivalence token count from the environment: [`EQUIV_TOKENS`] when
/// unset, a strict unsigned value otherwise. A value below [`EQUIV_TOKENS`] is a
/// named refusal instead of a silently weaker DoD.
pub fn equiv_tokens_from_env() -> std::result::Result<u32, String> {
    match std::env::var(EQUIV_TOKENS_ENV) {
        Err(_) => Ok(EQUIV_TOKENS),
        Ok(raw) if raw.trim().is_empty() => Ok(EQUIV_TOKENS),
        Ok(raw) => {
            let tokens: u32 = raw
                .trim()
                .parse()
                .map_err(|_| format!("{EQUIV_TOKENS_ENV}='{raw}' is not a token count"))?;
            if tokens < EQUIV_TOKENS {
                return Err(format!(
                    "{EQUIV_TOKENS_ENV}={tokens} is below the DoD's {EQUIV_TOKENS} tokens (G-P5B-12)"
                ));
            }
            Ok(tokens)
        }
    }
}

/// The named reason a leg cannot run because the binary is a declarations-only
/// build.
pub const REASON_NO_CUDA: &str = "no-cuda-build";
/// The named reason the requested card count is not present.
pub const REASON_NO_CARDS: &str = "cards-unavailable";
/// The named reason peer access could not be established, so the symmetric path
/// has nothing to compare against.
pub const REASON_NO_PEER: &str = "peer-access-unavailable";
/// The named reason this byte-plane producer cannot carry the equivalence legs:
/// the eager-forward producer (`ig-cli-mimo26f p5b-forward`) owns the checkpoint
/// handle and the two arms, so this binary must not fabricate the identity.
/// Kept for the lane's existing refusal vocabulary; a wrong token identity is
/// still refused by [`REASON_ARM_NOT_SHARDED`] inside the forward producer.
pub const REASON_NO_FORWARD: &str = "no-eight-card-eager-forward";
/// The named reason a device measurement failed.
pub const REASON_NO_MEASURE: &str = "device-measure-failed";

/// One named expert-parallel lease leg.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum P5bLeg {
    Exact,
    Equiv,
    Drift,
    Comm,
    ResidentClose,
}

impl P5bLeg {
    pub fn name(self) -> &'static str {
        match self {
            P5bLeg::Exact => "mimo26f-p5b-exact",
            P5bLeg::Equiv => "mimo26f-p5b-equiv",
            P5bLeg::Drift => "mimo26f-p5b-drift",
            P5bLeg::Comm => "mimo26f-p5b-comm",
            P5bLeg::ResidentClose => "mimo26f-p5b-resident-close",
        }
    }

    /// The five legs in the order the judge documents them.
    pub fn all() -> [P5bLeg; 5] {
        [
            P5bLeg::Exact,
            P5bLeg::Equiv,
            P5bLeg::Drift,
            P5bLeg::Comm,
            P5bLeg::ResidentClose,
        ]
    }

    /// A named refusal line for this leg. The message is hyphenated so the
    /// `reason=` token stays a single word and the human sentence travels in
    /// `detail=`.
    pub fn refusal(self, reason: &str, detail: &str) -> String {
        format!(
            "{} FAIL reason={} detail={}",
            self.name(),
            reason,
            sanitize_detail(detail)
        )
    }
}

/// Collapse a multi-line error into one line and turn spaces into hyphens, so a
/// refusal stays parseable as `key=token` fields.
pub fn sanitize_detail(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last_dash = false;
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '=' | '_' | '/' | ':') {
            out.push(ch);
            last_dash = false;
        } else if !last_dash {
            out.push('-');
            last_dash = true;
        }
    }
    let trimmed = out.trim_matches('-').to_string();
    if trimmed.is_empty() {
        "none".to_string()
    } else {
        trimmed
    }
}

/// The producer's configuration.
#[derive(Debug, Clone)]
pub struct P5bConfig {
    pub cards: u32,
    pub tokens: u32,
    /// The checkout's weights directory, when one was handed in. The data plane
    /// and the ledger do not need it; the equivalence legs would.
    pub weights_dir: Option<std::path::PathBuf>,
}

impl Default for P5bConfig {
    fn default() -> Self {
        Self {
            cards: 8,
            tokens: 8,
            weights_dir: None,
        }
    }
}

/// A deterministic pseudo-random byte payload, seeded per row. The data plane
/// moves opaque bytes, so the payload needs to be reproducible on the host and
/// distinguishable between rows, not meaningful.
fn payload(seed: u64, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    for b in out.iter_mut() {
        state ^= state >> 30;
        state = state.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        state ^= state >> 27;
        state = state.wrapping_mul(0x94D0_49BB_1331_11EB);
        state ^= state >> 31;
        *b = (state >> 33) as u8;
    }
    out
}

const SEED_HIDDEN: u64 = 0x1000;
const SEED_OH: u64 = 0x2000;

/// The host-side, device-free description of one dispatch/combine round.
///
/// It owns the segment list, the per-card byte extents and the host expectation
/// for every destination buffer. The device half only has to place these bytes
/// in the right places; the host half can replay the segment list in software
/// and compare (see [`DataPlanePlan::replay_host`]), which is what makes the
/// byte-exactness leg judgeable without a device.
#[derive(Debug, Clone)]
pub struct DataPlanePlan {
    pub cards: u32,
    pub n_tok: u32,
    pub k: u32,
    pub row_bytes: u64,
    /// Dispatch segments: home `0 = hidden` -> expert card `1 = recv`.
    pub dispatch: Vec<SymSeg>,
    /// Combine segments: expert card `2 = oh` -> home `3 = comb`.
    pub combine: Vec<SymSeg>,
    pub hidden_bytes_per_card: u64,
    pub recv_bytes_per_card: Vec<u64>,
    pub comb_bytes_per_card: Vec<u64>,
    pub host_hidden: Vec<Vec<u8>>,
    pub host_recv: Vec<Vec<u8>>,
    pub host_oh: Vec<Vec<u8>>,
    pub host_comb: Vec<Vec<u8>>,
}

impl DataPlanePlan {
    /// Build the round from the model geometry and the one owner table.
    ///
    /// The token-to-card map comes from [`ReqOwnership`] (the single source of
    /// request ownership), and the expert-to-card map from
    /// [`ExpertSplitPlan::build_uniform`]; the segment list is then
    /// [`WirePlan::build`]'s own output, converted into symmetric copy
    /// descriptors. No owner is re-derived here.
    pub fn build(cards: u32, n_tok: u32) -> Result<Self> {
        if cards < 2 {
            return Err(Error::new(format!(
                "p5b-data-plane: the symmetric plane needs at least two cards, got {cards}"
            )));
        }
        if n_tok == 0 {
            return Err(Error::new(
                "p5b-data-plane: a round with no tokens has no segment to move",
            ));
        }
        let k = ROUTED_TOP_K as u32;
        let split = ExpertSplitPlan::build_uniform(EP8_EXPERTS_PER_LAYER, 1, cards as u8)
            .map_err(|e| Error::new(format!("p5b-data-plane: expert split: {e}")))?;
        let mut own = ReqOwnership::new(cards as u8)
            .map_err(|e| Error::new(format!("p5b-data-plane: ownership table: {e}")))?;
        for t in 0..n_tok {
            own.admit(t, t as u64)
                .map_err(|e| Error::new(format!("p5b-data-plane: admit request {t}: {e}")))?;
        }
        let mut owners = Vec::with_capacity(n_tok as usize);
        for t in 0..n_tok {
            let rank = own
                .owner_rank(t)
                .map_err(|e| Error::new(format!("p5b-data-plane: owner of request {t}: {e}")))?;
            owners.push(rank);
        }
        let cells = (n_tok * k) as usize;
        // A deterministic routed selection inside the expert family; the data
        // plane only needs each cell to resolve to a real owner card.
        let selected: Vec<i32> = (0..cells)
            .map(|i| ((i as u32 * 7 + 3) % EP8_EXPERTS_PER_LAYER) as i32)
            .collect();
        let wire = WirePlan::build(
            &split,
            0,
            &selected,
            &owners,
            n_tok as usize,
            k,
            WireDtype::Fp8E4M3,
            None,
        )
        .map_err(|e| Error::new(format!("p5b-data-plane: wire plan: {e}")))?;
        let row_bytes = wire.bytes.row_bytes;
        if row_bytes == 0 {
            return Err(Error::new(
                "p5b-data-plane: the wire geometry resolved to a zero-byte row",
            ));
        }

        let index = |token: u32, slot: u8| (token * k + slot as u32) as usize;
        // Hidden rows live at one offset per (token, slot) on the home card; the
        // receive side packs the rows a card receives in the plan's own order.
        let hidden_off: Vec<u64> = (0..cells).map(|i| i as u64 * row_bytes).collect();
        let mut recv_off = vec![0u64; cells];
        let mut recv_count = vec![0u64; cards as usize];
        let mut comb_off = vec![0u64; cells];
        let mut comb_count = vec![0u64; cards as usize];
        for (dest, count) in recv_count.iter_mut().enumerate() {
            for home in 0..cards as usize {
                for seg in &wire.dispatch[home][dest] {
                    let i = index(seg.token, seg.slot);
                    recv_off[i] = *count * row_bytes;
                    *count += 1;
                }
            }
        }
        for dest in 0..cards as usize {
            for (home, count) in comb_count.iter_mut().enumerate() {
                for seg in &wire.combine[dest][home] {
                    let i = index(seg.token, seg.slot);
                    comb_off[i] = *count * row_bytes;
                    *count += 1;
                }
            }
        }
        // The expert card writes one output row per received row, at the same
        // offset, so `oh` mirrors `recv`.
        let oh_off = recv_off.clone();

        let mut dispatch = Vec::new();
        for home in 0..cards as usize {
            for dest in 0..cards as usize {
                for seg in &wire.dispatch[home][dest] {
                    let i = index(seg.token, seg.slot);
                    dispatch.push(SymSeg::dispatch(
                        seg.home as i32,
                        hidden_off[i],
                        seg.dest as i32,
                        recv_off[i],
                        row_bytes,
                    ));
                }
            }
        }
        let mut combine = Vec::new();
        for dest in 0..cards as usize {
            for home in 0..cards as usize {
                for seg in &wire.combine[dest][home] {
                    let i = index(seg.token, seg.slot);
                    combine.push(SymSeg::combine(
                        seg.dest as i32,
                        oh_off[i],
                        seg.home as i32,
                        comb_off[i],
                        row_bytes,
                    ));
                }
            }
        }

        let hidden_bytes_per_card = cells as u64 * row_bytes;
        let recv_bytes_per_card: Vec<u64> =
            recv_count.iter().map(|c| c * row_bytes).collect();
        let comb_bytes_per_card: Vec<u64> =
            comb_count.iter().map(|c| c * row_bytes).collect();

        let mut host_hidden =
            vec![vec![0u8; hidden_bytes_per_card as usize]; cards as usize];
        for t in 0..n_tok {
            for s in 0..k {
                let i = index(t, s as u8);
                let home = owners[t as usize] as usize;
                let row = payload(SEED_HIDDEN + i as u64, row_bytes as usize);
                let off = hidden_off[i] as usize;
                host_hidden[home][off..off + row.len()].copy_from_slice(&row);
            }
        }
        let mut host_recv = vec![vec![0u8; 0]; cards as usize];
        for dest in 0..cards as usize {
            host_recv[dest] = vec![0u8; recv_bytes_per_card[dest] as usize];
            for home in 0..cards as usize {
                for seg in &wire.dispatch[home][dest] {
                    let i = index(seg.token, seg.slot);
                    let row = payload(SEED_HIDDEN + i as u64, row_bytes as usize);
                    let off = recv_off[i] as usize;
                    host_recv[dest][off..off + row.len()].copy_from_slice(&row);
                }
            }
        }
        let mut host_oh = vec![vec![0u8; 0]; cards as usize];
        for dest in 0..cards as usize {
            host_oh[dest] = vec![0u8; recv_bytes_per_card[dest] as usize];
            for home in 0..cards as usize {
                for seg in &wire.dispatch[home][dest] {
                    let i = index(seg.token, seg.slot);
                    let row = payload(SEED_OH + i as u64, row_bytes as usize);
                    let off = oh_off[i] as usize;
                    host_oh[dest][off..off + row.len()].copy_from_slice(&row);
                }
            }
        }
        let mut host_comb = vec![vec![0u8; 0]; cards as usize];
        for home in 0..cards as usize {
            host_comb[home] = vec![0u8; comb_bytes_per_card[home] as usize];
            for dest in 0..cards as usize {
                for seg in &wire.combine[dest][home] {
                    let i = index(seg.token, seg.slot);
                    let row = payload(SEED_OH + i as u64, row_bytes as usize);
                    let off = comb_off[i] as usize;
                    host_comb[home][off..off + row.len()].copy_from_slice(&row);
                }
            }
        }

        Ok(DataPlanePlan {
            cards,
            n_tok,
            k,
            row_bytes,
            dispatch,
            combine,
            hidden_bytes_per_card,
            recv_bytes_per_card,
            comb_bytes_per_card,
            host_hidden,
            host_recv,
            host_oh,
            host_comb,
        })
    }

    pub fn rows(&self) -> usize {
        self.dispatch.len()
    }

    /// Replay the segment list in software: the same byte moves the device paths
    /// are asked to perform, executed on the host. The result is compared with
    /// the plan's own expectation by the gate.
    pub fn replay_host(&self) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
        let mut recv: Vec<Vec<u8>> = self
            .recv_bytes_per_card
            .iter()
            .map(|b| vec![0u8; *b as usize])
            .collect();
        let mut comb: Vec<Vec<u8>> = self
            .comb_bytes_per_card
            .iter()
            .map(|b| vec![0u8; *b as usize])
            .collect();
        for seg in &self.dispatch {
            let bytes = seg.bytes as usize;
            let src = &self.host_hidden[seg.src_card as usize]
                [seg.src_off as usize..seg.src_off as usize + bytes];
            recv[seg.dst_card as usize][seg.dst_off as usize..seg.dst_off as usize + bytes]
                .copy_from_slice(src);
        }
        for seg in &self.combine {
            let bytes = seg.bytes as usize;
            let src = &self.host_oh[seg.src_card as usize]
                [seg.src_off as usize..seg.src_off as usize + bytes];
            comb[seg.dst_card as usize][seg.dst_off as usize..seg.dst_off as usize + bytes]
                .copy_from_slice(src);
        }
        (recv, comb)
    }

    /// Validate every segment against the four-slot contract.
    pub fn check_slots(&self) -> Result<()> {
        let table = SymSlotTable::new(self.cards)
            .map_err(|e| Error::new(format!("p5b-data-plane: slot table: {e}")))?;
        table
            .check_size()
            .map_err(|e| Error::new(format!("p5b-data-plane: table bytes: {e}")))?;
        for seg in self.dispatch.iter().chain(self.combine.iter()) {
            seg.validate(&table)
                .map_err(|e| Error::new(format!("p5b-data-plane: segment: {e}")))?;
        }
        Ok(())
    }
}

/// The measured outcome of one data-plane round.
#[derive(Debug, Clone)]
pub struct DataPlaneReport {
    pub cards: u32,
    pub n_tok: u32,
    pub k: u32,
    pub row_bytes: u64,
    pub rows: usize,
    pub dispatch_rows: usize,
    pub combine_rows: usize,
    /// `Some(true)` when the symmetric path ran and agreed byte for byte with
    /// the per-segment fallback; `Some(false)` when both ran and disagreed;
    /// `None` when peer access was unavailable and only the fallback could run.
    pub sym_vs_d2d_bitwise: Option<bool>,
    /// The first byte the two paths disagreed on, as
    /// `<direction>:card<C>:byte<B>`. `None` when they agreed or only one path ran.
    pub sym_first_diff: Option<String>,
    /// Whether every destination buffer matched the host expectation.
    pub host_exact: bool,
    pub dispatch_us: f64,
    pub combine_us: f64,
    /// `sym` when the batched symmetric path ran, `d2d` when only the
    /// per-segment fallback ran. Never silent: the field is the record.
    pub peer: &'static str,
    /// The symmetric launch's own error, when it failed and the round degraded to
    /// the per-segment path. `None` when the symmetric path either ran or was
    /// never attempted. It is an observation, never a threshold.
    pub sym_note: Option<String>,
}

impl DataPlaneReport {
    /// The `mimo26f-p5b-exact` line. `None` when the symmetric path could not run,
    /// so there is nothing to compare against.
    pub fn exact_line(&self) -> Option<String> {
        match self.sym_vs_d2d_bitwise {
            Some(true) if self.host_exact => Some(format!(
                "mimo26f-p5b-exact OK detail=sym_vs_d2d=bitwise rows={} dispatch_rows={} \
                 combine_rows={}",
                self.rows, self.dispatch_rows, self.combine_rows
            )),
            _ => None,
        }
    }

    /// The `mimo26f-p5b-comm` observation line. The byte calibre is recomputed
    /// from the geometry; the timings are the measured ones and are never a
    /// threshold.
    pub fn comm_line(&self) -> String {
        let bytes = WireBytes::from_geometry(EP8_HIDDEN, self.k, FP8_BLOCK);
        format!(
            "mimo26f-p5b-comm detail=dispatch_bytes={} combine_bytes={} layers={} tokens={} \
             dispatch_us={:.3} combine_us={:.3} peer={} sym_ran={}",
            bytes.dispatch_bytes,
            bytes.combine_bytes,
            bytes.layers,
            self.n_tok,
            self.dispatch_us,
            self.combine_us,
            self.peer,
            if self.peer == "sym" { "yes" } else { "no" }
        )
    }
}

/// The resident closing ledger.
#[derive(Debug, Clone, Copy)]
pub struct ResidentClose {
    pub measured_usable: u64,
    pub measured_total: u64,
    pub per_card_weights: u64,
    pub measured_workspace: u64,
    pub kv_resident: i64,
}

impl ResidentClose {
    /// `KV_resident = measured_usable - per_card_weights - measured_workspace`,
    /// with `measured_usable` derived from the measured total through the
    /// project's usable fraction (a measured quantity, not the nominal decimal
    /// capacity).
    pub fn from_measurement(
        measured_total: u64,
        per_card_weights: u64,
        measured_workspace: u64,
    ) -> Self {
        let measured_usable = (measured_total as f64 * DEVICE_USABLE_FRACTION).round() as u64;
        let kv_resident =
            measured_usable as i64 - per_card_weights as i64 - measured_workspace as i64;
        Self {
            measured_usable,
            measured_total,
            per_card_weights,
            measured_workspace,
            kv_resident,
        }
    }

    /// The ledger's own arithmetic: the printed residual.
    pub fn residual(&self) -> i64 {
        self.measured_usable as i64
            - self.per_card_weights as i64
            - self.measured_workspace as i64
            - self.kv_resident
    }

    /// The closure is judgeable only when it holds with a non-negative resident
    /// budget, a real measurement (not the nominal capacity and not the
    /// unsourced workspace estimate) and a zero residual.
    pub fn closes(&self) -> bool {
        self.kv_resident >= 0
            && self.residual() == 0
            && self.measured_usable != crate::B200_DEVICE_BYTES
            && self.measured_workspace != UNSOURCED_WORKSPACE_BYTES
    }

    /// The `mimo26f-p5b-resident-close` line.
    pub fn line(&self) -> String {
        format!(
            "mimo26f-p5b-resident-close detail=measured_usable={} measured_total={} \
             usable_fraction={:.2} per_card_weights={} measured_workspace={} kv_resident={} \
             residual={} workspace_scope=data-plane-live-buffers instrument=G-P5A1-9",
            self.measured_usable,
            self.measured_total,
            DEVICE_USABLE_FRACTION,
            self.per_card_weights,
            self.measured_workspace,
            self.kv_resident,
            self.residual()
        )
    }
}

/// The per-card device buffers one round needs. The four named slots are the
/// symmetric table's contract; the two `_d2d` twins exist so the fallback and
/// the symmetric path write to distinct memory and can be compared byte for
/// byte.
struct CardBufs {
    hidden: DeviceBuf,
    recv: DeviceBuf,
    recv_d2d: DeviceBuf,
    oh: DeviceBuf,
    comb: DeviceBuf,
    comb_d2d: DeviceBuf,
    table: DeviceBuf,
}

/// The eight-card symmetric data plane, holding its buffers so the resident
/// ledger can measure the workspace while they are live.
pub struct SymPlane {
    plan: DataPlanePlan,
    bufs: Vec<CardBufs>,
    desc: DeviceBuf,
    peer_all: bool,
    measured_total: u64,
    free_before: u64,
}

impl SymPlane {
    /// Establish peer access across the card set and allocate the four-slot
    /// buffers on every card. Everything is allocated through
    /// [`mimo26f_kernels::DeviceBuf`], which records the device current at
    /// allocation time.
    pub fn alloc(cfg: &P5bConfig) -> Result<Self> {
        if mimo26f_kernels::is_stub_build() {
            return Err(Error::new(
                "p5b-data-plane: the symmetric data plane requires a CUDA build \
                 (this binary was built declarations-only)",
            ));
        }
        let present = device_count()?;
        if present < cfg.cards {
            return Err(Error::new(format!(
                "p5b-data-plane: {} cards were requested but the runtime reports {present}",
                cfg.cards
            )));
        }
        let plan = DataPlanePlan::build(cfg.cards, cfg.tokens)?;
        plan.check_slots()?;

        let mut peer_all = true;
        for c in 0..cfg.cards {
            set_device(c as i32)?;
            for p in 0..cfg.cards {
                if p == c {
                    continue;
                }
                if can_access_peer(c as i32, p as i32)? {
                    enable_peer_access(p as i32)?;
                } else {
                    peer_all = false;
                }
            }
        }

        set_device(0)?;
        let (free_before, measured_total) = device_memory_info()?;

        let mut bufs = Vec::with_capacity(cfg.cards as usize);
        for c in 0..cfg.cards as usize {
            set_device(c as i32)?;
            let hidden = DeviceBuf::alloc(plan.hidden_bytes_per_card as usize)?;
            let recv = DeviceBuf::alloc(plan.recv_bytes_per_card[c] as usize)?;
            let recv_d2d = DeviceBuf::alloc(plan.recv_bytes_per_card[c] as usize)?;
            let oh = DeviceBuf::alloc(plan.recv_bytes_per_card[c] as usize)?;
            let comb = DeviceBuf::alloc(plan.comb_bytes_per_card[c] as usize)?;
            let comb_d2d = DeviceBuf::alloc(plan.comb_bytes_per_card[c] as usize)?;
            let table = DeviceBuf::alloc(sym::sym_table_bytes(cfg.cards))?;
            bufs.push(CardBufs {
                hidden,
                recv,
                recv_d2d,
                oh,
                comb,
                comb_d2d,
                table,
            });
        }

        // The identical base table on every card: `ptrs[card * 4 + slot]` with
        // the fixed slot order hidden / recv / oh / comb.
        let mut host_table = vec![0u64; cfg.cards as usize * 4];
        for (c, b) in bufs.iter().enumerate() {
            host_table[c * 4] = b.hidden.ptr() as u64;
            host_table[c * 4 + 1] = b.recv.ptr() as u64;
            host_table[c * 4 + 2] = b.oh.ptr() as u64;
            host_table[c * 4 + 3] = b.comb.ptr() as u64;
        }
        let table_bytes: Vec<u8> = host_table.iter().flat_map(|p| p.to_le_bytes()).collect();

        for (c, card) in bufs.iter_mut().enumerate() {
            set_device(c as i32)?;
            card.hidden.write(0, &plan.host_hidden[c])?;
            if plan.recv_bytes_per_card[c] > 0 {
                card.recv
                    .write(0, &vec![0u8; plan.recv_bytes_per_card[c] as usize])?;
                card.recv_d2d
                    .write(0, &vec![0u8; plan.recv_bytes_per_card[c] as usize])?;
                card.oh.write(0, &plan.host_oh[c])?;
            }
            if plan.comb_bytes_per_card[c] > 0 {
                card.comb
                    .write(0, &vec![0u8; plan.comb_bytes_per_card[c] as usize])?;
                card.comb_d2d
                    .write(0, &vec![0u8; plan.comb_bytes_per_card[c] as usize])?;
            }
            card.table.write(0, &table_bytes)?;
        }

        set_device(0)?;
        let scratch = plan.rows().max(plan.combine.len()) * std::mem::size_of::<SymSeg>();
        let desc = DeviceBuf::alloc(scratch.max(8))?;

        Ok(Self {
            plan,
            bufs,
            desc,
            peer_all,
            measured_total,
            free_before,
        })
    }

    pub fn peer_all(&self) -> bool {
        self.peer_all
    }

    /// The device-memory delta the live buffers hold on the launching card.
    pub fn workspace_bytes(&self) -> Result<u64> {
        set_device(0)?;
        let (free_now, _) = device_memory_info()?;
        Ok(self.free_before.saturating_sub(free_now))
    }

    pub fn measured_total(&self) -> u64 {
        self.measured_total
    }

    /// The resident closing ledger computed from this run's own measurements.
    pub fn resident_close(&self) -> Result<ResidentClose> {
        let workspace = self.workspace_bytes()?;
        Ok(ResidentClose::from_measurement(
            self.measured_total,
            EP8_PER_CARD_WEIGHTS,
            workspace,
        ))
    }

    /// Run one dispatch and one combine round on both paths and compare.
    ///
    /// A symmetric launch that fails **degrades to the per-segment host path**
    /// instead of aborting the round: the failure is recorded in `sym_note`, the
    /// round continues on the fallback, and `sym_vs_d2d` stays `None` so no
    /// byte-exactness claim is made for a path that did not run. This is what a
    /// lease needs: the D2D path is still compared with the host expectation and
    /// the observation line records `peer=d2d`.
    pub fn run(&mut self) -> Result<DataPlaneReport> {
        set_device(0)?;
        let mut sym_dispatch_us = 0.0f64;
        let mut sym_combine_us = 0.0f64;
        let mut sym_note: Option<String> = None;
        if self.peer_all {
            // Named drain at the peer-access bring-up boundary: a code latched by an
            // earlier benign runtime call is named as latched here rather than being
            // charged to the sym launch below (a wrapper peeks, it cannot tell them
            // apart). The bring-up itself consumes its own benign 704 in
            // `enable_peer_access`; this drain covers anything else.
            if let Err(e) = clear_latched("p5b-data-plane sym bring-up") {
                sym_note = Some(e.to_string());
                self.peer_all = false;
            }
        }
        if self.peer_all {
            // The symmetric path launches on the current card; every segment's
            // absolute address resolves through the table, so one launch moves
            // the whole round.
            let start = Instant::now();
            let dispatch = sym::sym_copy_across_batched(
                &mut self.desc,
                &self.bufs[0].table,
                &self.plan.dispatch,
            )
            .map_err(|e| Error::new(e.to_string()));
            let synced = match dispatch {
                Ok(()) => self.sync_round(),
                Err(e) => Err(e),
            };
            match synced {
                Ok(()) => {
                    sym_dispatch_us = start.elapsed().as_secs_f64() * 1e6;
                    let start = Instant::now();
                    let combine = sym::sym_copy_across_batched(
                        &mut self.desc,
                        &self.bufs[0].table,
                        &self.plan.combine,
                    )
                    .map_err(|e| Error::new(e.to_string()));
                    let synced = match combine {
                        Ok(()) => self.sync_round(),
                        Err(e) => Err(e),
                    };
                    match synced {
                        Ok(()) => {
                            sym_combine_us = start.elapsed().as_secs_f64() * 1e6;
                        }
                        Err(e) => {
                            sym_note = Some(e.to_string());
                            self.peer_all = false;
                        }
                    }
                }
                Err(e) => {
                    sym_note = Some(e.to_string());
                    self.peer_all = false;
                }
            }
        }

        let start = Instant::now();
        self.copy_per_segment(false)?;
        let d2d_dispatch_us = start.elapsed().as_secs_f64() * 1e6;
        let start = Instant::now();
        self.copy_per_segment(true)?;
        let d2d_combine_us = start.elapsed().as_secs_f64() * 1e6;

        let mut sym_bitwise = if self.peer_all { Some(true) } else { None };
        let mut sym_first_diff: Option<String> = None;
        let mut host_exact = true;
        for c in 0..self.plan.cards as usize {
            set_device(c as i32)?;
            let recv_sym = self.read_slot(c, Slot::Recv)?;
            let recv_d2d = self.read_slot(c, Slot::RecvD2d)?;
            let comb_sym = self.read_slot(c, Slot::Comb)?;
            let comb_d2d = self.read_slot(c, Slot::CombD2d)?;
            if self.peer_all && sym_bitwise == Some(true) {
                let at = first_byte_diff("recv", c, &recv_sym, &recv_d2d)
                    .or_else(|| first_byte_diff("comb", c, &comb_sym, &comb_d2d));
                if let Some(at) = at {
                    sym_bitwise = Some(false);
                    sym_first_diff = Some(at);
                }
            }
            if recv_d2d != self.plan.host_recv[c] || comb_d2d != self.plan.host_comb[c] {
                host_exact = false;
            }
        }

        let peer = if self.peer_all { "sym" } else { "d2d" };
        Ok(DataPlaneReport {
            cards: self.plan.cards,
            n_tok: self.plan.n_tok,
            k: self.plan.k,
            row_bytes: self.plan.row_bytes,
            rows: self.plan.rows(),
            dispatch_rows: self.plan.dispatch.len(),
            combine_rows: self.plan.combine.len(),
            sym_vs_d2d_bitwise: sym_bitwise,
            sym_first_diff,
            host_exact,
            dispatch_us: if self.peer_all { sym_dispatch_us } else { d2d_dispatch_us },
            combine_us: if self.peer_all { sym_combine_us } else { d2d_combine_us },
            peer,
            sym_note,
        })
    }

    /// Force the per-thread default stream's queued work to complete by reading
    /// back a buffer the round wrote. `DeviceBuf::read` queues on the same
    /// stream the kernels land on (`--default-stream=per-thread`), so it is
    /// ordered after the launch.
    fn sync_round(&self) -> Result<()> {
        for c in 0..self.plan.cards as usize {
            if self.plan.recv_bytes_per_card[c] > 0 {
                let mut probe = [0u8; 1];
                self.bufs[c].recv.read(0, &mut probe)?;
                return Ok(());
            }
        }
        Ok(())
    }

    fn read_slot(&self, card: usize, slot: Slot) -> Result<Vec<u8>> {
        let buf = match slot {
            Slot::Recv => &self.bufs[card].recv,
            Slot::RecvD2d => &self.bufs[card].recv_d2d,
            Slot::Comb => &self.bufs[card].comb,
            Slot::CombD2d => &self.bufs[card].comb_d2d,
        };
        let mut out = vec![0u8; buf.bytes()];
        buf.read(0, &mut out)?;
        Ok(out)
    }

    /// The per-segment fallback: one synchronous device-to-device copy per
    /// segment, issued from the host. `combine` selects the mirror direction;
    /// the destination is always the `_d2d` twin, so the symmetric buffer is
    /// never overwritten by the fallback.
    fn copy_per_segment(&self, combine: bool) -> Result<()> {
        let segs = if combine { &self.plan.combine } else { &self.plan.dispatch };
        set_device(0)?;
        for seg in segs {
            let src_card = seg.src_card as usize;
            let dst_card = seg.dst_card as usize;
            let src_base = if combine {
                self.bufs[src_card].oh.ptr() as u64
            } else {
                self.bufs[src_card].hidden.ptr() as u64
            };
            let dst_base = if combine {
                self.bufs[dst_card].comb_d2d.ptr() as u64
            } else {
                self.bufs[dst_card].recv_d2d.ptr() as u64
            };
            let src = (src_base + seg.src_off) as *const std::ffi::c_void;
            let dst = (dst_base + seg.dst_off) as *mut std::ffi::c_void;
            // SAFETY: both addresses are interior pointers of live `DeviceBuf`
            // allocations held by `self.bufs`, offset by a segment the plan
            // validated against the same byte extents, and peer access was
            // established above.
            unsafe { d2d_sync(dst, src, seg.bytes as usize)? };
        }
        Ok(())
    }
}

/// The `_d2d` twins plus the symmetric slots the round reads back. `oh` is a
/// copy source, never a comparison target, so it has no arm here.
#[derive(Debug, Clone, Copy)]
enum Slot {
    Recv,
    RecvD2d,
    Comb,
    CombD2d,
}

/// Render the named refusal this byte-plane producer prints for the equivalence
/// legs it does not own: `ig-cli-mimo26f p5b-forward` holds the checkpoint handle
/// and drives both eager arms, so this producer refuses instead of fabricating a
/// token identity. The lines carry the run's token count so the judge always
/// sees the same DoD count on the drift line.
pub fn equivalence_refusal(detail: &str, tokens: u32) -> (String, String) {
    (
        format!(
            "{} tokens={tokens}",
            P5bLeg::Equiv.refusal(REASON_NO_FORWARD, detail)
        ),
        format!(
            "{} tokens={tokens}",
            P5bLeg::Drift.refusal(REASON_NO_FORWARD, detail)
        ),
    )
}

// ---------------------------------------------------------------------------
// The eight-card sharded routed-expert round
// ---------------------------------------------------------------------------

use std::collections::BTreeSet;

use crate::ep8_moe::{
    first_byte_diff, shard_peer, ExpertTensorSource, MoeShardDevice, MoeShardPlan,
    MoeShardReport, OwnedExpertCompute,
};

/// The named refusal the producer prints when an arm that must be sharded did
/// not drive the sharded routed-expert step (no round, a missing layer, a round
/// that saw no cell, or a run whose attention gate never admitted a stage).
///
/// The 2026-10-20 lease showed the eight-card equivalence leg replaced by
/// `no-eight-card-eager-forward` even though the eager trunk had the shard
/// switch: the producer never proved the installed step actually ran in that
/// arm. This reason is that proof's refusal.
pub const REASON_ARM_NOT_SHARDED: &str = "eight-card-arm-not-sharded";

/// The per-arm witness that the eight-card eager arm actually drove `ep8_moe`.
///
/// Every field is derived from the arm's own [`MoeShardReport`] rows (and the
/// forward's own attention-gate counter), never from a literal. The producer
/// refuses the arm when this witness cannot be built, so a "sharded" arm that
/// silently ran the single-card local walk can never print `arm8=8cards` or an
/// equivalence line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArmShardWitness {
    /// Distinct routed-expert trunk layers the arm's rounds covered.
    pub layers: usize,
    /// Round rows the arm recorded (`passes * layers` for a complete arm).
    pub rounds: usize,
    /// `(token, slot)` cells the owner cards computed across those rounds.
    pub cells: usize,
    /// Rounds that took the symmetric batched path.
    pub sym_layers: usize,
    /// Rounds whose symmetric path agreed byte for byte with the fallback.
    pub bitwise_layers: usize,
    /// `sym`, `d2d`, `mixed` or `none`, from `ep8_moe::shard_peer`.
    pub peer: &'static str,
    /// Attention stages the ownership gate admitted in this arm.
    pub attention_gated_steps: u64,
    /// The forward's derived attention placement scope (never declared here).
    pub attention_scope: &'static str,
}

impl ArmShardWitness {
    /// Derive the witness from the arm's rounds and refuse an incomplete arm.
    ///
    /// `routed_layers` is the plan's sparse-layer count, `passes` the number of
    /// eager passes the arm ran (one token row each), and `attention_gated_steps`
    /// the forward's own gate counter. A missing layer, an extra/missing round, a
    /// zero-cell round, a symmetric round that was not bitwise, or an un-gated
    /// attention stage is a named refusal: the arm did not exercise the eight-card
    /// path end to end.
    pub fn from_reports(
        reports: &[MoeShardReport],
        routed_layers: usize,
        passes: u32,
        attention_gated_steps: u64,
        attention_scope: &'static str,
    ) -> std::result::Result<Self, String> {
        if routed_layers == 0 {
            return Err("the forward plan declares no routed-expert layers, so the \
                        eight-card arm has nothing to shard"
                .to_string());
        }
        if reports.is_empty() {
            return Err(format!(
                "the eight-card arm ran no sharded routed-expert round (expected \
                 {passes} pass(es) over {routed_layers} layer(s))"
            ));
        }
        let mut layers = BTreeSet::new();
        let mut cells = 0usize;
        let mut sym_layers = 0usize;
        let mut bitwise_layers = 0usize;
        for report in reports {
            layers.insert(report.trunk_layer);
            if report.cells == 0 {
                return Err(format!(
                    "the eight-card arm's sharded round for trunk layer {} computed no \
                     (token, slot) cell",
                    report.trunk_layer
                ));
            }
            if report.n_tok == 0 {
                return Err(format!(
                    "the eight-card arm's sharded round for trunk layer {} staged no token",
                    report.trunk_layer
                ));
            }
            cells = cells.saturating_add(report.cells);
            if report.peer == "sym" {
                sym_layers += 1;
            }
            if report.sym_vs_d2d_bitwise == Some(true) {
                bitwise_layers += 1;
            }
        }
        if layers.len() != routed_layers {
            return Err(format!(
                "the eight-card arm's sharded rounds covered {} of the plan's {} \
                 routed-expert layer(s)",
                layers.len(),
                routed_layers
            ));
        }
        let want_rounds = passes as usize * routed_layers;
        if reports.len() != want_rounds {
            return Err(format!(
                "the eight-card arm recorded {} sharded round(s), expected {passes} pass(es) \
                 x {routed_layers} layer(s) = {want_rounds}",
                reports.len()
            ));
        }
        let peer = shard_peer(reports);
        if peer == "sym" && sym_layers != bitwise_layers {
            return Err(format!(
                "the eight-card arm's symmetric path ran on {sym_layers} round(s) but only \
                 {bitwise_layers} agreed byte for byte with the fallback; a non-bitwise \
                 symmetric round cannot carry the equivalence claim"
            ));
        }
        if attention_gated_steps == 0 {
            return Err(
                "the eight-card arm's attention ownership gate admitted no stage, so the \
                 DP-attention half did not run"
                    .to_string(),
            );
        }
        Ok(Self {
            layers: layers.len(),
            rounds: reports.len(),
            cells,
            sym_layers,
            bitwise_layers,
            peer,
            attention_gated_steps,
            attention_scope,
        })
    }

    /// The witness fields the `mimo26f-p5b-arm8` line carries, so the judge can
    /// bind the arm to the sharded step instead of trusting `arm8=8cards`.
    pub fn line_fields(&self) -> String {
        format!(
            "moe_shard=installed shard_layers={} shard_rounds={} shard_cells={} peer={} \
             sym_layers={} bitwise_layers={} attention_scope={} attention_gated_steps={}",
            self.layers,
            self.rounds,
            self.cells,
            self.peer,
            self.sym_layers,
            self.bitwise_layers,
            self.attention_scope,
            self.attention_gated_steps,
        )
    }
}

/// The single-card reference arm's shard witness: it must NOT have the sharded
/// step installed, so its line carries `moe_shard=none` and no shard counters.
pub const REF_ARM_SHARD_FIELDS: &str = "moe_shard=none routed_rounds=0";


/// The deterministic routed selection the shard round uses when no live router
/// selection was read: one cell per `(token, slot)`, spread over the expert family
/// so several owner cards are exercised.
pub fn moe_shard_selection(tokens: u32) -> (Vec<u32>, Vec<f32>) {
    let k = ROUTED_TOP_K as u32;
    let picked: Vec<u32> = (0..tokens * k)
        .map(|i| (i * 7 + 3) % EP8_EXPERTS_PER_LAYER)
        .collect();
    let wts: Vec<f32> = (0..tokens * k)
        .map(|i| 0.5 + (i % 5) as f32 * 0.25)
        .collect();
    (picked, wts)
}

/// The token owners of the shard round: token `t` is home on card `t % cards`.
pub fn moe_shard_owners(tokens: u32, cards: u32) -> Vec<u8> {
    (0..tokens).map(|t| (t % cards) as u8).collect()
}

/// One synthetic per-expert activation output, a pure function of the expert id,
/// used to replay the combine in software.
fn shard_row(hidden: u32, expert: u32) -> Vec<f32> {
    (0..hidden as usize)
        .map(|j| expert as f32 * 0.5 + (j % 13) as f32 * 0.125)
        .collect()
}

/// The device-free half of the sharded step: build the partition, replay the
/// dispatch and the home walk in software, and compare the sharded combine with
/// the single-card slot-order accumulator.
///
/// Returns the `mimo26f-p5b-moe-shard` line. It is honest about its own scope: only
/// the routed experts move, and the selection is the deterministic one (the
/// router stays replicated in this revision).
pub fn moe_shard_host_line(cards: u32, tokens: u32) -> Result<String> {
    let (picked, wts) = moe_shard_selection(tokens);
    let owners = moe_shard_owners(tokens, cards);
    let plan = MoeShardPlan::build(cards, 0, tokens, &picked, &wts, &owners)?;
    let report = MoeShardReport {
        cards,
        layer: 0,
        trunk_layer: 0,
        n_tok: tokens,
        cells: plan.dispatch_segments().len(),
        recv_rows: (0..cards).map(|c| plan.recv_rows(c)).sum(),
        // No device path ran for the host half; the device twin records `sym`/`d2d`.
        sym_vs_d2d_bitwise: None,
        sym_first_diff: None,
        comb_rows: (0..cards).map(|c| plan.comb_rows(c)).collect(),
        peer: "not-run",
        sym_note: None,
        // The device-free host half never runs the attention stage gate, so it
        // must not claim the run's gate witness.
        attention_gate_owned: false,
    };
    // The per-cell outputs the owner cards would produce; the sharded combine must
    // reproduce the single-card slot-order accumulator bit for bit.
    let mut per_cell: Vec<Vec<Vec<f32>>> = vec![Vec::new(); cards as usize];
    for card in 0..cards {
        for c in plan.cells(card) {
            per_cell[card as usize].push(shard_row(plan.hidden(), c.expert as u32));
        }
    }
    let sharded = plan.replay_combine(&per_cell)?;
    let mut bitwise = true;
    for (token, row) in sharded.iter().enumerate() {
        let hidden = plan.hidden() as usize;
        let mut acc = vec![0f64; hidden];
        for s in 0..ROUTED_TOP_K as usize {
            let y = shard_row(plan.hidden(), picked[token * ROUTED_TOP_K as usize + s]);
            let w = wts[token * ROUTED_TOP_K as usize + s] as f64;
            for (o, v) in acc.iter_mut().zip(y.iter()) {
                *o += w * (*v as f64);
            }
        }
        for (a, b) in row.iter().zip(acc.iter()) {
            if a.to_bits() != (*b as f32).to_bits() {
                bitwise = false;
            }
        }
    }
    // The dispatch replay must reproduce the receive layout from the staged rows.
    let staged: Vec<Vec<u8>> = (0..tokens)
        .map(|t| {
            let row = shard_row(plan.hidden(), t + 1);
            row.iter().flat_map(|v| v.to_le_bytes()).collect()
        })
        .collect();
    let recv = plan.replay_dispatch(&staged)?;
    let recv_total: usize = recv.iter().map(|v| v.len()).sum();
    let recv_want = plan.dispatch_segments().len() * plan.row_bytes() as usize;
    Ok(format!(
        "{} host_bitwise={} partition=permutation dispatch_replay={} selection=deterministic \
         recv_bytes={}/{}",
        report.line(),
        if bitwise { "yes" } else { "no" },
        if recv_total == recv_want { "yes" } else { "no" },
        recv_total,
        recv_want
    ))
}

/// A deterministic synthetic expert tensor source: random-looking but reproducible
/// FP8 weight bytes and F32 block scales at the product's expert geometry.
///
/// The shard round exists to wire the owned-only compute and the wire path, not to
/// produce a model answer; the equivalence legs still refuse, so a synthetic
/// weight is named as such rather than passed off as the checkpoint.
struct SyntheticExperts {
    hidden: u32,
    inter: u32,
}

impl SyntheticExperts {
    fn fp8(seed: u64, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        for (i, b) in out.iter_mut().enumerate() {
            state ^= state >> 30;
            state = state.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            state ^= state >> 27;
            state = state.wrapping_mul(0x94D0_49BB_1331_11EB);
            state ^= state >> 31;
            // A small exponent keeps the synthetic values inside the FP8 range.
            *b = ((state >> 33) as u8 & 0x3F) | ((i as u8) & 0x01);
        }
        out
    }

    fn f32(seed: u64, len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len * 4);
        for i in 0..len {
            let v = 0.02 + ((seed + i as u64) % 7) as f32 * 0.01;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }
}

impl ExpertTensorSource for SyntheticExperts {
    /// Deterministic synthetic bytes. The owned-expert compute calls this from its
    /// parallel staging workers, so the same bytes are produced whichever worker
    /// reads a key (the seed is `(layer, expert)` only).
    fn tensor(&self, layer: u32, expert: u32, name: &str) -> Result<Vec<u8>> {
        let seed = (layer as u64) << 32 | expert as u64;
        if name.ends_with("_scale_inv") {
            let rows = if name.contains("down_proj") {
                self.hidden.div_ceil(128) as u64
            } else {
                self.inter.div_ceil(128) as u64
            };
            let cols = if name.contains("down_proj") {
                self.inter.div_ceil(128) as u64
            } else {
                self.hidden.div_ceil(128) as u64
            };
            return Ok(SyntheticExperts::f32(seed ^ 0x5, (rows * cols) as usize));
        }
        let (rows, cols) = if name.contains("down_proj") {
            (self.hidden, self.inter)
        } else {
            (self.inter, self.hidden)
        };
        Ok(SyntheticExperts::fp8(seed, (rows as usize) * (cols as usize)))
    }
}

/// The device half of the sharded step: allocate the four-slot buffers on the
/// requested cards, run one owned-only expert round and return the evidence line.
///
/// The weights are the deterministic synthetic source (named in the line); the
/// round is a wiring gate for the owned-only compute and the wire path, not a
/// model answer.
pub fn moe_shard_device_line(cfg: &P5bConfig) -> Result<String> {
    let (picked, wts) = moe_shard_selection(cfg.tokens);
    let owners = moe_shard_owners(cfg.tokens, cfg.cards);
    let plan = MoeShardPlan::build(cfg.cards, 0, cfg.tokens, &picked, &wts, &owners)?;
    let hidden = plan.hidden();
    let inter = EP8_MOE_INTER as u32;
    let mut device = MoeShardDevice::alloc(plan)?;
    // One activation row per token, deterministic and distinct per token.
    let rows: Vec<Vec<f32>> = (0..cfg.tokens as usize)
        .map(|t| {
            (0..hidden as usize)
                .map(|j| 0.01 * (t as f32 + 1.0) + (j % 17) as f32 * 0.001)
                .collect()
        })
        .collect();
    device.upload_token_rows(&rows)?;
    let mut compute = OwnedExpertCompute::new(
        cfg.cards,
        hidden,
        inter,
        Box::new(SyntheticExperts { hidden, inter }),
    )?;
    let report = device.run(&mut compute)?;
    let mut line = format!("{} weights=synthetic", report.line());
    if let Some(note) = &report.sym_note {
        line.push_str(&format!(" sym_error={}", sanitize_detail(note)));
    }
    Ok(line)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_moves_every_cell_once_and_validates_its_slots() {
        let plan = DataPlanePlan::build(8, 4).expect("an eight-card round");
        assert_eq!(plan.rows(), 4 * ROUTED_TOP_K as usize);
        assert_eq!(plan.dispatch.len(), plan.combine.len());
        assert_eq!(plan.row_bytes, 6336);
        plan.check_slots()
            .expect("every segment is inside the four-slot contract");
        for seg in &plan.dispatch {
            assert_eq!((seg.src_slot, seg.dst_slot), (0, 1));
        }
        for seg in &plan.combine {
            assert_eq!((seg.src_slot, seg.dst_slot), (2, 3));
        }
    }

    #[test]
    fn host_replay_matches_the_expected_buffers() {
        let plan = DataPlanePlan::build(8, 4).expect("an eight-card round");
        let (recv, comb) = plan.replay_host();
        assert_eq!(recv, plan.host_recv);
        assert_eq!(comb, plan.host_comb);
    }

    #[test]
    fn expected_buffers_carry_the_row_payloads() {
        let plan = DataPlanePlan::build(4, 2).expect("a four-card round");
        let width = plan.row_bytes as usize;
        let card = (0..plan.cards as usize)
            .find(|c| plan.recv_bytes_per_card[*c] as usize >= width)
            .expect("at least one card receives a row");
        let first = &plan.host_recv[card][..width];
        let found = plan
            .host_hidden
            .iter()
            .any(|h| h.chunks_exact(width).any(|r| r == first));
        assert!(found, "the receive expectation is copied from a hidden row");
        let home = (0..plan.cards as usize)
            .find(|c| plan.comb_bytes_per_card[*c] as usize >= width)
            .expect("at least one home receives a combine row");
        let comb = &plan.host_comb[home][..width];
        let found = plan
            .host_oh
            .iter()
            .any(|h| h.chunks_exact(width).any(|r| r == comb));
        assert!(found, "the combine expectation is copied from an output row");
    }

    #[test]
    fn closing_ledger_computes_the_derived_resident_budget() {
        // The real card reading the capacity amendment names: 183359 MiB, times
        // the project's usable fraction. It is measurably not the nominal
        // decimal capacity.
        let total = 183_359u64 * 1024 * 1024;
        let close = ResidentClose::from_measurement(total, EP8_PER_CARD_WEIGHTS, 13_000_000_000);
        assert_eq!(close.residual(), 0);
        assert!(close.closes());
        assert_ne!(close.measured_usable, crate::B200_DEVICE_BYTES);
        assert!(close.line().contains("instrument=G-P5A1-9"));
        assert!(close.line().contains("residual=0"));
        // The unsourced estimate is refused as a measurement.
        let unsourced =
            ResidentClose::from_measurement(total, EP8_PER_CARD_WEIGHTS, UNSOURCED_WORKSPACE_BYTES);
        assert!(!unsourced.closes());
    }

    #[test]
    fn comm_line_carries_the_wire_calibre_and_is_never_thresholded() {
        let report = DataPlaneReport {
            cards: 8,
            n_tok: 8,
            k: 8,
            row_bytes: 6336,
            rows: 64,
            dispatch_rows: 64,
            combine_rows: 64,
            sym_vs_d2d_bitwise: Some(true),
            sym_first_diff: None,
            host_exact: true,
            dispatch_us: 12.5,
            combine_us: 11.25,
            peer: "sym",
            sym_note: None,
        };
        let line = report.comm_line();
        assert!(line.starts_with("mimo26f-p5b-comm detail="));
        assert!(line.contains("dispatch_bytes=50688"));
        assert!(line.contains("combine_bytes=50688"));
        assert!(line.contains("layers=76"));
        assert!(line.contains("peer=sym"));
        assert!(!line.contains("<="), "the observation carries no threshold");
        assert!(!line.contains(">="), "the observation carries no threshold");
        let exact = report.exact_line().expect("the symmetric path agreed");
        assert!(exact.starts_with("mimo26f-p5b-exact OK detail=sym_vs_d2d=bitwise"));
        assert!(exact.contains("rows=64"));
    }

    #[test]
    fn a_missing_symmetric_path_has_no_exact_line() {
        let report = DataPlaneReport {
            cards: 8,
            n_tok: 8,
            k: 8,
            row_bytes: 6336,
            rows: 64,
            dispatch_rows: 64,
            combine_rows: 64,
            sym_vs_d2d_bitwise: None,
            sym_first_diff: None,
            host_exact: true,
            dispatch_us: 1.0,
            combine_us: 2.0,
            peer: "d2d",
            sym_note: Some("sym copy across batched".to_string()),
        };
        assert!(report.exact_line().is_none());
        // The degradation still records the path that ran and the measured time.
        let comm = report.comm_line();
        assert!(comm.contains("peer=d2d"), "{comm}");
        assert!(comm.contains("sym_ran=no"), "{comm}");
        assert!(!comm.contains("<=") && !comm.contains(">="), "no threshold: {comm}");
        assert_eq!(report.sym_note.as_deref(), Some("sym copy across batched"));
    }

    #[test]
    fn refusal_lines_name_the_leg_and_stay_single_token_fields() {
        let line = P5bLeg::Equiv.refusal(
            REASON_NO_FORWARD,
            "the single card body computes\nall experts locally",
        );
        assert!(line.starts_with("mimo26f-p5b-equiv FAIL reason=no-eight-card-eager-forward"));
        assert!(line.contains("detail=the-single-card-body-computes-all-experts-locally"));
        assert_eq!(line.lines().count(), 1);
    }

    #[test]
    fn the_card_set_must_be_a_pair_or_larger() {
        assert!(DataPlanePlan::build(1, 4).is_err());
        assert!(DataPlanePlan::build(8, 0).is_err());
    }

    /// One synthetic round row: enough of `MoeShardReport` for the arm witness.
    fn shard_report(
        trunk_layer: u32,
        cells: usize,
        peer: &'static str,
        bitwise: Option<bool>,
    ) -> MoeShardReport {
        MoeShardReport {
            cards: 8,
            layer: trunk_layer.saturating_sub(3),
            trunk_layer,
            n_tok: 1,
            cells,
            recv_rows: cells as u32,
            sym_vs_d2d_bitwise: bitwise,
            sym_first_diff: None,
            comb_rows: vec![1; 8],
            peer,
            sym_note: None,
            attention_gate_owned: true,
        }
    }

    /// The eight-card arm witness is derived from the arm's own rounds: it names
    /// the layers, rounds and cells, and refuses every shape that did not drive
    /// the sharded step end to end. This is the sandbox half of the producer's
    /// `arm8` claim; the device half is the lease.
    #[test]
    fn the_eight_card_arm_witness_refuses_a_non_sharded_arm() {
        let complete: Vec<MoeShardReport> = (3..6)
            .flat_map(|layer| {
                (0..2).map(move |pass| shard_report(layer, 8 + pass, "sym", Some(true)))
            })
            .collect();
        let witness = ArmShardWitness::from_reports(&complete, 3, 2, 2, "replicated")
            .expect("a complete two-pass three-layer arm is a sharded arm");
        assert_eq!(witness.layers, 3);
        assert_eq!(witness.rounds, 6);
        assert_eq!(witness.cells, (8 + 9) * 3);
        assert_eq!(witness.sym_layers, 6);
        assert_eq!(witness.bitwise_layers, 6);
        assert_eq!(witness.peer, "sym");
        assert_eq!(witness.attention_scope, "replicated");
        let fields = witness.line_fields();
        for needle in [
            "moe_shard=installed",
            "shard_layers=3",
            "shard_rounds=6",
            "shard_cells=51",
            "peer=sym",
            "attention_gated_steps=2",
        ] {
            assert!(fields.contains(needle), "the arm fields miss `{needle}`: {fields}");
        }
        assert_eq!(REF_ARM_SHARD_FIELDS, "moe_shard=none routed_rounds=0");

        // No round at all: the arm ran the local walk only.
        let err = ArmShardWitness::from_reports(&[], 3, 2, 2, "replicated")
            .expect_err("an arm with no sharded round is not sharded");
        assert!(err.contains("ran no sharded routed-expert round"), "{err}");

        // A missing layer: the arm covered only two of the three.
        let missing: Vec<MoeShardReport> = complete
            .iter()
            .filter(|r| r.trunk_layer != 5)
            .cloned()
            .collect();
        let err = ArmShardWitness::from_reports(&missing, 3, 2, 2, "replicated")
            .expect_err("a missing routed layer is not a complete sharded arm");
        assert!(err.contains("covered 2 of the plan's 3"), "{err}");

        // A round that computed no cell.
        let mut empty = complete.clone();
        empty[0].cells = 0;
        let err = ArmShardWitness::from_reports(&empty, 3, 2, 2, "replicated")
            .expect_err("a zero-cell round is not a sharded round");
        assert!(err.contains("computed no (token, slot) cell"), "{err}");

        // The wrong pass count: five rows where two passes need six.
        let err = ArmShardWitness::from_reports(&complete[..5], 3, 2, 2, "replicated")
            .expect_err("a short round list is not a complete arm");
        assert!(err.contains("expected 2 pass(es) x 3 layer(s) = 6"), "{err}");

        // The attention gate never admitted a stage: the DP-attention half did
        // not run, so the arm cannot be called eight-card.
        let err = ArmShardWitness::from_reports(&complete, 3, 2, 0, "replicated")
            .expect_err("an un-gated attention half is not an eight-card arm");
        assert!(err.contains("attention ownership gate admitted no stage"), "{err}");

        // A d2d-only arm is honest about its peer and is not judged as the
        // symmetric path; it still has to cover every layer and pass.
        let d2d: Vec<MoeShardReport> = complete
            .iter()
            .map(|r| shard_report(r.trunk_layer, r.cells, "d2d", None))
            .collect();
        let witness = ArmShardWitness::from_reports(&d2d, 3, 2, 2, "replicated")
            .expect("a complete d2d arm is still a sharded arm");
        assert_eq!(witness.peer, "d2d");
        assert_eq!(witness.sym_layers, 0);

        // A symmetric round that did not agree with the fallback is refused: the
        // equivalence claim would stand on a path that was not byte-exact.
        let mut differ = complete.clone();
        differ[0].sym_vs_d2d_bitwise = Some(false);
        let err = ArmShardWitness::from_reports(&differ, 3, 2, 2, "replicated")
            .expect_err("a non-bitwise symmetric round is refused");
        assert!(err.contains("agreed byte for byte"), "{err}");

        // A plan with no routed layer cannot produce an eight-card arm.
        let err = ArmShardWitness::from_reports(&complete, 0, 2, 2, "replicated")
            .expect_err("a plan without routed layers is refused");
        assert!(err.contains("no routed-expert layers"), "{err}");
    }
}
