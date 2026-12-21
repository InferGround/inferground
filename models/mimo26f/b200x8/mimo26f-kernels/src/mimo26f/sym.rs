//! Symmetric all-to-all data plane: the four-slot base-address table and the
//! batched cross-card copy descriptors.
//!
//! The table is the one structure every card agrees on: `cards * 4` device
//! pointers, laid out as `ptrs[card * 4 + slot]` with the fixed slot order
//! `0 = hidden`, `1 = recv`, `2 = oh`, `3 = comb`. Each card holds its own copy
//! of the table and all copies carry identical contents, which is what lets one
//! kernel launch resolve a peer address without a host round trip.
//!
//! Two exit paths exist when peer access is unavailable, and the policy is
//! explicit rather than a silent no-op: either fall back to per-segment copies,
//! or refuse by name. The byte-for-byte comparison of the two paths is a
//! lease-side gate; this module only owns the table shape, the slot contract and
//! the refusal wording, all of which are judgeable without a device.
//!
//! Device side: the batched copy kernel lives in `cuda/sym.cu`. It is a port of
//! the symmetric one-sided-copy semantics, not a link against another crate.

#[cfg(not(mimo26f_no_cuda))]
use crate::error::check;
use crate::error::{Error, Result};
use crate::host::DeviceBuf;

/// Slots in the symmetric table, in the fixed order
/// `0 = hidden`, `1 = recv`, `2 = oh`, `3 = comb`.
pub const SYM_SLOTS: u32 = 4;

/// Bytes of one table entry (a device pointer).
pub const SYM_ENTRY_BYTES: u64 = 8;

/// The four slot names, in index order.
pub const SYM_SLOT_NAMES: [&str; 4] = ["hidden", "recv", "oh", "comb"];

/// The named refusal when peer access is unavailable and the policy forbids the
/// per-segment fallback.
pub const PEER_REFUSAL: &str =
    "ep8: peer access unavailable and the policy forbids the per-segment fallback";

/// Size of the symmetric pointer table, in bytes: `cards * 4 * 8`.
pub fn sym_table_bytes(cards: u32) -> usize {
    cards as usize * SYM_SLOTS as usize * SYM_ENTRY_BYTES as usize
}

/// Named failures of the symmetric data plane.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SymError {
    /// `ep8: sym slot <s> out of range (slots=4)`
    SlotRange { slot: i64 },
    /// `ep8: peer access unavailable and the policy forbids the per-segment fallback`
    PeerUnavailable,
    /// `ep8: sym table for <cards> cards is <bytes> B, expected <want> B`
    TableBytes { cards: u32, bytes: usize, want: usize },
    /// `mimo26f-sym: <what> is empty`
    Empty { what: &'static str },
    /// A kernel-side failure, carried as its message.
    Device(String),
}

impl std::fmt::Display for SymError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SymError::SlotRange { slot } => {
                write!(f, "ep8: sym slot {slot} out of range (slots={SYM_SLOTS})")
            }
            SymError::PeerUnavailable => write!(f, "{PEER_REFUSAL}"),
            SymError::TableBytes { cards, bytes, want } => write!(
                f,
                "ep8: sym table for {cards} cards is {bytes} B, expected {want} B"
            ),
            SymError::Empty { what } => write!(f, "mimo26f-sym: {what} is empty"),
            SymError::Device(e) => write!(f, "mimo26f-sym: {e}"),
        }
    }
}

impl std::error::Error for SymError {}

impl From<Error> for SymError {
    fn from(e: Error) -> Self {
        SymError::Device(e.0.to_string())
    }
}

/// How the data plane proceeds when peer access is unavailable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeerPolicy {
    /// Copy segment by segment with the plain device-to-device path.
    PerSegmentFallback,
    /// Refuse by name; never produce bytes through an unverified path.
    Refuse,
}

/// The symmetric four-slot base-address table for `cards` cards.
///
/// Pure host description: it validates the slot contract and the table size.
/// The device pointers themselves are supplied by the caller as a
/// [`DeviceBuf`] laid out exactly as [`SymSlotTable::index`] describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SymSlotTable {
    cards: u32,
    slots: u32,
    peer: bool,
    policy: PeerPolicy,
}

impl SymSlotTable {
    /// The product table: four slots, peer access assumed requested and
    /// established.
    pub fn new(cards: u32) -> std::result::Result<Self, SymError> {
        Self::with_peer(cards, true)
    }

    /// A table whose peer access was not established.
    pub fn without_peer(cards: u32) -> std::result::Result<Self, SymError> {
        Self::with_peer(cards, false)
    }

    /// A table without peer access that permits the per-segment fallback.
    pub fn without_peer_with_fallback(cards: u32) -> std::result::Result<Self, SymError> {
        Ok(Self { cards, slots: SYM_SLOTS, peer: false, policy: PeerPolicy::PerSegmentFallback })
    }

    /// An arbitrary table shape, for the shape checks.
    pub fn with_slots(cards: u32, slots: u32) -> std::result::Result<Self, SymError> {
        if cards == 0 {
            return Err(SymError::Empty { what: "card set" });
        }
        Ok(Self { cards, slots, peer: true, policy: PeerPolicy::Refuse })
    }

    fn with_peer(cards: u32, peer: bool) -> std::result::Result<Self, SymError> {
        if cards == 0 {
            return Err(SymError::Empty { what: "card set" });
        }
        Ok(Self { cards, slots: SYM_SLOTS, peer, policy: PeerPolicy::Refuse })
    }

    pub fn cards(&self) -> u32 {
        self.cards
    }

    pub fn slots(&self) -> u32 {
        self.slots
    }

    /// Entries in the table.
    pub fn entries(&self) -> usize {
        self.cards as usize * self.slots as usize
    }

    /// Bytes of the table, derived from its shape.
    pub fn bytes(&self) -> u64 {
        self.entries() as u64 * SYM_ENTRY_BYTES
    }

    pub fn slot_name(&self, slot: u32) -> &'static str {
        SYM_SLOT_NAMES
            .get(slot as usize)
            .copied()
            .unwrap_or("unknown")
    }

    /// The index contract: `ptrs[card * slots + slot]`.
    pub fn index(&self, card: u32, slot: i32) -> std::result::Result<usize, SymError> {
        if slot < 0 || slot as u32 >= self.slots {
            return Err(SymError::SlotRange { slot: slot as i64 });
        }
        Ok((card * self.slots + slot as u32) as usize)
    }

    /// Cross-check the table against the canonical byte count for `cards`.
    pub fn check_size(&self) -> std::result::Result<(), SymError> {
        let want = sym_table_bytes(self.cards);
        if self.bytes() as usize != want {
            return Err(SymError::TableBytes {
                cards: self.cards,
                bytes: self.bytes() as usize,
                want,
            });
        }
        Ok(())
    }

    /// Whether peer access was actually established.
    pub fn peer_copy_ok(&self) -> bool {
        self.peer
    }

    pub fn policy(&self) -> PeerPolicy {
        self.policy
    }

    /// The policy decision for a copy that needs peer access. `context` is
    /// ignored; it exists so a caller can pass the operation name it is refusing
    /// for, and the message stays the one the failure table names.
    pub fn peer_copy(&self, _context: &str) -> std::result::Result<(), SymError> {
        if self.peer || self.policy == PeerPolicy::PerSegmentFallback {
            Ok(())
        } else {
            Err(SymError::PeerUnavailable)
        }
    }
}

/// One segment of a batched **symmetric direct-access copy**: copy `bytes` from
/// `ptrs[src_card * 4 + src_slot] + src_off` into
/// `ptrs[dst_card * 4 + dst_slot] + dst_off`, where `ptrs` is the per-card
/// symmetric base table (4 slots per card: hidden / recv / oh / comb).
///
/// The dispatch leg is `0 -> 1` on the destination card; the combine leg is
/// `2 -> 3`, read from the peer.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SymSeg {
    pub src_card: i32,
    pub src_slot: i32,
    pub src_off: u64,
    pub dst_card: i32,
    pub dst_slot: i32,
    /// Explicit padding so the host struct layout matches `SymSegDev` in
    /// `cuda/sym.cu` field for field; the kernel reads the scratch buffer as an
    /// array of these.
    pub _pad: i32,
    pub dst_off: u64,
    pub bytes: u64,
}

// The kernel reads these fields as plain data; a segment list is not aliased.
unsafe impl Send for SymSeg {}

impl SymSeg {
    /// Validate one segment against the table and the slot contract.
    pub fn validate(&self, table: &SymSlotTable) -> std::result::Result<(), SymError> {
        if self.src_card < 0 || self.src_card as u32 >= table.cards() {
            return Err(SymError::Empty { what: "segment source card" });
        }
        if self.dst_card < 0 || self.dst_card as u32 >= table.cards() {
            return Err(SymError::Empty { what: "segment destination card" });
        }
        table.index(self.src_card as u32, self.src_slot)?;
        table.index(self.dst_card as u32, self.dst_slot)?;
        if self.bytes == 0 {
            return Err(SymError::Empty { what: "segment payload" });
        }
        Ok(())
    }

    /// The dispatch leg: home `0 = hidden` into the destination's `1 = recv`.
    pub fn dispatch(src_card: i32, src_off: u64, dst_card: i32, dst_off: u64, bytes: u64) -> Self {
        Self { src_card, src_slot: 0, src_off, dst_card, dst_slot: 1, _pad: 0, dst_off, bytes }
    }

    /// The combine leg: the expert card's `2 = oh` back to the home `3 = comb`.
    pub fn combine(src_card: i32, src_off: u64, dst_card: i32, dst_off: u64, bytes: u64) -> Self {
        Self { src_card, src_slot: 2, src_off, dst_card, dst_slot: 3, _pad: 0, dst_off, bytes }
    }
}

/// Whether the batched symmetric path is usable: peer access requested **and**
/// actually established.
///
/// False in a declarations-only build, where no device exists to have
/// established it.
pub fn peer_copy_ok() -> bool {
    PEER_ENABLED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Set once the runtime has established peer access for at least one
/// cross-device pair. The device upload path owns the probe; a declarations-only
/// build never sets it.
pub static PEER_ENABLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Batched symmetric copy: one launch resolves every segment's absolute address
/// from the table and copies across cards.
///
/// `desc` is caller-provided scratch sized to hold `segs`; `ptrs` is the
/// device-resident `u64[cards * 4]` table, identical on every card. Requires
/// peer access: gate on [`peer_copy_ok`] and use the per-segment fallback
/// otherwise.
#[cfg(not(mimo26f_no_cuda))]
pub fn sym_copy_across_batched(
    desc: &mut DeviceBuf,
    ptrs: &DeviceBuf,
    segs: &[SymSeg],
) -> Result {
    if segs.is_empty() {
        return Ok(());
    }
    let want = segs.len() * std::mem::size_of::<SymSeg>();
    if want > desc.bytes() {
        return Err(Error("sym copy batched desc scratch too small"));
    }
    if ptrs.bytes() < sym_table_bytes(1) {
        return Err(Error("sym table is too small for one card"));
    }
    desc.write(0, as_bytes(segs))?;
    check(
        unsafe { mimo26f_sym_copy_segs(desc.ptr(), ptrs.ptr(), segs.len() as i32) },
        "sym copy across batched",
    )
}

/// Declarations-only build: the symmetric copy cannot run and says so instead of
/// producing bytes through an unverified path.
#[cfg(mimo26f_no_cuda)]
pub fn sym_copy_across_batched(
    _desc: &mut DeviceBuf,
    _ptrs: &DeviceBuf,
    _segs: &[SymSeg],
) -> Result {
    Err(Error("sym copy across batched requires a CUDA build"))
}

/// Per-segment fallback: the same bytes through the plain device-to-device path,
/// used when peer access is unavailable and the policy allows it.
#[cfg(not(mimo26f_no_cuda))]
pub fn sym_copy_per_segment(
    desc: &mut DeviceBuf,
    ptrs: &DeviceBuf,
    segs: &[SymSeg],
) -> Result {
    if segs.is_empty() {
        return Ok(());
    }
    let want = segs.len() * std::mem::size_of::<SymSeg>();
    if want > desc.bytes() {
        return Err(Error("sym fallback desc scratch too small"));
    }
    if ptrs.bytes() < sym_table_bytes(1) {
        return Err(Error("sym table is too small for one card"));
    }
    desc.write(0, as_bytes(segs))?;
    check(
        unsafe { mimo26f_sym_copy_segs_d2d(desc.ptr(), ptrs.ptr(), segs.len() as i32) },
        "sym copy per segment",
    )
}

/// Declarations-only build: see the CUDA twin.
#[cfg(mimo26f_no_cuda)]
pub fn sym_copy_per_segment(
    _desc: &mut DeviceBuf,
    _ptrs: &DeviceBuf,
    _segs: &[SymSeg],
) -> Result {
    Err(Error("sym copy per segment requires a CUDA build"))
}

/// Reinterpret a segment slice as bytes, the way the kernel scratch buffer
/// expects it.
#[cfg(not(mimo26f_no_cuda))]
fn as_bytes<T: Copy>(data: &[T]) -> &[u8] {
    // SAFETY: `SymSeg` is `repr(C)` and plain-old-data; the kernel reads the
    // scratch as an array of segments.
    unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
    }
}

#[cfg(not(mimo26f_no_cuda))]
extern "C" {
    /// Batched symmetric copy; implemented in `cuda/sym.cu`.
    fn mimo26f_sym_copy_segs(
        desc: *const core::ffi::c_void,
        ptrs: *const core::ffi::c_void,
        n: i32,
    ) -> i32;
    /// Per-segment device-to-device fallback; implemented in `cuda/sym.cu`.
    fn mimo26f_sym_copy_segs_d2d(
        desc: *const core::ffi::c_void,
        ptrs: *const core::ffi::c_void,
        n: i32,
    ) -> i32;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_shape_is_cards_times_four_pointers() {
        let table = SymSlotTable::new(8).expect("eight cards");
        assert_eq!(table.entries(), 32);
        assert_eq!(table.bytes(), 256);
        table.check_size().expect("8 cards is 256 B");
        assert_eq!(sym_table_bytes(8), 256);
        assert_eq!(sym_table_bytes(1), 32);
        assert_eq!(table.slot_name(3), "comb");
        assert_eq!(table.index(7, 3).expect("in range"), 31);
    }

    #[test]
    fn segment_layout_matches_the_kernel_struct() {
        // The CUDA twin reads these fields positionally.
        assert_eq!(std::mem::size_of::<SymSeg>(), 48);
        assert_eq!(std::mem::align_of::<SymSeg>(), 8);
    }

    #[test]
    fn segment_legs_and_slot_contract() {
        let table = SymSlotTable::new(4).expect("four cards");
        let d = SymSeg::dispatch(0, 0, 1, 0, 6336);
        assert_eq!((d.src_slot, d.dst_slot), (0, 1));
        d.validate(&table).expect("a dispatch segment is well formed");
        let c = SymSeg::combine(1, 0, 0, 0, 6336);
        assert_eq!((c.src_slot, c.dst_slot), (2, 3));
        c.validate(&table).expect("a combine segment is well formed");
        let bad = SymSeg { src_slot: 4, ..d };
        let err = bad.validate(&table).expect_err("slot 4 is out of range");
        assert_eq!(err.to_string(), "ep8: sym slot 4 out of range (slots=4)");
    }

    #[test]
    fn peer_policy_is_named() {
        let refused = SymSlotTable::without_peer(4).expect("four cards");
        assert!(!refused.peer_copy_ok());
        let err = refused.peer_copy("dispatch").expect_err("the policy refuses");
        assert_eq!(err.to_string(), PEER_REFUSAL);
        let fallback = SymSlotTable::without_peer_with_fallback(4).expect("four cards");
        fallback.peer_copy("dispatch").expect("the fallback is allowed");
    }
}
