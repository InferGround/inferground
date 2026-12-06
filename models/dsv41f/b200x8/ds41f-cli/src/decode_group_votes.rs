//! Same-host DP8 scheduler votes. The EP device transport remains independent.

use std::io::{self, ErrorKind, Read, Write};
use std::os::linux::net::SocketAddrExt;
use std::os::unix::net::{SocketAddr, UnixListener, UnixStream};
use std::thread;
use std::time::{Duration, Instant};

const RANKS: usize = 8;
const FRAME_BYTES: usize = 10;
const JOIN_RETRY: Duration = Duration::from_millis(5);
const JOIN_ACK: [u8; 1] = [0x41];

#[derive(Clone, Copy)]
pub(super) enum Vote {
    Unfinished = 0,
    PrefillAll = 1,
    PrefillAny = 2,
    PrefillScheduled = 3,
    PrefillExecutable = 4,
    DecodeExecutable = 5,
    DecodePlaceholder = 6,
    DecodeDisposition = 7,
    /// Whether this packed prefill dispatch is YOCO producer-only.
    PrefillProducerOnly = 8,
    /// Whether this rank has a packed-prefill tail ready (tails run first).
    PrefillHasTail = 9,
    /// Eager prefill: a rank's two eager prefill bits, OR-reduced (`decode_scheduler::EAGER_*`).
    PrefillEager = 10,
    /// Expert re-placement: a barrier inside an expert re-placement round (every rank votes yes).
    ExpertReplace = 11,
    /// Draft skip: the decode round with a draft bit: a rank's two bits, OR-reduced
    /// (`DECODE_HAS_ROWS`, `DECODE_WANTS_DRAFT`).
    DecodeDraft = 12,
    /// Whether this rank has producer work right after a tail dispatch (the round extends
    /// with a producer dispatch if any rank has).
    PrefillProducerAfterTail = 13,
    // 14 was the separate refill vote (`PrefillRefill`); the refill bit now rides on the decode round.
    /// Event-driven refill: the decode round's vote carrying this rank's refill bit (offered by
    /// `next_phase` with `offer_refill`): `DecodeExecutable` counts the refill bit in the high
    /// nibble, `DecodeDisposition` and `DecodeDraft` OR it in as `REFILL_OR_BIT`.
    DecodeExecutableRefill = 15,
    DecodeDispositionRefill = 16,
    DecodeDraftRefill = 17,
    /// Long prefill pacing (serving): after a prefill dispatch, whether this rank still has a long
    /// prompt (longer than the short tier) whose prefill goes on (`DecodeScheduler::long_pending_after`).
    PrefillLong = 18,
}

#[derive(Clone, Copy)]
pub(super) enum DecodeRows {
    Full = 1,
    Empty = 2,
    Invalid = 4,
}

const DECODE_ROW_MASK: u8 =
    DecodeRows::Full as u8 | DecodeRows::Empty as u8 | DecodeRows::Invalid as u8;
/// Eager prefill: the bits a `PrefillEager` vote may carry.
const EAGER_MASK: u8 = 0b11;
/// Draft skip: the bits of a `DecodeDraft` vote: the rank has decode rows this step, and one of
/// its requests wants the draft step that follows this verify step.
const DECODE_HAS_ROWS: u8 = 0b01;
const DECODE_WANTS_DRAFT: u8 = 0b10;
const DECODE_DRAFT_MASK: u8 = DECODE_HAS_ROWS | DECODE_WANTS_DRAFT;
/// Event-driven refill: a rank's refill bit in a counting decode vote (the high nibble counts the
/// ranks that want a refill, the low nibble the ranks voting yes) and in an OR-reduced one.
const REFILL_COUNT_UNIT: u8 = 0x10;
const REFILL_OR_BIT: u8 = 0x80;

/// A decode-round vote that carries the refill bit: the vote it stands for, and the refill bit's
/// encoding (`REFILL_COUNT_UNIT` for a count, `REFILL_OR_BIT` otherwise); `(vote, 0)` for any other.
fn refill_base(vote: Vote) -> (Vote, u8) {
    match vote {
        Vote::DecodeExecutableRefill => (Vote::DecodeExecutable, REFILL_COUNT_UNIT),
        Vote::DecodeDispositionRefill => (Vote::DecodeDisposition, REFILL_OR_BIT),
        Vote::DecodeDraftRefill => (Vote::DecodeDraft, REFILL_OR_BIT),
        other => (other, 0),
    }
}

/// The bits an OR-reduced vote may carry, or `None` for a counting vote and the compact
/// decode disposition.
fn or_mask(vote: Vote) -> Option<u8> {
    match vote {
        Vote::PrefillEager => Some(EAGER_MASK),
        Vote::DecodeDraft => Some(DECODE_DRAFT_MASK),
        _ => None,
    }
}

enum Transport {
    Root([UnixStream; RANKS - 1]),
    Peer(UnixStream),
}

/// Each rank keeps one handle for the job. Rank 0 reduces the CPU values while
/// the other ranks block in their own worker; no calls touch EP buffers.
pub(super) struct GroupVotes {
    transport: Option<Transport>,
    timeout: Duration,
    round: u64,
    /// Decode host gap: how long a vote round polls its socket before it blocks in the read.
    spin: Duration,
    /// Event-driven refill: this rank's refill bit for the next decode-round vote (set by
    /// `offer_refill`, taken by that vote), and whether some rank's bit was set in the last one.
    refill_offer: Option<bool>,
    group_refill: bool,
}

/// Decode host gap (`DS41F_R12_VOTE_SPIN_US=n`, default 0 = off): a rank waiting for a vote frame polls
/// its socket for up to `n` microseconds before it falls back to the blocking read. A blocked
/// reader is put to sleep and pays a scheduler wake-up when the frame arrives; in a decode step
/// that wake-up sits between two GPU launches. Polling costs one busy core of the rank's own
/// CPU set for the time its peers need to reach the vote. Read once per process.
fn vote_spin() -> Duration {
    static SPIN: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *SPIN.get_or_init(|| {
        std::env::var("DS41F_R12_VOTE_SPIN_US").ok()
            .and_then(|text| text.parse::<u64>().ok())
            .filter(|&us| us <= 100_000)
            .map_or(Duration::ZERO, Duration::from_micros)
    })
}

impl GroupVotes {
    /// Every rank supplies the same job-unique address, and a distinct rank ID.
    /// The abstract Unix address is released when its last owner closes.
    pub(super) fn open(name: &str, rank: usize, timeout: Duration) -> io::Result<Self> {
        if rank >= RANKS || name.is_empty() || timeout.is_zero() {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "invalid DP8 vote identity or timeout",
            ));
        }
        let addr = SocketAddr::from_abstract_name(name.as_bytes())?;
        let deadline = Instant::now() + timeout;
        let transport = if rank == 0 {
            let listener = UnixListener::bind_addr(&addr)?;
            listener.set_nonblocking(true)?;
            let mut peers: [Option<UnixStream>; RANKS - 1] = std::array::from_fn(|_| None);
            for _ in 1..RANKS {
                let mut stream =
                    retry_until(deadline, || listener.accept().map(|(stream, _)| stream))?;
                let peer = receive::<1>(&mut stream, deadline, Duration::ZERO)?[0] as usize;
                if !(1..RANKS).contains(&peer) || peers[peer - 1].is_some() {
                    return Err(protocol_error("duplicate or invalid DP8 vote rank"));
                }
                peers[peer - 1] = Some(stream);
            }
            let mut peers = peers.map(|peer| peer.expect("accepted every DP8 peer"));
            for stream in &mut peers {
                send(stream, &JOIN_ACK, deadline)?;
            }
            Transport::Root(peers)
        } else {
            let mut stream = retry_until(deadline, || UnixStream::connect_addr(&addr))?;
            send(&mut stream, &[rank as u8], deadline)?;
            if receive::<1>(&mut stream, deadline, Duration::ZERO)? != JOIN_ACK {
                return Err(protocol_error("DP8 vote join acknowledgement differs"));
            }
            Transport::Peer(stream)
        };
        Ok(Self {
            transport: Some(transport),
            timeout,
            spin: vote_spin(),
            round: 0,
            refill_offer: None,
            group_refill: false,
        })
    }

    /// Return the number of affirmative votes after all eight ranks contributed.
    /// An error closes this rank's transport and propagates to its peers.
    pub(super) fn count(&mut self, vote: Vote, yes: bool) -> io::Result<usize> {
        debug_assert!(!matches!(vote, Vote::DecodeDisposition) && or_mask(vote).is_none()
            && refill_base(vote).1 == 0);
        if matches!(vote, Vote::DecodeExecutable) {
            if let Some(wants) = self.refill_offer.take() {
                let local = u8::from(yes) | if wants { REFILL_COUNT_UNIT } else { 0 };
                let combined = self.exchange(Vote::DecodeExecutableRefill, local)?;
                self.group_refill = combined >= REFILL_COUNT_UNIT;
                return Ok(usize::from(combined & (REFILL_COUNT_UNIT - 1)));
            }
        }
        self.exchange(vote, u8::from(yes)).map(usize::from)
    }

    /// One `count` round under a deadline of its own instead of the group's: a start-up barrier
    /// after work whose time differs between ranks by more than the group's timeout (pinning
    /// the host tier). The group's timeout applies again to the rounds after it.
    pub(super) fn count_within(&mut self, vote: Vote, yes: bool, timeout: Duration) -> io::Result<usize> {
        let group_timeout = std::mem::replace(&mut self.timeout, timeout);
        let result = self.count(vote, yes);
        self.timeout = group_timeout;
        result
    }

    /// Event-driven refill: this rank's refill bit rides on the next decode-round vote
    /// (`DecodeExecutable`, `DecodeDisposition` or `DecodeDraft`) instead of a vote round of its
    /// own. Every rank offers at the same points (the switch is process-wide), so every rank
    /// sends the same vote; the frame check rejects a mismatch.
    pub(super) fn offer_refill(&mut self, wants: bool) {
        self.refill_offer = Some(wants);
    }

    /// Event-driven refill: whether some rank set its refill bit in the last decode-round vote
    /// (cleared by the call; the same answer on every rank).
    pub(super) fn take_group_refill(&mut self) -> bool {
        std::mem::take(&mut self.group_refill)
    }

    /// Vote rounds this rank has completed (tests: the refill bit adds none).
    #[cfg(test)]
    pub(super) fn rounds(&self) -> u64 {
        self.round
    }

    /// An OR-reduced decode-round vote, with the offered refill bit if there is one.
    fn exchange_decode_or(&mut self, vote: Vote, value: u8) -> io::Result<u8> {
        let Some(wants) = self.refill_offer.take() else {
            return self.exchange(vote, value);
        };
        let refill_vote = match vote {
            Vote::DecodeDisposition => Vote::DecodeDispositionRefill,
            _ => Vote::DecodeDraftRefill,
        };
        let combined = self.exchange(refill_vote, value | if wants { REFILL_OR_BIT } else { 0 })?;
        self.group_refill = combined & REFILL_OR_BIT != 0;
        Ok(combined & !REFILL_OR_BIT)
    }

    /// Eager prefill: the OR of every rank's eager prefill bits (`decode_scheduler::EAGER_*`).
    pub(super) fn prefill_eager(&mut self, bits: u8) -> io::Result<u8> {
        if bits & !EAGER_MASK != 0 {
            return Err(io::Error::new(ErrorKind::InvalidInput, "invalid eager prefill bits"));
        }
        self.exchange(Vote::PrefillEager, bits)
    }

    /// Draft skip: the decode round of `DS41F_R11_CONTINUOUS=1` with one more bit per rank, in the
    /// same single round: whether any rank has decode rows this step, and whether any rank
    /// wants the draft step after it. A rank without rows never wants one.
    pub(super) fn decode_draft(&mut self, rows: bool, draft: bool) -> io::Result<(bool, bool)> {
        if draft && !rows {
            return Err(io::Error::new(ErrorKind::InvalidInput, "a rank without decode rows wants no draft"));
        }
        let local = if rows { DECODE_HAS_ROWS } else { 0 } | if draft { DECODE_WANTS_DRAFT } else { 0 };
        let bits = self.exchange_decode_or(Vote::DecodeDraft, local)?;
        Ok((bits & DECODE_HAS_ROWS != 0, bits & DECODE_WANTS_DRAFT != 0))
    }

    /// A bit for every distinct rank disposition, including unusable row counts.
    /// Only unanimous full-width or unanimous empty ranks may dispatch.
    pub(super) fn decode_placeholder(&mut self, rows: DecodeRows) -> io::Result<Option<bool>> {
        let bits = self.exchange_decode_or(Vote::DecodeDisposition, rows as u8)?;
        Ok(match bits {
            bits if bits == DecodeRows::Full as u8 => Some(false),
            bits if bits == DecodeRows::Empty as u8 => Some(true),
            _ => None,
        })
    }

    /// Exchange a disposition and accept any mix of full and empty ranks; only an
    /// invalid bit from some rank is an error.
    pub(super) fn decode_placeholder_any(&mut self, rows: DecodeRows) -> io::Result<u8> {
        let bits = self.exchange_decode_or(Vote::DecodeDisposition, rows as u8)?;
        if bits & DecodeRows::Invalid as u8 != 0 || bits & !DECODE_ROW_MASK != 0 {
            return Err(io::Error::new(ErrorKind::InvalidData, "a rank reported an invalid decode width"));
        }
        Ok(bits)
    }

    fn exchange(&mut self, vote: Vote, value: u8) -> io::Result<u8> {
        let Some(transport) = &mut self.transport else {
            return Err(io::Error::new(
                ErrorKind::BrokenPipe,
                "DP8 vote group is closed",
            ));
        };
        let result = exchange(
            transport,
            self.round,
            vote,
            value,
            Instant::now() + self.timeout,
            self.spin,
        );
        if result.is_ok() {
            self.round += 1;
        } else {
            self.transport = None;
        }
        result
    }
}

fn retry_until<T>(
    deadline: Instant,
    mut operation: impl FnMut() -> io::Result<T>,
) -> io::Result<T> {
    loop {
        let remaining = remaining(deadline)?;
        match operation() {
            Ok(value) => return Ok(value),
            Err(error)
                if matches!(
                    error.kind(),
                    ErrorKind::ConnectionRefused | ErrorKind::NotFound | ErrorKind::WouldBlock
                ) =>
            {
                thread::sleep(remaining.min(JOIN_RETRY));
            }
            Err(error) => return Err(error),
        }
    }
}

fn remaining(deadline: Instant) -> io::Result<Duration> {
    let duration = deadline.saturating_duration_since(Instant::now());
    if duration.is_zero() {
        Err(io::Error::new(
            ErrorKind::TimedOut,
            "DP8 vote deadline expired",
        ))
    } else {
        Ok(duration)
    }
}

fn protocol_error(message: &'static str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, message)
}

fn receive<const N: usize>(stream: &mut UnixStream, deadline: Instant, spin: Duration) -> io::Result<[u8; N]> {
    let mut frame = [0; N];
    let mut received = 0;
    if !spin.is_zero() {
        // Decode host gap: poll first; whatever is still missing after `spin` takes the blocking path.
        stream.set_nonblocking(true)?;
        let until = Instant::now() + spin;
        let polled = loop {
            match stream.read(&mut frame[received..]) {
                Ok(0) => {
                    break Err(io::Error::new(ErrorKind::UnexpectedEof, "DP8 vote peer closed"));
                }
                Ok(bytes) => {
                    received += bytes;
                    if received == N {
                        break Ok(());
                    }
                }
                Err(error) if error.kind() == ErrorKind::Interrupted => {}
                Err(error) if error.kind() == ErrorKind::WouldBlock => {
                    if Instant::now() >= until {
                        break Ok(());
                    }
                    std::hint::spin_loop();
                }
                Err(error) => break Err(error),
            }
        };
        stream.set_nonblocking(false)?;
        polled?;
    }
    while received < N {
        stream.set_read_timeout(Some(remaining(deadline)?))?;
        match stream.read(&mut frame[received..]) {
            Ok(0) => {
                return Err(io::Error::new(
                    ErrorKind::UnexpectedEof,
                    "DP8 vote peer closed",
                ));
            }
            Ok(bytes) => received += bytes,
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(error) if error.kind() == ErrorKind::WouldBlock => {
                return Err(io::Error::new(
                    ErrorKind::TimedOut,
                    "DP8 vote peer did not respond",
                ));
            }
            Err(error) => return Err(error),
        }
    }
    Ok(frame)
}

fn send(stream: &mut UnixStream, frame: &[u8], deadline: Instant) -> io::Result<()> {
    stream.set_write_timeout(Some(remaining(deadline)?))?;
    stream.write_all(frame)
}

fn check_frame(
    frame: &[u8; FRAME_BYTES],
    expect: &[u8; FRAME_BYTES],
    valid: impl FnOnce(u8) -> bool,
) -> io::Result<u8> {
    if frame[..9] != expect[..9] || !valid(frame[9]) {
        return Err(protocol_error(
            "DP8 vote round, operation, or count differs",
        ));
    }
    Ok(frame[9])
}

fn exchange(
    transport: &mut Transport,
    round: u64,
    vote: Vote,
    value: u8,
    deadline: Instant,
    spin: Duration,
) -> io::Result<u8> {
    let mut frame = [0; FRAME_BYTES];
    frame[..8].copy_from_slice(&round.to_le_bytes());
    frame[8] = vote as u8;
    frame[9] = value;
    let (base, refill) = refill_base(vote);
    let compact = matches!(base, Vote::DecodeDisposition);
    let or_mask = or_mask(base);
    match transport {
        Transport::Root(peers) => {
            let mut combined = value;
            for stream in &mut *peers {
                let peer = check_frame(&receive(stream, deadline, spin)?, &frame, |peer| {
                    if compact {
                        let rows = peer & !refill;
                        rows.is_power_of_two() && rows & DECODE_ROW_MASK == rows
                    } else if let Some(mask) = or_mask {
                        peer & !(mask | refill) == 0
                    } else {
                        peer & !(1 | refill) == 0
                    }
                })?;
                if compact || or_mask.is_some() {
                    combined |= peer;
                } else {
                    combined += peer;
                }
            }
            frame[9] = combined;
            for stream in peers {
                send(stream, &frame, deadline)?;
            }
            Ok(combined)
        }
        Transport::Peer(stream) => {
            send(stream, &frame, deadline)?;
            check_frame(&receive(stream, deadline, spin)?, &frame, |combined| {
                if compact {
                    let rows = combined & !refill;
                    combined & value == value && rows & DECODE_ROW_MASK == rows
                } else if let Some(mask) = or_mask {
                    combined & value == value && combined & !(mask | refill) == 0
                } else if refill != 0 {
                    combined % REFILL_COUNT_UNIT <= RANKS as u8 && combined / REFILL_COUNT_UNIT <= RANKS as u8
                } else {
                    combined <= RANKS as u8
                }
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};

    fn name() -> String {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        format!(
            "ds41f-r10-vote-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        )
    }

    fn run(test: impl Fn(usize, GroupVotes) + Sync) {
        let name = name();
        thread::scope(|scope| {
            for rank in 0..RANKS {
                let name = &name;
                let test = &test;
                scope.spawn(move || {
                    let group = GroupVotes::open(name, rank, Duration::from_secs(2)).unwrap();
                    test(rank, group);
                });
            }
        });
    }

    /// Decode host gap: polling before the blocking read gives the same rounds and results, also when
    /// a peer reaches the vote later than the polling window.
    #[test]
    fn polled_votes_match_the_blocking_rounds() {
        let name = name();
        thread::scope(|scope| {
            for rank in 0..RANKS {
                let name = &name;
                scope.spawn(move || {
                    let mut group = GroupVotes::open(name, rank, Duration::from_secs(2)).unwrap();
                    group.spin = Duration::from_micros(200);
                    for _ in 0..50 {
                        assert_eq!(group.count(Vote::Unfinished, rank < 3).unwrap(), 3);
                    }
                    if rank == 5 {
                        thread::sleep(Duration::from_millis(5));
                    }
                    assert_eq!(group.count(Vote::PrefillAll, rank != 7).unwrap(), 7);
                    let rows = if rank % 2 == 0 { DecodeRows::Full } else { DecodeRows::Empty };
                    assert_eq!(
                        group.decode_placeholder_any(rows).unwrap(),
                        DecodeRows::Full as u8 | DecodeRows::Empty as u8
                    );
                });
            }
        });
    }

    #[test]
    fn mixed_rank_votes_include_idle_ranks_and_preserve_rounds() {
        run(|rank, mut group| {
            assert_eq!(group.count(Vote::Unfinished, rank < 3).unwrap(), 3);
            assert_eq!(group.count(Vote::PrefillAll, rank != 7).unwrap(), 7);
            assert_eq!(group.count(Vote::PrefillAny, rank == 7).unwrap(), 1);
            assert_eq!(group.count(Vote::PrefillScheduled, false).unwrap(), 0);
            assert_eq!(group.count(Vote::PrefillScheduled, rank == 7).unwrap(), 1);
        });
    }

    #[test]
    fn eager_prefill_vote_ors_the_bits_of_every_rank() {
        run(|rank, mut group| {
            let bits = match rank {
                0 => 1,
                3 => 2,
                _ => 0,
            };
            assert_eq!(group.prefill_eager(bits).unwrap(), 3);
            assert_eq!(group.prefill_eager(u8::from(rank == 5)).unwrap(), 1);
            assert_eq!(group.prefill_eager(0).unwrap(), 0);
            // Rounds stay aligned with the counting votes.
            assert_eq!(group.count(Vote::PrefillAny, rank == 7).unwrap(), 1);
            assert!(group.prefill_eager(4).is_err(), "invalid bits are refused locally");
            assert_eq!(group.count(Vote::Unfinished, true).unwrap(), 8);
        });
    }

    /// Event-driven refill: an offered refill bit rides on the next decode-round vote (counting,
    /// disposition or draft) without a round of its own: the vote's own result is unchanged, every
    /// rank reads the same group bit once, an un-offered vote is the plain one, and a rank that did
    /// not offer when the others did closes the group (the vote kinds differ).
    #[test]
    fn refill_bit_rides_on_the_decode_vote() {
        run(|rank, mut group| {
            group.offer_refill(rank == 4);
            assert_eq!(group.count(Vote::DecodeExecutable, rank < 6).unwrap(), 6);
            assert!(group.take_group_refill());
            assert!(!group.take_group_refill(), "read once");
            group.offer_refill(false);
            assert_eq!(group.count(Vote::DecodeExecutable, true).unwrap(), RANKS);
            assert!(!group.take_group_refill());
            // Every rank with the refill bit and every rank voting yes: both nibbles at their maximum.
            group.offer_refill(true);
            assert_eq!(group.count(Vote::DecodeExecutable, true).unwrap(), RANKS);
            assert!(group.take_group_refill());
            group.offer_refill(rank == 0);
            assert_eq!(group.decode_placeholder_any(DecodeRows::Full).unwrap(), DecodeRows::Full as u8);
            assert!(group.take_group_refill());
            group.offer_refill(rank == 7);
            assert_eq!(group.decode_placeholder(DecodeRows::Empty).unwrap(), Some(true));
            assert!(group.take_group_refill());
            group.offer_refill(rank == 2);
            assert_eq!(group.decode_draft(true, rank == 1).unwrap(), (true, true));
            assert!(group.take_group_refill());
            // Without an offer: the plain vote, and no group bit.
            assert_eq!(group.count(Vote::DecodeExecutable, rank == 3).unwrap(), 1);
            assert!(!group.take_group_refill());
            assert_eq!(group.rounds(), 7, "one round per vote, the refill bit adds none");
        });
        run(|rank, mut group| {
            if rank != 5 {
                group.offer_refill(true);
            }
            assert!(group.count(Vote::DecodeExecutable, true).is_err());
        });
    }

    /// Draft skip: one round reduces both bits; a rank without rows cannot ask for a draft, and
    /// ranks that disagree on the vote kind (the switch) close the group.
    #[test]
    fn decode_draft_vote_ors_rows_and_draft_bits_in_one_round() {
        run(|rank, mut group| {
            assert_eq!(group.decode_draft(rank == 6, false).unwrap(), (true, false));
            assert_eq!(group.decode_draft(rank != 0, rank == 3).unwrap(), (true, true));
            assert_eq!(group.decode_draft(false, false).unwrap(), (false, false));
            assert!(group.decode_draft(false, true).is_err(), "refused locally, no round is spent");
            // Rounds stay aligned with the counting votes.
            assert_eq!(group.count(Vote::Unfinished, rank < 3).unwrap(), 3);
        });
        run(|rank, mut group| {
            let result = if rank == 5 {
                group.count(Vote::DecodeExecutable, true).map(|_| ())
            } else {
                group.decode_draft(true, true).map(|_| ())
            };
            assert!(result.is_err());
            if rank == 0 {
                assert_eq!(result.unwrap_err().kind(), ErrorKind::InvalidData);
            }
        });
    }

    #[test]
    fn compact_decode_vote_requires_a_unanimous_usable_width() {
        run(|rank, mut group| {
            assert_eq!(
                group.decode_placeholder(DecodeRows::Full).unwrap(),
                Some(false)
            );
            assert_eq!(
                group.decode_placeholder(DecodeRows::Empty).unwrap(),
                Some(true)
            );
            for rows in [
                if rank == 3 {
                    DecodeRows::Empty
                } else {
                    DecodeRows::Full
                },
                if rank == 3 {
                    DecodeRows::Invalid
                } else {
                    DecodeRows::Empty
                },
                if rank == 3 {
                    DecodeRows::Invalid
                } else {
                    DecodeRows::Full
                },
                DecodeRows::Invalid,
            ] {
                assert_eq!(group.decode_placeholder(rows).unwrap(), None);
            }
            assert_eq!(group.count(Vote::Unfinished, rank < 3).unwrap(), 3);
        });
    }

    #[test]
    fn compact_decode_vote_rejects_invalid_frames_and_protocol_mismatch() {
        for bad_value in [0, 3, 8] {
            run(|rank, mut group| {
                let result = if rank == 3 {
                    group.exchange(Vote::DecodeDisposition, bad_value)
                } else {
                    group.exchange(Vote::DecodeDisposition, DecodeRows::Empty as u8)
                };
                assert!(result.is_err());
                if rank == 0 {
                    assert_eq!(result.unwrap_err().kind(), ErrorKind::InvalidData);
                }
            });
        }
        run(|rank, mut group| {
            let result = if rank == 5 {
                group.count(Vote::DecodeExecutable, true).map(|_| ())
            } else {
                group.decode_placeholder(DecodeRows::Full).map(|_| ())
            };
            assert!(result.is_err());
            if rank == 0 {
                assert_eq!(result.unwrap_err().kind(), ErrorKind::InvalidData);
            }
        });
    }

    #[test]
    fn missing_peer_closes_the_group() {
        run(|rank, mut group| {
            if rank == 3 {
                return;
            }
            assert!(group.count(Vote::Unfinished, true).is_err());
            assert_eq!(
                group.count(Vote::Unfinished, true).unwrap_err().kind(),
                ErrorKind::BrokenPipe
            );
        });
    }

    #[test]
    fn wrong_operation_closes_the_group() {
        run(|rank, mut group| {
            let op = if rank == 5 {
                Vote::PrefillAny
            } else {
                Vote::Unfinished
            };
            let error = group.count(op, true).unwrap_err();
            if rank == 0 {
                assert_eq!(error.kind(), ErrorKind::InvalidData);
            }
        });
    }

    #[test]
    fn stalled_peer_has_a_bounded_vote_deadline() {
        let joined = Arc::new(Barrier::new(RANKS));
        run(|rank, mut group| {
            joined.wait();
            if rank == 7 {
                thread::sleep(Duration::from_millis(160));
                return;
            }
            group.timeout = Duration::from_millis(40);
            let error = group.count(Vote::Unfinished, true).unwrap_err();
            if rank == 0 {
                assert_eq!(error.kind(), ErrorKind::TimedOut);
            }
        });
    }

    /// A start-up barrier waits past the group's timeout for a late rank; the next round has the
    /// group's timeout again.
    #[test]
    fn barrier_round_waits_past_the_group_timeout() {
        let joined = Arc::new(Barrier::new(RANKS));
        run(|rank, mut group| {
            group.timeout = Duration::from_millis(40);
            joined.wait();
            if rank == 7 {
                thread::sleep(Duration::from_millis(200));
            }
            assert_eq!(group.count_within(Vote::Unfinished, false, Duration::from_secs(5)).unwrap(), 0);
            assert_eq!(group.timeout, Duration::from_millis(40));
            assert_eq!(group.count(Vote::Unfinished, rank < 2).unwrap(), 2);
        });
    }

    #[test]
    fn duplicate_ranks_are_rejected() {
        let name = name();
        let timeout = Duration::from_secs(2);
        thread::scope(|scope| {
            let root = scope.spawn(|| GroupVotes::open(&name, 0, timeout));
            let peer_a = scope.spawn(|| GroupVotes::open(&name, 1, timeout));
            let peer_b = scope.spawn(|| GroupVotes::open(&name, 1, timeout));
            let Err(error) = root.join().unwrap() else {
                panic!("duplicate rank was accepted");
            };
            assert_eq!(error.kind(), ErrorKind::InvalidData);
            assert!(peer_a.join().unwrap().is_err());
            assert!(peer_b.join().unwrap().is_err());
        });
    }
}
