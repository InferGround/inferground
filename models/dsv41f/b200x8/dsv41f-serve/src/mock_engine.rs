//! CPU stand-in for the DSV41F engine: an 8-rank group with an all-reduce
//! (threads in one process for unit tests, or worker processes over abstract
//! Unix sockets for `--features mock-engine`), FIFO admission into 4 slots,
//! 1..=3 tokens per request and step (DSpark-like), deterministic token
//! values, an EOS at position 6 of every fifth request, and injectable
//! failures. Test and CPU-integration use only; never part of a release build.
//!
//! Grammar-constrained requests run the two-phase step: the draft is
//! the last committed token repeated `K` = 5 times (empty at prefill), the
//! first `legal_draft` draft tokens are accepted and the bonus token is the
//! smallest token id the mask row after them allows (greedy under the mask);
//! a terminated grammar gets the request's first stop token. Requests with
//! logprobs get deterministic fake values (chosen token first, top-k sorted,
//! every logprob at most 0, -inf for an alternative the grammar forbids).

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use inferground_backend::{RequestId, TokenLogprob};

use crate::geometry::NEXTN;
use crate::ipc::{RankLoad, WorkerRequest};
use crate::rank_loop::{DraftRequest, RankEngine, StepMasks, StepOutput};

pub const WORLD: usize = 8;
pub const SLOTS: usize = 4;
pub const EOS: u32 = 1;
/// The V4.1F vocabulary (alternatives of fake logprobs stay inside it).
pub const VOCAB: u32 = 129_280;

/// Fake logprobs of `ids`, the first at `position`: the chosen token first,
/// then `k - 1` neighbours, most likely first, every value at most 0.
pub fn fake_logprobs(ids: &[u32], position: u32, k: u8) -> Vec<TokenLogprob> {
    ids.iter()
        .zip(position..)
        .map(|(&token, p)| {
            let logprob = -0.01 - 0.1 * (p % 5) as f32;
            let top = (0..u32::from(k)).map(|i| ((token + i) % VOCAB, logprob - 0.5 * i as f32)).collect();
            TokenLogprob { token, logprob, top }
        })
        .collect()
}

/// [`fake_logprobs`] under grammar masks (`row(i)` = the mask of the i-th token), as the engine
/// reports them: an alternative the mask forbids has -inf and comes after the allowed ones.
fn masked_logprobs<'m>(ids: &[u32], position: u32, k: u8, row: impl Fn(usize) -> Option<&'m [u32]>) -> Vec<TokenLogprob> {
    let mut entries = fake_logprobs(ids, position, k);
    for (i, entry) in entries.iter_mut().enumerate() {
        let Some(mask) = row(i) else { continue };
        for (token, value) in entry.top.iter_mut().skip(1) {
            if !bit(mask, *token) {
                *value = f32::NEG_INFINITY;
            }
        }
        entry.top.sort_by(|a, b| b.1.total_cmp(&a.1));
    }
    entries
}

/// Generation-counted all-reduce of booleans; poisoned when a rank fails.
pub struct Group {
    state: Mutex<(u64, usize, usize, usize, bool)>,
    cv: Condvar,
}

impl Group {
    pub fn new() -> Arc<Self> {
        Arc::new(Self { state: Mutex::new((0, 0, 0, 0, false)), cv: Condvar::new() })
    }

    pub fn count(&self, flag: bool) -> Result<usize, String> {
        let mut s = self.state.lock().unwrap();
        if s.4 {
            return Err("group poisoned".into());
        }
        let generation = s.0;
        s.2 += usize::from(flag);
        s.1 += 1;
        if s.1 == WORLD {
            s.3 = s.2;
            s.1 = 0;
            s.2 = 0;
            s.0 += 1;
            self.cv.notify_all();
            return Ok(s.3);
        }
        while s.0 == generation && !s.4 {
            s = self.cv.wait(s).unwrap();
        }
        if s.0 == generation { Err("group poisoned".into()) } else { Ok(s.3) }
    }

    pub fn poison(&self) {
        self.state.lock().unwrap().4 = true;
        self.cv.notify_all();
    }
}

/// The token the mock emits at `position` of request `rid` (EOS for every
/// fifth request at position 6).
/// The vocabulary the mock checks `logit_bias` against (the DSV4.1-Flash head).
/// `DS41F_CACHE_BRANCH_SNAPSHOT` as the engine reads it (`[scheduler] cache_branch_snapshot`).
fn mock_branch_snapshot() -> bool {
    matches!(std::env::var("DS41F_CACHE_BRANCH_SNAPSHOT").as_deref(), Ok("1") | Ok("true"))
}

const MOCK_VOCAB: u32 = 129_280;

/// FNV-1a 64 of `bytes`: the image checksum the mock logs (the CPU end-to-end test computes
/// the same over the pixels it expects).
fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3))
}

/// The mock's prefix cache: pool pages and snapshot slots per rank.
const MOCK_CACHE_PAGES: u32 = 4096;
const MOCK_STATE_SLOTS: u32 = 64;

pub fn token(rid: u64, position: u32) -> u32 {
    if rid.is_multiple_of(5) && position == 6 { EOS } else { 10 + ((rid * 31 + position as u64 * 7) % 50) as u32 }
}

/// The token the mock emits under a request's `logit_bias`: a bias of
/// at least +100 forces the token with the largest such bias; a bias of -100 or less bans a
/// token, and the natural token moves on to the next one the bias allows. Penalties and min_p
/// reach the engine but leave the mock's tokens as they are.
pub fn biased_token(rid: u64, position: u32, bias: &[(u32, f32)]) -> u32 {
    let forced = bias.iter().filter(|&&(_, v)| v >= 100.0).max_by(|a, b| a.1.total_cmp(&b.1));
    if let Some(&(token, _)) = forced {
        return token;
    }
    let banned = |t: u32| bias.iter().any(|&(b, v)| b == t && v <= -100.0);
    let mut t = token(rid, position);
    for _ in 0..50 {
        if !banned(t) {
            break;
        }
        t = 10 + (t.saturating_sub(10) + 1) % 50;
    }
    t
}

struct MockRequest {
    rid: RequestId,
    bias: Vec<(u32, f32)>,
    max_new: u32,
    produced: u32,
    retire: bool,
    grammar: bool,
    stop: Vec<u32>,
    logprobs: Option<u8>,
    /// The last committed token (drafts of constrained requests repeat it).
    last: Option<u32>,
}

/// A step between `step_begin` and `step_finish`.
struct PendingStep {
    output: StepOutput,
    /// Constrained rows and their drafts.
    constrained: Vec<(RequestId, Vec<u32>)>,
}

/// The smallest token a bitmap row allows.
fn smallest_allowed(row: &[u32]) -> Option<u32> {
    row.iter().enumerate().find(|(_, &w)| w != 0).map(|(i, &w)| i as u32 * 32 + w.trailing_zeros())
}

fn bit(row: &[u32], token: u32) -> bool {
    row.get((token / 32) as usize).is_some_and(|w| w & (1 << (token % 32)) != 0)
}

/// The group collective a mock rank uses.
pub enum GroupHandle {
    /// Ranks are threads of this process.
    Local(Arc<Group>),
    /// Ranks are processes (the `inferground worker`s of a CPU serve run).
    Socket(SocketGroup),
}

impl GroupHandle {
    fn count(&mut self, flag: bool) -> Result<usize, String> {
        match self {
            Self::Local(group) => group.count(flag),
            Self::Socket(group) => group.count(flag),
        }
    }

    fn poison(&mut self) {
        match self {
            Self::Local(group) => group.poison(),
            Self::Socket(group) => group.peers.clear(),
        }
    }
}

/// Cross-process all-reduce of booleans, the shape of the engine's DP8
/// `GroupVotes`: rank 0 owns one stream per peer; every round each peer sends
/// one byte, rank 0 replies with the sum. A closed peer fails the round.
pub struct SocketGroup {
    rank: u16,
    peers: Vec<UnixStream>,
}

impl SocketGroup {
    /// Join the group named `name` (all ranks pass the same, distinct ranks).
    pub fn join(name: &str, rank: u16, world: usize, timeout: Duration) -> Result<Self, String> {
        use std::os::linux::net::SocketAddrExt;
        let addr = std::os::unix::net::SocketAddr::from_abstract_name(format!("{name}-mock-votes").as_bytes())
            .map_err(|e| e.to_string())?;
        let deadline = Instant::now() + timeout;
        if rank == 0 {
            let listener = std::os::unix::net::UnixListener::bind_addr(&addr).map_err(|e| format!("mock votes: {e}"))?;
            listener.set_nonblocking(true).map_err(|e| e.to_string())?;
            let mut peers: Vec<Option<UnixStream>> = (1..world).map(|_| None).collect();
            while peers.iter().any(Option::is_none) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        stream.set_nonblocking(false).map_err(|e| e.to_string())?;
                        let mut id = [0u8; 2];
                        stream.read_exact(&mut id).map_err(|e| e.to_string())?;
                        let peer = u16::from_le_bytes(id) as usize;
                        let slot = peers.get_mut(peer.wrapping_sub(1)).ok_or("mock votes: bad peer rank")?;
                        *slot = Some(stream);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        if Instant::now() >= deadline {
                            return Err("mock votes: peers did not join".into());
                        }
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(e) => return Err(e.to_string()),
                }
            }
            Ok(Self { rank, peers: peers.into_iter().map(|p| p.expect("joined")).collect() })
        } else {
            loop {
                match UnixStream::connect_addr(&addr) {
                    Ok(mut stream) => {
                        stream.write_all(&rank.to_le_bytes()).map_err(|e| e.to_string())?;
                        return Ok(Self { rank, peers: vec![stream] });
                    }
                    Err(_) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(5)),
                    Err(e) => return Err(format!("mock votes: {e}")),
                }
            }
        }
    }

    fn count(&mut self, flag: bool) -> Result<usize, String> {
        let closed = |e: std::io::Error| format!("mock votes: peer closed ({e})");
        if self.peers.is_empty() {
            return Err("mock votes: group poisoned".into());
        }
        if self.rank == 0 {
            let mut sum = usize::from(flag);
            for peer in &mut self.peers {
                let mut byte = [0u8; 1];
                peer.read_exact(&mut byte).map_err(closed)?;
                sum += usize::from(byte[0]);
            }
            for peer in &mut self.peers {
                peer.write_all(&[sum as u8]).map_err(closed)?;
            }
            Ok(sum)
        } else {
            let peer = &mut self.peers[0];
            peer.write_all(&[u8::from(flag)]).map_err(closed)?;
            let mut byte = [0u8; 1];
            peer.read_exact(&mut byte).map_err(closed)?;
            Ok(usize::from(byte[0]))
        }
    }
}

pub struct MockEngine {
    /// The real prefix-cache bookkeeping (`prefix_cache`): hits follow the V4.1-Flash rules
    /// (cap `geometry::cache_hit_cap`, the last page boundary at or before `L - 144`, per salt); the mock's prefill is instant, so a
    /// request is captured at admission and enters the tree when it retires.
    cache: crate::prefix_cache::RankPrefixCache,
    rank: u16,
    group: GroupHandle,
    waiting: VecDeque<MockRequest>,
    running: Vec<MockRequest>,
    fail_at_step: Option<u64>,
    steps: u64,
    pending: Option<PendingStep>,
}

impl MockEngine {
    pub fn new(rank: u16, group: GroupHandle, fail_at_step: Option<u64>) -> Self {
        Self::with_host(rank, group, fail_at_step, 0)
    }

    /// With `host_bytes` above 0, a host tier of that many bytes behind the mock's device pool
    /// (copies in memory, the same bookkeeping as the engine's).
    pub fn with_host(rank: u16, group: GroupHandle, fail_at_step: Option<u64>, host_bytes: u64) -> Self {
        Self::with_tiers(rank, group, fail_at_step, host_bytes, None)
    }

    /// [`with_host`](Self::with_host) plus a disk tier (`dir`, cap, format tag) behind the host
    /// tier, its host pages read and written in memory.
    pub fn with_tiers(
        rank: u16,
        group: GroupHandle,
        fail_at_step: Option<u64>,
        host_bytes: u64,
        disk: Option<(std::path::PathBuf, u64, String)>,
    ) -> Self {
        let page_bytes = crate::prefix_cache::page_bytes();
        let host = crate::host_tier::host_split(host_bytes, page_bytes).map(|(pages, state_slots)| {
            let memory = std::sync::Arc::new(crate::host_tier::MemoryCopier::default());
            crate::host_tier::HostTier {
                pages,
                state_slots,
                page_bytes,
                copier: crate::host_tier::AnyCopier::new(std::sync::Arc::clone(&memory)),
                disk: disk.map(|(dir, bytes, format_tag)| crate::host_tier::DiskTier { dir, bytes, format_tag, host_io: memory }),
            }
        });
        let cache = match host {
            Some(host) => crate::prefix_cache::RankPrefixCache::with_host(MOCK_CACHE_PAGES, MOCK_STATE_SLOTS, host),
            None => crate::prefix_cache::RankPrefixCache::new(MOCK_CACHE_PAGES, MOCK_STATE_SLOTS),
        }
        .expect("mock prefix cache");
        Self { cache, rank, group, waiting: VecDeque::new(), running: Vec::new(), fail_at_step, steps: 0, pending: None }
    }

    /// The first phase of a step: the collective, retirement, unconstrained
    /// tokens, admission, and the drafts of constrained rows.
    fn plan(&mut self) -> Result<(), String> {
        self.steps += 1;
        if self.fail_at_step == Some(self.steps) {
            self.group.poison();
            return Err("injected device failure".into());
        }
        // The forward's collective: every rank joins, with or without rows.
        self.group.count(true)?;
        let mut output = StepOutput::default();
        let mut constrained = Vec::new();
        // A decode commit first retires finished slots (as DecodeScheduler).
        self.running.retain(|r| {
            let done = r.retire || r.produced >= r.max_new;
            if done {
                output.retired.push(r.rid);
            }
            !done
        });
        for rid in &output.retired {
            self.cache.finish(rid.0)?;
        }
        for request in &mut self.running {
            if request.grammar {
                let last = request.last.unwrap_or(EOS);
                constrained.push((request.rid, vec![last; NEXTN as usize]));
                continue;
            }
            // DSpark-like: 1..=3 tokens per step.
            let n = (1 + request.rid.0 % 3) as u32;
            let n = n.min(request.max_new - request.produced);
            let ids: Vec<u32> = (request.produced..request.produced + n).map(|p| biased_token(request.rid.0, p, &request.bias)).collect();
            if let Some(k) = request.logprobs {
                output.logprobs.push((request.rid, fake_logprobs(&ids, request.produced, k)));
            }
            request.produced += n;
            output.emitted.push((request.rid, ids));
        }
        // Prefill: admit into free slots; the prompt pass yields one token
        // (under a one-row mask for a constrained request).
        while self.running.len() < SLOTS {
            let Some(mut request) = self.waiting.pop_front() else { break };
            if request.grammar {
                constrained.push((request.rid, Vec::new()));
            } else {
                let ids = vec![biased_token(request.rid.0, 0, &request.bias)];
                if let Some(k) = request.logprobs {
                    output.logprobs.push((request.rid, fake_logprobs(&ids, 0, k)));
                }
                output.emitted.push((request.rid, ids));
                request.produced = 1;
            }
            self.running.push(request);
        }
        self.pending = Some(PendingStep { output, constrained });
        Ok(())
    }
}

impl RankEngine for MockEngine {
    fn rank(&self) -> u16 {
        self.rank
    }
    fn world(&self) -> usize {
        WORLD
    }
    fn group_count(&mut self, flag: bool) -> Result<usize, String> {
        self.group.count(flag)
    }
    fn submit(&mut self, request: &WorkerRequest) -> Result<u32, String> {
        if request.input_ids.is_empty() {
            return Err("empty prompt".into());
        }
        if request.sampling.logit_bias.iter().any(|&(t, _)| t >= MOCK_VOCAB) {
            return Err("a logit_bias token is outside the vocabulary".into());
        }
        // Images as the engine checks them: whole pixels, and spans of image ids (first
        // vocab + 2, then vocab + 1) with no image id outside them. The line tells the CPU
        // end-to-end test what reached the rank.
        if !request.images.is_empty() {
            let mut inside = vec![false; request.input_ids.len()];
            for image in &request.images {
                let rgb = crate::ipc::base64_decode(&image.rgb)?;
                if rgb.len() != image.width as usize * image.height as usize * 3 {
                    return Err("image pixels do not match their size".into());
                }
                let span = image.start as usize..(image.start + image.span) as usize;
                let ids = request.input_ids.get(span.clone()).ok_or("an image span is outside the prompt")?;
                if ids.first() != Some(&(MOCK_VOCAB + 2)) || ids[1..].iter().any(|&id| id != MOCK_VOCAB + 1) {
                    return Err("an image span holds other ids than the image's".into());
                }
                inside[span].fill(true);
                eprintln!(
                    "mock rank {}: request {} image at {}+{} {}x{} from {}x{} fnv1a64 {:016x}",
                    self.rank, request.rid.0, image.start, image.span, image.width, image.height,
                    image.source[0], image.source[1], fnv1a64(&rgb)
                );
            }
            if request.input_ids.iter().zip(&inside).any(|(&id, &inside)| !inside && id >= MOCK_VOCAB) {
                return Err("an image id outside the image spans".into());
            }
        }
        self.waiting.push_back(MockRequest {
            rid: request.rid,
            bias: request.sampling.logit_bias.clone(),
            max_new: request.max_new_tokens,
            produced: 0,
            retire: false,
            grammar: request.grammar,
            stop: request.stop_token_ids.clone(),
            logprobs: request.logprobs,
            last: None,
        });
        let rid = request.rid.0;
        let admission = self.cache.admit(rid, &request.input_ids, request.cache_salt.as_deref())?;
        // The mock's prefill is instant: its captures are reserved and committed at once, as the
        // engine commits right after queueing the copies. With `DS41F_CACHE_BRANCH_SNAPSHOT` a
        // text request is captured at its branch point first, then at its own point on top.
        let branch = admission
            .branch_point
            .filter(|&point| mock_branch_snapshot() && request.images.is_empty() && admission.snapshot_point.is_some_and(|end| point < end));
        let mut continued = None;
        if let Some(point) = branch {
            if self.cache.reserve_capture(rid, point)?.is_some() {
                self.cache.commit_capture(rid)?;
                continued = Some(point);
            }
        }
        if let Some(point) = admission.snapshot_point {
            let reserved = match continued {
                Some(from) => self.cache.reserve_continued(rid, &request.input_ids, from, point)?,
                None => self.cache.reserve_capture(rid, point)?,
            };
            if reserved.is_some() {
                self.cache.commit_capture(rid)?;
            }
        }
        Ok(admission.hit as u32)
    }
    fn finish_early(&mut self, rid: RequestId) -> bool {
        if let Some(index) = self.waiting.iter().position(|r| r.rid == rid) {
            self.waiting.remove(index);
            // Never prefilled: nothing enters the tree, the lock and the reserved pages go.
            let _ = self.cache.abandon_capture(rid.0);
            let _ = self.cache.finish(rid.0);
            return true;
        }
        if let Some(request) = self.running.iter_mut().find(|r| r.rid == rid) {
            request.retire = true;
        }
        false
    }
    fn has_unfinished(&self) -> bool {
        !self.waiting.is_empty() || !self.running.is_empty()
    }
    fn flush_cache(&mut self, device: bool, host: bool) -> Result<(), String> {
        self.cache.flush_tiers_answer(device, host)
    }
    fn cache_tick(&mut self) -> Result<usize, String> {
        self.cache.tick()?;
        Ok(self.cache.copies_in_flight())
    }
    fn cache_counters(&self) -> Option<crate::ipc::CacheTierCounters> {
        Some(self.cache.tier_counters())
    }
    fn step(&mut self) -> Result<StepOutput, String> {
        if self.pending.is_none() {
            self.plan()?;
        }
        let pending = self.pending.take().expect("planned");
        if !pending.constrained.is_empty() {
            return Err("constrained rows need the two-phase step".into());
        }
        Ok(pending.output)
    }
    fn step_begin(&mut self) -> Result<Option<DraftRequest>, String> {
        self.plan()?;
        let pending = self.pending.as_ref().expect("planned");
        Ok((!pending.constrained.is_empty()).then(|| DraftRequest { rows: pending.constrained.clone() }))
    }
    fn step_finish(&mut self, masks: &StepMasks<'_>) -> Result<StepOutput, String> {
        let pending = self.pending.take().ok_or("step_finish without step_begin")?;
        let mut output = pending.output;
        for (rid, draft) in pending.constrained {
            let row = *masks.get(rid).ok_or_else(|| format!("no mask row for request {rid}"))?;
            if !row.accepted {
                continue;
            }
            let request = self.running.iter_mut().find(|r| r.rid == rid).ok_or("constrained row without a slot")?;
            let legal = (row.legal_draft as usize).min(draft.len());
            let mut ids = draft[..legal].to_vec();
            let bonus_row = masks.row(row.row as usize + legal).ok_or("mask row outside the region")?;
            for (i, &t) in ids.iter().enumerate() {
                let mask = masks.row(row.row as usize + i).ok_or("mask row outside the region")?;
                if !bit(mask, t) {
                    return Err(format!("draft token {t} of request {rid} is not allowed by its mask"));
                }
            }
            let stop = request.stop.first().copied().unwrap_or(EOS);
            // A terminated grammar (or a row allowing nothing) ends the request.
            let bonus = if row.terminated { stop } else { smallest_allowed(bonus_row).unwrap_or(stop) };
            ids.push(bonus);
            ids.truncate((request.max_new - request.produced) as usize);
            if let Some(k) = request.logprobs {
                let first = row.row as usize;
                output.logprobs.push((rid, masked_logprobs(&ids, request.produced, k, |i| masks.row(first + i))));
            }
            request.produced += ids.len() as u32;
            request.last = ids.last().copied().or(request.last);
            output.emitted.push((rid, ids));
        }
        Ok(output)
    }
    fn load(&self) -> RankLoad {
        RankLoad { running: self.running.len() as u32, queued: self.waiting.len() as u32, ..RankLoad::default() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The mock reports the prefix cache's real hits: a repeated long prompt hits up to
    /// the last page boundary at or before `L - 144` within its salt, a short one never does.
    #[test]
    fn the_mock_reports_the_prefix_caches_hits() {
        let mut engine = MockEngine::new(0, GroupHandle::Local(Group::new()), None);
        let request = |rid: u64, len: usize, salt: Option<&str>| WorkerRequest {
            rid: RequestId(rid),
            input_ids: (0..len as u32).map(|i| 1000 + i).collect(),
            max_new_tokens: 2,
            min_new_tokens: 0,
            stop_token_ids: Vec::new(),
            sampling: inferground_backend::Sampling::GREEDY,
            logprobs: None,
            cache_salt: salt.map(str::to_owned),
            grammar: false,
            images: Vec::new(),
        };
        assert_eq!(engine.submit(&request(1, 1024, None)).unwrap(), 0);
        // What the step loop does when request 1 retires (a lone mock rank cannot step: every
        // step joins the eight-rank group).
        engine.cache.finish(1).unwrap();
        assert_eq!(engine.submit(&request(2, 1024, None)).unwrap(), 768);
        assert_eq!(engine.submit(&request(3, 1024, Some("other"))).unwrap(), 0, "another namespace");
        assert_eq!(engine.submit(&request(4, 200, None)).unwrap(), 0, "too short for a hit");
    }

    #[test]
    fn logit_bias_forces_and_bans_the_mock_tokens() {
        let natural = token(3, 2);
        assert_eq!(biased_token(3, 2, &[]), natural);
        assert_eq!(biased_token(3, 2, &[(99, 100.0), (98, 150.0), (natural, 5.0)]), 98);
        let moved = biased_token(3, 2, &[(natural, -100.0)]);
        assert_ne!(moved, natural);
        assert_eq!(biased_token(3, 2, &[(natural, -100.0), (moved, -101.0)]), biased_token(3, 2, &[(natural, -100.0), (moved, -100.0)]));
        assert_eq!(biased_token(3, 2, &[(natural, -1.0)]), natural, "a small bias leaves the mock's token");
    }

    #[test]
    fn socket_group_counts_across_ranks_and_fails_when_a_peer_leaves() {
        let name = format!("dsv41f-mock-test-{}-{}", std::process::id(), line!());
        let handles: Vec<_> = (0..WORLD as u16)
            .map(|rank| {
                let name = name.clone();
                std::thread::spawn(move || {
                    let mut group = SocketGroup::join(&name, rank, WORLD, Duration::from_secs(10)).unwrap();
                    // Round 1: ranks 0..3 vote yes; round 2: only rank 5.
                    let first = group.count(rank < 3).unwrap();
                    let second = group.count(rank == 5).unwrap();
                    if rank == 7 {
                        return (first, second, None);
                    }
                    // Rank 7 has left: the next round fails everywhere.
                    let third = group.count(true);
                    (first, second, Some(third.is_err()))
                })
            })
            .collect();
        for (rank, handle) in handles.into_iter().enumerate() {
            let (first, second, third) = handle.join().unwrap();
            assert_eq!((first, second), (3, 1), "rank {rank}");
            if rank != 7 {
                assert_eq!(third, Some(true), "rank {rank} must see the departure");
            }
        }
    }
}
