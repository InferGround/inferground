//! Incremental prompt tokenization: a prefix tree of prompt chunks and their
//! token ids, so that a conversation's next request tokenizes only what it
//! added.
//!
//! The HF tokenizer first splits its input at added tokens and then
//! normalizes, pre-tokenizes and encodes every split on its own; nothing
//! crosses a split. With `add_special_tokens = false` no post-processor adds
//! ids. So `encode(a + b) == encode(a) + encode(b)` whenever `a` ends with an
//! added token the tokenizer matches at the same place in `a + b` as in `a`.
//! [`Anchors`] picks the added tokens for which that holds whatever surrounds
//! them (no strip or single-word flags, not normalized, overlapping no other
//! added token) and refuses tokenizers with a pre-tokenizer that carries
//! state across splits. A rendered prompt is cut after anchors into chunks of
//! at least [`MIN_CHUNK`] bytes; each chunk is a node, found again by its
//! bytes (compared in full, not only by hash), and only the chunks after the
//! deepest match, plus the tail after the last cut, are encoded.
//!
//! Prompts rendered as control and plain pieces (the DeepSeek encoders) are
//! cut after control pieces; their ids are the control token's id and the
//! plain pieces' `encode_plain`, as the format layer computes them.
//!
//! A sample of the requests served with cached chunks is tokenized again in
//! full on a background thread. A difference turns the cache off for the
//! process, counts in `tokenize_cache_mismatch_total` and logs a warning with
//! where the ids first differ.

use std::collections::hash_map::DefaultHasher;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use aho_corasick::{AhoCorasick, MatchKind};
use inferground_hf_tokenizer::{HfError, HfResult, HfTokenizer, PromptEncoder};
use serde_json::Value;

/// Smallest chunk, in bytes: shorter runs between anchors join the next one.
pub const MIN_CHUNK: usize = 256;
/// One request in this many with cached chunks is checked in full.
pub const VERIFY_EVERY: u64 = 1024;
/// Bytes counted per node on top of its key and ids.
const NODE_OVERHEAD: u64 = 96;

/// The added tokens a prompt may be cut after, or why there are none.
pub struct Anchors {
    matcher: AhoCorasick,
}

impl Anchors {
    /// From a `tokenizer.json` text. `Err` says why the tokenizer cannot be
    /// cut (the cache then stays off for text prompts).
    pub fn from_tokenizer_json(text: &str) -> Result<Self, String> {
        let v: Value = serde_json::from_str(text).map_err(|e| format!("tokenizer.json: {e}"))?;
        for key in ["truncation", "padding"] {
            if !v.get(key).is_none_or(Value::is_null) {
                return Err(format!("the tokenizer sets {key}"));
            }
        }
        if let Some(why) = stateful_pre_tokenizer(v.get("pre_tokenizer").unwrap_or(&Value::Null)) {
            return Err(why);
        }
        let added: Vec<&Value> = v.get("added_tokens").and_then(Value::as_array).map(|a| a.iter().collect()).unwrap_or_default();
        let spellings: Vec<&str> = added.iter().filter_map(|t| t.get("content").and_then(Value::as_str)).collect();
        let flag = |t: &Value, k: &str| t.get(k).and_then(Value::as_bool).unwrap_or(false);
        let anchors: Vec<&str> = added
            .iter()
            .filter(|t| !["lstrip", "rstrip", "single_word", "normalized"].iter().any(|k| flag(t, k)))
            .filter_map(|t| t.get("content").and_then(Value::as_str))
            .filter(|c| !c.is_empty() && spellings.iter().all(|o| o == c || !overlaps(c, o)))
            .collect();
        if anchors.is_empty() {
            return Err("no added token can delimit a chunk".into());
        }
        let matcher = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build(&anchors)
            .map_err(|e| format!("anchor matcher: {e}"))?;
        Ok(Self { matcher })
    }

    /// Byte ranges of the chunks of `text` (each ends right after an anchor)
    /// and the start of the tail after them.
    fn cuts(&self, text: &str) -> (Vec<(usize, usize)>, usize) {
        let mut chunks = Vec::new();
        let mut start = 0;
        for m in self.matcher.find_iter(text) {
            if m.end() - start >= MIN_CHUNK {
                chunks.push((start, m.end()));
                start = m.end();
            }
        }
        (chunks, start)
    }
}

/// Whether one spelling contains the other, or a suffix of one is a prefix of
/// the other.
fn overlaps(a: &str, b: &str) -> bool {
    if a.contains(b) || b.contains(a) {
        return true;
    }
    let edge = |x: &str, y: &str| (1..x.len().min(y.len())).any(|k| x.is_char_boundary(x.len() - k) && y.is_char_boundary(k) && x[x.len() - k..] == y[..k]);
    edge(a, b) || edge(b, a)
}

/// A pre-tokenizer that treats the first split of the input differently
/// (Metaspace with `prepend_scheme = "first"`) makes a split's ids depend on
/// what precedes it.
fn stateful_pre_tokenizer(p: &Value) -> Option<String> {
    match p.get("type").and_then(Value::as_str) {
        Some("Sequence") => p.get("pretokenizers").and_then(Value::as_array)?.iter().find_map(stateful_pre_tokenizer),
        Some("Metaspace") if p.get("prepend_scheme").and_then(Value::as_str) == Some("first") => {
            Some("the pre-tokenizer prepends to the first split only".into())
        }
        _ => None,
    }
}

/// Counters `/metrics` shows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TokenizeCacheStats {
    /// Prompt tokens taken from the cache.
    pub hit_tokens: u64,
    /// Prompt tokens encoded (chunks not found, and tails).
    pub miss_tokens: u64,
    /// Full re-tokenizations that differed from the cached result.
    pub mismatches: u64,
    /// Bytes the tree holds.
    pub bytes: u64,
    /// Chunks removed to stay under the capacity.
    pub evicted_chunks: u64,
    /// Whether the cache serves requests now.
    pub active: bool,
}

struct Node {
    /// Never reused, unlike the node's index.
    serial: u64,
    /// Of `key`: eviction does not read the keys again.
    hash: u64,
    key: Box<[u8]>,
    ids: Box<[u32]>,
    parent: u32,
    children: u32,
    last_use: AtomicU64,
}

#[derive(Default)]
struct Tree {
    nodes: Vec<Option<Node>>,
    free: Vec<u32>,
    /// (parent, hash of key) -> children with that hash.
    edges: HashMap<(u32, u64), Vec<u32>>,
    /// The last serial given out (the root has 0).
    serial: u64,
}

const ROOT: u32 = 0;

impl Tree {
    fn new() -> Self {
        let root = Node { serial: 0, hash: 0, key: Box::new([]), ids: Box::new([]), parent: ROOT, children: 0, last_use: AtomicU64::new(u64::MAX) };
        Self { nodes: vec![Some(root)], ..Default::default() }
    }

    fn node(&self, i: u32) -> &Node {
        self.nodes[i as usize].as_ref().expect("live node")
    }

    fn child(&self, parent: u32, hash: u64, key: &[u8]) -> Option<u32> {
        self.edges.get(&(parent, hash))?.iter().copied().find(|&c| &*self.node(c).key == key)
    }

    /// Whether index `i` still holds the node that had this serial. Its
    /// ancestors are then in the tree too: only leaves are removed.
    fn holds(&self, i: u32, serial: u64) -> bool {
        self.nodes[i as usize].as_ref().is_some_and(|n| n.serial == serial)
    }

    /// Adds a child and returns it with the bytes it takes.
    fn insert(&mut self, parent: u32, hash: u64, key: &[u8], ids: &[u32], tick: u64) -> (u32, u64) {
        self.serial += 1;
        let node = Node { serial: self.serial, hash, key: key.into(), ids: ids.into(), parent, children: 0, last_use: AtomicU64::new(tick) };
        let i = match self.free.pop() {
            Some(i) => {
                self.nodes[i as usize] = Some(node);
                i
            }
            None => {
                self.nodes.push(Some(node));
                (self.nodes.len() - 1) as u32
            }
        };
        self.edges.entry((parent, hash)).or_default().push(i);
        if let Some(p) = self.nodes[parent as usize].as_mut() {
            p.children += 1;
        }
        (i, node_bytes(key.len(), ids.len()))
    }

    /// Removes the least recently used leaf, again and again, until `used` is
    /// at most `target`; a node whose last child goes becomes a leaf. Returns
    /// the bytes freed and the nodes removed, for the caller to drop once it
    /// has released the lock.
    fn evict(&mut self, mut used: u64, target: u64) -> (u64, Vec<Node>) {
        let start = used;
        let mut removed = Vec::new();
        let mut leaves: BinaryHeap<Reverse<(u64, u32)>> = self
            .nodes
            .iter()
            .enumerate()
            .skip(1)
            .filter_map(|(i, n)| n.as_ref().filter(|n| n.children == 0).map(|n| Reverse((n.last_use.load(Ordering::Relaxed), i as u32))))
            .collect();
        while used > target {
            let Some(Reverse((_, i))) = leaves.pop() else { break };
            let n = self.nodes[i as usize].take().expect("leaf");
            let edge = (n.parent, n.hash);
            if let Some(v) = self.edges.get_mut(&edge) {
                v.retain(|&c| c != i);
                if v.is_empty() {
                    self.edges.remove(&edge);
                }
            }
            if let Some(p) = self.nodes[n.parent as usize].as_mut() {
                p.children -= 1;
                if p.children == 0 && n.parent != ROOT {
                    leaves.push(Reverse((p.last_use.load(Ordering::Relaxed), n.parent)));
                }
            }
            self.free.push(i);
            used -= node_bytes(n.key.len(), n.ids.len());
            removed.push(n);
        }
        (start - used, removed)
    }
}

fn node_bytes(key: usize, ids: usize) -> u64 {
    key as u64 + 4 * ids as u64 + NODE_OVERHEAD
}

fn hash_key(key: &[u8]) -> u64 {
    let mut h = DefaultHasher::new();
    key.hash(&mut h);
    h.finish()
}

/// A prompt cut into chunks: their keys, how to encode a chunk, and the tail.
enum Cut<'a> {
    Text { text: &'a str, chunks: Vec<(usize, usize)>, tail: usize },
    Pieces { pieces: &'a [(&'a str, bool)], chunks: Vec<(usize, usize)>, tail: usize },
}

impl Cut<'_> {
    fn len(&self) -> usize {
        match self {
            Cut::Text { chunks, .. } | Cut::Pieces { chunks, .. } => chunks.len(),
        }
    }

    fn key(&self, i: usize) -> std::borrow::Cow<'_, [u8]> {
        match self {
            Cut::Text { text, chunks, .. } => text.as_bytes()[chunks[i].0..chunks[i].1].into(),
            Cut::Pieces { pieces, chunks, .. } => piece_key(&pieces[chunks[i].0..chunks[i].1]).into(),
        }
    }

    fn encode(&self, tok: &HfTokenizer, i: usize) -> HfResult<Vec<u32>> {
        match self {
            Cut::Text { text, chunks, .. } => tok.encode(&text[chunks[i].0..chunks[i].1], false),
            Cut::Pieces { pieces, chunks, .. } => encode_pieces_plain(tok, &pieces[chunks[i].0..chunks[i].1]),
        }
    }

    fn encode_tail(&self, tok: &HfTokenizer) -> HfResult<Vec<u32>> {
        match self {
            Cut::Text { text, tail, .. } => tok.encode(&text[*tail..], false),
            Cut::Pieces { pieces, tail, .. } => encode_pieces_plain(tok, &pieces[*tail..]),
        }
    }

    /// Byte offset of chunk `i` in the prompt text (pieces joined).
    fn byte_offset(&self, i: usize) -> usize {
        match self {
            Cut::Text { chunks, tail, .. } => chunks.get(i).map_or(*tail, |c| c.0),
            Cut::Pieces { pieces, chunks, tail } => {
                let end = chunks.get(i).map_or(*tail, |c| c.0);
                pieces[..end].iter().map(|(p, _)| p.len()).sum()
            }
        }
    }
}

/// A chunk of pieces as bytes: per piece a control flag, its length, its text.
fn piece_key(pieces: &[(&str, bool)]) -> Vec<u8> {
    let mut k = Vec::with_capacity(pieces.iter().map(|(p, _)| p.len() + 5).sum());
    for (p, control) in pieces {
        k.push(u8::from(*control));
        k.extend_from_slice(&(p.len() as u32).to_le_bytes());
        k.extend_from_slice(p.as_bytes());
    }
    k
}

/// Control pieces by id, plain pieces with `encode_plain` (the format layer's
/// tokenization of controlled prompts).
pub fn encode_pieces_plain(tok: &HfTokenizer, pieces: &[(&str, bool)]) -> HfResult<Vec<u32>> {
    let mut ids = Vec::new();
    for (piece, control) in pieces {
        if *control {
            ids.push(tok.token_to_id(piece).ok_or_else(|| HfError(format!("the tokenizer does not define the control token {piece:?}")))?);
        } else {
            ids.extend(tok.encode_plain(piece)?);
        }
    }
    Ok(ids)
}

/// Pieces cut after control pieces into chunks of at least [`MIN_CHUNK`] bytes.
fn piece_cuts(pieces: &[(&str, bool)]) -> (Vec<(usize, usize)>, usize) {
    let mut chunks = Vec::new();
    let (mut start, mut bytes) = (0, 0);
    for (i, (p, control)) in pieces.iter().enumerate() {
        bytes += p.len();
        if *control && bytes >= MIN_CHUNK {
            chunks.push((start, i + 1));
            start = i + 1;
            bytes = 0;
        }
    }
    (chunks, start)
}

/// Where a request's time under the tree's lock goes, for the tests.
#[derive(Clone, Copy)]
enum Lap {
    ReadWait,
    ReadHeld,
    Encode,
    WriteWait,
    WriteHeld,
    Verify,
}

/// Measures the laps of a request in tests; does nothing otherwise.
struct Stopwatch {
    #[cfg(test)]
    last: std::time::Instant,
    #[cfg(test)]
    laps: [u32; 6],
}

impl Stopwatch {
    fn start() -> Self {
        Self {
            #[cfg(test)]
            last: std::time::Instant::now(),
            #[cfg(test)]
            laps: [0; 6],
        }
    }

    #[cfg_attr(not(test), allow(unused_variables, clippy::unused_self))]
    fn lap(&mut self, lap: Lap) {
        #[cfg(test)]
        {
            let now = std::time::Instant::now();
            self.laps[lap as usize] = (now - self.last).as_micros() as u32;
            self.last = now;
        }
    }
}

/// The cache of one served model.
pub struct TokenizeCache {
    model: String,
    tok: Arc<HfTokenizer>,
    anchors: Result<Anchors, String>,
    tree: RwLock<Tree>,
    capacity: AtomicU64,
    used: AtomicU64,
    tick: AtomicU64,
    verify_every: u64,
    checked: AtomicU64,
    hit_tokens: AtomicU64,
    miss_tokens: AtomicU64,
    evicted_chunks: AtomicU64,
    mismatches: Arc<AtomicU64>,
    disabled_flag: Arc<AtomicBool>,
    /// The laps of the requests, in microseconds, when a test asks for them.
    #[cfg(test)]
    laps: Option<std::sync::Mutex<Vec<[u32; 6]>>>,
}

impl TokenizeCache {
    /// Off (capacity 0) until [`set_capacity`](Self::set_capacity).
    pub fn new(model: &str, tok: Arc<HfTokenizer>, tokenizer_json: &str) -> Self {
        let disabled_flag = Arc::new(AtomicBool::new(false));
        Self {
            model: model.to_owned(),
            tok,
            anchors: Anchors::from_tokenizer_json(tokenizer_json),
            tree: RwLock::new(Tree::new()),
            capacity: AtomicU64::new(0),
            used: AtomicU64::new(0),
            tick: AtomicU64::new(1),
            verify_every: VERIFY_EVERY,
            checked: AtomicU64::new(0),
            hit_tokens: AtomicU64::new(0),
            miss_tokens: AtomicU64::new(0),
            evicted_chunks: AtomicU64::new(0),
            mismatches: Arc::new(AtomicU64::new(0)),
            disabled_flag,
            #[cfg(test)]
            laps: None,
        }
    }

    /// Bytes the tree may hold; 0 turns the cache off.
    pub fn set_capacity(&self, bytes: u64) {
        self.capacity.store(bytes, Ordering::Relaxed);
    }

    /// Why text prompts are not cached, if they are not.
    pub fn text_unsupported(&self) -> Option<&str> {
        self.anchors.as_ref().err().map(String::as_str)
    }

    fn active(&self) -> bool {
        self.capacity.load(Ordering::Relaxed) > 0 && !self.disabled_flag.load(Ordering::Relaxed)
    }

    /// The counters for `/metrics`.
    pub fn stats(&self) -> TokenizeCacheStats {
        TokenizeCacheStats {
            hit_tokens: self.hit_tokens.load(Ordering::Relaxed),
            miss_tokens: self.miss_tokens.load(Ordering::Relaxed),
            mismatches: self.mismatches.load(Ordering::Relaxed),
            evicted_chunks: self.evicted_chunks.load(Ordering::Relaxed),
            bytes: self.used.load(Ordering::Relaxed),
            active: self.active(),
        }
    }

    /// The same ids as `tok.encode(text, false)`.
    pub fn encode_text(&self, tok: &HfTokenizer, text: &str) -> HfResult<Vec<u32>> {
        let anchors = match &self.anchors {
            Ok(a) if self.active() => a,
            _ => return tok.encode(text, false),
        };
        let (chunks, tail) = anchors.cuts(text);
        self.run(tok, Cut::Text { text, chunks, tail })
    }

    /// The same ids as [`encode_pieces_plain`].
    pub fn encode_pieces(&self, tok: &HfTokenizer, pieces: &[(&str, bool)]) -> HfResult<Vec<u32>> {
        if !self.active() {
            return encode_pieces_plain(tok, pieces);
        }
        let (chunks, tail) = piece_cuts(pieces);
        self.run(tok, Cut::Pieces { pieces, chunks, tail })
    }

    fn run(&self, tok: &HfTokenizer, cut: Cut<'_>) -> HfResult<Vec<u32>> {
        let tick = self.tick.fetch_add(1, Ordering::Relaxed);
        let n = cut.len();
        let keys: Vec<_> = (0..n).map(|i| cut.key(i)).collect();
        let hashes: Vec<u64> = keys.iter().map(|k| hash_key(k)).collect();
        // Longest cached path, under the read lock.
        let mut ids = Vec::new();
        let mut bounds = Vec::with_capacity(n + 1);
        let (mut node, mut serial) = (ROOT, 0);
        let mut hit = 0;
        let mut watch = Stopwatch::start();
        {
            let tree = self.tree.read().unwrap_or_else(|e| e.into_inner());
            watch.lap(Lap::ReadWait);
            while hit < n {
                let Some(c) = tree.child(node, hashes[hit], &keys[hit]) else { break };
                let c_node = tree.node(c);
                c_node.last_use.store(tick, Ordering::Relaxed);
                bounds.push(ids.len());
                ids.extend_from_slice(&c_node.ids);
                (node, serial) = (c, c_node.serial);
                hit += 1;
            }
        }
        watch.lap(Lap::ReadHeld);
        let hit_tokens = ids.len();
        // The rest, without a lock.
        for i in hit..n {
            bounds.push(ids.len());
            ids.extend(cut.encode(tok, i)?);
        }
        bounds.push(ids.len());
        ids.extend(cut.encode_tail(tok)?);
        self.hit_tokens.fetch_add(hit_tokens as u64, Ordering::Relaxed);
        self.miss_tokens.fetch_add((ids.len() - hit_tokens) as u64, Ordering::Relaxed);
        watch.lap(Lap::Encode);
        if hit < n {
            let mut tree = self.tree.write().unwrap_or_else(|e| e.into_inner());
            watch.lap(Lap::WriteWait);
            let evicted = self.add(&mut tree, (node, serial, hit), &keys, &hashes, &ids, &bounds, tick);
            drop(tree);
            watch.lap(Lap::WriteHeld);
            drop(evicted);
        }
        if hit > 0 && self.checked.fetch_add(1, Ordering::Relaxed).is_multiple_of(self.verify_every) {
            self.verify_later(&cut, &ids, &bounds);
            watch.lap(Lap::Verify);
        }
        #[cfg(test)]
        if let Some(all) = &self.laps {
            all.lock().unwrap().push(watch.laps);
        }
        Ok(ids)
    }

    /// Inserts the chunks after the matched path (its last node, that node's
    /// serial, its length) and evicts if the tree is over its capacity; returns the evicted nodes, to
    /// be dropped without the lock.
    #[allow(clippy::too_many_arguments)]
    fn add<K: AsRef<[u8]>>(&self, tree: &mut Tree, matched: (u32, u64, usize), keys: &[K], hashes: &[u64], ids: &[u32], bounds: &[usize], tick: u64) -> Vec<Node> {
        let (mut node, serial, hit) = matched;
        // Another request may have evicted the matched path since the read
        // lock, and its indices may hold other chunks: then the whole path
        // is walked again.
        let from = if tree.holds(node, serial) { hit } else { 0 };
        if from == 0 {
            node = ROOT;
        }
        let mut added = 0;
        for i in from..keys.len() {
            node = match tree.child(node, hashes[i], keys[i].as_ref()) {
                Some(c) => {
                    tree.node(c).last_use.store(tick, Ordering::Relaxed);
                    c
                }
                None => {
                    let (c, bytes) = tree.insert(node, hashes[i], keys[i].as_ref(), &ids[bounds[i]..bounds[i + 1]], tick);
                    added += bytes;
                    c
                }
            };
        }
        let used = self.used.fetch_add(added, Ordering::Relaxed) + added;
        let cap = self.capacity.load(Ordering::Relaxed);
        if used <= cap {
            return Vec::new();
        }
        let (freed, removed) = tree.evict(used, cap - cap / 10);
        self.used.fetch_sub(freed, Ordering::Relaxed);
        self.evicted_chunks.fetch_add(removed.len() as u64, Ordering::Relaxed);
        removed
    }

    /// Tokenizes the prompt again in full on another thread; a difference
    /// turns the cache off.
    fn verify_later(&self, cut: &Cut<'_>, ids: &[u32], bounds: &[usize]) {
        let reference: Reference = match cut {
            Cut::Text { text, .. } => {
                let text = text.to_string();
                Box::new(move |t| t.encode(&text, false))
            }
            Cut::Pieces { pieces, .. } => {
                let pieces: Vec<(String, bool)> = pieces.iter().map(|(p, c)| (p.to_string(), *c)).collect();
                Box::new(move |t| {
                    let refs: Vec<(&str, bool)> = pieces.iter().map(|(p, c)| (p.as_str(), *c)).collect();
                    encode_pieces_plain(t, &refs)
                })
            }
        };
        let offsets: Vec<(usize, usize)> = bounds.iter().enumerate().map(|(i, &b)| (b, cut.byte_offset(i))).collect();
        let (tok, ids) = (self.tok.clone(), ids.to_vec());
        let (model, mismatches, flag) = (self.model.clone(), self.mismatches.clone(), self.disabled_flag.clone());
        std::thread::spawn(move || {
            let Ok(want) = reference(&tok) else { return };
            if let Some(at) = first_difference(&want, &ids) {
                flag.store(true, Ordering::Relaxed);
                mismatches.fetch_add(1, Ordering::Relaxed);
                // The chunk holding the first differing token.
                let chunk = offsets.iter().rposition(|(t, _)| *t <= at).unwrap_or(0);
                eprintln!(
                    "inferground: warning: tokenize cache mismatch for model {model}: chunk {chunk} (byte {}), token {at}; \
                     the cache is off from now on",
                    offsets[chunk].1
                );
            }
        });
    }
}

impl PromptEncoder for TokenizeCache {
    fn encode_text(&self, tokenizer: &HfTokenizer, text: &str) -> HfResult<Vec<u32>> {
        TokenizeCache::encode_text(self, tokenizer, text)
    }

    fn encode_pieces(&self, tokenizer: &HfTokenizer, pieces: &[(&str, bool)]) -> HfResult<Vec<u32>> {
        TokenizeCache::encode_pieces(self, tokenizer, pieces)
    }
}

/// Tokenizes a prompt in full, off the request's thread.
type Reference = Box<dyn FnOnce(&HfTokenizer) -> HfResult<Vec<u32>> + Send>;

fn first_difference(a: &[u32], b: &[u32]) -> Option<usize> {
    match a.iter().zip(b).position(|(x, y)| x != y) {
        Some(i) => Some(i),
        None if a.len() != b.len() => Some(a.len().min(b.len())),
        None => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// GPT-2's byte-to-character table of byte-level BPE.
    fn byte_chars() -> Vec<char> {
        let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
        let mut cs = bs.clone();
        let mut n = 0;
        for b in 0..256u32 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let mut out = vec![' '; 256];
        for (b, c) in bs.iter().zip(cs) {
            out[*b as usize] = char::from_u32(c).unwrap();
        }
        out
    }

    /// A byte-level BPE tokenizer with the pre-tokenizer of the Qwen/GLM
    /// family, NFC normalization, a few merges, and added tokens: two
    /// special, one plain, one with `rstrip` (not an anchor).
    fn tokenizer_json(extra: impl FnOnce(&mut Value)) -> String {
        let chars = byte_chars();
        let mut vocab = serde_json::Map::new();
        for (i, c) in chars.iter().enumerate() {
            vocab.insert(c.to_string(), json!(i));
        }
        let sp = chars[b' ' as usize];
        let nl = chars[b'\n' as usize];
        let merges = [("t", "h"), ("th", "e"), (&*sp.to_string(), "the"), ("a", "b"), ("ab", "c"), (&*nl.to_string(), &*nl.to_string())];
        let mut merge_list = Vec::new();
        for (i, (a, b)) in merges.into_iter().enumerate() {
            vocab.insert(format!("{a}{b}"), json!(256 + i));
            merge_list.push(format!("{a} {b}"));
        }
        let added = |id: u32, content: &str, special: bool, rstrip: bool| {
            json!({"id": id, "content": content, "single_word": false, "lstrip": false, "rstrip": rstrip, "normalized": false, "special": special})
        };
        let mut v = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                added(1000, "<|im_start|>", true, false),
                added(1001, "<|im_end|>", true, false),
                added(1002, "<think>", false, false),
                added(1003, "<|rs|>", true, true),
            ],
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
            ]},
            "post_processor": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
            "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null, "end_of_word_suffix": null,
                      "fuse_unk": false, "byte_fallback": false, "ignore_merges": false, "vocab": vocab, "merges": merge_list}
        });
        extra(&mut v);
        v.to_string()
    }

    fn cache(json: &str, capacity: u64) -> (Arc<HfTokenizer>, TokenizeCache) {
        let tok = Arc::new(HfTokenizer::from_json(json, None).expect("tokenizer"));
        let c = TokenizeCache::new("test-model", tok.clone(), json);
        c.set_capacity(capacity);
        (tok, c)
    }

    /// Fragments that stress the cut points: whitespace runs next to anchors,
    /// broken anchor spellings, the non-anchor added token, combining marks
    /// (NFC), digits, multi-byte characters.
    const FRAGMENTS: &[&str] = &[
        "<|im_start|>", "<|im_end|>", "<think>", "<|rs|>", "<|im_", "_end|>", "<|im", "|>", " ", "  ", "\n", "\n\n", " \n ", "\t",
        "the", " the", "abc", "abcabc", "e\u{301}", "\u{301}", "caf\u{e9}", "123456", "7", "\u{6570}\u{5b57}\u{5217}\u{8868}", "\u{1f600}", "'s", "x", "user\n",
    ];

    fn grow(seed: &mut u64, text: &mut String, pieces: usize) {
        for _ in 0..pieces {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            text.push_str(FRAGMENTS[(*seed >> 33) as usize % FRAGMENTS.len()]);
        }
    }

    #[test]
    fn anchors_exclude_flagged_and_overlapping_tokens() {
        let a = Anchors::from_tokenizer_json(&tokenizer_json(|_| ())).unwrap();
        let text = format!("{}<|rs|>{}<think>", "a".repeat(300), "b".repeat(300));
        // `<|rs|>` strips what follows it: never a cut.
        assert_eq!(a.cuts(&text).0, vec![(0, text.len())]);
        assert!(overlaps("<|a|>", "|>x") && overlaps("ab", "xa") && overlaps("abc", "b") && !overlaps("<a>", "<b>"));
        let refused = |f: fn(&mut Value)| Anchors::from_tokenizer_json(&tokenizer_json(f)).err().unwrap();
        assert!(refused(|v| v["truncation"] = json!({"max_length": 8})).contains("truncation"));
        assert!(refused(|v| v["pre_tokenizer"] = json!({"type": "Metaspace", "prepend_scheme": "first"})).contains("first split"));
        assert!(refused(|v| v["added_tokens"] = json!([])).contains("no added token"));
        // Overlapping spellings are both dropped.
        let only_overlapping = |v: &mut Value| {
            v["added_tokens"] = json!([
                {"id": 1000, "content": "<|a|>", "special": true, "lstrip": false, "rstrip": false, "single_word": false, "normalized": false},
                {"id": 1001, "content": "|>b", "special": true, "lstrip": false, "rstrip": false, "single_word": false, "normalized": false},
            ])
        };
        assert!(refused(only_overlapping).contains("no added token"));
    }

    #[test]
    fn growing_conversations_tokenize_as_in_full() {
        let json = tokenizer_json(|_| ());
        let (tok, c) = cache(&json, 64 << 20);
        for conv in 0..20u64 {
            let mut seed = conv;
            let mut text = String::new();
            for turn in 0..12 {
                grow(&mut seed, &mut text, 40 + turn * 7);
                // The next turn's request repeats this one and adds to it; a
                // generation prompt ends each request.
                let request = format!("{text}<|im_start|>assistant\n");
                assert_eq!(c.encode_text(&tok, &request).unwrap(), tok.encode(&request, false).unwrap(), "conversation {conv} turn {turn}");
            }
        }
        let s = c.stats();
        assert!(s.hit_tokens > s.miss_tokens, "{s:?}");
        assert_eq!(s.mismatches, 0);
    }

    #[test]
    fn controlled_pieces_tokenize_as_the_format_layer_does() {
        let json = tokenizer_json(|_| ());
        let (tok, c) = cache(&json, 64 << 20);
        let mut seed = 3;
        let mut texts = Vec::new();
        for _ in 0..60 {
            let mut t = String::new();
            grow(&mut seed, &mut t, 30);
            texts.push(t);
        }
        let mut pieces: Vec<(&str, bool)> = Vec::new();
        for (i, t) in texts.iter().enumerate() {
            pieces.push((if i % 2 == 0 { "<|im_start|>" } else { "<|im_end|>" }, true));
            pieces.push((t, false));
            assert_eq!(c.encode_pieces(&tok, &pieces).unwrap(), encode_pieces_plain(&tok, &pieces).unwrap());
        }
        assert!(c.stats().hit_tokens > 0);
    }

    #[test]
    fn the_tree_stays_under_its_capacity() {
        let json = tokenizer_json(|_| ());
        let (tok, c) = cache(&json, 16 << 10);
        for conv in 0..30u64 {
            let mut seed = 100 + conv;
            let mut text = String::new();
            grow(&mut seed, &mut text, 400);
            assert_eq!(c.encode_text(&tok, &text).unwrap(), tok.encode(&text, false).unwrap());
            assert!(c.stats().bytes <= 16 << 10, "{:?}", c.stats());
        }
        assert!(c.stats().evicted_chunks > 0);
        check_tree(&c);
    }

    /// Every node hangs from a live parent, is found from it, and is counted
    /// once in the parent's children and in the bytes.
    fn check_tree(c: &TokenizeCache) {
        let tree = c.tree.read().unwrap();
        let mut children = vec![0; tree.nodes.len()];
        let mut bytes = 0;
        let mut live = 0;
        for (i, n) in tree.nodes.iter().enumerate().skip(1) {
            let Some(n) = n else { continue };
            assert!(tree.nodes[n.parent as usize].is_some(), "node {i} outlived its parent");
            assert_eq!(tree.child(n.parent, hash_key(&n.key), &n.key), Some(i as u32));
            children[n.parent as usize] += 1;
            bytes += node_bytes(n.key.len(), n.ids.len());
            live += 1;
        }
        for (i, n) in tree.nodes.iter().enumerate() {
            assert!(n.as_ref().is_none_or(|n| n.children == children[i]), "children of node {i}");
        }
        assert_eq!(tree.edges.values().map(Vec::len).sum::<usize>(), live);
        assert_eq!(tree.free.len() + live + 1, tree.nodes.len());
        assert_eq!(bytes, c.stats().bytes);
    }

    /// A conversation in use keeps its chunks while an idle, deep one goes.
    #[test]
    fn eviction_takes_the_least_recently_used_conversation_first() {
        let json = tokenizer_json(|_| ());
        let (tok, c) = cache(&json, 1 << 30);
        let text = |mut seed: u64| {
            let mut t = String::new();
            grow(&mut seed, &mut t, 2000);
            t
        };
        let (idle, busy) = (text(1), text(2));
        c.encode_text(&tok, &idle).unwrap();
        let one = c.stats().bytes;
        c.encode_text(&tok, &busy).unwrap();
        // Room for the busy conversation and half of another.
        c.set_capacity(c.stats().bytes);
        let mut other = String::new();
        grow(&mut 3, &mut other, 600);
        c.encode_text(&tok, &other).unwrap();
        let s = c.stats();
        assert!(s.evicted_chunks > 1 && s.bytes > one, "{s:?}");
        let chunks = c.anchors.as_ref().unwrap().cuts(&busy).1;
        let before = s.hit_tokens;
        c.encode_text(&tok, &busy).unwrap();
        assert_eq!(c.stats().hit_tokens - before, tok.encode(&busy[..chunks], false).unwrap().len() as u64);
        check_tree(&c);
    }

    /// Threads that share conversations hit, insert and evict at once.
    #[test]
    fn concurrent_hits_and_evictions_tokenize_as_in_full() {
        let json = tokenizer_json(|_| ());
        let (tok, c) = cache(&json, 2 << 10);
        std::thread::scope(|scope| {
            for thread in 0..8u64 {
                let (tok, c) = (&tok, &c);
                scope.spawn(move || {
                    for round in 0..200 {
                        // Neighbouring threads work on the same conversation.
                        let conv = (round + thread / 2) % 12;
                        let mut seed = conv;
                        let mut text = String::new();
                        for turn in 0..6 {
                            grow(&mut seed, &mut text, 60);
                            assert_eq!(c.encode_text(tok, &text).unwrap(), tok.encode(&text, false).unwrap(), "conversation {conv} turn {turn}");
                        }
                    }
                });
            }
        });
        let s = c.stats();
        assert!(s.hit_tokens > 0 && s.evicted_chunks > 0 && s.bytes <= 2 << 10, "{s:?}");
        check_tree(&c);
    }

    /// The path a request matched is gone, and its indices hold other chunks,
    /// by the time the request inserts what it added.
    #[test]
    fn a_path_evicted_under_a_request_is_inserted_again() {
        let json = tokenizer_json(|_| ());
        let (_, c) = cache(&json, 1 << 30);
        let mut tree = c.tree.write().unwrap();
        let (keys, ids, bounds) = ([b"a", b"b", b"c"], [1, 2, 3], [0, 1, 2, 3]);
        let hashes = keys.map(|k| hash_key(k));
        c.add(&mut tree, (ROOT, 0, 0), &keys[..2], &hashes[..2], &ids, &bounds, 1);
        let b = tree.child(tree.child(ROOT, hashes[0], b"a").unwrap(), hashes[1], b"b").unwrap();
        let matched = (b, tree.node(b).serial, 2);
        let (freed, removed) = tree.evict(c.stats().bytes, 0);
        assert_eq!(removed.len(), 2);
        c.used.fetch_sub(freed, Ordering::Relaxed);
        c.add(&mut tree, (ROOT, 0, 0), &[b"x", b"y"], &[hash_key(b"x"), hash_key(b"y")], &[7, 8], &bounds, 2);
        c.add(&mut tree, matched, &keys, &hashes, &ids, &bounds, 3);
        let mut node = ROOT;
        for i in 0..3 {
            node = tree.child(node, hashes[i], keys[i]).expect("the whole path");
            assert_eq!(&*tree.node(node).ids, &[ids[i]]);
        }
        drop(tree);
        check_tree(&c);
    }

    #[test]
    fn capacity_zero_keeps_nothing() {
        let json = tokenizer_json(|_| ());
        let (tok, c) = cache(&json, 0);
        let mut seed = 9;
        let mut text = String::new();
        grow(&mut seed, &mut text, 300);
        assert_eq!(c.encode_text(&tok, &text).unwrap(), tok.encode(&text, false).unwrap());
        assert_eq!(c.stats(), TokenizeCacheStats::default());
    }

    #[test]
    fn a_mismatch_turns_the_cache_off_and_counts() {
        let json = tokenizer_json(|_| ());
        let (tok, mut c) = cache(&json, 64 << 20);
        c.verify_every = 1;
        let mut seed = 5;
        let mut text = String::new();
        grow(&mut seed, &mut text, 300);
        c.encode_text(&tok, &text).unwrap();
        // Corrupt a cached chunk.
        {
            let mut tree = c.tree.write().unwrap();
            let n = tree.nodes.iter_mut().skip(1).flatten().next().expect("a chunk");
            n.ids = vec![7; n.ids.len()].into();
        }
        let wrong = c.encode_text(&tok, &text).unwrap();
        assert_ne!(wrong, tok.encode(&text, false).unwrap());
        let t0 = std::time::Instant::now();
        while c.stats().mismatches == 0 {
            assert!(t0.elapsed() < std::time::Duration::from_secs(10), "no mismatch reported");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(!c.stats().active);
        assert_eq!(c.encode_text(&tok, &text).unwrap(), tok.encode(&text, false).unwrap());
    }
}

/// Against the real tokenizers of the checkpoints in `IG_PARITY_<FAMILY>_DIR`:
/// the chat fixtures' requests render to the same ids with the cache as
/// without, on a cold and a warm cache, and a conversation grown from the
/// fixtures' prompts tokenizes as in full at every step.
#[cfg(test)]
mod checkpoint_tests {
    use super::*;
    use inferground_hf_tokenizer::{ChatFormat, ChatFormatter};
    use std::path::Path;

    #[test]
    fn checkpoint_prompts_tokenize_as_in_full() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../inferground-hf-tokenizer/tests/parity/fixtures");
        for (var, file, reasoning) in [
            ("IG_PARITY_DEEPSEEK_V41_DIR", "chat_deepseek_v41.json", "deepseek-v41"),
            ("IG_PARITY_DEEPSEEK_V4_DIR", "chat_deepseek_v4.json", "deepseek-v4"),
            ("IG_PARITY_GLM_DIR", "chat_glm.json", "glm45"),
            ("IG_PARITY_HY4_DIR", "chat_hy4.json", "hunyuan"),
            ("IG_PARITY_MIMO_DIR", "chat_mimo.json", "mimo"),
        ] {
            let Some(dir) = std::env::var_os(var) else {
                eprintln!("SKIP {file}: {var} is unset");
                continue;
            };
            let dir = Path::new(&dir);
            let json = std::fs::read_to_string(dir.join("tokenizer.json")).unwrap();
            let tok = Arc::new(HfTokenizer::from_dir(dir).unwrap());
            let mut cache = TokenizeCache::new(file, tok.clone(), &json);
            cache.verify_every = 1;
            cache.set_capacity(256 << 20);
            let cache = Arc::new(cache);
            let config: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
            let format = ChatFormat::from_model_config(&config);
            let plain = ChatFormatter::new(format, &tok, Some(reasoning)).unwrap();
            let mut cached = ChatFormatter::new(format, &tok, Some(reasoning)).unwrap();
            cached.set_prompt_encoder(Some(cache.clone()));
            let fx: Value = serde_json::from_str(&std::fs::read_to_string(fixtures.join(file)).unwrap()).unwrap();
            let cases = fx["cases"].as_array().unwrap();
            let none = std::collections::HashMap::new();
            for pass in 0..2 {
                for case in cases {
                    let (a, b) = (plain.render(&tok, &case["request"], &none), cached.render(&tok, &case["request"], &none));
                    match (a, b) {
                        (Ok(a), Ok(b)) => assert_eq!(a, b, "{file} pass {pass}: {}", case["name"]),
                        (Err(a), Err(b)) => assert_eq!(a.to_string(), b.to_string()),
                        (a, b) => panic!("{file} {}: {a:?} vs {b:?}", case["name"]),
                    }
                }
            }
            let mut text = String::new();
            if cache.text_unsupported().is_none() {
                for case in cases.iter().filter(|c| c["prompt"].is_string()) {
                    text.push_str(case["prompt"].as_str().unwrap());
                    assert_eq!(cache.encode_text(&tok, &text).unwrap(), tok.encode(&text, false).unwrap(), "{file}: grown to {}", case["name"]);
                }
            }
            // The verification threads of the last requests.
            std::thread::sleep(std::time::Duration::from_millis(500));
            let s = cache.stats();
            assert_eq!(s.mismatches, 0, "{file}: {s:?}");
            assert!(s.hit_tokens > 0, "{file}: nothing came from the cache ({s:?}; {:?})", cache.text_unsupported());
            eprintln!("{file}: {} cases, grown text {} bytes, {s:?}, text cut: {:?}", cases.len(), text.len(), cache.text_unsupported().unwrap_or("yes"));
        }
    }
}

/// Every request of an AgentX replay, rendered with the cache and without:
/// the token ids must be the same. The corpus of a model is the directory the
/// harness of testkit's perf.agent caches its data set in (`dataset.dat` and
/// `index.dat`: the sessions as message deltas, their text made with that
/// model's tokenizer), in `IG_AGENTX_<FAMILY>_DIR`; the tokenizer is the one in
/// `IG_PARITY_<FAMILY>_DIR`. Hours of CPU time for the whole corpora:
///
/// - `IG_AGENTX_THREADS` (32) request threads, `IG_AGENTX_SESSIONS` (256)
///   sessions in flight, advanced in turn;
/// - `IG_AGENTX_CAPACITY` (256 MiB): too small for the sessions in flight, so
///   that requests evict each other's chunks;
/// - `IG_AGENTX_MAX_REQUESTS`: stop after this many.
#[cfg(test)]
mod agentx_tests {
    use super::*;
    use inferground_hf_tokenizer::{ChatFormat, ChatFormatter};
    use std::io::{Read, Seek, SeekFrom};
    use std::path::Path;
    use std::time::Instant;

    fn number(var: &str, default: u64) -> u64 {
        std::env::var(var).map_or(default, |v| v.parse().unwrap_or_else(|_| panic!("{var}: {v:?} is not a number")))
    }

    /// A session being replayed: its turns, and the request grown so far.
    struct Session {
        id: String,
        turns: std::vec::IntoIter<Value>,
        turn: usize,
        messages: Vec<Value>,
        marker: String,
    }

    impl Session {
        fn load(dir: &Path, id: &str, offset: u64, size: u64) -> Self {
            let mut f = std::fs::File::open(dir.join("dataset.dat")).unwrap();
            f.seek(SeekFrom::Start(offset)).unwrap();
            let mut bytes = vec![0; size as usize];
            f.read_exact(&mut bytes).unwrap();
            let mut v: Value = serde_json::from_slice(&bytes).unwrap();
            let Value::Array(turns) = v["turns"].take() else { panic!("{id}: no turns") };
            // The harness marks each session tree, so that trees share no prefix.
            let marker = format!("[rid:{:016x}]\n\n", hash_key(root(id).as_bytes()));
            Self { id: id.into(), turns: turns.into_iter(), turn: 0, messages: Vec::new(), marker }
        }

        /// The next request, if the session has one.
        fn next(&mut self) -> Option<Value> {
            let mut turn = self.turns.next()?;
            self.turn += 1;
            if turn["reset_context"] == true {
                self.messages.clear();
            }
            let Value::Array(mut delta) = turn["raw_messages"].take() else { panic!("{}: a turn without messages", self.id) };
            if self.messages.is_empty() {
                if let Some(m) = delta.iter_mut().find(|m| m["role"] == "user") {
                    let marked = format!("{}{}", self.marker, m["content"].as_str().expect("text content"));
                    m["content"] = marked.into();
                }
            }
            self.messages.extend(delta);
            Some(serde_json::json!({"model": "m", "messages": std::mem::take(&mut self.messages)}))
        }

        fn put_back(&mut self, mut request: Value) {
            let Value::Array(messages) = request["messages"].take() else { unreachable!() };
            self.messages = messages;
        }
    }

    fn root(id: &str) -> &str {
        id.split("::").next().unwrap()
    }

    const FAMILIES: [(&str, &str); 5] =
        [("DEEPSEEK_V41", "deepseek-v41"), ("DEEPSEEK_V4", "deepseek-v4"), ("GLM", "glm45"), ("HY4", "hunyuan"), ("MIMO", "mimo")];

    /// The sessions of a data set, handed out once each.
    struct Corpus {
        dir: std::path::PathBuf,
        /// Id, offset, size; the sessions of one tree next to each other, as
        /// they share prefixes and run at once.
        queue: Vec<(String, u64, u64)>,
        next: AtomicU64,
    }

    impl Corpus {
        fn open(dir: &Path) -> Self {
            let index: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("index.dat")).unwrap()).unwrap();
            let mut order = HashMap::new();
            let mut queue = Vec::new();
            for id in index["conversation_ids"].as_array().unwrap() {
                let id = id.as_str().unwrap();
                let n = order.len();
                let tree = *order.entry(root(id)).or_insert(n);
                let at = &index["offsets"][id];
                queue.push((tree, (id.to_owned(), at["offset"].as_u64().unwrap(), at["size"].as_u64().unwrap())));
            }
            queue.sort_by_key(|(tree, _)| *tree);
            Self { dir: dir.into(), queue: queue.into_iter().map(|(_, s)| s).collect(), next: AtomicU64::new(0) }
        }

        fn session(&self) -> Option<Session> {
            let (id, offset, size) = self.queue.get(self.next.fetch_add(1, Ordering::Relaxed) as usize)?;
            Some(Session::load(&self.dir, id, *offset, *size))
        }

        /// Keeps `live` sessions going, one request of each in turn, until the
        /// sessions run out or `send` (id, turn, request) returns false.
        fn drive(&self, live: usize, mut send: impl FnMut(&str, usize, &Value) -> bool) {
            let mut sessions: Vec<Session> = (0..live).map_while(|_| self.session()).collect();
            while !sessions.is_empty() {
                let mut i = 0;
                while i < sessions.len() {
                    let Some(request) = sessions[i].next() else {
                        match self.session() {
                            Some(s) => sessions[i] = s,
                            None => {
                                sessions.swap_remove(i);
                            }
                        }
                        continue;
                    };
                    let more = send(&sessions[i].id, sessions[i].turn, &request);
                    sessions[i].put_back(request);
                    if !more {
                        return;
                    }
                    i += 1;
                }
            }
        }
    }

    #[test]
    #[ignore = "hours of CPU time; needs the AgentX data sets"]
    fn agentx_requests_tokenize_as_in_full() {
        let mut ran = 0;
        for (family, reasoning) in FAMILIES {
            let var = |kind: &str| std::env::var_os(format!("IG_{kind}_{family}_DIR"));
            let (Some(model), Some(corpus)) = (var("PARITY"), var("AGENTX")) else {
                eprintln!("SKIP {family}: IG_PARITY_{family}_DIR or IG_AGENTX_{family}_DIR is unset");
                continue;
            };
            replay(family, reasoning, Path::new(&model), Path::new(&corpus));
            ran += 1;
        }
        assert!(ran > 0, "no model to run");
    }

    /// Latencies of the render-and-tokenize step under the same replay, with the
    /// cache off, near its capacity and evicting, and where they go. No
    /// request is tokenized twice here except the cache's own samples.
    ///
    /// - `IG_AGENTX_CAPACITIES` (`0,268435456,1073741824`): one run each;
    /// - `IG_AGENTX_MAX_REQUESTS` (20000): requests measured per run, after the
    ///   tree first evicted (with the cache off: after 2000 requests).
    #[test]
    #[ignore = "CPU time on a quiet machine; needs the AgentX data sets"]
    fn agentx_latency() {
        let list = std::env::var("IG_AGENTX_CAPACITIES").unwrap_or("0,268435456,1073741824".into());
        for (family, reasoning) in FAMILIES {
            let var = |kind: &str| std::env::var_os(format!("IG_{kind}_{family}_DIR"));
            let (Some(model), Some(corpus)) = (var("PARITY"), var("AGENTX")) else { continue };
            for capacity in list.split(',') {
                latency(family, reasoning, Path::new(&model), Path::new(&corpus), capacity.trim().parse().unwrap());
            }
        }
    }

    fn latency(family: &str, reasoning: &str, model: &Path, corpus: &Path, capacity: u64) {
        let threads = number("IG_AGENTX_THREADS", 32);
        let per_thread = number("IG_AGENTX_SESSIONS", 256).div_ceil(threads) as usize;
        let want = number("IG_AGENTX_MAX_REQUESTS", 20_000) as usize;
        let json = std::fs::read_to_string(model.join("tokenizer.json")).unwrap();
        let tok = Arc::new(HfTokenizer::from_dir(model).unwrap());
        let mut cache = TokenizeCache::new(family, tok.clone(), &json);
        cache.set_capacity(capacity);
        cache.laps = Some(Default::default());
        let cache = Arc::new(cache);
        let config: Value = serde_json::from_str(&std::fs::read_to_string(model.join("config.json")).unwrap()).unwrap();
        let mut formatter = ChatFormatter::new(ChatFormat::from_model_config(&config), &tok, Some(reasoning)).unwrap();
        formatter.set_prompt_encoder(Some(cache.clone()));
        let corpus = Corpus::open(corpus);
        let (seen, stop, measuring) = (AtomicU64::new(0), AtomicBool::new(false), AtomicBool::new(false));
        let all = std::sync::Mutex::new(Vec::<(usize, u32)>::new());
        let (start, from) = (std::sync::OnceLock::new(), std::sync::Mutex::new(TokenizeCacheStats::default()));
        let none = HashMap::new();
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    corpus.drive(per_thread, |_, _, request| {
                        let t = Instant::now();
                        let r = formatter.render(&tok, request, &none).unwrap();
                        let us = t.elapsed().as_micros() as u32;
                        if measuring.load(Ordering::Relaxed) {
                            let mut all = all.lock().unwrap();
                            all.push((r.token_ids.len(), us));
                            if all.len() >= want {
                                stop.store(true, Ordering::Relaxed);
                            }
                        } else {
                            let n = seen.fetch_add(1, Ordering::Relaxed);
                            let s = cache.stats();
                            if (if capacity == 0 { n >= 2000 } else { s.evicted_chunks > 0 }) && start.set(Instant::now()).is_ok() {
                                *from.lock().unwrap() = s;
                                cache.laps.as_ref().unwrap().lock().unwrap().clear();
                                measuring.store(true, Ordering::Relaxed);
                            }
                        }
                        !stop.load(Ordering::Relaxed)
                    });
                });
            }
        });
        let wall = start.get().expect("the tree never evicted").elapsed().as_secs_f64();
        let (all, s, from) = (all.into_inner().unwrap(), cache.stats(), from.into_inner().unwrap());
        let (hit, miss) = (s.hit_tokens - from.hit_tokens, s.miss_tokens - from.miss_tokens);
        eprintln!(
            "LATENCY {family} capacity={capacity}: requests={} per_s={:.0} hit={:.2}% evicted_chunks={} bytes={} mismatches={}",
            all.len(),
            all.len() as f64 / wall,
            100.0 * hit as f64 / (hit + miss).max(1) as f64,
            s.evicted_chunks - from.evicted_chunks,
            s.bytes,
            s.mismatches
        );
        for (name, lo, hi) in
            [("all", 0, usize::MAX), ("<50k", 0, 50_000), ("50-100k", 50_000, 100_000), ("100-200k", 100_000, 200_000), (">=200k", 200_000, usize::MAX)]
        {
            show(name, all.iter().filter(|(n, _)| (lo..hi).contains(n)).map(|(_, us)| *us).collect());
        }
        let laps = cache.laps.as_ref().unwrap().lock().unwrap();
        for (i, name) in ["read lock wait", "read lock held", "encode", "write lock wait", "write lock held", "start a check"].iter().enumerate() {
            show(name, laps.iter().map(|l| l[i]).collect());
        }
        assert_eq!(s.mismatches, 0, "{family}");
    }

    fn show(name: &str, mut us: Vec<u32>) {
        us.sort_unstable();
        let at = |q: f64| us.get(((us.len() as f64 * q) as usize).min(us.len().saturating_sub(1))).map_or(0.0, |v| f64::from(*v) / 1e3);
        eprintln!("  {name:<16} n={:<7} ms p50={:.3} p90={:.3} p99={:.3} p99.9={:.3} max={:.3}", us.len(), at(0.5), at(0.9), at(0.99), at(0.999), at(1.0));
    }

    fn replay(family: &str, reasoning: &str, model: &Path, corpus: &Path) {
        let threads = number("IG_AGENTX_THREADS", 32);
        let per_thread = number("IG_AGENTX_SESSIONS", 256).div_ceil(threads) as usize;
        let capacity = number("IG_AGENTX_CAPACITY", 256 << 20);
        let limit = number("IG_AGENTX_MAX_REQUESTS", u64::MAX);

        let json = std::fs::read_to_string(model.join("tokenizer.json")).unwrap();
        let tok = Arc::new(HfTokenizer::from_dir(model).unwrap());
        let mut cache = TokenizeCache::new(family, tok.clone(), &json);
        // Compared here instead, on every request.
        cache.verify_every = u64::MAX;
        cache.set_capacity(capacity);
        let cache = Arc::new(cache);
        let config: Value = serde_json::from_str(&std::fs::read_to_string(model.join("config.json")).unwrap()).unwrap();
        let format = ChatFormat::from_model_config(&config);
        let plain = ChatFormatter::new(format, &tok, Some(reasoning)).unwrap();
        let mut cached = ChatFormatter::new(format, &tok, Some(reasoning)).unwrap();
        cached.set_prompt_encoder(Some(cache.clone()));

        let corpus = Corpus::open(corpus);
        let (requests, different) = (AtomicU64::new(0), AtomicU64::new(0));
        let (tokens, plain_us, cached_us) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
        let none = HashMap::new();
        let t0 = Instant::now();
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    corpus.drive(per_thread, |id, turn, request| {
                        let done = requests.fetch_add(1, Ordering::Relaxed) + 1;
                        let t = Instant::now();
                        let b = cached.render(&tok, request, &none);
                        cached_us.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
                        let t = Instant::now();
                        let a = plain.render(&tok, request, &none);
                        plain_us.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
                        let a = a.unwrap_or_else(|e| panic!("{family} {id} turn {turn}: {e}"));
                        let b = b.unwrap_or_else(|e| panic!("{family} {id} turn {turn} with the cache: {e}"));
                        tokens.fetch_add(a.token_ids.len() as u64, Ordering::Relaxed);
                        if a != b {
                            different.fetch_add(1, Ordering::Relaxed);
                            eprintln!("{family} {id} turn {turn}: token {:?} differs", first_difference(&a.token_ids, &b.token_ids));
                        }
                        if done % 10_000 == 0 {
                            eprintln!("{family}: {done} requests, {:.0} s, {:?}", t0.elapsed().as_secs_f64(), cache.stats());
                        }
                        done < limit
                    });
                });
            }
        });
        let (s, n) = (cache.stats(), requests.into_inner());
        eprintln!(
            "AGENTX {family}: requests={n} tokens={} hit={:.2}% evicted_chunks={} different={} capacity={capacity} bytes={} \
             full_s={:.0} cached_s={:.0} wall_s={:.0} text_cut={}",
            tokens.into_inner(),
            100.0 * s.hit_tokens as f64 / (s.hit_tokens + s.miss_tokens).max(1) as f64,
            s.evicted_chunks,
            different.load(Ordering::Relaxed),
            s.bytes,
            plain_us.into_inner() as f64 / 1e6,
            cached_us.into_inner() as f64 / 1e6,
            t0.elapsed().as_secs_f64(),
            cache.text_unsupported().unwrap_or("yes"),
        );
        assert_eq!(different.into_inner(), 0, "{family}");
        assert!(s.hit_tokens > 0 && s.evicted_chunks > 0, "{family}: nothing hit or nothing evicted ({s:?})");
    }
}
