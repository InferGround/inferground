//! The texts that end a reasoning block, matched on the bytes of the generated
//! tokens, so that a marker counts however the model tokenizes it: as its one
//! added token or spelled with ordinary ones, as for the reasoning parser,
//! which looks for the text.
//!
//! Built once per tokenizer; a request only keeps a [`Progress`]. A token costs
//! one step per byte and per marker, whatever the length of the reasoning.

use llguidance::toktrie::{TokEnv, TokTrie};

/// Most markers a set holds.
const MAX_MARKERS: usize = 2;

/// Per marker, how many of its leading bytes the output ends with.
pub(crate) type Progress = [u16; MAX_MARKERS];

/// A marker completed inside a token: which one, and the bytes of the token up
/// to its end.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Hit {
    marker: usize,
    end: usize,
}

struct Marker {
    text: Vec<u8>,
    /// Knuth-Morris-Pratt: the longest proper border of each prefix.
    border: Vec<u16>,
    /// The matched length an output starts with.
    start: u16,
    /// Per matched length, the tokens that complete the marker from there.
    closing: Vec<Vec<u32>>,
    /// What the grammar is fed for the marker itself: the first of these that
    /// it takes.
    openings: Vec<Vec<u32>>,
}

impl Marker {
    fn new(trie: &TokTrie, text: Vec<u8>, start: u16, openings: Vec<Vec<u32>>) -> Self {
        let mut border = vec![0u16; text.len()];
        let mut matched = 0;
        for i in 1..text.len() {
            while matched > 0 && text[i] != text[matched] {
                matched = usize::from(border[matched - 1]);
            }
            matched += usize::from(text[i] == text[matched]);
            border[i] = matched as u16;
        }
        let mut marker = Self { text, border, start, closing: Vec::new(), openings };
        let last = marker.text[marker.text.len() - 1];
        let candidates: Vec<u32> =
            (0..trie.vocab_size() as u32).filter(|&t| token_text(trie, t).contains(&last)).collect();
        marker.closing = (0..marker.text.len() as u16)
            .map(|at| candidates.iter().copied().filter(|&t| marker.advance(at, token_text(trie, t)).is_err()).collect())
            .collect();
        marker
    }

    /// The matched length after `bytes`, or where in them the marker ends.
    fn advance(&self, at: u16, bytes: &[u8]) -> Result<u16, usize> {
        let mut matched = usize::from(at);
        for (i, &byte) in bytes.iter().enumerate() {
            while matched > 0 && byte != self.text[matched] {
                matched = usize::from(self.border[matched - 1]);
            }
            matched += usize::from(byte == self.text[matched]);
            if matched == self.text.len() {
                return Err(i + 1);
            }
        }
        Ok(matched as u16)
    }
}

/// A token's text; an added token's without the trie's marker byte.
fn token_text(trie: &TokTrie, token: u32) -> &[u8] {
    let bytes = trie.token(token);
    bytes.strip_prefix(&[TokTrie::SPECIAL_TOKEN_MARKER]).unwrap_or(bytes)
}

/// A tool-call start that also ends the reasoning. Its text belongs to the
/// answer, so the grammar has to take it; where it does not (a JSON schema,
/// say), the marker cannot be completed while reasoning.
#[derive(Debug, Clone, Copy)]
pub struct ToolStart<'a> {
    pub text: &'a str,
    /// It counts only at the start of a line (or of the output).
    pub at_line_start: bool,
    /// Text that a grammar may want before the marker and that the grammar is
    /// fed if it refuses the marker alone (empty: none).
    pub lead: &'a str,
}

/// The markers that end the reasoning block of one model; see
/// [`GrammarCompiler::reasoning_markers`](crate::GrammarCompiler::reasoning_markers).
pub struct ReasoningMarkers {
    env: TokEnv,
    markers: Vec<Marker>,
}

impl std::fmt::Debug for ReasoningMarkers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let texts = self.markers.iter().map(|m| String::from_utf8_lossy(&m.text));
        f.debug_list().entries(texts).finish()
    }
}

impl ReasoningMarkers {
    /// `end` is the reasoning end tag. An empty one never ends the reasoning.
    pub(crate) fn new(env: TokEnv, end: &str, tool_start: Option<ToolStart<'_>>) -> Self {
        let trie = env.tok_trie();
        let mut markers = Vec::new();
        if !end.is_empty() {
            markers.push(Marker::new(trie, end.as_bytes().to_vec(), 0, vec![Vec::new()]));
        }
        if let Some(tool) = tool_start.filter(|t| !t.text.is_empty()) {
            // At a line start: the marker with the newline before it, which
            // the start of the output stands for.
            let line = if tool.at_line_start { "\n" } else { "" };
            let ids = match trie.get_special_token(tool.text) {
                Some(id) => vec![id],
                None => trie.greedy_tokenize(tool.text.as_bytes()),
            };
            let mut openings = vec![ids.clone()];
            if !tool.lead.is_empty() {
                openings.push([trie.greedy_tokenize(tool.lead.as_bytes()), ids].concat());
            }
            markers.push(Marker::new(trie, format!("{line}{}", tool.text).into_bytes(), line.len() as u16, openings));
        }
        Self { env, markers }
    }

    pub(crate) fn start(&self) -> Progress {
        let mut at = Progress::default();
        for (at, marker) in at.iter_mut().zip(&self.markers) {
            *at = marker.start;
        }
        at
    }

    /// The progress after `token`, or the first marker it completes.
    pub(crate) fn advance(&self, mut at: Progress, token: u32) -> Result<Progress, Hit> {
        let bytes = token_text(self.env.tok_trie(), token);
        let mut hit: Option<Hit> = None;
        for (i, (at, marker)) in at.iter_mut().zip(&self.markers).enumerate() {
            match marker.advance(*at, bytes) {
                Ok(next) => *at = next,
                Err(end) if hit.is_none_or(|h| end < h.end) => hit = Some(Hit { marker: i, end }),
                Err(_) => {}
            }
        }
        hit.map_or(Ok(at), Err)
    }

    /// The tokens that complete a marker from `at`.
    pub(crate) fn closing_tokens(&self, at: Progress) -> impl Iterator<Item = u32> + '_ {
        self.markers.iter().zip(at).flat_map(|(m, at)| m.closing[usize::from(at)].iter().copied())
    }

    /// What the grammar may be fed when `token` ends the reasoning at `hit`:
    /// the marker's own tokens, then the text after it in the token.
    pub(crate) fn openings(&self, token: u32, hit: Hit) -> Vec<Vec<u32>> {
        let trie = self.env.tok_trie();
        let text = &token_text(trie, token)[hit.end..];
        let rest = trie.greedy_tokenize(text);
        if trie.decode_raw(&rest) != text {
            return Vec::new(); // the vocabulary cannot spell the rest: refused
        }
        self.markers[hit.marker].openings.iter().map(|ids| [&ids[..], &rest].concat()).collect()
    }
}
