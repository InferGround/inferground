//! HF `tokenizer.json` to llguidance token trie: the byte string of every
//! token, special tokens marked, as llguidance's Python `LLTokenizer` builds it.
//!
//! Ported from guidance-ai/llguidance `toktrie_hf_tokenizers` 1.9.1 `src/lib.rs`
//! (MIT, Copyright (c) Microsoft Corporation), crate sha256
//! 85f28cf347c69f33cf394747720896be7685e332971e92cabe65f9b5c97f5c20. Changes:
//! built against tokenizers 0.23 instead of 0.21, `hf_model` dropped, tests
//! trimmed to the decoder cases; text is never tokenized into a special token
//! ([`ByteTokenizerEnv::encode_text`]), and added tokens that decode to their
//! text can be matched as that text ([`ByteTokenizer::added_tokens_as_text`]).

use anyhow::{anyhow, bail, Result};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
    sync::Arc,
};
use tokenizers::{
    normalizers, pre_tokenizers, DecoderWrapper, NormalizerWrapper, PreTokenizerWrapper, Tokenizer,
};
use llguidance::toktrie::{TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};

/// A HuggingFace tokenizer adapted for byte-level token processing.
///
/// The constructor ([`ByteTokenizer::from_tokenizer`]) automatically applies several fixes
/// to the underlying tokenizer:
/// - Removes `Prepend` normalizers
/// - Sets Metaspace pre-tokenizer `prepend_scheme` to `Never`
/// - Detects whether the decoder is `ByteLevel` or `ByteFallback`
/// - Identifies special tokens (EOS, end-of-turn, UNK, PAD) from added tokens
#[derive(Clone)]
pub struct ByteTokenizer {
    /// The underlying HuggingFace [`Tokenizer`] instance.
    pub hf_tokenizer: Tokenizer,
    info: TokRxInfo,
    token_bytes: Vec<Vec<u8>>,
    eos_tokens_extra: Vec<TokenId>,
}

// useful when debugging this: https://www.cogsci.ed.ac.uk/~richard/utf-8.cgi

fn is_self_mapped(c: char) -> bool {
    matches!(c, '!'..='~' | '\u{00A1}'..='\u{00AC}' | '\u{00AE}'..='\u{00FF}')
}

fn build_char_map() -> HashMap<char, u8> {
    let mut res = HashMap::default();
    let mut k = 0x100u32;
    for byte in 0..=255u8 {
        let c = byte as char;
        if is_self_mapped(c) {
            res.insert(c, byte);
        } else {
            res.insert(char::from_u32(k).unwrap(), byte);
            k += 1;
        }
    }
    res
}

impl ByteTokenizer {
    /// Loads a tokenizer from a `tokenizer.json` file on disk.
    pub fn from_file(name: impl AsRef<Path>) -> Result<ByteTokenizer> {
        let name_str = name.as_ref().display().to_string();
        let tok = Tokenizer::from_file(name)
            .map_err(|e| anyhow!("error loading tokenizer: {}: {}", name_str, e))?;
        ByteTokenizer::from_tokenizer(tok)
    }

    /// Loads a tokenizer from raw JSON bytes.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<ByteTokenizer> {
        let tok =
            Tokenizer::from_bytes(bytes).map_err(|e| anyhow!("error loading tokenizer: {}", e))?;
        ByteTokenizer::from_tokenizer(tok)
    }

    /// Creates a [`ByteTokenizer`] from an existing HuggingFace [`Tokenizer`],
    /// applying normalizer and pre-tokenizer fixes and extracting byte-level
    /// token representations.
    pub fn from_tokenizer(mut hft: Tokenizer) -> Result<ByteTokenizer> {
        let mut is_byte_level = false;
        let mut is_byte_fallback = false;
        let mut space_ch = ' ';

        // remove the "Prepend space" normalizer if present
        fn remove_prepend_normalizer(n: NormalizerWrapper) -> Option<NormalizerWrapper> {
            match n {
                NormalizerWrapper::Prepend(_) => None,
                NormalizerWrapper::Sequence(x) => {
                    let filtered: Vec<_> = x
                        .as_ref()
                        .iter()
                        .filter_map(|n| remove_prepend_normalizer(n.clone()))
                        .collect();
                    if filtered.is_empty() {
                        None
                    } else {
                        Some(NormalizerWrapper::Sequence(normalizers::Sequence::new(
                            filtered,
                        )))
                    }
                }
                _ => Some(n),
            }
        }

        let norm = hft.get_normalizer().cloned();
        if let Some(n) = norm {
            hft.with_normalizer(remove_prepend_normalizer(n))
                .map_err(|e| anyhow!("cannot reset the normalizer: {e}"))?;
        }

        // fix pre-tokenizers that prepend spaces (e.g., Metaspace with prepend_scheme: First/Always)
        fn fix_metaspace(pt: PreTokenizerWrapper) -> PreTokenizerWrapper {
            match pt {
                PreTokenizerWrapper::Metaspace(ms) => {
                    let mut ms = ms.clone();
                    ms.prepend_scheme = pre_tokenizers::metaspace::PrependScheme::Never;
                    PreTokenizerWrapper::Metaspace(ms)
                }
                PreTokenizerWrapper::Sequence(x) => {
                    PreTokenizerWrapper::Sequence(pre_tokenizers::sequence::Sequence::new(
                        x.as_ref()
                            .iter()
                            .map(|pt| fix_metaspace(pt.clone()))
                            .collect(),
                    ))
                }
                _ => pt,
            }
        }

        let pretok = hft.get_pre_tokenizer().cloned();
        if let Some(pt) = pretok {
            hft.with_pre_tokenizer(Some(fix_metaspace(pt)));
        }

        fn check_decoder(
            d: &DecoderWrapper,
            is_byte_fallback: &mut bool,
            is_byte_level: &mut bool,
            space_ch: &mut char,
        ) -> Result<()> {
            match d {
                DecoderWrapper::ByteFallback(_) => *is_byte_fallback = true,
                DecoderWrapper::ByteLevel(_) => *is_byte_level = true,
                DecoderWrapper::Replace(r) if r.content == " " => {
                    // Replace.pattern is private with no accessor, so serialize to extract it
                    let v = serde_json::to_value(r)?;
                    if let Some(s) = v["pattern"]["String"].as_str() {
                        let mut chars = s.chars();
                        if let (Some(ch), None) = (chars.next(), chars.next()) {
                            *space_ch = ch;
                        }
                    }
                }
                DecoderWrapper::Sequence(seq) => {
                    for d in seq.get_decoders() {
                        check_decoder(d, is_byte_fallback, is_byte_level, space_ch)?;
                    }
                }
                _ => {}
            }
            Ok(())
        }

        if let Some(d) = hft.get_decoder() {
            check_decoder(d, &mut is_byte_fallback, &mut is_byte_level, &mut space_ch)?;
        }

        if !is_byte_fallback && !is_byte_level {
            bail!("can't determine decoder type: {:?}", hft.get_decoder());
        }

        let vocab_size = hft.get_vocab_size(true) as u32;
        let mut added = hft
            .get_added_tokens_decoder()
            .into_iter()
            .collect::<Vec<_>>();
        added.sort_by_key(|(id, _)| *id);

        let mut res = ByteTokenizer {
            info: TokRxInfo::new(vocab_size, 0),
            token_bytes: (0..vocab_size).map(|_| Vec::new()).collect(),
            hf_tokenizer: hft,
            eos_tokens_extra: Vec::new(),
        };

        let mut specials = HashSet::new();

        for (id, info) in added.iter() {
            // we treat all added tokens of the form <...> as special tokens
            if info.special || (info.content.starts_with("<") && info.content.ends_with(">")) {
                match info.content.as_str() {
                    "</s>"
                    | "<|endoftext|>"
                    | "<|end_of_text|>"
                    | "<\u{ff5c}end▁of▁sentence\u{ff5c}>" // funky bars from DeepSeek tokenizer
                    | "<eos>" => res.info.tok_eos = *id,

                    "<|end|>" | "<|eot_id|>" | "<|im_end|>" => res.info.tok_end_of_turn = Some(*id),
                    "<unk>" | "<|unk|>" => res.info.tok_unk = Some(*id),
                    "<pad>" | "<|pad|>" => res.info.tok_pad = Some(*id),
                    _ => {}
                }
                specials.insert(*id);
            } else {
                res.token_bytes[*id as usize] = info.content.clone().into_bytes();
            }
        }

        let char_map = build_char_map();

        for tok_id in 0..vocab_size {
            if let Some(tok_name) = res.hf_tokenizer.id_to_token(tok_id) {
                let bytes = if specials.contains(&tok_id) {
                    let mut bytes = tok_name.as_bytes().to_vec();
                    bytes.insert(0, TokTrie::SPECIAL_TOKEN_MARKER);
                    bytes
                } else if is_byte_fallback {
                    if tok_name.len() == 6 && tok_name.starts_with("<0x") && tok_name.ends_with(">")
                    {
                        // parse hex number from tok_name
                        let hex_str = &tok_name[3..5];
                        let byte = u8::from_str_radix(hex_str, 16).unwrap();
                        vec![byte]
                    } else {
                        assert!(!tok_name.starts_with("<0x"));
                        let tok_name = tok_name.replace(space_ch, " ");
                        tok_name.as_bytes().to_vec()
                    }
                } else if is_byte_level {
                    let bytes: Result<Vec<u8>> = tok_name
                        .chars()
                        .map(|c| {
                            char_map
                                .get(&c)
                                .copied()
                                .ok_or_else(|| anyhow!("missing char: {}", c))
                        })
                        .collect();
                    match bytes {
                        Ok(b) => b,
                        Err(e) => {
                            log::warn!("error: {e} for {tok_name:?}");
                            continue;
                        }
                    }
                } else {
                    panic!();
                };
                res.token_bytes[tok_id as usize] = bytes;
            } else {
                log::warn!("missing token: {tok_id}");
            }
        }

        Ok(res)
    }

    /// Returns the [`TokRxInfo`] metadata for this tokenizer (vocab size, special token IDs).
    pub fn tokrx_info(&self) -> TokRxInfo {
        self.info
    }
    /// Returns the byte representation of every token in the vocabulary.
    pub fn token_bytes(&self) -> Vec<Vec<u8>> {
        self.token_bytes.clone()
    }

    /// Sets a single end-of-sequence token ID, clearing any previously set extra EOS tokens.
    pub fn set_eos_token(&mut self, tok_id: u32) {
        assert!(
            tok_id < self.info.vocab_size,
            "EOS token ID {tok_id} is out of range (vocab_size={})",
            self.info.vocab_size
        );
        self.info.tok_eos = tok_id;
        self.eos_tokens_extra.clear();
    }

    /// Sets multiple end-of-sequence token IDs. The first becomes the primary EOS token;
    /// the rest are extras. Panics if the slice is empty or any ID is out of range.
    pub fn set_eos_tokens(&mut self, tokens: &[TokenId]) {
        assert!(!tokens.is_empty(), "eos_tokens must not be empty");
        for &tok in tokens {
            assert!(
                tok < self.info.vocab_size,
                "EOS token ID {tok} is out of range (vocab_size={})",
                self.info.vocab_size
            );
        }
        self.info.tok_eos = tokens[0];
        self.eos_tokens_extra = tokens[1..].to_vec();
    }

    /// Makes the added tokens that are not special (`"special": false`, so they
    /// stay in the decoded output) ordinary tokens spelling their text; the EOS
    /// tokens keep their marker. Returns their ids. Upstream marks every
    /// `<...>` added token special, so a grammar never matches its id by text.
    pub fn added_tokens_as_text(&mut self) -> Vec<TokenId> {
        let eos = self.eos_tokens();
        let mut ids = Vec::new();
        for (id, info) in self.hf_tokenizer.get_added_tokens_decoder() {
            let bytes = &mut self.token_bytes[id as usize];
            if info.special || eos.contains(&id) || bytes.first() != Some(&TokTrie::SPECIAL_TOKEN_MARKER) {
                continue;
            }
            *bytes = info.content.into_bytes();
            ids.push(id);
        }
        ids.sort_unstable();
        ids
    }

    /// Returns all end-of-sequence token IDs (primary plus extras).
    pub fn eos_tokens(&self) -> Vec<TokenId> {
        let mut r = vec![self.info.tok_eos];
        r.extend_from_slice(&self.eos_tokens_extra);
        r
    }

    /// Consumes this tokenizer and builds a [`TokEnv`], optionally overriding the vocabulary size.
    pub fn into_tok_env(self, n_vocab: Option<usize>) -> Result<TokEnv> {
        let b = ByteTokenizerEnv::new(self, n_vocab)?;
        Ok(b.to_env())
    }
}

/// Combines a [`ByteTokenizer`] with a [`TokTrie`] and implements the [`TokenizerEnv`] trait.
pub struct ByteTokenizerEnv {
    /// The wrapped [`ByteTokenizer`].
    pub tokenizer: ByteTokenizer,
    /// The token trie built from the tokenizer's vocabulary.
    pub tok_trie: TokTrie,
}

impl ByteTokenizerEnv {
    /// Builds a [`TokTrie`] from the tokenizer's vocabulary and metadata.
    /// If `n_vocab` is provided and larger than the token count, the vocabulary
    /// is padded with placeholder special tokens.
    pub fn new(tokenizer: ByteTokenizer, n_vocab: Option<usize>) -> Result<ByteTokenizerEnv> {
        let mut info = tokenizer.tokrx_info();
        let mut token_bytes = tokenizer.token_bytes();
        if let Some(n_vocab) = n_vocab {
            if n_vocab < token_bytes.len() {
                bail!("vocab size too small; {} vs {}", n_vocab, token_bytes.len());
            }
            while n_vocab > token_bytes.len() {
                let mut name = format!(".<[{}]>", token_bytes.len()).into_bytes();
                name[0] = TokTrie::SPECIAL_TOKEN_MARKER;
                token_bytes.push(name);
            }
            info.vocab_size = n_vocab as u32;
        }
        let eos_tokens = tokenizer.eos_tokens();
        let mut tok_trie = TokTrie::from(&info, &token_bytes);
        if eos_tokens.len() > 1 {
            tok_trie = tok_trie.with_eos_tokens(&eos_tokens);
        }
        Ok(ByteTokenizerEnv {
            tokenizer,
            tok_trie,
        })
    }

    /// Wraps this environment in an `Arc`, returning a [`TokEnv`].
    pub fn to_env(self) -> TokEnv {
        Arc::new(self)
    }

    /// The tokens of text, none of them special. The HF tokenizer turns the
    /// text of an added token into its id, and llguidance forces the tokens it
    /// gets here for text the grammar leaves no choice about; a special token
    /// never matches text, so the parser would reject the one token its own
    /// mask allows. Such text is spelled with ordinary tokens instead.
    fn encode_text(&self, text: &str) -> Vec<TokenId> {
        let mut tokens = Vec::new();
        let mut rest = text;
        loop {
            let encoding = self
                .tokenizer
                .hf_tokenizer
                .encode(rest, false)
                .expect("tokenizer error");
            let ids = encoding.get_ids();
            let Some(i) = ids.iter().position(|&t| self.tok_trie.is_special_token(t)) else {
                tokens.extend_from_slice(ids);
                return tokens;
            };
            // Without its first character the text is no longer that added token.
            let start = encoding.get_offsets()[i].0;
            let Some(first) = rest.get(start..).and_then(|s| s.chars().next()) else {
                tokens.extend(self.tok_trie.greedy_tokenize(rest.as_bytes()));
                return tokens;
            };
            let end = start + first.len_utf8();
            tokens.extend_from_slice(&ids[..i]);
            tokens.extend(self.tok_trie.greedy_tokenize(&rest.as_bytes()[start..end]));
            rest = &rest[end..];
            if rest.is_empty() {
                return tokens;
            }
        }
    }
}

impl TokenizerEnv for ByteTokenizerEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.tok_trie
    }

    /// Tokenizes raw bytes using trie-based greedy fallback to HuggingFace encoding.
    /// Never a special token: see [`ByteTokenizerEnv::encode_text`].
    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        self.tok_trie.tokenize_with_greedy_fallback(s, |s| self.encode_text(s))
    }

    /// Like [`tokenize_bytes`](Self::tokenize_bytes), but also recognizes special tokens registered in the trie.
    fn tokenize_bytes_special(&self, s: &[u8]) -> Vec<TokenId> {
        self.tok_trie.tokenize_with_greedy_fallback(s, |s| {
            self.tok_trie.tokenize_with_special(s, |s| {
                self.tokenizer
                    .hf_tokenizer
                    .encode(s, false)
                    .expect("tokenizer error")
                    .get_ids()
                    .to_vec()
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    fn tokenizer_json(decoder: &str, vocab: &str) -> String {
        format!(
            r#"{{"version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true}},
            "post_processor": null, "decoder": {decoder},
            "model": {{"type": "BPE", "dropout": null, "unk_token": null,
                "continuing_subword_prefix": "", "end_of_word_suffix": "",
                "fuse_unk": false, "vocab": {vocab}, "merges": []}}}}"#
        )
    }

    #[test]
    fn byte_level_tokens_map_back_to_bytes() {
        let json = tokenizer_json(
            r#"{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}"#,
            r#"{"a": 0, "Ġb": 1}"#,
        );
        let bt = ByteTokenizer::from_tokenizer(Tokenizer::from_str(&json).unwrap()).unwrap();
        assert_eq!(bt.token_bytes()[1], b" b");
    }

    #[test]
    fn replace_decoder_sets_the_space_char() {
        let json = tokenizer_json(
            r#"{"type": "Sequence", "decoders": [{"type": "ByteFallback"},
                {"type": "Replace", "pattern": {"String": "▁"}, "content": " "}, {"type": "Fuse"}]}"#,
            r#"{"▁hello": 0}"#,
        );
        let bt = ByteTokenizer::from_tokenizer(Tokenizer::from_str(&json).unwrap()).unwrap();
        assert_eq!(bt.token_bytes()[0], b" hello");
    }
}
