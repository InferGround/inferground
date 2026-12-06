//! Token trie from a raw vocabulary: the byte string of every token plus the
//! EOS id, for tokenizers that come without an HF `tokenizer.json`.
//!
//! llguidance needs a TokTrie built from each token's raw bytes. This module
//! feeds such a table straight to `TokTrie::from` and implements
//! `TokenizerEnv`. HF checkpoints use [`crate::hf_env`] instead.

use std::sync::Arc;

use anyhow::{bail, Result};
use llguidance::toktrie::{TokRxInfo, TokTrie, TokenId, TokenizerEnv};

/// A token environment built from each token's decoded bytes and an eos id.
///
/// The index into `decoded` is the token id; eos must be inside the
/// vocabulary. Tokenization uses `TokTrie::greedy_tokenize`, llguidance's
/// default greedy strategy for non-canonical tokenizers.
pub struct VocabTokenEnv {
    trie: TokTrie,
    bytes: Vec<Vec<u8>>,
}

impl VocabTokenEnv {
    /// Builds the trie; `decoded` holds one entry per token id (asserted by `TokTrie::from`).
    pub fn from_vocab(decoded: Vec<Vec<u8>>, eos: u32) -> Result<Arc<Self>> {
        if decoded.is_empty() {
            bail!("decoded vocabulary is empty");
        }
        if eos as usize >= decoded.len() {
            bail!(
                "eos token id {eos} out of range for vocab size {}",
                decoded.len()
            );
        }
        let info = TokRxInfo::new(decoded.len() as u32, eos);
        let trie = TokTrie::from(&info, &decoded);
        Ok(Arc::new(Self {
            trie,
            bytes: decoded,
        }))
    }

    /// Takes the last vocabulary entry as eos (synthetic vocabularies and tests).
    pub fn from_vocab_auto_eos(decoded: Vec<Vec<u8>>) -> Result<Arc<Self>> {
        let eos = decoded.len().saturating_sub(1) as u32;
        Self::from_vocab(decoded, eos)
    }

    /// The raw vocabulary (index = token id).
    pub fn vocab(&self) -> &[Vec<u8>] {
        &self.bytes
    }

    /// Vocabulary size in tokens.
    pub fn vocab_size(&self) -> usize {
        self.bytes.len()
    }

    /// The eos token id.
    pub fn eos(&self) -> TokenId {
        self.trie.eos_token()
    }
}

impl TokenizerEnv for VocabTokenEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        // toktrie's longest-prefix greedy match, llguidance's default for non-canonical envs.
        self.trie.greedy_tokenize(s)
    }
}
