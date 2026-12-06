//! L3 page keys: per-page SHA256 chains over token ids.
//!
//! `page = SHA256(prior 32-byte digest || page atoms as little-endian u32)`.
//! A chain with no prior starts from the request namespace seed
//! (`extra_key` / `cache_salt`, see `storage_namespace_seed`), or from nothing
//! for the default namespace. Bigram keys hash each atom as `(t_i, t_{i+1})`.
//! This is SGLang's `get_storage_hash_str` (`cpp_utils/hash_binding.cpp`);
//! `tests/page_key_golden.rs` checks it byte for byte against that code.

use std::borrow::Cow;

use crate::radix::node::{self, ChildKeyType, KeyNamespaceRef};
use crate::spec::KeyKind;

/// A request namespace: requests in different namespaces never share pages.
/// An empty `cache_salt` is the same as none, as in SGLang's `RadixKey`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Namespace<'a> {
    pub extra_key: Option<&'a str>,
    pub cache_salt: Option<&'a str>,
}

impl<'a> Namespace<'a> {
    pub(crate) fn as_key_ref(self) -> KeyNamespaceRef<'a> {
        KeyNamespaceRef::new(self.extra_key, self.cache_salt)
    }
}

/// Hex seed of a new chain in `namespace`; `None` for the default namespace.
pub fn namespace_seed(namespace: Namespace<'_>) -> Option<String> {
    node::storage_namespace_seed(namespace.as_key_ref())
}

/// Per-page chained hashes (lowercase hex) of `tokens`.
///
/// `prior_hash` continues an existing chain (the parent page's hash); when it
/// is `None` the chain starts from `namespace_seed(namespace)`. For
/// `KeyKind::Bigram`, `tokens` holds the raw ids (`n + 1` ids for `n` atoms).
/// A trailing partial page is hashed too, like upstream.
pub fn page_hashes(
    tokens: &[u32],
    kind: KeyKind,
    namespace: Namespace<'_>,
    prior_hash: Option<&str>,
    page_size: usize,
) -> Vec<String> {
    let seed;
    let prior = match prior_hash {
        Some(p) => Some(p),
        None => {
            seed = namespace_seed(namespace);
            seed.as_deref()
        }
    };
    let raw: Vec<i64> = tokens.iter().map(|&t| i64::from(t)).collect();
    match kind {
        KeyKind::Token => hash_atoms::<Vec<i64>>(raw, prior, page_size),
        KeyKind::Bigram => hash_atoms::<Vec<(i64, i64)>>(raw, prior, page_size),
    }
}

fn hash_atoms<K: ChildKeyType>(raw: Vec<i64>, prior: Option<&str>, page_size: usize) -> Vec<String> {
    let key = K::key_from(Cow::Owned(raw));
    node::get_hash_str::<K>(key.as_ref().as_ref(), prior, page_size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn token_chain_matches_definition() {
        let tokens = [1u32, 2, 3, 70000, 5];
        let got = page_hashes(&tokens, KeyKind::Token, Namespace::default(), None, 2);
        let mut prior: Option<[u8; 32]> = None;
        let mut want = Vec::new();
        for page in tokens.chunks(2) {
            let mut h = Sha256::new();
            if let Some(p) = prior {
                h.update(p);
            }
            for t in page {
                h.update(t.to_le_bytes());
            }
            let d: [u8; 32] = h.finalize().into();
            want.push(d.iter().map(|b| format!("{b:02x}")).collect::<String>());
            prior = Some(d);
        }
        assert_eq!(got, want);
    }

    #[test]
    fn split_chain_equals_whole_chain() {
        let tokens: Vec<u32> = (0..64).map(|i| i * 7 + 3).collect();
        let ns = Namespace {
            extra_key: None,
            cache_salt: Some("s"),
        };
        for kind in [KeyKind::Token, KeyKind::Bigram] {
            let whole = page_hashes(&tokens, kind, ns, None, 8);
            let cut = 3 * 8;
            let head_end = if kind == KeyKind::Bigram { cut + 1 } else { cut };
            let head = page_hashes(&tokens[..head_end], kind, ns, None, 8);
            let tail = page_hashes(&tokens[cut..], kind, ns, head.last().map(String::as_str), 8);
            assert_eq!([head, tail].concat(), whole);
        }
    }

    #[test]
    fn salt_separates_and_empty_salt_is_none() {
        let tokens = [9u32; 16];
        let plain = page_hashes(&tokens, KeyKind::Token, Namespace::default(), None, 16);
        let empty = Namespace {
            extra_key: None,
            cache_salt: Some(""),
        };
        let salted = Namespace {
            extra_key: None,
            cache_salt: Some("a"),
        };
        assert_eq!(page_hashes(&tokens, KeyKind::Token, empty, None, 16), plain);
        assert_ne!(page_hashes(&tokens, KeyKind::Token, salted, None, 16), plain);
    }
}
