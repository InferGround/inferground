//! Page keys match SGLang's native hash byte for byte.
//!
//! The fixture is produced by `tools/gen_page_key_golden.py` against sglang
//! 0.5.22 (`hash_binding.cpp`). Token ids are regenerated here with the same
//! splitmix64 stream, so `case_params` must stay in lockstep with the script.

use inferground_cache::KeyKind;
use inferground_cache::page_key::{Namespace, page_hashes};

const PAGE_SIZES: [usize; 7] = [1, 2, 3, 16, 64, 128, 256];
const VOCABS: [u64; 4] = [151_552, 129_280, 1 << 17, 1 << 32];
const NAMESPACES: [(Option<&str>, Option<&str>); 7] = [
    (None, None),
    (None, Some("salt-a")),
    (None, Some("")),
    (Some("lora-7"), None),
    (Some("lora-7"), Some("salt-a")),
    (Some(""), Some("salt-b")),
    (Some("ns"), Some("\u{e9}\u{4e2d}\u{1f600}")),
];

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

struct Case {
    page_size: usize,
    bigram: bool,
    namespace: (Option<&'static str>, Option<&'static str>),
    prior: Option<String>,
    tokens: Vec<u32>,
}

fn case_params(seed: u64) -> Case {
    let mut rng = SplitMix64(seed);
    let page_size = PAGE_SIZES[(rng.next() % 7) as usize];
    let vocab = VOCABS[(rng.next() % 4) as usize];
    let bigram = rng.next().is_multiple_of(3);
    let namespace = NAMESPACES[(rng.next() % 7) as usize];
    let full_pages = (rng.next() % 9) as usize;
    let partial = if rng.next().is_multiple_of(4) {
        (rng.next() % page_size as u64) as usize
    } else {
        0
    };
    let n_atoms = full_pages * page_size + partial;
    let prior = if rng.next().is_multiple_of(5) {
        Some((0..32).map(|_| format!("{:02x}", rng.next() & 0xff)).collect())
    } else {
        None
    };
    let n_raw = if bigram && n_atoms > 0 { n_atoms + 1 } else { n_atoms };
    let tokens = (0..n_raw)
        .map(|_| u32::try_from(rng.next() % vocab).unwrap())
        .collect();
    Case {
        page_size,
        bigram,
        namespace,
        prior,
        tokens,
    }
}

/// Minimal reader for the fixture's fixed shape (no JSON dependency):
/// yields (seed, page_size, bigram, n_tokens, hashes) per case.
fn parse_cases(doc: &str) -> Vec<(u64, usize, bool, usize, Vec<String>)> {
    let body = &doc[doc.find("\"cases\":[").expect("cases array") + 9..];
    let mut out = Vec::new();
    for chunk in body.split("{\"seed\":").skip(1) {
        let field = |name: &str| -> &str {
            let start = chunk.find(&format!("\"{name}\":")).expect(name) + name.len() + 3;
            let rest = &chunk[start..];
            &rest[..rest.find([',', '}']).unwrap()]
        };
        let seed: u64 = chunk[..chunk.find(',').unwrap()].parse().unwrap();
        let hashes_start = chunk.find("\"hashes\":[").unwrap() + 10;
        let hashes_end = hashes_start + chunk[hashes_start..].find(']').unwrap();
        let hashes = chunk[hashes_start..hashes_end]
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|s| s.trim_matches('"').to_string())
            .collect();
        out.push((
            seed,
            field("page_size").parse().unwrap(),
            field("bigram") == "true",
            field("n_tokens").parse().unwrap(),
            hashes,
        ));
    }
    out
}

#[test]
fn page_keys_match_sglang_native_hash() {
    let doc = include_str!("data/page_key_golden.json");
    let cases = parse_cases(doc);
    assert_eq!(cases.len(), 1000);
    let mut digests = 0;
    for (seed, page_size, bigram, n_tokens, want) in cases {
        let c = case_params(seed);
        assert_eq!((c.page_size, c.bigram, c.tokens.len()), (page_size, bigram, n_tokens), "seed {seed}");
        let kind = if c.bigram { KeyKind::Bigram } else { KeyKind::Token };
        let ns = Namespace {
            extra_key: c.namespace.0,
            cache_salt: c.namespace.1,
        };
        let got = page_hashes(&c.tokens, kind, ns, c.prior.as_deref(), c.page_size);
        assert_eq!(got, want, "seed {seed}");
        digests += got.len();
    }
    assert_eq!(digests, 4315);
}
