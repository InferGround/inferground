//! The Engram compressed-vocabulary map: raw tokenizer id -> compressed id.
//!
//! DeepInfer does not hash raw token ids. `CompressedVocabulary`
//! (`engram_metadata.py:16-52`) walks the tokenizer's raw ids in ascending
//! order, decodes each one on its own, normalizes the decoded text (NFKC, NFD,
//! strip accents, lowercase, whitespace folding, a sentinel for a lone space,
//! strip, sentinel back to a space), and assigns each distinct key the next
//! compressed id on first occurrence; a token whose decode contains U+FFFD
//! keeps its raw vocabulary spelling as the key, so byte pieces do not
//! collapse, and the pad token is asserted to be id 2. `NgramHashMapping` sizes
//! the per-layer RNG bound from that compressed vocabulary
//! (`engram_metadata.py:104-113`), and the runtime maps every id through the
//! same table before building an n-gram window (`engram.py:46-66`,
//! `prepare_tensor_input_zos.py:188`; the fill's pad is the compressed pad id,
//! `csrc/engine/zos.cpp:53`).
//!
//! The table is **data, not source**. It is generated once, outside this tree
//! and not as a build step, by running DeepInfer 774ce244's own
//! `CompressedVocabulary` (`engram_metadata.py`) over the reference tokenizer and
//! writing its raw -> compressed table (`old2new`) as u32 LE, and committed at
//! `models/dsv41f/b200x8/data/engram-token-map.u32le` for the same reason the
//! checkpoint is an input: the Rust reads it, and no Python runs in this
//! tree's build chain or its runtime.
//!
//! There are [`RAW_VOCAB`] raw ids and [`COMPRESSED_VOCAB`] compressed ids, so
//! the largest value is 99,091 - past `u16`'s 65,535. Each entry is therefore a
//! little-endian `u32`: 129,280 * 4 = 517,120 bytes.
//!
//! A raw id outside the table is an error, never a wrap or a mask. The modulo
//! this replaces aliased every id >= 99,092 onto a different token, and the
//! Engram then fetched a real row for the wrong n-gram.

use std::path::{Path, PathBuf};

/// Raw tokenizer ids: `tokenizer.json`'s vocabulary (128,000 pieces plus the
/// added special tokens). The table has one entry per raw id.
pub const RAW_VOCAB: usize = 129_280;
/// Compressed ids: `text_config.engram_compressed_vocab_size`, and the size the
/// hash multipliers' RNG bound is derived from.
pub const COMPRESSED_VOCAB: usize = 99_092;
/// The pad token is id 2 on both sides (`engram_metadata.py:26-27`).
pub const PAD_TOKEN: usize = 2;
/// Bytes per entry and bytes for the whole table.
pub const ENTRY_BYTES: usize = 4;
pub const TABLE_BYTES: usize = RAW_VOCAB * ENTRY_BYTES;

/// The raw-id -> compressed-id table, parsed and validated.
#[derive(Debug)]
pub struct TokenMap {
    ids: Vec<u32>,
}

impl TokenMap {
    /// Reads and validates the table: the file `DS41F_ENGRAM_TOKEN_MAP` names when it is set,
    /// otherwise the committed table embedded in the binary at build time. The fallback used
    /// to be the source-tree path the crate was built from (`CARGO_MANIFEST_DIR`), which a
    /// binary installed on another host does not have: every Engram request failed there.
    pub fn load() -> Result<Self, String> {
        match std::env::var_os("DS41F_ENGRAM_TOKEN_MAP") {
            Some(path) => Self::from_path(Path::new(&path)),
            None => Self::from_bytes(EMBEDDED_TABLE).map_err(|e| format!("embedded engram token map: {e}")),
        }
    }

    /// The process-wide table, read at most once.
    ///
    /// The decode step asks for the map on every Engram layer of every token
    /// (`decode_engram_hash`), and the table is 517,120 bytes of committed data:
    /// reading it per step is file I/O inside the timed loop with no product.
    /// The reference loads its compressed vocabulary once, in the model's
    /// metadata (`engram_metadata.py:16-52`), and the port now does the same.
    pub fn cached() -> Result<&'static TokenMap, String> {
        static TABLE: std::sync::OnceLock<Result<TokenMap, String>> = std::sync::OnceLock::new();
        TABLE
            .get_or_init(Self::load)
            .as_ref()
            .map_err(|err| err.clone())
    }

    /// Reads and validates a table at an explicit path.
    pub fn from_path(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| {
            format!(
                "engram token map {}: {e} (the committed table is models/dsv41f/b200x8/data/\
                 engram-token-map.u32le; set DS41F_ENGRAM_TOKEN_MAP to point elsewhere)",
                path.display()
            )
        })?;
        Self::from_bytes(&bytes).map_err(|e| format!("engram token map {}: {e}", path.display()))
    }

    /// Parses the little-endian `u32` entries and checks the three properties
    /// the reference guarantees: the length, the vocabulary bound, the pad id.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() != TABLE_BYTES {
            return Err(format!(
                "{TABLE_BYTES} bytes expected ({RAW_VOCAB} raw ids x {ENTRY_BYTES}), got {}",
                bytes.len()
            ));
        }
        let ids = bytes
            .chunks_exact(ENTRY_BYTES)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect::<Vec<_>>();
        if let Some(at) = ids.iter().position(|&id| id as usize >= COMPRESSED_VOCAB) {
            return Err(format!(
                "entry {at} is {id}, outside the {COMPRESSED_VOCAB}-id compressed vocabulary",
                id = ids[at]
            ));
        }
        if ids[PAD_TOKEN] as usize != PAD_TOKEN {
            return Err(format!(
                "raw pad token {PAD_TOKEN} maps to {}, not {PAD_TOKEN} \
                 (engram_metadata.py:26-27 asserts the pad id)",
                ids[PAD_TOKEN]
            ));
        }
        Ok(Self { ids })
    }

    /// The compressed id of a raw id. An id outside the table is an error that
    /// names it: a modulo here would fetch a real row for a different token.
    pub fn map(&self, raw: usize) -> Result<i64, String> {
        self.ids.get(raw).map(|&id| id as i64).ok_or_else(|| {
            format!(
                "raw token id {raw} is outside the {}-id tokenizer vocabulary; \
                 the Engram map is a table, not a modulo",
                self.len()
            )
        })
    }

    /// The number of raw ids the table covers.
    pub fn len(&self) -> usize {
        self.ids.len()
    }
}

/// The committed table (`models/dsv41f/b200x8/data/engram-token-map.u32le`), embedded so the
/// binary does not depend on the source tree it was built from.
const EMBEDDED_TABLE: &[u8] = include_bytes!("../../data/engram-token-map.u32le");

/// The table path: `DS41F_ENGRAM_TOKEN_MAP` when set, otherwise the committed artefact in
/// the source tree (tests and tools; the engine itself falls back to [`EMBEDDED_TABLE`]).
pub fn default_path() -> PathBuf {
    if let Some(path) = std::env::var_os("DS41F_ENGRAM_TOKEN_MAP") {
        return PathBuf::from(path);
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../data/engram-token-map.u32le")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The strong check: entries the reference run itself captured. The pairs
    /// are the `first16` block of
    /// `.b200-out/compressed-engram/scalars.json` on the B200 node (raw ->
    /// compressed, for the 512-token prompt it ran), plus the ends of both
    /// vocabularies.
    ///
    /// The table itself was byte-compared against the same run's
    /// `compressed-lookup-129280.i32` when it was generated; this test keeps a
    /// committed copy of the check in the tree, so deleting or mangling the
    /// artefact fails here rather than on the device.
    #[test]
    fn the_embedded_table_is_the_committed_file() {
        let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("../data/engram-token-map.u32le");
        assert_eq!(std::fs::read(file).expect("the committed table"), EMBEDDED_TABLE);
    }

    #[test]
    fn the_committed_map_matches_the_reference_capture() {
        let map = TokenMap::load().expect("the committed Engram token map");
        assert_eq!(map.len(), RAW_VOCAB);
        let captured: [(usize, i64); 21] = [
            (0, 0),
            (1, 1),
            (2, 2),
            (3, 3),
            (4, 4),
            (1000, 604),
            (22761, 17992),
            (44522, 6006),
            (66283, 11261),
            (88044, 4973),
            (109805, 83898),
            (12566, 10190),
            (34327, 26838),
            (56088, 43185),
            (77849, 59606),
            (99610, 76102),
            (2371, 2021),
            (24132, 19057),
            (45893, 35567),
            (67654, 51930),
            (89415, 68436),
        ];
        for (raw, compressed) in captured {
            assert_eq!(map.map(raw).unwrap(), compressed, "raw id {raw}");
        }
        // The last raw id maps to the last compressed id: the table is onto the
        // compressed vocabulary, not a truncation of it.
        assert_eq!(map.map(RAW_VOCAB - 1).unwrap(), COMPRESSED_VOCAB as i64 - 1);
        // The pad token is id 2 on both sides; the window padding below relies
        // on it.
        assert_eq!(map.map(PAD_TOKEN).unwrap(), PAD_TOKEN as i64);
    }

    /// The map collapses 129,280 raw ids onto exactly 99,092 compressed ids:
    /// every compressed id is reachable, and the collapse is where duplicates
    /// came from. A table of 129,280 distinct values would mean the norm pipeline
    /// never collapsed (the modulo could never produce it), and a smaller image
    /// would mean the generator lost keys.
    #[test]
    fn the_map_is_onto_the_compressed_vocabulary() {
        let map = TokenMap::load().expect("the committed Engram token map");
        let mut seen = vec![false; COMPRESSED_VOCAB];
        for &id in &map.ids {
            seen[id as usize] = true;
        }
        assert_eq!(seen.iter().filter(|hit| **hit).count(), COMPRESSED_VOCAB);
        // The first 67 raw ids map to themselves; the first collapse follows.
        assert_eq!(map.map(66).unwrap(), 66);
        assert_ne!(map.map(67).unwrap(), 67);
    }

    /// A raw id outside the table is an error that names the id, never a wrap.
    #[test]
    fn a_raw_id_outside_the_table_is_an_error_by_name() {
        let map = TokenMap::load().expect("the committed Engram token map");
        for raw in [RAW_VOCAB, RAW_VOCAB + 7, usize::MAX] {
            let err = map.map(raw).unwrap_err();
            assert!(err.contains(&raw.to_string()), "{err}");
            assert!(err.contains("not a modulo"), "{err}");
        }
    }

    /// A table that is not the committed artefact is refused, not truncated: a
    /// short read, an entry past the compressed vocabulary, or a moved pad id
    /// each names what is wrong.
    #[test]
    fn a_malformed_table_is_refused() {
        let map = TokenMap::load().expect("the committed Engram token map");
        let good = &map.ids;

        let short = TokenMap::from_bytes(&[0u8; 8]).unwrap_err();
        assert!(short.contains("517120"), "{short}");

        let mut out_of_range = good.to_vec();
        out_of_range[7] = COMPRESSED_VOCAB as u32;
        let bad = TokenMap::from_bytes(&encode(&out_of_range)).unwrap_err();
        assert!(bad.contains("entry 7"), "{bad}");

        let mut moved_pad = good.to_vec();
        moved_pad[PAD_TOKEN] = 3;
        let bad = TokenMap::from_bytes(&encode(&moved_pad)).unwrap_err();
        assert!(bad.contains("pad token 2 maps to 3"), "{bad}");
    }

    /// The missing artefact is named at the path it was looked for.
    #[test]
    fn a_missing_table_is_an_error_naming_the_path() {
        let path = Path::new("/nonexistent/dsv41f/engram-token-map.u32le");
        let err = TokenMap::from_path(path).unwrap_err();
        assert!(err.contains("engram-token-map.u32le"), "{err}");
        assert!(err.contains("/nonexistent/"), "{err}");
    }

    fn encode(ids: &[u32]) -> Vec<u8> {
        ids.iter().flat_map(|id| id.to_le_bytes()).collect()
    }
}
