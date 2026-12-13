//! DiT weights from the native safetensors checkpoint.
//!
//! The assembler, the folds and the shape checks live in [`crate::dit::assembly`]; this
//! module is the native carrier's entry point. The native checkpoint stores
//! `attn.qkv_proj` in the forward's own `[Q|K|V]` row order (measured on the real
//! checkpoint: raw-vs-artifact cosine 0.014, raw-vs-folded-artifact 0.997), so the
//! artifact's grouped-row fold must NOT run here. The synthetic fixture writes its
//! shard in that native order, so the difference cannot hide: the fold-off arm is
//! asserted below to be a real byte-level change.

use crate::dit::assembly::{dit_weights_from_store, LoadOptions};
use crate::dit::forward::DitWeights;
use crate::dit::DitArch;
use crate::safetensors_sharded::ShardedStore;

/// Assemble every DiT tensor from the native checkpoint's shard set.
///
/// The native qkv rows are already in the forward's `[Q|K|V]` order, so the grouped-row
/// fold is skipped; every other assembly rule is shared.
pub fn dit_weights_from_safetensors(
    store: &ShardedStore,
    arch: &DitArch,
) -> Result<DitWeights, String> {
    dit_weights_from_store(
        store,
        arch,
        LoadOptions {
            skip_qkv_reorder: true,
            ..LoadOptions::default()
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dit::assembly::field_dump;
    use crate::dit::st_fixture::{fixture_tensors, write_store};
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    /// A throwaway directory under the system temp root.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let at = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("mxh3-st-dit-{}-{at}-{tag}", std::process::id()));
            fs::create_dir_all(&path).expect("temp dir");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// The shard set assembles exactly the enumerated table.
    ///
    /// The fixture's values are carrier-independent, so any difference here is the
    /// loader's: a missed tensor, a fold that should not run, or a shape read the wrong
    /// way round.
    #[test]
    fn the_native_shards_assemble_the_enumerated_table() {
        let arch = DitArch::reduced();
        let dir = TempDir::new("same-table");
        write_store(dir.path(), &arch, None).expect("write store");
        let store = ShardedStore::open(dir.path()).expect("open store");
        let weights = dit_weights_from_safetensors(&store, &arch).expect("assemble");

        let fixture: BTreeMap<String, Vec<f32>> = fixture_tensors(&arch, None)
            .into_iter()
            .map(|tensor| (tensor.name, tensor.values))
            .collect();
        let dumped = field_dump(&weights);
        assert_eq!(dumped.len(), fixture.len());
        for (name, values) in &dumped {
            let expected = fixture
                .get(name)
                .unwrap_or_else(|| panic!("{name} is not in the fixture"));
            assert_eq!(
                values, expected,
                "{name} differs from the shard bytes the loader read"
            );
        }
    }

    /// The grouped-row fold is the artifact's rule, not the native checkpoint's: applying
    /// it anyway MOVES the qkv bytes. This is the S6 finding encoded as a gate.
    #[test]
    fn the_grouped_qkv_fold_must_not_run_on_native_rows() {
        let arch = DitArch::reduced();
        let dir = TempDir::new("fold");
        write_store(dir.path(), &arch, None).expect("write store");
        let store = ShardedStore::open(dir.path()).expect("open store");
        let native = dit_weights_from_safetensors(&store, &arch).expect("native order");
        let folded =
            dit_weights_from_store(&store, &arch, LoadOptions::default()).expect("grouped fold");
        assert_ne!(
            native.blocks[0].attn.qkv_proj.weight, folded.blocks[0].attn.qkv_proj.weight,
            "reordering already-native [Q|K|V] rows must move bytes"
        );
    }

    /// A missing tensor is refused BY NAME, and the name is the tensor's.
    #[test]
    fn a_missing_tensor_is_refused_by_name() {
        let arch = DitArch::reduced();
        let dir = TempDir::new("missing");
        write_store(dir.path(), &arch, Some("missing")).expect("write store");
        let store = ShardedStore::open(dir.path()).expect("open store");
        let error = dit_weights_from_safetensors(&store, &arch).unwrap_err();
        assert!(error.contains("rope.inv_freq"), "{error}");
    }

    /// A short qkv is refused BY NAME rather than assembled as a smaller tensor.
    #[test]
    fn a_short_qkv_is_refused_by_name() {
        let arch = DitArch::reduced();
        let dir = TempDir::new("bad-shape");
        write_store(dir.path(), &arch, Some("bad-shape")).expect("write store");
        let store = ShardedStore::open(dir.path()).expect("open store");
        let error = dit_weights_from_safetensors(&store, &arch).unwrap_err();
        assert!(error.contains("qkv_proj"), "{error}");
    }

    /// The dump covers exactly the enumerated tensors, once each, in order.
    #[test]
    fn the_dump_is_the_enumeration_order() {
        let arch = DitArch::reduced();
        let dir = TempDir::new("order");
        write_store(dir.path(), &arch, None).expect("write store");
        let store = ShardedStore::open(dir.path()).expect("open store");
        let weights = dit_weights_from_safetensors(&store, &arch).expect("assemble");
        let dumped: Vec<String> = field_dump(&weights).into_iter().map(|(n, _)| n).collect();
        let enumerated: Vec<String> = crate::dit::tensors::enumerate_dit_tensors(&arch, 0)
            .into_iter()
            .map(|spec| spec.name)
            .collect();
        assert_eq!(dumped, enumerated);
    }
}
