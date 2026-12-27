//! Real Hy4-flash checkpoint integration test (CPU-only, reads config/index/small tensors only).
//! Runs when `HY4F_WEIGHTS_DIR` points to an unpacked `Hy4-flash-FP8` checkpoint directory.

use std::path::PathBuf;

use hy4f_engine::{attention_sinks, engram_resident, hy4f_contract, ihc_weights, indexpool, swa_ring};
use hy4f_kernels::engram_hash::EngramHasher;

#[test]
fn real_checkpoint_config_ihc_sinks_and_engram_small_weights_load_cleanly() {
    let Some(dir) = std::env::var_os("HY4F_WEIGHTS_DIR") else {
        eprintln!("HY4F_WEIGHTS_DIR unset: skipping real checkpoint loader check");
        return;
    };
    let dir = PathBuf::from(dir);

    // 1. Official config.json sha256 + full 42L Hy4f contract.
    let raw_cfg = std::fs::read(dir.join("config.json")).expect("read config.json");
    let cfg = hy4f_contract::check_config_bytes(&raw_cfg).expect("hy4f_contract::check_config_bytes");
    assert_eq!(cfg.num_hidden_layers, 42);
    assert_eq!(cfg.full_layers(), hy4f_contract::FULL_LAYERS.to_vec());

    // 2. All 255 F32 iHC tensors (42 layers x 2 pre sets + hc_head).
    let ihc = ihc_weights::load(&dir).expect("ihc_weights::load");
    assert_eq!(ihc.pre_fn_all().len(), 42 * 2 * 8 * 12_288);
    assert_eq!(ihc.head().hc_fn.len(), 4 * 12_288);

    // 3. All 42 trunk + 5 DFly2 attention sink rows (DSA 32H, SWA 64H, DFly2 32H).
    let sinks = attention_sinks::load_with_dfly(&dir).expect("attention_sinks::load_with_dfly");
    assert_eq!(sinks.len(), 47 * attention_sinks::HEADS);

    // 4. All 4 Engram layers' small weights + shared lookup_table[120818] + EngramHasher.
    let (lookup_table, engram_layers) =
        engram_resident::load_small_weights(&dir).expect("engram_resident::load_small_weights");
    assert_eq!(engram_layers.len(), 4);
    let hasher = EngramHasher::new(lookup_table).expect("EngramHasher::new");
    let flat = hasher.hash_token(0, 42, Some(10), Some(20));
    assert!(flat.iter().all(|&idx| idx >= 0 && (idx as usize) < 164_994_380));

    // 5. All 117 DFly2 tensors + BF16 *_scale_inv + post_proj_norm + block_size=6 config.
    let dfly_count =
        hy4f_engine::forward_device::check_dfly_checkpoint(&dir)
            .expect("capacity_dfly_weights::check_dfly_checkpoint");
    assert_eq!(dfly_count, 117);

    // 6. All 2,199 checkpoint tensors classify cleanly with ZERO Unknown entries.
    let index = hy4f_engine::weights::safetensors::load_index(&dir.join("model.safetensors.index.json"))
        .expect("load model.safetensors.index.json");
    assert_eq!(index.weight_map.len(), hy4f_engine::weights::registry::EXPECTED_INDEX_ENTRIES);
    let mut skipped = 0usize;
    let mut scales = 0usize;
    let mut trunk_weights = 0usize;
    let mut unknown = Vec::new();
    for name in index.weight_map.keys() {
        if hy4f_engine::weights::registry::skipped_family(name) {
            skipped += 1;
        } else if hy4f_engine::weights::registry::is_scale_name(name) {
            scales += 1;
        } else {
            trunk_weights += 1;
            let role = hy4f_engine::weights::registry::classify(name);
            if matches!(role, hy4f_engine::weights::registry::TensorRole::Unknown(_)) {
                unknown.push(name.clone());
            }
        }
    }
    assert!(unknown.is_empty(), "unclassified checkpoint tensors: {unknown:?}");
    assert_eq!(skipped, hy4f_engine::weights::registry::EXPECTED_SKIPPED_ENTRIES);
    assert_eq!(scales + trunk_weights, hy4f_engine::weights::registry::EXPECTED_TOTAL_TENSORS);

    // 7. Sanity check 1M IndexPool + SWA ring memory budgets.
    assert!(indexpool::IndexPoolAllocator::device_bytes(4096) < (420 << 20));
    assert!(swa_ring::SwaRingAllocator::device_bytes_fp8(1) < (10 << 20));
}
