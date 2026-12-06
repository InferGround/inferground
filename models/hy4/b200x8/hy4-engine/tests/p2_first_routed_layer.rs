//! Hy4's dense MLP is layer 0 only; layers 1..78 are routed. The source line hard-coded
//! its own first routed layer (3) on the capacity path: the expert banks and the layer cycle
//! (`r5_native_moe.rs`), the idle rank's collective (`capacity_nn.rs`), the retained router tensors
//! and their count (`capacity_retained_weights.rs`) and the shared-MLP fork (`r5_native_dense.rs`).
//! With 3, layers 1 and 2 would have run their shared expert alone, an idle rank would have skipped
//! their EP collectives, and the retained set would have missed their routers. Every one of these now
//! names `hy4_contract::FIRST_DENSE`; this test keeps the literal out of those files.

const CONTRACT: &str = include_str!("../src/hy4_contract.rs");
const FILES: [(&str, &str); 5] = [
    ("r5_native_moe.rs", include_str!("../src/r5_native_moe.rs")),
    ("capacity_nn.rs", include_str!("../src/capacity_nn.rs")),
    ("capacity_retained_weights.rs", include_str!("../src/capacity_retained_weights.rs")),
    ("r5_native_dense.rs", include_str!("../src/r5_native_dense.rs")),
    ("capacity_moe_observation.rs", include_str!("../src/capacity_moe_observation.rs")),
];
const SOURCE_LINE: [&str; 9] = [
    "FIRST_LAYER: u16 = 3;", "layer >= 3", "layer == 3", "layer != 3", "layer < 3",
    "(3..78)", "(3..=78)", "{ 475 } else { 465 }", "75 x 2 router",
];

#[test]
fn the_first_routed_layer_is_the_contracts() {
    assert!(CONTRACT.contains("pub const FIRST_DENSE: u16 = 1;"), "Hy4 routes from layer 1");
    assert!(FILES[0].1.contains("const FIRST_LAYER: u16 = crate::hy4_contract::FIRST_DENSE;"));
    for (name, text) in FILES {
        for literal in SOURCE_LINE {
            assert!(!text.contains(literal), "{name} still carries the source line's first routed layer: {literal}");
        }
    }
}

#[test]
fn the_retained_count_follows_the_routed_layers() {
    // 78 layers x 4 norms + 77 routed layers x 2 router tensors + 3 globals; MTP adds 4 + 2 + 4.
    let (layers, first) = (78usize, 1usize);
    let plain = layers * 4 + (layers - first) * 2 + 3;
    assert_eq!(plain, 469);
    assert!(FILES[2].1.contains(&format!("{{ {} }} else {{ {plain} }}", plain + 4 + 2 + 4)));
}
