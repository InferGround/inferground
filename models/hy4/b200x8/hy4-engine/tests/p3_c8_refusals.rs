//! C8: the derived line's single-residual host forward never runs a Hy4
//! configuration. A configuration that enables the iHC (Hy4's 4 residual streams and its output
//! gate) is refused by name where the host forward resolves its shapes; the same fixture without
//! the key still resolves (the host tests keep their single-residual fixture).
//! English-only code (gate: scripts/check-code-english.sh).

mod common;

use common::{write_checkpoint, Variant};
use hy4_engine::forward::ForwardShape;
use hy4_engine::Model;

#[test]
fn the_host_forward_refuses_a_configuration_with_the_ihc() {
    let dir = write_checkpoint("c8-ihc", Variant::Ok);
    let model = Model::try_load(dir.to_str().unwrap()).expect("fixture must load");
    ForwardShape::resolve(&model).expect("the single-residual fixture resolves");

    let config = dir.join("config.json");
    let mut value: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&config).unwrap()).unwrap();
    value["enable_ihc"] = serde_json::json!(true);
    std::fs::write(&config, serde_json::to_vec(&value).unwrap()).unwrap();
    let model = Model::try_load(dir.to_str().unwrap()).expect("fixture must load");
    let err = ForwardShape::resolve(&model).unwrap_err().to_string();
    assert!(err.contains("iHC") && err.contains("capacity path"), "{err}");
}
