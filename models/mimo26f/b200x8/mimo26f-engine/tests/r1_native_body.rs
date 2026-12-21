//! Ordinary logits execute the configured trunk, with a separate final head.
use mimo26f_engine::forward_device::{ComputeMode, ForwardDeviceConfig, ForwardTransferPlan};
use mimo26f_engine::resident::ResidencyPlan;
mod common;

#[test]
fn ordinary_boundary_excludes_appended_body_but_retains_final_logits_policy() {
    let (dir, model) = common::loaded("r1-native-body", common::Variant::Ok);
    let plan = ResidencyPlan::build(model.plan()).unwrap();
    // Inject the trunk boundary before this real fixture's last body. This
    // tests the exact N versus N+1 schedule decision, without pretending that
    // the fixture's four MTP marker tensors form a runnable decoder body.
    let layers = model.config().num_hidden_layers as u16 - 1;
    assert!(plan.layers.iter().any(|layer| layer.layer == layers));
    let mut cfg = ForwardDeviceConfig::for_plan(&plan);
    cfg.layers = layers;
    cfg.compute = ComputeMode::Device;
    cfg.mtp_head = false;
    let native = ForwardTransferPlan::derive(&plan, &cfg).unwrap();
    assert_eq!(native.layers.len(), layers as usize);
    assert!(native.layers.iter().all(|layer| layer.layer < layers));
    assert!(cfg.compute.runs_head());
    assert!(native.global.iter().any(|step| step.name == "lm_head.weight"));
    assert!(native.global.iter().any(|step| step.name == "model.norm.weight"));
    // Constructive known-bad ordinary schedule: adding the appended body does
    // not turn final logits on; it adds a full layer before the existing head.
    cfg.mtp_head = true;
    let legacy = ForwardTransferPlan::derive(&plan, &cfg).unwrap();
    assert_eq!(legacy.layers.len(), layers as usize + 1);
    assert!(legacy.layers.iter().any(|layer| layer.layer == layers));
    assert_eq!(legacy.global, native.global);
    assert!(cfg.compute.runs_head());
    std::fs::remove_dir_all(dir).unwrap();
}
