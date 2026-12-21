//! CPU-only negative gates for resource lifetime and fail-stop behavior.
mod common;

use common::{loaded, Variant};
use mimo26f_engine::forward_device::{
    ComputeMode, EagerForwardDevice, ForwardDeviceConfig, ShapeIndex, ZeroHostBytes,
};
use mimo26f_engine::resident::{ResidencyPlan, WeightArena};
use mimo26f_kernels::host::DeviceBuf;

fn driver(name: &str, transfer: bool) -> EagerForwardDevice {
    let (_dir, model) = loaded(name, Variant::Ok);
    let plan = ResidencyPlan::build(model.plan()).unwrap();
    let shapes = ShapeIndex::from_load_plan(model.plan()).unwrap();
    let mut cfg = ForwardDeviceConfig::for_plan(&plan);
    cfg.async_copy = false;
    if transfer {
        cfg.compute = ComputeMode::transfer_only("CPU resource lifetime gate").unwrap();
    }
    let resident =
        WeightArena::attach(DeviceBuf::alloc_pinned(plan.resident_arena_bytes as usize).unwrap());
    let streamed = WeightArena::attach(
        DeviceBuf::alloc_pinned(cfg.streamed_arena_need(&plan) as usize).unwrap(),
    );
    EagerForwardDevice::attach(plan, shapes, cfg, resident, streamed).unwrap()
}

#[test]
fn policy_freezes_after_execution_and_refuses_source_reload() {
    if !mimo26f_kernels::is_stub_build() {
        return;
    }
    let mut fwd = driver("r2-policy-freeze", true);
    fwd.set_r2_weight_view_budget(2 << 30).unwrap();
    let mut src = ZeroHostBytes;
    fwd.cold_start(&mut src).unwrap();
    fwd.run(&mut src, None).unwrap();
    assert!(fwd.set_r2_weight_view_budget(0).is_err());
    assert!(fwd
        .cold_start(&mut src)
        .unwrap_err()
        .to_string()
        .contains("R2 refuses"));
    assert_eq!(fwd.r2_resource_metrics()["poisoned"], false);
}

#[test]
fn source_exposure_cannot_leave_a_valid_converted_cache() {
    if !mimo26f_kernels::is_stub_build() {
        return;
    }
    let mut fwd = driver("r2-policy-exposure", true);
    fwd.set_r2_weight_view_budget(2 << 30).unwrap();
    let _source = fwd.resident_arena();
    assert!(fwd
        .run(&mut ZeroHostBytes, None)
        .unwrap_err()
        .to_string()
        .contains("poisoned"));
    assert!(fwd.set_r2_weight_view_budget(0).is_err());
    let mut other = driver("r2-policy-early-exposure", true);
    let _source = other.resident_arena();
    assert!(other.set_r2_weight_view_budget(2 << 30).is_err());
}

#[test]
fn failed_device_pass_permanently_refuses_reuse() {
    if !mimo26f_kernels::is_stub_build() {
        return;
    }
    let mut fwd = driver("r2-policy-fail-stop", false);
    fwd.set_r2_weight_view_budget(2 << 30).unwrap();
    assert!(fwd.run(&mut ZeroHostBytes, None).is_err());
    assert_eq!(fwd.r2_resource_metrics()["poisoned"], true);
    assert!(fwd
        .run(&mut ZeroHostBytes, None)
        .unwrap_err()
        .to_string()
        .contains("poisoned"));
    assert!(fwd.set_r2_weight_view_budget(0).is_err());
}

#[test]
fn oversized_budget_is_rejected_without_enabling_policy() {
    if !mimo26f_kernels::is_stub_build() {
        return;
    }
    let mut fwd = driver("r2-policy-budget", true);
    assert!(fwd.set_r2_weight_view_budget((4 << 30) + 1).is_err());
    assert_eq!(fwd.r2_resource_metrics()["weight_views"]["budget_bytes"], 0);
}

#[test]
fn history_and_weight_budgets_cannot_exceed_the_combined_cap() {
    if !mimo26f_kernels::is_stub_build() {
        return;
    }
    let mut fwd = driver("r2-total-budget", true);
    fwd.set_r2_weight_view_budget(3 << 30).unwrap();
    assert!(fwd.set_r2_history_budget(2 << 30).is_err());
    fwd.set_r2_weight_view_budget(0).unwrap();
    fwd.set_r2_history_budget(2 << 30).unwrap();
    assert!(fwd.set_r2_weight_view_budget(3 << 30).is_err());
}

#[test]
fn history_preflight_refuses_unsupported_or_unbudgeted_kv_before_allocation() {
    use mimo26f_engine::kv::{KvConfig, KvDtype};
    if !mimo26f_kernels::is_stub_build() {
        return;
    }
    let mut fwd = driver("r2-history-preflight", true);
    fwd.set_r2_history_budget(1).unwrap();
    let mut cfg = KvConfig {
        layers: u32::from(fwd.config().layers),
        full_layers: vec![1],
        block_tokens: 128,
        max_tokens: 128,
        dtype: KvDtype::Fp8E4M3,
    };
    assert!(fwd
        .install_kv_arena(&cfg, 0)
        .unwrap_err()
        .to_string()
        .contains("R2 history requires"));
    cfg.dtype = KvDtype::Bf16;
    assert!(fwd
        .install_kv_arena(&cfg, 0)
        .unwrap_err()
        .to_string()
        .contains("R2 history budget refused"));
    assert!(!fwd.has_kv_arena());
}
