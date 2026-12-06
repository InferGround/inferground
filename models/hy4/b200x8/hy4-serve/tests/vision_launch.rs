//! P6 startup of the served launch (`plan_launch`, no process started): with `[scheduler] vision`
//! on, the vit kernel group and the checkpoint's image path are required and each missing or
//! wrong part is refused by name; with it off, nothing of the vision tower is required or read.
//! CPU only: the stand-in vit group's library is never opened.

mod vision_fixtures;

use std::path::{Path, PathBuf};

use inferground_backend::{CacheSpec, LaunchSpec, ModelBackend, WeightsInfo};
use hy4_serve::{plan_launch, Backend, Plan, STAGE_MANIFEST_KEY, VISION_KEY};
use serde_json::{json, Value};
use vision_fixtures::{scratch, stage_manifest, text_checkpoint, vision_checkpoint, vit_group};

/// What the binary hands `launch` for `checkpoint` with the stage manifest `manifest` (written into
/// `dir`): the profile's scheduler defaults, the reserved key it always sets, then `sched`.
fn launch_spec(dir: &Path, checkpoint: &Path, manifest: &Value, sched: Value) -> LaunchSpec {
    let path = dir.join("stage.json");
    std::fs::write(&path, serde_json::to_vec(manifest).unwrap()).unwrap();
    let weights = WeightsInfo::open(checkpoint).unwrap();
    let profile = Backend::profile(&weights).unwrap();
    let mut table = profile.sched_defaults.clone();
    table.insert(inferground_backend::GRAMMAR_MASK_THREADS_KEY.into(), 8.into());
    table.insert(STAGE_MANIFEST_KEY.into(), json!(path));
    table.extend(sched.as_object().unwrap().clone());
    let (max_queued_requests, max_model_len) = (profile.default_max_queued_requests, profile.max_model_len);
    LaunchSpec {
        weights,
        profile,
        artifacts_dir: PathBuf::new(),
        sched: table,
        max_model_len,
        max_queued_requests,
        cache: CacheSpec::default(),
        worker_exe: PathBuf::from("/opt/inferground/inferground"),
    }
}

fn plan(dir: &Path, spec: &LaunchSpec) -> anyhow::Result<Plan> {
    plan_launch(spec, &"0".repeat(32), &dir.join("run"), Path::new("/dev/shm/hy4-serve-vision-test"), &[])
}

/// `service.vision` and `service.vision_kernels` of every rank configuration (all eight agree).
fn vision_of(plan: &Plan) -> (Value, Value) {
    let mut seen = Vec::new();
    for (_, bytes) in &plan.prepared.configs {
        let config: Value = serde_json::from_slice(bytes).unwrap();
        let service = &config["service"];
        seen.push((service["vision"].clone(), service.get("vision_kernels").cloned().unwrap_or(Value::Null)));
    }
    assert_eq!(seen.len(), 8);
    assert!(seen.windows(2).all(|w| w[0] == w[1]), "{seen:?}");
    seen.remove(0)
}

fn refusal(dir: &Path, spec: &LaunchSpec) -> String {
    match plan(dir, spec) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("started"),
    }
}

/// What every refusal of a launch with image input on says to do.
const FIX: &str = "build the vit group with ./build.sh (native build), or set [scheduler] vision = false";

#[test]
fn image_input_on_starts_with_the_vit_group_and_the_checkpoint_s_image_path() {
    let dir = scratch("launch-on");
    let checkpoint = vision_checkpoint(&dir.join("checkpoint"));
    let vit = vit_group(&dir.join("vit"));
    // The default: on.
    let spec = launch_spec(&dir, &checkpoint, &stage_manifest(&checkpoint, Some(&vit)), json!({}));
    assert_eq!(spec.sched[VISION_KEY], json!(true));
    let plan = plan(&dir, &spec).unwrap();
    assert!(plan.defaults.vision && plan.capabilities.vision);
    assert_eq!(plan.layout.vit.as_deref(), Some(vit.as_path()));
    assert_eq!(vision_of(&plan), (json!(true), json!(vit)));
    // Said explicitly, the same.
    let spec = launch_spec(&dir, &checkpoint, &stage_manifest(&checkpoint, Some(&vit)), json!({VISION_KEY: true}));
    assert_eq!(vision_of(&plan_with(&dir, &spec)), (json!(true), json!(vit)));
}

fn plan_with(dir: &Path, spec: &LaunchSpec) -> Plan {
    plan(dir, spec).unwrap()
}

#[test]
fn image_input_on_refuses_a_missing_or_wrong_part_by_name() {
    let dir = scratch("launch-refused");
    let checkpoint = vision_checkpoint(&dir.join("checkpoint"));
    let vit = vit_group(&dir.join("vit"));
    // A stage manifest without a vit group.
    let e = refusal(&dir, &launch_spec(&dir, &checkpoint, &stage_manifest(&checkpoint, None), json!({})));
    assert_eq!(e, format!("Hy4 image input is on ([scheduler] vision = true), but the stage manifest names no vit kernel group (artifacts.vit): {FIX}"));
    assert_eq!(FIX, hy4_engine::serve_launch::VISION_FIX);
    // A vit group that is not installed.
    let missing = dir.join("not-installed").join("vit");
    let e = refusal(&dir, &launch_spec(&dir, &checkpoint, &stage_manifest(&checkpoint, Some(&missing)), json!({})));
    assert_eq!(
        e,
        format!("Hy4 image input is on ([scheduler] vision = true), but the kernel group vit is not installed ({}): {FIX}", missing.display())
    );
    // A vit group the vision tower's own check refuses (here: the library is not the one its
    // build record describes), named with the check's reason.
    let other = vit_group(&dir.join("vit-other-library"));
    std::fs::write(other.join("libhy4_vit.so"), b"other bytes").unwrap();
    let e = refusal(&dir, &launch_spec(&dir, &checkpoint, &stage_manifest(&checkpoint, Some(&other)), json!({})));
    assert!(e.starts_with(&format!("Hy4 kernel group vit ({}): ", other.display())) && e.ends_with(FIX), "{e}");
    assert!(e.contains("libhy4_vit.so is not the library its record libhy4_vit.so.json describes"), "{e}");
    // A checkpoint without the image path: hy4-serve's text-only view.
    let text = text_checkpoint();
    let e = refusal(&dir, &launch_spec(&dir, &text, &stage_manifest(&text, Some(&vit)), json!({})));
    assert!(e.starts_with(&format!("hy4 checkpoint {}: image input: ", text.display())), "{e}");
    assert!(e.contains("processor_config.json"), "{e}");
    // A checkpoint whose processor disagrees with its vision config.
    let patch = vision_checkpoint(&dir.join("checkpoint-patch-14"));
    let path = patch.join("processor_config.json");
    let mut processor: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    processor["image_processor"]["patch_size"] = json!(14);
    std::fs::write(&path, serde_json::to_vec(&processor).unwrap()).unwrap();
    let e = refusal(&dir, &launch_spec(&dir, &patch, &stage_manifest(&patch, Some(&vit)), json!({})));
    assert!(e.contains("processor_config.json: image_processor patch_size 14 disagrees with config.json vision_config.patch_size 16"), "{e}");
    // A checkpoint whose index lacks a vision tower tensor.
    let short = vision_checkpoint(&dir.join("checkpoint-without-newline"));
    let path = short.join("model.safetensors.index.json");
    let mut index: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    index["weight_map"].as_object_mut().unwrap().remove("vit.perceive.image_newline");
    std::fs::write(&path, serde_json::to_vec(&index).unwrap()).unwrap();
    let e = refusal(&dir, &launch_spec(&dir, &short, &stage_manifest(&short, Some(&vit)), json!({})));
    assert!(e.contains("vision tower tensor vit.perceive.image_newline missing"), "{e}");
}

#[test]
fn image_input_off_requires_and_reads_nothing_of_the_vision_tower() {
    let dir = scratch("launch-off");
    let text = text_checkpoint();
    // No vit group, a checkpoint without the image path: starts, every rank text only.
    let spec = launch_spec(&dir, &text, &stage_manifest(&text, None), json!({VISION_KEY: false}));
    let plan = plan(&dir, &spec).unwrap();
    assert!(!plan.defaults.vision && !plan.capabilities.vision);
    assert_eq!(vision_of(&plan), (json!(false), Value::Null));
    // A vit group the stage names but that does not exist is not looked at either.
    let missing = dir.join("not-installed").join("vit");
    let spec = launch_spec(&dir, &text, &stage_manifest(&text, Some(&missing)), json!({VISION_KEY: false}));
    assert_eq!(vision_of(&plan_with(&dir, &spec)), (json!(false), Value::Null));
    // The switch takes only a boolean, before anything is read.
    for bad in [json!("off"), json!(0)] {
        let spec = launch_spec(&dir, &text, &stage_manifest(&text, None), json!({VISION_KEY: bad.clone()}));
        assert_eq!(refusal(&dir, &spec), "vision must be a boolean", "{bad}");
        assert_eq!(Backend::validate_config(&spec.sched), Err("vision must be a boolean".to_owned()), "{bad}");
    }
}

/// The stage E launch as the leases render it (image input on refuses without
/// the vit group on every path, no text-only fallback): the `[scheduler]` table of E0's template
/// rendered by `p3_e2_lease.py render` (as JSON, `HY4_E2_SCHED_JSON`), over the profile's
/// defaults as the binary overlays it, with the served checkpoint (`HY4_E2_CHECKPOINT`) and the
/// stage manifest the table names (no vit group). As rendered (no `vision` key: on by default)
/// the launch is refused naming `artifacts.vit` and the fix; with `vision = false` added it plans
/// text only on every rank, and the backend advertises no image input. Reads only metadata (the
/// checkpoint's JSON files, the manifest); starts nothing.
#[test]
#[ignore = "needs HY4_E2_SCHED_JSON (the rendered [scheduler] table) and HY4_E2_CHECKPOINT"]
fn the_rendered_stage_e_config_refuses_with_vision_on_and_plans_text_only_with_it_off() {
    let sched: Value = serde_json::from_slice(&std::fs::read(std::env::var_os("HY4_E2_SCHED_JSON").unwrap()).unwrap()).unwrap();
    let checkpoint = PathBuf::from(std::env::var_os("HY4_E2_CHECKPOINT").unwrap());
    let manifest_path = sched[STAGE_MANIFEST_KEY].as_str().expect("the rendered table names a stage manifest");
    let manifest: Value = serde_json::from_slice(&std::fs::read(manifest_path).unwrap()).unwrap();
    assert!(manifest["artifacts"].get("vit").is_none(), "the stage E manifest names no vit group");
    assert!(sched.get(VISION_KEY).is_none(), "the rendered template has no vision key");
    let dir = scratch("stage-e-rendered");
    let spec = launch_spec(&dir, &checkpoint, &manifest, sched.clone());
    assert_eq!(spec.sched[STAGE_MANIFEST_KEY], json!(manifest_path));
    assert_eq!(spec.sched[VISION_KEY], json!(true), "on by default");
    let e = refusal(&dir, &spec);
    println!("as rendered: {e}");
    assert_eq!(e, format!("Hy4 image input is on ([scheduler] vision = true), but the stage manifest names no vit kernel group (artifacts.vit): {FIX}"));
    let mut off = sched;
    off[VISION_KEY] = json!(false);
    let plan = plan_with(&dir, &launch_spec(&dir, &checkpoint, &manifest, off));
    assert!(!plan.defaults.vision && !plan.capabilities.vision);
    assert_eq!(vision_of(&plan), (json!(false), Value::Null));
    println!("with vision = false: planned, every rank service.vision = false, capabilities.vision = false");
}
