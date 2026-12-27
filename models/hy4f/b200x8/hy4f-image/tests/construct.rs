//! Construction of the hook (`ModelBackend::image_preprocessor`): every check that
//! refuses a checkpoint or profile, each naming the file or value. A refusal is
//! `Some(Err(..))`: the service does not start.

mod common;

use common::{read_json, Weights};
use hy4f_image::{vision_spec, Hy4fImagePreprocessor};
use serde_json::{json, Value};

fn refusal(w: &Weights, name: &str) -> String {
    match w.build(name) {
        Ok(_) => panic!("{name}: accepted"),
        Err(e) => format!("{e:#}"),
    }
}

fn ip(w: &mut Weights) -> &mut Value {
    &mut w.processor["image_processor"]
}

fn vision(w: &mut Weights) -> &mut Value {
    &mut w.config["vision_config"]
}

#[test]
fn the_checkpoint_view_is_accepted_with_its_values() {
    let h = Weights::new().build("construct-ok").unwrap();
    let p = h.params();
    assert_eq!((p.patch_size, p.merge_size, p.temporal_patch_size, p.spatial_patch_size), (16, 2, 1, 1));
    assert_eq!((p.min_pixels, p.max_pixels), (4096, 4_194_304));
    assert_eq!((p.image_mean, p.image_std), ([0.5; 3], [0.5; 3]));
    assert_eq!(p.rescale_factor, 0.00392156862745098);
    assert!(p.use_image_newline_token);
    assert_eq!(p.cat_extra_token, 0);
    assert_eq!(h.limit().limit(), hy4f_image::limit::FifoSemaphore::default_limit());
    assert_eq!(h.buffers().cap(), hy4f_image::POOL_BUFFERS);
    let h = h.with_limit(3);
    assert_eq!((h.limit().limit(), h.buffers().cap()), (3, hy4f_image::POOL_BUFFERS));
}

#[test]
fn a_missing_processor_config_is_named() {
    let mut w = Weights::new();
    w.omit.push("processor_config.json");
    assert!(refusal(&w, "construct-no-processor").contains("the weights directory has no readable processor_config.json"));
}

#[test]
fn a_missing_image_processor_section_is_named() {
    let mut w = Weights::new();
    w.processor = json!({"processor_class": "HYV4VLProcessor"});
    assert!(refusal(&w, "construct-no-section").contains("processor_config.json: image_processor missing"));
}

#[test]
fn a_missing_vision_config_is_named() {
    let mut w = Weights::new();
    w.config.as_object_mut().unwrap().remove("vision_config");
    assert!(refusal(&w, "construct-no-vision-config").contains("config.json: vision_config missing"));
}

#[test]
fn a_patch_size_that_disagrees_with_vision_config_is_named() {
    let mut w = Weights::new();
    ip(&mut w)["patch_size"] = 14.into();
    let e = refusal(&w, "construct-patch");
    assert!(
        e.contains("processor_config.json: image_processor patch_size 14 disagrees with config.json vision_config.patch_size 16"),
        "{e}"
    );
}

#[test]
fn a_merge_size_that_disagrees_with_vision_config_is_named() {
    let mut w = Weights::new();
    ip(&mut w)["merge_size"] = 4.into();
    assert!(refusal(&w, "construct-merge").contains("image_processor spatial_merge_size 4 disagrees with config.json vision_config.spatial_merge_size 2"));
}

#[test]
fn temporal_and_spatial_patch_sizes_that_disagree_are_named() {
    let mut w = Weights::new();
    ip(&mut w)["temporal_patch_size"] = 2.into();
    assert!(refusal(&w, "construct-temporal").contains("temporal_patch_size 2 disagrees with config.json vision_config.temporal_patch_size 1"));
    let mut w = Weights::new();
    ip(&mut w)["spatial_patch_size"] = 2.into();
    assert!(refusal(&w, "construct-spatial").contains("spatial_patch_size 2 disagrees with config.json vision_config.spatial_patch_size 1"));
}

/// Both files agree on a geometry this build is not written for.
#[test]
fn an_agreed_patch_size_other_than_16_is_refused() {
    let mut w = Weights::new();
    ip(&mut w)["patch_size"] = 14.into();
    vision(&mut w)["patch_size"] = 14.into();
    assert!(refusal(&w, "construct-patch-14").contains("config.json: vision_config.patch_size is 14, this build is written for 16"));
}

#[test]
fn pixel_budgets_must_be_positive_and_ordered() {
    let mut w = Weights::new();
    ip(&mut w)["min_pixels"] = 8_000_000.into();
    let e = refusal(&w, "construct-budget");
    assert!(e.contains("image_processor.min_pixels 8000000 and processor_config.json: image_processor.max_pixels 4194304"), "{e}");
    let mut w = Weights::new();
    ip(&mut w)["min_pixels"] = 0.into();
    assert!(refusal(&w, "construct-budget-zero").contains("must be positive and ordered"));
}

#[test]
fn mean_and_std_must_be_three_numbers_and_std_positive() {
    let mut w = Weights::new();
    ip(&mut w)["image_mean"] = json!([0.5, 0.5]);
    assert!(refusal(&w, "construct-mean").contains("processor_config.json: image_processor.image_mean is not a list of 3 numbers"));
    let mut w = Weights::new();
    ip(&mut w)["image_std"] = json!([0.5, 0.0, 0.5]);
    assert!(refusal(&w, "construct-std").contains("processor_config.json: image_processor.image_std [0.5, 0.0, 0.5] must be positive"));
}

#[test]
fn the_rescale_factor_must_be_positive() {
    let mut w = Weights::new();
    ip(&mut w)["rescale_factor"] = json!(0.0);
    assert!(refusal(&w, "construct-rescale").contains("processor_config.json: image_processor.rescale_factor 0 must be positive"));
}

#[test]
fn a_resample_other_than_bicubic_or_lanczos_is_refused() {
    let mut w = Weights::new();
    ip(&mut w)["resample"] = 2.into();
    assert!(refusal(&w, "construct-resample").contains("processor_config.json: image_processor.resample is 2"));
}

#[test]
fn a_skipped_step_is_refused() {
    let mut w = Weights::new();
    ip(&mut w)["do_normalize"] = false.into();
    assert!(refusal(&w, "construct-normalize").contains("processor_config.json: image_processor.do_normalize is false"));
}

#[test]
fn no_newline_column_is_refused() {
    let mut w = Weights::new();
    vision(&mut w)["use_image_newline_token"] = false.into();
    assert!(refusal(&w, "construct-newline").contains("config.json: vision_config.use_image_newline_token is false"));
}

#[test]
fn an_extra_token_is_refused() {
    let mut w = Weights::new();
    vision(&mut w)["cat_extra_token"] = 1.into();
    assert!(refusal(&w, "construct-extra").contains("config.json: vision_config.cat_extra_token is 1"));
}

#[test]
fn another_projector_is_refused() {
    let mut w = Weights::new();
    vision(&mut w)["projector_type"] = "mlp".into();
    assert!(refusal(&w, "construct-projector").contains("config.json: vision_config.projector_type is Some(\"mlp\")"));
}

#[test]
fn a_2d_rope_is_refused() {
    let mut w = Weights::new();
    vision(&mut w)["use_2d_rope"] = true.into();
    assert!(refusal(&w, "construct-rope").contains("config.json: vision_config.use_2d_rope is true"));
}

#[test]
fn image_token_ids_must_be_the_builds() {
    let mut w = Weights::new();
    w.config["image_token_id"] = 7.into();
    assert!(refusal(&w, "construct-pad-id").contains("config.json: image_token_id is 7, this build uses 120120"));
    let mut w = Weights::new();
    w.config.as_object_mut().unwrap().remove("image_newline_token_id");
    assert!(refusal(&w, "construct-newline-id").contains("config.json: image_newline_token_id missing"));
}

#[test]
fn a_vision_tower_tensor_missing_from_the_index_is_named() {
    let mut w = Weights::new();
    w.index["weight_map"].as_object_mut().unwrap().remove("vit.layers.17.self_attn.v_proj.bias");
    assert!(refusal(&w, "construct-vit-missing")
        .contains("model.safetensors.index.json: vision tower tensor vit.layers.17.self_attn.v_proj.bias missing"));
}

#[test]
fn an_unknown_vision_tower_tensor_is_named() {
    let mut w = Weights::new();
    w.index["weight_map"]["vit.extra_mlp.weight"] = "model-00001-of-00002.safetensors".into();
    assert!(refusal(&w, "construct-vit-extra").contains("vision tower tensor vit.extra_mlp.weight is not one this build loads"));
}

#[test]
fn a_wrong_shape_or_dtype_in_a_shard_header_is_named() {
    let mut w = Weights::new();
    let shard = w.index["weight_map"]["vit.perceive.image_newline"].as_str().unwrap().to_owned();
    w.headers.get_mut(&shard).unwrap()["vit.perceive.image_newline"]["shape"] = json!([1152]);
    let e = refusal(&w, "construct-vit-shape");
    assert!(e.contains(&format!("{shard}: vit.perceive.image_newline has shape [1152], expected [3072]")), "{e}");
    let mut w = Weights::new();
    let shard = w.index["weight_map"]["vit.layers.0.input_layernorm.weight"].as_str().unwrap().to_owned();
    w.headers.get_mut(&shard).unwrap()["vit.layers.0.input_layernorm.weight"]["dtype"] = "F8_E4M3".into();
    assert!(refusal(&w, "construct-vit-dtype").contains(&format!("{shard}: vit.layers.0.input_layernorm.weight is F8_E4M3, expected BF16")));
}

#[test]
fn a_missing_shard_is_named() {
    let mut w = Weights::new();
    w.omit.push("model-00002-of-00002.safetensors");
    assert!(refusal(&w, "construct-shard").contains("the weights directory has no readable model-00002-of-00002.safetensors"));
}

#[test]
fn the_profile_must_declare_hy4fs_vision() {
    let w = Weights::new();
    let dir = w.write("construct-profile");
    let e = |v: Option<&inferground_backend::VisionSpec>| match Hy4fImagePreprocessor::from_dir(v, &dir, &w.config) {
        Ok(_) => panic!("accepted"),
        Err(e) => format!("{e:#}"),
    };
    assert!(e(None).contains("the hy4f profile has no vision section"));
    let mut v = vision_spec();
    v.image_token_id = 7;
    assert!(e(Some(&v)).contains("profile.vision.image_token_id is 7, config.json image_token_id is 120120"));
    let mut v = vision_spec();
    v.params["image_end_token_id"] = 1.into();
    assert!(e(Some(&v)).contains("profile.vision.params.image_end_token_id is 1"));
    let mut v = vision_spec();
    v.params["max_images_per_prompt"] = 2.into();
    assert!(e(Some(&v)).contains("profile.vision.params.max_images_per_prompt must be 1..=1"));
}

/// hy4f's profile vision: the pad as the image token, start and end in the params.
#[test]
fn the_vision_spec_is_hy4fs() {
    let v = vision_spec();
    assert_eq!((v.processor.as_str(), v.image_token_id), ("HYV4VLImageProcessor", 120120));
    assert_eq!(v.params, json!({"max_images_per_prompt": 1, "image_start_token_id": 120118, "image_end_token_id": 120119}));
}

/// The official checkpoint itself, when `HY4F_WEIGHTS_DIR` names it: config.json,
/// processor_config.json, the index and the eight vision shards' headers.
#[test]
fn the_official_checkpoint_is_accepted_when_present() {
    let Some(dir) = std::env::var_os("HY4F_WEIGHTS_DIR") else {
        eprintln!("HY4F_WEIGHTS_DIR unset: official checkpoint check skipped");
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let config = read_json(&dir.join("config.json"));
    let h = Hy4fImagePreprocessor::from_dir(Some(&vision_spec()), &dir, &config).unwrap();
    assert_eq!(h.params(), &common::params());
}
