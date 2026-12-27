//! The hook as the front calls it: built by `hook(profile, weights)` (the body of hy4f's
//! `ModelBackend::image_preprocessor`), then `expand` through the trait object, from
//! several threads at once under the resize limit.

mod common;

use std::sync::Arc;

use common::{one_image_prompt, png_rgb, Weights};
use inferground_backend::{ConfigTable, ModelProfile, WeightsInfo};
use hy4f_image::{
    patches_bf16, ImageBytes, ImagePreprocessor, IMAGE_END_TOKEN_ID, IMAGE_NEWLINE_TOKEN_ID, IMAGE_START_TOKEN_ID,
    IMAGE_TOKEN_ID,
};

fn profile(vision: Option<inferground_backend::VisionSpec>) -> ModelProfile {
    ModelProfile {
        served_name: "hy4f".into(),
        tokenizer: Default::default(),
        eos_token_ids: vec![],
        default_sampling: Default::default(),
        tool_parser: None,
        reasoning_parser: None,
        vision,
        max_model_len: 1 << 20,
        sched_defaults: ConfigTable::new(),
        default_max_queued_requests: 1,
        default_kv_host_cache_bytes: 0,
    }
}

fn built(name: &str) -> Arc<dyn ImagePreprocessor> {
    let dir = Weights::new().write(name);
    let weights = WeightsInfo::open(&dir).unwrap();
    match hy4f_image::hook(&profile(Some(hy4f_image::vision_spec())), &weights) {
        Some(Ok(h)) => h,
        Some(Err(e)) => panic!("refused: {e:#}"),
        None => panic!("no hook"),
    }
}

#[test]
fn the_hook_is_always_some_and_a_refusal_is_some_err() {
    let dir = Weights::new().write("hook-none");
    let weights = WeightsInfo::open(&dir).unwrap();
    match hy4f_image::hook(&profile(None), &weights) {
        Some(Err(e)) => assert!(format!("{e:#}").contains("no vision section")),
        Some(Ok(_)) => panic!("built without a profile vision"),
        None => panic!("None would fall back to the built-in path"),
    }
}

/// 480 x 640 (height x width): kept as is, 15 rows of 21 pads (20 + the newline column).
#[test]
fn one_image_is_expanded_and_described() {
    let h = built("hook-one");
    let png = png_rgb(640, 480);
    let mut ids = vec![1, 2, 3];
    ids.extend(one_image_prompt());
    ids.extend([4, 5]);
    let (out, mm) = h
        .expand(ids.clone(), vec![ImageBytes { bytes: png.clone(), media_type: Some("image/jpeg".into()) }])
        .map_err(|e| e.to_string())
        .unwrap();
    assert_eq!(mm.len(), 1);
    let m = &mm[0];
    assert_eq!(m.shape, vec![480, 640, 3]);
    assert_eq!(m.orig_size, [640, 480]);
    let pads = 15 * 21;
    assert_eq!(m.token_range, 4..(4 + pads + 2) as u32);
    assert_eq!(out.len(), ids.len() - 1 + pads);
    assert_eq!(&out[..5], &[1, 2, 3, 11, IMAGE_START_TOKEN_ID]);
    assert!(out[5..5 + pads].iter().all(|&t| t == IMAGE_TOKEN_ID));
    assert_eq!(&out[5 + pads..], &[IMAGE_END_TOKEN_ID, 12, 4, 5]);
    assert!(!out.contains(&IMAGE_NEWLINE_TOKEN_ID));
    // The same bytes as the library steps, and the worker's patches from the MmInput.
    let params = common::params();
    let resized = hy4f_image::preprocess(&params, &png).unwrap();
    assert_eq!(*m.data, resized.data);
    assert_eq!(m.hash, resized.hash());
    let patches = patches_bf16(&params, m.shape[0], m.shape[1], &m.data).unwrap();
    assert_eq!(patches.len(), 30 * 40 * 768);
}

/// Text without any image token and without images is returned as is.
#[test]
fn a_text_prompt_is_unchanged() {
    let h = built("hook-text");
    let (out, mm) = h.expand(vec![5, 6, 7], vec![]).map_err(|e| e.to_string()).unwrap();
    assert_eq!((out, mm.len()), (vec![5, 6, 7], 0));
}

/// Twelve requests at once through a limit of 2: all expanded, all alike, the limit free
/// afterwards.
#[test]
fn concurrent_requests_queue_on_the_limit() {
    let dir = Weights::new().write("hook-concurrent");
    let config = common::read_json(&dir.join("config.json"));
    let h = Arc::new(
        hy4f_image::Hy4fImagePreprocessor::from_dir(Some(&hy4f_image::vision_spec()), &dir, &config).unwrap().with_limit(2),
    );
    let png = Arc::new(png_rgb(300, 200));
    let threads: Vec<_> = (0..12)
        .map(|_| {
            let (h, png) = (h.clone(), png.clone());
            std::thread::spawn(move || {
                let image = ImageBytes { bytes: png.to_vec(), media_type: None };
                let (ids, mm) = h.expand(one_image_prompt(), vec![image]).map_err(|e| e.to_string()).unwrap();
                (ids, mm[0].hash.clone())
            })
        })
        .collect();
    let results: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
    assert!(results.windows(2).all(|w| w[0] == w[1]));
    assert_eq!(h.limit().counts(), (0, 0));
}
