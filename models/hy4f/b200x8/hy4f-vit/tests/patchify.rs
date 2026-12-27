//! The worker-side normalization and patching (`hy4f_image::patches_bf16`, the copy of vLLM's
//! Rust processor) from the oracle's resized U8 image (`<image>/input/resized_u8`, stored by the
//! oracle) to the oracle's `pixel_values_bf16` and `pixel_values_f32`, bit for bit, for A, B
//! and C (`--ignored`, HY4F_P6_CKPT and HY4F_P6_ORACLE). The oracle's arrays are vLLM's Python
//! processor's output (checked bit for bit against it for A and B).

mod common;

use common::{ckpt, oracle, Npy};

fn params() -> hy4f_image::HyV4VisionParams {
    let dir = ckpt();
    let config: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    hy4f_image::checkpoint::vision_params(&dir, &config).unwrap()
}

#[test]
#[ignore = "needs HY4F_P6_CKPT and HY4F_P6_ORACLE"]
fn oracle_images_patch_bit_for_bit() {
    let params = params();
    for name in ["A", "B", "C"] {
        let input = oracle().join(name).join("input");
        let resized = Npy::read(&input.join("resized_u8.npy"));
        assert_eq!(resized.shape.len(), 3);
        let (h, w) = (resized.shape[0], resized.shape[1]);
        assert_eq!(resized.shape[2], 3);
        let rgb = resized.u8();
        let got16 = hy4f_image::patches_bf16(&params, h as u32, w as u32, &rgb).unwrap();
        let want16 = Npy::read(&input.join("pixel_values_bf16.npy"));
        assert_eq!(want16.shape, vec![(h / 16) * (w / 16), 768], "{name}");
        let bad16 = got16.iter().zip(want16.u16()).filter(|(a, b)| **a != *b).count();
        let got32 = hy4f_image::patches_f32(&params, h as u32, w as u32, &rgb).unwrap();
        let want32 = Npy::read(&input.join("pixel_values_f32.npy")).f32();
        let bad32 = got32.iter().zip(&want32).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        println!("{name}: {h}x{w}, {} patches: bf16 differing {bad16}, f32 differing {bad32}", (h / 16) * (w / 16));
        assert_eq!(got16.len(), want16.shape.iter().product::<usize>());
        assert_eq!((bad16, bad32), (0, 0), "{name}");
    }
    println!("PATCHIFY_BITWISE_OK images=3");
}
