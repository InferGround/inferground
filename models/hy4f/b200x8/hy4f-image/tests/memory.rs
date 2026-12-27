//! The hook's fewer frame-sized allocations keep the bytes: the pooled decode and the streamed
//! resize give `preprocess`'s result, and the hook gives the library steps' `MmInput`s.

mod common;

use common::{one_image_prompt, synth, Weights};
use hy4f_image::{BufferPool, ImageBytes, ImagePreprocessor};

fn png_with(width: u32, height: u32, color: png::ColorType, depth: png::BitDepth, palette: Option<Vec<u8>>, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut e = png::Encoder::new(&mut out, width, height);
        e.set_color(color);
        e.set_depth(depth);
        if let Some(p) = palette {
            e.set_palette(p);
        }
        e.write_header().unwrap().write_image_data(data).unwrap();
    }
    out
}

/// PNG layouts the synthetic cases do not cover: a palette, 16-bit RGB and RGBA, gray with
/// alpha, 16-bit gray (refused alike) and a broken stream.
fn more_pngs() -> Vec<(String, Vec<u8>)> {
    use png::{BitDepth, ColorType};
    let (w, h) = (97u32, 61u32);
    let n = (w * h) as usize;
    let index: Vec<u8> = (0..n).map(|i| (i * 7 % 13) as u8).collect();
    let palette: Vec<u8> = (0..13u8).flat_map(|i| [i * 19, 255 - i * 11, i * 3]).collect();
    let rgb16: Vec<u8> = (0..n * 3).flat_map(|i| ((i * 2_654_435_761usize) as u16).to_be_bytes()).collect();
    let rgba16: Vec<u8> = (0..n * 4).flat_map(|i| ((i * 40_503usize) as u16).to_be_bytes()).collect();
    let gray_alpha: Vec<u8> = (0..n * 2).map(|i| (i * 31 % 251) as u8).collect();
    let gray16: Vec<u8> = (0..n).flat_map(|i| ((i * 977) as u16).to_be_bytes()).collect();
    vec![
        ("palette".into(), png_with(w, h, ColorType::Indexed, BitDepth::Eight, Some(palette), &index)),
        ("rgb16".into(), png_with(w, h, ColorType::Rgb, BitDepth::Sixteen, None, &rgb16)),
        ("rgba16".into(), png_with(w, h, ColorType::Rgba, BitDepth::Sixteen, None, &rgba16)),
        ("gray-alpha".into(), png_with(w, h, ColorType::GrayscaleAlpha, BitDepth::Eight, None, &gray_alpha)),
        ("gray16".into(), png_with(w, h, ColorType::Grayscale, BitDepth::Sixteen, None, &gray16)),
        ("not-png".into(), b"\x89PNG\r\n\x1a\ngarbage".to_vec()),
    ]
}

/// Every synthetic case (PNG RGB, RGBA and gray, JPEG, WebP; 10 x 10 up to 3000 x 4000 and the
/// aspect ratio 200) and the extra PNG layouts: the pooled path gives `preprocess`'s result
/// (bytes or refusal), with one pool reused across all of them.
#[test]
fn the_pooled_path_gives_the_same_result() {
    let params = common::params();
    let pool = BufferPool::new(4);
    let mut inputs: Vec<(String, Vec<u8>)> = synth::CASES.iter().map(|c| (synth::file_name(c), synth::encode(c))).collect();
    inputs.extend(more_pngs());
    for (name, bytes) in &inputs {
        let want = hy4f_image::preprocess(&params, bytes);
        let got = hy4f_image::preprocess_pooled(&params, bytes, &pool);
        assert!(got == want, "{name}: {:?} vs {:?}", got.as_ref().map(|r| r.hash()), want.as_ref().map(|r| r.hash()));
    }
    let (kept, bytes) = pool.kept();
    assert!((1..=4).contains(&kept), "{kept}");
    assert!(bytes <= 4 * hy4f_image::MAX_POOLED_FRAME_BYTES);
}

/// The hook: the same prompt and the same `MmInput`s as the library's steps, for an exact-size
/// PNG, a resized RGBA PNG and a JPEG, twice each (the second time from the kept buffers).
#[test]
fn the_hook_gives_the_library_steps_inputs() {
    let params = common::params();
    let cases: Vec<Vec<u8>> = [(1024, 1024, 0), (4000, 3000, 1), (640, 480, 2)]
        .iter()
        .map(|&(width, height, k)| {
            let format = [synth::Format::Png, synth::Format::PngRgba, synth::Format::Jpeg][k];
            synth::encode(&synth::Case { name: "memory", width, height, format, seed: 40 + k as u32 })
        })
        .collect();
    let h = Weights::new().build("memory-hook").unwrap().with_limit(2);
    for round in 0..2 {
        for bytes in &cases {
            let image = ImageBytes { bytes: bytes.clone(), media_type: None };
            let got = h.expand(one_image_prompt(), vec![image]);
            match hy4f_image::preprocess(&params, bytes) {
                Ok(resized) => {
                    let (ids, mm) = got.unwrap_or_else(|e| panic!("round {round}: {e}"));
                    let (want_ids, want_mm) = hy4f_image::expand(&params, one_image_prompt(), vec![resized]).unwrap();
                    assert_eq!(ids, want_ids);
                    assert_eq!((mm.len(), &mm[0].hash, &mm[0].shape), (1, &want_mm[0].hash, &want_mm[0].shape));
                    assert!(*mm[0].data == *want_mm[0].data);
                }
                // A build without the JPEG decoder refuses it on both paths.
                Err(e) => assert_eq!(got.map(|_| ()).unwrap_err(), e.reject(0)),
            }
        }
    }
    assert_eq!(h.limit().counts(), (0, 0));
    // The 4000 x 3000 frames are above the size kept (the buffer they grew is let go); the
    // 1024 x 1024 PNG's frame is kept for the next image.
    let image = ImageBytes { bytes: cases[0].clone(), media_type: None };
    h.expand(one_image_prompt(), vec![image]).unwrap();
    let (kept, bytes) = h.buffers().kept();
    assert_eq!(kept, 1);
    assert!((1024 * 1024 * 3..=hy4f_image::MAX_POOLED_FRAME_BYTES).contains(&bytes), "{bytes}");
}
