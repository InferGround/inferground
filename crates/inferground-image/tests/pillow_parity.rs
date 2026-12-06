//! Parity against Pillow 11.3.0 fixtures (tests/fixtures/gen_fixtures.py).

use inferground_image::{contain_size, decode, resize_bicubic, RgbImage};
use serde_json::Value;

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

fn json(name: &str) -> Value {
    serde_json::from_slice(&fixture(name)).unwrap()
}

fn pair(v: &Value) -> (u32, u32) {
    (v[0].as_u64().unwrap() as u32, v[1].as_u64().unwrap() as u32)
}

#[test]
fn contain_sizes_match_pillow_exactly() {
    let cases = json("contain_sizes.json");
    let cases = cases.as_array().unwrap();
    assert_eq!(cases.len(), 3000);
    for case in cases {
        let expected = (!case["size"].is_null()).then(|| pair(&case["size"]));
        assert_eq!(contain_size(pair(&case["src"]), pair(&case["target"])), expected, "{case}");
    }
}

#[test]
fn png_decoding_matches_pillow_convert_rgb_exactly() {
    for case in json("pngs.json").as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let image = decode(&fixture(&format!("{name}.png")), 1 << 30).unwrap();
        assert_eq!((image.width, image.height), pair(&case["size"]), "{name}");
        assert!(image.data == fixture(&format!("{name}.rgb")), "{name} differs from Pillow");
    }
}

/// JPEG through the libjpeg-turbo build: the same pixels as Pillow 11.3.0's
/// `Image.open(..).convert("RGB")` on 4:2:0 / 4:2:2 / 4:4:4, progressive, optimized,
/// grayscale, CMYK, odd and 1x1 sizes, and an EXIF orientation (kept as stored). Builds
/// without the source decode no JPEG (checked by the unit test of `decode`).
#[test]
fn jpeg_decoding_matches_pillow_convert_rgb_exactly() {
    if !inferground_image::JPEG_LINKED {
        eprintln!("JPEG is not linked in this build (INFERGROUND_LIBJPEG_TURBO_SRC unset or the jpeg feature off); skipped");
        return;
    }
    let cases = json("jpegs.json");
    assert_eq!(cases.as_array().unwrap().len(), 12);
    for case in cases.as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let image = decode(&fixture(&format!("{name}.jpg")), 1 << 30).unwrap();
        assert_eq!((image.width, image.height), pair(&case["size"]), "{name}");
        let want = fixture(&format!("{name}.jpgrgb"));
        let off = image.data.iter().zip(&want).filter(|(a, b)| a != b).count();
        assert!(image.data.len() == want.len() && off == 0, "{name}: {off} of {} values differ from Pillow", want.len());
    }
    // A truncated stream is refused (Pillow raises on truncated images by default), and
    // the pixel limit applies before decoding.
    let full = fixture("jpeg_420_129x97.jpg");
    assert!(decode(&full[..full.len() / 2], 1 << 30).is_err());
    assert!(matches!(decode(&full, 129 * 97 - 1), Err(inferground_image::ImageError::TooLarge { width: 129, height: 97, .. })));
}

/// WebP through the libwebp build: the same pixels as Pillow 11.3.0's
/// `Image.open(..).convert("RGB")` on lossy and lossless files, with alpha (the RGB under
/// transparent pixels as Pillow keeps it), an animation's first frame, odd and 1x1 sizes.
#[test]
fn webp_decoding_matches_pillow_convert_rgb_exactly() {
    if !inferground_image::WEBP_LINKED {
        eprintln!("WebP is not linked in this build (INFERGROUND_LIBWEBP_SRC unset or the webp feature off); skipped");
        return;
    }
    let cases = json("webps.json");
    assert_eq!(cases.as_array().unwrap().len(), 9);
    for case in cases.as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let image = decode(&fixture(&format!("{name}.webp")), 1 << 30).unwrap();
        assert_eq!((image.width, image.height), pair(&case["size"]), "{name}");
        let want = fixture(&format!("{name}.webprgb"));
        let off = image.data.iter().zip(&want).filter(|(a, b)| a != b).count();
        assert!(image.data.len() == want.len() && off == 0, "{name}: {off} of {} values differ from Pillow", want.len());
    }
    let full = fixture("webp_lossy_129x97.webp");
    assert!(decode(&full[..full.len() / 2], 1 << 30).is_err());
    assert!(matches!(decode(&full, 129 * 97 - 1), Err(inferground_image::ImageError::TooLarge { width: 129, height: 97, .. })));
}

#[test]
fn bicubic_resize_is_within_two_lsb_of_pillow() {
    for case in json("resizes.json").as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let (sw, sh) = pair(&case["src"]);
        let (dw, dh) = pair(&case["dst"]);
        let src = RgbImage::new(sw, sh, fixture(&format!("{name}.src"))).unwrap();
        let ours = resize_bicubic(&src, dw, dh).unwrap();
        let pil = fixture(&format!("{name}.pil"));
        assert_eq!(ours.data.len(), pil.len());
        let diffs: Vec<u8> = ours.data.iter().zip(&pil).map(|(a, b)| a.abs_diff(*b)).collect();
        let within1 = diffs.iter().filter(|&&d| d <= 1).count() as f64 / diffs.len() as f64;
        assert!(diffs.iter().all(|&d| d <= 2), "{name}: max diff {}", diffs.iter().max().unwrap());
        assert!(within1 >= 0.999, "{name}: {within1}");
    }
}
