//! hy4f-image against vLLM's Python `HYV4VLProcessor` (tests/data/goldens.json, written by
//! tests/data/gen_goldens.py; see tests/data/README.md).
//!
//! Per case: the encoding is regenerated (tests/common/synth.rs) or read (the PIL fixtures)
//! and must have the recorded sha256; then decode, resize, expand and patch, against:
//! - the grid, the pad count and the expanded prompt: always byte for byte;
//! - the resized bytes: byte for byte for the lossless formats; for the lossy ones byte for
//!   byte, or else at most 1 level apart on at most 0.1% of the values (that needs the
//!   golden bytes: inline in goldens.json for small images, otherwise from the full arrays
//!   the generator writes, named by HY4F_IMAGE_GOLDEN_DIR);
//! - the patched pixel values in f32 and in BF16: byte for byte whenever the resized bytes
//!   are.
//!
//! Run with `--nocapture` for the per-case report.

mod common;

use common::{diff, goldens, ids_bytes, params, synth};
use hy4f_image::{
    expand, patches_bf16, patches_f32, resize, ResizedImage, IMAGE_END_TOKEN_ID, IMAGE_NEWLINE_TOKEN_ID,
    IMAGE_START_TOKEN_ID, IMAGE_TOKEN_ID,
};
use serde_json::Value;

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn u16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// The encoded bytes of a golden case, checked against the recorded sha256.
fn encoded(g: &Value) -> Vec<u8> {
    let file = g["file"].as_str().unwrap();
    let bytes = if g["fixture"].as_bool().unwrap() {
        std::fs::read(common::crate_dir().join("tests/data/fixtures").join(file)).unwrap()
    } else {
        let case = synth::CASES.iter().find(|c| synth::file_name(c) == file).unwrap_or_else(|| panic!("{file}: no such case"));
        synth::encode(case)
    };
    assert_eq!(synth::sha256_hex(&bytes), g["encoded_sha256"].as_str().unwrap(), "{file}: the encoding is not the generator's");
    bytes
}

/// The golden resized bytes when available: inline, or from HY4F_IMAGE_GOLDEN_DIR.
fn golden_resized(g: &Value) -> Option<Vec<u8>> {
    use base64_inline::decode;
    if let Some(b64) = g["resized"]["b64"].as_str() {
        return Some(decode(b64));
    }
    let dir = std::env::var_os("HY4F_IMAGE_GOLDEN_DIR")?;
    std::fs::read(std::path::Path::new(&dir).join(format!("{}.resized.rgb", g["file"].as_str().unwrap()))).ok()
}

/// A tiny standard base64 decoder for the inline goldens (no dependency for it).
mod base64_inline {
    pub fn decode(text: &str) -> Vec<u8> {
        let value = |c: u8| -> u32 {
            match c {
                b'A'..=b'Z' => u32::from(c - b'A'),
                b'a'..=b'z' => u32::from(c - b'a') + 26,
                b'0'..=b'9' => u32::from(c - b'0') + 52,
                b'+' => 62,
                b'/' => 63,
                _ => panic!("not base64"),
            }
        };
        let mut out = Vec::new();
        for chunk in text.trim_end_matches('=').as_bytes().chunks(4) {
            let mut acc = 0u32;
            for (i, &c) in chunk.iter().enumerate() {
                acc |= value(c) << (18 - 6 * i);
            }
            let bytes = acc.to_be_bytes();
            out.extend_from_slice(&bytes[1..chunk.len()]);
        }
        out
    }
}

/// What one case gave.
struct Outcome {
    file: String,
    format: String,
    decoded_equal: bool,
    resized_equal: bool,
    /// (values that differ, largest difference, values) against the golden bytes.
    diff: Option<(usize, u8, usize)>,
}

/// Expansion, grid and count of one resized image against the golden, byte for byte.
fn check_expansion(g: &Value, resized: &ResizedImage) {
    let file = g["file"].as_str().unwrap();
    let grid: Vec<u32> = g["grid_thw"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    assert_eq!(resized.grid_thw().to_vec(), grid, "{file}: grid");
    let pads = g["pad_count"].as_u64().unwrap() as usize;
    assert_eq!(resized.rows() * resized.cols(), pads, "{file}: pad count");
    let ids0: Vec<u32> = g["ids"]["unexpanded"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let (ids, mm) = match expand(&params(), ids0.clone(), vec![resized.clone()]) {
        Ok(v) => v,
        Err(e) => panic!("{file}: expand refused: {e}"),
    };
    assert_eq!(ids.len(), g["ids"]["expanded_len"].as_u64().unwrap() as usize, "{file}: expanded length");
    assert_eq!(synth::sha256_hex(&ids_bytes(&ids)), g["ids"]["expanded_sha256"].as_str().unwrap(), "{file}: expanded ids");
    assert!(!ids.contains(&IMAGE_NEWLINE_TOKEN_ID), "{file}: the newline token entered the prompt");
    // The MmInput layout of the crate docs.
    let s = ids0.iter().position(|&t| t == IMAGE_START_TOKEN_ID).unwrap();
    let m = &mm[0];
    assert_eq!(m.token_range, s as u32..(s + pads + 2) as u32, "{file}: token range");
    assert_eq!(ids[s], IMAGE_START_TOKEN_ID);
    assert_eq!(ids[s + pads + 1], IMAGE_END_TOKEN_ID);
    assert!(ids[s + 1..s + 1 + pads].iter().all(|&t| t == IMAGE_TOKEN_ID));
    assert_eq!(m.shape, vec![resized.height, resized.width, 3]);
    assert_eq!(m.dtype, inferground_backend::MmDtype::U8);
    assert_eq!(m.orig_size, [g["width"].as_u64().unwrap() as u32, g["height"].as_u64().unwrap() as u32]);
    let mut hashed = resized.height.to_le_bytes().to_vec();
    hashed.extend_from_slice(&resized.width.to_le_bytes());
    hashed.extend_from_slice(&resized.data);
    assert_eq!(m.hash, synth::sha256_hex(&hashed), "{file}: hash over H, W and data");
    assert_eq!(*m.data, resized.data);
}

fn run(g: &Value) -> Outcome {
    let file = g["file"].as_str().unwrap().to_owned();
    let bytes = encoded(g);
    let source = hy4f_image::decode(&bytes).unwrap_or_else(|e| panic!("{file}: decode refused: {e:?}"));
    let decoded_equal = synth::sha256_hex(&source.data) == g["decoded_sha256"].as_str().unwrap();
    let params = params();
    let resized = resize(&params, &source).unwrap_or_else(|e| panic!("{file}: resize refused: {e:?}"));
    assert_eq!(
        (resized.height as u64, resized.width as u64),
        (g["resized"]["height"].as_u64().unwrap(), g["resized"]["width"].as_u64().unwrap()),
        "{file}: smart_resize"
    );
    let resized_equal = synth::sha256_hex(&resized.data) == g["resized"]["sha256"].as_str().unwrap();
    let diff = if resized_equal {
        None
    } else {
        golden_resized(g).map(|want| {
            let (n, m) = diff(&resized.data, &want);
            (n, m, want.len())
        })
    };
    check_expansion(g, &resized);
    if resized_equal {
        let f32 = patches_f32(&params, resized.height, resized.width, &resized.data).unwrap();
        assert_eq!(synth::sha256_hex(&f32_bytes(&f32)), g["patches"]["f32_sha256"].as_str().unwrap(), "{file}: f32 patches");
        let bf16 = patches_bf16(&params, resized.height, resized.width, &resized.data).unwrap();
        assert_eq!(synth::sha256_hex(&u16_bytes(&bf16)), g["patches"]["bf16_sha256"].as_str().unwrap(), "{file}: BF16 patches");
    }
    Outcome { file, format: g["format"].as_str().unwrap().to_owned(), decoded_equal, resized_equal, diff }
}

/// The golden cases of these formats whose decoder this build links (JPEG and WebP need
/// their release sources at build time; without them those cases are skipped, said so).
fn cases(formats: &[&str]) -> Vec<Value> {
    let linked = |format: &str| match format {
        "jpeg" | "pil-jpeg" => inferground_image::JPEG_LINKED,
        "webp-lossless" | "pil-webp" => inferground_image::WEBP_LINKED,
        _ => true,
    };
    let all: Vec<Value> =
        goldens()["cases"].as_array().unwrap().iter().filter(|g| formats.contains(&g["format"].as_str().unwrap())).cloned().collect();
    let (run, skipped): (Vec<Value>, Vec<Value>) = all.into_iter().partition(|g| linked(g["format"].as_str().unwrap()));
    for g in &skipped {
        eprintln!("GOLDEN {} skipped: its decoder is not linked in this build", g["file"].as_str().unwrap());
    }
    run
}

fn report(o: &Outcome) {
    eprintln!(
        "GOLDEN {} format={} decoded_equals_pil={} resized_bytewise={} diff={}",
        o.file,
        o.format,
        o.decoded_equal,
        o.resized_equal,
        match o.diff {
            None if o.resized_equal => "-".to_owned(),
            None => "no golden bytes here".to_owned(),
            Some((n, m, len)) => format!("{n}/{len} values, max {m}"),
        }
    );
}

/// Lossless formats: the decode, the resize and the patches are the reference's byte for
/// byte, every size from 10 x 10 to 3000 x 4000 and the aspect ratio 200.
#[test]
fn lossless_cases_are_bytewise() {
    let all = cases(&["png", "png-rgba", "png-gray", "webp-lossless"]);
    assert!(all.len() >= 15, "{} lossless goldens", all.len());
    for g in &all {
        let o = run(g);
        report(&o);
        assert!(o.decoded_equal, "{}: the decoded source differs from PIL's", o.file);
        assert!(o.resized_equal, "{}: the resized bytes differ from the reference's", o.file);
    }
}

/// Lossy formats: byte for byte, or at most 1 level on at most 0.1% of the values.
#[test]
fn lossy_cases_are_within_one_level() {
    let all = cases(&["jpeg", "pil-jpeg", "pil-webp"]);
    if inferground_image::JPEG_LINKED && inferground_image::WEBP_LINKED {
        assert!(all.len() >= 10, "{} lossy goldens", all.len());
    }
    for g in &all {
        let o = run(g);
        report(&o);
        if o.resized_equal {
            continue;
        }
        let (n, m, len) = o.diff.unwrap_or_else(|| {
            panic!("{}: not byte for byte, and no golden bytes to measure (set HY4F_IMAGE_GOLDEN_DIR)", o.file)
        });
        assert!(m <= 1 && n * 1000 <= len, "{}: {n}/{len} values differ, by up to {m}", o.file);
    }
}

/// The JPEG decoders side by side (report): ours (libjpeg-turbo 3.1.1, Pillow's settings)
/// against PIL (the golden's) and against the `image` crate's pure-Rust decoder, which vLLM's
/// Rust frontend falls back to when libturbojpeg is not on the host; and the resized bytes of
/// the `image` crate's decode against the golden.
#[test]
fn jpeg_decoders_compared() {
    let params = params();
    for g in cases(&["jpeg", "pil-jpeg"]) {
        let file = g["file"].as_str().unwrap();
        let bytes = encoded(&g);
        let ours = hy4f_image::decode(&bytes).unwrap();
        let theirs = image::load_from_memory_with_format(&bytes, image::ImageFormat::Jpeg).unwrap().to_rgb8();
        assert_eq!((theirs.width(), theirs.height()), (ours.width, ours.height));
        let (n, m) = diff(&ours.data, theirs.as_raw());
        let crate_source = inferground_image::RgbImage::new(ours.width, ours.height, theirs.into_raw()).unwrap();
        let crate_resized = resize(&params, &crate_source).unwrap();
        let crate_vs_golden = match golden_resized(&g) {
            Some(want) => {
                let (n2, m2) = diff(&crate_resized.data, &want);
                format!("{n2}/{} values, max {m2}", want.len())
            }
            None if synth::sha256_hex(&crate_resized.data) == g["resized"]["sha256"].as_str().unwrap() => "bytewise".into(),
            None => "differs (no golden bytes here)".into(),
        };
        eprintln!(
            "JPEG {file}: ours_vs_pil_decode={} ours_vs_image_crate_decode={n}/{} values max {m}; image_crate_resized_vs_golden={crate_vs_golden}",
            if synth::sha256_hex(&ours.data) == g["decoded_sha256"].as_str().unwrap() { "bytewise" } else { "differs" },
            ours.data.len(),
        );
    }
}

/// Alpha: dropped, as Pillow's `convert("RGB")` and vLLM's processor (`to_rgb8`) do, which is
/// the golden; vLLM's image loader instead composites over white before the processor
/// (`convert_image_mode`, `rgba_background_color` (255, 255, 255)), so for that loader the
/// RGBA case differs. Compositing the png crate's RGBA with Pillow's paste arithmetic
/// reproduces the loader's golden (the reference for a later hy4f copy of that step).
#[test]
fn alpha_is_dropped_and_the_vllm_loader_composites_over_white() {
    let g = cases(&["png-rgba"]).remove(0);
    let loader = g["vllm_loader"]["resized_sha256"].as_str().expect("the generator records the loader's result");
    let bytes = encoded(&g);
    let params = params();
    let ours = hy4f_image::preprocess(&params, &bytes).unwrap();
    assert_eq!(synth::sha256_hex(&ours.data), g["resized"]["sha256"].as_str().unwrap());
    assert_ne!(synth::sha256_hex(&ours.data), loader);
    let mut d = png::Decoder::new(std::io::Cursor::new(&bytes));
    d.set_transformations(png::Transformations::EXPAND);
    let mut r = d.read_info().unwrap();
    let mut buf = vec![0; r.output_buffer_size().unwrap()];
    let info = r.next_frame(&mut buf).unwrap();
    assert_eq!(info.color_type, png::ColorType::Rgba);
    // Pillow Paste.c: BLEND(mask, in1, in2) = DIV255(in1 * mask + in2 * (255 - mask)).
    let blend = |src: u8, a: u8| {
        let t = u32::from(src) * u32::from(a) + 255 * (255 - u32::from(a)) + 128;
        (((t >> 8) + t) >> 8) as u8
    };
    let rgb: Vec<u8> =
        buf.as_chunks::<4>().0.iter().flat_map(|p| [blend(p[0], p[3]), blend(p[1], p[3]), blend(p[2], p[3])]).collect();
    let src = inferground_image::RgbImage::new(info.width, info.height, rgb).unwrap();
    let composited = resize(&params, &src).unwrap();
    assert_eq!(
        synth::sha256_hex(&src.data),
        g["vllm_loader"]["decoded_sha256"].as_str().unwrap(),
        "Pillow's paste over white"
    );
    assert_eq!(synth::sha256_hex(&composited.data), loader);
}
