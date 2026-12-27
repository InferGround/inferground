//! One test per refusal of the hook (`ImagePreprocessor::expand`), with the client's
//! text (the backend's `MmReject` display: `image {index + 1}: ` before a `BadImage` message).

mod common;

use common::{one_image_prompt, png_rgb, Weights};
use hy4f_image::{
    ImageBytes, ImagePreprocessor, MmReject, IMAGE_END_TOKEN_ID, IMAGE_START_TOKEN_ID, IMAGE_TOKEN_ID,
    MM_REJECT_MESSAGE_MAX,
};

fn hook(name: &str) -> hy4f_image::Hy4fImagePreprocessor {
    Weights::new().build(name).unwrap()
}

fn image(bytes: Vec<u8>) -> ImageBytes {
    ImageBytes { bytes, media_type: Some("image/png".into()) }
}

fn refused(r: Result<(Vec<u32>, Vec<inferground_backend::MmInput>), MmReject>) -> MmReject {
    match r {
        Ok((ids, _)) => panic!("accepted ({} ids)", ids.len()),
        Err(e) => e,
    }
}

/// Every client text is short, printable ASCII, and names no path or bytes.
fn check_text(reject: &MmReject) -> String {
    let text = reject.to_string();
    assert!(text.len() < 120 && text.len() <= MM_REJECT_MESSAGE_MAX, "{text}");
    assert!(text.chars().all(|c| c.is_ascii() && !c.is_control()), "{text}");
    assert!(!text.contains('/') && !text.contains('\\'), "{text}");
    text
}

/// A PNG header (signature and IHDR) of the given size, without image data.
fn png_header_only(width: u32, height: u32) -> Vec<u8> {
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = b"IHDR".to_vec();
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    out.extend_from_slice(&13u32.to_be_bytes());
    out.extend_from_slice(&ihdr);
    // CRC-32 of the chunk type and data.
    let mut crc = 0xFFFF_FFFFu32;
    for &b in &ihdr {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
        }
    }
    out.extend_from_slice(&(!crc).to_be_bytes());
    out
}

#[test]
fn two_images_are_too_many() {
    let h = hook("errors-too-many");
    let ids = [one_image_prompt(), one_image_prompt()].concat();
    let r = refused(h.expand(ids, vec![image(png_rgb(8, 8)), image(png_rgb(8, 8))]));
    assert_eq!(r, MmReject::TooMany { modality: "image".into(), max: 1 });
    assert_eq!(check_text(&r), "At most 1 image(s) may be provided in one prompt.");
}

#[test]
fn a_placeholder_without_an_image_is_a_mismatch() {
    let h = hook("errors-pad-no-image");
    let r = refused(h.expand(one_image_prompt(), vec![]));
    assert_eq!(check_text(&r), "the prompt has 1 image placeholders for 0 images");
    assert!(matches!(r, MmReject::Mismatch(_)));
}

#[test]
fn an_image_without_a_placeholder_is_a_mismatch() {
    let h = hook("errors-image-no-pad");
    let r = refused(h.expand(vec![11, 12, 13], vec![image(png_rgb(8, 8))]));
    assert_eq!(check_text(&r), "the prompt has 0 image placeholders for 1 images");
}

/// The pad spelled out in the text next to a real image: two pads for one image.
#[test]
fn a_second_placeholder_for_one_image_is_a_mismatch() {
    let h = hook("errors-two-pads");
    let mut ids = one_image_prompt();
    ids.push(IMAGE_TOKEN_ID);
    let r = refused(h.expand(ids, vec![image(png_rgb(8, 8))]));
    assert_eq!(check_text(&r), "the prompt has 2 image placeholders for 1 images");
}

#[test]
fn a_placeholder_without_its_start_token_is_a_mismatch() {
    let h = hook("errors-no-start");
    let r = refused(h.expand(vec![11, IMAGE_TOKEN_ID, IMAGE_END_TOKEN_ID], vec![image(png_rgb(8, 8))]));
    assert_eq!(check_text(&r), "image placeholder 1 is not between the image start and end tokens");
}

#[test]
fn a_placeholder_without_its_end_token_is_a_mismatch() {
    let h = hook("errors-no-end");
    let r = refused(h.expand(vec![IMAGE_START_TOKEN_ID, IMAGE_TOKEN_ID], vec![image(png_rgb(8, 8))]));
    assert_eq!(check_text(&r), "image placeholder 1 is not between the image start and end tokens");
}

/// The placeholders are checked before any decode: a corrupt image without its pad is a
/// mismatch, not a bad image.
#[test]
fn a_mismatch_is_found_before_decoding() {
    let h = hook("errors-mismatch-first");
    let r = refused(h.expand(vec![11], vec![image(b"not an image".to_vec())]));
    assert!(matches!(r, MmReject::Mismatch(_)), "{r}");
}

#[test]
fn an_unknown_format_is_a_bad_image() {
    let h = hook("errors-format");
    let r = refused(h.expand(one_image_prompt(), vec![image(b"GIF89a\x01\x00\x01\x00".to_vec())]));
    assert!(matches!(r, MmReject::BadImage { index: 0, .. }));
    assert_eq!(check_text(&r), "image 1: unsupported image format (PNG, JPEG or WebP are accepted)");
}

#[test]
fn empty_bytes_are_a_bad_image() {
    let h = hook("errors-empty");
    let r = refused(h.expand(one_image_prompt(), vec![image(Vec::new())]));
    assert_eq!(check_text(&r), "image 1: unsupported image format (PNG, JPEG or WebP are accepted)");
}

#[test]
fn a_truncated_png_is_a_bad_image() {
    let h = hook("errors-corrupt");
    let mut bytes = png_rgb(40, 30);
    bytes.truncate(bytes.len() / 2);
    let r = refused(h.expand(one_image_prompt(), vec![image(bytes)]));
    assert_eq!(check_text(&r), "image 1: unsupported or corrupt image");
}

/// More than 64 Mi source pixels, refused from the header before any pixel is decoded.
#[test]
fn more_than_64_mi_pixels_is_a_bad_image() {
    let h = hook("errors-too-large");
    let r = refused(h.expand(one_image_prompt(), vec![image(png_header_only(8193, 8192))]));
    assert_eq!(check_text(&r), "image 1: 8193x8192 exceeds the limit of 67108864 pixels");
}

#[test]
fn an_aspect_ratio_of_201_is_a_bad_image() {
    let h = hook("errors-aspect");
    for (w, h_) in [(201, 1), (1, 201), (20100, 100)] {
        let r = refused(h.expand(one_image_prompt(), vec![image(png_rgb(w, h_))]));
        assert_eq!(check_text(&r), "image 1: aspect ratio must not exceed 200", "{w}x{h_}");
    }
    // 200 itself is accepted.
    let (ids, mm) = h.expand(one_image_prompt(), vec![image(png_rgb(200, 1))]).map_err(|e| e.to_string()).unwrap();
    assert_eq!((mm[0].shape[0], mm[0].shape[1]), (32, 928));
    assert_eq!(ids.len(), one_image_prompt().len() - 1 + 30);
}

/// JPEG and WebP without their decoders in the build (CPU-only builds without the release
/// sources): refused as unsupported, never as corrupt.
#[test]
fn a_format_whose_decoder_is_not_linked_is_unsupported() {
    let h = hook("errors-not-linked");
    let jpeg = b"\xFF\xD8\xFF\xE0\x00\x10JFIF".to_vec();
    let r = refused(h.expand(one_image_prompt(), vec![image(jpeg)]));
    if inferground_image::JPEG_LINKED {
        assert_eq!(check_text(&r), "image 1: unsupported or corrupt image");
    } else {
        assert_eq!(check_text(&r), "image 1: unsupported image format (JPEG)");
    }
}
