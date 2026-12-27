//! Fixtures of the P6 image tests (the crate's unit tests include this file as a module, and
//! `tests/vision_launch.rs` does too; on its own it has no test): a checkpoint view with the image
//! path, a vit kernel group as the native build writes it, and synthetic PNG images. Everything is
//! generated here; nothing is read but the two checkpoint views in the source tree. Directories
//! have fixed names under the temporary directory and are rewritten on every run; nothing is
//! removed.

#![allow(dead_code)]

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

/// A fixed directory `name` of these tests under the temporary directory.
pub fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("hy4f-serve-vision").join(name);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// hy4f-serve's checkpoint view (text only: no vision_config, no processor_config.json).
pub fn text_checkpoint() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/profile-min")
}

/// hy4f-image's checkpoint view: the image-path fields of the Hy4-flash-FP8 `config.json` and its
/// `processor_config.json`.
pub fn image_view() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../hy4f-image/tests/fixtures/checkpoint-min")
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// The checked vision parameters of hy4f-image's checkpoint view.
pub fn vision_params() -> hy4f_image::HyV4VisionParams {
    let dir = image_view();
    hy4f_image::checkpoint::vision_params(&dir, &read_json(&dir.join("config.json"))).unwrap()
}

/// A checkpoint in `dir` that serves text and images: hy4f-serve's view (`config.json` with the
/// image-path fields of hy4f-image's view merged in, `generation_config.json`, `tokenizer.json`),
/// hy4f-image's `processor_config.json`, and a tensor index whose header-only shard holds the 441
/// vision tower tensors (no tensor data).
pub fn vision_checkpoint(dir: &Path) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    let text = text_checkpoint();
    let mut config = read_json(&text.join("config.json"));
    let image = read_json(&image_view().join("config.json"));
    for (k, v) in image.as_object().unwrap() {
        if k == "vision_config" || !config.as_object().unwrap().contains_key(k) {
            config[k] = v.clone();
        }
    }
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&config).unwrap()).unwrap();
    for name in ["generation_config.json", "tokenizer.json"] {
        std::fs::write(dir.join(name), std::fs::read(text.join(name)).unwrap()).unwrap();
    }
    let processor = std::fs::read(image_view().join("processor_config.json")).unwrap();
    std::fs::write(dir.join("processor_config.json"), processor).unwrap();
    let shard = "model-00001-of-00001.safetensors";
    let mut map = serde_json::Map::new();
    let mut header = json!({"__metadata__": {"format": "pt"}});
    for (name, shape) in hy4f_image::checkpoint::vit_tensors() {
        map.insert(name.clone(), json!(shard));
        header[name] = json!({"dtype": "BF16", "shape": shape, "data_offsets": [0, 0]});
    }
    map.insert("model.embed_tokens.weight".into(), json!(shard));
    std::fs::write(dir.join("model.safetensors.index.json"), serde_json::to_vec(&json!({"weight_map": map})).unwrap()).unwrap();
    let header = serde_json::to_vec(&header).unwrap();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&header);
    std::fs::write(dir.join(shard), bytes).unwrap();
    dir.to_path_buf()
}

/// Stand-in bytes of the vit group's library and attention cubin (never opened).
pub const VIT_LIBRARY: &[u8] = b"stand-in of libhy4f_vit.so";
pub const VIT_CUBIN: &[u8] = b"stand-in of the StaticContext cubin";
pub const VIT_CUBIN_KEY: &str =
    "fmha/trtllm-gen/fmhaSm100aKernel_QkvBfloat16OBfloat16H128PackedQkvDenseVarSeqQ256Kv128StaticContext.cubin";

/// A vit kernel group in `dir` as the native build writes it (library, build record, manifest
/// pinning the record's device digest, the attention cubin under `cubins/`): it passes
/// `hy4f_vit::engine::kernel_dir`.
pub fn vit_group(dir: &Path) -> PathBuf {
    let sha = hy4f_vit::engine::sha256_hex;
    let digest = "cd".repeat(32);
    std::fs::create_dir_all(dir.join("cubins")).unwrap();
    std::fs::write(dir.join("libhy4f_vit.so"), VIT_LIBRARY).unwrap();
    let record = json!({"bytes": VIT_LIBRARY.len(), "sha256": sha(VIT_LIBRARY), "device_digest": digest});
    std::fs::write(dir.join("libhy4f_vit.so.json"), serde_json::to_vec(&record).unwrap()).unwrap();
    std::fs::write(dir.join("cubins").join(VIT_CUBIN_KEY.rsplit('/').next().unwrap()), VIT_CUBIN).unwrap();
    let manifest = json!({
        "modules": {"libhy4f_vit.so": {"built": "host", "device_digest": digest}},
        "cubins": [{"key": VIT_CUBIN_KEY, "bytes": VIT_CUBIN.len(), "sha256": sha(VIT_CUBIN)}],
    });
    std::fs::write(dir.join("manifest.json"), serde_json::to_vec(&manifest).unwrap()).unwrap();
    dir.to_path_buf()
}

/// A measured stage manifest (the `derive_inferground_stage.py` form, every bundle a stand-in) for
/// `checkpoint`, naming `vit` as its vit kernel group when given.
pub fn stage_manifest(checkpoint: &Path, vit: Option<&Path>) -> Value {
    let b = |n: &str| json!({"directory": format!("/x/{n}"), "manifest_sha256": "ab".repeat(32)});
    let mut m = json!({
        "checkpoint": checkpoint,
        "artifacts": {"nn": {"dense": b("dense"), "norm": b("norm"), "head": b("head"),
            "router": b("router"), "moe": b("moe"), "prefill": b("prefill"), "stage_a": b("stage-a")},
            "leaves": "/x/leaves", "fp8": "/x/fp8", "sdk": "/x/sdk", "rope": "/x/rope",
            "projection": "/x/projection", "ihc": "/x/ihc"},
        "deepgemm": {"path": "/x/dg"}, "deepep": {"path": "/x/ep"},
        "preloads": [{"path": "/x/guard/no-compile.so"}, {"path": "/lib/libcuda.so.1"}],
        "library_directories": ["/l/a", "/l/b"],
        "nccl_library": "/l/a/libnccl.so.2",
    });
    if let Some(vit) = vit {
        m["artifacts"]["vit"] = json!(vit);
    }
    m
}

/// A `width` x `height` RGB PNG of a deterministic pattern (gradients and hash noise), with
/// uncompressed (stored) deflate blocks: no encoder crate needed.
pub fn png_rgb(width: u32, height: u32) -> Vec<u8> {
    let mut raw = Vec::with_capacity((width as usize * 3 + 1) * height as usize);
    for y in 0..height {
        raw.push(0); // filter type None
        for x in 0..width {
            let noise = x.wrapping_mul(2_654_435_761).wrapping_add(y.wrapping_mul(40_503)) >> 24;
            raw.extend([(x * 255 / width) as u8, (y * 255 / height) as u8, noise as u8]);
        }
    }
    let mut zlib = vec![0x78, 0x01];
    let blocks = raw.chunks(65_535).count();
    for (i, block) in raw.chunks(65_535).enumerate() {
        zlib.push(u8::from(i + 1 == blocks));
        let len = block.len() as u16;
        zlib.extend(len.to_le_bytes());
        zlib.extend((!len).to_le_bytes());
        zlib.extend_from_slice(block);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in &raw {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    zlib.extend(((b << 16) | a).to_be_bytes());
    let mut ihdr = width.to_be_bytes().to_vec();
    ihdr.extend(height.to_be_bytes());
    ihdr.extend([8, 2, 0, 0, 0]); // 8-bit RGB, deflate, no interlace
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    for (kind, data) in [(b"IHDR", ihdr), (b"IDAT", zlib), (b"IEND", Vec::new())] {
        png.extend((data.len() as u32).to_be_bytes());
        let start = png.len();
        png.extend_from_slice(kind);
        png.extend_from_slice(&data);
        let crc = crc32(&png[start..]);
        png.extend(crc.to_be_bytes());
    }
    png
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 == 1 { (crc >> 1) ^ 0xedb8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

/// A prompt as the template renders one image (text, the start token, one pad, the end token,
/// text), expanded by hy4f-image's hook steps (`preprocess`, then `expand`) with the PNG of
/// `width` x `height`: the request's `input_ids` and its one `MmInput`.
pub fn image_request(width: u32, height: u32) -> (Vec<u32>, inferground_backend::MmInput) {
    let params = vision_params();
    let resized = hy4f_image::preprocess(&params, &png_rgb(width, height)).unwrap();
    let prompt = vec![
        11,
        12,
        hy4f_image::IMAGE_START_TOKEN_ID,
        hy4f_image::IMAGE_TOKEN_ID,
        hy4f_image::IMAGE_END_TOKEN_ID,
        13,
    ];
    let (ids, mut mm) = hy4f_image::expand(&params, prompt, vec![resized]).unwrap();
    assert_eq!(mm.len(), 1);
    (ids, mm.remove(0))
}
