//! CPU time and peak resident memory of the hook's work for one image: decode, smart_resize
//! and resize, then the expansion with its hash (one image per process, so the peak is that
//! image's).
//!
//! Usage:
//!   measure FILE              one encoded image; prints one JSON line
//!   measure --big OUT_DIR     writes the 8192 x 8192 (64 Mi pixels, the source limit) inputs:
//!                             RGB and RGBA PNG and a JPEG of a smooth pattern, each under the
//!                             front's 32 MiB data-URL limit
//!
//! The peak is the process's VmHWM after the encoded bytes are read and the high-water mark
//! is reset (`/proc/self/clear_refs` 5), so it counts the encoded bytes plus the work. Linux
//! only. Build with --release.

use std::time::Instant;

fn status_kib(key: &str) -> u64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap();
    s.lines()
        .find_map(|l| l.strip_prefix(key)?.trim().strip_suffix("kB")?.trim().parse().ok())
        .unwrap()
}

fn cpu_seconds() -> f64 {
    // utime + stime of this process, from /proc/self/stat (fields 14 and 15, clock ticks).
    let s = std::fs::read_to_string("/proc/self/stat").unwrap();
    let rest = &s[s.rfind(')').unwrap() + 2..];
    let f: Vec<&str> = rest.split_whitespace().collect();
    let ticks: f64 = f[11].parse::<f64>().unwrap() + f[12].parse::<f64>().unwrap();
    ticks / 100.0
}

fn smooth(w: u32, h: u32, alpha: bool) -> Vec<u8> {
    let c = if alpha { 4 } else { 3 };
    let mut out = Vec::with_capacity((w * h) as usize * c);
    for y in 0..h {
        for x in 0..w {
            out.extend_from_slice(&[(x * 255 / (w - 1)) as u8, (y * 255 / (h - 1)) as u8, ((x + y) / 64 % 256) as u8]);
            if alpha {
                out.push(((x / 512 + y / 512) % 2 * 255) as u8);
            }
        }
    }
    out
}

fn write_big(dir: &std::path::Path) {
    std::fs::create_dir_all(dir).unwrap();
    let (w, h) = (8192u32, 8192u32);
    for (name, alpha) in [("8192x8192-png.png", false), ("8192x8192-rgba.png", true)] {
        let mut out = Vec::new();
        {
            let mut e = png::Encoder::new(&mut out, w, h);
            e.set_color(if alpha { png::ColorType::Rgba } else { png::ColorType::Rgb });
            e.set_depth(png::BitDepth::Eight);
            e.write_header().unwrap().write_image_data(&smooth(w, h, alpha)).unwrap();
        }
        eprintln!("{name}: {} bytes", out.len());
        std::fs::write(dir.join(name), out).unwrap();
    }
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 90)
        .encode(&smooth(w, h, false), w, h, image::ExtendedColorType::Rgb8)
        .unwrap();
    eprintln!("8192x8192-jpeg.jpg: {} bytes", out.len());
    std::fs::write(dir.join("8192x8192-jpeg.jpg"), out).unwrap();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--big") {
        write_big(std::path::Path::new(&args[2]));
        return;
    }
    let file = &args[1];
    let params = hy4f_image::HyV4VisionParams::image().apply_preprocessor_config(&hy4f_image::vllm_processor::ImageProcessorConfig {
        min_pixels: Some(4096),
        max_pixels: Some(4_194_304),
        image_mean: Some([0.5; 3]),
        image_std: Some([0.5; 3]),
        ..Default::default()
    });
    let bytes = std::fs::read(file).unwrap();
    let rss_before = status_kib("VmRSS:");
    std::fs::write("/proc/self/clear_refs", "5").unwrap();
    let (c0, t0) = (cpu_seconds(), Instant::now());
    let source = hy4f_image::decode(&bytes).unwrap();
    let t_decode = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let resized = hy4f_image::resize(&params, &source).unwrap();
    let t_resize = t1.elapsed().as_secs_f64();
    let (sw, sh) = (source.width, source.height);
    drop(source);
    let t2 = Instant::now();
    let ids = vec![1, hy4f_image::IMAGE_START_TOKEN_ID, hy4f_image::IMAGE_TOKEN_ID, hy4f_image::IMAGE_END_TOKEN_ID, 2];
    let (out, mm) = hy4f_image::expand(&params, ids, vec![resized]).unwrap();
    let t_expand = t2.elapsed().as_secs_f64();
    let wall = t0.elapsed().as_secs_f64();
    let cpu = cpu_seconds() - c0;
    let peak = status_kib("VmHWM:");
    println!(
        "{}",
        serde_json::json!({
            "file": std::path::Path::new(file).file_name().unwrap().to_string_lossy(),
            "encoded_mib": bytes.len() as f64 / (1 << 20) as f64,
            "source": [sw, sh],
            "resized": [mm[0].shape[1], mm[0].shape[0]],
            "pads": out.len() - 4,
            "decode_s": t_decode, "resize_s": t_resize, "expand_hash_s": t_expand,
            "wall_s": wall, "cpu_s": cpu,
            "rss_before_mib": rss_before as f64 / 1024.0,
            "peak_rss_mib": peak as f64 / 1024.0,
            "peak_over_before_mib": (peak.saturating_sub(rss_before)) as f64 / 1024.0,
        })
    );
}
