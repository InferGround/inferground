//! Resize each case with fast_image_resize and compare against Pillow's output.
use fast_image_resize::images::Image;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};

fn main() {
    let dir = std::env::args().nth(1).expect("data dir");
    let alg = std::env::args().nth(2).unwrap_or_else(|| "catmullrom".into());
    let filter = match alg.as_str() {
        "catmullrom" => FilterType::CatmullRom,
        "mitchell" => FilterType::Mitchell,
        other => panic!("unknown filter {other}"),
    };
    let cases: serde_json::Value = serde_json::from_slice(&std::fs::read(format!("{dir}/cases.json")).unwrap()).unwrap();
    let mut resizer = Resizer::new();
    let (mut total, mut le1, mut exact, mut worst) = (0u64, 0u64, 0u64, 0u8);
    let mut worst_case = String::new();
    let mut per_case_min = 1.0f64;
    let mut groups: std::collections::BTreeMap<String, (u64, u64, u8)> = Default::default();
    for case in cases.as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let (sw, sh) = (case["src"][0].as_u64().unwrap() as u32, case["src"][1].as_u64().unwrap() as u32);
        let (dw, dh) = (case["dst"][0].as_u64().unwrap() as u32, case["dst"][1].as_u64().unwrap() as u32);
        let src = std::fs::read(format!("{dir}/{name}.src")).unwrap();
        let pil = std::fs::read(format!("{dir}/{name}.pil")).unwrap();
        let src = Image::from_vec_u8(sw, sh, src, PixelType::U8x3).unwrap();
        let mut dst = Image::new(dw, dh, PixelType::U8x3);
        let options = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(filter));
        if std::env::var("TWO_PASS").is_ok() {
            // Pillow order: horizontal pass into a uint8 image, then vertical.
            let mut mid = Image::new(dw, sh, PixelType::U8x3);
            resizer.resize(&src, &mut mid, &options).unwrap();
            resizer.resize(&mid, &mut dst, &options).unwrap();
        } else {
            resizer.resize(&src, &mut dst, &options).unwrap();
        }
        let ours = dst.buffer();
        assert_eq!(ours.len(), pil.len(), "{name}");
        let (mut c_le1, mut c_max) = (0u64, 0u8);
        for (a, b) in ours.iter().zip(&pil) {
            let d = a.abs_diff(*b);
            c_max = c_max.max(d);
            c_le1 += u64::from(d <= 1);
            exact += u64::from(d == 0);
        }
        total += ours.len() as u64;
        let dir_tag = if (dw as u64) * (dh as u64) < (sw as u64) * (sh as u64) { "down" } else { "up" };
        let key = format!("kind{}-{dir_tag}", case["kind"]);
        let g = groups.entry(key).or_default();
        g.0 += ours.len() as u64;
        g.1 += c_le1;
        g.2 = g.2.max(c_max);
        le1 += c_le1;
        per_case_min = per_case_min.min(c_le1 as f64 / ours.len() as f64);
        if c_max > worst {
            worst = c_max;
            worst_case = format!("{name} {sw}x{sh}->{dw}x{dh} kind={}", case["kind"]);
        }
    }
    println!(
        "{}",
        serde_json::json!({
            "filter": alg, "values": total,
            "exact_frac": exact as f64 / total as f64,
            "le1_frac": le1 as f64 / total as f64,
            "worst_case_le1_frac": per_case_min,
            "max_abs_diff": worst, "max_case": worst_case,
            "groups": groups.iter().map(|(k, g)| (k.clone(), serde_json::json!({"le1_frac": g.1 as f64 / g.0 as f64, "max": g.2}))).collect::<serde_json::Map<_, _>>(),
        })
    );
}
