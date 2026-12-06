//! Decode each JPEG with the `image` crate and compare against Pillow's decode.
fn main() {
    let dir = std::env::args().nth(1).expect("dir");
    let cases: serde_json::Value = serde_json::from_slice(&std::fs::read(format!("{dir}/cases.json")).unwrap()).unwrap();
    let mut by_sub: std::collections::BTreeMap<u64, (u64, u64, u64, u8)> = Default::default();
    for case in cases.as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let img = image::load_from_memory(&std::fs::read(format!("{dir}/{name}.jpg")).unwrap()).unwrap().to_rgb8();
        let pil = std::fs::read(format!("{dir}/{name}.pil")).unwrap();
        assert_eq!(img.as_raw().len(), pil.len());
        let g = by_sub.entry(case["subsampling"].as_u64().unwrap()).or_default();
        for (a, b) in img.as_raw().iter().zip(&pil) {
            let d = a.abs_diff(*b);
            g.0 += 1;
            g.1 += u64::from(d == 0);
            g.2 += u64::from(d <= 1);
            g.3 = g.3.max(d);
        }
    }
    for (sub, g) in by_sub {
        println!("subsampling={sub} exact={:.6} le1={:.6} max={}", g.1 as f64 / g.0 as f64, g.2 as f64 / g.0 as f64, g.3);
    }
}
