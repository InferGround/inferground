//! Decode each `<name>.jpg` of a directory with `inferground_image::decode` and compare it with
//! Pillow's `<name>.pil` (raw RGB), per `cases.json` entry (`name`, `subsampling`), as
//! the image-preprocessing parity tool's gen_jpeg_cases.py writes them.
//! Needs the `jpeg` feature and INFERGROUND_LIBJPEG_TURBO_SRC.
fn main() {
    let dir = std::env::args().nth(1).expect("usage: jpeg_compare DIR");
    let cases: serde_json::Value = serde_json::from_slice(&std::fs::read(format!("{dir}/cases.json")).unwrap()).unwrap();
    let mut by_kind: std::collections::BTreeMap<String, (u64, u64, u8, u64)> = Default::default();
    for case in cases.as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let image = inferground_image::decode(&std::fs::read(format!("{dir}/{name}.jpg")).unwrap(), 1 << 32).unwrap();
        let pil = std::fs::read(format!("{dir}/{name}.pil")).unwrap();
        assert_eq!(image.data.len(), pil.len(), "{name}");
        let kind = format!("subsampling={} progressive={}", case["subsampling"], case.get("progressive").and_then(|v| v.as_bool()).unwrap_or(false));
        let g = by_kind.entry(kind).or_default();
        g.3 += 1;
        for (a, b) in image.data.iter().zip(&pil) {
            g.0 += 1;
            g.1 += u64::from(a == b);
            g.2 = g.2.max(a.abs_diff(*b));
        }
    }
    let mut all_exact = true;
    for (kind, (n, exact, max, images)) in by_kind {
        all_exact &= exact == n;
        println!("{kind} images={images} values={n} exact={exact} max_diff={max}");
    }
    println!("{}", if all_exact { "JPEG_PARITY_EXACT" } else { "JPEG_PARITY_DIFF" });
}
