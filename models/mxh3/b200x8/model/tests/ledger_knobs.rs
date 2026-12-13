//! FAKE-SKIP-CHECKS A25: h3-cudnn-conv.cpp `parse_knobs` refuses a knob whose name is not in its `kKnobs` table
//! ("unknown knob", lines 70 / 83). The fake device never parses a knob string, so this checks on the host that
//! every knob name in every conv plan mxh3 sends (the vision and audio ledgers, the VAE-encoder plan table, the VAE
//! patch-embed conv) is one `kKnobs` lists, and that each item has the `NAME=value` form `parse_knobs` needs.
//! English-only code.

const CONV_CPP: &str = include_str!("../../ig-kernels/cuda/h3-cudnn-conv.cpp");
const VISION_PLANS: &str = include_str!("../src/sgl_vision_plans.txt");
const AUDIO_PLANS: &str = include_str!("../src/sgl_audio_plans.txt");
const VAE_ENC: &str = include_str!("../src/sgl_vae_enc.rs");
const VAE: &str = include_str!("../src/sgl_vae.rs");

/// The names of `kKnobs[] = { {"NAME", CUDNN_KNOB_TYPE_NAME}, ... };`.
fn known_knobs() -> Vec<String> {
    let start = CONV_CPP.find("const KnobName kKnobs[] = {").expect("kKnobs table");
    let body = &CONV_CPP[start..start + CONV_CPP[start..].find("};").expect("end of kKnobs")];
    let mut names = Vec::new();
    for part in body.split("{\"").skip(1) {
        let (name, rest) = part.split_once('"').expect("quoted knob name");
        // the table pairs each name with its own CUDNN_KNOB_TYPE_ constant
        assert!(rest.trim_start_matches([',', ' ']).starts_with(&format!("CUDNN_KNOB_TYPE_{name}}}")), "{name}");
        names.push(name.to_string());
    }
    names
}

/// Every `knobs: "..."` string literal of a Rust source.
fn rust_knob_strings(src: &str) -> Vec<&str> {
    src.split("knobs: \"").skip(1).map(|s| &s[..s.find('"').expect("closing quote")]).collect()
}

fn check(spec: &str, known: &[String], at: &str, bad: &mut Vec<String>) {
    for item in spec.split(',').filter(|s| !s.is_empty()) {
        match item.split_once('=') {
            Some((name, value)) if value.parse::<i64>().is_ok() => {
                if !known.iter().any(|k| k == name) {
                    bad.push(format!("{at}: unknown knob {name:?} in {spec:?}"));
                }
            }
            _ => bad.push(format!("{at}: bad knob item {item:?} in {spec:?}")),
        }
    }
}

#[test]
fn every_ledger_knob_is_one_parse_knobs_accepts() {
    let known = known_knobs();
    assert!(known.len() >= 18 && ["USE_TEX", "IDX_MODE", "SPECFILT", "LDGA", "TILE_CGA_N"].iter()
        .all(|k| known.iter().any(|n| n == k)), "{known:?}");
    let mut bad = Vec::new();
    let mut seen = 0usize;
    // vision: `conv <S> <engine> <knobs> <workspace>`
    for l in VISION_PLANS.lines().filter(|l| l.starts_with("conv ")) {
        let f: Vec<&str> = l.split_whitespace().collect();
        assert_eq!(f.len(), 5, "vision ledger line {l:?}");
        check(f[3], &known, "vision ledger", &mut bad);
        seen += 1;
    }
    // audio: `... knobs=<knobs>`, `-` for a plan without knobs
    for l in AUDIO_PLANS.lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
        let spec = l.split_whitespace().find_map(|t| t.strip_prefix("knobs=")).unwrap_or_else(|| panic!("{l:?}"));
        if spec != "-" {
            check(spec, &known, "audio ledger", &mut bad);
        }
        seen += 1;
    }
    for (name, src) in [("sgl_vae_enc.rs", VAE_ENC), ("sgl_vae.rs", VAE)] {
        let specs = rust_knob_strings(src);
        assert!(!specs.is_empty(), "{name}: no knob strings found");
        for spec in specs {
            check(spec, &known, name, &mut bad);
            seen += 1;
        }
    }
    assert!(bad.is_empty(), "{} bad knob items:\n{}", bad.len(), bad.join("\n"));
    assert!(seen > 3246, "only {seen} plans checked");
}
