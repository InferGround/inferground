//! The kernel groups reach an installed tree only through `kernels.toml`: every group the serve launch opens (`serve_launch::KERNEL_GROUPS`, plus the FlashInfer
//! cubin wheel the sdk group reads its FMHA cubins from) is exactly one `kind = "kernel"`
//! artifact with dest `glm53f/<group>`, and every release-asset entry matches its spec in
//! `assets/<group>.toml` (scripts/oss/release-assets.py pack --lock wrote it from that spec).
use glm53f_engine::serve_launch::KERNEL_GROUPS;
use std::collections::BTreeMap;
use std::path::Path;

/// `key = "value"` pairs of each `[[header]]` table of a machine-written TOML file (string
/// values only; comments and other values are skipped).
fn tables(text: &str, header: &str) -> Vec<BTreeMap<String, String>> {
    let mut out: Vec<BTreeMap<String, String>> = Vec::new();
    // Inside a `header` table (not before the first one, nor in any other table).
    let mut inside = false;
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            inside = line == header;
            if inside {
                out.push(BTreeMap::new());
            }
            continue;
        }
        let (true, Some(table), Some((key, value))) = (inside, out.last_mut(), line.split_once(" = ")) else {
            continue;
        };
        if let Some(rest) = value.strip_prefix('"') {
            if let Some(end) = rest.find('"') {
                table.insert(key.trim().to_owned(), rest[..end].to_owned());
            }
        }
    }
    out
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

#[test]
fn every_kernel_group_is_one_pinned_artifact_and_matches_its_spec() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let artifacts = tables(&read(&dir.join("kernels.toml")), "[[artifact]]");
    let kernels: Vec<&BTreeMap<String, String>> =
        artifacts.iter().filter(|a| a.get("kind").map(String::as_str) == Some("kernel")).collect();
    let mut dests: Vec<&str> = kernels.iter().map(|a| a["dest"].as_str()).collect();
    dests.sort_unstable();
    let mut want: Vec<String> = KERNEL_GROUPS.iter().chain(&["flashinfer-cubin"]).map(|g| format!("glm53f/{g}")).collect();
    want.sort_unstable();
    assert_eq!(dests, want, "kind = \"kernel\" dests of kernels.toml");

    let assets = "https://github.com/InferGround/inferground/releases/download/assets/";
    for g in KERNEL_GROUPS {
        let entry = kernels.iter().find(|a| a["dest"] == format!("glm53f/{g}")).unwrap();
        let specs = tables(&read(&dir.join("assets").join(format!("{g}.toml"))), "[[asset]]");
        assert_eq!(specs.len(), 1, "{g}: one asset per spec");
        let spec = &specs[0];
        assert_eq!(spec["name"], *g, "{g}: spec name");
        assert_eq!(spec["dest"], format!("glm53f/{g}"), "{g}: spec dest");
        assert_eq!(entry["name"], *g, "{g}: artifact name");
        assert_eq!(entry["version"], spec["version"], "{g}: the lock pins the spec's content digest");
        assert_eq!(entry["url"], format!("{assets}glm53f-{g}-{}.tar.gz", spec["version"]), "{g}: url");
        assert_eq!(entry["sha256"].len(), 64, "{g}: sha256");
        // The regenerate scripts under scripts/glm53f are internal-tree files (the public
        // snapshot does not ship scripts/glm53f); the collector under tools/ ships.
        let regenerate = dir.join("../../../..").join(&spec["regenerate"]);
        if spec["regenerate"].starts_with("models/") || dir.join("../../../../scripts/glm53f").is_dir() {
            assert!(regenerate.is_file(), "{g}: regenerate {}", spec["regenerate"]);
        }
    }
    // Nothing in assets/ that the launch does not open (besides the release-asset SCOPE marker).
    for e in std::fs::read_dir(dir.join("assets")).unwrap() {
        let name = e.unwrap().file_name().into_string().unwrap();
        if name == "SCOPE" {
            assert_eq!(read(&dir.join("assets/SCOPE")).trim(), "glm53f", "assets/SCOPE");
            continue;
        }
        let group = name.strip_suffix(".toml").unwrap_or(&name);
        assert!(KERNEL_GROUPS.contains(&group), "assets/{name} is no kernel group");
    }
}

#[test]
fn the_table_reader_takes_string_values_of_its_tables_only() {
    let t = tables("[[x]]\na = \"1\" # c\nb = 2\n[y]\nc = \"3\"\n[[x]]\nd = \"4\"\n", "[[x]]");
    assert_eq!(t.len(), 2);
    assert_eq!(t[0].get("a").map(String::as_str), Some("1"));
    assert!(t[0].get("b").is_none() && t[0].get("c").is_none());
    assert_eq!(t[1].get("d").map(String::as_str), Some("4"));
}
