//! The arm D program refuses to start when the GPUs are hidden, before it opens anything CUDA:
//! run with IG_NO_CUDA=1 and/or CUDA_VISIBLE_DEVICES="" (as scripts/hy4f/cpu-only.sh sets them)
//! it exits 3 with the refusal message, and the dynamic loader's own trace (LD_DEBUG=libs) shows
//! that no CUDA library and no libhy4f_vit.so was even looked up. The arguments name directories
//! that do not exist, so even a broken guard would stop on the host before the library is opened.

use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_hy4f-vit-arm");

fn run(env: &[(&str, Option<&str>)]) -> (i32, String) {
    let mut cmd = Command::new(BIN);
    cmd.args(["--ckpt", "no-such-ckpt", "--inputs", "no-such-inputs", "--out", "no-such-out", "--images", "A"]);
    cmd.env("LD_DEBUG", "libs");
    for (k, v) in env {
        match v {
            Some(v) => cmd.env(k, v),
            None => cmd.env_remove(k),
        };
    }
    let out = cmd.output().expect("run the arm D program");
    (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stderr).into_owned())
}

fn assert_refused(code: i32, stderr: &str, why: &str) {
    assert_eq!(code, 3, "expected the refusal exit code 3:\n{stderr}");
    assert!(stderr.contains(hy4f_vit::guard::HIDDEN_GPUS_REFUSAL) && stderr.contains(why), "{stderr}");
    let refusal: Vec<&str> = stderr.lines().filter(|l| l.contains(hy4f_vit::guard::HIDDEN_GPUS_REFUSAL)).collect();
    assert_eq!(refusal.len(), 1, "{stderr}");
    let lower = refusal[0].to_lowercase();
    assert!(!lower.contains("broker") && !lower.contains("lease"), "the refusal names the broker or a lease: {}", refusal[0]);
    for lib in ["libcuda", "libcudart", "libcublas", "libnvidia", "libhy4f_vit"] {
        assert!(!stderr.contains(lib), "{lib} was looked up before the refusal:\n{stderr}");
    }
    assert!(!std::path::Path::new("no-such-out").exists(), "the refusal created the output directory");
}

#[test]
fn refuses_with_both_variables() {
    let (code, err) = run(&[("IG_NO_CUDA", Some("1")), ("CUDA_VISIBLE_DEVICES", Some(""))]);
    assert_refused(code, &err, "IG_NO_CUDA=1 and CUDA_VISIBLE_DEVICES is set to the empty string");
}

#[test]
fn refuses_with_ds_no_cuda_alone() {
    // CUDA_VISIBLE_DEVICES removed: IG_NO_CUDA alone refuses.
    let (code, err) = run(&[("IG_NO_CUDA", Some("1")), ("CUDA_VISIBLE_DEVICES", None)]);
    assert_refused(code, &err, "IG_NO_CUDA=1");
}

#[test]
fn refuses_with_empty_visible_devices_alone() {
    let (code, err) = run(&[("IG_NO_CUDA", None), ("CUDA_VISIBLE_DEVICES", Some(""))]);
    assert_refused(code, &err, "CUDA_VISIBLE_DEVICES is set to the empty string");
}

#[test]
fn the_program_links_no_cuda_library() {
    // The ELF's NEEDED entries (readelf from binutils); the CUDA libraries come only through
    // libhy4f_vit.so, opened with dlopen after the guard.
    let out = Command::new("readelf").args(["-d", BIN]).output().expect("readelf");
    let text = String::from_utf8_lossy(&out.stdout);
    let needed: Vec<&str> = text.lines().filter(|l| l.contains("(NEEDED)")).collect();
    assert!(!needed.is_empty(), "no NEEDED entries read:\n{text}");
    for l in &needed {
        assert!(!l.contains("cuda") && !l.contains("cublas") && !l.contains("hy4f_vit"), "{l}");
    }
}
