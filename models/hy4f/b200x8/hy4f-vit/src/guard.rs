//! Refusal to run with the GPUs hidden, before anything opens CUDA.
//!
//! The same rule as the hy4f front's guard (`hy4f-engine/src/serve_front.rs`,
//! `refuse_hidden_gpus`): a process started with `IG_NO_CUDA=1` or with `CUDA_VISIBLE_DEVICES`
//! set to the empty string is a CPU-side run (scripts/hy4f/cpu-only.sh sets both), and a device
//! program started that way must not try the GPU at all. The binary calls [`refuse_hidden_gpus`]
//! first and opens `libhy4f_vit.so` (and with it the CUDA libraries) only after it passed.

/// The start of the refusal message (tests and log scrapers match on it).
pub const HIDDEN_GPUS_REFUSAL: &str = "hy4f-vit: refusing to start: the GPUs are hidden";

/// `Err(message)` when `var` (a variable of this process, `None` when unset) says the GPUs are
/// hidden: `IG_NO_CUDA` set to anything but the empty string or `0`, or `CUDA_VISIBLE_DEVICES`
/// set to the empty string (or only blanks).
pub fn refuse_hidden_gpus(var: impl Fn(&str) -> Option<String>) -> Result<(), String> {
    let mut why = Vec::new();
    if let Some(v) = var("IG_NO_CUDA") {
        if !v.is_empty() && v != "0" {
            why.push(format!("IG_NO_CUDA={v}"));
        }
    }
    if let Some(v) = var("CUDA_VISIBLE_DEVICES") {
        if v.trim().is_empty() {
            why.push("CUDA_VISIBLE_DEVICES is set to the empty string".to_owned());
        }
    }
    if why.is_empty() {
        return Ok(());
    }
    Err(format!(
        "{HIDDEN_GPUS_REFUSAL} ({}); nothing was opened. This program runs the vision tower on a GPU: \
         start it with the GPUs visible (IG_NO_CUDA unset, CUDA_VISIBLE_DEVICES unset or naming them).",
        why.join(" and ")
    ))
}

/// A variable of this process for [`refuse_hidden_gpus`].
pub fn process_variable(name: &str) -> Option<String> {
    std::env::var_os(name).map(|v| v.to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |k| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| (*v).to_owned())
    }

    #[test]
    fn hidden_gpus_are_refused() {
        assert!(refuse_hidden_gpus(env(&[("IG_NO_CUDA", "1")])).is_err());
        assert!(refuse_hidden_gpus(env(&[("CUDA_VISIBLE_DEVICES", "")])).is_err());
        assert!(refuse_hidden_gpus(env(&[("CUDA_VISIBLE_DEVICES", "  ")])).is_err());
        let both = refuse_hidden_gpus(env(&[("IG_NO_CUDA", "1"), ("CUDA_VISIBLE_DEVICES", "")])).unwrap_err();
        assert!(both.starts_with(HIDDEN_GPUS_REFUSAL) && both.contains("IG_NO_CUDA=1 and CUDA_VISIBLE_DEVICES"));
        // User-facing text: what to do instead, nothing about how a deployment schedules GPUs.
        let lower = both.to_lowercase();
        assert!(!lower.contains("broker") && !lower.contains("lease"), "{both}");
    }

    #[test]
    fn visible_gpus_pass() {
        assert!(refuse_hidden_gpus(env(&[])).is_ok());
        assert!(refuse_hidden_gpus(env(&[("CUDA_VISIBLE_DEVICES", "0")])).is_ok());
        assert!(refuse_hidden_gpus(env(&[("IG_NO_CUDA", "0"), ("CUDA_VISIBLE_DEVICES", "3")])).is_ok());
        assert!(refuse_hidden_gpus(env(&[("IG_NO_CUDA", "")])).is_ok());
    }
}
