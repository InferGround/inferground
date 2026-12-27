//! DeepSeek-V4-Pro serving backend for the single `inferground` binary.
//!
//! `Backend` implements the `ModelBackend` and `Prepare` traits of
//! `inferground-backend`; `crates/inferground` selects it with `model-dsv4pro`.
//!
//! - `backend`: admission, cancellation, event delivery and group failure
//!   around the live step engine (`StepEngine`).
//! - `engine`: the live engine, the `ig-pro-serve` batcher driven one round at
//!   a time (Linux only).
//! - `profile`: compile-time profile and the official scheduler defaults.
//! - `stop`: stop-id sets and the finish rule shared with the planner.
//! - `cache_spec`: Pro pool components and sidecars for the shared cache
//!   framework.
//! - `malloc`: returns the serving process's free heap memory to the system and
//!   samples it for `/metrics` (Linux only).
//! - `sampling`: per-row device sampling parameters and the kernel ABI.
//! - `prepare`: run-artifact inventory (K/W/R) and the `Prepare` impl.
pub mod backend;
pub use ig_engine::pro_host_tier::cache_spec;
#[cfg(target_os = "linux")]
pub mod engine;
pub use ig_engine::pro_host_tier::host_tier;
pub mod kernels;
#[cfg(target_os = "linux")]
pub mod launch;
pub use ig_engine::pro_host_tier::kv_alloc;
#[cfg(target_os = "linux")]
pub mod malloc;
pub mod official;
pub mod prepare;
pub mod profile;
pub mod sampling;
pub mod stop;

pub use backend::Backend;

/// A release tool under `tools/` (asset collector, launch relocation) that some tests check
/// the public files against. The public tree does not carry these tools, so they are read at
/// run time, not compiled in: absent in the public tree, the tool-side half of a test is
/// skipped; absent from the internal tree (which keeps `scripts/oss/internal/`, never
/// exported), the test fails instead of skipping.
#[cfg(test)]
pub(crate) fn internal_tool(name: &str) -> Option<String> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let path = dir.join("tools").join(name);
    match std::fs::read_to_string(&path) {
        Ok(text) => Some(text),
        Err(_) => {
            let internal = dir.ancestors().any(|a| a.join("scripts/oss/internal").is_dir());
            assert!(!internal, "{} is missing from the internal tree", path.display());
            eprintln!("skipped: tools/{name} is an internal release tool, not part of this tree");
            None
        }
    }
}

#[cfg(test)]
mod build_caps_tests {
    /// The official build switches reach the kernels and the engine through this crate's
    /// dependency features; a declarations-only build (cuda = false) leaves them off, as
    /// it links neither library.
    #[test]
    fn the_official_build_switches_are_compiled_in() {
        let caps: std::collections::BTreeMap<_, _> = ig_engine::build_caps().into_iter().collect();
        let on = caps["cuda"];
        if std::env::var("IG_FP8_GEMM").as_deref() != Ok("1") && std::env::var("IG_DENSE_LT").as_deref() != Ok("1") {
            assert_eq!(caps["fp8_gemm"], on);
            assert_eq!(caps["dense_lt"], on);
        }
        assert_eq!(caps["verify_lanes"], "2");
        for off in ["trtllm_fp4", "ep_deepe_cabi", "ep_ll", "dense_fp8"] {
            assert_eq!(caps[off], "false", "{off}");
        }
        if std::env::var_os("IG_CUDA_ARCH").is_none() {
            assert_eq!(caps["cuda_archs"], if cfg!(feature = "hw-b200x8") { "100a" } else { "default" });
        }
    }
}
