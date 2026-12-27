//! The single compile-time selection point: exactly one model feature and
//! one hardware feature per build, and the rest of the code is generic over
//! `B: ModelBackend` with static dispatch (no runtime model choice).
//!
//! This file and `crates/inferground/Cargo.toml` are the only files under
//! `crates/` allowed to name models (scripts/model-isolation-allowlist.txt).
//! Everything else is generic over `B: ModelBackend`.

use inferground_backend::HwId;

#[cfg(ig_model_error = "none")]
compile_error!(
    "inferground: select exactly one model feature: model-glm53, model-dsv4pro, model-dsv41f, model-hy4, model-hy4f, model-mimo26f or model-glm53f \
     (model-mock for CPU protocol tests), e.g. --features \"model-glm53,hw-b200x8\""
);
#[cfg(ig_model_error = "many")]
compile_error!(
    "inferground: more than one model feature enabled; choose exactly one of model-glm53, \
     model-dsv4pro, model-dsv41f, model-hy4, model-hy4f, model-mimo26f, model-glm53f, model-mock"
);
#[cfg(ig_hw_error = "none")]
compile_error!("inferground: select exactly one hardware feature: hw-b200x8");
#[cfg(ig_hw_error = "many")]
compile_error!("inferground: more than one hardware feature enabled; choose exactly one of hw-b200x8");

// --- model axis -------------------------------------------------------------

#[cfg(ig_model = "mock")]
pub type Selected = inferground_backend::mock::MockBackend;

#[cfg(ig_model = "glm53")]
pub type Selected = glm53_serve::Backend;

#[cfg(ig_model = "dsv4pro")]
pub type Selected = dsv4pro_serve::Backend;

#[cfg(ig_model = "dsv41f")]
pub type Selected = dsv41f_serve::Backend;

#[cfg(ig_model = "hy4")]
pub type Selected = hy4_serve::Backend;

#[cfg(ig_model = "hy4f")]
pub type Selected = hy4f_serve::Backend;

#[cfg(ig_model = "mimo26f")]
pub type Selected = mimo26f_serve::Backend;

#[cfg(ig_model = "glm53f")]
pub type Selected = glm53f_serve::Backend;

// Fallback so that a selection error reports only the compile_error above.
#[cfg(not(any(ig_model = "mock", ig_model = "glm53", ig_model = "dsv4pro", ig_model = "dsv41f", ig_model = "hy4", ig_model = "hy4f", ig_model = "mimo26f", ig_model = "glm53f")))]
pub type Selected = inferground_backend::mock::MockBackend;

// --- test data (model specific, so it lives in this file) ------------------

/// A minimal weights directory the selected backend's `profile()` accepts
/// (config.json, tokenizer.json; no weights), for config-resolution tests.
#[cfg(ig_model = "mock")]
#[cfg(test)]
pub const PROFILE_FIXTURE: Option<&str> = Some(concat!(env!("CARGO_MANIFEST_DIR"), "/../inferground-backend/fixtures/mock-weights"));
#[cfg(ig_model = "dsv41f")]
#[cfg(test)]
pub const PROFILE_FIXTURE: Option<&str> =
    Some(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/dsv41f/b200x8/dsv41f-serve/tests/fixtures/profile-min"));
#[cfg(ig_model = "hy4")]
#[cfg(test)]
pub const PROFILE_FIXTURE: Option<&str> =
    Some(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/hy4/b200x8/hy4-serve/tests/fixtures/profile-min"));
#[cfg(ig_model = "hy4f")]
#[cfg(test)]
pub const PROFILE_FIXTURE: Option<&str> =
    Some(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/hy4f/b200x8/hy4f-serve/tests/fixtures/profile-min"));
#[cfg(ig_model = "mimo26f")]
#[cfg(test)]
pub const PROFILE_FIXTURE: Option<&str> =
    Some(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/mimo26f/b200x8/mimo26f-serve/tests/fixtures/profile-min"));
#[cfg(ig_model = "glm53f")]
#[cfg(test)]
pub const PROFILE_FIXTURE: Option<&str> =
    Some(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/glm53f/b200x8/glm53f-serve/tests/fixtures/profile-min"));
#[cfg(not(any(ig_model = "mock", ig_model = "dsv41f", ig_model = "hy4", ig_model = "hy4f", ig_model = "mimo26f", ig_model = "glm53f")))]
#[cfg(test)]
pub const PROFILE_FIXTURE: Option<&str> = None;

/// A `--config` override of the right type that the backend's
/// `validate_config` must refuse.
#[cfg(ig_model = "dsv41f")]
#[cfg(test)]
pub const INVALID_SCHED_OVERRIDE: Option<&str> = Some("[scheduler]\nspeculative_nextn = 3\n");
#[cfg(ig_model = "hy4")]
#[cfg(test)]
pub const INVALID_SCHED_OVERRIDE: Option<&str> = Some("[scheduler]\nkv_cache_dtype = \"bf16\"\n");
#[cfg(ig_model = "hy4f")]
#[cfg(test)]
pub const INVALID_SCHED_OVERRIDE: Option<&str> = Some("[scheduler]\nkv_cache_dtype = \"int4\"\n");
#[cfg(not(any(ig_model = "dsv41f", ig_model = "hy4", ig_model = "hy4f")))]
#[cfg(test)]
pub const INVALID_SCHED_OVERRIDE: Option<&str> = None;

/// Model id compiled into this binary.
pub const MODEL: &str = env!("IG_BUILD_MODELS");

// --- hardware axis ----------------------------------------------------------

/// Hardware profile compiled into this binary.
#[cfg(ig_hw = "b200x8")]
pub const HW: HwId = HwId("b200x8");
#[cfg(not(ig_hw = "b200x8"))]
pub const HW: HwId = HwId("unknown");

/// GPUs the hardware profile requires.
#[cfg(ig_hw = "b200x8")]
pub const HW_GPUS: u32 = 8;
#[cfg(not(ig_hw = "b200x8"))]
pub const HW_GPUS: u32 = 0;
