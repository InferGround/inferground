//! Stop-token sets and the per-request finish rule. The rule lives in ig-engine
//! (`pro_stop`), where the live planner applies it to every request; this module
//! re-exports it and maps its finish to the C2 one.
use inferground_backend::Finish;

#[cfg(target_os = "linux")]
pub use ig_engine::pro_stop::{Committed, Progress, StopFinish, StopSet};

// Without ig-engine (it is a Linux-only dependency) the same source file.
#[cfg(not(target_os = "linux"))]
#[path = "../../ig-engine/src/pro_stop.rs"]
mod rule;
#[cfg(not(target_os = "linux"))]
pub use rule::{Committed, Progress, StopFinish, StopSet};

/// The C2 finish of a rule finish.
pub fn finish(finish: StopFinish) -> Finish {
    match finish {
        StopFinish::Length => Finish::Length,
        StopFinish::Stop(token) => Finish::Stop(token),
    }
}
