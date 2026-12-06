//! A debug gate that turns a host synchronisation or device read-back
//! inside the forward into a failure instead of a wait.
//!
//! Why this exists: DeepInfer's forward is wrapped in `forbid_cuda_sync()`
//! (`deepinfer/worker/model_runner.py:321-325`, `utils.py:119-132`), which sets
//! torch's sync-debug mode to `error`; any synchronisation inside the forward
//! fails at its call site rather than being paid for. Our port has the same
//! requirement (no host synchronisation inside the forward), but no equivalent
//! gate: a read-back is a silent wait. With `DS41F_FORBID_SYNC=1` the gate below
//! fails closed on the first `cudaDeviceSynchronize`, stream/event wait, or D2H
//! read-back executed while a forward is on the stack.
//!
//! Scope: the guard is armed only around the forward body (`walk_model` and
//! `decode_kv_step`), not around the step bracket. The bracket's own
//! `device_sync` is how the step attribution starts from an idle device; it is
//! outside the captured region and outside this gate.
//!
//! Off by default. The environment switch arms the gate only for the duration of
//! a forward ([`enter_if_requested`]); a test can arm it directly with
//! [`set_forbid`] without touching the environment.
//!
//! English-only code (gate: scripts/check-code-english.sh).

use core::panic::Location;
use std::cell::Cell;

thread_local! {
    /// `None` means "read the environment on first use"; `Some(v)` is the
    /// thread's current decision. Thread-local because the reference's capture
    /// mode is thread-local and because parallel tests must not see each
    /// other's gate.
    static ENABLED: Cell<Option<bool>> = const { Cell::new(None) };
}

/// The environment switch's name. `1` or `true` arms the gate.
pub const ENV: &str = "DS41F_FORBID_SYNC";

fn env_on() -> bool {
    matches!(std::env::var(ENV).as_deref(), Ok("1") | Ok("true"))
}

/// Whether the gate is armed on this thread.
///
/// The scope is the guard [`enter`] installs, not the environment. With
/// `DS41F_FORBID_SYNC=1` the forward arms the gate on entry and restores it on
/// return, so a synchronisation outside a forward — the load-time prestage, the
/// step bracket, the model tail — is not a failure. Reading the environment
/// here instead made the switch process-wide, which the first device inventory
/// caught: a device run tripped on `upload_staged_experts` during
/// `prestage_expert_tables`, before any forward was on the stack.
pub fn enabled() -> bool {
    ENABLED.with(|slot| slot.get().unwrap_or(false))
}

/// Arms or disarms the gate on this thread. Tests call this directly; the CLI
/// reaches it only through the environment and [`enter_if_requested`].
pub fn set_forbid(on: bool) {
    ENABLED.with(|slot| slot.set(Some(on)));
}

/// Fails when the gate is armed. `#[track_caller]` makes the panic name the
/// model site that asked for the sync, not this helper.
#[track_caller]
pub fn check(op: &str) {
    if enabled() {
        let at = Location::caller();
        if audit() {
            note_site(op, at);
            return;
        }
        fail(op, at);
    }
}

/// The same check with a location already captured by a `#[track_caller]`
/// caller, so the panic names the read-back's site and not an intermediate.
pub fn check_at(op: &str, at: &'static Location<'static>) {
    if enabled() {
        if audit() {
            note_site(op, at);
            return;
        }
        fail(op, at);
    }
}

/// `DS41F_SYNC_AUDIT=1` turns the gate into an inventory: every site that would
/// fail is printed once (file:line and the operation) and the forward continues,
/// paying the wait. One run then names every host dependency instead of the
/// first one; the switch is for enumeration, and the fail-closed default stays.
pub fn audit() -> bool {
    static AUDIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AUDIT.get_or_init(|| {
        matches!(
            std::env::var("DS41F_SYNC_AUDIT").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

fn note_site(op: &str, at: &Location<'_>) {
    use std::sync::Mutex;
    static SEEN: Mutex<Option<std::collections::HashSet<(String, u32, String)>>> = Mutex::new(None);
    let key = (at.file().to_string(), at.line(), op.to_string());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let set = seen.get_or_insert_with(std::collections::HashSet::new);
    if set.insert(key) {
        eprintln!(
            "SYNCGATE-AUDIT {op} at {}:{} (wait paid, forward continues)",
            at.file(),
            at.line()
        );
    }
}

fn fail(op: &str, at: &Location<'_>) -> ! {
    panic!(
        "{ENV}: {op} at {}:{} would wait inside the forward; a host dependency \
         must be removed or moved outside the region, not paid for",
        at.file(),
        at.line()
    );
}

/// Restores the previous gate state when dropped. Returned by [`enter`].
pub struct Guard {
    previous: bool,
}

impl Drop for Guard {
    fn drop(&mut self) {
        set_forbid(self.previous);
    }
}

/// Arms the gate for one forward and restores the previous state on drop.
pub fn enter() -> Guard {
    let previous = enabled();
    set_forbid(true);
    Guard { previous }
}

/// Runs `f` with the gate suspended and restores the previous state afterwards.
///
/// The step bracket's own `device_sync` is the one call inside `walk_model` that
/// must not trip the gate: it starts the attribution from an idle device and is
/// outside the region the gate describes. The restore runs on drop, so a panic
/// inside `f` does not leave the gate disarmed for a later forward.
pub fn suspend<R>(f: impl FnOnce() -> R) -> R {
    struct Suspended {
        previous: bool,
    }
    impl Drop for Suspended {
        fn drop(&mut self) {
            set_forbid(self.previous);
        }
    }
    let _suspended = Suspended { previous: enabled() };
    set_forbid(false);
    f()
}

/// The form the forward uses: arms the gate when the operator asked for it (the
/// environment) or when a caller already armed it, and otherwise returns `None`
/// without touching the thread's state.
pub fn enter_if_requested() -> Option<Guard> {
    if enabled() || env_on() {
        Some(enter())
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bracket_sync_is_exempt_and_the_gate_comes_back() {
        set_forbid(true);
        suspend(|| check("bracket-sync"));
        let hit = std::panic::catch_unwind(|| check("after-bracket"));
        assert!(hit.is_err(), "the gate must be armed again after the bracket");
        set_forbid(false);
    }

    #[test]
    fn the_environment_alone_does_not_arm_outside_a_forward() {
        // A fresh thread has no stored decision; with the old implementation it
        // read DS41F_FORBID_SYNC here and stayed armed for the whole process,
        // which is what tripped the load-time prestage in the device inventory.
        let inside = std::thread::spawn(enabled).join().expect("thread");
        assert!(!inside, "the environment must not arm the gate outside a forward");
        let guard = enter_if_requested();
        if std::env::var(ENV).as_deref() == Ok("1") {
            assert!(enabled(), "enter_if_requested must arm when the environment asks");
        }
        drop(guard);
    }

    #[test]
    fn the_gate_fails_closed_and_opens_again() {
        set_forbid(true);
        let hit = std::panic::catch_unwind(|| check("test-sync"));
        assert!(hit.is_err(), "an armed gate must fail on a sync");
        set_forbid(false);
        check("test-sync");
        assert!(!enabled());
    }

    #[test]
    fn the_guard_restores_the_previous_state() {
        set_forbid(false);
        {
            let _guard = enter();
            assert!(enabled(), "the guard must arm the gate");
            let hit = std::panic::catch_unwind(|| check("test-sync"));
            assert!(hit.is_err(), "an armed gate must fail inside the guard");
        }
        assert!(!enabled(), "the guard must restore the previous state");
        check("test-sync");
    }

    #[test]
    fn enter_if_requested_is_a_no_op_when_disarmed() {
        set_forbid(false);
        assert!(enter_if_requested().is_none());
        check("test-sync");
        assert!(!enabled());
    }
}
