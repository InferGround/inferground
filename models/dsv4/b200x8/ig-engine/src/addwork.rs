//! Round-5 E2E gate 0 (measurement only, default off, env
//! `IG_E2E_ADDWORK`): duplicate the decode graph's bf16 pack/unpack launch
//! family a known number of times, so the step-time response to a known amount
//! of added device work can be measured without a profiler.
//!
//! The family is `pack_bf16_kernel` + `unpack_bf16_kernel`
//! (`models/dsv4/b200x8/ig-kernels/cuda/ig_kernels.cu:10151-10159`). Both are pure
//! per-element maps. The switch repeats the SAME launch with the same pointers,
//! offsets and length immediately after the original; the duplicate recomputes
//! the same bytes into the same destination, so every consumer still reads the
//! original output. The only observable change is the extra device work.
//!
//! Scope: the repeat is armed only around one `Graph::capture` in the batch
//! decode lane (`real/dsv4.rs`, `forward_dp_batch_ep_graph`). Eager paths,
//! prefill and other captures never see it. The captured graph therefore owns
//! the extra nodes, and a replay adds exactly that work to every decode step.
//!
//! Witness lines (stderr, rank 0 and every rank):
//!   `E2E_ADDWORK_OFF switch=IG_E2E_ADDWORK value=0`
//!   `E2E_ADDWORK_ARMED switch=IG_E2E_ADDWORK extra=N family=... scope=...`
//!   `E2E_ADDWORK_CAPTURE switch=... extra=N pack_base=.. pack_extra=..
//!    unpack_base=.. unpack_extra=.. base_total=.. extra_total=..`
//! The payload requires them per rep: a rep without the expected line, or with
//! `extra_total != N * base_total`, is INVALID rather than a verdict.

use std::sync::OnceLock;

/// The switch. Values: unset / "" / 0 / false = off; 1..=8 = N extra launches
/// per family launch. Anything else is refused by name at startup.
pub const SWITCH: &str = "IG_E2E_ADDWORK";
/// One line per process when the switch is explicitly off / absent.
pub const OFF_LINE: &str = "E2E_ADDWORK_OFF";
/// One line per process when the switch is armed.
pub const ARMED_LINE: &str = "E2E_ADDWORK_ARMED";
/// One line per armed capture, with the launch counts.
pub const CAPTURE_LINE: &str = "E2E_ADDWORK_CAPTURE";

/// Read the switch once per process, print the OFF/ARMED witness, and return
/// the repeat count. A refused value panics by name before any capture.
pub fn startup() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| {
        let raw = std::env::var(SWITCH).ok();
        match ig_kernels::addwork::parse(raw.as_deref()) {
            Ok(0) => {
                eprintln!("ds: {OFF_LINE} switch={SWITCH} value=0");
                0
            }
            Ok(extra) => {
                eprintln!(
                    "ds: {ARMED_LINE} switch={SWITCH} extra={extra} \
                     family=pack_bf16+unpack_bf16 scope=decode_batch_graph_capture"
                );
                extra
            }
            Err(e) => panic!("{e}"),
        }
    })
}

/// Arm the repeat for one capture. A no-op when the switch is off.
pub fn begin_capture(extra: u32) {
    if extra > 0 {
        ig_kernels::addwork::arm(extra);
    }
}

/// Disarm the repeat and print the capture witness. A no-op when off.
pub fn end_capture(extra: u32) {
    if extra == 0 {
        return;
    }
    let r = ig_kernels::addwork::disarm();
    eprintln!(
        "ds: {CAPTURE_LINE} switch={SWITCH} extra={} pack_base={} pack_extra={} \
         unpack_base={} unpack_extra={} base_total={} extra_total={}",
        r.extra,
        r.pack_base,
        r.pack_extra,
        r.unpack_base,
        r.unpack_extra,
        r.base_total(),
        r.extra_total()
    );
}
