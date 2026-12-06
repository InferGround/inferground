//! The capture probe: where the graph would be captured, what the driver does
//! with work that is not on the capturing stream, and what stops the decode step
//! from being recorded.
//!
//! Why a module rather than a test: every question here needs a real driver, a
//! real `cudaStreamBeginCapture`, a real graph and the driver's own error text.
//! The sandbox has no driver, so a unit test proves only the report's shape; the
//! acceptance payload runs the probe on the device.
//!
//! Two products, and they answer different questions.
//!
//! * [`stream_scope`] answers the question the nine `getStreamFromExternal(nullptr)`
//!   sites pose: during a capture on a non-default stream, an operation issued on
//!   the **legacy default stream** is (a) refused at the call, (b) recorded into
//!   the graph, or (c) executed eagerly and left out of the graph. The three are
//!   distinguished by observing the destination buffer at three moments: after
//!   the capture, after a dirty write, and after a replay. A positive control
//!   issues the same three operations on the capturing stream, so a "not
//!   recorded" verdict cannot be an artifact of the instrument. Case (c) is the
//!   silent-hole failure mode: the capture succeeds and the graph is empty.
//! * [`attempt`] runs one decode step inside a capture at the position the item
//!   requires (after one throwaway eager step, before the timed loop) and reports
//!   the first refusal with the site the module's guard names, or, if nothing
//!   refuses, the capture's and the instantiation's cost and a single launch.
//! * [`ReplayGraph`] is that capture kept alive: the graph, its instantiation, the
//!   stream it replays on and the pin plan, so a step can refill its pages from
//!   the recorded sources and launch again without capturing a second time
//!   (WP5-b).
//!
//! English-only (gate: scripts/check-code-english.sh).

#[path = "torch_model_owner.rs"]
mod torch_model_owner;
pub(crate) use torch_model_owner::TorchModelOwner;
#[cfg(feature = "cuda-mem")]
pub(crate) use torch_model_owner::GraphReplayTimes;

use core::ffi::c_void;
use std::time::Instant;

use serde_json::{json, Value};

use crate::cudamem;
use crate::copystage;
use ds41f_sys::abi::{dtype, Tensor};

extern "C" {
    fn d41f_backend_ready() -> u32;
    fn d41f_backend_init(config: *const crate::layer0::BackendConfig) -> i32;
    fn d41f_gelu(x: *const Tensor, y: *mut Tensor, stream: *mut c_void) -> i32;
    fn d41f_last_error() -> *const core::ffi::c_char;
}

fn backend_error() -> String {
    // SAFETY: the shim owns a thread-local NUL-terminated message.
    let ptr = unsafe { d41f_last_error() };
    if ptr.is_null() {
        return String::new();
    }
    unsafe { core::ffi::CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
}

fn pattern(seed: u8, len: usize) -> Vec<u8> {
    (0..len).map(|i| seed.wrapping_add((i as u8).wrapping_mul(37))).collect()
}

/// The first differing byte, as text, so a replay comparison names its offset.
fn first_difference(a: &[u8], b: &[u8]) -> String {
    for (index, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        if x != y {
            return format!("byte {index}: {x:#04x} != {y:#04x}");
        }
    }
    if a.len() != b.len() {
        return format!("length {} != {}", a.len(), b.len());
    }
    "none".to_string()
}

/// What one captured operation did, from the three observations.
fn classify(after_capture: &[u8], after_replay: &[u8], effect: &[u8]) -> (&'static str, bool, bool) {
    let ran_at_capture = after_capture == effect;
    let recorded = after_replay == effect;
    let verdict = match (ran_at_capture, recorded) {
        (false, true) => "recorded",
        (false, false) => "dropped",
        (true, true) => "eager_and_recorded",
        (true, false) => "eager_and_not_recorded",
    };
    (verdict, ran_at_capture, recorded)
}

/// One operation, captured on `capture_stream`, issued on `op_stream`.
///
/// `op_stream` is null for the legacy default stream and the capture stream for
/// the positive control. `effect` is the destination's content after the
/// operation has run once, so a replay comparison never predicts a kernel.
#[allow(clippy::too_many_arguments)]
fn one_case(
    name: &str,
    capture_stream: *mut c_void,
    op_stream: *mut c_void,
    dst: *mut c_void,
    initial: &[u8],
    effect: &[u8],
    op: impl FnOnce(*mut c_void) -> Result<(), String>,
) -> Value {
    let mut case = json!({
        "case": name,
        "op_stream": if op_stream.is_null() { "legacy_default" } else { "capture_stream" },
        "capture_stream": "non_default",
    });
    if let Err(error) = copystage::upload(dst, initial) {
        case["error"] = json!(format!("prepare: {error}"));
        return case;
    }
    // The staging arena must be idle before the graph binds its pages.
    let _ = cudamem::device_sync();
    case["begin"] = match cudamem::capture_begin(capture_stream) {
        Ok(()) => json!("ok"),
        Err(error) => {
            case["error"] = json!(format!("capture_begin: {error}"));
            return case;
        }
    };
    case["capturing_seen"] = json!(cudamem::stream_is_capturing(capture_stream).unwrap_or(false));
    let op_result = op(op_stream);
    case["op"] = match &op_result {
        Ok(()) => json!("ok"),
        Err(error) => json!(error),
    };
    let ended = cudamem::capture_end();
    case["end"] = match &ended {
        Ok(_) => json!("ok"),
        Err(error) => json!(error),
    };
    // The destination the capture left behind: if the operation ran eagerly this
    // already holds the effect, if it was recorded it still holds the initial
    // bytes.
    let after_capture = match copystage::download(dst, effect.len()) {
        Ok(bytes) => bytes,
        Err(error) => {
            case["error"] = json!(format!("read after capture: {error}"));
            return case;
        }
    };
    // Dirty the destination: a replay that contains the node rewrites it, one
    // that does not leaves these bytes.
    let dirty = pattern(0xEE, effect.len());
    if let Err(error) = copystage::upload(dst, &dirty) {
        case["error"] = json!(format!("dirty: {error}"));
        return case;
    }
    let mut launched = false;
    if let Ok(graph) = ended {
        match cudamem::graph_instantiate(graph) {
            Ok(exec) => {
                launched = cudamem::graph_launch(exec, capture_stream)
                    .and_then(|()| cudamem::device_sync())
                    .is_ok();
                cudamem::graph_exec_destroy(exec);
            }
            Err(error) => case["instantiate"] = json!(error),
        }
        cudamem::graph_destroy(graph);
    }
    let after_replay = match copystage::download(dst, effect.len()) {
        Ok(bytes) => bytes,
        Err(error) => {
            case["error"] = json!(format!("read after replay: {error}"));
            return case;
        }
    };
    let (verdict, ran_at_capture, recorded) = classify(&after_capture, &after_replay, effect);
    // A call the driver refused is a fourth outcome and must not be read as a
    // silent omission: the capture fails loudly there, which is the better
    // failure and the opposite conclusion.
    let verdict = if op_result.is_err() { "refused_at_call" } else { verdict };
    case["launched"] = json!(launched);
    case["ran_at_capture"] = json!(ran_at_capture);
    case["recorded"] = json!(recorded);
    case["refused"] = json!(op_result.is_err());
    case["verdict"] = json!(verdict);
    case["replay_first_difference"] = json!(first_difference(&after_replay, effect));
    // A stale error from the refused call would make the next case read as a
    // failure it did not cause.
    let _ = cudamem::take_last_error();
    let _ = cudamem::device_sync();
    case
}

/// The stream-scope experiment: three operations, twice, once on the legacy
/// default stream and once on the capturing stream.
///
/// Returns the report value; it never fails, because "the driver refused" is a
/// result and not an error.
pub fn stream_scope() -> Value {
    let mut report = json!({
        "question": "during a capture on a non-default stream, what happens to work issued on the legacy default stream?",
        "cases": [],
        "positive_control": "the same operation issued on the capturing stream must be recorded, or the instrument is blind",
    });
    let stream = match cudamem::capture_stream_create() {
        Ok(stream) => stream,
        Err(error) => {
            report["error"] = json!(format!("capture_stream_create: {error}"));
            return report;
        }
    };
    // The probe installs its capture stream as the forward's stream, so a case
    // that asks the forward's own path for a stream gets this one. That is what
    // makes the forward-path cases below a measurement of the item rather than a
    // second implementation of it.
    let scope = match ds41f_shim::stream::install(stream) {
        Ok(scope) => scope,
        Err(error) => {
            report["error"] = json!(format!("stream::install: {error}"));
            let _ = cudamem::stream_destroy(stream);
            return report;
        }
    };
    let _ = cudamem::device_sync();

    // The buffers. 256 bytes is enough for the two memory operations and the
    // [8] bf16 kernel.
    let len = 256usize;
    let dst = match cudamem::alloc(len) {
        Ok(ptr) => ptr,
        Err(error) => {
            report["error"] = json!(format!("alloc: {error}"));
            let _ = cudamem::stream_destroy(stream);
            return report;
        }
    };
    let src_dev = cudamem::alloc(len).unwrap_or(core::ptr::null_mut());
    let page = cudamem::host_alloc(len).unwrap_or(core::ptr::null_mut());
    if src_dev.is_null() || page.is_null() {
        report["error"] = json!("a probe buffer could not be allocated");
        let _ = cudamem::stream_destroy(stream);
        return report;
    }
    let page_bytes = pattern(0x11, len);
    // SAFETY: `page` is a page-locked block of at least `len` bytes.
    unsafe { core::ptr::copy_nonoverlapping(page_bytes.as_ptr(), page as *mut u8, len) };
    let initial = vec![0u8; len];
    let mut cases = Vec::new();

    // 1. The forward's memset. The blocking `cudaMemset` had no stream argument
    //    and ran on the legacy default stream during a capture, which is how the
    //    pool's zeroing was silently left out of the graph. After the item the
    //    forward's memset is `cudaMemsetAsync` on the forward's stream, so this
    //    case is the item's own path: it must be recorded. In the measurement
    //    build (`stream-audit-legacy`) the same call resolves to the legacy
    //    default, which is the before side of the comparison.
    let memset_effect = vec![0x5Au8; len];
    let forward_label = if ds41f_shim::stream::legacy_build() {
        core::ptr::null_mut()
    } else {
        stream
    };
    cases.push(one_case(
        "forward_memset",
        stream,
        forward_label,
        dst,
        &initial,
        &memset_effect,
        |_op_stream| cudamem::memset(dst, 0x5A, len),
    ));
    report["memset_control"] = json!(
        "the pre-change blocking `cudaMemset` is gone from the forward; the forward-path memset \
         is the case, and the measurement build resolves it to the legacy default for the before \
         side"
    );

    // 2. A page-locked asynchronous H2D copy. This is the primitive the port's
    //    staging layer uses for every in-step upload.
    for (name, op_stream) in [("pinned_h2d_async", core::ptr::null_mut()), ("pinned_h2d_async", stream)] {
        cases.push(one_case(
            name,
            stream,
            op_stream,
            dst,
            &initial,
            &page_bytes,
            |op_stream| cudamem::h2d_async(dst, page, len, op_stream),
        ));
    }

    // 3. A kernel. The shim's nine `getStreamFromExternal(nullptr)` sites are
    //    what the port's entries use, so this case is the one the forward
    //    actually takes. `d41f_gelu` is the smallest entry that runs a real
    //    device kernel (ATen's, on the caller's stream); its effect is measured
    //    with one eager run first, never predicted.
    let mut backend = if unsafe { d41f_backend_ready() } != 0 {
        "already ready".to_string()
    } else {
        let code = unsafe { d41f_backend_init(core::ptr::null()) };
        if code == 0 {
            "initialised by this probe from the environment".to_string()
        } else {
            let error = backend_error();
            report["kernel_backend_error"] = json!(error);
            format!("not initialised (d41f_backend_init returned {code}); the kernel case is skipped")
        }
    };
    if backend.starts_with("not initialised") {
        report["kernel_backend"] = json!(backend);
    } else {
        let half = len / 2;
        let x = Tensor::contiguous_1d(dst, (half / 2) as i64, dtype::BF16);
        let mut y = Tensor::contiguous_1d(
            // SAFETY: the second half of the same allocation.
            unsafe { (dst as *mut u8).add(half) } as *mut c_void,
            (half / 2) as i64,
            dtype::BF16,
        );
        // x = bf16(1.0) repeated, y = zero.
        let one = [0x80u8, 0x3Fu8].repeat(half / 2);
        let zeros = vec![0u8; half];
        let prepared = copystage::upload(x.data, &one).and_then(|()| copystage::upload(y.data, &zeros));
        let reference = match prepared {
            Ok(()) => {
                // The eager reference: the same call on the legacy stream with no
                // capture active. Its output is the comparison target.
                let code = unsafe { d41f_gelu(&x, &mut y, core::ptr::null_mut()) };
                let _ = cudamem::device_sync();
                if code == 0 {
                    copystage::download(y.data, half).unwrap_or_default()
                } else {
                    backend = format!("the reference call failed: {code}: {}", backend_error());
                    Vec::new()
                }
            }
            Err(error) => {
                backend = format!("the reference buffers could not be prepared: {error}");
                Vec::new()
            }
        };
        let usable = !reference.is_empty() && reference.iter().any(|b| *b != 0);
        report["kernel_backend"] = json!(backend);
        report["kernel_reference"] = json!({
            "available": usable,
            "bytes": reference.len(),
            "note": "the effect of one eager d41f_gelu call on the legacy stream; the replay comparison uses these bytes, never a predicted value",
        });
        if usable {
            for (name, op_stream) in
                [("d41f_gelu", core::ptr::null_mut()), ("d41f_gelu", stream)]
            {
                cases.push(one_case(
                    name,
                    stream,
                    op_stream,
                    y.data,
                    &zeros,
                    &reference,
                    |op_stream| {
                        // SAFETY: x and y describe live device buffers for the
                        // call; the entry reads x and writes y.
                        let code = unsafe { d41f_gelu(&x, &mut y, op_stream) };
                        if code == 0 {
                            Ok(())
                        } else {
                            Err(format!("d41f_gelu returned {code}: {}", backend_error()))
                        }
                    },
                ));
            }
            // The forward's own call shape: the stream comes from the installed
            // slot, not from this probe. This is the case the item is about.
            cases.push(one_case(
                "forward_entry_gelu",
                stream,
                forward_label,
                y.data,
                &zeros,
                &reference,
                |_op_stream| {
                    let resolved = ds41f_shim::stream::entry_or_refuse("d41f_gelu");
                    // SAFETY: x and y describe live device buffers for the call;
                    // the entry reads x and writes y.
                    let code = unsafe { d41f_gelu(&x, &mut y, resolved) };
                    if code == 0 {
                        Ok(())
                    } else {
                        Err(format!("d41f_gelu returned {code}: {}", backend_error()))
                    }
                },
            ));
        }
    }

    // The verdicts: the legacy cases must not be "recorded", and every control
    // case must be. The first is the silent-hole test; the second is the
    // instrument's own proof.
    let mut legacy_verdicts = Vec::new();
    let mut control_verdicts = Vec::new();
    for case in &cases {
        let op_stream = case["op_stream"].as_str().unwrap_or("");
        let verdict = case["verdict"].as_str().unwrap_or("error");
        if op_stream == "legacy_default" {
            legacy_verdicts.push(verdict.to_string());
        } else {
            control_verdicts.push(verdict.to_string());
        }
    }
    let control_ok = !control_verdicts.is_empty()
        && control_verdicts.iter().all(|verdict| verdict == "recorded");
    let legacy_recorded = legacy_verdicts.iter().any(|verdict| verdict == "recorded");
    let legacy_dropped = legacy_verdicts
        .iter()
        .any(|verdict| verdict == "dropped" || verdict == "eager_and_not_recorded");
    let legacy_refused = legacy_verdicts.iter().any(|verdict| verdict == "refused_at_call");
    report["cases"] = json!(cases);
    report["control_recorded_every_op"] = json!(control_ok);
    report["legacy_work_entered_the_graph"] = json!(legacy_recorded);
    report["legacy_work_was_silently_omitted"] = json!(legacy_dropped);
    report["legacy_work_refused_at_call"] = json!(legacy_refused);
    report["conclusion"] = json!(if legacy_recorded {
        "a kernel or copy on the legacy default stream is recorded into a capture on another stream; the stream switch is not load-bearing for correctness"
    } else if legacy_dropped && legacy_refused {
        "some legacy default stream work is accepted during a capture and left out of the graph, and some is refused at the call; either way none of it can be in the graph as the port issues it today, which is why the stream switch is a prerequisite and why the module's guard is load-bearing"
    } else if legacy_dropped {
        "work on the legacy default stream is accepted during a capture and left out of the graph: a capture of the forward as it stands would record none of it, which is why the stream switch is a prerequisite and why the module's guard is load-bearing"
    } else if legacy_refused {
        "the driver refused the legacy default stream work at the call; the capture cannot contain that shape and fails loudly, which is the better failure"
    } else {
        "no legacy default stream case ran; the experiment says nothing about the stream switch"
    });
    if !control_ok {
        report["warning"] = json!(
            "the positive control did not record every operation on the capturing stream; no \
             conclusion about the legacy stream is valid from this run"
        );
    }
    let _ = cudamem::free(dst);
    if !src_dev.is_null() {
        let _ = cudamem::free(src_dev);
    }
    if !page.is_null() {
        let _ = cudamem::host_free(page);
    }
    drop(scope);
    let _ = cudamem::stream_destroy(stream);
    report
}

/// Binds one page-locked page per upload destination the warm-up step recorded.
///
/// This is the step the first probe attempt was missing, and the driver named it:
/// `cudaHostAlloc(10240) failed with CUDA error 900` at the first upload of the
/// captured step. A capture may not allocate, and binding a page allocates, so the
/// binding has to happen before `cudaStreamBeginCapture`. The reference has the
/// same shape from the other side: its pinned metadata is allocated at load time,
/// long before any capture.
///
/// `headroom` multiplies each recorded length, because the position-dependent
/// metadata rows grow by a row per decode step and the bound page must cover the
/// largest length the captured step will ask for.
///
/// The entries are passed in rather than read from the live plan, because the
/// probe keeps the warm-up's plan and records a second pass beside it: the
/// capture must be tested against the warm-up plan alone, or the second pass
/// would be the thing that fixed it.
pub fn prebind_pages(entries: &[(usize, usize, u64)], headroom: usize) -> Value {
    let mut bound = 0usize;
    let mut failed = 0usize;
    let mut bytes = 0u64;
    let mut first_failure = String::new();
    for (dst, len, calls) in entries {
        let want = len.saturating_mul(headroom.max(1));
        // A captured copy node binds a page of its own, so a destination a step
        // uploads to once per layer needs that many pages; binding one leaves the
        // rest to allocate inside the capture.
        match copystage::reserve_staging(*dst as *mut c_void, want, (*calls).max(1) as usize) {
            Ok(_) => {
                bound += 1;
                bytes += want as u64 * (*calls).max(1);
            }
            Err(error) => {
                failed += 1;
                if first_failure.is_empty() {
                    first_failure = format!("{dst:#x}/{want}: {error}");
                }
            }
        }
    }
    json!({
        "destinations_recorded": entries.len(),
        "bound": bound,
        "failed": failed,
        "pinned_bytes": bytes,
        "headroom": headroom,
        "first_failure": if first_failure.is_empty() { Value::Null } else { json!(first_failure) },
        "why": "a capture may not allocate, and binding a page-locked page for an upload destination allocates; the warm-up step records the destinations and this binds them before the capture begins",
    })
}

/// The text of a panic payload, so the probe's detail line carries the driver's
/// own words rather than "Box<dyn Any>".
fn panic_message(payload: &Box<dyn std::any::Any + Send>) -> String {
    if let Some(text) = payload.downcast_ref::<&str>() {
        return (*text).to_string();
    }
    if let Some(text) = payload.downcast_ref::<String>() {
        return text.clone();
    }
    "a panic with no text".to_string()
}

/// One capture attempt around a closure that runs one decode step.
///
/// `body` is the step exactly as the timed loop runs it, so the refusal it meets
/// is the one the real capture would meet. The measurements are the capture's own
/// cost: `begin_ms` (stream capture installation), `record_ms` (the step's host
/// orchestration under an active capture), `end_ms` (`cudaStreamEndCapture`), and,
/// only if the step recorded, `instantiate_ms` and `launch_ms`.
/// The two calls an attempt makes on the capture stream.
///
/// One closure handles both because the step's state is `&mut` and two separate
/// closures could not both hold it. The warm-up runs after the stream is
/// installed and before `cudaStreamBeginCapture`; the captured body runs under
/// the capture exactly as the timed loop would run it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Warm,
    Capture,
}

/// Adds `delta` to every i32 in the pages of one site.
///
/// The compressor's `context_lens` are the step's positions in i32 form (the
/// layer0.rs:14533 upload); moving them changes which window closes and so what
/// the step stores. A site with no page is reported by the zero count.
fn bump_step_i32(entries: &[(usize, usize, u64, &'static str)], delta: i32) -> usize {
    let position = STEP_POSITION.with(|slot| slot.get());
    if position < 0 {
        return 0;
    }
    let mut written = 0usize;
    for (dst, len, calls, site) in entries {
        if !site.contains("layer0.rs") || *len < 4 {
            continue;
        }
        for call in 0..(*calls).max(1) as usize {
            let Some(size) = copystage::page_slot_bytes(*dst as *mut core::ffi::c_void, call) else {
                continue;
            };
            let read_len = (*len).min(size).min(4096);
            if read_len < 4 {
                continue;
            }
            let Ok(bytes) = copystage::read_page_slot(*dst as *mut core::ffi::c_void, call, read_len) else {
                continue;
            };
            let words: Vec<i32> = bytes
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            // The compressor's lens are the step's positions; a page whose first
            // word is that position carries them.
            if words.first() != Some(&position) {
                continue;
            }
            let moved: Vec<i32> = words.iter().map(|w| w.saturating_add(delta)).collect();
            let out: Vec<u8> = moved.iter().flat_map(|w| w.to_le_bytes()).collect();
            if copystage::write_page_slot(*dst as *mut core::ffi::c_void, call, &out).is_ok() {
                written += 1;
            }
        }
    }
    written
}

#[allow(dead_code)]
fn bump_site_i32(entries: &[(usize, usize, u64, &'static str)], site_suffix: &str, delta: i32) -> usize {
    let mut written = 0usize;
    for (dst, len, calls, site) in entries {
        if !site.ends_with(site_suffix) || *len < 4 {
            continue;
        }
        for call in 0..(*calls).max(1) as usize {
            let slots = (*len / 4).max(1);
            for slot_index in 0..1 {
                let _ = slot_index;
                // The page is a small i32 vector: read it, move every word, write.
                let read_len = (*len).min(4096);
                if let Ok(bytes) = copystage::read_page_slot(*dst as *mut core::ffi::c_void, call, read_len) {
                    let mut words: Vec<i32> = bytes
                        .chunks_exact(4)
                        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    for word in words.iter_mut() {
                        *word = word.saturating_add(delta);
                    }
                    let out: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                    if copystage::write_page_slot(*dst as *mut core::ffi::c_void, call, &out).is_ok() {
                        written += 1;
                    }
                    let _ = slots;
                }
            }
        }
    }
    written
}

/// Writes one sentinel byte into the first four bytes of every registered page./// Writes one sentinel byte into the first four bytes of every registered page.
///
/// The crude half of the identity experiment: if any page the plan bound feeds
/// the step's output, the output must move. A launch that fails instead is also
/// an answer (the graph read a corrupted page and refused), and it is reported.
fn bump_all_pages(entries: &[(usize, usize, u64, &'static str)]) -> usize {
    let sentinel = [0x5Au8, 0x5A, 0x5A, 0x5A];
    let mut written = 0usize;
    for (dst, len, calls, _site) in entries {
        if *len < 4 {
            continue;
        }
        for call in 0..(*calls).max(1) as usize {
            if copystage::write_page_slot(*dst as *mut core::ffi::c_void, call, &sentinel).is_ok() {
                written += 1;
            }
        }
    }
    written
}

/// The plan with sites as recorded at the time of the call.
fn with_sites() -> Vec<(usize, usize, u64, &'static str)> {
    copystage::pin_plan_entries_with_sites()
}

pub struct Attempt {
    pub verdict: &'static str,
    pub detail: String,
    pub begin_ms: f64,
    pub record_ms: f64,
    pub end_ms: f64,
    pub instantiate_ms: Option<f64>,
    /// The node count of the graph this attempt captured
    /// (`cudamem::graph_nodes`), taken before instantiation.
    ///
    /// The capture gate's instrument: a change that adds or removes a node from
    /// the step moves this number even when the graph still launches and its
    /// bytes are unchanged, so "the same number of nodes before and after" is a
    /// statement a run can make. `None` means the capture produced no graph.
    pub nodes: Option<usize>,
    pub launch_ms: Option<f64>,
    /// Timings of the replays after the first (the cold one): the same graph,
    /// the same pinned pages, so this is the warm launch cost the plan wants.
    pub warm_launch_ms: Vec<f64>,
    /// The refresh driver's smoke test: pages rewritten before the warm launches.
    pub refresh_pages: usize,
    pub refresh_skipped: usize,
    pub refresh_ms: f64,
    pub refresh_error: Option<String>,
    /// The three-launch experiment: same refresh -> bit equal; position bump ->
    /// the step's output changes (the graph really reads the pages).
    pub page_bit_equal: Option<bool>,
    pub page_changed_by_position: Option<bool>,
    pub position_pages: usize,
    /// Every bound page's first word sentineled: the output must move (or the
    /// launch must refuse).
    pub page_changed_by_any: Option<bool>,
    pub any_pages: usize,
    /// The compressor lens page bumped: the page the step stores must move.
    pub page_changed_by_lens: Option<bool>,
    pub lens_pages: usize,
    pub capturing_seen: Option<bool>,
    pub capture_violations: u64,
    pub end_detail: String,
    pub warm_ms: f64,
    pub warm_status: &'static str,
    pub warm_detail: String,
    pub stream_created: String,
    pub stream_installed_before_warm: String,
    pub stream_installed_before_capture: String,
}

/// The median of a timing vector (empty when nothing ran).
fn median(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    let n = sorted.len();
    Some(if n % 2 == 1 { sorted[n / 2] } else { (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0 })
}

impl Attempt {
    fn failed(verdict: &'static str, detail: String) -> Self {
        Self {
            verdict,
            detail,
            begin_ms: 0.0,
            record_ms: 0.0,
            end_ms: 0.0,
            instantiate_ms: None,
            nodes: None,
            launch_ms: None,
            warm_launch_ms: Vec::new(),
            refresh_pages: 0,
            refresh_skipped: 0,
            refresh_ms: 0.0,
            refresh_error: None,
            page_bit_equal: None,
            page_changed_by_position: None,
            position_pages: 0,
            page_changed_by_any: None,
            any_pages: 0,
            page_changed_by_lens: None,
            lens_pages: 0,
            capturing_seen: None,
            capture_violations: 0,
            end_detail: String::new(),
            warm_ms: 0.0,
            warm_status: "not_run",
            warm_detail: String::new(),
            stream_created: String::new(),
            stream_installed_before_warm: String::new(),
            stream_installed_before_capture: String::new(),
        }
    }

    pub fn json(&self) -> Value {
        json!({
            "verdict": self.verdict,
            "detail": self.detail,
            "begin_ms": self.begin_ms,
            "record_ms": self.record_ms,
            "end_ms": self.end_ms,
            "instantiate_ms": self.instantiate_ms,
            "graph_nodes": self.nodes,
            "launch_ms": self.launch_ms,
            "warm_launch_ms": self.warm_launch_ms,
            "refresh_pages": self.refresh_pages,
            "refresh_skipped": self.refresh_skipped,
            "refresh_ms": self.refresh_ms,
            "refresh_error": self.refresh_error,
            "page_bit_equal": self.page_bit_equal,
            "page_changed_by_position": self.page_changed_by_position,
            "position_pages": self.position_pages,
            "page_changed_by_any": self.page_changed_by_any,
            "any_pages": self.any_pages,
            "page_changed_by_lens": self.page_changed_by_lens,
            "lens_pages": self.lens_pages,
            "warm_launch_median_ms": median(&self.warm_launch_ms),
            "capturing_seen": self.capturing_seen,
            "capture_violations": self.capture_violations,
            "end_capture": self.end_detail,
            "warm_ms": self.warm_ms,
            "warm_status": self.warm_status,
            "warm_detail": self.warm_detail,
            "stream_identity": {
                "created": self.stream_created,
                "installed_before_warm": self.stream_installed_before_warm,
                "installed_before_capture": self.stream_installed_before_capture,
                "stable_across_warm_and_capture": !self.stream_installed_before_warm.is_empty()
                    && self.stream_installed_before_warm == self.stream_installed_before_capture,
                "why": "the warm-up only counts if the capture records on the same stream: the per-stream barrier map is keyed by the stream the gate call runs on",
            },
            "placement": "after one throwaway eager step, before the timed steps, between two cache snapshots",
        })
    }
}

/// How many replays follow the first launch when a capture succeeds.
const WARM_LAUNCHES: usize = 8;

thread_local! {
    /// The device buffer a step writes, stashed by the capture body so the probe
    /// can read the replay's output back (after a launch, never inside one).
    static OUTPUT_PROBE: core::cell::Cell<Option<(usize, usize)>> = const { core::cell::Cell::new(None) };
}

/// Records the buffer the probe reads after each replay: a data pointer and a
/// byte length.
pub fn set_output_probe(address: usize, bytes: usize) {
    OUTPUT_PROBE.with(|slot| slot.set(Some((address, bytes))));
}

thread_local! {
    /// The step's position, for content-based page selection: the compressor's
    /// context lengths are i32 words equal to it, and site line numbers drift
    /// with every edit, so the driver finds them by value.
    static STEP_POSITION: core::cell::Cell<i32> = const { core::cell::Cell::new(-1) };
}

/// Records the step's position (see [`STEP_POSITION`]).
pub fn set_step_position(position: i32) {
    STEP_POSITION.with(|slot| slot.set(position));
}

fn read_output_probe() -> Option<Vec<u8>> {
    let (address, bytes) = OUTPUT_PROBE.with(|slot| slot.get())?;
    let mut out = vec![0u8; bytes];
    crate::cudamem::download_pageable(&mut out, address as *const core::ffi::c_void, core::panic::Location::caller()).ok()?;
    Some(out)
}

/// Refreshes the pages of the sites that carry the step's position scalars.
///
/// Returns how many page writes the new value caused (0 when the plan has no
/// such site, which would be a wiring error worth seeing).
fn bump_position_pages(entries: &[(usize, usize, u64, &'static str)]) -> usize {
    let mut written = 0usize;
    for (dst, len, calls, site) in entries {
        if !site.ends_with("decode40.rs:136") || *len < 4 {
            continue;
        }
        for call in 0..(*calls).max(1) as usize {
            if let Ok(bytes) = copystage::read_page_slot(*dst as *mut core::ffi::c_void, call, 4) {
                let value = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                let next = (value + 1).to_le_bytes();
                if copystage::write_page_slot(*dst as *mut core::ffi::c_void, call, &next).is_ok() {
                    written += 1;
                }
            }
        }
    }
    written
}

#[allow(dead_code)]
fn refresh_position_pages(entries: &[(usize, usize, u64, &'static str)], value: i32) -> usize {
    let bytes = value.to_le_bytes();
    let mut written = 0usize;
    for (dst, len, calls, site) in entries {
        if !site.ends_with("decode40.rs:136") {
            continue;
        }
        let want = (*len).min(4);
        if want < 4 {
            continue;
        }
        for call in 0..(*calls).max(1) as usize {
            if copystage::write_page_slot(*dst as *mut core::ffi::c_void, call, &bytes).is_ok() {
                written += 1;
            }
        }
    }
    written
}

/// Rewrites every bound page with the bytes it already holds.
///
/// This is the refresh driver's smoke test on a real capture: the pages the plan
/// bound are read out of the arena and written back through the same path a
/// different step's inputs will use. A page the plan does not cover is an error,
/// which is the property the driver must keep.
pub fn refresh_pages(entries: &[(usize, usize, u64)]) -> (usize, usize, f64, Option<String>) {
    let started = Instant::now();
    let mut refreshed = 0usize;
    let mut skipped = 0usize;
    for (dst, len, calls) in entries {
        // The plan records the largest uploaded length per destination and how
        // many copies read it; each copy reads its own registered page, so the
        // driver walks them in order.
        for call in 0..(*calls).max(1) as usize {
            let Some(size) = copystage::page_slot_bytes(*dst as *mut c_void, call) else {
                skipped += 1;
                continue;
            };
            let want = (*len).min(size);
            match copystage::read_page_slot(*dst as *mut c_void, call, want) {
                Ok(bytes) => {
                    if let Err(error) =
                        copystage::write_page_slot(*dst as *mut c_void, call, &bytes)
                    {
                        return (refreshed, skipped, started.elapsed().as_secs_f64() * 1e3, Some(error));
                    }
                    refreshed += 1;
                }
                Err(error) => {
                    return (refreshed, skipped, started.elapsed().as_secs_f64() * 1e3, Some(error));
                }
            }
        }
    }
    (refreshed, skipped, started.elapsed().as_secs_f64() * 1e3, None)
}

/// One captured decode step that outlives the call that recorded it (WP5-b).
///
/// [`attempt`] destroys the graph, its instantiation and the capture stream when it
/// returns, which answers "does the step record" but leaves nothing to replay. A
/// replayed step needs all three kept, plus the pin plan whose pages carry the
/// step's inputs, so this handle owns them: [`Self::capture`] builds it,
/// [`Self::replay_step`] optionally refills the pages and launches the graph
/// again, and `Drop` releases the exec, the graph and the stream in that order.
///
/// The stream is the handle's, not the calling thread's: the capture installs it
/// as the forward's only while the body runs and restores the caller's stream
/// before returning, so a replay never depends on a thread-local install that a
/// later call could replace.
pub struct ReplayGraph {
    /// The raw handles below are null on the separate Torch-owned path.
    torch_owner: Option<TorchModelOwner>,
    waiting_for_tail_barrier: bool,
    /// The graph `cudaStreamEndCapture` produced.
    graph: *mut c_void,
    /// Its instantiation: what a replay launches.
    exec: *mut c_void,
    /// The stream the capture ran on and every replay launches on.
    stream: *mut c_void,
    /// The pin plan the capture was bound with: one entry per upload
    /// destination, `(destination, largest uploaded length, copies)`.
    plan: Vec<(usize, usize, u64)>,
    /// `cudaGraphGetNodes`' count, read between the close and the
    /// instantiation: the same figure, at the same point, that
    /// [`Attempt::nodes`] reports for the probe. `None` when the query failed
    /// or the handle was built from a capture whose count was not taken.
    nodes: Option<usize>,
}

/// What one replay's refill pass did, or would have done when it is skipped.
///
/// `pages` is the number of bound pages the binding plan covers: exactly the walk
/// [`refill_from_sources`] takes when the pass runs. `refilled` is how many of
/// those pages the pass actually wrote, and `from_source` how many of the written
/// pages took their bytes from a recorded source. Both are zero when `enabled` is
/// false, because a skipped pass writes nothing, while `pages` still names the
/// surface it skipped; that asymmetry is what lets a report say "skipped, and
/// this many pages were left alone" instead of leaving the arm silent.
#[derive(Clone, Copy, Debug, Default)]
pub struct RefillReport {
    /// Whether the pass ran at all for this launch.
    pub enabled: bool,
    /// The bound pages the plan covers (the pass's walk length).
    pub pages: usize,
    /// The pages the pass wrote; zero when it was skipped.
    pub refilled: usize,
    /// The written pages that took their bytes from a recorded source.
    pub from_source: usize,
    /// The pass's own cost, zero when it was skipped.
    pub ms: f64,
}

impl RefillReport {
    /// The report's JSON shape, shared by the arm block and the per-step record.
    pub fn json(&self) -> Value {
        json!({
            "enabled": self.enabled,
            "pages": self.pages,
            "refilled": self.refilled,
            "from_source": self.from_source,
            "ms": self.ms,
        })
    }
}

/// One replay launch's measurement: the launch's own cost and its refill pass.
#[derive(Clone, Copy, Debug, Default)]
pub struct ReplayStep {
    /// Refill, launch and synchronisation: the whole per-step replay cost.
    pub ms: f64,
    /// What the refill pass did before the launch.
    pub refill: RefillReport,
}

impl ReplayGraph {
    /// Runs one step under a capture and keeps the result alive.
    ///
    /// This is the successful tail of [`attempt`] as a constructor: create the
    /// capture stream, install it as the forward's (a capture only records work
    /// issued on the stream being captured), wait for the staging arena to go
    /// idle, begin the capture, run `body` once with [`Phase::Capture`], end the
    /// capture and instantiate the graph. Every step that fails destroys what it
    /// created and returns the driver's text, so a caller that gets a handle owns
    /// a live graph or nothing.
    ///
    /// A panic inside the body is a result, not a process exit: the capture is
    /// closed first, because an unclosed capture makes the context unusable for
    /// every later step, and then the panic text is returned.
    #[allow(dead_code)]
    pub fn capture<F>(plan: &[(usize, usize, u64)], mut body: F) -> Result<Self, String>
    where
        F: FnMut(Phase) -> Result<(), String>,
    {
        let stream = cudamem::capture_stream_create()?;
        let scope = match ds41f_shim::stream::install(stream) {
            Ok(scope) => scope,
            Err(error) => {
                let _ = cudamem::stream_destroy(stream);
                return Err(error);
            }
        };
        // The staging arena must be idle before the graph binds its pages.
        if let Err(error) = cudamem::device_sync() {
            drop(scope);
            let _ = cudamem::stream_destroy(stream);
            let _ = cudamem::take_last_error();
            return Err(error);
        }
        if let Err(error) = cudamem::capture_begin(stream) {
            drop(scope);
            let _ = cudamem::stream_destroy(stream);
            let _ = cudamem::take_last_error();
            return Err(error);
        }
        let body_result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            body(Phase::Capture)
        })) {
            Ok(result) => result,
            Err(payload) => Err(format!(
                "the step panicked under the capture: {}",
                panic_message(&payload)
            )),
        };
        let ended = cudamem::capture_end();
        // The capture is closed, so the caller's stream can be restored; the
        // handle is the only thing that still names the capture stream.
        drop(scope);
        let graph = match ended {
            Ok(graph) => graph,
            Err(error) => {
                let _ = cudamem::stream_destroy(stream);
                let _ = cudamem::take_last_error();
                return Err(match body_result {
                    Err(refusal) => format!("{refusal}; the capture also failed to close: {error}"),
                    Ok(()) => error,
                });
            }
        };
        if let Err(refusal) = body_result {
            cudamem::graph_destroy(graph);
            let _ = cudamem::stream_destroy(stream);
            let _ = cudamem::take_last_error();
            return Err(refusal);
        }
        // The count is taken here, between the close and the instantiation, for
        // the same reason the probe takes it there: it measures the recorded body,
        // not the executable the driver derives from it. It is one metadata query
        // and it issues no device work, so the recorded bytes are unaffected.
        let nodes = cudamem::graph_nodes(graph).ok();
        let exec = match cudamem::graph_instantiate(graph) {
            Ok(exec) => exec,
            Err(error) => {
                cudamem::graph_destroy(graph);
                let _ = cudamem::stream_destroy(stream);
                let _ = cudamem::take_last_error();
                return Err(error);
            }
        };
        Ok(Self::from_captured(graph, exec, stream, plan, nodes))
    }

    /// Capture on the already-warmed primary stream, with Torch as the only
    /// graph and allocator pool owner. Never return a partial graph.
    pub(crate) fn capture_on_torch<F>(plan: &[(usize, usize, u64)], owner: TorchModelOwner, mut body: F) -> Result<Self, String>
    where F: FnMut(Phase) -> Result<(), String> {
        cudamem::device_sync()?;
        let ledger = cudamem::TorchCaptureLedger::begin(owner.stream())?;
        if let Err(error) = owner.capture_begin() {
            drop(owner);
            drop(ledger);
            return Err(error);
        }
        let body_result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| body(Phase::Capture))) {
            Ok(result) => result,
            Err(payload) => Err(format!("Torch model capture panicked: {}", panic_message(&payload))),
        };
        if let Err(error) = body_result {
            drop(owner);
            drop(ledger);
            return Err(error);
        }
        if let Err(error) = owner.capture_end() {
            drop(owner);
            drop(ledger);
            return Err(error);
        }
        ledger.finish()?;
        owner.instantiate()?;
        let (nodes, _) = owner.info()?;
        Ok(Self { torch_owner: Some(owner), waiting_for_tail_barrier: false, graph: std::ptr::null_mut(), exec: std::ptr::null_mut(),
            stream: std::ptr::null_mut(), plan: plan.to_vec(), nodes: Some(nodes) })
    }

    pub(crate) fn torch_model_info(&self) -> Result<Option<Value>, String> {
        self.torch_owner.as_ref().map(|owner| owner.info().map(|(_,report)| report)).transpose()
    }

    pub(crate) fn torch_private_pool_receipt(&self) -> Result<Value, String> {
        if self.waiting_for_tail_barrier {
            return Err("Torch private pool snapshot preceded the tail barrier".into());
        }
        self.torch_owner.as_ref().ok_or("Missing Torch private pool owner")?.private_pool_receipt()
    }

    pub(crate) fn finish_torch_model(&mut self) -> Result<Option<Value>, String> {
        if self.waiting_for_tail_barrier {return Err("Torch graph finish preceded the tail barrier".into());}
        let Some(mut owner) = self.torch_owner.take() else { return Ok(None); };
        let (_, report)=owner.info()?;
        owner.destroy()?;
        Ok(Some(report))
    }

    /// The capture's node count, when one was taken.
    ///
    /// The all-step replay reports it under `graph_nodes`, the key the probe's
    /// own report uses, so the same reader serves both arms and a prediction
    /// about node counts can be checked on the arm it is about.
    pub fn nodes(&self) -> Option<usize> {
        self.nodes
    }

    /// Takes ownership of a capture that is already instantiated.
    ///
    /// [`Self::capture`] and [`attempt`] end with the same three handles; the
    /// probe builds the handle from the parts it measured, because its report
    /// attributes each phase separately and a single error text could not carry
    /// that.
    fn from_captured(
        graph: *mut c_void,
        exec: *mut c_void,
        stream: *mut c_void,
        plan: &[(usize, usize, u64)],
        nodes: Option<usize>,
    ) -> Self {
        Self { torch_owner: None, waiting_for_tail_barrier: false, graph, exec, stream, plan: plan.to_vec(), nodes }
    }

    /// Refills the bound pages from their recorded sources and replays the step.
    ///
    /// This is the per-step work WP5-b names: every page a captured copy reads is
    /// rewritten from the source the plan recorded **before** the launch, because
    /// a captured H2D node reads its page-locked source at replay time. The
    /// returned milliseconds cover the refill and the launch, both of which run
    /// once per step; the error is the driver's text from the launch or its
    /// synchronisation.
    ///
    /// `refill` is [`ENV_REPLAY_REFILL`], read once by the caller. When it is
    /// false the pass is skipped **entirely**: no page is read or written, so the
    /// pages keep whatever the previous launch left in them, and the report still
    /// carries the page count the pass would have walked. The launch itself is
    /// identical either way, so the two arms differ only in that pass.
    #[allow(dead_code)]
    pub fn replay_step(&mut self, refill: bool) -> Result<ReplayStep, String> {
        self.replay_step_for_tail(refill,false)
    }

    pub(crate) fn torch_model_owner_id(&self) -> Option<u64> {
        self.torch_owner.as_ref().map(TorchModelOwner::id)
    }

    /// Launches a model graph whose inputs were already staged on the forward
    /// stream. Batch decode has no host-page refill or per-launch copy report.
    pub(crate) fn launch_ordered_model(&mut self) -> Result<(), String> {
        let owner = self.ordered_model()?;
        owner.replay()?;
        self.waiting_for_tail_barrier = true;
        Ok(())
    }

    #[cfg(feature = "cuda-mem")]
    pub(crate) fn launch_ordered_model_observed(&mut self) -> Result<GraphReplayTimes, String> {
        let timing = self.ordered_model()?.replay_observed()?;
        self.waiting_for_tail_barrier = true;
        Ok(timing)
    }

    #[cfg(feature = "cuda-mem")]
    pub(crate) fn graph_topology(&self) -> Result<Value, String> {
        if self.waiting_for_tail_barrier {
            return Err("Graph topology requested before the tail barrier".into());
        }
        self.torch_owner.as_ref().ok_or("Missing Torch graph topology owner")?.topology()
    }

    fn ordered_model(&self) -> Result<&TorchModelOwner, String> {
        if self.waiting_for_tail_barrier {
            return Err("Graph replay preceded the previous tail barrier".into());
        }
        let owner = self.torch_owner.as_ref().ok_or("Ordered tail requires a Torch model graph")?;
        let stream = owner.stream();
        if stream.is_null() || ds41f_shim::stream::current() != stream || cudamem::copy_stream() != stream {
            return Err("Graph, output tail and copies must use the same installed stream".into());
        }
        Ok(owner)
    }

    pub(crate) fn replay_step_for_tail(&mut self, refill: bool, ordered: bool) -> Result<ReplayStep, String> {
        if ordered {
            self.ordered_model()?;
        } else if self.waiting_for_tail_barrier {
            return Err("Graph replay preceded the previous tail barrier".into());
        }
        let started = Instant::now();
        let pages = bound_page_count(&self.plan);
        let mut report = RefillReport { enabled: refill, pages, ..RefillReport::default() };
        if refill {
            let refill_started = Instant::now();
            let (refilled, from_source) = refill_from_sources(&self.plan);
            report.refilled = refilled;
            report.from_source = from_source;
            report.ms = refill_started.elapsed().as_secs_f64() * 1e3;
        }
        self.waiting_for_tail_barrier=ordered;
        if let Some(owner) = &self.torch_owner { owner.replay()?; }
        else { cudamem::graph_launch(self.exec, self.stream)?; }
        if !ordered {cudamem::device_sync()?;}
        Ok(ReplayStep {
            ms: started.elapsed().as_secs_f64() * 1e3,
            refill: report,
        })
    }

    // The caller just completed its real output boundary device barrier.
    // On an error, Drop still synchronizes the native owner before destroying it.
    pub(crate) fn tail_barrier_completed(&mut self) -> Result<(),String> {
        if !std::mem::replace(&mut self.waiting_for_tail_barrier,false) {
            return Err("No ordered graph launch to acknowledge".into());
        }
        Ok(())
    }
}

impl Drop for ReplayGraph {
    /// Destroys the exec, the graph and the stream, in that order.
    ///
    /// The order is the dependency order: an exec names its graph and the launch
    /// names the stream, so releasing the stream first would free an object the
    /// graph still launches on. The two graph destroys return no status and the
    /// stream's error is ignored, exactly as the probe's own teardown did.
    fn drop(&mut self) {
        // The Torch path borrows the caller's stream and owns no raw handles.
        if let Some(mut owner) = self.torch_owner.take() {
            let _ = owner.destroy();
            return;
        }
        // SAFETY: each pointer is either null or one the capture produced and this
        // handle owns; nothing else releases them.
        if !self.exec.is_null() {
            cudamem::graph_exec_destroy(self.exec);
        }
        if !self.graph.is_null() {
            cudamem::graph_destroy(self.graph);
        }
        if !self.stream.is_null() {
            let _ = cudamem::stream_destroy(self.stream);
        }
    }
}

/// The switch that lets a replay skip the per-step page refill.
///
/// `1` (the default when the variable is unset or empty) is WP5-b's behaviour:
/// before every launch each bound page is rewritten from the source its captured
/// copy recorded. `0` skips the pass entirely, so the pages keep whatever the
/// previous launch left in them. The value is read once by the caller and passed
/// to [`ReplayGraph::replay_step`], because a flag that changed meaning mid-run
/// would make the arm's steps incomparable.
pub const ENV_REPLAY_REFILL: &str = "DS41F_REPLAY_REFILL";

/// Parses one `DS41F_REPLAY_REFILL` value.
///
/// Unset and the empty string are the default (`true`); anything else must name
/// one of the two states, so a typo is refused instead of silently measuring the
/// other arm. `1`/`true`/`on` refill, `0`/`false`/`off` skip.
pub fn replay_refill_from_value(value: Option<&str>) -> Result<bool, String> {
    match value {
        None | Some("") | Some("1") | Some("true") | Some("on") => Ok(true),
        Some("0") | Some("false") | Some("off") => Ok(false),
        Some(other) => Err(format!(
            "{ENV_REPLAY_REFILL}={other:?} is not a state: use 1 (refill before every replay,              the default) or 0 (skip the refill pass)"
        )),
    }
}

/// Reads the process's [`ENV_REPLAY_REFILL`] once.
pub fn replay_refill_enabled() -> Result<bool, String> {
    replay_refill_from_value(std::env::var(ENV_REPLAY_REFILL).ok().as_deref())
}

/// How many bound pages this plan covers: one per recorded copy with a page.
///
/// This is the walk [`refill_from_sources`] takes, counted without copying, so a
/// skipped pass can still report what it would have visited.
fn bound_page_count(plan: &[(usize, usize, u64)]) -> usize {
    let mut pages = 0usize;
    for (dst, len, calls) in plan {
        if *len == 0 {
            continue;
        }
        for call in 0..(*calls).max(1) as usize {
            if copystage::page_slot_bytes(*dst as *mut c_void, call).is_some() {
                pages += 1;
            }
        }
    }
    pages
}

/// Rewrites every bound page of the plan from the source its copy recorded.
///
/// A captured H2D node reads its page-locked source at replay time, so what a
/// step replays is what the page holds at the launch, not what the captured step
/// left there. The plan records, per destination and per copy, the address and
/// length that copy read ([`copystage::page_slot_source`]), which is where the next
/// step's value comes from. A page whose source the plan does not name falls back
/// to the bytes it already holds, exactly as [`refresh_pages`] writes them back.
///
/// Returns `(refilled, from_source)`: how many pages were written, and how many of
/// them took their bytes from a recorded source. `refilled` is the count
/// [`refresh_pages`] reports as `refreshed` for the same plan, which the unit test
/// pins: with no source recorded the two helpers are the same pass.
fn refill_from_sources(plan: &[(usize, usize, u64)]) -> (usize, usize) {
    let mut refilled = 0usize;
    let mut from_source = 0usize;
    for (dst, len, calls) in plan {
        // The plan records the largest uploaded length and how many copies read
        // it; each copy binds its own page, so the driver walks them in order.
        for call in 0..(*calls).max(1) as usize {
            let Some(size) = copystage::page_slot_bytes(*dst as *mut c_void, call) else {
                continue;
            };
            let want = (*len).min(size);
            if want == 0 {
                continue;
            }
            let (bytes, recorded) = match copystage::page_slot_source(*dst as *mut c_void, call) {
                Some((source, source_len)) if !source.is_null() => {
                    // A copy never reads past its own recorded length, and a page
                    // never holds more than the plan's largest length.
                    let count = source_len.min(want);
                    if count == 0 {
                        continue;
                    }
                    // SAFETY: the plan recorded this address and length for the
                    // copy that bound the page, and the caller keeps the step's
                    // source alive for as long as the graph replays.
                    let current = unsafe { core::slice::from_raw_parts(source, count) };
                    (current.to_vec(), true)
                }
                _ => match copystage::read_page_slot(*dst as *mut c_void, call, want) {
                    Ok(bytes) => (bytes, false),
                    Err(_) => continue,
                },
            };
            if copystage::write_page_slot(*dst as *mut c_void, call, &bytes).is_ok() {
                refilled += 1;
                if recorded {
                    from_source += 1;
                }
            }
        }
    }
    (refilled, from_source)
}

/// Captures one decode step on a non-default stream and reports what stopped it.
///
/// `warm_enabled` says whether the caller wants the pre-capture warm-up phase.
/// When it is true the closure is called once with [`Phase::Warm`] after the
/// stream is installed and before `cudaStreamBeginCapture`; the result is
/// discarded by the caller and the capture then runs on the same stream. When
/// it is false the phase is not called at all, so the arm is the un-warmed
/// control the stopgap is measured against.
///
/// `page_experiments` selects what follows the capture. `true` is the probe:
/// the pages are refreshed after the first launch and the graph is launched
/// again for the page-identity experiments, so the attempt measures the capture
/// and the page path. `false` is the replay arm: the bound pages are refreshed
/// **before** the single launch, because they are the step's inputs and the
/// replay reads them at launch time, and the graph is launched exactly once
/// because the buffers after that launch are the caller's product — a second
/// launch would rewrite them, and the position experiments would corrupt them.
pub fn attempt<F>(
    warm_enabled: bool,
    page_experiments: bool,
    plan: &[(usize, usize, u64)],
    mut body: F,
) -> Attempt
where
    F: FnMut(Phase) -> Result<(), String>,
{
    let violations_before = copystage::stats().capture_violations;
    let stream = match cudamem::capture_stream_create() {
        Ok(stream) => stream,
        Err(error) => return Attempt::failed("stream_create_failed", error),
    };
    // The step captured here must run on the stream being captured, or the whole
    // exercise measures the hole it is meant to close: install the capture stream
    // as the forward's for the duration of the attempt.
    let scope = match ds41f_shim::stream::install(stream) {
        Ok(scope) => scope,
        Err(error) => {
            let _ = cudamem::stream_destroy(stream);
            return Attempt::failed("stream_install_failed", error);
        }
    };
    // The staging arena must be idle before the graph binds its pages.
    if let Err(error) = cudamem::device_sync() {
        let _ = cudamem::stream_destroy(stream);
        return Attempt::failed("sync_failed", error);
    }
    let mut attempt = Attempt::failed("not_run", String::new());
    attempt.stream_created = format!("{stream:p}");
    attempt.stream_installed_before_warm =
        format!("{:p}", ds41f_shim::stream::current());
    // The warm-up: one call on the stream the capture will use, with the result
    // discarded. The vendor's own comment says each stream must be warmed before
    // capture; this is that step, not a move of the gate's work.
    if warm_enabled {
        let warm_started = Instant::now();
        let warm_result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            body(Phase::Warm)
        })) {
            Ok(result) => result,
            Err(payload) => Err(format!(
                "the warm-up panicked before the capture: {}",
                panic_message(&payload)
            )),
        };
        attempt.warm_ms = warm_started.elapsed().as_secs_f64() * 1e3;
        match warm_result {
            Ok(()) => {
                attempt.warm_status = "ok";
                attempt.warm_detail =
                    "the warm-up ran on the capture stream and its result was discarded; the \
                     one-time per-stream initialisation it forces is complete before cudaStreamBeginCapture"
                        .to_string();
                // The warm-up's one-time zeroing must be complete before the
                // capture begins; otherwise the graph could record a pending
                // write that the replay repeats.
                let _ = cudamem::take_last_error();
                if let Err(error) = cudamem::device_sync() {
                    attempt.warm_status = "sync_failed";
                    attempt.warm_detail = error;
                    drop(scope);
                    return attempt;
                }
            }
            Err(error) => {
                attempt.warm_status = "failed";
                attempt.warm_detail = error.clone();
                attempt.verdict = "warm_failed";
                attempt.detail = error;
                let _ = cudamem::take_last_error();
                let _ = cudamem::device_sync();
                drop(scope);
                let _ = cudamem::stream_destroy(stream);
                return attempt;
            }
        }
    } else {
        attempt.warm_status = "disabled";
        attempt.warm_detail = "no warm-up phase was requested for this arm".to_string();
    }
    attempt.stream_installed_before_capture =
        format!("{:p}", ds41f_shim::stream::current());
    let started = Instant::now();
    match cudamem::capture_begin(stream) {
        Ok(()) => {}
        Err(error) => {
            attempt.verdict = "begin_refused";
            attempt.detail = error;
            drop(scope);
            let _ = cudamem::stream_destroy(stream);
            return attempt;
        }
    }
    attempt.begin_ms = started.elapsed().as_secs_f64() * 1e3;
    attempt.capturing_seen = cudamem::stream_is_capturing(stream).ok();
    let record_started = Instant::now();
    // A panic inside the captured step is a result the probe has to report, not a
    // process exit: the step's Drop impls then run with the capture still active
    // and the driver refuses their frees, which turns a finding into a crash.
    let body_result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        body(Phase::Capture)
    })) {
        Ok(result) => result,
        Err(payload) => Err(format!(
            "the step panicked under the capture: {}",
            panic_message(&payload)
        )),
    };
    attempt.record_ms = record_started.elapsed().as_secs_f64() * 1e3;
    let end_started = Instant::now();
    let ended = cudamem::capture_end();
    attempt.end_ms = end_started.elapsed().as_secs_f64() * 1e3;
    attempt.capture_violations = copystage::stats()
        .capture_violations
        .saturating_sub(violations_before);
    match (body_result, ended) {
        (Err(error), end) => {
            attempt.verdict = "refused";
            attempt.detail = error;
            attempt.end_detail = match end {
                Ok(graph) => {
                    // A capture that closed despite the body's refusal still has a
                    // node count, and the count is what says how far the recording
                    // got before the refusal.
                    attempt.nodes = cudamem::graph_nodes(graph).ok();
                    cudamem::graph_destroy(graph);
                    "ok (the capture closed despite the refusal)".to_string()
                }
                Err(error) => error,
            };
        }
        (Ok(()), Err(error)) => {
            attempt.verdict = "capture_failed";
            attempt.detail = error;
            attempt.end_detail = "failed".to_string();
        }
        (Ok(()), Ok(graph)) => {
            // The number this item exists for: taken before the instantiation so
            // the report carries it even when instantiating fails. Every later
            // capture change compares this figure with its own run's.
            attempt.nodes = cudamem::graph_nodes(graph).ok();
            if !page_experiments {
                // The replay arm. The pages are the step's inputs, so the refresh
                // runs before the one launch; that launch's buffer contents are the
                // caller's product, so nothing here launches the graph again.
                let instantiate_started = Instant::now();
                match cudamem::graph_instantiate(graph) {
                    Err(error) => {
                        attempt.verdict = "instantiate_failed";
                        attempt.detail = error;
                    }
                    Ok(exec) => {
                        attempt.instantiate_ms =
                            Some(instantiate_started.elapsed().as_secs_f64() * 1e3);
                        // The capture has one owner from here on: the handle the
                        // multi-step replay keeps. This arm measures every phase on
                        // its own and reports a verdict per failure, so it builds
                        // the handle from the parts it already holds rather than
                        // calling [`ReplayGraph::capture`], whose single error text
                        // could not carry those fields.
                        let replay =
                            ReplayGraph::from_captured(graph, exec, stream, plan, attempt.nodes);
                        let (pages, skipped, ms, error) = refresh_pages(&replay.plan);
                        attempt.refresh_pages = pages;
                        attempt.refresh_skipped = skipped;
                        attempt.refresh_ms = ms;
                        attempt.refresh_error = error;
                        let launch_started = Instant::now();
                        match cudamem::graph_launch(replay.exec, replay.stream)
                            .and_then(|()| cudamem::device_sync())
                        {
                            Ok(()) => {
                                attempt.verdict = "captured";
                                attempt.detail =
                                    "the pages were refreshed before the one launch, and that \
                                     launch is the step's replay; the caller runs the model tail \
                                     eagerly on the buffers it wrote and continues the sequence"
                                        .to_string();
                            }
                            Err(error) => {
                                attempt.verdict = "launch_failed";
                                attempt.detail = error;
                            }
                        }
                        attempt.launch_ms = Some(launch_started.elapsed().as_secs_f64() * 1e3);
                        // The handle owns the exec, the graph and the stream, so its
                        // Drop is the teardown this arm used to spell out. The stream
                        // is uninstalled first, and the tail's cleanup then runs last:
                        // a refused call can leave a sticky error that would make the
                        // next eager step read as a failure it did not cause.
                        drop(scope);
                        drop(replay);
                        let _ = cudamem::take_last_error();
                        let _ = cudamem::device_sync();
                        return attempt;
                    }
                }
                // Reached only when the instantiation failed: the graph exists but
                // nothing else owns it.
                cudamem::graph_destroy(graph);
                // The same cleanup as the tail of this function: a refused call
                // can leave a sticky error that would make the next eager step
                // read as a failure it did not cause.
                let _ = cudamem::take_last_error();
                let _ = cudamem::device_sync();
                drop(scope);
                let _ = cudamem::stream_destroy(stream);
                return attempt;
            }
            let instantiate_started = Instant::now();
            match cudamem::graph_instantiate(graph) {
                Err(error) => {
                    attempt.verdict = "instantiate_failed";
                    attempt.detail = error;
                }
                Ok(exec) => {
                    attempt.instantiate_ms = Some(instantiate_started.elapsed().as_secs_f64() * 1e3);
                    let launch_started = Instant::now();
                    match cudamem::graph_launch(exec, stream).and_then(|()| cudamem::device_sync()) {
                        Ok(()) => {
                            attempt.verdict = "captured";
                            // The replay path's first step: rewrite every page the
                            // plan bound (with its current bytes for now -- the
                            // different-step inputs use the same path), then
                            // measure the warm launches.
                            let (pages, skipped, ms, error) = refresh_pages(plan);
                            attempt.refresh_pages = pages;
                            attempt.refresh_skipped = skipped;
                            attempt.refresh_ms = ms;
                            attempt.refresh_error = error;
                            // The page-identity experiment: the first launch's
                            // output, a same-bytes refresh and a second launch
                            // (must be bit equal), then a position bump and a third
                            // launch (must differ -- the graph reads the page).
                            let first_output = read_output_probe();
                            let same = cudamem::graph_launch(exec, stream)
                                .and_then(|()| cudamem::device_sync())
                                .is_ok();
                            let same_output = read_output_probe();
                            if same {
                                attempt.page_bit_equal = match (&first_output, &same_output) {
                                    (Some(a), Some(b)) => Some(a == b),
                                    _ => None,
                                };
                            }
                            attempt.position_pages = bump_position_pages(&with_sites());
                            if attempt.position_pages > 0 {
                                let bumped = cudamem::graph_launch(exec, stream)
                                    .and_then(|()| cudamem::device_sync())
                                    .is_ok();
                                if bumped {
                                    attempt.page_changed_by_position = match (&same_output, &read_output_probe()) {
                                        (Some(a), Some(b)) => Some(a != b),
                                        _ => None,
                                    };
                                }
                            }
                            // The all-pages sentinel is not launched: a corrupted
                            // page can trap the vendor kernels and take the process
                            // down (the first attempt crashed), so the count alone
                            // is reported and the destructive launch stays out.
                            attempt.any_pages = 0;
                            // The compressor's lens page: its context lengths are
                            // the step's positions in i32 form, and moving them
                            // changes which window closes, so the stored page must
                            // move. This is the sensitive-output pair for D4.
                            attempt.lens_pages = bump_step_i32(&with_sites(), 1);
                            if attempt.lens_pages > 0 {
                                let bumped = cudamem::graph_launch(exec, stream)
                                    .and_then(|()| cudamem::device_sync())
                                    .is_ok();
                                if bumped {
                                    attempt.page_changed_by_lens = match (&same_output, &read_output_probe()) {
                                        (Some(a), Some(b)) => Some(a != b),
                                        _ => None,
                                    };
                                }
                            }
                            // The replay-path measurement the plan asks for: the
                            // same graph and the same pinned pages, launched again.
                            // The first launch above is cold (instruction cache,
                            // page tables); the median of these is the warm cost.
                            for _ in 0..WARM_LAUNCHES {
                                let started = Instant::now();
                                if cudamem::graph_launch(exec, stream)
                                    .and_then(|()| cudamem::device_sync())
                                    .is_err()
                                {
                                    break;
                                }
                                attempt.warm_launch_ms.push(started.elapsed().as_secs_f64() * 1e3);
                            }
                            attempt.detail =
                                "the whole step recorded and replayed; launch_ms is the first \
                                 (cold) launch and warm_launch_ms the follows; the replay path's \
                                 page refresh between different steps is not part of this attempt"
                                    .to_string();
                        }
                        Err(error) => {
                            attempt.verdict = "launch_failed";
                            attempt.detail = error;
                        }
                    }
                    attempt.launch_ms = Some(launch_started.elapsed().as_secs_f64() * 1e3);
                    cudamem::graph_exec_destroy(exec);
                }
            }
            cudamem::graph_destroy(graph);
        }
    }
    // Leave the context usable: a refused call inside a capture can leave a sticky
    // error that would make the next eager step read as a failure it did not cause.
    let _ = cudamem::take_last_error();
    let _ = cudamem::device_sync();
    drop(scope);
    let _ = cudamem::stream_destroy(stream);
    attempt
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cudamem::fake;
    use crate::layer0::Buffer;
    use ds41f_sys::abi::dtype;

    #[test]
    fn the_four_stream_scope_outcomes_are_distinguished() {
        let effect = vec![0x5Au8; 4];
        let other = vec![0xEEu8; 4];
        assert_eq!(classify(&other, &effect, &effect).0, "recorded");
        assert_eq!(classify(&other, &other, &effect).0, "dropped");
        assert_eq!(classify(&effect, &effect, &effect).0, "eager_and_recorded");
        assert_eq!(classify(&effect, &other, &effect).0, "eager_and_not_recorded");
    }

    #[test]
    fn a_first_difference_names_its_offset() {
        assert_eq!(first_difference(&[1, 2, 3], &[1, 9, 3]), "byte 1: 0x02 != 0x09");
        assert_eq!(first_difference(&[1, 2], &[1, 2]), "none");
        assert_eq!(first_difference(&[1], &[1, 2]), "length 1 != 2");
    }

    #[test]
    fn ordered_replay_cannot_reuse_or_close_before_the_tail_barrier() {
        let mut graph = ReplayGraph::from_captured(
            core::ptr::null_mut(), core::ptr::null_mut(), core::ptr::null_mut(), &[], Some(1),
        );
        assert!(graph.tail_barrier_completed().is_err());
        graph.waiting_for_tail_barrier = true;
        assert!(matches!(graph.replay_step_for_tail(false, true), Err(e) if e.contains("previous tail barrier")));
        assert!(matches!(graph.launch_ordered_model(), Err(e) if e.contains("previous tail barrier")));
        assert!(matches!(graph.finish_torch_model(), Err(e) if e.contains("preceded the tail barrier")));
        graph.tail_barrier_completed().unwrap();
        assert!(graph.finish_torch_model().unwrap().is_none());
        assert!(matches!(graph.replay_step_for_tail(false, true), Err(e) if e.contains("requires a Torch")));
        assert!(matches!(graph.launch_ordered_model(), Err(e) if e.contains("requires a Torch")));
    }

    /// The replay handle carries the capture's node count, so the all-step arm can
    /// report `graph_nodes` under the same key the probe's report uses.
    ///
    /// A null handle is never launched and every destroy is guarded, so the record
    /// can be built and read without a device; the count is the value the handle
    /// was constructed with, which is what `graph_replay_all` reports.
    #[test]
    fn a_replay_handle_carries_the_captures_node_count() {
        let handle = ReplayGraph::from_captured(
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            &[],
            Some(2270),
        );
        assert_eq!(handle.nodes(), Some(2270), "the count the capture answered is the handle's");
        drop(handle);
        // A handle built without a count reports none rather than a zero, which
        // would read as an empty graph and mean something else.
        let unknown = ReplayGraph::from_captured(
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            &[],
            None,
        );
        assert_eq!(unknown.nodes(), None);
    }

    #[test]
    fn an_attempt_that_never_ran_reports_its_placement() {
        let attempt = Attempt::failed("begin_refused", "no stream".to_string());
        let value = attempt.json();
        assert_eq!(value["verdict"], "begin_refused");
        assert!(value["placement"].as_str().unwrap_or("").contains("throwaway eager step"));
        assert!(value["instantiate_ms"].is_null());
        // A capture that produced no graph has no node count to report. A zero
        // would read as an empty graph, which is a different statement, so the
        // field is null until a capture closes.
        assert!(value["graph_nodes"].is_null(), "no capture closed, so no count");
        // The binding itself, through the backend table a host test can install:
        // the count the driver would answer is the count the capture path reports,
        // which is what lets the first capture attempt be compared with its next
        // revision. The null handle is refused by both the real and the fake table.
        let _guard = fake::enter_device();
        fake::set_graph_nodes(23);
        assert_eq!(
            cudamem::graph_nodes(core::ptr::null_mut()),
            Err("cudaGraphGetNodes: the graph handle is null".to_string())
        );
        assert_eq!(cudamem::graph_nodes(1 as *mut c_void), Ok(23), "the table's count is reported");
        fake::set_graph_nodes(0);
    }

    /// The refill driver's fallback (WP5-b): a page with no recorded source is
    /// rewritten with the bytes it already holds, which is the pass
    /// [`refresh_pages`] makes, so the two report the same number of pages for the
    /// same plan.
    ///
    /// The fake backend backs a page with host memory, so this runs the same read
    /// and write the replay uses; only the launch needs a device.
    #[test]
    fn refill_from_sources_matches_refresh_pages_without_a_recorded_source() {
        let _guard = fake::enter_device();
        // The pin plan is process-global, so "no source recorded" is made a fact of
        // this test rather than of whatever ran before it.
        copystage::begin_pin_plan();
        let _ = copystage::end_pin_plan();
        // The capture's pre-bind registers one page per recorded copy; a step that
        // uploads to one destination twice binds two.
        let dst = 0x00aa_0000_0000_1000usize;
        copystage::reserve_staging(dst as *mut c_void, 64, 2).expect("bind two pages");
        copystage::write_page_slot(dst as *mut c_void, 0, &[0x7Au8; 64]).expect("seed page 0");
        copystage::write_page_slot(dst as *mut c_void, 1, &[0x7Bu8; 64]).expect("seed page 1");
        let plan = [(dst, 64usize, 2u64)];
        assert_eq!(bound_page_count(&plan), 2, "both recorded copies have a page");
        let (refreshed, skipped, _, error) = refresh_pages(&plan);
        assert_eq!(error, None);
        assert_eq!((refreshed, skipped), (2, 0), "every copy has a page");
        let (refilled, from_source) = refill_from_sources(&plan);
        assert_eq!(
            refilled, refreshed,
            "with no source recorded the refill writes the pages the refresh writes"
        );
        assert_eq!(from_source, 0, "no source was recorded, so no page came from one");
        // The fallback wrote each page back byte for byte, so the seeds survive.
        assert_eq!(
            copystage::read_page_slot(dst as *mut c_void, 0, 64).expect("read page 0"),
            vec![0x7Au8; 64]
        );
        assert_eq!(
            copystage::read_page_slot(dst as *mut c_void, 1, 64).expect("read page 1"),
            vec![0x7Bu8; 64]
        );
        // A destination the plan names with no page at all is the refresh's skip
        // case; the refill cannot write it either, and its second count is the
        // sources it used, not the pages it skipped.
        let unbound = 0x00aa_0000_0000_2000usize;
        let with_unbound = [(dst, 64usize, 2u64), (unbound, 32usize, 1u64)];
        let (refreshed, skipped, _, error) = refresh_pages(&with_unbound);
        assert_eq!(error, None);
        assert_eq!((refreshed, skipped), (2, 1), "the second destination has no page");
        assert_eq!(refill_from_sources(&with_unbound), (2, 0));
    }

    /// The other half of WP5-b's refill: when the plan recorded where a copy read
    /// from, the page is refilled from that address's **current** bytes, not from
    /// the bytes the captured step left in the page.
    #[test]
    fn refill_from_sources_refills_a_page_from_its_recorded_source() {
        let _guard = fake::enter_device();
        // The synchronous control path records its source exactly like the staged
        // path does, and needs no step region.
        copystage::set_thread_async(Some(false));
        let mut source = vec![0x11u8; 64];
        let mut buffer = Buffer::zeros(&[16], dtype::F32);
        let dst = buffer.tensor.data as *mut c_void;
        // The capture's pre-bind registers the page before the capture begins.
        copystage::reserve_staging(dst, 64, 1).expect("bind a page");
        // A value the source never holds: a refill that wrote nothing, or wrote the
        // captured bytes back, cannot produce the bytes asserted below.
        copystage::write_page_slot(dst, 0, &[0x7Au8; 64]).expect("seed the page");
        copystage::begin_pin_plan();
        buffer.upload(&source).expect("the captured step's upload");
        assert_eq!(copystage::end_pin_plan(), 1, "one destination was uploaded to");
        let plan = copystage::pin_plan_entries_with_calls();
        assert_eq!(plan, vec![(dst as usize, 64usize, 1u64)]);
        assert_eq!(copystage::page_slot_source(dst, 0), Some((source.as_ptr(), 64)));
        // The step's input moves after the capture: the replay has to read what the
        // source holds now.
        source.fill(0x22);
        assert_eq!(
            refill_from_sources(&plan),
            (1, 1),
            "the page was refilled, and it came from the recorded source"
        );
        assert_eq!(
            copystage::read_page_slot(dst, 0, 64).expect("read the page"),
            vec![0x22u8; 64],
            "the page holds the source's current bytes, not the captured value or the seed"
        );
        copystage::set_thread_async(None);
    }

    /// The refill switch: unset is the delivered behaviour, the two states are
    /// accepted, and a value that names neither is refused rather than silently
    /// measuring one of the arms.
    #[test]
    fn replay_refill_switch_defaults_on_and_refuses_unknown_values() {
        assert_eq!(replay_refill_from_value(None), Ok(true), "unset is the delivered pass");
        assert_eq!(replay_refill_from_value(Some("")), Ok(true), "empty is unset");
        assert_eq!(replay_refill_from_value(Some("1")), Ok(true));
        assert_eq!(replay_refill_from_value(Some("true")), Ok(true));
        assert_eq!(replay_refill_from_value(Some("0")), Ok(false));
        assert_eq!(replay_refill_from_value(Some("false")), Ok(false));
        assert_eq!(replay_refill_from_value(Some("off")), Ok(false));
        let error = replay_refill_from_value(Some("skip")).expect_err("a typo is refused");
        assert!(error.contains(ENV_REPLAY_REFILL), "the refusal names the switch: {error}");
        assert!(error.contains("skip"), "the refusal quotes the value: {error}");
    }

    /// A skipped pass reports the pages it would have walked, not zero: the arm
    /// has to be able to say what it left alone.
    #[test]
    fn a_skipped_refill_still_reports_its_page_count() {
        let _guard = fake::enter_device();
        copystage::begin_pin_plan();
        let _ = copystage::end_pin_plan();
        let dst = 0x00aa_0000_0000_3000usize;
        copystage::reserve_staging(dst as *mut c_void, 64, 2).expect("bind two pages");
        let plan = [(dst, 64usize, 2u64)];
        assert_eq!(bound_page_count(&plan), 2);
        // The report is what a skipped pass would build: no page is written, but
        // the walk length is named.
        let report = RefillReport {
            enabled: false,
            pages: bound_page_count(&plan),
            ..RefillReport::default()
        };
        assert_eq!(report.pages, 2);
        assert_eq!((report.refilled, report.from_source), (0, 0));
        let value = report.json();
        assert_eq!(value["enabled"], serde_json::json!(false));
        assert_eq!(value["pages"], serde_json::json!(2));
        assert_eq!(value["refilled"], serde_json::json!(0));
    }
}
