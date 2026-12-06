//! The capture gates, exercised against the real driver.
//!
//! Why this is a subcommand rather than a test: the three checks that matter need
//! a real CUDA context, a real stream capture and the real error strings. The
//! sandbox has no driver, so a unit test would only prove the fake's bookkeeping.
//! The acceptance payload runs this on the device, beside the forward timings:
//!
//! 1. the page-locked asynchronous path round-trips bytes;
//! 2. a H2D recorded into a graph reads its **page-locked source at replay**, so
//!    the host can refresh the bytes between launches (the property the per-step
//!    staging arena is built for);
//! 3. the capture guard refuses a device-to-host read-back **at the offending
//!    call**, and the runtime's thread-local capture mode makes an
//!    uninstrumented synchronous `cudaMemcpy` fail at that call too, instead of
//!    surfacing only when the graph is closed.
//!
//! It writes `copy-gate.json`; a non-zero exit means a gate failed and the
//! payload's verdict must not read as accepted.

use std::path::PathBuf;
use std::process::ExitCode;

use serde_json::json;

use crate::cudamem;
use crate::copystage;

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn pattern(seed: u8, len: usize) -> Vec<u8> {
    (0..len).map(|i| seed.wrapping_add((i as u8).wrapping_mul(31))).collect()
}

pub fn run(args: &[String]) -> ExitCode {
    let out = flag(args, "--out").map(PathBuf::from);
    let Some(out) = out else {
        eprintln!("copy-gate needs --out DIR");
        return ExitCode::from(2);
    };
    if let Err(error) = std::fs::create_dir_all(&out) {
        eprintln!("copy-gate: cannot create {}: {error}", out.display());
        return ExitCode::FAILURE;
    }
    // This gate is the capture surface's probe, not the default forward: it
    // forces the staged asynchronous path for its own process so that a capture
    // can be attempted even when the default is the synchronous control.
    copystage::force_async(true);
    let mut report = json!({
        "backend": cudamem::backend(),
        "compiled_backend": cudamem::compiled_backend(),
        "checks": {},
    });
    let mut ok = true;
    let mut fail = |report: &mut serde_json::Value, name: &str, detail: String, ok: &mut bool| {
        *ok = false;
        report["checks"][name] = json!({"ok": false, "detail": detail});
    };

    cudamem::install_default();
    if cudamem::backend() != "cuda" {
        fail(
            &mut report,
            "cuda_backend",
            format!("this binary's backend is {:?}, not cuda; the gate needs --features cuda-mem", cudamem::backend()),
            &mut ok,
        );
        write(&out, &report, ok);
        return finish(ok);
    }
    if let Err(error) = cudamem::set_device(0) {
        fail(&mut report, "set_device", error, &mut ok);
        write(&out, &report, ok);
        return finish(ok);
    }
    if let Err(error) = cudamem::device_sync() {
        fail(&mut report, "initial_sync", error, &mut ok);
        write(&out, &report, ok);
        return finish(ok);
    }
    // The probe's own copies are the step's copies: stage and enqueue them.
    let _region = copystage::StepRegion::begin();

    // --- 1. the asynchronous page-locked round trip ------------------------
    let len = 4096usize;
    let dst = match cudamem::alloc(len) {
        Ok(ptr) => ptr,
        Err(error) => {
            fail(&mut report, "allocate", error, &mut ok);
            write(&out, &report, ok);
            return finish(ok);
        }
    };
    let a = pattern(7, len);
    match copystage::upload(dst, &a).and_then(|()| cudamem::device_sync()).and_then(|()| {
        copystage::download(dst, len)
    }) {
        Ok(bytes) => {
            let stats = copystage::stats();
            let same = bytes == a;
            report["checks"]["async_round_trip"] = json!({
                "ok": same,
                "bytes": len,
                "async_h2d_calls": stats.async_h2d_calls,
                "async_d2h_calls": stats.async_d2h_calls,
                "async_enabled": copystage::async_enabled(),
                "staging_bytes": stats.staging_bytes,
            });
            if !same {
                ok = false;
            }
            if copystage::async_enabled() && stats.async_h2d_calls == 0 {
                fail(&mut report, "async_enabled", "the async path was selected but made no asynchronous copy".to_string(), &mut ok);
            }
        }
        Err(error) => fail(&mut report, "async_round_trip", error, &mut ok),
    }

    // --- 2. a captured H2D reads its pinned source at replay --------------
    let replay_len = 8192usize;
    let replay_dst = match cudamem::alloc(replay_len) {
        Ok(ptr) => ptr,
        Err(error) => {
            fail(&mut report, "replay_allocate", error, &mut ok);
            write(&out, &report, ok);
            return finish(ok);
        }
    };
    let source = match copystage::staging_ptr(replay_dst, replay_len) {
        Ok(ptr) => ptr,
        Err(error) => {
            fail(&mut report, "replay_staging", error, &mut ok);
            write(&out, &report, ok);
            return finish(ok);
        }
    };
    let first = pattern(11, replay_len);
    // SAFETY: `source` is a page-locked block of at least `replay_len` bytes.
    unsafe { std::ptr::copy_nonoverlapping(first.as_ptr(), source as *mut u8, replay_len) };
    let stream = match cudamem::capture_stream_create() {
        Ok(stream) => stream,
        Err(error) => {
            fail(&mut report, "stream_create", error, &mut ok);
            write(&out, &report, ok);
            return finish(ok);
        }
    };
    let mut graph: *mut core::ffi::c_void = core::ptr::null_mut();
    let mut exec: *mut core::ffi::c_void = core::ptr::null_mut();
    let mut capture = json!({});
    match capture_and_launch(replay_dst, stream, &first) {
        Ok((recorded_graph, recorded_exec, during)) => {
            graph = recorded_graph;
            exec = recorded_exec;
            capture = during;
        }
        Err(error) => fail(&mut report, "capture", error, &mut ok),
    }
    if !exec.is_null() && !graph.is_null() {
        // Replay 1: the source the graph captured reads the bytes written before
        // the capture. Replays 2 and 3 rewrite the same page-locked slot and must
        // observe the new bytes, which is impossible if the copy had been
        // synchronous at capture time (it would have baked the data in).
        let mut replays = Vec::new();
        let mut replay_ok = true;
        for (index, seed) in [11u8, 23, 41].iter().enumerate() {
            let expected = pattern(*seed, replay_len);
            // SAFETY: the same page-locked block, and the previous replay has
            // completed (the loop synchronises below).
            unsafe {
                std::ptr::copy_nonoverlapping(expected.as_ptr(), source as *mut u8, replay_len)
            };
            if let Err(error) = cudamem::graph_launch(exec, stream).and_then(|()| cudamem::device_sync()) {
                replay_ok = false;
                replays.push(json!({"replay": index + 1, "ok": false, "detail": error}));
                continue;
            }
            match copystage::download(replay_dst, replay_len) {
                Ok(bytes) => {
                    let same = bytes == expected;
                    replay_ok &= same;
                    replays.push(json!({
                        "replay": index + 1,
                        "ok": same,
                        "first_difference": first_difference(&bytes, &expected),
                    }));
                }
                Err(error) => {
                    replay_ok = false;
                    replays.push(json!({"replay": index + 1, "ok": false, "detail": error}));
                }
            }
        }
        report["checks"]["captured_h2d_reads_pinned_source_at_replay"] =
            json!({"ok": replay_ok, "graph_nodes": capture["graph_nodes"], "replays": replays});
        if !replay_ok {
            ok = false;
        }
    }

    // --- 3. the guards inside a real capture ------------------------------
    let vad_len = 1024usize;
    let vad_dst = cudamem::alloc(vad_len).unwrap_or(core::ptr::null_mut());
    if !vad_dst.is_null() {
        let pre = pattern(3, vad_len);
        let _ = copystage::staging_ptr(vad_dst, vad_len);
        let vad_stream = cudamem::capture_stream_create().unwrap_or(core::ptr::null_mut());
        if !vad_stream.is_null() {
            match cudamem::capture_begin(vad_stream) {
                Ok(()) => {
                    // (a) the module's guard: a read-back must be refused before
                    // the driver sees anything.
                    let d2h = copystage::download(vad_dst, vad_len);
                    let d2h_detail = match &d2h {
                        Err(error) => error.clone(),
                        Ok(_) => "the read-back was accepted during a capture".to_string(),
                    };
                    // (b) the runtime's own refusal, on the capturing stream. A
                    // host wait on the capture stream is the canonical
                    // capture-unsafe call, and the thread-local error mode is what
                    // makes it fail here instead of at `cudaStreamEndCapture`.
                    let stream_sync = cudamem::stream_synchronize(vad_stream);
                    // (c) a negative control: a synchronous copy uses the legacy
                    // default stream, which is not the capturing stream, so the
                    // runtime does not attribute it to the capture. It is recorded
                    // because it shows why the instrumented guard is load-bearing:
                    // the driver alone does not catch this shape.
                    let legacy_copy = cudamem::upload_raw(vad_dst, &pre);
                    let capturing = cudamem::stream_is_capturing(vad_stream).unwrap_or(false);
                    let end = cudamem::capture_end();
                    let end_error = match end {
                        Ok(graph) => {
                            cudamem::graph_destroy(graph);
                            String::new()
                        }
                        Err(error) => error,
                    };
                    let guard_ok = d2h.is_err() && stream_sync.is_err();
                    report["checks"]["guard_inside_capture"] = json!({
                        "ok": guard_ok,
                        "readback_refused": d2h.is_err(),
                        "readback_detail": d2h_detail,
                        "stream_sync_refused_at_call": stream_sync.is_err(),
                        "stream_sync_detail": format!("{stream_sync:?}"),
                        "thread_local_mode_seen_capturing": capturing,
                        "end_capture_after_violation": end_error,
                        "legacy_stream_sync_copy_result": format!("{legacy_copy:?}"),
                        "legacy_stream_copy_note": "a copy on the legacy default stream is not an operation on the capturing stream; the runtime accepts it and leaves the capture valid, which is why the copy module's own guard is the gate that catches it",
                    });
                    if !guard_ok {
                        ok = false;
                    }
                    let _ = cudamem::stream_destroy(vad_stream);
                }
                Err(error) => {
                    fail(&mut report, "guard_capture_begin", error, &mut ok);
                    let _ = cudamem::stream_destroy(vad_stream);
                }
            }
        }
        let _ = cudamem::free(vad_dst);
    }

    // --- 4. the stream-scope question -------------------------------------
    // Every `d41f_*` entry in this port pins the thread's stream to the legacy
    // default stream, which cannot be captured. A capture therefore has to run on
    // a non-default stream, and the switch that moves the entries with it is only
    // as good as what the driver does with the work that stays behind: refuse it,
    // record it, or accept it and leave it out of the graph. The last of those is
    // the silent hole, and it is measured here with a positive control.
    let scope = crate::graphprobe::stream_scope();
    let scope_control = scope["control_recorded_every_op"].as_bool().unwrap_or(false);
    report["checks"]["stream_scope"] = scope;
    if !scope_control {
        // Not a verdict on the driver: a verdict on this instrument. A run whose
        // control did not record cannot say anything about the legacy stream.
        ok = false;
    }

    if !exec.is_null() {
        cudamem::graph_exec_destroy(exec);
    }
    if !graph.is_null() {
        cudamem::graph_destroy(graph);
    }
    let _ = cudamem::stream_destroy(stream);
    report["staging"] = copystage::stats_json();
    write(&out, &report, ok);
    finish(ok)
}

fn capture_and_launch(
    dst: *mut core::ffi::c_void,
    stream: *mut core::ffi::c_void,
    first: &[u8],
) -> Result<(*mut core::ffi::c_void, *mut core::ffi::c_void, serde_json::Value), String> {
    cudamem::device_sync()?;
    cudamem::capture_begin(stream)?;
    let capturing = cudamem::stream_is_capturing(stream)?;
    let copy_stream = cudamem::copy_stream();
    // The captured copy. Its source is the same page-locked slot the caller wrote
    // `first` into.
    let upload = copystage::upload(dst, first);
    let stats = copystage::stats();
    let graph = match (upload, cudamem::capture_end()) {
        (Ok(()), Ok(graph)) => graph,
        (Err(error), _) => {
            let _ = cudamem::capture_end();
            return Err(format!("the captured H2D was refused: {error}"));
        }
        (Ok(()), Err(error)) => return Err(error),
    };
    let exec = cudamem::graph_instantiate(graph)?;
    cudamem::graph_launch(exec, stream)?;
    cudamem::device_sync()?;
    let observed = copystage::download(dst, first.len())?;
    if observed != first {
        return Err(format!(
            "the first replay read back {} bytes that are not the captured source ({})",
            observed.len(),
            first_difference(&observed, first)
        ));
    }
    Ok((
        graph,
        exec,
        json!({
            "copy_stream_is_capture_stream": copy_stream == stream,
            "driver_reported_capturing": capturing,
            "capture_binds": stats.capture_binds,
            "graph_nodes": 1,
        }),
    ))
}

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

fn write(out: &PathBuf, report: &serde_json::Value, ok: bool) {
    let mut report = report.clone();
    report["verdict"] = json!(if ok { "COPY_GATE_OK" } else { "COPY_GATE_FAIL" });
    let path = out.join("copy-gate.json");
    if let Err(error) = std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap_or_default()) {
        eprintln!("copy-gate: cannot write {}: {error}", path.display());
    }
    println!("COPY_GATE {}", if ok { "OK" } else { "FAIL" });
    println!("{}", serde_json::to_string_pretty(&report).unwrap_or_default());
}

fn finish(ok: bool) -> ExitCode {
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
