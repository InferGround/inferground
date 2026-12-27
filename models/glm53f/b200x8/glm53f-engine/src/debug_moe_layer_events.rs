//! Debug-only measurement (`GLM53F_DEBUG_MOE_LAYER_EVENTS=<layer>`, a routed trunk layer): GPU
//! time of that layer's MLP half in decode-mode steps, verify graphs included, from the MLP
//! input to the contribution: the shared MLP, router, MoE and merge of the release path, or the
//! router and the Mega MoE call (pre-dispatch, shared-expert scale copy, Mega MoE) of the Mega
//! MoE path. Two timing events bracket it; under a verify-graph capture they become event
//! record nodes of the graph, so every replay records them. The step driver reads the pair
//! after each decode-mode step's final wait. The bracket ends the programmatic overlap across
//! its two edges, so its times compare the two paths with each other, not with a run without
//! it. Off by default.
//!
//! Output (stderr, per rank and (graph mode, rows)): `GLM53F_MOE_LAYER_EVENTS rank= layer= path=
//! graph= rows= samples= mean_us= p10_us= p50_us= p90_us= min_us=` at the 20th sample and every
//! 200th; `graph` is 0 eager, 1 captured (and replayed once), 2 replayed.
//!
//! A second, separate switch (`GLM53F_DEBUG_MOE_EXTEND_EVENTS=<absolute directory>`) brackets
//! the same MLP half of every routed trunk layer (3..78) in extend-pass steps (mixed steps,
//! prompt-only steps and wide verify steps), which run eagerly. Each layer has its own pair of
//! events; the step driver reads all of them after the step's final wait and appends one JSON
//! line per extend step to `moe-extend-rank<R>.jsonl` in that directory:
//! `{"rank":R,"epoch":E,"step":S,"rows":N,"path":"release|mega|mixed","us":[75 values]}`, `us[i]`
//! the GPU time of layer 3 + i in microseconds (null if that layer was not bracketed), `step`
//! the extend-step ordinal on this rank. The edges end the programmatic overlap as above. It is
//! refused together with the debug switches that add work or host waits to those layers
//! (`GLM53F_DEBUG_ROUTE_COUNTS`, `GLM53F_DEBUG_MEGA_COMPARE`). Off by default.
use crate::r4_qualified_library::Module;
use crate::{Error, Result};
use glm53f_kernels::host::Stream;
use std::collections::BTreeMap;
use std::ffi::{c_void, OsString};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

type Raw = *mut c_void;
type Create = unsafe extern "C" fn(*mut Raw, u32) -> i32;
type RecordWithFlags = unsafe extern "C" fn(Raw, Raw, u32) -> i32;
type IsCapturing = unsafe extern "C" fn(Raw, *mut i32) -> i32;
type Elapsed = unsafe extern "C" fn(*mut f32, Raw, Raw) -> i32;
type Destroy = unsafe extern "C" fn(Raw) -> i32;
/// `cudaEventDefault`: timing enabled.
const EVENT_DEFAULT: u32 = 0;
/// `cudaEventRecordDefault`: an ordinary record on a stream that is not capturing.
const RECORD_DEFAULT: u32 = 0;
/// `cudaEventRecordExternal`: under stream capture, an event record node of the graph. CUDA
/// refuses it outside capture.
const RECORD_EXTERNAL: u32 = 1;
const FIRST_LINE: usize = 20;
const LINE_EVERY: usize = 200;

fn error(value: impl std::fmt::Display) -> Error {
    Error::new(format!("debug-moe-layer-events: {value}"))
}

/// The bracketed layer, when the switch is on; a value outside the routed trunk layers 3..78
/// is refused.
pub(crate) fn layer() -> Result<Option<u16>> {
    static VALUE: OnceLock<std::result::Result<Option<u16>, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| match std::env::var("GLM53F_DEBUG_MOE_LAYER_EVENTS") {
            Err(std::env::VarError::NotPresent) => Ok(None),
            Ok(text) => match text.parse::<u16>() {
                Ok(layer) if (3..78).contains(&layer) => Ok(Some(layer)),
                _ => Err(format!("GLM53F_DEBUG_MOE_LAYER_EVENTS={text} is not a routed trunk layer (3..78)")),
            },
            Err(_) => Err("GLM53F_DEBUG_MOE_LAYER_EVENTS is not Unicode".into()),
        })
        .clone()
        .map_err(error)
}

/// The two events of one rank and the samples read so far.
pub(crate) struct LayerEvents {
    layer: u16,
    rank: u16,
    path: &'static str,
    start: Raw,
    end: Raw,
    record: RecordWithFlags,
    capturing: IsCapturing,
    elapsed: Elapsed,
    destroy: Destroy,
    /// The current eager or captured step recorded the bracket (a replay carries it from its
    /// capture).
    recorded: bool,
    samples: BTreeMap<(u8, usize), Vec<f32>>,
}

// CUDA event handles may be recorded, read and destroyed from any thread.
unsafe impl Send for LayerEvents {}

impl LayerEvents {
    pub(crate) fn open(layer: u16, rank: u16, mega: bool) -> Result<Self> {
        let symbol = |name: &'static [u8]| Module::process_symbol(name);
        let create = unsafe { std::mem::transmute::<Raw, Create>(symbol(b"cudaEventCreateWithFlags\0")?) };
        let record = unsafe { std::mem::transmute::<Raw, RecordWithFlags>(symbol(b"cudaEventRecordWithFlags\0")?) };
        let capturing = unsafe { std::mem::transmute::<Raw, IsCapturing>(symbol(b"cudaStreamIsCapturing\0")?) };
        let elapsed = unsafe { std::mem::transmute::<Raw, Elapsed>(symbol(b"cudaEventElapsedTime\0")?) };
        let destroy = unsafe { std::mem::transmute::<Raw, Destroy>(symbol(b"cudaEventDestroy\0")?) };
        let make = || -> Result<Raw> {
            let mut event = std::ptr::null_mut();
            match unsafe { create(&mut event, EVENT_DEFAULT) } {
                0 if !event.is_null() => Ok(event),
                status => Err(error(format!("cudaEventCreateWithFlags returned {status}"))),
            }
        };
        let start = make()?;
        let end = make().inspect_err(|_| unsafe {
            destroy(start);
        })?;
        eprintln!("GLM53F_MOE_LAYER_EVENTS rank={rank} layer={layer} path={} armed=1", if mega { "mega" } else { "release" });
        Ok(Self {
            layer,
            rank,
            path: if mega { "mega" } else { "release" },
            start,
            end,
            record,
            capturing,
            elapsed,
            destroy,
            recorded: false,
            samples: BTreeMap::new(),
        })
    }

    pub(crate) fn layer(&self) -> u16 {
        self.layer
    }

    /// Records `event` on `stream` with the flags its capture status allows.
    fn mark(&self, event: Raw, stream: Raw) -> Result<()> {
        mark_event(self.capturing, self.record, event, stream)
    }

    pub(crate) fn begin(&mut self, stream: &Stream) -> Result<()> {
        self.mark(self.start, stream.as_raw())
    }

    pub(crate) fn end(&mut self, stream: &Stream) -> Result<()> {
        self.mark(self.end, stream.as_raw())?;
        self.recorded = true;
        Ok(())
    }

    /// After the final wait of a step: `graph` as in the module comment, `rows` this rank's
    /// rows. Extend steps never bracket; an eager or captured decode step reads only when it
    /// recorded the bracket.
    pub(crate) fn take(&mut self, graph: u8, rows: usize, extend: bool) -> Result<()> {
        let recorded = std::mem::take(&mut self.recorded);
        if extend || (graph != 2 && !recorded) {
            return Ok(());
        }
        let mut ms = 0f32;
        match unsafe { (self.elapsed)(&mut ms, self.start, self.end) } {
            0 => {}
            status => return Err(error(format!("cudaEventElapsedTime returned {status}"))),
        }
        let samples = self.samples.entry((graph, rows)).or_default();
        samples.push(ms * 1e3);
        let count = samples.len();
        if count == FIRST_LINE || count % LINE_EVERY == 0 {
            let line = summary(samples);
            eprintln!(
                "GLM53F_MOE_LAYER_EVENTS rank={} layer={} path={} graph={graph} rows={rows} samples={count} {line}",
                self.rank, self.layer, self.path
            );
        }
        Ok(())
    }
}

/// Records `event` on `stream` with the flags the stream's capture status allows.
fn mark_event(capturing: IsCapturing, record: RecordWithFlags, event: Raw, stream: Raw) -> Result<()> {
    let mut status = -1i32;
    match unsafe { capturing(stream, &mut status) } {
        0 => {}
        code => return Err(error(format!("cudaStreamIsCapturing returned {code}"))),
    }
    match unsafe { record(event, stream, record_flags(status)?) } {
        0 => Ok(()),
        status => Err(error(format!("cudaEventRecordWithFlags returned {status}"))),
    }
}

/// Record flags for a stream in the `cudaStreamCaptureStatus` `status`: the external flag only
/// while a capture is active, the default flag when the stream is not capturing; an invalidated
/// capture is an error.
fn record_flags(status: i32) -> Result<u32> {
    match status {
        0 => Ok(RECORD_DEFAULT),
        1 => Ok(RECORD_EXTERNAL),
        other => Err(error(format!("stream capture status {other} is neither none nor active"))),
    }
}

/// `mean_us= p10_us= p50_us= p90_us= min_us=` of `samples` (microseconds, nearest rank).
fn summary(samples: &[f32]) -> String {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f32::total_cmp);
    let at = |q: f32| sorted[((q * sorted.len() as f32).ceil() as usize).clamp(1, sorted.len()) - 1];
    let mean = sorted.iter().map(|&v| f64::from(v)).sum::<f64>() / sorted.len() as f64;
    format!("mean_us={mean:.2} p10_us={:.2} p50_us={:.2} p90_us={:.2} min_us={:.2}", at(0.1), at(0.5), at(0.9), sorted[0])
}

impl Drop for LayerEvents {
    fn drop(&mut self) {
        unsafe {
            (self.destroy)(self.start);
            (self.destroy)(self.end);
        }
    }
}

/// First routed trunk layer the extend switch brackets.
const EXTEND_FIRST: u16 = 3;
/// One past the last routed trunk layer the extend switch brackets.
const EXTEND_END: u16 = 78;
const EXTEND_LAYERS: usize = (EXTEND_END - EXTEND_FIRST) as usize;
const EXTEND_SWITCH: &str = "GLM53F_DEBUG_MOE_EXTEND_EVENTS";

/// The output directory of the extend switch, when it is on. Refused: a value that is not an
/// absolute path, or the switch together with route counts (an absolute directory) or the
/// Mega MoE comparison (`1`).
pub(crate) fn extend_directory() -> Result<Option<PathBuf>> {
    static VALUE: OnceLock<std::result::Result<Option<PathBuf>, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            extend_switch(
                std::env::var_os(EXTEND_SWITCH),
                std::env::var_os("GLM53F_DEBUG_ROUTE_COUNTS"),
                std::env::var_os("GLM53F_DEBUG_MEGA_COMPARE"),
            )
        })
        .clone()
        .map_err(error)
}

/// The extend switch's directory from the three variables' values (see `extend_directory`).
fn extend_switch(
    value: Option<OsString>,
    route_counts: Option<OsString>,
    mega_compare: Option<OsString>,
) -> std::result::Result<Option<PathBuf>, String> {
    let Some(value) = value else { return Ok(None) };
    let path = PathBuf::from(&value);
    if !path.is_absolute() {
        return Err(format!("{EXTEND_SWITCH}={} is not an absolute directory", path.display()));
    }
    if route_counts.is_some_and(|v| Path::new(&v).is_absolute()) {
        return Err(format!("{EXTEND_SWITCH} excludes GLM53F_DEBUG_ROUTE_COUNTS, which waits on the host inside every extend MoE layer"));
    }
    if mega_compare.is_some_and(|v| v != "0") {
        return Err(format!("{EXTEND_SWITCH} excludes GLM53F_DEBUG_MEGA_COMPARE, which runs a second MoE in every extend layer"));
    }
    Ok(Some(path))
}

/// Whether the extend switch brackets `layer`.
pub(crate) fn extend_layer(layer: u16) -> bool {
    (EXTEND_FIRST..EXTEND_END).contains(&layer)
}

/// The extend switch's events of one rank: a pair per routed trunk layer, the layers bracketed
/// in the current step and the output file.
pub(crate) struct ExtendEvents {
    rank: u16,
    pairs: Vec<(Raw, Raw)>,
    record: RecordWithFlags,
    capturing: IsCapturing,
    elapsed: Elapsed,
    destroy: Destroy,
    /// Bit `i`: layer 3 + i was bracketed in the current step.
    recorded: u128,
    /// Bit `i`: layer 3 + i ran Mega MoE in the current step.
    mega: u128,
    /// The layer whose bracket is open.
    open: Option<u16>,
    steps: u64,
    out: Box<dyn Write + Send>,
}

// CUDA event handles may be recorded, read and destroyed from any thread.
unsafe impl Send for ExtendEvents {}

impl ExtendEvents {
    pub(crate) fn open(rank: u16, directory: &Path) -> Result<Self> {
        let symbol = |name: &'static [u8]| Module::process_symbol(name);
        let create = unsafe { std::mem::transmute::<Raw, Create>(symbol(b"cudaEventCreateWithFlags\0")?) };
        let record = unsafe { std::mem::transmute::<Raw, RecordWithFlags>(symbol(b"cudaEventRecordWithFlags\0")?) };
        let capturing = unsafe { std::mem::transmute::<Raw, IsCapturing>(symbol(b"cudaStreamIsCapturing\0")?) };
        let elapsed = unsafe { std::mem::transmute::<Raw, Elapsed>(symbol(b"cudaEventElapsedTime\0")?) };
        let destroy = unsafe { std::mem::transmute::<Raw, Destroy>(symbol(b"cudaEventDestroy\0")?) };
        let path = directory.join(format!("moe-extend-rank{rank}.jsonl"));
        let out = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| error(format!("open {}: {e}", path.display())))?;
        let mut events = Self {
            rank,
            pairs: Vec::with_capacity(EXTEND_LAYERS),
            record,
            capturing,
            elapsed,
            destroy,
            recorded: 0,
            mega: 0,
            open: None,
            steps: 0,
            out: Box::new(out),
        };
        // A failure part way leaves the pairs made so far in `events`, whose drop destroys them.
        for _ in 0..EXTEND_LAYERS * 2 {
            let mut event = std::ptr::null_mut();
            match unsafe { create(&mut event, EVENT_DEFAULT) } {
                0 if !event.is_null() => {}
                status => return Err(error(format!("cudaEventCreateWithFlags returned {status}"))),
            }
            match events.pairs.last_mut() {
                Some(pair) if pair.1.is_null() => pair.1 = event,
                _ => events.pairs.push((event, std::ptr::null_mut())),
            }
        }
        eprintln!("GLM53F_MOE_EXTEND_EVENTS rank={rank} layers={EXTEND_FIRST}..{EXTEND_END} out={} armed=1", path.display());
        Ok(events)
    }

    fn index(&self, layer: u16) -> Result<usize> {
        if !extend_layer(layer) {
            return Err(error(format!("layer {layer} is outside the bracketed layers {EXTEND_FIRST}..{EXTEND_END}")));
        }
        Ok(usize::from(layer - EXTEND_FIRST))
    }

    /// Opens the bracket of `layer` on `stream`; `mega` says whether the layer runs Mega MoE.
    pub(crate) fn begin(&mut self, stream: &Stream, layer: u16, mega: bool) -> Result<()> {
        self.begin_on(stream.as_raw(), layer, mega)
    }

    fn begin_on(&mut self, stream: Raw, layer: u16, mega: bool) -> Result<()> {
        let i = self.index(layer)?;
        if let Some(open) = self.open {
            return Err(error(format!("layer {layer} begins while layer {open} is open")));
        }
        if self.recorded & (1 << i) != 0 {
            return Err(error(format!("layer {layer} was already bracketed in this step")));
        }
        mark_event(self.capturing, self.record, self.pairs[i].0, stream)?;
        self.open = Some(layer);
        if mega {
            self.mega |= 1 << i;
        }
        Ok(())
    }

    /// Closes the bracket of `layer` on `stream`.
    pub(crate) fn end(&mut self, stream: &Stream, layer: u16) -> Result<()> {
        self.end_on(stream.as_raw(), layer)
    }

    fn end_on(&mut self, stream: Raw, layer: u16) -> Result<()> {
        let i = self.index(layer)?;
        if self.open != Some(layer) {
            return Err(error(format!("layer {layer} ends without its bracket open")));
        }
        mark_event(self.capturing, self.record, self.pairs[i].1, stream)?;
        self.open = None;
        self.recorded |= 1 << i;
        Ok(())
    }

    /// After the final wait of a step: `epoch` the step's epoch, `rows` this rank's rows. An
    /// extend step that bracketed any layer appends its line; any other step must have
    /// bracketed none.
    pub(crate) fn take(&mut self, epoch: u64, rows: usize, extend: bool) -> Result<()> {
        let (recorded, mega) = (std::mem::take(&mut self.recorded), std::mem::take(&mut self.mega));
        if let Some(open) = self.open.take() {
            return Err(error(format!("step {epoch} ended with the bracket of layer {open} open")));
        }
        if !extend {
            return match recorded {
                0 => Ok(()),
                _ => Err(error(format!("decode step {epoch} bracketed extend layers"))),
            };
        }
        if recorded == 0 {
            return Ok(());
        }
        let mut us = Vec::with_capacity(EXTEND_LAYERS);
        let mut sum = 0f64;
        for (i, &(start, end)) in self.pairs.iter().enumerate() {
            if recorded & (1 << i) == 0 {
                us.push("null".to_string());
                continue;
            }
            let mut ms = 0f32;
            match unsafe { (self.elapsed)(&mut ms, start, end) } {
                0 => {}
                status => return Err(error(format!("cudaEventElapsedTime returned {status}"))),
            }
            sum += f64::from(ms) * 1e3;
            us.push(format!("{:.2}", ms * 1e3));
        }
        let path = match mega {
            0 => "release",
            m if m == recorded => "mega",
            _ => "mixed",
        };
        let step = self.steps;
        self.steps += 1;
        let line = format!(
            "{{\"rank\":{},\"epoch\":{epoch},\"step\":{step},\"rows\":{rows},\"path\":\"{path}\",\"us\":[{}]}}\n",
            self.rank,
            us.join(",")
        );
        self.out
            .write_all(line.as_bytes())
            .map_err(|e| error(format!("write the extend line of step {epoch}: {e}")))?;
        let done = step + 1;
        if done == FIRST_LINE as u64 || done.is_multiple_of(LINE_EVERY as u64) {
            eprintln!(
                "GLM53F_MOE_EXTEND_EVENTS rank={} steps={done} rows={rows} path={path} layers={} sum_us={sum:.1}",
                self.rank,
                recorded.count_ones()
            );
        }
        Ok(())
    }
}

impl Drop for ExtendEvents {
    fn drop(&mut self) {
        for &(start, end) in &self.pairs {
            unsafe {
                (self.destroy)(start);
                if !end.is_null() {
                    (self.destroy)(end);
                }
            }
        }
    }
}

/// Debug-only step breakdown (`GLM53F_DEBUG_STEP_BREAKDOWN=1`, rank 0 only): records 12 CUDA
/// events across one representative KDA+MoE layer (layer 4), one DSA+MoE layer (layer 7), and
/// the full 45-layer trunk (`layer 0..44`), compatible with both eager and verify-graph replay.
pub(crate) struct StepBreakdown {
    events: [Raw; 12],
    record: RecordWithFlags,
    capturing: IsCapturing,
    elapsed: Elapsed,
    destroy: Destroy,
    mask: u32,
    buckets: BTreeMap<(u8, bool, usize), (u64, [f64; 9])>,
}

unsafe impl Send for StepBreakdown {}

impl StepBreakdown {
    pub(crate) const TRUNK_START: usize = 0;
    pub(crate) const TRUNK_END: usize = 1;
    pub(crate) const KDA_START: usize = 2;
    pub(crate) const KDA_MHC_PRE: usize = 3;
    pub(crate) const KDA_IN_PROJ: usize = 4;
    pub(crate) const KDA_CORE: usize = 5;
    pub(crate) const KDA_O_PROJ: usize = 6;
    pub(crate) const KDA_MHC_MID: usize = 7;
    pub(crate) const KDA_END: usize = 8;
    pub(crate) const DSA_START: usize = 9;
    pub(crate) const DSA_ATTN_END: usize = 10;
    pub(crate) const DSA_END: usize = 11;

    pub(crate) fn requested() -> bool {
        matches!(std::env::var("GLM53F_DEBUG_STEP_BREAKDOWN").as_deref(), Ok("1"))
    }

    pub(crate) fn open() -> Result<Self> {
        let symbol = |name: &'static [u8]| Module::process_symbol(name);
        let create = unsafe { std::mem::transmute::<Raw, Create>(symbol(b"cudaEventCreateWithFlags\0")?) };
        let record = unsafe { std::mem::transmute::<Raw, RecordWithFlags>(symbol(b"cudaEventRecordWithFlags\0")?) };
        let capturing = unsafe { std::mem::transmute::<Raw, IsCapturing>(symbol(b"cudaStreamIsCapturing\0")?) };
        let elapsed = unsafe { std::mem::transmute::<Raw, Elapsed>(symbol(b"cudaEventElapsedTime\0")?) };
        let destroy = unsafe { std::mem::transmute::<Raw, Destroy>(symbol(b"cudaEventDestroy\0")?) };
        let mut events = [std::ptr::null_mut(); 12];
        for ev in &mut events {
            match unsafe { create(ev, EVENT_DEFAULT) } {
                0 if !ev.is_null() => {}
                status => {
                    for prev in events {
                        if !prev.is_null() {
                            unsafe { destroy(prev) };
                        }
                    }
                    return Err(error(format!("StepBreakdown cudaEventCreateWithFlags returned {status}")));
                }
            }
        }
        eprintln!("GLM53F_STEP_BREAKDOWN rank=0 armed=1");
        Ok(Self {
            events,
            record,
            capturing,
            elapsed,
            destroy,
            mask: 0,
            buckets: BTreeMap::new(),
        })
    }

    pub(crate) fn mark(&mut self, slot: usize, stream: &Stream) -> Result<()> {
        mark_event(self.capturing, self.record, self.events[slot], stream.as_raw())?;
        self.mask |= 1u32 << slot;
        Ok(())
    }

    pub(crate) fn take(&mut self, graph: u8, rows: usize, extend: bool) -> Result<()> {
        let mask = std::mem::take(&mut self.mask);
        if rows == 0 {
            return Ok(());
        }
        let full_mask = (1u32 << 12) - 1;
        if graph != 2 && mask != full_mask {
            return Ok(());
        }
        let pairs = [
            (Self::TRUNK_START, Self::TRUNK_END),
            (Self::KDA_START, Self::KDA_MHC_PRE),
            (Self::KDA_MHC_PRE, Self::KDA_IN_PROJ),
            (Self::KDA_IN_PROJ, Self::KDA_CORE),
            (Self::KDA_CORE, Self::KDA_O_PROJ),
            (Self::KDA_O_PROJ, Self::KDA_MHC_MID),
            (Self::KDA_MHC_MID, Self::KDA_END),
            (Self::DSA_START, Self::DSA_ATTN_END),
            (Self::DSA_ATTN_END, Self::DSA_END),
        ];
        let mut vals = [0.0f64; 9];
        for (i, (a, b)) in pairs.iter().enumerate() {
            let mut ms = 0.0f32;
            match unsafe { (self.elapsed)(&mut ms, self.events[*a], self.events[*b]) } {
                0 => vals[i] = f64::from(ms),
                status => return Err(error(format!("StepBreakdown cudaEventElapsedTime returned {status}"))),
            }
        }
        let entry = self.buckets.entry((graph, extend, rows)).or_insert((0, [0.0; 9]));
        entry.0 += 1;
        for i in 0..9 {
            entry.1[i] += vals[i];
        }
        let n = entry.0;
        if n == 3 || n == 10 || n == 25 || n % 50 == 0 {
            let inv = 1.0 / (n as f64);
            let s = &entry.1;
            eprintln!(
                "GLM53F_STEP_BREAKDOWN graph={graph} extend={} rows={rows} n={n} \
                 trunk_ms={:.2} kda4_mhc_pre_us={:.1} kda4_in_proj_us={:.1} kda4_core_us={:.1} \
                 kda4_o_proj_us={:.1} kda4_mhc_mid_us={:.1} kda4_moe_us={:.1} \
                 dsa7_attn_us={:.1} dsa7_moe_us={:.1}",
                u8::from(extend),
                s[0] * inv,
                s[1] * inv * 1e3,
                s[2] * inv * 1e3,
                s[3] * inv * 1e3,
                s[4] * inv * 1e3,
                s[5] * inv * 1e3,
                s[6] * inv * 1e3,
                s[7] * inv * 1e3,
                s[8] * inv * 1e3,
            );
        }
        Ok(())
    }
}

impl Drop for StepBreakdown {
    fn drop(&mut self) {
        for ev in self.events {
            if !ev.is_null() {
                unsafe { (self.destroy)(ev) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{summary, LayerEvents, Raw};
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};
    use std::sync::Mutex;

    static CAPTURE_STATUS: AtomicI32 = AtomicI32::new(0);
    static RECORD_FLAGS: AtomicU32 = AtomicU32::new(u32::MAX);
    static RECORD_CALLS: AtomicU32 = AtomicU32::new(0);
    static SERIAL: Mutex<()> = Mutex::new(());

    unsafe extern "C" fn fake_is_capturing(_stream: Raw, status: *mut i32) -> i32 {
        unsafe { *status = CAPTURE_STATUS.load(Ordering::SeqCst) };
        0
    }
    unsafe extern "C" fn fake_record(_event: Raw, _stream: Raw, flags: u32) -> i32 {
        RECORD_FLAGS.store(flags, Ordering::SeqCst);
        RECORD_CALLS.fetch_add(1, Ordering::SeqCst);
        0
    }
    unsafe extern "C" fn fake_elapsed(ms: *mut f32, _start: Raw, _end: Raw) -> i32 {
        unsafe { *ms = 0.0 };
        0
    }
    unsafe extern "C" fn fake_destroy(_event: Raw) -> i32 {
        0
    }

    fn fake_events() -> LayerEvents {
        LayerEvents {
            layer: 40,
            rank: 0,
            path: "release",
            start: std::ptr::null_mut(),
            end: std::ptr::null_mut(),
            record: fake_record,
            capturing: fake_is_capturing,
            elapsed: fake_elapsed,
            destroy: fake_destroy,
            recorded: false,
            samples: BTreeMap::new(),
        }
    }

    /// Marks one bracket edge on a stream in the capture status `status`: the flags passed to
    /// the record call, or the error.
    fn flags_for(status: i32) -> Result<u32, String> {
        CAPTURE_STATUS.store(status, Ordering::SeqCst);
        RECORD_FLAGS.store(u32::MAX, Ordering::SeqCst);
        let calls = RECORD_CALLS.load(Ordering::SeqCst);
        let events = fake_events();
        let result = events.mark(std::ptr::null_mut(), std::ptr::null_mut()).map_err(|e| e.to_string());
        let recorded = RECORD_CALLS.load(Ordering::SeqCst) - calls;
        result.map(|()| {
            assert_eq!(recorded, 1);
            RECORD_FLAGS.load(Ordering::SeqCst)
        })
    }

    #[test]
    fn record_outside_capture_passes_flag_zero() {
        let _serial = SERIAL.lock().unwrap();
        assert_eq!(flags_for(0), Ok(0));
    }

    #[test]
    fn record_under_active_capture_passes_external_flag() {
        let _serial = SERIAL.lock().unwrap();
        assert_eq!(flags_for(1), Ok(1));
    }

    #[test]
    fn record_under_invalidated_capture_is_refused_without_a_record() {
        let _serial = SERIAL.lock().unwrap();
        let calls = RECORD_CALLS.load(Ordering::SeqCst);
        assert!(flags_for(2).unwrap_err().contains("stream capture status 2"));
        assert_eq!(RECORD_CALLS.load(Ordering::SeqCst), calls);
    }

    #[test]
    fn summary_takes_nearest_rank_quantiles() {
        let samples: Vec<f32> = (1..=20).rev().map(|v| v as f32).collect();
        assert_eq!(summary(&samples), "mean_us=10.50 p10_us=2.00 p50_us=10.00 p90_us=18.00 min_us=1.00");
        assert_eq!(summary(&[7.0]), "mean_us=7.00 p10_us=7.00 p50_us=7.00 p90_us=7.00 min_us=7.00");
    }

    mod extend {
        use super::super::{extend_layer, extend_switch, ExtendEvents, Raw, EXTEND_LAYERS};
        use std::ffi::OsString;
        use std::io::Write;
        use std::sync::{Arc, Mutex};

        unsafe extern "C" fn not_capturing(_stream: Raw, status: *mut i32) -> i32 {
            unsafe { *status = 0 };
            0
        }
        unsafe extern "C" fn record_ok(_event: Raw, _stream: Raw, _flags: u32) -> i32 {
            0
        }
        /// The span between the two fake handles, read as nanoseconds.
        unsafe extern "C" fn span(ms: *mut f32, start: Raw, end: Raw) -> i32 {
            unsafe { *ms = (end as usize - start as usize) as f32 / 1e6 };
            0
        }
        unsafe extern "C" fn destroy_ok(_event: Raw) -> i32 {
            0
        }

        #[derive(Clone, Default)]
        struct Shared(Arc<Mutex<Vec<u8>>>);
        impl Write for Shared {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        impl Shared {
            fn lines(&self) -> Vec<serde_json::Value> {
                let text = String::from_utf8(self.0.lock().unwrap().clone()).unwrap();
                text.lines().map(|line| serde_json::from_str(line).unwrap()).collect()
            }
        }

        /// Events whose layer 3 + i pair spans (i + 1) microseconds.
        fn events(out: &Shared) -> ExtendEvents {
            let pairs = (0..EXTEND_LAYERS)
                .map(|i| {
                    let start = 0x1000_0000 * (i + 1);
                    (start as Raw, (start + (i + 1) * 1000) as Raw)
                })
                .collect();
            ExtendEvents {
                rank: 5,
                pairs,
                record: record_ok,
                capturing: not_capturing,
                elapsed: span,
                destroy: destroy_ok,
                recorded: 0,
                mega: 0,
                open: None,
                steps: 0,
                out: Box::new(out.clone()),
            }
        }

        fn bracket(events: &mut ExtendEvents, layer: u16, mega: bool) {
            events.begin_on(std::ptr::null_mut(), layer, mega).unwrap();
            events.end_on(std::ptr::null_mut(), layer).unwrap();
        }

        fn os(text: &str) -> Option<OsString> {
            Some(OsString::from(text))
        }

        #[test]
        fn switch_needs_an_absolute_directory_and_excludes_the_intrusive_switches() {
            assert_eq!(extend_switch(None, os("/data/r"), os("1")), Ok(None));
            assert!(extend_switch(os("relative/dir"), None, None).unwrap_err().contains("absolute"));
            assert_eq!(extend_switch(os("/data/ev"), None, None), Ok(Some("/data/ev".into())));
            assert!(extend_switch(os("/data/ev"), os("/data/r"), None).unwrap_err().contains("GLM53F_DEBUG_ROUTE_COUNTS"));
            // Route counts only switch on with an absolute directory.
            assert_eq!(extend_switch(os("/data/ev"), os("r"), None), Ok(Some("/data/ev".into())));
            assert!(extend_switch(os("/data/ev"), None, os("1")).unwrap_err().contains("GLM53F_DEBUG_MEGA_COMPARE"));
            assert_eq!(extend_switch(os("/data/ev"), None, os("0")), Ok(Some("/data/ev".into())));
        }

        #[test]
        fn bracketed_layers_are_the_routed_trunk_layers() {
            assert!(!extend_layer(2));
            assert!(extend_layer(3));
            assert!(extend_layer(77));
            assert!(!extend_layer(78));
            assert_eq!(EXTEND_LAYERS, 75);
        }

        #[test]
        fn a_full_extend_step_writes_every_layer_in_order() {
            let out = Shared::default();
            let mut events = events(&out);
            for layer in 3..78 {
                bracket(&mut events, layer, false);
            }
            events.take(7, 4224, true).unwrap();
            let lines = out.lines();
            assert_eq!(lines.len(), 1);
            let line = &lines[0];
            assert_eq!(line["rank"], 5);
            assert_eq!(line["epoch"], 7);
            assert_eq!(line["step"], 0);
            assert_eq!(line["rows"], 4224);
            assert_eq!(line["path"], "release");
            let us: Vec<f64> = line["us"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
            assert_eq!(us, (1..=75).map(f64::from).collect::<Vec<_>>());
        }

        #[test]
        fn unbracketed_layers_are_null_and_the_path_follows_the_mega_layers() {
            let out = Shared::default();
            let mut events = events(&out);
            bracket(&mut events, 3, true);
            bracket(&mut events, 10, true);
            events.take(8, 128, true).unwrap();
            bracket(&mut events, 3, true);
            bracket(&mut events, 4, false);
            events.take(9, 128, true).unwrap();
            let lines = out.lines();
            assert_eq!(lines.len(), 2);
            assert_eq!(lines[0]["path"], "mega");
            assert_eq!(lines[0]["step"], 0);
            let us = lines[0]["us"].as_array().unwrap();
            assert_eq!(us.len(), 75);
            assert_eq!(us[0], 1.0);
            assert_eq!(us[7], 8.0);
            assert_eq!(us.iter().filter(|v| v.is_null()).count(), 73);
            assert_eq!(lines[1]["path"], "mixed");
            assert_eq!(lines[1]["step"], 1);
        }

        #[test]
        fn steps_without_brackets_write_nothing() {
            let out = Shared::default();
            let mut events = events(&out);
            events.take(1, 128, false).unwrap();
            events.take(2, 4096, true).unwrap();
            assert!(out.lines().is_empty());
        }

        #[test]
        fn misuse_is_refused() {
            let out = Shared::default();
            let null = std::ptr::null_mut();
            let mut events = events(&out);
            assert!(events.begin_on(null, 2, false).unwrap_err().to_string().contains("outside"));
            assert!(events.begin_on(null, 78, false).unwrap_err().to_string().contains("outside"));
            assert!(events.end_on(null, 5).unwrap_err().to_string().contains("without its bracket open"));
            events.begin_on(null, 5, false).unwrap();
            assert!(events.begin_on(null, 6, false).unwrap_err().to_string().contains("while layer 5 is open"));
            assert!(events.end_on(null, 6).unwrap_err().to_string().contains("without its bracket open"));
            events.end_on(null, 5).unwrap();
            assert!(events.begin_on(null, 5, false).unwrap_err().to_string().contains("already bracketed"));
            // A decode step that bracketed a layer is refused, and the state is cleared.
            assert!(events.take(3, 128, false).unwrap_err().to_string().contains("decode step 3"));
            events.take(4, 128, false).unwrap();
            // A step that ends with a bracket open is refused, and the state is cleared.
            events.begin_on(null, 9, false).unwrap();
            assert!(events.take(5, 4096, true).unwrap_err().to_string().contains("layer 9 open"));
            events.take(6, 4096, true).unwrap();
            assert!(out.lines().is_empty());
        }
    }
}
