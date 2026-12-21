//! Debug-only per-layer digests for the capacity determinism hunt (`digest` feature).
//!
//! Never part of the production worker. With the feature on, `Runtime::open` loads
//! `libdigest.so` from the native leaves directory and every forward adds the digest of
//! each listed intermediate buffer of every layer into one device table. The table is
//! cleared when a step begins and read back after the step's final stream drain, so the
//! instrumentation adds kernels on the compute stream but no host synchronization.
//!
//! Table layout: `[LAYERS][POINTS.len()][SLOTS]` u64, slot 0 the whole buffer, slot 1 + b
//! row block b of 16 equal row ranges (see `native/capacity/digest.cu`). A point that a
//! layer does not produce stays zero.
use crate::r4_qualified_library::{Identity, Module};
use crate::{Error, Result};
use mimo26f_kernels::host::{DeviceBuf, Stream};
use std::cell::RefCell;
use std::ffi::{CStr, c_char, c_void};
use std::path::Path;

pub(crate) const LAYERS: usize = 78;
pub(crate) const SLOTS: usize = 17;
/// Recorded points in pipeline order; the index is the point id.
pub(crate) const POINTS: [&str; 25] = [
    "layer_input",
    "qkv_a",
    "q_a",
    "latent",
    "query",
    "kv",
    "index_key",
    "index_query",
    "absorbed",
    "select_raw",
    "select_physical",
    "attention_latent",
    "restored",
    "attention_contribution",
    "mlp_input",
    "shared",
    "router_ids",
    "router_weights",
    "routed",
    "merged",
    // Second launch of the same sparse decode input (reproducibility check).
    "attention_check",
    // Non-finite BF16 counts (not digests) of both decode outputs (`digest-poison`).
    "attention_nonfinite",
    "attention_check_nonfinite",
    // The BF16 MLP path (shared MLP output, merged contribution); appended so the
    // ids of the points above are unchanged.
    "shared_bf16",
    "merged_bf16",
];
pub(crate) const LIBRARY: &str = "libdigest.so";
const TABLE_BYTES: usize = LAYERS * POINTS.len() * SLOTS * 8;

type Digest = unsafe extern "C" fn(*mut c_void, *const c_void, u64, u32, *mut c_void) -> i32;
type Clear = unsafe extern "C" fn(*mut c_void, *mut c_void, u64) -> i32;
type Slots = unsafe extern "C" fn() -> u32;
type LastError = unsafe extern "C" fn() -> *const c_char;
type Poison = unsafe extern "C" fn(*mut c_void, u32) -> i32;

fn error(message: impl std::fmt::Display) -> Error {
    Error::new(format!("capacity-digest: {message}"))
}

struct Recorder {
    digest: Digest,
    #[cfg_attr(not(feature = "digest-poison"), allow(dead_code))]
    nonfinite: Digest,
    #[cfg_attr(not(feature = "digest-poison"), allow(dead_code))]
    poison: Poison,
    clear: Clear,
    last_error: LastError,
    table: DeviceBuf,
    // Declared last so the entry points never outlive the module.
    _module: Module,
}

thread_local! {
    static RECORDER: RefCell<Option<Recorder>> = const { RefCell::new(None) };
}

fn check(recorder: &Recorder, code: i32, operation: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let raw = unsafe { (recorder.last_error)() };
    let text = if raw.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(raw) }.to_string_lossy().into_owned()
    };
    Err(error(format!("{operation} returned {code}: {text}")))
}

/// Load the digest leaf on the actor thread that runs every forward.
pub(crate) fn open(leaves: &Path) -> Result<()> {
    let body = std::fs::read(leaves.join(LIBRARY)).map_err(error)?;
    let module = Module::open(
        leaves,
        Identity {
            file: LIBRARY,
            bytes: body.len(),
            fnv1a64: crate::forward_device::fnv1a64_bytes(&body),
        },
    )?;
    let slots: Slots = unsafe { std::mem::transmute(module.symbol(b"mimo26f_capacity_digest_slots\0")?) };
    if unsafe { slots() } as usize != SLOTS {
        return Err(error("digest leaf slot count differs"));
    }
    let recorder = Recorder {
        digest: unsafe { std::mem::transmute::<*mut c_void, Digest>(module.symbol(b"mimo26f_capacity_digest\0")?) },
        nonfinite: unsafe {
            std::mem::transmute::<*mut c_void, Digest>(module.symbol(b"mimo26f_capacity_nonfinite_bf16\0")?)
        },
        poison: unsafe {
            std::mem::transmute::<*mut c_void, Poison>(module.symbol(b"mimo26f_capacity_poison_shared\0")?)
        },
        clear: unsafe {
            std::mem::transmute::<*mut c_void, Clear>(module.symbol(b"mimo26f_capacity_digest_clear\0")?)
        },
        last_error: unsafe {
            std::mem::transmute::<*mut c_void, LastError>(
                module.symbol(b"mimo26f_capacity_digest_last_error\0")?,
            )
        },
        table: DeviceBuf::alloc(TABLE_BYTES).map_err(error)?,
        _module: module,
    };
    eprintln!("capacity-digest: debug layer digests enabled ({} points)", POINTS.len());
    RECORDER.with(|cell| *cell.borrow_mut() = Some(recorder));
    Ok(())
}

/// Clear the table at the start of a step (stream ordered).
pub(crate) fn begin(stream: &Stream) -> Result<()> {
    RECORDER.with(|cell| {
        let guard = cell.borrow();
        let recorder = guard.as_ref().ok_or_else(|| error("digest leaf not opened"))?;
        let code = unsafe {
            (recorder.clear)(stream.as_raw().cast(), recorder.table.ptr().cast_mut().cast(), TABLE_BYTES as u64)
        };
        check(recorder, code, "clear")
    })
}

/// Add the digest of the first `bytes` of `data` (`rows` equal rows) at `point` of `layer`.
pub(crate) fn record(
    stream: &Stream,
    layer: u16,
    point: &str,
    data: &DeviceBuf,
    bytes: usize,
    rows: usize,
) -> Result<()> {
    record_with(stream, layer, point, data, bytes, rows, false)
}

/// Add the non-finite BF16 counts of the first `bytes` of `data` at `point` of `layer`.
#[cfg(feature = "digest-poison")]
pub(crate) fn count_nonfinite(
    stream: &Stream,
    layer: u16,
    point: &str,
    data: &DeviceBuf,
    bytes: usize,
    rows: usize,
) -> Result<()> {
    record_with(stream, layer, point, data, bytes, rows, true)
}

/// Fill every SM's shared memory with 0x7f (stream ordered; stale-state experiment).
#[cfg(feature = "digest-poison")]
pub(crate) fn poison(stream: &Stream) -> Result<()> {
    RECORDER.with(|cell| {
        let guard = cell.borrow();
        let recorder = guard.as_ref().ok_or_else(|| error("digest leaf not opened"))?;
        let code = unsafe { (recorder.poison)(stream.as_raw().cast(), 0x7f) };
        check(recorder, code, "poison")
    })
}

fn record_with(
    stream: &Stream,
    layer: u16,
    point: &str,
    data: &DeviceBuf,
    bytes: usize,
    rows: usize,
    nonfinite: bool,
) -> Result<()> {
    // The table covers the 78 trunk layers; the MTP layer 78 is not digested.
    if rows == 0 || bytes == 0 || usize::from(layer) == LAYERS {
        return Ok(());
    }
    let index = POINTS
        .iter()
        .position(|p| *p == point)
        .ok_or_else(|| error(format!("unknown point {point}")))?;
    if usize::from(layer) >= LAYERS || bytes > data.bytes() || u32::try_from(rows).is_err() {
        return Err(error(format!("point {point} layer {layer} extent refused")));
    }
    RECORDER.with(|cell| {
        let guard = cell.borrow();
        let recorder = guard.as_ref().ok_or_else(|| error("digest leaf not opened"))?;
        let offset = (usize::from(layer) * POINTS.len() + index) * SLOTS * 8;
        let entry = if nonfinite { recorder.nonfinite } else { recorder.digest };
        let code = unsafe {
            (entry)(
                stream.as_raw().cast(),
                data.ptr().cast(),
                bytes as u64,
                rows as u32,
                recorder.table.ptr_at(offset).cast_mut().cast(),
            )
        };
        check(recorder, code, point)
    })
}

/// Read the table back; call only after the step's stream has drained.
pub(crate) fn finish() -> Result<Vec<u64>> {
    RECORDER.with(|cell| {
        let guard = cell.borrow();
        let recorder = guard.as_ref().ok_or_else(|| error("digest leaf not opened"))?;
        let mut bytes = vec![0u8; TABLE_BYTES];
        recorder.table.read(0, &mut bytes).map_err(error)?;
        Ok(bytes
            .chunks_exact(8)
            .map(|x| u64::from_le_bytes(x.try_into().expect("u64 slot")))
            .collect())
    })
}
