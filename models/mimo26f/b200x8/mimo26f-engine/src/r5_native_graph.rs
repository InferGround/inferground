//! Capture on the rank stream while retaining the ATen graph allocation pool.
use crate::r4_qualified_library::{Identity, Module};
use crate::{Error, Result};
use mimo26f_kernels::host::Stream;
use std::ffi::{c_char, c_void, CStr};
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::path::Path;
use std::ptr::{self, NonNull};
use std::rc::Rc;

type Raw = *mut c_void;
type Callback = unsafe extern "C" fn(Raw) -> i32;
type Capture = unsafe extern "C" fn(i32, Raw, Callback, Raw, *mut Raw, *mut usize) -> i32;
type GraphOp = unsafe extern "C" fn(Raw) -> i32;
type LastError = unsafe extern "C" fn() -> *const c_char;
type AuditBoundary = unsafe extern "C" fn() -> i32;
type AuditPhase = unsafe extern "C" fn(Raw, u32, u32);

struct Audit {
    begin: AuditBoundary,
    phase: AuditPhase,
    end: AuditBoundary,
}

impl Audit {
    fn requested() -> Result<Option<Self>> {
        match std::env::var("IG_MIMO26F_R5_CAPTURE_API_AUDIT").as_deref() {
            Ok("0") | Err(std::env::VarError::NotPresent) => return Ok(None),
            Ok("1") => {}
            _ => return Err(error("IG_MIMO26F_R5_CAPTURE_API_AUDIT must be 0 or 1")),
        }
        let symbol = Module::process_symbol;
        Ok(Some(Self {
            begin: unsafe {
                std::mem::transmute::<Raw, AuditBoundary>(symbol(b"r5_capture_audit_begin\0")?)
            },
            phase: unsafe {
                std::mem::transmute::<Raw, AuditPhase>(symbol(b"r5_capture_audit_phase\0")?)
            },
            end: unsafe {
                std::mem::transmute::<Raw, AuditBoundary>(symbol(b"r5_capture_audit_end\0")?)
            },
        }))
    }
}

fn error(message: impl std::fmt::Display) -> Error {
    Error::new(format!("r5-native-graph: {message}"))
}

pub(super) struct Api {
    _module: Module,
    capture: Capture,
    launch: GraphOp,
    destroy: GraphOp,
    last_error: LastError,
    audit: Option<Audit>,
}

impl Api {
    pub(super) fn open(directory: &Path) -> Result<Rc<Self>> {
        let data = std::fs::read(directory.join("manifest.json")).map_err(error)?;
        let row: serde_json::Value = serde_json::from_slice(&data).map_err(error)?;
        let field = |key| {
            row[key]
                .as_u64()
                .ok_or_else(|| error(format!("missing {key}")))
        };
        let module = Module::open(
            directory,
            Identity {
                file: "libgraph.so",
                bytes: usize::try_from(field("bytes")?).map_err(error)?,
                fnv1a64: field("fnv1a64")?,
            },
        )?;
        let capture = unsafe {
            std::mem::transmute::<Raw, Capture>(module.symbol(b"r5_cuda_graph_capture\0")?)
        };
        let launch = unsafe {
            std::mem::transmute::<Raw, GraphOp>(module.symbol(b"r5_cuda_graph_launch\0")?)
        };
        let destroy = unsafe {
            std::mem::transmute::<Raw, GraphOp>(module.symbol(b"r5_cuda_graph_destroy\0")?)
        };
        let last_error = unsafe {
            std::mem::transmute::<Raw, LastError>(module.symbol(b"r5_cuda_graph_last_error\0")?)
        };
        Ok(Rc::new(Self {
            _module: module,
            capture,
            launch,
            destroy,
            last_error,
            audit: Audit::requested()?,
        }))
    }

    fn diagnostic(&self) -> Error {
        let text = unsafe { (self.last_error)() };
        if text.is_null() {
            error("native operation failed without a diagnostic")
        } else {
            error(unsafe { CStr::from_ptr(text) }.to_string_lossy())
        }
    }

    pub(super) fn audit_phase(&self, stream: &Stream, phase: u32, layer: u32) {
        if let Some(audit) = self.audit.as_ref() {
            unsafe {
                (audit.phase)(stream.as_raw(), phase, layer);
            }
        }
    }

    pub(super) fn capture(
        self: &Rc<Self>,
        rank: i32,
        stream: &Stream,
        mut body: impl FnMut() -> Result<()>,
    ) -> Result<Graph> {
        let mut callback = CaptureBody {
            stream,
            body: &mut body,
            result: None,
        };
        let mut handle = ptr::null_mut();
        let mut nodes = 0;
        // The C++ owner calls this synchronously on the rank actor and closes capture
        // before returning even when the Rust body returns an error or panics.
        if let Some(audit) = self.audit.as_ref() {
            let code = unsafe { (audit.begin)() };
            if code != 0 {
                return Err(error(format!("CUDA API audit start returned {code}")));
            }
        }
        let rc = unsafe {
            (self.capture)(
                rank,
                stream.as_raw(),
                enqueue,
                (&mut callback as *mut CaptureBody<'_>).cast(),
                &mut handle,
                &mut nodes,
            )
        };
        let audit_result = self
            .audit
            .as_ref()
            .map_or(0, |audit| unsafe { (audit.end)() });
        if audit_result != 0 {
            eprintln!("r5-native-graph: CUDA API audit retirement returned {audit_result}");
        }
        if rc != 0 && !handle.is_null() {
            eprintln!("r5-native-graph: failed capture published an unexpected owner");
            std::process::abort();
        }
        if let Some(Err(panic)) = callback.result {
            resume_unwind(panic);
        }
        if rc != 0 {
            return match callback.result {
                Some(Ok(Err(failure))) => Err(error(format!("{failure}; {}", self.diagnostic()))),
                _ => Err(self.diagnostic()),
            };
        }
        let Some(handle) = NonNull::new(handle) else {
            return Err(error("capture completed without a graph"));
        };
        let graph = Graph {
            api: Rc::clone(self),
            handle,
            nodes,
        };
        if audit_result != 0 {
            return Err(error("CUDA API audit retirement failed"));
        }
        if !matches!(callback.result, Some(Ok(Ok(())))) || nodes == 0 {
            return Err(error("capture published an incomplete graph"));
        }
        Ok(graph)
    }
}

struct CaptureBody<'a> {
    stream: &'a Stream,
    body: &'a mut dyn FnMut() -> Result<()>,
    result: Option<std::thread::Result<Result<()>>>,
}

unsafe extern "C" fn enqueue(context: Raw) -> i32 {
    let callback = unsafe { &mut *context.cast::<CaptureBody<'_>>() };
    if callback.result.is_some() {
        std::process::abort();
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        callback
            .stream
            .with_external_capture_guard(&mut callback.body)
            .map_err(error)?
    }));
    let status = i32::from(!matches!(result, Ok(Ok(()))));
    callback.result = Some(result);
    status
}

pub(super) struct Graph {
    api: Rc<Api>,
    handle: NonNull<c_void>,
    pub(super) nodes: usize,
}

impl Graph {
    pub(super) fn replay(&self) -> Result<()> {
        if unsafe { (self.api.launch)(self.handle.as_ptr()) } != 0 {
            return Err(self.api.diagnostic());
        }
        Ok(())
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        if unsafe { (self.api.destroy)(self.handle.as_ptr()) } != 0 {
            eprintln!("{}", self.api.diagnostic());
            std::process::abort();
        }
    }
}
