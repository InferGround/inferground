//! Verify-step graphs: the ATen CUDA graphs of the capacity transport library
//! (`native/r5_deepep/verify_graph.cc`). Every torch allocation made during a capture
//! (DeepEP's per-layer tensors) lands in the first graph's private pool, which later
//! graphs of the same owner share. The capture runs the owners' own submission code as
//! a registered capture (`Stream::with_registered_capture`), so the owners that refuse
//! every other capture accept it, and the H2D layout it queued is returned for the
//! replays to restage.

use crate::{Error, Result};
use mimo26f_kernels::host::{H2dRecord, Stream};
use std::ffi::{c_char, c_void, CStr};
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::ptr::{self, NonNull};

type Raw = *mut c_void;
type Begin = unsafe extern "C" fn(i32, Raw, Raw, *mut Raw) -> i32;
type End = unsafe extern "C" fn(Raw, i32, *mut usize) -> i32;
type Op = unsafe extern "C" fn(Raw) -> i32;
type LastError = unsafe extern "C" fn() -> *const c_char;

fn error(message: impl std::fmt::Display) -> Error {
    Error::new(format!("verify-graph: {message}"))
}

/// The library's entry points; valid for the process (the transport library is never
/// unloaded).
#[derive(Clone, Copy)]
pub struct Api {
    begin: Begin,
    end: End,
    launch: Op,
    destroy: Op,
    last_error: LastError,
}

impl Api {
    /// # Safety
    /// The pointers must be the `mimo26f_verify_graph_{begin,end,launch,destroy,last_error}`
    /// symbols of one library that stays loaded for the rest of the process.
    pub unsafe fn from_symbols(begin: Raw, end: Raw, launch: Raw, destroy: Raw, last_error: Raw) -> Self {
        unsafe {
            Self {
                begin: std::mem::transmute::<Raw, Begin>(begin),
                end: std::mem::transmute::<Raw, End>(end),
                launch: std::mem::transmute::<Raw, Op>(launch),
                destroy: std::mem::transmute::<Raw, Op>(destroy),
                last_error: std::mem::transmute::<Raw, LastError>(last_error),
            }
        }
    }

    fn diagnostic(&self, operation: &str) -> Error {
        let text = unsafe { (self.last_error)() };
        let detail = if text.is_null() {
            "unknown error".into()
        } else {
            unsafe { CStr::from_ptr(text) }.to_string_lossy().into_owned()
        };
        error(format!("{operation}: {detail}"))
    }

    /// Capture what `body` submits on `stream` into a new graph, as a registered capture;
    /// `pool` is an earlier ready graph of the same owner whose private pool it shares.
    /// Nothing executes during the capture. Returns the instantiated graph, the body's
    /// value and the H2D layout the body queued. A failed body, a refused capture or a
    /// panic closes the capture and discards the graph before returning (or unwinding).
    pub fn capture<T>(
        &self,
        rank: i32,
        stream: &Stream,
        pool: Option<&Graph>,
        body: impl FnOnce() -> Result<T>,
    ) -> Result<(Graph, T, Vec<H2dRecord>)> {
        let mut raw = ptr::null_mut();
        let shared = pool.map_or(ptr::null_mut(), |graph| graph.handle.as_ptr());
        if unsafe { (self.begin)(rank, stream.as_raw(), shared, &mut raw) } != 0 {
            return Err(self.diagnostic("begin"));
        }
        let handle = NonNull::new(raw).ok_or_else(|| error("begin returned no graph"))?;
        let mut graph = Graph { api: *self, handle, nodes: 0 };
        let outcome = catch_unwind(AssertUnwindSafe(|| stream.with_registered_capture(body)));
        let keep = matches!(&outcome, Ok(Ok((Ok(_), _))));
        let mut nodes = 0;
        // `end` closes the capture whatever it returns (it aborts if it cannot).
        let ended = unsafe { (self.end)(handle.as_ptr(), i32::from(keep), &mut nodes) };
        let ended = if ended == 0 { Ok(()) } else { Err(self.diagnostic("end")) };
        match outcome {
            Err(payload) => {
                drop(graph);
                resume_unwind(payload)
            }
            Ok(Err(refused)) => {
                eprintln!("IG_MIMO26F_R10B_VERIFY_GRAPH rank={rank} capture_refused={refused}");
                Err(error(refused))
            }
            Ok(Ok((Err(failed), layout))) => {
                eprintln!(
                    "IG_MIMO26F_R10B_VERIFY_GRAPH rank={rank} capture_failed h2d_so_far={} error={failed}",
                    layout.len()
                );
                Err(failed)
            }
            Ok(Ok((Ok(value), layout))) => {
                ended?;
                graph.nodes = nodes;
                Ok((graph, value, layout))
            }
        }
    }
}

/// One instantiated verify-step graph. It owns the executable and its share of the
/// private pool, not the buffers its nodes read: those owners must outlive it.
pub struct Graph {
    api: Api,
    handle: NonNull<c_void>,
    nodes: usize,
}

impl Graph {
    pub fn nodes(&self) -> usize {
        self.nodes
    }

    /// Replay the graph on its capture stream.
    pub fn launch(&self) -> Result<()> {
        if unsafe { (self.api.launch)(self.handle.as_ptr()) } != 0 {
            return Err(self.api.diagnostic("replay"));
        }
        Ok(())
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        // The library synchronizes the capture stream before it releases the graph.
        if unsafe { (self.api.destroy)(self.handle.as_ptr()) } != 0 {
            eprintln!("{}", self.api.diagnostic("destroy"));
            std::process::abort();
        }
    }
}
