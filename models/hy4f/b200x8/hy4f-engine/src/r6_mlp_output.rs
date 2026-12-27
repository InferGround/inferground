//! BF16 routed/shared contribution handoff on the retained native rank stream.
use super::sync_kernel_writes;
use crate::r4_qualified_library::{Identity, Module};
use crate::{Error, Result};
use hy4f_kernels::host::{DeviceBuf, Stream, current_device_index};
use serde_json::Value;
use std::ffi::c_void;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

const HIDDEN: usize = 6144;
type Raw = *mut c_void;
type Preload = unsafe extern "C" fn(i32) -> i32;
type Merge = unsafe extern "C" fn(Raw, Raw, Raw, Raw, usize, f32) -> i32;

pub(super) fn requested() -> Result<bool> {
    match std::env::var("HY4F_R6_BF16_MLP_OUTPUT").as_deref() {
        Ok("1") => Ok(true),
        Ok("0") | Err(std::env::VarError::NotPresent) => Ok(false),
        _ => Err(error("HY4F_R6_BF16_MLP_OUTPUT must be 0 or 1")),
    }
}

fn error(message: impl std::fmt::Display) -> Error {
    Error::new(format!("r6-mlp-output: {message}"))
}

fn checked(code: i32, operation: &str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(error(format!("{operation} returned {code}")))
    }
}

pub(super) struct Runtime {
    _module: Module,
    _owner: Arc<Mutex<Stream>>,
    stream: usize,
    rank: i32,
    actor: ThreadId,
    launch: Merge,
}

impl Runtime {
    pub(super) fn open(owner: Arc<Mutex<Stream>>) -> Result<Self> {
        let directory = std::env::var_os("HY4F_R6_BF16_MLP_OUTPUT_DIR")
            .ok_or_else(|| error("a qualified BF16 output module is required"))?;
        let directory = Path::new(&directory);
        let rank = current_device_index();
        let stream = owner.lock().map_err(error)?.as_raw() as usize;
        if !(0..8).contains(&rank) || stream == 0 {
            return Err(error("an explicit native rank stream is required"));
        }
        let manifest: Value =
            serde_json::from_slice(&std::fs::read(directory.join("manifest.json")).map_err(error)?)
                .map_err(error)?;
        if manifest["kind"] != "HY4F_R6_BF16_MLP_OUTPUT"
            || manifest["hidden"] != HIDDEN
            || manifest["scale"].as_f64().map(|s| s as f32) != Some(crate::hy4f_contract::ROUTED_SCALING)
        {
            return Err(error("unqualified BF16 output manifest"));
        }
        let row = &manifest["modules"]["libr6_mlp_output.so"];
        let integer = |key| {
            row[key]
                .as_u64()
                .ok_or_else(|| error(format!("missing {key}")))
        };
        let module = Module::open(
            directory,
            Identity {
                file: "libr6_mlp_output.so",
                bytes: usize::try_from(integer("bytes")?).map_err(error)?,
                fnv1a64: integer("fnv1a64")?,
            },
        )?;
        let (preload, launch) = unsafe {
            (
                std::mem::transmute::<Raw, Preload>(module.symbol(b"r6_mlp_output_preload\0")?),
                std::mem::transmute::<Raw, Merge>(module.symbol(b"r6_mlp_output_merge\0")?),
            )
        };
        checked(unsafe { preload(rank) }, "preload")?;
        Ok(Self {
            _module: module,
            _owner: owner,
            stream,
            rank,
            actor: thread::current().id(),
            launch,
        })
    }

    fn owns(&self, stream: &Stream) -> bool {
        self.actor == thread::current().id()
            && self.rank == current_device_index()
            && self.stream == stream.as_raw() as usize
    }

    pub(super) fn merge(
        &self,
        stream: &Stream,
        routed: &DeviceBuf,
        shared: &DeviceBuf,
        output: &DeviceBuf,
    ) -> Result<()> {
        if !self.owns(stream)
            || routed.bytes() != HIDDEN * 2
            || shared.bytes() != HIDDEN * 2
            || output.bytes() != HIDDEN * 2
        {
            return Err(error("foreign owner or invalid BF16 contribution extent"));
        }
        checked(
            unsafe {
                (self.launch)(
                    stream.as_raw(),
                    routed.ptr().cast_mut().cast(),
                    shared.ptr().cast_mut().cast(),
                    output.ptr().cast_mut().cast(),
                    HIDDEN,
                    crate::hy4f_contract::ROUTED_SCALING,
                )
            },
            "merge BF16 contribution",
        )
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        let stream = Stream::from_raw(self.stream as Raw);
        if !self.owns(&stream) || sync_kernel_writes(&stream, "BF16 MLP contribution").is_err() {
            eprintln!("r6-mlp-output: completion is unknown; aborting with owners live");
            std::process::abort();
        }
    }
}
