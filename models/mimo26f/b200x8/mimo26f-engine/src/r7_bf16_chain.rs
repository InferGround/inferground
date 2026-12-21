//! SGLang-style BF16 storage with the frozen MIMO26F separated-RN RoPE math.
use crate::r4_qualified_library::{Identity, Module};
use crate::{Error, Result};
use mimo26f_kernels::host::{current_device_index, DeviceBuf, Stream};
use serde_json::Value;
use std::ffi::c_void;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

type Raw = *mut c_void;
type Key = unsafe extern "C" fn(Raw, Raw, Raw, Raw, Raw, u32, Raw) -> i32;
type Query = unsafe extern "C" fn(Raw, Raw, Raw, Raw, Raw, u32) -> i32;

pub(crate) fn parse(name: &str, value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        _ => Err(Error::new(format!("{name} must be 0 or 1"))),
    }
}

pub(crate) fn requested(name: &str) -> Result<bool> {
    match std::env::var(name) {
        Ok(value) => parse(name, Some(&value)),
        Err(std::env::VarError::NotPresent) => parse(name, None),
        Err(_) => Err(Error::new(format!("{name} must be 0 or 1"))),
    }
}

pub(crate) const ROPE: &str = "IG_MIMO26F_R7_BF16_ROPE_CHAIN";
pub(crate) const VALUE: &str = "IG_MIMO26F_R7_BF16_MLA_VALUE_CHAIN";
pub(crate) const FUSED: &str = "IG_MIMO26F_R7_FUSED_ROPE_FRAME";
pub(crate) const MOE_STATUS: &str = "IG_MIMO26F_R7_MOE_STATUS_IN_ROUTE";

#[repr(C)]
pub(crate) struct FusedFrame {
    pub pointers: [Raw; 13],
    pub stride: u32,
    pub block_tokens: u32,
    pub blocks: u32,
    pub capacity: u32,
}
type Fused = unsafe extern "C" fn(Raw, *const FusedFrame) -> i32;

fn error(message: impl std::fmt::Display) -> Error {
    Error::new(format!("r7-bf16-chain: {message}"))
}
fn stage(status: i32) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(error(format!("RoPE API returned {status}")))
    }
}
fn raw(buffer: &DeviceBuf) -> Raw {
    buffer.ptr().cast_mut().cast()
}

fn admit_frame(
    actor: bool,
    rank: bool,
    stream: bool,
    positions: u32,
    live: usize,
    cos: usize,
    sin: usize,
) -> Result<()> {
    if !actor
        || !rank
        || !stream
        || !(1..=128).contains(&positions)
        || live != 16
        || cos < positions as usize * 64 * 4
        || sin < positions as usize * 64 * 4
    {
        return Err(error("invalid owner, stream, or live RoPE frame"));
    }
    Ok(())
}

pub(crate) struct Frame<'a> {
    pub cos: &'a DeviceBuf,
    pub sin: &'a DeviceBuf,
    pub live: &'a DeviceBuf,
    pub positions: u32,
}

pub(crate) struct Runtime {
    module: Module,
    key: Key,
    query: Query,
    fused: Option<Fused>,
    rank: i32,
    actor: ThreadId,
    stream: Raw,
    _owner: Arc<Mutex<Stream>>,
}

impl Runtime {
    pub(crate) fn open(
        directory: &Path,
        cfg: &Value,
        stream: &Stream,
        owner: Arc<Mutex<Stream>>,
    ) -> Result<Self> {
        let file = "libr7_bf16_rope.so";
        let row = &cfg["modules"][file];
        let module = Module::open(
            directory,
            Identity {
                file,
                bytes: usize::try_from(
                    row["bytes"]
                        .as_u64()
                        .ok_or_else(|| error("missing RoPE bytes"))?,
                )
                .map_err(error)?,
                fnv1a64: row["fnv1a64"]
                    .as_u64()
                    .ok_or_else(|| error("missing RoPE FNV identity"))?,
            },
        )?;
        let key =
            unsafe { std::mem::transmute::<Raw, Key>(module.symbol(b"mimo26f_r7_bf16_key_rope\0")?) };
        let query = unsafe {
            std::mem::transmute::<Raw, Query>(module.symbol(b"mimo26f_r7_bf16_query_rope\0")?)
        };
        let prepare = unsafe {
            std::mem::transmute::<Raw, unsafe extern "C" fn() -> i32>(
                module.symbol(b"mimo26f_r7_bf16_rope_prepare\0")?,
            )
        };
        stage(unsafe { prepare() })?;
        let fused = if requested(FUSED)? {
            let launch = unsafe { std::mem::transmute::<Raw, Fused>(
                module.symbol(b"mimo26f_r7_fused_rope_frame\0")?) };
            let prepare = unsafe { std::mem::transmute::<Raw, unsafe extern "C" fn() -> i32>(
                module.symbol(b"mimo26f_r7_fused_rope_frame_prepare\0")?) };
            stage(unsafe { prepare() })?;
            eprintln!("IG_MIMO26F_R7_FUSED_ROPE_FRAME rank={} prepared=1", current_device_index());
            Some(launch)
        } else { None };
        eprintln!(
            "IG_MIMO26F_R7_BF16_ROPE rank={} prepared=1",
            current_device_index()
        );
        Ok(Self {
            module,
            key,
            query,
            fused,
            rank: current_device_index(),
            actor: thread::current().id(),
            stream: stream.as_raw(),
            _owner: owner,
        })
    }

    pub(crate) fn is_fused(&self) -> bool { self.fused.is_some() }

    pub(crate) fn fused(&self, stream: &Stream, frame: Frame<'_>, args: &FusedFrame) -> Result<()> {
        self.check(stream, &frame)?;
        let launch = self.fused.ok_or_else(|| error("fused frame was not cold prepared"))?;
        if args.pointers.iter().any(|p| p.is_null()) || args.capacity != frame.positions
            || args.pointers[3] != raw(frame.cos) || args.pointers[4] != raw(frame.sin)
            || args.pointers[5] != raw(frame.live) {
            return Err(error("fused frame has an invalid table or owner binding"));
        }
        stage(unsafe { launch(stream.as_raw(), args) })
    }

    fn check(&self, stream: &Stream, frame: &Frame<'_>) -> Result<()> {
        self.module.check_owner()?;
        admit_frame(
            self.actor == thread::current().id(),
            self.rank == current_device_index(),
            self.stream == stream.as_raw(),
            frame.positions,
            frame.live.bytes(),
            frame.cos.bytes(),
            frame.sin.bytes(),
        )?;
        Ok(())
    }

    pub(crate) fn key(
        &self,
        stream: &Stream,
        frame: Frame<'_>,
        packed: &DeviceBuf,
        output: &mut DeviceBuf,
    ) -> Result<()> {
        self.check(stream, &frame)?;
        if packed.bytes() != 2624 * 2 || output.bytes() != 64 * 2 {
            return Err(error("invalid packed key or rotated key extent"));
        }
        stage(unsafe {
            (self.key)(
                stream.as_raw(),
                raw(packed),
                raw(frame.cos),
                raw(frame.sin),
                raw(frame.live),
                frame.positions,
                raw(output),
            )
        })
    }

    pub(crate) fn query(
        &self,
        stream: &Stream,
        frame: Frame<'_>,
        query: &mut DeviceBuf,
    ) -> Result<()> {
        self.check(stream, &frame)?;
        if query.bytes() != 64 * 256 * 2 {
            return Err(error("invalid BF16 query extent"));
        }
        stage(unsafe {
            (self.query)(
                stream.as_raw(),
                raw(query),
                raw(frame.cos),
                raw(frame.sin),
                raw(frame.live),
                frame.positions,
            )
        })
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        let stream = Stream::from_raw(self.stream);
        if self.actor != thread::current().id()
            || self.rank != current_device_index()
            || crate::forward_device::sync_kernel_writes(&stream, "BF16 RoPE module retirement")
                .is_err()
        {
            eprintln!("r7-bf16-chain: completion is unknown; aborting with module and stream live");
            std::process::abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fused_frame_abi_matches_c() {
        assert_eq!(std::mem::size_of::<FusedFrame>(), 120);
        assert_eq!(std::mem::offset_of!(FusedFrame, stride), 104);
        assert_eq!(std::mem::offset_of!(FusedFrame, capacity), 116);
    }
    #[test]
    fn actual_frame_gate_rejects_foreign_stream_and_truncated_live_tables() {
        assert!(admit_frame(true, true, true, 128, 16, 32768, 32768).is_ok());
        for (actor, rank, stream) in [
            (false, true, true),
            (true, false, true),
            (true, true, false),
        ] {
            assert!(admit_frame(actor, rank, stream, 128, 16, 32768, 32768).is_err());
        }
        for positions in [0, 129, u32::MAX] {
            assert!(admit_frame(true, true, true, positions, 16, 32768, 32768).is_err());
        }
        for (live, cos, sin) in [
            (15, 32768, 32768),
            (17, 32768, 32768),
            (16, 32767, 32768),
            (16, 32768, 32767),
        ] {
            assert!(admit_frame(true, true, true, 128, live, cos, sin).is_err());
        }
    }
    #[test]
    fn strict_switches_keep_default_and_reject_ambiguous_values() {
        for name in [ROPE, VALUE] {
            assert!(!parse(name, None).unwrap());
            assert!(!parse(name, Some("0")).unwrap());
            assert!(parse(name, Some("1")).unwrap());
            for value in ["", "true", "01", " 1", "1 ", "-1", "2"] {
                assert!(parse(name, Some(value)).is_err());
            }
        }
    }
}
