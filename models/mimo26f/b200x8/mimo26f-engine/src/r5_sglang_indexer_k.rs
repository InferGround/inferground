//! Rank-private SGLang FP8 indexer-K cache for the sealed short native service.
use super::{host_error, kernel, sync_kernel_writes};
use crate::r4_qualified_library::{Identity, Module};
use crate::{Error, Result};
use mimo26f_kernels::mimo26f::{elementwise, rope::RopeTable};
use mimo26f_kernels::host::{DeviceBuf, Stream, current_device_index, d2d_async};
use serde_json::Value;
use std::ffi::c_void;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

const HIDDEN: usize = 6144;
const KEY: usize = 128;
const GATES: usize = 32;
const CAPACITY: usize = 128;
const MAX_ROWS: usize = 64;
const CACHE_BYTES: usize = CAPACITY * (KEY + 4);
const WORKSPACE: usize = 32 * 1024 * 1024;

pub(super) fn skip_unused_decode_requested() -> Result<bool> {
    match std::env::var("IG_MIMO26F_R6_SKIP_UNUSED_INDEXER_K").as_deref() {
        Ok("1") => Ok(true),
        Ok("0") | Err(std::env::VarError::NotPresent) => Ok(false),
        _ => Err(error("IG_MIMO26F_R6_SKIP_UNUSED_INDEXER_K must be 0 or 1")),
    }
}

type Raw = *mut c_void;
type Open = unsafe extern "C" fn(i32, Raw, Raw, usize, *mut Raw) -> i32;
type Close = unsafe extern "C" fn(Raw) -> i32;
type Preload = unsafe extern "C" fn(i32) -> i32;
type Project = unsafe extern "C" fn(Raw, Raw, Raw, Raw, i32) -> i32;
type Store = unsafe extern "C" fn(Raw, Raw, Raw, Raw, Raw, Raw, Raw, i32) -> i32;

pub(super) struct Layer {
    weight: DeviceBuf,
    gamma: DeviceBuf,
    beta: DeviceBuf,
    cache: DeviceBuf,
}

pub(super) struct Runtime {
    _modules: [Module; 2],
    _owner: Arc<Mutex<Stream>>,
    _workspace: DeviceBuf,
    pointer: usize,
    rank: i32,
    thread: ThreadId,
    handle: Raw,
    project: Project,
    store: Store,
    close: Close,
    input: DeviceBuf,
    projected: DeviceBuf,
    prefix_positions: DeviceBuf,
    decode_position: DeviceBuf,
    rope: DeviceBuf,
    layers: Vec<Layer>,
    skip_unused_decode: bool,
}

fn error(message: impl std::fmt::Display) -> Error {
    Error::new(format!("r5-sglang-indexer-k: {message}"))
}

fn raw(buffer: &DeviceBuf) -> Raw {
    buffer.ptr().cast_mut().cast()
}

fn alloc(bytes: usize) -> Result<DeviceBuf> {
    DeviceBuf::alloc(bytes).map_err(host_error)
}

fn view(buffer: &DeviceBuf, bytes: usize) -> DeviceBuf {
    assert!(bytes <= buffer.bytes());
    DeviceBuf::from_dev_ptr(buffer.ptr().cast_mut(), bytes)
}

fn checked(code: i32, operation: &str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(error(format!("{operation} returned {code}")))
    }
}

fn module(directory: &Path, kind: &str, file: &'static str) -> Result<Module> {
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(directory.join("manifest.json")).map_err(error)?)
            .map_err(error)?;
    if manifest["kind"] != kind {
        return Err(error("unexpected native module kind"));
    }
    let entry = &manifest["modules"][file];
    let field = |key| {
        entry[key]
            .as_u64()
            .ok_or_else(|| error(format!("missing {file} {key}")))
    };
    Module::open(
        directory,
        Identity {
            file,
            bytes: usize::try_from(field("bytes")?).map_err(error)?,
            fnv1a64: field("fnv1a64")?,
        },
    )
}

fn drain_or_abort(stream: &Stream) {
    if sync_kernel_writes(stream, "native DSA indexer K").is_err() {
        eprintln!("r5-sglang-indexer-k: unknown completion; aborting with owners live");
        std::process::abort();
    }
}

impl Runtime {
    pub(super) fn open(
        directory: &Path,
        cublas: &Path,
        owner: Arc<Mutex<Stream>>,
        skip_unused_decode: bool,
    ) -> Result<Self> {
        let rank = current_device_index();
        let pointer = owner.lock().map_err(error)?.as_raw() as usize;
        if !(0..8).contains(&rank) || pointer == 0 {
            return Err(error("an explicit rank stream is required"));
        }
        let fused = module(directory, "IG_MIMO26F_SGLANG_DSA_INDEX_K", "libdsa_k.so")?;
        let head = module(cublas, "IG_MIMO26F_BF16_CUBLAS_HEAD", "libhead.so")?;
        let (preload, project, store, open, close) = unsafe {
            (
                std::mem::transmute::<Raw, Preload>(fused.symbol(b"r5_dsa_k_preload\0")?),
                std::mem::transmute::<Raw, Project>(head.symbol(b"r5_cublas_dsa_k_mm\0")?),
                std::mem::transmute::<Raw, Store>(fused.symbol(b"r5_dsa_k_store\0")?),
                std::mem::transmute::<Raw, Open>(head.symbol(b"r5_cublas_head_open\0")?),
                std::mem::transmute::<Raw, Close>(head.symbol(b"r5_cublas_head_close\0")?),
            )
        };
        checked(unsafe { preload(rank) }, "preload fused cache kernel")?;
        let workspace = alloc(WORKSPACE)?;
        let input = alloc(MAX_ROWS * HIDDEN * 2)?;
        let projected = alloc(MAX_ROWS * (KEY + GATES) * 2)?;
        let mut prefix_positions = alloc(MAX_ROWS * 8)?;
        let prefix: Vec<_> = (0..MAX_ROWS as i64).flat_map(i64::to_le_bytes).collect();
        prefix_positions.write(0, &prefix).map_err(host_error)?;
        let decode_position = alloc(8)?;
        let positions: Vec<_> = (0..CAPACITY as u32).collect();
        let (cos, sin) = RopeTable::model()
            .and_then(|table| table.cos_sin(&positions))
            .map_err(kernel)?;
        let table: Vec<_> = cos
            .chunks_exact(64)
            .zip(sin.chunks_exact(64))
            .flat_map(|(cos, sin)| cos.iter().step_by(2).chain(sin.iter().step_by(2)))
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let mut rope = alloc(table.len())?;
        rope.write(0, &table).map_err(host_error)?;
        let mut handle = std::ptr::null_mut();
        checked(
            unsafe {
                open(
                    rank,
                    pointer as Raw,
                    raw(&workspace),
                    WORKSPACE,
                    &mut handle,
                )
            },
            "open cuBLAS",
        )?;
        if handle.is_null() {
            return Err(error("cuBLAS returned no handle"));
        }
        Ok(Self {
            _modules: [fused, head],
            _owner: owner,
            _workspace: workspace,
            pointer,
            rank,
            thread: thread::current().id(),
            handle,
            project,
            store,
            close,
            input,
            projected,
            prefix_positions,
            decode_position,
            rope,
            layers: Vec::new(),
            skip_unused_decode,
        })
    }

    fn owns(&self, stream: &Stream) -> bool {
        self.thread == thread::current().id()
            && self.rank == current_device_index()
            && self.pointer == stream.as_raw() as usize
    }

    pub(super) fn add_layer(
        &mut self,
        stream: &Stream,
        wk: &DeviceBuf,
        gates: &DeviceBuf,
        gamma: DeviceBuf,
        beta: DeviceBuf,
    ) -> Result<()> {
        if !self.owns(stream)
            || wk.bytes() != KEY * HIDDEN * 4
            || gates.bytes() != GATES * HIDDEN * 2
            || gamma.bytes() != KEY * 4
            || beta.bytes() != KEY * 4
            || self.layers.len() >= 21
        {
            return Err(error("invalid indexer weight geometry or owner"));
        }
        let weight = alloc((KEY + GATES) * HIDDEN * 2)?;
        let cache = alloc(CACHE_BYTES)?;
        let mut first = view(&weight, KEY * HIDDEN * 2);
        let result = elementwise::narrow_f32_bf16_device(stream, wk, &mut first, KEY * HIDDEN)
            .map_err(kernel)
            .and_then(|()| {
                unsafe {
                    d2d_async(
                        stream,
                        weight.ptr_at(first.bytes()).cast_mut().cast(),
                        raw(gates),
                        gates.bytes(),
                    )
                }
                .map_err(host_error)
            });
        drain_or_abort(stream);
        result?;
        self.layers.push(Layer {
            weight,
            gamma,
            beta,
            cache,
        });
        Ok(())
    }

    fn decode_position_bytes(&self, position: u32) -> Result<[u8; 8]> {
        if position as usize >= CAPACITY
            || self.thread != thread::current().id()
            || self.rank != current_device_index()
        {
            return Err(error("decode position is outside the short rank cache"));
        }
        Ok(i64::from(position).to_le_bytes())
    }

    pub(super) fn stage_position(&mut self, position: u32) -> Result<()> {
        let bytes = self.decode_position_bytes(position)?;
        self.decode_position.write(0, &bytes).map_err(host_error)
    }

    pub(super) fn stage_position_async(
        &mut self,
        position: u32,
        stage: &DeviceBuf,
        offset: usize,
        stream: &Stream,
    ) -> Result<()> {
        let bytes = self.decode_position_bytes(position)?;
        mimo26f_kernels::host::h2d_async(&mut self.decode_position, 0, &bytes, stage, offset, stream)
            .map_err(host_error)
    }

    pub(super) fn store_decode(
        &self,
        stream: &Stream,
        layer: u32,
        input: &DeviceBuf,
    ) -> Result<()> {
        if self.skip_unused_decode {
            return Err(error("unused decode K requires the sealed BF16 input"));
        }
        self.submit(stream, layer, input, 1, &self.decode_position)
    }

    pub(super) fn store_prefill(
        &self,
        stream: &Stream,
        layer: u32,
        input: &DeviceBuf,
        rows: usize,
    ) -> Result<()> {
        self.submit(stream, layer, input, rows, &self.prefix_positions)
    }

    fn submit(
        &self,
        stream: &Stream,
        layer: u32,
        input: &DeviceBuf,
        rows: usize,
        positions: &DeviceBuf,
    ) -> Result<()> {
        if !self.owns(stream)
            || !(1..=MAX_ROWS).contains(&rows)
            || input.bytes() != rows * HIDDEN * 4
        {
            return Err(error("invalid submitted indexer geometry or owner"));
        }
        let mut bf16 = view(&self.input, rows * HIDDEN * 2);
        elementwise::narrow_f32_bf16_device(stream, input, &mut bf16, rows * HIDDEN)
            .map_err(kernel)?;
        self.submit_bf16(stream, layer, &bf16, rows, positions, true)
    }

    pub(super) fn store_decode_bf16(
        &self,
        stream: &Stream,
        layer: u32,
        input: &DeviceBuf,
    ) -> Result<()> {
        self.submit_bf16(stream, layer, input, 1, &self.decode_position, !self.skip_unused_decode)
    }

    pub(super) fn store_prefill_bf16(
        &self,
        stream: &Stream,
        layer: u32,
        input: &DeviceBuf,
        rows: usize,
    ) -> Result<()> {
        self.submit_bf16(stream, layer, input, rows, &self.prefix_positions, true)
    }

    fn submit_bf16(
        &self,
        stream: &Stream,
        layer: u32,
        bf16: &DeviceBuf,
        rows: usize,
        positions: &DeviceBuf,
        write_cache: bool,
    ) -> Result<()> {
        if !self.owns(stream)
            || !(1..=MAX_ROWS).contains(&rows)
            || bf16.bytes() != rows * HIDDEN * 2
        {
            return Err(error("invalid BF16 indexer geometry or owner"));
        }
        let weights = self
            .layers
            .get(layer as usize)
            .ok_or_else(|| error("unknown full layer"))?;
        if !write_cache {
            // The sealed all-selected runtime has no index-K reader at any legal position.
            return Ok(());
        }
        checked(
            unsafe {
                (self.project)(
                    self.handle,
                    raw(&weights.weight),
                    raw(bf16),
                    raw(&self.projected),
                    rows as i32,
                )
            },
            "project WK and weights",
        )?;
        checked(
            unsafe {
                (self.store)(
                    stream.as_raw(),
                    raw(&self.projected),
                    raw(&weights.cache),
                    raw(positions),
                    raw(&weights.gamma),
                    raw(&weights.beta),
                    raw(&self.rope),
                    rows as i32,
                )
            },
            "write fused K and scale",
        )
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        let stream = Stream::from_raw(self.pointer as Raw);
        if !self.owns(&stream) {
            eprintln!("r5-sglang-indexer-k: foreign owner attempted retirement");
            std::process::abort();
        }
        drain_or_abort(&stream);
        if unsafe { (self.close)(self.handle) } != 0 {
            eprintln!("r5-sglang-indexer-k: cuBLAS retirement failed");
            std::process::abort();
        }
    }
}
