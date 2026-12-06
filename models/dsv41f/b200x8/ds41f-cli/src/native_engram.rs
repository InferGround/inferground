//! DSV4.1F rank-local checkpoint ownership for the pinned DeepEP Engram runtime.

#[path = "native_engram_hash.rs"]
mod native_engram_hash;

use crate::{
    cudamem,
    engram_resident::TableSpec,
    engram_tables,
    layer0::{self, Buffer, Weights},
};
use core::ffi::{c_char, c_int, c_void};
use ds41f_sys::abi::{dtype, Tensor};
use ds41f_weights::{
    engram_shard::{load_fp8_engram_partition, EngramTable},
    layout::{expand_mn_block_scales, MnMajorPackedSf},
    safetensors::DType,
};
use serde_json::{Value, json};
use std::ffi::{CStr, CString};
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Write};
use std::mem::size_of;
use std::os::{
    fd::{FromRawFd, IntoRawFd, OwnedFd},
    unix::{ffi::OsStrExt, fs::FileExt},
};
use std::path::{Path, PathBuf};
use std::ptr::{null_mut, NonNull};
use std::rc::Rc;
use std::time::{Duration, Instant};

pub(crate) const RANKS: usize = 8;
const LAYERS: usize = engram_tables::LAYERS.len();
const LAYER14_POSITION: usize = 1;
pub(crate) const ROW_BYTES: usize = engram_tables::ROW_DIM;
pub(crate) const SF_BYTES: usize = ROW_BYTES / 32;
pub(crate) const ENTRIES: usize = engram_tables::ENTRIES_PER_TOKEN;
const LOCAL_ROWS: [usize; LAYERS] = [48_000_800, 48_002_112];
const MASTER_ROWS: [usize; LAYERS] = [384_006_168, 384_016_682];
const UID_BYTES: usize = 128;
const SCALE_WORDS: usize = ENTRIES * SF_BYTES / size_of::<i32>();
const ALLOCATION_ALIGNMENT: usize = 2 * 1024 * 1024;

pub(crate) struct Checkpoint {
    specs: [TableSpec; LAYERS],
    tables: [EngramTable; LAYERS],
}

#[derive(Clone, Copy)]
pub(crate) struct Budget {
    pub storage: usize,
    pub gpu_resident: usize,
    pub gpu_staging: usize,
    pub host_staging: usize,
}

struct StartupProfile {
    boundary: Instant,
    phases: Vec<Value>,
}

impl StartupProfile {
    fn new() -> Self {
        Self { boundary: Instant::now(), phases: Vec::new() }
    }

    fn mark(profile: &mut Option<Self>, phase: &str, layer: Option<usize>) {
        if let Some(profile) = profile {
            let now = Instant::now();
            profile.phases.push(json!({
                "phase": phase,
                "layer": layer,
                "wall_ns": now.duration_since(profile.boundary).as_nanos(),
            }));
            profile.boundary = now;
        }
    }
}

impl Checkpoint {
    pub(crate) fn open(directory: &Path) -> Result<Self, String> {
        let weights = Weights::open_engram(directory, 40, engram_tables::LAYERS.to_vec())?;
        let specs = engram_tables::LAYERS
            .map(|layer| {
                TableSpec::new(
                    layer,
                    weights.payload(&format!("layers.{layer}.engram.embed.weight"))?,
                    weights.payload(&format!("layers.{layer}.engram.embed.scale"))?,
                )
            })
            .into_iter()
            .collect::<Result<Vec<_>, _>>()?;
        Self::new(specs.try_into().map_err(|_| "expected two Engram layers")?)
    }

    pub(crate) fn new(specs: [TableSpec; LAYERS]) -> Result<Self, String> {
        let mut tables = Vec::with_capacity(LAYERS);
        for (index, spec) in specs.iter().enumerate() {
            let rows = *spec
                .weight
                .shape
                .first()
                .ok_or("Engram table has no row axis")?;
            let table = EngramTable::new(rows, RANKS)?;
            if spec.layer != engram_tables::LAYERS[index]
                || rows != MASTER_ROWS[index]
                || table.rows_per_rank() != LOCAL_ROWS[index]
                || spec.weight.dtype != DType::F8E4M3
                || spec.scale.dtype != DType::F8E8M0
                || spec.weight.shape != [rows, ROW_BYTES]
                || spec.scale.shape != [rows, SF_BYTES]
            {
                return Err(format!(
                    "layer {} does not match the pinned Engram shard geometry",
                    spec.layer
                ));
            }
            for (item, width) in [(&spec.weight, ROW_BYTES), (&spec.scale, SF_BYTES)] {
                let payload_end =
                    item.data_start
                        .checked_add(item.end as u64)
                        .ok_or_else(|| {
                            format!("{}: Engram checkpoint offset overflow", item.hf_name)
                        })?;
                let file_bytes = fs::metadata(&item.shard)
                    .map_err(|error| format!("{}: {error}", item.shard.display()))?
                    .len();
                if item.end.checked_sub(item.begin) != Some(rows * width)
                    || payload_end > file_bytes
                {
                    return Err(format!(
                        "{}: Engram checkpoint payload is truncated or has the wrong size",
                        item.hf_name
                    ));
                }
            }
            tables.push(table);
        }
        Ok(Self {
            specs,
            tables: tables
                .try_into()
                .map_err(|_| "expected two Engram tables")?,
        })
    }

    pub(crate) fn rows(&self) -> [usize; LAYERS] {
        std::array::from_fn(|layer| self.tables[layer].master_rows())
    }

    pub(crate) fn rank_rows(
        &self,
        layer: usize,
        rank: usize,
    ) -> Result<std::ops::Range<usize>, String> {
        let table = &self.tables[layer];
        let start = table.row_start(rank)?;
        Ok(start..start + table.real_rows(rank)?)
    }

    pub(crate) fn budget(&self, capacity: usize) -> Result<Budget, String> {
        // The packed prefill capacity is a multiple of 1024 up to 65536.
        if !(capacity == 16 || (capacity % 1024 == 0 && (1024..=65536).contains(&capacity))) {
            return Err("Engram requires a capacity of 16 or a multiple of 1024 up to 65536 tokens".into());
        }
        let total_rows: usize = LOCAL_ROWS.iter().sum();
        let largest_rows = *LOCAL_ROWS.iter().max().unwrap();
        let align = |bytes: usize| bytes.next_multiple_of(ALLOCATION_ALIGNMENT);
        Ok(Budget {
            storage: align(total_rows * ROW_BYTES),
            gpu_resident: align(LAYERS * capacity * ENTRIES * ROW_BYTES)
                + align(total_rows * SF_BYTES),
            gpu_staging: total_rows * (ROW_BYTES + RANKS * SF_BYTES) + largest_rows * SF_BYTES,
            host_staging: largest_rows * (ROW_BYTES + SF_BYTES),
        })
    }

    fn upload(
        &self,
        layer: usize,
        rank: usize,
        profile: &mut Option<StartupProfile>,
    ) -> Result<(DeviceBytes, DeviceBytes), String> {
        let rows = LOCAL_ROWS[layer];
        let spec = &self.specs[layer];
        let mut weight = host_bytes(rows * ROW_BYTES)?;
        let mut scales = host_bytes(rows * SF_BYTES)?;
        let layer_id = Some(engram_tables::LAYERS[layer]);
        StartupProfile::mark(profile, "host_staging_alloc", layer_id);
        load_fp8_engram_partition(
            &spec.weight,
            &spec.scale,
            RANKS,
            rank,
            &mut weight,
            &mut scales,
        )?;
        StartupProfile::mark(profile, "checkpoint_partition_read", layer_id);
        let weight_device = DeviceBytes::upload(&weight)?;
        let scales_device = DeviceBytes::upload(&scales)?;
        StartupProfile::mark(profile, "pageable_h2d", layer_id);
        Ok((weight_device, scales_device))
    }

    pub(crate) fn read_row(
        &self,
        layer: usize,
        row: usize,
        weight: &mut [u8; ROW_BYTES],
        scale: &mut [u8; SF_BYTES],
    ) -> Result<(), String> {
        let spec = &self.specs[layer];
        self.tables[layer].place(row)?;
        for (item, buffer) in [
            (&spec.weight, weight.as_mut_slice()),
            (&spec.scale, scale.as_mut_slice()),
        ] {
            let (start, _) = item.absolute_range();
            File::open(&item.shard)
                .and_then(|file| file.read_exact_at(buffer, start + (row * buffer.len()) as u64))
                .map_err(|error| format!("read {} row {row}: {error}", item.hf_name))?;
        }
        Ok(())
    }
}

fn host_bytes(len: usize) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|error| format!("Engram host staging {len} bytes: {error}"))?;
    bytes.resize(len, 0);
    Ok(bytes)
}

struct DeviceBytes(NonNull<c_void>);

impl DeviceBytes {
    fn new(len: usize) -> Result<Self, String> {
        NonNull::new(cudamem::alloc_from_driver(len)?)
            .map(Self)
            .ok_or_else(|| "empty CUDA allocation".into())
    }

    fn upload(bytes: &[u8]) -> Result<Self, String> {
        let device = Self::new(bytes.len())?;
        cudamem::upload_pageable(device.ptr(), bytes, core::panic::Location::caller())?;
        Ok(device)
    }

    fn ptr(&self) -> *mut c_void {
        self.0.as_ptr()
    }
}

impl Drop for DeviceBytes {
    fn drop(&mut self) {
        let _ = cudamem::free_to_driver(self.ptr());
    }
}

#[repr(C)]
#[derive(Default)]
struct Plan {
    gpu_bytes: i64,
    storage_bytes: i64,
    qps: c_int,
    qp_depth: c_int,
    restrict_rd_atomic: c_int,
}

#[repr(C)]
#[derive(Default)]
struct Layout {
    sf_token_stride: c_int,
    sf_column_stride: c_int,
    sf_layer_stride: c_int,
    sf_bytes: i64,
    request_bytes: i64,
}

type Handle = *mut c_void;
type Status = c_int;
type Stream = *mut c_void;

#[derive(Clone, Copy)]
struct FetchAbi {
    geometry: unsafe extern "C" fn(c_int, c_int, c_int, *mut Layout) -> Status,
    fetch: unsafe extern "C" fn(Handle, *mut i32, c_int, Handle, Handle, c_int, Stream) -> Status,
    wait: unsafe extern "C" fn(Handle, c_int, c_int, Handle, c_int, Stream, *mut Handle) -> Status,
}

impl FetchAbi {
    fn layout(&self, tokens: usize) -> Result<Layout, String> {
        let mut layout = Layout::default();
        status(
            unsafe { (self.geometry)(tokens as c_int, RANKS as c_int, 4, &mut layout) },
            "fetch layout",
        )?;
        let columns = tokens.next_multiple_of(4);
        if layout.sf_token_stride != 1
            || layout.sf_column_stride != columns as c_int
            || layout.sf_layer_stride != (columns * SCALE_WORDS) as c_int
            || layout.sf_bytes != (LAYERS * columns * SCALE_WORDS * size_of::<i32>()) as i64
            || layout.request_bytes <= 0
        {
            return Err("original Engram returned an inconsistent packed scale layout".into());
        }
        Ok(layout)
    }
}

#[link(name = "dl")]
extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> Handle;
    fn dlsym(handle: Handle, symbol: *const c_char) -> Handle;
    fn dlclose(handle: Handle) -> c_int;
    fn dlerror() -> *const c_char;
}

struct Library(NonNull<c_void>);

impl Library {
    fn open(path: &Path) -> Result<Self, String> {
        if !path.is_absolute() {
            return Err("Engram ABI library path must be absolute".into());
        }
        let name = cstring(path)?;
        // Keep CUDA driver/JIT state mapped until process exit.
        let flags = 2 | 0x1000; // RTLD_NOW | RTLD_NODELETE
        NonNull::new(unsafe { dlopen(name.as_ptr(), flags) })
            .map(Self)
            .ok_or_else(|| format!("load {}: {}", path.display(), dl_error()))
    }

    fn symbol(&self, name: &CStr) -> Result<Handle, String> {
        let pointer = unsafe { dlsym(self.0.as_ptr(), name.as_ptr()) };
        if pointer.is_null() {
            return Err(format!(
                "Engram ABI {}: {}",
                name.to_string_lossy(),
                dl_error()
            ));
        }
        Ok(pointer)
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        unsafe {
            dlclose(self.0.as_ptr());
        }
    }
}

fn dl_error() -> String {
    let error = unsafe { dlerror() };
    if error.is_null() {
        return "dynamic loader gave no details".into();
    }
    unsafe { CStr::from_ptr(error) }
        .to_string_lossy()
        .into_owned()
}

fn cstring(path: &Path) -> Result<CString, String> {
    CString::new(path.as_os_str().as_bytes()).map_err(|_| format!("NUL in path {}", path.display()))
}

macro_rules! engram_abi {
    ($($field:ident : $symbol:literal => $signature:ty),* $(,)?) => {
        struct Abi {
            $($field: $signature,)*
            _library: Library,
        }
        impl Abi {
            fn load(path: &Path) -> Result<Self, String> {
                let library = Library::open(path)?;
                Ok(Self {
                    // Each export's C signature is declared in the pinned host adapter.
                    $($field: unsafe {
                        let name = CStr::from_bytes_with_nul_unchecked(concat!($symbol, "\0").as_bytes());
                        std::mem::transmute::<Handle, $signature>(library.symbol(name)?)
                    },)*
                    _library: library,
                })
            }
        }
    };
}

engram_abi! {
    uid: "d41f_engram_probe_nccl_id" => unsafe extern "C" fn(*mut u8, c_int) -> Status,
    open_comm: "d41f_engram_probe_comm_open" => unsafe extern "C" fn(*const u8, c_int, c_int, *mut i64) -> Status,
    close_comm: "d41f_engram_probe_comm_close" => unsafe extern "C" fn(i64) -> Status,
    gather: "d41f_engram_probe_all_gather_i32" => unsafe extern "C" fn(i64, Handle, Handle, usize, Stream) -> Status,
    configure_gin: "d41f_engram_probe_configure_gin" => unsafe extern "C" fn(*const Plan, c_int) -> Status,
    allow_imports: "d41f_engram_probe_allow_local_imports" => unsafe extern "C" fn(c_int) -> Status,
    plan: "d41f_engram_probe_plan_on_comm" => unsafe extern "C" fn(i64, c_int, f32, *mut Plan) -> Status,
    geometry: "d41f_engram_probe_geometry" => unsafe extern "C" fn(c_int, c_int, c_int, *mut Layout) -> Status,
    shared_handle: "d41f_engram_probe_shared_handle" => unsafe extern "C" fn(i64, c_int, *mut c_int, *mut c_int) -> Status,
    init: "d41f_engram_probe_init" => unsafe extern "C" fn(
        *const c_char, *const c_char, c_int, i64, *const c_int, *const c_int, c_int,
        *const Plan, c_int, c_int, c_int, Stream, *mut Handle,
    ) -> Status,
    write: "d41f_engram_probe_write" => unsafe extern "C" fn(Handle, *const Handle, *const Handle, c_int, Stream) -> Status,
    fetch: "d41f_engram_probe_fetch" => unsafe extern "C" fn(Handle, *mut i32, c_int, Handle, Handle, c_int, Stream) -> Status,
    wait: "d41f_engram_probe_wait" => unsafe extern "C" fn(Handle, c_int, c_int, Handle, c_int, Stream, *mut Handle) -> Status,
    close: "d41f_engram_probe_close" => unsafe extern "C" fn(Handle, c_int, Stream) -> Status,
}

fn status(code: Status, operation: &str) -> Result<(), String> {
    if code != 0 {
        return Err(format!("native Engram {operation} failed ({code})"));
    }
    Ok(())
}

struct ImportScope<'a>(&'a Abi);

impl ImportScope<'_> {
    fn restore(self) -> Result<(), String> {
        let abi = self.0;
        std::mem::forget(self);
        status(
            unsafe { (abi.allow_imports)(0) },
            "restore process import scope",
        )
    }
}

impl Drop for ImportScope<'_> {
    fn drop(&mut self) {
        unsafe {
            (self.0.allow_imports)(0);
        }
    }
}

struct Comm {
    abi: Rc<Abi>,
    handle: i64,
}

impl Comm {
    fn open(abi: &Rc<Abi>, rank: usize, path: &Path) -> Result<Self, String> {
        let mut id = [0u8; UID_BYTES];
        if rank == 0 {
            status(
                unsafe { (abi.uid)(id.as_mut_ptr(), UID_BYTES as c_int) },
                "NCCL unique ID",
            )?;
            let pending = path.with_extension("tmp");
            OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&pending)
                .and_then(|mut file| file.write_all(&id))
                .and_then(|()| fs::hard_link(&pending, path))
                .map_err(|error| format!("publish {}: {error}", path.display()))?;
            fs::remove_file(&pending)
                .map_err(|error| format!("remove {}: {error}", pending.display()))?;
        } else {
            let deadline = Instant::now() + Duration::from_secs(30);
            loop {
                match fs::read(path) {
                    Ok(bytes) => {
                        id = bytes
                            .try_into()
                            .map_err(|_| format!("invalid UID at {}", path.display()))?;
                        break;
                    }
                    Err(error)
                        if error.kind() == ErrorKind::NotFound && Instant::now() < deadline =>
                    {
                        std::thread::sleep(Duration::from_millis(20));
                    }
                    Err(error) => return Err(format!("read {}: {error}", path.display())),
                }
            }
        }
        let mut handle = 0;
        status(
            unsafe { (abi.open_comm)(id.as_ptr(), UID_BYTES as c_int, rank as c_int, &mut handle) },
            "NCCL init",
        )?;
        Ok(Self {
            abi: Rc::clone(abi),
            handle,
        })
    }

    fn all_gather(
        &self,
        source: &DeviceBytes,
        words: usize,
        stream: Stream,
    ) -> Result<DeviceBytes, String> {
        let output = DeviceBytes::new(words * RANKS * size_of::<i32>())?;
        status(
            unsafe { (self.abi.gather)(self.handle, source.ptr(), output.ptr(), words, stream) },
            "NCCL all-gather",
        )?;
        cudamem::stream_synchronize(stream)?;
        Ok(output)
    }

    fn close(mut self) -> Result<(), String> {
        let handle = std::mem::take(&mut self.handle);
        status(unsafe { (self.abi.close_comm)(handle) }, "NCCL close")
    }
}

impl Drop for Comm {
    fn drop(&mut self) {
        if self.handle != 0 {
            unsafe {
                (self.abi.close_comm)(self.handle);
            }
        }
    }
}

pub(crate) struct Runtime(Rc<Abi>);

impl Runtime {
    pub(crate) fn load(path: &Path) -> Result<Self, String> {
        Abi::load(path).map(|abi| Self(Rc::new(abi)))
    }

    pub(crate) fn initialize(
        &self,
        checkpoint: &Checkpoint,
        rank: usize,
        capacity: usize,
        rendezvous: &Path,
        ep: &Path,
        nccl: &Path,
    ) -> Result<Resident, String> {
        self.initialize_with_profile(checkpoint, rank, capacity, rendezvous, ep, nccl, &mut None)
    }

    fn initialize_with_profile(
        &self,
        checkpoint: &Checkpoint,
        rank: usize,
        capacity: usize,
        rendezvous: &Path,
        ep: &Path,
        nccl: &Path,
        profile: &mut Option<StartupProfile>,
    ) -> Result<Resident, String> {
        let abi = &self.0;
        let budget = checkpoint.budget(capacity)?;
        let stream = cudamem::copy_stream();
        if rank >= RANKS || !cudamem::device_mode() || stream.is_null() {
            return Err(
                "native Engram needs a device-mode EP8 rank with an installed stream".into(),
            );
        }
        let fetch = FetchAbi {
            geometry: abi.geometry,
            fetch: abi.fetch,
            wait: abi.wait,
        };
        let layout = fetch.layout(capacity)?;
        let scratch_bytes = LAYERS * capacity * ENTRIES * size_of::<i32>()
            + layout.sf_bytes as usize
            + layout.request_bytes as usize;
        let defer_scale_drop = std::env::var("DS41F_R10_ENGRAM_DEFER_SCALE_DROP").as_deref() == Ok("1");
        // The staging peak already covers the final local scale shard. The
        // treatment keeps that peak live across the small handle exchange.
        let handle_exchange_bytes = if defer_scale_drop { (RANKS + 1) * size_of::<[i32; 2]>() } else { 0 };
        let minimum = budget.gpu_resident + budget.gpu_staging + scratch_bytes + handle_exchange_bytes;
        let (_, free) = cudamem::mem_info()?;
        if free < minimum as u64 {
            return Err(format!(
                "rank {rank}: {free} GPU bytes free, Engram needs at least {minimum}"
            ));
        }
        let ep = cstring(ep)?;
        let nccl = cstring(nccl)?;
        let receive = Receive::new(fetch, capacity, rank, stream, layout)?;
        StartupProfile::mark(profile, "receive_and_capacity", None);
        let base = Comm::open(abi, rank, &rendezvous.join("base.uid"))?;
        let mut plan = Plan::default();
        // DeepEP sizes the QP depth from the capacity; the pinned values are those of
        // 16 and 1024. A larger packed capacity takes the plan's own depth (the NVLink
        // stand-in gather does not use the QPs).
        let expected_qp_depth = match capacity {
            16 => 1024,
            1024 => 2048,
            _ => {
                let mut probe = Plan::default();
                status(
                    unsafe { (abi.plan)(base.handle, capacity as c_int, 45.0, &mut probe) },
                    "allocation plan",
                )?;
                probe.qp_depth.max(1)
            }
        };
        status(
            unsafe { (abi.plan)(base.handle, capacity as c_int, 45.0, &mut plan) },
            "allocation plan",
        )?;
        if plan.storage_bytes != budget.storage as i64
            || plan.gpu_bytes != budget.gpu_resident as i64
            || plan.qps != 4
            || plan.qp_depth != expected_qp_depth
            || plan.restrict_rd_atomic != 0
        {
            return Err(format!(
                "original Engram plan differs from the pinned checkpoint/cache geometry: plan \
                 storage {} gpu {} qps {} depth {} restrict {}; expected storage {} gpu {} depth {}",
                plan.storage_bytes, plan.gpu_bytes, plan.qps, plan.qp_depth, plan.restrict_rd_atomic,
                budget.storage, budget.gpu_resident, expected_qp_depth),
            );
        }
        StartupProfile::mark(profile, "base_communicator_and_plan", None);
        // Finish checkpoint I/O before constructing the collective native owner.
        // A failing rank can still abort the base communicator at this point.
        let mut local_weights = Vec::with_capacity(LAYERS);
        let mut gathered_scales = Vec::with_capacity(LAYERS);
        let mut deferred_scale = None;
        for (layer, rows) in LOCAL_ROWS.iter().copied().enumerate() {
            let (weight, scales) = checkpoint.upload(layer, rank, profile)?;
            let layer_id = Some(engram_tables::LAYERS[layer]);
            StartupProfile::mark(profile, "host_staging_drop", layer_id);
            let gathered = base.all_gather(&scales, rows * SF_BYTES / size_of::<i32>(), stream)?;
            StartupProfile::mark(profile, "scale_all_gather", layer_id);
            local_weights.push(weight);
            gathered_scales.push(gathered);
            if defer_scale_drop && layer == LAYER14_POSITION {
                deferred_scale = Some(scales);
            } else {
                drop(scales);
                StartupProfile::mark(profile, "local_scale_device_drop", layer_id);
            }
        }

        let mut pid = 0;
        let mut fd = -1;
        status(
            unsafe { (abi.allow_imports)(1) },
            "authorize same-job imports",
        )?;
        let import_scope = ImportScope(abi);
        // `DS41F_R11_ENGRAM_GPU_STORAGE=1` (default off): the n-gram tables live in device
        // memory, as DeepInfer's NVLink stand-in keeps them (`DEEPINFER_ENGRAM_FORCE_GPU_STORAGE=1`);
        // DeepEP's own `use_cpu_rdma_storage = false`. The direct fetch then reads peers over NVLink
        // instead of host memory over PCIe.
        let cpu_storage: c_int = if r11_engram_gpu_storage() { 0 } else { 1 };
        status(
            unsafe { (abi.shared_handle)(plan.storage_bytes, cpu_storage, &mut pid, &mut fd) },
            "export storage",
        )?;
        if fd < 0 {
            return Err("original Engram returned an invalid storage file descriptor".into());
        }
        let export = unsafe { OwnedFd::from_raw_fd(fd) };
        StartupProfile::mark(profile, "host_backing_export", None);
        let mut local = [0; 8];
        local[..4].copy_from_slice(&pid.to_ne_bytes());
        local[4..].copy_from_slice(&fd.to_ne_bytes());
        let device = DeviceBytes::upload(&local)?;
        let handles = base.all_gather(&device, 2, stream)?;
        let mut received = [0; RANKS * 8];
        cudamem::download_pageable(
            &mut received,
            handles.ptr(),
            core::panic::Location::caller(),
        )?;
        let pids: [i32; RANKS] = std::array::from_fn(|peer| {
            i32::from_ne_bytes(received[peer * 8..peer * 8 + 4].try_into().unwrap())
        });
        let fds: [i32; RANKS] = std::array::from_fn(|peer| {
            i32::from_ne_bytes(received[peer * 8 + 4..peer * 8 + 8].try_into().unwrap())
        });
        if pids[rank] != pid
            || fds[rank] != fd
            || pids.iter().any(|&pid| pid <= 0)
            || fds.iter().any(|&fd| fd < 0)
            || (0..RANKS).any(|peer| pids[..peer].contains(&pids[peer]))
        {
            return Err("invalid rank-ordered Engram storage handles".into());
        }
        StartupProfile::mark(profile, "rank_handle_exchange", None);
        // The existing blocking exchange proves that all ranks exported
        // their CPU backing before any rank frees its final local scales.
        if let Some(scales) = deferred_scale {
            drop(scales);
            StartupProfile::mark(
                profile,
                "deferred_local_scale_device_drop",
                Some(engram_tables::LAYERS[LAYER14_POSITION]),
            );
        }
        status(
            unsafe { (abi.configure_gin)(&plan, rank as c_int) },
            "configure GDAKI",
        )?;
        let gin = Comm::open(abi, rank, &rendezvous.join("gin.uid"))?;
        StartupProfile::mark(profile, "gin_communicator", None);
        let mut handle = null_mut();
        // Once entered, the original constructor owns the export descriptor.
        let _ = export.into_raw_fd();
        status(
            unsafe {
                (abi.init)(
                    ep.as_ptr(),
                    nccl.as_ptr(),
                    rank as c_int,
                    gin.handle,
                    pids.as_ptr(),
                    fds.as_ptr(),
                    capacity as c_int,
                    &plan,
                    cpu_storage,
                    100,
                    rank as c_int,
                    stream,
                    &mut handle,
                )
            },
            "initialize and configure",
        )?;
        let handle = NonNull::new(handle).ok_or("original Engram returned an empty owner")?;
        cudamem::stream_synchronize(stream)?;
        import_scope.restore()?;
        StartupProfile::mark(profile, "original_owner_init_and_registration", None);

        let weights: [Handle; LAYERS] = std::array::from_fn(|layer| local_weights[layer].ptr());
        let scales: [Handle; LAYERS] = std::array::from_fn(|layer| gathered_scales[layer].ptr());
        let write = status(
            unsafe {
                (abi.write)(
                    handle.as_ptr(),
                    weights.as_ptr(),
                    scales.as_ptr(),
                    rank as c_int,
                    stream,
                )
            },
            "write rank-local FP8 and rank-ordered packed scales",
        );
        let joined = cudamem::stream_synchronize(stream);
        // On an asynchronous failure the caller must tear down the job. A
        // unilateral Engram destroy enters a collective and may strand peers.
        write.and(joined)?;
        StartupProfile::mark(profile, "original_table_write", None);
        Ok(Resident {
            handle,
            rank,
            receive,
            stream,
            base,
            gin,
        })
    }
}

/// `DS41F_R11_ENGRAM_GPU_STORAGE=1` (default off): the n-gram tables in device memory, with a
/// rule for long context tiers. The tables take about 22.9 GiB per rank ([`LOCAL_ROWS`] x
/// [`ROW_BYTES`]). With them on the device the KV arena of the 128K and 1M tiers is capped by
/// free memory far below the tier's full layout (measured: 9.35 GiB for 16.7 / 133.9 GiB),
/// while the 32K tier's whole layout (4.2 GiB) still fits. Above the 32K tier the tables
/// therefore stay in host memory (DeepEP's CPU storage, the path the engine ran before this
/// option existed) and the device memory goes to the arena; `force` keeps them on the device.
/// The rule depends on the tier only, so every rank takes the same decision.
pub(crate) fn r11_engram_gpu_storage() -> bool {
    match std::env::var("DS41F_R11_ENGRAM_GPU_STORAGE").as_deref() {
        Ok("force") => true,
        Ok("1") => {
            let fits = engram_gpu_storage_fits(crate::layer0::model_context_limit());
            if !fits {
                static NOTICE: std::sync::Once = std::sync::Once::new();
                NOTICE.call_once(|| eprintln!(
                    "DS41F-ENGRAM-STORAGE host: the {}-token context tier keeps the Engram tables in host \
                     memory (DS41F_R11_ENGRAM_GPU_STORAGE=force keeps them on the device)",
                    crate::layer0::model_context_limit()));
            }
            fits
        }
        _ => false,
    }
}

/// Whether a context limit leaves room for the device Engram tables (the 32K tier and
/// shorter; see [`r11_engram_gpu_storage`]).
pub(crate) fn engram_gpu_storage_fits(context_limit: usize) -> bool {
    context_limit <= crate::layer0::CONTEXT_TIERS[1].limit
}

pub(crate) struct Resident {
    handle: NonNull<c_void>,
    rank: usize,
    stream: Stream,
    // Error unwinding aborts the communicators before dropping receive scratch.
    gin: Comm,
    base: Comm,
    receive: Receive,
}

struct Receive {
    abi: FetchAbi,
    capacity: usize,
    rank: usize,
    stream: Stream,
    indices: DeviceBytes,
    scales: DeviceBytes,
    requests: DeviceBytes,
    max_scale_bytes: i64,
    request_bytes: i64,
    unhealthy: bool,
    outstanding: bool,
}

impl Receive {
    fn new(
        abi: FetchAbi,
        capacity: usize,
        rank: usize,
        stream: Stream,
        layout: Layout,
    ) -> Result<Self, String> {
        Ok(Self {
            abi,
            capacity,
            rank,
            stream,
            indices: DeviceBytes::new(LAYERS * capacity * ENTRIES * size_of::<i32>())?,
            scales: DeviceBytes::new(layout.sf_bytes as usize)?,
            requests: DeviceBytes::new(layout.request_bytes as usize)?,
            max_scale_bytes: layout.sf_bytes,
            request_bytes: layout.request_bytes,
            unhealthy: false,
            outstanding: false,
        })
    }

    fn check_stream(&self) -> Result<(), String> {
        if self.stream.is_null() || self.stream != cudamem::copy_stream() {
            return Err("Engram receive requires the owner's installed forward stream".into());
        }
        Ok(())
    }

    fn fetch(
        &mut self,
        owner: NonNull<c_void>,
        tokens: usize,
        stage_indices: impl FnOnce(&Tensor) -> Result<(), String>,
    ) -> Result<DeviceFetch<'_>, String> {
        if self.unhealthy || self.outstanding {
            return Err(
                "Engram receive failed or an active fetch was abandoned; terminate the rank group"
                    .into(),
            );
        }
        self.check_stream()?;
        if tokens == 0 || tokens > self.capacity {
            return Err("invalid Engram fetch token count".into());
        }
        let layout = self.abi.layout(tokens)?;
        if layout.sf_bytes > self.max_scale_bytes || layout.request_bytes != self.request_bytes {
            return Err("Engram fetch exceeds resident scratch geometry".into());
        }
        let index = Tensor::contiguous(
            self.indices.ptr(),
            &[LAYERS as i64, tokens as i64, ENTRIES as i64],
            dtype::I32,
        );
        let staged = stage_indices(&index);
        if let Err(error) = self.check_stream() {
            self.unhealthy = true;
            return Err(error);
        }
        staged?;
        ds41f_shim::stream::note_op("d41f_engram_probe_fetch", self.stream)?;
        let launch = status(
            unsafe {
                (self.abi.fetch)(
                    owner.as_ptr(),
                    self.indices.ptr().cast(),
                    tokens as c_int,
                    self.scales.ptr(),
                    self.requests.ptr(),
                    self.rank as c_int,
                    self.stream,
                )
            },
            "launch original fetch",
        );
        self.unhealthy = launch.is_err();
        launch?;
        self.outstanding = true;
        Ok(DeviceFetch {
            receive: self,
            owner,
            tokens,
            layout,
            waited: [false; LAYERS],
            recording: cudamem::capture_active(),
        })
    }
}

/// Holds the resident scratch and both native weight regions until the caller
/// has submitted their consumers. Reuse is ordered on the resident stream.
#[must_use = "submit the layer consumers and finish the Engram fetch"]
pub(crate) struct DeviceFetch<'a> {
    receive: &'a mut Receive,
    owner: NonNull<c_void>,
    tokens: usize,
    layout: Layout,
    waited: [bool; LAYERS],
    recording: bool,
}

impl DeviceFetch<'_> {
    /// Queues the original wait, then lends the two projection descriptors
    /// only while the consumer is being submitted on the same stream.
    ///
    /// # Safety
    /// The callback must keep descriptors within the call and enqueue any
    /// consumers on the installed forward stream.
    pub(crate) unsafe fn with_layer(
        &mut self,
        layer: usize,
        submit: impl FnOnce(&Tensor, &Tensor) -> Result<(), String>,
    ) -> Result<(), String> {
        self.receive.check_stream()?;
        let (weight, scale) = self.wait_views(layer)?;
        let submitted = submit(&weight, &scale);
        if let Err(error) = self.receive.check_stream() {
            self.receive.unhealthy = true;
            return Err(error);
        }
        submitted
    }

    fn wait_views(&mut self, layer: usize) -> Result<(Tensor, Tensor), String> {
        let weight = self.wait(layer)?;
        Ok(self.views(layer, weight))
    }

    fn views(&self, layer: usize, weight: Handle) -> (Tensor, Tensor) {
        let weight = Tensor::contiguous_2d(
            weight,
            self.tokens as i64,
            (ENTRIES * ROW_BYTES) as i64,
            dtype::FP8_E4M3,
        );
        let layer_bytes = self.layout.sf_layer_stride as usize * size_of::<i32>();
        // Geometry validation proved that this layer is within the allocation.
        let scale = self
            .receive
            .scales
            .ptr()
            .cast::<u8>()
            .wrapping_add(layer * layer_bytes)
            .cast();
        let scale = Tensor {
            data: scale,
            shape: [self.tokens as i64, SCALE_WORDS as i64, 0, 0],
            stride: [
                i64::from(self.layout.sf_token_stride),
                i64::from(self.layout.sf_column_stride),
                0,
                0,
            ],
            ndim: 2,
            dtype: dtype::I32,
        };
        (weight, scale)
    }

    fn wait(&mut self, layer: usize) -> Result<Handle, String> {
        self.launch_wait(layer, false)
    }

    fn launch_wait(&mut self, layer: usize, capture_only: bool) -> Result<Handle, String> {
        if layer >= LAYERS || self.waited[layer] {
            return Err("Engram layer is outside the fetch or was already waited".into());
        }
        if self.receive.unhealthy {
            return Err("Engram receive failed earlier; terminate the rank group".into());
        }
        let mut weight = null_mut();
        ds41f_shim::stream::note_op("d41f_engram_probe_wait", self.receive.stream)?;
        let launch = status(
            unsafe {
                (self.receive.abi.wait)(
                    self.owner.as_ptr(),
                    layer as c_int,
                    self.tokens as c_int,
                    self.receive.requests.ptr(),
                    self.receive.rank as c_int,
                    self.receive.stream,
                    &mut weight,
                )
            },
            "launch original layer wait",
        );
        if !capture_only {
            self.waited[layer] = true;
            self.receive.unhealthy = launch.is_err() || weight.is_null();
        }
        launch?;
        NonNull::new(weight)
            .map(NonNull::as_ptr)
            .ok_or_else(|| "Engram wait returned an empty receive region".into())
    }

    fn drain(&mut self) -> Result<(), String> {
        if self.receive.unhealthy {
            return Err("Engram receive failed earlier; terminate the rank group".into());
        }
        if !self.receive.outstanding {
            return Ok(());
        }
        self.receive.check_stream()?;
        for layer in 0..LAYERS {
            if !self.waited[layer] {
                self.wait(layer)?;
            }
        }
        self.receive.outstanding = false;
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<(), String> {
        if self.recording {
            // A capture queued no live fetch. Its executable must contain
            // both waits; recording extra waits on an error would hide a bug.
            if !self.waited.iter().all(|&was_recorded| was_recorded) || self.receive.unhealthy {
                return Err("Captured Engram did not record both original waits".into());
            }
            self.receive.outstanding = false;
            return Ok(());
        }
        self.drain()
    }
}

impl Drop for DeviceFetch<'_> {
    fn drop(&mut self) {
        if self.recording {
            if self.receive.outstanding {
                self.receive.unhealthy = true;
                self.receive.outstanding = false;
            }
            return;
        }
        // Even an early return must enqueue the outstanding GIN waits before
        // another fetch can overwrite their requests or receive regions.
        if !self.receive.unhealthy && self.drain().is_err() {
            self.receive.unhealthy = true;
        }
    }
}

const PROJECTION_INPUT: usize = ENTRIES * ROW_BYTES;
const PROJECTION_OUTPUT: usize = layer0::MHC_HIDDEN * (layer0::MHC_MULT + 1);
const PROJECTION_BLOCK: usize = 32;

/// The original ReplicatedLinear weight with its once-packed, per-row scales.
pub(crate) struct PackedProjection {
    layer: usize,
    weight: Buffer,
    scales: Buffer,
}

impl PackedProjection {
    /// Prepare this layer before the forward/capture. Reuse the model's resident
    /// FP8 weights when available and pack the checkpoint scale bytes once.
    pub(crate) fn load(weights: &mut Weights, layer: usize) -> Result<Self, String> {
        if weights.layer() != layer || !engram_tables::LAYERS.contains(&layer) {
            return Err("Engram projection preparation requires the active Engram layer".into());
        }
        if !cudamem::device_mode() || cudamem::copy_stream().is_null() || cudamem::capture_active()
        {
            return Err("Engram projection preparation requires an eager device stream".into());
        }
        let prefix = format!("layers.{layer}.engram.wkv");
        let scale = weights.get(&format!("{prefix}.scale"))?;
        if scale.dtype != DType::F8E8M0
            || scale.shape
                != [
                    PROJECTION_OUTPUT / PROJECTION_BLOCK,
                    PROJECTION_INPUT / PROJECTION_BLOCK,
                ]
        {
            return Err("Engram projection checkpoint scale is not UE8M0 [800,192]".into());
        }
        let scale = pack_projection_scales(PROJECTION_OUTPUT, PROJECTION_INPUT, &scale.bytes)?;
        let weight_name = format!("{prefix}.weight");
        let shape = [PROJECTION_OUTPUT, PROJECTION_INPUT];
        crate::allocpool::outside_slots(|| {
            let weight = match weights.resident_tensor(&weight_name, &shape, dtype::FP8_E4M3)? {
                Some(weight) => weight,
                None => {
                    let raw = weights.get(&weight_name)?;
                    if raw.dtype != DType::F8E4M3
                        || raw.shape != shape
                        || raw.bytes.len() != PROJECTION_OUTPUT * PROJECTION_INPUT
                    {
                        return Err(
                            "Engram projection checkpoint weight is not FP8 [25600,6144]".into(),
                        );
                    }
                    let mut weight = Buffer::overwritten(&shape, dtype::FP8_E4M3);
                    weight.upload(&raw.bytes)?;
                    weight
                }
            };
            let mut scales = Buffer::strided_overwritten(
                &[PROJECTION_OUTPUT, scale.words_per_row],
                &[1, scale.padded_rows as i64],
                dtype::I32,
            );
            scales.upload(&layer0::u32_bytes(&scale.words))?;
            Ok(Self {
                layer,
                weight,
                scales,
            })
        })
    }

    /// Submit the pinned packed DeepGEMM while the post-wait activation views
    /// are live. Keep this standing weight and the output alive on the same stream.
    ///
    /// # Safety
    /// The caller must keep this owner and the output live until the installed
    /// stream finishes their queued work, or for the full lifetime of a graph
    /// that records their addresses.
    pub(crate) unsafe fn project(
        &self,
        fetch: &mut DeviceFetch<'_>,
        layer: usize,
        output: &mut Buffer,
        after_wait: impl FnOnce() -> Result<(), String>,
    ) -> Result<(), String> {
        unsafe {
            fetch.with_layer(layer, |weight, scale| {
                after_wait()?;
                self.submit(layer, weight, scale, output)
            })
        }
    }

    fn submit(
        &self,
        position: usize,
        a: &Tensor,
        sfa: &Tensor,
        output: &mut Buffer,
    ) -> Result<(), String> {
        if engram_tables::LAYERS.get(position).copied() != Some(self.layer) {
            return Err(
                "Engram receive position does not match the prepared projection layer".into(),
            );
        }
        if !self.weight.is_device() || !self.scales.is_device() || !output.is_device() {
            return Err("Engram packed projection requires device buffers".into());
        }
        project_packed(
            a,
            sfa,
            &self.weight.tensor,
            &self.scales.tensor,
            &mut output.tensor,
            ds41f_shim::gemm_fp8_block_packed_tensors,
        )
    }
}

fn pack_projection_scales(
    rows: usize,
    depth: usize,
    scales: &[u8],
) -> Result<MnMajorPackedSf, String> {
    let blocks = rows / PROJECTION_BLOCK;
    let groups = depth / PROJECTION_BLOCK;
    if rows == 0
        || rows % PROJECTION_BLOCK != 0
        || depth == 0
        || depth % 128 != 0
        || scales.len() != blocks * groups
    {
        return Err("Engram projection checkpoint scale block geometry differs".into());
    }
    // DeepGEMM first broadcasts each 32-row B scale block, then writes the
    // per-row packed exponent words with one column per 128 values of K.
    let row_scales = expand_mn_block_scales(blocks, PROJECTION_BLOCK, groups, scales);
    MnMajorPackedSf::from_row_major(rows, groups, &row_scales)
}

fn project_packed(
    a: &Tensor,
    sfa: &Tensor,
    b: &Tensor,
    sfb: &Tensor,
    d: &mut Tensor,
    dispatch: impl FnOnce(
        &Tensor,
        &Tensor,
        &Tensor,
        &Tensor,
        &mut Tensor,
        (i32, i32, i32),
    ) -> Result<(), String>,
) -> Result<(), String> {
    let rows = a.shape[0];
    let k = PROJECTION_INPUT as i64;
    let o = PROJECTION_OUTPUT as i64;
    let words = SCALE_WORDS as i64;
    let matrix = |view: &Tensor, dt, shape, strides| {
        view.ndim == 2
            && view.dtype == dt
            && !view.data.is_null()
            && view.shape[..2] == shape
            && view.stride[..2] == strides
    };
    if !(1..=layer0::r11_prefill_capacity() as i64).contains(&rows)
        || !matrix(a, dtype::FP8_E4M3, [rows, k], [k, 1])
        || !matrix(sfa, dtype::I32, [rows, words], [1, ((rows + 3) / 4) * 4])
        || !matrix(b, dtype::FP8_E4M3, [o, k], [k, 1])
        || !matrix(sfb, dtype::I32, [o, words], [1, o])
        || !matrix(d, dtype::BF16, [rows, o], [o, 1])
    {
        return Err(
            "Engram packed projection requires native FP8/I32 operands and contiguous BF16 output"
                .into(),
        );
    }
    // linear.py passes both operands as packed I32 on SM100. This is the
    // existing DeepGEMM entry and the exact (1,1,32) runtime recipe.
    dispatch(a, sfa, b, sfb, d, ds41f_shim::RECIPE_PACKED_ROW)
}

/// Engine-lifetime transport and both already-packed projection weights.
pub(crate) struct ModelEngram {
    resident: Resident,
    projections: [PackedProjection; LAYERS],
    hash: Option<native_engram_hash::NativeHash>,
    startup_profile: Option<StartupProfile>,
}

pub(crate) struct ModelEngramPaths {
    pub(crate) abi: PathBuf,
    pub(crate) deep_ep: PathBuf,
    pub(crate) nccl: PathBuf,
}

impl ModelEngramPaths {
    pub(crate) fn from_env() -> Result<Option<Self>, String> {
        let Some(abi) = std::env::var_os("DS41F_R10_NATIVE_ENGRAM_ABI") else {
            return Ok(None);
        };
        let path = |name| {
            std::env::var_os(name)
                .map(PathBuf::from)
                .ok_or_else(|| format!("missing {name}"))
        };
        let paths = Self {
            abi: abi.into(),
            deep_ep: path("DS41F_R10_NATIVE_ENGRAM_DEEP_EP")?,
            nccl: path("DS41F_R10_NATIVE_ENGRAM_NCCL")?,
        };
        if !paths.abi.is_absolute()
            || !paths.abi.is_file()
            || !paths.deep_ep.is_absolute()
            || !paths.deep_ep.is_dir()
            || !paths.nccl.is_absolute()
            || !paths.nccl.is_dir()
        {
            return Err(
                "Native Engram requires an absolute ABI library and pinned runtime roots".into(),
            );
        }
        Ok(Some(paths))
    }
}

impl ModelEngram {
    pub(crate) fn original_ep_comm(&self, stream: *mut c_void) -> Result<i64, String> {
        if self.resident.base.handle == 0 || stream.is_null() || self.resident.stream != stream {
            return Err("Original EPLB needs the live EP8 base communicator on its primary stream".into());
        }
        Ok(self.resident.base.handle)
    }

    pub(crate) fn initialize(
        weights: &mut Weights,
        paths: &ModelEngramPaths,
    ) -> Result<Self, String> {
        let mut startup_profile = (std::env::var("DS41F_R10_RANK_STARTUP_PROFILE").as_deref()
            == Ok("1")).then(StartupProfile::new);
        let ep = weights
            .ep_config()
            .ok_or("Native Engram requires EP8")?
            .clone();
        if ep.world != RANKS || weights.engram_resident().is_some() {
            return Err(
                "Native Engram requires EP8 with the old resident-table path disabled".into(),
            );
        }
        let rendezvous = ep.session_dir.join(format!("{}.native-engram", ep.tag));
        if ep.rank == 0 {
            use std::os::unix::fs::DirBuilderExt;
            fs::DirBuilder::new()
                .mode(0o700)
                .create(&rendezvous)
                .map_err(|error| {
                    format!(
                        "create fresh Engram session {}: {error}",
                        rendezvous.display()
                    )
                })?;
        }
        let specs = engram_tables::LAYERS.map(|layer| {
            TableSpec::new(
                layer,
                weights.payload(&format!("layers.{layer}.engram.embed.weight"))?,
                weights.payload(&format!("layers.{layer}.engram.embed.scale"))?,
            )
        });
        let [first, second] = specs;
        let checkpoint = Checkpoint::new([first?, second?])?;
        let hash = native_engram_hash::NativeHash::load(layer0::r11_prefill_capacity())?;
        let runtime = Runtime::load(&paths.abi)?;
        StartupProfile::mark(&mut startup_profile, "checkpoint_plan_and_modules", None);
        let resident = runtime.initialize_with_profile(
            &checkpoint,
            ep.rank,
            layer0::r11_prefill_capacity(),
            &rendezvous,
            &paths.deep_ep,
            &paths.nccl,
            &mut startup_profile,
        )?;
        StartupProfile::mark(&mut startup_profile, "device_staging_drop", None);
        let previous = weights.layer();
        let projections = engram_tables::LAYERS.map(|layer| {
            weights.set_layer(layer);
            PackedProjection::load(weights, layer)
        });
        weights.set_layer(previous);
        let [first, second] = projections;
        let projections = [first?, second?];
        StartupProfile::mark(&mut startup_profile, "projection_weights", None);
        Ok(Self {
            resident,
            projections,
            hash,
            startup_profile,
        })
    }

    pub(crate) fn startup_profile(&self) -> Option<&[Value]> {
        self.startup_profile.as_ref().map(|profile| profile.phases.as_slice())
    }

    pub(crate) fn begin_windows(
        &mut self,
        tokens: usize,
        windows: &[i64],
    ) -> Result<ModelFetch<'_>, String> {
        if tokens == 0
            || tokens > self.resident.receive.capacity
            || windows.len() != tokens * engram_tables::MAX_NGRAM
        {
            return Err("Invalid native Engram model window shape".into());
        }
        if cudamem::capture_active() {
            return Err("Native Engram fetch must be staged outside the batch graph".into());
        }
        if let Some(hash) = self.hash.as_mut() {
            let _copies = crate::copystage::StepRegion::begin();
            // The original hash writes the compact view that the next fetch
            // consumes on the same stream. No host hash or index copy is needed.
            let device = unsafe {
                self.resident.fetch_device(tokens, |view| hash.launch(windows, view))
            }?;
            return Ok(ModelFetch {
                device,
                projections: &self.projections,
            });
        }
        let indices: Vec<_> = (0..LAYERS)
            .flat_map(|position| crate::model40::engram_hash_rows(windows, position))
            .collect();
        self.begin_host_indices(tokens, &indices)
    }

    pub(crate) fn hash_report(&self) -> Option<serde_json::Value> {
        self.hash.as_ref().map(native_engram_hash::NativeHash::report)
    }

    fn begin_host_indices(
        &mut self,
        tokens: usize,
        indices: &[i32],
    ) -> Result<ModelFetch<'_>, String> {
        if tokens == 0
            || tokens > self.resident.receive.capacity
            || indices.len() != LAYERS * tokens * ENTRIES
        {
            return Err("Invalid native Engram model index shape".into());
        }
        if indices
            .chunks_exact(tokens * ENTRIES)
            .zip(MASTER_ROWS)
            .any(|(rows, bound)| {
                rows.iter()
                    .any(|&row| row < -1 || row as i64 >= bound as i64)
            })
        {
            return Err("Native Engram model index is outside its checkpoint table".into());
        }
        let bytes = unsafe {
            std::slice::from_raw_parts(indices.as_ptr().cast(), std::mem::size_of_val(indices))
        };
        // The event-owned copy ring stages these host indices on the installed stream.
        let _copies = crate::copystage::StepRegion::begin();
        let device = unsafe {
            self.resident
                .fetch_device(tokens, |view| crate::copystage::upload(view.data, bytes))
        }?;
        Ok(ModelFetch {
            device,
            projections: &self.projections,
        })
    }

    pub(crate) fn close(self) -> Result<(), String> {
        self.resident.close()
    }
}

// Both CUDA kernel inputs remain naturally aligned, as for reference tensors.
fn captured_text_layout(rows: usize) -> Result<(usize, usize), String> {
    // The verify buckets (6..192 rows) share the layout rule.
    if !(1..=192).contains(&rows) {
        return Err("Captured text requires one of the supported graph widths".into());
    }
    let window_offset = (rows * size_of::<i32>()).next_multiple_of(16);
    Ok((window_offset, window_offset + rows * engram_tables::MAX_NGRAM * size_of::<i32>()))
}

struct CapturedTextStorage {
    host: NonNull<c_void>,
    device: DeviceBytes,
    receive: Receive,
}

impl Drop for CapturedTextStorage {
    fn drop(&mut self) {
        let _ = cudamem::host_free(self.host.as_ptr());
    }
}

/// One graph's fixed input page and receive scratch. A replay owns the page
/// until the existing sampler/readout barrier has returned.
pub(crate) struct CapturedText {
    owner: Rc<std::cell::RefCell<ModelEngram>>,
    storage: Option<CapturedTextStorage>,
    stream: Stream,
    rows: usize,
    window_offset: usize,
    input_bytes: usize,
    pending: bool,
    recorded: bool,
}

impl CapturedText {
    pub(crate) fn new(owner: Rc<std::cell::RefCell<ModelEngram>>, rows: usize) -> Result<Self, String> {
        let (window_offset, input_bytes) = captured_text_layout(rows)?;
        let (stream, receive) = {
            let model = owner.borrow();
            let resident = &model.resident;
            let receive = &resident.receive;
            receive.check_stream()?;
            if !model.hash.as_ref().is_some_and(native_engram_hash::NativeHash::supports_graph_inputs)
                || cudamem::capture_active() || !cudamem::device_mode()
                || receive.unhealthy || receive.outstanding
                || receive.capacity != layer0::r11_prefill_capacity()
            {
                return Err("Captured text requires an idle native Engram owner at the original fetch capacity without hash comparison".into());
            }
            // Only the graph's receive scratch is sized for this width. The
            // original resident handle still binds the full 1024-token cubin.
            let layout = receive.abi.layout(rows)?;
            (receive.stream, Receive::new(receive.abi, rows, receive.rank, receive.stream, layout)?)
        };
        let device = DeviceBytes::new(input_bytes)?;
        let host = NonNull::new(cudamem::host_alloc(input_bytes)?)
            .ok_or("Captured text needs a pinned input page")?;
        // SAFETY: This establishes initialized bytes before refill borrows
        // the pinned allocation as a Rust slice.
        unsafe { std::ptr::write_bytes(host.as_ptr().cast::<u8>(), 0, input_bytes) };
        Ok(Self {
            owner,
            storage: Some(CapturedTextStorage { host, device, receive }),
            stream,
            rows,
            window_offset,
            input_bytes,
            pending: false,
            recorded: false,
        })
    }

    pub(crate) fn belongs_to(&self, owner: &Rc<std::cell::RefCell<ModelEngram>>) -> bool {
        Rc::ptr_eq(&self.owner, owner) && self.stream == cudamem::copy_stream()
    }

    pub(crate) fn refill(&mut self, ids: &[usize], vocab: usize, windows: &[i64]) -> Result<(), String> {
        if self.pending || self.stream != cudamem::copy_stream() || cudamem::capture_active() {
            return Err("Captured text page refill is outside its completed graph step".into());
        }
        if ids.len() != self.rows {
            return Err("Captured text token width changed".into());
        }
        let page = self.storage.as_ref().ok_or("Captured text storage is missing")?.host;
        // SAFETY: This is our page, and the previous launch reached the token barrier.
        let bytes = unsafe { std::slice::from_raw_parts_mut(page.as_ptr().cast(), self.input_bytes) };
        pack_captured_text(ids, vocab, windows, bytes)
    }

    pub(crate) fn binding(&self) -> Result<[usize; 5], String> {
        let storage = self.storage.as_ref().ok_or("Captured text storage is missing")?;
        Ok([
            storage.host.as_ptr().addr(),
            storage.device.ptr().addr(),
            storage.receive.indices.ptr().addr(),
            storage.receive.scales.ptr().addr(),
            storage.receive.requests.ptr().addr(),
        ])
    }

    pub(crate) fn mark_submitted(&mut self) {
        self.pending = true;
    }

    pub(crate) fn mark_completed(&mut self) {
        self.pending = false;
    }

    pub(crate) fn copy_input(&self) -> Result<Handle, String> {
        let storage = self.storage.as_ref().ok_or("Captured text storage is missing")?;
        storage.receive.check_stream()?;
        if cudamem::capture_active() && !cudamem::torch_model_capture_active() {
            return Err("Captured text requires the Torch model capture owner".into());
        }
        let device = storage.device.ptr().cast::<u8>();
        let host = storage.host.as_ptr().cast::<u8>();
        ds41f_shim::stream::note_op("captured text input_ids H2D", self.stream)?;
        cudamem::h2d_async(device.cast(), host.cast(), self.rows * size_of::<i32>(), self.stream)?;
        ds41f_shim::stream::note_op("captured text ngram_token_ids H2D", self.stream)?;
        cudamem::h2d_async(
            device.wrapping_add(self.window_offset).cast(),
            host.wrapping_add(self.window_offset).cast(),
            self.input_bytes - self.window_offset, self.stream,
        )?;
        Ok(storage.device.ptr())
    }

    pub(crate) fn with_fetch<T>(
        &mut self, forward: impl FnOnce(&mut ModelFetch<'_>) -> Result<T, String>,
    ) -> Result<T, String> {
        let storage = self.storage.as_mut().ok_or("Captured text storage is missing")?;
        let windows = storage.device.ptr().cast::<u8>().wrapping_add(self.window_offset).cast();
        let recording = cudamem::capture_active();
        if recording && (self.recorded || !cudamem::stream_is_capturing(self.stream)?) {
            return Err("Captured Engram needs one actual CUDA stream recording".into());
        }
        let mut model = self.owner.borrow_mut();
        let handle = model.resident.handle;
        let hash = model.hash.as_mut().ok_or("Missing captured Engram hash")?;
        let rows = self.rows;
        let device = storage.receive.fetch(handle, rows, |indices| hash.launch_graph(rows, windows, indices))?;
        let mut fetch = ModelFetch { device, projections: &model.projections };
        let output = forward(&mut fetch)?;
        fetch.finish()?;
        self.recorded |= recording;
        Ok(output)
    }

    pub(crate) fn recorded(&self) -> bool {
        self.recorded
    }

    pub(crate) fn input_bytes(&self) -> usize {
        self.input_bytes
    }

    pub(crate) fn window_offset(&self) -> usize {
        self.window_offset
    }

    pub(crate) fn copied_input_bytes(&self) -> usize {
        self.rows * (1 + engram_tables::MAX_NGRAM) * size_of::<i32>()
    }
}

impl Drop for CapturedText {
    fn drop(&mut self) {
        // Graph destruction is ordered first by BatchGraph. In a failed warm
        // or replay step, keep the allocations alive until the stream is idle.
        if self.pending && cudamem::stream_synchronize(self.stream).is_err() {
            if let Some(storage) = self.storage.take() {
                // The rank is already failed. Do not free a page still possibly
                // referenced by an incomplete DMA or GIN operation.
                std::mem::forget(storage);
            }
        }
    }
}

fn pack_captured_text(ids: &[usize], vocab: usize, windows: &[i64], bytes: &mut [u8]) -> Result<(), String> {
    let (window_offset, input_bytes) = captured_text_layout(ids.len())?;
    if bytes.len() != input_bytes || windows.len() != ids.len() * engram_tables::MAX_NGRAM
        || ids.iter().any(|&id| id >= vocab || id > i32::MAX as usize)
        || windows.iter().any(|&id| !(0..engram_tables::TOKEN_VOCAB as i64).contains(&id))
    {
        return Err("Captured text requires one valid vocabulary ID and n-gram row per slot".into());
    }
    let (token_page, window_page) = bytes.split_at_mut(window_offset);
    let (token_words, padding) = token_page.split_at_mut(ids.len() * size_of::<i32>());
    padding.fill(0);
    for (&id, word) in ids.iter().zip(token_words.chunks_exact_mut(size_of::<i32>())) {
        word.copy_from_slice(&(id as i32).to_le_bytes());
    }
    for (&id, word) in windows.iter().zip(window_page.chunks_exact_mut(size_of::<i32>())) {
        word.copy_from_slice(&(id as i32).to_le_bytes());
    }
    Ok(())
}

pub(crate) struct ModelFetch<'a> {
    device: DeviceFetch<'a>,
    projections: &'a [PackedProjection; LAYERS],
}

pub(crate) enum ProjectionBoundary {
    BeforeWait,
    AfterWait,
    AfterProjection,
}

impl<'a> ModelFetch<'a> {
    pub(crate) fn project(
        &mut self,
        layer: usize,
        scratch: &mut layer0::Scratch,
    ) -> Result<(), String> {
        self.project_observed(layer, scratch, |_| Ok(()))
    }

    pub(crate) fn project_observed(
        &mut self,
        layer: usize,
        scratch: &mut layer0::Scratch,
        mut observe: impl FnMut(ProjectionBoundary) -> Result<(), String>,
    ) -> Result<(), String> {
        let position = projection_position(layer)?;
        let mut output = projection_output(self.device.tokens);
        observe(ProjectionBoundary::BeforeWait)?;
        // The engine owns both packed weights; scratch retains the output until its consumers.
        unsafe {
            self.projections[position].project(&mut self.device, position, &mut output, || {
                observe(ProjectionBoundary::AfterWait)
            })
        }?;
        scratch.insert("engram_kv", output);
        observe(ProjectionBoundary::AfterProjection)
    }

    pub(crate) fn finish(self) -> Result<(), String> {
        self.device.finish()
    }

    /// Keep the fetch borrowed through replay. The control enqueues both waits
    /// here, while the candidate enqueues the second wait at its projection.
    pub(crate) fn wait_for_graph(mut self, wait14_in_graph: bool) -> Result<GraphEngram<'a>, String> {
        let first = self.device.wait_views(0)?;
        let second = if wait14_in_graph {
            // The pinned ABI's layer receive addresses are capacity-strided.
            // Capture verifies this view against the actual second wait output.
            let weight = first.0.data.cast::<u8>().wrapping_add(
                self.device.receive.capacity * ENTRIES * ROW_BYTES,
            );
            self.device.views(LAYER14_POSITION, weight.cast())
        } else {
            self.device.wait_views(LAYER14_POSITION)?
        };
        Ok(GraphEngram {
            fetch: self,
            views: [first, second],
            wait14_in_graph,
            wait14_recorded: false,
        })
    }
}

pub(crate) struct GraphEngram<'a> {
    fetch: ModelFetch<'a>,
    views: [(Tensor, Tensor); LAYERS],
    wait14_in_graph: bool,
    wait14_recorded: bool,
}

impl GraphEngram<'_> {
    /// # Safety
    /// Any recorded consumer must be destroyed before its owning model.
    pub(crate) unsafe fn project(
        &mut self,
        layer: usize,
        scratch: &mut layer0::Scratch,
    ) -> Result<(), String> {
        let position = projection_position(layer)?;
        self.fetch.device.receive.check_stream()?;
        if self.wait14_in_graph && position == LAYER14_POSITION {
            self.wait14_at_projection(cudamem::capture_active())?;
        }
        let (weight, scale) = &self.views[position];
        let mut output = projection_output(self.fetch.device.tokens);
        self.fetch.projections[position].submit(position, weight, scale, &mut output)?;
        scratch.insert("engram_kv", output);
        Ok(())
    }

    fn wait14_at_projection(&mut self, capture_only: bool) -> Result<(), String> {
        if self.wait14_recorded {
            return Err("Engram layer 14 wait was already recorded".into());
        }
        let weight = self.fetch.device.launch_wait(LAYER14_POSITION, capture_only)?;
        if weight != self.views[LAYER14_POSITION].0.data {
            return Err("Engram layer 14 wait returned a different receive address".into());
        }
        self.wait14_recorded = capture_only;
        Ok(())
    }

    pub(crate) fn wait14_recorded(&self) -> bool {
        self.wait14_recorded
    }

    pub(crate) fn wait14_binding(&self) -> Option<(usize, usize)> {
        self.wait14_in_graph.then(|| {
            let device = &self.fetch.device;
            (device.receive.requests.ptr().addr(), device.tokens)
        })
    }

    pub(crate) fn note_wait14_replay_launch(&mut self, queued: bool) {
        // Capture records a command. Only successful replay queues it against
        // this fetch's ticket bytes. An ambiguous launch error fails the owner.
        if queued {
            self.fetch.device.waited[LAYER14_POSITION] = true;
        } else {
            self.fetch.device.receive.unhealthy = true;
        }
    }

    pub(crate) fn identity(&self) -> [[usize; 4]; LAYERS] {
        std::array::from_fn(|position| {
            let (weight, scales) = &self.views[position];
            let projection = &self.fetch.projections[position];
            [
                weight.data.addr(),
                scales.data.addr(),
                projection.weight.address(),
                projection.scales.address(),
            ]
        })
    }

    pub(crate) fn finish(self) -> Result<(), String> {
        if self.wait14_in_graph && !self.fetch.device.waited[LAYER14_POSITION] {
            return Err("Engram layer 14 wait was not queued before graph completion".into());
        }
        self.fetch.finish()
    }
}

fn projection_position(layer: usize) -> Result<usize, String> {
    engram_tables::LAYERS
        .iter()
        .position(|&value| value == layer)
        .ok_or_else(|| format!("Layer {layer} does not own a native Engram projection"))
}

fn projection_output(tokens: usize) -> Buffer {
    let shape = [tokens, PROJECTION_OUTPUT];
    if crate::decbuf::prefill_selected(crate::model40::E3_ENGRAM_KV_ROLE) {
        crate::decbuf::buffer(
            crate::model40::E3_ENGRAM_KV_ROLE,
            &shape,
            dtype::BF16,
            crate::decbuf::Fate::Overwritten,
        )
    } else {
        Buffer::overwritten(&shape, dtype::BF16)
    }
}

pub(crate) struct Fetched {
    pub weights: [Vec<u8>; LAYERS],
    pub scales: Vec<u8>,
    pub scale_columns: usize,
}

impl Resident {
    /// Stages both layers' compact I32 indices in owned resident memory before
    /// launching the original fetch. The callback must write exactly this view
    /// with valid master row IDs (or -1 padding) on the installed stream.
    ///
    /// # Safety
    /// The callback must keep the index descriptor within the call and submit
    /// only on the installed forward stream. Every nonnegative index must be
    /// an in-bounds master row for its layer.
    pub(crate) unsafe fn fetch_device(
        &mut self,
        tokens: usize,
        stage_indices: impl FnOnce(&Tensor) -> Result<(), String>,
    ) -> Result<DeviceFetch<'_>, String> {
        self.receive.fetch(self.handle, tokens, stage_indices)
    }

    /// Diagnostic only. The production device receive path does no readback.
    pub(crate) fn fetch_readback(
        &mut self,
        tokens: usize,
        indices: &[i32],
    ) -> Result<Fetched, String> {
        if tokens == 0
            || tokens > self.receive.capacity
            || indices.len() != LAYERS * tokens * ENTRIES
        {
            return Err("invalid Engram fetch index shape".into());
        }
        for (layer, rows) in indices.chunks_exact(tokens * ENTRIES).enumerate() {
            if rows
                .iter()
                .any(|&row| row < 0 || row as usize >= MASTER_ROWS[layer])
            {
                return Err("invalid checkpoint row in Engram readback".into());
            }
        }
        // i32 is POD and the diagnostic waits for the upload before launching.
        let bytes = unsafe {
            std::slice::from_raw_parts(indices.as_ptr().cast(), std::mem::size_of_val(indices))
        };
        // The pageable upload uses the installed stream and does not retain the index view.
        let mut fetch = unsafe {
            self.fetch_device(tokens, |destination| {
                cudamem::upload_pageable(destination.data, bytes, core::panic::Location::caller())
            })
        }?;
        let mut weights = std::array::from_fn(|_| vec![0; tokens * ENTRIES * ROW_BYTES]);
        let layer_bytes = fetch.layout.sf_layer_stride as usize * size_of::<i32>();
        let mut scales = vec![0; fetch.layout.sf_bytes as usize];
        let columns = fetch.layout.sf_column_stride as usize;
        for (layer, (weights, scale)) in weights
            .iter_mut()
            .zip(scales.chunks_exact_mut(layer_bytes))
            .enumerate()
        {
            // Both copies finish on the installed stream before the views expire.
            unsafe {
                fetch.with_layer(layer, |weight, sf| {
                    cudamem::download_pageable(
                        weights,
                        weight.data,
                        core::panic::Location::caller(),
                    )?;
                    cudamem::download_pageable(scale, sf.data, core::panic::Location::caller())
                })
            }?;
        }
        fetch.finish()?;
        Ok(Fetched {
            weights,
            scales,
            scale_columns: columns,
        })
    }

    pub(crate) fn close(self) -> Result<(), String> {
        if self.receive.unhealthy || self.receive.outstanding {
            return Err(
                "Engram receive failed; abort the rank group without a unilateral collective close"
                    .into(),
            );
        }
        self.receive.check_stream()?;
        cudamem::stream_synchronize(self.stream)?;
        let abi = &self.base.abi;
        status(
            unsafe { (abi.close)(self.handle.as_ptr(), self.rank as c_int, self.stream) },
            "collective destroy",
        )?;
        let gin = self.gin.close();
        let base = self.base.close();
        gin.and(base)
    }
}

#[cfg(test)]
mod receive_tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::num::NonZeroUsize;

    #[derive(Debug, PartialEq, Eq)]
    enum Event {
        Stage(usize),
        Fetch {
            tokens: i32,
            index: usize,
            scale: usize,
            request: usize,
        },
        Wait {
            layer: i32,
            request: usize,
        },
        Consumer(usize),
    }

    thread_local! {
        static EVENTS: RefCell<Vec<Event>> = const { RefCell::new(Vec::new()) };
        static MODE: Cell<Failure> = const { Cell::new(Failure::None) };
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Failure {
        None,
        Fetch,
        Wait,
        NullWeight,
        Geometry,
    }

    const STREAM: usize = 0x41;
    const OWNER: usize = 0x42;
    const WEIGHTS: [usize; LAYERS] = [0x1000, 0x1000 + 16 * ENTRIES * ROW_BYTES];

    unsafe extern "C" fn geometry(
        tokens: c_int,
        peers: c_int,
        qps: c_int,
        result: *mut Layout,
    ) -> Status {
        if peers != RANKS as i32 || qps != 4 {
            return -1;
        }
        let columns = (tokens as usize).next_multiple_of(4) as i32;
        let words = columns * SCALE_WORDS as i32;
        unsafe {
            result.write(Layout {
                sf_token_stride: 1,
                sf_column_stride: if MODE.get() == Failure::Geometry {
                    columns + 1
                } else {
                    columns
                },
                sf_layer_stride: words,
                sf_bytes: i64::from(words) * LAYERS as i64 * 4,
                request_bytes: 1024,
            });
        }
        0
    }

    unsafe extern "C" fn fetch(
        owner: Handle,
        index: *mut i32,
        tokens: c_int,
        scale: Handle,
        request: Handle,
        rank: c_int,
        stream: Stream,
    ) -> Status {
        if owner.addr() != OWNER || rank != 3 || stream.addr() != STREAM {
            return -1;
        }
        EVENTS.with_borrow_mut(|events| {
            events.push(Event::Fetch {
                tokens,
                index: index.addr(),
                scale: scale.addr(),
                request: request.addr(),
            })
        });
        if MODE.get() == Failure::Fetch {
            -1
        } else {
            0
        }
    }

    unsafe extern "C" fn wait(
        owner: Handle,
        layer: c_int,
        _tokens: c_int,
        request: Handle,
        rank: c_int,
        stream: Stream,
        out: *mut Handle,
    ) -> Status {
        if owner.addr() != OWNER || rank != 3 || stream.addr() != STREAM {
            return -1;
        }
        EVENTS.with_borrow_mut(|events| {
            events.push(Event::Wait {
                layer,
                request: request.addr(),
            })
        });
        if MODE.get() == Failure::Wait {
            return -1;
        }
        if MODE.get() != Failure::NullWeight {
            unsafe {
                out.write(WEIGHTS[layer as usize] as Handle);
            }
        }
        0
    }

    fn fixture(run: impl FnOnce(&mut Receive, NonNull<c_void>)) {
        let _device = cudamem::fake::enter_device();
        let _stream = ds41f_shim::stream::install(STREAM as Stream).unwrap();
        EVENTS.with_borrow_mut(Vec::clear);
        MODE.set(Failure::None);
        let abi = FetchAbi {
            geometry,
            fetch,
            wait,
        };
        let layout = abi.layout(16).unwrap();
        let mut receive = Receive::new(abi, 16, 3, STREAM as Stream, layout).unwrap();
        run(
            &mut receive,
            NonNull::without_provenance(NonZeroUsize::new(OWNER).unwrap()),
        );
        drop(receive);
        assert_eq!(cudamem::fake::counters().live, 0);
        cudamem::fake::leave_device_mode();
    }

    #[test]
    fn receives_projection_views_after_wait_and_reuses_scratch_on_stream() {
        fixture(|receive, owner| {
            let index = receive.indices.ptr().addr();
            let scale = receive.scales.ptr().addr();
            let request = receive.requests.ptr().addr();
            let mut step = receive
                .fetch(owner, 7, |view| {
                    assert_eq!(view.data.addr(), index);
                    assert_eq!(view.dtype, dtype::I32);
                    assert_eq!(view.shape, [2, 7, 24, 0]);
                    assert_eq!(view.stride, [168, 24, 1, 0]);
                    EVENTS.with_borrow_mut(|events| events.push(Event::Stage(index)));
                    Ok(())
                })
                .unwrap();
            unsafe {
                step.with_layer(1, |weight, sf| {
                    assert_eq!(weight.data.addr(), WEIGHTS[1]);
                    assert_eq!(weight.shape, [7, 6144, 0, 0]);
                    assert_eq!(weight.stride, [6144, 1, 0, 0]);
                    assert_eq!(weight.dtype, dtype::FP8_E4M3);
                    assert_eq!(sf.data.addr(), scale + 8 * 48 * 4);
                    assert_eq!(sf.shape, [7, 48, 0, 0]);
                    assert_eq!(sf.stride, [1, 8, 0, 0]);
                    assert_eq!(sf.dtype, dtype::I32);
                    EVENTS.with_borrow_mut(|events| events.push(Event::Consumer(1)));
                    Ok(())
                })
            }
            .unwrap();
            assert!(unsafe { step.with_layer(1, |_, _| unreachable!()) }.is_err());
            // Early exit still queues the missing wait; a new fetch then
            // overwrites only after prior waits and the consumer on this stream.
            drop(step);
            let mut next = receive.fetch(owner, 1, |_| Ok(())).unwrap();
            unsafe {
                next.with_layer(0, |_, sf| {
                    assert_eq!(sf.data.addr(), scale);
                    assert_eq!(sf.stride, [1, 4, 0, 0]);
                    EVENTS.with_borrow_mut(|events| events.push(Event::Consumer(0)));
                    Ok(())
                })
            }
            .unwrap();
            next.finish().unwrap();
            assert_eq!(cudamem::fake::counters().mallocs, 3);
            EVENTS.with_borrow(|events| {
                assert_eq!(
                    events,
                    &[
                        Event::Stage(index),
                        Event::Fetch {
                            tokens: 7,
                            index,
                            scale,
                            request
                        },
                        Event::Wait { layer: 1, request },
                        Event::Consumer(1),
                        Event::Wait { layer: 0, request },
                        Event::Fetch {
                            tokens: 1,
                            index,
                            scale,
                            request
                        },
                        Event::Wait { layer: 0, request },
                        Event::Consumer(0),
                        Event::Wait { layer: 1, request },
                    ]
                )
            });
        });
    }

    #[test]
    fn rejects_bad_shape_or_stream_before_staging_indices() {
        fixture(|receive, owner| {
            assert!(receive.fetch(owner, 0, |_| unreachable!()).is_err());
            assert!(receive.fetch(owner, 17, |_| unreachable!()).is_err());
            MODE.set(Failure::Geometry);
            assert!(receive.fetch(owner, 16, |_| unreachable!()).is_err());
            MODE.set(Failure::None);
            {
                let _different = ds41f_shim::stream::install(0x45 as Stream).unwrap();
                assert!(receive.fetch(owner, 16, |_| unreachable!()).is_err());
            }
            assert!(receive
                .fetch(owner, 16, |_| Err("staging failed".into()))
                .is_err());
            EVENTS.with_borrow(|events| assert!(events.is_empty()));
            assert!(receive
                .fetch(owner, 16, |_| Ok(()))
                .unwrap()
                .finish()
                .is_ok());
        });
    }

    #[test]
    fn latches_launch_wait_and_unfinished_guard_failures() {
        for mode in [Failure::Fetch, Failure::Wait, Failure::NullWeight] {
            fixture(|receive, owner| {
                MODE.set(mode);
                if mode == Failure::Fetch {
                    assert!(receive.fetch(owner, 7, |_| Ok(())).is_err());
                } else {
                    let mut step = receive.fetch(owner, 7, |_| Ok(())).unwrap();
                    assert!(unsafe { step.with_layer(0, |_, _| unreachable!()) }.is_err());
                    assert!(step.finish().is_err());
                }
                assert!(receive.unhealthy);
                assert!(receive.fetch(owner, 7, |_| unreachable!()).is_err());
            });
        }
        fixture(|receive, owner| {
            let step = receive.fetch(owner, 7, |_| Ok(())).unwrap();
            std::mem::forget(step);
            assert!(receive.fetch(owner, 1, |_| unreachable!()).is_err());
        });
        fixture(|receive, owner| {
            let step = receive.fetch(owner, 7, |_| Ok(())).unwrap();
            let _different = ds41f_shim::stream::install(0x45 as Stream).unwrap();
            drop(step);
            assert!(receive.unhealthy);
            EVENTS.with_borrow(|events| assert_eq!(events.len(), 1));
        });
    }
    #[test]
    fn captured_fetch_requires_both_waits_and_never_drains_an_aborted_recording() {
        for complete in [true, false] {
            fixture(|receive, owner| {
                cudamem::set_thread_capturing(true);
                let mut step = receive.fetch(owner, 1, |_| Ok(())).unwrap();
                step.wait(0).unwrap();
                if complete {
                    step.wait(1).unwrap();
                }
                let result = step.finish();
                cudamem::set_thread_capturing(false);
                assert_eq!(result.is_ok(), complete);
                assert!(!receive.outstanding);
                assert_eq!(receive.unhealthy, !complete);
                EVENTS.with_borrow(|events| assert_eq!(events.len(), if complete { 3 } else { 2 }));
            });
        }
    }

    #[test]
    fn captured_text_page_binds_both_inputs_with_reference_alignment() {
        for (rows, offset, bytes) in [(1, 16, 32), (8, 32, 160), (32, 128, 640)] {
            assert_eq!(captured_text_layout(rows).unwrap(), (offset, bytes));
            let ids = (0..rows).map(|row| 129279 - row).collect::<Vec<_>>();
            let windows = (0..rows).flat_map(|row| [99091, row as i64, 17, 23]).collect::<Vec<_>>();
            let mut page = vec![0xff; bytes];
            pack_captured_text(&ids, 129280, &windows, &mut page).unwrap();
            for (&id, word) in ids.iter().zip(page[..rows * 4].chunks_exact(4)) {
                assert_eq!(word, &(id as i32).to_le_bytes());
            }
            assert!(page[rows * 4..offset].iter().all(|&byte| byte == 0));
            for (&id, word) in windows.iter().zip(page[offset..].chunks_exact(4)) {
                assert_eq!(word, &(id as i32).to_le_bytes());
            }
        }
        assert!(captured_text_layout(0).is_err());
        assert!(captured_text_layout(193).is_err());
        let window = [99091, 0, 17, 23];
        let mut page = [0; 32];
        assert!(pack_captured_text(&[129280], 129280, &window, &mut page).is_err());
        assert!(pack_captured_text(&[0], 129280, &window[..3], &mut page).is_err());
        assert!(pack_captured_text(&[0], 129280, &[-1, 0, 0, 0], &mut page).is_err());
        assert!(pack_captured_text(&[0], 129280, &[99092, 0, 0, 0], &mut page).is_err());
    }

    #[test]
    fn captured_wait14_is_owned_by_each_successful_replay() {
        fixture(|receive, owner| {
            let projections = engram_tables::LAYERS.map(|layer| PackedProjection {
                layer,
                weight: Buffer::host(&[1], dtype::FP8_E4M3),
                scales: Buffer::host(&[1], dtype::I32),
            });
            let request = receive.requests.ptr().addr();
            for capture in [true, false] {
                let mut graph = ModelFetch {
                    device: receive.fetch(owner, 1, |_| Ok(())).unwrap(),
                    projections: &projections,
                }
                .wait_for_graph(true)
                .unwrap();
                assert_eq!(graph.wait14_binding(), Some((request, 1)));
                assert_eq!(graph.identity()[LAYER14_POSITION][0], WEIGHTS[LAYER14_POSITION]);
                assert!(!graph.fetch.device.waited[LAYER14_POSITION]);
                if capture {
                    graph.wait14_at_projection(true).unwrap();
                    assert!(graph.wait14_recorded());
                    assert!(!graph.fetch.device.waited[LAYER14_POSITION]);
                    assert!(graph.wait14_at_projection(true).is_err());
                }
                graph.note_wait14_replay_launch(true);
                graph.finish().unwrap();
            }
            EVENTS.with_borrow(|events| {
                let waits: Vec<_> = events.iter().filter_map(|event| match event {
                    Event::Wait { layer, request } => Some((*layer, *request)),
                    _ => None,
                }).collect();
                assert_eq!(waits, [(0, request), (1, request), (0, request)]);
            });
        });
    }

    #[test]
    fn unlaunched_capture_drains_and_failed_launch_blocks_reuse() {
        for launch_failed in [false, true] {
            fixture(|receive, owner| {
                let projections = engram_tables::LAYERS.map(|layer| PackedProjection {
                    layer,
                    weight: Buffer::host(&[1], dtype::FP8_E4M3),
                    scales: Buffer::host(&[1], dtype::I32),
                });
                let mut graph = ModelFetch {
                    device: receive.fetch(owner, 1, |_| Ok(())).unwrap(),
                    projections: &projections,
                }
                .wait_for_graph(true)
                .unwrap();
                graph.wait14_at_projection(true).unwrap();
                if launch_failed {
                    graph.note_wait14_replay_launch(false);
                }
                drop(graph);
                assert_eq!(receive.unhealthy, launch_failed);
                assert_eq!(receive.outstanding, launch_failed);
                EVENTS.with_borrow(|events| {
                    let layer14_waits = events.iter()
                        .filter(|event| matches!(event, Event::Wait { layer: 1, .. }))
                        .count();
                    assert_eq!(layer14_waits, if launch_failed { 1 } else { 2 });
                });
            });
        }
    }

    #[test]
    fn graph_views_refresh_before_each_width_replay_and_return_to_original_addresses() {
        fixture(|receive, owner| {
            // Test descriptor staging without allocating production projection tables.
            let projection = |layer| PackedProjection {
                layer,
                weight: Buffer::host(&[1], dtype::FP8_E4M3),
                scales: Buffer::host(&[1], dtype::I32),
            };
            let projections = engram_tables::LAYERS.map(projection);
            let request = receive.requests.ptr().addr();
            let mut identities = Vec::new();
            for n in [8, 1, 8] {
                let device = receive.fetch(owner, n, |_| Ok(())).unwrap();
                let graph = ModelFetch {
                    device,
                    projections: &projections,
                }
                .wait_for_graph(false)
                .unwrap();
                identities.push(graph.identity());
                EVENTS.with_borrow_mut(|events| events.push(Event::Consumer(n)));
                graph.finish().unwrap();
            }
            assert_eq!(identities[0], identities[2]);
            assert_eq!(identities[0][0], identities[1][0]);
            assert_ne!(identities[0][1][1], identities[1][1][1]);
            EVENTS.with_borrow(|events| {
                for (width, chunk) in [8, 1, 8].into_iter().zip(events.chunks_exact(4)) {
                    assert!(
                        matches!(chunk[0], Event::Fetch { tokens, .. } if tokens == width as i32)
                    );
                    assert_eq!(chunk[1], Event::Wait { layer: 0, request });
                    assert_eq!(chunk[2], Event::Wait { layer: 1, request });
                    assert_eq!(chunk[3], Event::Consumer(width));
                }
                assert_eq!(events.len(), 12);
            });
        });
    }
}

#[cfg(test)]
mod packed_projection_tests {
    #[test]
    fn long_tiers_keep_the_engram_tables_in_host_memory() {
        let tiers = crate::layer0::CONTEXT_TIERS;
        assert!(super::engram_gpu_storage_fits(tiers[0].limit));
        assert!(super::engram_gpu_storage_fits(tiers[1].limit));
        assert!(!super::engram_gpu_storage_fits(tiers[2].limit));
        assert!(!super::engram_gpu_storage_fits(tiers[3].limit));
        // The device tables are about 22.9 GiB per rank.
        assert_eq!(super::LOCAL_ROWS.iter().sum::<usize>() * super::ROW_BYTES, 24_576_745_472);
    }

    use super::*;

    #[test]
    fn checkpoint_blocks_pack_into_per_row_little_endian_words() {
        let blocks = [
            120, 121, 122, 123, 124, 125, 126, 127, 130, 131, 132, 133, 134, 135, 136, 137,
        ];
        let packed = pack_projection_scales(64, 256, &blocks).unwrap();
        assert_eq!((packed.padded_rows, packed.words_per_row), (64, 2));
        for column in 0..2 {
            for row in [0, 1, 31, 32, 33, 63] {
                let start = row / 32 * 8 + column * 4;
                assert_eq!(
                    packed.words[column * 64 + row].to_le_bytes(),
                    blocks[start..start + 4]
                );
            }
        }
        assert!(pack_projection_scales(64, 256, &blocks[..15]).is_err());
        assert!(pack_projection_scales(63, 256, &blocks).is_err());
    }

    #[test]
    fn launches_the_existing_packed_recipe_with_both_int32_operands() {
        let m = 7;
        let k = PROJECTION_INPUT as i64;
        let n = PROJECTION_OUTPUT as i64;
        let words = SCALE_WORDS as i64;
        let pointer = |address: usize| address as Handle;
        let a = Tensor::contiguous_2d(pointer(0x1000), m, k, dtype::FP8_E4M3);
        let mut sfa = Tensor::contiguous_2d(pointer(0x2000), m, words, dtype::I32);
        sfa.stride[..2].copy_from_slice(&[1, 8]);
        let b = Tensor::contiguous_2d(pointer(0x3000), n, k, dtype::FP8_E4M3);
        let mut sfb = Tensor::contiguous_2d(pointer(0x4000), n, words, dtype::I32);
        sfb.stride[..2].copy_from_slice(&[1, n]);
        let mut d = Tensor::contiguous_2d(pointer(0x5000), m, n, dtype::BF16);
        project_packed(&a, &sfa, &b, &sfb, &mut d, |a, sfa, b, sfb, d, recipe| {
            assert_eq!(recipe, (1, 1, 32));
            assert_eq!(
                [a.data, sfa.data, b.data, sfb.data, d.data],
                [0x1000, 0x2000, 0x3000, 0x4000, 0x5000].map(pointer)
            );
            assert_eq!(
                [sfa.dtype, sfb.dtype, d.dtype],
                [dtype::I32, dtype::I32, dtype::BF16]
            );
            Ok(())
        })
        .unwrap();
        for bad in [
            Tensor::contiguous_2d(pointer(0x2000), m, words, dtype::I32),
            Tensor::contiguous_2d(pointer(0x2000), m, k / 32, dtype::F32),
        ] {
            assert!(project_packed(
                &a,
                &bad,
                &b,
                &sfb,
                &mut d,
                |_, _, _, _, _, _| unreachable!()
            )
            .is_err());
        }
        sfb.dtype = dtype::F32;
        assert!(project_packed(
            &a,
            &sfa,
            &b,
            &sfb,
            &mut d,
            |_, _, _, _, _, _| unreachable!()
        )
        .is_err());
    }
}
